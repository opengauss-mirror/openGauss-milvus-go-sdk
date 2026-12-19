/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * openGauss is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *
 *          http://license.coscl.org.cn/MulanPSL2
 *
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

package milvusclient

import (
	"context"
	"database/sql"
	"fmt"
	"strings"
	"unicode/utf8"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
)

func bm25TextQueries(group *commonpb.PlaceholderGroup) ([]string, error) {
	if group == nil || len(group.Placeholders) != 1 || group.Placeholders[0] == nil || group.Placeholders[0].Type != commonpb.PlaceholderType_VarChar {
		return nil, fmt.Errorf("%w: BM25 requires entity.Text queries", ErrInvalidArgument)
	}
	queries := make([]string, len(group.Placeholders[0].Values))
	for i, raw := range group.Placeholders[0].Values {
		if !utf8.Valid(raw) || strings.ContainsRune(string(raw), 0) || strings.TrimSpace(string(raw)) == "" {
			return nil, fmt.Errorf("%w: nonempty UTF-8 BM25 query required", ErrInvalidArgument)
		}
		queries[i] = string(raw)
	}
	return queries, nil
}

func (c *Client) prepareBM25SearchTx(ctx context.Context, tx *sql.Tx, record *collectionRecord, req *milvuspb.SearchRequest, params searchParameters, group *commonpb.PlaceholderGroup, partitions []string) (*preparedSearch, error) {
	definition, exists := record.indexes[params.field]
	if !exists {
		return nil, fmt.Errorf("%w: BM25 index required", ErrInvalidArgument)
	}
	function, spec, err := storedBM25Index(record, definition)
	if err != nil {
		return nil, err
	}
	if params.metric != "" && params.metric != "BM25" {
		return nil, fmt.Errorf("%w: BM25 metric does not match index", ErrInvalidArgument)
	}
	if len(params.group) != 0 {
		return nil, fmt.Errorf("%w: BM25 grouping", ErrUnsupported)
	}
	if err = validateSparseSearchParams(params.algorithm); err != nil {
		return nil, err
	}
	queries, err := bm25TextQueries(group)
	if err != nil {
		return nil, err
	}
	scanFields, err := searchProjection(record.collection.Schema, req.OutputFields)
	if err != nil {
		return nil, err
	}
	filter, args, err := compileFilter(record.collection.Schema, req.Dsl, req.ExprTemplateValues)
	if err != nil {
		return nil, err
	}
	// Partition admission selects candidates from the source. The native
	// index still scores against the entire collection corpus.
	scope, partitionArgs := partitionSQLPredicate(partitions, len(args))
	args = append(args, partitionArgs...)
	if err = c.validateBM25CorpusTx(ctx, tx, record, function, definition, spec, 0); err != nil {
		return nil, err
	}
	return &preparedSearch{record: record, params: params, metric: "BM25", scanFields: scanFields, filter: filter, filterArgs: args, bm25: &preparedBM25Search{queries: queries, scope: scope, spec: spec}}, nil
}

type preparedBM25Search struct {
	queries []string
	scope   string
	spec    bm25IndexSpec
}

func (c *Client) executeBM25SearchTx(ctx context.Context, tx *sql.Tx, prepared *preparedSearch) ([]ResultSet, error) {
	record, params, scanFields := prepared.record, prepared.params, prepared.scanFields
	filter, args := prepared.filter, prepared.filterArgs
	queries, scope, spec := prepared.bm25.queries, prepared.bm25.scope, prepared.bm25.spec
	const maxWindow = 16384
	window := params.topK + params.offset
	results := make([]ResultSet, len(queries))
	err := withBM25SettingsTx(ctx, tx, spec, func() error {
		for q, text := range queries {
			fetchLimit := min(maxWindow, window+1)
			bound := append(append([]any(nil), args...), text, fetchLimit)
			parameter := fmt.Sprintf("$%d", len(bound)-1)
			source, corpus := c.relation(record.physical), c.relation(bm25CorpusName(record.physical))
			score := `"_og_text" <&> ` + parameter
			query := `WITH "_og_bm25_candidates" AS (SELECT "_og_row_id" AS "_og_candidate_id",` + score + ` AS "_og_bm25_score" FROM ` + corpus + ` WHERE "_og_row_id" IN (SELECT "_og_row_id" FROM ` + source + ` WHERE NOT "_og_deleted" AND (` + scope + `) AND (` + filter + `)) ORDER BY "_og_bm25_score" DESC LIMIT $` + fmt.Sprint(len(bound)) + `) SELECT ` + textProjection(scanFields) + `,pg_catalog.encode(pg_catalog.float8send(candidates."_og_bm25_score"::pg_catalog.float8),'hex') FROM "_og_bm25_candidates" candidates JOIN ` + source + ` source ON source."_og_row_id"=candidates."_og_candidate_id" ORDER BY candidates."_og_bm25_score" DESC,candidates."_og_candidate_id" DESC`
			// The BM25 index requires a single sort key. Fetch the entire
			// boundary tie before applying pagination in physical row ID order.
			var scanned []scoredRow
			var err error
			for {
				rows, queryErr := tx.QueryContext(ctx, query, bound...)
				if queryErr != nil {
					return queryErr
				}
				scanned, err = scanScoredRows(rows, scanFields, nil)
				_ = rows.Close()
				if err != nil {
					return err
				}
				if len(scanned) != fetchLimit || fetchLimit == maxWindow || scanned[fetchLimit-1].score != scanned[window-1].score {
					break
				}
				fetchLimit = min(maxWindow, fetchLimit*2)
				bound[len(bound)-1] = fetchLimit
			}
			unique := make([]scoredRow, 0, len(scanned))
			seen := map[any]bool{}
			for _, row := range scanned {
				if seen[row.pk] || row.score <= 0 {
					continue
				}
				seen[row.pk] = true
				unique = append(unique, row)
			}
			start := params.offset
			if start > len(unique) {
				start = len(unique)
			}
			end := start + params.topK
			if end > len(unique) {
				end = len(unique)
			}
			results[q], err = scoredResult(scanFields, unique[start:end])
			if err != nil {
				return err
			}
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	return results, nil
}
