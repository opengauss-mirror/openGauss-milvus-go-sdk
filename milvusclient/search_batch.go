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
	"encoding/json"
	"fmt"
	"strings"

	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
	"github.com/milvus-io/milvus/client/v3/entity"
)

type searchVectorInput struct {
	text, cast string
}

func searchVectorBatches(ctx context.Context, tx *sql.Tx, relation, vectorName, metric string, fields []*entity.Field,
	filter string, filterArgs []any, vectors []searchVectorInput, params searchParameters, rangeSpec searchRangeSpec, ann bool) ([]ResultSet, error) {
	results := make([]ResultSet, len(vectors))
	window := params.topK + params.offset
	// Limit the total physical candidate rows in any one request while
	// amortizing round trips for large NQ and small windows.
	batchSize := min(32, 16384/window)
	for first := 0; first < len(vectors); {
		end := min(first+batchSize, len(vectors))
		if metric == "JACCARD" {
			// The all-zero query uses a special CASE expression. Preserve the
			// raw <%> KNN operator for every nonzero query in its own batch.
			nonzero := strings.Contains(vectors[first].text, "1")
			for i := first + 1; i < end; i++ {
				if strings.Contains(vectors[i].text, "1") != nonzero {
					end = i
					break
				}
			}
		}
		query, args, err := searchVectorBatchSQL(relation, vectorName, metric, fields, filter, filterArgs, vectors[first:end], params, rangeSpec, ann)
		if err != nil {
			return nil, err
		}
		rows, err := tx.QueryContext(ctx, query, args...)
		if err != nil {
			return nil, err
		}
		err = scanSearchVectorBatch(rows, fields, results[first:end])
		closeErr := rows.Close()
		if err != nil {
			return nil, err
		}
		if closeErr != nil {
			return nil, closeErr
		}
		first = end
	}
	return results, nil
}

func searchVectorBatchSQL(relation, vectorName, metric string, fields []*entity.Field, filter string, filterArgs []any,
	batch []searchVectorInput, params searchParameters, rangeSpec searchRangeSpec, ann bool) (string, []any, error) {
	window := params.topK + params.offset
	args := append([]any(nil), filterArgs...)
	vectorPosition := len(args) + 1
	parameter := fmt.Sprintf("$%d", vectorPosition) + batch[0].cast
	var value any = batch[0].text
	text := batch[0].text
	if len(batch) > 1 {
		texts := make([]string, len(batch))
		for i, vector := range batch {
			texts[i] = vector.text
		}
		encoded, err := json.Marshal(texts)
		if err != nil {
			return "", nil, err
		}
		value = string(encoded)
		parameter = `"_og_input"` + batch[0].cast
	}
	args = append(args, value)
	field := pq.QuoteIdentifier(vectorName)
	if ann && strings.HasPrefix(batch[0].cast, "::pg_catalog.halfvec(") {
		field = "(" + field + batch[0].cast + ")"
	}
	score, raw, err := vectorDistanceExpressions(metric, field, parameter, text, ann)
	if err != nil {
		return "", nil, err
	}
	predicate, rangeArgs, err := searchRangePredicate(rangeSpec, score, len(args)+1)
	if err != nil {
		return "", nil, err
	}
	args = append(args, rangeArgs...)
	page, output := vectorSearchWindowSQL(relation, fields, vectorName, "("+filter+") AND ("+predicate+")", score, raw, ann, len(args)+1)
	args = append(args, window, params.topK, params.offset)
	query := "SELECT 1::bigint," + output + ` FROM (` + page + `) AS "_og_page" ORDER BY "_og_raw" ASC,"_og_row_id" DESC`
	if len(batch) > 1 {
		query = `SELECT "_og_pos",` + output + fmt.Sprintf(` FROM pg_catalog.jsonb_array_elements_text($%d::jsonb) WITH ORDINALITY AS "_og_queries"("_og_input","_og_pos") CROSS JOIN LATERAL (`, vectorPosition) +
			page + `) AS "_og_page" ORDER BY "_og_pos","_og_raw" ASC,"_og_row_id" DESC`
	}
	return query, args, nil
}

func scanSearchVectorBatch(rows *sql.Rows, fields []*entity.Field, results []ResultSet) error {
	index := 0
	builder, err := newSearchResultBuilder(fields)
	if err != nil {
		return err
	}
	values := make([]sql.NullString, len(fields))
	targets := make([]any, len(fields)+2)
	var query int
	var score float64
	targets[0], targets[len(targets)-1] = &query, &score
	for i := range values {
		targets[i+1] = &values[i]
	}
	finish := func() error {
		result, err := builder.result()
		if err != nil {
			return err
		}
		results[index] = result
		index++
		builder, err = newSearchResultBuilder(fields)
		return err
	}
	for rows.Next() {
		if err = rows.Scan(targets...); err != nil {
			return err
		}
		if query <= index || query > len(results) || !values[0].Valid {
			return fmt.Errorf("%w: malformed vector query results", ErrConflict)
		}
		for index < query-1 {
			if err = finish(); err != nil {
				return err
			}
		}
		if err = builder.append(fields, values, score); err != nil {
			return err
		}
	}
	if err = rows.Err(); err != nil {
		return err
	}
	for index < len(results) {
		if err = finish(); err != nil {
			return err
		}
	}
	return nil
}
