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
	"strconv"
	"strings"

	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
)

func hybridResultKeys(pk *entity.Field, hits []hybridRankHit) ([]hybridRankKey, error) {
	if pk == nil {
		return nil, ErrInvalidArgument
	}
	if pk.DataType != entity.FieldTypeInt64 && pk.DataType != entity.FieldTypeVarChar {
		return nil, ErrUnsupported
	}
	keys := make([]hybridRankKey, len(hits))
	seen := make(map[hybridRankKey]bool, len(hits))
	for i, hit := range hits {
		if !hybridRankFinite(hit.Score) {
			return nil, fmt.Errorf("%w: nonfinite hybrid result score", ErrInvalidArgument)
		}
		key, err := hybridRankPrimaryKey(hit.PK, pk.DataType)
		if err != nil {
			return nil, err
		}
		if seen[key] {
			return nil, fmt.Errorf("%w: duplicate hybrid result key", ErrInvalidArgument)
		}
		seen[key], keys[i] = true, key
	}
	return keys, nil
}

// Hydration is ordered by the fused hit ordinal; retain scanned columns directly.
func assembleHybridResult(pk *entity.Field, fields []*entity.Field, hits []hybridRankHit, columns []column.Column) (ResultSet, error) {
	keys, err := hybridResultKeys(pk, hits)
	if err != nil {
		return ResultSet{}, err
	}
	scores := make([]float32, len(hits))
	for i, hit := range hits {
		scores[i] = hit.Score
	}
	if len(columns) == 0 {
		if len(fields) > 0 && len(hits) > 0 {
			return ResultSet{}, fmt.Errorf("%w: missing hydrated hybrid rows", ErrConflict)
		}
		builders, err := resultBuilders(append([]*entity.Field{pk}, fields...))
		if err != nil {
			return ResultSet{}, err
		}
		for _, hit := range hits {
			if err = builders[0].append(hit.PK, true); err != nil {
				return ResultSet{}, err
			}
		}
		columns, err = finishColumns(builders)
		if err != nil {
			return ResultSet{}, err
		}
	} else {
		allFields := append([]*entity.Field{pk}, fields...)
		if len(columns) != len(allFields) {
			return ResultSet{}, fmt.Errorf("%w: hybrid result column count", ErrConflict)
		}
		for i, col := range columns {
			if isNil(col) || col.Len() != len(hits) || col.Type() != allFields[i].DataType || col.Name() != allFields[i].Name {
				return ResultSet{}, fmt.Errorf("%w: hybrid result column identity", ErrConflict)
			}
		}
		for i, expected := range keys {
			null, err := columns[0].IsNull(i)
			if err != nil || null {
				return ResultSet{}, fmt.Errorf("%w: hybrid NULL primary key", ErrConflict)
			}
			value, err := columns[0].Get(i)
			if err != nil {
				return ResultSet{}, err
			}
			key, err := hybridRankPrimaryKey(value, pk.DataType)
			if err != nil || key != expected {
				return ResultSet{}, fmt.Errorf("%w: missing, duplicate or unordered hydrated hybrid key", ErrConflict)
			}
		}
	}
	return ResultSet{ResultSet: official.ResultSet{ResultCount: len(hits), IDs: columns[0], Scores: scores, Fields: official.DataSet(columns[1:])}}, nil
}

func hybridHydrationSQL(relation string, pk *entity.Field, fields []*entity.Field, partitions []string, hits []hybridRankHit) (string, []any, error) {
	if _, err := hybridResultKeys(pk, hits); err != nil {
		return "", nil, err
	}
	if len(fields) == 0 || len(hits) == 0 {
		return "", nil, nil
	}
	if !validFieldReference(pk.Name) || strings.TrimSpace(relation) == "" {
		return "", nil, ErrInvalidArgument
	}
	for _, field := range fields {
		if field == nil || (field.TypeParams[dynamicProjection] == "" && !validFieldReference(field.Name)) {
			return "", nil, ErrInvalidArgument
		}
	}
	partitionFilter, args := partitionSQLPredicate(partitions, 0)
	parameters := make([]string, len(hits))
	ordering := make([]string, len(hits))
	for i, hit := range hits {
		args = append(args, hit.PK)
		parameters[i] = "$" + strconv.Itoa(len(args))
		ordering[i] = "WHEN " + parameters[i] + " THEN " + strconv.Itoa(i)
	}
	key := pq.QuoteIdentifier(fieldColumn(pk))
	allFields := append([]*entity.Field{pk}, fields...)
	// The caller already selected fused hits. Hydrate their latest currently
	// visible physical version without retaining any individual route filter.
	query := "SELECT " + textProjection(allFields) + " FROM (SELECT DISTINCT ON (" + key + ") * FROM " + relation +
		` WHERE NOT "_og_deleted" AND (` + partitionFilter + ") AND " + key + " IN (" + strings.Join(parameters, ",") + ") ORDER BY " + key + `,"_og_row_id" DESC) AS "_og_hybrid_payload" ORDER BY CASE ` + key + " " + strings.Join(ordering, " ") + " END"
	return query, args, nil
}

// hydrateHybridTx uses the caller's transaction and loaded partition selection.
// Latest-visible payload selection is the local SQL contract; native duplicate
// primary-key payload semantics still require a separate service probe.
func (c *Client) hydrateHybridTx(ctx context.Context, tx *sql.Tx, record *collectionRecord, partitions []string, fields []*entity.Field, hits []hybridRankHit) (ResultSet, error) {
	if err := ctx.Err(); err != nil {
		return ResultSet{}, err
	}
	if record == nil || record.collection == nil || record.collection.Schema == nil {
		return ResultSet{}, ErrInvalidArgument
	}
	pk := record.collection.Schema.PKField()
	if len(fields) == 0 || len(hits) == 0 {
		return assembleHybridResult(pk, fields, hits, nil)
	}
	if tx == nil || !validPhysicalName(record.physical) {
		return ResultSet{}, ErrInvalidArgument
	}
	query, args, err := hybridHydrationSQL(c.relation(record.physical), pk, fields, partitions, hits)
	if err != nil {
		return ResultSet{}, err
	}
	rows, err := tx.QueryContext(ctx, query, args...)
	if err != nil {
		return ResultSet{}, err
	}
	defer rows.Close()
	columns, err := scanColumns(rows, append([]*entity.Field{pk}, fields...))
	if err != nil {
		return ResultSet{}, err
	}
	return assembleHybridResult(pk, fields, hits, columns)
}
