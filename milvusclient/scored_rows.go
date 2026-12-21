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
	"database/sql"
	"fmt"
	"math"

	"github.com/milvus-io/milvus/client/v3/entity"
)

type scoredRow struct {
	values []sql.NullString
	score  float64
	pk     any
}

// Decode float8send output independent of extra_float_digits.
func decodeSearchScore(encoded string) (float64, error) {
	value, err := parseCell(&entity.Field{DataType: entity.FieldTypeDouble}, encoded)
	if err != nil {
		return 0, fmt.Errorf("%w: iterator score encoding", ErrInvalidArgument)
	}
	score := value.(float64)
	if math.IsNaN(score) || math.IsInf(score, 0) {
		return 0, fmt.Errorf("%w: nonfinite iterator score", ErrInvalidArgument)
	}
	return score, nil
}

func scanScoredRows(rows *sql.Rows, fields []*entity.Field, budget *iteratorSnapshotBudget) ([]scoredRow, error) {
	var result []scoredRow
	for rows.Next() {
		row := scoredRow{values: make([]sql.NullString, len(fields))}
		targets := make([]any, len(fields))
		for i := range row.values {
			targets[i] = &row.values[i]
		}
		var encodedScore string
		targets = append(targets, &encodedScore)
		if err := rows.Scan(targets...); err != nil {
			return nil, err
		}
		if err := budget.reserve(row.values); err != nil {
			return nil, err
		}
		if !row.values[0].Valid {
			return nil, fmt.Errorf("%w: iterator key", ErrInvalidArgument)
		}
		var err error
		row.score, err = decodeSearchScore(encodedScore)
		if err != nil {
			return nil, err
		}
		row.pk, err = parseCell(fields[0], row.values[0].String)
		if err != nil {
			return nil, err
		}
		if !queryIteratorPKValue(fields[0], row.pk) {
			return nil, ErrConflict
		}
		result = append(result, row)
	}
	return result, rows.Err()
}

func scoredResult(fields []*entity.Field, rows []scoredRow) (ResultSet, error) {
	if len(fields) == 0 {
		return ResultSet{}, ErrConflict
	}
	builder, err := newSearchResultBuilder(fields)
	if err != nil {
		return ResultSet{}, err
	}
	for _, row := range rows {
		if len(row.values) != len(fields) {
			return ResultSet{}, ErrInvalidArgument
		}
		if err := builder.append(fields, row.values, row.score); err != nil {
			return ResultSet{}, err
		}
	}
	return builder.result()
}
