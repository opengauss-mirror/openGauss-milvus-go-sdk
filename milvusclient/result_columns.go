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
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
	"math"
	"strconv"
)

func emptyBaseColumn(field *entity.Field) (column.Column, error) {
	if field.TypeParams[dynamicProjection] != "" {
		return dynamicColumn(field), nil
	}
	switch field.DataType {
	case entity.FieldTypeJSON:
		return column.NewColumnJSONBytes(field.Name, nil), nil
	case entity.FieldTypeArray:
		return emptyArrayColumn(field)
	case entity.FieldTypeBool:
		return column.NewColumnBool(field.Name, nil), nil
	case entity.FieldTypeInt8:
		return column.NewColumnInt8(field.Name, nil), nil
	case entity.FieldTypeInt16:
		return column.NewColumnInt16(field.Name, nil), nil
	case entity.FieldTypeInt32:
		return column.NewColumnInt32(field.Name, nil), nil
	case entity.FieldTypeInt64:
		return column.NewColumnInt64(field.Name, nil), nil
	case entity.FieldTypeFloat:
		return column.NewColumnFloat(field.Name, nil), nil
	case entity.FieldTypeDouble:
		return column.NewColumnDouble(field.Name, nil), nil
	case entity.FieldTypeVarChar:
		return column.NewColumnVarChar(field.Name, nil), nil
	case entity.FieldTypeSparseVector:
		capacity, err := field.GetDim()
		if err != nil || capacity < 1 || capacity > sparseMaxCapacity {
			return nil, fmt.Errorf("%w: sparse field capacity", ErrInvalidArgument)
		}
		return column.NewColumnSparseVectors(field.Name, nil), nil
	case entity.FieldTypeBinaryVector:
		dim, err := field.GetDim()
		if err != nil || dim < 8 || dim > maxBinaryVectorDimension || !validBinaryVectorDimension(int(dim)) {
			return nil, fmt.Errorf("%w: binary vector dimension", ErrInvalidArgument)
		}
		return column.NewColumnBinaryVector(field.Name, int(dim), nil), nil
	case entity.FieldTypeFloatVector:
		dim, _ := field.GetDim()
		return column.NewColumnFloatVector(field.Name, int(dim), nil), nil
	case entity.FieldTypeFloat16Vector, entity.FieldTypeBFloat16Vector:
		dim, err := field.GetDim()
		if err != nil || dim < 1 || dim > 16000 {
			return nil, fmt.Errorf("%w: low precision vector dimension", ErrInvalidArgument)
		}
		if field.DataType == entity.FieldTypeFloat16Vector {
			return column.NewColumnFloat16Vector(field.Name, int(dim), nil), nil
		}
		return column.NewColumnBFloat16Vector(field.Name, int(dim), nil), nil
	default:
		return nil, ErrUnsupported
	}
}
func parseCell(field *entity.Field, text string) (any, error) {
	switch field.DataType {
	case entity.FieldTypeJSON:
		return []byte(text), nil
	case entity.FieldTypeArray:
		return parseArray(field, text)
	case entity.FieldTypeBool:
		return strconv.ParseBool(text)
	case entity.FieldTypeInt8:
		v, e := strconv.ParseInt(text, 10, 8)
		return int8(v), e
	case entity.FieldTypeInt16:
		v, e := strconv.ParseInt(text, 10, 16)
		return int16(v), e
	case entity.FieldTypeInt32:
		v, e := strconv.ParseInt(text, 10, 32)
		return int32(v), e
	case entity.FieldTypeInt64:
		return strconv.ParseInt(text, 10, 64)
	case entity.FieldTypeFloat:
		b, e := hex.DecodeString(text)
		if e != nil || len(b) != 4 {
			return nil, fmt.Errorf("invalid FLOAT result encoding")
		}
		return math.Float32frombits(binary.BigEndian.Uint32(b)), nil
	case entity.FieldTypeDouble:
		b, e := hex.DecodeString(text)
		if e != nil || len(b) != 8 {
			return nil, fmt.Errorf("invalid DOUBLE result encoding")
		}
		return math.Float64frombits(binary.BigEndian.Uint64(b)), nil
	case entity.FieldTypeVarChar:
		return text, nil
	case entity.FieldTypeSparseVector:
		capacity, err := field.GetDim()
		if err != nil || capacity < 1 || capacity > sparseMaxCapacity {
			return nil, fmt.Errorf("%w: sparse field capacity", ErrInvalidArgument)
		}
		return parseSparseVector(text, int(capacity))
	case entity.FieldTypeBinaryVector:
		dim, err := field.GetDim()
		if err != nil || dim < 8 || dim > maxBinaryVectorDimension {
			return nil, fmt.Errorf("%w: binary vector dimension", ErrInvalidArgument)
		}
		return parseBinaryVector(text, int(dim))
	case entity.FieldTypeFloatVector:
		dim, _ := field.GetDim()
		return parseVector(text, int(dim))
	case entity.FieldTypeFloat16Vector, entity.FieldTypeBFloat16Vector:
		dim, err := field.GetDim()
		if err != nil || dim < 1 || dim > 16000 {
			return nil, fmt.Errorf("%w: low precision vector dimension", ErrInvalidArgument)
		}
		values, err := parseVector(text, int(dim))
		if err != nil {
			return nil, fmt.Errorf("%w: low precision vector result", ErrInvalidArgument)
		}
		return restoreLowPrecisionVector(field.DataType, values, int(dim))
	default:
		return nil, ErrUnsupported
	}
}
func scanColumns(rows *sql.Rows, fields []*entity.Field) ([]column.Column, error) {
	return scanColumnsWithSnapshotBudget(rows, fields, nil)
}

func scanColumnsWithSnapshotBudget(rows *sql.Rows, fields []*entity.Field, budget *iteratorSnapshotBudget) ([]column.Column, error) {
	builders, err := resultBuilders(fields)
	if err != nil {
		return nil, err
	}
	for rows.Next() {
		values := make([]sql.NullString, len(fields))
		targets := make([]any, len(fields))
		for i := range values {
			targets[i] = &values[i]
		}
		if err = rows.Scan(targets...); err != nil {
			return nil, err
		}
		if err = budget.reserve(values); err != nil {
			return nil, err
		}
		for i, field := range fields {
			var value any
			if values[i].Valid {
				value, err = parseCell(field, values[i].String)
				if err != nil {
					return nil, err
				}
			}
			if err = builders[i].append(value, values[i].Valid); err != nil {
				return nil, err
			}
		}
	}
	if err = rows.Err(); err != nil {
		return nil, err
	}
	return finishColumns(builders)
}

func emptyColumn(field *entity.Field) (column.Column, error) {
	col, err := emptyBaseColumn(field)
	if err != nil {
		return nil, err
	}
	if field.Nullable {
		setter, ok := col.(interface{ SetNullable(bool) })
		if !ok {
			return nil, ErrUnsupported
		}
		setter.SetNullable(true)
	}
	return col, nil
}

// scanStringRows owns the single-column result and preserves partial results on error.
func scanStringRows(rows *sql.Rows) ([]string, error) {
	defer rows.Close()
	result := []string{}
	for rows.Next() {
		var value string
		if err := rows.Scan(&value); err != nil {
			return result, err
		}
		result = append(result, value)
	}
	return result, rows.Err()
}
