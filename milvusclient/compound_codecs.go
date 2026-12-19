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
	"encoding/json"
	"fmt"
	"reflect"
	"strconv"

	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/row"
)

func encodeArray(field *entity.Field, value any) (any, error) {
	v := reflect.ValueOf(value)
	if v.Kind() != reflect.Slice {
		return nil, fmt.Errorf("%w: array value", ErrInvalidArgument)
	}
	capacity, _ := strconv.Atoi(field.TypeParams["max_capacity"])
	if v.Len() > capacity {
		return nil, fmt.Errorf("%w: array capacity", ErrInvalidArgument)
	}
	if v.Len() == 0 {
		return "[]", nil
	}
	scalar := entity.NewField().WithDataType(field.ElementType)
	scalar.TypeParams = field.TypeParams
	for i := 0; i < v.Len(); i++ {
		if _, err := encodeValue(scalar, v.Index(i).Interface()); err != nil {
			return nil, err
		}
	}
	data, err := json.Marshal(value)
	if err != nil {
		return nil, fmt.Errorf("%w: array encoding", ErrInvalidArgument)
	}
	return string(data), nil
}
func parseArray(field *entity.Field, text string) (any, error) {
	var target any
	switch field.ElementType {
	case entity.FieldTypeBool:
		target = new([]bool)
	case entity.FieldTypeInt8:
		target = new([]int8)
	case entity.FieldTypeInt16:
		target = new([]int16)
	case entity.FieldTypeInt32:
		target = new([]int32)
	case entity.FieldTypeInt64:
		target = new([]int64)
	case entity.FieldTypeFloat:
		target = new([]float32)
	case entity.FieldTypeDouble:
		target = new([]float64)
	case entity.FieldTypeVarChar:
		target = new([]string)
	default:
		return nil, ErrUnsupported
	}
	if err := json.Unmarshal([]byte(text), target); err != nil {
		return nil, err
	}
	return reflect.ValueOf(target).Elem().Interface(), nil
}
func emptyArrayColumn(field *entity.Field) (column.Column, error) {
	col := row.NewArrayColumn(field)
	if col == nil {
		return nil, ErrUnsupported
	}
	return col, nil
}
