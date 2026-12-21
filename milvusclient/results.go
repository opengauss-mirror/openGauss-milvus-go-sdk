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
	"bytes"
	"encoding/json"
	"fmt"

	"github.com/milvus-io/milvus/client/v3/column"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
)

// ResultSet keeps official fields and implements decoding without private SDK state.
type ResultSet struct{ official.ResultSet }
type DataSet = official.DataSet
type InsertResult = official.InsertResult

func (r *ResultSet) Unmarshal(receiver any) error {
	if r.Err != nil {
		return r.Err
	}
	data := append(official.DataSet(nil), r.Fields...)
	if r.IDs != nil && r.GetColumn(r.IDs.Name()) == nil {
		data = append(data, r.IDs)
	}
	return data.Unmarshal(receiver)
}

// Row returns the projected values for a result row. It expands the $meta
// projection into top-level keys, preserves explicit nulls, and leaves missing
// dynamic keys absent. The official column-oriented result is still available.
func (r ResultSet) Row(index int) (map[string]any, error) {
	if r.Err != nil {
		return nil, r.Err
	}
	if index < 0 || index >= r.Len() {
		return nil, fmt.Errorf("%w: result row index", ErrInvalidArgument)
	}
	values := make(map[string]any, len(r.Fields)+1)
	var wildcard map[string]any
	for _, field := range r.Fields {
		name := field.Name()
		if data, ok := field.(*column.ColumnDynamic); ok {
			dynamic, err := dynamicRow(data.ColumnJSONBytes, index)
			if err != nil {
				return nil, err
			}
			if value, exists := dynamic[name]; exists {
				values[name] = value
			}
			continue
		}
		if data, ok := field.(*column.ColumnJSONBytes); ok && name == "$meta" {
			var err error
			wildcard, err = dynamicRow(data, index)
			if err != nil {
				return nil, err
			}
			continue
		}
		null, err := field.IsNull(index)
		if err != nil {
			return nil, err
		}
		if null {
			values[name] = nil
			continue
		}
		values[name], err = field.Get(index)
		if err != nil {
			return nil, err
		}
	}
	if r.IDs != nil {
		name := r.IDs.Name()
		if _, projected := values[name]; !projected {
			id, err := r.IDs.Get(index)
			if err != nil {
				return nil, err
			}
			values[name] = id
		}
	}
	for name, value := range wildcard {
		if _, projected := values[name]; !projected {
			values[name] = value
		}
	}
	return values, nil
}

func dynamicRow(data *column.ColumnJSONBytes, index int) (map[string]any, error) {
	raw, err := data.Value(index)
	if err != nil {
		return nil, err
	}
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.UseNumber()
	var object map[string]any
	if err = decoder.Decode(&object); err != nil || object == nil {
		return nil, fmt.Errorf("%w: invalid dynamic result object", ErrConflict)
	}
	return object, nil
}

func (r ResultSet) Slice(start, end int) ResultSet {
	return ResultSet{ResultSet: r.ResultSet.Slice(start, end)}
}
func resultSet(columns []column.Column) ResultSet {
	result := ResultSet{ResultSet: official.ResultSet{Fields: official.DataSet(columns)}}
	if len(columns) > 0 {
		result.ResultCount = columns[0].Len()
	}
	return result
}
