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
	"errors"
	"github.com/stretchr/testify/require"
	"reflect"
	"testing"

	"github.com/milvus-io/milvus/client/v3/column"
)

func TestResultRowExpandsDynamicFields(t *testing.T) {
	raw := column.NewColumnJSONBytes("$meta", [][]byte{
		[]byte(`{"tag":"draft","note":null,"number":9007199254740993}`),
		[]byte(`{"tag":"ready"}`),
	}).WithIsDynamic(true)
	ids := column.NewColumnInt64("id", []int64{11, 12})
	for _, test := range []struct {
		name   string
		fields []column.Column
		rows   []map[string]any
	}{
		{
			name:   "wildcard",
			fields: []column.Column{ids, raw},
			rows: []map[string]any{
				{"id": int64(11), "tag": "draft", "note": nil, "number": json.Number("9007199254740993")},
				{"id": int64(12), "tag": "ready"},
			},
		},
		{
			name:   "explicit and result IDs",
			fields: []column.Column{column.NewColumnDynamic(raw, "note")},
			rows: []map[string]any{
				{"id": int64(11), "note": nil},
				{"id": int64(12)},
			},
		},
	} {
		t.Run(test.name, func(t *testing.T) {
			result := resultSet(test.fields)
			result.IDs = ids
			for index, expected := range test.rows {
				row, err := result.Row(index)
				require.Falsef(t, err != nil || !reflect.DeepEqual(row, expected), "row %d: %#v, error %v, want %#v", index, row, err, expected)
			}
			if _, err := result.Row(2); !errors.Is(err, ErrInvalidArgument) {
				t.Fatalf("invalid row index: %v", err)
			}
		})
	}
}
