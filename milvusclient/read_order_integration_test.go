//go:build integration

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
	"github.com/stretchr/testify/require"
	"reflect"
	"testing"

	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/index"
)

// Projection casts INT64 to text for decoding. Pagination must still order by
// the source INT64 column, rather than the projected text alias.
func TestQuerySQLOrdersNumericPrimaryKeyBeforeTextProjection(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "query_numeric_order"
	schema := entity.NewSchema().WithName(name).
		WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).
		WithField(entity.NewField().WithName("vector").WithDataType(entity.FieldTypeFloatVector).WithDim(1))
	require.NoError(t, c.CreateCollection(ctx, NewCreateCollectionOption(name, schema)))
	fastCreateCleanup(t, c, name)
	if _, err := c.Insert(ctx, NewColumnBasedInsertOption(name,
		column.NewColumnInt64("id", []int64{11, 2, 10, 1}),
		column.NewColumnFloatVector("vector", 1, [][]float32{{11}, {2}, {10}, {1}}))); err != nil {
		t.Fatal(err)
	}
	createIndexAndLoad(t, c, name, "vector", index.NewFlatIndex(entity.L2))
	for _, test := range []struct {
		name          string
		limit, offset int
		want          []int64
	}{{"all", 4, 0, []int64{1, 2, 10, 11}}, {"offset", 2, 1, []int64{2, 10}}} {
		t.Run(test.name, func(t *testing.T) {
			result, err := c.Query(ctx, NewQueryOption(name).WithFilter("id >= 1").WithOutputFields("id").WithLimit(test.limit).WithOffset(test.offset))
			require.NoError(t, err)
			ids, ok := result.GetColumn("id").(*column.ColumnInt64)
			if !ok || !reflect.DeepEqual(ids.Data(), test.want) {
				t.Fatalf("numeric pagination: got %v, want %v", ids, test.want)
			}
		})
	}
}
