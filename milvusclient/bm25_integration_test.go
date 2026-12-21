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
	"math"
	"reflect"
	"testing"

	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/index"
)

func TestBM25SQLPublicFunctionInsertReadAndTextSearch(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "bm25_public_lifecycle"
	function := entity.NewFunction().WithName("text_bm25").WithType(entity.FunctionTypeBM25).WithInputFields("text").WithOutputFields("sparse")
	schema := entity.NewSchema().WithName(name).
		WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).
		WithField(entity.NewField().WithName("text").WithDataType(entity.FieldTypeVarChar).WithMaxLength(1024).WithEnableAnalyzer(true)).
		WithField(entity.NewField().WithName("sparse").WithDataType(entity.FieldTypeSparseVector)).WithFunction(function)
	require.NoError(t, c.CreateCollection(ctx, NewCreateCollectionOption(name, schema)))
	fastCreateCleanup(t, c, name)
	if _, err := c.Insert(ctx, NewColumnBasedInsertOption(name,
		column.NewColumnInt64("id", []int64{1, 2, 3}),
		column.NewColumnVarChar("text", []string{"database vector search", "database transaction", "unrelated text"}))); err != nil {
		t.Fatal(err)
	}
	createIndexAndLoad(t, c, name, "sparse", index.NewSparseInvertedIndex(entity.BM25, 0))
	rows, err := c.Query(ctx, NewQueryOption(name).WithOutputFields("*"))
	require.Falsef(t, err != nil || rows.Len() != 3 || rows.GetColumn("sparse") != nil || rows.GetColumn("text") == nil, "%v %v", rows, err)
	result, err := c.Search(ctx, NewSearchOption(name, 3, []entity.Vector{entity.Text("database"), entity.Text("absent"), entity.Text("transaction")}).WithANNSField("sparse").WithOutputFields("id", "text"))
	require.Falsef(t, err != nil || len(result) != 3, "%v %v", result, err)
	for q, want := range [][]int64{{2, 1}, {}, {2}} {
		ids, ok := result[q].IDs.(*column.ColumnInt64)
		if !ok || ids.Len() != len(want) || (len(want) > 0 && !reflect.DeepEqual(ids.Data(), want)) || result[q].ResultCount != len(want) {
			t.Fatal(q, result[q], want)
		}
	}
	for q, expected := range [][]float32{{.49917632, .4208172}, {}, {1.0417084}} {
		for i, score := range expected {
			if math.Abs(float64(result[q].Scores[i]-score)) > 2e-5 {
				t.Fatal(q, result[q].Scores, expected)
			}
		}
	}
}
