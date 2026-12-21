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
	"errors"
	"github.com/stretchr/testify/require"
	"reflect"
	"testing"

	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/index"
)

func TestBM25SQLOrdinarySparseCapacityPersistsAndFieldsRemainManageable(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "bm25_ordinary_sparse"
	schema, _, _, _ := bm25MutationSchema(name, false, false)
	schema.WithField(entity.NewField().WithName("ordinary_sparse").WithDataType(entity.FieldTypeSparseVector))
	require.NoError(t, c.CreateCollection(ctx, NewCreateCollectionOption(name, schema)))
	fastCreateCleanup(t, c, name)
	description, err := c.DescribeCollection(ctx, NewDescribeCollectionOption(name))
	require.NoError(t, err)
	dim, err := schemaField(description.Schema, "ordinary_sparse").GetDim()
	require.Falsef(t, err != nil || dim != sparseMaxCapacity, "%v %v %v", "ordinary sparse capacity was not persisted", dim, err)
	added := entity.NewField().WithName("label").WithDataType(entity.FieldTypeVarChar).WithMaxLength(32).WithNullable(true)
	err = c.AddCollectionField(ctx, NewAddCollectionFieldOption(name, added))
	require.NoError(t, err)
	err = c.AlterCollectionFieldProperty(ctx, NewAlterCollectionFieldPropertiesOption(name, "label").WithProperty("max_length", 64))
	require.NoError(t, err)
	err = c.DropCollectionField(ctx, NewDropCollectionFieldOption(name, "label"))
	require.NoError(t, err)
	embedding, err := entity.NewSliceSparseEmbedding([]uint32{2}, []float32{1})
	require.NoError(t, err)
	if _, err = c.Insert(ctx, NewColumnBasedInsertOption(name, column.NewColumnInt64("id", []int64{1}), column.NewColumnVarChar("text", []string{"database"}), column.NewColumnSparseVectors("ordinary_sparse", []entity.SparseEmbedding{embedding}))); err != nil {
		t.Fatal(err)
	}
	for _, field := range []string{"sparse", "ordinary_sparse"} {
		metric := entity.IP
		if field == "sparse" {
			metric = entity.BM25
		}
		task, err := c.CreateIndex(ctx, NewCreateIndexOption(name, field, index.NewSparseInvertedIndex(metric, 0)))
		require.NoError(t, err)
		err = task.Await(ctx)
		require.NoError(t, err)
	}
	task, err := c.LoadCollection(ctx, NewLoadCollectionOption(name))
	require.NoError(t, err)
	err = task.Await(ctx)
	require.NoError(t, err)
	for _, search := range []struct {
		field  string
		vector entity.Vector
	}{{"sparse", entity.Text("database")}, {"ordinary_sparse", embedding}} {
		result, err := c.Search(ctx, NewSearchOption(name, 1, []entity.Vector{search.vector}).WithANNSField(search.field))
		if err != nil || len(result) != 1 || result[0].Len() != 1 {
			t.Fatal(search.field, result, err)
		}
	}
}

func TestBM25SQLSearchUsesOnlyLoadedPartitionsWithCollectionScores(t *testing.T) {
	c := integrationClient(t)
	f := bm25MutationNew(t, c, false, false)
	ctx := context.Background()
	require.NoError(t, c.CreatePartition(ctx, NewCreatePartitionOption(f.name, "p1")))
	f.insert(t, []int64{1}, []string{"database vector search"}, "")
	f.insert(t, []int64{2}, []string{"database transaction"}, "p1")
	f.insert(t, []int64{3, 4, 5}, []string{"amber", "quartz", "saffron"}, "")
	f.indexAndLoad(t)
	option := func(partitions ...string) SearchOption {
		return NewSearchOption(f.name, 3, []entity.Vector{entity.Text("database")}).
			WithANNSField(f.generated).WithPartitions(partitions...)
	}
	all, err := c.Search(ctx, option())
	require.Falsef(t, err != nil || len(all) != 1 || all[0].ResultCount != 2, "%v %v", all, err)
	var partitionScore float32
	for i := 0; i < all[0].ResultCount; i++ {
		id, err := all[0].IDs.GetAsInt64(i)
		require.NoError(t, err)
		if id == 2 {
			partitionScore = all[0].Scores[i]
		}
	}
	require.Falsef(t, partitionScore <= 0, "%v", all)
	before := f.snapshot(t)
	assertP1 := func(option SearchOption) {
		t.Helper()
		result, err := c.Search(ctx, option)
		require.Falsef(t, err != nil || len(result) != 1 || result[0].ResultCount != 1, "%v %v", result, err)
		id, err := result[0].IDs.GetAsInt64(0)
		if err != nil || id != 2 || result[0].Scores[0] != partitionScore {
			t.Fatal(id, result[0].Scores, partitionScore, err)
		}
	}
	assertP1(option("p1"))
	err = c.ReleasePartitions(ctx, NewReleasePartitionsOptions(f.name, "_default"))
	require.NoError(t, err)
	assertP1(option())
	assertP1(option("p1"))
	for _, test := range []struct {
		partition string
		want      error
	}{{"_default", ErrInvalidArgument}, {"unknown", ErrNotFound}} {
		result, err := c.Search(ctx, option("p1", test.partition))
		if !errors.Is(err, test.want) || result != nil {
			t.Fatal(test.partition, result, err)
		}
	}
	if after := f.snapshot(t); !reflect.DeepEqual(before, after) {
		t.Fatal("partition searches changed source data or BM25 storage")
	}
}
