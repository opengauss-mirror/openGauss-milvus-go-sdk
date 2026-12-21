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
	"bytes"
	"context"
	"errors"
	"github.com/stretchr/testify/require"
	"reflect"
	"testing"

	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/index"
)

func sparseSQLTestSchema(capacity int64) *entity.Schema {
	vector := entity.NewField().WithName("v").WithDataType(entity.FieldTypeSparseVector).WithNullable(true)
	if capacity != 0 {
		vector.WithDim(capacity)
	}
	return entity.NewSchema().WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).WithField(entity.NewField().WithName("label").WithDataType(entity.FieldTypeVarChar).WithMaxLength(64)).WithField(vector)
}
func createSparseSQLTestCollection(t *testing.T, c *Client, name string, capacity int64) {
	t.Helper()
	ctx := context.Background()
	require.NoError(t, c.CreateCollection(ctx, NewCreateCollectionOption(name, sparseSQLTestSchema(capacity))))
	t.Cleanup(func() {
		if err := c.DropCollection(context.Background(), NewDropCollectionOption(name)); err != nil {
			t.Error(err)
		}
	})
	createIndexAndLoad(t, c, name, "v", index.NewSparseInvertedIndex(entity.IP, 0))
}
func sparseSQLEmbedding(t *testing.T, positions []uint32, values []float32) entity.SparseEmbedding {
	t.Helper()
	embedding, err := entity.NewSliceSparseEmbedding(positions, values)
	require.NoError(t, err)
	return embedding
}
func assertSparseSQLRow(t *testing.T, c *Client, name string, id int64, want entity.SparseEmbedding) {
	t.Helper()
	row, err := c.Get(context.Background(), NewQueryOption(name).WithIDs(column.NewColumnInt64("id", []int64{id})).WithOutputFields("v"))
	require.Falsef(t, err != nil || row.Len() != 1, "%v %v %v", id, row, err)
	col, ok := row.GetColumn("v").(*column.ColumnSparseFloatVector)
	if !ok || !col.Nullable() {
		t.Fatalf("expected nullable official Sparse column, got %T", row.GetColumn("v"))
	}
	null, err := col.IsNull(0)
	require.Falsef(t, err != nil || null != (want == nil), "%v %v %v", id, null, err)
	if want != nil {
		value, err := col.Get(0)
		require.NoError(t, err)
		got, ok := value.(entity.SparseEmbedding)
		require.Falsef(t, !ok || got == nil || !bytes.Equal(got.Serialize(), want.Serialize()), "%v %v", id, value)
	}
}
func sparseSQLMixedOption(t *testing.T, name string, ids []int64, labels []string, values []entity.SparseEmbedding, valid []bool) InsertOption {
	t.Helper()
	vectors, err := column.NewNullableColumnSparseFloatVector("v", values, valid)
	require.NoError(t, err)
	return NewColumnBasedInsertOption(name, column.NewColumnInt64("id", ids), column.NewColumnVarChar("label", labels), vectors)
}
func TestSparseSQLDefaultCapacityRoundtripNullAndEmpty(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "sparse_default_capacity"
	createSparseSQLTestCollection(t, c, name, 0)
	edge := sparseSQLEmbedding(t, []uint32{999999999}, []float32{0.5})
	empty := sparseSQLEmbedding(t, nil, nil)
	inserted, err := c.Insert(ctx, sparseSQLMixedOption(t, name, []int64{1, 2, 3}, []string{"edge", "empty", "null"}, []entity.SparseEmbedding{edge, empty}, []bool{true, true, false}))
	require.Falsef(t, err != nil || inserted.InsertCount != 3, "%v %v", inserted, err)
	described, err := c.DescribeCollection(ctx, NewDescribeCollectionOption(name))
	require.NoError(t, err)
	field := schemaField(described.Schema, "v")
	capacity, err := field.GetDim()
	require.Falsef(t, err != nil || capacity != 1000000000 || field.DataType != entity.FieldTypeSparseVector || !field.Nullable, "%v %v", field, err)
	assertSparseSQLRow(t, c, name, 1, edge)
	assertSparseSQLRow(t, c, name, 2, empty)
	assertSparseSQLRow(t, c, name, 3, nil)
	rows, err := c.Query(ctx, NewQueryOption(name).WithOutputFields("v"))
	require.Falsef(t, err != nil || rows.Len() != 3 || rows.GetColumn("v").Type() != entity.FieldTypeSparseVector, "%v %v", rows, err)
	noRows, err := c.Query(ctx, NewQueryOption(name).WithFilter("id < 0").WithOutputFields("v"))
	require.Falsef(t, err != nil || noRows.Len() != 0 || noRows.GetColumn("v").Type() != entity.FieldTypeSparseVector, "%v %v", noRows, err)
}
func TestSparseSQLExplicitCapacityAndInvalidZeroCoordinateRollback(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "sparse_explicit_capacity"
	createSparseSQLTestCollection(t, c, name, 3)
	edge := sparseSQLEmbedding(t, []uint32{2}, []float32{1})
	invalid := sparseSQLEmbedding(t, []uint32{3}, []float32{0})
	if _, err := c.Insert(ctx, sparseSQLMixedOption(t, name, []int64{1}, []string{"edge"}, []entity.SparseEmbedding{edge}, []bool{true})); err != nil {
		t.Fatal(err)
	}
	_, err := c.Insert(ctx, sparseSQLMixedOption(t, name, []int64{2, 3}, []string{"rollback valid", "bad zero coordinate"}, []entity.SparseEmbedding{edge, invalid}, []bool{true, true}))
	require.Falsef(t, !errors.Is(err, ErrInvalidArgument), "%v %v", "invalid zero coordinate accepted", err)
	stats, err := c.GetCollectionStats(ctx, NewGetCollectionStatsOption(name))
	require.Falsef(t, err != nil || stats["row_count"] != "1", "%v %v %v", "failed sparse batch changed physical rows", stats, err)
	assertSparseSQLRow(t, c, name, 1, edge)
}
func sparseSQLUpsert(t *testing.T, c *Client, option UpsertOption) UpsertResult {
	t.Helper()
	// nullable Sparse 结果再造 FieldData 会触发上游 expanded NULL 的 Dim 访问；
	// 将 panic 记录为失败，要求产品返回完整结果。此测试不绕过真实 Upsert 路径。
	defer func() {
		if p := recover(); p != nil {
			t.Fatalf("nullable Sparse Upsert panicked while rebuilding FieldData: %v", p)
		}
	}()
	result, err := c.Upsert(context.Background(), option)
	require.NoError(t, err)
	return result
}
func TestSparseSQLPartialUpsertPreservesNullAndEmpty(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "sparse_partial_nullable"
	createSparseSQLTestCollection(t, c, name, 3)
	populated := sparseSQLEmbedding(t, []uint32{0, 2}, []float32{1, 0.5})
	empty := sparseSQLEmbedding(t, nil, nil)
	if _, err := c.Insert(ctx, sparseSQLMixedOption(t, name, []int64{1, 2, 3}, []string{"populated", "empty", "null"}, []entity.SparseEmbedding{populated, empty}, []bool{true, true, false})); err != nil {
		t.Fatal(err)
	}
	result := sparseSQLUpsert(t, c, NewColumnBasedInsertOption(name, column.NewColumnInt64("id", []int64{1, 2, 3}), column.NewColumnVarChar("label", []string{"updated1", "updated2", "updated3"})).WithPartialUpdate(true))
	require.Falsef(t, result.UpsertCount != 3, "%v", result)
	assertSparseSQLRow(t, c, name, 1, populated)
	assertSparseSQLRow(t, c, name, 2, empty)
	assertSparseSQLRow(t, c, name, 3, nil)
}
func TestSparseSQLFullUpsertReplacesNullAndEmpty(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "sparse_full_nullable"
	createSparseSQLTestCollection(t, c, name, 3)
	populated := sparseSQLEmbedding(t, []uint32{0, 2}, []float32{1, 0.5})
	replacement := sparseSQLEmbedding(t, []uint32{1}, []float32{2})
	empty := sparseSQLEmbedding(t, nil, nil)
	if _, err := c.Insert(ctx, sparseSQLMixedOption(t, name, []int64{1, 2, 3}, []string{"populated", "empty", "null"}, []entity.SparseEmbedding{populated, empty}, []bool{true, true, false})); err != nil {
		t.Fatal(err)
	}
	vectors, err := column.NewNullableColumnSparseFloatVector("v", []entity.SparseEmbedding{empty, replacement}, []bool{false, true, true})
	require.NoError(t, err)
	result := sparseSQLUpsert(t, c, NewColumnBasedInsertOption(name, column.NewColumnInt64("id", []int64{1, 2, 3}), column.NewColumnVarChar("label", []string{"now null", "still empty", "now nonempty"}), vectors))
	require.Falsef(t, result.UpsertCount != 3, "%v", result)
	assertSparseSQLRow(t, c, name, 1, nil)
	assertSparseSQLRow(t, c, name, 2, empty)
	assertSparseSQLRow(t, c, name, 3, replacement)
}

func TestSparseSQLEmptyQueryScoresNonNullVectorsZero(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "sparse_empty_query"
	createSparseSQLTestCollection(t, c, name, 3)
	populated := sparseSQLEmbedding(t, []uint32{0}, []float32{1})
	empty := sparseSQLEmbedding(t, nil, nil)
	if _, err := c.Insert(ctx, sparseSQLMixedOption(t, name, []int64{1, 2, 3}, []string{"populated", "empty", "null"}, []entity.SparseEmbedding{populated, empty}, []bool{true, true, false})); err != nil {
		t.Fatal(err)
	}
	hits, err := c.Search(ctx, NewSearchOption(name, 3, []entity.Vector{empty}).WithANNSField("v").WithOutputFields("v"))
	require.Falsef(t, err != nil || len(hits) != 1, "%v %v", hits, err)
	advancedSQLHits(t, hits[0], []int64{2, 1}, []float32{0, 0})
}

func TestSparseSQLSignedWeightsRoundTripAndScoreWithIP(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "sparse_signed_weights"
	createSparseSQLTestCollection(t, c, name, 9)
	signed := sparseSQLEmbedding(t, []uint32{7, 8}, []float32{-1, 2})
	negativeIP := sparseSQLEmbedding(t, []uint32{7, 8}, []float32{-2, 1})
	zeroIP := sparseSQLEmbedding(t, []uint32{7, 8}, []float32{-1, 1})
	if _, err := c.Insert(ctx, sparseSQLMixedOption(t, name, []int64{1, 2, 3}, []string{"positive", "negative", "zero"},
		[]entity.SparseEmbedding{signed, negativeIP, zeroIP}, []bool{true, true, true})); err != nil {
		t.Fatal(err)
	}
	assertSparseSQLRow(t, c, name, 1, signed)
	query := sparseSQLEmbedding(t, []uint32{7, 8}, []float32{1, 1})
	hits, err := c.Search(ctx, NewSearchOption(name, 3, []entity.Vector{query, signed}).WithANNSField("v"))
	require.Falsef(t, err != nil || len(hits) != 2, "%v %v", hits, err)
	for i, want := range []struct {
		ids    []int64
		scores []float32
	}{{[]int64{1, 3, 2}, []float32{1, 0, -1}}, {[]int64{1, 2, 3}, []float32{5, 4, 3}}} {
		ids, ok := hits[i].IDs.(*column.ColumnInt64)
		if !ok || !reflect.DeepEqual(ids.Data(), want.ids) || !reflect.DeepEqual(hits[i].Scores, want.scores) {
			t.Fatal(i, hits[i], want)
		}
	}
	paged, err := c.Search(ctx, NewSearchOption(name, 2, []entity.Vector{query}).WithANNSField("v").WithOffset(1))
	require.Falsef(t, err != nil || len(paged) != 1, "%v %v", paged, err)
	advancedSQLHits(t, paged[0], []int64{3, 2}, []float32{0, -1})
	hybrid, err := c.HybridSearch(ctx, NewHybridSearchOption(name, 3, NewAnnRequest("v", 3, query)).WithReranker(NewRRFReranker()))
	require.Falsef(t, err != nil || len(hybrid) != 1, "%v %v", hybrid, err)
	advancedSQLHits(t, hybrid[0], []int64{1, 3, 2}, []float32{1.0 / 61, 1.0 / 62, 1.0 / 63})
	iter := siterSQLNew(t, c, NewSearchIteratorOption(name, query).WithANNSField("v").WithBatchSize(1).WithIteratorLimit(3))
	ids, sizes := siterSQLDrain(t, iter)
	require.Falsef(t, !reflect.DeepEqual(ids, []int64{1, 3, 2}) || !reflect.DeepEqual(sizes, []int{1, 1, 1}), "%v %v", ids, sizes)
}

func TestSparseSQLNonoverlapQueryReturnsZeroScoreCandidates(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "sparse_nonoverlap_query"
	createSparseSQLTestCollection(t, c, name, 3)
	populated := sparseSQLEmbedding(t, []uint32{0}, []float32{1})
	empty := sparseSQLEmbedding(t, nil, nil)
	if _, err := c.Insert(ctx, sparseSQLMixedOption(t, name, []int64{1, 2}, []string{"populated", "empty"}, []entity.SparseEmbedding{populated, empty}, []bool{true, true})); err != nil {
		t.Fatal(err)
	}
	query := sparseSQLEmbedding(t, []uint32{2}, []float32{1})
	hits, err := c.Search(ctx, NewSearchOption(name, 3, []entity.Vector{query}).WithANNSField("v").WithOutputFields("v"))
	require.Falsef(t, err != nil || len(hits) != 1, "%v %v", hits, err)
	advancedSQLHits(t, hits[0], []int64{2, 1}, []float32{0, 0})
	hits, err = c.Search(ctx, NewSearchOption(name, 3, []entity.Vector{populated}).WithANNSField("v").WithOutputFields("v"))
	require.Falsef(t, err != nil || len(hits) != 1, "%v %v", hits, err)
	advancedSQLHits(t, hits[0], []int64{1, 2}, []float32{1, 0})
}
