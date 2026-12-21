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
	"fmt"
	"github.com/stretchr/testify/require"
	"math"
	"reflect"
	"testing"
	"time"

	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/index"
)

// These are SQL candidate-contract tests. Native NULL/tie/duplicate-PK group
// semantics still need paired probes. Grouped SQL ranks all eligible rows;
// an ANN definition does not make this grouped route an ANN acceleration test.
type advancedSQLRow struct {
	id       int64
	category any
	label    string
	vector   entity.Vector
}

func advancedSQLCollection(t *testing.T, c *Client, name string, vectorKind, groupKind entity.FieldType, definition index.Index) {
	t.Helper()
	dimension := int64(2)
	if vectorKind == entity.FieldTypeBinaryVector {
		dimension = 8
	}
	if vectorKind == entity.FieldTypeSparseVector {
		dimension = 3
	}
	schema := entity.NewSchema().WithName(name).
		WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).
		WithField(entity.NewField().WithName("category").WithDataType(groupKind).WithNullable(true)).
		WithField(entity.NewField().WithName("label").WithDataType(entity.FieldTypeVarChar).WithMaxLength(32)).
		WithField(entity.NewField().WithName("vector").WithDataType(vectorKind).WithDim(dimension))
	if groupKind == entity.FieldTypeVarChar {
		schema.Fields[1].WithMaxLength(32)
	}
	require.NoError(t, c.CreateCollection(context.Background(), NewCreateCollectionOption(name, schema)))
	cleanupSQLCollection(t, c, name, 30*time.Second)
	if definition != nil {
		advancedSQLIndex(t, c, name, definition)
	}
}
func advancedSQLIndex(t *testing.T, c *Client, name string, definition index.Index) {
	t.Helper()
	task, err := c.CreateIndex(context.Background(), NewCreateIndexOption(name, "vector", definition).WithIndexName("nearest"))
	require.NoError(t, err)
	err = task.Await(context.Background())
	require.NoError(t, err)
}
func advancedSQLInsert(t *testing.T, c *Client, name, partition string, vectorKind, groupKind entity.FieldType, rows []advancedSQLRow) {
	t.Helper()
	ids := make([]int64, 0, len(rows))
	labels := make([]string, 0, len(rows))
	valid := make([]bool, 0, len(rows))
	stringsData := []string{}
	integers := []int32{}
	booleans := []bool{}
	dense := [][]float32{}
	binary := [][]byte{}
	sparse := []entity.SparseEmbedding{}
	for _, row := range rows {
		ids = append(ids, row.id)
		labels = append(labels, row.label)
		valid = append(valid, row.category != nil)
		if row.category != nil {
			switch groupKind {
			case entity.FieldTypeVarChar:
				stringsData = append(stringsData, row.category.(string))
			case entity.FieldTypeInt32:
				integers = append(integers, row.category.(int32))
			case entity.FieldTypeBool:
				booleans = append(booleans, row.category.(bool))
			default:
				t.Fatal(groupKind)
			}
		}
		switch vectorKind {
		case entity.FieldTypeFloatVector:
			dense = append(dense, []float32(row.vector.(entity.FloatVector)))
		case entity.FieldTypeBinaryVector:
			binary = append(binary, []byte(row.vector.(entity.BinaryVector)))
		case entity.FieldTypeSparseVector:
			sparse = append(sparse, row.vector.(entity.SparseEmbedding))
		default:
			t.Fatal(vectorKind)
		}
	}
	var groups column.Column
	var err error
	switch groupKind {
	case entity.FieldTypeVarChar:
		groups, err = column.NewNullableColumnVarChar("category", stringsData, valid)
	case entity.FieldTypeInt32:
		groups, err = column.NewNullableColumnInt32("category", integers, valid)
	case entity.FieldTypeBool:
		groups, err = column.NewNullableColumnBool("category", booleans, valid)
	default:
		t.Fatal(groupKind)
	}
	require.NoError(t, err)
	var vectors column.Column
	switch vectorKind {
	case entity.FieldTypeFloatVector:
		vectors = column.NewColumnFloatVector("vector", 2, dense)
	case entity.FieldTypeBinaryVector:
		vectors = column.NewColumnBinaryVector("vector", 8, binary)
	case entity.FieldTypeSparseVector:
		vectors = column.NewColumnSparseVectors("vector", sparse)
	}
	option := NewColumnBasedInsertOption(name, column.NewColumnInt64("id", ids), groups, column.NewColumnVarChar("label", labels), vectors)
	if partition != "" {
		option = option.WithPartition(partition)
	}
	inserted, err := c.Insert(context.Background(), option)
	require.Falsef(t, err != nil || inserted.InsertCount != int64(len(rows)), "%v %v", inserted, err)
}
func advancedSQLLoad(t *testing.T, c *Client, name string) {
	t.Helper()
	siterSQLLoad(t, c, name)
}
func advancedSQLResults(t *testing.T, c *Client, option SearchOption) []ResultSet {
	t.Helper()
	result, err := c.Search(context.Background(), option)
	require.NoError(t, err)
	return result
}
func advancedSQLHits(t *testing.T, result ResultSet, ids []int64, scores []float32) {
	t.Helper()
	if result.Err != nil || result.Len() != len(ids) || result.IDs == nil || result.IDs.Len() != len(ids) || len(result.Scores) != len(scores) {
		t.Fatalf("result shape count=%d IDs=%v scores=%v error=%v want IDs=%v scores=%v", result.Len(), result.IDs, result.Scores, result.Err, ids, scores)
	}
	for i, id := range ids {
		got, err := result.IDs.GetAsInt64(i)
		if err != nil || got != id || math.Abs(float64(result.Scores[i]-scores[i])) > 1e-6 {
			t.Fatalf("hit %d id=%d score=%g error=%v want id=%d score=%g", i, got, result.Scores[i], err, id, scores[i])
		}
	}
}
func advancedSQLGroupValues(t *testing.T, result ResultSet, kind entity.FieldType, values []any) {
	t.Helper()
	groups := result.GroupByValue
	if groups == nil || groups.Name() != "category" || groups.Type() != kind || groups.Len() != len(values) || !groups.Nullable() {
		t.Fatalf("official GroupByValue shape column=%v kind=%v count=%d", groups, kind, len(values))
	}
	for i, want := range values {
		isNull, err := groups.IsNull(i)
		require.Falsef(t, err != nil || isNull != (want == nil), "%v %v %v %v %v", "group NULL bitmap", i, isNull, want, err)
		if want == nil {
			continue
		}
		got, err := groups.Get(i)
		require.Falsef(t, err != nil || !reflect.DeepEqual(got, want), "%v %v %v %v %v", "group value", i, got, want, err)
	}
	require.Falsef(t, result.GetColumn("category") != nil, "%v", "implicit GroupByValue must not become an unrequested output column")
}
func advancedSQLRange(radius float64, filter *float64) index.CustomAnnParam {
	params := index.NewCustomAnnParam()
	params.WithRadius(radius)
	if filter != nil {
		params.WithRangeFilter(*filter)
	}
	return params
}
func advancedSQLSparse(t *testing.T, positions []uint32, values []float32) entity.SparseEmbedding {
	t.Helper()
	vector, err := entity.NewSliceSparseEmbedding(positions, values)
	require.NoError(t, err)
	return vector
}

func TestAdvancedRangeLogicalBoundaryMetrics(t *testing.T) {
	c := integrationClient(t)
	cases := []struct {
		name           string
		kind           entity.FieldType
		metric         entity.MetricType
		vectors        []entity.Vector
		query          entity.Vector
		radius, filter float64
		ids            []int64
		scores         []float32
	}{
		{"l2", entity.FieldTypeFloatVector, entity.L2, []entity.Vector{entity.FloatVector{1, 0}, entity.FloatVector{2, 0}, entity.FloatVector{3, 0}}, entity.FloatVector{0, 0}, 9, 4, []int64{2}, []float32{4}},
		{"ip", entity.FieldTypeFloatVector, entity.IP, []entity.Vector{entity.FloatVector{1, 0}, entity.FloatVector{2, 0}, entity.FloatVector{3, 0}}, entity.FloatVector{1, 0}, 1, 3, []int64{3, 2}, []float32{3, 2}},
		{"cosine", entity.FieldTypeFloatVector, entity.COSINE, []entity.Vector{entity.FloatVector{-1, 0}, entity.FloatVector{0, 1}, entity.FloatVector{1, 0}}, entity.FloatVector{1, 0}, -1, 0, []int64{2}, []float32{0}},
		{"hamming", entity.FieldTypeBinaryVector, entity.HAMMING, []entity.Vector{entity.BinaryVector{0}, entity.BinaryVector{1}, entity.BinaryVector{3}, entity.BinaryVector{7}}, entity.BinaryVector{0}, 3, 1, []int64{2, 3}, []float32{1, 2}},
		{"jaccard", entity.FieldTypeBinaryVector, entity.JACCARD, []entity.Vector{entity.BinaryVector{3}, entity.BinaryVector{1}, entity.BinaryVector{0}, entity.BinaryVector{7}}, entity.BinaryVector{3}, 1, 0.5, []int64{2}, []float32{0.5}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			name := "adv_range_" + tc.name
			var definition index.Index = index.NewFlatIndex(tc.metric)
			if tc.kind == entity.FieldTypeBinaryVector {
				definition = index.NewBinFlatIndex(tc.metric)
			}
			advancedSQLCollection(t, c, name, tc.kind, entity.FieldTypeVarChar, definition)
			rows := make([]advancedSQLRow, len(tc.vectors))
			for i, vector := range tc.vectors {
				rows[i] = advancedSQLRow{id: int64(i + 1), label: fmt.Sprintf("row%d", i+1), vector: vector}
			}
			advancedSQLInsert(t, c, name, "", tc.kind, entity.FieldTypeVarChar, rows)
			advancedSQLLoad(t, c, name)
			result := advancedSQLResults(t, c, NewSearchOption(name, 8, []entity.Vector{tc.query}).WithANNSField("vector").WithAnnParam(advancedSQLRange(tc.radius, &tc.filter)))
			if len(result) != 1 {
				t.Fatal(len(result))
			}
			advancedSQLHits(t, result[0], tc.ids, tc.scores)
			require.Falsef(t, result[0].GroupByValue != nil, "%v", "ungrouped range returned GroupByValue")
			if tc.metric == entity.L2 {
				empty := advancedSQLResults(t, c, NewSearchOption(name, 8, []entity.Vector{tc.query}).WithANNSField("vector").WithAnnParam(advancedSQLRange(0, nil)))
				if len(empty) != 1 {
					t.Fatal(len(empty))
				}
				advancedSQLHits(t, empty[0], nil, nil)
			}
		})
	}
}

func TestAdvancedRangeBatchFilterAndLoadedPartitions(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "adv_range_batch"
	advancedSQLCollection(t, c, name, entity.FieldTypeFloatVector, entity.FieldTypeVarChar, index.NewFlatIndex(entity.L2))
	for _, partition := range []string{"p1", "p2"} {
		require.NoError(t, c.CreatePartition(ctx, NewCreatePartitionOption(name, partition)))
	}
	advancedSQLInsert(t, c, name, "", entity.FieldTypeFloatVector, entity.FieldTypeVarChar, []advancedSQLRow{{id: 1, label: "keep", vector: entity.FloatVector{0, 0}}})
	advancedSQLInsert(t, c, name, "p1", entity.FieldTypeFloatVector, entity.FieldTypeVarChar, []advancedSQLRow{{id: 2, label: "keep", vector: entity.FloatVector{1, 0}}, {id: 3, label: "drop", vector: entity.FloatVector{2, 0}}, {id: 4, label: "keep", vector: entity.FloatVector{3, 0}}})
	advancedSQLInsert(t, c, name, "p2", entity.FieldTypeFloatVector, entity.FieldTypeVarChar, []advancedSQLRow{{id: 5, label: "keep", vector: entity.FloatVector{0, 0}}})
	task, err := c.LoadPartitions(ctx, NewLoadPartitionsOption(name, "p1"))
	require.NoError(t, err)
	err = task.Await(ctx)
	require.NoError(t, err)
	for _, explicit := range []bool{false, true} {
		option := NewSearchOption(name, 3, []entity.Vector{entity.FloatVector{0, 0}, entity.FloatVector{3, 0}, entity.FloatVector{10, 0}}).WithANNSField("vector").WithFilter(`label == "keep"`).WithAnnParam(advancedSQLRange(4, nil))
		if explicit {
			option = option.WithPartitions("p1")
		}
		result := advancedSQLResults(t, c, option)
		if len(result) != 3 {
			t.Fatal("NQ slots lost", len(result))
		}
		advancedSQLHits(t, result[0], []int64{2}, []float32{1})
		advancedSQLHits(t, result[1], []int64{4}, []float32{0})
		advancedSQLHits(t, result[2], nil, nil)
	}
	_, err = c.Search(ctx, NewSearchOption(name, 1, []entity.Vector{entity.FloatVector{0, 0}}).WithANNSField("vector").WithPartitions("p2").WithAnnParam(advancedSQLRange(4, nil)))
	require.Falsef(t, !errors.Is(err, ErrInvalidArgument), "%v %v", "unloaded partition accepted", err)
}

func TestAdvancedGroupScalarNullStrictAndCrowdedTopK(t *testing.T) {
	c := integrationClient(t)
	for _, tc := range []struct {
		name string
		kind entity.FieldType
		a, b any
	}{{"bool", entity.FieldTypeBool, false, true}, {"integer", entity.FieldTypeInt32, int32(10), int32(20)}, {"varchar", entity.FieldTypeVarChar, "A", "B"}} {
		t.Run(tc.name, func(t *testing.T) {
			name := "adv_group_" + tc.name
			advancedSQLCollection(t, c, name, entity.FieldTypeFloatVector, tc.kind, index.NewFlatIndex(entity.L2))
			advancedSQLInsert(t, c, name, "", entity.FieldTypeFloatVector, tc.kind, []advancedSQLRow{{1, tc.a, "a0", entity.FloatVector{0, 0}}, {2, tc.a, "a1", entity.FloatVector{0.25, 0}}, {3, tc.a, "a2", entity.FloatVector{0.5, 0}}, {4, tc.b, "b", entity.FloatVector{1, 0}}, {5, nil, "null_best", entity.FloatVector{2, 0}}, {6, nil, "null_other", entity.FloatVector{3, 0}}})
			advancedSQLLoad(t, c, name)
			// All ordinary nearest TopK=3 rows belong to a. Grouping must rank
			// the full candidate set and still return b and the nullable group.
			for _, strict := range []bool{false, true} {
				result := advancedSQLResults(t, c, NewSearchOption(name, 3, []entity.Vector{entity.FloatVector{0, 0}}).WithANNSField("vector").WithGroupByField("category").WithGroupSize(1).WithStrictGroupSize(strict).WithOutputFields("label"))
				if len(result) != 1 {
					t.Fatal(len(result))
				}
				advancedSQLHits(t, result[0], []int64{1, 4, 5}, []float32{0, 1, 4})
				advancedSQLGroupValues(t, result[0], tc.kind, []any{tc.a, tc.b, nil})
				sliced := result[0].Slice(1, 3)
				advancedSQLHits(t, sliced, []int64{4, 5}, []float32{1, 4})
				advancedSQLGroupValues(t, sliced, tc.kind, []any{tc.b, nil})
			}
		})
	}
}

func TestAdvancedGroupDuplicatePrimaryAndPaginationAfterRange(t *testing.T) {
	c := integrationClient(t)
	name := "adv_group_versions"
	advancedSQLCollection(t, c, name, entity.FieldTypeFloatVector, entity.FieldTypeVarChar, index.NewFlatIndex(entity.L2))
	advancedSQLInsert(t, c, name, "", entity.FieldTypeFloatVector, entity.FieldTypeVarChar, []advancedSQLRow{{1, "A", "best_key", entity.FloatVector{0, 0}}, {1, "B", "other_key_version", entity.FloatVector{2, 0}}, {2, "C", "middle_group", entity.FloatVector{1, 0}}, {3, "B", "only_b_key", entity.FloatVector{3, 0}}})
	advancedSQLLoad(t, c, name)
	result := advancedSQLResults(t, c, NewSearchOption(name, 3, []entity.Vector{entity.FloatVector{0, 0}}).WithANNSField("vector").WithGroupByField("category").WithOutputFields("label"))
	if len(result) != 1 {
		t.Fatal(len(result))
	}
	advancedSQLHits(t, result[0], []int64{1, 2, 3}, []float32{0, 1, 9})
	advancedSQLGroupValues(t, result[0], entity.FieldTypeVarChar, []any{"A", "C", "B"})
	paged := advancedSQLResults(t, c, NewSearchOption(name, 1, []entity.Vector{entity.FloatVector{0, 0}}).WithANNSField("vector").WithGroupByField("category").WithGroupSize(1).WithStrictGroupSize(true).WithOffset(1).WithFilter("id >= 1").WithAnnParam(advancedSQLRange(10, nil)).WithOutputFields("label"))
	if len(paged) != 1 {
		t.Fatal(len(paged))
	}
	advancedSQLHits(t, paged[0], []int64{2}, []float32{1})
	advancedSQLGroupValues(t, paged[0], entity.FieldTypeVarChar, []any{"C"})
	bounded := advancedSQLResults(t, c, NewSearchOption(name, 3, []entity.Vector{entity.FloatVector{0, 0}}).WithANNSField("vector").WithGroupByField("category").WithAnnParam(advancedSQLRange(9, nil)).WithOutputFields("label"))
	if len(bounded) != 1 {
		t.Fatal(len(bounded))
	}
	advancedSQLHits(t, bounded[0], []int64{1, 2}, []float32{0, 1})
	advancedSQLGroupValues(t, bounded[0], entity.FieldTypeVarChar, []any{"A", "C"})
}

func TestAdvancedGroupSparseIncludesNonPositiveCandidatesWithinRange(t *testing.T) {
	c := integrationClient(t)
	name := "adv_group_sparse"
	advancedSQLCollection(t, c, name, entity.FieldTypeSparseVector, entity.FieldTypeVarChar, index.NewSparseInvertedIndex(entity.IP, 0))
	atZero := func(value float32) entity.SparseEmbedding { return advancedSQLSparse(t, []uint32{0}, []float32{value}) }
	empty := advancedSQLSparse(t, nil, nil)
	orthogonal := advancedSQLSparse(t, []uint32{1}, []float32{1})
	advancedSQLInsert(t, c, name, "", entity.FieldTypeSparseVector, entity.FieldTypeVarChar, []advancedSQLRow{
		{1, "A", "a1", atZero(1)}, {2, "A", "a3", atZero(3)}, {3, "B", "b2", atZero(2)},
		{4, nil, "empty", empty}, {5, nil, "orthogonal", advancedSQLSparse(t, []uint32{1}, []float32{4})},
		{6, "C", "zero", atZero(0)}, {7, "D", "negative", atZero(-1)},
	})
	advancedSQLLoad(t, c, name)
	result := advancedSQLResults(t, c, NewSearchOption(name, 5, []entity.Vector{atZero(1), empty, orthogonal}).WithANNSField("vector").WithGroupByField("category").WithGroupSize(1).WithStrictGroupSize(true).WithOutputFields("label"))
	if len(result) != 3 {
		t.Fatal("NQ slots lost", len(result))
	}
	advancedSQLHits(t, result[0], []int64{2, 3, 4, 6, 7}, []float32{3, 2, 0, 0, -1})
	advancedSQLGroupValues(t, result[0], entity.FieldTypeVarChar, []any{"A", "B", nil, "C", "D"})
	advancedSQLHits(t, result[1], []int64{1, 3, 4, 6, 7}, []float32{0, 0, 0, 0, 0})
	advancedSQLGroupValues(t, result[1], entity.FieldTypeVarChar, []any{"A", "B", nil, "C", "D"})
	advancedSQLHits(t, result[2], []int64{5, 1, 3, 6, 7}, []float32{4, 0, 0, 0, 0})
	advancedSQLGroupValues(t, result[2], entity.FieldTypeVarChar, []any{nil, "A", "B", "C", "D"})
	upper := 3.0
	bounded := advancedSQLResults(t, c, NewSearchOption(name, 4, []entity.Vector{atZero(1)}).WithANNSField("vector").WithGroupByField("category").WithAnnParam(advancedSQLRange(1, &upper)).WithOutputFields("label"))
	if len(bounded) != 1 {
		t.Fatal(len(bounded))
	}
	advancedSQLHits(t, bounded[0], []int64{2, 3}, []float32{3, 2})
	advancedSQLGroupValues(t, bounded[0], entity.FieldTypeVarChar, []any{"A", "B"})
	zero := 0.0
	nonPositive := advancedSQLResults(t, c, NewSearchOption(name, 5, []entity.Vector{atZero(1)}).WithANNSField("vector").WithGroupByField("category").WithAnnParam(advancedSQLRange(-2, &zero)))
	if len(nonPositive) != 1 {
		t.Fatal(len(nonPositive))
	}
	advancedSQLHits(t, nonPositive[0], []int64{4, 6, 7}, []float32{0, 0, -1})
	advancedSQLGroupValues(t, nonPositive[0], entity.FieldTypeVarChar, []any{nil, "C", "D"})
}

type advancedSQLState struct {
	indexes   string
	loaded    bool
	rows      int64
	pid       int
	hnsw, ivf string
}

func advancedSQLSnapshot(t *testing.T, c *Client, name string) advancedSQLState {
	t.Helper()
	ctx := context.Background()
	var state advancedSQLState
	var physical string
	require.NoError(t, c.db.QueryRowContext(ctx, "SELECT indexes,loaded,physical_name FROM "+c.relation(catalogName)+" WHERE name=$1", name).Scan(&state.indexes, &state.loaded, &physical))
	require.NoError(t, c.db.QueryRowContext(ctx, "SELECT count(*) FROM "+c.relation(physical)).Scan(&state.rows))
	require.NoError(t, c.db.QueryRowContext(ctx, `SELECT pg_catalog.pg_backend_pid(),pg_catalog.current_setting('hnsw_ef_search'),pg_catalog.current_setting('ivfflat_probes')`).Scan(&state.pid, &state.hnsw, &state.ivf))
	return state
}
func TestAdvancedGroupANNExactRouteRejectsTuningAndPreservesState(t *testing.T) {
	for _, route := range []string{"hnsw", "ivf"} {
		t.Run(route, func(t *testing.T) {
			c := integrationClient(t)
			c.db.SetMaxOpenConns(1)
			c.db.SetMaxIdleConns(1)
			name := "adv_group_ann_" + route
			var definition index.Index = index.NewHNSWIndex(entity.L2, 8, 32)
			var tuning index.AnnParam = index.NewHNSWAnnParam(16)
			if route == "ivf" {
				definition = index.NewIvfFlatIndex(entity.L2, 1)
				tuning = index.NewIvfAnnParam(1)
			}
			advancedSQLCollection(t, c, name, entity.FieldTypeFloatVector, entity.FieldTypeVarChar, nil)
			advancedSQLInsert(t, c, name, "", entity.FieldTypeFloatVector, entity.FieldTypeVarChar, []advancedSQLRow{{1, "A", "a0", entity.FloatVector{0, 0}}, {2, "A", "a1", entity.FloatVector{0.25, 0}}, {3, "A", "a2", entity.FloatVector{0.5, 0}}, {4, "B", "b", entity.FloatVector{1, 0}}})
			advancedSQLIndex(t, c, name, definition)
			advancedSQLLoad(t, c, name)
			before := advancedSQLSnapshot(t, c, name)
			// An existing physical ANN definition permits the explicit full-candidate
			// grouped route without algorithm tuning; this is not an ANN plan proof.
			exact := advancedSQLResults(t, c, NewSearchOption(name, 2, []entity.Vector{entity.FloatVector{0, 0}}).WithANNSField("vector").WithGroupByField("category").WithOutputFields("label"))
			if len(exact) != 1 {
				t.Fatal(len(exact))
			}
			advancedSQLHits(t, exact[0], []int64{1, 4}, []float32{0, 1})
			advancedSQLGroupValues(t, exact[0], entity.FieldTypeVarChar, []any{"A", "B"})
			_, err := c.Search(context.Background(), NewSearchOption(name, 2, []entity.Vector{entity.FloatVector{0, 0}}).WithANNSField("vector").WithGroupByField("category").WithAnnParam(tuning))
			require.Falsef(t, !errors.Is(err, ErrUnsupported), "%v %v", "exact grouping silently accepted ineffective ANN tuning", err)
			_, err = c.Search(context.Background(), NewSearchOption(name, 2, []entity.Vector{entity.FloatVector{0, 0}}).WithANNSField("vector").WithGroupByField("category").WithGroupSize(2))
			require.Falsef(t, !errors.Is(err, ErrUnsupported), "%v %v", "multi-row group accepted", err)
			for _, params := range []map[string]any{{"range_filter": 1}, {"radius": -1}, {"radius": 4, "range_filter": 4}, {"radius": true}, {"radius": "9"}} {
				ann := index.NewCustomAnnParam()
				for key, value := range params {
					ann.WithExtraParam(key, value)
				}
				_, err = c.Search(context.Background(), NewSearchOption(name, 2, []entity.Vector{entity.FloatVector{0, 0}}).WithANNSField("vector").WithGroupByField("category").WithAnnParam(ann))
				require.Falsef(t, !errors.Is(err, ErrInvalidArgument), "%v %v %v", "invalid range accepted or misclassified", params, err)
			}
			after := advancedSQLSnapshot(t, c, name)
			require.Falsef(t, before != after, "read error changed index/load/data/session/GUC state before=%+v after=%+v", before, after)
			recovered := advancedSQLResults(t, c, NewSearchOption(name, 2, []entity.Vector{entity.FloatVector{0, 0}}).WithANNSField("vector").WithGroupByField("category").WithAnnParam(advancedSQLRange(4, nil)).WithOutputFields("label"))
			if len(recovered) != 1 {
				t.Fatal(len(recovered))
			}
			advancedSQLHits(t, recovered[0], []int64{1, 4}, []float32{0, 1})
			advancedSQLGroupValues(t, recovered[0], entity.FieldTypeVarChar, []any{"A", "B"})
		})
	}
}
