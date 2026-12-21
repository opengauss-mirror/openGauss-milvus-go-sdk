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
	"io"
	"math"
	"reflect"
	"testing"
	"time"

	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/index"
)

// These tests validate exact SQL snapshots.
func siterSQLCollection(t *testing.T, c *Client, name string, kind entity.FieldType, definition index.Index) string {
	t.Helper()
	dim := int64(2)
	if kind == entity.FieldTypeBinaryVector || kind == entity.FieldTypeSparseVector {
		dim = 8
	}
	schema := entity.NewSchema().WithName(name).
		WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).
		WithField(entity.NewField().WithName("label").WithDataType(entity.FieldTypeVarChar).WithMaxLength(32)).
		WithField(entity.NewField().WithName("optional").WithDataType(entity.FieldTypeInt64).WithNullable(true)).
		WithField(entity.NewField().WithName("vector").WithDataType(kind).WithDim(dim).WithNullable(kind != entity.FieldTypeFloatVector))
	require.NoError(t, c.CreateCollection(context.Background(), NewCreateCollectionOption(name, schema)))
	cleanupSQLCollection(t, c, name, 30*time.Second)
	if definition != nil {
		siterSQLIndex(t, c, name, definition)
	}
	return collectionPhysicalName(t, c, name)
}
func siterSQLIndex(t *testing.T, c *Client, name string, definition index.Index) {
	t.Helper()
	task, err := c.CreateIndex(context.Background(), NewCreateIndexOption(name, "vector", definition))
	require.NoError(t, err)
	err = task.Await(context.Background())
	require.NoError(t, err)
}
func siterSQLLoad(t *testing.T, c *Client, name string) {
	t.Helper()
	task, err := c.LoadCollection(context.Background(), NewLoadCollectionOption(name))
	require.NoError(t, err)
	err = task.Await(context.Background())
	require.NoError(t, err)
}
func siterSQLVector(t *testing.T, kind entity.FieldType, id int64) entity.Vector {
	t.Helper()
	dense := entity.FloatVector{float32(id), 1}
	switch kind {
	case entity.FieldTypeFloatVector:
		return dense
	case entity.FieldTypeFloat16Vector:
		return dense.ToFloat16Vector()
	case entity.FieldTypeBFloat16Vector:
		return dense.ToBFloat16Vector()
	case entity.FieldTypeBinaryVector:
		return entity.BinaryVector{byte((1 << uint(id)) - 1)}
	case entity.FieldTypeSparseVector:
		value, err := entity.NewSliceSparseEmbedding([]uint32{0, 1}, []float32{float32(id), 1})
		require.NoError(t, err)
		return value
	}
	t.Fatal("unsupported fixture vector", kind)
	return nil
}
func siterSQLInsert(t *testing.T, c *Client, name, partition string, kind entity.FieldType, ids []int64, vectors []entity.Vector) {
	t.Helper()
	labels := make([]string, len(ids))
	optionalValues := []int64{}
	valid := make([]bool, len(ids))
	vectorValid := make([]bool, len(ids))
	dense := [][]float32{}
	encoded := [][]byte{}
	sparse := []entity.SparseEmbedding{}
	for i, id := range ids {
		labels[i] = fmt.Sprintf("row_%d", id)
		valid[i] = id%2 == 0
		if valid[i] {
			optionalValues = append(optionalValues, id)
		}
		if vectors[i] == nil {
			require.Falsef(t, kind == entity.FieldTypeFloatVector, "%v", "FloatVector NULL is outside this iterator fixture's supported schema")
			continue
		}
		vectorValid[i] = true
		switch kind {
		case entity.FieldTypeFloatVector:
			dense = append(dense, []float32(vectors[i].(entity.FloatVector)))
		case entity.FieldTypeSparseVector:
			sparse = append(sparse, vectors[i].(entity.SparseEmbedding))
		default:
			encoded = append(encoded, vectors[i].Serialize())
		}
	}
	optional, err := column.NewNullableColumnInt64("optional", optionalValues, valid)
	require.NoError(t, err)
	var values column.Column
	switch kind {
	case entity.FieldTypeFloatVector:
		values = column.NewColumnFloatVector("vector", 2, dense)
	case entity.FieldTypeFloat16Vector:
		values, err = column.NewNullableColumnFloat16Vector("vector", 2, encoded, vectorValid)
	case entity.FieldTypeBFloat16Vector:
		values, err = column.NewNullableColumnBFloat16Vector("vector", 2, encoded, vectorValid)
	case entity.FieldTypeBinaryVector:
		values, err = column.NewNullableColumnBinaryVector("vector", 8, encoded, vectorValid)
	case entity.FieldTypeSparseVector:
		values, err = column.NewNullableColumnSparseFloatVector("vector", sparse, vectorValid)
	}
	require.NoError(t, err)
	option := NewColumnBasedInsertOption(name, column.NewColumnInt64("id", ids), column.NewColumnVarChar("label", labels), optional, values)
	if partition != "" {
		option = option.WithPartition(partition)
	}
	inserted, err := c.Insert(context.Background(), option)
	require.Falsef(t, err != nil || inserted.InsertCount != int64(len(ids)), "%v %v", inserted, err)
}
func siterSQLNew(t *testing.T, c *Client, option SearchIteratorOption) SearchIterator {
	t.Helper()
	iter, err := c.SearchIterator(context.Background(), option)
	require.Falsef(t, err != nil || iter == nil, "%v %v", iter, err)
	return iter
}
func siterSQLKeys(t *testing.T, page ResultSet) []int64 {
	t.Helper()
	if page.Err != nil || page.IDs == nil || page.IDs.Len() != page.Len() || len(page.Scores) != page.Len() {
		t.Fatal("search iterator shape", page, page.Err)
	}
	ids := make([]int64, page.Len())
	for i := range ids {
		value, err := page.IDs.GetAsInt64(i)
		require.NoError(t, err)
		ids[i] = value
	}
	return ids
}
func siterSQLPage(t *testing.T, iter SearchIterator, ctx context.Context, want []int64) ResultSet {
	t.Helper()
	page, err := iter.Next(ctx)
	require.NoError(t, err)
	if got := siterSQLKeys(t, page); !reflect.DeepEqual(got, want) {
		t.Fatal("iterator IDs", got, "want", want)
	}
	return page
}
func siterSQLDrain(t *testing.T, iter SearchIterator) ([]int64, []int) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 120*time.Second)
	defer cancel()
	ids := []int64{}
	sizes := []int{}
	for pages := 0; pages < 100; pages++ {
		page, err := iter.Next(ctx)
		if errors.Is(err, io.EOF) {
			return ids, sizes
		}
		require.NoError(t, err)
		require.Falsef(t, page.Len() == 0, "%v", "empty non-EOF batch")
		ids = append(ids, siterSQLKeys(t, page)...)
		sizes = append(sizes, page.Len())
	}
	t.Fatal("iterator failed to reach EOF")
	return nil, nil
}
func siterSQLNoResult(t *testing.T, page ResultSet, err error, want error) {
	t.Helper()
	require.Falsef(t, !errors.Is(err, want) || page.Len() != 0 || page.IDs != nil || len(page.Scores) != 0 || len(page.Fields) != 0, "%v %v %v %v", "failure published a partial batch", page, err, want)
}

func TestSearchIteratorSQLMetricsTypesProjectionRangeAndPartitions(t *testing.T) {
	cases := []struct {
		name           string
		kind           entity.FieldType
		metric         entity.MetricType
		want, filtered []int64
		radius, lower  float64
	}{
		{"l2", entity.FieldTypeFloatVector, entity.L2, []int64{1, 2, 3, 4, 5}, []int64{3}, 6, 2},
		{"ip", entity.FieldTypeFloatVector, entity.IP, []int64{5, 4, 3, 2, 1}, []int64{3}, 2, 4},
		{"cosine", entity.FieldTypeFloatVector, entity.COSINE, []int64{5, 4, 3, 2, 1}, []int64{3}, 0.9, 0.98},
		{"hamming", entity.FieldTypeBinaryVector, entity.HAMMING, []int64{1, 2, 3, 4, 5}, []int64{3}, 4, 2},
		{"jaccard", entity.FieldTypeBinaryVector, entity.JACCARD, []int64{1, 2, 3, 4, 5}, []int64{3}, 0.7, 0.49},
		{"fp16", entity.FieldTypeFloat16Vector, entity.L2, []int64{1, 2, 3, 4, 5}, []int64{3}, 6, 2},
		{"bf16", entity.FieldTypeBFloat16Vector, entity.L2, []int64{1, 2, 3, 4, 5}, []int64{3}, 6, 2},
		{"sparse", entity.FieldTypeSparseVector, entity.IP, []int64{5, 4, 3, 2, 1}, []int64{3}, 2, 4},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			c := integrationClient(t)
			ctx := context.Background()
			name := "siter_metrics_" + tc.name
			definition := index.NewFlatIndex(tc.metric)
			if tc.kind == entity.FieldTypeBinaryVector {
				definition = index.NewBinFlatIndex(tc.metric)
			}
			if tc.kind == entity.FieldTypeSparseVector {
				definition = index.NewSparseInvertedIndex(tc.metric, 0)
			}
			siterSQLCollection(t, c, name, tc.kind, definition)
			require.NoError(t, c.CreatePartition(ctx, NewCreatePartitionOption(name, "p1")))
			ids := []int64{1, 2, 3, 4, 5}
			vectors := make([]entity.Vector, 5)
			for i := range vectors {
				vectors[i] = siterSQLVector(t, tc.kind, int64(i+1))
			}
			if tc.kind != entity.FieldTypeFloatVector {
				ids = append(ids, 6)
				vectors = append(vectors, nil)
			}
			siterSQLInsert(t, c, name, "p1", tc.kind, ids, vectors)
			siterSQLInsert(t, c, name, "", tc.kind, []int64{99}, []entity.Vector{siterSQLVector(t, tc.kind, 1)})
			task, err := c.LoadPartitions(ctx, NewLoadPartitionsOption(name, "p1"))
			require.NoError(t, err)
			err = task.Await(ctx)
			require.NoError(t, err)
			var query entity.Vector = entity.FloatVector{1, 0}
			switch tc.kind {
			case entity.FieldTypeFloat16Vector:
				query = entity.FloatVector{1, 0}.ToFloat16Vector()
			case entity.FieldTypeBFloat16Vector:
				query = entity.FloatVector{1, 0}.ToBFloat16Vector()
			case entity.FieldTypeBinaryVector:
				query = entity.BinaryVector{0}
				if tc.metric == entity.JACCARD {
					query = entity.BinaryVector{1}
				}
			case entity.FieldTypeSparseVector:
				value, err := entity.NewSliceSparseEmbedding([]uint32{0}, []float32{1})
				require.NoError(t, err)
				query = value
			}
			iter := siterSQLNew(t, c, NewSearchIteratorOption(name, query).WithANNSField("vector").WithBatchSize(2).WithIteratorLimit(5).WithPartitions("p1").WithOutputFields("vector", "label", "optional"))
			first := siterSQLPage(t, iter, ctx, tc.want[:2])
			require.Falsef(t, first.GetColumn("vector").Type() != tc.kind || !first.GetColumn("optional").Nullable(), "%v %v", "typed/nullable projection lost", first)
			for i, id := range tc.want[:2] {
				value, err := first.GetColumn("vector").Get(i)
				require.NoError(t, err)
				switch tc.kind {
				case entity.FieldTypeFloatVector:
					if _, ok := value.(entity.FloatVector); !ok {
						t.Fatalf("vector type %T", value)
					}
				case entity.FieldTypeFloat16Vector:
					if _, ok := value.(entity.Float16Vector); !ok {
						t.Fatalf("vector type %T", value)
					}
				case entity.FieldTypeBFloat16Vector:
					if _, ok := value.(entity.BFloat16Vector); !ok {
						t.Fatalf("vector type %T", value)
					}
				case entity.FieldTypeBinaryVector:
					if _, ok := value.(entity.BinaryVector); !ok {
						t.Fatalf("vector type %T", value)
					}
				case entity.FieldTypeSparseVector:
					if _, ok := value.(entity.SparseEmbedding); !ok {
						t.Fatalf("vector type %T", value)
					}
				}
				null, err := first.GetColumn("optional").IsNull(i)
				require.Falsef(t, err != nil || null != (id%2 != 0), "%v %v %v", null, id, err)
			}
			rest, sizes := siterSQLDrain(t, iter)
			if !reflect.DeepEqual(append(tc.want[:2:2], rest...), tc.want) || !reflect.DeepEqual(sizes, []int{2, 1}) {
				t.Fatal(rest, sizes, tc.want)
			}
			ann := index.NewCustomAnnParam()
			ann.WithRadius(tc.radius)
			ann.WithRangeFilter(tc.lower)
			finite := siterSQLNew(t, c, NewSearchIteratorOption(name, query).WithANNSField("vector").WithBatchSize(1).WithIteratorLimit(2).WithOffset(1).WithAnnParam(ann).WithFilter("id >= {minimum}").WithTemplateParam("minimum", int64(2)))
			got, pageSizes := siterSQLDrain(t, finite)
			if !reflect.DeepEqual(got, tc.filtered) || !reflect.DeepEqual(pageSizes, []int{1}) {
				t.Fatal(got, pageSizes, tc.filtered)
			}
			finitePlain := siterSQLNew(t, c, NewSearchIteratorOption(name, query).WithANNSField("vector").WithBatchSize(2).WithIteratorLimit(3))
			limited, limitedSizes := siterSQLDrain(t, finitePlain)
			require.Falsef(t, !reflect.DeepEqual(limited, tc.want[:3]) || !reflect.DeepEqual(limitedSizes, []int{2, 1}), "%v %v %v", "finite limit did not stop mid-batch", limited, limitedSizes)
		})
	}
}

func TestSearchIteratorSQLMaximumLimitStopsAt16384(t *testing.T) {
	c := integrationClient(t)
	name := "siter_total_16387"
	siterSQLCollection(t, c, name, entity.FieldTypeFloatVector, index.NewFlatIndex(entity.L2))
	const count = 16387
	for start := 1; start <= count; start += 1024 {
		end := start + 1024
		if end > count+1 {
			end = count + 1
		}
		ids := make([]int64, end-start)
		vectors := make([]entity.Vector, len(ids))
		for i := range ids {
			ids[i] = int64(start + i)
			vectors[i] = entity.FloatVector{float32(start + i), 0}
		}
		siterSQLInsert(t, c, name, "", entity.FieldTypeFloatVector, ids, vectors)
	}
	siterSQLLoad(t, c, name)
	iter := siterSQLNew(t, c, NewSearchIteratorOption(name, entity.FloatVector{0, 0}).WithANNSField("vector").WithBatchSize(4096).WithIteratorLimit(16384))
	got, sizes := siterSQLDrain(t, iter)
	if len(got) != 16384 || !reflect.DeepEqual(sizes, []int{4096, 4096, 4096, 4096}) {
		t.Fatal("functional total boundary", len(got), sizes)
	}
	for i, id := range got {
		require.Falsef(t, id != int64(i+1), "%v %v %v", "gap or duplicate in maximal snapshot", i, id)
	}
}

func TestSearchIteratorSQLRaw64OrdersTiedPublicScores(t *testing.T) {
	c := integrationClient(t)
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	name := "siter_raw64"
	physical := siterSQLCollection(t, c, name, entity.FieldTypeFloatVector, index.NewFlatIndex(entity.COSINE))
	// These adjacent float32 inputs have distinct native float64 cosine scores
	// whose first two public float32 scores coincide on this backend. The old
	// L2 fixture accumulated both distances to the same value, so was no witness.
	vectors := []entity.Vector{}
	for i := uint32(1); i <= 3; i++ {
		vectors = append(vectors, entity.FloatVector{1, math.Float32frombits(math.Float32bits(1) + i)})
	}
	siterSQLInsert(t, c, name, "", entity.FieldTypeFloatVector, []int64{3, 2, 1}, vectors)
	siterSQLLoad(t, c, name)
	raw := []float64{}
	for _, id := range []int64{3, 2, 1} {
		var encoded string
		require.NoError(t, c.db.QueryRowContext(ctx, `SELECT pg_catalog.encode(pg_catalog.float8send((1-("vector" <=> $1::pg_catalog.vector))::pg_catalog.float8),'hex') FROM `+c.relation(physical)+` WHERE "id"=$2`, "[1,0]", id).Scan(&encoded))
		score, err := decodeSearchScore(encoded)
		require.NoError(t, err)
		raw = append(raw, score)
	}
	require.Falsef(t, !(raw[0] > raw[1] && raw[1] > raw[2]) || float32(raw[0]) != float32(raw[1]), "%v %v", "fixture lacks distinct raw64/equal public float32 scores", raw)
	iter := siterSQLNew(t, c, NewSearchIteratorOption(name, entity.FloatVector{1, 0}).WithANNSField("vector").WithBatchSize(1).WithIteratorLimit(3))
	for i, id := range []int64{3, 2, 1} {
		page := siterSQLPage(t, iter, ctx, []int64{id})
		if page.Scores[0] != float32(raw[i]) {
			t.Fatal("public score differs from raw64 cast", page.Scores, raw)
		}
	}
	if _, err := iter.Next(ctx); !errors.Is(err, io.EOF) {
		t.Fatal("raw64 snapshot did not finish", err)
	}
}

func TestSearchIteratorSQLCancellationIdlePoolAndAbandonedClose(t *testing.T) {
	owner := integrationClient(t)
	ctx := context.Background()
	name := "siter_pool_cancel"
	physical := siterSQLCollection(t, owner, name, entity.FieldTypeFloatVector, index.NewFlatIndex(entity.L2))
	vectors := []entity.Vector{}
	for id := int64(1); id <= 5; id++ {
		vectors = append(vectors, entity.FloatVector{float32(id), 0})
	}
	siterSQLInsert(t, owner, name, "", entity.FieldTypeFloatVector, []int64{1, 2, 3, 4, 5}, vectors)
	siterSQLLoad(t, owner, name)
	worker := integrationClient(t)
	worker.db.SetMaxOpenConns(1)
	worker.db.SetMaxIdleConns(1)
	iter := siterSQLNew(t, worker, NewSearchIteratorOption(name, entity.FloatVector{0, 0}).WithANNSField("vector").WithBatchSize(2).WithIteratorLimit(5))
	if worker.Stats().InUse != 0 {
		t.Fatal("constructor retained pool", worker.Stats())
	}
	canceled, stop := context.WithCancel(ctx)
	stop()
	page, err := iter.Next(canceled)
	siterSQLNoResult(t, page, err, context.Canceled)
	siterSQLPage(t, iter, ctx, []int64{1, 2})
	if worker.Stats().InUse != 0 {
		t.Fatal(worker.Stats())
	}
	blocker, err := owner.db.BeginTx(ctx, nil)
	require.NoError(t, err)
	defer blocker.Rollback()
	if _, err = blocker.ExecContext(ctx, "LOCK TABLE "+owner.relation(physical)+" IN ACCESS EXCLUSIVE MODE"); err != nil {
		t.Fatal(err)
	}
	deadline, cancel := context.WithTimeout(ctx, 200*time.Millisecond)
	blocked, err := worker.SearchIterator(deadline, NewSearchIteratorOption(name, entity.FloatVector{0, 0}).
		WithANNSField("vector").WithIteratorLimit(1))
	cancel()
	require.Falsef(t, blocked != nil || !errors.Is(err, context.DeadlineExceeded), "%v %v %v", "blocked constructor returned a snapshot", blocked, err)
	// database/sql's automatic rollback may finish after the constructor returns. Keep
	// the external lock held so settlement cannot hide an uncanceled waiter.
	settleDeadline := time.NewTimer(time.Second)
	defer settleDeadline.Stop()
	settlePoll := time.NewTicker(2 * time.Millisecond)
	defer settlePoll.Stop()
	for worker.Stats().InUse != 0 {
		select {
		case <-settlePoll.C:
		case <-settleDeadline.C:
			t.Fatal("canceled constructor retained pool after settlement deadline", worker.Stats())
		}
	}
	settlePoll.Stop()
	settleDeadline.Stop()
	probeContext, stopProbe := context.WithTimeout(ctx, 750*time.Millisecond)
	_, probeErr := worker.GetServerVersion(probeContext, NewGetServerVersionOption())
	stopProbe()
	require.Falsef(t, probeErr != nil, "%v %v", "canceled constructor left the pool unusable while external lock remained held", probeErr)
	if worker.Stats().InUse != 0 {
		t.Fatal("successful pool probe retained pool", worker.Stats())
	}
	err = blocker.Rollback()
	require.NoError(t, err)
	siterSQLPage(t, iter, ctx, []int64{3, 4})
	abandoned := siterSQLNew(t, worker, NewSearchIteratorOption(name, entity.FloatVector{0, 0}).WithANNSField("vector").WithBatchSize(1).WithIteratorLimit(3))
	closeCtx, closeCancel := context.WithTimeout(ctx, 2*time.Second)
	defer closeCancel()
	if err = worker.UseDatabase(closeCtx, NewUseDatabaseOption("default")); err != nil {
		t.Fatal("abandoned iterator retained route", err)
	}
	if worker.Stats().InUse != 0 {
		t.Fatal(worker.Stats())
	}
	if err = worker.Close(closeCtx); err != nil {
		t.Fatal("abandoned iterator blocked Close", err)
	}
	page, err = abandoned.Next(ctx)
	siterSQLNoResult(t, page, err, ErrClosed)
	if worker.Stats().OpenConnections != 0 || worker.Stats().InUse != 0 {
		t.Fatal(worker.Stats())
	}
}

func TestSearchIteratorSQLConstructorProjectionErrorDoesNotPublishSnapshot(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "siter_sql_retry"
	physical := siterSQLCollection(t, c, name, entity.FieldTypeFloatVector, index.NewFlatIndex(entity.L2))
	vectors := []entity.Vector{}
	for id := int64(1); id <= 5; id++ {
		vectors = append(vectors, entity.FloatVector{float32(id), 0})
	}
	siterSQLInsert(t, c, name, "", entity.FieldTypeFloatVector, []int64{1, 2, 3, 4, 5}, vectors)
	siterSQLLoad(t, c, name)
	option := NewSearchIteratorOption(name, entity.FloatVector{0, 0}).WithANNSField("vector").WithBatchSize(2).WithIteratorLimit(5).WithOutputFields("label")
	if _, err := c.db.ExecContext(ctx, "ALTER TABLE "+c.relation(physical)+` RENAME COLUMN "label" TO "hidden_label"`); err != nil {
		t.Fatal(err)
	}
	restored := false
	t.Cleanup(func() {
		if !restored {
			if _, err := c.db.ExecContext(ctx, "ALTER TABLE "+c.relation(physical)+` RENAME COLUMN "hidden_label" TO "label"`); err != nil {
				t.Error(err)
			}
		}
	})
	failed, err := c.SearchIterator(ctx, option)
	var databaseErr *Error
	require.Falsef(t, !errors.As(err, &databaseErr) || databaseErr.SQLState() != "42703", "%v %v", "fixture did not reach SQL undefined-column failure", err)
	require.Falsef(t, failed != nil || !errors.Is(err, ErrDatabase), "%v %v %v", "projection failure published a snapshot", failed, err)
	if _, err = c.db.ExecContext(ctx, "ALTER TABLE "+c.relation(physical)+` RENAME COLUMN "hidden_label" TO "label"`); err != nil {
		t.Fatal(err)
	}
	restored = true
	iter := siterSQLNew(t, c, option)
	siterSQLPage(t, iter, ctx, []int64{1, 2})
	siterSQLPage(t, iter, ctx, []int64{3, 4})
	siterSQLPage(t, iter, ctx, []int64{5})
	if _, err = iter.Next(ctx); !errors.Is(err, io.EOF) {
		t.Fatal(err)
	}
}

func TestSearchIteratorSQLANNExactRouteAndExplicitRejections(t *testing.T) {
	for _, route := range []string{"hnsw", "ivf"} {
		t.Run(route, func(t *testing.T) {
			c := integrationClient(t)
			name := "siter_ann_exact_" + route
			siterSQLCollection(t, c, name, entity.FieldTypeFloatVector, nil)
			siterSQLInsert(t, c, name, "", entity.FieldTypeFloatVector, []int64{1, 2, 3, 4, 5}, []entity.Vector{entity.FloatVector{1, 0}, entity.FloatVector{2, 0}, entity.FloatVector{3, 0}, entity.FloatVector{4, 0}, entity.FloatVector{5, 0}})
			definition := index.NewHNSWIndex(entity.L2, 8, 32)
			if route == "ivf" {
				definition = index.NewIvfFlatIndex(entity.L2, 1)
			}
			siterSQLIndex(t, c, name, definition)
			siterSQLLoad(t, c, name)
			iter := siterSQLNew(t, c, NewSearchIteratorOption(name, entity.FloatVector{0, 0}).WithANNSField("vector").WithBatchSize(2).WithIteratorLimit(5))
			ids, sizes := siterSQLDrain(t, iter)
			require.Falsef(t, !reflect.DeepEqual(ids, []int64{1, 2, 3, 4, 5}) || !reflect.DeepEqual(sizes, []int{2, 2, 1}), "%v %v %v", "exact traversal over ANN-indexed data", ids, sizes)
			invalid := []SearchIteratorOption{
				NewSearchIteratorOption(name, entity.FloatVector{0, 0}).WithANNSField("vector").WithAnnParam(index.NewHNSWAnnParam(64)).WithIteratorLimit(1),
				NewSearchIteratorOption(name, entity.FloatVector{0, 0}).WithANNSField("vector").WithAnnParam(index.NewIvfAnnParam(1)).WithIteratorLimit(1),
				NewSearchIteratorOption(name, entity.FloatVector{0, 0}).WithGroupByField("label").WithIteratorLimit(1),
				NewSearchIteratorOption(name, entity.Text("text")).WithIteratorLimit(1),
				NewSearchIteratorOption(name, entity.FloatVector{0, 0}).WithNamespace("").WithIteratorLimit(1),
			}
			for _, key := range []string{"iterator_session_ts", "search_iter_id", "search_iter_last_bound", "collection_id", "unknown_param"} {
				invalid = append(invalid, NewSearchIteratorOption(name, entity.FloatVector{0, 0}).WithSearchParam(key, "1").WithIteratorLimit(1))
			}
			for i, option := range invalid {
				if got, err := c.SearchIterator(context.Background(), option); !errors.Is(err, ErrUnsupported) || got != nil {
					t.Fatal("unsupported iterator option was accepted", i, got, err)
				}
			}
		})
	}
}

func TestSearchIteratorSQLDeduplicatesBestVersionBeforeLimit(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "siter_best_version"
	siterSQLCollection(t, c, name, entity.FieldTypeFloatVector, index.NewFlatIndex(entity.L2))
	rows := []struct {
		id     int64
		label  string
		vector []float32
	}{
		{2, "worse", []float32{2, 0}},
		// Ordinary search takes the two newest tied rows before deduplication.
		{3, "other", []float32{0, 0}},
		{2, "best_first", []float32{0, 0}},
		{2, "best_later", []float32{0, 0}},
		{1, "lower_rank", []float32{1, 0}},
	}
	for _, row := range rows {
		if _, err := c.Insert(ctx, NewRowBasedInsertOption(name, map[string]any{"id": row.id, "label": row.label, "vector": row.vector})); err != nil {
			t.Fatal(err)
		}
	}
	siterSQLLoad(t, c, name)
	it := siterSQLNew(t, c, NewSearchIteratorOption(name, entity.FloatVector{0, 0}).
		WithANNSField("vector").WithBatchSize(1).WithIteratorLimit(2).WithOutputFields("label"))
	first := siterSQLPage(t, it, ctx, []int64{2})
	label, err := first.GetColumn("label").GetAsString(0)
	if err != nil || label != "best_first" || first.Scores[0] != 0 {
		t.Fatal(label, first.Scores, err)
	}
	second := siterSQLPage(t, it, ctx, []int64{3})
	if second.Scores[0] != 0 {
		t.Fatal(second.Scores)
	}
	if _, err := it.Next(ctx); !errors.Is(err, io.EOF) {
		t.Fatal(err)
	}

	// Reusing Search execution must retain the iterator's distinct window.
	ordinary, err := c.Search(ctx, NewSearchOption(name, 2, []entity.Vector{entity.FloatVector{0, 0}}).WithANNSField("vector"))
	require.Falsef(t, err != nil || len(ordinary) != 1 || !reflect.DeepEqual(siterSQLKeys(t, ordinary[0]), []int64{2}), "%v %v %v", "Search should still take the physical window before deduplication", ordinary, err)
	iter := siterSQLNew(t, c, NewSearchIteratorOption(name, entity.FloatVector{0, 0}).
		WithANNSField("vector").WithBatchSize(1).WithIteratorLimit(2).WithOffset(1))
	ids, pages := siterSQLDrain(t, iter)
	require.Falsef(t, !reflect.DeepEqual(ids, []int64{3, 1}) || !reflect.DeepEqual(pages, []int{1, 1}), "%v %v %v", "iterator must apply offset after deduplication", ids, pages)
}

func TestSearchIteratorSQLNumericPrimaryKeyTieBreaksWithNegativeIP(t *testing.T) {
	for _, test := range []struct {
		name   string
		metric entity.MetricType
		score  float32
	}{{"negative_ip", entity.IP, -1}, {"equal_l2", entity.L2, 4}} {
		t.Run(test.name, func(t *testing.T) {
			c := integrationClient(t)
			ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
			defer cancel()
			name := "siter_numeric_ties_" + test.name
			siterSQLCollection(t, c, name, entity.FieldTypeFloatVector, index.NewFlatIndex(test.metric))
			// Insertion order differs from both lexical and numeric PK order.
			siterSQLInsert(t, c, name, "", entity.FieldTypeFloatVector,
				[]int64{11, 2, 10, 1}, []entity.Vector{
					entity.FloatVector{-1, 0}, entity.FloatVector{-1, 0},
					entity.FloatVector{-1, 0}, entity.FloatVector{-1, 0},
				})
			siterSQLLoad(t, c, name)
			iter := siterSQLNew(t, c, NewSearchIteratorOption(name, entity.FloatVector{1, 0}).
				WithANNSField("vector").WithBatchSize(2).WithIteratorLimit(4).WithOutputFields("label"))
			for _, ids := range [][]int64{{1, 2}, {10, 11}} {
				page := siterSQLPage(t, iter, ctx, ids)
				for _, score := range page.Scores {
					if math.Abs(float64(score-test.score)) > 1e-6 {
						t.Fatal("tie fixture produced a different score", page.Scores, test.score)
					}
				}
			}
			if _, err := iter.Next(ctx); !errors.Is(err, io.EOF) {
				t.Fatal("numeric ordering did not finish after all tied PKs", err)
			}
		})
	}
}
