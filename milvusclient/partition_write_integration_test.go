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
	"sort"
	"testing"

	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/index"
)

// This pure test runs without a database, even though the file also holds
// integration cases. It catches treating the new partition value as JSONB or
// indexing beyond the public schema fields.
func TestPartitionWriteParameterCasts(t *testing.T) {
	for _, dynamic := range []bool{false, true} {
		schema := entity.NewSchema().WithDynamicFieldEnabled(dynamic).
			WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64)).
			WithField(entity.NewField().WithName("vector").WithDataType(entity.FieldTypeFloatVector)).
			WithField(entity.NewField().WithName("json").WithDataType(entity.FieldTypeJSON)).
			WithField(entity.NewField().WithName("array").WithDataType(entity.FieldTypeArray))
		want := []string{"", "::vector", "::jsonb", "::jsonb", ""}
		if dynamic {
			want = []string{"", "::vector", "::jsonb", "::jsonb", "::jsonb", ""}
		}
		for i, w := range want {
			if got := insertParameterCast(schema, i); got != w {
				t.Fatalf("dynamic=%t column=%d got %q want %q", dynamic, i, got, w)
			}
		}
	}
}
func partitionWriteCollection(t *testing.T, c *Client, name string, dynamic bool) {
	t.Helper()
	ctx := context.Background()
	require.NoError(t, c.CreateCollection(ctx, NewCreateCollectionOption(name, testSchema().WithDynamicFieldEnabled(dynamic))))
	fastCreateCleanup(t, c, name)
	for _, p := range []string{"p1", "p2"} {
		require.NoError(t, c.CreatePartition(ctx, NewCreatePartitionOption(name, p)))
	}
	if _, err := c.CreateIndex(ctx, NewCreateIndexOption(name, "vector", index.NewFlatIndex(entity.L2))); err != nil {
		t.Fatal(err)
	}
	if _, err := c.LoadCollection(ctx, NewLoadCollectionOption(name)); err != nil {
		t.Fatal(err)
	}
}
func partitionWriteLabels(t *testing.T, c *Client, name, part string, want []string) {
	t.Helper()
	r, err := c.Query(context.Background(), NewQueryOption(name).WithPartitions(part).WithOutputFields("label"))
	require.NoError(t, err)
	got := []string{}
	for i := 0; i < r.Len(); i++ {
		v, e := r.GetColumn("label").GetAsString(i)
		require.Falsef(t, e != nil, "%v", e)
		got = append(got, v)
	}
	sort.Strings(got)
	want = append([]string{}, want...)
	sort.Strings(want)
	require.Falsef(t, !reflect.DeepEqual(got, want), "partition %s labels %q want %q", part, got, want)
}
func TestPartitionWriteInsertDynamicAndPlain(t *testing.T) {
	for _, dynamic := range []bool{false, true} {
		c := integrationClient(t)
		name := "plain_parts"
		if dynamic {
			name = "dynamic_parts"
		}
		partitionWriteCollection(t, c, name, dynamic)
		ctx := context.Background()
		row := map[string]any{"id": int64(1), "label": "row", "vector": []float32{1, 0}}
		if dynamic {
			row["extra"] = "retained"
		}
		if _, err := c.Insert(ctx, NewRowBasedInsertOption(name, row).WithPartition("p1").WithNamespace("ns")); !errors.Is(err, ErrUnsupported) {
			t.Fatal("namespace ignored", err)
		}
		inserted, err := c.Insert(ctx, NewRowBasedInsertOption(name, row).WithPartition("p1"))
		require.Falsef(t, err != nil || inserted.InsertCount != 1, "%v %v", inserted, err)
		inserted, err = c.Insert(ctx, NewColumnBasedInsertOption(name).WithInt64Column("id", []int64{2}).WithVarcharColumn("label", []string{"column"}).WithFloatVectorColumn("vector", 2, [][]float32{{2, 0}}).WithPartition("p2"))
		require.Falsef(t, err != nil || inserted.InsertCount != 1, "%v %v", inserted, err)
		partitionWriteLabels(t, c, name, "p1", []string{"row"})
		partitionWriteLabels(t, c, name, "p2", []string{"column"})
		partitionWriteLabels(t, c, name, "_default", []string{})
		_, err = c.Insert(ctx, NewRowBasedInsertOption(name, row).WithPartition("unknown"))
		require.Falsef(t, !errors.Is(err, ErrNotFound), "%v", err)
		exists, err := c.HasPartition(ctx, NewHasPartitionOption(name, "unknown"))
		require.Falsef(t, err != nil || exists, "%v %v", exists, err)
	}
}
func TestPartitionWriteUpsertKeepsOtherPartitionVersions(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "upsert_parts"
	partitionWriteCollection(t, c, name, true)
	for _, p := range []string{"", "p1", "p2"} {
		label := p
		if label == "" {
			label = "default"
		}
		if _, err := c.Insert(ctx, NewRowBasedInsertOption(name, map[string]any{"id": int64(99), "label": label, "vector": []float32{1, 0}, "extra": label}).WithPartition(p)); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := c.Upsert(ctx, NewRowBasedInsertOption(name, map[string]any{"id": int64(99), "label": "namespace_wrong"}).WithPartition("p1").WithNamespace("ns").WithPartialUpdate(true)); !errors.Is(err, ErrUnsupported) {
		t.Fatal("namespace ignored", err)
	}
	updated, err := c.Upsert(ctx, NewRowBasedInsertOption(name, map[string]any{"id": int64(99), "label": "p1_patch"}).WithPartition("p1").WithPartialUpdate(true))
	require.Falsef(t, err != nil || updated.UpsertCount != 1, "%v %v", updated, err)
	partitionWriteLabels(t, c, name, "p1", []string{"p1_patch"})
	partitionWriteLabels(t, c, name, "p2", []string{"p2"})
	partitionWriteLabels(t, c, name, "_default", []string{"default"})
	r, err := c.Query(ctx, NewQueryOption(name).WithPartitions("p1").WithOutputFields("extra"))
	require.NoError(t, err)
	extra, e := r.GetColumn("extra").GetAsString(0)
	require.Falsef(t, e != nil || extra != "p1", "%v %v", extra, e)
	updated, err = c.Upsert(ctx, NewRowBasedInsertOption(name, map[string]any{"id": int64(99), "label": "default_new", "vector": []float32{4, 0}}))
	require.Falsef(t, err != nil || updated.UpsertCount != 1, "%v %v", updated, err)
	partitionWriteLabels(t, c, name, "_default", []string{"default_new"})
	partitionWriteLabels(t, c, name, "p1", []string{"p1_patch"})
	partitionWriteLabels(t, c, name, "p2", []string{"p2"})
	_, err = c.Upsert(ctx, NewRowBasedInsertOption(name, map[string]any{"id": int64(99), "label": "wrong", "vector": []float32{5, 0}}).WithPartition("unknown"))
	require.Falsef(t, !errors.Is(err, ErrNotFound), "%v", err)
	partitionWriteLabels(t, c, name, "_default", []string{"default_new"})
}
func TestPartitionWriteDeleteRetiresVersionsOnlyInsideScope(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "delete_parts"
	partitionWriteCollection(t, c, name, false)
	row := func(label string) map[string]any {
		return map[string]any{"id": int64(99), "label": label, "vector": []float32{1, 0}}
	}
	for _, p := range []string{"", "p1", "p2"} {
		if _, err := c.Insert(ctx, NewRowBasedInsertOption(name, row("match"), row("other")).WithPartition(p)); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := c.Delete(ctx, NewDeleteOption(name).WithPartition("p1").WithNamespace("ns").WithInt64IDs("id", []int64{99})); !errors.Is(err, ErrUnsupported) {
		t.Fatal("namespace ignored", err)
	}
	deleted, err := c.Delete(ctx, NewDeleteOption(name).WithPartition("p1").WithExpr(`label == "match"`))
	require.Falsef(t, err != nil || deleted.DeleteCount != 1, "%v %v", deleted, err)
	partitionWriteLabels(t, c, name, "p1", []string{})
	// Query returns the latest matching version of a primary key, while this
	// assertion also checks that both effective SQL versions remain untouched.
	partitionWriteLabels(t, c, name, "p2", []string{"other"})
	partitionWriteLabels(t, c, name, "_default", []string{"other"})
	physical := collectionPhysicalName(t, c, name)
	assertVersions := func(part string, want int) {
		t.Helper()
		var got int
		if err := c.db.QueryRowContext(ctx, "SELECT count(*) FROM "+c.relation(physical)+` WHERE NOT "_og_deleted" AND "_og_partition"=$1`, part).Scan(&got); err != nil || got != want {
			t.Fatalf("effective SQL versions in %s: %d, %v; want %d", part, got, err, want)
		}
	}
	assertVersions("p1", 0)
	assertVersions("p2", 2)
	assertVersions("_default", 2)
	deleted, err = c.Delete(ctx, NewDeleteOption(name).WithInt64IDs("id", []int64{99, 99, 1000}))
	require.Falsef(t, err != nil || deleted.DeleteCount != 2, "%v %v", deleted, err)
	partitionWriteLabels(t, c, name, "p2", []string{})
	partitionWriteLabels(t, c, name, "_default", []string{})
	assertVersions("p2", 0)
	assertVersions("_default", 0)
	_, err = c.Delete(ctx, NewDeleteOption(name).WithPartition("unknown").WithInt64IDs("id", []int64{99}))
	require.Falsef(t, !errors.Is(err, ErrNotFound), "%v", err)
}

func TestPartitionWriteNamespaceRejectedBeforeSQL(t *testing.T) {
	c := new(Client)
	ctx := context.Background()
	schema := testSchema()
	record := &collectionRecord{collection: &entity.Collection{Name: "items", Schema: schema}}
	option := NewRowBasedInsertOption("items", map[string]any{"id": int64(1), "label": "namespace", "vector": []float32{1, 0}}).WithNamespace("ns")
	req, err := option.InsertRequest(record.collection)
	require.NoError(t, err)
	if err = validateInsertRequest(req, record.collection.Name); !errors.Is(err, ErrUnsupported) {
		t.Fatal("namespace was not rejected before SQL", err)
	}
	if _, err = c.Delete(ctx, NewDeleteOption("items").WithNamespace("ns").WithInt64IDs("id", []int64{1})); !errors.Is(err, ErrUnsupported) {
		t.Fatal("delete namespace was not rejected before SQL", err)
	}
}
