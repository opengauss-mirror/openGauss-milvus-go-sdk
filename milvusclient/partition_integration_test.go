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
	"database/sql"
	"errors"
	"github.com/stretchr/testify/require"
	"reflect"
	"testing"
	"time"

	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/index"
)

func partitionCollection(t *testing.T, c *Client, name string) {
	t.Helper()
	ctx := context.Background()
	require.NoError(t, c.CreateCollection(ctx, NewCreateCollectionOption(name, testSchema())))
	fastCreateCleanup(t, c, name)
	for _, p := range []string{"p1", "p2"} {
		require.NoError(t, c.CreatePartition(ctx, NewCreatePartitionOption(name, p)))
	}
	task, err := c.CreateIndex(ctx, NewCreateIndexOption(name, "vector", index.NewFlatIndex(entity.L2)))
	require.NoError(t, err)
	err = task.Await(ctx)
	require.NoError(t, err)
}
func partitionInsert(t *testing.T, c *Client, name, part string, id int64) {
	t.Helper()
	label := part
	if label == "" {
		label = defaultPartitionName
	}
	r, err := c.Insert(context.Background(), NewRowBasedInsertOption(name, map[string]any{"id": id, "label": label, "vector": []float32{float32(id), 0}}).WithPartition(part))
	require.Falsef(t, err != nil || r.InsertCount != 1, "%v %v", r, err)
}
func TestPartitionLifecycleAndLoadedDrop(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	partitionCollection(t, c, "parts")
	names, err := c.ListPartitions(ctx, NewListPartitionOption("parts"))
	require.Falsef(t, err != nil || !reflect.DeepEqual(names, []string{"_default", "p1", "p2"}), "%v %v", names, err)
	if err = c.DropPartition(ctx, NewDropPartitionOption("parts", "_default")); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
	exists, err := c.HasPartition(ctx, NewHasPartitionOption("parts", "missing"))
	require.Falsef(t, err != nil || exists, "%v %v", exists, err)
	partitionInsert(t, c, "parts", "p1", 2)
	task, err := c.LoadPartitions(ctx, NewLoadPartitionsOption("parts", "p1"))
	require.NoError(t, err)
	err = task.Await(ctx)
	require.NoError(t, err)
	if err = c.DropPartition(ctx, NewDropPartitionOption("parts", "p1")); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
	err = c.ReleasePartitions(ctx, NewReleasePartitionsOptions("parts", "p1"))
	require.NoError(t, err)
	err = c.DropPartition(ctx, NewDropPartitionOption("parts", "p1"))
	require.NoError(t, err)
	exists, err = c.HasPartition(ctx, NewHasPartitionOption("parts", "p1"))
	require.Falsef(t, err != nil || exists, "%v %v", exists, err)
	if _, err = c.GetPartitionStats(ctx, NewGetPartitionStatsOption("parts", "p1")); !errors.Is(err, ErrNotFound) {
		t.Fatal(err)
	}
}

func TestPartitionCreationInheritsActiveCollection(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	partitionCollection(t, c, "new_parts")
	if _, err := c.LoadPartitions(ctx, NewLoadPartitionsOption("new_parts", "p1")); err != nil {
		t.Fatal(err)
	}
	for _, phase := range []struct {
		name   string
		loaded bool
	}{{"after_partial", true}, {"after_release", false}, {"after_full", true}} {
		if phase.name == "after_release" {
			require.NoError(t, c.ReleaseCollection(ctx, NewReleaseCollectionOption("new_parts")))
		}
		if phase.name == "after_full" {
			if _, err := c.LoadCollection(ctx, NewLoadCollectionOption("new_parts")); err != nil {
				t.Fatal(err)
			}
		}
		require.NoError(t, c.CreatePartition(ctx, NewCreatePartitionOption("new_parts", phase.name)))
		state, err := c.GetLoadState(ctx, NewGetLoadStateOption("new_parts", phase.name))
		want := entity.LoadStateNotLoad
		if phase.loaded {
			want = entity.LoadStateLoaded
		}
		if err != nil || state.State != want {
			t.Fatalf("%s state=%v err=%v want=%v", phase.name, state, err, want)
		}
		if phase.loaded {
			partitionInsert(t, c, "new_parts", phase.name, 7)
			got, err := c.Query(ctx, NewQueryOption("new_parts").WithPartitions(phase.name).WithOutputFields("id"))
			require.Falsef(t, err != nil || got.Len() != 1, "%v %v", got, err)
		}
	}
	if err := c.DropPartition(ctx, NewDropPartitionOption("new_parts", "missing")); err != nil {
		t.Fatal("unknown drop must be idempotent", err)
	}
}
func TestPartitionPartialReadAndCollectionLoadRelease(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	partitionCollection(t, c, "partial")
	for i, p := range []string{"", "p1", "p2"} {
		partitionInsert(t, c, "partial", p, int64(i+1))
	}
	if _, err := c.LoadPartitions(ctx, NewLoadPartitionsOption("partial", "p1")); err != nil {
		t.Fatal(err)
	}
	result, err := c.Query(ctx, NewQueryOption("partial").WithFilter("id >= 0").WithOutputFields("id"))
	require.Falsef(t, err != nil || result.Len() != 1, "%v %v", result, err)
	id, err := result.GetColumn("id").GetAsInt64(0)
	require.Falsef(t, err != nil || id != 2, "%v %v", id, err)
	if _, err = c.Query(ctx, NewQueryOption("partial").WithPartitions("p2").WithOutputFields("id")); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
	got, err := c.Get(ctx, NewQueryOption("partial").WithIDs(column.NewColumnInt64("id", []int64{1, 2, 3})).WithPartitions("p1").WithOutputFields("id"))
	require.Falsef(t, err != nil || got.Len() != 1, "%v %v", got, err)
	search, err := c.Search(ctx, NewSearchOption("partial", 3, []entity.Vector{entity.FloatVector{0, 0}}).WithPartitions("p1").WithANNSField("vector"))
	require.Falsef(t, err != nil || len(search) != 1 || search[0].ResultCount != 1, "%v %v", search, err)
	state, err := c.GetLoadState(ctx, NewGetLoadStateOption("partial", "p1"))
	require.Falsef(t, err != nil || state.State != entity.LoadStateLoaded, "%v %v", state, err)
	if _, err = c.LoadCollection(ctx, NewLoadCollectionOption("partial")); err != nil {
		t.Fatal(err)
	}
	got, err = c.Query(ctx, NewQueryOption("partial").WithOutputFields("id"))
	require.Falsef(t, err != nil || got.Len() != 3, "%v %v", got, err)
	err = c.ReleasePartitions(ctx, NewReleasePartitionsOptions("partial", "p1"))
	require.NoError(t, err)
	got, err = c.Query(ctx, NewQueryOption("partial").WithOutputFields("id"))
	require.Falsef(t, err != nil || got.Len() != 2, "%v %v", got, err)
	err = c.ReleaseCollection(ctx, NewReleaseCollectionOption("partial"))
	require.NoError(t, err)
	if _, err = c.Query(ctx, NewQueryOption("partial").WithOutputFields("id")); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
}
func TestPartitionUnknownWriteDoesNotCreateAndStatsStayScoped(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	partitionCollection(t, c, "scoped")
	before, err := c.ListPartitions(ctx, NewListPartitionOption("scoped"))
	require.NoError(t, err)
	_, err = c.Insert(ctx, NewRowBasedInsertOption("scoped", map[string]any{"id": int64(77), "label": "missing", "vector": []float32{77, 0}}).WithPartition("missing"))
	require.Falsef(t, !errors.Is(err, ErrNotFound), "%v", err)
	after, err := c.ListPartitions(ctx, NewListPartitionOption("scoped"))
	require.Falsef(t, err != nil || !reflect.DeepEqual(before, after), "%v %v %v", before, after, err)
	partitionInsert(t, c, "scoped", "p1", 1)
	partitionInsert(t, c, "scoped", "p2", 2)
	for _, p := range []string{"p1", "p2"} {
		stats, e := c.GetPartitionStats(ctx, NewGetPartitionStatsOption("scoped", p))
		require.Falsef(t, e != nil || stats["row_count"] != "1", "%v %v %v", p, stats, e)
	}
	err = c.DropPartition(ctx, NewDropPartitionOption("scoped", "p1"))
	require.NoError(t, err)
	if _, err = c.LoadPartitions(ctx, NewLoadPartitionsOption("scoped", "p2")); err != nil {
		t.Fatal(err)
	}
	result, err := c.Query(ctx, NewQueryOption("scoped").WithPartitions("p2").WithOutputFields("id"))
	require.Falsef(t, err != nil || result.Len() != 1, "%v %v", result, err)
}
func TestPartitionCatalogReinitializationPreservesPartialLoad(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	partitionCollection(t, c, "preserve")
	if _, err := c.LoadPartitions(ctx, NewLoadPartitionsOption("preserve", "p1")); err != nil {
		t.Fatal(err)
	}
	err := c.transaction(ctx, "partition reinitialization", false, func(tx *sql.Tx) error {
		if err := c.ensureCatalogTx(ctx, tx); err != nil {
			return err
		}
		record, err := c.collection(ctx, tx, "preserve", false)
		if err != nil {
			return err
		}
		states, err := c.collectionPartitionStates(ctx, tx, record)
		if err != nil {
			return err
		}
		if !reflect.DeepEqual(states, map[string]bool{"_default": false, "p1": true, "p2": false}) {
			return errors.New("catalog reinitialization changed partial loaded state")
		}
		return nil
	})
	require.NoError(t, err)
}

// Keep the first lookup open while a second connection changes the catalog.
// Taking a row lock during the first lookup would block the concurrent change.
func TestPartitionWriteRechecksDefinitionAndAlias(t *testing.T) {
	c := integrationClient(t)
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	partitionCollection(t, c, "recheck_one")
	partitionCollection(t, c, "recheck_two")
	const alias = "recheck_alias"
	require.NoError(t, c.CreateAlias(ctx, NewCreateAliasOption("recheck_one", alias)))
	t.Cleanup(func() { _ = c.DropAlias(context.Background(), NewDropAliasOption(alias)) })
	tx, err := c.beginCollectionTx(ctx, c.db.BeginTx, false)
	require.NoError(t, err)
	defer tx.Rollback()
	before, err := c.collection(ctx, tx, alias, false)
	require.NoError(t, err)
	require.NoError(t, c.DropPartition(ctx, NewDropPartitionOption("recheck_one", "p1")))
	after, err := c.lockWriteTarget(ctx, tx, "Insert", alias, before)
	require.NoError(t, err)
	_, err = c.partitionForWrite(ctx, tx, after, "p1")
	require.ErrorIs(t, err, ErrNotFound)
	require.NoError(t, tx.Rollback())
	tx, err = c.beginCollectionTx(ctx, c.db.BeginTx, false)
	require.NoError(t, err)
	defer tx.Rollback()
	before, err = c.collection(ctx, tx, alias, false)
	require.NoError(t, err)
	require.NoError(t, c.AlterAlias(ctx, NewAlterAliasOption(alias, "recheck_two")))
	_, err = c.lockWriteTarget(ctx, tx, "Insert", alias, before)
	require.ErrorIs(t, err, ErrConflict)
}
