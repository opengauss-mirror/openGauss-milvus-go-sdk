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
	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/index"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
	"github.com/stretchr/testify/require"
	"slices"
	"testing"
)

func TestIndexAndLoadManagement(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "management"
	require.NoError(t, c.CreateCollection(ctx, official.NewCreateCollectionOption(name, testSchema())))
	task, err := c.CreateIndex(ctx, official.NewCreateIndexOption(name, "vector", index.NewFlatIndex(entity.L2)).WithIndexName("vector_idx"))
	require.NoError(t, err)
	err = task.Await(ctx)
	require.NoError(t, err)
	names, err := c.ListIndexes(ctx, official.NewListIndexOption(name))
	require.Falsef(t, err != nil || len(names) != 1 || names[0] != "vector_idx", "%v %v", names, err)
	description, err := c.DescribeIndex(ctx, official.NewDescribeIndexOption(name, "vector_idx"))
	require.Falsef(t, err != nil || description.Params()["metric_type"] != "L2", "%v %v", description, err)
	state, err := c.GetLoadState(ctx, official.NewGetLoadStateOption(name))
	require.Falsef(t, err != nil || state.State != entity.LoadStateNotLoad, "%v %v", state, err)
	load, err := c.LoadCollection(ctx, official.NewLoadCollectionOption(name))
	require.NoError(t, err)
	err = load.Await(ctx)
	require.NoError(t, err)
	state, err = c.GetLoadState(ctx, official.NewGetLoadStateOption(name))
	require.Falsef(t, err != nil || state.State != entity.LoadStateLoaded, "%v %v", state, err)
	refresh, err := c.RefreshLoad(ctx, official.NewRefreshLoadOption(name))
	require.NoError(t, err)
	err = refresh.Await(ctx)
	require.NoError(t, err)
	flush, err := c.Flush(ctx, official.NewFlushOption(name))
	require.NoError(t, err)
	err = flush.Await(ctx)
	require.NoError(t, err)
	stats, err := c.GetCollectionStats(ctx, official.NewGetCollectionStatsOption(name))
	require.Falsef(t, err != nil || stats["row_count"] != "0", "%v %v", stats, err)
	err = c.ReleaseCollection(ctx, official.NewReleaseCollectionOption(name))
	require.NoError(t, err)
	if _, err = c.Query(ctx, official.NewQueryOption(name)); err == nil {
		t.Fatal("released collection remains readable")
	}
	err = c.DropIndex(ctx, official.NewDropIndexOption(name, "vector_idx"))
	require.NoError(t, err)
	if _, err = c.DescribeIndex(ctx, official.NewDescribeIndexOption(name, "vector_idx")); !errors.Is(err, ErrNotFound) {
		t.Fatal(err)
	}
	err = c.DropCollection(ctx, official.NewDropCollectionOption(name))
	require.NoError(t, err)
}

func TestIndexInspectionVerifiesOnlyMatches(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	const name = "unrelated_index_missing"
	schema := testSchema().WithField(entity.NewField().WithName("other").WithDataType(entity.FieldTypeFloatVector).WithDim(2))
	require.NoError(t, c.CreateCollection(ctx, NewCreateCollectionOption(name, schema)))
	fastCreateCleanup(t, c, name)
	annTestCreateIndex(t, c, name, index.NewHNSWIndex(entity.L2, 8, 64))
	ann, _ := annTestReadMetadata(t, c, name)
	_, err := c.CreateIndex(ctx, NewCreateIndexOption(name, "other", index.NewFlatIndex(entity.L2)).WithIndexName("flat"))
	require.NoError(t, err)
	_, err = c.db.ExecContext(ctx, "DROP INDEX "+c.relation(ann.Physical))
	require.NoError(t, err)
	got, err := c.ListIndexes(ctx, NewListIndexOption(name).WithFieldName("other"))
	require.NoError(t, err)
	require.Equal(t, []string{"flat"}, got)
	_, err = c.DescribeIndex(ctx, NewDescribeIndexOption(name, "flat"))
	require.NoError(t, err)
	_, err = c.ListIndexes(ctx, NewListIndexOption(name))
	require.ErrorIs(t, err, ErrConflict)
	_, err = c.DescribeIndex(ctx, NewDescribeIndexOption(name, "nearest"))
	require.ErrorIs(t, err, ErrConflict)
}

func TestListIndexesFiltersByField(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	const name = "list_indexes_by_field"
	schema := testSchema().WithField(entity.NewField().WithName("other_vector").WithDataType(entity.FieldTypeFloatVector).WithDim(2))
	require.NoError(t, c.CreateCollection(ctx, NewCreateCollectionOption(name, schema)))
	fastCreateCleanup(t, c, name)

	for _, item := range []struct{ field, indexName string }{
		{"vector", "vector_l2"},
		{"other_vector", "second_l2"},
	} {
		task, err := c.CreateIndex(ctx, NewCreateIndexOption(name, item.field, index.NewFlatIndex(entity.L2)).WithIndexName(item.indexName))
		require.NoError(t, err)
		err = task.Await(ctx)
		require.NoError(t, err)
	}
	if _, err := c.CreateIndex(ctx, NewCreateIndexOption(name, "vector", index.NewFlatIndex(entity.IP)).
		WithIndexName("vector_ip")); !errors.Is(err, ErrConflict) {
		t.Fatalf("second index on the same field: got %v, want ErrConflict", err)
	}

	for _, tc := range []struct {
		name, field string
		want        []string
	}{
		{"unfiltered", "", []string{"second_l2", "vector_l2"}},
		{"matching_field", "vector", []string{"vector_l2"}},
		{"other_indexed_field", "other_vector", []string{"second_l2"}},
		{"unindexed_field", "label", nil},
		{"nonexistent_field", "absent", nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := c.ListIndexes(ctx, NewListIndexOption(name).WithFieldName(tc.field))
			if err != nil || !slices.Equal(got, tc.want) {
				t.Fatalf("field %q: got %v, %v, want %v", tc.field, got, err, tc.want)
			}
		})
	}
}
