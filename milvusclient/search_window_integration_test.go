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
	"testing"
	"time"

	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/index"
)

func TestSearchSQLPhysicalWindowAndTieVersion(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	const name = "ordinary_search_physical_window"
	require.NoError(t, c.CreateCollection(ctx, NewCreateCollectionOption(name, testSchema())))
	fastCreateCleanup(t, c, name)
	if _, err := c.Insert(ctx, NewColumnBasedInsertOption(name).
		WithInt64Column("id", []int64{1, 1, 2}).
		WithVarcharColumn("label", []string{"old", "near", "other"}).
		WithFloatVectorColumn("vector", 2, [][]float32{{0, 0}, {1, 0}, {4, 0}})); err != nil {
		t.Fatal(err)
	}
	createIndexAndLoad(t, c, name, "vector", index.NewFlatIndex(entity.L2))
	for _, tc := range []struct {
		offset, size, count int
		id                  int64
	}{{0, 2, 1, 1}, {1, 1, 0, 0}, {1, 2, 1, 2}} {
		req := NewSearchOption(name, tc.size, []entity.Vector{entity.FloatVector{0, 0}}).
			WithANNSField("vector").WithOffset(tc.offset).WithOutputFields("label")
		rows, err := c.Search(ctx, req)
		if err != nil || len(rows) != 1 || rows[0].Len() != tc.count {
			t.Fatalf("offset=%d limit=%d: %v %v", tc.offset, tc.size, rows, err)
		}
		if tc.count != 0 {
			if id, err := rows[0].IDs.GetAsInt64(0); err != nil || id != tc.id {
				t.Fatal(id, err)
			}
		}
	}
	if _, err := c.Insert(ctx, NewColumnBasedInsertOption(name).
		WithInt64Column("id", []int64{1}).
		WithVarcharColumn("label", []string{"newest tie"}).
		WithFloatVectorColumn("vector", 2, [][]float32{{0, 0}})); err != nil {
		t.Fatal(err)
	}
	results, err := c.Search(ctx, NewSearchOption(name, 2, []entity.Vector{entity.FloatVector{0, 0}, entity.FloatVector{4, 0}}).
		WithANNSField("vector").WithFilter("id == 1").WithOutputFields("label"))
	require.Falsef(t, err != nil || len(results) != 2 || results[0].Len() != 1, "%v %v", results, err)
	label, err := results[0].GetColumn("label").GetAsString(0)
	require.Falsef(t, err != nil || label != "newest tie", "%v %v", label, err)
}

func TestSearchSQLMaxNQPreservesOrder(t *testing.T) {
	c := integrationClient(t)
	ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
	defer cancel()
	const name = "ordinary_search_max_nq"
	hybridSQLFixture(t, c, name)
	inputs := make([]entity.Vector, 16385)
	for i := range inputs {
		if i%2 == 0 {
			inputs[i] = entity.FloatVector{1, 0}
		} else {
			inputs[i] = entity.FloatVector{4, 0}
		}
	}
	begin := time.Now()
	results, err := c.Search(ctx, NewSearchOption(name, 1, inputs[:16384]).WithANNSField("a"))
	if err != nil || len(results) != 16384 {
		t.Fatal(len(results), err)
	}
	t.Logf("NQ=16384, topK=1 elapsed %s", time.Since(begin))
	for i, result := range results {
		require.Falsef(t, result.Len() != 1, "group %d: %v", i, result)
		id, err := result.IDs.GetAsInt64(0)
		want := []int64{1, 11}[i%2]
		if id != want || err != nil || result.Scores[0] != 0 {
			t.Fatalf("group %d: id %d score %v err %v", i, id, result.Scores, err)
		}
	}
	if _, err := c.Search(ctx, NewSearchOption(name, 1, inputs).WithANNSField("a")); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal("request above NQ limit", err)
	}
}
