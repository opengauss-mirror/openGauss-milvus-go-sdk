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
	"encoding/json"
	"errors"
	"github.com/stretchr/testify/require"
	"reflect"
	"testing"

	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/index"
)

func TestBM25SQLPublicUnsupportedIndexAndSearchOptionsPreserveState(t *testing.T) {
	c := integrationClient(t)
	f := bm25MutationNew(t, c, false, false)
	ctx := context.Background()
	f.insert(t, []int64{1}, []string{"database transaction"}, "")
	f.indexAndLoad(t)
	require.NoError(t, c.ReleaseCollection(ctx, NewReleaseCollectionOption(f.name)))
	for _, definition := range []index.Index{index.NewSparseWANDIndex(entity.BM25, 0), index.NewSparseInvertedIndex(entity.BM25, .1)} {
		before := f.snapshot(t)
		task, err := c.CreateIndex(ctx, NewCreateIndexOption(f.name, f.generated, definition).WithIndexName("unsupported"))
		require.Falsef(t, !errors.Is(err, ErrUnsupported) || task != nil, "%v %v", task, err)
		if after := f.snapshot(t); !reflect.DeepEqual(before, after) {
			t.Fatal("unsupported index changed state")
		}
	}
	task, err := c.LoadCollection(ctx, NewLoadCollectionOption(f.name))
	require.NoError(t, err)
	err = task.Await(ctx)
	require.NoError(t, err)
	for _, params := range []map[string]any{{"radius": 0.1}, {"drop_ratio_search": 0.1}, {"ef": 8}} {
		before := f.snapshot(t)
		encoded, err := json.Marshal(params)
		require.NoError(t, err)
		option := NewSearchOption(f.name, 3, []entity.Vector{entity.Text("database")}).WithANNSField(f.generated).WithSearchParam("params", string(encoded))
		result, err := c.Search(ctx, option)
		require.Falsef(t, !errors.Is(err, ErrUnsupported) || result != nil, "%v %v %v", params, result, err)
		if after := f.snapshot(t); !reflect.DeepEqual(before, after) {
			t.Fatal("unsupported search changed state")
		}
	}
}
