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
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
)

func TestUpsertFullPartialArraysAndRollback(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "upsert_manual"
	schema := testSchema().WithDynamicFieldEnabled(true).WithField(entity.NewField().WithName("optional").WithDataType(entity.FieldTypeInt64).WithNullable(true).WithDefaultValueLong(7)).WithField(entity.NewField().WithName("numbers").WithDataType(entity.FieldTypeArray).WithElementType(entity.FieldTypeInt64).WithMaxCapacity(8))
	require.NoError(t, c.CreateCollection(ctx, official.NewCreateCollectionOption(name, schema)))
	t.Cleanup(func() { _ = c.DropCollection(ctx, official.NewDropCollectionOption(name)) })
	createIndexAndLoad(t, c, name, "vector", index.NewFlatIndex(entity.L2))
	row := func(id int64, label string) map[string]any {
		return map[string]any{"id": id, "label": label, "vector": []float32{1, 0}, "optional": int64(1), "numbers": []int64{1, 2, 2}, "keep": "retained", "change": "old"}
	}
	if _, err := c.Insert(ctx, official.NewRowBasedInsertOption(name, row(1, "old"), row(1, "latest"), row(2, "keep"))); err != nil {
		t.Fatal(err)
	}
	full := row(1, "replaced")
	delete(full, "optional")
	delete(full, "keep")
	result, err := c.Upsert(ctx, official.NewRowBasedInsertOption(name, full))
	require.Falsef(t, err != nil || result.UpsertCount != 1, "%v %v", result, err)
	queried, err := c.Query(ctx, official.NewQueryOption(name).WithFilter("id == 1").WithOutputFields("*"))
	require.Falsef(t, err != nil || queried.Len() != 1, "%v %v", queried, err)
	value, _ := queried.GetColumn("optional").Get(0)
	require.Falsef(t, value != int64(7), "%v", value)
	if _, err = c.Upsert(ctx, official.NewRowBasedInsertOption(name, map[string]any{"id": int64(1), "optional": nil, "change": "new", "added": true}).WithPartialUpdate(true)); err != nil {
		t.Fatal(err)
	}
	for _, value := range []int64{3, 4} {
		if _, err = c.Upsert(ctx, official.NewColumnBasedInsertOption(name, column.NewColumnInt64("id", []int64{1}), column.NewColumnInt64Array("numbers", [][]int64{{value}})).WithArrayAppend("numbers")); err != nil {
			t.Fatal(err)
		}
	}
	if _, err = c.Upsert(ctx, official.NewColumnBasedInsertOption(name, column.NewColumnInt64("id", []int64{1}), column.NewColumnInt64Array("numbers", [][]int64{{2}})).WithArrayRemove("numbers")); err != nil {
		t.Fatal(err)
	}
	queried, err = c.Query(ctx, official.NewQueryOption(name).WithFilter("id == 1").WithOutputFields("*"))
	require.NoError(t, err)
	numbers, _ := queried.GetColumn("numbers").Get(0)
	require.Falsef(t, !reflect.DeepEqual(numbers, []int64{1, 3, 4}), "%v", numbers)
	label, _ := queried.GetColumn("label").Get(0)
	optional, _ := queried.GetColumn("optional").Get(0)
	require.Falsef(t, label != "replaced" || optional != int64(7), "%v %v", label, optional)
	if _, err = c.Upsert(ctx, official.NewRowBasedInsertOption(name, row(1, "duplicate first"), row(1, "duplicate second"))); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
	// Missing required fields on a new manual key reject the entire transaction.
	if _, err = c.Upsert(ctx, official.NewRowBasedInsertOption(name, map[string]any{"id": int64(1), "label": "must rollback"}, map[string]any{"id": int64(9), "label": "missing vector"}).WithPartialUpdate(true)); err == nil {
		t.Fatal("incomplete new row accepted")
	}
	queried, err = c.Query(ctx, official.NewQueryOption(name).WithFilter("id == 1").WithOutputFields("label"))
	require.NoError(t, err)
	label, _ = queried.GetColumn("label").Get(0)
	require.Falsef(t, label != "replaced", "%v", label)
	if _, err = c.Upsert(ctx, official.NewColumnBasedInsertOption(name, column.NewColumnInt64("id", []int64{1})).WithPartition("p").WithPartialUpdate(true)); !errors.Is(err, ErrNotFound) {
		t.Fatal(err)
	}
}

func TestUpsertAutomaticPrimaryKeys(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	for _, kind := range []entity.FieldType{entity.FieldTypeInt64, entity.FieldTypeVarChar} {
		name := "upsert_auto_int"
		if kind == entity.FieldTypeVarChar {
			name = "upsert_auto_string"
		}
		schema := testSchema().WithAutoID(true)
		schema.Fields[0].WithDataType(kind).WithIsAutoID(true)
		if kind == entity.FieldTypeVarChar {
			schema.Fields[0].WithMaxLength(64)
		}
		require.NoError(t, c.CreateCollection(ctx, official.NewCreateCollectionOption(name, schema)))
		t.Cleanup(func() { _ = c.DropCollection(ctx, official.NewDropCollectionOption(name)) })
		if _, err := c.CreateIndex(ctx, official.NewCreateIndexOption(name, "vector", index.NewFlatIndex(entity.L2))); err != nil {
			t.Fatal(err)
		}
		if _, err := c.LoadCollection(ctx, official.NewLoadCollectionOption(name)); err != nil {
			t.Fatal(err)
		}
		inserted, err := c.Insert(ctx, official.NewColumnBasedInsertOption(name).WithVarcharColumn("label", []string{"old"}).WithFloatVectorColumn("vector", 2, [][]float32{{1, 0}}))
		require.NoError(t, err)
		oldKey, _ := inserted.IDs.Get(0)
		for _, partial := range []bool{false, true} {
			if _, err := c.Upsert(ctx, official.NewRowBasedInsertOption(name, map[string]any{"label": "missing locator", "vector": []float32{2, 0}}).WithPartialUpdate(partial)); !errors.Is(err, ErrInvalidArgument) {
				t.Fatal(partial, err)
			}
		}
		full := map[string]any{"id": oldKey, "label": "replaced", "vector": []float32{2, 0}}
		replaced, err := c.Upsert(ctx, official.NewRowBasedInsertOption(name, full).WithKeepAutoIDPk(true))
		require.Falsef(t, err != nil || replaced.UpsertCount != 1, "%v %v", replaced, err)
		newKey, _ := replaced.IDs.Get(0)
		require.Falsef(t, newKey == oldKey || full["id"] != oldKey, "%v %v %v %v", "upsert must return a new key without mutating input", oldKey, newKey, full)
		partial := map[string]any{"id": newKey, "label": "partial"}
		updated, err := c.Upsert(ctx, official.NewRowBasedInsertOption(name, partial).WithKeepAutoIDPk(true).WithPartialUpdate(true))
		require.NoError(t, err)
		updatedKey, _ := updated.IDs.Get(0)
		require.Falsef(t, updatedKey != newKey, "%v %v", updatedKey, newKey)
		missing := map[string]any{"id": oldKey, "label": "retired"}
		if _, err = c.Upsert(ctx, official.NewRowBasedInsertOption(name, missing).WithKeepAutoIDPk(true).WithPartialUpdate(true)); !errors.Is(err, ErrInvalidArgument) {
			t.Fatal(err)
		}
		queried, err := c.Query(ctx, official.NewQueryOption(name).WithOutputFields("*"))
		require.Falsef(t, err != nil || queried.Len() != 1, "%v %v", queried, err)
		label, _ := queried.GetColumn("label").Get(0)
		require.Falsef(t, label != "partial", "%v", label)
	}
}
