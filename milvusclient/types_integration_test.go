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
	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/index"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
	"github.com/stretchr/testify/require"
	"reflect"
	"strings"
	"testing"
)

func TestAutoIDWritebackErrorRetainsCommittedResult(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "auto_writeback"
	schema := entity.NewSchema().WithAutoID(true).WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true).WithIsAutoID(true)).WithField(entity.NewField().WithName("vector").WithDataType(entity.FieldTypeFloatVector).WithDim(2))
	require.NoError(t, c.CreateCollection(ctx, official.NewCreateCollectionOption(name, schema)))
	t.Cleanup(func() { _ = c.DropCollection(ctx, official.NewDropCollectionOption(name)) })
	type badRow struct {
		ID     int       `milvus:"name:id"`
		Vector []float32 `milvus:"name:vector"`
	}
	row := &badRow{Vector: []float32{1, 0}}
	result, err := c.Insert(ctx, official.NewRowBasedInsertOption(name, row))
	require.Falsef(t, err == nil || !strings.Contains(err.Error(), "committed") || result.InsertCount != 1 || result.IDs == nil || result.IDs.Len() != 1, "%v %v", result, err)
	stats, err := c.GetCollectionStats(ctx, official.NewGetCollectionStatsOption(name))
	require.Falsef(t, err != nil || stats["row_count"] != "1", "%v %v", stats, err)
}

func TestAutoIDCollections(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	for _, kind := range []entity.FieldType{entity.FieldTypeInt64, entity.FieldTypeVarChar} {
		name := "auto_integer"
		if kind == entity.FieldTypeVarChar {
			name = "auto_string"
		}
		schema := testSchema().WithAutoID(true)
		schema.Fields[0].WithDataType(kind).WithIsAutoID(true)
		if kind == entity.FieldTypeVarChar {
			schema.Fields[0].WithMaxLength(64)
		}
		require.NoError(t, c.CreateCollection(ctx, official.NewCreateCollectionOption(name, schema)))
		if _, err := c.CreateIndex(ctx, official.NewCreateIndexOption(name, "vector", index.NewFlatIndex(entity.L2))); err != nil {
			t.Fatal(err)
		}
		if _, err := c.LoadCollection(ctx, official.NewLoadCollectionOption(name)); err != nil {
			t.Fatal(err)
		}
		inserted, err := c.Insert(ctx, official.NewColumnBasedInsertOption(name).WithVarcharColumn("label", []string{"one", "two"}).WithFloatVectorColumn("vector", 2, [][]float32{{1, 2}, {2, 3}}))
		require.NoError(t, err)
		require.Falsef(t, inserted.InsertCount != 2 || inserted.IDs.Len() != 2 || inserted.IDs.Type() != kind, "%v", inserted)
		a, _ := inserted.IDs.Get(0)
		b, _ := inserted.IDs.Get(1)
		require.Falsef(t, a == b, "%v", "duplicate automatic IDs")
		rows, err := c.Query(ctx, official.NewQueryOption(name).WithOutputFields("id", "label"))
		require.Falsef(t, err != nil || rows.Len() != 2, "%v %v", rows, err)
		err = c.DropCollection(ctx, official.NewDropCollectionOption(name))
		require.NoError(t, err)
	}
}
func TestScalarTypeRoundtrip(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	schema := testSchema()
	schema.WithField(entity.NewField().WithName("flag").WithDataType(entity.FieldTypeBool)).WithField(entity.NewField().WithName("i8").WithDataType(entity.FieldTypeInt8)).WithField(entity.NewField().WithName("i16").WithDataType(entity.FieldTypeInt16)).WithField(entity.NewField().WithName("i32").WithDataType(entity.FieldTypeInt32)).WithField(entity.NewField().WithName("f32").WithDataType(entity.FieldTypeFloat)).WithField(entity.NewField().WithName("f64").WithDataType(entity.FieldTypeDouble))
	require.NoError(t, c.CreateCollection(ctx, official.NewCreateCollectionOption("scalars", schema)))
	fastCreateCleanup(t, c, "scalars")
	typesSQLLoad(t, c, "scalars")
	cols := []column.Column{column.NewColumnInt64("id", []int64{1}), column.NewColumnVarChar("label", []string{"标量"}), column.NewColumnFloatVector("vector", 2, [][]float32{{1, 2}}), column.NewColumnBool("flag", []bool{true}), column.NewColumnInt8("i8", []int8{-128}), column.NewColumnInt16("i16", []int16{32767}), column.NewColumnInt32("i32", []int32{-2147483648}), column.NewColumnFloat("f32", []float32{1.2345678}), column.NewColumnDouble("f64", []float64{1.2345678901234567})}
	if _, err := c.Insert(ctx, official.NewColumnBasedInsertOption("scalars", cols...)); err != nil {
		t.Fatal(err)
	}
	rows, err := c.Query(ctx, official.NewQueryOption("scalars").WithOutputFields("*"))
	require.Falsef(t, err != nil || rows.Len() != 1, "%v %v", rows, err)
	for _, col := range cols {
		want, e := col.Get(0)
		require.Falsef(t, e != nil, "%v", e)
		got, e := rows.GetColumn(col.Name()).Get(0)
		require.Falsef(t, e != nil, "%v", e)
		if col.Type() != entity.FieldTypeFloatVector && got != want {
			t.Fatalf("%s: %v != %v", col.Name(), got, want)
		}
	}
}

func TestNullableDefaultAndJSON(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "nullable_json"
	schema := testSchema().WithField(entity.NewField().WithName("age").WithDataType(entity.FieldTypeInt64).WithNullable(true)).WithField(entity.NewField().WithName("fallback").WithDataType(entity.FieldTypeVarChar).WithMaxLength(64).WithDefaultValueString("默认")).WithField(entity.NewField().WithName("payload").WithDataType(entity.FieldTypeJSON).WithNullable(true))
	require.NoError(t, c.CreateCollection(ctx, official.NewCreateCollectionOption(name, schema)))
	typesSQLLoad(t, c, name)
	ages, err := column.NewNullableColumnInt64("age", []int64{10}, []bool{true, false})
	require.NoError(t, err)
	payload := column.NewColumnJSONBytes("payload", [][]byte{[]byte(`{"text":"中文'","n":9007199254740993}`), []byte(`null`)})
	opt := official.NewColumnBasedInsertOption(name).WithInt64Column("id", []int64{1, 2}).WithVarcharColumn("label", []string{"one", "two"}).WithFloatVectorColumn("vector", 2, [][]float32{{1, 2}, {2, 3}}).WithColumns(ages, payload)
	if _, err = c.Insert(ctx, opt); err != nil {
		t.Fatal(err)
	}
	rows, err := c.Query(ctx, official.NewQueryOption(name).WithOutputFields("*"))
	require.Falsef(t, err != nil || rows.Len() != 2, "%v %v", rows, err)
	isNull, err := rows.GetColumn("age").IsNull(1)
	require.Falsef(t, err != nil || !isNull, "%v %v", isNull, err)
	isNull, err = rows.GetColumn("payload").IsNull(1)
	require.Falsef(t, err != nil || isNull, "%v %v %v", "JSON null became SQL null", isNull, err)
	value, err := rows.GetColumn("fallback").GetAsString(0)
	require.Falsef(t, err != nil || value != "默认", "%v %v", value, err)
	raw, err := rows.GetColumn("payload").Get(0)
	require.NoError(t, err)
	var decoded map[string]json.RawMessage
	if err = json.Unmarshal(raw.([]byte), &decoded); err != nil || string(decoded["n"]) != "9007199254740993" {
		t.Fatal(decoded, err)
	}
	if _, err = c.Insert(ctx, official.NewColumnBasedInsertOption(name).WithInt64Column("id", []int64{3}).WithVarcharColumn("label", []string{"missing"}).WithFloatVectorColumn("vector", 2, [][]float32{{1, 1}})); err != nil {
		t.Fatal(err)
	}
	last, err := c.Get(ctx, official.NewQueryOption(name).WithIDs(column.NewColumnInt64("id", []int64{3})).WithOutputFields("age", "payload", "fallback"))
	require.NoError(t, err)
	for _, field := range []string{"age", "payload"} {
		n, e := last.GetColumn(field).IsNull(0)
		require.Falsef(t, e != nil || !n, "%v %v %v", field, n, e)
	}
	err = c.DropCollection(ctx, official.NewDropCollectionOption(name))
	require.NoError(t, err)
}
func TestArrayTypeRoundtrip(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "arrays"
	schema := testSchema()
	schema.WithField(entity.NewField().WithName("numbers").WithDataType(entity.FieldTypeArray).WithElementType(entity.FieldTypeInt64).WithMaxCapacity(4)).WithField(entity.NewField().WithName("tags").WithDataType(entity.FieldTypeArray).WithElementType(entity.FieldTypeVarChar).WithMaxCapacity(4).WithMaxLength(16))
	require.NoError(t, c.CreateCollection(ctx, official.NewCreateCollectionOption(name, schema)))
	typesSQLLoad(t, c, name)
	numbers := column.NewColumnInt64Array("numbers", [][]int64{{9007199254740993, -1}, {}})
	tags := column.NewColumnVarCharArray("tags", [][]string{{"中文", "x'"}, {}})
	if _, err := c.Insert(ctx, official.NewColumnBasedInsertOption(name).WithInt64Column("id", []int64{1, 2}).WithVarcharColumn("label", []string{"one", "two"}).WithFloatVectorColumn("vector", 2, [][]float32{{1, 2}, {2, 3}}).WithColumns(numbers, tags)); err != nil {
		t.Fatal(err)
	}
	rows, err := c.Query(ctx, official.NewQueryOption(name).WithOutputFields("*"))
	require.Falsef(t, err != nil || rows.Len() != 2, "%v %v", rows, err)
	got, err := rows.GetColumn("numbers").Get(0)
	require.Falsef(t, err != nil || !reflect.DeepEqual(got, []int64{9007199254740993, -1}), "%v %v", got, err)
	empty, err := rows.GetColumn("tags").Get(1)
	require.Falsef(t, err != nil || len(empty.([]string)) != 0, "%v %v", empty, err)
	err = c.DropCollection(ctx, official.NewDropCollectionOption(name))
	require.NoError(t, err)
}

func TestDynamicFieldRoundtrip(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "dynamic"
	require.NoError(t, c.CreateCollection(ctx, official.NewCreateCollectionOption(name, testSchema().WithDynamicFieldEnabled(true))))
	typesSQLLoad(t, c, name)
	opt := official.NewColumnBasedInsertOption(name).WithInt64Column("id", []int64{1, 2}).WithVarcharColumn("label", []string{"one", "two"}).WithFloatVectorColumn("vector", 2, [][]float32{{1, 2}, {2, 3}}).WithVarcharColumn("color", []string{"red", "blue"}).WithInt64Column("score", []int64{3, 4})
	if _, err := c.Insert(ctx, opt); err != nil {
		t.Fatal(err)
	}
	rows, err := c.Get(ctx, official.NewQueryOption(name).WithIDs(column.NewColumnInt64("id", []int64{1})).WithOutputFields("color", "score"))
	require.NoError(t, err)
	color, err := rows.GetColumn("color").GetAsString(0)
	require.Falsef(t, err != nil || color != "red", "%v %v", color, err)
	score, err := rows.GetColumn("score").GetAsInt64(0)
	require.Falsef(t, err != nil || score != 3, "%v %v", score, err)
	all, err := c.Query(ctx, official.NewQueryOption(name).WithOutputFields("*"))
	require.Falsef(t, err != nil || all.GetColumn("$meta") == nil, "%v %v", all, err)
	row, err := all.Row(0)
	require.Falsef(t, err != nil || row["id"] != int64(1) || row["color"] != "red" || row["label"] != "one", "%v %v", row, err)
	hits, err := c.Search(ctx, official.NewSearchOption(name, 1, []entity.Vector{entity.FloatVector{2, 3}}).WithANNSField("vector").WithOutputFields("color"))
	require.NoError(t, err)
	color, err = hits[0].GetColumn("color").GetAsString(0)
	require.Falsef(t, err != nil || color != "blue", "%v %v", color, err)
	row, err = hits[0].Row(0)
	require.Falsef(t, err != nil || row["id"] != int64(2) || row["color"] != "blue", "%v %v", row, err)
	err = c.DropCollection(ctx, official.NewDropCollectionOption(name))
	require.NoError(t, err)
}

func typesSQLLoad(t *testing.T, c *Client, name string) {
	t.Helper()
	ctx := context.Background()
	_, err := c.CreateIndex(ctx, official.NewCreateIndexOption(name, "vector", index.NewFlatIndex(entity.L2)))
	require.NoError(t, err)
	_, err = c.LoadCollection(ctx, official.NewLoadCollectionOption(name))
	require.NoError(t, err)
}
