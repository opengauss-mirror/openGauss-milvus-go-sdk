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

func TestTypedFiltersAndCount(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "typed_filters"
	schema := testSchema().WithField(entity.NewField().WithName("age").WithDataType(entity.FieldTypeInt64)).WithField(entity.NewField().WithName("payload").WithDataType(entity.FieldTypeJSON)).WithField(entity.NewField().WithName("tags").WithDataType(entity.FieldTypeArray).WithElementType(entity.FieldTypeVarChar).WithMaxCapacity(8).WithMaxLength(16))
	require.NoError(t, c.CreateCollection(ctx, official.NewCreateCollectionOption(name, schema)))
	t.Cleanup(func() { _ = c.DropCollection(ctx, official.NewDropCollectionOption(name)) })
	if _, err := c.CreateIndex(ctx, official.NewCreateIndexOption(name, "vector", index.NewFlatIndex(entity.L2))); err != nil {
		t.Fatal(err)
	}
	if _, err := c.LoadCollection(ctx, official.NewLoadCollectionOption(name)); err != nil {
		t.Fatal(err)
	}
	_, err := c.Insert(ctx, official.NewColumnBasedInsertOption(name).WithInt64Column("id", []int64{1, 2, 3}).WithVarcharColumn("label", []string{"中文'", "blue", "blue"}).WithInt64Column("age", []int64{10, 20, 30}).WithFloatVectorColumn("vector", 2, [][]float32{{1, 0}, {2, 0}, {3, 0}}).WithColumns(column.NewColumnJSONBytes("payload", [][]byte{[]byte(`{"n":9007199254740993,"list":[[1,2],3]}`), []byte(`{"n":2}`), []byte(`{"n":3}`)}), column.NewColumnVarCharArray("tags", [][]string{{"red", "x"}, {"blue"}, {}})))
	require.NoError(t, err)
	for _, test := range []struct {
		expr string
		want []int64
	}{
		{`age >= 20 and label like "bl%"`, []int64{2, 3}},
		{`not (age < 20 or id in [3])`, []int64{2}},
		{`age + 1 == 21`, []int64{2}},
		{`payload["n"] == 9007199254740993`, []int64{1}},
		{`json_contains(payload["list"],[1,2])`, []int64{1}},
		{`tags[0] == "red"`, []int64{1}},
		{`array_contains(tags,"red") and array_length(tags)==2`, []int64{1}},
	} {
		rows, e := c.Query(ctx, official.NewQueryOption(name).WithFilter(test.expr).WithOutputFields("id"))
		if e != nil {
			t.Fatalf("%s: %v", test.expr, e)
		}
		got := []int64{}
		for i := 0; i < rows.Len(); i++ {
			v, e := rows.GetColumn("id").GetAsInt64(i)
			require.Falsef(t, e != nil, "%v", e)
			got = append(got, v)
		}
		if !reflect.DeepEqual(got, test.want) {
			t.Fatalf("%s: %v != %v", test.expr, got, test.want)
		}
	}
	rows, err := c.Query(ctx, official.NewQueryOption(name).WithFilter("age >= {minimum} and id in {keys}").WithTemplateParam("minimum", int64(20)).WithTemplateParam("keys", []int64{1, 2}).WithOutputFields("id"))
	require.Falsef(t, err != nil || rows.Len() != 1, "%v %v", rows, err)
	count, err := c.Query(ctx, official.NewQueryOption(name).WithFilter("age >= 20").WithOutputFields("count(*)"))
	require.NoError(t, err)
	n, err := count.GetColumn("count(*)").GetAsInt64(0)
	require.Falsef(t, err != nil || n != 2, "%v %v", n, err)
	results, err := c.Search(ctx, official.NewSearchOption(name, 2, []entity.Vector{entity.FloatVector{1, 0}}).WithANNSField("vector").WithFilter("age >= {minimum}").WithTemplateParam("minimum", int64(20)))
	require.Falsef(t, err != nil || len(results) != 1 || results[0].IDs.Len() != 2, "%v %v", results, err)
	_, err = c.Query(ctx, official.NewQueryOption(name).WithFilter(`unknown_function(age)`))
	require.Falsef(t, !errors.Is(err, ErrUnsupported), "%v %v", "unsupported syntax", err)
	_, err = c.Query(ctx, official.NewQueryOption(name).WithFilter(`label == "x'; DROP TABLE x; --"`))
	require.Falsef(t, err != nil, "%v %v", "literal was parsed as SQL", err)
}
