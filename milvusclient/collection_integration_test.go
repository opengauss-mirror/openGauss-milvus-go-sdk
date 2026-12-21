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
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
	"github.com/stretchr/testify/require"
	"testing"
)

func testSchema() *entity.Schema {
	return entity.NewSchema().WithName("items").
		WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).
		WithField(entity.NewField().WithName("label").WithDataType(entity.FieldTypeVarChar).WithMaxLength(64)).
		WithField(entity.NewField().WithName("vector").WithDataType(entity.FieldTypeFloatVector).WithDim(2))
}
func TestCollectionLifecycle(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	require.NoError(t, c.CreateCollection(ctx, official.NewCreateCollectionOption("items", testSchema())))
	exists, err := c.HasCollection(ctx, official.NewHasCollectionOption("items"))
	require.Falsef(t, err != nil || !exists, "%v %v", exists, err)
	collection, err := c.DescribeCollection(ctx, official.NewDescribeCollectionOption("items"))
	require.NoError(t, err)
	require.Falsef(t, collection.Name != "items" || len(collection.Schema.Fields) != 3 || collection.Schema.PKField().Name != "id", "%v", "schema roundtrip failed")
	names, err := c.ListCollections(ctx, official.NewListCollectionOption())
	require.Falsef(t, err != nil || len(names) != 1 || names[0] != "items", "%v %v", names, err)
	if err = c.CreateCollection(ctx, official.NewCreateCollectionOption("items", testSchema())); !errors.Is(err, ErrConflict) {
		t.Fatalf("duplicate: %v", err)
	}
	err = c.DropCollection(ctx, official.NewDropCollectionOption("items"))
	require.NoError(t, err)
	exists, err = c.HasCollection(ctx, official.NewHasCollectionOption("items"))
	require.Falsef(t, err != nil || exists, "%v %v", exists, err)
}
func TestInvalidSchemaLeavesNoCollection(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	schema := testSchema()
	schema.Fields[2].WithDim(0)
	if err := c.CreateCollection(ctx, official.NewCreateCollectionOption("invalid", schema)); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
	exists, err := c.HasCollection(ctx, official.NewHasCollectionOption("invalid"))
	require.Falsef(t, err != nil || exists, "%v %v", exists, err)
	schema = testSchema()
	schema.Fields[0].WithName("_og_row_id")
	if err = c.CreateCollection(ctx, official.NewCreateCollectionOption("invalid", schema)); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
}
func TestUnsupportedCollectionParameter(t *testing.T) {
	c := integrationClient(t)
	err := c.CreateCollection(context.Background(), official.NewCreateCollectionOption("unsupported", testSchema()).WithShardNum(2))
	require.Falsef(t, !errors.Is(err, ErrUnsupported), "%v", err)
}
