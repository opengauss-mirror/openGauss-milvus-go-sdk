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
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
	"github.com/stretchr/testify/require"
	"testing"
)

func TestAliasLifecycleAndStableRename(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	for _, name := range []string{"alias_first", "alias_second"} {
		require.NoError(t, c.CreateCollection(ctx, official.NewCreateCollectionOption(name, testSchema())))
		t.Cleanup(func() { _ = c.DropCollection(ctx, official.NewDropCollectionOption(name)) })
	}
	require.NoError(t, c.CreateAlias(ctx, official.NewCreateAliasOption("alias_first", "alias_current")))
	t.Cleanup(func() { _ = c.DropAlias(ctx, official.NewDropAliasOption("alias_current")) })
	if err := c.CreateCollection(ctx, official.NewCreateCollectionOption("alias_current", testSchema())); !errors.Is(err, ErrConflict) {
		t.Fatal(err)
	}
	desc, err := c.DescribeAlias(ctx, official.NewDescribeAliasOption("alias_current"))
	require.Falsef(t, err != nil || desc.CollectionName != "alias_first" || desc.DbName != "default", "%v %v", desc, err)
	before, err := c.DescribeCollection(ctx, NewDescribeCollectionOption("alias_current"))
	require.NoError(t, err)
	require.Positive(t, before.ID)
	err = c.RenameCollection(ctx, official.NewRenameCollectionOption("alias_first", "alias_renamed"))
	require.NoError(t, err)
	t.Cleanup(func() { _ = c.DropCollection(ctx, official.NewDropCollectionOption("alias_renamed")) })
	after, err := c.DescribeCollection(ctx, NewDescribeCollectionOption("alias_renamed"))
	require.NoError(t, err)
	require.Equal(t, before.ID, after.ID)
	require.Equal(t, "alias_renamed", after.Schema.CollectionName)
	desc, err = c.DescribeAlias(ctx, official.NewDescribeAliasOption("alias_current"))
	require.Falsef(t, err != nil || desc.CollectionName != "alias_renamed", "%v %v", desc, err)
	exists, err := c.HasCollection(ctx, official.NewHasCollectionOption("alias_current"))
	require.Falsef(t, err != nil || !exists, "%v %v", exists, err)
	err = c.AlterAlias(ctx, official.NewAlterAliasOption("alias_current", "alias_second"))
	require.NoError(t, err)
	aliases, err := c.ListAliases(ctx, official.NewListAliasesOption("alias_second"))
	require.Falsef(t, err != nil || len(aliases) != 1 || aliases[0] != "alias_current", "%v %v", aliases, err)
	err = c.DropAlias(ctx, official.NewDropAliasOption("alias_current"))
	require.NoError(t, err)
	if err = c.DropAlias(ctx, official.NewDropAliasOption("alias_current")); err != nil {
		t.Fatal("unknown drop must be idempotent", err)
	}
}
