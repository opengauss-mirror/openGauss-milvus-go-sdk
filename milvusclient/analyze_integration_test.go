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

	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/index"
)

func TestAnalyzeCollectionRefreshesStatisticsBeforeLoadInCurrentDatabase(t *testing.T) {
	c := integrationClient(t)
	c.db.SetMaxOpenConns(1)
	c.db.SetMaxIdleConns(1)
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	const database, collection, alias = "analyze_scope", "analyze_target", "analyze_alias"
	newLogicalDatabase(t, c, database)
	require.NoError(t, c.UseDatabase(ctx, NewUseDatabaseOption(database)))
	require.NoError(t, c.CreateCollection(ctx, NewCreateCollectionOption(collection, testSchema())))
	t.Cleanup(func() {
		ctx := context.Background()
		if err := c.UseDatabase(ctx, NewUseDatabaseOption(database)); err != nil {
			t.Error(err)
			return
		}
		if err := c.DropCollection(ctx, NewDropCollectionOption(collection)); err != nil {
			t.Error(err)
		}
	})
	require.NoError(t, c.CreateAlias(ctx, NewCreateAliasOption(collection, alias)))
	t.Cleanup(func() {
		ctx := context.Background()
		if err := c.UseDatabase(ctx, NewUseDatabaseOption(database)); err != nil {
			t.Error(err)
			return
		}
		if err := c.DropAlias(ctx, NewDropAliasOption(alias)); err != nil {
			t.Error(err)
		}
	})
	_, err := c.Insert(ctx, NewColumnBasedInsertOption(collection,
		column.NewColumnInt64("id", []int64{1, 2, 3}),
		column.NewColumnVarChar("label", []string{"one", "two", "three"}),
		column.NewColumnFloatVector("vector", 2, [][]float32{{1, 0}, {2, 0}, {3, 0}})))
	require.NoError(t, err)
	if _, err = c.CreateIndex(ctx, NewCreateIndexOption(collection, "vector", index.NewFlatIndex(entity.IP))); err != nil {
		t.Fatal(err)
	}
	schema := c.schema
	physical := collectionPhysicalName(t, c, collection)
	hasStatistics := func() bool {
		t.Helper()
		var found bool
		require.NoError(t, c.db.QueryRowContext(ctx, `SELECT EXISTS(SELECT 1 FROM pg_catalog.pg_stats WHERE schemaname=$1 AND tablename=$2 AND attname='id')`, schema, physical).Scan(&found))
		return found
	}
	startingStatistics := hasStatistics()
	err = c.UseDatabase(ctx, NewUseDatabaseOption("default"))
	require.NoError(t, err)
	if err = c.AnalyzeCollection(ctx, collection); !errors.Is(err, ErrNotFound) {
		t.Fatal(err)
	}
	require.Falsef(t, hasStatistics() != startingStatistics, "%v", "request in another logical database changed statistics")
	err = c.UseDatabase(ctx, NewUseDatabaseOption(database))
	require.NoError(t, err)
	if err = c.AnalyzeCollection(ctx, alias); err != nil {
		var server *pq.Error
		if errors.As(err, &server) {
			t.Logf("analyze SQLSTATE %s: %s", server.Code, server.Message)
		} else {
			t.Logf("analyze cause: %v", errors.Unwrap(err))
		}
		t.Fatal(err)
	}
	require.Falsef(t, !hasStatistics(), "%v", "ANALYZE did not produce planner statistics")
	state, err := c.GetLoadState(ctx, NewGetLoadStateOption(collection))
	require.Falsef(t, err != nil || state.State != entity.LoadStateNotLoad, "%v %v", state, err)
	stats, err := c.GetCollectionStats(ctx, NewGetCollectionStatsOption(collection))
	require.Falsef(t, err != nil || stats["row_count"] != "3", "%v %v", stats, err)
	if _, err = c.DescribeIndex(ctx, NewDescribeIndexOption(collection, "vector")); err != nil {
		t.Fatal(err)
	}
	require.Falsef(t, c.db.Stats().InUse != 0, "%v", "AnalyzeCollection retained the only pooled connection")
}

func TestAnalyzeCollectionIgnoresClearedCommentAndRejectsMissingTable(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	const collection = "analyze_missing_table"
	require.NoError(t, c.CreateCollection(ctx, NewCreateCollectionOption(collection, testSchema())))
	fastCreateCleanup(t, c, collection)
	physical := collectionPhysicalName(t, c, collection)
	table := c.relation(physical)
	if _, err := c.db.ExecContext(ctx, "COMMENT ON TABLE "+table+" IS NULL"); err != nil {
		t.Fatal(err)
	}
	if err := c.AnalyzeCollection(ctx, collection); err != nil {
		t.Fatalf("AnalyzeCollection should not depend on per-op obj_description comparison: %v", err)
	}
	if _, err := c.db.ExecContext(ctx, "DROP TABLE "+table+" RESTRICT"); err != nil {
		t.Fatal(err)
	}
	if err := c.AnalyzeCollection(ctx, collection); !errors.Is(err, ErrConflict) {
		t.Fatalf("expected ErrConflict for missing physical table, got %v", err)
	}
	if err := c.DropCollection(ctx, NewDropCollectionOption(collection)); err != nil {
		t.Fatalf("DropCollection should clean up catalog after missing physical table: %v", err)
	}
}
