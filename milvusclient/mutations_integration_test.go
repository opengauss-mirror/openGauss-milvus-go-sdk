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
	"testing"
)

func TestDeleteAndTruncate(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "mutations"
	require.NoError(t, c.CreateCollection(ctx, official.NewCreateCollectionOption(name, testSchema())))
	t.Cleanup(func() { _ = c.DropCollection(ctx, official.NewDropCollectionOption(name)) })
	if _, err := c.CreateIndex(ctx, official.NewCreateIndexOption(name, "vector", index.NewFlatIndex(entity.L2))); err != nil {
		t.Fatal(err)
	}
	if _, err := c.LoadCollection(ctx, official.NewLoadCollectionOption(name)); err != nil {
		t.Fatal(err)
	}
	if _, err := c.Insert(ctx, official.NewColumnBasedInsertOption(name).WithInt64Column("id", []int64{1, 1, 2}).WithVarcharColumn("label", []string{"match", "other", "keep"}).WithFloatVectorColumn("vector", 2, [][]float32{{1, 0}, {2, 0}, {3, 0}})); err != nil {
		t.Fatal(err)
	}
	deleted, err := c.Delete(ctx, official.NewDeleteOption(name).WithExpr(`label == "match"`))
	require.Falsef(t, err != nil || deleted.DeleteCount != 1, "%v %v", deleted, err)
	rows, err := c.Query(ctx, official.NewQueryOption(name).WithOutputFields("id"))
	require.Falsef(t, err != nil || rows.Len() != 1, "%v %v", rows, err)
	count, err := c.Query(ctx, official.NewQueryOption(name).WithOutputFields("count(*)"))
	require.NoError(t, err)
	n, _ := count.GetColumn("count(*)").GetAsInt64(0)
	require.Falsef(t, n != 1, "%v", n)
	stats, err := c.GetCollectionStats(ctx, official.NewGetCollectionStatsOption(name))
	require.Falsef(t, err != nil || stats["row_count"] != "3", "%v %v", stats, err)
	_, err = c.Delete(ctx, official.NewDeleteOption(name))
	require.Falsef(t, !errors.Is(err, ErrInvalidArgument), "%v", err)
	err = c.TruncateCollection(ctx, official.NewTruncateCollectionOption(name))
	require.NoError(t, err)
	rows, err = c.Query(ctx, official.NewQueryOption(name))
	require.Falsef(t, err != nil || rows.Len() != 0, "%v %v", rows, err)
	defs, err := c.ListIndexes(ctx, official.NewListIndexOption(name))
	require.Falsef(t, err != nil || len(defs) != 1, "%v %v", defs, err)
}

func TestMutationSQLFailureRestoresRows(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "mutation_sql_rollback"
	require.NoError(t, c.CreateCollection(ctx, official.NewCreateCollectionOption(name, testSchema())))
	t.Cleanup(func() { _ = c.DropCollection(ctx, official.NewDropCollectionOption(name)) })
	if _, err := c.CreateIndex(ctx, official.NewCreateIndexOption(name, "vector", index.NewFlatIndex(entity.L2))); err != nil {
		t.Fatal(err)
	}
	if _, err := c.LoadCollection(ctx, official.NewLoadCollectionOption(name)); err != nil {
		t.Fatal(err)
	}
	if _, err := c.Insert(ctx, official.NewColumnBasedInsertOption(name).WithInt64Column("id", []int64{1, 2}).WithVarcharColumn("label", []string{"old", "keep"}).WithFloatVectorColumn("vector", 2, [][]float32{{1, 0}, {2, 0}})); err != nil {
		t.Fatal(err)
	}
	var physical string
	require.NoError(t, c.db.QueryRowContext(ctx, "SELECT physical_name FROM "+c.relation(catalogName)+" WHERE name=$1", name).Scan(&physical))
	if _, err := c.db.ExecContext(ctx, "ALTER TABLE "+c.relation(physical)+` ADD CONSTRAINT prevent_delete CHECK (NOT "_og_deleted")`); err != nil {
		t.Fatal(err)
	}
	_, err := c.Delete(ctx, official.NewDeleteOption(name).WithInt64IDs("id", []int64{1, 2}))
	var dbErr *Error
	require.Falsef(t, !errors.As(err, &dbErr) || dbErr.SQLState() != "23514", "%v %v", "delete constraint", err)
	if _, err = c.db.ExecContext(ctx, "ALTER TABLE "+c.relation(physical)+" DROP CONSTRAINT prevent_delete"); err != nil {
		t.Fatal(err)
	}
	if _, err = c.db.ExecContext(ctx, "ALTER TABLE "+c.relation(physical)+` ADD CONSTRAINT reject_label CHECK (label <> 'reject')`); err != nil {
		t.Fatal(err)
	}
	_, err = c.Upsert(ctx, official.NewColumnBasedInsertOption(name).WithInt64Column("id", []int64{1}).WithVarcharColumn("label", []string{"reject"}).WithFloatVectorColumn("vector", 2, [][]float32{{3, 0}}))
	require.Falsef(t, !errors.As(err, &dbErr) || dbErr.SQLState() != "23514", "%v %v", "upsert post-retire constraint", err)
	rows, err := c.Query(ctx, official.NewQueryOption(name).WithOutputFields("id", "label"))
	require.Falsef(t, err != nil || rows.Len() != 2, "%v %v", rows, err)
	label, _ := rows.GetColumn("label").GetAsString(0)
	require.Falsef(t, label != "old", "%v", label)
	stats, err := c.GetCollectionStats(ctx, official.NewGetCollectionStatsOption(name))
	require.Falsef(t, err != nil || stats["row_count"] != "2", "%v %v", stats, err)
	for _, expr := range []string{"true", "id>0 or true"} {
		if _, err := c.Delete(ctx, official.NewDeleteOption(name).WithExpr(expr)); !errors.Is(err, ErrInvalidArgument) {
			t.Fatal(expr, err)
		}
	}
}
