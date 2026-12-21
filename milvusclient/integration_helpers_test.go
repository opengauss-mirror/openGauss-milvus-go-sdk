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
	"database/sql"
	"errors"
	"fmt"
	"testing"
	"time"

	"github.com/milvus-io/milvus/client/v3/index"
	"github.com/stretchr/testify/require"
)

func cleanupSQLCollection(t *testing.T, c *Client, name string, timeout time.Duration) {
	t.Helper()
	// Register only after creation. Follow the physical collection across
	// renames and never adopt a replacement at the original name.
	physical := collectionPhysicalName(t, c, name)
	database := c.databaseName
	t.Cleanup(func() {
		ctx, cancel := context.WithTimeout(context.Background(), timeout)
		defer cancel()
		previous := c.databaseName
		if previous != database {
			if err := c.UseDatabase(ctx, NewUseDatabaseOption(database)); err != nil {
				if !errors.Is(err, ErrNotFound) {
					t.Error(err)
				}
				return
			}
			defer func() {
				if err := c.UseDatabase(ctx, NewUseDatabaseOption(previous)); err != nil {
					t.Error(err)
				}
			}()
		}
		var name string
		err := c.db.QueryRowContext(ctx, "SELECT name FROM "+c.relation(catalogName)+" WHERE physical_name=$1", physical).Scan(&name)
		if errors.Is(err, sql.ErrNoRows) {
			return
		}
		if err != nil {
			t.Error(err)
			return
		}
		if err = c.ReleaseCollection(ctx, NewReleaseCollectionOption(name)); err != nil {
			t.Error(err)
		}
		if err = c.DropCollection(ctx, NewDropCollectionOption(name)); err != nil {
			t.Error(err)
		}
	})
}

func fastCreateCleanup(t *testing.T, c *Client, name string) {
	t.Helper()
	cleanupSQLCollection(t, c, name, 30*time.Second)
}

func collectionPhysicalName(t *testing.T, c *Client, name string) string {
	t.Helper()
	var physical string
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	require.NoError(t, c.db.QueryRowContext(ctx, "SELECT physical_name FROM "+c.relation(catalogName)+" WHERE name=$1", name).Scan(&physical))
	return physical
}

func createIndexAndLoad(t *testing.T, c *Client, name, field string, idx index.Index) {
	t.Helper()
	ctx := context.Background()
	task, err := c.CreateIndex(ctx, NewCreateIndexOption(name, field, idx))
	require.NoError(t, err)
	require.NoError(t, task.Await(ctx))
	load, err := c.LoadCollection(ctx, NewLoadCollectionOption(name))
	require.NoError(t, err)
	require.NoError(t, load.Await(ctx))
}

func relationExists(t *testing.T, c *Client, schema, name string) bool {
	t.Helper()
	var exists bool
	require.NoError(t, c.db.QueryRowContext(context.Background(), "SELECT EXISTS(SELECT 1 FROM pg_catalog.pg_class r JOIN pg_catalog.pg_namespace n ON n.oid=r.relnamespace WHERE n.nspname=$1 AND r.relname=$2)", schema, name).Scan(&exists))
	return exists
}

// schemaCatalogSnapshot captures all schema relations (including sequences and
// indexes), collection catalog rows, and partition catalog rows so a failed
// later step cannot leave hidden artifacts.
func schemaCatalogSnapshot(t *testing.T, c *Client) [][]string {
	t.Helper()
	ctx := context.Background()
	require.NoError(t, c.ensureCatalog(ctx))
	queries := []string{
		"SELECT r.relname,r.relkind::text FROM pg_catalog.pg_class r JOIN pg_catalog.pg_namespace n ON n.oid=r.relnamespace WHERE n.nspname=$1 ORDER BY r.relname",
		"SELECT name,physical_name,indexes,loaded::text FROM " + c.relation(catalogName) + " ORDER BY name",
		"SELECT collection_physical,name,loaded::text FROM " + c.relation(partitionCatalogName) + " ORDER BY collection_physical,name",
	}
	result := make([][]string, len(queries))
	for i, query := range queries {
		var args []any
		if i == 0 {
			args = append(args, c.schema)
		}
		rows, err := c.db.QueryContext(ctx, query, args...)
		require.NoError(t, err)
		columns, err := rows.Columns()
		if err != nil {
			rows.Close()
			t.Fatal(err)
		}
		for rows.Next() {
			values := make([]string, len(columns))
			dest := make([]any, len(columns))
			for j := range values {
				dest[j] = &values[j]
			}
			if err = rows.Scan(dest...); err != nil {
				rows.Close()
				t.Fatal(err)
			}
			result[i] = append(result[i], fmt.Sprint(values))
		}
		err = rows.Err()
		rows.Close()
		require.NoError(t, err)
	}
	return result
}
