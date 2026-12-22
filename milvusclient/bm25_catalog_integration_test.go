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
	"encoding/json"
	"testing"

	"encoding/base64"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"
	"strconv"
)

func TestBM25SQLStoredSchemaMissingFunctionProtectsDrop(t *testing.T) {
	c := integrationClient(t)
	f := bm25MutationNew(t, c, false, false)
	f.insert(t, []int64{1, 2, 3}, []string{"database vector", "database transaction", "other"}, "")
	f.indexAndLoad(t)
	ctx := context.Background()
	require.NoError(t, c.ReleaseCollection(ctx, NewReleaseCollectionOption(f.name)))
	var original string
	var originalIndexes string
	require.NoError(t, c.db.QueryRowContext(ctx, "SELECT definition,indexes FROM "+c.relation(catalogName)+" WHERE name=$1", f.name).Scan(&original, &originalIndexes))
	restore := func() {
		_, err := c.db.ExecContext(ctx, "UPDATE "+c.relation(catalogName)+" SET definition=$1,indexes=$2 WHERE name=$3", original, originalIndexes, f.name)
		require.NoError(t, err)
	}
	t.Cleanup(restore)
	snapshot := func() [][][]sql.NullString {
		var result [][][]sql.NullString
		for _, query := range []string{
			"SELECT * FROM " + c.relation(f.physical) + ` ORDER BY "_og_row_id"`,
			"SELECT * FROM " + c.relation(bm25CorpusName(f.physical)) + ` ORDER BY "_og_row_id"`,
			"SELECT definition::text,indexes,loaded::text FROM " + c.relation(catalogName) + " WHERE name='" + f.name + "'",
			"SELECT c.relname,c.oid::text FROM pg_catalog.pg_class c JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace WHERE n.nspname='" + c.schema + "' ORDER BY c.relname",
		} {
			rows, err := bm25MutationRows(ctx, c.db, query)
			require.NoError(t, err)
			result = append(result, rows)
		}
		return result
	}
	for _, mode := range []string{"functions removed", "functions and flags removed", "index renamed", "index removed"} {
		t.Run(mode, func(t *testing.T) {
			wire := new(schemapb.CollectionSchema)
			var def collectionDefinition
			require.NoError(t, json.Unmarshal([]byte(original), &def))
			raw, err := base64.StdEncoding.DecodeString(def.LogicalSchema)
			require.NoError(t, err)
			require.NoError(t, proto.Unmarshal(raw, wire))
			var key string
			for _, field := range wire.Fields {
				if field.Name == f.generated {
					key = strconv.FormatInt(field.FieldID, 10)
				}
			}
			require.NotEmpty(t, key)
			definitions := map[string]json.RawMessage{}
			require.NoError(t, json.Unmarshal([]byte(originalIndexes), &definitions))
			switch mode {
			case "functions removed", "functions and flags removed":
				wire.Functions = nil
				if mode == "functions and flags removed" {
					for _, field := range wire.Fields {
						field.IsFunctionOutput = false
					}
				}
			case "index renamed":
				definitions["shadow"] = definitions[key]
				delete(definitions, key)
			case "index removed":
				delete(definitions, key)
			}
			damaged, err := proto.Marshal(wire)
			require.NoError(t, err)
			def.LogicalSchema = base64.StdEncoding.EncodeToString(damaged)
			encoded, err := json.Marshal(def)
			require.NoError(t, err)
			indexes, err := json.Marshal(definitions)
			require.NoError(t, err)
			_, err = c.db.ExecContext(ctx, "UPDATE "+c.relation(catalogName)+" SET definition=$1,indexes=$2 WHERE name=$3", string(encoded), string(indexes), f.name)
			require.NoError(t, err)
			before := snapshot()
			require.ErrorIs(t, c.DropCollection(ctx, NewDropCollectionOption(f.name)), ErrConflict)
			require.Equal(t, before, snapshot())
			restore()
		})
	}
}

func TestBM25DropCollectionMissingPhysicalProtectsExternalCorpus(t *testing.T) {
	c := integrationClient(t)
	f := bm25MutationNew(t, c, false, false)
	f.insert(t, []int64{1, 2}, []string{"database vector", "database transaction"}, "")
	f.indexAndLoad(t)
	ctx := context.Background()
	require.NoError(t, c.ReleaseCollection(ctx, NewReleaseCollectionOption(f.name)))

	corpusRel := c.relation(bm25CorpusName(f.physical))
	_, err := c.db.ExecContext(ctx, "DROP TABLE "+c.relation(f.physical)+" RESTRICT")
	require.NoError(t, err)
	_, err = c.db.ExecContext(ctx, "DROP TABLE "+corpusRel+" RESTRICT")
	require.NoError(t, err)

	t.Run("external table", func(t *testing.T) {
		_, err := c.db.ExecContext(ctx, "CREATE TABLE "+corpusRel+" (note TEXT NOT NULL)")
		require.NoError(t, err)
		t.Cleanup(func() {
			_, _ = c.db.ExecContext(ctx, "DROP TABLE IF EXISTS "+corpusRel+" RESTRICT")
		})
		_, err = c.db.ExecContext(ctx, "INSERT INTO "+corpusRel+" (note) VALUES ('keep-me')")
		require.NoError(t, err)

		require.ErrorIs(t, c.DropCollection(ctx, NewDropCollectionOption(f.name)), ErrConflict)

		var note string
		require.NoError(t, c.db.QueryRowContext(ctx, "SELECT note FROM "+corpusRel).Scan(&note))
		require.Equal(t, "keep-me", note)
		exists, err := c.HasCollection(ctx, NewHasCollectionOption(f.name))
		require.NoError(t, err)
		require.True(t, exists)

		_, err = c.db.ExecContext(ctx, "DROP TABLE "+corpusRel+" RESTRICT")
		require.NoError(t, err)
	})

	t.Run("external view", func(t *testing.T) {
		_, err := c.db.ExecContext(ctx, "CREATE VIEW "+corpusRel+" AS SELECT 1 AS ok")
		require.NoError(t, err)
		t.Cleanup(func() {
			_, _ = c.db.ExecContext(ctx, "DROP VIEW IF EXISTS "+corpusRel+" RESTRICT")
		})

		require.ErrorIs(t, c.DropCollection(ctx, NewDropCollectionOption(f.name)), ErrConflict)

		var ok int
		require.NoError(t, c.db.QueryRowContext(ctx, "SELECT ok FROM "+corpusRel).Scan(&ok))
		require.Equal(t, 1, ok)
		exists, err := c.HasCollection(ctx, NewHasCollectionOption(f.name))
		require.NoError(t, err)
		require.True(t, exists)

		_, err = c.db.ExecContext(ctx, "DROP VIEW "+corpusRel+" RESTRICT")
		require.NoError(t, err)
	})

	require.NoError(t, c.DropCollection(ctx, NewDropCollectionOption(f.name)))
	exists, err := c.HasCollection(ctx, NewHasCollectionOption(f.name))
	require.NoError(t, err)
	require.False(t, exists)
}
