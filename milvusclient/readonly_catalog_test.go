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
	"database/sql/driver"
	"fmt"
	"strings"
	"sync"
	"testing"

	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
	"github.com/stretchr/testify/require"
)

func TestMetaTableCacheLifecycleAndEviction(t *testing.T) {
	c := &Client{
		schema:     "root_schema",
		baseSchema: "root_schema",
		metaReady:  make(map[metaTableKey]bool),
	}

	require.False(t, c.hasCachedMetaTable("root_schema", catalogName))
	require.False(t, c.hasAllCatalogMetaReady("root_schema"))

	c.markMetaTableReady("root_schema", catalogName)
	c.markMetaTableReady("root_schema", aliasCatalogName)
	require.True(t, c.hasAllCatalogMetaReady("root_schema"))

	c.markMetaTableReady("db_other", catalogName)
	c.invalidateSchemaMeta("db_other")
	require.False(t, c.hasCachedMetaTable("db_other", catalogName))
	require.True(t, c.hasAllCatalogMetaReady("root_schema"))

	// Permission denied must not evict verified metadata existence.
	c.maybeEvictMetaCacheOnError(&pq.Error{Code: "42501"})
	require.True(t, c.hasAllCatalogMetaReady("root_schema"))

	// Missing relation or missing schema clears cache so next call re-probes pg_class.
	c.maybeEvictMetaCacheOnError(fmt.Errorf("wrapped: %w", &pq.Error{Code: "42P01"}))
	require.False(t, c.hasCachedMetaTable("root_schema", catalogName))
	require.False(t, c.hasAllCatalogMetaReady("root_schema"))

	c.markMetaTableReady("root_schema", catalogName)
	c.maybeEvictMetaCacheOnError(&pq.Error{Code: "3F000"})
	require.False(t, c.hasCachedMetaTable("root_schema", catalogName))
}

func TestMetaTableCacheConcurrentAccess(t *testing.T) {
	c := &Client{metaReady: make(map[metaTableKey]bool)}
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			schema := fmt.Sprintf("schema_%d", id%2)
			for j := 0; j < 100; j++ {
				c.markMetaTableReady(schema, catalogName)
				_ = c.hasCachedMetaTable(schema, catalogName)
				_ = c.hasAllCatalogMetaReady(schema)
				if j%10 == 0 {
					c.invalidateSchemaMeta(schema)
				}
				if j%25 == 0 {
					c.clearMetaCache()
				}
			}
		}(i)
	}
	wg.Wait()
}

func TestDatabaseSchemaIdentity(t *testing.T) {
	const id = "0123456789abcdef0123456789abcdef"
	marker, err := databaseSchemaMarker("_og_db_" + id)
	require.NoError(t, err)
	require.Equal(t, "og_milvus:v1:database:"+id, marker)
	for _, name := range []string{"public", "_og_db_", "_og_db_" + id + "a", "_og_db_X" + id[1:]} {
		_, err = databaseSchemaMarker(name)
		require.ErrorIs(t, err, ErrConflict)
	}
}

type collectionRows struct{ fakeSessionRows }

func (rows *collectionRows) Columns() []string { return make([]string, len(rows.values)) }

type collectionSession struct {
	fakeSessionConn
	physical        string
	alias           string
	data            []byte
	sequenceLockErr error
}

func (session *collectionSession) Connect(context.Context) (driver.Conn, error) { return session, nil }
func (session *collectionSession) Driver() driver.Driver                        { return nil }
func (session *collectionSession) BeginTx(_ context.Context, _ driver.TxOptions) (driver.Tx, error) {
	return session, nil
}
func (session *collectionSession) Begin() (driver.Tx, error) { return session, nil }
func (session *collectionSession) Commit() error             { return nil }
func (session *collectionSession) Rollback() error           { return nil }

func (session *collectionSession) ExecContext(_ context.Context, query string, args []driver.NamedValue) (driver.Result, error) {
	session.queries = append(session.queries, fakeSessionQuery{query: query, args: args})
	if strings.HasPrefix(query, "SELECT 1 FROM ") && session.sequenceLockErr != nil {
		return nil, session.sequenceLockErr
	}
	if strings.Contains(query, "(name,physical_name,definition)") {
		session.physical = args[1].Value.(string)
		session.data = []byte(args[2].Value.(string))
	}
	if strings.Contains(query, "(alias,collection_physical)") && args[1].Value == session.physical {
		session.alias = args[0].Value.(string)
	}
	if strings.HasPrefix(query, "DELETE FROM ") && strings.HasSuffix(query, " WHERE alias=$1") && args[0].Value == session.alias {
		session.alias = ""
	}
	return driver.RowsAffected(1), nil
}

func (session *collectionSession) trace() string {
	var statements []string
	for _, call := range session.queries {
		statements = append(statements, call.query)
	}
	return strings.Join(statements, "\n")
}

func collectionRow(values ...driver.Value) (driver.Rows, error) {
	return &collectionRows{fakeSessionRows{values: values, read: len(values) == 0}}, nil
}

func TestFirstCreatesShareRootSchemaLock(t *testing.T) {
	session := &collectionSession{}
	// Stop at the first catalog probe and inspect the lock acquired before it.
	session.handler = func(context.Context, string, []driver.NamedValue) (driver.Rows, error) {
		return nil, &pq.Error{Code: "42501"}
	}
	client := &Client{
		db: sql.OpenDB(session), schema: "root", baseSchema: "root",
		catalogGate: make(chan struct{}, 1),
	}
	defer client.db.Close()
	lock := func(err error) fakeSessionQuery {
		t.Helper()
		require.ErrorIs(t, err, ErrPermissionDenied)
		require.Len(t, session.queries, 2)
		first := session.queries[0]
		require.Contains(t, first.query, "pg_advisory_xact_lock")
		require.Len(t, first.args, 1)
		require.Equal(t, "root", first.args[0].Value)
		session.queries = nil
		return first
	}
	ctx := context.Background()
	registry := lock(client.CreateDatabase(ctx, NewCreateDatabaseOption("books")))
	catalog := lock(client.CreateCollection(ctx, NewCreateCollectionOption("books", scalarSchema())))
	require.Equal(t, registry, catalog)
}

func TestCollectionDropIdentity(t *testing.T) {
	for _, test := range []struct {
		name     string
		table    string
		sequence string
		autoID   bool
		conflict bool
	}{
		{"alias lifecycle", "aliased", "", false, false},
		{"owned table", "owned", "", false, false},
		{"ordinary table", "unmarked", "", false, true},
		{"another collection's table", "foreign", "", false, true},
		{"missing sequence", "owned", "", true, false},
		{"logical restore with new OIDs", "owned", "owned", true, false},
		{"orphan sequence", "", "owned", true, false},
		{"ordinary sequence", "owned", "unmarked", false, true},
		{"replaced sequence", "owned", "unmarked", true, true},
		{"another collection's sequence", "owned", "foreign", true, true},
		{"wrong kind", "", "table", true, true},
		{"concurrent replacement", "", "changed", true, true},
		{"sequence disappeared", "", "42P01", true, true},
		{"sequence changed kind", "", "42809", true, true},
		{"sequence schema disappeared", "", "3F000", true, true},
	} {
		t.Run(test.name, func(t *testing.T) {
			session := &collectionSession{}
			switch test.sequence {
			case "42P01", "42809", "3F000":
				session.sequenceLockErr = &pq.Error{Code: pq.ErrorCode(test.sequence)}
			}
			// Logical restore preserves comments but assigns new OIDs.
			const tableOID, sequenceOID int64 = 141, 142
			var tableMarker, sequenceMarker string
			session.handler = func(_ context.Context, query string, args []driver.NamedValue) (driver.Rows, error) {
				switch {
				case strings.HasPrefix(query, "SELECT col_description"):
					return collectionRow()
				case strings.HasPrefix(query, "SELECT $1::pg_catalog.regclass"):
					return collectionRow(int64(41))
				case strings.HasPrefix(query, "SELECT c.relkind"):
					if args[1].Value == catalogName {
						return collectionRow("r", catalogMarker)
					}
					return collectionRow("r", aliasCatalogMarker)
				case strings.HasPrefix(query, "SELECT collection_physical FROM "):
					return collectionRow(session.physical)
				case strings.HasPrefix(query, "SELECT physical_name FROM "):
					return collectionRow(session.physical)
				case strings.HasPrefix(query, "SELECT physical_name,"):
					if args[0].Value != "books" {
						return collectionRow()
					}
					return collectionRow(session.physical, session.data, false, "{}", "books")
				case strings.HasPrefix(query, "SELECT EXISTS(SELECT 1 FROM pg_catalog.pg_class"):
					return collectionRow(true)
				case strings.HasPrefix(query, "SELECT EXISTS"):
					switch {
					case strings.HasSuffix(query, " WHERE collection_physical=$1)"):
						return collectionRow(session.alias != "" && args[0].Value == session.physical)
					case strings.HasSuffix(query, " WHERE alias=$1)"):
						return collectionRow(args[0].Value == session.alias)
					}
					return collectionRow(false)
				case strings.HasPrefix(query, "SELECT r.relkind"):
					if args[1].Value == session.physical+"_auto" {
						switch test.sequence {
						case "":
							return collectionRow()
						case "table":
							return collectionRow("r", sequenceOID, sequenceMarker)
						case "unmarked":
							return collectionRow("S", sequenceOID, nil)
						case "foreign":
							return collectionRow("S", sequenceOID, "opengauss.milvus.go.auto.v1:other")
						}
						if test.table == "" && test.sequence == "owned" {
							return collectionRow("z", sequenceOID, sequenceMarker)
						}
						return collectionRow("S", sequenceOID, sequenceMarker)
					}
					if test.table == "" {
						return collectionRow()
					}
					return collectionRow("r")
				case strings.HasPrefix(query, "SELECT r.oid::bigint"):
					return collectionRow(tableOID)
				case strings.HasPrefix(query, "SELECT attname,pg_catalog.format_type"):
					require.Equal(t, tableOID, args[0].Value)
					return &stubSQLRows{cols: []string{"name", "type", "required"}, rows: [][]driver.Value{
						{"_og_row_id", "bigint", true}, {"_og_deleted", "boolean", true},
						{"_og_partition", "text", true}, {"_og_dynamic", "jsonb", true},
						{"f100", "bigint", true}, {"f101", "vector(2)", true},
					}}, nil
				case strings.HasPrefix(query, "SELECT pg_catalog.obj_description"):
					require.Equal(t, tableOID, args[0].Value)
					if test.table == "unmarked" {
						return collectionRow(nil)
					}
					if test.table == "foreign" {
						return collectionRow("opengauss.milvus.go.collection.v1:other")
					}
					return collectionRow(tableMarker)
				case strings.HasPrefix(query, "SELECT r.oid="):
					return collectionRow(test.sequence != "changed" && args[1].Value == sequenceOID && args[2].Value == sequenceMarker)
				default:
					return nil, fmt.Errorf("unexpected query: %s", query)
				}
			}
			client := &Client{
				db: sql.OpenDB(session), schema: "root", catalogReady: true,
				catalogGate: make(chan struct{}, 1), metaReady: make(map[metaTableKey]bool),
			}
			defer client.db.Close()
			for _, table := range []string{catalogName, aliasCatalogName} {
				client.markMetaTableReady(client.schema, table)
			}
			ctx := context.Background()
			schema := scalarSchema()
			schema.AutoID = test.autoID
			schema.Fields[0].AutoID = test.autoID
			require.NoError(t, client.CreateCollection(ctx, NewCreateCollectionOption("books", schema)))
			tableMarker = collectionTableIdentity(session.physical)
			sequenceMarker = collectionSequenceIdentity(session.physical)
			require.Contains(t, session.trace(), "COMMENT ON TABLE "+client.relation(session.physical)+" IS '"+tableMarker+"'")
			sequence := client.relation(session.physical + "_auto")
			if test.autoID {
				require.Contains(t, session.trace(), "COMMENT ON SEQUENCE "+sequence+" IS '"+sequenceMarker+"'")
				require.Contains(t, session.trace(), "ALTER SEQUENCE "+sequence+" OWNED BY ")
			}
			session.queries = nil
			if test.table == "aliased" {
				require.NoError(t, client.CreateAlias(ctx, NewCreateAliasOption("books", "current")))
				require.ErrorIs(t, client.DropCollection(ctx, NewDropCollectionOption("books")), ErrConflict)
				require.ErrorIs(t, client.DropCollection(ctx, NewDropCollectionOption("current")), ErrInvalidArgument)
				require.NotContains(t, session.trace(), "DROP ")
				require.NotContains(t, session.trace(), "DELETE FROM")
				require.NoError(t, client.DropAlias(ctx, NewDropAliasOption("current")))
				session.queries = nil
			}
			err := client.DropCollection(ctx, NewDropCollectionOption("books"))
			trace := session.trace()
			if test.sequence == "owned" || test.sequence == "changed" {
				require.Regexp(t, "(?s)SELECT 1 FROM .* LIMIT 0.*SELECT r.oid=", trace)
			}
			if test.table != "" {
				require.Regexp(t, "(?s)LOCK TABLE .* IN ACCESS EXCLUSIVE MODE.*SELECT pg_catalog.obj_description", trace)
			}
			if test.conflict {
				require.ErrorIs(t, err, ErrConflict)
				require.NotContains(t, trace, "DELETE FROM")
			} else {
				require.NoError(t, err)
				require.Contains(t, trace, "DELETE FROM "+client.relation(catalogName)+" WHERE physical_name=$1")
			}
			if test.table != "" && !test.conflict {
				require.Contains(t, trace, "DROP TABLE "+client.relation(session.physical)+" RESTRICT")
			} else {
				require.NotContains(t, trace, "DROP TABLE")
			}
			if test.sequence == "owned" {
				require.Contains(t, trace, "DROP SEQUENCE IF EXISTS "+sequence+" RESTRICT")
			} else {
				require.NotContains(t, trace, "DROP SEQUENCE")
			}
		})
	}
}

func TestFallbackDefaultPartitionSelection(t *testing.T) {
	loaded := map[string]bool{defaultPartitionName: true}
	selected, err := selectPartitionsForRead(loaded, nil)
	require.NoError(t, err)
	require.Equal(t, []string{defaultPartitionName}, selected)

	selected, err = selectPartitionsForRead(loaded, []string{defaultPartitionName})
	require.NoError(t, err)
	require.Equal(t, []string{defaultPartitionName}, selected)

	_, err = selectPartitionsForRead(loaded, []string{"p1"})
	require.ErrorIs(t, err, ErrNotFound)

	unloaded := map[string]bool{defaultPartitionName: false}
	_, err = selectPartitionsForRead(unloaded, nil)
	require.ErrorIs(t, err, ErrInvalidArgument)
}
