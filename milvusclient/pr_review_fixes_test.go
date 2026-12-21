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

	"io"
	"strings"
	"sync"
	"testing"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/stretchr/testify/require"
)

type stubSQLQuery struct {
	query string
	args  []driver.Value
}

type stubSQLHandler func(query string, args []driver.Value) (cols []string, rows [][]driver.Value, err error)

type stubSQLDriver struct {
	mu      sync.Mutex
	queries []stubSQLQuery
	onQuery stubSQLHandler
	onExec  func(query string, args []driver.Value) (driver.Result, error)
}

func (s *stubSQLDriver) Connect(context.Context) (driver.Conn, error) { return &stubSQLConn{s: s}, nil }
func (s *stubSQLDriver) Driver() driver.Driver                        { return nil }

func (s *stubSQLDriver) recorded() []stubSQLQuery {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]stubSQLQuery(nil), s.queries...)
}

type stubSQLConn struct{ s *stubSQLDriver }

func (c *stubSQLConn) Prepare(string) (driver.Stmt, error) { return nil, driver.ErrSkip }
func (c *stubSQLConn) Close() error                        { return nil }
func (c *stubSQLConn) Begin() (driver.Tx, error)           { return &stubSQLTx{}, nil }
func (c *stubSQLConn) BeginTx(context.Context, driver.TxOptions) (driver.Tx, error) {
	return &stubSQLTx{}, nil
}
func (c *stubSQLConn) QueryContext(_ context.Context, query string, args []driver.NamedValue) (driver.Rows, error) {
	vals := make([]driver.Value, len(args))
	for i, a := range args {
		vals[i] = a.Value
	}
	c.s.mu.Lock()
	c.s.queries = append(c.s.queries, stubSQLQuery{query: query, args: vals})
	handler := c.s.onQuery
	c.s.mu.Unlock()
	if handler == nil {
		return &stubSQLRows{}, nil
	}
	cols, rows, err := handler(query, vals)
	if err != nil {
		return nil, err
	}
	return &stubSQLRows{cols: cols, rows: rows}, nil
}
func (c *stubSQLConn) ExecContext(_ context.Context, query string, args []driver.NamedValue) (driver.Result, error) {
	vals := make([]driver.Value, len(args))
	for i, a := range args {
		vals[i] = a.Value
	}
	c.s.mu.Lock()
	c.s.queries = append(c.s.queries, stubSQLQuery{query: query, args: vals})
	handler := c.s.onExec
	c.s.mu.Unlock()
	if handler == nil {
		return driver.RowsAffected(0), nil
	}
	return handler(query, vals)
}

type stubSQLTx struct{}

func (*stubSQLTx) Commit() error   { return nil }
func (*stubSQLTx) Rollback() error { return nil }

type stubSQLRows struct {
	cols []string
	rows [][]driver.Value
	pos  int
}

func (r *stubSQLRows) Columns() []string { return r.cols }
func (r *stubSQLRows) Close() error      { return nil }
func (r *stubSQLRows) Next(dest []driver.Value) error {
	if r.pos >= len(r.rows) {
		return io.EOF
	}
	copy(dest, r.rows[r.pos])
	r.pos++
	return nil
}

func newStubClient(t *testing.T, drv *stubSQLDriver) *Client {
	t.Helper()
	db := sql.OpenDB(drv)
	t.Cleanup(func() { _ = db.Close() })
	c := &Client{
		db:           db,
		schema:       "milvus_test",
		baseSchema:   "milvus_test",
		databaseName: "default",
		catalogReady: true,
		catalogGate:  make(chan struct{}, 1),
		done:         make(chan struct{}),
		fillfactor:   90,
		metaReady: map[metaTableKey]bool{
			{schema: "milvus_test", table: catalogName}:      true,
			{schema: "milvus_test", table: aliasCatalogName}: true,
		},
	}
	return c
}

func encodedStubSchema(t *testing.T, name string) []byte {
	t.Helper()
	s := entity.NewSchema().WithName(name).
		WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).
		WithField(entity.NewField().WithName("vec").WithDataType(entity.FieldTypeFloatVector).WithDim(2))
	for i, f := range s.Fields {
		f.ID = int64(i + 100)
	}
	data, err := newDefinition(s.ProtoMessage(), 2)
	require.NoError(t, err)
	return []byte(data)
}

func newAliasLockStubDriver(t *testing.T, phys string, schemaBytes []byte, requireForUpdate bool, onAliasLookup func(call int) [][]driver.Value) *stubSQLDriver {
	t.Helper()
	aliasCalls := 0
	return &stubSQLDriver{
		onQuery: func(query string, args []driver.Value) ([]string, [][]driver.Value, error) {
			if strings.Contains(query, "pg_catalog.pg_class") {
				if args[1] == catalogName {
					return []string{"relkind", "marker"}, [][]driver.Value{{"r", catalogMarker}}, nil
				}
				return []string{"relkind", "marker"}, [][]driver.Value{{"r", aliasCatalogMarker}}, nil
			}
			if strings.Contains(query, catalogName) && strings.Contains(query, "WHERE name=$1") {
				return []string{"physical_name", "definition", "loaded", "indexes", "name"}, nil, nil
			}
			if strings.Contains(query, aliasCatalogName) {
				aliasCalls++
				return []string{"collection_physical"}, onAliasLookup(aliasCalls), nil
			}
			wantPhysClause := "WHERE physical_name=$1"
			if requireForUpdate {
				wantPhysClause = "WHERE physical_name=$1 FOR UPDATE"
			}
			if strings.Contains(query, catalogName) && strings.Contains(query, wantPhysClause) {
				if requireForUpdate {
					require.Equal(t, phys, args[0])
				}
				return []string{"physical_name", "definition", "loaded", "indexes", "name"},
					[][]driver.Value{{phys, schemaBytes, false, "{}", "canonical_col"}}, nil
			}
			t.Fatalf("unexpected query: %s args=%v", query, args)
			return nil, nil, nil
		},
	}
}

func TestReadCollectionAliasLockPreservationAndReverify(t *testing.T) {
	schemaBytes := encodedStubSchema(t, "canonical_col")
	const phys = "_og_data_0123456789abcdef0123456789abcdef"

	t.Run("read_only_lock_empty_has_no_for_update_or_for_share", func(t *testing.T) {
		drv := newAliasLockStubDriver(t, phys, schemaBytes, false, func(int) [][]driver.Value {
			return [][]driver.Value{{phys}}
		})
		c := newStubClient(t, drv)
		tx, err := c.db.BeginTx(context.Background(), &sql.TxOptions{ReadOnly: true})
		require.NoError(t, err)
		defer tx.Rollback()

		rec, err := c.readCollection(context.Background(), tx, "my_alias", "", true)
		require.NoError(t, err)
		require.Equal(t, phys, rec.physical)
		require.Equal(t, "my_alias", rec.collection.Name)

		for _, q := range drv.recorded() {
			upper := strings.ToUpper(q.query)
			require.NotContains(t, upper, "FOR UPDATE", "read-only alias lookup must not use FOR UPDATE: %s", q.query)
			require.NotContains(t, upper, "FOR SHARE", "read-only alias lookup must not use FOR SHARE: %s", q.query)
		}
	})

	t.Run("write_lock_locks_by_physical_name_and_reverifies_alias", func(t *testing.T) {
		aliasCalls := 0
		drv := newAliasLockStubDriver(t, phys, schemaBytes, true, func(call int) [][]driver.Value {
			aliasCalls = call
			return [][]driver.Value{{phys}}
		})
		c := newStubClient(t, drv)
		tx, err := c.db.BeginTx(context.Background(), nil)
		require.NoError(t, err)
		defer tx.Rollback()

		rec, err := c.readCollection(context.Background(), tx, "my_alias", " FOR UPDATE", true)
		require.NoError(t, err)
		require.Equal(t, phys, rec.physical)
		require.Equal(t, "my_alias", rec.collection.Name)
		require.Equal(t, 2, aliasCalls, "write path must re-verify alias after locking physical row")
	})

	t.Run("write_lock_rejects_retargeted_alias_with_conflict", func(t *testing.T) {
		drv := newAliasLockStubDriver(t, phys, schemaBytes, true, func(call int) [][]driver.Value {
			if call == 1 {
				return [][]driver.Value{{phys}}
			}
			return [][]driver.Value{{"_og_data_other_physical"}}
		})
		c := newStubClient(t, drv)
		tx, err := c.db.BeginTx(context.Background(), nil)
		require.NoError(t, err)
		defer tx.Rollback()

		_, err = c.readCollection(context.Background(), tx, "my_alias", " FOR UPDATE", true)
		require.ErrorIs(t, err, ErrConflict)
	})

	t.Run("write_lock_rejects_deleted_alias_with_not_found", func(t *testing.T) {
		drv := newAliasLockStubDriver(t, phys, schemaBytes, true, func(call int) [][]driver.Value {
			if call == 1 {
				return [][]driver.Value{{phys}}
			}
			return nil
		})
		c := newStubClient(t, drv)
		tx, err := c.db.BeginTx(context.Background(), nil)
		require.NoError(t, err)
		defer tx.Rollback()

		_, err = c.readCollection(context.Background(), tx, "my_alias", " FOR UPDATE", true)
		require.ErrorIs(t, err, ErrNotFound)
	})
}

func TestDropCollectionRejectsAliasAndAliasedCollection(t *testing.T) {
	schemaBytes := encodedStubSchema(t, "canonical_col")
	const phys = "_og_data_0123456789abcdef0123456789abcdef"

	t.Run("rejects_dropping_through_alias", func(t *testing.T) {
		dropped := false
		drv := &stubSQLDriver{
			onQuery: func(query string, args []driver.Value) ([]string, [][]driver.Value, error) {
				if strings.Contains(query, "pg_catalog.pg_class") {
					if args[1] == catalogName {
						return []string{"relkind", "marker"}, [][]driver.Value{{"r", catalogMarker}}, nil
					}
					if args[1] == aliasCatalogName {
						return []string{"relkind", "marker"}, [][]driver.Value{{"r", aliasCatalogMarker}}, nil
					}
				}
				if strings.Contains(query, catalogName) && strings.Contains(query, "WHERE name=$1") {
					return []string{"physical_name", "definition", "loaded", "indexes", "name"}, nil, nil
				}
				if strings.Contains(query, aliasCatalogName) && strings.Contains(query, "EXISTS") {
					return []string{"exists"}, [][]driver.Value{{true}}, nil
				}
				if strings.Contains(query, aliasCatalogName) {
					return []string{"collection_physical"}, [][]driver.Value{{phys}}, nil
				}
				if strings.Contains(query, catalogName) && strings.Contains(query, "WHERE physical_name=$1") {
					return []string{"physical_name", "definition", "loaded", "indexes", "name"},
						[][]driver.Value{{phys, schemaBytes, false, "{}", "canonical_col"}}, nil
				}
				return []string{"relkind"}, nil, nil
			},
			onExec: func(query string, args []driver.Value) (driver.Result, error) {
				if strings.HasPrefix(query, "DROP TABLE") || strings.HasPrefix(query, "DELETE FROM") {
					dropped = true
				}
				return driver.RowsAffected(1), nil
			},
		}
		c := newStubClient(t, drv)
		err := c.DropCollection(context.Background(), NewDropCollectionOption("my_alias"))
		require.ErrorIs(t, err, ErrInvalidArgument)
		require.False(t, dropped, "must not drop physical table or catalog row when called with alias")
	})

	t.Run("rejects_dropping_collection_with_existing_aliases", func(t *testing.T) {
		dropped := false
		drv := &stubSQLDriver{
			onQuery: func(query string, args []driver.Value) ([]string, [][]driver.Value, error) {
				if strings.Contains(query, "pg_catalog.pg_class") {
					if args[1] == catalogName {
						return []string{"relkind", "marker"}, [][]driver.Value{{"r", catalogMarker}}, nil
					}
					if args[1] == aliasCatalogName {
						return []string{"relkind", "marker"}, [][]driver.Value{{"r", aliasCatalogMarker}}, nil
					}
				}
				if strings.Contains(query, catalogName) && strings.Contains(query, "WHERE name=$1") {
					return []string{"physical_name", "definition", "loaded", "indexes", "name"},
						[][]driver.Value{{phys, schemaBytes, false, "{}", "canonical_col"}}, nil
				}
				if strings.Contains(query, aliasCatalogName) && strings.Contains(query, "collection_physical=$1") {
					return []string{"exists"}, [][]driver.Value{{true}}, nil
				}
				return []string{"relkind"}, nil, nil
			},
			onExec: func(query string, args []driver.Value) (driver.Result, error) {
				if strings.HasPrefix(query, "DROP TABLE") || strings.HasPrefix(query, "DELETE FROM") {
					dropped = true
				}
				return driver.RowsAffected(1), nil
			},
		}
		c := newStubClient(t, drv)
		err := c.DropCollection(context.Background(), NewDropCollectionOption("canonical_col"))
		require.ErrorIs(t, err, ErrConflict)
		require.False(t, dropped, "must not drop collection when aliases still reference it")
	})

	t.Run("allows_drop_when_optional_alias_table_absent", func(t *testing.T) {
		droppedTable := false
		deletedCatalog := false
		drv := &stubSQLDriver{
			onQuery: func(query string, args []driver.Value) ([]string, [][]driver.Value, error) {
				if strings.Contains(query, "pg_catalog.pg_class") {
					if args[1] == catalogName {
						return []string{"relkind", "marker"}, [][]driver.Value{{"r", catalogMarker}}, nil
					}
					if args[1] == aliasCatalogName {
						return []string{"relkind", "marker"}, nil, nil
					}
					return []string{"relkind"}, nil, nil
				}
				if strings.Contains(query, catalogName) && strings.Contains(query, "WHERE name=$1") {
					return []string{"physical_name", "definition", "loaded", "indexes", "name"},
						[][]driver.Value{{phys, schemaBytes, false, "{}", "canonical_col"}}, nil
				}
				t.Fatalf("unexpected query when alias table absent: %s", query)
				return nil, nil, nil
			},
			onExec: func(query string, args []driver.Value) (driver.Result, error) {
				if strings.HasPrefix(query, "DROP TABLE") {
					droppedTable = true
				}
				if strings.HasPrefix(query, "DELETE FROM") {
					deletedCatalog = true
				}
				return driver.RowsAffected(1), nil
			},
		}
		c := newStubClient(t, drv)
		err := c.DropCollection(context.Background(), NewDropCollectionOption("canonical_col"))
		require.NoError(t, err)
		require.False(t, droppedTable)
		require.True(t, deletedCatalog)
	})
}

func TestCreateCollectionEmitsActivePKPartialIndex(t *testing.T) {
	for _, tc := range []struct {
		name         string
		schema       *entity.Schema
		wantContains string
		wantAbsent   string
	}{
		{
			name: "int64_pk",
			schema: entity.NewSchema().WithName("int_col").
				WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).
				WithField(entity.NewField().WithName("vec").WithDataType(entity.FieldTypeFloatVector).WithDim(2)),
			wantContains: `("f100")`,
			wantAbsent:   `pg_catalog.md5`,
		},
		{
			name: "varchar_pk",
			schema: entity.NewSchema().WithName("str_col").
				WithField(entity.NewField().WithName("pk").WithDataType(entity.FieldTypeVarChar).WithMaxLength(65535).WithIsPrimaryKey(true)).
				WithField(entity.NewField().WithName("vec").WithDataType(entity.FieldTypeFloatVector).WithDim(2)),
			wantContains: `(pg_catalog.md5("f100"))`,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var createIndexSQL string
			drv := &stubSQLDriver{
				onQuery: func(query string, args []driver.Value) ([]string, [][]driver.Value, error) {
					switch {
					case strings.Contains(query, "SELECT EXISTS(SELECT 1 FROM "+`"milvus_test"."`+catalogName):
						return []string{"exists"}, [][]driver.Value{{false}}, nil
					case strings.Contains(query, "pg_catalog.regclass::pg_catalog.oid::bigint"):
						return []string{"oid"}, [][]driver.Value{{int64(42)}}, nil
					default:
						return []string{"ok"}, nil, nil
					}
				},
				onExec: func(query string, args []driver.Value) (driver.Result, error) {
					if strings.HasPrefix(query, "CREATE INDEX ") {
						createIndexSQL = query
					}
					return driver.RowsAffected(1), nil
				},
			}
			c := newStubClient(t, drv)
			err := c.CreateCollection(context.Background(), NewCreateCollectionOption(tc.schema.CollectionName, tc.schema))
			require.NoError(t, err)
			require.NotEmpty(t, createIndexSQL, "CreateCollection must create internal active PK partial index")
			require.Contains(t, createIndexSQL, `_pk_act" ON `)
			require.Contains(t, createIndexSQL, tc.wantContains)
			require.NotContains(t, createIndexSQL, `"_og_partition"`)
			require.NotContains(t, createIndexSQL, `WHERE NOT "_og_deleted"`)
			if tc.wantAbsent != "" {
				require.NotContains(t, createIndexSQL, tc.wantAbsent)
			}
			// Index name length: _og_data_ (9) + 32 hex + _pk_act (7) = 48 < 63.
			start := strings.Index(createIndexSQL, `"`)
			end := strings.Index(createIndexSQL[start+1:], `"`)
			require.Greater(t, end, 0)
			require.LessOrEqual(t, end, 63)
		})
	}
}

func TestUpsertVarCharPKUsesMD5PredicateWithoutExtraParams(t *testing.T) {
	strSchema := entity.NewSchema().WithName("str_col").
		WithField(entity.NewField().WithName("pk").WithDataType(entity.FieldTypeVarChar).WithMaxLength(65535).WithIsPrimaryKey(true)).
		WithField(entity.NewField().WithName("vec").WithDataType(entity.FieldTypeFloatVector).WithDim(2))
	for i, f := range strSchema.Fields {
		f.ID = int64(i + 100)
	}
	rec := &collectionRecord{
		physical:   "_og_data_0123456789abcdef0123456789abcdef",
		collection: &entity.Collection{Name: "str_col", Schema: strSchema},
	}

	var updateSQL, selectSQL string
	var updateArgs, selectArgs []driver.Value
	drv := &stubSQLDriver{
		onExec: func(query string, args []driver.Value) (driver.Result, error) {
			updateSQL = query
			updateArgs = append([]driver.Value(nil), args...)
			return driver.RowsAffected(2), nil
		},
		onQuery: func(query string, args []driver.Value) ([]string, [][]driver.Value, error) {
			selectSQL = query
			selectArgs = append([]driver.Value(nil), args...)
			return []string{"pk", "vec"}, nil, nil
		},
	}
	c := newStubClient(t, drv)
	tx, err := c.db.BeginTx(context.Background(), nil)
	require.NoError(t, err)
	defer tx.Rollback()

	keys := []any{"k1", "k2"}
	_, err = c.retireUpsertRows(context.Background(), tx, rec, keys, "_default")
	require.NoError(t, err)
	require.Contains(t, updateSQL, `"f100" IN ($1,$2)`)
	require.Contains(t, updateSQL, `AND pg_catalog.md5("f100") IN (pg_catalog.md5($1::text),pg_catalog.md5($2::text))`)
	require.Equal(t, []driver.Value{"k1", "k2", "_default"}, updateArgs)

	_, err = c.upsertCurrentRows(context.Background(), tx, rec, keys, "_default")
	require.NoError(t, err)
	require.Contains(t, selectSQL, `"f100" IN ($1,$2)`)
	require.Contains(t, selectSQL, `AND pg_catalog.md5("f100") IN (pg_catalog.md5($1::text),pg_catalog.md5($2::text))`)
	require.Equal(t, []driver.Value{"k1", "k2", "_default"}, selectArgs)
}

func TestPrepareSearchAutoFillsSingleVectorANNSField(t *testing.T) {
	c := &Client{}
	vecBytes := entity.FloatVector{1, 0}.Serialize()
	group := &commonpb.PlaceholderGroup{
		Placeholders: []*commonpb.PlaceholderValue{{
			Tag:    "$0",
			Type:   commonpb.PlaceholderType_FloatVector,
			Values: [][]byte{vecBytes},
		}},
	}
	req := &milvuspb.SearchRequest{CollectionName: "col", DslType: commonpb.DslType_BoolExprV1, Nq: 1}
	params := searchParameters{field: "", topK: 5}

	t.Run("single_vector_schema_autofills_field", func(t *testing.T) {
		s := entity.NewSchema().WithName("col").
			WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).
			WithField(entity.NewField().WithName("vec").WithDataType(entity.FieldTypeFloatVector).WithDim(2))
		rec := &collectionRecord{
			physical:   "_og_data_0123456789abcdef0123456789abcdef",
			collection: &entity.Collection{Name: "col", Schema: s},
			indexes: map[string]indexDefinition{
				"vec": {Name: "vec", Field: "vec", Type: "FLAT", Metric: "COSINE"},
			},
		}
		prepared, err := c.prepareSearchTx(context.Background(), nil, rec, []string{"_default"}, req, params, group)
		require.NoError(t, err)
		require.Equal(t, "vec", prepared.params.field)
		require.Equal(t, "vec", prepared.field.Name)
	})

	t.Run("multi_vector_schema_rejects_omitted_field_even_with_one_index", func(t *testing.T) {
		s := entity.NewSchema().WithName("col").
			WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).
			WithField(entity.NewField().WithName("vec1").WithDataType(entity.FieldTypeFloatVector).WithDim(2)).
			WithField(entity.NewField().WithName("vec2").WithDataType(entity.FieldTypeFloatVector).WithDim(2))
		rec := &collectionRecord{
			physical:   "_og_data_0123456789abcdef0123456789abcdef",
			collection: &entity.Collection{Name: "col", Schema: s},
			indexes: map[string]indexDefinition{
				"vec1": {Name: "vec1", Field: "vec1", Type: "FLAT", Metric: "COSINE"},
			},
		}
		_, err := c.prepareSearchTx(context.Background(), nil, rec, []string{"_default"}, req, params, group)
		require.ErrorIs(t, err, ErrInvalidArgument)
	})
}

const reviewTable = "_og_data_0123456789abcdef0123456789abcdef"

func newReviewReadClient(t *testing.T, schema *entity.Schema, indexes map[string]indexDefinition, query stubSQLHandler) *Client {
	t.Helper()
	for i, f := range schema.Fields {
		f.ID = int64(i + 100)
	}
	data, err := encodeDefinition(schema.ProtoMessage(), collectionSQL{CollectionID: "1", SchemaRevision: 1, NextFieldID: int64(100 + len(schema.Fields)), Partitions: map[string]bool{defaultPartitionName: true}})
	require.NoError(t, err)
	defs, err := encodeIndexes(indexes, schema)
	require.NoError(t, err)
	return newStubClient(t, &stubSQLDriver{onQuery: func(sql string, args []driver.Value) ([]string, [][]driver.Value, error) {
		switch {
		case strings.HasPrefix(sql, "SELECT c.relkind::text"):
			return []string{"relkind", "marker"}, [][]driver.Value{{"r", catalogMarker}}, nil
		case strings.HasPrefix(sql, "SELECT physical_name,definition"):
			return make([]string, 5), [][]driver.Value{{reviewTable, data, true, defs, schema.CollectionName}}, nil
		case strings.HasPrefix(sql, "SELECT name,loaded"):
			return []string{"name", "loaded"}, [][]driver.Value{{defaultPartitionName, true}}, nil
		default:
			return query(sql, args)
		}
	}})
}

func TestHNSWCosineExactScansNormalizeNaN(t *testing.T) {
	ctx := context.Background()
	schema := advancedGroupSchema(entity.FieldTypeInt64, false).WithName("items")
	for i, f := range schema.Fields {
		f.ID = int64(i + 100)
	}
	def, spec, err := newANNIndexDefinition(schemaField(schema, "vector"), reviewTable, "nearest", map[string]string{"index_type": "HNSW", "metric_type": "COSINE"})
	require.NoError(t, err)
	const normalized = `1-COALESCE(NULLIF(("f102" <=> $2::pg_catalog.vector), 'NaN'::float8), 1.0::float8)`
	c := newReviewReadClient(t, schema, map[string]indexDefinition{"vector": def}, func(sql string, args []driver.Value) ([]string, [][]driver.Value, error) {
		switch {
		case strings.Contains(sql, "FROM pg_catalog.pg_am"):
			return []string{"available"}, [][]driver.Value{{true}}, nil
		case strings.HasPrefix(sql, physicalIndexStateQuery):
			state := []driver.Value{def.Physical, "milvus_test", "milvus_test", reviewTable, "f102", spec.SQLMethod, "pg_catalog", spec.SQLOpClass,
				true, true, false, true, true, true, int64(1), "i", "r", "m=16,ef_construction=64", physicalIndexMarker(reviewTable, 102)}
			return make([]string, len(state)), [][]driver.Value{state}, nil
		case strings.Contains(sql, `"_og_iterator_source"`):
			require.Contains(t, sql, normalized)
			return []string{"id", "score"}, [][]driver.Value{{"7", "0000000000000000"}}, nil
		case strings.Contains(sql, `"_og_group_source"`):
			require.Contains(t, sql, normalized)
			return []string{"id", "category", "score"}, [][]driver.Value{{"7", "3", 0.0}}, nil
		default:
			require.Contains(t, sql, `("f102" <=> $2::pg_catalog.vector) AS "_og_raw"`)
			require.NotContains(t, sql, "COALESCE(NULLIF")
			return []string{"query", "id", "score"}, [][]driver.Value{{int64(1), "8", 1.0}}, nil
		}
	})
	vector := entity.FloatVector{1, 0}
	it, err := c.SearchIterator(ctx, NewSearchIteratorOption("items", vector).WithANNSField("vector").WithIteratorLimit(1))
	require.NoError(t, err)
	page, err := it.Next(ctx)
	require.NoError(t, err)
	require.Equal(t, []float32{0}, page.Scores)

	option := NewSearchOption("items", 1, []entity.Vector{vector}).WithANNSField("vector")
	plain, err := c.Search(ctx, option)
	require.NoError(t, err)
	require.Len(t, plain, 1)
	require.Equal(t, []float32{1}, plain[0].Scores)
	grouped, err := c.Search(ctx, option.WithGroupByField("category"))
	require.NoError(t, err)
	require.Len(t, grouped, 1)
	require.Equal(t, []float32{0}, grouped[0].Scores)
	require.NotNil(t, grouped[0].GroupByValue)
}

func TestQueryWithIDsLegacyBooleanFieldNames(t *testing.T) {
	ctx := context.Background()
	numbers := []int64{7, 9}
	keys := []string{"a'b", "other"}
	get := NewQueryOption("items").WithIDs(column.NewColumnInt64("true", numbers))
	query := NewQueryOption("items").WithIDs(column.NewColumnVarChar("false", keys))
	numbers[0], keys[0] = 42, "changed"
	for _, tc := range []struct {
		pk     *entity.Field
		option *queryOption
		args   []driver.Value
	}{
		{entity.NewField().WithName("true").WithDataType(entity.FieldTypeInt64), get, []driver.Value{int64(7), int64(9)}},
		{entity.NewField().WithName("false").WithDataType(entity.FieldTypeVarChar).WithMaxLength(64), query, []driver.Value{"a'b", "other"}},
	} {
		t.Run(tc.pk.Name, func(t *testing.T) {
			schema := entity.NewSchema().WithName("items").WithField(tc.pk.WithIsPrimaryKey(true)).WithField(entity.NewField().WithName("v").WithDataType(entity.FieldTypeFloatVector).WithDim(2))
			c := newReviewReadClient(t, schema, nil, func(sql string, args []driver.Value) ([]string, [][]driver.Value, error) {
				require.Contains(t, sql, `"f100" IN ($1,$2)`)
				require.Equal(t, tc.args, args[:2])
				require.Equal(t, defaultPartitionName, args[2])
				if tc.pk.DataType == entity.FieldTypeVarChar {
					require.Contains(t, sql, `pg_catalog.md5("f100") IN (pg_catalog.md5($1::text),pg_catalog.md5($2::text))`)
					require.NotContains(t, sql, "a'b")
				}
				return []string{tc.pk.Name}, [][]driver.Value{{tc.args[0]}}, nil
			})
			read := c.Query
			if tc.option == get {
				read = c.Get
			}
			result, err := read(ctx, tc.option)
			require.NoError(t, err)
			require.Equal(t, 1, result.ResultCount)
			value, err := result.Fields[0].Get(0)
			require.NoError(t, err)
			require.Equal(t, tc.args[0], value)
		})
	}
}

func TestQueryWithIDsPredicateValidation(t *testing.T) {
	schema := advancedGroupSchema(entity.FieldTypeInt64, false)
	for i, f := range schema.Fields {
		f.ID = int64(i + 100)
	}
	compile := func(option *queryOption) (string, []any, error) {
		req, err := option.Request()
		require.NoError(t, err)
		return compileQueryPredicate(schema, option, req)
	}
	empty := NewQueryOption("items").WithIDs(column.NewColumnInt64("id", nil))
	sql, args, err := compile(empty)
	require.NoError(t, err)
	require.Equal(t, "FALSE", sql)
	require.Empty(t, args)
	for _, option := range []*queryOption{
		NewQueryOption("items").WithIDs(column.NewColumnVarChar("id", []string{"7"})),
		NewQueryOption("items").WithIDs(column.NewColumnInt64("missing", nil)),
		NewQueryOption("items").WithIDs(column.NewColumnInt64("id", make([]int64, 16385))),
		empty.WithTemplateParam("unused", int64(1)),
	} {
		_, _, err := compile(option)
		require.ErrorIs(t, err, ErrInvalidArgument)
	}
	option := NewQueryOption("items").WithIDs(column.NewColumnInt64("category", []int64{7}))
	sql, args, err = compile(option)
	require.NoError(t, err)
	require.Equal(t, `"f101" IN ($1)`, sql)
	require.Equal(t, []any{int64(7)}, args)
	sql, args, err = compile(option.WithFilter("id == 9"))
	require.NoError(t, err)
	require.Contains(t, sql, `"f100"`)
	require.Equal(t, []any{int64(9)}, args)
}

func TestBM25SearchStableTiedPages(t *testing.T) {
	record, function, def, spec := bm25CorpusTestDefinition(t)
	record.physical = reviewTable
	def.Physical = physicalBM25IndexName(reviewTable, def.Name)
	plan, err := newBM25CorpusPlan("milvus_test", record, function, def, spec)
	require.NoError(t, err)
	wire, _, err := bindBM25FunctionIDs(record.collection.Schema.ProtoMessage())
	require.NoError(t, err)
	data, err := encodeDefinition(wire, collectionSQL{CollectionID: "1", SchemaRevision: 1, NextFieldID: int64(100 + len(wire.Fields)), Partitions: map[string]bool{defaultPartitionName: true}})
	require.NoError(t, err)
	defs, err := encodeIndexes(map[string]indexDefinition{def.Field: def}, record.collection.Schema)
	require.NoError(t, err)

	const one, half = "3ff0000000000000", "3fe0000000000000"
	// A partial tie can omit the highest physical row IDs.
	tied := [][]driver.Value{{"7", one}, {"9", one}, {"3", one}, {"5", one}, {"8", half}}
	var hits [][]driver.Value
	var limits []int64
	c := newStubClient(t, &stubSQLDriver{onQuery: func(sql string, args []driver.Value) ([]string, [][]driver.Value, error) {
		switch {
		case strings.HasPrefix(sql, "SELECT c.relkind::text"):
			return []string{"relkind", "marker"}, [][]driver.Value{{"r", catalogMarker}}, nil
		case strings.HasPrefix(sql, "SELECT physical_name,definition"):
			return make([]string, 5), [][]driver.Value{{record.physical, data, true, defs, wire.Name}}, nil
		case strings.HasPrefix(sql, "SELECT name,loaded"):
			return []string{"name", "loaded"}, [][]driver.Value{{defaultPartitionName, true}}, nil
		case strings.Contains(sql, "FROM pg_catalog.pg_settings"):
			return []string{"classes", "settings"}, [][]driver.Value{{int64(1), int64(5)}}, nil
		case strings.HasPrefix(sql, "SELECT c.relname"):
			return make([]string, 8), [][]driver.Value{{plan.table, plan.schema, "r", plan.tableMarker, true, int64(1), false, false}}, nil
		case strings.HasPrefix(sql, "SELECT a.attname"):
			return make([]string, 7), [][]driver.Value{
				{"_og_row_id", "pg_catalog", "int8", int64(1), true, false, false},
				{"_og_text", "pg_catalog", "text", int64(2), true, false, false},
			}, nil
		case strings.HasPrefix(sql, "SELECT ix.relname"):
			return make([]string, 23), [][]driver.Value{
				{plan.primary, plan.schema, plan.schema, plan.table, "i", "btree", "_og_row_id", "pg_catalog", "int8_ops", "pg_catalog", "int8", nil, nil,
					true, true, true, true, true, true, true, true, true, int64(1)},
				{plan.index, plan.schema, plan.schema, plan.table, "i", "bm25", "_og_text", "pg_catalog", "bm25_text_ops", "pg_catalog", "text", plan.indexMarker, "dict_path=DEFAULT",
					false, false, true, true, true, true, true, true, false, int64(1)},
			}, nil
		case strings.HasPrefix(sql, "SELECT pg_catalog.current_setting"):
			return []string{"setting"}, [][]driver.Value{{"1"}}, nil
		default:
			cte, _, found := strings.Cut(sql, ") SELECT ")
			require.True(t, found)
			require.Contains(t, cte, `ORDER BY "_og_bm25_score" DESC LIMIT $`)
			require.NotContains(t, cte, `,"_og_row_id"`)
			require.Contains(t, sql, `ORDER BY candidates."_og_bm25_score" DESC,candidates."_og_candidate_id" DESC`)
			limit := args[len(args)-1].(int64)
			limits = append(limits, limit)
			rows := hits
			if int(limit) < len(hits) {
				rows = hits[len(hits)-1-int(limit) : len(hits)-1]
			}
			return []string{"id", "score"}, rows, nil
		}
	}})
	for _, tc := range []struct {
		hits   [][]driver.Value
		offset int
		want   int64
		limits []int64
	}{
		{[][]driver.Value{{"7", one}, {"8", half}}, 0, 7, []int64{2}},
		{tied, 0, 7, []int64{2, 4, 8}},
		{tied, 1, 9, []int64{3, 6}},
	} {
		hits, limits = tc.hits, nil
		opt := NewSearchOption("documents", 1, []entity.Vector{entity.Text("database")}).WithANNSField("sparse").WithOffset(tc.offset)
		results, err := c.Search(context.Background(), opt)
		require.NoError(t, err)
		require.Len(t, results, 1)
		require.Equal(t, []float32{1}, results[0].Scores)
		id, err := results[0].IDs.GetAsInt64(0)
		require.NoError(t, err)
		require.Equal(t, tc.want, id)
		require.Equal(t, tc.limits, limits)
	}
}
