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
	"fmt"
	"io"
	"os"
	"strconv"
	"sync"
	"testing"
	"time"

	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/index"
	"github.com/stretchr/testify/require"
)

func readonlyTestSchema(name string) *entity.Schema {
	return entity.NewSchema().WithName(name).
		WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).
		WithField(entity.NewField().WithName("tag").WithDataType(entity.FieldTypeVarChar).WithMaxLength(64)).
		WithField(entity.NewField().WithName("text").WithDataType(entity.FieldTypeVarChar).WithMaxLength(512).WithEnableAnalyzer(true)).
		WithField(entity.NewField().WithName("vec").WithDataType(entity.FieldTypeFloatVector).WithDim(4)).
		WithField(entity.NewField().WithName("sparse_bm25").WithDataType(entity.FieldTypeSparseVector)).
		WithFunction(entity.NewFunction().WithName("text_bm25").WithType(entity.FunctionTypeBM25).WithInputFields("text").WithOutputFields("sparse_bm25"))
}

func grantSchemaReadOnly(t *testing.T, writer *Client, schema, readerRole string) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	var writerRole string
	require.NoError(t, writer.db.QueryRowContext(ctx, "SELECT current_user").Scan(&writerRole))
	qs, qr, qw := pq.QuoteIdentifier(schema), pq.QuoteIdentifier(readerRole), pq.QuoteIdentifier(writerRole)
	for _, stmt := range []string{
		"GRANT USAGE ON SCHEMA " + qs + " TO " + qr,
		"GRANT SELECT ON ALL TABLES IN SCHEMA " + qs + " TO " + qr,
		"ALTER DEFAULT PRIVILEGES FOR ROLE " + qw + " IN SCHEMA " + qs + " GRANT SELECT ON TABLES TO " + qr,
	} {
		_, err := writer.db.ExecContext(ctx, stmt)
		require.NoError(t, err, stmt)
	}
}

func setupReadOnlyRootSchema(t *testing.T, ctx context.Context, writerDSN, readerDSN, prefix string) (*Client, *Client, string, string) {
	t.Helper()
	schema := prefix + "_" + strconv.FormatInt(time.Now().UnixNano(), 36)
	writer, err := New(ctx, &ClientConfig{DSN: writerDSN, Schema: schema, MaxOpenConns: 4, MaxIdleConns: 2})
	require.NoError(t, err)
	t.Cleanup(func() { _ = writer.Close(context.Background()) })

	_, err = writer.db.ExecContext(ctx, "CREATE SCHEMA "+pq.QuoteIdentifier(schema))
	require.NoError(t, err)
	t.Cleanup(func() {
		cleanCtx, cleanCancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer cleanCancel()
		if rows, qErr := writer.db.QueryContext(cleanCtx, "SELECT physical_schema FROM "+schemaRelation(schema, databaseCatalogName)+" WHERE name <> 'default'"); qErr == nil {
			var schemas []string
			for rows.Next() {
				var s string
				if rows.Scan(&s) == nil {
					schemas = append(schemas, s)
				}
			}
			_ = rows.Close()
			for _, s := range schemas {
				_, _ = writer.db.ExecContext(cleanCtx, "DROP SCHEMA IF EXISTS "+pq.QuoteIdentifier(s)+" CASCADE")
			}
		}
		_, _ = writer.db.ExecContext(cleanCtx, "DROP SCHEMA IF EXISTS "+pq.QuoteIdentifier(schema)+" CASCADE")
	})

	reader, err := New(ctx, &ClientConfig{DSN: readerDSN, Schema: schema, MaxOpenConns: 4, MaxIdleConns: 2})
	require.NoError(t, err)
	t.Cleanup(func() { _ = reader.Close(context.Background()) })

	var readerRole string
	require.NoError(t, reader.db.QueryRowContext(ctx, "SELECT current_user").Scan(&readerRole))
	if readerDSN != writerDSN {
		grantSchemaReadOnly(t, writer, schema, readerRole)
	}
	return writer, reader, schema, readerRole
}

func assertReadOnlyWriteDenied(t *testing.T, err error) {
	t.Helper()
	require.Error(t, err)
	var clientErr *Error
	require.ErrorAs(t, err, &clientErr)
	require.Contains(t, []string{"25006", "42501"}, clientErr.SQLState())
}

func drainQueryIter(t *testing.T, ctx context.Context, iter QueryIterator) int {
	t.Helper()
	total := 0
	for {
		page, err := iter.Next(ctx)
		if errors.Is(err, io.EOF) {
			return total
		}
		require.NoError(t, err)
		total += page.Len()
	}
}

func drainSearchIter(t *testing.T, ctx context.Context, iter SearchIterator) int {
	t.Helper()
	total := 0
	for {
		page, err := iter.Next(ctx)
		if errors.Is(err, io.EOF) {
			return total
		}
		require.NoError(t, err)
		total += page.ResultCount
	}
}

func setupReadOnlyRichCollection(t *testing.T, writer *Client, colName, aliasName string) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	require.NoError(t, writer.CreateCollection(ctx, NewCreateCollectionOption(colName, readonlyTestSchema(colName))))
	require.NoError(t, writer.CreatePartition(ctx, NewCreatePartitionOption(colName, "p1")))
	_, err := writer.CreateIndex(ctx, NewCreateIndexOption(colName, "vec", index.NewHNSWIndex(entity.L2, 8, 32)).WithIndexName("vec_hnsw"))
	require.NoError(t, err)
	_, err = writer.CreateIndex(ctx, NewCreateIndexOption(colName, "sparse_bm25", index.NewSparseInvertedIndex(entity.BM25, 0)).WithIndexName("text_bm25_idx"))
	require.NoError(t, err)
	_, err = writer.LoadCollection(ctx, NewLoadCollectionOption(colName))
	require.NoError(t, err)
	require.NoError(t, writer.CreateAlias(ctx, NewCreateAliasOption(colName, aliasName)))

	_, err = writer.Insert(ctx, NewColumnBasedInsertOption(colName,
		column.NewColumnInt64("id", []int64{1, 2}),
		column.NewColumnVarChar("tag", []string{"alpha", "beta"}),
		column.NewColumnVarChar("text", []string{"opengauss vector search engine", "milvus compatible database"}),
		column.NewColumnFloatVector("vec", 4, [][]float32{{1, 0, 0, 0}, {0, 1, 0, 0}}),
	))
	require.NoError(t, err)
	_, err = writer.Insert(ctx, NewColumnBasedInsertOption(colName,
		column.NewColumnInt64("id", []int64{3}),
		column.NewColumnVarChar("tag", []string{"gamma"}),
		column.NewColumnVarChar("text", []string{"hybrid bm25 retrieval"}),
		column.NewColumnFloatVector("vec", 4, [][]float32{{0, 0, 1, 0}}),
	).WithPartition("p1"))
	require.NoError(t, err)
}

func assertEmptySchemaReadOnlyMatrix(t *testing.T, reader *Client, currentDB string) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	cols, err := reader.ListCollections(ctx, NewListCollectionOption())
	require.NoError(t, err)
	require.Empty(t, cols)

	exists, err := reader.HasCollection(ctx, NewHasCollectionOption("missing_col"))
	require.NoError(t, err)
	require.False(t, exists)

	notFoundOps := []struct {
		name string
		call func() error
	}{
		{"DescribeCollection", func() error {
			_, e := reader.DescribeCollection(ctx, NewDescribeCollectionOption("missing_col"))
			return e
		}},
		{"GetCollectionStats", func() error {
			_, e := reader.GetCollectionStats(ctx, NewGetCollectionStatsOption("missing_col"))
			return e
		}},
		{"GetLoadState", func() error { _, e := reader.GetLoadState(ctx, NewGetLoadStateOption("missing_col")); return e }},
		{"ListPartitions", func() error { _, e := reader.ListPartitions(ctx, NewListPartitionOption("missing_col")); return e }},
		{"HasPartition", func() error {
			_, e := reader.HasPartition(ctx, NewHasPartitionOption("missing_col", defaultPartitionName))
			return e
		}},
		{"GetPartitionStats", func() error {
			_, e := reader.GetPartitionStats(ctx, NewGetPartitionStatsOption("missing_col", defaultPartitionName))
			return e
		}},
		{"ListAliases", func() error { _, e := reader.ListAliases(ctx, NewListAliasesOption("missing_col")); return e }},
		{"DescribeAlias", func() error { _, e := reader.DescribeAlias(ctx, NewDescribeAliasOption("missing_alias")); return e }},
		{"ListIndexes", func() error { _, e := reader.ListIndexes(ctx, NewListIndexOption("missing_col")); return e }},
		{"DescribeIndex", func() error {
			_, e := reader.DescribeIndex(ctx, NewDescribeIndexOption("missing_col", "vec_hnsw"))
			return e
		}},
		{"Query", func() error { _, e := reader.Query(ctx, NewQueryOption("missing_col").WithFilter("id > 0")); return e }},
		{"Get", func() error {
			_, e := reader.Get(ctx, NewQueryOption("missing_col").WithIDs(column.NewColumnInt64("id", []int64{1})))
			return e
		}},
		{"Search", func() error {
			_, e := reader.Search(ctx, NewSearchOption("missing_col", 2, []entity.Vector{entity.FloatVector{1, 0, 0, 0}}).WithANNSField("vec"))
			return e
		}},
		{"HybridSearch", func() error {
			_, e := reader.HybridSearch(ctx, NewHybridSearchOption("missing_col", 2,
				NewAnnRequest("vec", 2, entity.FloatVector{1, 0, 0, 0}),
				NewAnnRequest("sparse_bm25", 2, entity.Text("vector")),
			))
			return e
		}},
		{"QueryIteratorFinite", func() error {
			_, e := reader.QueryIterator(ctx, NewQueryIteratorOption("missing_col").WithBatchSize(2).WithIteratorLimit(5))
			return e
		}},
		{"QueryIteratorUnlimited", func() error {
			_, e := reader.QueryIterator(ctx, NewQueryIteratorOption("missing_col").WithBatchSize(2).WithIteratorLimit(Unlimited))
			return e
		}},
		{"SearchIterator", func() error {
			_, e := reader.SearchIterator(ctx, NewSearchIteratorOption("missing_col", entity.FloatVector{1, 0, 0, 0}).WithANNSField("vec").WithBatchSize(2).WithIteratorLimit(5))
			return e
		}},
		{"RefreshLoad", func() error { _, e := reader.RefreshLoad(ctx, NewRefreshLoadOption("missing_col")); return e }},
		{"Flush", func() error { _, e := reader.Flush(ctx, NewFlushOption("missing_col")); return e }},
	}
	for _, op := range notFoundOps {
		require.ErrorIs(t, op.call(), ErrNotFound, op.name)
	}

	db, err := reader.DescribeDatabase(ctx, NewDescribeDatabaseOption(currentDB))
	require.NoError(t, err)
	require.Equal(t, currentDB, db.Name)
}

func assertInitializedReadOnlyMatrix(t *testing.T, ctx context.Context, reader *Client, dbName, colName, aliasName string, exclusiveSchema bool) {
	t.Helper()

	dbs, err := reader.ListDatabase(ctx, NewListDatabaseOption())
	require.NoError(t, err)
	require.Contains(t, dbs, "default")
	require.Contains(t, dbs, dbName)

	dbInfo, err := reader.DescribeDatabase(ctx, NewDescribeDatabaseOption(dbName))
	require.NoError(t, err)
	require.Equal(t, dbName, dbInfo.Name)

	_, err = reader.DescribeDatabase(ctx, NewDescribeDatabaseOption("nonexistent_db_ro"))
	require.ErrorIs(t, err, ErrNotFound)

	cols, err := reader.ListCollections(ctx, NewListCollectionOption())
	require.NoError(t, err)
	if exclusiveSchema {
		require.Equal(t, []string{colName}, cols)
	} else {
		require.Contains(t, cols, colName)
	}

	for _, target := range []string{colName, aliasName} {
		exists, err := reader.HasCollection(ctx, NewHasCollectionOption(target))
		require.NoError(t, err)
		require.True(t, exists)
	}
	missing, err := reader.HasCollection(ctx, NewHasCollectionOption("not_existing_col"))
	require.NoError(t, err)
	require.False(t, missing)

	for _, target := range []string{colName, aliasName} {
		col, err := reader.DescribeCollection(ctx, NewDescribeCollectionOption(target))
		require.NoError(t, err)
		require.Equal(t, colName, col.Name)
	}

	stats, err := reader.GetCollectionStats(ctx, NewGetCollectionStatsOption(colName))
	require.NoError(t, err)
	require.Equal(t, "3", stats["row_count"])

	for _, opt := range []GetLoadStateOption{
		NewGetLoadStateOption(colName),
		NewGetLoadStateOption(colName, defaultPartitionName, "p1"),
	} {
		loadState, err := reader.GetLoadState(ctx, opt)
		require.NoError(t, err)
		require.Equal(t, entity.LoadStateLoaded, loadState.State)
	}

	parts, err := reader.ListPartitions(ctx, NewListPartitionOption(colName))
	require.NoError(t, err)
	require.Equal(t, []string{defaultPartitionName, "p1"}, parts)

	for part, want := range map[string]bool{defaultPartitionName: true, "p1": true, "p_missing": false} {
		got, err := reader.HasPartition(ctx, NewHasPartitionOption(colName, part))
		require.NoError(t, err)
		require.Equal(t, want, got, part)
	}

	pStats, err := reader.GetPartitionStats(ctx, NewGetPartitionStatsOption(colName, "p1"))
	require.NoError(t, err)
	require.Equal(t, "1", pStats["row_count"])

	aliases, err := reader.ListAliases(ctx, NewListAliasesOption(colName))
	require.NoError(t, err)
	require.Equal(t, []string{aliasName}, aliases)

	aliasDesc, err := reader.DescribeAlias(ctx, NewDescribeAliasOption(aliasName))
	require.NoError(t, err)
	require.Equal(t, colName, aliasDesc.CollectionName)
	require.Equal(t, dbName, aliasDesc.DbName)

	indexes, err := reader.ListIndexes(ctx, NewListIndexOption(colName))
	require.NoError(t, err)
	require.Equal(t, []string{"text_bm25_idx", "vec_hnsw"}, indexes)

	for _, idxName := range []string{"vec_hnsw", "text_bm25_idx"} {
		idxDesc, err := reader.DescribeIndex(ctx, NewDescribeIndexOption(colName, idxName))
		require.NoError(t, err)
		require.Equal(t, int64(3), idxDesc.TotalRows)
	}

	qRes, err := reader.Query(ctx, NewQueryOption(aliasName).WithFilter("id >= 1").WithOutputFields("id", "tag"))
	require.NoError(t, err)
	require.Equal(t, 3, qRes.Len())

	countRes, err := reader.Query(ctx, NewQueryOption(colName).WithOutputFields("count(*)"))
	require.NoError(t, err)
	require.Equal(t, 1, countRes.Len())

	getRes, err := reader.Get(ctx, NewQueryOption(colName).WithIDs(column.NewColumnInt64("id", []int64{2, 3})).WithOutputFields("id", "tag"))
	require.NoError(t, err)
	require.Equal(t, 2, getRes.Len())

	vecRes, err := reader.Search(ctx, NewSearchOption(colName, 2, []entity.Vector{entity.FloatVector{1, 0, 0, 0}}).WithANNSField("vec").WithSearchParam("params", `{"ef":32}`).WithOutputFields("tag"))
	require.NoError(t, err)
	require.Len(t, vecRes, 1)
	require.Equal(t, 2, vecRes[0].ResultCount)

	bm25Res, err := reader.Search(ctx, NewSearchOption(colName, 2, []entity.Vector{entity.Text("opengauss vector")}).WithANNSField("sparse_bm25").WithOutputFields("tag"))
	require.NoError(t, err)
	require.Len(t, bm25Res, 1)
	require.GreaterOrEqual(t, bm25Res[0].ResultCount, 1)

	hybridRes, err := reader.HybridSearch(ctx, NewHybridSearchOption(colName, 3,
		NewAnnRequest("vec", 3, entity.FloatVector{0, 0, 1, 0}).WithSearchParam("params", `{"ef":32}`),
		NewAnnRequest("sparse_bm25", 3, entity.Text("hybrid bm25")),
	).WithOutputFields("tag"))
	require.NoError(t, err)
	require.Len(t, hybridRes, 1)
	require.GreaterOrEqual(t, hybridRes[0].ResultCount, 1)

	// QueryIterator with finite limit >= 0 and Unlimited (-1, server-side cursor).
	for _, limit := range []int64{3, Unlimited} {
		qIter, err := reader.QueryIterator(ctx, NewQueryIteratorOption(colName).WithBatchSize(2).WithIteratorLimit(limit).WithOutputFields("id"))
		require.NoError(t, err)
		require.Equal(t, 3, drainQueryIter(t, ctx, qIter))
	}

	sIter, err := reader.SearchIterator(ctx, NewSearchIteratorOption(colName, entity.FloatVector{1, 0, 0, 0}).WithANNSField("vec").WithBatchSize(2).WithIteratorLimit(3).WithOutputFields("tag"))
	require.NoError(t, err)
	require.Equal(t, 3, drainSearchIter(t, ctx, sIter))

	_, err = reader.RefreshLoad(ctx, NewRefreshLoadOption(colName))
	require.NoError(t, err)
	_, err = reader.Flush(ctx, NewFlushOption(colName))
	require.NoError(t, err)
}

func TestReadOnlyMinimalPrivilegesFullMatrix(t *testing.T) {
	writerDSN := os.Getenv("OPENGAUSS_DSN")
	readerDSN := os.Getenv("OPENGAUSS_READONLY_DSN")
	if writerDSN == "" || readerDSN == "" {
		t.Skip("OPENGAUSS_DSN and OPENGAUSS_READONLY_DSN are required for minimal-privilege read-only matrix test")
	}

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()

	writer, coldReader, roRoot, readerRole := setupReadOnlyRootSchema(t, ctx, writerDSN, readerDSN, "ro_mat")

	// Confirm the reader role enforces default_transaction_read_only = on and has USAGE without CREATE.
	var defaultRO, txRO string
	require.NoError(t, coldReader.db.QueryRowContext(ctx, "SHOW default_transaction_read_only").Scan(&defaultRO))
	require.NoError(t, coldReader.db.QueryRowContext(ctx, "SHOW transaction_read_only").Scan(&txRO))
	require.Equal(t, "on", defaultRO)
	require.Equal(t, "on", txRO)

	var hasUsage, hasCreate bool
	require.NoError(t, coldReader.db.QueryRowContext(ctx, "SELECT pg_catalog.has_schema_privilege(current_user,$1,'USAGE'), pg_catalog.has_schema_privilege(current_user,$1,'CREATE')", roRoot).Scan(&hasUsage, &hasCreate))
	require.True(t, hasUsage)
	require.False(t, hasCreate)

	// Phase 1: Empty / uninitialized default DB schema.
	dbs, err := coldReader.ListDatabase(ctx, NewListDatabaseOption())
	require.NoError(t, err)
	require.Equal(t, []string{"default"}, dbs)
	_, err = coldReader.DescribeDatabase(ctx, NewDescribeDatabaseOption("missing_db"))
	require.ErrorIs(t, err, ErrNotFound)
	require.NoError(t, coldReader.UseDatabase(ctx, NewUseDatabaseOption("default")))
	require.ErrorIs(t, coldReader.UseDatabase(ctx, NewUseDatabaseOption("missing_db")), ErrNotFound)
	assertEmptySchemaReadOnlyMatrix(t, coldReader, "default")

	var tableCount int
	require.NoError(t, writer.db.QueryRowContext(ctx, "SELECT count(*) FROM pg_catalog.pg_class c JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace WHERE n.nspname=$1", roRoot).Scan(&tableCount))
	require.Equal(t, 0, tableCount, "read-only cold reads must never create tables")

	// Phase 2: Initialize default DB + empty non-default DB + initialized non-default DB.
	setupReadOnlyRichCollection(t, writer, "ro_items", "items_alias")
	require.NoError(t, writer.CreateDatabase(ctx, NewCreateDatabaseOption("db_ro_empty")))
	emptyPhys := logicalPhysicalSchema(t, writer, "db_ro_empty")
	// Drop catalog tables in db_ro_empty so we test a genuinely empty non-default schema.
	for _, tbl := range []string{partitionCatalogName, aliasCatalogName, catalogName} {
		_, err = writer.db.ExecContext(ctx, "DROP TABLE "+schemaRelation(emptyPhys, tbl)+" RESTRICT")
		require.NoError(t, err)
	}
	grantSchemaReadOnly(t, writer, emptyPhys, readerRole)

	require.NoError(t, writer.CreateDatabase(ctx, NewCreateDatabaseOption("db_ro_init")))
	initPhys := logicalPhysicalSchema(t, writer, "db_ro_init")
	grantSchemaReadOnly(t, writer, initPhys, readerRole)
	require.NoError(t, writer.UseDatabase(ctx, NewUseDatabaseOption("db_ro_init")))
	setupReadOnlyRichCollection(t, writer, "ro_items", "items_alias")
	require.NoError(t, writer.UseDatabase(ctx, NewUseDatabaseOption("default")))

	// Verify BOTH the pre-existing coldReader (must not have negatively cached missing tables)
	// and a brand-new freshReader.
	freshReader, err := New(ctx, &ClientConfig{DSN: readerDSN, Schema: roRoot, MaxOpenConns: 4, MaxIdleConns: 2})
	require.NoError(t, err)
	defer freshReader.Close(context.Background())

	for _, reader := range []*Client{coldReader, freshReader} {
		require.NoError(t, reader.UseDatabase(ctx, NewUseDatabaseOption("db_ro_empty")))
		assertEmptySchemaReadOnlyMatrix(t, reader, "db_ro_empty")
		for _, dbName := range []string{"default", "db_ro_init"} {
			require.NoError(t, reader.UseDatabase(ctx, NewUseDatabaseOption(dbName)))
			matCtx, matCancel := context.WithTimeout(ctx, 30*time.Second)
			assertInitializedReadOnlyMatrix(t, matCtx, reader, dbName, "ro_items", "items_alias", true)
			matCancel()
		}
	}

	// Phase 3: BM25 write rebuilds corpus table (DROP + CREATE) -> reader immediately re-queries BM25 & HybridSearch.
	for i, dbName := range []string{"default", "db_ro_init"} {
		token := fmt.Sprintf("quantumrebuild%d", i)
		require.NoError(t, writer.UseDatabase(ctx, NewUseDatabaseOption(dbName)))
		_, err = writer.Insert(ctx, NewColumnBasedInsertOption("ro_items",
			column.NewColumnInt64("id", []int64{100 + int64(i)}),
			column.NewColumnVarChar("tag", []string{"rebuilt"}),
			column.NewColumnVarChar("text", []string{"fresh " + token + " document"}),
			column.NewColumnFloatVector("vec", 4, [][]float32{{0, 0, 0, 1}}),
		))
		require.NoError(t, err)

		require.NoError(t, freshReader.UseDatabase(ctx, NewUseDatabaseOption(dbName)))
		bm25Res, err := freshReader.Search(ctx, NewSearchOption("ro_items", 3, []entity.Vector{entity.Text(token)}).WithANNSField("sparse_bm25").WithOutputFields("tag"))
		require.NoError(t, err)
		require.Len(t, bm25Res, 1)
		require.Equal(t, 1, bm25Res[0].ResultCount)
		idVal, err := bm25Res[0].IDs.GetAsInt64(0)
		require.NoError(t, err)
		require.Equal(t, int64(100+i), idVal)

		hybridRes, err := freshReader.HybridSearch(ctx, NewHybridSearchOption("ro_items", 3,
			NewAnnRequest("vec", 3, entity.FloatVector{0, 0, 0, 1}),
			NewAnnRequest("sparse_bm25", 3, entity.Text(token)),
		).WithOutputFields("tag"))
		require.NoError(t, err)
		require.Len(t, hybridRes, 1)
		require.GreaterOrEqual(t, hybridRes[0].ResultCount, 1)
	}

	// Phase 4: Read-only role cannot execute write/DDL APIs.
	require.NoError(t, freshReader.UseDatabase(ctx, NewUseDatabaseOption("default")))
	_, insErr := freshReader.Insert(ctx, NewColumnBasedInsertOption("ro_items",
		column.NewColumnInt64("id", []int64{999}),
		column.NewColumnVarChar("tag", []string{"nope"}),
		column.NewColumnVarChar("text", []string{"forbidden"}),
		column.NewColumnFloatVector("vec", 4, [][]float32{{1, 1, 1, 1}}),
	))
	for _, writeErr := range []error{
		freshReader.CreateCollection(ctx, NewCreateCollectionOption("ro_forbidden", testSchema())),
		freshReader.CreateDatabase(ctx, NewCreateDatabaseOption("ro_forbidden_db")),
		freshReader.DropCollection(ctx, NewDropCollectionOption("ro_items")),
		insErr,
	} {
		assertReadOnlyWriteDenied(t, writeErr)
	}

	// Phase 5: Revoking SELECT on an existing catalog table surfaces 42501 (never silently treated as empty).
	_, err = writer.db.ExecContext(ctx, "REVOKE SELECT ON "+schemaRelation(roRoot, aliasCatalogName)+" FROM "+pq.QuoteIdentifier(readerRole))
	require.NoError(t, err)
	revokedReader, err := New(ctx, &ClientConfig{DSN: readerDSN, Schema: roRoot})
	require.NoError(t, err)
	defer revokedReader.Close(context.Background())
	_, err = revokedReader.DescribeAlias(ctx, NewDescribeAliasOption("items_alias"))
	require.Error(t, err)
	var permErr *Error
	require.ErrorAs(t, err, &permErr)
	require.Equal(t, "42501", permErr.SQLState())
}

func TestReadPathsHandleMissingOptionalMetadataTables(t *testing.T) {
	writerDSN := os.Getenv("OPENGAUSS_DSN")
	if writerDSN == "" {
		t.Skip("OPENGAUSS_DSN is required")
	}
	readerDSN := os.Getenv("OPENGAUSS_READONLY_DSN")
	if readerDSN == "" {
		readerDSN = writerDSN
	}

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()

	writer, reader, schema, _ := setupReadOnlyRootSchema(t, ctx, writerDSN, readerDSN, "ro_opt")
	setupReadOnlyRichCollection(t, writer, "opt_items", "opt_alias")

	// Drop optional alias and partition catalogs; leave collection catalog intact.
	// Also _og_milvus_databases was never created in this root schema.
	for _, tbl := range []string{aliasCatalogName, partitionCatalogName} {
		_, err := writer.db.ExecContext(ctx, "DROP TABLE "+schemaRelation(schema, tbl)+" RESTRICT")
		require.NoError(t, err)
	}

	// Cold reader must gracefully skip missing optional tables without 42P01.
	dbs, err := reader.ListDatabase(ctx, NewListDatabaseOption())
	require.NoError(t, err)
	require.Equal(t, []string{"default"}, dbs)

	_, err = reader.DescribeDatabase(ctx, NewDescribeDatabaseOption("default"))
	require.NoError(t, err)
	_, err = reader.DescribeDatabase(ctx, NewDescribeDatabaseOption("missing_db"))
	require.ErrorIs(t, err, ErrNotFound)

	for target, want := range map[string]bool{"opt_items": true, "opt_alias": false} {
		got, err := reader.HasCollection(ctx, NewHasCollectionOption(target))
		require.NoError(t, err)
		require.Equal(t, want, got, target)
	}

	aliases, err := reader.ListAliases(ctx, NewListAliasesOption("opt_items"))
	require.NoError(t, err)
	require.Empty(t, aliases)
	_, err = reader.DescribeAlias(ctx, NewDescribeAliasOption("opt_alias"))
	require.ErrorIs(t, err, ErrNotFound)

	parts, err := reader.ListPartitions(ctx, NewListPartitionOption("opt_items"))
	require.NoError(t, err)
	require.Equal(t, []string{defaultPartitionName}, parts)

	for part, want := range map[string]bool{defaultPartitionName: true, "p1": false} {
		got, err := reader.HasPartition(ctx, NewHasPartitionOption("opt_items", part))
		require.NoError(t, err)
		require.Equal(t, want, got, part)
	}

	defState, err := reader.GetLoadState(ctx, NewGetLoadStateOption("opt_items", defaultPartitionName))
	require.NoError(t, err)
	require.Equal(t, entity.LoadStateLoaded, defState.State)
	_, err = reader.GetLoadState(ctx, NewGetLoadStateOption("opt_items", "p1"))
	require.ErrorIs(t, err, ErrNotFound)

	qRes, err := reader.Query(ctx, NewQueryOption("opt_items").WithFilter("id > 0").WithOutputFields("id"))
	require.NoError(t, err)
	require.Equal(t, 2, qRes.Len(), "without partition catalog, reads scope to _default only")

	bm25Res, err := reader.Search(ctx, NewSearchOption("opt_items", 2, []entity.Vector{entity.Text("opengauss vector")}).WithANNSField("sparse_bm25"))
	require.NoError(t, err)
	require.Len(t, bm25Res, 1)
	require.GreaterOrEqual(t, bm25Res[0].ResultCount, 1)

	hybridRes, err := reader.HybridSearch(ctx, NewHybridSearchOption("opt_items", 2,
		NewAnnRequest("vec", 2, entity.FloatVector{1, 0, 0, 0}),
		NewAnnRequest("sparse_bm25", 2, entity.Text("opengauss")),
	))
	require.NoError(t, err)
	require.Len(t, hybridRes, 1)
	require.GreaterOrEqual(t, hybridRes[0].ResultCount, 1)

	// Fresh writer calling CreateCollection ensures missing optional metadata tables are re-created.
	freshWriter, err := New(ctx, &ClientConfig{DSN: writerDSN, Schema: schema, MaxOpenConns: 2, MaxIdleConns: 1})
	require.NoError(t, err)
	defer freshWriter.Close(context.Background())
	require.NoError(t, freshWriter.CreateCollection(ctx, NewCreateCollectionOption("opt_second", testSchema())))
	for _, tbl := range []string{catalogName, aliasCatalogName, partitionCatalogName} {
		require.True(t, relationExists(t, freshWriter, schema, tbl), "CreateCollection must ensure %s exists", tbl)
	}
}

func TestReadPathsNeverBlockOnCatalogRowUpdateOrShareUpdateExclusive(t *testing.T) {
	c := integrationClient(t)
	ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
	defer cancel()

	colName := "lock_matrix_" + strconv.FormatInt(time.Now().UnixNano(), 36)
	aliasName := colName + "_alias"
	setupReadOnlyRichCollection(t, c, colName, aliasName)
	cleanupSQLCollection(t, c, colName, 15*time.Second)
	t.Cleanup(func() {
		cleanCtx, cleanCancel := context.WithTimeout(context.Background(), 15*time.Second)
		defer cleanCancel()
		_ = c.DropAlias(cleanCtx, NewDropAliasOption(aliasName))
	})

	physical := collectionPhysicalName(t, c, colName)

	// Open a separate reader client so connection pool limits on c do not interfere.
	reader, err := New(ctx, &ClientConfig{DSN: os.Getenv("OPENGAUSS_DSN"), Schema: c.baseSchema, MaxOpenConns: 4, MaxIdleConns: 2})
	require.NoError(t, err)
	defer reader.Close(context.Background())

	// Hold FOR UPDATE on catalog row AND SHARE UPDATE EXCLUSIVE on both source table and BM25 corpus table.
	// SHARE UPDATE EXCLUSIVE (same lock as ANALYZE) conflicts with SHARE and SHARE ROW EXCLUSIVE,
	// but does NOT conflict with ACCESS SHARE.
	blocker, err := c.db.BeginTx(ctx, nil)
	require.NoError(t, err)
	defer blocker.Rollback()

	var lockedPhysical string
	require.NoError(t, blocker.QueryRowContext(ctx, "SELECT physical_name FROM "+c.relation(catalogName)+" WHERE name=$1 FOR UPDATE", colName).Scan(&lockedPhysical))
	require.Equal(t, physical, lockedPhysical)
	for _, rel := range []string{physical, bm25CorpusName(physical)} {
		_, err = blocker.ExecContext(ctx, "LOCK TABLE "+c.relation(rel)+" IN SHARE UPDATE EXCLUSIVE MODE")
		require.NoError(t, err)
	}

	readCtx, readCancel := context.WithTimeout(ctx, 5*time.Second)
	defer readCancel()
	// Every read API (including BM25 Search, HybridSearch, and both iterators) must complete without blocking.
	assertInitializedReadOnlyMatrix(t, readCtx, reader, "default", colName, aliasName, false)
	require.NoError(t, blocker.Rollback())

	// Non-default database registry row FOR UPDATE (without DropDatabase advisory lock)
	// must not block ListDatabase, DescribeDatabase, UseDatabase, or reads in that DB.
	dbName := "lock_matrix_db_" + strconv.FormatInt(time.Now().UnixNano(), 36)
	newLogicalDatabase(t, c, dbName)
	dbBlocker, err := c.db.BeginTx(ctx, nil)
	require.NoError(t, err)
	defer dbBlocker.Rollback()
	var dbPhys string
	require.NoError(t, dbBlocker.QueryRowContext(ctx, "SELECT physical_schema FROM "+c.databaseRelation()+" WHERE name=$1 FOR UPDATE", dbName).Scan(&dbPhys))
	dbReadCtx, dbReadCancel := context.WithTimeout(ctx, 5*time.Second)
	defer dbReadCancel()
	_, err = reader.ListDatabase(dbReadCtx, NewListDatabaseOption())
	require.NoError(t, err)
	_, err = reader.DescribeDatabase(dbReadCtx, NewDescribeDatabaseOption(dbName))
	require.NoError(t, err)
	require.NoError(t, reader.UseDatabase(dbReadCtx, NewUseDatabaseOption(dbName)))
	_, err = reader.ListCollections(dbReadCtx, NewListCollectionOption())
	require.NoError(t, err)
	require.NoError(t, reader.UseDatabase(dbReadCtx, NewUseDatabaseOption("default")))
	require.NoError(t, dbBlocker.Rollback())

	// Concurrent BM25 writes + BM25 reads across multiple rounds must not deadlock (40P01).
	var wg sync.WaitGroup
	errs := make(chan error, 16)
	for g := 0; g < 2; g++ {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			for round := 0; round < 3; round++ {
				id := int64(1000 + worker*100 + round)
				_, wErr := reader.Insert(ctx, NewColumnBasedInsertOption(colName,
					column.NewColumnInt64("id", []int64{id}),
					column.NewColumnVarChar("tag", []string{"conc"}),
					column.NewColumnVarChar("text", []string{"concurrent opengauss bm25 write"}),
					column.NewColumnFloatVector("vec", 4, [][]float32{{0.5, 0.5, 0, 0}}),
				))
				if wErr != nil {
					errs <- wErr
					return
				}
			}
		}(g)
	}
	for g := 0; g < 2; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for round := 0; round < 3; round++ {
				if _, rErr := reader.Search(ctx, NewSearchOption(colName, 2, []entity.Vector{entity.Text("opengauss")}).WithANNSField("sparse_bm25")); rErr != nil {
					errs <- rErr
					return
				}
			}
		}()
	}
	wg.Wait()
	close(errs)
	for e := range errs {
		require.NoError(t, e)
	}
}
