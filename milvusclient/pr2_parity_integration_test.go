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
	"fmt"
	"os"
	"regexp"
	"strings"
	"testing"
	"time"

	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/index"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"
)

func setupVarCharAutoIDCollection(t *testing.T, c *Client, name string, maxLen int64, schemaAutoID bool) string {
	t.Helper()
	ctx := context.Background()
	schema := entity.NewSchema().
		WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeVarChar).WithMaxLength(maxLen).WithIsPrimaryKey(true).WithIsAutoID(true)).
		WithField(entity.NewField().WithName("label").WithDataType(entity.FieldTypeVarChar).WithMaxLength(64)).
		WithField(entity.NewField().WithName("vector").WithDataType(entity.FieldTypeFloatVector).WithDim(2))
	if schemaAutoID {
		schema.WithAutoID(true)
	}
	require.NoError(t, c.CreateCollection(ctx, official.NewCreateCollectionOption(name, schema)))
	t.Cleanup(func() { _ = c.DropCollection(ctx, official.NewDropCollectionOption(name)) })
	createIndexAndLoad(t, c, name, "vector", index.NewFlatIndex(entity.L2))
	return collectionPhysicalName(t, c, name)
}

func makeLabelVecBatch(n int, prefix string, swap bool) ([]string, [][]float32) {
	labels := make([]string, n)
	vecs := make([][]float32, n)
	for i := 0; i < n; i++ {
		labels[i] = fmt.Sprintf("%s%d", prefix, i)
		if swap {
			vecs[i] = []float32{1, float32(i)}
		} else {
			vecs[i] = []float32{float32(i), 1}
		}
	}
	return labels, vecs
}

func TestVarCharAutoIDShortAndLongBinaryAndUpsert(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()

	t.Run("max_length >= 20 decimal, explicit PK, mixed reject, large batch, Upsert, sequence cleanup", func(t *testing.T) {
		name := "varchar_autoid_long"
		// Only set field-level AutoID to verify schema normalization too.
		physical := setupVarCharAutoIDCollection(t, c, name, 32, false)

		// Omitted PK -> decimal sequence ("1", "2").
		autoRes, err := c.Insert(ctx, official.NewColumnBasedInsertOption(name).
			WithVarcharColumn("label", []string{"auto1", "auto2"}).
			WithFloatVectorColumn("vector", 2, [][]float32{{1, 0}, {0, 1}}))
		require.NoError(t, err)
		require.Equal(t, int64(2), autoRes.InsertCount)
		id0, err := autoRes.IDs.GetAsString(0)
		require.NoError(t, err)
		id1, err := autoRes.IDs.GetAsString(1)
		require.NoError(t, err)
		require.Equal(t, "1", id0)
		require.Equal(t, "2", id1)

		// Explicit PK -> preserved verbatim without deduplicating against table.
		expRes, err := c.Insert(ctx, official.NewColumnBasedInsertOption(name).
			WithVarcharColumn("id", []string{"custom-a", "custom-a", "1"}).
			WithVarcharColumn("label", []string{"exp1", "exp2", "dup-auto"}).
			WithFloatVectorColumn("vector", 2, [][]float32{{1, 1}, {2, 2}, {3, 3}}))
		require.NoError(t, err)
		require.Equal(t, int64(3), expRes.InsertCount)
		exp0, _ := expRes.IDs.GetAsString(0)
		exp1, _ := expRes.IDs.GetAsString(1)
		exp2, _ := expRes.IDs.GetAsString(2)
		require.Equal(t, []string{"custom-a", "custom-a", "1"}, []string{exp0, exp1, exp2})

		// Mixed explicit and omitted PK in row-based batch must fail with ErrInvalidArgument.
		_, err = c.Insert(ctx, official.NewRowBasedInsertOption(name,
			map[string]any{"id": "mixed-1", "label": "m1", "vector": []float32{1, 0}},
			map[string]any{"label": "m2", "vector": []float32{0, 1}},
		).WithKeepAutoIDPk(true))
		require.ErrorIs(t, err, ErrInvalidArgument)

		// Large batch (>= 512 rows) with omitted PK.
		const bulkN = 520
		labels, vecs := makeLabelVecBatch(bulkN, "bulk-", false)
		bulkAuto, err := c.Insert(ctx, official.NewColumnBasedInsertOption(name).
			WithVarcharColumn("label", labels).
			WithFloatVectorColumn("vector", 2, vecs))
		require.NoError(t, err)
		require.Equal(t, int64(bulkN), bulkAuto.InsertCount)
		firstBulk, _ := bulkAuto.IDs.GetAsString(0)
		lastBulk, _ := bulkAuto.IDs.GetAsString(bulkN - 1)
		require.Equal(t, "3", firstBulk)
		require.Equal(t, "522", lastBulk)

		// Large batch (>= 512 rows) with explicit PK.
		expIDs := make([]string, bulkN)
		for i := 0; i < bulkN; i++ {
			expIDs[i] = fmt.Sprintf("explicit-bin-%04d", i)
		}
		bulkExp, err := c.Insert(ctx, official.NewColumnBasedInsertOption(name).
			WithVarcharColumn("id", expIDs).
			WithVarcharColumn("label", labels).
			WithFloatVectorColumn("vector", 2, vecs))
		require.NoError(t, err)
		require.Equal(t, int64(bulkN), bulkExp.InsertCount)
		gotFirstExp, _ := bulkExp.IDs.GetAsString(0)
		require.Equal(t, "explicit-bin-0000", gotFirstExp)

		// AutoID Upsert: full replacement generates a new decimal PK; partial preserves PK.
		upRes, err := c.Upsert(ctx, official.NewRowBasedInsertOption(name,
			map[string]any{"id": "2", "label": "upserted", "vector": []float32{9, 9}},
		).WithKeepAutoIDPk(true))
		require.NoError(t, err)
		newPK, err := upRes.IDs.GetAsString(0)
		require.NoError(t, err)
		require.NotEqual(t, "2", newPK)
		require.Equal(t, "523", newPK)

		oldRows, err := c.Get(ctx, official.NewQueryOption(name).WithIDs(column.NewColumnVarChar("id", []string{"2"})).WithOutputFields("label"))
		require.NoError(t, err)
		require.Equal(t, 0, oldRows.Len())

		partRes, err := c.Upsert(ctx, official.NewRowBasedInsertOption(name,
			map[string]any{"id": newPK, "label": "partial-updated"},
		).WithKeepAutoIDPk(true).WithPartialUpdate(true))
		require.NoError(t, err)
		partPK, _ := partRes.IDs.GetAsString(0)
		require.Equal(t, newPK, partPK)

		gotNew, err := c.Get(ctx, official.NewQueryOption(name).WithIDs(column.NewColumnVarChar("id", []string{newPK})).WithOutputFields("label"))
		require.NoError(t, err)
		require.Equal(t, 1, gotNew.Len())
		gotLabel, _ := gotNew.GetColumn("label").GetAsString(0)
		require.Equal(t, "partial-updated", gotLabel)

		// DropCollection must clean up <physical>_auto sequence.
		require.NoError(t, c.DropCollection(ctx, official.NewDropCollectionOption(name)))
		require.False(t, relationExists(t, c, c.schema, physical+"_auto"), "AutoID sequence should be cleaned up on DropCollection")
	})

	t.Run("max_length < 20 base36 large batch and Upsert", func(t *testing.T) {
		name := "varchar_autoid_short2"
		setupVarCharAutoIDCollection(t, c, name, 2, true)

		const bulkN = 520
		labels, vecs := makeLabelVecBatch(bulkN, "b", true)
		res, err := c.Insert(ctx, official.NewColumnBasedInsertOption(name).
			WithVarcharColumn("label", labels).
			WithFloatVectorColumn("vector", 2, vecs))
		require.NoError(t, err)
		require.Equal(t, int64(bulkN), res.InsertCount)
		base36Pattern := regexp.MustCompile(`^[0-9a-z]{1,2}$`)
		seen := make(map[string]bool, bulkN)
		for i := 0; i < bulkN; i++ {
			k, err := res.IDs.GetAsString(i)
			require.NoError(t, err)
			require.True(t, base36Pattern.MatchString(k), "invalid base36 id %q at %d", k, i)
			require.False(t, seen[k], "duplicate id %q", k)
			seen[k] = true
		}
		k0, _ := res.IDs.GetAsString(0)
		k35, _ := res.IDs.GetAsString(35)
		k36, _ := res.IDs.GetAsString(36)
		require.Equal(t, "0", k0)
		require.Equal(t, "z", k35)
		require.Equal(t, "10", k36)

		// Upsert generates a new base36 PK within max_length=2.
		upRes, err := c.Upsert(ctx, official.NewRowBasedInsertOption(name,
			map[string]any{"id": k0, "label": "replaced", "vector": []float32{2, 2}},
		).WithKeepAutoIDPk(true))
		require.NoError(t, err)
		newKey, err := upRes.IDs.GetAsString(0)
		require.NoError(t, err)
		require.True(t, base36Pattern.MatchString(newKey))
		require.False(t, seen[newKey])
	})

	t.Run("max_length=1 exhausts after 36 base36 keys atomically", func(t *testing.T) {
		name := "varchar_autoid_short1"
		setupVarCharAutoIDCollection(t, c, name, 1, true)

		labels, vecs := makeLabelVecBatch(36, "k", false)
		res, err := c.Insert(ctx, official.NewColumnBasedInsertOption(name).
			WithVarcharColumn("label", labels).
			WithFloatVectorColumn("vector", 2, vecs))
		require.NoError(t, err)
		require.Equal(t, int64(36), res.InsertCount)

		// 37th auto ID overflows max_length=1 and fails atomically.
		_, err = c.Insert(ctx, official.NewColumnBasedInsertOption(name).
			WithVarcharColumn("label", []string{"overflow"}).
			WithFloatVectorColumn("vector", 2, [][]float32{{9, 9}}))
		require.ErrorIs(t, err, ErrInvalidArgument)

		stats, err := c.GetCollectionStats(ctx, official.NewGetCollectionStatsOption(name))
		require.NoError(t, err)
		require.Equal(t, "36", stats["row_count"])

		// Explicit PK still works without touching the sequence.
		expRes, err := c.Insert(ctx, official.NewColumnBasedInsertOption(name).
			WithVarcharColumn("id", []string{"Z"}).
			WithVarcharColumn("label", []string{"explicit"}).
			WithFloatVectorColumn("vector", 2, [][]float32{{8, 8}}))
		require.NoError(t, err)
		gotID, _ := expRes.IDs.GetAsString(0)
		require.Equal(t, "Z", gotID)
	})
}

func TestUnicodeFieldNamesAndLegacyReadability(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()

	// Reject invalid field names on CreateCollection.
	for _, bad := range []string{"_foo", "AND", "Exists", strings.Repeat("中", 21) + "a", "a\x00b", "字段，名", "字段\u3000名"} {
		badSchema := entity.NewSchema().
			WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).
			WithField(entity.NewField().WithName(bad).WithDataType(entity.FieldTypeVarChar).WithMaxLength(16).WithNullable(true)).
			WithField(entity.NewField().WithName("vec").WithDataType(entity.FieldTypeFloatVector).WithDim(2))
		err := c.CreateCollection(ctx, official.NewCreateCollectionOption("bad_unicode_field", badSchema))
		require.ErrorIs(t, err, ErrInvalidArgument, "CreateCollection accepted invalid field %q", bad)
	}

	// Create collection with Unicode PK, scalar, and vector fields.
	name := "unicode_fields_coll"
	exact63 := strings.Repeat("中", 21) // 63 UTF-8 bytes
	schema := entity.NewSchema().
		WithField(entity.NewField().WithName("主键_1").WithDataType(entity.FieldTypeVarChar).WithMaxLength(32).WithIsPrimaryKey(true)).
		WithField(entity.NewField().WithName("标题_1").WithDataType(entity.FieldTypeVarChar).WithMaxLength(32)).
		WithField(entity.NewField().WithName("向量_1").WithDataType(entity.FieldTypeFloatVector).WithDim(2))
	require.NoError(t, c.CreateCollection(ctx, official.NewCreateCollectionOption(name, schema)))
	t.Cleanup(func() { _ = c.DropCollection(ctx, official.NewDropCollectionOption(name)) })

	// Add valid Unicode fields (including exact 63 UTF-8 bytes) and reject invalid ones.
	require.NoError(t, c.AddCollectionField(ctx, NewAddCollectionFieldOption(name,
		entity.NewField().WithName("标签_2").WithDataType(entity.FieldTypeVarChar).WithMaxLength(32).WithNullable(true))))
	require.NoError(t, c.AddCollectionField(ctx, NewAddCollectionFieldOption(name,
		entity.NewField().WithName(exact63).WithDataType(entity.FieldTypeInt64).WithNullable(true))))

	for _, bad := range []string{"_bar", "or", "TRUE", "Exists", strings.Repeat("中", 21) + "a", "字段，名"} {
		err := c.AddCollectionField(ctx, NewAddCollectionFieldOption(name,
			entity.NewField().WithName(bad).WithDataType(entity.FieldTypeVarChar).WithMaxLength(16).WithNullable(true)))
		require.ErrorIs(t, err, ErrInvalidArgument, "AddCollectionField accepted invalid field %q", bad)
	}

	createIndexAndLoad(t, c, name, "向量_1", index.NewFlatIndex(entity.L2))

	_, err := c.Insert(ctx, official.NewColumnBasedInsertOption(name).
		WithVarcharColumn("主键_1", []string{"k1", "k2"}).
		WithVarcharColumn("标题_1", []string{"测试", "其他"}).
		WithVarcharColumn("标签_2", []string{"热", "冷"}).
		WithInt64Column(exact63, []int64{10, 20}).
		WithFloatVectorColumn("向量_1", 2, [][]float32{{1, 0}, {0, 1}}))
	require.NoError(t, err)

	// Query with Unicode filter expression and OutputFields.
	queried, err := c.Query(ctx, official.NewQueryOption(name).
		WithFilter(`标题_1 == "测试" and 标签_2 == "热"`).
		WithOutputFields("主键_1", "标题_1", exact63))
	require.NoError(t, err)
	require.Equal(t, 1, queried.Len())
	gotPK, _ := queried.GetColumn("主键_1").GetAsString(0)
	gotVal, _ := queried.GetColumn(exact63).GetAsInt64(0)
	require.Equal(t, "k1", gotPK)
	require.Equal(t, int64(10), gotVal)

	// Get by Unicode PK column name.
	got, err := c.Get(ctx, NewQueryOption(name).
		WithIDs(column.NewColumnVarChar("主键_1", []string{"k2"})).
		WithOutputFields("标题_1"))
	require.NoError(t, err)
	require.Equal(t, 1, got.Len())
	gotTitle, _ := got.GetColumn("标题_1").GetAsString(0)
	require.Equal(t, "其他", gotTitle)

	// Search with Unicode vector & output field.
	searched, err := c.Search(ctx, official.NewSearchOption(name, 1, []entity.Vector{entity.FloatVector{1, 0}}).
		WithANNSField("向量_1").
		WithOutputFields("标题_1"))
	require.NoError(t, err)
	require.Len(t, searched, 1)
	require.Equal(t, 1, searched[0].ResultCount)

	// AlterCollectionFieldProperty & DropCollectionField on Unicode fields.
	require.NoError(t, c.ReleaseCollection(ctx, NewReleaseCollectionOption(name)))
	require.NoError(t, c.AlterCollectionFieldProperty(ctx, NewAlterCollectionFieldPropertiesOption(name, "标题_1").WithProperty("max_length", 64)))
	require.NoError(t, c.DropCollectionField(ctx, NewDropCollectionFieldOption(name, "标签_2")))

	// Pre-existing legacy field readability: simulate an existing collection that
	// already has a leading-underscore column "_legacy_col" in catalog + table.
	legacyName := "legacy_field_readable"
	require.NoError(t, c.CreateCollection(ctx, official.NewCreateCollectionOption(legacyName, testSchema())))
	t.Cleanup(func() { _ = c.DropCollection(ctx, official.NewDropCollectionOption(legacyName)) })
	var physical string
	var rawSchema []byte
	require.NoError(t, c.db.QueryRowContext(ctx, "SELECT physical_name, schema_data FROM "+c.relation(catalogName)+" WHERE name=$1", legacyName).Scan(&physical, &rawSchema))
	pb := new(schemapb.CollectionSchema)
	require.NoError(t, proto.Unmarshal(rawSchema, pb))
	pb.Fields = append(pb.Fields, &schemapb.FieldSchema{
		FieldID:    200,
		Name:       "_legacy_col",
		DataType:   schemapb.DataType_VarChar,
		Nullable:   true,
		TypeParams: []*commonpb.KeyValuePair{{Key: "max_length", Value: "32"}},
	})
	updatedSchema, err := proto.Marshal(pb)
	require.NoError(t, err)
	_, err = c.db.ExecContext(ctx, `ALTER TABLE `+c.relation(physical)+` ADD COLUMN "_legacy_col" TEXT`)
	require.NoError(t, err)
	_, err = c.db.ExecContext(ctx, "UPDATE "+c.relation(catalogName)+" SET schema_data=$1 WHERE physical_name=$2", updatedSchema, physical)
	require.NoError(t, err)

	desc, err := c.DescribeCollection(ctx, official.NewDescribeCollectionOption(legacyName))
	require.NoError(t, err)
	require.NotNil(t, schemaField(desc.Schema, "_legacy_col"))
	// Adding a valid new field to a legacy collection must still succeed.
	require.NoError(t, c.AddCollectionField(ctx, NewAddCollectionFieldOption(legacyName,
		entity.NewField().WithName("新字段_1").WithDataType(entity.FieldTypeVarChar).WithMaxLength(32).WithNullable(true))))

	createIndexAndLoad(t, c, legacyName, "vector", index.NewFlatIndex(entity.L2))
	_, err = c.Insert(ctx, official.NewColumnBasedInsertOption(legacyName).
		WithInt64Column("id", []int64{1}).
		WithVarcharColumn("label", []string{"ok"}).
		WithVarcharColumn("_legacy_col", []string{"old-value"}).
		WithVarcharColumn("新字段_1", []string{"new-value"}).
		WithFloatVectorColumn("vector", 2, [][]float32{{1, 0}}))
	require.NoError(t, err)
	legacyRows, err := c.Query(ctx, official.NewQueryOption(legacyName).
		WithFilter(`_legacy_col == "old-value"`).
		WithOutputFields("_legacy_col", "新字段_1"))
	require.NoError(t, err)
	require.Equal(t, 1, legacyRows.Len())
	gotLegacy, _ := legacyRows.GetColumn("_legacy_col").GetAsString(0)
	require.Equal(t, "old-value", gotLegacy)
}

func lockTableExclusive(t *testing.T, ctx context.Context, dsn, physicalRel string) *sql.Tx {
	t.Helper()
	rawConn, err := pq.NewConnector(dsn)
	require.NoError(t, err)
	db := sql.OpenDB(rawConn)
	t.Cleanup(func() { _ = db.Close() })
	lockTx, err := db.BeginTx(ctx, nil)
	require.NoError(t, err)
	t.Cleanup(func() { _ = lockTx.Rollback() })
	_, err = lockTx.ExecContext(ctx, "LOCK TABLE "+physicalRel+" IN ACCESS EXCLUSIVE MODE")
	require.NoError(t, err)
	return lockTx
}

func runBlockedVictimQuery(t *testing.T, ctx context.Context, dsn, schema, collName, physicalRel, controlSQL string) error {
	t.Helper()
	victim, err := New(ctx, &ClientConfig{DSN: dsn, Schema: schema, MaxOpenConns: 1, MaxIdleConns: 1})
	require.NoError(t, err)
	defer victim.Close(context.Background())

	var victimPID int64
	require.NoError(t, victim.db.QueryRowContext(ctx, "SELECT pg_backend_pid()").Scan(&victimPID))

	lockTableExclusive(t, ctx, dsn, physicalRel)

	errCh := make(chan error, 1)
	go func() {
		_, qErr := victim.Query(context.Background(), official.NewQueryOption(collName).WithOutputFields("label"))
		errCh <- qErr
	}()

	time.Sleep(150 * time.Millisecond)
	rawConn, err := pq.NewConnector(dsn)
	require.NoError(t, err)
	controlDB := sql.OpenDB(rawConn)
	defer controlDB.Close()
	var signaled bool
	require.NoError(t, controlDB.QueryRowContext(ctx, controlSQL, victimPID).Scan(&signaled))
	require.True(t, signaled)
	return <-errCh
}

func TestStructuredSanitizedDiagnosticsRealDB(t *testing.T) {
	dsn := os.Getenv("OPENGAUSS_DSN")
	require.NotEmpty(t, dsn, "OPENGAUSS_DSN is required")
	cfg, err := pq.ParseConfig(dsn)
	require.NoError(t, err)

	t.Run("auth failure 28* redacts credentials and endpoint", func(t *testing.T) {
		wrongSecret := fmt.Sprintf("invalid_%d", time.Now().UnixNano())
		badDSN := fmt.Sprintf("host=%s port=%d user=%s password=%s dbname=%s sslmode=disable",
			cfg.Host, cfg.Port, cfg.User, wrongSecret, cfg.Database)
		_, err := New(context.Background(), &ClientConfig{DSN: badDSN, ConnectTimeout: 5 * time.Second})
		require.Error(t, err)
		var sdkErr *Error
		require.ErrorAs(t, err, &sdkErr)
		require.Equal(t, StageConnect, sdkErr.Stage)
		require.True(t, strings.HasPrefix(sdkErr.SQLState(), "28"), "expected 28* SQLSTATE, got %q (%v)", sdkErr.SQLState(), err)
		require.False(t, sdkErr.ConnectionLost)
		require.False(t, sdkErr.TimedOut)
		require.Contains(t, strings.ToLower(sdkErr.Diagnostic), "authentication")
		for _, text := range []string{err.Error(), sdkErr.Diagnostic} {
			require.NotContains(t, text, wrongSecret)
			require.NotContains(t, text, cfg.Host)
			require.NotContains(t, text, fmt.Sprintf("%d", cfg.Port))
			require.NotContains(t, text, cfg.User)
		}
	})

	// Shared collection for execution timeout, query cancel (57014), lock unavailable (55P03),
	// mid-execution disconnect (57P01), and row-value redaction.
	c := integrationClient(t)
	ctx := context.Background()
	collName := "diag_real_coll"
	require.NoError(t, c.CreateCollection(ctx, official.NewCreateCollectionOption(collName, testSchema())))
	t.Cleanup(func() { _ = c.DropCollection(ctx, official.NewDropCollectionOption(collName)) })
	createIndexAndLoad(t, c, collName, "vector", index.NewFlatIndex(entity.L2))
	_, err = c.Insert(ctx, official.NewColumnBasedInsertOption(collName).
		WithInt64Column("id", []int64{1}).
		WithVarcharColumn("label", []string{"seed"}).
		WithFloatVectorColumn("vector", 2, [][]float32{{1, 0}}))
	require.NoError(t, err)

	physical := collectionPhysicalName(t, c, collName)
	physicalRel := c.relation(physical)

	t.Run("execution timeout", func(t *testing.T) {
		lockTableExclusive(t, ctx, dsn, physicalRel)
		shortCtx, cancel := context.WithTimeout(ctx, 200*time.Millisecond)
		defer cancel()
		_, err := c.Query(shortCtx, official.NewQueryOption(collName).WithOutputFields("label"))
		require.Error(t, err)
		var sdkErr *Error
		require.ErrorAs(t, err, &sdkErr)
		require.ErrorIs(t, err, context.DeadlineExceeded)
		require.Equal(t, StageExecute, sdkErr.Stage)
		require.True(t, sdkErr.TimedOut)
		require.Contains(t, strings.ToLower(sdkErr.Diagnostic), "timed out")
	})

	t.Run("query cancel 57014 via pg_cancel_backend", func(t *testing.T) {
		qErr := runBlockedVictimQuery(t, ctx, dsn, c.schema, collName, physicalRel, "SELECT pg_cancel_backend($1)")
		require.Error(t, qErr)
		var sdkErr *Error
		require.ErrorAs(t, qErr, &sdkErr)
		require.Equal(t, StageExecute, sdkErr.Stage)
		require.Equal(t, "57014", sdkErr.SQLState())
		require.False(t, sdkErr.TimedOut)
		require.False(t, sdkErr.ConnectionLost)
		require.Contains(t, strings.ToLower(sdkErr.Diagnostic), "canceled")
	})

	t.Run("lock unavailable 55P03 via real NOWAIT conflict", func(t *testing.T) {
		lockTableExclusive(t, ctx, dsn, physicalRel)
		contenderTx, err := c.db.BeginTx(ctx, nil)
		require.NoError(t, err)
		defer contenderTx.Rollback()
		_, rawLockErr := contenderTx.ExecContext(ctx, "LOCK TABLE "+physicalRel+" IN ACCESS SHARE MODE NOWAIT")
		require.Error(t, rawLockErr)

		qErr := databaseOperationError(ctx, "Query", rawLockErr)
		var sdkErr *Error
		require.ErrorAs(t, qErr, &sdkErr)
		require.Equal(t, StageExecute, sdkErr.Stage)
		require.Equal(t, "55P03", sdkErr.SQLState())
		require.False(t, sdkErr.ConnectionLost)
		require.False(t, sdkErr.TimedOut)
		require.Contains(t, strings.ToLower(sdkErr.Diagnostic), "lock unavailable")
		require.NotContains(t, qErr.Error(), cfg.Host)
		require.NotContains(t, qErr.Error(), physical)
	})

	t.Run("mid-execution disconnect via pg_terminate_backend", func(t *testing.T) {
		qErr := runBlockedVictimQuery(t, ctx, dsn, c.schema, collName, physicalRel, "SELECT pg_terminate_backend($1)")
		require.Error(t, qErr)
		var sdkErr *Error
		require.ErrorAs(t, qErr, &sdkErr)
		require.Equal(t, StageExecute, sdkErr.Stage)
		require.True(t, sdkErr.ConnectionLost, "expected ConnectionLost=true, got %+v", sdkErr)
		require.Contains(t, strings.ToLower(sdkErr.Diagnostic), "connection lost")
	})

	t.Run("business row value never leaks on SQL constraint violation", func(t *testing.T) {
		const secretRowVal = "pii-row-secret-value-42"
		_, err := c.db.ExecContext(ctx, "ALTER TABLE "+physicalRel+` ADD CONSTRAINT diag_no_secret CHECK ("label" <> '`+secretRowVal+`')`)
		require.NoError(t, err)
		t.Cleanup(func() {
			_, _ = c.db.ExecContext(context.Background(), "ALTER TABLE "+physicalRel+" DROP CONSTRAINT IF EXISTS diag_no_secret")
		})

		_, insErr := c.Insert(ctx, official.NewColumnBasedInsertOption(collName).
			WithInt64Column("id", []int64{99}).
			WithVarcharColumn("label", []string{secretRowVal}).
			WithFloatVectorColumn("vector", 2, [][]float32{{1, 1}}))
		require.Error(t, insErr)
		var sdkErr *Error
		require.ErrorAs(t, insErr, &sdkErr)
		require.Equal(t, "23514", sdkErr.SQLState())
		require.NotContains(t, insErr.Error(), secretRowVal)
		require.NotContains(t, sdkErr.Diagnostic, secretRowVal)
		require.NotContains(t, insErr.Error(), cfg.Host)
	})
}
