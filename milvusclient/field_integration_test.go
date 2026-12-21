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
	"strconv"
	"strings"
	"testing"

	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/index"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
	"google.golang.org/protobuf/proto"
)

func newFieldCollection(t *testing.T, c *Client, name string, dynamic bool) string {
	t.Helper()
	ctx := context.Background()
	require.NoError(t, c.CreateCollection(ctx, official.NewCreateCollectionOption(name, testSchema().WithDynamicFieldEnabled(dynamic))))
	t.Cleanup(func() {
		if err := c.DropCollection(ctx, official.NewDropCollectionOption(name)); err != nil {
			t.Error(err)
		}
	})
	var physical string
	require.NoError(t, c.db.QueryRowContext(ctx, "SELECT physical_name FROM "+c.relation(catalogName)+" WHERE name=$1", name).Scan(&physical))
	return physical
}

func TestFieldManagementBackfillsAllHistoryAndKeepsIDs(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "field_history"
	physical := newFieldCollection(t, c, name, false)
	if _, err := c.CreateIndex(ctx, official.NewCreateIndexOption(name, "vector", index.NewFlatIndex(entity.L2))); err != nil {
		t.Fatal(err)
	}
	if _, err := c.LoadCollection(ctx, official.NewLoadCollectionOption(name)); err != nil {
		t.Fatal(err)
	}
	if _, err := c.Insert(ctx, official.NewColumnBasedInsertOption(name).WithInt64Column("id", []int64{1, 2}).WithVarcharColumn("label", []string{"deleted", "live"}).WithFloatVectorColumn("vector", 2, [][]float32{{1, 0}, {2, 0}})); err != nil {
		t.Fatal(err)
	}
	if _, err := c.Delete(ctx, official.NewDeleteOption(name).WithInt64IDs("id", []int64{1})); err != nil {
		t.Fatal(err)
	}
	added := entity.NewField().WithName("fallback").WithDataType(entity.FieldTypeVarChar).WithMaxLength(16).WithDefaultValueString("默认")
	before := proto.Clone(added.ProtoMessage())
	require.NoError(t, c.AddCollectionField(ctx, official.NewAddCollectionFieldOption(name, added)))
	require.Falsef(t, !proto.Equal(before, added.ProtoMessage()), "%v", "caller field mutated")
	for _, field := range []*entity.Field{
		entity.NewField().WithName("optional").WithDataType(entity.FieldTypeInt64).WithNullable(true),
		entity.NewField().WithName("payload").WithDataType(entity.FieldTypeJSON).WithNullable(true),
		entity.NewField().WithName("tags").WithDataType(entity.FieldTypeArray).WithElementType(entity.FieldTypeVarChar).WithMaxCapacity(4).WithMaxLength(8).WithNullable(true),
	} {
		require.NoError(t, c.AddCollectionField(ctx, official.NewAddCollectionFieldOption(name, field)))
	}
	var all, deleted int
	query := "SELECT count(*),sum(CASE WHEN \"_og_deleted\" THEN 1 ELSE 0 END) FROM " + c.relation(physical) + " WHERE fallback=$1 AND optional IS NULL AND payload IS NULL AND tags IS NULL"
	if err := c.db.QueryRowContext(ctx, query, "默认").Scan(&all, &deleted); err != nil || all != 2 || deleted != 1 {
		t.Fatal("history backfill", all, deleted, err)
	}
	rows, err := c.Query(ctx, official.NewQueryOption(name).WithOutputFields("fallback", "optional", "payload", "tags"))
	require.Falsef(t, err != nil || rows.Len() != 1, "%v %v", rows, err)
	got, err := rows.GetColumn("fallback").GetAsString(0)
	require.Falsef(t, err != nil || got != "默认", "%v %v", got, err)
	for _, key := range []string{"optional", "payload", "tags"} {
		null, e := rows.GetColumn(key).IsNull(0)
		require.Falsef(t, e != nil || !null, "%v %v %v", key, null, e)
	}
	if _, err = c.Insert(ctx, official.NewColumnBasedInsertOption(name).WithInt64Column("id", []int64{3}).WithVarcharColumn("label", []string{"new"}).WithFloatVectorColumn("vector", 2, [][]float32{{3, 0}}).WithColumns(column.NewColumnJSONBytes("payload", [][]byte{[]byte(`{"n":9007199254740993}`)}), column.NewColumnVarCharArray("tags", [][]string{{"中文", "x"}}))); err != nil {
		t.Fatal(err)
	}
	rows, err = c.Get(ctx, official.NewQueryOption(name).WithIDs(column.NewColumnInt64("id", []int64{3})).WithOutputFields("fallback", "payload", "tags"))
	require.Falsef(t, err != nil || rows.Len() != 1, "%v %v", rows, err)
	tags, err := rows.GetColumn("tags").Get(0)
	require.Falsef(t, err != nil || len(tags.([]string)) != 2, "%v %v", tags, err)
	coll, err := c.DescribeCollection(ctx, official.NewDescribeCollectionOption(name))
	require.NoError(t, err)
	oldID := schemaField(coll.Schema, "tags").ID
	err = c.DropCollectionField(ctx, official.NewDropCollectionFieldByIDOption(name, oldID))
	require.NoError(t, err)
	err = c.AddCollectionField(ctx, official.NewAddCollectionFieldOption(name, entity.NewField().WithName("later").WithDataType(entity.FieldTypeInt64).WithNullable(true)))
	require.NoError(t, err)
	coll, err = c.DescribeCollection(ctx, official.NewDescribeCollectionOption(name))
	require.NoError(t, err)
	if schemaField(coll.Schema, "later").ID <= oldID || schemaField(coll.Schema, "tags") != nil || schemaField(coll.Schema, "id").ID != 100 {
		t.Fatal("field identity reused or shifted", coll.Schema.Fields)
	}
	err = c.DropCollectionField(ctx, official.NewDropCollectionFieldOption(name, "optional"))
	require.NoError(t, err)
	if err = c.DropCollectionField(ctx, official.NewDropCollectionFieldOption(name, "optional")); !errors.Is(err, ErrNotFound) {
		t.Fatal(err)
	}
}

func TestFieldFirstDropDoesNotReuseHighestID(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "field_first_drop"
	schema := testSchema().WithField(entity.NewField().WithName("highest").WithDataType(entity.FieldTypeInt64).WithNullable(true))
	require.NoError(t, c.CreateCollection(ctx, official.NewCreateCollectionOption(name, schema)))
	t.Cleanup(func() { _ = c.DropCollection(ctx, official.NewDropCollectionOption(name)) })
	require.NoError(t, c.DropCollectionField(ctx, official.NewDropCollectionFieldByIDOption(name, 103)))
	require.NoError(t, c.AddCollectionField(ctx, official.NewAddCollectionFieldOption(name, entity.NewField().WithName("replacement").WithDataType(entity.FieldTypeInt64).WithNullable(true))))
	coll, err := c.DescribeCollection(ctx, official.NewDescribeCollectionOption(name))
	require.Falsef(t, err != nil || schemaField(coll.Schema, "replacement").ID != 104, "%v %v", coll, err)
}

func TestFieldMetadataSQLFailureRollsBackDDLAndCounter(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "field_rollback"
	physical := newFieldCollection(t, c, name, false)
	var original []byte
	require.NoError(t, c.db.QueryRowContext(ctx, "SELECT schema_data FROM "+c.relation(catalogName)+" WHERE name=$1", name).Scan(&original))
	guard := "field_metadata_guard"
	ddl := "ALTER TABLE " + c.relation(catalogName) + " ADD CONSTRAINT " + pq.QuoteIdentifier(guard) + " CHECK (name <> '" + name + "' OR octet_length(schema_data) = " + strconv.Itoa(len(original)) + ")"
	if _, err := c.db.ExecContext(ctx, ddl); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		_, _ = c.db.ExecContext(ctx, "ALTER TABLE "+c.relation(catalogName)+" DROP CONSTRAINT IF EXISTS "+pq.QuoteIdentifier(guard))
	})
	field := entity.NewField().WithName("rejected").WithDataType(entity.FieldTypeInt64).WithDefaultValueLong(9)
	err := c.AddCollectionField(ctx, official.NewAddCollectionFieldOption(name, field))
	var sqlErr *Error
	require.Falsef(t, !errors.As(err, &sqlErr) || sqlErr.SQLState() != "23514", "%v %v", "metadata write must fail after DDL", err)
	var columns int
	if err = c.db.QueryRowContext(ctx, "SELECT count(*) FROM information_schema.columns WHERE table_schema=$1 AND table_name=$2 AND column_name='rejected'", c.schema, physical).Scan(&columns); err != nil || columns != 0 {
		t.Fatal("column survived rollback", columns, err)
	}
	var actual []byte
	if err = c.db.QueryRowContext(ctx, "SELECT schema_data FROM "+c.relation(catalogName)+" WHERE name=$1", name).Scan(&actual); err != nil || string(actual) != string(original) {
		t.Fatal("schema survived rollback", err)
	}
	if _, err = c.db.ExecContext(ctx, "ALTER TABLE "+c.relation(catalogName)+" DROP CONSTRAINT "+pq.QuoteIdentifier(guard)); err != nil {
		t.Fatal(err)
	}
	err = c.AddCollectionField(ctx, official.NewAddCollectionFieldOption(name, field))
	require.NoError(t, err)
	coll, err := c.DescribeCollection(ctx, official.NewDescribeCollectionOption(name))
	require.Falsef(t, err != nil || schemaField(coll.Schema, "rejected").ID != 103, "%v %v %v", "counter changed during rollback", coll, err)
	// Reject the final metadata update after a successful physical DROP as well.
	err = c.db.QueryRowContext(ctx, "SELECT schema_data FROM "+c.relation(catalogName)+" WHERE name=$1", name).Scan(&original)
	require.NoError(t, err)
	ddl = "ALTER TABLE " + c.relation(catalogName) + " ADD CONSTRAINT " + pq.QuoteIdentifier(guard) + " CHECK (name <> '" + name + "' OR octet_length(schema_data) = " + strconv.Itoa(len(original)) + ")"
	if _, err = c.db.ExecContext(ctx, ddl); err != nil {
		t.Fatal(err)
	}
	err = c.DropCollectionField(ctx, official.NewDropCollectionFieldOption(name, "rejected"))
	require.Falsef(t, !errors.As(err, &sqlErr) || sqlErr.SQLState() != "23514", "%v %v", "drop metadata failure", err)
	if err = c.db.QueryRowContext(ctx, "SELECT count(*) FROM information_schema.columns WHERE table_schema=$1 AND table_name=$2 AND column_name='rejected'", c.schema, physical).Scan(&columns); err != nil || columns != 1 {
		t.Fatal("drop DDL not rolled back", columns, err)
	}
	err = c.AlterCollectionFieldProperty(ctx, official.NewAlterCollectionFieldPropertiesOption(name, "label").WithProperty("max_length", 128))
	require.Falsef(t, !errors.As(err, &sqlErr) || sqlErr.SQLState() != "23514", "%v %v", "alter metadata failure", err)
	coll, err = c.DescribeCollection(ctx, official.NewDescribeCollectionOption(name))
	require.Falsef(t, err != nil || schemaField(coll.Schema, "label").TypeParams["max_length"] != "64", "%v %v %v", "alter not rolled back", coll, err)
}

func TestFieldDropProtectsExternalViewAndIndex(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "field_dependents"
	physical := newFieldCollection(t, c, name, false)
	view := c.relation("field_external_view")
	if _, err := c.db.ExecContext(ctx, "CREATE VIEW "+view+" AS SELECT label FROM "+c.relation(physical)); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _, _ = c.db.ExecContext(ctx, "DROP VIEW IF EXISTS "+view) })
	if err := c.DropCollectionField(ctx, official.NewDropCollectionFieldOption(name, "label")); !errors.Is(err, ErrConflict) {
		t.Fatal("view dependency", err)
	}
	var count int
	if err := c.db.QueryRowContext(ctx, "SELECT count(*) FROM "+view).Scan(&count); err != nil {
		t.Fatal("view invalidated", err)
	}
	if _, err := c.db.ExecContext(ctx, "DROP VIEW "+view); err != nil {
		t.Fatal(err)
	}
	idxName := "field_external_index"
	if _, err := c.db.ExecContext(ctx, "CREATE INDEX "+pq.QuoteIdentifier(idxName)+" ON "+c.relation(physical)+" (label)"); err != nil {
		t.Fatal(err)
	}
	if err := c.DropCollectionField(ctx, official.NewDropCollectionFieldOption(name, "label")); !errors.Is(err, ErrConflict) {
		t.Fatal("index dependency", err)
	}
	if err := c.db.QueryRowContext(ctx, "SELECT count(*) FROM pg_catalog.pg_class r JOIN pg_catalog.pg_namespace n ON n.oid=r.relnamespace WHERE n.nspname=$1 AND r.relname=$2", c.schema, idxName).Scan(&count); err != nil || count != 1 {
		t.Fatal("index removed", count, err)
	}
	if _, err := c.db.ExecContext(ctx, "DROP INDEX "+c.relation(idxName)); err != nil {
		t.Fatal(err)
	}
	require.NoError(t, c.DropCollectionField(ctx, official.NewDropCollectionFieldOption(name, "label")))
}

func TestFieldVarcharExpansionAndDynamicProtection(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "field_expansion"
	newFieldCollection(t, c, name, false)
	insert := func(id int64, text string) error {
		_, err := c.Insert(ctx, official.NewColumnBasedInsertOption(name).WithInt64Column("id", []int64{id}).WithVarcharColumn("label", []string{text}).WithFloatVectorColumn("vector", 2, [][]float32{{1, 0}}))
		return err
	}
	tooLong := strings.Repeat("x", 65)
	if err := insert(1, tooLong); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal("old varchar bound", err)
	}
	require.NoError(t, c.AlterCollectionFieldProperty(ctx, official.NewAlterCollectionFieldPropertiesOption(name, "label").WithProperty("max_length", 65)))
	if err := insert(1, tooLong); err != nil {
		t.Fatal("expanded bound rejected", err)
	}
	if err := insert(2, tooLong+"x"); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal("new bound ignored", err)
	}
	if err := c.AlterCollectionFieldProperty(ctx, official.NewAlterCollectionFieldPropertiesOption(name, "label").WithProperty("max_length", 64)); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal("shrink", err)
	}
	if err := c.AlterCollectionFieldProperty(ctx, official.NewAlterCollectionFieldPropertiesOption(name, "label").WithProperty("nullable", true)); !errors.Is(err, ErrUnsupported) {
		t.Fatal("unknown property", err)
	}
	for _, field := range []string{"id", "vector"} {
		if err := c.DropCollectionField(ctx, official.NewDropCollectionFieldOption(name, field)); !errors.Is(err, ErrUnsupported) {
			t.Fatal(field, err)
		}
	}
	dyn := "field_dynamic_collision"
	newFieldCollection(t, c, dyn, true)
	if _, err := c.Insert(ctx, official.NewColumnBasedInsertOption(dyn).WithInt64Column("id", []int64{1}).WithVarcharColumn("label", []string{"dynamic"}).WithFloatVectorColumn("vector", 2, [][]float32{{1, 0}}).WithVarcharColumn("hidden", []string{"preserve"})); err != nil {
		t.Fatal(err)
	}
	if _, err := c.Delete(ctx, official.NewDeleteOption(dyn).WithInt64IDs("id", []int64{1})); err != nil {
		t.Fatal(err)
	}
	if err := c.AddCollectionField(ctx, official.NewAddCollectionFieldOption(dyn, entity.NewField().WithName("hidden").WithDataType(entity.FieldTypeVarChar).WithMaxLength(16).WithNullable(true))); !errors.Is(err, ErrConflict) {
		t.Fatal("soft-deleted dynamic values shadowed", err)
	}
	require.NoError(t, c.AddCollectionField(ctx, official.NewAddCollectionFieldOption(dyn, entity.NewField().WithName("safe").WithDataType(entity.FieldTypeJSON).WithNullable(true))))
	require.NoError(t, c.DropCollectionField(ctx, official.NewDropCollectionFieldOption(dyn, "safe")))
}

func TestFieldIDCatalogOwnership(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "field_marker"
	newFieldCollection(t, c, name, false)
	field := entity.NewField().WithName("first").WithDataType(entity.FieldTypeInt64).WithNullable(true)
	require.NoError(t, c.AddCollectionField(ctx, official.NewAddCollectionFieldOption(name, field)))
	if _, err := c.db.ExecContext(ctx, "COMMENT ON TABLE "+c.relation(fieldIDCatalogName)+" IS 'foreign-table'"); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		_, _ = c.db.ExecContext(ctx, "COMMENT ON TABLE "+c.relation(fieldIDCatalogName)+" IS '"+fieldIDCatalogMarker+"'")
	})
	field = entity.NewField().WithName("second").WithDataType(entity.FieldTypeInt64).WithNullable(true)
	if err := c.AddCollectionField(ctx, official.NewAddCollectionFieldOption(name, field)); !errors.Is(err, ErrConflict) {
		t.Fatal("foreign ID catalog accepted", err)
	}
	if _, err := c.db.ExecContext(ctx, "COMMENT ON TABLE "+c.relation(fieldIDCatalogName)+" IS '"+fieldIDCatalogMarker+"'"); err != nil {
		t.Fatal(err)
	}
}

func TestFieldDatabaseCatalogCleanup(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	dbName := "field_catalog_cleanup"
	require.NoError(t, c.CreateDatabase(ctx, NewCreateDatabaseOption(dbName)))
	t.Cleanup(func() {
		_ = c.UseDatabase(ctx, NewUseDatabaseOption(dbName))
		_ = c.DropCollection(ctx, NewDropCollectionOption("field_cleanup"))
		_ = c.UseDatabase(ctx, NewUseDatabaseOption("default"))
		_ = c.DropDatabase(ctx, NewDropDatabaseOption(dbName))
	})
	require.NoError(t, c.UseDatabase(ctx, NewUseDatabaseOption(dbName)))
	require.NoError(t, c.CreateCollection(ctx, NewCreateCollectionOption("field_cleanup", testSchema())))
	require.NoError(t, c.AddCollectionField(ctx, NewAddCollectionFieldOption("field_cleanup", entity.NewField().WithName("optional").WithDataType(entity.FieldTypeInt64).WithNullable(true))))
	require.NoError(t, c.DropCollection(ctx, NewDropCollectionOption("field_cleanup")))
	require.NoError(t, c.UseDatabase(ctx, NewUseDatabaseOption("default")))
	require.NoError(t, c.DropDatabase(ctx, NewDropDatabaseOption(dbName)))
}
