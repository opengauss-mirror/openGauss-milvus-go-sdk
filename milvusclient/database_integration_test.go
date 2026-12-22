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
	"github.com/stretchr/testify/require"
	"os"
	"reflect"
	"sync"
	"testing"
	"time"

	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
)

func newLogicalDatabase(t *testing.T, c *Client, name string) {
	t.Helper()
	require.NoError(t, c.CreateDatabase(context.Background(), NewCreateDatabaseOption(name)))
	t.Cleanup(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
		defer cancel()
		if err := c.UseDatabase(ctx, NewUseDatabaseOption("default")); err != nil {
			t.Error(err)
			return
		}
		if err := c.DropDatabase(ctx, NewDropDatabaseOption(name)); err != nil {
			t.Error(err)
		}
	})
}

func logicalPhysicalSchema(t *testing.T, c *Client, name string) string {
	t.Helper()
	var physical string
	require.NoError(t, c.db.QueryRowContext(context.Background(), "SELECT physical_schema FROM "+c.databaseRelation()+" WHERE name=$1", name).Scan(&physical))
	return physical
}

func TestDatabaseDropProtectsExternalDefault(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	newLogicalDatabase(t, c, "db_external_default")
	physical := logicalPhysicalSchema(t, c, "db_external_default")
	external := schemaRelation(c.baseSchema, "external_default")
	metadata := schemaRelation(physical, catalogName)
	if _, err := c.db.ExecContext(ctx, "CREATE TABLE "+external+" (probe BOOLEAN DEFAULT (NULL::"+metadata+" IS NULL))"); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if _, err := c.db.ExecContext(ctx, "DROP TABLE "+external); err != nil {
			t.Error(err)
		}
	})
	if err := c.DropDatabase(ctx, NewDropDatabaseOption("db_external_default")); !errors.Is(err, ErrConflict) {
		t.Fatalf("external default dependency: %v", err)
	}
	if _, err := c.DescribeDatabase(ctx, NewDescribeDatabaseOption("db_external_default")); err != nil {
		t.Fatal(err)
	}
	var probe bool
	if err := c.db.QueryRowContext(ctx, "INSERT INTO "+external+" DEFAULT VALUES RETURNING probe").Scan(&probe); err != nil || !probe {
		t.Fatalf("external default preserved: %t, %v", probe, err)
	}
}

func TestDatabaseLifecycleAndSameNameIsolation(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	newLogicalDatabase(t, c, "db_alpha")
	newLogicalDatabase(t, c, "db_beta")
	names, err := c.ListDatabase(ctx, NewListDatabaseOption())
	require.NoError(t, err)
	found := map[string]bool{}
	for _, name := range names {
		found[name] = true
	}
	for _, name := range []string{"default", "db_alpha", "db_beta"} {
		if !found[name] {
			t.Fatal(names)
		}
	}
	db, err := c.DescribeDatabase(ctx, NewDescribeDatabaseOption("db_alpha"))
	if err != nil || db.Name != "db_alpha" || len(db.Properties) != 0 {
		t.Fatal(db, err)
	}
	if err = c.CreateDatabase(ctx, NewCreateDatabaseOption("db_alpha")); !errors.Is(err, ErrConflict) {
		t.Fatalf("duplicate: %v", err)
	}
	for _, database := range []string{"db_alpha", "db_beta"} {
		err = c.UseDatabase(ctx, NewUseDatabaseOption(database))
		require.NoError(t, err)
		err = c.CreateCollection(ctx, NewCreateCollectionOption("same", testSchema()))
		require.NoError(t, err)
	}
	for _, database := range []string{"db_alpha", "db_beta"} {
		err = c.UseDatabase(ctx, NewUseDatabaseOption(database))
		require.NoError(t, err)
		if err = c.DropDatabase(ctx, NewDropDatabaseOption(database)); !errors.Is(err, ErrConflict) {
			t.Fatalf("nonempty drop: %v", err)
		}
		exists, err := c.HasCollection(ctx, NewHasCollectionOption("same"))
		if err != nil || !exists {
			t.Fatal(exists, err)
		}
		err = c.DropCollection(ctx, NewDropCollectionOption("same"))
		require.NoError(t, err)
	}
	err = c.UseDatabase(ctx, NewUseDatabaseOption("default"))
	require.NoError(t, err)
	exists, err := c.HasCollection(ctx, NewHasCollectionOption("same"))
	if err != nil || exists {
		t.Fatal(exists, err)
	}
	if err = c.DropDatabase(ctx, NewDropDatabaseOption("default")); !errors.Is(err, ErrConflict) {
		t.Fatal(err)
	}
	err = c.DropDatabase(ctx, NewDropDatabaseOption("unregistered"))
	require.NoError(t, err)
	if _, err = c.DescribeDatabase(ctx, NewDescribeDatabaseOption("unregistered")); !errors.Is(err, ErrNotFound) {
		t.Fatal(err)
	}
}

func TestDatabaseRegistryDoesNotAdoptSQLSchemas(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	external := "_og_external_database"
	if _, err := c.db.ExecContext(ctx, "CREATE SCHEMA "+pq.QuoteIdentifier(external)); err != nil {
		t.Fatal(err)
	}
	defer c.db.ExecContext(ctx, "DROP SCHEMA "+pq.QuoteIdentifier(external)+" RESTRICT")
	before := c.schema
	if err := c.UseDatabase(ctx, NewUseDatabaseOption(external)); !errors.Is(err, ErrNotFound) {
		t.Fatal(err)
	}
	if c.schema != before || c.databaseName != "default" {
		t.Fatal("failed switch polluted routing")
	}
	require.NoError(t, c.DropDatabase(ctx, NewDropDatabaseOption(external)))
	var exists bool
	if err := c.db.QueryRowContext(ctx, "SELECT EXISTS(SELECT 1 FROM pg_catalog.pg_namespace WHERE nspname=$1)", external).Scan(&exists); err != nil || !exists {
		t.Fatal(exists, err)
	}
	require.NoError(t, c.CreateDatabase(ctx, NewCreateDatabaseOption(external)))
	if physical := logicalPhysicalSchema(t, c, external); physical == external {
		t.Fatal("adopted external SQL schema")
	}
	require.NoError(t, c.DropDatabase(ctx, NewDropDatabaseOption(external)))
}

func TestDatabaseDropPreservesExternalObjects(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "db_external_objects"
	newLogicalDatabase(t, c, name)
	physical := logicalPhysicalSchema(t, c, name)
	objects := []struct{ create, drop string }{
		{"CREATE TABLE " + schemaRelation(physical, "external_table") + " (id INTEGER)", "DROP TABLE " + schemaRelation(physical, "external_table")},
		{"CREATE VIEW " + schemaRelation(physical, "external_view") + " AS SELECT 1 AS id", "DROP VIEW " + schemaRelation(physical, "external_view")},
		{"CREATE SEQUENCE " + schemaRelation(physical, "external_sequence"), "DROP SEQUENCE " + schemaRelation(physical, "external_sequence")},
		{"CREATE VIEW " + schemaRelation(c.baseSchema, "external_catalog_view") + " AS SELECT name FROM " + schemaRelation(physical, catalogName), "DROP VIEW " + schemaRelation(c.baseSchema, "external_catalog_view")},
	}
	for _, object := range objects {
		if _, err := c.db.ExecContext(ctx, object.create); err != nil {
			t.Fatal(err)
		}
		err := c.DropDatabase(ctx, NewDropDatabaseOption(name))
		if err == nil {
			t.Fatal("drop destroyed an external object")
		}
		if _, err = c.DescribeDatabase(ctx, NewDescribeDatabaseOption(name)); err != nil {
			t.Fatal("failed drop lost registration", err)
		}

		if object.create == objects[3].create {
			var count int64
			if err = c.db.QueryRowContext(ctx, "SELECT count(*) FROM "+schemaRelation(c.baseSchema, "external_catalog_view")).Scan(&count); err != nil {
				t.Fatal("external view was invalidated", err)
			}
		}
		if _, err = c.db.ExecContext(ctx, object.drop); err != nil {
			t.Fatal("external object not preserved", err)
		}
		if err = c.UseDatabase(ctx, NewUseDatabaseOption(name)); err != nil {
			t.Fatal("failed drop lost catalog", err)
		}
		err = c.UseDatabase(ctx, NewUseDatabaseOption("default"))
		require.NoError(t, err)
	}
}

func waitRouteResult[T any](t *testing.T, ctx context.Context, result <-chan T) T {
	t.Helper()
	select {
	case value := <-result:
		return value
	case <-ctx.Done():
		t.Fatal(ctx.Err())
		var zero T
		return zero
	}
}

func holdDatabaseRoute(t *testing.T, ctx context.Context, c *Client) (func(), <-chan error) {
	t.Helper()
	entered, finish, completed := make(chan struct{}), make(chan struct{}), make(chan error, 1)
	go func() {
		completed <- c.transaction(ctx, "routeHold", true, func(tx *sql.Tx) error {
			close(entered)
			select {
			case <-finish:
				return tx.QueryRowContext(ctx, "SELECT count(*) FROM "+c.relation(catalogName)).Scan(new(int64))
			case <-ctx.Done():
				return ctx.Err()
			}
		})
	}()
	select {
	case <-entered:
	case err := <-completed:
		t.Fatalf("route transaction failed before entry: %v", err)
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	return sync.OnceFunc(func() { close(finish) }), completed
}

func TestDatabaseSwitchCancellationKeepsOldRoute(t *testing.T) {
	c := integrationClient(t)
	ctx, stop := context.WithTimeout(context.Background(), 15*time.Second)
	defer stop()
	newLogicalDatabase(t, c, "db_cancel_route")
	require.NoError(t, c.CreateCollection(ctx, NewCreateCollectionOption("old_route", testSchema())))
	defer c.DropCollection(ctx, NewDropCollectionOption("old_route"))
	release, completed := holdDatabaseRoute(t, ctx, c)
	defer release()
	switchCtx, cancel := context.WithTimeout(ctx, 80*time.Millisecond)
	defer cancel()
	if err := c.UseDatabase(switchCtx, NewUseDatabaseOption("db_cancel_route")); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatal(err)
	}
	if c.databaseName != "default" || c.schema != c.baseSchema {
		t.Fatal("canceled switch changed current database")
	}
	exists, err := c.HasCollection(ctx, NewHasCollectionOption("old_route"))
	if err != nil || !exists {
		t.Fatal(exists, err)
	}
	release()
	err = waitRouteResult(t, ctx, completed)
	require.NoError(t, err)
}

func TestDatabaseSwitchWaitsBeforePublishingRoute(t *testing.T) {
	c := integrationClient(t)
	ctx, stop := context.WithTimeout(context.Background(), 15*time.Second)
	defer stop()
	newLogicalDatabase(t, c, "db_drain_route")
	require.NoError(t, c.CreateCollection(ctx, NewCreateCollectionOption("old_route_drain", testSchema())))
	defer func() {
		_ = c.UseDatabase(ctx, NewUseDatabaseOption("default"))
		_ = c.DropCollection(ctx, NewDropCollectionOption("old_route_drain"))
	}()
	release, completed := holdDatabaseRoute(t, ctx, c)
	defer release()
	switched := make(chan error, 1)
	go func() { switched <- c.UseDatabase(ctx, NewUseDatabaseOption("db_drain_route")) }()
	waitRouteWriter(t, &c.route)
	queried := make(chan []string, 1)
	failed := make(chan error, 1)
	go func() {
		names, err := c.ListCollections(ctx, NewListCollectionOption())
		queried <- names
		failed <- err
	}()
	select {
	case <-queried:
		t.Fatal("new request crossed queued switch")
	case <-time.After(20 * time.Millisecond):
	}
	release()
	require.NoError(t, waitRouteResult(t, ctx, completed))
	require.NoError(t, waitRouteResult(t, ctx, switched))
	if names := waitRouteResult(t, ctx, queried); len(names) != 0 {
		t.Fatal("later request used old route", names)
	}
	require.NoError(t, waitRouteResult(t, ctx, failed))
}

func TestDatabaseFailedPermissionSwitchKeepsRoute(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "db_permission_route"
	newLogicalDatabase(t, c, name)
	physical := logicalPhysicalSchema(t, c, name)
	var username string
	require.NoError(t, c.db.QueryRowContext(ctx, "SELECT current_user").Scan(&username))
	relation := schemaRelation(physical, catalogName)
	if _, err := c.db.ExecContext(ctx, "REVOKE SELECT ON "+relation+" FROM "+pq.QuoteIdentifier(username)); err != nil {
		t.Fatal(err)
	}
	defer c.db.ExecContext(ctx, "GRANT SELECT ON "+relation+" TO "+pq.QuoteIdentifier(username))
	err := c.UseDatabase(ctx, NewUseDatabaseOption(name))
	if err == nil {
		t.Fatal("switch ignored denied catalog access; run with a non-superuser SDK owner")
	}
	if c.databaseName != "default" || c.schema != c.baseSchema {
		t.Fatal("permission failure polluted route")
	}
	if _, err = c.ListCollections(ctx, NewListCollectionOption()); err != nil {
		t.Fatal("old route unusable", err)
	}
	if _, err = c.db.ExecContext(ctx, "GRANT SELECT ON "+relation+" TO "+pq.QuoteIdentifier(username)); err != nil {
		t.Fatal(err)
	}
}

func TestDatabaseDropRejectsStaleRouteAcrossClients(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "db_stale_route"
	newLogicalDatabase(t, c, name)
	other := newDatabaseTestClient(t, ctx, c.baseSchema)
	defer other.Close(ctx)
	err := other.UseDatabase(ctx, NewUseDatabaseOption(name))
	require.NoError(t, err)
	physical := other.schema
	err = c.DropDatabase(ctx, NewDropDatabaseOption(name))
	require.NoError(t, err)
	if _, err = other.ListCollections(ctx, NewListCollectionOption()); !errors.Is(err, ErrNotFound) {
		t.Fatal(err)
	}
	var exists bool
	if err = c.db.QueryRowContext(ctx, "SELECT EXISTS(SELECT 1 FROM pg_catalog.pg_namespace WHERE nspname=$1)", physical).Scan(&exists); err != nil || exists {
		t.Fatal("stale route recreated dropped schema", exists, err)
	}
	err = other.UseDatabase(ctx, NewUseDatabaseOption("default"))
	require.NoError(t, err)
}

func TestDatabaseRegistryIsScopedToRootNamespace(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	newLogicalDatabase(t, c, "db_scoped")
	isolatedRoot := c.baseSchema + "_isolated"
	other := newDatabaseTestClient(t, ctx, isolatedRoot)
	defer other.Close(ctx)
	defer func() {
		_, _ = c.db.ExecContext(ctx, "DROP TABLE "+schemaRelation(isolatedRoot, databaseCatalogName)+" RESTRICT")
		_, _ = c.db.ExecContext(ctx, "DROP SCHEMA "+pq.QuoteIdentifier(isolatedRoot)+" RESTRICT")
	}()
	names, err := other.ListDatabase(ctx, NewListDatabaseOption())
	if err != nil || !reflect.DeepEqual(names, []string{"default"}) {
		t.Fatal(names, err)
	}
	if err = other.UseDatabase(ctx, NewUseDatabaseOption("db_scoped")); !errors.Is(err, ErrNotFound) {
		t.Fatal(err)
	}
}

func TestDatabaseRegistryOwnershipConflictPreservesExternalTable(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	externalRoot := "_og_registry_conflict"
	if _, err := c.db.ExecContext(ctx, "CREATE SCHEMA "+pq.QuoteIdentifier(externalRoot)); err != nil {
		t.Fatal(err)
	}
	defer c.db.ExecContext(ctx, "DROP SCHEMA "+pq.QuoteIdentifier(externalRoot)+" RESTRICT")
	relation := schemaRelation(externalRoot, databaseCatalogName)
	if _, err := c.db.ExecContext(ctx, "CREATE TABLE "+relation+" (payload TEXT)"); err != nil {
		t.Fatal(err)
	}
	defer c.db.ExecContext(ctx, "DROP TABLE "+relation+" RESTRICT")
	if _, err := c.db.ExecContext(ctx, "INSERT INTO "+relation+" VALUES ('external-owner')"); err != nil {
		t.Fatal(err)
	}
	other := newDatabaseTestClient(t, ctx, externalRoot)
	defer other.Close(ctx)
	if _, err := other.ListDatabase(ctx, NewListDatabaseOption()); !errors.Is(err, ErrConflict) {
		t.Fatal(err)
	}
	var payload string
	if err := c.db.QueryRowContext(ctx, "SELECT payload FROM "+relation).Scan(&payload); err != nil || payload != "external-owner" {
		t.Fatal(payload, err)
	}
}

func TestDatabaseCreateRollbackKeepsRegistryAndRootCatalog(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	require.NoError(t, c.CreateCollection(ctx, NewCreateCollectionOption("root_survives", testSchema())))
	defer c.DropCollection(ctx, NewDropCollectionOption("root_survives"))
	newLogicalDatabase(t, c, "db_root_survives")
	require.NoError(t, c.DropDatabase(ctx, NewDropDatabaseOption("db_root_survives")))
	exists, err := c.HasCollection(ctx, NewHasCollectionOption("root_survives"))
	if err != nil || !exists {
		t.Fatal("dropping logical db damaged root catalog", exists, err)
	}
	before, err := c.ListDatabase(ctx, NewListDatabaseOption())
	require.NoError(t, err)
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	if err = c.CreateDatabase(canceled, NewCreateDatabaseOption("db_canceled_create")); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	after, err := c.ListDatabase(ctx, NewListDatabaseOption())
	if err != nil || !reflect.DeepEqual(before, after) {
		t.Fatal(before, after, err)
	}
}

func TestDatabaseDropWaitsForOtherClientTransaction(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "db_cross_client_drain"
	newLogicalDatabase(t, c, name)
	other := newDatabaseTestClient(t, ctx, c.baseSchema)
	defer other.Close(ctx)
	err := other.UseDatabase(ctx, NewUseDatabaseOption(name))
	require.NoError(t, err)
	entered, finish, completed := make(chan struct{}), make(chan struct{}), make(chan error, 1)
	released := false
	defer func() {
		if !released {
			close(finish)
		}
	}()
	go func() {
		completed <- other.transaction(ctx, "crossClientHold", true, func(tx *sql.Tx) error {
			// Readers hold only relation locks for the objects actually read.
			if err := tx.QueryRowContext(ctx, "SELECT count(*) FROM "+other.relation(catalogName)).Scan(new(int64)); err != nil {
				return err
			}
			close(entered)
			<-finish
			return nil
		})
	}()
	select {
	case <-entered:
	case err = <-completed:
		t.Fatal(err)
	case <-time.After(time.Second):
		t.Fatal("transaction did not enter")
	}
	dropCtx, cancel := context.WithTimeout(ctx, 80*time.Millisecond)
	defer cancel()
	if err = c.DropDatabase(dropCtx, NewDropDatabaseOption(name)); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("drop did not drain accepted operation: %v", err)
	}
	close(finish)
	released = true
	err = <-completed
	require.NoError(t, err)
	if _, err = c.DescribeDatabase(ctx, NewDescribeDatabaseOption(name)); err != nil {
		t.Fatal("canceled drop lost registration", err)
	}
	err = c.DropDatabase(ctx, NewDropDatabaseOption(name))
	require.NoError(t, err)
}

func newDatabaseTestClient(t *testing.T, ctx context.Context, schema string) *Client {
	t.Helper()
	client, err := New(ctx, &ClientConfig{DSN: os.Getenv("OPENGAUSS_DSN"), Schema: schema})
	require.NoError(t, err)
	return client
}

func TestReadRechecksDroppedRouteWithoutReplay(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	owner := integrationClient(t)
	reader := newDatabaseTestClient(t, ctx, owner.baseSchema)
	defer reader.Close(ctx)
	reader.db.SetMaxOpenConns(1)
	for _, name := range []string{"dropped_snapshot", "replaced_snapshot"} {
		newLogicalDatabase(t, owner, name)
		require.NoError(t, reader.UseDatabase(ctx, NewUseDatabaseOption(name)))
		calls := 0
		err := reader.transaction(ctx, "ListCollections", true, func(tx *sql.Tx) error {
			calls++
			require.NoError(t, owner.DropDatabase(ctx, NewDropDatabaseOption(name)))
			if name == "replaced_snapshot" {
				require.NoError(t, owner.CreateDatabase(ctx, NewCreateDatabaseOption(name)))
			}
			_, err := tx.ExecContext(ctx, "SELECT name FROM "+reader.relation(catalogName))
			return err
		})
		require.ErrorIs(t, err, ErrNotFound)
		require.Equal(t, 1, calls)
		require.NoError(t, reader.UseDatabase(ctx, NewUseDatabaseOption("default")))
	}
}
