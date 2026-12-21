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
	"crypto/rand"
	"database/sql"
	"encoding/hex"
	"errors"
	"fmt"

	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
	"github.com/milvus-io/milvus/client/v3/entity"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
	"google.golang.org/grpc"
)

type CreateDatabaseOption = official.CreateDatabaseOption
type ListDatabaseOption = official.ListDatabaseOption
type DescribeDatabaseOption = official.DescribeDatabaseOption
type UseDatabaseOption = official.UseDatabaseOption
type DropDatabaseOption = official.DropDatabaseOption

var (
	NewCreateDatabaseOption   = official.NewCreateDatabaseOption
	NewListDatabaseOption     = official.NewListDatabaseOption
	NewDescribeDatabaseOption = official.NewDescribeDatabaseOption
	NewUseDatabaseOption      = official.NewUseDatabaseOption
	NewDropDatabaseOption     = official.NewDropDatabaseOption
)

const (
	databaseCatalogName            = "_og_milvus_databases"
	databaseCatalogMarker          = "og_milvus:v1:catalog:databases"
	databaseLifecycleLockClass     = "1330072906"
	databaseLifecycleLockSQL       = "SELECT pg_catalog.pg_advisory_xact_lock(" + databaseLifecycleLockClass + ",pg_catalog.hashtext($1))"
	databaseLifecycleLockSharedSQL = "SELECT pg_catalog.pg_advisory_xact_lock_shared(" + databaseLifecycleLockClass + ",pg_catalog.hashtext($1))"
)

func schemaRelation(schema, name string) string {
	return pq.QuoteIdentifier(schema) + "." + pq.QuoteIdentifier(name)
}
func (c *Client) databaseRelation() string { return schemaRelation(c.baseSchema, databaseCatalogName) }

const databaseSchemaPrefix = "_og_db_"

func databaseSchemaMarker(physical string) (string, error) {
	if len(physical) != len(databaseSchemaPrefix)+32 || physical[:len(databaseSchemaPrefix)] != databaseSchemaPrefix {
		return "", fmt.Errorf("%w: invalid database schema", ErrConflict)
	}
	id := physical[len(databaseSchemaPrefix):]
	raw, err := hex.DecodeString(id)
	if err != nil || hex.EncodeToString(raw) != id {
		return "", fmt.Errorf("%w: invalid database identity", ErrConflict)
	}
	return "og_milvus:v1:database:" + id, nil
}

// The registry belongs to one deployment root, not the server's SQL schema list.
func (c *Client) ensureDatabaseCatalog(ctx context.Context, tx *sql.Tx) error {
	if _, err := tx.ExecContext(ctx, catalogInitLockSQL, c.baseSchema); err != nil {
		return err
	}
	ddl := "CREATE TABLE " + c.databaseRelation() + " (name TEXT PRIMARY KEY,physical_schema TEXT NOT NULL UNIQUE)"
	_, err := c.ensureMetaTableTx(ctx, tx, c.baseSchema, databaseCatalogName, databaseCatalogMarker, "database catalog ownership marker mismatch", ddl, true)
	return err
}

func databaseOperationError(ctx context.Context, op string, err error) error {
	if err == nil {
		return nil
	}
	if ctx != nil && ctx.Err() != nil {
		return classifyDatabaseError(ctx, op, StageExecute, err)
	}
	if errors.Is(err, ErrInvalidArgument) || errors.Is(err, ErrUnsupported) || errors.Is(err, ErrNotFound) || errors.Is(err, ErrConflict) {
		return err
	}
	return classifyDatabaseError(ctx, op, StageExecute, err)
}

// databaseTx executes database registry operations with lifecycle accounting.
// When read is true, it runs REPEATABLE READ without advisory locks or DDL.
func (c *Client) databaseTx(ctx context.Context, op string, read bool, fn func(*sql.Tx) error) error {
	release, err := c.enter(ctx, op)
	if err != nil {
		return err
	}
	defer release()
	unlock, err := c.route.read(ctx)
	if err != nil {
		return databaseOperationError(ctx, op, err)
	}
	defer unlock()
	var opts *sql.TxOptions
	if read {
		opts = &sql.TxOptions{Isolation: sql.LevelRepeatableRead}
	}
	tx, err := c.db.BeginTx(ctx, opts)
	if err != nil {
		return databaseOperationError(ctx, op, err)
	}
	defer tx.Rollback()
	if !read {
		err = c.ensureDatabaseCatalog(ctx, tx)
	}
	if err == nil {
		err = fn(tx)
	}
	if err != nil {
		c.maybeEvictMetaCacheOnError(err)
		return databaseOperationError(ctx, op, err)
	}
	if err = commitOperationError(ctx, op, tx.Commit()); err != nil {
		return err
	}
	if !read {
		c.markMetaTableReady(c.baseSchema, databaseCatalogName)
	}
	return nil
}

func (c *Client) CreateDatabase(ctx context.Context, option CreateDatabaseOption, callOptions ...grpc.CallOption) error {
	req, requestErr := checkedRequest(option, callOptions, "db_name")
	if requestErr != nil {
		return requestErr
	}
	if !validName(req.DbName) {
		return ErrInvalidArgument
	}
	if req.DbName == "default" {
		return fmt.Errorf("%w: default database already exists", ErrConflict)
	}
	id := make([]byte, 16)
	if _, err := rand.Read(id); err != nil {
		return err
	}
	physical := databaseSchemaPrefix + hex.EncodeToString(id)
	return c.databaseTx(ctx, "CreateDatabase", false, func(tx *sql.Tx) error {
		if _, err := tx.ExecContext(ctx, databaseLifecycleLockSQL, physical); err != nil {
			return err
		}
		target := &Client{schema: physical}
		if err := target.lockCollectionNames(ctx, tx); err != nil {
			return err
		}
		if _, err := tx.ExecContext(ctx, "INSERT INTO "+c.databaseRelation()+" (name,physical_schema) VALUES ($1,$2)", req.DbName, physical); err != nil {
			return err
		}
		// Never adopt an existing SQL schema, even if a random identifier collides.
		if _, err := tx.ExecContext(ctx, "CREATE SCHEMA "+pq.QuoteIdentifier(physical)); err != nil {
			return err
		}
		marker, err := databaseSchemaMarker(physical)
		if err != nil {
			return err
		}
		if _, err = tx.ExecContext(ctx, "COMMENT ON SCHEMA "+pq.QuoteIdentifier(physical)+" IS "+pq.QuoteLiteral(marker)); err != nil {
			return err
		}
		return target.initializeLockedCatalog(ctx, tx)
	})
}

func (c *Client) ListDatabase(ctx context.Context, option ListDatabaseOption, callOptions ...grpc.CallOption) ([]string, error) {
	if _, err := checkedRequest(option, callOptions); err != nil {
		return nil, err
	}
	names := []string{}
	err := c.databaseTx(ctx, "ListDatabase", true, func(tx *sql.Tx) error {
		hasDB, err := c.hasDatabaseCatalog(ctx, tx, true)
		if err != nil {
			return err
		}
		if !hasDB {
			names = []string{"default"}
			return nil
		}
		rows, err := tx.QueryContext(ctx, "SELECT name,physical_schema FROM "+c.databaseRelation()+" ORDER BY name")
		if err != nil {
			return err
		}
		defer rows.Close()
		names = append(names, "default")
		for rows.Next() {
			var name, physical string
			if err = rows.Scan(&name, &physical); err != nil {
				return err
			}
			if name == "default" || physical == c.baseSchema {
				return fmt.Errorf("%w: reserved database mapping", ErrConflict)
			}
			names = append(names, name)
		}
		return rows.Err()
	})
	return names, err
}

func (c *Client) DescribeDatabase(ctx context.Context, option DescribeDatabaseOption, callOptions ...grpc.CallOption) (*entity.Database, error) {
	req, requestErr := checkedRequest(option, callOptions, "db_name")
	if requestErr != nil {
		return nil, requestErr
	}
	if !validName(req.DbName) {
		return nil, ErrInvalidArgument
	}
	err := c.databaseTx(ctx, "DescribeDatabase", true, func(tx *sql.Tx) error {
		hasDB, err := c.hasDatabaseCatalog(ctx, tx, true)
		if err != nil {
			return err
		}
		if !hasDB {
			if req.DbName == "default" {
				return nil
			}
			return ErrNotFound
		}
		_, err = c.lookupDatabase(ctx, tx, req.DbName, "")
		return err
	})
	if err != nil {
		return nil, err
	}
	return &entity.Database{Name: req.DbName, Properties: map[string]string{}}, nil
}

func (c *Client) lookupDatabase(ctx context.Context, tx *sql.Tx, name, lock string) (string, error) {
	if name == "default" {
		return c.baseSchema, nil
	}
	var physical string
	err := tx.QueryRowContext(ctx, "SELECT physical_schema FROM "+c.databaseRelation()+" WHERE name=$1"+lock, name).Scan(&physical)
	if errors.Is(err, sql.ErrNoRows) {
		return "", ErrNotFound
	}
	if err != nil {
		return "", err
	}
	marker, err := databaseSchemaMarker(physical)
	if err != nil || physical == c.baseSchema {
		return "", fmt.Errorf("%w: invalid database mapping", ErrConflict)
	}
	var owned bool
	err = tx.QueryRowContext(ctx, "SELECT EXISTS(SELECT 1 FROM pg_catalog.pg_namespace WHERE nspname=$1 AND pg_catalog.obj_description(oid,'pg_namespace')=$2)", physical, marker).Scan(&owned)
	if err != nil {
		return "", err
	}
	if !owned {
		return "", fmt.Errorf("%w: database schema ownership mismatch", ErrConflict)
	}
	return physical, nil
}

// Readers use one stable snapshot and take no lifecycle or structure locks.
func (c *Client) beginCollectionTx(ctx context.Context, begin func(context.Context, *sql.TxOptions) (*sql.Tx, error), read bool) (*sql.Tx, error) {
	options := &sql.TxOptions{Isolation: sql.LevelReadCommitted}
	if read {
		options.Isolation = sql.LevelRepeatableRead
	}
	tx, err := begin(ctx, options)
	if err != nil {
		return nil, err
	}
	if _, err = c.lockCurrentDatabaseTx(ctx, tx, read); err != nil {
		_ = tx.Rollback()
		return nil, err
	}
	return tx, nil
}

func (c *Client) lockCurrentDatabaseTx(ctx context.Context, tx *sql.Tx, read bool) (bool, error) {
	if !read {
		if _, err := tx.ExecContext(ctx, databaseLifecycleLockSharedSQL, c.schema); err != nil {
			return false, err
		}
	}
	return false, c.verifyDatabaseRoute(ctx, tx)
}

func (c *Client) verifyDatabaseRoute(ctx context.Context, tx *sql.Tx) error {
	if c.databaseName == "default" || c.databaseName == "" {
		return nil
	}
	exists, err := c.hasDatabaseCatalog(ctx, tx, false)
	if err != nil {
		return err
	}
	if !exists {
		return ErrNotFound
	}
	physical, err := c.lookupDatabase(ctx, tx, c.databaseName, "")
	if err != nil {
		return err
	}
	if physical != c.schema {
		return fmt.Errorf("%w: database mapping changed", ErrNotFound)
	}
	return nil
}

// UseDatabase changes routing only after read-only validation and commit.
// A canceled wait leaves the previous route intact and releases queued
// collection requests.
func (c *Client) UseDatabase(ctx context.Context, option UseDatabaseOption) error {
	if isNil(option) {
		return ErrInvalidArgument
	}
	name := option.DbName()
	if !validName(name) {
		return ErrInvalidArgument
	}
	release, err := c.enter(ctx, "UseDatabase")
	if err != nil {
		return err
	}
	defer release()
	unlock, err := c.route.write(ctx)
	if err != nil {
		return databaseOperationError(ctx, "UseDatabase", err)
	}
	defer unlock()
	tx, err := c.db.BeginTx(ctx, &sql.TxOptions{Isolation: sql.LevelRepeatableRead})
	if err != nil {
		return databaseOperationError(ctx, "UseDatabase", err)
	}
	defer tx.Rollback()
	var physical string
	err = func() error {
		hasDB, err := c.hasDatabaseCatalog(ctx, tx, false)
		if err != nil {
			return err
		}
		if !hasDB {
			if name != "default" {
				return ErrNotFound
			}
			physical = c.baseSchema
		} else {
			physical, err = c.lookupDatabase(ctx, tx, name, "")
			if err != nil {
				return err
			}
		}
		target := &Client{schema: physical}
		probeIfExists := func(table string, check func(context.Context, *sql.Tx, bool) (bool, error)) (bool, error) {
			exists, err := check(ctx, tx, false)
			if err != nil || !exists {
				return false, err
			}
			rows, err := tx.QueryContext(ctx, "SELECT 1 FROM "+target.relation(table)+" LIMIT 0")
			if err != nil {
				return true, err
			}
			return true, rows.Close()
		}
		catalogExists, err := probeIfExists(catalogName, target.hasCollectionCatalog)
		if err != nil {
			return err
		}
		if !catalogExists && name != "default" {
			var hasUsage bool
			err = tx.QueryRowContext(ctx, "SELECT pg_catalog.has_schema_privilege(current_user,n.oid,'USAGE') FROM pg_catalog.pg_namespace n WHERE n.nspname=$1", physical).Scan(&hasUsage)
			if errors.Is(err, sql.ErrNoRows) {
				return fmt.Errorf("%w: database schema missing", ErrConflict)
			}
			if err != nil {
				return err
			}
			if !hasUsage {
				return fmt.Errorf("%w: database schema", ErrPermissionDenied)
			}
		}
		for _, probe := range []struct {
			table string
			check func(context.Context, *sql.Tx, bool) (bool, error)
		}{
			{aliasCatalogName, target.hasAliasCatalog},
		} {
			if _, err = probeIfExists(probe.table, probe.check); err != nil {
				return err
			}
		}
		return nil
	}()
	if err != nil {
		return databaseOperationError(ctx, "UseDatabase", err)
	}
	if err = tx.Commit(); err != nil {
		return commitOperationError(ctx, "UseDatabase", err)
	}
	c.schema = physical
	c.databaseName = name
	c.catalogReady = false
	c.clearMetaCache()
	return nil
}

func (c *Client) DropDatabase(ctx context.Context, option DropDatabaseOption, callOptions ...grpc.CallOption) error {
	req, requestErr := checkedRequest(option, callOptions, "db_name")
	if requestErr != nil {
		return requestErr
	}
	if !validName(req.DbName) {
		return ErrInvalidArgument
	}
	if req.DbName == "default" {
		return fmt.Errorf("%w: default database cannot be dropped", ErrConflict)
	}
	var droppedPhysical string
	err := c.databaseTx(ctx, "DropDatabase", false, func(tx *sql.Tx) error {
		physical, err := c.lookupDatabase(ctx, tx, req.DbName, "")
		if errors.Is(err, ErrNotFound) {
			return nil
		}
		if err != nil {
			return err
		}
		if _, err = tx.ExecContext(ctx, databaseLifecycleLockSQL, physical); err != nil {
			return err
		}
		target := &Client{schema: physical}
		if err = target.lockCollectionNames(ctx, tx); err != nil {
			return err
		}
		locked, err := c.lookupDatabase(ctx, tx, req.DbName, " FOR UPDATE")
		if err != nil {
			return err
		}
		if locked != physical {
			return fmt.Errorf("%w: database mapping changed", ErrConflict)
		}
		droppedPhysical = physical
		if err = target.initializeLockedCatalog(ctx, tx); err != nil {
			return err
		}
		if _, err = tx.ExecContext(ctx, "LOCK TABLE "+target.relation(catalogName)+","+target.relation(aliasCatalogName)+" IN ACCESS EXCLUSIVE MODE"); err != nil {
			return err
		}
		var count int64
		if err = tx.QueryRowContext(ctx, "SELECT count(*) FROM "+target.relation(catalogName)).Scan(&count); err != nil {
			return err
		}
		if count != 0 {
			return fmt.Errorf("%w: database is not empty", ErrConflict)
		}
		if err = target.protectDatabaseDependencies(ctx, tx); err != nil {
			return err
		}
		// Check dependencies explicitly: some openGauss versions leave invalid views
		// after DROP TABLE RESTRICT. Final RESTRICT also protects local SQL objects.
		if _, err = tx.ExecContext(ctx, "DROP TABLE "+target.relation(aliasCatalogName)+" RESTRICT"); err != nil {
			return err
		}
		if _, err = tx.ExecContext(ctx, "DROP TABLE "+target.relation(catalogName)+" RESTRICT"); err != nil {
			return err
		}
		if _, err = tx.ExecContext(ctx, "DROP SCHEMA "+pq.QuoteIdentifier(physical)+" RESTRICT"); err != nil {
			return err
		}
		_, err = tx.ExecContext(ctx, "DELETE FROM "+c.databaseRelation()+" WHERE name=$1", req.DbName)
		return err
	})
	if err == nil && droppedPhysical != "" {
		c.invalidateSchemaMeta(droppedPhysical)
	}
	return err
}

// protectDatabaseDependencies guards against openGauss view decoupling, which
// allows DROP TABLE ... RESTRICT to invalidate dependent views. Other external
// dependencies (defaults, constraints, local objects) are rejected natively via
// DROP TABLE/SCHEMA ... RESTRICT -> SQLSTATE 2BP01 -> ErrConflict.
func (c *Client) protectDatabaseDependencies(ctx context.Context, tx *sql.Tx) error {
	const query = `SELECT EXISTS(
 SELECT 1 FROM pg_catalog.pg_class r
 JOIN pg_catalog.pg_namespace n ON n.oid=r.relnamespace
 JOIN pg_catalog.pg_depend d ON d.refclassid='pg_catalog.pg_class'::regclass AND d.refobjid=r.oid
 JOIN pg_catalog.pg_rewrite rw ON rw.oid=d.objid
 JOIN pg_catalog.pg_class v ON v.oid=rw.ev_class
 WHERE n.nspname=$1 AND r.relname IN ($2,$3)
 AND d.classid='pg_catalog.pg_rewrite'::regclass
 AND d.deptype='n'
 AND v.relkind IN ('v','m')
 AND v.oid<>r.oid)`
	var external bool
	if err := tx.QueryRowContext(ctx, query, c.schema, catalogName, aliasCatalogName).Scan(&external); err != nil {
		return err
	}
	if external {
		return fmt.Errorf("%w: database metadata has external view dependencies", ErrConflict)
	}
	return nil
}
