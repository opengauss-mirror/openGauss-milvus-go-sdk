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
	"errors"
	"fmt"
	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/client/v3/entity"
	"google.golang.org/protobuf/proto"
	"strconv"
)

type indexDefinition struct {
	Name        string
	Field       string
	Type        string
	Metric      string
	Execution   string `json:",omitempty"`
	Physical    string `json:",omitempty"`
	BuildParams string `json:",omitempty"`
}

func (d indexDefinition) params() map[string]string {
	params := map[string]string{"index_type": d.Type, "metric_type": d.Metric}
	if d.Execution == "BM25" {
		var build map[string]float64
		if json.Unmarshal([]byte(d.BuildParams), &build) == nil {
			for key, value := range build {
				params[key] = strconv.FormatFloat(value, 'g', -1, 64)
			}
		}
		params["drop_ratio_build"] = "0"
		return params
	}
	var build map[string]int
	if json.Unmarshal([]byte(d.BuildParams), &build) == nil {
		for key, value := range build {
			params[key] = fmt.Sprint(value)
		}
	}
	if d.Execution == "SPARSE_EXACT" {
		params["drop_ratio_build"] = "0"
	}
	return params
}

const catalogName = "_og_milvus_collections"
const catalogMarker = "opengauss.milvus.go.catalog.v2"

type collectionRecord struct {
	collection *entity.Collection
	physical   string
	indexes    map[string]indexDefinition
}

func (c *Client) relation(name string) string {
	return pq.QuoteIdentifier(c.schema) + "." + pq.QuoteIdentifier(name)
}

func (c *Client) hasCachedMetaTable(schema, table string) bool {
	if c == nil {
		return false
	}
	c.metaMu.RLock()
	ready := c.metaReady[metaTableKey{schema: schema, table: table}]
	c.metaMu.RUnlock()
	return ready
}

func (c *Client) markMetaTableReady(schema, table string) {
	if c == nil {
		return
	}
	c.metaMu.Lock()
	if c.metaReady == nil {
		c.metaReady = make(map[metaTableKey]bool)
	}
	c.metaReady[metaTableKey{schema: schema, table: table}] = true
	c.metaMu.Unlock()
}

func (c *Client) invalidateSchemaMeta(schema string) {
	if c == nil {
		return
	}
	c.metaMu.Lock()
	for key := range c.metaReady {
		if key.schema == schema {
			delete(c.metaReady, key)
		}
	}
	c.metaMu.Unlock()
}

func (c *Client) clearMetaCache() {
	if c == nil {
		return
	}
	c.metaMu.Lock()
	clear(c.metaReady)
	c.metaMu.Unlock()
}

func (c *Client) maybeEvictMetaCacheOnError(err error) {
	if err == nil {
		return
	}
	var pe *pq.Error
	if errors.As(err, &pe) && (string(pe.Code) == "42P01" || string(pe.Code) == "3F000") {
		c.clearMetaCache()
	}
}

// inspectMetaTable checks pg_class/pg_namespace without issuing DDL.
// Only verified positive results are cached when cache is true; missing tables
// are never negatively cached so later writer initialization becomes visible.
func (c *Client) inspectMetaTable(ctx context.Context, tx *sql.Tx, schema, table, expectedMarker, mismatchMsg string, cache bool) (bool, error) {
	if cache && c.hasCachedMetaTable(schema, table) {
		return true, nil
	}
	var relkind string
	var marker sql.NullString
	err := tx.QueryRowContext(ctx, "SELECT c.relkind::text, pg_catalog.obj_description(c.oid,'pg_class') FROM pg_catalog.pg_class c JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace WHERE n.nspname=$1 AND c.relname=$2", schema, table).Scan(&relkind, &marker)
	if errors.Is(err, sql.ErrNoRows) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	if relkind != "r" || !marker.Valid || marker.String != expectedMarker {
		return false, fmt.Errorf("%w: %s", ErrConflict, mismatchMsg)
	}
	if cache {
		c.markMetaTableReady(schema, table)
	}
	return true, nil
}

func (c *Client) hasCollectionCatalog(ctx context.Context, tx *sql.Tx, cache bool) (bool, error) {
	return c.inspectMetaTable(ctx, tx, c.schema, catalogName, catalogMarker, "unsupported collection storage layout or catalog ownership marker mismatch", cache)
}

func (c *Client) hasAliasCatalog(ctx context.Context, tx *sql.Tx, cache bool) (bool, error) {
	return c.inspectMetaTable(ctx, tx, c.schema, aliasCatalogName, aliasCatalogMarker, "alias catalog ownership marker mismatch", cache)
}

func (c *Client) hasPartitionCatalog(ctx context.Context, tx *sql.Tx, cache bool) (bool, error) {
	return c.inspectMetaTable(ctx, tx, c.schema, partitionCatalogName, partitionCatalogMarker, "partition catalog ownership marker mismatch", cache)
}

func (c *Client) hasDatabaseCatalog(ctx context.Context, tx *sql.Tx, cache bool) (bool, error) {
	return c.inspectMetaTable(ctx, tx, c.baseSchema, databaseCatalogName, databaseCatalogMarker, "database catalog ownership marker mismatch", cache)
}

func (c *Client) hasAllCatalogMetaReady(schema string) bool {
	return c.hasCachedMetaTable(schema, catalogName) &&
		c.hasCachedMetaTable(schema, aliasCatalogName) &&
		c.hasCachedMetaTable(schema, partitionCatalogName)
}

func (c *Client) ensureCatalog(ctx context.Context) error {
	select {
	case c.catalogGate <- struct{}{}:
		defer func() { <-c.catalogGate }()
	case <-ctx.Done():
		return ctx.Err()
	}
	if c.catalogReady && c.hasAllCatalogMetaReady(c.schema) {
		return nil
	}
	tx, err := c.db.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer tx.Rollback()
	if err = c.ensureCatalogTx(ctx, tx); err != nil {
		return err
	}
	if err = tx.Commit(); err == nil {
		c.catalogReady = true
		c.markMetaTableReady(c.schema, catalogName)
		c.markMetaTableReady(c.schema, aliasCatalogName)
		c.markMetaTableReady(c.schema, partitionCatalogName)
	}
	return err
}

// ensureMetaTableTx checks ownership or creates a metadata table inside tx.
// Returns created=true if the table was newly created.
func (c *Client) ensureMetaTableTx(ctx context.Context, tx *sql.Tx, schema, table, marker, mismatchMsg, createDDL string, createSchema bool) (bool, error) {
	exists, err := c.inspectMetaTable(ctx, tx, schema, table, marker, mismatchMsg, false)
	if err != nil || exists {
		return false, err
	}
	if createSchema {
		if _, err = tx.ExecContext(ctx, "CREATE SCHEMA IF NOT EXISTS "+pq.QuoteIdentifier(schema)); err != nil {
			return false, err
		}
	}
	if _, err = tx.ExecContext(ctx, createDDL); err != nil {
		return false, err
	}
	if _, err = tx.ExecContext(ctx, "COMMENT ON TABLE "+schemaRelation(schema, table)+" IS '"+marker+"'"); err != nil {
		return false, err
	}
	return true, nil
}

// Both registries can create the same schema on first use.
const catalogInitLockSQL = "SELECT pg_catalog.pg_advisory_xact_lock(1330072907,pg_catalog.hashtext($1))"

// ensureCatalogTx keeps schema creation and ownership checks in the caller transaction.
func (c *Client) ensureCatalogTx(ctx context.Context, tx *sql.Tx) error {
	if _, err := tx.ExecContext(ctx, catalogInitLockSQL, c.schema); err != nil {
		return err
	}
	ddl := "CREATE TABLE " + c.relation(catalogName) + " (name TEXT PRIMARY KEY,physical_name TEXT NOT NULL UNIQUE,schema_data BYTEA NOT NULL,loaded BOOLEAN NOT NULL DEFAULT FALSE,indexes TEXT NOT NULL DEFAULT '{}',consistency_level INTEGER NOT NULL DEFAULT 2)"
	if _, err := c.ensureMetaTableTx(ctx, tx, c.schema, catalogName, catalogMarker, "unsupported collection storage layout or catalog ownership marker mismatch", ddl, true); err != nil {
		return err
	}
	if err := c.ensureAliasCatalog(ctx, tx); err != nil {
		return err
	}
	return c.ensurePartitionCatalog(ctx, tx)
}

func (c *Client) enterCollectionOperation(ctx context.Context, op string, initializeCatalog bool) (func(), error) {
	release, err := c.enter(ctx, op)
	if err != nil {
		return nil, err
	}
	unlock, err := c.route.read(ctx)
	if err != nil {
		release()
		return nil, databaseOperationError(ctx, op, err)
	}
	done := func() {
		unlock()
		release()
	}
	if initializeCatalog && (c.databaseName == "default" || c.databaseName == "") {
		if err = c.ensureCatalog(ctx); err != nil {
			done()
			return nil, databaseOperationError(ctx, op, err)
		}
	}
	return done, nil
}

func (c *Client) transaction(ctx context.Context, op string, read bool, fn func(*sql.Tx) error) error {
	return c.collectionTransaction(ctx, op, read, !read, fn)
}

func (c *Client) collectionTransaction(ctx context.Context, op string, read, initializeCatalog bool, fn func(*sql.Tx) error) error {
	done, err := c.enterCollectionOperation(ctx, op, initializeCatalog)
	if err != nil {
		return err
	}
	defer done()
	return c.collectionTransactionOnRoute(ctx, op, read, fn)
}

// The caller holds the client operation and logical database route lease.
func (c *Client) collectionTransactionOnRoute(ctx context.Context, op string, read bool, fn func(*sql.Tx) error) error {
	tx, err := c.beginCollectionTx(ctx, c.db.BeginTx, read)
	if err != nil {
		c.maybeEvictMetaCacheOnError(err)
		return databaseOperationError(ctx, op, err)
	}
	defer tx.Rollback()
	if err = fn(tx); err != nil {
		c.maybeEvictMetaCacheOnError(err)
		return databaseOperationError(ctx, op, err)
	}
	return commitOperationError(ctx, op, tx.Commit())
}
func (c *Client) collection(ctx context.Context, tx *sql.Tx, name string, write bool) (*collectionRecord, error) {
	lock := ""
	if write {
		lock = " FOR UPDATE"
	}
	return c.collectionWithRowLock(ctx, tx, name, lock)
}

func (c *Client) collectionWithRowLock(ctx context.Context, tx *sql.Tx, name, lock string) (*collectionRecord, error) {
	return c.readCollection(ctx, tx, name, lock, true)
}

func (c *Client) readCollection(ctx context.Context, tx *sql.Tx, name, lock string, allowAlias bool) (*collectionRecord, error) {
	if !validName(name) {
		return nil, fmt.Errorf("%w: collection name", ErrInvalidArgument)
	}
	cache := lock == ""
	hasCatalog, err := c.hasCollectionCatalog(ctx, tx, cache)
	if err != nil {
		return nil, err
	}
	if !hasCatalog {
		return nil, fmt.Errorf("%w: collection catalog %s is not initialized", ErrNotFound, catalogName)
	}
	var physical string
	var data []byte
	var loaded bool
	var indexData string
	var consistency int32
	err = tx.QueryRowContext(ctx, "SELECT physical_name,schema_data,loaded,indexes,consistency_level FROM "+c.relation(catalogName)+" WHERE name=$1"+lock, name).Scan(&physical, &data, &loaded, &indexData, &consistency)
	if errors.Is(err, sql.ErrNoRows) {
		if !allowAlias {
			return nil, ErrNotFound
		}
		hasAlias, aliasErr := c.hasAliasCatalog(ctx, tx, cache)
		if aliasErr != nil {
			return nil, aliasErr
		}
		if !hasAlias {
			return nil, ErrNotFound
		}
		var aliasPhysical string
		err = tx.QueryRowContext(ctx, "SELECT collection_physical FROM "+c.relation(aliasCatalogName)+" WHERE alias=$1", name).Scan(&aliasPhysical)
		if errors.Is(err, sql.ErrNoRows) {
			return nil, ErrNotFound
		}
		if err != nil {
			return nil, err
		}
		err = tx.QueryRowContext(ctx, "SELECT physical_name,schema_data,loaded,indexes,consistency_level FROM "+c.relation(catalogName)+" WHERE physical_name=$1"+lock, aliasPhysical).Scan(&physical, &data, &loaded, &indexData, &consistency)
		if errors.Is(err, sql.ErrNoRows) {
			return nil, ErrNotFound
		}
		if err != nil {
			return nil, err
		}
		if lock != "" {
			var verifiedPhysical string
			err = tx.QueryRowContext(ctx, "SELECT collection_physical FROM "+c.relation(aliasCatalogName)+" WHERE alias=$1 FOR SHARE", name).Scan(&verifiedPhysical)
			if errors.Is(err, sql.ErrNoRows) {
				return nil, ErrNotFound
			}
			if err != nil {
				return nil, err
			}
			if verifiedPhysical != physical {
				return nil, fmt.Errorf("%w: collection alias changed concurrently", ErrConflict)
			}
		}
	} else if err != nil {
		return nil, err
	}
	p := new(schemapb.CollectionSchema)
	if err = proto.Unmarshal(data, p); err != nil {
		return nil, err
	}
	for _, field := range p.Fields {
		if field.GetIsFunctionOutput() && len(p.Functions) == 0 {
			return nil, fmt.Errorf("%w: generated field has no stored function", ErrConflict)
		}
	}
	if len(p.Functions) > 0 {
		normalized, _, validationErr := bindBM25FunctionIDs(p)
		if validationErr != nil || !proto.Equal(p, normalized) {
			return nil, fmt.Errorf("%w: stored BM25 schema flags or references", ErrConflict)
		}
	}
	schema := entity.NewSchema().ReadProto(p)
	indexes := map[string]indexDefinition{}
	if err = json.Unmarshal([]byte(indexData), &indexes); err != nil {
		return nil, err
	}
	record := &collectionRecord{physical: physical, indexes: indexes, collection: &entity.Collection{Name: name, Schema: schema, Loaded: loaded, ShardNum: 1, ConsistencyLevel: entity.ConsistencyLevel(consistency), Properties: map[string]string{}}}
	for key, definition := range indexes {
		if definition.Metric == "BM25" || definition.Execution == "BM25" || isBM25GeneratedField(schema, key) || isBM25GeneratedField(schema, definition.Field) {
			if key != definition.Field {
				return nil, fmt.Errorf("%w: stored BM25 index key", ErrConflict)
			}
			if _, _, err := storedBM25Index(record, definition); err != nil {
				return nil, err
			}
		}
	}
	if function, present, err := collectionBM25Function(record); err != nil {
		return nil, err
	} else if present {
		if _, exists := indexes[function.OutputField]; !exists {
			var occupied bool
			if err := tx.QueryRowContext(ctx, "SELECT EXISTS(SELECT 1 FROM pg_catalog.pg_class c JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace WHERE n.nspname=$1 AND c.relname=$2)", c.schema, bm25CorpusName(physical)).Scan(&occupied); err != nil {
				return nil, err
			}
			if occupied {
				return nil, fmt.Errorf("%w: BM25 corpus exists without index metadata", ErrConflict)
			}
		}
	}
	return record, nil
}

// withCollection resolves only the catalog record; physical locks stay with callers.
func (c *Client) withCollection(ctx context.Context, op string, read bool, name string, rowLock bool, fn func(*sql.Tx, *collectionRecord) error) error {
	return c.transaction(ctx, op, read, func(tx *sql.Tx) error {
		record, err := c.collection(ctx, tx, name, rowLock)
		if err != nil {
			return err
		}
		return fn(tx, record)
	})
}

// scanStringRows owns the single-column result and preserves partial results on error.
func scanStringRows(rows *sql.Rows) ([]string, error) {
	defer rows.Close()
	result := []string{}
	for rows.Next() {
		var value string
		if err := rows.Scan(&value); err != nil {
			return result, err
		}
		result = append(result, value)
	}
	return result, rows.Err()
}
