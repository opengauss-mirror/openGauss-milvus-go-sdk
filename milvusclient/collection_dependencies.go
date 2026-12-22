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
	"strings"

	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
)

// The caller holds the table lock until the transaction ends.
func verifyCollectionColumns(ctx context.Context, tx *sql.Tx, record *collectionRecord, oid int64) error {
	type column struct {
		sqlType string
		notNull bool
	}
	expected := map[string]column{
		"_og_row_id": {"bigint", true}, "_og_deleted": {"boolean", true},
		"_og_partition": {"text", true}, "_og_dynamic": {"jsonb", true},
	}
	for _, field := range storedSchemaForValidation(record.wire).Fields {
		if field.IsFunctionOutput {
			continue
		}
		sqlType, err := storageFieldSQL(field, len(record.wire.Functions) != 0)
		if err != nil {
			return fmt.Errorf("%w: invalid storage field", ErrConflict)
		}
		name := fieldIDColumn(field.FieldID)
		if field.DataType == schemapb.DataType_SparseFloatVector {
			expected[name] = column{"jsonb", !field.Nullable}
			name += "_sparse"
		}
		expected[name] = column{strings.TrimPrefix(strings.ToLower(sqlType), "pg_catalog."), !field.Nullable}
	}
	rows, err := tx.QueryContext(ctx, `SELECT attname,pg_catalog.format_type(atttypid,atttypmod),attnotnull
 FROM pg_catalog.pg_attribute WHERE attrelid=$1::oid AND attnum>0 AND NOT attisdropped`, oid)
	if err != nil {
		return err
	}
	defer rows.Close()
	for rows.Next() {
		var name string
		var actual column
		if err = rows.Scan(&name, &actual.sqlType, &actual.notNull); err != nil {
			return err
		}
		actual.sqlType = strings.TrimPrefix(strings.ToLower(actual.sqlType), "pg_catalog.")
		if want, ok := expected[name]; !ok || want != actual {
			return fmt.Errorf("%w: unexpected collection column %q", ErrConflict, name)
		}
		delete(expected, name)
	}
	if err = rows.Err(); err != nil {
		return err
	}
	if len(expected) != 0 {
		return fmt.Errorf("%w: missing collection column", ErrConflict)
	}
	return nil
}

// Logical restores preserve physical names and comments, but assign new OIDs.
func collectionTableIdentity(physical string) string {
	return "og_milvus:v1:collection:" + strings.TrimPrefix(physical, "_og_data_")
}

func collectionSequenceIdentity(physical string) string {
	return "og_milvus:v1:auto_id:" + strings.TrimPrefix(physical, "_og_data_")
}

func relationOID(ctx context.Context, tx *sql.Tx, relation string) (int64, error) {
	var oid int64
	err := tx.QueryRowContext(ctx, "SELECT $1::pg_catalog.regclass::pg_catalog.oid::bigint", relation).Scan(&oid)
	return oid, err
}

func (c *Client) markCollectionTableOID(ctx context.Context, tx *sql.Tx, physical string) (int64, error) {
	table := c.relation(physical)
	oid, err := relationOID(ctx, tx, table)
	if err != nil {
		return 0, err
	}
	_, err = tx.ExecContext(ctx, "COMMENT ON TABLE "+table+" IS "+pq.QuoteLiteral(collectionTableIdentity(physical)))
	return oid, err
}

func (c *Client) lockCollectionSequence(ctx context.Context, tx *sql.Tx, record *collectionRecord) (string, error) {
	name := record.physical + "_auto"
	var kind string
	var oid int64
	var marker sql.NullString
	err := tx.QueryRowContext(ctx, `SELECT r.relkind::text, r.oid::bigint, pg_catalog.obj_description(r.oid,'pg_class')
 FROM pg_catalog.pg_class r JOIN pg_catalog.pg_namespace n ON n.oid=r.relnamespace
 WHERE n.nspname=$1 AND r.relname=$2`, c.schema, name).Scan(&kind, &oid, &marker)
	if errors.Is(err, sql.ErrNoRows) {
		return "", nil
	}
	if err != nil {
		return "", err
	}
	isSequence := kind == "S" || kind == "L" || kind == "z" || kind == "Z"
	if !record.collection.Schema.AutoID || !isSequence || !marker.Valid || marker.String != collectionSequenceIdentity(record.physical) {
		return "", fmt.Errorf("%w: AutoID sequence identity mismatch", ErrConflict)
	}
	sequence := c.relation(name)
	if _, err = tx.ExecContext(ctx, "SELECT 1 FROM "+sequence+" LIMIT 0"); err != nil {
		var databaseErr *pq.Error
		if errors.As(err, &databaseErr) && (databaseErr.Code == "42P01" || databaseErr.Code == "42809" || databaseErr.Code == "3F000") {
			return "", fmt.Errorf("%w: AutoID sequence is missing or changed", ErrConflict)
		}
		return "", err
	}
	var matches bool
	err = tx.QueryRowContext(ctx, `SELECT r.oid=$2::oid AND r.relkind IN ('S','L','z','Z') AND
 COALESCE(pg_catalog.obj_description(r.oid,'pg_class')=$3, false) AND EXISTS(
 SELECT 1 FROM pg_catalog.pg_depend d JOIN pg_catalog.pg_attribute a ON a.attrelid=d.refobjid AND a.attnum=d.refobjsubid
 WHERE d.classid='pg_catalog.pg_class'::regclass AND d.objid=r.oid AND d.refclassid='pg_catalog.pg_class'::regclass
 AND d.deptype='a' AND d.refobjid=$4::regclass AND a.attname=$5 AND NOT a.attisdropped)
 FROM pg_catalog.pg_class r WHERE r.oid=$1::pg_catalog.regclass`, sequence, oid, marker.String, c.relation(record.physical), fieldColumn(record.collection.Schema.PKField())).Scan(&matches)
	if errors.Is(err, sql.ErrNoRows) || (err == nil && !matches) {
		return "", fmt.Errorf("%w: AutoID sequence changed", ErrConflict)
	}
	if err != nil {
		return "", err
	}
	return sequence, nil
}

func collectionLockMode(exclusive bool) string {
	if exclusive {
		return "ACCESS EXCLUSIVE"
	}
	return "ACCESS SHARE"
}

// lockCollectionTable acquires a table lock on the physical collection relation
// without executing per-operation obj_description comment comparisons.
func (c *Client) lockCollectionTable(ctx context.Context, tx *sql.Tx, physical, mode string) error {
	if !validPhysicalName(physical) {
		return fmt.Errorf("%w: invalid physical collection", ErrConflict)
	}
	table := c.relation(physical)
	if _, err := tx.ExecContext(ctx, "LOCK TABLE "+table+" IN "+mode+" MODE"); err != nil {
		var databaseErr *pq.Error
		if errors.As(err, &databaseErr) && (databaseErr.Code == "42P01" || databaseErr.Code == "42809" || databaseErr.Code == "3F000") {
			return fmt.Errorf("%w: physical collection is missing or is not a table", ErrConflict)
		}
		return err
	}
	return nil
}

// lockCollectionTableOID acquires a table lock and reads the relation OID for
// multi-stage CreateCollection, AnalyzeCollection, UpgradeSparseField and DDL.
func (c *Client) lockCollectionTableOID(ctx context.Context, tx *sql.Tx, physical, mode string) (int64, error) {
	if err := c.lockCollectionTable(ctx, tx, physical, mode); err != nil {
		return 0, err
	}
	var oid int64
	table := c.relation(physical)
	// regclass uses relation name resolution, independent of the older
	// pg_class rows that a repeatable-read snapshot may still expose.
	err := tx.QueryRowContext(ctx, `SELECT r.oid::bigint FROM pg_catalog.pg_class r
 JOIN pg_catalog.pg_namespace n ON n.oid=r.relnamespace
 WHERE r.oid=$1::pg_catalog.regclass AND n.nspname=$2 AND r.relname=$3 AND r.relkind='r' AND pg_catalog.obj_description(r.oid,'pg_class')=$4`, table, c.schema, physical, collectionTableIdentity(physical)).Scan(&oid)
	if errors.Is(err, sql.ErrNoRows) {
		return 0, fmt.Errorf("%w: physical collection is not a table or changed", ErrConflict)
	}
	return oid, err
}

// The caller may bind its operation to an OID saved by an earlier transaction.
func (c *Client) lockCollectionExpectedOID(ctx context.Context, tx *sql.Tx, record *collectionRecord, mode string, expectedOID int64) error {
	if expectedOID == 0 && mode != "ACCESS EXCLUSIVE" {
		return c.lockCollectionTable(ctx, tx, record.physical, mode)
	}
	oid, err := c.lockCollectionTableOID(ctx, tx, record.physical, mode)
	if err == nil && expectedOID != 0 && oid != expectedOID {
		return fmt.Errorf("%w: physical collection OID changed after creation", ErrConflict)
	}
	if err == nil && mode == "ACCESS EXCLUSIVE" {
		return verifyCollectionColumns(ctx, tx, record, oid)
	}
	return err
}

// openGauss view decoupling allows DROP TABLE ... RESTRICT to succeed while
// invalidating dependent views (SQLSTATE 42704 on subsequent reads). Sequence
// and other object dependencies are rejected natively via RESTRICT -> 2BP01.
// The caller holds the table's ACCESS EXCLUSIVE lock in this transaction.
func protectCollectionViews(ctx context.Context, tx *sql.Tx, oid int64) error {
	const query = `SELECT EXISTS(
 SELECT 1 FROM pg_catalog.pg_depend d
 JOIN pg_catalog.pg_rewrite rw ON rw.oid=d.objid
 JOIN pg_catalog.pg_class v ON v.oid=rw.ev_class
 WHERE d.classid='pg_catalog.pg_rewrite'::regclass
 AND d.refclassid='pg_catalog.pg_class'::regclass
 AND d.refobjid=$1::oid
 AND d.deptype='n'
 AND v.relkind IN ('v','m')
 AND v.oid<>$1::oid)`
	var hasView bool
	if err := tx.QueryRowContext(ctx, query, oid).Scan(&hasView); err != nil {
		return err
	}
	if hasView {
		return fmt.Errorf("%w: collection has external view dependencies", ErrConflict)
	}
	return nil
}
