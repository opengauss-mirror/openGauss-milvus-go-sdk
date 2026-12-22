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
	"os"
	"path/filepath"
	"strconv"

	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus/client/v3/entity"
	"google.golang.org/protobuf/encoding/protojson"
)

// SparseFieldUpgradeOptions selects an ordinary sparse field and its desired
// capacity. By default UpgradeSparseField only previews the expansion.
type SparseFieldUpgradeOptions struct {
	CollectionName string
	FieldName      string
	Dimension      int64
	Apply          bool
	ManifestPath   string
}

// SparseFieldUpgradePlan describes the field and physical rows being expanded.
type SparseFieldUpgradePlan struct {
	Database       string `json:"database"`
	Schema         string `json:"schema"`
	CollectionName string `json:"collection_name"`
	PhysicalTable  string `json:"physical_table"`
	PhysicalOID    int64  `json:"physical_oid"`
	FieldName      string `json:"field_name"`
	FieldID        int64  `json:"field_id"`
	OldDimension   int64  `json:"old_dimension"`
	NewDimension   int64  `json:"new_dimension"`
	RowCount       int64  `json:"row_count"`
	IndexName      string `json:"index_name,omitempty"`
	NoOp           bool   `json:"no_op"`
	Applied        bool   `json:"applied"`
}

// UpgradeSparseField expands an SDK-owned ordinary sparse column and updates
// the collection schema in one transaction. Apply requires a new manifest.
func (c *Client) UpgradeSparseField(ctx context.Context, options SparseFieldUpgradeOptions) (SparseFieldUpgradePlan, error) {
	if !validName(options.CollectionName) || !validFieldReference(options.FieldName) || options.Dimension < 1 || options.Dimension > sparseMaxCapacity || (options.Apply && options.ManifestPath == "") {
		return SparseFieldUpgradePlan{}, ErrInvalidArgument
	}
	var plan SparseFieldUpgradePlan
	var manifest *sparseUpgradeManifest
	err := c.collectionTransaction(ctx, "UpgradeSparseField", !options.Apply, options.Apply, func(tx *sql.Tx) error {
		record, err := c.collection(ctx, tx, options.CollectionName, options.Apply)
		if err != nil {
			return err
		}
		field := schemaField(record.collection.Schema, options.FieldName)
		if field == nil {
			return fmt.Errorf("%w: sparse field", ErrNotFound)
		}
		if field.DataType != entity.FieldTypeSparseVector || isBM25GeneratedField(record.collection.Schema, field.Name) {
			return fmt.Errorf("%w: upgrade requires an ordinary sparse field", ErrUnsupported)
		}
		wire, err := c.readFieldSchema(ctx, tx, record)
		if err != nil {
			return err
		}
		var dimParam *commonpb.KeyValuePair
		for _, storedField := range wire.Fields {
			if storedField.GetName() != field.Name {
				continue
			}
			for _, param := range storedField.TypeParams {
				if param.GetKey() == "dim" {
					if dimParam != nil {
						return fmt.Errorf("%w: duplicate stored sparse capacity", ErrConflict)
					}
					dimParam = param
				}
			}
		}
		old, err := strconv.ParseInt(dimParam.GetValue(), 10, 64)
		if err != nil || old < 1 || old > sparseMaxCapacity {
			return fmt.Errorf("%w: missing or invalid stored sparse capacity", ErrConflict)
		}
		if options.Dimension < old {
			return fmt.Errorf("%w: sparse capacity cannot shrink", ErrInvalidArgument)
		}
		oid, err := c.lockCollectionTableOID(ctx, tx, record.physical, collectionLockMode(options.Apply))
		if err != nil {
			return err
		}
		if err = verifyCollectionColumns(ctx, tx, record, oid); err != nil {
			return err
		}
		columnNumber, err := sparseUpgradeColumn(ctx, tx, oid, searchColumn(field), old)
		if err != nil {
			return err
		}
		plan = SparseFieldUpgradePlan{
			Database: c.databaseName, Schema: c.schema, CollectionName: wire.Name, PhysicalTable: record.physical, PhysicalOID: oid,
			FieldName: field.Name, FieldID: field.ID, OldDimension: old, NewDimension: options.Dimension,
			NoOp: old == options.Dimension,
		}
		table := c.relation(record.physical)
		if err = tx.QueryRowContext(ctx, "SELECT count(*) FROM "+table).Scan(&plan.RowCount); err != nil {
			return err
		}
		var indexBefore *indexDefinition
		if definition, exists := record.indexes[field.Name]; exists {
			if definition.Physical != "" || definition.Execution != "SPARSE_EXACT" {
				return fmt.Errorf("%w: sparse upgrade requires an exact logical index", ErrUnsupported)
			}
			if _, err = resolveStoredIndex(field, definition); err != nil {
				return err
			}
			plan.IndexName = definition.Name
			indexBefore = &definition
		}
		if plan.NoOp {
			return nil
		}
		if err = sparseUpgradeCheckDependents(ctx, tx, oid, columnNumber); err != nil {
			return err
		}
		if !options.Apply {
			return nil
		}
		schemaBefore, err := protojson.Marshal(wire)
		if err != nil {
			return err
		}
		capacity := strconv.FormatInt(options.Dimension, 10)
		dimParam.Value = capacity
		if err = validateManagedFieldSchema(wire); err != nil {
			return err
		}
		column := pq.QuoteIdentifier(searchColumn(field))
		sqlType := "pg_catalog.sparsevec(" + capacity + ")"
		statement := "ALTER TABLE " + table + " ALTER COLUMN " + column + " TYPE " + sqlType +
			" USING pg_catalog.regexp_replace(" + column + "::text, '/[0-9]+$', '/" + capacity + "')::" + sqlType
		if _, err = tx.ExecContext(ctx, statement); err != nil {
			return err
		}
		if _, err = sparseUpgradeColumn(ctx, tx, oid, searchColumn(field), options.Dimension); err != nil {
			return err
		}
		var rowCount int64
		if err = tx.QueryRowContext(ctx, "SELECT count(*) FROM "+table).Scan(&rowCount); err != nil {
			return err
		}
		if rowCount != plan.RowCount {
			return fmt.Errorf("%w: sparse upgrade changed physical row count", ErrConflict)
		}
		if err = c.persistFieldSchema(ctx, tx, record, wire); err != nil {
			return err
		}
		data, err := encodeSparseUpgradeManifest(plan, schemaBefore, indexBefore)
		if err != nil {
			return err
		}
		manifest, err = writeNewSparseUpgradeManifest(options.ManifestPath, data)
		if err != nil {
			return err
		}
		plan.Applied = true
		return nil
	})
	if err != nil {
		return SparseFieldUpgradePlan{}, manifest.finish(err)
	}
	return plan, nil
}

type sparseUpgradeManifest struct {
	path string
}

// writeNewSparseUpgradeManifest atomically creates a new manifest file with
// O_EXCL and fsyncs it before the database transaction commits.
func writeNewSparseUpgradeManifest(path string, data []byte) (*sparseUpgradeManifest, error) {
	file, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600)
	if err != nil {
		if errors.Is(err, os.ErrExist) {
			return nil, fmt.Errorf("%w: sparse upgrade manifest already exists", ErrConflict)
		}
		return nil, fmt.Errorf("%w: sparse upgrade manifest: %w", ErrInvalidArgument, err)
	}
	_, writeErr := file.Write(data)
	var syncErr error
	if writeErr == nil {
		syncErr = file.Sync()
	}
	closeErr := file.Close()
	if err = errors.Join(writeErr, syncErr, closeErr); err != nil {
		return nil, fmt.Errorf("%w: sparse upgrade manifest: %w", ErrInvalidArgument, errors.Join(err, os.Remove(path)))
	}
	if err = syncSparseManifestDir(filepath.Dir(path)); err != nil {
		return nil, fmt.Errorf("%w: sparse upgrade manifest: %w", ErrInvalidArgument, errors.Join(err, os.Remove(path)))
	}
	return &sparseUpgradeManifest{path: path}, nil
}

func (m *sparseUpgradeManifest) finish(operationErr error) error {
	if m == nil || operationErr == nil {
		return operationErr
	}
	if errors.Is(operationErr, ErrCommitUnknown) {
		return fmt.Errorf("sparse upgrade manifest retained at %q: %w", m.path, operationErr)
	}
	if removeErr := os.Remove(m.path); removeErr != nil && !errors.Is(removeErr, os.ErrNotExist) {
		return errors.Join(operationErr, removeErr)
	}
	return operationErr
}

func sparseUpgradeColumn(ctx context.Context, tx *sql.Tx, oid int64, name string, expectedDimension int64) (int, error) {
	const query = `SELECT a.attnum,a.atttypmod,t.typname='sparsevec' AND n.nspname='pg_catalog'
 FROM pg_catalog.pg_attribute a JOIN pg_catalog.pg_type t ON t.oid=a.atttypid
 JOIN pg_catalog.pg_namespace n ON n.oid=t.typnamespace
 WHERE a.attrelid=$1::oid AND a.attname=$2 AND a.attnum>0 AND NOT a.attisdropped`
	var number int
	var dimension int64
	var sparse bool
	err := tx.QueryRowContext(ctx, query, oid, name).Scan(&number, &dimension, &sparse)
	if errors.Is(err, sql.ErrNoRows) || (err == nil && (!sparse || dimension != expectedDimension)) {
		return 0, fmt.Errorf("%w: sparse column layout differs from metadata", ErrConflict)
	}
	return number, err
}

func sparseUpgradeCheckDependents(ctx context.Context, tx *sql.Tx, oid int64, column int) error {
	const query = `SELECT EXISTS (
 SELECT 1 FROM pg_catalog.pg_depend d
 WHERE d.refclassid='pg_catalog.pg_class'::regclass AND d.refobjid=$1::oid
 AND (d.refobjsubid=$2 OR (d.refobjsubid=0 AND d.classid='pg_catalog.pg_rewrite'::regclass))
 UNION ALL
 SELECT 1 FROM pg_catalog.pg_index i
 WHERE i.indrelid=$1::oid AND $2::smallint=ANY(i.indkey::smallint[]))`
	var dependent bool
	if err := tx.QueryRowContext(ctx, query, oid, column).Scan(&dependent); err != nil {
		return err
	}
	if dependent {
		return fmt.Errorf("%w: sparse column has SQL dependencies or physical indexes", ErrConflict)
	}
	return nil
}

func encodeSparseUpgradeManifest(plan SparseFieldUpgradePlan, schema json.RawMessage, index *indexDefinition) ([]byte, error) {
	manifest := struct {
		BackupKind   string                 `json:"backup_kind"`
		Plan         SparseFieldUpgradePlan `json:"plan"`
		SchemaBefore json.RawMessage        `json:"schema_before"`
		IndexBefore  *indexDefinition       `json:"index_before,omitempty"`
	}{"migration_manifest_not_data_backup", plan, schema, index}
	data, err := json.MarshalIndent(manifest, "", "  ")
	if err != nil {
		return nil, err
	}
	return append(data, '\n'), nil
}
