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
	"crypto/sha256"
	"database/sql"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"strconv"
	"strings"

	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
	"github.com/milvus-io/milvus/client/v3/entity"
)

const bm25CorpusMarker = "opengauss-milvus-sdk:bm25:v1:"

func bm25CorpusName(physical string) string {
	digest := sha256.Sum256([]byte(physical))
	return "_og_bm25_" + hex.EncodeToString(digest[:])[:54]
}
func physicalBM25IndexName(physical, logical string) string {
	digest := sha256.Sum256([]byte(physical + "\x00" + logical))
	return "_og_b25_" + hex.EncodeToString(digest[:])[:55]
}
func canonicalBM25BuildParams(params map[string]float64) string {
	if params == nil {
		params = map[string]float64{}
	}
	data, err := json.Marshal(params)
	if err != nil {
		return ""
	}
	return string(data)
}

type bm25CorpusPlan struct {
	schema, source, table, index, primary         string
	tableMarker, indexMarker                      string
	createTable, populate, createIndex, dropTable string
}

func newBM25CorpusPlan(schema string, record *collectionRecord, function bm25FunctionSpec, def indexDefinition, spec bm25IndexSpec) (bm25CorpusPlan, error) {
	bad := fmt.Errorf("%w: BM25 corpus definition", ErrConflict)
	if schema == "" || strings.ContainsRune(schema, 0) || record == nil || record.collection == nil || record.collection.Schema == nil || !validName(record.physical) || !validFieldReference(def.Name) || !function.EnableAnalyzer || !validName(function.Name) || !validFieldReference(function.InputField) || !validFieldReference(function.OutputField) || function.InputField == function.OutputField {
		return bm25CorpusPlan{}, bad
	}
	source := schemaField(record.collection.Schema, function.InputField)
	output := schemaField(record.collection.Schema, function.OutputField)
	if source == nil || output == nil || source.DataType != entity.FieldTypeVarChar || source.PrimaryKey || source.AutoID || source.TypeParams["enable_analyzer"] != "true" || function.InputID < 100 || function.OutputID < 100 || source.ID != function.InputID || output.ID != function.OutputID || source.ID == output.ID {
		return bm25CorpusPlan{}, bad
	}
	wire := output.ProtoMessage()
	wire.IsFunctionOutput = true // entity.Field does not retain this wire flag.
	canonical, err := parseBM25IndexSpec(function, wire, spec.RequestParams)
	if err != nil || !reflect.DeepEqual(canonical, spec) || def.Field != function.OutputField || def.Type != spec.RequestedType || def.Metric != "BM25" || def.Execution != "BM25" || def.Physical != physicalBM25IndexName(record.physical, def.Name) || def.BuildParams != canonicalBM25BuildParams(spec.BuildParams) {
		return bm25CorpusPlan{}, bad
	}
	plan := bm25CorpusPlan{schema: schema, source: record.physical, table: bm25CorpusName(record.physical), index: def.Physical}
	digest := sha256.Sum256([]byte(record.physical))
	plan.primary = "_og_b25_pk_" + hex.EncodeToString(digest[:])[:52]
	marker := func(kind string) string {
		value := struct {
			Kind, Source, Function, Input, Output, Index string
			InputID, OutputID                            int64
		}{kind, record.physical, function.Name, function.InputField, function.OutputField, def.Name, function.InputID, function.OutputID}
		data, _ := json.Marshal(value)
		return bm25CorpusMarker + string(data)
	}
	plan.tableMarker, plan.indexMarker = marker("corpus"), marker("index")
	corpus := schemaRelation(schema, plan.table)
	plan.createTable = "CREATE TABLE " + corpus + ` ("_og_row_id" BIGINT CONSTRAINT ` + pq.QuoteIdentifier(plan.primary) + ` PRIMARY KEY,"_og_text" TEXT NOT NULL)`
	text := pq.QuoteIdentifier(function.InputField)
	plan.populate = "INSERT INTO " + corpus + ` ("_og_row_id","_og_text") SELECT "_og_row_id",` + text + "::text FROM " + schemaRelation(schema, record.physical) + ` WHERE NOT "_og_deleted" AND ` + text + " IS NOT NULL"
	plan.createIndex = "CREATE INDEX " + pq.QuoteIdentifier(plan.index) + " ON " + corpus + ` USING "bm25" ("_og_text")`
	plan.dropTable = "DROP TABLE " + corpus + " RESTRICT"
	return plan, nil
}

type bm25CorpusColumn struct {
	Name, TypeSchema, Type       string
	Number                       int
	NotNull, HasDefault, Dropped bool
}
type bm25CorpusIndex struct {
	Name, Schema, TableSchema, Table, Kind, Method, Field, OpClassSchema, OpClass, InputTypeSchema, InputType, Marker, Options string
	Primary, Unique, Valid, Ready, NoExpressions, NoPredicate, OwnerMatches, DefaultOpClass, PrimaryConstraint                 bool
	AttributeCount                                                                                                             int
}
type bm25CorpusState struct {
	Name, Schema, Kind, Marker string
	OwnerMatches               bool
	ConstraintCount            int
	HasRules, HasUserTriggers  bool
	Columns                    []bm25CorpusColumn
	Indexes                    []bm25CorpusIndex
}

func validateBM25CorpusState(state bm25CorpusState, plan bm25CorpusPlan) error {
	bad := fmt.Errorf("%w: BM25 corpus ownership or structure", ErrConflict)
	if state.Name != plan.table || state.Schema != plan.schema || state.Kind != "r" || state.Marker != plan.tableMarker || !state.OwnerMatches || state.ConstraintCount != 1 || state.HasRules || state.HasUserTriggers || len(state.Columns) != 2 || len(state.Indexes) != 2 {
		return bad
	}
	for i, column := range state.Columns {
		name, kind := "_og_row_id", "int8"
		if i == 1 {
			name, kind = "_og_text", "text"
		}
		if column.Name != name || column.TypeSchema != "pg_catalog" || column.Type != kind || column.Number != i+1 || !column.NotNull || column.HasDefault || column.Dropped {
			return bad
		}
	}
	primary, index := false, false
	for _, actual := range state.Indexes {
		if actual.Schema != plan.schema || actual.TableSchema != plan.schema || actual.Table != plan.table || actual.Kind != "i" || !actual.Valid || !actual.Ready || !actual.NoExpressions || !actual.NoPredicate || !actual.OwnerMatches || actual.AttributeCount != 1 || actual.OpClassSchema != "pg_catalog" || actual.InputTypeSchema != "pg_catalog" || actual.OpClass == "" || !actual.DefaultOpClass {
			return bad
		}
		switch actual.Name {
		case plan.primary:
			if primary || !actual.Primary || !actual.Unique || !actual.PrimaryConstraint || actual.Method != "btree" || actual.Field != "_og_row_id" || actual.OpClass != "int8_ops" || actual.InputType != "int8" || actual.Marker != "" || actual.Options != "" {
				return bad
			}
			primary = true
		case plan.index:
			if index || actual.Primary || actual.Unique || actual.PrimaryConstraint || actual.Method != "bm25" || actual.Field != "_og_text" || actual.InputType != "text" || actual.OpClass != "bm25_text_ops" || actual.Options != "dict_path=DEFAULT" || actual.Marker != plan.indexMarker {
				return bad
			}
			index = true
		default:
			return bad
		}
	}
	if !primary || !index {
		return bad
	}
	return nil
}

// Call before changing source rows as well as before refreshing their corpus.
// Search uses ACCESS SHARE (compatible with read-only roles; corpus DDL holds
// ACCESS EXCLUSIVE so reads and rebuilds stay mutually exclusive); writers and
// rebuilders use SHARE ROW EXCLUSIVE, always source before corpus. No helper
// starts/commits a transaction; any error must abort it.
func (c *Client) lockBM25SourceTx(ctx context.Context, tx *sql.Tx, record *collectionRecord, write bool, expectedOID int64) error {
	if c == nil || tx == nil || record == nil || !validName(record.physical) {
		return ErrInvalidArgument
	}
	mode := "ACCESS SHARE"
	if write {
		mode = "SHARE ROW EXCLUSIVE"
	}
	return c.lockCollectionExpectedOID(ctx, tx, record, mode, expectedOID)
}
func bm25MissingObjectConflict(err error) error {
	var pg *pq.Error
	if errors.Is(err, sql.ErrNoRows) || (errors.As(err, &pg) && pg.Code == "42P01") {
		return fmt.Errorf("%w: BM25 owned object missing", ErrConflict)
	}
	return err
}
func (c *Client) lockBM25CorpusTx(ctx context.Context, tx *sql.Tx, plan bm25CorpusPlan, write bool) error {
	mode := "ACCESS SHARE"
	if write {
		mode = "ACCESS EXCLUSIVE"
	}
	_, err := tx.ExecContext(ctx, "LOCK TABLE "+c.relation(plan.table)+" IN "+mode+" MODE")
	return bm25MissingObjectConflict(err)
}

func (c *Client) ensureBM25CapabilityTx(ctx context.Context, tx *sql.Tx) error {
	var classes, settings int
	query := `SELECT (SELECT count(*) FROM pg_catalog.pg_am a JOIN pg_catalog.pg_opclass o ON o.opcmethod=a.oid JOIN pg_catalog.pg_namespace n ON n.oid=o.opcnamespace WHERE a.amname='bm25' AND n.nspname='pg_catalog' AND o.opcdefault AND o.opcintype='pg_catalog.text'::regtype), (SELECT count(*) FROM pg_catalog.pg_settings WHERE name IN ('bm25_k1','bm25_b','enable_bm25_taat','enable_bm25_global_idf','enable_seqscan'))`
	if err := tx.QueryRowContext(ctx, query).Scan(&classes, &settings); err != nil {
		return err
	}
	if classes != 1 || settings != 5 {
		return fmt.Errorf("%w: native BM25 access method, text opclass or settings unavailable", ErrUnsupported)
	}
	return nil
}

func bm25SettingValues(spec bm25IndexSpec) ([]string, error) {
	if len(spec.BuildParams) != 2 || len(spec.Settings) != 5 {
		return nil, ErrConflict
	}
	expected := map[string]string{"enable_bm25_taat": "on", "enable_bm25_global_idf": "off", "enable_seqscan": "off"}
	for _, key := range []string{"bm25_k1", "bm25_b"} {
		number, present := spec.BuildParams[key]
		upper := 3.0
		if key == "bm25_b" {
			upper = 1
		}
		text := strconv.FormatFloat(number, 'g', -1, 64)
		if _, err := bm25WireNumber(text); !present || err != nil || number < 0 || number > upper {
			return nil, ErrConflict
		}
		expected[key] = text
	}
	if !reflect.DeepEqual(expected, spec.Settings) {
		return nil, ErrConflict
	}
	return []string{expected["bm25_k1"], expected["bm25_b"], "on", "off", "off"}, nil
}

// Restore actual prior transaction/session values, so a caller can run a later
// route in this same transaction. On error, preserve the first error and require
// rollback rather than attempting SQL in a possibly aborted transaction.
func withBM25SettingsTx(ctx context.Context, tx *sql.Tx, spec bm25IndexSpec, run func() error) error {
	keys := []string{"bm25_k1", "bm25_b", "enable_bm25_taat", "enable_bm25_global_idf", "enable_seqscan"}
	if tx == nil || run == nil || len(spec.Settings) != len(keys) {
		return ErrInvalidArgument
	}
	values, err := bm25SettingValues(spec)
	if err != nil {
		return err
	}
	restore, err := beginLocalSettings(ctx, tx, keys, values, true)
	if err != nil {
		return err
	}
	if err := run(); err != nil {
		return err
	}
	return restore()
}

func (c *Client) bm25CorpusStateTx(ctx context.Context, tx *sql.Tx, plan bm25CorpusPlan) (bm25CorpusState, error) {
	state := bm25CorpusState{}
	// In openGauss A compatibility mode, an empty SQL string is NULL.
	// Scan optional catalog text explicitly and let validation check the values.
	var marker sql.NullString
	query := `SELECT c.relname,n.nspname,c.relkind,pg_catalog.obj_description(c.oid,'pg_class'),c.relowner=s.relowner,(SELECT count(*) FROM pg_catalog.pg_constraint k WHERE k.conrelid=c.oid),c.relhasrules,EXISTS(SELECT 1 FROM pg_catalog.pg_trigger tg WHERE tg.tgrelid=c.oid AND NOT tg.tgisinternal) FROM pg_catalog.pg_class c JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace JOIN pg_catalog.pg_class s ON s.relnamespace=n.oid AND s.relname=$3 WHERE n.nspname=$1 AND c.relname=$2`
	err := tx.QueryRowContext(ctx, query, plan.schema, plan.table, plan.source).Scan(&state.Name, &state.Schema, &state.Kind, &marker, &state.OwnerMatches, &state.ConstraintCount, &state.HasRules, &state.HasUserTriggers)
	if err != nil {
		return state, bm25MissingObjectConflict(err)
	}
	state.Marker = marker.String
	query = `SELECT a.attname,tn.nspname,t.typname,a.attnum,a.attnotnull,a.atthasdef,a.attisdropped FROM pg_catalog.pg_attribute a JOIN pg_catalog.pg_class c ON c.oid=a.attrelid JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace LEFT JOIN pg_catalog.pg_type t ON t.oid=a.atttypid LEFT JOIN pg_catalog.pg_namespace tn ON tn.oid=t.typnamespace WHERE n.nspname=$1 AND c.relname=$2 AND a.attnum>0 ORDER BY a.attnum`
	rows, err := tx.QueryContext(ctx, query, plan.schema, plan.table)
	if err != nil {
		return state, err
	}
	for rows.Next() {
		var column bm25CorpusColumn
		var typeSchema, typeName sql.NullString
		if err = rows.Scan(&column.Name, &typeSchema, &typeName, &column.Number, &column.NotNull, &column.HasDefault, &column.Dropped); err != nil {
			_ = rows.Close()
			return state, err
		}
		column.TypeSchema, column.Type = typeSchema.String, typeName.String
		state.Columns = append(state.Columns, column)
	}
	err = rows.Err()
	_ = rows.Close()
	if err != nil {
		return state, err
	}
	query = `SELECT ix.relname,n.nspname,tn.nspname,t.relname,ix.relkind,am.amname,a.attname,ons.nspname,oc.opcname,otn.nspname,ot.typname,pg_catalog.obj_description(ix.oid,'pg_class'),pg_catalog.array_to_string(ix.reloptions,','),i.indisprimary,i.indisunique,i.indisvalid,i.indisready,i.indexprs IS NULL,i.indpred IS NULL,ix.relowner=t.relowner,COALESCE(oc.opcdefault,false),EXISTS(SELECT 1 FROM pg_catalog.pg_constraint k WHERE k.conrelid=t.oid AND k.conindid=ix.oid AND k.contype='p' AND k.conname=$3),i.indnatts FROM pg_catalog.pg_class t JOIN pg_catalog.pg_namespace tn ON tn.oid=t.relnamespace JOIN pg_catalog.pg_index i ON i.indrelid=t.oid JOIN pg_catalog.pg_class ix ON ix.oid=i.indexrelid JOIN pg_catalog.pg_namespace n ON n.oid=ix.relnamespace JOIN pg_catalog.pg_am am ON am.oid=ix.relam LEFT JOIN pg_catalog.pg_attribute a ON a.attrelid=t.oid AND a.attnum=i.indkey[0] AND NOT a.attisdropped LEFT JOIN pg_catalog.pg_opclass oc ON oc.oid=i.indclass[0] AND oc.opcmethod=am.oid LEFT JOIN pg_catalog.pg_namespace ons ON ons.oid=oc.opcnamespace LEFT JOIN pg_catalog.pg_type ot ON ot.oid=oc.opcintype LEFT JOIN pg_catalog.pg_namespace otn ON otn.oid=ot.typnamespace WHERE tn.nspname=$1 AND t.relname=$2`
	rows, err = tx.QueryContext(ctx, query, plan.schema, plan.table, plan.primary)
	if err != nil {
		return state, err
	}
	for rows.Next() {
		var index bm25CorpusIndex
		var field, opClassSchema, opClass, inputTypeSchema, inputType, marker, options sql.NullString
		if err = rows.Scan(&index.Name, &index.Schema, &index.TableSchema, &index.Table, &index.Kind, &index.Method,
			&field, &opClassSchema, &opClass, &inputTypeSchema, &inputType, &marker, &options,
			&index.Primary, &index.Unique, &index.Valid, &index.Ready, &index.NoExpressions, &index.NoPredicate, &index.OwnerMatches, &index.DefaultOpClass, &index.PrimaryConstraint, &index.AttributeCount); err != nil {
			_ = rows.Close()
			return state, err
		}
		index.Field, index.OpClassSchema, index.OpClass = field.String, opClassSchema.String, opClass.String
		index.InputTypeSchema, index.InputType = inputTypeSchema.String, inputType.String
		index.Marker, index.Options = marker.String, options.String
		state.Indexes = append(state.Indexes, index)
	}
	err = rows.Err()
	_ = rows.Close()
	return state, err
}
func (c *Client) validateBM25CorpusPlanTx(ctx context.Context, tx *sql.Tx, plan bm25CorpusPlan) error {
	state, err := c.bm25CorpusStateTx(ctx, tx, plan)
	if err != nil {
		return err
	}
	return validateBM25CorpusState(state, plan)
}

// Read validation holds source ACCESS SHARE and corpus ACCESS SHARE until caller commit.
func (c *Client) validateBM25CorpusTx(ctx context.Context, tx *sql.Tx, record *collectionRecord, function bm25FunctionSpec, def indexDefinition, spec bm25IndexSpec, expectedOID int64) error {
	if c == nil || tx == nil {
		return ErrInvalidArgument
	}
	plan, err := newBM25CorpusPlan(c.schema, record, function, def, spec)
	if err != nil {
		return err
	}
	if err = c.lockBM25SourceTx(ctx, tx, record, false, expectedOID); err != nil {
		return err
	}
	if err = c.lockBM25CorpusTx(ctx, tx, plan, false); err != nil {
		return err
	}
	if err = c.ensureBM25CapabilityTx(ctx, tx); err != nil {
		return err
	}
	return c.validateBM25CorpusPlanTx(ctx, tx, plan)
}
func (c *Client) createBM25CorpusPlanTx(ctx context.Context, tx *sql.Tx, plan bm25CorpusPlan, spec bm25IndexSpec) error {
	var occupied bool
	query := `SELECT EXISTS(SELECT 1 FROM pg_catalog.pg_class c JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace WHERE n.nspname=$1 AND c.relname IN ($2,$3,$4))`
	if err := tx.QueryRowContext(ctx, query, plan.schema, plan.table, plan.index, plan.primary).Scan(&occupied); err != nil {
		return err
	}
	if occupied {
		return fmt.Errorf("%w: BM25 physical name is occupied", ErrConflict)
	}
	if err := c.ensureBM25CapabilityTx(ctx, tx); err != nil {
		return err
	}
	return withBM25SettingsTx(ctx, tx, spec, func() error {
		statements := []string{plan.createTable, "COMMENT ON TABLE " + c.relation(plan.table) + " IS " + pq.QuoteLiteral(plan.tableMarker), plan.populate, plan.createIndex, "COMMENT ON INDEX " + c.relation(plan.index) + " IS " + pq.QuoteLiteral(plan.indexMarker)}
		for _, statement := range statements {
			if _, err := tx.ExecContext(ctx, statement); err != nil {
				return err
			}
		}
		return c.validateBM25CorpusPlanTx(ctx, tx, plan)
	})
}
func (c *Client) createBM25CorpusTx(ctx context.Context, tx *sql.Tx, record *collectionRecord, function bm25FunctionSpec, def indexDefinition, spec bm25IndexSpec, expectedOID int64) error {
	if c == nil || tx == nil {
		return ErrInvalidArgument
	}
	plan, err := newBM25CorpusPlan(c.schema, record, function, def, spec)
	if err != nil {
		return err
	}
	if err = c.lockBM25SourceTx(ctx, tx, record, true, expectedOID); err != nil {
		return err
	}
	return c.createBM25CorpusPlanTx(ctx, tx, plan, spec)
}

// Include the table row type and both SDK-owned indexes: RESTRICT alone is not
// enough on servers which retain an invalid dependent view after a table drop.
const bm25CorpusDependenciesSQL = `WITH target AS (SELECT c.oid,c.reltype FROM pg_catalog.pg_class c JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace WHERE n.nspname=$1 AND c.relname=$2), owned AS (SELECT 'pg_catalog.pg_class'::regclass::oid classid,t.oid objid FROM target t UNION SELECT 'pg_catalog.pg_type'::regclass::oid,t.reltype FROM target t UNION SELECT 'pg_catalog.pg_class'::regclass::oid,i.indexrelid FROM pg_catalog.pg_index i JOIN target t ON i.indrelid=t.oid) SELECT EXISTS(SELECT 1 FROM pg_catalog.pg_depend d JOIN owned o ON d.refclassid=o.classid AND d.refobjid=o.objid WHERE d.deptype='n' AND NOT (d.classid='pg_catalog.pg_constraint'::regclass AND d.objid IN (SELECT k.oid FROM pg_catalog.pg_constraint k JOIN target t ON k.conrelid=t.oid)))`

func (c *Client) dropBM25CorpusPlanTx(ctx context.Context, tx *sql.Tx, plan bm25CorpusPlan) error {
	if err := c.lockBM25CorpusTx(ctx, tx, plan, true); err != nil {
		return err
	}
	if err := c.validateBM25CorpusPlanTx(ctx, tx, plan); err != nil {
		return err
	}
	var dependent bool
	if err := tx.QueryRowContext(ctx, bm25CorpusDependenciesSQL, plan.schema, plan.table).Scan(&dependent); err != nil {
		return err
	}
	if dependent {
		return fmt.Errorf("%w: BM25 corpus has external dependencies", ErrConflict)
	}
	_, err := tx.ExecContext(ctx, plan.dropTable)
	return err
}
func (c *Client) dropBM25CorpusTx(ctx context.Context, tx *sql.Tx, record *collectionRecord, function bm25FunctionSpec, def indexDefinition, spec bm25IndexSpec) error {
	if c == nil || tx == nil {
		return ErrInvalidArgument
	}
	plan, err := newBM25CorpusPlan(c.schema, record, function, def, spec)
	if err != nil {
		return err
	}
	if err = c.lockBM25SourceTx(ctx, tx, record, true, 0); err != nil {
		return err
	}
	return c.dropBM25CorpusPlanTx(ctx, tx, plan)
}

func (c *Client) dropBM25CorpusIfExistsTx(ctx context.Context, tx *sql.Tx, record *collectionRecord, function bm25FunctionSpec, def indexDefinition, spec bm25IndexSpec) error {
	if c == nil || tx == nil {
		return ErrInvalidArgument
	}
	plan, err := newBM25CorpusPlan(c.schema, record, function, def, spec)
	if err != nil {
		return err
	}
	verify := func() (bool, error) {
		return c.inspectMetaTable(ctx, tx, plan.schema, plan.table, plan.tableMarker, "BM25 corpus ownership or structure", false)
	}
	exists, err := verify()
	if err != nil || !exists {
		return err
	}
	if err = c.lockBM25CorpusTx(ctx, tx, plan, true); err != nil {
		return err
	}
	exists, err = verify()
	if err != nil || !exists {
		return err
	}
	var dependent bool
	if err = tx.QueryRowContext(ctx, bm25CorpusDependenciesSQL, plan.schema, plan.table).Scan(&dependent); err != nil {
		return err
	}
	if dependent {
		return fmt.Errorf("%w: BM25 corpus has external dependencies", ErrConflict)
	}
	_, err = tx.ExecContext(ctx, "DROP TABLE IF EXISTS "+c.relation(plan.table)+" RESTRICT")
	return err
}

// The caller already holds the source write lock from lockBM25WriteIfNeededTx.
// Source mutations and rebuilding must share this transaction. Rebuilding feeds
// every live physical row (including duplicate PKs), excluding NULL source text,
// into a new native index; it does not implement or cache BM25 scores in Go.
func (c *Client) refreshLockedBM25CorpusTx(ctx context.Context, tx *sql.Tx, record *collectionRecord, function bm25FunctionSpec, def indexDefinition, spec bm25IndexSpec) error {
	if c == nil || tx == nil {
		return ErrInvalidArgument
	}
	plan, err := newBM25CorpusPlan(c.schema, record, function, def, spec)
	if err != nil {
		return err
	}
	if err = c.dropBM25CorpusPlanTx(ctx, tx, plan); err != nil {
		return err
	}
	return c.createBM25CorpusPlanTx(ctx, tx, plan, spec)
}
