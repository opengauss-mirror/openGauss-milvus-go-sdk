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
	"sort"
	"strconv"
	"strings"

	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
	"github.com/milvus-io/milvus/client/v3/entity"
)

func physicalIndexMarker(table string, fieldID int64) string {
	return fmt.Sprintf("og_milvus:v1:ann:%s:%d", strings.TrimPrefix(table, "_og_data_"), fieldID)
}

func isANNRequestType(kind string) bool {
	return kind == "HNSW" || kind == "IVF_FLAT" || kind == "BIN_IVF_FLAT" || kind == "AUTOINDEX"
}
func physicalANNIndexName(table, logical string, fieldID int64) string {
	digest := sha256.Sum256([]byte(table + "\x00" + strconv.FormatInt(fieldID, 10) + "\x00" + logical))
	return "_og_idx_" + hex.EncodeToString(digest[:20])
}
func canonicalANNBuildParams(params map[string]int) string {
	if params == nil {
		params = map[string]int{}
	}
	data, _ := json.Marshal(params)
	return string(data)
}
func newANNIndexDefinition(field *entity.Field, table, name string, params map[string]string) (indexDefinition, annIndexSpec, error) {
	zero := indexDefinition{}
	if !validPhysicalName(table) || !validFieldReference(name) {
		return zero, annIndexSpec{}, ErrInvalidArgument
	}
	spec, err := parseANNIndexSpec(field, params)
	if err != nil {
		return zero, annIndexSpec{}, err
	}
	definition := indexDefinition{Name: name, Field: field.Name, Type: spec.RequestedType, Metric: spec.Metric, Execution: spec.ExecutionType, BuildParams: canonicalANNBuildParams(spec.BuildParams)}
	if spec.Physical {
		definition.Physical = physicalANNIndexName(table, name, field.ID)
	}
	return definition, spec, nil
}

// AUTO 的描述可显示解析后的默认值，但不能把这些值作为显式 AUTO 请求重放。
// 从请求类型重建并严格核对规范化元数据；Physical 身份由目录验证单独确认。
func storedANNIndexSpec(field *entity.Field, definition indexDefinition) (annIndexSpec, error) {
	bad := func() (annIndexSpec, error) {
		return annIndexSpec{}, fmt.Errorf("%w: stored ANN definition", ErrConflict)
	}
	if field == nil || !validFieldReference(definition.Name) || definition.Field != field.Name || !isANNRequestType(definition.Type) {
		return bad()
	}
	var build map[string]int
	if err := json.Unmarshal([]byte(definition.BuildParams), &build); err != nil || build == nil || canonicalANNBuildParams(build) != definition.BuildParams {
		return bad()
	}
	params := map[string]string{"index_type": definition.Type, "metric_type": definition.Metric}
	if definition.Type == "AUTOINDEX" && definition.Execution != "SPARSE_EXACT" {
		// Resolve persisted parameters as the recorded physical algorithm.
		// Creation defaults must not override a peer's effective settings.
		switch definition.Execution {
		case "HNSW", "IVF_FLAT", "BIN_IVF_FLAT":
			params["index_type"] = definition.Execution
		default:
			return bad()
		}
	}
	if params["index_type"] != "AUTOINDEX" {
		for key, value := range build {
			params[key] = strconv.Itoa(value)
		}
	}
	spec, err := parseANNIndexSpec(field, params)
	if err != nil || spec.ExecutionType != definition.Execution || canonicalANNBuildParams(spec.BuildParams) != definition.BuildParams {
		return bad()
	}
	spec.RequestedType = definition.Type
	return spec, nil
}

// 在路由选择前验证完整定义，禁止篡改 Type 后保留 ANN 元数据并静默退回扫描。
func resolveStoredIndex(field *entity.Field, definition indexDefinition) (annIndexSpec, error) {
	conflict := fmt.Errorf("%w: search index definition", ErrConflict)
	if field == nil || !validFieldReference(field.Name) || definition.Field != field.Name || !validFieldReference(definition.Name) {
		return annIndexSpec{}, conflict
	}
	if isANNRequestType(definition.Type) {
		spec, err := storedANNIndexSpec(field, definition)
		if err != nil {
			return annIndexSpec{}, err
		}
		if (definition.Physical != "") != spec.Physical {
			return annIndexSpec{}, conflict
		}
		return spec, nil
	}
	if definition.Physical != "" || definition.BuildParams != "" {
		return annIndexSpec{}, conflict
	}
	dense := isDenseVectorType(field.DataType) && definition.Type == "FLAT" && definition.Execution == "" && (definition.Metric == "L2" || definition.Metric == "IP" || definition.Metric == "COSINE")
	binary := field.DataType == entity.FieldTypeBinaryVector && definition.Type == "BIN_FLAT" && definition.Execution == "" && (definition.Metric == "HAMMING" || definition.Metric == "JACCARD")
	sparse := field.DataType == entity.FieldTypeSparseVector && (definition.Type == "SPARSE_INVERTED_INDEX" || definition.Type == "SPARSE_WAND") && definition.Execution == "SPARSE_EXACT" && definition.Metric == "IP"
	if !dense && !binary && !sparse {
		return annIndexSpec{}, conflict
	}
	return annIndexSpec{}, nil
}

func validatePhysicalSQLSpec(spec annIndexSpec) error {
	invalid := fmt.Errorf("%w: physical ANN SQL specification", ErrConflict)
	if !spec.Physical {
		return invalid
	}
	dense := isDenseVectorType(spec.FieldType)
	expectedClass := map[string]string{"L2": "vector_l2_ops", "IP": "vector_ip_ops", "COSINE": "vector_cosine_ops"}[spec.Metric]
	if dense {
		if spec.halfExpression() {
			expectedClass = strings.Replace(expectedClass, "vector_", "halfvec_", 1)
		}
		if expectedClass == "" || spec.SQLOpClass != expectedClass {
			return invalid
		}
	} else if spec.FieldType != entity.FieldTypeBinaryVector || spec.Metric != "HAMMING" || spec.SQLOpClass != "bit_hamming_ops" {
		return invalid
	}
	if spec.SQLMethod == "hnsw" {
		if !dense || spec.ExecutionType != "HNSW" || len(spec.SQLParams) != 2 {
			return invalid
		}
		degree, ok := spec.SQLParams["m"]
		if !ok || degree < 2 || degree > 100 {
			return invalid
		}
		budget, ok := spec.SQLParams["ef_construction"]
		if !ok || budget < 2*degree || budget > 1000 {
			return invalid
		}
	} else if spec.SQLMethod == "ivfflat" {
		if (dense && spec.ExecutionType != "IVF_FLAT") || (!dense && spec.ExecutionType != "BIN_IVF_FLAT") || len(spec.SQLParams) != 1 {
			return invalid
		}
		lists, ok := spec.SQLParams["lists"]
		if !ok || lists < 1 || lists > 32768 {
			return invalid
		}
	} else {
		return invalid
	}
	return nil
}
func physicalIndexCreateSQL(schema, table, field, name string, spec annIndexSpec) (string, error) {
	if err := validatePhysicalSQLSpec(spec); err != nil {
		return "", err
	}
	if !validPhysicalName(table) || !validFieldReference(field) || !validPhysicalName(name) || schema == "" || strings.ContainsRune(schema, 0) {
		return "", fmt.Errorf("%w: physical ANN SQL identity", ErrConflict)
	}
	keys := make([]string, 0, len(spec.SQLParams))
	for key := range spec.SQLParams {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	settings := make([]string, len(keys))
	for i, key := range keys {
		settings[i] = key + "=" + strconv.Itoa(spec.SQLParams[key])
	}
	target := pq.QuoteIdentifier(field)
	if spec.halfExpression() {
		target = "(" + target + spec.halfCast() + ")"
	}
	return "CREATE INDEX " + pq.QuoteIdentifier(name) + " ON " + schemaRelation(schema, table) + " USING " + pq.QuoteIdentifier(spec.SQLMethod) + " (" + target + " " + schemaRelation("pg_catalog", spec.SQLOpClass) + ") WITH (" + strings.Join(settings, ",") + ")", nil
}

type physicalIndexState struct {
	Name, Schema, TableSchema, Table, Field, Method, OpClassSchema, OpClass string
	Valid, Ready, Unique, NoExpressions, NoPredicate, OwnerMatches          bool
	AttributeCount                                                          int
	IndexKind, TableKind, Options, Marker                                   string
}

func physicalRelOptions(text string) (map[string]int, error) {
	result := map[string]int{}
	if text == "" {
		return result, nil
	}
	for _, item := range strings.Split(text, ",") {
		key, value, ok := strings.Cut(item, "=")
		if !ok || (key != "m" && key != "ef_construction" && key != "lists") {
			return nil, ErrConflict
		}
		if _, exists := result[key]; exists {
			return nil, ErrConflict
		}
		n, err := annInteger(value, key, 1, 1000000, true)
		if err != nil {
			return nil, ErrConflict
		}
		result[key] = n
	}
	return result, nil
}
func validatePhysicalIndexState(state physicalIndexState, schema, table string, definition indexDefinition, spec annIndexSpec) error {
	conflict := fmt.Errorf("%w: physical ANN index ownership or definition mismatch", ErrConflict)
	if err := validatePhysicalSQLSpec(spec); err != nil {
		return err
	}
	expectedField := fieldIDColumn(spec.FieldID)
	if spec.halfExpression() {
		expectedField = fmt.Sprintf("(%s)::halfvec(%d)", expectedField, spec.Dimension)
	}
	if definition.Physical != physicalANNIndexName(table, definition.Name, spec.FieldID) || state.Name != definition.Physical || state.Schema != schema || state.TableSchema != schema || state.Table != table || state.Field != expectedField || state.Method != spec.SQLMethod || state.OpClassSchema != "pg_catalog" || state.OpClass != spec.SQLOpClass || !state.Valid || !state.Ready || state.Unique || state.NoExpressions == spec.halfExpression() || !state.NoPredicate || !state.OwnerMatches || state.AttributeCount != 1 || state.IndexKind != "i" || state.TableKind != "r" || state.Marker != physicalIndexMarker(table, spec.FieldID) {
		return conflict
	}
	options, err := physicalRelOptions(state.Options)
	if err != nil || !reflect.DeepEqual(options, spec.SQLParams) {
		return conflict
	}
	return nil
}
func (c *Client) ensurePhysicalIndexCapability(ctx context.Context, tx *sql.Tx, spec annIndexSpec) error {
	if err := validatePhysicalSQLSpec(spec); err != nil {
		return err
	}
	inputType := "vector"
	if spec.halfExpression() {
		inputType = "halfvec"
	}
	if spec.FieldType == entity.FieldTypeBinaryVector {
		inputType = "bit"
	}
	var available bool
	query := `SELECT EXISTS(SELECT 1 FROM pg_catalog.pg_am a JOIN pg_catalog.pg_opclass o ON o.opcmethod=a.oid JOIN pg_catalog.pg_namespace n ON n.oid=o.opcnamespace JOIN pg_catalog.pg_type t ON t.oid=o.opcintype JOIN pg_catalog.pg_namespace tn ON tn.oid=t.typnamespace WHERE a.amname=$1 AND n.nspname='pg_catalog' AND o.opcname=$2 AND tn.nspname='pg_catalog' AND t.typname=$3)`
	if err := tx.QueryRowContext(ctx, query, spec.SQLMethod, spec.SQLOpClass, inputType).Scan(&available); err != nil {
		return err
	}
	if !available {
		return fmt.Errorf("%w: requested ANN access method or operator class is unavailable", ErrUnsupported)
	}
	return nil
}

// 调用者先持有物理表 fence；Search 用 ACCESS SHARE，Create/Drop 用 ACCESS EXCLUSIVE。
const physicalIndexStateQuery = `SELECT ix.relname,ns.nspname,tn.nspname,t.relname,COALESCE(a.attname::text,pg_catalog.pg_get_expr(i.indexprs,i.indrelid)),COALESCE(am.amname,''),COALESCE(ons.nspname,''),COALESCE(oc.opcname,''),i.indisvalid,i.indisready,i.indisunique,i.indexprs IS NULL,i.indpred IS NULL,ix.relowner=t.relowner,i.indnatts,ix.relkind,t.relkind,pg_catalog.array_to_string(ix.reloptions,','),pg_catalog.obj_description(ix.oid,'pg_class') FROM pg_catalog.pg_class ix JOIN pg_catalog.pg_namespace ns ON ns.oid=ix.relnamespace JOIN pg_catalog.pg_index i ON i.indexrelid=ix.oid JOIN pg_catalog.pg_class t ON t.oid=i.indrelid JOIN pg_catalog.pg_namespace tn ON tn.oid=t.relnamespace LEFT JOIN pg_catalog.pg_am am ON am.oid=ix.relam LEFT JOIN pg_catalog.pg_attribute a ON a.attrelid=t.oid AND a.attnum=i.indkey[0] AND NOT a.attisdropped LEFT JOIN pg_catalog.pg_opclass oc ON oc.oid=i.indclass[0] AND oc.opcmethod=am.oid LEFT JOIN pg_catalog.pg_namespace ons ON ons.oid=oc.opcnamespace`

func scanPhysicalIndexState(row interface{ Scan(...any) error }) (physicalIndexState, error) {
	var state physicalIndexState
	var fieldName, method, opClassSchema, opClass, options, marker sql.NullString
	err := row.Scan(&state.Name, &state.Schema, &state.TableSchema, &state.Table, &fieldName, &method, &opClassSchema, &opClass, &state.Valid, &state.Ready, &state.Unique, &state.NoExpressions, &state.NoPredicate, &state.OwnerMatches, &state.AttributeCount, &state.IndexKind, &state.TableKind, &options, &marker)
	state.Field, state.Options, state.Marker = fieldName.String, options.String, marker.String
	state.Method, state.OpClassSchema, state.OpClass = method.String, opClassSchema.String, opClass.String
	return state, err
}

func (c *Client) validatePhysicalIndex(ctx context.Context, tx *sql.Tx, record *collectionRecord, definition indexDefinition, spec annIndexSpec) error {
	// The caller resolves the definition once; server observations remain fresh.
	if !spec.Physical || definition.Physical != physicalANNIndexName(record.physical, definition.Name, spec.FieldID) {
		return fmt.Errorf("%w: physical ANN metadata identity", ErrConflict)
	}
	if err := c.ensurePhysicalIndexCapability(ctx, tx, spec); err != nil {
		return err
	}
	state, err := scanPhysicalIndexState(tx.QueryRowContext(ctx, physicalIndexStateQuery+" WHERE ns.nspname=$1 AND ix.relname=$2", c.schema, definition.Physical))
	if errors.Is(err, sql.ErrNoRows) {
		return fmt.Errorf("%w: physical ANN index is missing or no longer matches", ErrConflict)
	}
	if err != nil {
		return err
	}
	return validatePhysicalIndexState(state, c.schema, record.physical, definition, spec)
}

func (c *Client) physicalNameOccupied(ctx context.Context, tx *sql.Tx, name string) (bool, error) {
	var exists bool
	err := tx.QueryRowContext(ctx, "SELECT EXISTS(SELECT 1 FROM pg_catalog.pg_class r JOIN pg_catalog.pg_namespace n ON n.oid=r.relnamespace WHERE n.nspname=$1 AND r.relname=$2)", c.schema, name).Scan(&exists)
	return exists, err
}

// The caller holds the verified source table's ACCESS EXCLUSIVE lock.
func (c *Client) createLockedPhysicalIndex(ctx context.Context, tx *sql.Tx, record *collectionRecord, definition indexDefinition, spec annIndexSpec) error {
	if definition.Physical != physicalANNIndexName(record.physical, definition.Name, spec.FieldID) {
		return fmt.Errorf("%w: physical ANN metadata identity", ErrConflict)
	}
	if err := c.ensurePhysicalIndexCapability(ctx, tx, spec); err != nil {
		return err
	}
	exists, err := c.physicalNameOccupied(ctx, tx, definition.Physical)
	if err != nil {
		return err
	}
	if exists {
		return fmt.Errorf("%w: physical ANN name already belongs to an object", ErrConflict)
	}
	query, err := physicalIndexCreateSQL(c.schema, record.physical, fieldIDColumn(spec.FieldID), definition.Physical, spec)
	if err != nil {
		return err
	}
	if _, err = tx.ExecContext(ctx, query); err != nil {
		return err
	}
	if _, err = tx.ExecContext(ctx, "COMMENT ON INDEX "+c.relation(definition.Physical)+" IS '"+physicalIndexMarker(record.physical, spec.FieldID)+"'"); err != nil {
		return err
	}
	return c.validatePhysicalIndex(ctx, tx, record, definition, spec)
}
func (c *Client) dropIndexDefinition(ctx context.Context, tx *sql.Tx, record *collectionRecord, definition indexDefinition) error {
	spec, err := resolveStoredIndex(schemaField(record.collection.Schema, definition.Field), definition)
	if err != nil {
		return err
	}
	if !spec.Physical {
		return nil
	}
	if definition.Physical != physicalANNIndexName(record.physical, definition.Name, spec.FieldID) {
		return fmt.Errorf("%w: physical ANN metadata identity", ErrConflict)
	}
	if err = c.lockCollectionTable(ctx, tx, record.physical, "ACCESS EXCLUSIVE"); err != nil {
		return err
	}
	if err = c.validatePhysicalIndex(ctx, tx, record, definition, spec); err != nil {
		return err
	}
	_, err = tx.ExecContext(ctx, "DROP INDEX "+c.relation(definition.Physical)+" RESTRICT")
	return err
}
