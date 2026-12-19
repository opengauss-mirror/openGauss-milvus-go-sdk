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
	"math"
	"strconv"

	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/client/v3/entity"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
	"google.golang.org/grpc"
	"google.golang.org/protobuf/proto"
)

type AddCollectionFieldOption = official.AddCollectionFieldOption
type DropCollectionFieldOption = official.DropCollectionFieldOption
type AlterCollectionFieldPropertiesOption = official.AlterCollectionFieldPropertiesOption

var (
	NewAddCollectionFieldOption             = official.NewAddCollectionFieldOption
	NewDropCollectionFieldOption            = official.NewDropCollectionFieldOption
	NewDropCollectionFieldByIDOption        = official.NewDropCollectionFieldByIDOption
	NewAlterCollectionFieldPropertiesOption = official.NewAlterCollectionFieldPropertiesOption
)

// AddCollectionField adds an ordinary nullable or defaulted field atomically.
func (c *Client) AddCollectionField(ctx context.Context, option AddCollectionFieldOption, callOptions ...grpc.CallOption) error {
	if err := noCallOptions(callOptions); err != nil {
		return err
	}
	if isNil(option) {
		return ErrInvalidArgument
	}
	req, requestErr := requestAddedField(option)
	if requestErr != nil {
		return requestErr
	}
	if err := onlyFields(req, "collection_name", "schema"); err != nil {
		return err
	}
	if !validName(req.CollectionName) {
		return ErrInvalidArgument
	}
	input := new(schemapb.FieldSchema)
	if err := proto.Unmarshal(req.Schema, input); err != nil {
		return fmt.Errorf("%w: field schema encoding", ErrInvalidArgument)
	}
	field, sqlType, backfill, err := prepareAddedField(input)
	if err != nil {
		return err
	}
	return c.withCollection(ctx, "AddCollectionField", false, req.CollectionName, true, func(tx *sql.Tx, record *collectionRecord) error {
		var err error
		schema, err := c.readFieldSchema(ctx, tx, record)
		if err != nil {
			return err
		}
		for _, existing := range schema.Fields {
			if existing.Name == field.Name {
				return fmt.Errorf("%w: field already exists", ErrConflict)
			}
		}
		schema.Fields = append(schema.Fields, field)
		if err = validateManagedFieldSchema(schema); err != nil {
			return err
		}
		if err = c.lockFieldTable(ctx, tx, record); err != nil {
			return err
		}
		// Existing dynamic values must remain addressable; never silently shadow them.
		if schema.EnableDynamicField {
			var collision bool
			if err = tx.QueryRowContext(ctx, "SELECT EXISTS(SELECT 1 FROM "+c.relation(record.physical)+" WHERE \"_og_dynamic\" ? $1)", field.Name).Scan(&collision); err != nil {
				return err
			}
			if collision {
				return fmt.Errorf("%w: dynamic/static field collision", ErrConflict)
			}
		}
		next, err := c.lockFieldIDCounter(ctx, tx, record, schema)
		if err != nil {
			return err
		}
		field.FieldID = next
		if _, err = tx.ExecContext(ctx, "UPDATE "+c.relation(fieldIDCatalogName)+" SET next_id=$1 WHERE collection_physical=$2", next+1, record.physical); err != nil {
			return err
		}
		column := pq.QuoteIdentifier(field.Name)
		if _, err = tx.ExecContext(ctx, "ALTER TABLE "+c.relation(record.physical)+" ADD COLUMN "+column+" "+sqlType); err != nil {
			return err
		}
		if backfill != nil {
			// No live-row predicate: soft-deleted history also participates in backfill.
			if _, err = tx.ExecContext(ctx, "UPDATE "+c.relation(record.physical)+" SET "+column+"=$1", backfill); err != nil {
				return err
			}
		}
		if !field.Nullable {
			if _, err = tx.ExecContext(ctx, "ALTER TABLE "+c.relation(record.physical)+" ALTER COLUMN "+column+" SET NOT NULL"); err != nil {
				return err
			}
		}
		return c.persistFieldSchema(ctx, tx, record, schema)
	})
}

func prepareAddedField(input *schemapb.FieldSchema) (*schemapb.FieldSchema, string, any, error) {
	if err := onlyFields(input, "name", "description", "is_primary_key", "data_type", "type_params", "autoID", "nullable", "default_value", "element_type"); err != nil {
		return nil, "", nil, err
	}
	for _, kv := range input.TypeParams {
		if err := onlyFields(kv, "key", "value"); err != nil {
			return nil, "", nil, err
		}
	}
	field := proto.Clone(input).(*schemapb.FieldSchema)
	if !validFieldName(field.Name) {
		return nil, "", nil, fmt.Errorf("%w: field name", ErrInvalidArgument)
	}
	if field.IsPrimaryKey || field.AutoID || entity.FieldType(field.DataType).IsVectorType() {
		return nil, "", nil, fmt.Errorf("%w: primary, automatic, or vector field changes", ErrUnsupported)
	}
	sqlType, err := fieldSQL(field)
	if err != nil {
		return nil, "", nil, err
	}
	if field.DefaultValue != nil && len(field.DefaultValue.ProtoReflect().GetUnknown()) > 0 {
		return nil, "", nil, fmt.Errorf("%w: unknown default protobuf fields", ErrUnsupported)
	}
	value, err := defaultValue(entity.NewField().ReadProto(field))
	if err != nil {
		return nil, "", nil, err
	}
	return field, sqlType, value, nil
}

// DropCollectionField protects primary/vector/function fields and SQL dependents.
func (c *Client) DropCollectionField(ctx context.Context, option DropCollectionFieldOption, callOptions ...grpc.CallOption) error {
	if err := noCallOptions(callOptions); err != nil {
		return err
	}
	if isNil(option) {
		return ErrInvalidArgument
	}
	if err := option.Validate(); err != nil {
		return fmt.Errorf("%w: %v", ErrInvalidArgument, err)
	}
	req := option.Request()
	if err := validateDropFieldRequest(req); err != nil {
		return err
	}
	return c.withCollection(ctx, "DropCollectionField", false, req.CollectionName, true, func(tx *sql.Tx, record *collectionRecord) error {
		var err error
		schema, err := c.readFieldSchema(ctx, tx, record)
		if err != nil {
			return err
		}
		field, err := selectDroppedField(schema, req)
		if err != nil {
			return err
		}
		for _, idx := range record.indexes {
			if idx.Field == field.Name {
				return fmt.Errorf("%w: indexed field", ErrConflict)
			}
		}
		if err = c.lockCollectionTable(ctx, tx, record.physical, "ACCESS EXCLUSIVE"); err != nil {
			return err
		}
		var dependent bool
		// openGauss RESTRICT alone can invalidate views or remove their indexes.
		query := "SELECT EXISTS(SELECT 1 FROM pg_catalog.pg_depend d JOIN pg_catalog.pg_class r ON r.oid=d.refobjid JOIN pg_catalog.pg_namespace n ON n.oid=r.relnamespace JOIN pg_catalog.pg_attribute a ON a.attrelid=r.oid AND a.attnum=d.refobjsubid WHERE d.refclassid='pg_catalog.pg_class'::regclass AND n.nspname=$1 AND r.relname=$2 AND a.attname=$3 AND NOT a.attisdropped)"
		if err = tx.QueryRowContext(ctx, query, c.schema, record.physical, field.Name).Scan(&dependent); err != nil {
			return err
		}
		if dependent {
			return fmt.Errorf("%w: field has SQL dependents", ErrConflict)
		}
		// Seed before deletion so the highest allocated ID cannot be reused.
		if _, err = c.lockFieldIDCounter(ctx, tx, record, schema); err != nil {
			return err
		}
		fields := make([]*schemapb.FieldSchema, 0, len(schema.Fields)-1)
		for _, existing := range schema.Fields {
			if existing.FieldID != field.FieldID {
				fields = append(fields, existing)
			}
		}
		schema.Fields = fields
		if err = validateManagedFieldSchema(schema); err != nil {
			return err
		}
		if _, err = tx.ExecContext(ctx, "ALTER TABLE "+c.relation(record.physical)+" DROP COLUMN "+pq.QuoteIdentifier(field.Name)+" RESTRICT"); err != nil {
			return err
		}
		return c.persistFieldSchema(ctx, tx, record, schema)
	})
}

func validateDropFieldRequest(req *milvuspb.AlterCollectionSchemaRequest) error {
	if err := onlyFields(req, "collection_name", "action"); err != nil {
		return err
	}
	if !validName(req.CollectionName) {
		return ErrInvalidArgument
	}
	if err := onlyFields(req.Action, "drop_request"); err != nil {
		return err
	}
	drop := req.Action.GetDropRequest()
	if err := onlyFields(drop, "field_name", "field_id"); err != nil {
		return err
	}
	switch id := drop.Identifier.(type) {
	case *milvuspb.AlterCollectionSchemaRequest_DropRequest_FieldName:
		if !validFieldReference(id.FieldName) {
			return ErrInvalidArgument
		}
	case *milvuspb.AlterCollectionSchemaRequest_DropRequest_FieldId:
		if id.FieldId <= 0 {
			return ErrInvalidArgument
		}
	default:
		return fmt.Errorf("%w: field selector", ErrUnsupported)
	}
	return nil
}

func selectDroppedField(schema *schemapb.CollectionSchema, req *milvuspb.AlterCollectionSchemaRequest) (*schemapb.FieldSchema, error) {
	if err := validateDropFieldRequest(req); err != nil {
		return nil, err
	}
	drop := req.Action.GetDropRequest()
	for _, field := range schema.Fields {
		if (drop.GetFieldName() == "" || field.Name != drop.GetFieldName()) && (drop.GetFieldId() == 0 || field.FieldID != drop.GetFieldId()) {
			continue
		}
		if field.IsPrimaryKey || field.AutoID || entity.FieldType(field.DataType).IsVectorType() {
			return nil, fmt.Errorf("%w: primary, automatic, or vector field changes", ErrUnsupported)
		}
		if functionReferencesField(schema, field) {
			return nil, fmt.Errorf("%w: function references field", ErrConflict)
		}
		return field, nil
	}
	return nil, fmt.Errorf("%w: field", ErrNotFound)
}

// AlterCollectionFieldProperty supports strict VARCHAR max_length expansion.
func (c *Client) AlterCollectionFieldProperty(ctx context.Context, option AlterCollectionFieldPropertiesOption, callOptions ...grpc.CallOption) error {
	if err := noCallOptions(callOptions); err != nil {
		return err
	}
	if isNil(option) {
		return ErrInvalidArgument
	}
	req := option.Request()
	if err := validateFieldExpansionRequest(req); err != nil {
		return err
	}
	return c.withCollection(ctx, "AlterCollectionFieldProperty", false, req.CollectionName, true, func(tx *sql.Tx, record *collectionRecord) error {
		var err error
		schema, err := c.readFieldSchema(ctx, tx, record)
		if err != nil {
			return err
		}
		next, err := expandedFieldSchema(schema, req)
		if err != nil {
			return err
		}
		if err = c.lockFieldTable(ctx, tx, record); err != nil {
			return err
		}
		return c.persistFieldSchema(ctx, tx, record, next)
	})
}

func validateFieldExpansionRequest(req *milvuspb.AlterCollectionFieldRequest) error {
	if err := onlyFields(req, "collection_name", "field_name", "properties"); err != nil {
		return err
	}
	if !validName(req.CollectionName) || !validFieldReference(req.FieldName) {
		return ErrInvalidArgument
	}
	if len(req.Properties) == 0 {
		return fmt.Errorf("%w: max_length property required", ErrInvalidArgument)
	}
	seen := false
	for _, kv := range req.Properties {
		if err := onlyFields(kv, "key", "value"); err != nil {
			return err
		}
		if kv.Key != "max_length" {
			return fmt.Errorf("%w: field property %s", ErrUnsupported, kv.Key)
		}
		if seen {
			return fmt.Errorf("%w: duplicate max_length", ErrInvalidArgument)
		}
		seen = true
		n, err := strconv.Atoi(kv.Value)
		if err != nil || n < 1 || n > 65535 {
			return fmt.Errorf("%w: max_length", ErrInvalidArgument)
		}
	}
	return nil
}

func expandedFieldSchema(schema *schemapb.CollectionSchema, req *milvuspb.AlterCollectionFieldRequest) (*schemapb.CollectionSchema, error) {
	if err := validateFieldExpansionRequest(req); err != nil {
		return nil, err
	}
	next := proto.Clone(schema).(*schemapb.CollectionSchema)
	for _, field := range next.Fields {
		if field.Name != req.FieldName {
			continue
		}
		if field.IsPrimaryKey || field.AutoID || field.DataType != schemapb.DataType_VarChar {
			return nil, fmt.Errorf("%w: only ordinary VARCHAR expansion", ErrUnsupported)
		}
		if functionReferencesField(schema, field) {
			return nil, fmt.Errorf("%w: function references field", ErrConflict)
		}
		for _, kv := range field.TypeParams {
			if kv.Key == "max_length" {
				old, err := strconv.Atoi(kv.Value)
				if err != nil {
					return nil, err
				}
				n, _ := strconv.Atoi(req.Properties[0].Value)
				if n <= old {
					return nil, fmt.Errorf("%w: max_length must increase", ErrInvalidArgument)
				}
				kv.Value = req.Properties[0].Value
				if err = validateManagedFieldSchema(next); err != nil {
					return nil, err
				}
				return next, nil
			}
		}
		return nil, fmt.Errorf("%w: missing stored max_length", ErrConflict)
	}
	return nil, fmt.Errorf("%w: field", ErrNotFound)
}

func validateManagedFieldSchema(schema *schemapb.CollectionSchema) error {
	check := proto.Clone(schema).(*schemapb.CollectionSchema)
	for _, field := range check.Fields {
		field.FieldID = 0
	}
	// Stored identities were checked while resolving the collection. Validate
	// the proposed shape as a creation request without changing those identities.
	for _, function := range check.Functions {
		function.InputFieldIds = nil
		function.OutputFieldIds = nil
	}
	_, _, err := validateSchemaWithFieldRule(check, validFieldReference)
	return err
}

func (c *Client) readFieldSchema(ctx context.Context, tx *sql.Tx, record *collectionRecord) (*schemapb.CollectionSchema, error) {
	var data []byte
	if err := tx.QueryRowContext(ctx, "SELECT schema_data FROM "+c.relation(catalogName)+" WHERE physical_name=$1", record.physical).Scan(&data); err != nil {
		return nil, err
	}
	schema := new(schemapb.CollectionSchema)
	if err := proto.Unmarshal(data, schema); err != nil {
		return nil, err
	}
	return schema, nil
}

func (c *Client) persistFieldSchema(ctx context.Context, tx *sql.Tx, record *collectionRecord, schema *schemapb.CollectionSchema) error {
	data, err := proto.Marshal(schema)
	if err != nil {
		return err
	}
	_, err = tx.ExecContext(ctx, "UPDATE "+c.relation(catalogName)+" SET schema_data=$1 WHERE physical_name=$2", data, record.physical)
	return err
}

func (c *Client) lockFieldTable(ctx context.Context, tx *sql.Tx, record *collectionRecord) error {
	return c.lockCollectionTable(ctx, tx, record.physical, "ACCESS EXCLUSIVE")
}

// This transaction-owned counter survives removal of the highest field ID.
func (c *Client) lockFieldIDCounter(ctx context.Context, tx *sql.Tx, record *collectionRecord, schema *schemapb.CollectionSchema) (int64, error) {
	if _, err := tx.ExecContext(ctx, "SELECT pg_catalog.pg_advisory_xact_lock(1330072910,pg_catalog.hashtext($1))", c.schema); err != nil {
		return 0, err
	}
	ddl := "CREATE TABLE " + c.relation(fieldIDCatalogName) + " (collection_physical TEXT PRIMARY KEY REFERENCES " + c.relation(catalogName) + " (physical_name) ON DELETE CASCADE,next_id BIGINT NOT NULL)"
	if _, err := c.ensureMetaTableTx(ctx, tx, c.schema, fieldIDCatalogName, fieldIDCatalogMarker, "field ID catalog ownership marker mismatch", ddl, false); err != nil {
		return 0, err
	}
	max := int64(99)
	for _, field := range schema.Fields {
		if field.FieldID > max {
			max = field.FieldID
		}
	}
	if max >= math.MaxInt64-1 {
		return 0, fmt.Errorf("%w: field ID exhausted", ErrConflict)
	}
	var exists bool
	if err := tx.QueryRowContext(ctx, "SELECT EXISTS(SELECT 1 FROM "+c.relation(fieldIDCatalogName)+" WHERE collection_physical=$1)", record.physical).Scan(&exists); err != nil {
		return 0, err
	}
	if !exists {
		if _, err := tx.ExecContext(ctx, "INSERT INTO "+c.relation(fieldIDCatalogName)+" (collection_physical,next_id) VALUES ($1,$2)", record.physical, max+1); err != nil {
			return 0, err
		}
	}
	var next int64
	if err := tx.QueryRowContext(ctx, "SELECT next_id FROM "+c.relation(fieldIDCatalogName)+" WHERE collection_physical=$1 FOR UPDATE", record.physical).Scan(&next); err != nil {
		return 0, err
	}
	if next <= max || next >= math.MaxInt64 {
		return 0, fmt.Errorf("%w: invalid field ID counter", ErrConflict)
	}
	return next, nil
}

func functionReferencesField(schema *schemapb.CollectionSchema, field *schemapb.FieldSchema) bool {
	for _, fn := range schema.Functions {
		for _, name := range fn.InputFieldNames {
			if name == field.Name {
				return true
			}
		}
		for _, name := range fn.OutputFieldNames {
			if name == field.Name {
				return true
			}
		}
		for _, id := range fn.InputFieldIds {
			if id == field.FieldID {
				return true
			}
		}
		for _, id := range fn.OutputFieldIds {
			if id == field.FieldID {
				return true
			}
		}
	}
	return false
}

// The official builder dereferences a nil Field while constructing its request.
// Limit recovery to that public option boundary; transaction panics still propagate.
func requestAddedField(option AddCollectionFieldOption) (request *milvuspb.AddCollectionFieldRequest, err error) {
	defer func() {
		if recover() != nil {
			request = nil
			err = fmt.Errorf("%w: invalid add field option", ErrInvalidArgument)
		}
	}()
	return option.Request(), nil
}
