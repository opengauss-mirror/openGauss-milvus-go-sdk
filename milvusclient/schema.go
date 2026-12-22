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
	"fmt"
	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/client/v3/entity"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/reflect/protoreflect"
	"strconv"
	"strings"
)

const maxRequestFields = 64

func validateSchema(p *schemapb.CollectionSchema) (*entity.Schema, []string, error) {
	if len(p.GetFields()) > maxRequestFields {
		return nil, nil, fmt.Errorf("%w: at most %d fields", ErrInvalidArgument, maxRequestFields)
	}
	for _, field := range p.GetFields() {
		if value := field.GetDefaultValue(); value != nil && len(value.ProtoReflect().GetUnknown()) != 0 {
			return nil, nil, fmt.Errorf("%w: unknown default value fields", ErrUnsupported)
		}
	}
	return validateSchemaWithFieldRule(p, validFieldName)
}

func validateSchemaWithFieldRule(p *schemapb.CollectionSchema, validField func(string) bool) (*entity.Schema, []string, error) {
	if err := onlyFields(p, "name", "description", "fields", "autoID", "enable_dynamic_field", "functions"); err != nil {
		return nil, nil, err
	}
	var bm25 bm25FunctionSpec
	if len(p.Functions) > 0 {
		var err error
		p, bm25, err = normalizeBM25SchemaWithFieldRule(p, false, validField)
		if err != nil {
			return nil, nil, err
		}
	}
	columns := []string{
		`"_og_row_id" BIGSERIAL PRIMARY KEY`,
		`"_og_deleted" BOOLEAN NOT NULL DEFAULT FALSE`,
		`"_og_partition" TEXT NOT NULL DEFAULT '_default'`,
		`"_og_dynamic" JSONB NOT NULL DEFAULT '{}'::jsonb`,
	}
	seen := map[string]bool{}
	primary, vectors := 0, 0
	for i, field := range p.Fields {
		allowed := []protoreflect.Name{"name", "description", "is_primary_key", "data_type", "type_params", "autoID", "nullable", "default_value", "element_type"}
		if bm25.Name != "" {
			allowed = append(allowed, "is_function_output")
		}
		if err := onlyFields(field, allowed...); err != nil {
			return nil, nil, err
		}
		if !validField(field.Name) || strings.HasPrefix(field.Name, "_og_") || seen[field.Name] {
			return nil, nil, fmt.Errorf("%w: field name", ErrInvalidArgument)
		}
		seen[field.Name] = true
		if field.AutoID && !field.IsPrimaryKey {
			return nil, nil, fmt.Errorf("%w: AutoID requires primary key", ErrInvalidArgument)
		}
		if field.IsPrimaryKey {
			primary++
			if field.DataType != schemapb.DataType_Int64 && field.DataType != schemapb.DataType_VarChar {
				return nil, nil, fmt.Errorf("%w: primary key type", ErrInvalidArgument)
			}
			if field.Nullable || field.DefaultValue != nil {
				return nil, nil, fmt.Errorf("%w: primary key cannot be nullable or defaulted", ErrInvalidArgument)
			}
		}
		if entity.FieldType(field.DataType).IsVectorType() {
			vectors++
			if field.DefaultValue != nil {
				return nil, nil, fmt.Errorf("%w: vector default value", ErrInvalidArgument)
			}
			if field.DataType == schemapb.DataType_FloatVector && field.Nullable {
				return nil, nil, fmt.Errorf("%w: nullable vector", ErrUnsupported)
			}
		}
		if bm25.Name != "" && field.Name == bm25.OutputField {
			if len(field.TypeParams) != 0 {
				return nil, nil, fmt.Errorf("%w: generated BM25 output parameters", ErrUnsupported)
			}
			// Generated output is metadata only. Its index owns a native text
			// corpus; no writable sparse column or artificial token IDs exist.
			continue
		}
		if field.DataType == schemapb.DataType_SparseFloatVector {
			hasCapacity := false
			for _, param := range field.TypeParams {
				if param != nil && param.Key == "dim" {
					hasCapacity = true
				}
			}
			if !hasCapacity {
				// 只在创建边界补入并持久化后端固定容量；读取缺失元数据时不猜默认值。
				field.TypeParams = append(field.TypeParams, &commonpb.KeyValuePair{Key: "dim", Value: "1000000000"})
			}
		}
		sqlType, err := storageFieldSQL(field, bm25.Name != "")
		if err != nil {
			return nil, nil, err
		}
		f := entity.NewField().ReadProto(field)
		if f.DefaultValue != nil {
			if _, err = defaultValue(f); err != nil {
				return nil, nil, err
			}
		}
		name := fieldIDColumn(int64(100 + i))
		if field.DataType == schemapb.DataType_SparseFloatVector {
			logical := pq.QuoteIdentifier(name) + " JSONB"
			if !field.Nullable {
				logical += " NOT NULL"
			}
			columns = append(columns, logical)
			name += "_sparse"
		}
		column := pq.QuoteIdentifier(name) + " " + sqlType
		if !field.Nullable {
			column += " NOT NULL"
		}
		columns = append(columns, column)
	}
	if primary != 1 || vectors == 0 {
		return nil, nil, fmt.Errorf("%w: one primary key and at least one vector required", ErrInvalidArgument)
	}
	for _, field := range p.Fields {
		if field.IsPrimaryKey {
			if p.AutoID {
				field.AutoID = true
			} else if field.AutoID {
				p.AutoID = true
			}
		}
	}
	return entity.NewSchema().ReadProto(p), columns, nil
}
func storageFieldSQL(field *schemapb.FieldSchema, bm25 bool) (string, error) {
	if !bm25 {
		return fieldSQL(field)
	}
	sqlField := proto.Clone(field).(*schemapb.FieldSchema)
	sqlField.TypeParams = nil
	for _, pair := range field.TypeParams {
		if pair.Key != "enable_analyzer" {
			sqlField.TypeParams = append(sqlField.TypeParams, pair)
		}
	}
	return fieldSQL(sqlField)
}

func fieldSQL(field *schemapb.FieldSchema) (string, error) {
	params, err := requestKeyValues(field.TypeParams)
	if err != nil {
		return "", err
	}
	allowed := map[string]bool{}
	sqlType := ""
	positive := func(key string, max int) (int, error) {
		n, err := strconv.Atoi(params[key])
		if err != nil || n < 1 || n > max {
			return 0, fmt.Errorf("%w: %s", ErrInvalidArgument, key)
		}
		allowed[key] = true
		return n, nil
	}
	switch field.DataType {
	case schemapb.DataType_Bool:
		sqlType = "BOOLEAN"
	case schemapb.DataType_Int8, schemapb.DataType_Int16:
		sqlType = "SMALLINT"
	case schemapb.DataType_Int32:
		sqlType = "INTEGER"
	case schemapb.DataType_Int64:
		sqlType = "BIGINT"
	case schemapb.DataType_Float:
		sqlType = "REAL"
	case schemapb.DataType_Double:
		sqlType = "DOUBLE PRECISION"
	case schemapb.DataType_VarChar:
		if _, err := positive("max_length", 65535); err != nil {
			return "", err
		}
		sqlType = "TEXT"
	case schemapb.DataType_FloatVector:
		n, err := positive("dim", 16000)
		if err != nil {
			return "", err
		}
		sqlType = fmt.Sprintf("vector(%d)", n)
	case schemapb.DataType_Float16Vector, schemapb.DataType_BFloat16Vector:
		n, err := positive("dim", 16000)
		if err != nil {
			return "", err
		}
		sqlType = fmt.Sprintf("pg_catalog.vector(%d)", n)
	case schemapb.DataType_BinaryVector:
		n, err := positive("dim", maxBinaryVectorDimension)
		if err != nil {
			return "", err
		}
		if !validBinaryVectorDimension(n) {
			return "", fmt.Errorf("%w: binary vector dimension", ErrInvalidArgument)
		}
		sqlType = fmt.Sprintf("pg_catalog.bit(%d)", n)
	case schemapb.DataType_SparseFloatVector:
		n, err := positive("dim", sparseMaxCapacity)
		if err != nil {
			return "", err
		}
		sqlType = fmt.Sprintf("pg_catalog.sparsevec(%d)", n)
	case schemapb.DataType_JSON:
		sqlType = "JSONB"
	case schemapb.DataType_Array:
		if _, err := positive("max_capacity", 4096); err != nil {
			return "", err
		}
		switch field.ElementType {
		case schemapb.DataType_Bool, schemapb.DataType_Int8, schemapb.DataType_Int16, schemapb.DataType_Int32, schemapb.DataType_Int64, schemapb.DataType_Float, schemapb.DataType_Double:
		case schemapb.DataType_VarChar:
			if _, err := positive("max_length", 65535); err != nil {
				return "", err
			}
		default:
			return "", fmt.Errorf("%w: array element type", ErrUnsupported)
		}
		sqlType = "JSONB"
	default:
		return "", fmt.Errorf("%w: field type %s", ErrUnsupported, field.DataType)
	}
	if field.DataType != schemapb.DataType_Array && field.ElementType != schemapb.DataType_None {
		return "", fmt.Errorf("%w: element type on scalar field", ErrInvalidArgument)
	}
	for key := range params {
		if !allowed[key] {
			return "", fmt.Errorf("%w: field parameter %s", ErrUnsupported, key)
		}
	}
	return sqlType, nil
}
