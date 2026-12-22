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
	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
	"google.golang.org/grpc"
	"strconv"
	"strings"
)

type QueryOption = official.QueryOption
type SearchOption = official.SearchOption

var NewSearchOption = official.NewSearchOption

func projection(schema *entity.Schema, names []string) ([]*entity.Field, error) {
	if len(names) == 0 {
		return []*entity.Field{schema.PKField()}, nil
	}
	fields := []*entity.Field{}
	seen := map[string]bool{}
	for _, name := range names {
		if name == "*" {
			for _, field := range schema.Fields {
				if isBM25GeneratedField(schema, field.Name) {
					continue
				}
				if !seen[field.Name] {
					fields = append(fields, field)
					seen[field.Name] = true
				}
			}
			if schema.EnableDynamicField && !seen["$meta"] {
				fields = append(fields, dynamicField("$meta", true))
				seen["$meta"] = true
			}
			continue
		}
		if isBM25GeneratedField(schema, name) {
			return nil, fmt.Errorf("%w: generated BM25 output projection", ErrUnsupported)
		}
		field := schemaField(schema, name)
		if field == nil {
			if !schema.EnableDynamicField {
				return nil, fmt.Errorf("%w: output field %s", ErrInvalidArgument, name)
			}
			field = dynamicField(name, name == "$meta")
		}
		if !seen[name] {
			fields = append(fields, field)
			seen[name] = true
		}
	}
	return fields, nil
}
func textProjection(fields []*entity.Field) string {
	names := make([]string, len(fields))
	for i, field := range fields {
		names[i] = textProjectionField(field)
	}
	return strings.Join(names, ",")
}

func textProjectionField(field *entity.Field) string {
	if field.TypeParams[dynamicProjection] != "" {
		return `"_og_dynamic"::text`
	}
	name := pq.QuoteIdentifier(fieldColumn(field))
	switch field.DataType {
	case entity.FieldTypeFloat:
		return "pg_catalog.encode(pg_catalog.float4send(" + name + "),'hex')"
	case entity.FieldTypeDouble:
		return "pg_catalog.encode(pg_catalog.float8send(" + name + "),'hex')"
	default:
		return name + "::text"
	}
}

// SQL reads have the same committed snapshot semantics for the supported
// levels. A default request still needs to carry a supported wire value.
func validateConsistency(level commonpb.ConsistencyLevel) error {
	switch level {
	case commonpb.ConsistencyLevel_Strong, commonpb.ConsistencyLevel_Bounded, commonpb.ConsistencyLevel_Session, commonpb.ConsistencyLevel_Eventually:
		return nil
	default:
		return fmt.Errorf("%w: consistency level %d", ErrUnsupported, level)
	}
}

func compileQueryPredicate(schema *entity.Schema, option QueryOption, req *milvuspb.QueryRequest) (string, []any, error) {
	custom, ok := option.(*queryOption)
	if !ok || custom.ids == nil {
		return compileFilter(schema, req.Expr, req.ExprTemplateValues)
	}
	if len(req.ExprTemplateValues) != 0 {
		return "", nil, fmt.Errorf("%w: unused template", ErrInvalidArgument)
	}
	ids := custom.ids
	field := schemaField(schema, ids.field)
	if field == nil || field.DataType != ids.kind {
		return "", nil, fmt.Errorf("%w: unknown or mismatched ID field", ErrInvalidArgument)
	}
	if len(ids.values) > 16384 {
		return "", nil, fmt.Errorf("%w: query ID budget exceeded", ErrInvalidArgument)
	}
	if len(ids.values) == 0 {
		return "FALSE", nil, nil
	}
	if field.PrimaryKey {
		return pkInPredicate(field, len(ids.values)), ids.values, nil
	}
	params := make([]string, len(ids.values))
	for i := range params {
		params[i] = fmt.Sprintf("$%d", i+1)
	}
	return pq.QuoteIdentifier(fieldColumn(field)) + " IN (" + strings.Join(params, ",") + ")", ids.values, nil
}

func (c *Client) Query(ctx context.Context, option QueryOption, callOptions ...grpc.CallOption) (ResultSet, error) {
	var result ResultSet
	if err := noCallOptions(callOptions); err != nil {
		return result, err
	}
	if isNil(option) {
		return result, ErrInvalidArgument
	}
	req, err := option.Request()
	if err != nil {
		return result, fmt.Errorf("%w: query option", ErrInvalidArgument)
	}
	if err = onlyFields(req, "collection_name", "partition_names", "expr", "output_fields", "query_params", "expr_template_values", "consistency_level", "use_default_consistency"); err != nil {
		return result, err
	}
	if err = validateConsistency(req.ConsistencyLevel); err != nil {
		return result, err
	}
	count := false
	for _, field := range req.OutputFields {
		if field == "count(*)" {
			if len(req.OutputFields) != 1 || len(req.QueryParams) != 0 {
				return result, fmt.Errorf("%w: count requires a standalone projection without pagination", ErrInvalidArgument)
			}
			count = true
		}
	}
	limit, offset := 16384, 0
	parameters, err := requestKeyValues(req.QueryParams)
	if err != nil {
		return result, err
	}
	for key, parameter := range parameters {
		value, e := strconv.Atoi(parameter)
		if e != nil || value < 0 {
			return result, ErrInvalidArgument
		}
		switch key {
		case "limit":
			if value < 1 || value > 16384 {
				return result, ErrInvalidArgument
			}
			limit = value
		case "offset":
			offset = value
		default:
			return result, fmt.Errorf("%w: query parameter %s", ErrUnsupported, key)
		}
	}
	err = c.withCollection(ctx, "Query", true, req.CollectionName, false, func(tx *sql.Tx, record *collectionRecord) error {
		var err error
		if err = c.lockCollectionTable(ctx, tx, record.physical, "ACCESS SHARE"); err != nil {
			return err
		}
		partitions, err := c.partitionsForRead(ctx, tx, record, req.PartitionNames)
		if err != nil {
			return err
		}
		filter, args, err := compileQueryPredicate(record.collection.Schema, option, req)
		if err != nil {
			return err
		}
		partitionFilter, partitionArgs := partitionSQLPredicate(partitions, len(args))
		filter = "(" + filter + ") AND (" + partitionFilter + ")"
		args = append(args, partitionArgs...)
		if count {
			var count int64
			if err := tx.QueryRowContext(ctx, "SELECT count(*) FROM "+c.relation(record.physical)+" WHERE NOT \"_og_deleted\" AND ("+filter+")", args...).Scan(&count); err != nil {
				return err
			}
			result = resultSet([]column.Column{column.NewColumnInt64("count(*)", []int64{count})})
			return nil
		}
		fields, err := projection(record.collection.Schema, req.OutputFields)
		if err != nil {
			return err
		}
		pk := pq.QuoteIdentifier(fieldColumn(record.collection.Schema.PKField()))
		args = append(args, limit, offset)
		query := "SELECT " + textProjection(fields) + " FROM (SELECT DISTINCT ON (" + pk + ") * FROM " + c.relation(record.physical) + " WHERE NOT \"_og_deleted\" AND (" + filter + ") ORDER BY " + pk + ",\"_og_row_id\" DESC) current_rows ORDER BY current_rows." + pk + fmt.Sprintf(" LIMIT $%d OFFSET $%d", len(args)-1, len(args))
		rows, err := tx.QueryContext(ctx, query, args...)
		if err != nil {
			return err
		}
		defer rows.Close()
		columns, err := scanColumns(rows, fields)
		if err != nil {
			return err
		}
		result = resultSet(columns)
		return nil
	})
	return result, err
}
func (c *Client) Get(ctx context.Context, option QueryOption, callOptions ...grpc.CallOption) (ResultSet, error) {
	return c.Query(ctx, option, callOptions...)
}
