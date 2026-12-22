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
	"strconv"

	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
	"github.com/milvus-io/milvus/client/v3/entity"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
	"google.golang.org/grpc"
	"google.golang.org/protobuf/proto"
)

type QueryIteratorOption = official.QueryIteratorOption

var NewQueryIteratorOption = official.NewQueryIteratorOption

const Unlimited = official.Unlimited

// QueryIterator retains the official Next/EOF lifecycle.
type QueryIterator interface {
	Next(context.Context) (ResultSet, error)
}

type queryIteratorParameters struct {
	request *milvuspb.QueryRequest
	batch   int
	limit   int64
}

func buildQueryIteratorRequest(option QueryIteratorOption) (request *milvuspb.QueryRequest, err error) {
	defer func() {
		if recover() != nil {
			request = nil
			err = fmt.Errorf("%w: query iterator request construction failed", ErrInvalidArgument)
		}
	}()
	return option.Request()
}

func parseQueryIteratorOption(option QueryIteratorOption) (queryIteratorParameters, error) {
	zero := queryIteratorParameters{}
	if isNil(option) {
		return zero, ErrInvalidArgument
	}
	if err := option.ValidateParams(); err != nil {
		return zero, fmt.Errorf("%w: query iterator option", ErrInvalidArgument)
	}
	batch, limit := option.BatchSize(), option.Limit()
	if batch < 1 || batch > 16384 || limit < -1 || limit == 0 || limit > 16384 {
		return zero, fmt.Errorf("%w: query iterator batch size or limit", ErrInvalidArgument)
	}
	request, err := buildQueryIteratorRequest(option)
	if err != nil {
		return zero, fmt.Errorf("%w: query iterator option", ErrInvalidArgument)
	}
	if err = onlyFields(request, "collection_name", "partition_names", "expr", "output_fields", "query_params", "expr_template_values", "consistency_level", "use_default_consistency"); err != nil {
		return zero, err
	}
	if !validName(request.CollectionName) {
		return zero, ErrInvalidArgument
	}
	if err = validateConsistency(request.ConsistencyLevel); err != nil {
		return zero, err
	}
	parameters, err := requestKeyValues(request.QueryParams)
	if err != nil {
		return zero, err
	}
	for key, value := range parameters {
		switch key {
		case "iterator", "reduce_stop_for_best":
			if value == "false" {
				return zero, fmt.Errorf("%w: disabled iterator flag", ErrUnsupported)
			}
			if value != "true" {
				return zero, fmt.Errorf("%w: iterator flag", ErrInvalidArgument)
			}
		default:
			return zero, fmt.Errorf("%w: query iterator parameter %s", ErrUnsupported, key)
		}
	}
	for _, field := range request.OutputFields {
		if field == "count(*)" {
			return zero, fmt.Errorf("%w: count cannot be iterated", ErrUnsupported)
		}
	}
	partitions, err := normalizePartitionNames(request.PartitionNames)
	if err != nil {
		return zero, err
	}
	// Snapshot the caller's request, not a live option that can change mid-page.
	request = proto.Clone(request).(*milvuspb.QueryRequest)
	request.PartitionNames = partitions
	return queryIteratorParameters{request: request, batch: batch, limit: limit}, nil
}

func queryIteratorFields(schema *entity.Schema, names []string) ([]*entity.Field, error) {
	if schema == nil || schema.PKField() == nil {
		return nil, fmt.Errorf("%w: iterator primary key", ErrConflict)
	}
	pk := schema.PKField()
	if pk.DataType != entity.FieldTypeInt64 && pk.DataType != entity.FieldTypeVarChar {
		return nil, fmt.Errorf("%w: iterator primary key type", ErrUnsupported)
	}
	for _, name := range names {
		if name == "count(*)" {
			return nil, fmt.Errorf("%w: count cannot be iterated", ErrUnsupported)
		}
	}
	fields, err := projection(schema, names)
	if err != nil {
		return nil, err
	}
	for _, field := range fields {
		if field.Name == pk.Name {
			return fields, nil
		}
	}
	return append(fields, pk), nil
}

func queryIteratorPKValue(pk *entity.Field, value any) bool {
	if pk == nil {
		return false
	}
	switch pk.DataType {
	case entity.FieldTypeInt64:
		_, ok := value.(int64)
		return ok
	case entity.FieldTypeVarChar:
		_, ok := value.(string)
		return ok
	}
	return false
}

func queryIteratorStatement(relation string, fields []*entity.Field, primary, predicate string) string {
	return "SELECT " + textProjection(fields) + " FROM (SELECT DISTINCT ON (" + primary + ") * FROM " + relation + " WHERE NOT \"_og_deleted\" AND (" + predicate + ") ORDER BY " + primary + ",\"_og_row_id\" DESC) current_rows ORDER BY current_rows." + primary
}

// QueryIterator captures finite results in its constructor transaction.
func (c *Client) QueryIterator(ctx context.Context, option QueryIteratorOption, callOptions ...grpc.CallOption) (QueryIterator, error) {
	if err := noCallOptions(callOptions); err != nil {
		return nil, err
	}
	params, err := parseQueryIteratorOption(option)
	if err != nil {
		return nil, err
	}
	if params.limit == Unlimited {
		return c.openQueryCursor(ctx, params)
	}
	snapshot := &fixedResultIterator{client: c}
	err = c.withCollection(ctx, "QueryIterator", true, params.request.CollectionName, false, func(tx *sql.Tx, record *collectionRecord) error {
		var err error
		fields, err := queryIteratorFields(record.collection.Schema, params.request.OutputFields)
		if err != nil {
			return err
		}
		pk := record.collection.Schema.PKField()
		filter, args, err := compileFilter(record.collection.Schema, params.request.Expr, params.request.ExprTemplateValues)
		if err != nil {
			return err
		}
		if err = c.lockCollectionTable(ctx, tx, record.physical, "ACCESS SHARE"); err != nil {
			return err
		}
		partitions, err := c.partitionsForRead(ctx, tx, record, params.request.PartitionNames)
		if err != nil {
			return err
		}
		partitionFilter, partitionArgs := partitionSQLPredicate(partitions, len(args))
		args = append(args, partitionArgs...)
		args = append(args, params.limit)
		predicate := "(" + filter + ") AND (" + partitionFilter + ")"
		query := queryIteratorStatement(c.relation(record.physical), fields, pq.QuoteIdentifier(fieldColumn(pk)), predicate) + " LIMIT $" + strconv.Itoa(len(args))
		rows, err := tx.QueryContext(ctx, query, args...)
		if err != nil {
			return err
		}
		defer rows.Close()
		columns, err := scanColumnsWithSnapshotBudget(rows, fields, &iteratorSnapshotBudget{remaining: iteratorSnapshotMaxBytes})
		if err != nil {
			return err
		}
		result := resultSet(columns)
		for start := 0; start < result.Len(); start += params.batch {
			snapshot.pages = append(snapshot.pages, result.Slice(start, min(start+params.batch, result.Len())))
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	return snapshot, nil
}
