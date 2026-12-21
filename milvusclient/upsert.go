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
	"strings"

	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/client/v3/entity"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
	"google.golang.org/grpc"
)

type UpsertOption = official.UpsertOption
type UpsertResult = official.UpsertResult

func (c *Client) Upsert(ctx context.Context, option UpsertOption, callOptions ...grpc.CallOption) (UpsertResult, error) {
	result := UpsertResult{}
	if err := noCallOptions(callOptions); err != nil {
		return result, err
	}
	if isNil(option) {
		return result, ErrInvalidArgument
	}
	err := c.withCollection(ctx, "Upsert", false, option.CollectionName(), true, func(tx *sql.Tx, record *collectionRecord) error {
		var err error
		schema := record.collection.Schema
		req, err := buildUpsertRequest(option, record.collection)
		if err != nil {
			return fmt.Errorf("%w: invalid upsert columns: %v", ErrInvalidArgument, err)
		}
		if err = onlyFields(req, "collection_name", "partition_name", "fields_data", "num_rows", "partial_update", "field_ops"); err != nil {
			return err
		}
		if req.CollectionName != option.CollectionName() || req.NumRows == 0 || req.NumRows > 100000 {
			return fmt.Errorf("%w: upsert collection or row count", ErrInvalidArgument)
		}
		partition, err := c.beginCollectionWrite(ctx, tx, record, req.PartitionName)
		if err != nil {
			return err
		}
		rows, err := decodeUpsertRows(schema, req.FieldsData, int(req.NumRows))
		if err != nil {
			return err
		}
		operations, err := upsertFieldOperations(schema, req.FieldOps, rows[0])
		if err != nil {
			return err
		}
		partial := req.PartialUpdate
		for _, operation := range operations {
			if operation != schemapb.FieldPartialUpdateOp_REPLACE {
				partial = true
			}
		}
		pk := schema.PKField()
		keys, err := upsertKeys(schema, rows)
		if err != nil {
			return err
		}
		if partial {
			current, err := c.upsertCurrentRows(ctx, tx, record, keys, partition)
			if err != nil {
				return err
			}
			for i, row := range rows {
				key := row[pk.Name]
				previous, exists := current[key]
				if schema.AutoID && !exists {
					return fmt.Errorf("%w: AutoID partial update target does not exist", ErrInvalidArgument)
				}
				merged, err := mergeUpsertRow(schema, previous, row, operations)
				if err != nil {
					return err
				}
				rows[i] = merged
				current[key] = merged
			}
		}
		if schema.AutoID && !partial {
			for _, row := range rows {
				delete(row, pk.Name)
			}
		}
		inserted, err := c.writeDecodedRows(ctx, tx, record, rows, partition, schema.AutoID && !partial, func() error {
			_, err := c.retireUpsertRows(ctx, tx, record, keys, partition)
			return err
		})
		if err != nil {
			return err
		}
		result.IDs = inserted.IDs
		result.UpsertCount = inserted.InsertCount
		return nil
	})
	if err != nil {
		return UpsertResult{}, err
	}
	return result, nil
}
func pkInPredicate(pk *entity.Field, count int) string {
	pkIdent := pq.QuoteIdentifier(fieldColumn(pk))
	params := make([]string, count)
	for i := 0; i < count; i++ {
		params[i] = fmt.Sprintf("$%d", i+1)
	}
	predicate := pkIdent + " IN (" + strings.Join(params, ",") + ")"
	if pk.DataType == entity.FieldTypeVarChar {
		md5Params := make([]string, count)
		for i := 0; i < count; i++ {
			md5Params[i] = fmt.Sprintf("pg_catalog.md5($%d::text)", i+1)
		}
		predicate += " AND pg_catalog.md5(" + pkIdent + ") IN (" + strings.Join(md5Params, ",") + ")"
	}
	return predicate
}
func (c *Client) retireUpsertRows(ctx context.Context, tx *sql.Tx, record *collectionRecord, keys []any, partition string) (int64, error) {
	var count int64
	pkField := record.collection.Schema.PKField()
	for start := 0; start < len(keys); start += 256 {
		end := start + 256
		if end > len(keys) {
			end = len(keys)
		}
		batch := keys[start:end]
		scope, partitionArgs := partitionSQLPredicate([]string{partition}, len(batch))
		args := append(append([]any(nil), batch...), partitionArgs...)
		result, err := tx.ExecContext(ctx, "UPDATE "+c.relation(record.physical)+` SET "_og_deleted"=TRUE WHERE NOT "_og_deleted" AND (`+scope+") AND "+pkInPredicate(pkField, len(batch)), args...)
		if err != nil {
			return 0, err
		}
		n, err := result.RowsAffected()
		if err != nil {
			return 0, err
		}
		count += n
	}
	return count, nil
}
func (c *Client) upsertCurrentRows(ctx context.Context, tx *sql.Tx, record *collectionRecord, keys []any, partition string) (map[any]upsertRow, error) {
	schema := record.collection.Schema
	fields := writableCollectionFields(schema)
	if schema.EnableDynamicField {
		fields = append(fields, dynamicField("$meta", true))
	}
	pkField := schema.PKField()
	pk := pq.QuoteIdentifier(fieldColumn(pkField))
	result := map[any]upsertRow{}
	for start := 0; start < len(keys); start += 256 {
		end := start + 256
		if end > len(keys) {
			end = len(keys)
		}
		batch := keys[start:end]
		scope, partitionArgs := partitionSQLPredicate([]string{partition}, len(batch))
		args := append(append([]any(nil), batch...), partitionArgs...)
		query := "SELECT " + textProjection(fields) + " FROM (SELECT DISTINCT ON (" + pk + ") * FROM " + c.relation(record.physical) + ` WHERE NOT "_og_deleted" AND (` + scope + ") AND " + pkInPredicate(pkField, len(batch)) + " ORDER BY " + pk + `,"_og_row_id" DESC) current_rows`
		rows, err := tx.QueryContext(ctx, query, args...)
		if err != nil {
			return nil, err
		}
		columns, scanErr := scanColumns(rows, fields)
		closeErr := rows.Close()
		if scanErr != nil {
			return nil, scanErr
		}
		if closeErr != nil {
			return nil, closeErr
		}
		for i := 0; len(columns) > 0 && i < columns[0].Len(); i++ {
			row := upsertRow{}
			for j, col := range columns {
				null, err := col.IsNull(i)
				if err != nil {
					return nil, err
				}
				var value any
				if !null {
					value, err = col.Get(i)
					if err != nil {
						return nil, err
					}
				}
				row[fields[j].Name] = value
			}
			result[row[schema.PKField().Name]] = row
		}
	}
	return result, nil
}
