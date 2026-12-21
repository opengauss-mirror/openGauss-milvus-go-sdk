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
	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
	"google.golang.org/grpc"
	"strings"
)

type InsertOption = official.InsertOption

var NewColumnBasedInsertOption = official.NewColumnBasedInsertOption
var NewRowBasedInsertOption = official.NewRowBasedInsertOption

func (c *Client) Insert(ctx context.Context, option InsertOption, callOptions ...grpc.CallOption) (InsertResult, error) {
	var result InsertResult
	if err := noCallOptions(callOptions); err != nil {
		return result, err
	}
	if isNil(option) {
		return result, ErrInvalidArgument
	}
	var schema *entity.Schema
	err := c.withCollection(ctx, "Insert", false, option.CollectionName(), true, func(tx *sql.Tx, record *collectionRecord) error {
		var err error
		schema = record.collection.Schema
		req, err := buildInsertRequest(option, record.collection)
		if err != nil {
			return fmt.Errorf("%w: invalid insert columns: %v", ErrInvalidArgument, err)
		}
		if err = validateInsertRequest(req, option.CollectionName()); err != nil {
			return err
		}
		partition, err := c.beginCollectionWrite(ctx, tx, record, req.PartitionName)
		if err != nil {
			return err
		}
		result, err = c.writeRows(ctx, tx, record, req, partition, schema.AutoID, nil)
		return err
	})
	if err != nil {
		return InsertResult{}, err
	}
	if err = writeBackPrimaryKeys(option, schema, result.IDs); err != nil {
		return result, &Error{Op: "Insert committed; write back primary keys", Kind: ErrInvalidArgument, Cause: err}
	}
	return result, nil
}

func validateInsertRequest(req *milvuspb.InsertRequest, name string) error {
	if err := onlyFields(req, "collection_name", "partition_name", "fields_data", "num_rows"); err != nil {
		return err
	}
	if req.CollectionName != name || req.NumRows == 0 || req.NumRows > 100000 {
		return fmt.Errorf("%w: insert collection or row count", ErrInvalidArgument)
	}
	return nil
}

// Official row decoding can panic on an incompatible destination field type.
// Keep the committed result available so callers do not replay the insert.
func writeBackPrimaryKeys(option InsertOption, schema *entity.Schema, ids column.Column) (err error) {
	defer func() {
		if recover() != nil {
			err = fmt.Errorf("%w: primary-key destination type", ErrInvalidArgument)
		}
	}()
	return option.WriteBackPKs(schema, ids)
}

// writeRows validates and writes one complete batch using the caller's transaction.
func (c *Client) beginCollectionWrite(ctx context.Context, tx *sql.Tx, record *collectionRecord, partitionName string) (string, error) {
	return c.partitionForWrite(ctx, tx, record, partitionName)
}

func (c *Client) writeRows(ctx context.Context, tx *sql.Tx, record *collectionRecord, req *milvuspb.InsertRequest, partition string, generateIDs bool, beforeWrite func() error) (InsertResult, error) {
	decoded, err := decodeUpsertRows(record.collection.Schema, req.FieldsData, int(req.NumRows))
	if err != nil {
		return InsertResult{}, err
	}
	return c.writeDecodedRows(ctx, tx, record, decoded, partition, generateIDs, beforeWrite)
}

// writeDecodedRows normalizes the final merged batch before any rows are retired.
func (c *Client) writeDecodedRows(ctx context.Context, tx *sql.Tx, record *collectionRecord, decoded []upsertRow, partition string, generateIDs bool, beforeWrite func() error) (InsertResult, error) {
	var result InsertResult
	schema := record.collection.Schema
	err := func() error {
		pk := schema.PKField()
		presentCount := 0
		for _, row := range decoded {
			if _, present := row[pk.Name]; present {
				presentCount++
			}
		}
		if presentCount > 0 && presentCount < len(decoded) {
			return fmt.Errorf("%w: mixed explicit and omitted primary keys in batch", ErrInvalidArgument)
		}
		if generateIDs {
			if presentCount == len(decoded) {
				if pk.DataType != entity.FieldTypeVarChar {
					return fmt.Errorf("%w: explicit primary key with AutoID", ErrInvalidArgument)
				}
			} else {
				generated, err := c.automaticIDs(ctx, tx, record, len(decoded))
				if err != nil {
					return err
				}
				for i := range decoded {
					decoded[i][pk.Name], err = generated.Get(i)
					if err != nil {
						return err
					}
				}
			}
		}
		ids, err := newResultColumnBuilder(pk)
		if err != nil {
			return err
		}
		fields := writableCollectionFields(schema)
		names := make([]string, 0, len(fields)+2)
		storageFields := make([]*entity.Field, 0, len(fields))
		for _, field := range fields {
			if field.DataType == entity.FieldTypeSparseVector {
				names = append(names, pq.QuoteIdentifier(fieldColumn(field)))
				storageFields = append(storageFields, entity.NewField().WithDataType(entity.FieldTypeJSON))
			}
			names = append(names, pq.QuoteIdentifier(searchColumn(field)))
			storageFields = append(storageFields, field)
		}
		if schema.EnableDynamicField {
			names = append(names, `"_og_dynamic"`)
		}
		names = append(names, pq.QuoteIdentifier(partitionColumnName))
		rows := make([][]any, len(decoded))
		for i, input := range decoded {
			rows[i] = make([]any, 0, len(names))
			for _, field := range fields {
				value, present := input[field.Name]
				var encoded any
				if field.DataType == entity.FieldTypeSparseVector {
					if value == nil {
						if !field.Nullable {
							return fmt.Errorf("%w: null sparse field", ErrInvalidArgument)
						}
						rows[i] = append(rows[i], nil, nil)
					} else {
						capacity, e := field.GetDim()
						if e != nil {
							return e
						}
						logical, vector, e := sparseColumns(value, int(capacity))
						if e != nil {
							return e
						}
						rows[i] = append(rows[i], logical, vector)
					}
					continue
				}
				if !present || (value == nil && field.DefaultValue != nil) {
					encoded, err = defaultValue(field)
				} else {
					encoded, err = encodeValue(field, value)
				}
				if err != nil {
					return err
				}
				rows[i] = append(rows[i], encoded)
			}
			if err = ids.append(input[pk.Name], true); err != nil {
				return err
			}
			if schema.EnableDynamicField {
				value := "{}"
				if raw, present := input["$meta"]; present {
					bytes, ok := raw.([]byte)
					if !ok {
						return ErrInvalidArgument
					}
					value, err = validateDynamicJSON(schema, bytes)
					if err != nil {
						return err
					}
				}
				rows[i] = append(rows[i], value)
			}
			rows[i] = append(rows[i], partition)
		}

		result.IDs, err = ids.finish()
		if err != nil {
			return err
		}
		if beforeWrite != nil {
			if err = beforeWrite(); err != nil {
				return err
			}
		}
		if err = c.insertTextRows(ctx, tx, record, names, rows, storageFields, schema.EnableDynamicField); err != nil {
			return err
		}
		if err = c.refreshBM25IfIndexedTx(ctx, tx, record); err != nil {
			return err
		}
		result.InsertCount = int64(len(decoded))
		return nil
	}()
	if err != nil {
		return InsertResult{}, err
	}
	return result, nil
}

func (c *Client) insertTextRows(ctx context.Context, tx *sql.Tx, record *collectionRecord, names []string, rows [][]any, fields []*entity.Field, dynamic bool) error {
	// Extended-protocol bind messages permit at most 65535 parameters.
	batchSize := min(256, 65535/len(names))
	if batchSize == 0 {
		return fmt.Errorf("%w: too many insert columns", ErrInvalidArgument)
	}
	for start := 0; start < len(rows); start += batchSize {
		end := start + batchSize
		if end > len(rows) {
			end = len(rows)
		}
		args := []any{}
		groups := make([]string, 0, end-start)
		for _, row := range rows[start:end] {
			params := make([]string, len(row))
			for j, value := range row {
				args = append(args, value)
				params[j] = fmt.Sprintf("$%d", len(args))
				params[j] += insertFieldParameterCast(fields, dynamic, j)
			}
			groups = append(groups, "("+strings.Join(params, ",")+")")
		}
		if _, err := tx.ExecContext(ctx, "INSERT INTO "+c.relation(record.physical)+" ("+strings.Join(names, ",")+") VALUES "+strings.Join(groups, ","), args...); err != nil {
			return err
		}
	}
	return nil
}

// Internal partition values remain TEXT. Only the optional dynamic column
// immediately after the schema fields is JSONB.
func insertParameterCast(schema *entity.Schema, position int) string {
	return insertFieldParameterCast(writableCollectionFields(schema), schema.EnableDynamicField, position)
}

func insertFieldParameterCast(fields []*entity.Field, dynamic bool, position int) string {
	if position >= 0 && position < len(fields) {
		switch fields[position].DataType {
		case entity.FieldTypeFloatVector:
			return "::vector"
		case entity.FieldTypeFloat16Vector, entity.FieldTypeBFloat16Vector:
			return "::pg_catalog.vector"
		case entity.FieldTypeBinaryVector:
			dim, _ := fields[position].GetDim()
			return fmt.Sprintf("::pg_catalog.bit(%d)", dim)
		case entity.FieldTypeSparseVector:
			return "::pg_catalog.sparsevec"
		case entity.FieldTypeJSON, entity.FieldTypeArray:
			return "::jsonb"
		}
	} else if position == len(fields) && dynamic {
		return "::jsonb"
	}
	return ""
}
