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
	"strings"
	"unicode/utf8"

	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
	filtercompiler "gitcode.com/opengauss/openGauss-milvus-go-sdk/internal/filter"
	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
	"github.com/milvus-io/milvus/client/v3/entity"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
	"google.golang.org/grpc"
)

type DeleteOption = official.DeleteOption
type DeleteResult = official.DeleteResult
type TruncateCollectionOption = official.TruncateCollectionOption

var NewTruncateCollectionOption = official.NewTruncateCollectionOption

type deleteOption struct {
	collectionName string
	partitionName  string
	namespace      *string
	expr           string
	templateParams map[string]any
	hasStringIDs   bool
	stringIDField  string
	stringIDs      []string
}

func NewDeleteOption(collectionName string) *deleteOption {
	return &deleteOption{
		collectionName: collectionName,
		templateParams: make(map[string]any),
	}
}

func (o *deleteOption) Request() (*milvuspb.DeleteRequest, error) {
	option := official.NewDeleteOption(o.collectionName)
	if o.partitionName != "" {
		option.WithPartition(o.partitionName)
	}
	if o.namespace != nil {
		option.WithNamespace(*o.namespace)
	}
	for key, value := range o.templateParams {
		option.WithTemplateParam(key, value)
	}
	if o.hasStringIDs {
		if strings.TrimSpace(o.stringIDField) != "" {
			quoted := make([]string, len(o.stringIDs))
			for i, id := range o.stringIDs {
				if !utf8.ValidString(id) || strings.ContainsRune(id, 0) {
					return nil, fmt.Errorf("%w: invalid string delete ID", ErrInvalidArgument)
				}
				quoted[i] = strconv.Quote(id)
			}
			option.WithExpr(o.stringIDField + " in [" + strings.Join(quoted, ",") + "]")
		}
	} else {
		option.WithExpr(o.expr)
	}
	return option.Request()
}

func (o *deleteOption) WithExpr(expr string) *deleteOption {
	o.expr = expr
	o.hasStringIDs = false
	o.stringIDField = ""
	o.stringIDs = nil
	return o
}

func (o *deleteOption) WithTemplateParam(key string, val any) *deleteOption {
	if o.templateParams == nil {
		o.templateParams = make(map[string]any)
	}
	o.templateParams[key] = val
	return o
}

func (o *deleteOption) WithInt64IDs(fieldName string, ids []int64) *deleteOption {
	o.expr = fmt.Sprintf("%s in %s", fieldName, strings.Join(strings.Fields(fmt.Sprint(ids)), ","))
	o.hasStringIDs = false
	o.stringIDField = ""
	o.stringIDs = nil
	return o
}

func (o *deleteOption) WithStringIDs(fieldName string, ids []string) *deleteOption {
	o.expr = ""
	o.hasStringIDs = true
	o.stringIDField = fieldName
	o.stringIDs = append([]string(nil), ids...)
	return o
}

func (o *deleteOption) WithPartition(partitionName string) *deleteOption {
	o.partitionName = partitionName
	return o
}

func (o *deleteOption) WithNamespace(namespace string) *deleteOption {
	ns := namespace
	o.namespace = &ns
	return o
}

func compileDeletePredicate(schema *entity.Schema, option DeleteOption, req *milvuspb.DeleteRequest) (predicate string, args, keys []any, direct, always bool, err error) {
	if custom, ok := option.(*deleteOption); ok && custom.hasStringIDs {
		if len(req.ExprTemplateValues) > 0 {
			return "", nil, nil, false, false, fmt.Errorf("%w: unused template", ErrInvalidArgument)
		}
		if !validFieldReference(custom.stringIDField) {
			return "", nil, nil, false, false, fmt.Errorf("%w: invalid delete field", ErrInvalidArgument)
		}
		field := schemaField(schema, custom.stringIDField)
		if field == nil {
			return "", nil, nil, false, false, fmt.Errorf("%w: unknown delete field", ErrInvalidArgument)
		}
		if field.DataType != entity.FieldTypeVarChar {
			return "", nil, nil, false, false, fmt.Errorf("%w: string IDs require VarChar field", ErrInvalidArgument)
		}
		pk := schema.PKField()
		if pk == nil {
			return "", nil, nil, false, false, fmt.Errorf("%w: missing primary key", ErrInvalidArgument)
		}
		if len(custom.stringIDs) > 16384 {
			return "", nil, nil, false, false, fmt.Errorf("%w: delete ID budget exceeded", ErrInvalidArgument)
		}
		isPK := field.Name == pk.Name
		if len(custom.stringIDs) == 0 {
			return "FALSE", nil, nil, isPK, false, nil
		}
		placeholders := make([]string, len(custom.stringIDs))
		args = make([]any, len(custom.stringIDs))
		for i, id := range custom.stringIDs {
			if !utf8.ValidString(id) || strings.ContainsRune(id, 0) {
				return "", nil, nil, false, false, fmt.Errorf("%w: invalid string delete ID", ErrInvalidArgument)
			}
			placeholders[i] = fmt.Sprintf("$%d", i+1)
			args[i] = id
		}
		if isPK {
			return "(" + pkInPredicate(pk, len(custom.stringIDs)) + ")", args, args, true, false, nil
		}
		col := pq.QuoteIdentifier(field.Name)
		predicate = "(" + col + " IN (" + strings.Join(placeholders, ",") + "))"
		return predicate, args, nil, false, false, nil
	}
	values, err := decodeTemplates(req.ExprTemplateValues)
	if err != nil {
		return "", nil, nil, false, false, err
	}
	predicate, args, keys, direct, always, err = filtercompiler.CompileDelete(schema, req.Expr, values)
	if err != nil {
		return "", nil, nil, false, false, filterError(err)
	}
	return predicate, args, keys, direct, always, nil
}

func (c *Client) Delete(ctx context.Context, option DeleteOption, callOptions ...grpc.CallOption) (DeleteResult, error) {
	result := DeleteResult{}
	if err := noCallOptions(callOptions); err != nil {
		return result, err
	}
	if isNil(option) {
		return result, ErrInvalidArgument
	}
	req, err := option.Request()
	if err != nil {
		return result, fmt.Errorf("%w: delete option", ErrInvalidArgument)
	}
	if err = onlyFields(req, "collection_name", "partition_name", "expr", "expr_template_values"); err != nil {
		return result, err
	}
	if strings.TrimSpace(req.Expr) == "" {
		return result, fmt.Errorf("%w: empty delete expression", ErrInvalidArgument)
	}
	err = c.withCollection(ctx, "Delete", false, req.CollectionName, true, func(tx *sql.Tx, record *collectionRecord) error {
		var err error
		if err = c.lockBM25WriteIfNeededTx(ctx, tx, record); err != nil {
			return err
		}
		partitions, err := c.partitionsForMutation(ctx, tx, record, req.PartitionName)
		if err != nil {
			return err
		}
		pkField := record.collection.Schema.PKField()
		if pkField == nil {
			return fmt.Errorf("%w: missing primary key", ErrConflict)
		}
		predicate, args, keys, direct, always, err := compileDeletePredicate(record.collection.Schema, option, req)
		if err != nil {
			return err
		}
		if always {
			return fmt.Errorf("%w: unconditional delete expression", ErrInvalidArgument)
		}
		pk := pq.QuoteIdentifier(pkField.Name)
		scope, partitionArgs := partitionSQLPredicate(partitions, len(args))
		args = append(args, partitionArgs...)
		selected := "SELECT DISTINCT " + pk + " FROM " + c.relation(record.physical) + ` WHERE NOT "_og_deleted" AND (` + scope + ") AND (" + predicate + ")"
		if err = tx.QueryRowContext(ctx, "SELECT count(*) FROM ("+selected+") matched", args...).Scan(&result.DeleteCount); err != nil {
			return err
		}
		if direct {
			unique := map[any]bool{}
			for _, key := range keys {
				unique[key] = true
			}
			result.DeleteCount = int64(len(unique))
		}
		_, err = tx.ExecContext(ctx, "UPDATE "+c.relation(record.physical)+` SET "_og_deleted"=TRUE WHERE NOT "_og_deleted" AND (`+scope+") AND "+pk+" IN ("+selected+")", args...)
		if err != nil {
			return err
		}
		return c.refreshBM25IfIndexedTx(ctx, tx, record)
	})
	if err != nil {
		return DeleteResult{}, err
	}
	return result, nil
}
func (c *Client) TruncateCollection(ctx context.Context, option TruncateCollectionOption, callOptions ...grpc.CallOption) error {
	req, requestErr := checkedRequest(option, callOptions, "collection_name")
	if requestErr != nil {
		return requestErr
	}
	return c.withCollection(ctx, "TruncateCollection", false, req.CollectionName, true, func(tx *sql.Tx, record *collectionRecord) error {
		var err error
		if err = c.lockBM25WriteIfNeededTx(ctx, tx, record); err != nil {
			return err
		}
		_, err = tx.ExecContext(ctx, "DELETE FROM "+c.relation(record.physical))
		if err != nil {
			return err
		}
		return c.refreshBM25IfIndexedTx(ctx, tx, record)
	})
}
