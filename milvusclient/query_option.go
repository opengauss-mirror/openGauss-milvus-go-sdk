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
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
)

type queryOption struct {
	name, expression           string
	outputs, partitions, order []string
	limit, offset              *int
	namespace                  *string
	consistency                *entity.ConsistencyLevel
	templates                  map[string]any
	ids                        *queryIDs
	idError                    error
}

type queryIDs struct {
	field  string
	kind   entity.FieldType
	values []any
}

func NewQueryOption(collectionName string) *queryOption {
	return &queryOption{name: collectionName, templates: make(map[string]any)}
}

func (o *queryOption) Request() (*milvuspb.QueryRequest, error) {
	if o.idError != nil {
		return nil, o.idError
	}
	option := official.NewQueryOption(o.name).WithFilter(o.expression).WithOutputFields(o.outputs...).WithPartitions(o.partitions...)
	for key, value := range o.templates {
		option.WithTemplateParam(key, value)
	}
	if o.limit != nil {
		option.WithLimit(*o.limit)
	}
	if o.offset != nil {
		option.WithOffset(*o.offset)
	}
	if o.order != nil {
		option.WithOrderByFields(o.order...)
	}
	if o.namespace != nil {
		option.WithNamespace(*o.namespace)
	}
	if o.consistency != nil {
		option.WithConsistencyLevel(*o.consistency)
	}
	return option.Request()
}

func (o *queryOption) WithFilter(expression string) *queryOption {
	o.expression, o.ids, o.idError = expression, nil, nil
	return o
}

func (o *queryOption) WithIDs(ids column.Column) *queryOption {
	o.expression, o.ids, o.idError = prepareQueryIDs(ids)
	return o
}

func prepareQueryIDs(ids column.Column) (string, *queryIDs, error) {
	if isNil(ids) || !validFieldReference(ids.Name()) {
		return "", nil, fmt.Errorf("%w: invalid primary key column", ErrInvalidArgument)
	}
	keys := &queryIDs{field: ids.Name(), kind: ids.Type(), values: make([]any, 0, ids.Len())}
	values := make([]string, 0, ids.Len())
	switch keys.kind {
	case entity.FieldTypeInt64:
		data := ids.FieldData().GetScalars().GetLongData().GetData()
		for _, value := range data {
			keys.values = append(keys.values, value)
			values = append(values, strconv.FormatInt(value, 10))
		}
	case entity.FieldTypeVarChar:
		data := ids.FieldData().GetScalars().GetStringData().GetData()
		for _, value := range data {
			if !utf8.ValidString(value) || strings.ContainsRune(value, 0) {
				return "", nil, fmt.Errorf("%w: invalid VARCHAR primary key", ErrInvalidArgument)
			}
			keys.values = append(keys.values, value)
			values = append(values, strconv.Quote(value))
		}
	default:
		return "", nil, fmt.Errorf("%w: primary key column type", ErrInvalidArgument)
	}
	if len(values) != ids.Len() {
		return "", nil, fmt.Errorf("%w: invalid primary key values", ErrInvalidArgument)
	}
	return keys.field + " in [" + strings.Join(values, ",") + "]", keys, nil
}

func (o *queryOption) WithTemplateParam(key string, value any) *queryOption {
	o.templates[key] = value
	return o
}
func (o *queryOption) WithLimit(limit int) *queryOption {
	o.limit = &limit
	return o
}
func (o *queryOption) WithOffset(offset int) *queryOption {
	o.offset = &offset
	return o
}
func (o *queryOption) WithOrderByFields(fields ...string) *queryOption {
	o.order = append([]string{}, fields...)
	return o
}
func (o *queryOption) WithOutputFields(fields ...string) *queryOption {
	o.outputs = fields
	return o
}
func (o *queryOption) WithPartitions(partitions ...string) *queryOption {
	o.partitions = partitions
	return o
}
func (o *queryOption) WithNamespace(namespace string) *queryOption {
	o.namespace = &namespace
	return o
}
func (o *queryOption) WithConsistencyLevel(level entity.ConsistencyLevel) *queryOption {
	o.consistency = &level
	return o
}
