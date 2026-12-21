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

	"github.com/milvus-io/milvus/client/v3/entity"
)

// The official entity.Field omits is_function_output. Function names retain the
// generated-field identity; stored wire flags/references are checked separately.
func isBM25GeneratedField(schema *entity.Schema, name string) bool {
	if schema == nil {
		return false
	}
	for _, function := range schema.Functions {
		if function != nil && function.Type == entity.FunctionTypeBM25 {
			for _, output := range function.OutputFieldNames {
				if output == name {
					return true
				}
			}
		}
	}
	return false
}

func writableCollectionFields(schema *entity.Schema) []*entity.Field {
	fields := make([]*entity.Field, 0, len(schema.Fields))
	for _, field := range schema.Fields {
		if !isBM25GeneratedField(schema, field.Name) {
			fields = append(fields, field)
		}
	}
	return fields
}

func collectionBM25Function(record *collectionRecord) (bm25FunctionSpec, bool, error) {
	if record == nil || record.collection == nil || record.collection.Schema == nil {
		return bm25FunctionSpec{}, false, ErrConflict
	}
	schema := record.collection.Schema
	if len(schema.Functions) == 0 {
		return bm25FunctionSpec{}, false, nil
	}
	_, function, err := bindBM25FunctionIDs(storedSchemaForValidation(schema.ProtoMessage()))
	if err != nil {
		return bm25FunctionSpec{}, false, fmt.Errorf("%w: stored BM25 function", ErrConflict)
	}
	return function, true, nil
}
