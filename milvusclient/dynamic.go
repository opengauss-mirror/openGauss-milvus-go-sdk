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
	"encoding/json"
	"fmt"
	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
	"unicode/utf8"
)

const dynamicProjection = "_og_dynamic_projection"

func validateDynamicJSON(schema *entity.Schema, data []byte) (string, error) {
	if !utf8.Valid(data) {
		return "", ErrInvalidArgument
	}
	var object map[string]json.RawMessage
	if err := json.Unmarshal(data, &object); err != nil || object == nil {
		return "", fmt.Errorf("%w: dynamic data must be an object", ErrInvalidArgument)
	}
	for key := range object {
		if key == "$meta" || schemaField(schema, key) != nil {
			return "", fmt.Errorf("%w: dynamic/static field collision", ErrInvalidArgument)
		}
	}
	return string(data), nil
}
func dynamicField(name string, raw bool) *entity.Field {
	field := entity.NewField().WithName(name).WithDataType(entity.FieldTypeJSON)
	marker := "path"
	if raw {
		marker = "raw"
	}
	field.TypeParams[dynamicProjection] = marker
	return field
}
func dynamicColumn(field *entity.Field) column.Column {
	raw := column.NewColumnJSONBytes("$meta", nil).WithIsDynamic(true)
	if field.TypeParams[dynamicProjection] == "raw" {
		return raw
	}
	return column.NewColumnDynamic(raw, field.Name)
}
