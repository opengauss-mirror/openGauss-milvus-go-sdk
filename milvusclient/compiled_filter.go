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
	"errors"
	"fmt"

	filtercompiler "gitcode.com/opengauss/openGauss-milvus-go-sdk/internal/filter"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/client/v3/entity"
	"google.golang.org/protobuf/proto"
)

func compileFilter(schema *entity.Schema, expression string, templates map[string]*schemapb.TemplateValue) (string, []any, error) {
	values, err := decodeTemplates(templates)
	if err != nil {
		return "", nil, err
	}
	sql, args, err := filtercompiler.Compile(schema, expression, values)
	if err != nil {
		return "", nil, filterError(err)
	}
	return sql, args, nil
}

func filterError(err error) error {
	kind := ErrInvalidArgument
	if errors.Is(err, filtercompiler.ErrUnsupported) {
		kind = ErrUnsupported
	}
	return fmt.Errorf("%w: %v", kind, err)
}

func templateArrayItems[T any](message proto.Message, items []T, budget *int) ([]T, error) {
	if isNil(message) {
		return nil, ErrInvalidArgument
	}
	if err := onlyFields(message, "data"); err != nil {
		return nil, err
	}
	*budget -= len(items)
	if len(items) > 16384 || *budget < 0 {
		return nil, ErrInvalidArgument
	}
	return items, nil
}

func templateArray(value *schemapb.TemplateArrayValue, depth int, budget *int) (any, error) {
	if value == nil || isNil(value.Data) || depth > 64 || len(value.ProtoReflect().GetUnknown()) > 0 {
		return nil, ErrInvalidArgument
	}
	var result any
	var err error
	switch v := value.Data.(type) {
	case *schemapb.TemplateArrayValue_BoolData:
		result, err = templateArrayItems(v.BoolData, v.BoolData.GetData(), budget)
	case *schemapb.TemplateArrayValue_LongData:
		result, err = templateArrayItems(v.LongData, v.LongData.GetData(), budget)
	case *schemapb.TemplateArrayValue_DoubleData:
		result, err = templateArrayItems(v.DoubleData, v.DoubleData.GetData(), budget)
	case *schemapb.TemplateArrayValue_StringData:
		result, err = templateArrayItems(v.StringData, v.StringData.GetData(), budget)
	case *schemapb.TemplateArrayValue_ArrayData:
		children := v.ArrayData.GetData()
		if len(children) > 16384 {
			return nil, ErrInvalidArgument
		}
		children, err = templateArrayItems(v.ArrayData, children, budget)
		if err != nil {
			return nil, err
		}
		items := make([]any, len(children))
		for i, child := range children {
			decoded, err := templateArray(child, depth+1, budget)
			if err != nil {
				return nil, err
			}
			items[i] = decoded
		}
		return items, nil
	default:
		return nil, fmt.Errorf("%w: template array kind", ErrUnsupported)
	}
	if err != nil {
		return nil, err
	}
	return result, nil
}

func decodeTemplates(templates map[string]*schemapb.TemplateValue) (map[string]any, error) {
	if len(templates) > 1024 {
		return nil, ErrInvalidArgument
	}
	values := make(map[string]any, len(templates))
	budget := 32768
	for key, value := range templates {
		if value == nil || isNil(value.Val) || len(value.ProtoReflect().GetUnknown()) > 0 {
			return nil, ErrInvalidArgument
		}
		var decoded any
		switch v := value.Val.(type) {
		case *schemapb.TemplateValue_BoolVal:
			decoded = v.BoolVal
		case *schemapb.TemplateValue_Int64Val:
			decoded = v.Int64Val
		case *schemapb.TemplateValue_FloatVal:
			decoded = v.FloatVal
		case *schemapb.TemplateValue_StringVal:
			decoded = v.StringVal
		case *schemapb.TemplateValue_ArrayVal:
			var err error
			decoded, err = templateArray(v.ArrayVal, 0, &budget)
			if err != nil {
				return nil, err
			}
		default:
			return nil, fmt.Errorf("%w: template value kind", ErrUnsupported)
		}
		values[key] = decoded
	}

	return values, nil
}
