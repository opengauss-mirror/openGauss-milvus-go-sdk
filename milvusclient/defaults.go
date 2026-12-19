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
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/client/v3/entity"
)

func defaultValue(field *entity.Field) (any, error) {
	if field.DefaultValue == nil {
		if field.Nullable {
			return nil, nil
		}
		return nil, fmt.Errorf("%w: missing field %s", ErrInvalidArgument, field.Name)
	}
	var value any
	valid := false
	switch v := field.DefaultValue.Data.(type) {
	case *schemapb.ValueField_BoolData:
		value = v.BoolData
		valid = field.DataType == entity.FieldTypeBool
	case *schemapb.ValueField_IntData:
		switch field.DataType {
		case entity.FieldTypeInt8:
			if v.IntData >= -128 && v.IntData <= 127 {
				value = int8(v.IntData)
				valid = true
			}
		case entity.FieldTypeInt16:
			if v.IntData >= -32768 && v.IntData <= 32767 {
				value = int16(v.IntData)
				valid = true
			}
		case entity.FieldTypeInt32:
			value = v.IntData
			valid = true
		}
	case *schemapb.ValueField_LongData:
		value = v.LongData
		valid = field.DataType == entity.FieldTypeInt64
	case *schemapb.ValueField_FloatData:
		value = v.FloatData
		valid = field.DataType == entity.FieldTypeFloat
	case *schemapb.ValueField_DoubleData:
		value = v.DoubleData
		valid = field.DataType == entity.FieldTypeDouble
	case *schemapb.ValueField_StringData:
		value = v.StringData
		valid = field.DataType == entity.FieldTypeVarChar
	}
	if !valid {
		return nil, fmt.Errorf("%w: default value type or range for %s", ErrInvalidArgument, field.Name)
	}
	return encodeValue(field, value)
}
