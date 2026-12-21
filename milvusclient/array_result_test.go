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
	"github.com/stretchr/testify/require"
	"reflect"
	"testing"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/client/v3/entity"
)

func TestArrayResultColumnPreservesTypeAndNullability(t *testing.T) {
	tests := []struct {
		elementType entity.FieldType
		empty       any
	}{
		{entity.FieldTypeBool, []bool{}},
		{entity.FieldTypeInt8, []int8{}},
		{entity.FieldTypeInt16, []int16{}},
		{entity.FieldTypeInt32, []int32{}},
		{entity.FieldTypeInt64, []int64{}},
		{entity.FieldTypeFloat, []float32{}},
		{entity.FieldTypeDouble, []float64{}},
		{entity.FieldTypeVarChar, []string{}},
	}
	for _, tt := range tests {
		t.Run(tt.elementType.String(), func(t *testing.T) {
			field := entity.NewField().WithName("values").WithDataType(entity.FieldTypeArray).
				WithElementType(tt.elementType).WithNullable(true)
			empty, err := emptyColumn(field)
			require.NoError(t, err)
			array := empty.FieldData().GetScalars().GetArrayData()
			if empty.Name() != field.Name || empty.Type() != entity.FieldTypeArray ||
				empty.Len() != 0 || !empty.Nullable() ||
				array == nil || array.GetElementType() != schemapb.DataType(tt.elementType) {
				t.Fatalf("unexpected empty array column: %#v", empty.FieldData())
			}

			builder, err := newResultColumnBuilder(field)
			require.NoError(t, err)
			err = builder.append(tt.empty, true)
			require.NoError(t, err)
			err = builder.append(nil, false)
			require.NoError(t, err)
			result, err := builder.finish()
			require.NoError(t, err)
			value, err := result.Get(0)
			if err != nil || reflect.TypeOf(value) != reflect.TypeOf(tt.empty) || reflect.ValueOf(value).Len() != 0 {
				t.Fatalf("expected valid empty %T, got %#v (%v)", tt.empty, value, err)
			}
			if isNull, err := result.IsNull(1); err != nil || !isNull {
				t.Fatalf("expected NULL after empty array, got %v (%v)", isNull, err)
			}
		})
	}
}

func TestArrayResultColumnRejectsUnsupportedElementTypes(t *testing.T) {
	for _, elementType := range []entity.FieldType{
		entity.FieldTypeString, entity.FieldTypeJSON, entity.FieldTypeArray, entity.FieldTypeFloatVector,
	} {
		field := entity.NewField().WithName("values").WithDataType(entity.FieldTypeArray).WithElementType(elementType)
		if col, err := emptyColumn(field); col != nil || !errors.Is(err, ErrUnsupported) {
			t.Errorf("%v: expected ErrUnsupported, got %v (%v)", elementType, col, err)
		}
	}
}
