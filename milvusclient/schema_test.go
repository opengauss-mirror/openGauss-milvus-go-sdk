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
	"errors"
	"fmt"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/stretchr/testify/require"
	"testing"
)

func TestCreateCollectionRejectsUnknownDefaultValue(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	for _, unknown := range []bool{false, true} {
		t.Run(fmt.Sprintf("unknown=%t", unknown), func(t *testing.T) {
			field := entity.NewField().WithName("age").WithDataType(entity.FieldTypeInt64).WithDefaultValueLong(18)
			if unknown {
				field.DefaultValue.ProtoReflect().SetUnknown([]byte{0xa0, 0x06, 0x01})
			}
			err := (&Client{}).CreateCollection(ctx, NewCreateCollectionOption("defaults", scalarSchema().WithField(field)))
			want := error(context.Canceled)
			if unknown {
				want = ErrUnsupported
			}
			require.ErrorIs(t, err, want)
		})
	}
}

func scalarSchema() *entity.Schema {
	return entity.NewSchema().WithField(entity.NewField().WithName("id").WithIsPrimaryKey(true).WithDataType(entity.FieldTypeInt64)).WithField(entity.NewField().WithName("vector").WithDataType(entity.FieldTypeFloatVector).WithDim(2))
}
func TestNullableJSONSchema(t *testing.T) {
	schema := scalarSchema().WithField(entity.NewField().WithName("payload").WithDataType(entity.FieldTypeJSON).WithNullable(true))
	_, ddl, err := validateSchema(schema.ProtoMessage())
	require.NoError(t, err)
	require.Contains(t, ddl, `"f102" JSONB`)
	require.Contains(t, ddl, `"_og_dynamic" JSONB NOT NULL DEFAULT '{}'::jsonb`)
}
func TestArraySchema(t *testing.T) {
	schema := scalarSchema().WithField(entity.NewField().WithName("tags").WithDataType(entity.FieldTypeArray).WithElementType(entity.FieldTypeVarChar).WithMaxCapacity(4).WithMaxLength(16))
	if _, _, err := validateSchema(schema.ProtoMessage()); err != nil {
		t.Fatal(err)
	}
}
func TestDefaultValueTypeMismatch(t *testing.T) {
	schema := scalarSchema().WithField(entity.NewField().WithName("age").WithDataType(entity.FieldTypeInt64).WithDefaultValueString("bad"))
	if _, _, err := validateSchema(schema.ProtoMessage()); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
}
func TestNullableOutputColumn(t *testing.T) {
	field := entity.NewField().WithName("age").WithDataType(entity.FieldTypeInt64).WithNullable(true)
	col, err := emptyColumn(field)
	require.NoError(t, err)
	require.Falsef(t, !col.Nullable(), "%v", "nullable field lost null metadata")
	err = col.AppendNull()
	require.NoError(t, err)
	null, err := col.IsNull(0)
	require.Falsef(t, err != nil || !null, "%v %v", null, err)
}
func TestJSONAndArrayEncoding(t *testing.T) {
	jsonField := entity.NewField().WithName("payload").WithDataType(entity.FieldTypeJSON)
	value, err := encodeValue(jsonField, []byte(`{"n":9007199254740993}`))
	require.NoError(t, err)
	require.Falsef(t, value != `{"n":9007199254740993}`, "%v %v", "JSON should bind as text", value)
	array := entity.NewField().WithName("values").WithDataType(entity.FieldTypeArray).WithElementType(entity.FieldTypeInt64).WithMaxCapacity(2)
	value, err = encodeValue(array, []int64{9007199254740993, -1})
	require.Falsef(t, err != nil || value != `[9007199254740993,-1]`, "%v %v", value, err)
	if _, err = encodeValue(array, []int64{1, 2, 3}); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
}

func TestRawArrayIntegerRange(t *testing.T) {
	field := entity.NewField().WithName("values").WithDataType(entity.FieldTypeArray).WithElementType(entity.FieldTypeInt8).WithMaxCapacity(4)
	data := &schemapb.FieldData{Type: schemapb.DataType_Array, FieldName: "values", Field: &schemapb.FieldData_Scalars{Scalars: &schemapb.ScalarField{Data: &schemapb.ScalarField_ArrayData{ArrayData: &schemapb.ArrayArray{ElementType: schemapb.DataType_Int8, Data: []*schemapb.ScalarField{{Data: &schemapb.ScalarField_IntData{IntData: &schemapb.IntArray{Data: []int32{128}}}}}}}}}}
	if err := validateRawInteger(field, data); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal("raw array narrowing accepted", err)
	}
}

func TestDynamicSchemaAndProjection(t *testing.T) {
	schema := scalarSchema().WithDynamicFieldEnabled(true)
	if _, _, err := validateSchema(schema.ProtoMessage()); err != nil {
		t.Fatal(err)
	}
	fields, err := projection(schema, []string{"color"})
	require.NoError(t, err)
	if textProjection(fields) != `"_og_dynamic"::text` {
		t.Fatal(textProjection(fields))
	}
	col, err := emptyColumn(fields[0])
	require.NoError(t, err)
	err = col.AppendValue([]byte(`{"color":"blue"}`))
	require.NoError(t, err)
	value, err := col.GetAsString(0)
	require.Falsef(t, err != nil || value != "blue", "%v %v", value, err)
}
func TestDynamicJSONRejectsStaticCollision(t *testing.T) {
	schema := scalarSchema().WithDynamicFieldEnabled(true)
	if _, err := validateDynamicJSON(schema, []byte(`{"id":1}`)); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
	if _, err := validateDynamicJSON(schema, []byte(`null`)); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
	if _, err := validateDynamicJSON(schema, []byte(`{"x":"中文'"}`)); err != nil {
		t.Fatal(err)
	}
}

func TestNullableJSONResultBuilder(t *testing.T) {
	// Hydration uses this builder to reject SQL NULL for required fields.
	required, err := newResultColumnBuilder(entity.NewField().WithName("payload").WithDataType(entity.FieldTypeJSON))
	require.NoError(t, err)
	require.Error(t, required.append(nil, false))

	field := entity.NewField().WithName("payload").WithDataType(entity.FieldTypeJSON).WithNullable(true)
	builder, err := newResultColumnBuilder(field)
	require.NoError(t, err)
	err = builder.append([]byte(`null`), true)
	require.NoError(t, err)
	err = builder.append(nil, false)
	require.NoError(t, err)
	col, err := builder.finish()
	require.Falsef(t, err != nil || col.Len() != 2, "%v %v", col, err)
	a, err := col.IsNull(0)
	require.Falsef(t, err != nil || a, "%v %v", a, err)
	b, err := col.IsNull(1)
	require.Falsef(t, err != nil || !b, "%v %v", b, err)
}
