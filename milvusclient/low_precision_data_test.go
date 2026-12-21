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
	"bytes"
	"errors"
	"github.com/stretchr/testify/require"
	"testing"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
	"google.golang.org/protobuf/proto"
)

type lowPrecisionFixture struct {
	name string
	kind entity.FieldType
	raw  []byte
	text string
}

func lowPrecisionFixtures() []lowPrecisionFixture {
	return []lowPrecisionFixture{
		{"fp16", entity.FieldTypeFloat16Vector, []byte{0x00, 0x3c, 0x00, 0xc0, 0x00, 0x80, 0x01, 0x00}, "[1,-2,-0,5.9604645e-08]"},
		{"bf16", entity.FieldTypeBFloat16Vector, []byte{0x80, 0x3f, 0x00, 0xc0, 0x00, 0x80, 0x01, 0x00}, "[1,-2,-0,9.1835e-41]"},
	}
}

func TestLowPrecisionSchemaRetainsLogicalTypeAndNullable(t *testing.T) {
	for _, tc := range lowPrecisionFixtures() {
		for _, nullable := range []bool{false, true} {
			field := entity.NewField().WithName("v").WithDataType(tc.kind).WithDim(4).WithNullable(nullable)
			schema := entity.NewSchema().WithField(entity.NewField().WithName("id").WithIsPrimaryKey(true).WithDataType(entity.FieldTypeInt64)).WithField(field)
			got, columns, err := validateSchema(schema.ProtoMessage())
			if err != nil {
				t.Fatal(tc.name, nullable, err)
			}
			wantColumn := `"f101" pg_catalog.vector(4)`
			if !nullable {
				wantColumn += " NOT NULL"
			}
			if columns[5] != wantColumn || got.Fields[1].DataType != tc.kind || got.Fields[1].Nullable != nullable {
				t.Fatal(tc.name, columns, got.Fields[1])
			}
		}
		for _, dim := range []int64{0, -1, 1, 16000, 16001} {
			field := entity.NewField().WithName("v").WithDataType(tc.kind).WithDim(dim)
			_, err := fieldSQL(field.ProtoMessage())
			if dim >= 1 && dim <= 16000 {
				if err != nil {
					t.Fatal(tc.name, dim, err)
				}
			} else if !errors.Is(err, ErrInvalidArgument) {
				t.Fatal(tc.name, dim, err)
			}
		}
		field := entity.NewField().WithName("v").WithDataType(tc.kind).WithDim(4).WithDefaultValueFloat(1)
		schema := entity.NewSchema().WithField(entity.NewField().WithName("id").WithIsPrimaryKey(true).WithDataType(entity.FieldTypeInt64)).WithField(field)
		if _, _, err := validateSchema(schema.ProtoMessage()); !errors.Is(err, ErrInvalidArgument) {
			t.Fatal("vector default", tc.name, err)
		}
	}
}

func TestLowPrecisionValueAndResultCodecs(t *testing.T) {
	for _, tc := range lowPrecisionFixtures() {
		field := entity.NewField().WithName("v").WithDataType(tc.kind).WithDim(4).WithNullable(true)
		got, err := encodeValue(field, tc.raw)
		if err != nil || got != tc.text {
			t.Fatal(tc.name, got, err)
		}
		cell, err := parseCell(field, tc.text)
		if err != nil {
			t.Fatal(tc.name, err)
		}
		vector, ok := cell.(entity.Vector)
		if !ok || vector.FieldType() != tc.kind || !bytes.Equal(vector.Serialize(), tc.raw) {
			t.Fatalf("%s result %T: %v", tc.name, cell, cell)
		}
		got, err = encodeValue(field, vector)
		if err != nil || got != tc.text {
			t.Fatal("named input", tc.name, got, err)
		}
		if got, err = encodeValue(field, nil); err != nil || got != nil {
			t.Fatal("nullable", got, err)
		}
		field.WithNullable(false)
		if _, err = encodeValue(field, nil); !errors.Is(err, ErrInvalidArgument) {
			t.Fatal("required", err)
		}
		for _, text := range []string{"[]", "[1,2]", "[1,2,3,1.0001]", "[1,2,3,NaN]", "[1,2,3,+Inf]", "invalid"} {
			if _, err = parseCell(field, text); !errors.Is(err, ErrInvalidArgument) {
				t.Fatal(tc.name, text, err)
			}
		}
	}
}

func TestLowPrecisionOfficialCompactFieldData(t *testing.T) {
	for _, tc := range lowPrecisionFixtures() {
		for _, validity := range [][]bool{{true, false}, {false, false}} {
			field := entity.NewField().WithName("v").WithDataType(tc.kind).WithDim(4).WithNullable(true)
			field.ID = 111
			values := [][]byte(nil)
			if validity[0] {
				values = [][]byte{tc.raw}
			}
			var col column.Column
			var err error
			if tc.kind == entity.FieldTypeFloat16Vector {
				col, err = column.NewNullableColumnFloat16Vector("v", 4, values, validity)
			} else {
				col, err = column.NewNullableColumnBFloat16Vector("v", 4, values, validity)
			}
			require.NoError(t, err)
			schema := entity.NewSchema().WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).WithField(field)
			request, err := official.NewColumnBasedInsertOption("docs", column.NewColumnInt64("id", []int64{1, 2}), col).InsertRequest(&entity.Collection{Name: "docs", Schema: schema})
			require.Falsef(t, err != nil || request.NumRows != 2, "%v %v", request, err)
			for _, fd := range request.FieldsData {
				if fd.FieldName != "v" {
					continue
				}
				if err = validateLowPrecisionFieldData(field, fd, int(request.NumRows)); err != nil {
					t.Fatal(tc.name, validity, err)
				}
				fd.FieldId = field.ID
				if err = validateLowPrecisionFieldData(field, fd, int(request.NumRows)); err != nil {
					t.Fatal("explicit field ID", err)
				}
			}
		}
	}
}

func TestLowPrecisionFieldDataRejectsMalformedWire(t *testing.T) {
	for _, tc := range lowPrecisionFixtures() {
		field := entity.NewField().WithName("v").WithDataType(tc.kind).WithDim(4).WithNullable(true)
		field.ID = 111
		var base *schemapb.FieldData
		if tc.kind == entity.FieldTypeFloat16Vector {
			base = column.NewColumnFloat16Vector("v", 4, [][]byte{tc.raw}).FieldData()
		} else {
			base = column.NewColumnBFloat16Vector("v", 4, [][]byte{tc.raw}).FieldData()
		}
		base.ValidData = []bool{true, false}
		for _, test := range []struct {
			name   string
			mutate func(*schemapb.FieldData)
			want   error
		}{
			{"type", func(fd *schemapb.FieldData) { fd.Type = schemapb.DataType_FloatVector }, ErrInvalidArgument},
			{"name", func(fd *schemapb.FieldData) { fd.FieldName = "other" }, ErrInvalidArgument},
			{"ID", func(fd *schemapb.FieldData) { fd.FieldId = 112 }, ErrInvalidArgument},
			{"dim", func(fd *schemapb.FieldData) { fd.GetVectors().Dim = 3 }, ErrInvalidArgument},
			{"missing payload", func(fd *schemapb.FieldData) { fd.Field = nil }, ErrInvalidArgument},
			{"wrong oneof", func(fd *schemapb.FieldData) {
				fd.GetVectors().Data = &schemapb.VectorField_BinaryVector{BinaryVector: tc.raw}
			}, ErrInvalidArgument},
			{"short bitmap", func(fd *schemapb.FieldData) { fd.ValidData = []bool{true} }, ErrInvalidArgument},
			{"payload count", func(fd *schemapb.FieldData) { fd.ValidData = []bool{true, true} }, ErrInvalidArgument},
			{"payload for NULL", func(fd *schemapb.FieldData) { fd.ValidData = []bool{false, false} }, ErrInvalidArgument},
			{"trailing byte", func(fd *schemapb.FieldData) {
				if tc.kind == entity.FieldTypeFloat16Vector {
					v := fd.GetVectors().Data.(*schemapb.VectorField_Float16Vector)
					v.Float16Vector = append(v.Float16Vector, 1)
				} else {
					v := fd.GetVectors().Data.(*schemapb.VectorField_Bfloat16Vector)
					v.Bfloat16Vector = append(v.Bfloat16Vector, 1)
				}
			}, ErrInvalidArgument},
			{"nonfinite", func(fd *schemapb.FieldData) {
				if tc.kind == entity.FieldTypeFloat16Vector {
					copy(fd.GetVectors().GetFloat16Vector(), []byte{0, 0x7c})
				} else {
					copy(fd.GetVectors().GetBfloat16Vector(), []byte{0x80, 0x7f})
				}
			}, ErrInvalidArgument},
			{"unknown field", func(fd *schemapb.FieldData) { fd.ProtoReflect().SetUnknown([]byte{0xa0, 0x06, 0x01}) }, ErrUnsupported},
			{"unknown vector", func(fd *schemapb.FieldData) { fd.GetVectors().ProtoReflect().SetUnknown([]byte{0xa0, 0x06, 0x01}) }, ErrUnsupported},
		} {
			t.Run(tc.name+"/"+test.name, func(t *testing.T) {
				fd := proto.Clone(base).(*schemapb.FieldData)
				test.mutate(fd)
				if err := validateLowPrecisionFieldData(field, fd, 2); !errors.Is(err, test.want) {
					t.Fatal(err)
				}
			})
		}
		field.WithNullable(false)
		if err := validateLowPrecisionFieldData(field, base, 2); !errors.Is(err, ErrInvalidArgument) {
			t.Fatal("bitmap on required field", err)
		}
		if err := validateLowPrecisionFieldData(field, nil, 2); !errors.Is(err, ErrInvalidArgument) {
			t.Fatal("nil payload", err)
		}
		if err := validateLowPrecisionFieldData(nil, base, 2); !errors.Is(err, ErrInvalidArgument) {
			t.Fatal("nil field", err)
		}
	}
}

// Nullable row handling is shared; fixed bytes remain specific to each encoding.
func TestVectorNullableResultBuilders(t *testing.T) {
	empty, err := entity.NewSliceSparseEmbedding(nil, nil)
	require.NoError(t, err)
	populated, err := entity.NewSliceSparseEmbedding([]uint32{2}, []float32{0.5})
	require.NoError(t, err)
	type vectorCase struct {
		name   string
		kind   entity.FieldType
		dim    int64
		values []any
		bytes  [][]byte
		column any
	}
	cases := []vectorCase{
		{"binary", entity.FieldTypeBinaryVector, 16, []any{nil, entity.BinaryVector{0, 0x80}, nil}, [][]byte{nil, {0, 0x80}, nil}, &column.ColumnBinaryVector{}},
		{"sparse", entity.FieldTypeSparseVector, 3, []any{empty, nil, populated}, [][]byte{{}, nil, {2, 0, 0, 0, 0, 0, 0, 0x3f}}, &column.ColumnSparseFloatVector{}},
	}
	for _, tc := range lowPrecisionFixtures() {
		var value any = entity.Float16Vector(tc.raw)
		var prototype any = &column.ColumnFloat16Vector{}
		if tc.kind == entity.FieldTypeBFloat16Vector {
			value, prototype = entity.BFloat16Vector(tc.raw), &column.ColumnBFloat16Vector{}
		}
		cases = append(cases, vectorCase{tc.name, tc.kind, 4, []any{nil, value, nil}, [][]byte{nil, tc.raw, nil}, prototype})
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			field := entity.NewField().WithName("v").WithDataType(tc.kind).WithDim(tc.dim).WithNullable(true)
			for _, values := range [][]any{{}, {nil, nil}, tc.values} {
				builder, err := newResultColumnBuilder(field)
				require.NoError(t, err)
				for _, value := range values {
					require.NoError(t, builder.append(value, value != nil))
				}
				col, err := builder.finish()
				require.NoError(t, err)
				require.IsType(t, tc.column, col)
				require.Equal(t, len(values), col.Len())
				require.Equal(t, tc.kind, col.Type())
				require.True(t, col.Nullable())
				require.NoError(t, col.ValidateNullable())
				for i, value := range values {
					null, err := col.IsNull(i)
					require.NoError(t, err)
					require.Equal(t, value == nil, null)
					if value != nil {
						got, err := col.Get(i)
						require.NoError(t, err)
						vector, ok := got.(entity.Vector)
						require.True(t, ok)
						require.Equal(t, tc.kind, vector.FieldType())
						require.True(t, bytes.Equal(tc.bytes[i], vector.Serialize()))
					}
				}
			}
		})
	}
}

func TestLowPrecisionSchemaRejectsUnknownNestedParameters(t *testing.T) {
	for _, tc := range lowPrecisionFixtures() {
		field := entity.NewField().WithName("v").WithDataType(tc.kind).WithDim(4).ProtoMessage()
		field.TypeParams[0].ProtoReflect().SetUnknown([]byte{0xa0, 0x06, 0x01})
		if _, err := fieldSQL(field); !errors.Is(err, ErrUnsupported) {
			t.Fatal(tc.name, "unknown nested parameter ignored", err)
		}
		field = entity.NewField().WithName("v").WithDataType(tc.kind).WithDim(4).ProtoMessage()
		field.TypeParams = append(field.TypeParams, nil)
		if _, err := fieldSQL(field); !errors.Is(err, ErrInvalidArgument) {
			t.Fatal(tc.name, "nil nested parameter accepted", err)
		}
	}
}
