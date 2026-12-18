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
	"google.golang.org/protobuf/proto"
)

func TestBinaryVectorTextPreservesBitOrderAndWidth(t *testing.T) {
	for _, tc := range []struct {
		name string
		raw  []byte
		text string
	}{
		{"high bit first", []byte{0x80}, "10000000"},
		{"low bit last", []byte{0x01}, "00000001"},
		{"leading zero byte", []byte{0x00, 0x80}, "0000000010000000"},
		{"all zero", []byte{0x00, 0x00}, "0000000000000000"},
		{"mixed", []byte{0xa5, 0x03}, "1010010100000011"},
		{"all one", []byte{0xff, 0xff}, "1111111111111111"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			before := bytes.Clone(tc.raw)
			for _, value := range []any{tc.raw, entity.BinaryVector(tc.raw)} {
				text, err := binaryVectorText(value, len(tc.raw)*8)
				require.Falsef(t, err != nil || text != tc.text, "%v %v", text, err)
			}
			got, err := parseBinaryVector(tc.text, len(tc.raw)*8)
			require.Falsef(t, err != nil || !bytes.Equal(got, tc.raw) || got.Dim() != len(tc.raw)*8, "%v %v", got, err)
			require.Falsef(t, !bytes.Equal(tc.raw, before), "%v", "encoded input changed")
		})
	}
}

func TestBinaryVectorDimensionBoundaries(t *testing.T) {
	for _, dim := range []int{-8, 0, 7, 8, 9, 16, 83886072, 83886080, 83886088} {
		want := dim == 8 || dim == 16 || dim == 83886072 || dim == 83886080
		if got := validBinaryVectorDimension(dim); got != want {
			t.Fatalf("dim %d: %v, want %v", dim, got, want)
		}
	}
}

func TestBinaryVectorRejectsMalformedEncodedInput(t *testing.T) {
	for _, tc := range []struct {
		name  string
		value any
		dim   int
	}{
		{"nil", nil, 8},
		{"nil bytes", []byte(nil), 8},
		{"nil binary", entity.BinaryVector(nil), 8},
		{"empty", []byte{}, 8},
		{"short", []byte{0x80}, 16},
		{"long", entity.BinaryVector{0, 0x80}, 8},
		{"unaligned dimension", []byte{0x80}, 9},
		{"zero dimension", []byte{}, 0},
		{"negative dimension", []byte{}, -8},
		{"dimension above cap", []byte{0}, 83886088},
		{"maximum dimension needs full bytes", []byte{0}, 83886080},
		{"text", "10000000", 8},
		{"booleans", []bool{true, false}, 8},
		{"integer slice", []int{128}, 8},
		{"wrong named bytes", entity.Float16Vector{0, 0x3c}, 16},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := binaryVectorText(tc.value, tc.dim)
			require.Falsef(t, !errors.Is(err, ErrInvalidArgument) || got != "", "%v %v", got, err)
		})
	}
}

func TestBinaryVectorRejectsMalformedBitText(t *testing.T) {
	for _, tc := range []struct {
		name string
		text string
		dim  int
	}{
		{"empty", "", 8},
		{"short", "01", 8},
		{"long", "000000000", 8},
		{"nonbinary", "00000002", 8},
		{"space", "0000000 ", 8},
		{"newline", "0000000\n", 8},
		{"unicode", "000000é", 8},
		{"SQL literal wrapper", "B'00000000'", 8},
		{"zero dimension", "", 0},
		{"negative dimension", "", -8},
		{"unaligned dimension", "000000000", 9},
		{"dimension above cap", "", 83886088},
		{"maximum dimension needs full text", "0", 83886080},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := parseBinaryVector(tc.text, tc.dim)
			require.Falsef(t, !errors.Is(err, ErrInvalidArgument) || got != nil, "%v %v", got, err)
		})
	}
}

func TestBinaryVectorEveryByteRoundTrips(t *testing.T) {
	for value := 0; value <= 255; value++ {
		raw := []byte{0, byte(value)}
		text, err := binaryVectorText(raw, 16)
		require.Falsef(t, err != nil || len(text) != 16, "%v %v %v", value, text, err)
		got, err := parseBinaryVector(text, 16)
		require.Falsef(t, err != nil || !bytes.Equal(got, raw), "%v %v %v", value, got, err)
	}
}

func TestBinaryFieldDataOfficialCompactNullable(t *testing.T) {
	field := entity.NewField().WithName("v").WithDataType(entity.FieldTypeBinaryVector).WithDim(16).WithNullable(true)
	field.ID = 111
	for _, validity := range [][]bool{{true, false, true}, {false, false}, {}} {
		values := [][]byte(nil)
		for _, valid := range validity {
			if valid {
				values = append(values, []byte{0, 0x80})
			}
		}
		col, err := column.NewNullableColumnBinaryVector("v", 16, values, validity)
		require.NoError(t, err)
		fd := col.FieldData()
		if err = validateBinaryFieldData(field, fd, len(validity)); err != nil {
			t.Fatal(validity, err)
		}
		fd.FieldId = field.ID
		if err = validateBinaryFieldData(field, fd, len(validity)); err != nil {
			t.Fatal("matching field ID", err)
		}
		// Official results expand NULL slots. Reuse their public compaction API
		// before validating a result column as a new compact write payload.
		result, err := column.FieldDataColumn(fd, 0, -1)
		require.Falsef(t, err != nil || result.Len() != len(validity), "%v %v", result, err)
		result.CompactNullableValues()
		if err = validateBinaryFieldData(field, result.FieldData(), len(validity)); err != nil {
			t.Fatal("compacted official result", err)
		}
	}
	field.WithNullable(false)
	fd := column.NewColumnBinaryVector("v", 16, [][]byte{{0, 0}}).FieldData()
	if err := validateBinaryFieldData(field, fd, 1); err != nil {
		t.Fatal("all-zero non-NULL vector", err)
	}
}

func TestBinaryFieldDataRejectsMalformedWire(t *testing.T) {
	field := entity.NewField().WithName("v").WithDataType(entity.FieldTypeBinaryVector).WithDim(16).WithNullable(true)
	field.ID = 111
	col, err := column.NewNullableColumnBinaryVector("v", 16, [][]byte{{0, 0x80}}, []bool{true, false})
	require.NoError(t, err)
	base := col.FieldData()
	for _, tc := range []struct {
		name   string
		mutate func(*schemapb.FieldData)
		want   error
	}{
		{"type", func(fd *schemapb.FieldData) { fd.Type = schemapb.DataType_Float16Vector }, ErrInvalidArgument},
		{"name", func(fd *schemapb.FieldData) { fd.FieldName = "other" }, ErrInvalidArgument},
		{"field ID", func(fd *schemapb.FieldData) { fd.FieldId = 112 }, ErrInvalidArgument},
		{"dimension", func(fd *schemapb.FieldData) { fd.GetVectors().Dim = 8 }, ErrInvalidArgument},
		{"missing wrapper", func(fd *schemapb.FieldData) { fd.Field = nil }, ErrInvalidArgument},
		{"typed nil wrapper", func(fd *schemapb.FieldData) { fd.Field = (*schemapb.FieldData_Vectors)(nil) }, ErrInvalidArgument},
		{"wrong typed nil wrapper", func(fd *schemapb.FieldData) { fd.Field = (*schemapb.FieldData_Scalars)(nil) }, ErrInvalidArgument},
		{"nil vectors", func(fd *schemapb.FieldData) { fd.Field = &schemapb.FieldData_Vectors{} }, ErrInvalidArgument},
		{"missing oneof", func(fd *schemapb.FieldData) { fd.GetVectors().Data = nil }, ErrInvalidArgument},
		{"typed nil binary oneof", func(fd *schemapb.FieldData) { fd.GetVectors().Data = (*schemapb.VectorField_BinaryVector)(nil) }, ErrInvalidArgument},
		{"wrong oneof", func(fd *schemapb.FieldData) {
			fd.GetVectors().Data = &schemapb.VectorField_Float16Vector{Float16Vector: []byte{0, 0x3c}}
		}, ErrInvalidArgument},
		{"short bitmap", func(fd *schemapb.FieldData) { fd.ValidData = []bool{true} }, ErrInvalidArgument},
		{"too many valid rows", func(fd *schemapb.FieldData) { fd.ValidData = []bool{true, true} }, ErrInvalidArgument},
		{"bytes for NULL rows", func(fd *schemapb.FieldData) { fd.ValidData = []bool{false, false} }, ErrInvalidArgument},
		{"short payload", func(fd *schemapb.FieldData) {
			fd.GetVectors().Data.(*schemapb.VectorField_BinaryVector).BinaryVector = []byte{0x80}
		}, ErrInvalidArgument},
		{"long payload", func(fd *schemapb.FieldData) {
			fd.GetVectors().Data.(*schemapb.VectorField_BinaryVector).BinaryVector = []byte{0, 0x80, 0}
		}, ErrInvalidArgument},
		{"empty non-NULL payload", func(fd *schemapb.FieldData) {
			fd.GetVectors().Data.(*schemapb.VectorField_BinaryVector).BinaryVector = nil
		}, ErrInvalidArgument},
		{"unknown outer", func(fd *schemapb.FieldData) { fd.ProtoReflect().SetUnknown([]byte{0xa0, 0x06, 0x01}) }, ErrUnsupported},
		{"unknown inner", func(fd *schemapb.FieldData) { fd.GetVectors().ProtoReflect().SetUnknown([]byte{0xa0, 0x06, 0x01}) }, ErrUnsupported},
		{"dynamic flag", func(fd *schemapb.FieldData) { fd.IsDynamic = true }, ErrUnsupported},
	} {
		t.Run(tc.name, func(t *testing.T) {
			fd := proto.Clone(base).(*schemapb.FieldData)
			tc.mutate(fd)
			if err := validateBinaryFieldData(field, fd, 2); !errors.Is(err, tc.want) {
				t.Fatal(err)
			}
		})
	}
	field.WithNullable(false)
	if err = validateBinaryFieldData(field, base, 2); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal("bitmap on required field", err)
	}
	if err = validateBinaryFieldData(field, nil, 2); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal("nil field data", err)
	}
	if err = validateBinaryFieldData(nil, base, 2); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal("nil schema field", err)
	}
	if err = validateBinaryFieldData(field, base, -1); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal("negative row count", err)
	}
}

func TestBinaryFieldDataRejectsInvalidSchemaDimension(t *testing.T) {
	for _, dim := range []int64{-8, 0, 7, 9, 83886088} {
		field := entity.NewField().WithName("v").WithDataType(entity.FieldTypeBinaryVector).WithDim(dim)
		fd := column.NewColumnBinaryVector("v", int(dim), nil).FieldData()
		if err := validateBinaryFieldData(field, fd, 0); !errors.Is(err, ErrInvalidArgument) {
			t.Fatal(dim, err)
		}
	}
}

func TestBinaryFieldDataRequiredFieldRejectsTypedNilAndWrongSchemaType(t *testing.T) {
	field := entity.NewField().WithName("v").WithDataType(entity.FieldTypeBinaryVector).WithDim(16)
	fd := column.NewColumnBinaryVector("v", 16, [][]byte{{0, 0x80}}).FieldData()
	field.WithDataType(entity.FieldTypeFloat16Vector)
	if err := validateBinaryFieldData(field, fd, 1); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal("wrong schema type", err)
	}
	field.WithDataType(entity.FieldTypeBinaryVector)
	fd.Field = (*schemapb.FieldData_Vectors)(nil)
	if err := validateBinaryFieldData(field, fd, 1); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal("typed nil wrapper without NULL rows", err)
	}
	fd = column.NewColumnBinaryVector("v", 16, [][]byte{{0, 0x80}}).FieldData()
	fd.GetVectors().Data = (*schemapb.VectorField_BinaryVector)(nil)
	if err := validateBinaryFieldData(field, fd, 1); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal("typed nil payload without NULL rows", err)
	}
}
