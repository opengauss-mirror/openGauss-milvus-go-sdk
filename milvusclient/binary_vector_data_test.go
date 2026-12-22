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

	"github.com/milvus-io/milvus/client/v3/entity"
)

func TestBinarySchemaUsesFixedBitStorageAndNullable(t *testing.T) {
	for _, nullable := range []bool{false, true} {
		field := entity.NewField().WithName("v").WithDataType(entity.FieldTypeBinaryVector).WithDim(16).WithNullable(nullable)
		schema := entity.NewSchema().WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).WithField(field)
		got, columns, err := validateSchema(schema.ProtoMessage())
		require.Falsef(t, err != nil, "%v %v", nullable, err)
		wantColumn := `"f101" pg_catalog.bit(16)`
		if !nullable {
			wantColumn += " NOT NULL"
		}
		if columns[5] != wantColumn || got.Fields[1].DataType != entity.FieldTypeBinaryVector || got.Fields[1].Nullable != nullable {
			t.Fatal(columns, got.Fields[1])
		}
		field.WithDefaultValueString("0000000000000000")
		if _, _, err = validateSchema(schema.ProtoMessage()); !errors.Is(err, ErrInvalidArgument) {
			t.Fatal("vector default accepted", err)
		}
	}
	for _, dim := range []int64{-8, 0, 7, 8, 9, 16, 83886080, 83886088} {
		field := entity.NewField().WithName("v").WithDataType(entity.FieldTypeBinaryVector).WithDim(dim)
		_, err := fieldSQL(field.ProtoMessage())
		if dim == 8 || dim == 16 || dim == 83886080 {
			require.Falsef(t, err != nil, "%v %v", dim, err)
		} else if !errors.Is(err, ErrInvalidArgument) {
			t.Fatal(dim, err)
		}
	}
}

func TestBinaryValueAndResultCodecsKeepLeadingZeros(t *testing.T) {
	field := entity.NewField().WithName("v").WithDataType(entity.FieldTypeBinaryVector).WithDim(16).WithNullable(true)
	for _, raw := range [][]byte{{0, 0x80}, {0, 0}} {
		wantText := "0000000010000000"
		if raw[1] == 0 {
			wantText = "0000000000000000"
		}
		for _, input := range []any{raw, entity.BinaryVector(raw)} {
			got, err := encodeValue(field, input)
			require.Falsef(t, err != nil || got != wantText, "%v %v", got, err)
		}
		got, err := parseCell(field, wantText)
		require.NoError(t, err)
		vector, ok := got.(entity.BinaryVector)
		require.Falsef(t, !ok || !bytes.Equal(vector, raw), "expected official binary vector, got %T %v", got, got)
	}
	if got, err := encodeValue(field, nil); err != nil || got != nil {
		t.Fatal("nullable", got, err)
	}
	field.WithNullable(false)
	if _, err := encodeValue(field, nil); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal("nonnullable", err)
	}
	for _, bad := range []any{[]byte{}, []byte{0x80}, entity.Float16Vector{0, 0x3c}} {
		if _, err := encodeValue(field, bad); !errors.Is(err, ErrInvalidArgument) {
			t.Fatal(bad, err)
		}
	}
	for _, text := range []string{"", "00000000", "0000000000000002", "000000000000000 "} {
		if _, err := parseCell(field, text); !errors.Is(err, ErrInvalidArgument) {
			t.Fatal(text, err)
		}
	}
}

func TestBinaryCodecsRejectInvalidStoredDimension(t *testing.T) {
	for _, dim := range []int64{0, 7, 9, 83886088} {
		field := entity.NewField().WithName("v").WithDataType(entity.FieldTypeBinaryVector).WithDim(dim)
		if _, err := emptyBaseColumn(field); !errors.Is(err, ErrInvalidArgument) {
			t.Fatal("column", dim, err)
		}
		if _, err := encodeValue(field, []byte{0}); !errors.Is(err, ErrInvalidArgument) {
			t.Fatal("encode", dim, err)
		}
		if _, err := parseCell(field, "00000000"); !errors.Is(err, ErrInvalidArgument) {
			t.Fatal("parse", dim, err)
		}
	}
}
