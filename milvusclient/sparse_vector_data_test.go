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
	"testing"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus/client/v3/entity"
)

func TestSparseSchemaPersistsDefaultCapacityAtCreation(t *testing.T) {
	field := entity.NewField().WithName("v").WithDataType(entity.FieldTypeSparseVector).WithNullable(true)
	schema := entity.NewSchema().WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).WithField(field)
	wire := schema.ProtoMessage()
	got, columns, err := validateSchema(wire)
	require.NoError(t, err)
	if columns[5] != `"f101" JSONB` || columns[6] != `"f101_sparse" pg_catalog.sparsevec(1000000000)` || got.Fields[1].DataType != entity.FieldTypeSparseVector || !got.Fields[1].Nullable || got.Fields[1].TypeParams["dim"] != "1000000000" {
		t.Fatal(columns, got.Fields[1])
	}
	if len(wire.Fields[1].TypeParams) != 1 || wire.Fields[1].TypeParams[0].Key != "dim" || wire.Fields[1].TypeParams[0].Value != "1000000000" {
		t.Fatal("capacity not persisted in stored schema", wire.Fields[1])
	}
	if _, exists := field.TypeParams["dim"]; exists {
		t.Fatal("creation normalization changed caller field")
	}
}
func TestSparseSchemaExplicitCapacityAndErrors(t *testing.T) {
	for _, nullable := range []bool{false, true} {
		for _, capacity := range []int64{1, 3, 1000000000} {
			field := entity.NewField().WithName("v").WithDataType(entity.FieldTypeSparseVector).WithDim(capacity).WithNullable(nullable)
			schema := entity.NewSchema().WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).WithField(field)
			got, columns, err := validateSchema(schema.ProtoMessage())
			require.Falsef(t, err != nil, "%v %v %v", capacity, nullable, err)
			dim, err := got.Fields[1].GetDim()
			if err != nil || dim != capacity || got.Fields[1].Nullable != nullable {
				t.Fatal(got.Fields[1], err)
			}
			require.Falsef(t, !nullable && columns[5][len(columns[5])-9:] != " NOT NULL", "%v", columns)
		}
	}
	for _, capacity := range []int64{0, -1, 1000000001} {
		field := entity.NewField().WithName("v").WithDataType(entity.FieldTypeSparseVector).WithDim(capacity)
		if _, err := fieldSQL(field.ProtoMessage()); !errors.Is(err, ErrInvalidArgument) {
			t.Fatal(capacity, err)
		}
	}
	field := entity.NewField().WithName("v").WithDataType(entity.FieldTypeSparseVector).WithDim(3).WithDefaultValueString("{}")
	schema := entity.NewSchema().WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).WithField(field)
	if _, _, err := validateSchema(schema.ProtoMessage()); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal("vector default accepted", err)
	}
	wire := entity.NewField().WithName("v").WithDataType(entity.FieldTypeSparseVector).WithDim(3).ProtoMessage()
	wire.TypeParams = append(wire.TypeParams, &commonpb.KeyValuePair{Key: "drop_ratio_build", Value: "0.2"})
	if _, err := fieldSQL(wire); !errors.Is(err, ErrUnsupported) {
		t.Fatal("unknown sparse type parameter", err)
	}
}
func TestSparseCodecsRequireStoredCapacity(t *testing.T) {
	field := entity.NewField().WithName("v").WithDataType(entity.FieldTypeSparseVector)
	if _, err := fieldSQL(field.ProtoMessage()); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal("fieldSQL invented missing stored capacity", err)
	}
	if _, err := encodeValue(field, []byte{}); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal("encode invented missing stored capacity", err)
	}
	if _, err := parseCell(field, "{}/1000000000"); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal("parse invented missing stored capacity", err)
	}
	if _, err := emptyBaseColumn(field); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal("column invented missing stored capacity", err)
	}
}
func TestSparseValueAndResultCodecsKeepEmptySeparateFromNull(t *testing.T) {
	field := entity.NewField().WithName("v").WithDataType(entity.FieldTypeSparseVector).WithDim(3).WithNullable(true)
	embedding, err := entity.NewSliceSparseEmbedding([]uint32{0, 2}, []float32{1, 0.5})
	require.NoError(t, err)
	for _, value := range []any{embedding, embedding.Serialize()} {
		got, err := encodeValue(field, value)
		require.Falsef(t, err != nil || got != "{1:1,3:0.5}/3", "%v %v", got, err)
	}
	empty, err := entity.NewSliceSparseEmbedding(nil, nil)
	require.NoError(t, err)
	for _, value := range []any{empty, []byte{}} {
		got, err := encodeValue(field, value)
		require.Falsef(t, err != nil || got != "{}/3", "%v %v %v", "empty sparse changed to NULL", got, err)
	}
	if got, err := encodeValue(field, nil); err != nil || got != nil {
		t.Fatal("nullable", got, err)
	}
	for text, want := range map[string]string{`{"0":1,"2":0.5}`: "{1:1,3:0.5}/3", "{}": "{}/3"} {
		got, err := parseCell(field, text)
		require.NoError(t, err)
		sparse, ok := got.(entity.SparseEmbedding)
		require.Falsef(t, !ok || sparse == nil || sparse.FieldType() != entity.FieldTypeSparseVector, "%v", got)
		encoded, err := encodeValue(field, sparse)
		require.Falsef(t, err != nil || encoded != want, "%v %v", encoded, err)
	}
	field.WithNullable(false)
	if _, err = encodeValue(field, nil); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
	for _, text := range []string{"null", `{"0":null}`, `{"3":0}`, `{"1":NaN}`, `{"-1":1}`,
		`{"1":1,"01":2}`, `{"1":0,"1":1}`, `{"1":0,"\u0031":1}`, `{"00":0}`, `{"0":1}{}`, `{"0":1`} {
		if _, err = parseCell(field, text); !errors.Is(err, ErrConflict) {
			t.Fatal(text, err)
		}
	}
}

func TestSparseStoragePreservesExplicitZero(t *testing.T) {
	raw, search, err := sparseColumns(sparseWire([]uint32{0, 999999999}, []float32{0, 2}), 1000000000)
	require.NoError(t, err)
	require.JSONEq(t, `{"0":0,"999999999":2}`, raw)
	require.Equal(t, "{1000000000:2}/1000000000", search)
	got, err := parseSparseJSON(raw, 1000000000)
	require.NoError(t, err)
	require.Equal(t, 2, got.Len())
	pos, weight, ok := got.Get(0)
	require.True(t, ok)
	require.Zero(t, pos)
	require.Zero(t, weight)
}

func TestSparseStorageCoordinateLimitIncludesZeros(t *testing.T) {
	positions := make([]uint32, sparseMaxCoordinates+1)
	values := make([]float32, len(positions))
	for i := range positions {
		positions[i] = uint32(i)
	}
	raw, _, err := sparseColumns(sparseWire(positions[:sparseMaxCoordinates], values[:sparseMaxCoordinates]), 1000000000)
	require.NoError(t, err)
	_, err = parseSparseJSON(raw, 1000000000)
	require.NoError(t, err)
	_, err = sparseVectorText(sparseWire(positions[:sparseMaxCoordinates], values[:sparseMaxCoordinates]), 1000000000)
	require.NoError(t, err)
	_, err = sparseVectorText(sparseWire(positions, values), 1000000000)
	require.ErrorIs(t, err, ErrInvalidArgument)
	_, _, err = sparseColumns(sparseWire(positions, values), 1000000000)
	require.ErrorIs(t, err, ErrInvalidArgument)
	_, err = parseSparseJSON(raw[:len(raw)-1]+`,"999999":0}`, 1000000000)
	require.ErrorIs(t, err, ErrConflict)
}
