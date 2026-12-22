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
	"encoding/base64"
	"encoding/json"
	"strconv"
	"strings"
	"testing"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"
)

func TestDefinitionSparseRoundTripAndCorruption(t *testing.T) {
	wire := entity.NewSchema().WithName("items").
		WithField(entity.NewField().WithName("id").WithIsPrimaryKey(true).WithDataType(entity.FieldTypeInt64)).
		WithField(entity.NewField().WithName("keywords").WithDataType(entity.FieldTypeSparseVector).WithDim(799).WithNullable(true)).ProtoMessage()
	wire.Fields[0].FieldID = 100
	wire.Fields[1].FieldID = 105
	wire.ProtoReflect().SetUnknown([]byte{0x80, 0x7d, 0x01})
	data, err := encodeDefinition(wire, collectionSQL{CollectionID: "9223372036854775807", NextFieldID: 108, SchemaRevision: 3, Partitions: map[string]bool{"_default": false, "archive": true}})
	require.NoError(t, err)
	var d collectionDefinition
	require.NoError(t, json.Unmarshal([]byte(data), &d))
	require.Equal(t, map[string]int{"105": 799}, d.SQL.SparseCapacity)
	raw, err := base64.StdEncoding.DecodeString(d.LogicalSchema)
	require.NoError(t, err)
	stored := new(schemapb.CollectionSchema)
	require.NoError(t, proto.Unmarshal(raw, stored))
	require.Empty(t, stored.Fields[1].TypeParams)
	restored, meta, id, err := decodeDefinition(data, "items", true)
	require.NoError(t, err)
	require.Equal(t, int64(9223372036854775807), id)
	require.Equal(t, int64(108), meta.NextFieldID)
	require.True(t, proto.Equal(wire, restored))
	for _, pair := range [][2]string{
		{`"format":1`, `"Format":1`},
		{`"sql":`, `"SQL":`},
		{`"partitions":`, `"Partitions":{"newpart":true},"partitions":`},
		{`"partitions":`, `"Partitions":`},
		{`"sparseCapacity":`, `"SparseCapacity":`},
		{`"format":1`, `"format":2`}, {`"105":799`, `"105":0`}, {`"105":799`, `"105":1,"105":799`}, {`"_default":false`, `"_default":null`}, {`"nextFieldId":108`, `"nextFieldId":105`}, {`"consistencyLevel":0,`, ""}} {
		damaged := strings.Replace(data, pair[0], pair[1], 1)
		require.NotEqual(t, data, damaged)
		_, _, _, err = decodeDefinition(damaged, "items", true)
		require.ErrorIs(t, err, ErrConflict)
	}
	_, _, _, err = decodeDefinition(data, "items", false)
	require.ErrorIs(t, err, ErrConflict)
}

func TestDefinitionPreservesAssignedBM25FunctionID(t *testing.T) {
	wire, _, err := prepareBM25Schema(bm25TestWire())
	require.NoError(t, err)
	for i, field := range wire.Fields {
		field.FieldID = int64(100 + i)
	}
	wire, _, err = bindBM25FunctionIDs(wire)
	require.NoError(t, err)
	wire.Functions[0].Id = 1000
	data, err := newDefinition(wire, 2)
	require.NoError(t, err)
	restored, _, _, err := decodeDefinition(data, wire.Name, false)
	require.NoError(t, err)
	require.NoError(t, validateManagedFieldSchema(restored))
	require.True(t, proto.Equal(wire, restored))
}

func TestStoredBM25ExtensionsSurviveRoundTrip(t *testing.T) {
	wire, _, err := prepareBM25Schema(bm25TestWire())
	require.NoError(t, err)
	for i, f := range wire.Fields {
		f.FieldID = 100 + int64(i)
	}
	wire, _, err = bindBM25FunctionIDs(wire)
	require.NoError(t, err)
	for _, msg := range []proto.Message{wire, wire.Fields[1], wire.Functions[0]} {
		msg.ProtoReflect().SetUnknown([]byte{0x80, 0x7d, 0x01})
	}
	data, err := newDefinition(wire, 2)
	require.NoError(t, err)
	restored, meta, _, err := decodeDefinition(data, wire.Name, false)
	require.NoError(t, err)
	require.NoError(t, validateManagedFieldSchema(restored))
	meta.Partitions["archive"] = false
	data, err = encodeDefinition(restored, meta)
	require.NoError(t, err)
	again, _, _, err := decodeDefinition(data, wire.Name, false)
	require.NoError(t, err)
	require.True(t, proto.Equal(wire, again))
	restored.Functions[0].InputFieldIds = []int64{999}
	data, err = encodeDefinition(restored, meta)
	require.NoError(t, err)
	_, _, _, err = decodeDefinition(data, wire.Name, false)
	require.ErrorIs(t, err, ErrConflict)
}

func TestSharedLogicalSchemaEncodingBudget(t *testing.T) {
	wire := entity.NewSchema().WithName("items").
		WithField(entity.NewField().WithName("id").WithIsPrimaryKey(true).WithDataType(entity.FieldTypeInt64)).
		WithField(entity.NewField().WithName("v").WithDataType(entity.FieldTypeFloatVector).WithDim(2)).ProtoMessage()
	wire.Fields[0].FieldID = 100
	wire.Fields[1].FieldID = 101
	wire.Description = strings.Repeat("x", 3*1024*1024-proto.Size(wire)-5)
	data, err := newDefinition(wire, 2)
	require.NoError(t, err)
	_, _, _, err = decodeDefinition(data, wire.Name, false)
	require.NoError(t, err)
	wire.Description += "x"
	_, err = newDefinition(wire, 2)
	require.ErrorIs(t, err, ErrInvalidArgument)
	wire.Description = ""
	wire.Fields[1].Nullable = true
	data, err = newDefinition(wire, 2)
	require.NoError(t, err)
	_, _, _, err = decodeDefinition(data, wire.Name, false)
	require.ErrorIs(t, err, ErrConflict)
}

func TestPeerPartitionNamesAreLogicalIdentifiers(t *testing.T) {
	for _, n := range []int{63, 64, 255, 256} {
		name := strings.Repeat("a", n)
		require.Equal(t, n <= 63, validPhysicalName(name))
		require.Equal(t, n <= 255, validName(name))
		require.Equal(t, n <= 255, validFieldReference(name))
	}
}

func TestSharedSchemaBeyondGoCreationLimit(t *testing.T) {
	schema := entity.NewSchema().WithName("items").
		WithField(entity.NewField().WithName("id").WithIsPrimaryKey(true).WithDataType(entity.FieldTypeInt64)).
		WithField(entity.NewField().WithName("v").WithDataType(entity.FieldTypeFloatVector).WithDim(2))
	for i := 0; i < 63; i++ {
		schema.WithField(entity.NewField().WithName("f" + strconv.Itoa(i)).WithDataType(entity.FieldTypeInt64))
	}
	wire := schema.ProtoMessage()
	_, _, err := validateSchema(wire)
	require.ErrorIs(t, err, ErrInvalidArgument)
	for i, field := range wire.Fields {
		field.FieldID = int64(100 + i)
	}
	data, err := newDefinition(wire, 2)
	require.NoError(t, err)
	got, _, _, err := decodeDefinition(data, wire.Name, false)
	require.NoError(t, err)
	require.Len(t, got.Fields, 65)
}

func TestStoredSchemaRejectsAmbiguousTypeParams(t *testing.T) {
	wire := entity.NewSchema().WithName("items").
		WithField(entity.NewField().WithName("id").WithIsPrimaryKey(true).WithDataType(entity.FieldTypeVarChar).WithMaxLength(8)).
		WithField(entity.NewField().WithName("v").WithDataType(entity.FieldTypeFloatVector).WithDim(2)).ProtoMessage()
	wire.Fields[0].FieldID = 100
	wire.Fields[1].FieldID = 101
	for _, key := range []string{"max_length", "unsupported"} {
		broken := proto.Clone(wire).(*schemapb.CollectionSchema)
		f := broken.Fields[0]
		f.TypeParams = append(f.TypeParams, &commonpb.KeyValuePair{Key: key, Value: "80"})
		data, err := newDefinition(broken, 2)
		require.NoError(t, err)
		_, _, _, err = decodeDefinition(data, wire.Name, false)
		require.ErrorIs(t, err, ErrConflict, key)
	}
}

func TestStoredSchemaRejectsUnsupportedWriteSemantics(t *testing.T) {
	wire := entity.NewSchema().WithName("items").
		WithField(entity.NewField().WithName("id").WithIsPrimaryKey(true).WithDataType(entity.FieldTypeInt64)).
		WithField(entity.NewField().WithName("v").WithDataType(entity.FieldTypeFloatVector).WithDim(2)).
		WithField(entity.NewField().WithName("score").WithDataType(entity.FieldTypeInt64).WithDefaultValueLong(9)).ProtoMessage()
	for i, f := range wire.Fields {
		f.FieldID = int64(100 + i)
	}
	data, err := newDefinition(wire, 2)
	require.NoError(t, err)
	_, _, _, err = decodeDefinition(data, wire.Name, false)
	require.NoError(t, err)
	for _, dim := range []int64{-1, 0, 16001} {
		broken := proto.Clone(wire).(*schemapb.CollectionSchema)
		field := entity.NewField().WithName("v").WithDataType(entity.FieldTypeFloatVector)
		if dim >= 0 {
			field.WithDim(dim)
		}
		broken.Fields[1] = field.ProtoMessage()
		broken.Fields[1].FieldID = 101
		damaged, err := newDefinition(broken, 2)
		require.NoError(t, err)
		_, _, _, err = decodeDefinition(damaged, wire.Name, false)
		require.ErrorIs(t, err, ErrConflict, "dim %d", dim)
	}
	wire.Fields[2].IsPartitionKey = true
	partitioned, err := newDefinition(wire, 2)
	require.NoError(t, err)
	_, _, _, err = decodeDefinition(partitioned, wire.Name, false)
	require.ErrorIs(t, err, ErrConflict)
	wire.Fields[2].IsPartitionKey = false
	wire.Fields[2].DefaultValue.ProtoReflect().SetUnknown([]byte{0x80, 0x7d, 0x01})
	data, err = newDefinition(wire, 2)
	require.NoError(t, err)
	_, _, _, err = decodeDefinition(data, wire.Name, false)
	require.ErrorIs(t, err, ErrConflict)
}
