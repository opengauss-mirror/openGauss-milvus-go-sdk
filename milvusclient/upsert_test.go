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
	"github.com/stretchr/testify/require"
	"reflect"
	"testing"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
	"google.golang.org/grpc"
	"google.golang.org/protobuf/encoding/protowire"
)

var _ interface {
	Upsert(context.Context, official.UpsertOption, ...grpc.CallOption) (official.UpsertResult, error)
} = (*Client)(nil)

func upsertTestSchema() *entity.Schema {
	return entity.NewSchema().WithName("upsert_test").WithDynamicFieldEnabled(true).WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).WithField(entity.NewField().WithName("small").WithDataType(entity.FieldTypeInt8).WithNullable(true)).WithField(entity.NewField().WithName("numbers").WithDataType(entity.FieldTypeArray).WithElementType(entity.FieldTypeInt64).WithMaxCapacity(8).WithNullable(true))
}
func TestUpsertMergePreservesMissingAndMergesDynamic(t *testing.T) {
	schema := upsertTestSchema()
	old := upsertRow{"id": int64(1), "small": int8(2), "numbers": []int64{1, 2}, "$meta": []byte(`{"keep":1,"change":"old"}`)}
	patch := upsertRow{"id": int64(1), "small": nil, "$meta": []byte(`{"change":null,"new":true}`)}
	got, err := mergeUpsertRow(schema, old, patch, nil)
	require.NoError(t, err)
	require.Falsef(t, got["small"] != nil || !reflect.DeepEqual(got["numbers"], []int64{1, 2}), "%v", got)
	if string(got["$meta"].([]byte)) != `{"change":null,"keep":1,"new":true}` {
		t.Fatal(string(got["$meta"].([]byte)))
	}
	require.Falsef(t, old["small"] != int8(2), "%v", "mutated previous version")
}
func TestUpsertArrayOperationsInOrder(t *testing.T) {
	schema := upsertTestSchema()
	old := upsertRow{"id": int64(1), "numbers": []int64{1, 2, 2}}
	got, err := mergeUpsertRow(schema, old, upsertRow{"numbers": []int64{2, 3}}, map[string]schemapb.FieldPartialUpdateOp_OpType{"numbers": schemapb.FieldPartialUpdateOp_ARRAY_APPEND})
	require.Falsef(t, err != nil || !reflect.DeepEqual(got["numbers"], []int64{1, 2, 2, 2, 3}), "%v %v", got, err)
	got, err = mergeUpsertRow(schema, got, upsertRow{"numbers": []int64{2}}, map[string]schemapb.FieldPartialUpdateOp_OpType{"numbers": schemapb.FieldPartialUpdateOp_ARRAY_REMOVE})
	require.Falsef(t, err != nil || !reflect.DeepEqual(got["numbers"], []int64{1, 3}), "%v %v", got, err)
	got, err = mergeUpsertRow(schema, got, upsertRow{"numbers": nil}, map[string]schemapb.FieldPartialUpdateOp_OpType{"numbers": schemapb.FieldPartialUpdateOp_ARRAY_APPEND})
	require.Falsef(t, err != nil || !reflect.DeepEqual(got["numbers"], []int64{1, 3}), "%v %v", got, err)
}
func TestUpsertDecodeRejectsNarrowOverflowAndValidityLoss(t *testing.T) {
	schema := upsertTestSchema()
	overflow := column.NewColumnInt8("small", []int8{1}).FieldData()
	overflow.GetScalars().GetIntData().Data[0] = 128
	if _, err := decodeUpsertRows(schema, []*schemapb.FieldData{overflow}, 1); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
	dynamic := column.NewColumnJSONBytes("$meta", [][]byte{[]byte(`{}`)}).WithIsDynamic(true).FieldData()
	dynamic.ValidData = []bool{false}
	if _, err := decodeUpsertRows(schema, []*schemapb.FieldData{dynamic}, 1); err == nil {
		t.Fatal("dynamic validity silently dropped")
	}
	unknown := column.NewColumnInt64("id", []int64{1}).FieldData()
	unknown.GetScalars().GetLongData().ProtoReflect().SetUnknown(protowire.AppendTag(nil, 999, protowire.VarintType))
	if _, err := decodeUpsertRows(schema, []*schemapb.FieldData{unknown}, 1); !errors.Is(err, ErrUnsupported) {
		t.Fatal(err)
	}
}
func TestUpsertFieldOperationsRequirePresentArray(t *testing.T) {
	schema := upsertTestSchema()
	for _, op := range []*schemapb.FieldPartialUpdateOp{
		{FieldName: "unknown", Op: schemapb.FieldPartialUpdateOp_ARRAY_APPEND},
		{FieldName: "small", Op: schemapb.FieldPartialUpdateOp_ARRAY_APPEND},
		{FieldName: "numbers", Op: schemapb.FieldPartialUpdateOp_OpType(99)},
	} {
		if _, err := upsertFieldOperations(schema, []*schemapb.FieldPartialUpdateOp{op}, upsertRow{"small": int8(1)}); err == nil {
			t.Fatal(op)
		}
	}
	if _, err := upsertFieldOperations(schema, []*schemapb.FieldPartialUpdateOp{{FieldName: "numbers", Op: schemapb.FieldPartialUpdateOp_ARRAY_APPEND}, {FieldName: "numbers", Op: schemapb.FieldPartialUpdateOp_ARRAY_REMOVE}}, upsertRow{"numbers": []int64{1}}); err == nil {
		t.Fatal("duplicate operations")
	}
}

func TestUpsertBoundaryValidation(t *testing.T) {
	var client *Client
	if _, err := client.Upsert(context.Background(), nil); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
	if _, err := client.Upsert(context.Background(), official.NewColumnBasedInsertOption("x"), grpc.WaitForReady(true)); !errors.Is(err, ErrUnsupported) {
		t.Fatal(err)
	}
}
func TestUpsertCompactNullablePayloads(t *testing.T) {
	schema := upsertTestSchema().WithField(entity.NewField().WithName("json").WithDataType(entity.FieldTypeJSON).WithNullable(true)).WithField(entity.NewField().WithName("sparse").WithDataType(entity.FieldTypeSparseVector).WithDim(3).WithNullable(true))
	empty, err := entity.NewSliceSparseEmbedding(nil, nil)
	require.NoError(t, err)
	value, err := entity.NewSliceSparseEmbedding([]uint32{0, 2}, []float32{1, 0.5})
	require.NoError(t, err)
	for _, rows := range [][]upsertRow{
		{{"id": int64(1)}, {"id": int64(2)}},
		{{"id": int64(1), "numbers": []int64{}, "json": []byte(`{}`), "sparse": empty}, {"id": int64(2)}, {"id": int64(3), "small": int8(7), "numbers": []int64{4}, "json": []byte(`{"x":1}`), "sparse": value}},
	} {
		fields := make([]*schemapb.FieldData, 0, len(schema.Fields))
		for _, field := range schema.Fields {
			builder, err := newResultColumnBuilder(field)
			require.NoError(t, err)
			for _, row := range rows {
				value := row[field.Name]
				require.NoError(t, builder.append(value, value != nil))
			}
			fields = append(fields, builder.fieldData())
		}
		decoded, err := decodeUpsertRows(schema, fields, len(rows))
		require.NoError(t, err)
		for i, row := range rows {
			for _, field := range schema.Fields {
				want, got := row[field.Name], decoded[i][field.Name]
				if field.DataType == entity.FieldTypeSparseVector && want != nil {
					require.Falsef(t, !reflect.DeepEqual(want.(entity.SparseEmbedding).Serialize(), got.(entity.SparseEmbedding).Serialize()), "row %d sparse payload changed", i)
				} else if !reflect.DeepEqual(want, got) {
					t.Fatalf("row %d field %s: want %#v, got %#v", i, field.Name, want, got)
				}
			}
		}
	}
}
func TestUpsertArrayCapacityRejectedAfterMerge(t *testing.T) {
	_, err := mergeUpsertRow(upsertTestSchema(), upsertRow{"numbers": make([]int64, 8)}, upsertRow{"numbers": []int64{1}}, map[string]schemapb.FieldPartialUpdateOp_OpType{"numbers": schemapb.FieldPartialUpdateOp_ARRAY_APPEND})
	require.Falsef(t, !errors.Is(err, ErrInvalidArgument), "%v", err)
}

func TestUpsertRejectsDuplicatePrimaryKeysBeforeMutation(t *testing.T) {
	schema := upsertTestSchema()
	if _, err := upsertKeys(schema, []upsertRow{{"id": int64(1)}, {"id": int64(1)}}); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
}

func TestUpsertAutoIDRequiresLocator(t *testing.T) {
	schema := upsertTestSchema().WithAutoID(true)
	schema.Fields[0].WithIsAutoID(true)
	if _, err := upsertKeys(schema, []upsertRow{{"small": int8(1)}}); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
}

func TestRemoveFromNullArrayIsRejected(t *testing.T) {
	schema := scalarSchema().WithField(entity.NewField().WithName("numbers").WithDataType(entity.FieldTypeArray).WithElementType(entity.FieldTypeInt64).WithMaxCapacity(8).WithNullable(true))
	_, err := mergeUpsertRow(schema, upsertRow{"numbers": nil}, upsertRow{"numbers": []int64{1}}, map[string]schemapb.FieldPartialUpdateOp_OpType{"numbers": schemapb.FieldPartialUpdateOp_ARRAY_REMOVE})
	require.Falsef(t, !errors.Is(err, ErrInvalidArgument), "%v", err)
}
