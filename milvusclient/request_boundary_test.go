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
	"strings"
	"testing"

	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
)

func boundarySparseInput(t *testing.T) (*entity.Collection, *column.ColumnSparseFloatVector) {
	t.Helper()
	field := entity.NewField().WithName("v").WithDataType(entity.FieldTypeSparseVector).WithDim(3).WithNullable(true)
	collection := &entity.Collection{Name: "docs", Schema: entity.NewSchema().WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).WithField(field)}
	populated, err := entity.NewSliceSparseEmbedding([]uint32{0, 2}, []float32{1, 0.5})
	require.NoError(t, err)
	empty, err := entity.NewSliceSparseEmbedding(nil, nil)
	require.NoError(t, err)
	builder, err := newResultColumnBuilder(field)
	require.NoError(t, err)
	for _, value := range []entity.SparseEmbedding{populated, nil, empty} {
		err = builder.append(value, value != nil)
		require.NoError(t, err)
	}
	result, err := builder.finish()
	require.NoError(t, err)
	col, ok := result.(*column.ColumnSparseFloatVector)
	require.Falsef(t, !ok, "expected official Sparse output, got %T", result)
	require.Falsef(t, len(col.Data()) != 3 || col.Data()[1] != nil, "%v", "fixture is not the official expanded nullable result")
	return collection, col
}

type boundarySparseState struct {
	nulls      []bool
	wire       [][]byte
	dataLength int
}

func boundarySparseSnapshot(t *testing.T, col *column.ColumnSparseFloatVector) boundarySparseState {
	t.Helper()
	result := boundarySparseState{dataLength: len(col.Data()), nulls: []bool{}, wire: [][]byte{}}
	for i := 0; i < col.Len(); i++ {
		null, err := col.IsNull(i)
		require.NoError(t, err)
		result.nulls = append(result.nulls, null)
		if null {
			result.wire = append(result.wire, nil)
			continue
		}
		value, err := col.Get(i)
		require.NoError(t, err)
		embedding, ok := value.(entity.SparseEmbedding)
		require.Falsef(t, !ok || embedding == nil, "%v", value)
		result.wire = append(result.wire, bytes.Clone(embedding.Serialize()))
	}
	return result
}
func TestWriteRequestBoundaryPreservesSparseReuse(t *testing.T) {
	for _, upsert := range []bool{false, true} {
		name := "InsertRequest"
		if upsert {
			name = "UpsertRequest"
		}
		t.Run(name, func(t *testing.T) {
			collection, col := boundarySparseInput(t)
			before := boundarySparseSnapshot(t, col)
			require.Equal(t, []bool{false, true, false}, before.nulls)
			require.Len(t, before.wire[0], 16)
			require.Empty(t, before.wire[2])
			build := func() ([]*schemapb.FieldData, error) {
				option := NewColumnBasedInsertOption("docs", column.NewColumnInt64("id", []int64{1, 2, 3}), col)
				if upsert {
					request, err := buildUpsertRequest(option, collection)
					if err != nil {
						require.Nil(t, request)
						return nil, err
					}
					require.EqualValues(t, 3, request.NumRows)
					require.Equal(t, "docs", request.CollectionName)
					return request.FieldsData, nil
				}
				request, err := buildInsertRequest(option, collection)
				if err != nil {
					require.Nil(t, request)
					return nil, err
				}
				require.EqualValues(t, 3, request.NumRows)
				require.Equal(t, "docs", request.CollectionName)
				return request.FieldsData, nil
			}
			_, err := build()
			require.ErrorIs(t, err, ErrInvalidArgument)
			require.Contains(t, err.Error(), "CompactNullableValues")
			require.Equal(t, before, boundarySparseSnapshot(t, col), "error path changed caller column")
			col.CompactNullableValues()
			require.Len(t, col.Data(), 2)
			fields, err := build()
			require.NoError(t, err)
			found := false
			for _, fd := range fields {
				if fd.FieldName == "v" {
					found = true
					require.NoError(t, validateSparseFieldData(collection.Schema.Fields[1], fd, 3))
				}
			}
			require.True(t, found, "Sparse field absent")
			after := boundarySparseSnapshot(t, col)
			require.Equal(t, before.nulls, after.nulls)
			require.Equal(t, before.wire, after.wire, "manual compaction changed NULL/empty/value rows")
		})
	}
}

type boundaryPanicInsert struct{ InsertOption }

func (boundaryPanicInsert) InsertRequest(*entity.Collection) (*milvuspb.InsertRequest, error) {
	panic("password=private-token-panic")
}

type boundaryPanicUpsert struct{ UpsertOption }

func (boundaryPanicUpsert) UpsertRequest(*entity.Collection) (*milvuspb.UpsertRequest, error) {
	panic("password=private-token-panic")
}
func TestWriteRequestBoundaryDoesNotExposePanicPayload(t *testing.T) {
	collection := &entity.Collection{}
	_, insertErr := buildInsertRequest(boundaryPanicInsert{}, collection)
	_, upsertErr := buildUpsertRequest(boundaryPanicUpsert{}, collection)
	for _, err := range []error{insertErr, upsertErr} {
		require.Falsef(t, !errors.Is(err, ErrInvalidArgument) || !strings.Contains(err.Error(), "CompactNullableValues") || strings.Contains(err.Error(), "private-token") || strings.Contains(err.Error(), "password="), "%v %v", "unsafe panic message", err)
	}
}
