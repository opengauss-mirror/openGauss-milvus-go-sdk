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
	"encoding/binary"
	"errors"
	"fmt"
	"github.com/stretchr/testify/require"
	"math"
	"strings"
	"testing"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
	"google.golang.org/protobuf/proto"
)

func sparseWire(positions []uint32, values []float32) []byte {
	result := make([]byte, 8*len(positions))
	for i, pos := range positions {
		binary.LittleEndian.PutUint32(result[8*i:], pos)
		binary.LittleEndian.PutUint32(result[8*i+4:], math.Float32bits(values[i]))
	}
	return result
}
func TestSparseVectorSQLUsesOneBasedCoordinatesAndPreservesInput(t *testing.T) {
	raw := sparseWire([]uint32{2, 0, 1}, []float32{0.5, 1, float32(math.Copysign(0, -1))})
	before := bytes.Clone(raw)
	got, err := sparseVectorText(raw, 3)
	require.Falsef(t, err != nil || got != "{1:1,3:0.5}/3", "%v %v", got, err)
	require.Falsef(t, !bytes.Equal(raw, before), "%v", "wire input mutated")
	embedding, err := entity.NewSliceSparseEmbedding([]uint32{2, 0, 1}, []float32{0.5, 1, 0})
	require.NoError(t, err)
	before = embedding.Serialize()
	got, err = sparseVectorText(embedding, 3)
	require.Falsef(t, err != nil || got != "{1:1,3:0.5}/3", "%v %v", got, err)
	require.Falsef(t, !bytes.Equal(embedding.Serialize(), before), "%v", "embedding input mutated")
}
func TestSparseVectorEmptyIsNonNullAndNeverDensifies(t *testing.T) {
	empty, err := entity.NewSliceSparseEmbedding(nil, nil)
	require.NoError(t, err)
	for _, value := range []any{[]byte(nil), []byte{}, empty} {
		got, err := sparseVectorText(value, 1000000000)
		require.Falsef(t, err != nil || got != "{}/1000000000", "%v %v", got, err)
	}
	got, err := sparseVectorText(sparseWire([]uint32{999999999}, []float32{1}), 1000000000)
	require.Falsef(t, err != nil || got != "{1000000000:1}/1000000000", "%v %v", got, err)
	parsed, err := parseSparseVector("{}/1000000000", 1000000000)
	require.Falsef(t, err != nil || parsed == nil || parsed.Len() != 0, "%v %v", parsed, err)
	parsed, err = parseSparseVector("{1000000000:1}/1000000000", 1000000000)
	require.Falsef(t, err != nil || parsed == nil || parsed.Len() != 1, "%v %v", parsed, err)
	pos, value, ok := parsed.Get(0)
	require.Falsef(t, !ok || pos != 999999999 || value != 1, "%v %v %v", pos, value, ok)
}
func TestSparseVectorTextRejectsMalformedValuesBeforePruning(t *testing.T) {
	cases := []struct {
		name     string
		value    any
		capacity int
	}{
		{"nil", nil, 3}, {"wrong value", []float32{1}, 3}, {"map not wire", map[uint32]float32{0: 1}, 3},
		{"capacity zero", []byte{}, 0}, {"capacity negative", []byte{}, -1}, {"capacity too large", []byte{}, 1000000001},
		{"short wire", []byte{0}, 3}, {"seven bytes", make([]byte, 7), 3}, {"nine bytes", make([]byte, 9), 3},
		{"out of range zero", sparseWire([]uint32{3}, []float32{0}), 3},
		{"uint32 max zero", sparseWire([]uint32{math.MaxUint32}, []float32{0}), 1000000000},
		{"duplicate zero", sparseWire([]uint32{1, 1}, []float32{0, 1}), 3},
		{"duplicate negative zero", sparseWire([]uint32{1, 1}, []float32{float32(math.Copysign(0, -1)), 0}), 3},
		{"NaN", sparseWire([]uint32{0}, []float32{float32(math.NaN())}), 3},
		{"positive Inf", sparseWire([]uint32{0}, []float32{float32(math.Inf(1))}), 3},
		{"negative Inf", sparseWire([]uint32{0}, []float32{float32(math.Inf(-1))}), 3},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := sparseVectorText(tc.value, tc.capacity)
			require.Falsef(t, !errors.Is(err, ErrInvalidArgument) || got != "", "%v %v", got, err)
		})
	}
}
func TestSparseVectorNnzLimitCountsAfterZeroPruning(t *testing.T) {
	positions := make([]uint32, 16001)
	values := make([]float32, 16001)
	for i := range positions {
		positions[i] = uint32(i)
		values[i] = 1
	}
	if _, err := sparseVectorText(sparseWire(positions, values), 1000000000); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal("16001 nonzero accepted", err)
	}
	values[16000] = 0
	got, err := sparseVectorText(sparseWire(positions, values), 1000000000)
	require.Falsef(t, err != nil || !strings.HasPrefix(got, "{1:1,2:1,") || !strings.HasSuffix(got, ",16000:1}/1000000000"), "%v %v", "16000 nonzero plus zero", err)
	for i := range values {
		values[i] = 0
	}
	got, err = sparseVectorText(sparseWire(positions, values), 1000000000)
	require.Falsef(t, err != nil || got != "{}/1000000000", "%v %v %v", "zero entries counted as nonzero", got, err)
}
func TestSparseVectorParseReturnsOfficialSortedEmbedding(t *testing.T) {
	text := " { 3 : 0.5 , 1 : 1 , 2 : -0 } / 3 "
	got, err := parseSparseVector(text, 3)
	require.Falsef(t, err != nil || got == nil || got.FieldType() != entity.FieldTypeSparseVector || got.Len() != 2 || got.Dim() != 3, "%v %v", got, err)
	for i, want := range []struct {
		pos   uint32
		value float32
	}{{0, 1}, {2, 0.5}} {
		pos, value, ok := got.Get(i)
		require.Falsef(t, !ok || pos != want.pos || math.Float32bits(value) != math.Float32bits(want.value), "%v %v %v %v", i, pos, value, ok)
	}
	if !bytes.Equal(got.Serialize(), sparseWire([]uint32{0, 2}, []float32{1, 0.5})) {
		t.Fatal("unexpected official wire", got.Serialize())
	}
	require.Falsef(t, text != " { 3 : 0.5 , 1 : 1 , 2 : -0 } / 3 ", "%v", "input changed")
}
func TestSparseVectorParseRejectsCorruption(t *testing.T) {
	for _, text := range []string{"", "not sparse", "{}/", "{}/0", "{}/-3", "{}/4", "{}/3/3", "[]/3", "{}/1000000001", "{0:1}/3", "{4:0}/3", "{-1:0}/3", "{4294967296:0}/3", "{1.5:1}/3", "{1:NaN}/3", "{1:+Inf}/3", "{1:-Inf}/3", "{1:1e40}/3", "{1:}/3", "{1}/3", "{1:1:2}/3", "{,}/3", "{1:1,}/3", "{1:0,1:1}/3", "{1:-0,1:0}/3"} {
		t.Run(text, func(t *testing.T) {
			got, err := parseSparseVector(text, 3)
			require.Falsef(t, !errors.Is(err, ErrInvalidArgument) || got != nil, "%v %v", got, err)
		})
	}
	for _, capacity := range []int{-1, 0, 1000000001} {
		if got, err := parseSparseVector("{}/3", capacity); !errors.Is(err, ErrInvalidArgument) || got != nil {
			t.Fatal(capacity, got, err)
		}
	}
}
func TestSparseVectorParseNnzLimitAfterZeroPruning(t *testing.T) {
	entries := make([]string, 16001)
	for i := range entries {
		entries[i] = fmt.Sprintf("%d:1", i+1)
	}
	if _, err := parseSparseVector("{"+strings.Join(entries, ",")+"}/1000000000", 1000000000); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
	entries[16000] = "16001:0"
	got, err := parseSparseVector("{"+strings.Join(entries, ",")+"}/1000000000", 1000000000)
	require.Falsef(t, err != nil || got.Len() != 16000, "%v %v", got, err)
}
func TestSparseVectorSignedFloat32BitsRoundTrip(t *testing.T) {
	values := []float32{math.Float32frombits(1), -math.MaxFloat32, math.Float32frombits(0x3f800001), -1.25, 0.1}
	positions := []uint32{0, 1, 2, 3, 4}
	raw := sparseWire(positions, values)
	text, err := sparseVectorText(raw, 5)
	require.NoError(t, err)
	parsed, err := parseSparseVector(text, 5)
	require.Falsef(t, err != nil || !bytes.Equal(parsed.Serialize(), raw), "%v %v %v", text, parsed, err)
}

func TestSparseVectorAcceptsSignedOfficialEmbedding(t *testing.T) {
	embedding, err := entity.NewSliceSparseEmbedding([]uint32{7, 8}, []float32{-1, 2})
	require.NoError(t, err)
	text, err := sparseVectorText(embedding, 9)
	require.Falsef(t, err != nil || text != "{8:-1,9:2}/9", "%v %v", text, err)
}

func sparseFieldDataFixture() (*entity.Field, *schemapb.FieldData) {
	field := entity.NewField().WithName("v").WithDataType(entity.FieldTypeSparseVector).WithDim(3).WithNullable(true)
	field.ID = 111
	raw := sparseWire([]uint32{0, 2}, []float32{1, 0.5})
	fd := &schemapb.FieldData{Type: schemapb.DataType_SparseFloatVector, FieldName: "v", ValidData: []bool{true, false}, Field: &schemapb.FieldData_Vectors{Vectors: &schemapb.VectorField{Dim: 3, Data: &schemapb.VectorField_SparseFloatVector{SparseFloatVector: &schemapb.SparseFloatArray{Dim: 3, Contents: [][]byte{raw}}}}}}
	return field, fd
}
func TestSparseFieldDataOfficialNullableCompactInput(t *testing.T) {
	field, _ := sparseFieldDataFixture()
	embedding, err := entity.NewSliceSparseEmbedding([]uint32{0, 2}, []float32{1, 0.5})
	require.NoError(t, err)
	empty, err := entity.NewSliceSparseEmbedding(nil, nil)
	require.NoError(t, err)
	for _, tc := range []struct {
		name     string
		values   []entity.SparseEmbedding
		valid    []bool
		wantRows int
	}{
		{"mixed", []entity.SparseEmbedding{embedding, empty}, []bool{true, false, true}, 2},
		{"all null", nil, []bool{false, false}, 0},
		{"empty sparse row", []entity.SparseEmbedding{empty}, []bool{true}, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			col, err := column.NewNullableColumnSparseFloatVector("v", tc.values, tc.valid)
			require.NoError(t, err)
			ids := make([]int64, len(tc.valid))
			for i := range ids {
				ids[i] = int64(i + 1)
			}
			schema := entity.NewSchema().WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).WithField(field)
			request, err := official.NewColumnBasedInsertOption("docs", column.NewColumnInt64("id", ids), col).InsertRequest(&entity.Collection{Name: "docs", Schema: schema})
			require.NoError(t, err)
			var fd *schemapb.FieldData
			for _, data := range request.FieldsData {
				if data.FieldName == "v" {
					fd = data
				}
			}
			require.Falsef(t, fd == nil || len(fd.GetVectors().GetSparseFloatVector().Contents) != tc.wantRows, "%v %v", "compact row count", fd)
			before := proto.Clone(fd)
			err = validateSparseFieldData(field, fd, len(tc.valid))
			require.NoError(t, err)
			require.Falsef(t, !proto.Equal(before, fd), "%v", "validator mutated input")
			// 官方 v3.0.0 解码为 expanded nullable 后，FieldData 的 max Dim 计算会访问
			// NULL embedding。必须先调用官方 CompactNullableValues；不在此改结果包装。
			decoded, err := column.FieldDataColumn(fd, 0, -1)
			require.NoError(t, err)
			decoded.CompactNullableValues()
			roundtrip := decoded.FieldData()
			if err = validateSparseFieldData(field, roundtrip, len(tc.valid)); err != nil {
				t.Fatal("compacted nullable roundtrip", err)
			}
		})
	}
}
func TestSparseFieldDataBatchDimensionIsNotCapacity(t *testing.T) {
	field, fd := sparseFieldDataFixture()
	for _, vectorDim := range []int64{0, 1, 3} {
		for _, arrayDim := range []int64{0, 1, 3} {
			data := proto.Clone(fd).(*schemapb.FieldData)
			data.GetVectors().Dim = vectorDim
			data.GetVectors().GetSparseFloatVector().Dim = arrayDim
			if err := validateSparseFieldData(field, data, 2); err != nil {
				t.Fatal(vectorDim, arrayDim, err)
			}
		}
	}
	embedding, err := entity.DeserializeSliceSparseEmbedding(sparseWire([]uint32{2}, []float32{1}))
	require.NoError(t, err)
	require.Falsef(t, embedding.Dim() != 0, "%v", "upstream fixture no longer has unknown batch dimension")
	data := column.NewColumnSparseVectors("v", []entity.SparseEmbedding{embedding}).FieldData()
	if err = validateSparseFieldData(field, data, 1); err != nil {
		t.Fatal("official deserialized dimension zero", err)
	}
}
func TestSparseFieldDataRejectsMalformedWireWithoutPanic(t *testing.T) {
	field, base := sparseFieldDataFixture()
	cases := []struct {
		name   string
		mutate func(*schemapb.FieldData)
		want   error
	}{
		{"FD type", func(fd *schemapb.FieldData) { fd.Type = schemapb.DataType_FloatVector }, ErrInvalidArgument},
		{"FD name", func(fd *schemapb.FieldData) { fd.FieldName = "other" }, ErrInvalidArgument},
		{"FD ID", func(fd *schemapb.FieldData) { fd.FieldId = 112 }, ErrInvalidArgument},
		{"missing outer", func(fd *schemapb.FieldData) { fd.Field = nil }, ErrInvalidArgument},
		{"typed nil outer", func(fd *schemapb.FieldData) { fd.Field = (*schemapb.FieldData_Vectors)(nil) }, ErrInvalidArgument},
		{"nil vector pointer", func(fd *schemapb.FieldData) { fd.Field = &schemapb.FieldData_Vectors{} }, ErrInvalidArgument},
		{"wrong outer oneof", func(fd *schemapb.FieldData) { fd.Field = &schemapb.FieldData_Scalars{Scalars: &schemapb.ScalarField{}} }, ErrInvalidArgument},
		{"missing inner", func(fd *schemapb.FieldData) { fd.GetVectors().Data = nil }, ErrInvalidArgument},
		{"typed nil inner", func(fd *schemapb.FieldData) { fd.GetVectors().Data = (*schemapb.VectorField_SparseFloatVector)(nil) }, ErrInvalidArgument},
		{"nil sparse array", func(fd *schemapb.FieldData) { fd.GetVectors().Data = &schemapb.VectorField_SparseFloatVector{} }, ErrInvalidArgument},
		{"wrong inner oneof", func(fd *schemapb.FieldData) {
			fd.GetVectors().Data = &schemapb.VectorField_Float16Vector{Float16Vector: []byte{0, 0x3c}}
		}, ErrInvalidArgument},
		{"negative vector Dim", func(fd *schemapb.FieldData) { fd.GetVectors().Dim = -1 }, ErrInvalidArgument},
		{"large vector Dim", func(fd *schemapb.FieldData) { fd.GetVectors().Dim = 4 }, ErrInvalidArgument},
		{"negative array Dim", func(fd *schemapb.FieldData) { fd.GetVectors().GetSparseFloatVector().Dim = -1 }, ErrInvalidArgument},
		{"large array Dim", func(fd *schemapb.FieldData) { fd.GetVectors().GetSparseFloatVector().Dim = 4 }, ErrInvalidArgument},
		{"short bitmap", func(fd *schemapb.FieldData) { fd.ValidData = []bool{true} }, ErrInvalidArgument},
		{"payload missing", func(fd *schemapb.FieldData) { fd.GetVectors().GetSparseFloatVector().Contents = nil }, ErrInvalidArgument},
		{"expanded payload", func(fd *schemapb.FieldData) {
			fd.GetVectors().GetSparseFloatVector().Contents = [][]byte{sparseWire([]uint32{0}, []float32{1}), nil}
		}, ErrInvalidArgument},
		{"payload for NULL", func(fd *schemapb.FieldData) { fd.ValidData = []bool{false, false} }, ErrInvalidArgument},
		{"odd wire row", func(fd *schemapb.FieldData) { fd.GetVectors().GetSparseFloatVector().Contents = [][]byte{{0}} }, ErrInvalidArgument},
		{"zero out of range", func(fd *schemapb.FieldData) {
			fd.GetVectors().GetSparseFloatVector().Contents = [][]byte{sparseWire([]uint32{3}, []float32{0})}
		}, ErrInvalidArgument},
		{"duplicate zero", func(fd *schemapb.FieldData) {
			fd.GetVectors().GetSparseFloatVector().Contents = [][]byte{sparseWire([]uint32{0, 0}, []float32{0, 1})}
		}, ErrInvalidArgument},
		{"nonfinite", func(fd *schemapb.FieldData) {
			fd.GetVectors().GetSparseFloatVector().Contents = [][]byte{sparseWire([]uint32{0}, []float32{float32(math.Inf(1))})}
		}, ErrInvalidArgument},
		{"unknown FD", func(fd *schemapb.FieldData) { fd.ProtoReflect().SetUnknown([]byte{0xa0, 0x06, 1}) }, ErrUnsupported},
		{"unknown vector", func(fd *schemapb.FieldData) { fd.GetVectors().ProtoReflect().SetUnknown([]byte{0xa0, 0x06, 1}) }, ErrUnsupported},
		{"unknown sparse array", func(fd *schemapb.FieldData) {
			fd.GetVectors().GetSparseFloatVector().ProtoReflect().SetUnknown([]byte{0xa0, 0x06, 1})
		}, ErrUnsupported},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			defer func() {
				if p := recover(); p != nil {
					t.Fatalf("malformed sparse field panicked: %v", p)
				}
			}()
			fd := proto.Clone(base).(*schemapb.FieldData)
			tc.mutate(fd)
			if err := validateSparseFieldData(field, fd, 2); !errors.Is(err, tc.want) {
				t.Fatal(err)
			}
		})
	}
	base.FieldId = field.ID
	if err := validateSparseFieldData(field, base, 2); err != nil {
		t.Fatal("matching ID", err)
	}
	// All-NULL input avoids later dimension and coordinate checks masking capacity errors.
	capacityData := proto.Clone(base).(*schemapb.FieldData)
	capacityData.ValidData = []bool{false, false}
	capacityData.GetVectors().Dim = 0
	capacityData.GetVectors().GetSparseFloatVector().Dim = 0
	capacityData.GetVectors().GetSparseFloatVector().Contents = nil
	for _, capacity := range []int64{3, 0, -1, 1000000001} {
		candidate := entity.NewField().WithName("v").WithDataType(entity.FieldTypeSparseVector).WithDim(capacity).WithNullable(true)
		candidate.ID = field.ID
		err := validateSparseFieldData(candidate, capacityData, 2)
		if capacity == 3 {
			require.NoError(t, err, "valid capacity with matching field ID")
		} else {
			require.ErrorIs(t, err, ErrInvalidArgument, "capacity %d", capacity)
		}
	}
	if err := validateSparseFieldData(nil, base, 2); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
	if err := validateSparseFieldData(field, nil, 2); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
	if err := validateSparseFieldData(field, base, -1); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
	field.WithNullable(false)
	if err := validateSparseFieldData(field, base, 2); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal("bitmap on nonnullable", err)
	}
}
