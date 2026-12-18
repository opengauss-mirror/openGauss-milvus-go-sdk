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
	"github.com/stretchr/testify/require"
	"math"
	"testing"

	"github.com/milvus-io/milvus/client/v3/entity"
)

func TestLowPrecisionKnownWords(t *testing.T) {
	for _, tc := range []struct {
		name string
		kind entity.FieldType
		raw  []byte
		bits []uint32
	}{
		{"fp16", entity.FieldTypeFloat16Vector, []byte{0x00, 0x3c, 0x00, 0xc0, 0x00, 0x80, 0x01, 0x00, 0xff, 0x7b}, []uint32{0x3f800000, 0xc0000000, 0x80000000, 0x33800000, 0x477fe000}},
		{"bf16", entity.FieldTypeBFloat16Vector, []byte{0x80, 0x3f, 0x00, 0xc0, 0x00, 0x80, 0x01, 0x00, 0x7f, 0x7f}, []uint32{0x3f800000, 0xc0000000, 0x80000000, 0x00010000, 0x7f7f0000}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			before := bytes.Clone(tc.raw)
			var named entity.Vector = entity.Float16Vector(tc.raw)
			if tc.kind == entity.FieldTypeBFloat16Vector {
				named = entity.BFloat16Vector(tc.raw)
			}
			for _, input := range []any{tc.raw, named} {
				values, err := decodeLowPrecisionVector(tc.kind, input, len(tc.bits))
				require.Falsef(t, err != nil || len(values) != len(tc.bits), "decode %T: %v, %v", input, values, err)
				for i, want := range tc.bits {
					if got := math.Float32bits(values[i]); got != want {
						t.Fatalf("component %d: bits %08x, want %08x", i, got, want)
					}
				}
				restored, err := restoreLowPrecisionVector(tc.kind, values, len(tc.bits))
				require.NoError(t, err)
				if !bytes.Equal(restored.Serialize(), before) || restored.FieldType() != tc.kind || restored.Dim() != len(tc.bits) {
					t.Fatalf("restore %T: %x", restored, restored.Serialize())
				}
				switch tc.kind {
				case entity.FieldTypeFloat16Vector:
					if _, ok := restored.(entity.Float16Vector); !ok {
						t.Fatalf("result type %T", restored)
					}
				case entity.FieldTypeBFloat16Vector:
					if _, ok := restored.(entity.BFloat16Vector); !ok {
						t.Fatalf("result type %T", restored)
					}
				}
				for i, want := range tc.bits {
					require.Falsef(t, math.Float32bits(values[i]) != want, "%v", "restore changed input")
				}
			}
			require.Falsef(t, !bytes.Equal(tc.raw, before), "%v", "decode changed input")
		})
	}
}

func TestLowPrecisionDecodeRejectsInvalidValues(t *testing.T) {
	for _, tc := range []struct {
		name  string
		kind  entity.FieldType
		value any
		dim   int
	}{
		{"unsupported", entity.FieldTypeFloatVector, []byte{0, 0}, 1},
		{"nil", entity.FieldTypeFloat16Vector, nil, 1},
		{"wrong value type", entity.FieldTypeFloat16Vector, []float32{1}, 1},
		{"wrong named type", entity.FieldTypeFloat16Vector, entity.BFloat16Vector{0x80, 0x3f}, 1},
		{"wrong vector type", entity.FieldTypeBFloat16Vector, entity.FloatVector{1}, 1},
		{"zero dimension", entity.FieldTypeFloat16Vector, []byte{}, 0},
		{"negative dimension", entity.FieldTypeBFloat16Vector, []byte{}, -1},
		{"empty", entity.FieldTypeFloat16Vector, []byte{}, 1},
		{"short", entity.FieldTypeFloat16Vector, []byte{0, 0}, 2},
		{"odd raw", entity.FieldTypeBFloat16Vector, []byte{0x80, 0x3f, 0xff}, 1},
		{"odd named", entity.FieldTypeFloat16Vector, entity.Float16Vector{0, 0x3c, 0xff}, 1},
		{"long", entity.FieldTypeBFloat16Vector, []byte{0, 0, 0, 0}, 1},
		{"fp16 infinity", entity.FieldTypeFloat16Vector, []byte{0, 0x7c}, 1},
		{"fp16 NaN", entity.FieldTypeFloat16Vector, []byte{1, 0x7c}, 1},
		{"bf16 infinity", entity.FieldTypeBFloat16Vector, []byte{0x80, 0x7f}, 1},
		{"bf16 NaN", entity.FieldTypeBFloat16Vector, []byte{0x81, 0x7f}, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := decodeLowPrecisionVector(tc.kind, tc.value, tc.dim)
			require.Falsef(t, !errors.Is(err, ErrInvalidArgument) || got != nil, "got %v, %v", got, err)
		})
	}
}

func TestLowPrecisionRestoreRejectsQuantization(t *testing.T) {
	for _, tc := range []struct {
		name   string
		kind   entity.FieldType
		values []float32
		dim    int
	}{
		{"unsupported", entity.FieldTypeFloatVector, []float32{1}, 1},
		{"zero dimension", entity.FieldTypeFloat16Vector, nil, 0},
		{"negative dimension", entity.FieldTypeBFloat16Vector, nil, -1},
		{"short", entity.FieldTypeFloat16Vector, nil, 1},
		{"long", entity.FieldTypeBFloat16Vector, []float32{1, 2}, 1},
		{"fp16 rounding", entity.FieldTypeFloat16Vector, []float32{1.0001}, 1},
		{"fp16 overflow", entity.FieldTypeFloat16Vector, []float32{65536}, 1},
		{"fp16 underflow", entity.FieldTypeFloat16Vector, []float32{math.Float32frombits(1)}, 1},
		{"bf16 truncation", entity.FieldTypeBFloat16Vector, []float32{math.Float32frombits(0x3f80ffff)}, 1},
		{"bf16 underflow", entity.FieldTypeBFloat16Vector, []float32{math.Float32frombits(1)}, 1},
		{"fp16 infinity", entity.FieldTypeFloat16Vector, []float32{float32(math.Inf(-1))}, 1},
		{"fp16 NaN", entity.FieldTypeFloat16Vector, []float32{float32(math.NaN())}, 1},
		{"bf16 infinity", entity.FieldTypeBFloat16Vector, []float32{float32(math.Inf(1))}, 1},
		{"bf16 NaN", entity.FieldTypeBFloat16Vector, []float32{float32(math.NaN())}, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := restoreLowPrecisionVector(tc.kind, tc.values, tc.dim)
			require.Falsef(t, !errors.Is(err, ErrInvalidArgument) || got != nil, "got %v, %v", got, err)
		})
	}
}

func TestLowPrecisionEveryFiniteWordRoundTrips(t *testing.T) {
	for _, kind := range []entity.FieldType{entity.FieldTypeFloat16Vector, entity.FieldTypeBFloat16Vector} {
		for word := uint32(0); word <= math.MaxUint16; word++ {
			exponentMask := uint32(0x7c00)
			if kind == entity.FieldTypeBFloat16Vector {
				exponentMask = 0x7f80
			}
			if word&exponentMask == exponentMask {
				continue
			}
			raw := make([]byte, 2)
			binary.LittleEndian.PutUint16(raw, uint16(word))
			values, err := decodeLowPrecisionVector(kind, raw, 1)
			require.Falsef(t, err != nil, "%s %04x: %v", kind, word, err)
			got, err := restoreLowPrecisionVector(kind, values, 1)
			require.Falsef(t, err != nil || !bytes.Equal(got.Serialize(), raw), "%s %04x: result %v, %v", kind, word, got, err)
		}
	}
}
