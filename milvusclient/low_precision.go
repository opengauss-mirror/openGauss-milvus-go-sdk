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
	"encoding/binary"
	"fmt"
	"math"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/x448/float16"
)

func isDenseVectorType(kind entity.FieldType) bool {
	return kind == entity.FieldTypeFloatVector || kind == entity.FieldTypeFloat16Vector || kind == entity.FieldTypeBFloat16Vector
}

func decodeDenseSearchVector(field *entity.Field, kind commonpb.PlaceholderType, raw []byte) ([]float32, error) {
	dim, err := field.GetDim()
	if err != nil || dim < 1 || dim > 16000 || !isDenseVectorType(field.DataType) {
		return nil, fmt.Errorf("%w: search vector dimension or type", ErrInvalidArgument)
	}
	if int32(kind) != int32(field.DataType) {
		return nil, fmt.Errorf("%w: search placeholder does not match field type", ErrInvalidArgument)
	}
	if field.DataType != entity.FieldTypeFloatVector {
		return decodeLowPrecisionVector(field.DataType, raw, int(dim))
	}
	if len(raw) != int(dim)*4 {
		return nil, fmt.Errorf("%w: search vector byte length", ErrInvalidArgument)
	}
	values := make([]float32, int(dim))
	for i := range values {
		values[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
	}
	return values, nil
}

// decodeLowPrecisionVector validates encoded words before official conversion,
// which otherwise truncates an odd trailing byte and accepts nonfinite values.
func decodeLowPrecisionVector(kind entity.FieldType, value any, dim int) ([]float32, error) {
	if dim <= 0 || (kind != entity.FieldTypeFloat16Vector && kind != entity.FieldTypeBFloat16Vector) {
		return nil, fmt.Errorf("%w: low precision vector type or dimension", ErrInvalidArgument)
	}
	var raw []byte
	switch v := value.(type) {
	case []byte:
		raw = v
	case entity.Vector:
		if isNil(v) || v.FieldType() != kind || v.Dim() != dim {
			return nil, fmt.Errorf("%w: low precision vector type or dimension", ErrInvalidArgument)
		}
		raw = v.Serialize()
	default:
		return nil, fmt.Errorf("%w: low precision vector value", ErrInvalidArgument)
	}
	if len(raw)%2 != 0 || len(raw)/2 != dim {
		return nil, fmt.Errorf("%w: low precision vector byte length", ErrInvalidArgument)
	}
	var values []float32
	if kind == entity.FieldTypeFloat16Vector {
		values = entity.Float16Vector(raw).ToFloat32Vector()
	} else {
		values = entity.BFloat16Vector(raw).ToFloat32Vector()
	}
	for _, value := range values {
		if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
			return nil, fmt.Errorf("%w: nonfinite low precision vector", ErrInvalidArgument)
		}
	}
	return values, nil
}

// restoreLowPrecisionVector rejects values that would require quantization.
// Compare bits so signed zero and every representable subnormal stay intact.
func restoreLowPrecisionVector(kind entity.FieldType, values []float32, dim int) (entity.Vector, error) {
	if dim <= 0 || len(values) != dim || (kind != entity.FieldTypeFloat16Vector && kind != entity.FieldTypeBFloat16Vector) {
		return nil, fmt.Errorf("%w: low precision vector type or dimension", ErrInvalidArgument)
	}
	raw := make([]byte, 2*dim)
	for i, value := range values {
		if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
			return nil, fmt.Errorf("%w: nonfinite low precision vector", ErrInvalidArgument)
		}
		bits := math.Float32bits(value)
		var word uint16
		if kind == entity.FieldTypeFloat16Vector {
			half := float16.Fromfloat32(value)
			if math.Float32bits(half.Float32()) != bits {
				return nil, fmt.Errorf("%w: value does not match FP16 precision", ErrInvalidArgument)
			}
			word = half.Bits()
		} else {
			if bits&0xffff != 0 {
				return nil, fmt.Errorf("%w: value does not match BF16 precision", ErrInvalidArgument)
			}
			word = uint16(bits >> 16)
		}
		binary.LittleEndian.PutUint16(raw[2*i:], word)
	}
	if kind == entity.FieldTypeFloat16Vector {
		return entity.Float16Vector(raw), nil
	}
	return entity.BFloat16Vector(raw), nil
}
