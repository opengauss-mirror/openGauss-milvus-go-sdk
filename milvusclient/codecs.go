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
	"encoding/json"
	"fmt"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/client/v3/entity"
	"google.golang.org/protobuf/reflect/protoreflect"
	"math"
	"strconv"
	"strings"
	"unicode/utf8"
)

func vectorText(value []float32, dim int) (string, error) {
	if len(value) != dim {
		return "", fmt.Errorf("%w: vector dimension mismatch", ErrInvalidArgument)
	}
	parts := make([]string, dim)
	for i, v := range value {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return "", fmt.Errorf("%w: nonfinite vector", ErrInvalidArgument)
		}
		parts[i] = strconv.FormatFloat(float64(v), 'g', -1, 32)
	}
	return "[" + strings.Join(parts, ",") + "]", nil
}
func encodeValue(field *entity.Field, value any) (any, error) {
	if value == nil {
		if field.Nullable {
			return nil, nil
		}
		return nil, fmt.Errorf("%w: null field %s", ErrInvalidArgument, field.Name)
	}
	switch field.DataType {
	case entity.FieldTypeBool:
		if _, ok := value.(bool); !ok {
			return nil, ErrInvalidArgument
		}
	case entity.FieldTypeInt8:
		if _, ok := value.(int8); !ok {
			return nil, ErrInvalidArgument
		}
	case entity.FieldTypeInt16:
		if _, ok := value.(int16); !ok {
			return nil, ErrInvalidArgument
		}
	case entity.FieldTypeInt32:
		if _, ok := value.(int32); !ok {
			return nil, ErrInvalidArgument
		}
	case entity.FieldTypeInt64:
		if _, ok := value.(int64); !ok {
			return nil, ErrInvalidArgument
		}
	case entity.FieldTypeJSON:
		data, ok := value.([]byte)
		if !ok || !utf8.Valid(data) || !json.Valid(data) {
			return nil, fmt.Errorf("%w: JSON value", ErrInvalidArgument)
		}
		return string(data), nil
	case entity.FieldTypeArray:
		return encodeArray(field, value)
	case entity.FieldTypeVarChar:
		s, ok := value.(string)
		max, _ := strconv.Atoi(field.TypeParams["max_length"])
		if !ok || !utf8.ValidString(s) || len(s) > max || strings.ContainsRune(s, 0) {
			return nil, fmt.Errorf("%w: varchar value", ErrInvalidArgument)
		}
		return s, nil
	case entity.FieldTypeSparseVector:
		capacity, err := field.GetDim()
		if err != nil || capacity < 1 || capacity > sparseMaxCapacity {
			return nil, fmt.Errorf("%w: sparse field capacity", ErrInvalidArgument)
		}
		return sparseVectorText(value, int(capacity))
	case entity.FieldTypeBinaryVector:
		dim, err := field.GetDim()
		if err != nil || dim < 8 || dim > maxBinaryVectorDimension {
			return nil, fmt.Errorf("%w: binary vector dimension", ErrInvalidArgument)
		}
		return binaryVectorText(value, int(dim))
	case entity.FieldTypeFloat16Vector, entity.FieldTypeBFloat16Vector:
		dim, err := field.GetDim()
		if err != nil || dim < 1 || dim > 16000 {
			return nil, fmt.Errorf("%w: low precision vector dimension", ErrInvalidArgument)
		}
		vector, err := decodeLowPrecisionVector(field.DataType, value, int(dim))
		if err != nil {
			return nil, err
		}
		return vectorText(vector, int(dim))
	case entity.FieldTypeFloatVector:
		var vector []float32
		switch v := value.(type) {
		case []float32:
			vector = v
		case entity.FloatVector:
			vector = []float32(v)
		default:
			return nil, fmt.Errorf("%w: float-vector value", ErrInvalidArgument)
		}
		dim, _ := field.GetDim()
		return vectorText(vector, int(dim))
	case entity.FieldTypeFloat:
		v, ok := value.(float32)
		if !ok || math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return nil, ErrInvalidArgument
		}
	case entity.FieldTypeDouble:
		v, ok := value.(float64)
		if !ok || math.IsNaN(v) || math.IsInf(v, 0) {
			return nil, ErrInvalidArgument
		}
	}
	return value, nil
}
func parseVector(text string, dim int) ([]float32, error) {
	text = strings.TrimSpace(text)
	if len(text) < 2 || text[0] != '[' || text[len(text)-1] != ']' {
		return nil, fmt.Errorf("invalid vector result")
	}
	parts := strings.Split(text[1:len(text)-1], ",")
	if len(parts) != dim {
		return nil, fmt.Errorf("invalid vector result dimension")
	}
	values := make([]float32, dim)
	for i, part := range parts {
		v, err := strconv.ParseFloat(strings.TrimSpace(part), 32)
		if err != nil {
			return nil, err
		}
		values[i] = float32(v)
	}
	return values, nil
}

// Validate the wire values before official conversion narrows int32 to int8/int16.
func validateRawInteger(field *entity.Field, data *schemapb.FieldData) error {
	if data.FieldId != 0 && data.FieldId != field.ID {
		return fmt.Errorf("%w: field ID mismatch", ErrInvalidArgument)
	}
	kind := field.DataType
	values := []*schemapb.ScalarField{data.GetScalars()}
	if kind == entity.FieldTypeArray {
		kind = field.ElementType
		values = data.GetScalars().GetArrayData().GetData()
		expected := ""
		switch kind {
		case entity.FieldTypeBool:
			expected = "bool_data"
		case entity.FieldTypeInt8, entity.FieldTypeInt16, entity.FieldTypeInt32:
			expected = "int_data"
		case entity.FieldTypeInt64:
			expected = "long_data"
		case entity.FieldTypeFloat:
			expected = "float_data"
		case entity.FieldTypeDouble:
			expected = "double_data"
		case entity.FieldTypeVarChar:
			expected = "string_data"
		}
		for _, row := range values {
			if err := onlyFields(row, protoreflect.Name(expected)); err != nil {
				return err
			}
		}
	}
	if kind != entity.FieldTypeInt8 && kind != entity.FieldTypeInt16 {
		return nil
	}
	low, high := int32(-128), int32(127)
	if kind == entity.FieldTypeInt16 {
		low = -32768
		high = 32767
	}
	for _, row := range values {
		for _, value := range row.GetIntData().GetData() {
			if value < low || value > high {
				return fmt.Errorf("%w: integer field range", ErrInvalidArgument)
			}
		}
	}
	return nil
}

// Validate compact wire payloads before official column conversion can slice
// malformed byte buffers or discard unknown protobuf fields.
func validateLowPrecisionFieldData(field *entity.Field, fd *schemapb.FieldData, rowCount int) error {
	if field == nil || fd == nil || rowCount < 0 {
		return fmt.Errorf("%w: low precision field data", ErrInvalidArgument)
	}
	if field.DataType != entity.FieldTypeFloat16Vector && field.DataType != entity.FieldTypeBFloat16Vector {
		return fmt.Errorf("%w: low precision field type", ErrInvalidArgument)
	}
	if fd.Type != schemapb.DataType(field.DataType) || fd.FieldName != field.Name || (fd.FieldId != 0 && fd.FieldId != field.ID) {
		return fmt.Errorf("%w: low precision field identity", ErrInvalidArgument)
	}
	if err := onlyFields(fd, "type", "field_name", "field_id", "vectors", "valid_data"); err != nil {
		return err
	}
	dim, err := field.GetDim()
	wrapper, ok := fd.Field.(*schemapb.FieldData_Vectors)
	if err != nil || dim < 1 || dim > 16000 || !ok || wrapper == nil || wrapper.Vectors == nil || wrapper.Vectors.Dim != dim {
		return fmt.Errorf("%w: low precision field dimension", ErrInvalidArgument)
	}
	vectors := wrapper.Vectors
	var raw []byte
	if field.DataType == entity.FieldTypeFloat16Vector {
		payload, ok := vectors.Data.(*schemapb.VectorField_Float16Vector)
		if !ok || payload == nil {
			return fmt.Errorf("%w: low precision field encoding", ErrInvalidArgument)
		}
		raw = payload.Float16Vector
		if err = onlyFields(vectors, "dim", "float16_vector"); err != nil {
			return err
		}
	} else {
		payload, ok := vectors.Data.(*schemapb.VectorField_Bfloat16Vector)
		if !ok || payload == nil {
			return fmt.Errorf("%w: low precision field encoding", ErrInvalidArgument)
		}
		raw = payload.Bfloat16Vector
		if err = onlyFields(vectors, "dim", "bfloat16_vector"); err != nil {
			return err
		}
	}
	validCount := rowCount
	if len(fd.ValidData) > 0 {
		if !field.Nullable || len(fd.ValidData) != rowCount {
			return fmt.Errorf("%w: low precision field validity", ErrInvalidArgument)
		}
		validCount = 0
		for _, valid := range fd.ValidData {
			if valid {
				validCount++
			}
		}
	}
	stride := 2 * int(dim)
	if len(raw)%stride != 0 || len(raw)/stride != validCount {
		return fmt.Errorf("%w: low precision field row count", ErrInvalidArgument)
	}
	for start := 0; start < len(raw); start += stride {
		if _, err = decodeLowPrecisionVector(field.DataType, raw[start:start+stride], int(dim)); err != nil {
			return err
		}
	}
	return nil
}
