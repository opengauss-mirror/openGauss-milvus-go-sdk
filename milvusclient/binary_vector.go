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
	"fmt"
	"strings"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/client/v3/entity"
)

const maxBinaryVectorDimension = 83886080

func validBinaryVectorDimension(dim int) bool {
	return dim >= 8 && dim <= maxBinaryVectorDimension && dim%8 == 0
}

// binaryVectorText keeps every byte's most significant bit first, including
// leading zeros. Validate the complete size before allocating SQL text.
func binaryVectorText(value any, dim int) (string, error) {
	if !validBinaryVectorDimension(dim) {
		return "", fmt.Errorf("%w: binary vector dimension", ErrInvalidArgument)
	}
	var raw []byte
	switch value := value.(type) {
	case []byte:
		raw = value
	case entity.BinaryVector:
		raw = value
	default:
		return "", fmt.Errorf("%w: binary vector value", ErrInvalidArgument)
	}
	if len(raw) != dim/8 {
		return "", fmt.Errorf("%w: binary vector byte length", ErrInvalidArgument)
	}
	var text strings.Builder
	text.Grow(dim)
	for _, b := range raw {
		for bit := 7; bit >= 0; bit-- {
			_ = text.WriteByte('0' + ((b >> uint(bit)) & 1))
		}
	}
	return text.String(), nil
}

// parseBinaryVector accepts the exact-width bit text, without SQL literal
// wrappers. Validate all characters before allocating the encoded result.
func parseBinaryVector(text string, dim int) (entity.BinaryVector, error) {
	if !validBinaryVectorDimension(dim) || len(text) != dim {
		return nil, fmt.Errorf("%w: binary vector bit length", ErrInvalidArgument)
	}
	for i := range text {
		if text[i] != '0' && text[i] != '1' {
			return nil, fmt.Errorf("%w: binary vector bit text", ErrInvalidArgument)
		}
	}
	raw := make(entity.BinaryVector, dim/8)
	for i := range text {
		raw[i/8] |= (text[i] - '0') << uint(7-i%8)
	}
	return raw, nil
}

// Validate the oneof wrappers before protobuf getters or reflection can
// dereference a typed nil. Binary bytes contain only the compact valid rows.
func validateBinaryFieldData(field *entity.Field, fd *schemapb.FieldData, rowCount int) error {
	if field == nil || fd == nil || rowCount < 0 {
		return fmt.Errorf("%w: binary field data", ErrInvalidArgument)
	}
	if field.DataType != entity.FieldTypeBinaryVector || fd.Type != schemapb.DataType_BinaryVector || fd.FieldName != field.Name || (fd.FieldId != 0 && fd.FieldId != field.ID) {
		return fmt.Errorf("%w: binary field identity", ErrInvalidArgument)
	}
	wrapper, ok := fd.Field.(*schemapb.FieldData_Vectors)
	if !ok || wrapper == nil || wrapper.Vectors == nil {
		return fmt.Errorf("%w: binary field vector wrapper", ErrInvalidArgument)
	}
	vectors := wrapper.Vectors
	payload, ok := vectors.Data.(*schemapb.VectorField_BinaryVector)
	if !ok || payload == nil {
		return fmt.Errorf("%w: binary field encoding", ErrInvalidArgument)
	}
	if err := onlyFields(fd, "type", "field_name", "field_id", "vectors", "valid_data"); err != nil {
		return err
	}
	if err := onlyFields(vectors, "dim", "binary_vector"); err != nil {
		return err
	}
	dim, err := field.GetDim()
	if err != nil || dim < 8 || dim > maxBinaryVectorDimension || !validBinaryVectorDimension(int(dim)) || vectors.Dim != dim {
		return fmt.Errorf("%w: binary field dimension", ErrInvalidArgument)
	}
	validCount := rowCount
	if len(fd.ValidData) > 0 {
		if !field.Nullable || len(fd.ValidData) != rowCount {
			return fmt.Errorf("%w: binary field validity", ErrInvalidArgument)
		}
		validCount = 0
		for _, valid := range fd.ValidData {
			if valid {
				validCount++
			}
		}
	}
	stride := int(dim) / 8
	if len(payload.BinaryVector)%stride != 0 || len(payload.BinaryVector)/stride != validCount {
		return fmt.Errorf("%w: binary field row count", ErrInvalidArgument)
	}
	return nil
}
