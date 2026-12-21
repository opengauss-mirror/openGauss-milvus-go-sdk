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
	"reflect"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/reflect/protoreflect"
)

type upsertRow map[string]any

// Check nested wire messages too: official column decoding does not preserve
// unknown fields, and decoding int8/int16 first would hide overflow.
func validateUpsertWire(message proto.Message) error {
	if isNil(message) {
		return ErrInvalidArgument
	}
	if len(message.ProtoReflect().GetUnknown()) > 0 {
		return fmt.Errorf("%w: unknown protobuf fields", ErrUnsupported)
	}
	var err error
	message.ProtoReflect().Range(func(fd protoreflect.FieldDescriptor, value protoreflect.Value) bool {
		if fd.Message() == nil {
			return true
		}
		if fd.IsList() {
			list := value.List()
			for i := 0; i < list.Len(); i++ {
				if err = validateUpsertWire(list.Get(i).Message().Interface()); err != nil {
					return false
				}
			}
		} else {
			err = validateUpsertWire(value.Message().Interface())
		}
		return err == nil
	})
	return err
}
func upsertScalarName(kind entity.FieldType) protoreflect.Name {
	switch kind {
	case entity.FieldTypeBool:
		return "bool_data"
	case entity.FieldTypeInt8, entity.FieldTypeInt16, entity.FieldTypeInt32:
		return "int_data"
	case entity.FieldTypeInt64:
		return "long_data"
	case entity.FieldTypeFloat:
		return "float_data"
	case entity.FieldTypeDouble:
		return "double_data"
	case entity.FieldTypeVarChar:
		return "string_data"
	case entity.FieldTypeJSON:
		return "json_data"
	case entity.FieldTypeArray:
		return "array_data"
	}
	return ""
}
func validateUpsertField(field *entity.Field, fd *schemapb.FieldData, count int) error {
	if err := onlyFields(fd, "type", "field_name", "field_id", "scalars", "vectors", "valid_data"); err != nil {
		return err
	}
	if fd.Type != field.ProtoMessage().DataType {
		return fmt.Errorf("%w: upsert field type", ErrInvalidArgument)
	}
	if len(fd.ValidData) > 0 && (!field.Nullable || len(fd.ValidData) != count) {
		return fmt.Errorf("%w: null validity metadata", ErrInvalidArgument)
	}
	if err := validateUpsertWire(fd); err != nil {
		return err
	}
	if field.DataType == entity.FieldTypeFloat16Vector || field.DataType == entity.FieldTypeBFloat16Vector {
		return validateLowPrecisionFieldData(field, fd, count)
	}
	if field.DataType == entity.FieldTypeBinaryVector {
		return validateBinaryFieldData(field, fd, count)
	}
	if field.DataType == entity.FieldTypeSparseVector {
		return validateSparseFieldData(field, fd, count)
	}
	if field.DataType == entity.FieldTypeFloatVector {
		dim, _ := field.GetDim()
		v := fd.GetVectors()
		if v == nil || v.Dim != dim || len(v.GetFloatVector().GetData()) != int(dim)*count {
			return fmt.Errorf("%w: vector dimension or row count", ErrInvalidArgument)
		}
		if err := onlyFields(v, "dim", "float_vector"); err != nil {
			return err
		}
	} else {
		if err := onlyFields(fd.GetScalars(), upsertScalarName(field.DataType)); err != nil {
			return err
		}
		if field.DataType == entity.FieldTypeArray {
			array := fd.GetScalars().GetArrayData()
			if array == nil || array.ElementType != field.ProtoMessage().ElementType {
				return fmt.Errorf("%w: array element type", ErrInvalidArgument)
			}
			if err := onlyFields(array, "data", "element_type"); err != nil {
				return err
			}
			for _, item := range array.Data {
				if err := onlyFields(item, upsertScalarName(field.ElementType)); err != nil {
					return err
				}
			}
		}
	}
	return validateRawInteger(field, fd)
}
func decodeUpsertRows(schema *entity.Schema, fields []*schemapb.FieldData, count int) (rows []upsertRow, err error) {
	defer func() {
		if recover() != nil {
			rows = nil
			err = fmt.Errorf("%w: invalid upsert field data", ErrInvalidArgument)
		}
	}()
	rows = make([]upsertRow, count)
	for i := range rows {
		rows[i] = upsertRow{}
	}
	seen := map[string]bool{}
	for _, fd := range fields {
		if fd == nil {
			return nil, ErrInvalidArgument
		}
		name := fd.FieldName
		field := schemaField(schema, name)
		if fd.IsDynamic {
			name = "$meta"
			if !schema.EnableDynamicField {
				return nil, ErrUnsupported
			}
			if fd.Type != schemapb.DataType_JSON || (fd.FieldName != "" && fd.FieldName != "$meta") {
				return nil, ErrInvalidArgument
			}
			if err = onlyFields(fd, "type", "field_name", "is_dynamic", "scalars"); err != nil {
				return nil, err
			}
			if err = onlyFields(fd.GetScalars(), "json_data"); err != nil {
				return nil, err
			}
			if err = validateUpsertWire(fd); err != nil {
				return nil, err
			}
		} else {
			if isBM25GeneratedField(schema, name) {
				return nil, fmt.Errorf("%w: generated BM25 output cannot be written", ErrInvalidArgument)
			}
			if field == nil {
				return nil, fmt.Errorf("%w: unknown upsert field", ErrInvalidArgument)
			}
			if err = validateUpsertField(field, fd, count); err != nil {
				return nil, err
			}
		}
		if seen[name] {
			return nil, fmt.Errorf("%w: duplicate upsert field", ErrInvalidArgument)
		}
		seen[name] = true
		col, e := column.FieldDataColumn(fd, 0, -1)
		if e != nil {
			return nil, fmt.Errorf("%w: upsert column: %v", ErrInvalidArgument, e)
		}
		if col.Len() != count {
			return nil, fmt.Errorf("%w: row count mismatch", ErrInvalidArgument)
		}
		for i := range rows {
			null, e := col.IsNull(i)
			if e != nil {
				return nil, e
			}
			var value any
			if !null {
				value, e = col.Get(i)
				if e != nil {
					return nil, e
				}
			}
			if fd.IsDynamic {
				raw, ok := value.([]byte)
				if !ok {
					return nil, ErrInvalidArgument
				}
				if _, err = validateDynamicJSON(schema, raw); err != nil {
					return nil, err
				}
			} else if value != nil || field.DefaultValue == nil {
				if _, err = encodeValue(field, value); err != nil {
					return nil, err
				}
			}
			rows[i][name] = value
		}
	}
	return rows, nil
}
func upsertFieldOperations(schema *entity.Schema, operations []*schemapb.FieldPartialUpdateOp, input upsertRow) (map[string]schemapb.FieldPartialUpdateOp_OpType, error) {
	result := map[string]schemapb.FieldPartialUpdateOp_OpType{}
	for _, op := range operations {
		if err := onlyFields(op, "field_name", "op"); err != nil {
			return nil, err
		}
		field := schemaField(schema, op.FieldName)
		_, present := input[op.FieldName]
		if field == nil || !present || field.PrimaryKey {
			return nil, fmt.Errorf("%w: field operation target", ErrInvalidArgument)
		}
		if _, duplicate := result[op.FieldName]; duplicate {
			return nil, fmt.Errorf("%w: duplicate field operation", ErrInvalidArgument)
		}
		switch op.Op {
		case schemapb.FieldPartialUpdateOp_REPLACE:
		case schemapb.FieldPartialUpdateOp_ARRAY_APPEND, schemapb.FieldPartialUpdateOp_ARRAY_REMOVE:
			if field.DataType != entity.FieldTypeArray {
				return nil, fmt.Errorf("%w: array operation target", ErrInvalidArgument)
			}
		default:
			return nil, fmt.Errorf("%w: field operation", ErrUnsupported)
		}
		result[op.FieldName] = op.Op
	}
	return result, nil
}
func mergeUpsertRow(schema *entity.Schema, old, patch upsertRow, operations map[string]schemapb.FieldPartialUpdateOp_OpType) (upsertRow, error) {
	result := upsertRow{}
	for name, value := range old {
		result[name] = value
	}
	for name, value := range patch {
		if name == "$meta" {
			merged := map[string]json.RawMessage{}
			if previous, ok := old[name].([]byte); ok {
				if err := json.Unmarshal(previous, &merged); err != nil {
					return nil, err
				}
			}
			incoming := map[string]json.RawMessage{}
			if err := json.Unmarshal(value.([]byte), &incoming); err != nil {
				return nil, err
			}
			for key, item := range incoming {
				merged[key] = item
			}
			raw, err := json.Marshal(merged)
			if err != nil {
				return nil, err
			}
			result[name] = raw
			continue
		}
		op := operations[name]
		if op == schemapb.FieldPartialUpdateOp_REPLACE {
			result[name] = value
			continue
		}
		// Native ARRAY_REMOVE rejects a NULL target; ARRAY_APPEND can start empty.
		if op == schemapb.FieldPartialUpdateOp_ARRAY_REMOVE && old[name] == nil {
			return nil, fmt.Errorf("%w: cannot remove elements from NULL array", ErrInvalidArgument)
		}
		// A NULL operand carries no elements.
		if value == nil {
			continue
		}
		incoming := reflect.ValueOf(value)
		if incoming.Kind() != reflect.Slice {
			return nil, ErrInvalidArgument
		}
		previous := reflect.MakeSlice(incoming.Type(), 0, 0)
		if old[name] != nil {
			previous = reflect.ValueOf(old[name])
		}
		if previous.Type() != incoming.Type() {
			return nil, ErrInvalidArgument
		}
		merged := reflect.MakeSlice(incoming.Type(), 0, previous.Len()+incoming.Len())
		if op == schemapb.FieldPartialUpdateOp_ARRAY_APPEND {
			merged = reflect.AppendSlice(merged, previous)
			merged = reflect.AppendSlice(merged, incoming)
		} else {
			for i := 0; i < previous.Len(); i++ {
				remove := false
				for j := 0; j < incoming.Len(); j++ {
					if reflect.DeepEqual(previous.Index(i).Interface(), incoming.Index(j).Interface()) {
						remove = true
						break
					}
				}
				if !remove {
					merged = reflect.Append(merged, previous.Index(i))
				}
			}
		}
		field := schemaField(schema, name)
		if _, err := encodeValue(field, merged.Interface()); err != nil {
			return nil, err
		}
		result[name] = merged.Interface()
	}
	return result, nil
}
func upsertKeys(schema *entity.Schema, rows []upsertRow) ([]any, error) {
	keys := make([]any, 0, len(rows))
	seen := map[any]bool{}
	for _, row := range rows {
		key, present := row[schema.PKField().Name]
		if !present {
			return nil, fmt.Errorf("%w: must assign pk when upsert, primary field: %s", ErrInvalidArgument, schema.PKField().Name)
		}
		if key == nil {
			return nil, fmt.Errorf("%w: NULL upsert primary key", ErrInvalidArgument)
		}
		if seen[key] {
			return nil, fmt.Errorf("%w: duplicate primary keys are not allowed in the same batch", ErrInvalidArgument)
		}
		keys = append(keys, key)
		seen[key] = true
	}
	return keys, nil
}
