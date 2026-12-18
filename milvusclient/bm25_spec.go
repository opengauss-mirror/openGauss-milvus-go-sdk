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
	"math"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/client/v3/entity"
	"google.golang.org/protobuf/proto"
)

type bm25FunctionSpec struct {
	Name, Description, InputField, OutputField string
	InputID, OutputID                          int64
	EnableAnalyzer                             bool
}
type bm25IndexSpec struct {
	RequestedType, ExecutionType, Metric, SQLMethod, SQLOperator string
	RequestParams                                                map[string]string
	BuildParams                                                  map[string]float64
	Settings                                                     map[string]string
	Physical                                                     bool
}

// This is a BM25-specific wire boundary, not a replacement for the complete
// collection/field SQL validator. It clones only after validating oneof wrappers.
func prepareBM25Schema(schema *schemapb.CollectionSchema) (*schemapb.CollectionSchema, bm25FunctionSpec, error) {
	return normalizeBM25SchemaWithFieldRule(schema, false, validFieldName)
}

// Call after the SDK assigns unique field IDs. Names determine references;
// explicitly supplied references must agree rather than being silently replaced.
func bindBM25FunctionIDs(schema *schemapb.CollectionSchema) (*schemapb.CollectionSchema, bm25FunctionSpec, error) {
	return normalizeBM25SchemaWithFieldRule(schema, true, validFieldReference)
}

func normalizeBM25SchemaWithFieldRule(schema *schemapb.CollectionSchema, assigned bool, validField func(string) bool) (*schemapb.CollectionSchema, bm25FunctionSpec, error) {
	zero := bm25FunctionSpec{}
	if err := onlyFields(schema, "name", "description", "autoID", "fields", "enable_dynamic_field", "functions"); err != nil {
		return nil, zero, err
	}
	if len(schema.Functions) == 0 {
		return nil, zero, fmt.Errorf("%w: one BM25 function required", ErrInvalidArgument)
	}
	if len(schema.Functions) > 1 {
		return nil, zero, fmt.Errorf("%w: multiple functions", ErrUnsupported)
	}
	function := schema.Functions[0]
	if err := onlyFields(function, "name", "description", "type", "input_field_names", "output_field_names", "params", "id", "input_field_ids", "output_field_ids"); err != nil {
		return nil, zero, err
	}
	if function.Type != schemapb.FunctionType_BM25 {
		return nil, zero, fmt.Errorf("%w: function type", ErrUnsupported)
	}
	if !validName(function.Name) || !utf8.ValidString(function.Description) || strings.ContainsRune(function.Description, 0) || len(function.InputFieldNames) != 1 || len(function.OutputFieldNames) != 1 {
		return nil, zero, fmt.Errorf("%w: BM25 function identity", ErrInvalidArgument)
	}
	input, output := function.InputFieldNames[0], function.OutputFieldNames[0]
	if !validField(input) || !validField(output) || input == output {
		return nil, zero, fmt.Errorf("%w: BM25 function fields", ErrInvalidArgument)
	}
	if function.Id != 0 || (!assigned && (len(function.InputFieldIds) != 0 || len(function.OutputFieldIds) != 0)) {
		return nil, zero, fmt.Errorf("%w: untrusted function IDs", ErrInvalidArgument)
	}
	for _, pair := range function.Params {
		if err := onlyFields(pair, "key", "value"); err != nil {
			return nil, zero, err
		}
	}
	if len(function.Params) != 0 {
		return nil, zero, fmt.Errorf("%w: BM25 function parameters", ErrUnsupported)
	}
	spec := bm25FunctionSpec{Name: function.Name, Description: function.Description, InputField: input, OutputField: output}
	fields := map[string]*schemapb.FieldSchema{}
	ids := map[int64]bool{}
	for _, field := range schema.Fields {
		if err := onlyFields(field, "fieldID", "name", "description", "is_primary_key", "data_type", "type_params", "autoID", "nullable", "default_value", "element_type", "is_function_output"); err != nil {
			return nil, zero, err
		}
		if !validField(field.Name) || strings.HasPrefix(field.Name, "_og_") || fields[field.Name] != nil {
			return nil, zero, fmt.Errorf("%w: BM25 schema field identity", ErrInvalidArgument)
		}
		fields[field.Name] = field
		if field.Name == input && (field.DataType != schemapb.DataType_VarChar || field.IsPrimaryKey || field.AutoID) {
			return nil, zero, fmt.Errorf("%w: BM25 input must be a nonprimary VARCHAR", ErrInvalidArgument)
		}
		if assigned {
			if field.FieldID < 100 || ids[field.FieldID] {
				return nil, zero, fmt.Errorf("%w: assigned BM25 field IDs", ErrConflict)
			}
			ids[field.FieldID] = true
		} else if field.FieldID != 0 {
			return nil, zero, fmt.Errorf("%w: untrusted field ID", ErrInvalidArgument)
		}
		if field.IsFunctionOutput && field.Name != output {
			return nil, zero, fmt.Errorf("%w: unrelated generated field", ErrInvalidArgument)
		}
		params := map[string]bool{}
		for _, pair := range field.TypeParams {
			if err := onlyFields(pair, "key", "value"); err != nil {
				return nil, zero, err
			}
			if params[pair.Key] {
				return nil, zero, fmt.Errorf("%w: duplicate field parameter", ErrInvalidArgument)
			}
			params[pair.Key] = true
			switch pair.Key {
			case "analyzer_params", "multi_analyzer_params", "enable_match":
				return nil, zero, fmt.Errorf("%w: custom analyzer or text match", ErrUnsupported)
			case "enable_analyzer":
				if field.DataType != schemapb.DataType_VarChar {
					return nil, zero, fmt.Errorf("%w: analyzer on non-VARCHAR", ErrUnsupported)
				}
				if pair.Value != "true" && pair.Value != "false" {
					return nil, zero, fmt.Errorf("%w: analyzer boolean", ErrInvalidArgument)
				}
				if pair.Value == "true" && field.Name != input {
					return nil, zero, fmt.Errorf("%w: analyzer requires BM25 input", ErrInvalidArgument)
				}
				if field.Name == input {
					spec.EnableAnalyzer = pair.Value == "true"
				}
			}
		}
		if err := validateBM25DefaultWire(field); err != nil {
			return nil, zero, err
		}
	}
	source, target := fields[input], fields[output]
	if source == nil || target == nil || source.DataType != schemapb.DataType_VarChar || source.IsPrimaryKey || source.AutoID || target.DataType != schemapb.DataType_SparseFloatVector || target.Nullable || target.IsPrimaryKey || target.AutoID || target.DefaultValue != nil {
		return nil, zero, fmt.Errorf("%w: BM25 requires VARCHAR input and nonnullable generated Sparse output", ErrInvalidArgument)
	}
	if !spec.EnableAnalyzer {
		return nil, zero, fmt.Errorf("%w: BM25 function input field must set enable_analyzer to true", ErrInvalidArgument)
	}
	if assigned {
		spec.InputID, spec.OutputID = source.FieldID, target.FieldID
		if (len(function.InputFieldIds) != 0 && (len(function.InputFieldIds) != 1 || function.InputFieldIds[0] != spec.InputID)) || (len(function.OutputFieldIds) != 0 && (len(function.OutputFieldIds) != 1 || function.OutputFieldIds[0] != spec.OutputID)) {
			return nil, zero, fmt.Errorf("%w: BM25 field references disagree with names", ErrConflict)
		}
	}
	normalized := proto.Clone(schema).(*schemapb.CollectionSchema)
	for _, field := range normalized.Fields {
		field.IsFunctionOutput = field.Name == output
	}
	if assigned {
		normalized.Functions[0].InputFieldIds = []int64{spec.InputID}
		normalized.Functions[0].OutputFieldIds = []int64{spec.OutputID}
	}
	return normalized, spec, nil
}

func validateBM25DefaultWire(field *schemapb.FieldSchema) error {
	value := field.DefaultValue
	if value == nil {
		return nil
	}
	if isNil(value.Data) {
		return fmt.Errorf("%w: nil default oneof", ErrInvalidArgument)
	}
	if err := onlyFields(value, "bool_data", "int_data", "long_data", "float_data", "double_data", "string_data"); err != nil {
		return err
	}
	_, err := defaultValue(entity.NewField().ReadProto(field))
	return err
}

// This describes the existing Python target's native BM25 route, not a Go
// capability probe. The caller still owns corpus DDL, locks, metadata and GUCs.
func parseBM25IndexSpec(function bm25FunctionSpec, field *schemapb.FieldSchema, params map[string]string) (bm25IndexSpec, error) {
	zero := bm25IndexSpec{}
	if field == nil || !validName(function.Name) || !validFieldReference(function.InputField) || !validFieldReference(function.OutputField) || function.InputField == function.OutputField || field.Name != function.OutputField || field.DataType != schemapb.DataType_SparseFloatVector || !field.IsFunctionOutput || field.Nullable || field.IsPrimaryKey || field.AutoID || field.DefaultValue != nil {
		return zero, fmt.Errorf("%w: BM25 generated output index target", ErrInvalidArgument)
	}
	if err := onlyFields(field, "fieldID", "name", "description", "data_type", "type_params", "is_function_output"); err != nil {
		return zero, err
	}
	seen := map[string]bool{}
	for _, pair := range field.TypeParams {
		if err := onlyFields(pair, "key", "value"); err != nil {
			return zero, err
		}
		if seen[pair.Key] {
			return zero, fmt.Errorf("%w: duplicate BM25 output parameter", ErrInvalidArgument)
		}
		seen[pair.Key] = true
		if pair.Key != "dim" {
			return zero, fmt.Errorf("%w: BM25 output parameter", ErrUnsupported)
		}
		if _, err := annInteger(pair.Value, "dim", 1, 1000000000, true); err != nil {
			return zero, err
		}
	}
	if field.FieldID != function.OutputID {
		return zero, fmt.Errorf("%w: BM25 output ID", ErrConflict)
	}
	if params["index_type"] == "" {
		return zero, fmt.Errorf("%w: BM25 index_type required", ErrInvalidArgument)
	}
	if params["index_type"] != "SPARSE_INVERTED_INDEX" && params["index_type"] != "AUTOINDEX" {
		return zero, fmt.Errorf("%w: BM25 index type", ErrUnsupported)
	}
	metric, present := params["metric_type"]
	if present && metric == "" {
		return zero, fmt.Errorf("%w: empty BM25 metric", ErrInvalidArgument)
	}
	if present && metric != "BM25" {
		return zero, fmt.Errorf("%w: BM25 metric", ErrUnsupported)
	}
	for key := range params {
		if key != "index_type" && key != "metric_type" && key != "bm25_k1" && key != "bm25_b" && key != "drop_ratio_build" {
			return zero, fmt.Errorf("%w: BM25 index parameter %s", ErrUnsupported, key)
		}
	}
	build := map[string]float64{"bm25_k1": 1.2, "bm25_b": 0.75}
	for key, upper := range map[string]float64{"bm25_k1": 3, "bm25_b": 1} {
		if text, ok := params[key]; ok {
			number, err := bm25WireNumber(text)
			if err != nil || number < 0 || number > upper {
				return zero, fmt.Errorf("%w: BM25 numeric parameter %s", ErrInvalidArgument, key)
			}
			build[key] = number
		}
	}
	if text, present := params["drop_ratio_build"]; present {
		ratio, err := bm25WireNumber(text)
		if err != nil {
			return zero, fmt.Errorf("%w: BM25 drop ratio", ErrInvalidArgument)
		}
		if ratio != 0 {
			return zero, fmt.Errorf("%w: BM25 coordinate pruning", ErrUnsupported)
		}
	}
	requested := make(map[string]string, len(params))
	for key, value := range params {
		requested[key] = value
	}
	return bm25IndexSpec{RequestedType: params["index_type"], ExecutionType: "BM25", Metric: "BM25", SQLMethod: "bm25", SQLOperator: "<&>", RequestParams: requested, BuildParams: build, Settings: map[string]string{"bm25_k1": strconv.FormatFloat(build["bm25_k1"], 'g', -1, 64), "bm25_b": strconv.FormatFloat(build["bm25_b"], 'g', -1, 64), "enable_bm25_taat": "on", "enable_bm25_global_idf": "off", "enable_seqscan": "off"}, Physical: true}, nil
}
func bm25WireNumber(text string) (float64, error) {
	if !json.Valid([]byte(text)) {
		return 0, ErrInvalidArgument
	}
	number, err := strconv.ParseFloat(text, 64)
	if err != nil || math.IsNaN(number) || math.IsInf(number, 0) {
		return 0, ErrInvalidArgument
	}
	if number == 0 {
		number = 0
	}
	return number, nil
}
