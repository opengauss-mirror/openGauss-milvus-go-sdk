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
	"strconv"
)

func newBM25IndexDefinition(record *collectionRecord, field, name string, params map[string]string) (indexDefinition, bm25FunctionSpec, bm25IndexSpec, error) {
	zero, noFunction, noSpec := indexDefinition{}, bm25FunctionSpec{}, bm25IndexSpec{}
	if record == nil || record.collection == nil || record.collection.Schema == nil || !validPhysicalName(record.physical) || !validFieldReference(field) || !validFieldReference(name) {
		return zero, noFunction, noSpec, ErrInvalidArgument
	}
	function, present, err := collectionBM25Function(record)
	if err != nil {
		return zero, noFunction, noSpec, err
	}
	if !present || field != function.OutputField || !isBM25GeneratedField(record.collection.Schema, field) {
		return zero, noFunction, noSpec, fmt.Errorf("%w: BM25 requires a generated output", ErrUnsupported)
	}
	output := schemaField(record.collection.Schema, field)
	if output == nil {
		return zero, noFunction, noSpec, ErrConflict
	}
	wire := output.ProtoMessage()
	wire.IsFunctionOutput = true // Official entity.Field omits this protobuf flag.
	spec, err := parseBM25IndexSpec(function, wire, params)
	if err != nil {
		return zero, noFunction, noSpec, err
	}
	if old, ok := record.indexes[field]; ok && spec.RequestedType == "AUTOINDEX" && old.Type == spec.RequestedType && old.Name == name {
		fn, stored, err := storedBM25Index(record, old)
		if err != nil {
			return zero, noFunction, noSpec, err
		}
		for key, value := range stored.BuildParams {
			if _, explicit := params[key]; explicit && spec.BuildParams[key] != value {
				return zero, noFunction, noSpec, fmt.Errorf("%w: BM25 %s differs from existing index", ErrConflict, key)
			}
		}
		return old, fn, stored, nil
	}
	definition := indexDefinition{Name: name, Field: field, Type: spec.RequestedType, Metric: spec.Metric, Execution: spec.ExecutionType,
		Physical: physicalBM25IndexName(record.physical, name), BuildParams: canonicalBM25BuildParams(spec.BuildParams)}
	// Use one canonical replay shape for creation, duplicate validation, writes
	// and search; explicit drop=0 and omitted default values have equal meaning.
	function, canonical, err := storedBM25Index(record, definition)
	if err != nil {
		return zero, noFunction, noSpec, err
	}
	return definition, function, canonical, nil
}

// Validate stored logical identity before checking real corpus ownership. Never
// reinterpret a damaged BM25 definition as an ordinary Sparse or ANN index.
func storedBM25Index(record *collectionRecord, definition indexDefinition) (bm25FunctionSpec, bm25IndexSpec, error) {
	bad := func() (bm25FunctionSpec, bm25IndexSpec, error) {
		return bm25FunctionSpec{}, bm25IndexSpec{}, fmt.Errorf("%w: stored BM25 index definition", ErrConflict)
	}
	function, present, err := collectionBM25Function(record)
	if err != nil || !present || !function.EnableAnalyzer || !validPhysicalName(record.physical) || !validFieldReference(definition.Name) || definition.Field != function.OutputField || !isBM25GeneratedField(record.collection.Schema, definition.Field) || definition.Metric != "BM25" || definition.Execution != "BM25" || (definition.Type != "SPARSE_INVERTED_INDEX" && definition.Type != "AUTOINDEX") || definition.Physical != physicalBM25IndexName(record.physical, definition.Name) {
		return bad()
	}
	field := schemaField(record.collection.Schema, definition.Field)
	if field == nil {
		return bad()
	}
	var build map[string]float64
	if err = json.Unmarshal([]byte(definition.BuildParams), &build); err != nil || len(build) != 2 || canonicalBM25BuildParams(build) != definition.BuildParams {
		return bad()
	}
	params := map[string]string{"index_type": definition.Type, "metric_type": definition.Metric}
	for key, value := range build {
		params[key] = strconv.FormatFloat(value, 'g', -1, 64)
	}
	wire := field.ProtoMessage()
	wire.IsFunctionOutput = true
	spec, err := parseBM25IndexSpec(function, wire, params)
	if err != nil || spec.ExecutionType != definition.Execution || spec.Metric != definition.Metric || !spec.Physical || canonicalBM25BuildParams(spec.BuildParams) != definition.BuildParams {
		return bad()
	}
	return function, spec, nil
}
