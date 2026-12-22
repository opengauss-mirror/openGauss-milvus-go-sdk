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
	"reflect"
	"strconv"

	"github.com/milvus-io/milvus/client/v3/entity"
)

// These limits describe the Python-validated openGauss 8.0.0-RC1 92597276
// profile. They are not a runtime capability probe or Go ANN verification.
const (
	annDenseDimensionLimit  = 2000
	annBinaryDimensionLimit = 64000
)

type annIndexSpec struct {
	FieldID                                         int64
	FieldName, RequestedType, ExecutionType, Metric string
	FieldType                                       entity.FieldType
	Dimension                                       int
	RequestParams                                   map[string]string
	BuildParams                                     map[string]int
	SQLMethod, SQLOpClass                           string
	SQLParams                                       map[string]int
	Physical, Degraded                              bool
}

type annSearchSpec struct {
	Settings      map[string]string
	IgnoredParams map[string]string
}

// parseANNIndexSpec consumes the flat KV shape emitted by official Go index
// constructors. Existing FLAT/BIN_FLAT handling stays outside this helper.
func (s annIndexSpec) halfExpression() bool {
	return s.FieldType == entity.FieldTypeFloat16Vector && s.ExecutionType == "HNSW" && s.Dimension > annDenseDimensionLimit && s.Dimension <= 4000
}

func (s annIndexSpec) halfCast() string { return fmt.Sprintf("::pg_catalog.halfvec(%d)", s.Dimension) }

func parseANNIndexSpec(field *entity.Field, params map[string]string) (annIndexSpec, error) {
	zero := annIndexSpec{}
	if field == nil || !validFieldReference(field.Name) || params["index_type"] == "" || params["metric_type"] == "" {
		return zero, fmt.Errorf("%w: ANN field or required index parameters", ErrInvalidArgument)
	}
	class := ""
	switch field.DataType {
	case entity.FieldTypeFloatVector, entity.FieldTypeFloat16Vector, entity.FieldTypeBFloat16Vector:
		class = "dense"
	case entity.FieldTypeBinaryVector:
		class = "binary"
	case entity.FieldTypeSparseVector:
		class = "sparse"
	default:
		return zero, fmt.Errorf("%w: ANN field type", ErrUnsupported)
	}
	if field.PrimaryKey || field.AutoID || field.DefaultValue != nil {
		return zero, fmt.Errorf("%w: ANN vector field flags", ErrInvalidArgument)
	}
	for key := range field.TypeParams {
		if key != "dim" {
			return zero, fmt.Errorf("%w: ANN field parameter %s", ErrUnsupported, key)
		}
	}
	dim, err := field.GetDim()
	if err != nil || dim < 1 || (class == "dense" && dim > 16000) || (class == "binary" && (dim > 83886080 || dim%8 != 0)) || (class == "sparse" && dim > 1000000000) {
		return zero, fmt.Errorf("%w: ANN field dimension", ErrInvalidArgument)
	}
	spec := annIndexSpec{
		FieldName: field.Name, FieldID: field.ID, FieldType: field.DataType, Dimension: int(dim),
		RequestedType: params["index_type"], Metric: params["metric_type"],
		RequestParams: map[string]string{}, BuildParams: map[string]int{}, SQLParams: map[string]int{},
	}
	for key, value := range params {
		if key != "index_type" && key != "metric_type" {
			spec.RequestParams[key] = value
		}
	}
	switch spec.RequestedType {
	case "HNSW", "IVF_FLAT":
		if class != "dense" {
			return zero, fmt.Errorf("%w: dense ANN index requires a dense vector field", ErrUnsupported)
		}
		spec.ExecutionType = spec.RequestedType
	case "BIN_IVF_FLAT":
		if class != "binary" {
			return zero, fmt.Errorf("%w: binary IVF requires a binary vector field", ErrUnsupported)
		}
		spec.ExecutionType = "BIN_IVF_FLAT"
	case "AUTOINDEX":
		switch class {
		case "dense":
			spec.ExecutionType = "HNSW"
		case "binary":
			spec.ExecutionType = "BIN_IVF_FLAT"
		case "sparse":
			spec.ExecutionType = "SPARSE_EXACT"
		}
	default:
		return zero, fmt.Errorf("%w: ANN index type %s", ErrUnsupported, spec.RequestedType)
	}
	if class == "dense" {
		if spec.Metric != "L2" && spec.Metric != "IP" && spec.Metric != "COSINE" {
			return zero, fmt.Errorf("%w: dense ANN metric", ErrUnsupported)
		}
		if dim > annDenseDimensionLimit && !spec.halfExpression() {
			return zero, fmt.Errorf("%w: historical target dense ANN dimension capacity", ErrUnsupported)
		}
		spec.SQLOpClass = map[string]string{"L2": "vector_l2_ops", "IP": "vector_ip_ops", "COSINE": "vector_cosine_ops"}[spec.Metric]
		if spec.halfExpression() {
			spec.SQLOpClass = "halfvec" + spec.SQLOpClass[len("vector"):]
		}
	} else if class == "binary" {
		// This target has bit_hamming_ops for ivfflat, but lacks its Jaccard
		// counterpart. Do not infer support from the separate HNSW opclasses.
		if spec.Metric != "HAMMING" {
			return zero, fmt.Errorf("%w: historical target binary IVF metric", ErrUnsupported)
		}
		if dim > annBinaryDimensionLimit {
			return zero, fmt.Errorf("%w: historical target binary IVF dimension capacity", ErrUnsupported)
		}
		spec.SQLOpClass = "bit_hamming_ops"
	} else if spec.Metric != "IP" {
		return zero, fmt.Errorf("%w: sparse AUTO metric", ErrUnsupported)
	}
	allowed := map[string]bool{}
	if spec.RequestedType == "AUTOINDEX" {
		if class == "sparse" {
			allowed["drop_ratio_build"] = true
		}
	} else if spec.ExecutionType == "HNSW" {
		allowed["M"], allowed["efConstruction"] = true, true
	} else {
		allowed["nlist"] = true
	}
	for key := range spec.RequestParams {
		if !allowed[key] {
			return zero, fmt.Errorf("%w: ANN build parameter %s", ErrUnsupported, key)
		}
	}
	if spec.ExecutionType == "SPARSE_EXACT" {
		if ratio, ok := spec.RequestParams["drop_ratio_build"]; ok {
			if err := parseSparseBuildRatio(ratio); err != nil {
				return zero, err
			}
		}
		spec.Degraded = true
		return spec, nil
	}
	spec.Physical = true
	if spec.ExecutionType == "HNSW" {
		degree, budget := 16, 64
		if spec.RequestedType == "AUTOINDEX" {
			budget = 128
		} else {
			degree, err = annBuildInteger(spec.RequestParams, "M", 16, 2, 100)
			if err == nil {
				budget, err = annBuildInteger(spec.RequestParams, "efConstruction", 64, 2*degree, 1000)
			}
			if err != nil {
				return zero, err
			}
		}
		spec.BuildParams = map[string]int{"M": degree, "efConstruction": budget}
		spec.SQLMethod = "hnsw"
		spec.SQLParams = map[string]int{"m": degree, "ef_construction": budget}
	} else {
		lists, err := annBuildInteger(spec.RequestParams, "nlist", 100, 1, 32768)
		if err != nil {
			return zero, err
		}
		spec.BuildParams = map[string]int{"nlist": lists}
		spec.SQLMethod = "ivfflat"
		spec.SQLParams = map[string]int{"lists": lists}
	}
	return spec, nil
}

func annBuildInteger(params map[string]string, key string, fallback, lower, upper int) (int, error) {
	value, exists := params[key]
	if !exists {
		return annInteger(fallback, key, lower, upper, false)
	}
	return annInteger(value, key, lower, upper, true)
}

func annInteger(value any, key string, lower, upper int, allowText bool) (int, error) {
	text := ""
	switch v := value.(type) {
	case string:
		if allowText {
			text = v
		}
	case json.Number:
		text = string(v)
	default:
		numeric := reflect.ValueOf(value)
		switch numeric.Kind() {
		case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
			text = strconv.FormatInt(numeric.Int(), 10)
		case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
			text = strconv.FormatUint(numeric.Uint(), 10)
		}
	}
	valid := text != ""
	for _, c := range text {
		if c < '0' || c > '9' {
			valid = false
			break
		}
	}
	n, err := strconv.ParseInt(text, 10, 64)
	if !valid || err != nil || n < int64(lower) || n > int64(upper) {
		return 0, fmt.Errorf("%w: ANN integer parameter %s", ErrInvalidArgument, key)
	}
	return int(n), nil
}

// parseANNSearchParams returns transaction-local setting values only; the
// caller owns applying/restoring them. Decode JSON using UseNumber first.
func parseANNSearchParams(spec annIndexSpec, params map[string]any) (annSearchSpec, error) {
	zero := annSearchSpec{}
	if spec.ExecutionType != "HNSW" && spec.ExecutionType != "IVF_FLAT" && spec.ExecutionType != "BIN_IVF_FLAT" && spec.ExecutionType != "SPARSE_EXACT" {
		return zero, fmt.Errorf("%w: ANN execution route", ErrUnsupported)
	}
	result := annSearchSpec{Settings: map[string]string{}, IgnoredParams: map[string]string{}}
	for key, value := range params {
		switch key {
		case "ef", "nprobe":
			upper, setting := 1000000, "hnsw_ef_search"
			matches := spec.ExecutionType == "HNSW"
			if key == "nprobe" {
				upper, setting = 32768, "ivfflat_probes"
				matches = spec.ExecutionType == "IVF_FLAT" || spec.ExecutionType == "BIN_IVF_FLAT"
			}
			if !matches {
				return zero, fmt.Errorf("%w: search parameter %s does not match execution route", ErrUnsupported, key)
			}
			number, err := annInteger(value, key, 1, upper, false)
			if err != nil {
				return zero, err
			}
			result.Settings[setting] = strconv.Itoa(number)
		case "M", "efConstruction":
			lower, upper := 2, 100
			if key == "efConstruction" {
				lower, upper = 1, 1000
			}
			number, err := annInteger(value, key, lower, upper, true)
			if err != nil {
				return zero, err
			}
			_ = number
			return zero, fmt.Errorf("%w: build-only ANN search parameter %s", ErrUnsupported, key)
		case "drop_ratio_search":
			var number float64
			var err error
			if v, ok := value.(json.Number); ok {
				number, err = v.Float64()
			} else {
				v := reflect.ValueOf(value)
				switch v.Kind() {
				case reflect.Float32, reflect.Float64:
					number = v.Float()
				case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
					number = float64(v.Int())
				case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
					number = float64(v.Uint())
				default:
					err = ErrInvalidArgument
				}
			}
			if err != nil || math.IsNaN(number) || math.IsInf(number, 0) || number < 0 || number >= 1 {
				return zero, fmt.Errorf("%w: drop_ratio_search", ErrInvalidArgument)
			}
			if number != 0 {
				return zero, fmt.Errorf("%w: nonzero drop_ratio_search", ErrUnsupported)
			}
			if spec.ExecutionType != "SPARSE_EXACT" {
				return zero, fmt.Errorf("%w: drop_ratio_search requires sparse execution", ErrUnsupported)
			}
			result.IgnoredParams[key] = "0"
		default:
			return zero, fmt.Errorf("%w: ANN search parameter %s", ErrUnsupported, key)
		}
	}
	return result, nil
}
