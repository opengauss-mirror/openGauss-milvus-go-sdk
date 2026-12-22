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
	"strings"

	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
	"github.com/milvus-io/milvus/client/v3/entity"
)

type searchRangeSpec struct {
	metric              string
	radius, rangeFilter *float64
}

type searchGroupSpec struct {
	field  *entity.Field
	strict bool
}

// parseSearchRange extracts only range options. The fresh remaining map is for
// the existing ANN validator, which must validate every remaining parameter.
func parseSearchRange(metric string, params map[string]any) (searchRangeSpec, map[string]any, error) {
	spec := searchRangeSpec{metric: metric}
	remaining := make(map[string]any, len(params))
	for key, value := range params {
		if key != "radius" && key != "range_filter" {
			remaining[key] = value
			continue
		}
		number, err := finiteSearchNumber(value)
		if err != nil {
			return searchRangeSpec{}, nil, fmt.Errorf("%w: search range %s", ErrInvalidArgument, key)
		}
		if key == "radius" {
			spec.radius = &number
		} else {
			spec.rangeFilter = &number
		}
	}
	if _, err := validateSearchRange(spec); err != nil {
		return searchRangeSpec{}, nil, err
	}
	return spec, remaining, nil
}

func finiteSearchNumber(value any) (float64, error) {
	var number float64
	if encoded, ok := value.(json.Number); ok {
		if !json.Valid([]byte(encoded)) {
			return 0, ErrInvalidArgument
		}
		var err error
		number, err = encoded.Float64()
		if err != nil {
			return 0, ErrInvalidArgument
		}
	} else {
		numeric := reflect.ValueOf(value)
		switch numeric.Kind() {
		case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
			number = float64(numeric.Int())
		case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
			number = float64(numeric.Uint())
		case reflect.Float32, reflect.Float64:
			number = numeric.Float()
		default:
			return 0, ErrInvalidArgument
		}
	}
	if math.IsNaN(number) || math.IsInf(number, 0) {
		return 0, ErrInvalidArgument
	}
	return number, nil
}

// The range is in public score units: L2 is squared distance, IP/COSINE are
// similarities. Native Milvus boundary/NULL behavior still needs real probes.
func validateSearchRange(spec searchRangeSpec) (higherBetter bool, err error) {
	switch spec.metric {
	case "L2", "HAMMING", "JACCARD":
	case "IP", "COSINE":
		higherBetter = true
	default:
		return false, fmt.Errorf("%w: search range metric", ErrUnsupported)
	}
	if spec.radius == nil {
		if spec.rangeFilter != nil {
			return false, fmt.Errorf("%w: range_filter requires radius", ErrInvalidArgument)
		}
		return higherBetter, nil
	}
	for _, bound := range []*float64{spec.radius, spec.rangeFilter} {
		if bound == nil {
			continue
		}
		if math.IsNaN(*bound) || math.IsInf(*bound, 0) || (!higherBetter && *bound < 0) {
			return false, fmt.Errorf("%w: search range bound", ErrInvalidArgument)
		}
	}
	if spec.rangeFilter != nil && ((!higherBetter && *spec.rangeFilter >= *spec.radius) || (higherBetter && *spec.rangeFilter <= *spec.radius)) {
		return false, fmt.Errorf("%w: search range ordering", ErrInvalidArgument)
	}
	return higherBetter, nil
}

// score is a trusted product-generated SQL expression. All user bounds remain
// bound values, starting after the caller's vector/filter/partition arguments.
func searchRangePredicate(spec searchRangeSpec, score string, firstPosition int) (string, []any, error) {
	if strings.TrimSpace(score) == "" || firstPosition < 1 || firstPosition == math.MaxInt {
		return "", nil, ErrInvalidArgument
	}
	higher, err := validateSearchRange(spec)
	if err != nil {
		return "", nil, err
	}
	if spec.radius == nil {
		return "TRUE", nil, nil
	}
	radiusOp, filterOp := "<", ">="
	if higher {
		radiusOp, filterOp = ">", "<="
	}
	predicate := fmt.Sprintf("(%s) %s $%d", score, radiusOp, firstPosition)
	args := []any{*spec.radius}
	if spec.rangeFilter != nil {
		predicate += fmt.Sprintf(" AND (%s) %s $%d", score, filterOp, firstPosition+1)
		args = append(args, *spec.rangeFilter)
	}
	return predicate, args, nil
}

func ordinaryGroupingVector(kind entity.FieldType) bool {
	return isDenseVectorType(kind) || kind == entity.FieldTypeBinaryVector || kind == entity.FieldTypeSparseVector
}
func groupingScalar(field *entity.Field) bool {
	if field == nil || field.IsDynamic {
		return false
	}
	switch field.DataType {
	case entity.FieldTypeBool, entity.FieldTypeInt8, entity.FieldTypeInt16, entity.FieldTypeInt32, entity.FieldTypeInt64, entity.FieldTypeVarChar:
		return true
	default:
		return false
	}
}

// params contains only the three top-level group search KVs, not AnnParam.
// For one-row groups strict=true is satisfied by the same rank=1 selection.
func parseSearchGrouping(schema *entity.Schema, vectorKind entity.FieldType, params map[string]string) (searchGroupSpec, error) {
	zero := searchGroupSpec{}
	for key := range params {
		if key != "group_by_field" && key != "group_size" && key != "strict_group_size" {
			return zero, fmt.Errorf("%w: group search parameter %s", ErrUnsupported, key)
		}
	}
	if size, provided := params["group_size"]; provided {
		number, err := strconv.Atoi(size)
		if err != nil || number < 1 || strconv.Itoa(number) != size {
			return zero, fmt.Errorf("%w: group_size", ErrInvalidArgument)
		}
		if number != 1 {
			return zero, fmt.Errorf("%w: group_size greater than one", ErrUnsupported)
		}
	}
	strict := false
	if value, provided := params["strict_group_size"]; provided {
		if value != "true" && value != "false" {
			return zero, fmt.Errorf("%w: strict_group_size", ErrInvalidArgument)
		}
		strict = value == "true"
	}
	name := params["group_by_field"]
	if name == "" {
		if strict {
			return zero, fmt.Errorf("%w: strict grouping requires group_by_field", ErrInvalidArgument)
		}
		return zero, nil
	}
	if !validFieldReference(name) || schema == nil {
		return zero, fmt.Errorf("%w: group field", ErrInvalidArgument)
	}
	if !ordinaryGroupingVector(vectorKind) {
		return zero, fmt.Errorf("%w: group vector type", ErrUnsupported)
	}
	var selected *entity.Field
	for _, field := range schema.Fields {
		if field != nil && field.Name == name {
			if selected != nil {
				return zero, fmt.Errorf("%w: duplicate group field", ErrInvalidArgument)
			}
			selected = field
		}
	}
	if selected == nil {
		return zero, fmt.Errorf("%w: declared group field required", ErrInvalidArgument)
	}
	if !groupingScalar(selected) {
		return zero, fmt.Errorf("%w: group field type", ErrUnsupported)
	}
	return searchGroupSpec{field: selected, strict: strict}, nil
}

// This is the exact grouped SQL path. The caller passes trusted relation,
// logical score and a combined scalar/partition/range predicate. No candidate
// LIMIT occurs before either ranking stage.
func groupedVectorSearchStatement(relation string, fields []*entity.Field, vectorName, primaryName, filter, score, metric string, group searchGroupSpec, limitPosition int) (string, error) {
	if strings.TrimSpace(relation) == "" || strings.TrimSpace(filter) == "" || strings.TrimSpace(score) == "" || !validFieldReference(vectorName) || !validFieldReference(primaryName) || len(fields) == 0 || group.field == nil || !validFieldReference(group.field.Name) || limitPosition < 1 || limitPosition == math.MaxInt {
		return "", ErrInvalidArgument
	}
	if !groupingScalar(group.field) {
		return "", fmt.Errorf("%w: group field type", ErrUnsupported)
	}
	for _, field := range fields {
		if field == nil {
			return "", ErrInvalidArgument
		}
	}
	higher, err := validateSearchRange(searchRangeSpec{metric: metric})
	if err != nil {
		return "", err
	}
	direction := "ASC"
	if higher {
		direction = "DESC"
	}
	ordering := `"_og_score" ` + direction + `,"_og_row_id" ASC`
	source := `SELECT *,` + score + ` AS "_og_score" FROM ` + relation + ` WHERE NOT "_og_deleted" AND ` + pq.QuoteIdentifier(vectorName) + ` IS NOT NULL AND (` + filter + `)`
	keys := `SELECT *,ROW_NUMBER() OVER (PARTITION BY ` + pq.QuoteIdentifier(primaryName) + ` ORDER BY ` + ordering + `) AS "_og_key_rank" FROM (` + source + `) AS "_og_group_source"`
	groups := `SELECT *,ROW_NUMBER() OVER (PARTITION BY ` + pq.QuoteIdentifier(fieldColumn(group.field)) + ` ORDER BY ` + ordering + `) AS "_og_group_rank" FROM (` + keys + `) AS "_og_keys" WHERE "_og_key_rank"=1`
	query := `SELECT ` + textProjection(fields) + `,"_og_score" FROM (` + groups + `) AS "_og_groups" WHERE "_og_group_rank"=1 ORDER BY ` + ordering + fmt.Sprintf(" LIMIT $%d OFFSET $%d", limitPosition, limitPosition+1)
	return query, nil
}
