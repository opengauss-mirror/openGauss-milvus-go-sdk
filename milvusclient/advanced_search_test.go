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
	"errors"
	"github.com/stretchr/testify/require"
	"math"
	"reflect"
	"testing"

	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/index"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
)

func TestSearchRangeOfficialParamsBindLogicalScore(t *testing.T) {
	for _, tc := range []struct {
		metric         string
		radius, filter float64
		predicate      string
	}{
		{"L2", 9, 4, "(power(distance,2)) < $4 AND (power(distance,2)) >= $5"},
		{"HAMMING", 9, 4, "(power(distance,2)) < $4 AND (power(distance,2)) >= $5"},
		{"JACCARD", 1, 0.5, "(power(distance,2)) < $4 AND (power(distance,2)) >= $5"},
		{"IP", -1, 3, "(power(distance,2)) > $4 AND (power(distance,2)) <= $5"},
		{"COSINE", -1, 0.5, "(power(distance,2)) > $4 AND (power(distance,2)) <= $5"},
	} {
		t.Run(tc.metric, func(t *testing.T) {
			params := index.NewCustomAnnParam()
			params.WithRadius(tc.radius)
			params.WithRangeFilter(tc.filter)
			params.WithExtraParam("ef", 128)
			spec, remaining, err := parseSearchRange(tc.metric, params.Params())
			require.NoError(t, err)
			predicate, args, err := searchRangePredicate(spec, "power(distance,2)", 4)
			require.Falsef(t, err != nil || predicate != tc.predicate || !reflect.DeepEqual(args, []any{tc.radius, tc.filter}), "%v %v %v", predicate, args, err)
			if !reflect.DeepEqual(remaining, map[string]any{"ef": 128}) || len(params.Params()) != 3 {
				t.Fatal("range extraction lost ANN settings or mutated input", remaining, params.Params())
			}
			remaining["ef"] = 99
			require.Falsef(t, params.Params()["ef"] != 128, "%v", "remaining map aliases caller input")
		})
	}
}
func TestSearchRangeSingleBoundAndZero(t *testing.T) {
	for _, tc := range []struct {
		metric string
		radius float64
		want   string
	}{{"L2", 0, "(score) < $1"}, {"IP", -2, "(score) > $1"}} {
		spec, _, err := parseSearchRange(tc.metric, map[string]any{"radius": tc.radius})
		require.NoError(t, err)
		predicate, args, err := searchRangePredicate(spec, "score", 1)
		require.Falsef(t, err != nil || predicate != tc.want || !reflect.DeepEqual(args, []any{tc.radius}), "%v %v %v", predicate, args, err)
	}
	spec, remaining, err := parseSearchRange("L2", nil)
	require.Falsef(t, err != nil || len(remaining) != 0, "%v %v %v", spec, remaining, err)
	predicate, args, err := searchRangePredicate(spec, "score", 1)
	require.Falsef(t, err != nil || predicate != "TRUE" || len(args) != 0, "%v %v %v", predicate, args, err)
}
func TestSearchRangeRejectsMalformedAndInvertedBounds(t *testing.T) {
	for _, value := range []any{nil, true, false, "1", math.NaN(), math.Inf(1), math.Inf(-1), []int{1}, json.Number("NaN"), json.Number("1e999"), json.Number("01")} {
		if _, _, err := parseSearchRange("L2", map[string]any{"radius": value}); !errors.Is(err, ErrInvalidArgument) {
			t.Errorf("radius %v (%T): %v", value, value, err)
		}
		if _, _, err := parseSearchRange("L2", map[string]any{"radius": 9, "range_filter": value}); !errors.Is(err, ErrInvalidArgument) {
			t.Errorf("filter %v (%T): %v", value, value, err)
		}
	}
	for _, tc := range []struct {
		metric string
		params map[string]any
	}{
		{"L2", map[string]any{"range_filter": 1}}, {"L2", map[string]any{"radius": -1}},
		{"HAMMING", map[string]any{"radius": 4, "range_filter": -1}},
		{"L2", map[string]any{"radius": 4, "range_filter": 4}}, {"JACCARD", map[string]any{"radius": 1, "range_filter": 2}},
		{"IP", map[string]any{"radius": 3, "range_filter": 1}}, {"COSINE", map[string]any{"radius": 1, "range_filter": 1}},
	} {
		if _, _, err := parseSearchRange(tc.metric, tc.params); !errors.Is(err, ErrInvalidArgument) {
			t.Error(tc, err)
		}
	}
	if _, _, err := parseSearchRange("BM25", map[string]any{"radius": 1}); !errors.Is(err, ErrUnsupported) {
		t.Fatal(err)
	}
	for _, value := range []any{float32(1), int8(1), int16(1), int32(1), int64(1), uint(1), uint8(1), uint16(1), uint32(1), uint64(1), json.Number("1e0")} {
		if _, _, err := parseSearchRange("L2", map[string]any{"radius": value}); err != nil {
			t.Error(value, err)
		}
	}
	spec, _, err := parseSearchRange("L2", map[string]any{"radius": 1})
	require.NoError(t, err)
	if _, _, err = searchRangePredicate(spec, "score", 0); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
}
func advancedGroupSchema(kind entity.FieldType, nullable bool) *entity.Schema {
	return entity.NewSchema().WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).WithField(entity.NewField().WithName("category").WithDataType(kind).WithNullable(nullable)).WithField(entity.NewField().WithName("vector").WithDataType(entity.FieldTypeFloatVector).WithDim(2))
}
func TestSearchGroupingOfficialRequestDefaultAndStrict(t *testing.T) {
	schema := advancedGroupSchema(entity.FieldTypeVarChar, true)
	for _, strict := range []bool{false, true} {
		request, err := official.NewSearchOption("documents", 2, []entity.Vector{entity.FloatVector{0, 0}}).WithANNSField("vector").WithGroupByField("category").WithGroupSize(1).WithStrictGroupSize(strict).Request()
		require.NoError(t, err)
		groups := map[string]string{}
		for _, kv := range request.SearchParams {
			switch kv.Key {
			case "group_by_field", "group_size", "strict_group_size":
				groups[kv.Key] = kv.Value
			}
		}
		spec, err := parseSearchGrouping(schema, entity.FieldTypeFloatVector, groups)
		require.Falsef(t, err != nil || spec.field != schema.Fields[1] || spec.strict != strict, "%v %v", spec, err)
	}
	spec, err := parseSearchGrouping(schema, entity.FieldTypeSparseVector, map[string]string{"group_by_field": "category"})
	require.Falsef(t, err != nil || spec.field != schema.Fields[1] || spec.strict, "%v %v %v", "sparse ordinary-vector grouping", spec, err)
	empty, err := parseSearchGrouping(nil, entity.FieldTypeSparseVector, nil)
	require.Falsef(t, err != nil || empty.field != nil, "%v %v", empty, err)
}
func TestSearchGroupingOnlyDeclaredScalarFields(t *testing.T) {
	for _, kind := range []entity.FieldType{entity.FieldTypeBool, entity.FieldTypeInt8, entity.FieldTypeInt16, entity.FieldTypeInt32, entity.FieldTypeInt64, entity.FieldTypeVarChar} {
		schema := advancedGroupSchema(kind, true)
		spec, err := parseSearchGrouping(schema, entity.FieldTypeBinaryVector, map[string]string{"group_by_field": "category"})
		require.Falsef(t, err != nil || spec.field != schema.Fields[1] || !spec.field.Nullable, "%v %v %v", kind, spec, err)
	}
	for _, kind := range []entity.FieldType{entity.FieldTypeFloat, entity.FieldTypeDouble, entity.FieldTypeJSON, entity.FieldTypeArray, entity.FieldTypeFloatVector} {
		if _, err := parseSearchGrouping(advancedGroupSchema(kind, false), entity.FieldTypeFloatVector, map[string]string{"group_by_field": "category"}); !errors.Is(err, ErrUnsupported) {
			t.Fatal(kind, err)
		}
	}
	schema := advancedGroupSchema(entity.FieldTypeVarChar, true)
	schema.EnableDynamicField = true
	for _, name := range []string{"missing", "dynamic_group", "_og_partition"} {
		if _, err := parseSearchGrouping(schema, entity.FieldTypeFloatVector, map[string]string{"group_by_field": name}); !errors.Is(err, ErrInvalidArgument) {
			t.Fatal(name, err)
		}
	}
	schema.Fields[1].IsDynamic = true
	if _, err := parseSearchGrouping(schema, entity.FieldTypeFloatVector, map[string]string{"group_by_field": "category"}); !errors.Is(err, ErrUnsupported) {
		t.Fatal(err)
	}
}
func TestSearchGroupingRejectsUnsupportedOrMalformedOptions(t *testing.T) {
	schema := advancedGroupSchema(entity.FieldTypeInt32, false)
	for _, tc := range []struct {
		params map[string]string
		kind   error
	}{
		{map[string]string{"group_by_field": "category", "group_size": "2"}, ErrUnsupported},
		{map[string]string{"group_by_field": "category", "group_size": "0"}, ErrInvalidArgument},
		{map[string]string{"group_by_field": "category", "group_size": "-1"}, ErrInvalidArgument},
		{map[string]string{"group_by_field": "category", "group_size": "1.0"}, ErrInvalidArgument},
		{map[string]string{"group_by_field": "category", "group_size": "01"}, ErrInvalidArgument},
		{map[string]string{"group_by_field": "category", "strict_group_size": "1"}, ErrInvalidArgument},
		{map[string]string{"group_by_field": "category", "strict_group_size": "TRUE"}, ErrInvalidArgument},
		{map[string]string{"strict_group_size": "true"}, ErrInvalidArgument},
		{map[string]string{"group_by_field": "category", "future_group": "x"}, ErrUnsupported},
	} {
		if _, err := parseSearchGrouping(schema, entity.FieldTypeFloatVector, tc.params); !errors.Is(err, tc.kind) {
			t.Error(tc.params, err)
		}
	}
	if _, err := parseSearchGrouping(nil, entity.FieldTypeFloatVector, map[string]string{"group_by_field": "category"}); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
	if _, err := parseSearchGrouping(schema, entity.FieldTypeInt8Vector, map[string]string{"group_by_field": "category"}); !errors.Is(err, ErrUnsupported) {
		t.Fatal(err)
	}
}
func TestGroupedSearchSQLRejectsInvalidInputs(t *testing.T) {
	schema := advancedGroupSchema(entity.FieldTypeBool, false)
	group, err := parseSearchGrouping(schema, entity.FieldTypeFloatVector, map[string]string{"group_by_field": "category"})
	require.NoError(t, err)

	if _, err = groupedVectorSearchStatement(`"s"."t"`, schema.Fields[:1], "vector", "id", "TRUE", "distance", "BM25", group, 1); !errors.Is(err, ErrUnsupported) {
		t.Fatal(err)
	}
	if _, err = groupedVectorSearchStatement(`"s"."t"`, schema.Fields[:1], "vector", "id", "TRUE", "distance", "L2", searchGroupSpec{}, 1); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
	if _, err = groupedVectorSearchStatement(`"s"."t"`, nil, "vector", "id", "TRUE", "distance", "L2", group, 1); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
	if _, err = groupedVectorSearchStatement(`"s"."t"`, schema.Fields[:1], "vector", "id", "TRUE", "distance", "L2", group, 0); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
}
