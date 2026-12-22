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

package filter

import (
	"errors"
	"github.com/stretchr/testify/require"
	"math"
	"reflect"
	"strings"
	"testing"

	"github.com/milvus-io/milvus/client/v3/entity"
)

func compoundSchema() *entity.Schema {
	s := schema()
	s.Fields = append(s.Fields,
		&entity.Field{Name: "document", DataType: entity.FieldTypeJSON, Nullable: true},
		&entity.Field{Name: "tags", DataType: entity.FieldTypeArray, ElementType: entity.FieldTypeVarChar, Nullable: true},
		&entity.Field{Name: "scores", DataType: entity.FieldTypeArray, ElementType: entity.FieldTypeInt16},
		&entity.Field{Name: "ratio", DataType: entity.FieldTypeDouble},
	)
	return s
}

func TestSymbolicLogicalOperators(t *testing.T) {
	sql, args, err := Compile(schema(), `age > 1 && active || label == "ok"`, nil)
	require.Falsef(t, err != nil || !strings.Contains(sql, " AND ") || !strings.Contains(sql, " OR ") || len(args) != 2, "%v %v %v", sql, args, err)
}

func TestJSONPathsBindKeysAndPreserveIntegerPrecision(t *testing.T) {
	sql, args, err := Compile(compoundSchema(), `document["x'); DROP TABLE t; --"][0]["编号"] == 9007199254740993`, nil)
	require.NoError(t, err)
	require.Falsef(t, strings.Contains(sql, "DROP") || strings.Contains(sql, "编号") || !strings.Contains(sql, "jsonb_typeof"), "%v", sql)
	if len(args) != 4 || args[0] != `x'); DROP TABLE t; --` || args[1] != int64(0) || args[2] != "编号" || args[3] != "9007199254740993" {
		t.Fatal(args)
	}
	require.Falsef(t, !strings.Contains(sql, "::jsonb"), "%v", sql)
}

func TestArrayPathsAndElementTypes(t *testing.T) {
	for _, expr := range []string{`scores[0] >= 32767`, `tags[2] like "中%"`, `array_length(scores) == 3`, `array_contains(scores, {n})`, `array_contains_all(tags, ["one", "two"])`, `array_contains_any(scores, [1, 2])`} {
		params := map[string]any(nil)
		if strings.Contains(expr, "{n}") {
			params = map[string]any{"n": int16(3)}
		}
		sql, args, err := Compile(compoundSchema(), expr, params)
		require.Falsef(t, err != nil || len(args) == 0 || !strings.Contains(sql, "jsonb_"), "%v %v %v %v", expr, sql, args, err)
	}
	for _, expr := range []string{`scores[0] == true`, `scores[0] == 32768`, `array_contains(scores, "1")`, `array_contains_all(scores, [1, true])`, `array_contains(tags, ["one"])`, `tags["x"] == "one"`, `scores[0][0] == 1`, `age[0] == 1`, `document[-1] == 1`, `document[{key}] == 1`} {
		if _, _, err := Compile(compoundSchema(), expr, nil); !errors.Is(err, ErrInvalidArgument) {
			t.Fatal(expr, err)
		}
	}
}

func TestJSONContainsUsesCompleteElementEquality(t *testing.T) {
	for _, expr := range []string{`json_contains(document["items"], [1, 2, 2])`, `json_contains_all(document["items"], [[1, 2], "one", true])`, `json_contains_any(document["items"], [1, "1"])`} {
		sql, args, err := Compile(compoundSchema(), expr, nil)
		require.Falsef(t, err != nil || len(args) < 2 || !strings.Contains(sql, "jsonb_array_elements") || !strings.Contains(sql, " = ") || strings.Contains(sql, "@>") || !strings.Contains(sql, "CASE WHEN"), "%v %v %v %v", expr, sql, args, err)
	}
	sql, args, err := Compile(compoundSchema(), `json_contains(document, {v})`, map[string]any{"v": []any{int64(9007199254740993), "quote'", true}})
	require.Falsef(t, err != nil || len(args) != 1 || args[0] != `[9007199254740993,"quote'",true]`, "%v %v %v", sql, args, err)
}

func TestJSONNullAndMissingRemainDistinct(t *testing.T) {
	sql, args, err := Compile(compoundSchema(), `document["key"] == null`, nil)
	require.Falsef(t, !errors.Is(err, ErrInvalidArgument), "%v %v %v", sql, args, err)
	sql, args, err = Compile(compoundSchema(), `document["key"] is null`, nil)
	require.Falsef(t, err != nil || !reflect.DeepEqual(args, []any{"key"}) || !strings.Contains(sql, "IS NULL"), "%v %v %v", sql, args, err)
	for _, expr := range []string{`age == null`, `age != null`, `age > null`} {
		if _, _, err := Compile(schema(), expr, nil); err == nil {
			t.Fatal(expr)
		}
	}
	sql, _, err = Compile(compoundSchema(), `not json_contains(document["missing"], 1)`, nil)
	require.Falsef(t, err != nil || !strings.Contains(sql, "ELSE NULL END") || strings.Contains(sql, "COALESCE"), "%v %v", sql, err)
	sql, args, err = Compile(compoundSchema(), `json_contains_all(document["missing"], [])`, nil)
	require.Falsef(t, err != nil || sql != "TRUE" || len(args) != 0, "%v %v %v", sql, args, err)
	sql, _, err = Compile(compoundSchema(), `array_contains_all(tags, [])`, nil)
	require.Falsef(t, err != nil || !strings.Contains(sql, "IS NOT NULL"), "%v %v", sql, err)
}

func TestDynamicFieldPathUsesDedicatedColumn(t *testing.T) {
	s := compoundSchema()
	s.EnableDynamicField = true
	sql, args, err := Compile(s, `category["key"] == "one"`, nil)
	require.Falsef(t, err != nil || !strings.Contains(sql, `"_og_dynamic"`) || strings.Contains(sql, "category") || !reflect.DeepEqual(args, []any{"category", "key", `"one"`}), "%v %v %v", sql, args, err)
	if _, _, err := Compile(compoundSchema(), `category == 1`, nil); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
}

func TestTemplateTypesCompletenessAndBudgets(t *testing.T) {
	cycle := []any{nil}
	cycle[0] = cycle
	for _, tc := range []struct {
		expr   string
		values map[string]any
	}{
		{`id == {v}`, map[string]any{"v": math.Inf(1)}},
		{`id == {v}`, map[string]any{"v": true}},
		{`id == {v}`, map[string]any{"v": 1, "unused": 2}},
		{`id == {missing}`, nil},
		{`id in {v}`, map[string]any{"v": cycle}},
		{`json_contains(document, {v})`, map[string]any{"v": []any{math.NaN()}}},
		{`id in {v}`, map[string]any{"v": make([]int, 16385)}},
	} {
		if _, _, err := Compile(compoundSchema(), tc.expr, tc.values); !errors.Is(err, ErrInvalidArgument) {
			t.Fatal(tc.expr, err)
		}
	}
	for _, expr := range []string{strings.Repeat("(", 65) + `id == 1` + strings.Repeat(")", 65), strings.Repeat(" ", 65537) + "true", `document` + strings.Repeat(`[0]`, 65) + ` == 1`} {
		if _, _, err := Compile(compoundSchema(), expr, nil); !errors.Is(err, ErrInvalidArgument) {
			t.Fatal(err)
		}
	}
}

func TestUnknownFunctionsAndInvalidSyntaxHaveExplicitErrors(t *testing.T) {
	for _, expr := range []string{`unknown_func(id)`, `json_array_length(document)`} {
		if _, _, err := Compile(compoundSchema(), expr, nil); !errors.Is(err, ErrUnsupported) {
			t.Fatal(expr, err)
		}
	}
	for _, expr := range []string{`json_contains(document)`, `array_length(document) > 1`, `array_contains(document, 1)`, `json_contains(scores, 1)`, `json_contains_all(document, 1)`, `json_contains(document, age)`, `document[0.5] == 1`, `document["x"] = 1`, `age & 1`, `age | 1`, `label == "\x00"`} {
		if _, _, err := Compile(compoundSchema(), expr, nil); !errors.Is(err, ErrInvalidArgument) {
			t.Fatal(expr, err)
		}
	}
	if _, _, err := Compile(nil, `id == 1`, nil); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
}

func TestQuotedSyntaxCharactersRemainLiteralData(t *testing.T) {
	for _, expr := range []string{`label == "("`, `label == "["`, `label in ["]"]`, `json_contains(document, ")")`, `json_contains(document, "not")`, `document["]"] == "["`} {
		if _, _, err := Compile(compoundSchema(), expr, nil); err != nil {
			t.Error(expr, err)
		}
	}
	for _, expr := range []string{`document["x" "]" == 1`, `json_contains(document "," 1)`, `id in [1 "," 2]`, `tags > tags`, `tags == tags`} {
		if _, _, err := Compile(compoundSchema(), expr, nil); err == nil {
			t.Error("accepted", expr)
		}
	}
}

func TestJSONDecimalAndNumericArrayTemplates(t *testing.T) {
	for _, expr := range []string{`document["n"] > .5`, `document["n"] >= 01`, `document["n"] == 1.`, `document["n"] == 1.e2`} {
		if _, _, err := Compile(compoundSchema(), expr, nil); err != nil {
			t.Error(expr, err)
		}
	}
	sql, args, err := Compile(compoundSchema(), `array_contains(scores, {n})`, map[string]any{"n": int64(32767)})
	require.Falsef(t, err != nil || len(args) != 1 || args[0] != "32767" || !strings.Contains(sql, " = $1::jsonb"), "%v %v %v", sql, args, err)
}

func TestConstantEmptyListsDoNotLeakParameters(t *testing.T) {
	for _, expr := range []string{`3 in []`, `document["missing"] not in []`, `id == 7 and json_contains_any(document["missing"], [])`, `id == 7 and document["missing"] in []`} {
		sql, args, err := Compile(compoundSchema(), expr, nil)
		expected := 0
		if strings.HasPrefix(expr, "id") {
			expected = 1
		}
		if err != nil || len(args) != expected {
			t.Error(expr, sql, args, err)
		}
	}
}

func TestFloatFieldRejectsOverflowAndTemplateUTF8(t *testing.T) {
	s := compoundSchema()
	s.Fields = append(s.Fields, &entity.Field{Name: "single", DataType: entity.FieldTypeFloat})
	for _, tc := range []struct {
		expr   string
		params map[string]any
	}{
		{`single == 1e39`, nil},
		{`label == {v}`, map[string]any{"v": string([]byte{255})}},
		{`json_contains(document, {v})`, map[string]any{"v": string([]byte{255})}},
	} {
		if _, _, err := Compile(s, tc.expr, tc.params); !errors.Is(err, ErrInvalidArgument) {
			t.Error(tc.expr, err)
		}
	}
}

func TestContainsListCompilationHasBoundedSQL(t *testing.T) {
	values := make([]int16, 1000)
	for i := range values {
		values[i] = int16(i)
	}
	sql, args, err := Compile(compoundSchema(), `array_contains_all(scores, {v})`, map[string]any{"v": values})
	if err != nil || len(args) != 1 || len(sql) > 4096 {
		t.Fatal(len(sql), len(args), err)
	}
}

func TestFloatArrayTemplateNormalizesToStoredWidth(t *testing.T) {
	s := compoundSchema()
	s.Fields = append(s.Fields, &entity.Field{Name: "fractions", DataType: entity.FieldTypeArray, ElementType: entity.FieldTypeFloat})
	for _, test := range []struct {
		expr  string
		value any
		want  string
	}{
		{"array_contains(fractions,{v})", float64(float32(0.1)), "0.1"},
		{"array_contains_all(fractions,{v})", []float64{float64(float32(0.1))}, "[0.1]"},
	} {
		_, args, err := Compile(s, test.expr, map[string]any{"v": test.value})
		require.Falsef(t, err != nil || len(args) != 1 || args[0] != test.want, "%v %v", args, err)
	}
}

func TestIntegerDivisionAndJSONNullGuards(t *testing.T) {
	sql, _, err := Compile(schema(), `age / 4 == 7`, nil)
	require.NoError(t, err)
	require.Contains(t, sql, `pg_catalog.div(("f101")::numeric,($1)::numeric)::bigint`)
	sql, _, err = Compile(compoundSchema(), `document["key"] is null`, nil)
	require.Falsef(t, err != nil || !strings.Contains(sql, "'null'::jsonb"), "%v %v", sql, err)
}

func TestLargeIntegerDivisionFilters(t *testing.T) {
	const expr = "id == {n} and id / {d} == {q}"
	for _, n := range []int64{1999999999999999999, -1999999999999999999} {
		for _, d := range []int64{1000000000000000000, -1000000000000000000} {
			q, ok := evalConstIntDiv(n, d)
			require.True(t, ok)
			require.Equal(t, n/d, q)

			values := map[string]any{"n": n, "d": d, "q": q}
			sql, args, err := Compile(schema(), expr, values)
			require.NoError(t, err)
			require.Contains(t, sql, `pg_catalog.div(("f100")::numeric,($2)::numeric)::bigint`)
			require.NotContains(t, sql, "trunc(")
			require.Equal(t, []any{n, d, q}, args)

			predicate, deleteArgs, _, _, _, err := CompileDelete(schema(), expr, values)
			require.NoError(t, err)
			require.Equal(t, sql, predicate)
			require.Equal(t, args, deleteArgs)
		}
	}
}
