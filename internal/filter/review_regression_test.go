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
	"github.com/stretchr/testify/require"
	"reflect"
	"strings"
	"testing"

	"github.com/milvus-io/milvus/client/v3/entity"
)

func TestExistsUsesRawJSONPath(t *testing.T) {
	schema := entity.NewSchema().
		WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).
		WithField(entity.NewField().WithName("doc").WithDataType(entity.FieldTypeJSON)).
		WithDynamicFieldEnabled(true)
	stmt, args, err := Compile(schema, `NOT EXISTS doc["missing"] OR EXISTS extra[0] AND id > 0`, nil)
	require.NoError(t, err)
	require.Falsef(t, strings.Count(stmt, " IS NOT NULL") != 2 || !reflect.DeepEqual(args, []any{"missing", "extra", int64(0), int64(0)}), "unexpected EXISTS SQL or parameters: %s %v", stmt, args)
	if _, _, err = Compile(schema, "EXISTS id", nil); err == nil {
		t.Fatal("EXISTS accepted a scalar")
	}
}

func TestDeleteRejectsFoldedEmptyMembership(t *testing.T) {
	schema := entity.NewSchema().WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).
		WithField(entity.NewField().WithName("doc").WithDataType(entity.FieldTypeJSON))
	for _, expression := range []string{"id not in []", "not (id in [])", "id > 0 or id not in {ids}",
		`json_contains_all(doc["missing"], [])`, "not json_contains_any(doc, [])",
		"id > 0 or json_contains_all(doc, {ids})"} {
		var templates map[string]any
		if strings.Contains(expression, "{ids}") {
			templates = map[string]any{"ids": []int64{}}
		}
		sql, _, keys, direct, always, err := CompileDelete(schema, expression, templates)
		require.Falsef(t, err != nil || sql == "" || !always || direct || len(keys) != 0, "%s: want a constant-true predicate without direct keys, got %q, %v, %v, %v, %v", expression, sql, keys, direct, always, err)
	}
}

func TestExistsRemainsLegalAsFieldName(t *testing.T) {
	key := entity.NewSchema().WithField(entity.NewField().WithName("exists").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true))
	for _, input := range []string{"exists == 1", "exists in [1]", "exists not in [1]"} {
		if _, _, err := Compile(key, input, nil); err != nil {
			t.Fatal(input, err)
		}
	}
	document := entity.NewSchema().WithField(entity.NewField().WithName("exists").WithDataType(entity.FieldTypeJSON))
	for _, input := range []string{`exists["k"] == 1`, `EXISTS exists["k"]`} {
		if _, _, err := Compile(document, input, nil); err != nil {
			t.Fatal(input, err)
		}
	}
}

func TestLogicalOperatorsWithLeadingConstantBool(t *testing.T) {
	s := schema()
	for _, tc := range []struct {
		expr     string
		wantArgs []any
		wantOp   string
	}{
		{`true and age >= 20`, []any{true, int64(20)}, " AND "},
		{`false or age >= 20`, []any{false, int64(20)}, " OR "},
		{`true && age >= 20`, []any{true, int64(20)}, " AND "},
		{`false || active == true`, []any{false, true}, " OR "},
		{`true and label == "hi"`, []any{true, "hi"}, " AND "},
		{`true and id in [1, 2]`, []any{true, int64(1), int64(2)}, " AND "},
	} {
		sql, args, err := Compile(s, tc.expr, nil)
		require.NoError(t, err, tc.expr)
		require.Contains(t, sql, tc.wantOp, tc.expr)
		require.Equal(t, tc.wantArgs, args, tc.expr)
	}
	for _, invalidExpr := range []string{`1 and age >= 20`, `true and age`, `"x" or active == true`} {
		_, _, err := Compile(s, invalidExpr, nil)
		require.Error(t, err, invalidExpr)
	}
}

func TestDeleteRejectsConstantTrueComparisonsAndNullChecks(t *testing.T) {
	s := schema().WithField(entity.NewField().WithName("doc").WithDataType(entity.FieldTypeJSON))

	alwaysTrue := []struct {
		expr      string
		templates map[string]any
	}{
		{`1 == 1`, nil},
		{`'a' == 'a'`, nil},
		{`1 < 2`, nil},
		{`2 >= 2`, nil},
		{`1 != 2`, nil},
		{`1 == 1.0`, nil},
		{`1 + 1 == 2`, nil},
		{`'abc' like 'a%'`, nil},
		{`'a%c' like 'a\\%c'`, nil},
		{`null is null`, nil},
		{`1 is not null`, nil},
		{`'a' is not null`, nil},
		{`true == true`, nil},
		{`false != true`, nil},
		{`not (1 == 2)`, nil},
		{`1 in [1, 2]`, nil},
		{`3 not in [1, 2]`, nil},
		{`{a} == {b}`, map[string]any{"a": int64(7), "b": int64(7)}},
		{`{a} is null`, map[string]any{"a": nil}},
		{`age > 20 or 1 == 1`, nil},
		{`true and 1 == 1`, nil},
		{`9007199254740993 == 9007199254740993`, nil},
		{`9007199254740992 < 9007199254740993`, nil},
		{`(2 ** 3) / 3 == 2`, nil},
		{`(2 ** 53) / 9007199254740993 == 0`, nil},
		{`-(2 ** 3) / 3 == -2`, nil},
		{`(id not in []) == true`, nil},
		{`(id in []) == false`, nil},
		{`(id not in []) != false`, nil},
		{`(id > 0 or true) == true`, nil},
		{`(json_contains_all(doc, [])) == true`, nil},
		{`(doc not in []) == true`, nil},
	}
	for _, tc := range alwaysTrue {
		sql, _, keys, direct, always, err := CompileDelete(s, tc.expr, tc.templates)
		require.NoError(t, err, tc.expr)
		require.NotEmpty(t, sql, tc.expr)
		require.True(t, always, "expected always=true for %q", tc.expr)
		require.False(t, direct, tc.expr)
		require.Empty(t, keys, tc.expr)
	}

	notAlwaysTrue := []struct {
		expr      string
		templates map[string]any
	}{
		{`1 == 2`, nil},
		{`'a' == 'b'`, nil},
		{`2 < 1`, nil},
		{`'abc' like 'a\\%c'`, nil},
		{`null is not null`, nil},
		{`1 is null`, nil},
		{`{a} == {b}`, map[string]any{"a": int64(9007199254740993), "b": int64(9007199254740992)}},
		{`9007199254740993 == 9007199254740992`, nil},
		{`9007199254740993 < 9007199254740992`, nil},
		{`true and age >= 20`, nil},
		{`age + 1 == 21`, nil},
		{`age is null`, nil},
		{`age is not null`, nil},
		{`json_contains(doc, 1) == true`, nil},
		{`not (1 == 1) and age > 0`, nil},
		{`(2 ** 3) / 3 == 3`, nil},
		{`(2 ** 53) / 9007199254740993 == 1`, nil},
		{`(id not in []) == false`, nil},
		{`(id in []) == true`, nil},
	}
	for _, tc := range notAlwaysTrue {
		sql, _, _, _, always, err := CompileDelete(s, tc.expr, tc.templates)
		require.NoError(t, err, tc.expr)
		require.NotEmpty(t, sql, tc.expr)
		require.False(t, always, "expected always=false for %q", tc.expr)
	}
}
