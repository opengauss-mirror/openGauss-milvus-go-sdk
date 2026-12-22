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
	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/stretchr/testify/require"
	"strings"
	"testing"
)

func schema() *entity.Schema {
	result := entity.NewSchema().WithField(entity.NewField().WithName("id").WithIsPrimaryKey(true).WithDataType(entity.FieldTypeInt64)).WithField(entity.NewField().WithName("age").WithDataType(entity.FieldTypeInt16)).WithField(entity.NewField().WithName("label").WithDataType(entity.FieldTypeVarChar).WithMaxLength(64)).WithField(entity.NewField().WithName("active").WithDataType(entity.FieldTypeBool))
	for i, f := range result.Fields {
		f.ID = int64(100 + i)
	}
	return result
}
func TestCompiledFilterBindsValues(t *testing.T) {
	expression := `(age >= 18 and active == true) or label like "中文%"`
	sql, args, err := Compile(schema(), expression, nil)
	require.NoError(t, err)
	require.Falsef(t, len(args) != 3 || strings.Contains(sql, "中文") || !strings.Contains(sql, `"f101"`), "%v %v", sql, args)
	sql, args, err = Compile(schema(), `label == "x'); DROP TABLE victims; --"`, nil)
	require.NoError(t, err)
	if strings.Contains(sql, "DROP") || len(args) != 1 || args[0] != `x'); DROP TABLE victims; --` {
		t.Fatal(sql, args)
	}
}
func TestIntegerPrecisionAndTemplates(t *testing.T) {
	_, args, err := Compile(schema(), `id in {keys} and id >= -9223372036854775808`, map[string]any{"keys": []any{int64(9007199254740993), int64(1)}})
	require.NoError(t, err)
	require.Falsef(t, len(args) != 3 || args[0] != int64(9007199254740993) || args[2] != int64(-9223372036854775808), "%v", args)
}
func TestRejectUnsupportedAndMalformed(t *testing.T) {
	for _, expression := range []string{`unknown == 1`, `id; DROP TABLE victims`, `label == "unterminated`, `id in [1, true]`, `age > 32768`, `not_func(id)`} {
		if _, _, err := Compile(schema(), expression, nil); err == nil {
			t.Fatalf("accepted %q", expression)
		}
	}
	if _, _, err := Compile(schema(), `id in {missing}`, nil); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
}
func TestLogicalEmptyListsAndPrecedence(t *testing.T) {
	sql, args, err := Compile(schema(), `not (id in []) and age + 1 >= 18 or active == false`, nil)
	require.Falsef(t, err != nil || len(args) != 3 || !strings.Contains(sql, "FALSE"), "%v %v %v", sql, args, err)
}

func TestUnicodeAndLegacyFieldIdentifiers(t *testing.T) {
	unicodeSchema := entity.NewSchema().
		WithField(entity.NewField().WithName("主键_1").WithIsPrimaryKey(true).WithDataType(entity.FieldTypeVarChar).WithMaxLength(32)).
		WithField(entity.NewField().WithName("标题_1").WithDataType(entity.FieldTypeVarChar).WithMaxLength(64)).
		WithField(entity.NewField().WithName("数量_2").WithDataType(entity.FieldTypeInt64)).
		WithField(entity.NewField().WithName("_legacy").WithDataType(entity.FieldTypeInt64))

	for i, f := range unicodeSchema.Fields {
		f.ID = int64(100 + i)
	}
	sql, args, err := Compile(unicodeSchema, `标题_1 == "测试" and 数量_2 >= 10 and _legacy != 0`, nil)
	require.NoError(t, err)
	require.Contains(t, sql, `"f101"`)
	require.Contains(t, sql, `"f102"`)
	require.Contains(t, sql, `"f103"`)
	require.Equal(t, []any{"测试", int64(10), int64(0)}, args)
}
