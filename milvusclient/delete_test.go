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
	"testing"

	filtercompiler "gitcode.com/opengauss/openGauss-milvus-go-sdk/internal/filter"
	"github.com/milvus-io/milvus/client/v3/entity"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
	"github.com/stretchr/testify/require"
)

func stringPKSchema() *entity.Schema {
	return entity.NewSchema().
		WithField(entity.NewField().WithName("pk").WithDataType(entity.FieldTypeVarChar).WithMaxLength(128).WithIsPrimaryKey(true)).
		WithField(entity.NewField().WithName("tag").WithDataType(entity.FieldTypeVarChar).WithMaxLength(64)).
		WithField(entity.NewField().WithName("age").WithDataType(entity.FieldTypeInt64))
}

func TestDeleteOptionStringIDsWithQuotesAndBackslashes(t *testing.T) {
	ids := []string{`a"b`, `c\d`, `e'f\"g\\h`, `plain`}
	opt := NewDeleteOption("items").WithStringIDs("pk", ids).WithPartition("p1")

	var iface DeleteOption = opt
	req, err := iface.Request()
	require.NoError(t, err)
	require.Equal(t, "items", req.CollectionName)
	require.Equal(t, "p1", req.PartitionName)

	// Verify the emitted Request().Expr itself parses cleanly and preserves raw IDs
	// without breaking on quotes/backslashes.
	_, args, keys, direct, always, err := filtercompiler.CompileDelete(stringPKSchema(), req.Expr, nil)
	require.NoError(t, err)
	require.True(t, direct)
	require.False(t, always)
	require.Equal(t, []any{`a"b`, `c\d`, `e'f\"g\\h`, `plain`}, args)
	require.Equal(t, []any{`a"b`, `c\d`, `e'f\"g\\h`, `plain`}, keys)
}

func TestDeleteOptionSwitchingSelectionClearsPrevious(t *testing.T) {
	opt := NewDeleteOption("items").
		WithStringIDs("pk", []string{`a"b`}).
		WithExpr("age > 10")
	req, err := opt.Request()
	require.NoError(t, err)
	require.Equal(t, "age > 10", req.Expr)

	opt2 := NewDeleteOption("items").
		WithStringIDs("pk", []string{`a"b`}).
		WithInt64IDs("age", []int64{1, 2})
	req2, err := opt2.Request()
	require.NoError(t, err)
	require.Equal(t, "age in [1,2]", req2.Expr)

	opt3 := NewDeleteOption("items").
		WithExpr("age > 10").
		WithStringIDs("pk", []string{`x\y`})
	req3, err := opt3.Request()
	require.NoError(t, err)
	require.NotContains(t, req3.Expr, "age > 10")

	opt4 := NewDeleteOption("items").
		WithExpr("age == {v}").
		WithTemplateParam("v", int64(5)).
		WithNamespace("ns1")
	req4, err := opt4.Request()
	require.NoError(t, err)
	require.NotNil(t, req4.Namespace)
	require.Equal(t, "ns1", *req4.Namespace)
	require.Contains(t, req4.ExprTemplateValues, "v")

	// External official.DeleteOption remains assignable to DeleteOption.
	var ext DeleteOption = official.NewDeleteOption("items").WithExpr("age == 1")
	extReq, err := ext.Request()
	require.NoError(t, err)
	require.Equal(t, "age == 1", extReq.Expr)
}

func TestCompileDeletePredicateDirectStringIDsAndValidation(t *testing.T) {
	s := stringPKSchema()
	s.PKField().ID = 100
	schemaField(s, "tag").ID = 101
	schemaField(s, "age").ID = 102

	// Chaining WithStringIDs + WithPartition preserves raw string IDs directly.
	ids := []string{`a"b`, `c\d`, `e'f\"g\\h`, `plain`}
	opt := NewDeleteOption("items").WithStringIDs("pk", ids).WithPartition("p1")
	req, err := opt.Request()
	require.NoError(t, err)
	pred, args, keys, direct, always, err := compileDeletePredicate(s, opt, req)
	require.NoError(t, err)
	require.Equal(t, `("f100" IN ($1,$2,$3,$4) AND pg_catalog.md5("f100") IN (pg_catalog.md5($1::text),pg_catalog.md5($2::text),pg_catalog.md5($3::text),pg_catalog.md5($4::text)))`, pred)
	require.Equal(t, []any{`a"b`, `c\d`, `e'f\"g\\h`, `plain`}, args)
	require.Equal(t, args, keys)
	require.True(t, direct)
	require.False(t, always)

	// Non-PK VarChar field compiles with direct=false.
	nonPKOpt := NewDeleteOption("items").WithStringIDs("tag", []string{`x"y`})
	nonPKReq, err := nonPKOpt.Request()
	require.NoError(t, err)
	pred, args, keys, direct, always, err = compileDeletePredicate(s, nonPKOpt, nonPKReq)
	require.NoError(t, err)
	require.Equal(t, `("f101" IN ($1))`, pred)
	require.Equal(t, []any{`x"y`}, args)
	require.Nil(t, keys)
	require.False(t, direct)
	require.False(t, always)

	// Empty string IDs matches existing delete behavior (FALSE, direct=true, no keys).
	emptyOpt := NewDeleteOption("items").WithStringIDs("pk", nil)
	emptyReq, err := emptyOpt.Request()
	require.NoError(t, err)
	pred, args, keys, direct, always, err = compileDeletePredicate(s, emptyOpt, emptyReq)
	require.NoError(t, err)
	require.Equal(t, "FALSE", pred)
	require.Nil(t, args)
	require.Nil(t, keys)
	require.True(t, direct)
	require.False(t, always)

	// Validation errors: wrong field type, unknown field, unused template param, NUL byte.
	wrongTypeOpt := NewDeleteOption("items").WithStringIDs("age", []string{"1"})
	wrongTypeReq, err := wrongTypeOpt.Request()
	require.NoError(t, err)
	_, _, _, _, _, err = compileDeletePredicate(s, wrongTypeOpt, wrongTypeReq)
	require.ErrorIs(t, err, ErrInvalidArgument)

	unknownOpt := NewDeleteOption("items").WithStringIDs("missing", []string{"1"})
	unknownReq, err := unknownOpt.Request()
	require.NoError(t, err)
	_, _, _, _, _, err = compileDeletePredicate(s, unknownOpt, unknownReq)
	require.ErrorIs(t, err, ErrInvalidArgument)

	unusedTmplOpt := NewDeleteOption("items").WithStringIDs("pk", []string{"a"}).WithTemplateParam("k", "v")
	unusedTmplReq, err := unusedTmplOpt.Request()
	require.NoError(t, err)
	_, _, _, _, _, err = compileDeletePredicate(s, unusedTmplOpt, unusedTmplReq)
	require.ErrorIs(t, err, ErrInvalidArgument)

	_, err = NewDeleteOption("items").WithStringIDs("pk", []string{"a\x00b"}).Request()
	require.ErrorIs(t, err, ErrInvalidArgument)

	// Switching from WithStringIDs to WithExpr does not leak string IDs.
	switched := NewDeleteOption("items").WithStringIDs("pk", []string{`a"b`}).WithExpr("age > 10")
	switchedReq, err := switched.Request()
	require.NoError(t, err)
	pred, args, keys, direct, always, err = compileDeletePredicate(s, switched, switchedReq)
	require.NoError(t, err)
	require.Equal(t, `("f102" > $1)`, pred)
	require.Equal(t, []any{int64(10)}, args)
	require.Nil(t, keys)
	require.False(t, direct)
	require.False(t, always)
}
