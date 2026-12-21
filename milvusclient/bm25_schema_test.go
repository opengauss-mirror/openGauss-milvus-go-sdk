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
	"errors"
	"github.com/stretchr/testify/require"
	"strings"
	"testing"

	"github.com/milvus-io/milvus/client/v3/entity"
	"google.golang.org/protobuf/proto"
)

func TestBM25SchemaHasLogicalGeneratedOutputWithoutSQLColumn(t *testing.T) {
	wire := bm25TestWire()
	before := proto.Clone(wire)
	schema, definitions, err := validateSchema(wire)
	require.NoError(t, err)
	require.Falsef(t, len(schema.Functions) != 1 || schemaField(schema, "sparse") == nil || !proto.Equal(before, wire), "%v %v", "function schema was lost or the caller's wire mutated", schema)
	ddl := strings.Join(definitions, ",")
	require.Falsef(t, strings.Contains(ddl, `"sparse"`) || !strings.Contains(ddl, `"text" TEXT`), "%v %v", "generated sparse must not be stored as a writable column", ddl)
}

func TestBM25ProjectionOmitsGeneratedOutputAndRejectsExplicitRead(t *testing.T) {
	schema := entity.NewSchema().ReadProto(bm25TestWire())
	fields, err := projection(schema, []string{"*"})
	require.NoError(t, err)
	for _, field := range fields {
		require.Falsef(t, field.Name == "sparse", "%v", "wildcard exposed generated sparse data")
	}
	if _, err = projection(schema, []string{"sparse"}); !errors.Is(err, ErrUnsupported) {
		t.Fatal("explicit generated projection must fail", err)
	}
}

func TestBM25ManagedFieldValidationKeepsAssignedFunctionReferences(t *testing.T) {
	wire := bm25TestWire()
	for i, field := range wire.Fields {
		field.FieldID = int64(100 + i)
	}
	wire, _, err := bindBM25FunctionIDs(wire)
	require.NoError(t, err)
	before := proto.Clone(wire)
	require.NoError(t, validateManagedFieldSchema(wire))
	require.Falsef(t, !proto.Equal(before, wire), "%v", "validation mutated stored field identity")
}
