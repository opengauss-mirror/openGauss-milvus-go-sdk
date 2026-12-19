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
	"context"
	"errors"
	"github.com/stretchr/testify/require"
	"testing"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/client/v3/entity"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
	"google.golang.org/grpc"
	"google.golang.org/protobuf/proto"
)

func fieldTestSchema() *schemapb.CollectionSchema {
	p := entity.NewSchema().WithName("fields").WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).WithField(entity.NewField().WithName("text").WithDataType(entity.FieldTypeVarChar).WithMaxLength(8)).WithField(entity.NewField().WithName("vector").WithDataType(entity.FieldTypeFloatVector).WithDim(2)).ProtoMessage()
	for i, f := range p.Fields {
		f.FieldID = int64(100 + i)
	}
	return p
}

func TestFieldAPINilAndCallOptions(t *testing.T) {
	c := &Client{}
	if err := c.AddCollectionField(context.Background(), nil); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
	if err := c.DropCollectionField(context.Background(), nil); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
	if err := c.AlterCollectionFieldProperty(context.Background(), nil); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
	if err := c.AddCollectionField(context.Background(), nil, grpc.WaitForReady(true)); !errors.Is(err, ErrUnsupported) {
		t.Fatal(err)
	}
	if err := c.DropCollectionField(context.Background(), nil, grpc.WaitForReady(true)); !errors.Is(err, ErrUnsupported) {
		t.Fatal(err)
	}
	if err := c.AlterCollectionFieldProperty(context.Background(), nil, grpc.WaitForReady(true)); !errors.Is(err, ErrUnsupported) {
		t.Fatal(err)
	}
}

func TestFieldAdditionValidationAndClone(t *testing.T) {
	for _, field := range []*entity.Field{
		entity.NewField().WithName("nullable").WithDataType(entity.FieldTypeInt64).WithNullable(true),
		entity.NewField().WithName("fallback").WithDataType(entity.FieldTypeVarChar).WithMaxLength(8).WithDefaultValueString("默认"),
		entity.NewField().WithName("payload").WithDataType(entity.FieldTypeJSON).WithNullable(true),
		entity.NewField().WithName("tags").WithDataType(entity.FieldTypeArray).WithElementType(entity.FieldTypeVarChar).WithMaxCapacity(4).WithMaxLength(8).WithNullable(true),
	} {
		p := field.ProtoMessage()
		before := proto.Clone(p)
		got, _, _, err := prepareAddedField(p)
		if err != nil || !proto.Equal(p, before) || !proto.Equal(got, p) {
			t.Fatalf("%s: %v clone=%v", field.Name, err, proto.Equal(p, before))
		}
	}
	cases := []struct {
		field *entity.Field
		kind  error
	}{
		{entity.NewField().WithName("required").WithDataType(entity.FieldTypeInt64), ErrInvalidArgument},
		{entity.NewField().WithName("pk").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true).WithNullable(true), ErrUnsupported},
		{entity.NewField().WithName("vec").WithDataType(entity.FieldTypeFloatVector).WithDim(2).WithNullable(true), ErrUnsupported},
		{entity.NewField().WithName("bad").WithDataType(entity.FieldTypeInt64).WithDefaultValueString("x"), ErrInvalidArgument},
		{entity.NewField().WithName("bad").WithDataType(entity.FieldTypeVarChar).WithMaxLength(1).WithDefaultValueString("中文"), ErrInvalidArgument},
		{entity.NewField().WithName("_og_hidden").WithDataType(entity.FieldTypeInt64).WithNullable(true), ErrInvalidArgument},
		{entity.NewField().WithName("native").WithDataType(entity.FieldTypeText).WithNullable(true), ErrUnsupported},
	}
	for _, tc := range cases {
		if _, _, _, err := prepareAddedField(tc.field.ProtoMessage()); !errors.Is(err, tc.kind) {
			t.Fatalf("%s: %v", tc.field.Name, err)
		}
	}
	p := entity.NewField().WithName("unknown").WithDataType(entity.FieldTypeInt64).WithNullable(true).ProtoMessage()
	p.ProtoReflect().SetUnknown([]byte{0xa0, 0x06, 0x01})
	if _, _, _, err := prepareAddedField(p); !errors.Is(err, ErrUnsupported) {
		t.Fatal(err)
	}
	p = entity.NewField().WithName("id_input").WithDataType(entity.FieldTypeInt64).WithNullable(true).ProtoMessage()
	p.FieldID = 999
	if _, _, _, err := prepareAddedField(p); !errors.Is(err, ErrUnsupported) {
		t.Fatal(err)
	}
}

func TestFieldDropSelectorsAndProtection(t *testing.T) {
	p := fieldTestSchema()
	for _, option := range []official.DropCollectionFieldOption{official.NewDropCollectionFieldOption("fields", "text"), official.NewDropCollectionFieldByIDOption("fields", 101)} {
		field, err := selectDroppedField(p, option.Request())
		require.Falsef(t, err != nil || field.Name != "text" || field.FieldID != 101, "%v %v", field, err)
	}
	for _, name := range []string{"id", "vector"} {
		_, err := selectDroppedField(p, official.NewDropCollectionFieldOption("fields", name).Request())
		require.Falsef(t, !errors.Is(err, ErrUnsupported), "%v %v", name, err)
	}
	if _, err := selectDroppedField(p, official.NewDropCollectionFieldByIDOption("fields", 999).Request()); !errors.Is(err, ErrNotFound) {
		t.Fatal(err)
	}
	p.Functions = []*schemapb.FunctionSchema{{Name: "fn", InputFieldNames: []string{"text"}}}
	if _, err := selectDroppedField(p, official.NewDropCollectionFieldByIDOption("fields", 101).Request()); !errors.Is(err, ErrConflict) {
		t.Fatal(err)
	}
}

func TestFieldVarcharExpansionBoundaries(t *testing.T) {
	for _, tc := range []struct {
		value string
		kind  error
	}{{"16", nil}, {"65535", nil}, {"8", ErrInvalidArgument}, {"7", ErrInvalidArgument}, {"0", ErrInvalidArgument}, {"65536", ErrInvalidArgument}, {"x", ErrInvalidArgument}} {
		p := fieldTestSchema()
		before := proto.Clone(p)
		req := official.NewAlterCollectionFieldPropertiesOption("fields", "text").WithProperty("max_length", tc.value).Request()
		next, err := expandedFieldSchema(p, req)
		if !errors.Is(err, tc.kind) || !proto.Equal(p, before) {
			t.Fatalf("%s: %v mutated=%v", tc.value, err, !proto.Equal(p, before))
		}
		require.Falsef(t, err == nil && (next.Fields[1].FieldID != 101 || next.Fields[1].TypeParams[0].Value != tc.value), "%v", next)
	}
	for _, property := range []string{"nullable", "max_capacity", "unknown"} {
		req := official.NewAlterCollectionFieldPropertiesOption("fields", "text").WithProperty(property, 16).Request()
		if _, err := expandedFieldSchema(fieldTestSchema(), req); !errors.Is(err, ErrUnsupported) {
			t.Fatal(property, err)
		}
	}
	req := official.NewAlterCollectionFieldPropertiesOption("fields", "text").WithProperty("max_length", 16).Request()
	req.Properties = append(req.Properties, &commonpb.KeyValuePair{Key: "max_length", Value: "32"})
	if _, err := expandedFieldSchema(fieldTestSchema(), req); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
	req = official.NewAlterCollectionFieldPropertiesOption("fields", "id").WithProperty("max_length", 16).Request()
	if _, err := expandedFieldSchema(fieldTestSchema(), req); !errors.Is(err, ErrUnsupported) {
		t.Fatal(err)
	}
}

func TestFieldAdditionRejectsNilNestedParameters(t *testing.T) {
	p := entity.NewField().WithName("bad").WithDataType(entity.FieldTypeVarChar).WithMaxLength(8).WithNullable(true).ProtoMessage()
	p.TypeParams = append(p.TypeParams, nil)
	if _, _, _, err := prepareAddedField(p); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
}

func TestFieldExpansionProtectsFunctionReferences(t *testing.T) {
	p := fieldTestSchema()
	p.Functions = []*schemapb.FunctionSchema{{Name: "fn", InputFieldIds: []int64{101}}}
	req := official.NewAlterCollectionFieldPropertiesOption("fields", "text").WithProperty("max_length", 16).Request()
	if _, err := expandedFieldSchema(p, req); !errors.Is(err, ErrConflict) {
		t.Fatal(err)
	}
}

func TestFieldAdditionNilOfficialField(t *testing.T) {
	c := &Client{}
	if err := c.AddCollectionField(context.Background(), official.NewAddCollectionFieldOption("fields", nil)); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
}
