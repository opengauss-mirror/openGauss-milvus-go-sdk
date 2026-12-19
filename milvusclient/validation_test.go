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
	"strings"
	"testing"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/reflect/protoreflect"
)

// Enumerate the pinned request descriptors so new wire fields cannot bypass
// the common presence guard, including list, map and oneof alternatives.
func TestRequestFieldPresenceGuard(t *testing.T) {
	requests := []proto.Message{
		&milvuspb.SearchRequest{}, &milvuspb.HybridSearchRequest{}, &milvuspb.QueryRequest{},
		&milvuspb.InsertRequest{}, &milvuspb.UpsertRequest{}, &milvuspb.DeleteRequest{},
		&milvuspb.CreateCollectionRequest{}, &milvuspb.CreateIndexRequest{},
		&schemapb.CollectionSchema{}, &schemapb.FieldSchema{}, &schemapb.FieldData{},
		&commonpb.KeyValuePair{}, &commonpb.PlaceholderGroup{}, &commonpb.PlaceholderValue{},
	}
	for _, request := range requests {
		descriptor := request.ProtoReflect().Descriptor()
		for i := 0; i < descriptor.Fields().Len(); i++ {
			field := descriptor.Fields().Get(i)
			t.Run(string(descriptor.Name())+"/"+string(field.Name()), func(t *testing.T) {
				message := request.ProtoReflect().New()
				switch {
				case field.IsMap():
					values := message.Mutable(field).Map()
					values.Set(nonzeroWireValue(field.MapKey(), protoreflect.Value{}).MapKey(), nonzeroWireValue(field.MapValue(), values.NewValue()))
				case field.IsList():
					values := message.Mutable(field).List()
					values.Append(nonzeroWireValue(field, values.NewElement()))
				default:
					message.Set(field, nonzeroWireValue(field, message.NewField(field)))
				}
				require.Falsef(t, !errors.Is(onlyFields(message.Interface()), ErrUnsupported), "%v", "populated field escaped rejection")
				require.NoError(t, onlyFields(message.Interface(), field.Name()))
			})
		}
		message := request.ProtoReflect().New()
		message.SetUnknown([]byte{0xa0, 0x06, 1})
		if !errors.Is(onlyFields(message.Interface()), ErrUnsupported) {
			t.Fatalf("%s unknown wire field escaped rejection", descriptor.Name())
		}
	}
	var missing *milvuspb.SearchRequest
	require.Falsef(t, !errors.Is(onlyFields(missing), ErrInvalidArgument), "%v", "typed nil accepted")
}

func nonzeroWireValue(field protoreflect.FieldDescriptor, empty protoreflect.Value) protoreflect.Value {
	switch field.Kind() {
	case protoreflect.BoolKind:
		return protoreflect.ValueOfBool(true)
	case protoreflect.EnumKind:
		return protoreflect.ValueOfEnum(1)
	case protoreflect.Int32Kind, protoreflect.Sint32Kind, protoreflect.Sfixed32Kind:
		return protoreflect.ValueOfInt32(1)
	case protoreflect.Int64Kind, protoreflect.Sint64Kind, protoreflect.Sfixed64Kind:
		return protoreflect.ValueOfInt64(1)
	case protoreflect.Uint32Kind, protoreflect.Fixed32Kind:
		return protoreflect.ValueOfUint32(1)
	case protoreflect.Uint64Kind, protoreflect.Fixed64Kind:
		return protoreflect.ValueOfUint64(1)
	case protoreflect.FloatKind:
		return protoreflect.ValueOfFloat32(1)
	case protoreflect.DoubleKind:
		return protoreflect.ValueOfFloat64(1)
	case protoreflect.StringKind:
		return protoreflect.ValueOfString("x")
	case protoreflect.BytesKind:
		return protoreflect.ValueOfBytes([]byte{1})
	default:
		return empty
	}
}

func assertFieldNameValidity(t *testing.T, name string, wantValid bool) {
	t.Helper()
	require.Equal(t, wantValid, validFieldName(name), "validFieldName(%q)", name)

	schema := entity.NewSchema().
		WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).
		WithField(entity.NewField().WithName(name).WithDataType(entity.FieldTypeVarChar).WithMaxLength(32).WithNullable(true)).
		WithField(entity.NewField().WithName("vec").WithDataType(entity.FieldTypeFloatVector).WithDim(2))
	if wantValid && name == "id" {
		schema = entity.NewSchema().
			WithField(entity.NewField().WithName(name).WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).
			WithField(entity.NewField().WithName("vec").WithDataType(entity.FieldTypeFloatVector).WithDim(2))
	}
	_, _, createErr := validateSchema(schema.ProtoMessage())
	added := entity.NewField().WithName(name).WithDataType(entity.FieldTypeVarChar).WithMaxLength(32).WithNullable(true).ProtoMessage()
	_, _, _, addErr := prepareAddedField(added)

	if wantValid {
		require.NoError(t, createErr, "CreateCollection schema rejected valid field %q", name)
		require.NoError(t, addErr, "AddCollectionField rejected valid field %q", name)
	} else {
		require.ErrorIs(t, createErr, ErrInvalidArgument, "CreateCollection accepted invalid field %q", name)
		require.ErrorIs(t, addErr, ErrInvalidArgument, "AddCollectionField accepted invalid field %q", name)
	}
}

func TestUnifiedUnicodeFieldNameVectors(t *testing.T) {
	validNames := []string{
		"a", "id", "Title_1", "标题_1", "向量字段", "αβγ_123",
		"android", "exists_1", "not_null",
		strings.Repeat("a", 63),
		strings.Repeat("中", 21), // 21 * 3 = 63 UTF-8 bytes
	}
	for _, name := range validNames {
		t.Run("valid/"+name, func(t *testing.T) {
			assertFieldNameValidity(t, name, true)
		})
	}

	invalidNames := []struct {
		label string
		name  string
	}{
		{"empty", ""},
		{"leading_underscore", "_foo"},
		{"only_underscore", "_"},
		{"internal_prefix", "_og_row_id"},
		{"leading_digit", "1abc"},
		{"ascii_space", "a b"},
		{"ascii_dot", "a.b"},
		{"ascii_dash", "a-b"},
		{"fullwidth_space", "字段\u3000名"},
		{"fullwidth_comma", "字段，名"},
		{"fullwidth_underscore", "＿foo"},
		{"fullwidth_bang", "字段！"},
		{"nul_char", "a\x00b"},
		{"invalid_utf8", "abc\xff"},
		{"ascii_64_bytes", strings.Repeat("a", 64)},
		{"cjk_64_bytes", strings.Repeat("中", 21) + "a"},
		{"cjk_66_bytes", strings.Repeat("中", 22)},
	}
	for _, word := range []string{"and", "or", "not", "in", "like", "is", "null", "none", "true", "false", "exists"} {
		for _, variant := range []string{word, strings.ToUpper(word), strings.ToUpper(word[:1]) + word[1:]} {
			invalidNames = append(invalidNames, struct {
				label string
				name  string
			}{"reserved_" + variant, variant})
		}
	}
	for _, tc := range invalidNames {
		t.Run("invalid/"+tc.label, func(t *testing.T) {
			assertFieldNameValidity(t, tc.name, false)
		})
	}
}

func TestLegacyPreExistingFieldNamesRemainManaged(t *testing.T) {
	// Pre-existing collections created before the strict rule may contain
	// leading-underscore or keyword field names; schema maintenance on other
	// fields and field references must not block them.
	legacySchema := &schemapb.CollectionSchema{
		Name: "legacy_coll",
		Fields: []*schemapb.FieldSchema{
			{FieldID: 100, Name: "id", IsPrimaryKey: true, DataType: schemapb.DataType_Int64},
			{FieldID: 101, Name: "_legacy", DataType: schemapb.DataType_VarChar, Nullable: true, TypeParams: []*commonpb.KeyValuePair{{Key: "max_length", Value: "32"}}},
			{FieldID: 102, Name: "exists", DataType: schemapb.DataType_Int64, Nullable: true},
			{FieldID: 103, Name: "vec", DataType: schemapb.DataType_FloatVector, TypeParams: []*commonpb.KeyValuePair{{Key: "dim", Value: "2"}}},
		},
	}
	require.NoError(t, validateManagedFieldSchema(legacySchema))
	require.True(t, validFieldReference("_legacy"))
	require.True(t, validFieldReference("exists"))
	require.True(t, validFieldReference("标题_1"))
	require.False(t, validFieldReference("_og_row_id"))
	require.False(t, validFieldReference("bad.field"))
}
