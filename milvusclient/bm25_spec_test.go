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
	"reflect"
	"testing"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/index"
	"google.golang.org/protobuf/proto"
)

func bm25TestWire() *schemapb.CollectionSchema {
	function := entity.NewFunction().WithName("text_bm25").WithType(entity.FunctionTypeBM25).WithInputFields("text").WithOutputFields("sparse")
	function.Description = "文本相关性"
	return entity.NewSchema().WithName("documents").
		WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).
		WithField(entity.NewField().WithName("text").WithDataType(entity.FieldTypeVarChar).WithMaxLength(1024).WithNullable(true).WithEnableAnalyzer(true)).
		WithField(entity.NewField().WithName("sparse").WithDataType(entity.FieldTypeSparseVector)).WithFunction(function).ProtoMessage()
}
func TestBM25OfficialWireNormalizesGeneratedOutputWithoutMutation(t *testing.T) {
	wire := bm25TestWire()
	before := proto.Clone(wire)
	require.Falsef(t, wire.Fields[2].IsFunctionOutput || wire.Functions[0].Id != 0 || len(wire.Functions[0].InputFieldIds) != 0, "%v %v", "unexpected upstream create wire", wire)
	normalized, spec, err := prepareBM25Schema(wire)
	require.Falsef(t, err != nil || spec.Name != "text_bm25" || spec.Description != "文本相关性" || spec.InputField != "text" || spec.OutputField != "sparse" || !spec.EnableAnalyzer || !normalized.Fields[2].IsFunctionOutput, "%v %v %v", normalized, spec, err)
	require.Falsef(t, !proto.Equal(wire, before), "%v", "normalization mutated the official schema")
	normalized.Fields[1].Name = "changed"
	require.Falsef(t, wire.Fields[1].Name != "text", "%v", "normalization retained caller field pointers")
}
func TestBM25RejectsMalformedFunctionAndUntrustedCreateIDs(t *testing.T) {
	cases := []struct {
		name   string
		change func(*schemapb.CollectionSchema)
		kind   error
	}{
		{"nil function", func(p *schemapb.CollectionSchema) { p.Functions[0] = nil }, ErrInvalidArgument},
		{"none", func(p *schemapb.CollectionSchema) { p.Functions = nil }, ErrInvalidArgument},
		{"multiple", func(p *schemapb.CollectionSchema) {
			p.Functions = append(p.Functions, proto.Clone(p.Functions[0]).(*schemapb.FunctionSchema))
		}, ErrUnsupported},
		{"other type", func(p *schemapb.CollectionSchema) { p.Functions[0].Type = schemapb.FunctionType_TextEmbedding }, ErrUnsupported},
		{"bad name", func(p *schemapb.CollectionSchema) { p.Functions[0].Name = "a.b" }, ErrInvalidArgument},
		{"NUL description", func(p *schemapb.CollectionSchema) { p.Functions[0].Description = "bad\x00value" }, ErrInvalidArgument},
		{"invalid UTF8", func(p *schemapb.CollectionSchema) { p.Functions[0].Description = string([]byte{255}) }, ErrInvalidArgument},
		{"two inputs", func(p *schemapb.CollectionSchema) { p.Functions[0].InputFieldNames = []string{"text", "id"} }, ErrInvalidArgument},
		{"no outputs", func(p *schemapb.CollectionSchema) { p.Functions[0].OutputFieldNames = nil }, ErrInvalidArgument},
		{"missing field", func(p *schemapb.CollectionSchema) { p.Functions[0].InputFieldNames[0] = "missing" }, ErrInvalidArgument},
		{"field ID", func(p *schemapb.CollectionSchema) { p.Fields[1].FieldID = 101 }, ErrInvalidArgument},
		{"function ID", func(p *schemapb.CollectionSchema) { p.Functions[0].Id = 1 }, ErrInvalidArgument},
		{"input IDs", func(p *schemapb.CollectionSchema) { p.Functions[0].InputFieldIds = []int64{101} }, ErrInvalidArgument},
		{"output IDs", func(p *schemapb.CollectionSchema) { p.Functions[0].OutputFieldIds = []int64{0} }, ErrInvalidArgument},
		{"function params", func(p *schemapb.CollectionSchema) {
			p.Functions[0].Params = []*commonpb.KeyValuePair{{Key: "x", Value: "1"}}
		}, ErrUnsupported},
		{"nil param", func(p *schemapb.CollectionSchema) { p.Functions[0].Params = []*commonpb.KeyValuePair{nil} }, ErrInvalidArgument},
		{"unknown function", func(p *schemapb.CollectionSchema) { p.Functions[0].ProtoReflect().SetUnknown([]byte{0xa0, 6, 1}) }, ErrUnsupported},
		{"unknown schema", func(p *schemapb.CollectionSchema) { p.ProtoReflect().SetUnknown([]byte{0xa0, 6, 1}) }, ErrUnsupported},
		{"unknown field", func(p *schemapb.CollectionSchema) { p.Fields[1].ProtoReflect().SetUnknown([]byte{0xa0, 6, 1}) }, ErrUnsupported},
		{"external", func(p *schemapb.CollectionSchema) { p.Fields[1].ExternalField = "other" }, ErrUnsupported},
		{"duplicate field", func(p *schemapb.CollectionSchema) { p.Fields[0].Name = "text" }, ErrInvalidArgument},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			wire := bm25TestWire()
			tc.change(wire)
			if _, _, err := prepareBM25Schema(wire); !errors.Is(err, tc.kind) {
				t.Fatal(err, tc.kind)
			}
		})
	}
	if _, _, err := prepareBM25Schema(nil); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
}
func TestBM25RequiresVarcharSourceAndGeneratedNonNullableSparse(t *testing.T) {
	for _, change := range []func(*schemapb.CollectionSchema){
		func(p *schemapb.CollectionSchema) { p.Fields[1].IsPrimaryKey = true }, func(p *schemapb.CollectionSchema) { p.Fields[1].DataType = schemapb.DataType_Text },
		func(p *schemapb.CollectionSchema) { p.Fields[2].Nullable = true }, func(p *schemapb.CollectionSchema) { p.Fields[2].DataType = schemapb.DataType_FloatVector },
		func(p *schemapb.CollectionSchema) {
			p.Fields[2].DefaultValue = &schemapb.ValueField{Data: &schemapb.ValueField_LongData{LongData: 1}}
		},
		func(p *schemapb.CollectionSchema) { p.Fields[0].IsFunctionOutput = true },
	} {
		wire := bm25TestWire()
		change(wire)
		if _, _, err := prepareBM25Schema(wire); !errors.Is(err, ErrInvalidArgument) {
			t.Fatal(err)
		}
	}
	wire := bm25TestWire()
	wire.Fields[1].Nullable = false
	wire.Fields[2].IsFunctionOutput = true
	if _, _, err := prepareBM25Schema(wire); err != nil {
		t.Fatal(err)
	}
}
func TestBM25AnalyzerRequiresExplicitTrueForNativeFunction(t *testing.T) {
	for _, setting := range []string{"", "false", "true"} {
		wire := bm25TestWire()
		wire.Fields[1].TypeParams = []*commonpb.KeyValuePair{{Key: "max_length", Value: "1024"}}
		if setting != "" {
			wire.Fields[1].TypeParams = append(wire.Fields[1].TypeParams, &commonpb.KeyValuePair{Key: "enable_analyzer", Value: setting})
		}
		before := proto.Clone(wire)
		normalized, spec, err := prepareBM25Schema(wire)
		if setting != "true" {
			if !errors.Is(err, ErrInvalidArgument) || normalized != nil {
				t.Errorf("enable_analyzer=%q must fail: normalized=%v spec=%v err=%v", setting, normalized, spec, err)
			}
		} else if err != nil || !spec.EnableAnalyzer || !proto.Equal(normalized.Fields[1], wire.Fields[1]) {
			t.Fatal(setting, spec, err)
		}
		require.Falsef(t, !proto.Equal(wire, before), "%v", "analyzer validation mutated the request")
	}
	for _, key := range []string{"analyzer_params", "multi_analyzer_params", "enable_match"} {
		wire := bm25TestWire()
		wire.Fields[1].TypeParams = append(wire.Fields[1].TypeParams, &commonpb.KeyValuePair{Key: key, Value: "{}"})
		if _, _, err := prepareBM25Schema(wire); !errors.Is(err, ErrUnsupported) {
			t.Fatal(key, err)
		}
	}
	for _, tc := range []struct {
		kind    schemapb.DataType
		enabled string
		want    error
	}{{schemapb.DataType_VarChar, "false", nil}, {schemapb.DataType_VarChar, "true", ErrInvalidArgument}, {schemapb.DataType_Int64, "false", ErrUnsupported}, {schemapb.DataType_VarChar, "TRUE", ErrInvalidArgument}} {
		wire := bm25TestWire()
		wire.Fields = append(wire.Fields, &schemapb.FieldSchema{Name: "other", DataType: tc.kind, TypeParams: []*commonpb.KeyValuePair{{Key: "enable_analyzer", Value: tc.enabled}}})
		_, _, err := prepareBM25Schema(wire)
		require.Falsef(t, (tc.want == nil && err != nil) || (tc.want != nil && !errors.Is(err, tc.want)), "%v %v", tc, err)
	}
	wire := bm25TestWire()
	wire.Fields[1].TypeParams = append(wire.Fields[1].TypeParams, wire.Fields[1].TypeParams[0])
	if _, _, err := prepareBM25Schema(wire); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal("duplicate type KV", err)
	}
}
func TestBM25RejectsMalformedDefaultOneofBeforeCloning(t *testing.T) {
	var typedNil *schemapb.ValueField_StringData
	for _, value := range []*schemapb.ValueField{{}, {Data: typedNil}, {Data: &schemapb.ValueField_BoolData{BoolData: true}}} {
		wire := bm25TestWire()
		wire.Fields[1].DefaultValue = value
		if _, _, err := prepareBM25Schema(wire); !errors.Is(err, ErrInvalidArgument) {
			t.Fatal(err)
		}
	}
	wire := bm25TestWire()
	wire.Fields[1].DefaultValue = &schemapb.ValueField{Data: &schemapb.ValueField_StringData{StringData: "default"}}
	wire.Fields[1].DefaultValue.ProtoReflect().SetUnknown([]byte{0xa0, 6, 1})
	if _, _, err := prepareBM25Schema(wire); !errors.Is(err, ErrUnsupported) {
		t.Fatal(err)
	}
	wire = bm25TestWire()
	wire.Fields[1].DefaultValue = &schemapb.ValueField{Data: &schemapb.ValueField_StringData{StringData: "default"}}
	if _, _, err := prepareBM25Schema(wire); err != nil {
		t.Fatal(err)
	}
}
func TestBM25AssignedIDsBindByNamesWithoutTrustingReferences(t *testing.T) {
	wire, _, err := prepareBM25Schema(bm25TestWire())
	require.NoError(t, err)
	for i, field := range wire.Fields {
		field.FieldID = int64(100 + i)
	}
	before := proto.Clone(wire)
	bound, spec, err := bindBM25FunctionIDs(wire)
	require.Falsef(t, err != nil || spec.InputID != 101 || spec.OutputID != 102 || !reflect.DeepEqual(bound.Functions[0].InputFieldIds, []int64{101}) || !reflect.DeepEqual(bound.Functions[0].OutputFieldIds, []int64{102}) || !proto.Equal(before, wire), "%v %v %v", bound, spec, err)
	if _, _, err = bindBM25FunctionIDs(bound); err != nil {
		t.Fatal("binding must accept its own canonical refs", err)
	}
	roundtrip := entity.NewSchema().ReadProto(bound).ProtoMessage()
	require.Falsef(t, roundtrip.Fields[2].IsFunctionOutput || len(roundtrip.Functions[0].InputFieldIds) != 0, "%v %v", "upstream entity type boundary changed", roundtrip)
	for _, change := range []func(*schemapb.CollectionSchema){func(p *schemapb.CollectionSchema) { p.Fields[0].FieldID = 101 }, func(p *schemapb.CollectionSchema) { p.Fields[1].FieldID = 0 }, func(p *schemapb.CollectionSchema) { p.Functions[0].InputFieldIds = []int64{100} }, func(p *schemapb.CollectionSchema) { p.Functions[0].OutputFieldIds = []int64{101, 102} }} {
		bad := proto.Clone(bound).(*schemapb.CollectionSchema)
		change(bad)
		if _, _, err = bindBM25FunctionIDs(bad); !errors.Is(err, ErrConflict) {
			t.Fatal(err)
		}
	}
}
func TestBM25IndexOfficialConstructorsAndExplicitNativeMapping(t *testing.T) {
	normalized, function, err := prepareBM25Schema(bm25TestWire())
	require.NoError(t, err)
	for _, definition := range []index.Index{index.NewSparseInvertedIndex(entity.BM25, 0), index.NewAutoIndex(entity.BM25), index.NewGenericIndex("", map[string]string{"index_type": "AUTOINDEX"})} {
		params := definition.Params()
		before := definition.Params()
		spec, err := parseBM25IndexSpec(function, normalized.Fields[2], params)
		require.Falsef(t, err != nil || spec.RequestedType != params["index_type"] || spec.ExecutionType != "BM25" || spec.Metric != "BM25" || spec.SQLMethod != "bm25" || spec.SQLOperator != "<&>" || !spec.Physical || !reflect.DeepEqual(spec.BuildParams, map[string]float64{"bm25_k1": 1.2, "bm25_b": 0.75}), "%v %v", spec, err)
		require.Falsef(t, !reflect.DeepEqual(params, before), "%v", "index spec mutated upstream params")
		if !reflect.DeepEqual(spec.Settings, map[string]string{"bm25_k1": "1.2", "bm25_b": "0.75", "enable_bm25_taat": "on", "enable_bm25_global_idf": "off", "enable_seqscan": "off"}) {
			t.Fatal(spec.Settings)
		}
	}
	definition := index.WithExtraIndexParams(index.NewAutoIndex(entity.BM25), map[string]string{"bm25_k1": "0", "bm25_b": "1", "drop_ratio_build": "0"})
	spec, err := parseBM25IndexSpec(function, normalized.Fields[2], definition.Params())
	require.Falsef(t, err != nil || spec.BuildParams["bm25_k1"] != 0 || spec.BuildParams["bm25_b"] != 1, "%v %v", spec, err)
}
func TestBM25IndexRejectsWandForeignOutputAndUnsupportedParameters(t *testing.T) {
	normalized, function, err := prepareBM25Schema(bm25TestWire())
	require.NoError(t, err)
	for _, tc := range []struct {
		key, value string
		kind       error
	}{{"index_type", "SPARSE_WAND", ErrUnsupported}, {"metric_type", "IP", ErrUnsupported}, {"metric_type", "", ErrInvalidArgument}, {"bm25_k1", "3.1", ErrInvalidArgument}, {"bm25_b", "1.1", ErrInvalidArgument}, {"bm25_k1", "true", ErrInvalidArgument}, {"bm25_b", "NaN", ErrInvalidArgument}, {"bm25_b", "+Inf", ErrInvalidArgument}, {"bm25_k1", "-1", ErrInvalidArgument}, {"drop_ratio_build", "0.1", ErrUnsupported}, {"ef", "10", ErrUnsupported}, {"inverted_index_algo", "DAAT_MAXSCORE", ErrUnsupported}} {
		params := index.NewAutoIndex(entity.BM25).Params()
		params[tc.key] = tc.value
		if _, err := parseBM25IndexSpec(function, normalized.Fields[2], params); !errors.Is(err, tc.kind) {
			t.Error(tc, err)
		}
	}
	if _, err := parseBM25IndexSpec(function, normalized.Fields[2], nil); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
	bad := proto.Clone(normalized.Fields[2]).(*schemapb.FieldSchema)
	bad.IsFunctionOutput = false
	if _, err := parseBM25IndexSpec(function, bad, index.NewAutoIndex(entity.BM25).Params()); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
	if _, err := parseBM25IndexSpec(function, normalized.Fields[1], index.NewAutoIndex(entity.BM25).Params()); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
	bad = proto.Clone(normalized.Fields[2]).(*schemapb.FieldSchema)
	bad.ProtoReflect().SetUnknown([]byte{0xa0, 6, 1})
	if _, err := parseBM25IndexSpec(function, bad, index.NewAutoIndex(entity.BM25).Params()); !errors.Is(err, ErrUnsupported) {
		t.Fatal("unknown output protobuf accepted", err)
	}
	bad = proto.Clone(normalized.Fields[2]).(*schemapb.FieldSchema)
	bad.TypeParams = []*commonpb.KeyValuePair{{Key: "future_dim", Value: "3"}}
	if _, err := parseBM25IndexSpec(function, bad, index.NewAutoIndex(entity.BM25).Params()); !errors.Is(err, ErrUnsupported) {
		t.Fatal("unknown output parameter accepted", err)
	}
}
