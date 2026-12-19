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
	"encoding/binary"
	"errors"
	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/client/v3/entity"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"
	"math"
	"reflect"
	"strings"
	"testing"
)

type hybridRawTestOption struct {
	request   *milvuspb.HybridSearchRequest
	err       error
	panicText string
}

func (o *hybridRawTestOption) HybridRequest() (*milvuspb.HybridSearchRequest, error) {
	if o.panicText != "" {
		panic(o.panicText)
	}
	return o.request, o.err
}

type hybridNilTestRanker struct{}

func (*hybridNilTestRanker) GetParams() []*commonpb.KeyValuePair { panic("secret ranker panic") }
func hybridRequestFixture(t *testing.T) *milvuspb.HybridSearchRequest {
	t.Helper()
	req, err := official.NewHybridSearchOption("items", 3, official.NewAnnRequest("a", 4, entity.FloatVector{1, 2}, entity.FloatVector{3, 4})).WithOutputFields("id", "label").WithConsistencyLevel(entity.ClStrong).HybridRequest()
	require.NoError(t, err)
	return req
}
func hybridRequestParam(req *milvuspb.SearchRequest, key, value string) {
	for _, pair := range req.SearchParams {
		if pair != nil && pair.Key == key {
			pair.Value = value
			return
		}
	}
	req.SearchParams = append(req.SearchParams, &commonpb.KeyValuePair{Key: key, Value: value})
}
func hybridRequestPlaceholder(t *testing.T, req *milvuspb.SearchRequest, change func(*commonpb.PlaceholderGroup)) {
	t.Helper()
	group := new(commonpb.PlaceholderGroup)
	require.NoError(t, proto.Unmarshal(req.GetPlaceholderGroup(), group))
	change(group)
	encoded, err := proto.Marshal(group)
	require.NoError(t, err)
	req.SearchInput = &milvuspb.SearchRequest_PlaceholderGroup{PlaceholderGroup: encoded}
}
func TestHybridRequestInheritsOuterScopeWithoutMutatingCaller(t *testing.T) {
	a := NewAnnRequest("a", 4, entity.FloatVector{1, 2}, entity.FloatVector{3, 4}).WithOffset(16384).WithFilter("id >= {minimum}").WithTemplateParam("minimum", int64(1))
	b := NewAnnRequest("b", 3, entity.FloatVector{2, 1}, entity.FloatVector{4, 3})
	request, err := NewHybridSearchOption("items", 3, a, b).WithPartitions("p2", "p1", "p1").WithOutputFields("id", "a").WithConsistencyLevel(entity.ClSession).WithOffset(2).WithReranker(NewWeightedReranker([]float64{.4, .6})).HybridRequest()
	require.NoError(t, err)
	before := proto.Clone(request)
	parsed, err := parseHybridOption(&hybridRawTestOption{request: request})
	require.NoError(t, err)
	require.Falsef(t, !proto.Equal(request, before) || !proto.Equal(parsed.request, before) || parsed.request == request || parsed.nq != 2 || len(parsed.children) != 2, "%v", "outer request was replaced, aliased, or NQ changed")
	if parsed.rank.strategy != "weighted" || !parsed.rank.normalize || parsed.rank.offset != 2 || !reflect.DeepEqual(parsed.rank.weights, []float64{.4, .6}) {
		t.Fatal(parsed.rank)
	}
	for _, child := range parsed.children {
		if child.request.CollectionName != "items" || !reflect.DeepEqual(child.request.PartitionNames, []string{"p1", "p2"}) || !reflect.DeepEqual(child.request.OutputFields, []string{"id", "a"}) || child.request.ConsistencyLevel != commonpb.ConsistencyLevel_Session || child.request.UseDefaultConsistency || child.search.offset != 0 || child.request == request.Requests[0] {
			t.Fatal("child did not inherit outer scope", child.request, child.search)
		}
		require.Falsef(t, entity.KvPairsMap(child.request.SearchParams)["offset"] != "0", "%v", "child execution still applies offset")
	}
	require.Falsef(t, parsed.children[0].originalOffset != 16384 || parsed.children[0].search.topK != 4 || parsed.children[0].group.Placeholders[0].Tag != "$0" || len(parsed.children[0].group.Placeholders[0].Values) != 2, "%v", "offset translation or parsed placeholders lost")
	require.Falsef(t, entity.KvPairsMap(parsed.request.Requests[0].SearchParams)["offset"] != "16384", "%v", "frozen outer child offset overwritten")
	request.OutputFields[0] = "changed"
	request.Requests[0].Dsl = "changed"
	request.Requests[0].ExprTemplateValues["minimum"].Val = &schemapb.TemplateValue_Int64Val{Int64Val: 99}
	request.Requests[0].SearchInput.(*milvuspb.SearchRequest_PlaceholderGroup).PlaceholderGroup[0] ^= 1
	require.Falsef(t, parsed.request.OutputFields[0] != "id" || parsed.children[0].request.Dsl != "id >= {minimum}" || parsed.children[0].request.ExprTemplateValues["minimum"].GetInt64Val() != 1, "%v", "caller change leaked through clone")
	parsed.children[0].request.OutputFields[0] = "child-changed"
	require.Falsef(t, parsed.request.OutputFields[0] != "id" || parsed.children[1].request.OutputFields[0] != "id", "%v", "execution projections alias outer or another child")
	parsed.children[0].group.Placeholders[0].Values[0][0] ^= 1
	decoded := new(commonpb.PlaceholderGroup)
	err = proto.Unmarshal(parsed.children[0].request.GetPlaceholderGroup(), decoded)
	require.NoError(t, err)
	require.Falsef(t, reflect.DeepEqual(decoded.Placeholders[0].Values, parsed.children[0].group.Placeholders[0].Values), "%v", "decoded placeholder aliases frozen encoded request")
}
func TestHybridRequestConstructionErrorsAreControlled(t *testing.T) {
	var typedNil *hybridRawTestOption
	cases := []HybridSearchOption{nil, typedNil, &hybridRawTestOption{panicText: "secret builder panic"}, &hybridRawTestOption{err: errors.New("secret builder error")}, official.NewHybridSearchOption("items", 3, nil), official.NewHybridSearchOption("items", 3, official.NewAnnRequest("a", 1, entity.FloatVector{1})).WithReranker((*hybridNilTestRanker)(nil))}
	for i, option := range cases {
		got, err := parseHybridOption(option)
		require.Falsef(t, !errors.Is(err, ErrInvalidArgument) || strings.Contains(err.Error(), "secret") || !reflect.DeepEqual(got, hybridParameters{}), "case%d got=%#v err=%v", i, got, err)
	}
}
func TestHybridRequestRejectsScopeKVAndOneofBeforeClone(t *testing.T) {
	tests := []struct {
		name   string
		change func(*milvuspb.HybridSearchRequest)
		want   error
	}{
		{"nil request", func(r *milvuspb.HybridSearchRequest) {}, ErrInvalidArgument},
		{"outer unknown", func(r *milvuspb.HybridSearchRequest) { r.ProtoReflect().SetUnknown([]byte{0x98, 0x06, 1}) }, ErrUnsupported},
		{"outer collection", func(r *milvuspb.HybridSearchRequest) { r.CollectionName = "bad.name" }, ErrInvalidArgument},
		{"outer db", func(r *milvuspb.HybridSearchRequest) { r.DbName = "other" }, ErrUnsupported},
		{"outer namespace even empty", func(r *milvuspb.HybridSearchRequest) { empty := ""; r.Namespace = &empty }, ErrUnsupported},
		{"outer custom consistency", func(r *milvuspb.HybridSearchRequest) {
			r.ConsistencyLevel = commonpb.ConsistencyLevel_Customized
			r.UseDefaultConsistency = false
		}, ErrUnsupported},
		{"outer unknown consistency", func(r *milvuspb.HybridSearchRequest) {
			r.ConsistencyLevel = commonpb.ConsistencyLevel(99)
			r.UseDefaultConsistency = true
		}, ErrUnsupported},
		{"outer partition", func(r *milvuspb.HybridSearchRequest) { r.PartitionNames = []string{"bad.name"} }, ErrInvalidArgument},
		{"outer output NUL", func(r *milvuspb.HybridSearchRequest) { r.OutputFields = []string{"id\x00"} }, ErrInvalidArgument},
		{"outer rank nil", func(r *milvuspb.HybridSearchRequest) { r.RankParams = append(r.RankParams, nil) }, ErrInvalidArgument},
		{"outer rank duplicate", func(r *milvuspb.HybridSearchRequest) {
			r.RankParams = append(r.RankParams, &commonpb.KeyValuePair{Key: "limit", Value: "2"})
		}, ErrInvalidArgument},
		{"outer group even zero", func(r *milvuspb.HybridSearchRequest) {
			r.RankParams = append(r.RankParams, &commonpb.KeyValuePair{Key: "group_size", Value: "0"})
		}, ErrUnsupported},
		{"outer function chain nil", func(r *milvuspb.HybridSearchRequest) { r.FunctionChains = []*schemapb.FunctionChain{nil} }, ErrUnsupported},
		{"nil child", func(r *milvuspb.HybridSearchRequest) { r.Requests[0] = nil }, ErrInvalidArgument},
		{"foreign child", func(r *milvuspb.HybridSearchRequest) { r.Requests[0].CollectionName = "foreign" }, ErrUnsupported},
		{"child db", func(r *milvuspb.HybridSearchRequest) { r.Requests[0].DbName = "foreign" }, ErrUnsupported},
		{"child namespace", func(r *milvuspb.HybridSearchRequest) { v := ""; r.Requests[0].Namespace = &v }, ErrUnsupported},
		{"child partition", func(r *milvuspb.HybridSearchRequest) { r.Requests[0].PartitionNames = []string{"p1"} }, ErrUnsupported},
		{"child output", func(r *milvuspb.HybridSearchRequest) { r.Requests[0].OutputFields = []string{"id"} }, ErrUnsupported},
		{"child consistency", func(r *milvuspb.HybridSearchRequest) {
			r.Requests[0].ConsistencyLevel = commonpb.ConsistencyLevel_Session
		}, ErrUnsupported},
		{"child default consistency", func(r *milvuspb.HybridSearchRequest) { r.Requests[0].UseDefaultConsistency = true }, ErrUnsupported},
		{"child guarantee timestamp", func(r *milvuspb.HybridSearchRequest) { r.Requests[0].GuaranteeTimestamp = 1 }, ErrUnsupported},
		{"child unknown", func(r *milvuspb.HybridSearchRequest) { r.Requests[0].ProtoReflect().SetUnknown([]byte{0x98, 0x06, 1}) }, ErrUnsupported},
		{"child DSL type", func(r *milvuspb.HybridSearchRequest) { r.Requests[0].DslType = commonpb.DslType(99) }, ErrUnsupported},
		{"child KV nil", func(r *milvuspb.HybridSearchRequest) {
			r.Requests[0].SearchParams = append(r.Requests[0].SearchParams, nil)
		}, ErrInvalidArgument},
		{"child KV unknown", func(r *milvuspb.HybridSearchRequest) {
			r.Requests[0].SearchParams[0].ProtoReflect().SetUnknown([]byte{0x98, 0x06, 1})
		}, ErrUnsupported},
		{"child duplicate offset", func(r *milvuspb.HybridSearchRequest) {
			r.Requests[0].SearchParams = append(r.Requests[0].SearchParams, &commonpb.KeyValuePair{Key: "offset", Value: "1"})
		}, ErrInvalidArgument},
		{"child group false", func(r *milvuspb.HybridSearchRequest) { hybridRequestParam(r.Requests[0], "strict_group_size", "false") }, ErrUnsupported},
		{"negative offset", func(r *milvuspb.HybridSearchRequest) { hybridRequestParam(r.Requests[0], "offset", "-1") }, ErrInvalidArgument},
		{"bad offset", func(r *milvuspb.HybridSearchRequest) { hybridRequestParam(r.Requests[0], "offset", "1.0") }, ErrInvalidArgument},
		{"overflow offset", func(r *milvuspb.HybridSearchRequest) {
			hybridRequestParam(r.Requests[0], "offset", "999999999999999999999999999")
		}, ErrInvalidArgument},
		{"duplicate algorithm key", func(r *milvuspb.HybridSearchRequest) { hybridRequestParam(r.Requests[0], "params", `{"ef":1,"ef":2}`) }, ErrInvalidArgument},
		{"null algorithm", func(r *milvuspb.HybridSearchRequest) { hybridRequestParam(r.Requests[0], "params", `null`) }, ErrInvalidArgument},
		{"nil input", func(r *milvuspb.HybridSearchRequest) { r.Requests[0].SearchInput = nil }, ErrInvalidArgument},
		{"typed nil input", func(r *milvuspb.HybridSearchRequest) {
			r.Requests[0].SearchInput = (*milvuspb.SearchRequest_PlaceholderGroup)(nil)
		}, ErrInvalidArgument},
		{"by IDs input", func(r *milvuspb.HybridSearchRequest) {
			r.Requests[0].SearchInput = &milvuspb.SearchRequest_Ids{Ids: &schemapb.IDs{}}
		}, ErrUnsupported},
		{"nil template", func(r *milvuspb.HybridSearchRequest) {
			r.Requests[0].ExprTemplateValues = map[string]*schemapb.TemplateValue{"x": nil}
		}, ErrInvalidArgument},
		{"typed nil template", func(r *milvuspb.HybridSearchRequest) {
			r.Requests[0].ExprTemplateValues = map[string]*schemapb.TemplateValue{"x": {Val: (*schemapb.TemplateValue_Int64Val)(nil)}}
		}, ErrInvalidArgument},
		{"bad encoded group", func(r *milvuspb.HybridSearchRequest) {
			r.Requests[0].SearchInput = &milvuspb.SearchRequest_PlaceholderGroup{PlaceholderGroup: []byte{0xff}}
		}, ErrInvalidArgument},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			req := hybridRequestFixture(t)
			test.change(req)
			if test.name == "nil request" {
				req = nil
			}
			got, err := parseHybridOption(&hybridRawTestOption{request: req})
			if !errors.Is(err, test.want) || !reflect.DeepEqual(got, hybridParameters{}) {
				t.Fatalf("got=%#v error=%v want=%v", got, err, test.want)
			}
			require.Falsef(t, test.name == "child KV nil" && req.Requests[0].SearchParams[len(req.Requests[0].SearchParams)-1] != nil, "%v", "nil KV mutated before rejection")
			if test.name == "typed nil input" {
				if wrapper, ok := req.Requests[0].SearchInput.(*milvuspb.SearchRequest_PlaceholderGroup); !ok || wrapper != nil {
					t.Fatal("typed nil oneof mutated")
				}
			}
		})
	}
}
func TestHybridRequestChecksPlaceholderShapeAndBytes(t *testing.T) {
	tests := []struct {
		name   string
		change func(*commonpb.PlaceholderGroup)
		want   error
	}{
		{"zero groups", func(g *commonpb.PlaceholderGroup) { g.Placeholders = nil }, ErrInvalidArgument},
		{"two groups", func(g *commonpb.PlaceholderGroup) {
			g.Placeholders = append(g.Placeholders, proto.Clone(g.Placeholders[0]).(*commonpb.PlaceholderValue))
		}, ErrInvalidArgument},
		{"unknown group", func(g *commonpb.PlaceholderGroup) { g.ProtoReflect().SetUnknown([]byte{0x98, 0x06, 1}) }, ErrUnsupported},
		{"unknown placeholder", func(g *commonpb.PlaceholderGroup) { g.Placeholders[0].ProtoReflect().SetUnknown([]byte{0x98, 0x06, 1}) }, ErrUnsupported},
		{"tag", func(g *commonpb.PlaceholderGroup) { g.Placeholders[0].Tag = "$1" }, ErrInvalidArgument},
		{"value count", func(g *commonpb.PlaceholderGroup) { g.Placeholders[0].Values = g.Placeholders[0].Values[:1] }, ErrInvalidArgument},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			req := hybridRequestFixture(t)
			hybridRequestPlaceholder(t, req.Requests[0], test.change)
			got, err := parseHybridOption(&hybridRawTestOption{request: req})
			if !errors.Is(err, test.want) || !reflect.DeepEqual(got, hybridParameters{}) {
				t.Fatal(got, err, test.want)
			}
		})
	}
}
func TestHybridRequestAcceptsBM25TextAlongsideDenseQueries(t *testing.T) {
	option := NewHybridSearchOption("items", 2,
		NewAnnRequest("tokens", 3, entity.Text("database"), entity.Text("向量")),
		NewAnnRequest("vector", 3, entity.FloatVector{1, 0}, entity.FloatVector{0, 1}),
	).WithPartitions("p1")
	got, err := parseHybridOption(option)
	require.NoError(t, err)
	require.Falsef(t, got.nq != 2 || len(got.children) != 2 || got.children[0].search.field != "tokens", "%v", got)
	queries, err := bm25TextQueries(got.children[0].group)
	require.Falsef(t, err != nil || !reflect.DeepEqual(queries, []string{"database", "向量"}), "%v %v", queries, err)
}
func TestHybridRequestRouteAndNQBoundsAndSameCollection(t *testing.T) {
	for _, count := range []int{0, 1025} {
		req := hybridRequestFixture(t)
		child := req.Requests[0]
		req.Requests = make([]*milvuspb.SearchRequest, count)
		for i := range req.Requests {
			req.Requests[i] = child
		}
		if _, err := parseHybridOption(&hybridRawTestOption{request: req}); !errors.Is(err, ErrInvalidArgument) {
			t.Fatal("route bound", count, err)
		}
	}
	req := hybridRequestFixture(t)
	req.Requests[0].CollectionName = "items"
	plan, err := parseHybridOption(&hybridRawTestOption{request: req})
	require.Falsef(t, err != nil || plan.children[0].request.CollectionName != "items", "%v %v", "same child collection must be accepted", err)
	req = hybridRequestFixture(t)
	child := req.Requests[0]
	req.Requests = make([]*milvuspb.SearchRequest, 1024)
	for i := range req.Requests {
		req.Requests[i] = child
	}
	plan, err = parseHybridOption(&hybridRawTestOption{request: req})
	require.Falsef(t, err != nil || len(plan.children) != 1024, "%v %v", "max route bound", err)
	for _, nq := range []int64{0, 1025} {
		req := hybridRequestFixture(t)
		req.Requests[0].Nq = nq
		if _, err := parseHybridOption(&hybridRawTestOption{request: req}); !errors.Is(err, ErrInvalidArgument) {
			t.Fatal("NQ bound", nq, err)
		}
	}
	req = hybridRequestFixture(t)
	req.Requests = append(req.Requests, proto.Clone(req.Requests[0]).(*milvuspb.SearchRequest))
	req.Requests[1].Nq = 1
	hybridRequestPlaceholder(t, req.Requests[1], func(g *commonpb.PlaceholderGroup) { g.Placeholders[0].Values = g.Placeholders[0].Values[:1] })
	if _, err := parseHybridOption(&hybridRawTestOption{request: req}); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal("unequal NQ", err)
	}
	vectors := make([]entity.Vector, 1024)
	for i := range vectors {
		vectors[i] = entity.FloatVector{1, 2}
	}
	parsed, err := parseHybridOption(official.NewHybridSearchOption("items", 1, official.NewAnnRequest("a", 2, vectors...)))
	require.Falsef(t, err != nil || parsed.nq != 1024, "%v %v", "max NQ", err)
	empty, e := entity.NewSliceSparseEmbedding(nil, nil)
	require.Falsef(t, e != nil, "%v", e)
	if _, err = parseHybridOption(official.NewHybridSearchOption("items", 1, official.NewAnnRequest("sparse", 2, empty))); err != nil {
		t.Fatal("empty non-NULL sparse query is valid", err)
	}
}

// Value validation belongs to the same encoder used by prepareSearchTx after schema resolution.
func TestHybridPreparedValuesRejectMalformedVectors(t *testing.T) {
	nan := make([]byte, 8)
	binary.LittleEndian.PutUint32(nan, math.Float32bits(float32(math.NaN())))
	for _, tc := range []struct {
		name      string
		fieldType entity.FieldType
		kind      commonpb.PlaceholderType
		dim       int64
		raw       []byte
	}{
		{"Float odd bytes", entity.FieldTypeFloatVector, commonpb.PlaceholderType_FloatVector, 2, []byte{1, 2, 3}},
		{"Float unequal dimensions", entity.FieldTypeFloatVector, commonpb.PlaceholderType_FloatVector, 2, []byte{0, 0, 0, 0}},
		{"Float NaN", entity.FieldTypeFloatVector, commonpb.PlaceholderType_FloatVector, 2, nan},
		{"FP16 odd", entity.FieldTypeFloat16Vector, commonpb.PlaceholderType_Float16Vector, 1, []byte{0, 0, 1}},
		{"FP16 Inf", entity.FieldTypeFloat16Vector, commonpb.PlaceholderType_Float16Vector, 1, []byte{0, 0x7c}},
		{"binary empty", entity.FieldTypeBinaryVector, commonpb.PlaceholderType_BinaryVector, 8, []byte{}},
		{"Sparse odd", entity.FieldTypeSparseVector, commonpb.PlaceholderType_SparseFloatVector, 8, []byte{1}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			field := entity.NewField().WithName("vector").WithDataType(tc.fieldType).WithDim(tc.dim)
			_, _, err := searchVectorParameter(field, tc.kind, tc.raw)
			require.ErrorIs(t, err, ErrInvalidArgument)
		})
	}
	for _, text := range []string{" \t", "a\x00b", string([]byte{0xff})} {
		group := &commonpb.PlaceholderGroup{Placeholders: []*commonpb.PlaceholderValue{{Tag: "$0", Type: commonpb.PlaceholderType_VarChar, Values: [][]byte{[]byte("text"), []byte(text)}}}}
		_, err := bm25TextQueries(group)
		require.ErrorIs(t, err, ErrInvalidArgument)
	}
}
