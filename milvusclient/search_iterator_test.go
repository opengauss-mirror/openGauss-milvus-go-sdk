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
	"database/sql"
	"errors"
	"github.com/stretchr/testify/require"
	"io"
	"math"
	"reflect"
	"testing"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/index"
	"google.golang.org/protobuf/proto"
)

func searchIteratorTestRequest(t *testing.T) *milvuspb.SearchRequest {
	t.Helper()
	req, err := NewSearchIteratorOption("items", entity.FloatVector{1, 0}).WithBatchSize(2).WithANNSField("vector").SearchOption().Request()
	require.NoError(t, err)
	return req
}
func TestSearchIteratorRequiresExplicitFiniteLimit(t *testing.T) {
	for _, test := range []struct {
		name  string
		limit int64
		set   bool
		valid bool
	}{
		{name: "omitted"},
		{name: "unlimited", limit: -1, set: true},
		{name: "zero", limit: 0, set: true},
		{name: "minimum", limit: 1, set: true, valid: true},
		{name: "maximum", limit: 16384, set: true, valid: true},
		{name: "above maximum", limit: 16385, set: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			option := NewSearchIteratorOption("items", entity.FloatVector{1, 0}).WithANNSField("vector")
			if test.set {
				option.WithIteratorLimit(test.limit)
			}
			if test.valid {
				params, err := parseSearchIteratorOption(option)
				if err != nil || int64(params.search.topK) != test.limit {
					t.Fatalf("limit = %d, err = %v", params.search.topK, err)
				}
				return
			}
			// Invalid limits must fail before contacting the database.
			c := &Client{closing: true}
			iterator, err := c.SearchIterator(context.Background(), option)
			require.Falsef(t, iterator != nil || !errors.Is(err, ErrInvalidArgument), "iterator = %v, err = %v", iterator, err)
		})
	}
}
func TestSearchIteratorOfficialOptionShapeAndFrozenInput(t *testing.T) {
	option := NewSearchIteratorOption("items", entity.FloatVector{1, 0}).WithANNSField("vector").WithIteratorLimit(1)
	params, err := parseSearchIteratorOption(option)
	require.Falsef(t, err != nil || params.search.snapshotBatch != 1000 || params.search.topK != 1 || params.group.Placeholders[0].Type != commonpb.PlaceholderType_FloatVector, "%v %v", params, err)
	option.WithBatchSize(2).WithIteratorLimit(16000).WithOffset(17000).WithFilter("id >= {min}").WithTemplateParam("min", int64(1)).WithOutputFields("label")
	params, err = parseSearchIteratorOption(option)
	require.Falsef(t, err != nil || params.search.snapshotBatch != 2 || params.search.topK != 16000 || params.search.offset != 17000 || params.request.Dsl != "id >= {min}", "%v %v", params, err)
	option.WithFilter("id < 0").WithOutputFields("vector")
	require.Falsef(t, params.request.Dsl != "id >= {min}" || !reflect.DeepEqual(params.request.OutputFields, []string{"label"}), "%v %v", "mutable option leaked into iterator", params)
}
func TestSearchIteratorRejectsUnknownCursorAndMalformedRequests(t *testing.T) {
	tests := []struct {
		name   string
		change func(*milvuspb.SearchRequest)
		want   error
	}{
		{"unknown", func(r *milvuspb.SearchRequest) { r.ProtoReflect().SetUnknown([]byte{0xa0, 0x06, 1}) }, ErrUnsupported},
		{"namespace", func(r *milvuspb.SearchRequest) { v := ""; r.Namespace = &v }, ErrUnsupported},
		{"database", func(r *milvuspb.SearchRequest) { r.DbName = "other" }, ErrUnsupported},
		{"snapshot", func(r *milvuspb.SearchRequest) { r.GuaranteeTimestamp = 1 }, ErrUnsupported},
		{"nil kv", func(r *milvuspb.SearchRequest) { r.SearchParams = append(r.SearchParams, nil) }, ErrInvalidArgument},
		{"duplicate kv", func(r *milvuspb.SearchRequest) {
			r.SearchParams = append(r.SearchParams, &commonpb.KeyValuePair{Key: "iterator", Value: "true"})
		}, ErrInvalidArgument},
		{"session cursor", func(r *milvuspb.SearchRequest) {
			r.SearchParams = append(r.SearchParams, &commonpb.KeyValuePair{Key: "search_iter_id", Value: "token"})
		}, ErrUnsupported},
		{"last bound", func(r *milvuspb.SearchRequest) {
			r.SearchParams = append(r.SearchParams, &commonpb.KeyValuePair{Key: "search_iter_last_bound", Value: "1"})
		}, ErrUnsupported},
		{"unknown nested", func(r *milvuspb.SearchRequest) { r.SearchParams[0].ProtoReflect().SetUnknown([]byte{0xa0, 0x06, 1}) }, ErrUnsupported},
		{"unknown enum", func(r *milvuspb.SearchRequest) { r.ConsistencyLevel = commonpb.ConsistencyLevel(999) }, ErrUnsupported},
		{"multi nq", func(r *milvuspb.SearchRequest) { r.Nq = 2 }, ErrInvalidArgument},
		{"typed nil input", func(r *milvuspb.SearchRequest) { var p *milvuspb.SearchRequest_PlaceholderGroup; r.SearchInput = p }, ErrInvalidArgument},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			req := searchIteratorTestRequest(t)
			test.change(req)
			if _, err := prepareSearchIteratorRequest(req, 1); !errors.Is(err, test.want) {
				t.Fatal(err, test.want)
			}
		})
	}
	for _, key := range []string{"iterator", "search_iter_v2", "search_iter_batch_size"} {
		req := searchIteratorTestRequest(t)
		for _, p := range req.SearchParams {
			if p.Key == key {
				p.Value = "false"
			}
		}
		if _, err := prepareSearchIteratorRequest(req, 1); err == nil {
			t.Fatal("invalid marker accepted", key)
		}
	}
	req := searchIteratorTestRequest(t)
	group := new(commonpb.PlaceholderGroup)
	require.NoError(t, proto.Unmarshal(req.GetPlaceholderGroup(), group))
	group.Placeholders[0].Values = append(group.Placeholders[0].Values, group.Placeholders[0].Values[0])
	multi, err := proto.Marshal(group)
	require.NoError(t, err)
	req.SearchInput = &milvuspb.SearchRequest_PlaceholderGroup{PlaceholderGroup: multi}
	if _, err = prepareSearchIteratorRequest(req, 1); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal("multiple placeholder vectors were accepted with Nq=1", err)
	}

	group.Placeholders[0].Values = group.Placeholders[0].Values[:1]
	group.Placeholders[0].ProtoReflect().SetUnknown([]byte{0xa0, 0x06, 1})
	encoded, _ := proto.Marshal(group)
	req.SearchInput = &milvuspb.SearchRequest_PlaceholderGroup{PlaceholderGroup: encoded}
	if _, err := prepareSearchIteratorRequest(req, 1); !errors.Is(err, ErrUnsupported) {
		t.Fatal(err)
	}
}
func TestSearchIteratorRejectsGroupAndUnusedANNTuning(t *testing.T) {
	grouped := NewSearchIteratorOption("items", entity.FloatVector{1, 0}).WithGroupByField("category").WithIteratorLimit(1)
	if _, err := parseSearchIteratorOption(grouped); !errors.Is(err, ErrUnsupported) {
		t.Fatal(err)
	}
	for _, param := range []index.AnnParam{index.NewHNSWAnnParam(64), index.NewIvfAnnParam(10), index.NewAutoAnnParam(1)} {
		option := NewSearchIteratorOption("items", entity.FloatVector{1, 0}).WithAnnParam(param).WithIteratorLimit(1)
		if _, err := parseSearchIteratorOption(option); !errors.Is(err, ErrUnsupported) {
			t.Fatal(err)
		}
	}
}
func TestSearchScoreWirePreservesFloat64(t *testing.T) {
	score, err := decodeSearchScore("3ff0000000000001")
	require.Falsef(t, err != nil || math.Float64bits(score) != 0x3ff0000000000001 || float32(score) != 1, "%v %v", score, err)
	negativeZero, err := decodeSearchScore("8000000000000000")
	require.Falsef(t, err != nil || !math.Signbit(negativeZero), "%v %v", negativeZero, err)
	for _, invalid := range []string{"", "zz", "3ff00000", "7ff0000000000000", "7ff8000000000001"} {
		if _, err := decodeSearchScore(invalid); !errors.Is(err, ErrInvalidArgument) {
			t.Fatal(invalid, err)
		}
	}
}
func TestSearchIteratorMalformedLaterRowDiscardsWholeResult(t *testing.T) {
	fields := []*entity.Field{
		entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64),
		entity.NewField().WithName("value").WithDataType(entity.FieldTypeInt64).WithNullable(true),
	}
	valid := []sql.NullString{{String: "1", Valid: true}, {}}
	malformed := []sql.NullString{{String: "2", Valid: true}, {String: "not-int", Valid: true}}
	result, err := scoredResult(fields, []scoredRow{{values: valid, pk: int64(1), score: 1}, {values: malformed, pk: int64(2), score: 2}})
	require.Falsef(t, err == nil || result.Len() != 0 || result.IDs != nil || len(result.Scores) != 0, "%v %v", result, err)
	result, err = scoredResult(fields, []scoredRow{{values: valid, pk: int64(1), score: 1.000000002}})
	require.Falsef(t, err != nil || result.IDs.Len() != 1 || result.Fields[0].Len() != 1 || result.Scores[0] != 1, "%v %v", result, err)
	null, err := result.Fields[0].IsNull(0)
	require.Falsef(t, err != nil || !null, "%v %v", result, err)
	if _, err = scoredResult(fields, []scoredRow{{values: valid, pk: int64(1), score: math.NaN()}}); err == nil {
		t.Fatal("NaN score accepted")
	}
}
func TestSearchIteratorEOFAndCanceledNextDoNotTouchDatabase(t *testing.T) {
	c := &Client{}
	it := &fixedResultIterator{client: c}
	if _, err := it.Next(context.Background()); !errors.Is(err, io.EOF) {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := it.Next(ctx); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	c.closing = true
	if _, err := it.Next(context.Background()); !errors.Is(err, ErrClosed) {
		t.Fatal(err)
	}
}

func TestSearchIteratorTypedVectorsAndRangeShape(t *testing.T) {
	sparse, err := entity.NewSliceSparseEmbedding([]uint32{0}, []float32{1})
	require.NoError(t, err)
	vectors := []entity.Vector{entity.FloatVector{1, 0}, entity.FloatVector{1, 0}.ToFloat16Vector(), entity.FloatVector{1, 0}.ToBFloat16Vector(), entity.BinaryVector{0x80}, sparse}
	for _, vector := range vectors {
		if _, err := parseSearchIteratorOption(NewSearchIteratorOption("items", vector).WithIteratorLimit(1)); err != nil {
			t.Fatal(vector, err)
		}
	}
	if _, err := parseSearchIteratorOption(NewSearchIteratorOption("items", entity.Text("bm25")).WithIteratorLimit(1)); !errors.Is(err, ErrUnsupported) {
		t.Fatal(err)
	}
	rangeParam := index.NewCustomAnnParam()
	rangeParam.WithRadius(9)
	rangeParam.WithRangeFilter(1)
	params, err := parseSearchIteratorOption(NewSearchIteratorOption("items", entity.FloatVector{1, 0}).WithAnnParam(rangeParam).WithIteratorLimit(1))
	require.NoError(t, err)
	spec, remaining, err := parseSearchRange("L2", params.search.algorithm)
	require.Falsef(t, err != nil || spec.radius == nil || *spec.radius != 9 || len(remaining) != 0, "%v %v %v", spec, remaining, err)
	if _, err = parseSearchIteratorOption(NewSearchIteratorOption("items", entity.FloatVector{1, 0}).WithBatchSize(16385).WithIteratorLimit(1)); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
}

func TestSearchIteratorSnapshotPagesOwnNestedProjections(t *testing.T) {
	fields := []*entity.Field{
		entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64),
		entity.NewField().WithName("vector").WithDataType(entity.FieldTypeFloatVector).WithDim(2),
		entity.NewField().WithName("array").WithDataType(entity.FieldTypeArray).WithElementType(entity.FieldTypeInt64),
		entity.NewField().WithName("json").WithDataType(entity.FieldTypeJSON),
	}
	rows := []scoredRow{
		{values: []sql.NullString{{String: "1", Valid: true}, {String: "[1,2]", Valid: true}, {String: "[7]", Valid: true}, {String: "{\"v\":1}", Valid: true}}, score: 1},
		{values: []sql.NullString{{String: "2", Valid: true}, {String: "[1,2]", Valid: true}, {String: "[7]", Valid: true}, {String: "{\"v\":1}", Valid: true}}, score: 2},
	}
	pages, err := searchIteratorPages(fields, rows, 1)
	require.Falsef(t, err != nil || len(pages) != 2, "%v %v", pages, err)
	first, err := pages[0].Row(0)
	require.NoError(t, err)
	first["vector"].(entity.FloatVector)[0] = -1
	first["array"].([]int64)[0] = -7
	first["json"].([]byte)[0] = 'x'
	pages[0].Scores[0] = -1

	second, err := pages[1].Row(0)
	if err != nil || second["id"] != int64(2) || pages[1].Scores[0] != 2 ||
		!reflect.DeepEqual(second["vector"], entity.FloatVector{1, 2}) ||
		!reflect.DeepEqual(second["array"], []int64{7}) ||
		string(second["json"].([]byte)) != "{\"v\":1}" {
		t.Fatal(second, pages[1].Scores, err)
	}
}
