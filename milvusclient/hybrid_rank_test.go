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
	"math"
	"reflect"
	"testing"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus/client/v3/entity"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
)

func hybridRankTestParams(strategy, params string) []*commonpb.KeyValuePair {
	return []*commonpb.KeyValuePair{{Key: "strategy", Value: strategy}, {Key: "params", Value: params}, {Key: "limit", Value: "10"}}
}
func TestHybridRankParsesRealOfficialRequestsAndDefaults(t *testing.T) {
	ann := official.NewAnnRequest("vector", 2, entity.FloatVector{1, 0})
	request, err := official.NewHybridSearchOption("items", 3, ann).HybridRequest()
	require.NoError(t, err)
	spec, err := parseHybridRankParams(request.RankParams, 1)
	require.Falsef(t, err != nil || spec.strategy != "rrf" || spec.k != 60 || spec.limit != 3 || spec.offset != 0 || spec.roundDecimal != -1, "%v %v", spec, err)
	request, err = official.NewHybridSearchOption("items", 3, ann).WithReranker(official.NewRRFReranker().WithK(0)).HybridRequest()
	require.NoError(t, err)
	spec, err = parseHybridRankParams(request.RankParams, 1)
	require.Falsef(t, err != nil || spec.k != 60, "%v %v %v", "official omitted zero k must retain wire default", spec, err)
	request, err = official.NewHybridSearchOption("items", 3, ann, ann).WithReranker(official.NewWeightedReranker([]float64{0.25, 0.75})).HybridRequest()
	require.NoError(t, err)
	spec, err = parseHybridRankParams(request.RankParams, 2)
	require.Falsef(t, err != nil || spec.strategy != "weighted" || !spec.normalize || !reflect.DeepEqual(spec.weights, []float64{0.25, 0.75}), "%v %v", spec, err)
	request, err = official.NewHybridSearchOption("items", 3, ann, ann).WithReranker(official.NewRRFReranker().WithWeights([]float64{1, 0})).HybridRequest()
	require.NoError(t, err)
	spec, err = parseHybridRankParams(request.RankParams, 2)
	require.Falsef(t, err != nil || !reflect.DeepEqual(spec.weights, []float64{1, 0}), "%v %v", spec, err)
}
func TestHybridRankRejectsMalformedRankParams(t *testing.T) {
	tests := []struct {
		name, strategy, params string
		want                   error
	}{
		{"unknown strategy", "other", `{}`, ErrUnsupported},
		{"unknown rrf", "rrf", `{"extra":1}`, ErrUnsupported},
		{"unknown weighted", "weighted", `{"weights":[1,1],"extra":1}`, ErrUnsupported},
		{"bad json", "rrf", `{`, ErrInvalidArgument},
		{"null params", "rrf", `null`, ErrInvalidArgument},
		{"duplicate json", "rrf", `{"k":1,"k":2}`, ErrInvalidArgument},
		{"zero k", "rrf", `{"k":0}`, ErrInvalidArgument},
		{"negative k", "rrf", `{"k":-1}`, ErrInvalidArgument},
		{"upper k", "rrf", `{"k":16384}`, ErrInvalidArgument},
		{"string k", "rrf", `{"k":"60"}`, ErrInvalidArgument},
		{"null k", "rrf", `{"k":null}`, ErrInvalidArgument},
		{"huge k", "rrf", `{"k":1e999}`, ErrInvalidArgument},
		{"rrf empty weights", "rrf", `{"weights":[],"norm_score":false}`, ErrInvalidArgument},
		{"missing weights", "weighted", `{}`, ErrInvalidArgument},
		{"null weights", "weighted", `{"weights":null}`, ErrInvalidArgument},
		{"wrong weight count", "weighted", `{"weights":[1],"norm_score":false}`, ErrInvalidArgument},
		{"negative weight", "weighted", `{"weights":[-1,0],"norm_score":false}`, ErrInvalidArgument},
		{"weight above one", "weighted", `{"weights":[1.1,0],"norm_score":false}`, ErrInvalidArgument},
		{"null weight element", "weighted", `{"weights":[null,0],"norm_score":false}`, ErrInvalidArgument},
		{"string weight", "weighted", `{"weights":["0.5",0],"norm_score":false}`, ErrInvalidArgument},
		{"huge weight", "weighted", `{"weights":[1e999,0],"norm_score":false}`, ErrInvalidArgument},
		{"norm number", "weighted", `{"weights":[1,1],"norm_score":1}`, ErrInvalidArgument},
		{"norm null", "weighted", `{"weights":[1,1],"norm_score":null}`, ErrInvalidArgument},
		{"norm bad string", "weighted", `{"weights":[1,1],"norm_score":"bad"}`, ErrInvalidArgument},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			if _, err := parseHybridRankParams(hybridRankTestParams(test.strategy, test.params), 2); !errors.Is(err, test.want) {
				t.Fatal(err, test.want)
			}
		})
	}
	for _, change := range []func([]*commonpb.KeyValuePair) []*commonpb.KeyValuePair{
		func(p []*commonpb.KeyValuePair) []*commonpb.KeyValuePair { return append(p, nil) },
		func(p []*commonpb.KeyValuePair) []*commonpb.KeyValuePair {
			return append(p, &commonpb.KeyValuePair{Key: "limit", Value: "2"})
		},
		func(p []*commonpb.KeyValuePair) []*commonpb.KeyValuePair { p[2].Value = "0"; return p },
		func(p []*commonpb.KeyValuePair) []*commonpb.KeyValuePair {
			return append(p, &commonpb.KeyValuePair{Key: "offset", Value: "-1"})
		},
		func(p []*commonpb.KeyValuePair) []*commonpb.KeyValuePair {
			return append(p, &commonpb.KeyValuePair{Key: "round_decimal", Value: "7"})
		},
		func(p []*commonpb.KeyValuePair) []*commonpb.KeyValuePair {
			p[2].Value = "16384"
			return append(p, &commonpb.KeyValuePair{Key: "offset", Value: "1"})
		},
	} {
		if _, err := parseHybridRankParams(change(hybridRankTestParams("rrf", `{}`)), 2); !errors.Is(err, ErrInvalidArgument) {
			t.Fatal(err)
		}
	}
	unknown := hybridRankTestParams("rrf", `{}`)
	unknown[0].ProtoReflect().SetUnknown([]byte{0xa0, 0x06, 1})
	if _, err := parseHybridRankParams(unknown, 2); !errors.Is(err, ErrUnsupported) {
		t.Fatal(err)
	}
	if _, err := parseHybridRankParams(append(hybridRankTestParams("rrf", `{}`), &commonpb.KeyValuePair{Key: "group_by_field", Value: "label"}), 2); !errors.Is(err, ErrUnsupported) {
		t.Fatal(err)
	}
	if _, err := parseHybridRankParams(nil, 2); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
	if _, err := parseHybridRankParams(hybridRankTestParams("rrf", `{}`), 0); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
}
func TestHybridRankRRFUsesFloat32ContributionsAndFirstSource(t *testing.T) {
	spec, err := parseHybridRankParams(hybridRankTestParams("rrf", `{"k":1}`), 2)
	require.NoError(t, err)
	routes := [][]hybridRankCandidate{{{PK: int64(1), Score: 5}, {PK: int64(2), Score: 4}}, {{PK: int64(2), Score: 3}, {PK: int64(3), Score: 2}}}
	got, err := fuseHybridCandidates(routes, []string{"IP", "IP"}, entity.FieldTypeInt64, spec)
	require.Falsef(t, err != nil || len(got) != 3 || got[0].PK != int64(2) || math.Float32bits(got[0].Score) != 0x3f555556 || got[0].PayloadRoute != 0 || got[0].PayloadRow != 1 || got[1].PK != int64(1) || got[1].Score != 0.5 || got[2].PK != int64(3), "%v %v", got, err)
	spec, err = parseHybridRankParams(hybridRankTestParams("rrf", `{"k":1,"weights":[1,0]}`), 2)
	require.NoError(t, err)
	got, err = fuseHybridCandidates(routes, []string{"IP", "IP"}, entity.FieldTypeInt64, spec)
	require.Falsef(t, err != nil || got[0].PK != int64(1) || got[2].PK != int64(3) || got[2].Score != 0, "%v %v %v", "zero-weight route candidate disappeared", got, err)
}
func TestHybridRankWeightedDirectionAndNormalization(t *testing.T) {
	tests := []struct {
		name, params string
		metrics      []string
		routes       [][]hybridRankCandidate
		ids          []int64
		scores       []float32
	}{
		{"raw distance", `{"weights":[0.25,0.75],"norm_score":false}`, []string{"L2", "HAMMING"}, [][]hybridRankCandidate{{{int64(1), 1}, {int64(2), 3}}, {{int64(1), 4}, {int64(2), 2}}}, []int64{2, 1}, []float32{2.25, 3.25}},
		{"raw negative similarity", `{"weights":[0.5,0.5],"norm_score":false}`, []string{"IP", "COSINE"}, [][]hybridRankCandidate{{{int64(1), -2}, {int64(2), -4}}, {{int64(1), -3}, {int64(2), -1}}}, []int64{1, 2}, []float32{-2.5, -2.5}},
		{"mixed directions", `{"weights":[0.5,0.5],"norm_score":false}`, []string{"L2", "IP"}, [][]hybridRankCandidate{{{int64(1), 0}, {int64(2), 1}}, {{int64(1), -1}, {int64(2), 2}}}, []int64{2, 1}, []float32{1.25, 0}},
		{"full norm", `{"weights":[0.5,0.5],"norm_score":true}`, []string{"IP", "COSINE"}, [][]hybridRankCandidate{{{int64(1), 0}, {int64(2), 1}}, {{int64(1), 0}, {int64(2), -1}}}, []int64{1, 2}, []float32{0.5, 0.375}},
		{"string norm", `{"weights":[0.5,0.5],"norm_score":"true"}`, []string{"IP", "COSINE"}, [][]hybridRankCandidate{{{int64(1), 0}}, {{int64(1), 0}}}, []int64{1}, []float32{0.5}},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			spec, err := parseHybridRankParams(hybridRankTestParams("weighted", test.params), 2)
			require.NoError(t, err)
			got, err := fuseHybridCandidates(test.routes, test.metrics, entity.FieldTypeInt64, spec)
			require.Falsef(t, err != nil || len(got) != len(test.ids), "%v %v", got, err)
			for i := range got {
				if got[i].PK != test.ids[i] || math.Abs(float64(got[i].Score-test.scores[i])) > 1e-6 {
					t.Fatal(got, test.ids, test.scores)
				}
			}
		})
	}
}

func TestHybridRankWeightedRawDistancesWithPartialHits(t *testing.T) {
	spec, err := parseHybridRankParams(hybridRankTestParams("weighted", `{"weights":[0.25,0.5,1],"norm_score":false}`), 3)
	require.NoError(t, err)
	routes := [][]hybridRankCandidate{
		{{int64(1), 1}, {int64(4), 2}},
		{{int64(1), 1}, {int64(2), 2}},
		{{int64(1), 0.5}, {int64(3), 0.75}},
	}
	got, err := fuseHybridCandidates(routes, []string{"L2", "HAMMING", "JACCARD"}, entity.FieldTypeInt64, spec)
	require.NoError(t, err)

	// Missing routes contribute zero, so each single-route hit outranks the full hit.
	want := []hybridRankCandidate{{int64(4), 0.5}, {int64(3), 0.75}, {int64(2), 1}, {int64(1), 1.25}}
	require.Len(t, got, len(want))
	for i, hit := range got {
		require.Equal(t, want[i].PK, hit.PK)
		require.Equal(t, want[i].Score, hit.Score)
	}
}

func TestHybridRankFloat32AccumulationIsNotFloat64Sum(t *testing.T) {
	spec, err := parseHybridRankParams(hybridRankTestParams("weighted", `{"weights":[1,1,1],"norm_score":false}`), 3)
	require.NoError(t, err)
	routes := [][]hybridRankCandidate{{{int64(1), 16777216}}, {{int64(1), 1}}, {{int64(1), -16777216}}}
	got, err := fuseHybridCandidates(routes, []string{"IP", "IP", "IP"}, entity.FieldTypeInt64, spec)
	require.Falsef(t, err != nil || len(got) != 1 || got[0].Score != 0, "%v %v %v", "float64 accumulation would incorrectly return one", got, err)
}
func TestHybridRankTypedPrimaryKeyTiesAndZeroWeights(t *testing.T) {
	spec, err := parseHybridRankParams(hybridRankTestParams("weighted", `{"weights":[0,0],"norm_score":false}`), 2)
	require.NoError(t, err)
	routes := [][]hybridRankCandidate{{{int64(11), 1}, {int64(2), 4}}, {{int64(1), 4}, {int64(10), 1}}}
	before := append([]hybridRankCandidate(nil), routes[0]...)
	got, err := fuseHybridCandidates(routes, []string{"L2", "L2"}, entity.FieldTypeInt64, spec)
	require.Falsef(t, err != nil || len(got) != 4, "%v %v", got, err)
	for i, want := range []int64{1, 2, 10, 11} {
		require.Falsef(t, got[i].PK != want || got[i].Score != 0, "%v", got)
	}
	require.Falsef(t, !reflect.DeepEqual(before, routes[0]), "%v", "input modified")
	textRoutes := [][]hybridRankCandidate{{{"2", 1}}, {{"10", 1}}}
	got, err = fuseHybridCandidates(textRoutes, []string{"IP", "IP"}, entity.FieldTypeVarChar, spec)
	require.Falsef(t, err != nil || got[0].PK != "10" || got[1].PK != "2", "%v %v", got, err)
}
func TestHybridRankPagesBeforeRoundingAndUsesFloorHalfRule(t *testing.T) {
	params := hybridRankTestParams("weighted", `{"weights":[1],"norm_score":false}`)
	params = append(params, &commonpb.KeyValuePair{Key: "round_decimal", Value: "1"})
	spec, err := parseHybridRankParams(params, 1)
	require.NoError(t, err)
	routes := [][]hybridRankCandidate{{{int64(1), 1.241}, {int64(2), 1.249}, {int64(3), -1.25}}}
	got, err := fuseHybridCandidates(routes, []string{"IP"}, entity.FieldTypeInt64, spec)
	require.Falsef(t, err != nil || len(got) != 3 || got[0].PK != int64(2) || got[1].PK != int64(1) || got[0].Score != 1.2 || got[2].Score != -1.2, "%v %v", got, err)
	spec.limit, spec.offset = 1, 1
	got, err = fuseHybridCandidates(routes, []string{"IP"}, entity.FieldTypeInt64, spec)
	require.Falsef(t, err != nil || len(got) != 1 || got[0].PK != int64(1), "%v %v", got, err)
	got, err = fuseHybridCandidates([][]hybridRankCandidate{{{int64(4), 1.25}}}, []string{"IP"}, entity.FieldTypeInt64, hybridRankSpec{strategy: "weighted", weights: []float64{1}, limit: 1, roundDecimal: 1, routeCount: 1})
	require.Falsef(t, err != nil || got[0].Score != 1.3, "%v %v %v", "ties-to-even rounding used", got, err)
}
func TestHybridRankRejectsBadCandidateOrDuplicateWithoutPartialOutput(t *testing.T) {
	spec, err := parseHybridRankParams(hybridRankTestParams("weighted", `{"weights":[1,1],"norm_score":false}`), 2)
	require.NoError(t, err)
	tests := []struct {
		name    string
		routes  [][]hybridRankCandidate
		metrics []string
		want    error
	}{
		{"duplicate", [][]hybridRankCandidate{{{int64(1), 1}}, {{int64(2), 1}, {int64(2), 2}}}, []string{"IP", "IP"}, ErrConflict},
		{"wrong pk", [][]hybridRankCandidate{{{int64(1), 1}}, {{"2", 1}}}, []string{"IP", "IP"}, ErrInvalidArgument},
		{"nil pk", [][]hybridRankCandidate{{{int64(1), 1}}, {{nil, 1}}}, []string{"IP", "IP"}, ErrInvalidArgument},
		{"NaN score", [][]hybridRankCandidate{{{int64(1), 1}}, {{int64(2), float32(math.NaN())}}}, []string{"IP", "IP"}, ErrInvalidArgument},
		{"Inf score", [][]hybridRankCandidate{{{int64(1), 1}}, {{int64(2), float32(math.Inf(1))}}}, []string{"IP", "IP"}, ErrInvalidArgument},
		{"overflow sum", [][]hybridRankCandidate{{{int64(1), math.MaxFloat32}}, {{int64(1), math.MaxFloat32}}}, []string{"IP", "IP"}, ErrInvalidArgument},
		{"unknown metric", [][]hybridRankCandidate{{{int64(1), 1}}, {{int64(2), 1}}}, []string{"IP", "other"}, ErrUnsupported},
		{"metric count", [][]hybridRankCandidate{{{int64(1), 1}}, {{int64(2), 1}}}, []string{"IP"}, ErrInvalidArgument},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			got, err := fuseHybridCandidates(test.routes, test.metrics, entity.FieldTypeInt64, spec)
			if !errors.Is(err, test.want) || got != nil {
				t.Fatal(got, err, test.want)
			}
		})
	}
	got, err := fuseHybridCandidates([][]hybridRankCandidate{nil, nil}, []string{"L2", "IP"}, entity.FieldTypeInt64, spec)
	require.Falsef(t, err != nil || len(got) != 0, "%v %v", got, err)
}

func TestHybridRankSignedZeroTieAndInvalidContributions(t *testing.T) {
	spec, err := parseHybridRankParams(hybridRankTestParams("weighted", `{"weights":[1],"norm_score":false}`), 1)
	require.NoError(t, err)
	negativeZero := float32(math.Copysign(0, -1))
	got, err := fuseHybridCandidates([][]hybridRankCandidate{{{int64(2), negativeZero}, {int64(1), 0}}}, []string{"IP"}, entity.FieldTypeInt64, spec)
	require.Falsef(t, err != nil || len(got) != 2 || got[0].PK != int64(1) || got[1].PK != int64(2) || !math.Signbit(float64(got[1].Score)), "%v %v", got, err)
	for _, change := range []func(*hybridRankSpec){
		func(s *hybridRankSpec) { s.weights = []float64{math.NaN()} },
		func(s *hybridRankSpec) { s.weights = []float64{math.Inf(1)} },
		func(s *hybridRankSpec) { s.routeCount = 2 },
	} {
		bad := spec
		change(&bad)
		if rows, err := fuseHybridCandidates([][]hybridRankCandidate{{{int64(1), 1}}}, []string{"IP"}, entity.FieldTypeInt64, bad); !errors.Is(err, ErrInvalidArgument) || rows != nil {
			t.Fatal(rows, err)
		}
	}
}
func TestHybridRankOfficialWeightedDefaultNormalizes(t *testing.T) {
	ann := official.NewAnnRequest("vector", 2, entity.FloatVector{1, 0})
	request, err := official.NewHybridSearchOption("items", 2, ann, ann).
		WithReranker(official.NewWeightedReranker([]float64{0.5, 0.5})).HybridRequest()
	require.NoError(t, err)
	routes := [][]hybridRankCandidate{{{int64(1), 100}, {int64(2), 0}}, {{int64(2), 1}, {int64(1), -1}}}
	for _, mode := range []string{"official default", "explicit true", "explicit false"} {
		params := request.RankParams
		if mode == "explicit true" {
			params = hybridRankTestParams("weighted", `{"weights":[0.5,0.5],"norm_score":true}`)
		}
		if mode == "explicit false" {
			params = hybridRankTestParams("weighted", `{"weights":[0.5,0.5],"norm_score":false}`)
		}
		spec, err := parseHybridRankParams(params, 2)
		require.NoError(t, err)
		got, err := fuseHybridCandidates(routes, []string{"IP", "COSINE"}, entity.FieldTypeInt64, spec)
		require.NoError(t, err)
		require.Len(t, got, 2)
		if mode == "explicit false" {
			require.Equal(t, int64(1), got[0].PK)
			require.Equal(t, float32(49.5), got[0].Score)
			require.Equal(t, float32(0.5), got[1].Score)
		} else {
			require.Equal(t, int64(2), got[0].PK)
			require.Equal(t, float32(0.75), got[0].Score)
			// IP = 0.5+atan(score)/pi; cosine = (1+score)/2.
			require.InDelta(t, 0.5*(0.5+math.Atan(100)/math.Pi), got[1].Score, 1e-7)
		}
	}
}
