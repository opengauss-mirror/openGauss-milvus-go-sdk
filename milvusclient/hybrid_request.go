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
	"fmt"
	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
	"google.golang.org/protobuf/proto"
	"strconv"
	"strings"
	"unicode/utf8"
)

type AnnRequest = official.AnnRequest
type HybridSearchOption = official.HybridSearchOption
type Reranker = official.Reranker

var NewAnnRequest = official.NewAnnRequest
var NewHybridSearchOption = official.NewHybridSearchOption
var NewRRFReranker = official.NewRRFReranker
var NewWeightedReranker = official.NewWeightedReranker

type hybridChildParameters struct {
	request        *milvuspb.SearchRequest
	search         searchParameters
	group          *commonpb.PlaceholderGroup
	originalOffset int
}
type hybridParameters struct {
	request  *milvuspb.HybridSearchRequest
	children []hybridChildParameters
	rank     hybridRankSpec
	nq       int64
}

// Only the public builder is recovered. Parsing and all later execution errors
// retain their ordinary error paths, without exposing panic payloads.
func buildHybridRequest(option HybridSearchOption) (request *milvuspb.HybridSearchRequest, err error) {
	defer func() {
		if recover() != nil {
			request = nil
			err = fmt.Errorf("%w: hybrid option construction", ErrInvalidArgument)
		}
	}()
	request, err = option.HybridRequest()
	if err != nil {
		return nil, fmt.Errorf("%w: hybrid option construction", ErrInvalidArgument)
	}
	return request, nil
}

func validHybridText(text string) bool {
	return utf8.ValidString(text) && !strings.ContainsRune(text, 0)
}

// Validate every original KV before constructing an offset-free execution view.
// A legal positive child offset is a known Hybrid translation, not a window.
func hybridChildSearchParams(request *milvuspb.SearchRequest) (searchParameters, []*commonpb.KeyValuePair, int, error) {
	zero := searchParameters{}
	seen := map[string]bool{}
	pairs := make([]*commonpb.KeyValuePair, 0, len(request.SearchParams))
	originalOffset := 0
	for _, pair := range request.SearchParams {
		if err := onlyFields(pair, "key", "value"); err != nil {
			return zero, nil, 0, err
		}
		if seen[pair.Key] {
			return zero, nil, 0, fmt.Errorf("%w: duplicate hybrid child parameter", ErrInvalidArgument)
		}
		seen[pair.Key] = true
		switch pair.Key {
		case "group_by_field", "group_size", "strict_group_size":
			return zero, nil, 0, fmt.Errorf("%w: hybrid grouping", ErrUnsupported)
		}
		value := pair.Value
		if pair.Key == "offset" {
			offset, err := strconv.Atoi(value)
			if err != nil || offset < 0 {
				return zero, nil, 0, fmt.Errorf("%w: hybrid child offset", ErrInvalidArgument)
			}
			originalOffset = offset
			value = "0"
		}
		if pair.Key == "params" {
			if _, err := hybridRankObject(value); err != nil {
				return zero, nil, 0, err
			}
		}
		pairs = append(pairs, &commonpb.KeyValuePair{Key: pair.Key, Value: value})
	}
	params, err := searchParams(&milvuspb.SearchRequest{SearchParams: pairs})
	if err != nil {
		return zero, nil, 0, err
	}
	return params, pairs, originalOffset, nil
}

// parseHybridOption freezes the original outer request and creates independent
// execution requests. No scope is overwritten before the original is validated.
func parseHybridOption(option HybridSearchOption) (hybridParameters, error) {
	zero := hybridParameters{}
	if isNil(option) {
		return zero, ErrInvalidArgument
	}
	request, err := buildHybridRequest(option)
	if err != nil {
		return zero, err
	}
	if err = onlyFields(request, "collection_name", "partition_names", "requests", "rank_params", "output_fields", "consistency_level", "use_default_consistency"); err != nil {
		return zero, err
	}
	if !validName(request.CollectionName) || len(request.Requests) < 1 || len(request.Requests) > 1024 {
		return zero, fmt.Errorf("%w: hybrid collection or route count", ErrInvalidArgument)
	}
	if err = validateConsistency(request.ConsistencyLevel); err != nil {
		return zero, err
	}
	partitions, err := normalizePartitionNames(request.PartitionNames)
	if err != nil {
		return zero, err
	}
	for _, field := range request.OutputFields {
		if field == "" || !validHybridText(field) {
			return zero, fmt.Errorf("%w: hybrid projection name", ErrInvalidArgument)
		}
	}
	rank, err := parseHybridRankParams(request.RankParams, len(request.Requests))
	if err != nil {
		return zero, err
	}
	children := make([]hybridChildParameters, len(request.Requests))
	normalized := make([][]*commonpb.KeyValuePair, len(children))
	var nq int64
	for i, child := range request.Requests {
		if child == nil {
			return zero, fmt.Errorf("%w: nil hybrid child", ErrInvalidArgument)
		}
		if isNil(child.SearchInput) {
			return zero, fmt.Errorf("%w: hybrid child input", ErrInvalidArgument)
		}
		input, ok := child.SearchInput.(*milvuspb.SearchRequest_PlaceholderGroup)
		if !ok {
			return zero, fmt.Errorf("%w: hybrid child search input", ErrUnsupported)
		}
		if input == nil {
			return zero, fmt.Errorf("%w: hybrid child placeholder wrapper", ErrInvalidArgument)
		}
		// Nonzero child consistency, default-consistency=true, independent partitions
		// and outputs are not executable sub-scopes. Strong/false are scalar defaults
		// on official AnnRequest and cannot expose an explicit zero-value setter.
		if err = onlyFields(child, "collection_name", "dsl", "dsl_type", "placeholder_group", "nq", "search_params", "expr_template_values"); err != nil {
			return zero, err
		}
		if child.CollectionName != "" && child.CollectionName != request.CollectionName {
			return zero, fmt.Errorf("%w: foreign hybrid child collection", ErrUnsupported)
		}
		if child.DslType != commonpb.DslType_BoolExprV1 {
			return zero, fmt.Errorf("%w: hybrid child DSL type", ErrUnsupported)
		}
		if !validHybridText(child.Dsl) {
			return zero, fmt.Errorf("%w: hybrid child DSL", ErrInvalidArgument)
		}
		if child.Nq < 1 || child.Nq > 1024 || (i > 0 && child.Nq != nq) {
			return zero, fmt.Errorf("%w: hybrid query count", ErrInvalidArgument)
		}
		nq = child.Nq
		if _, err = decodeTemplates(child.ExprTemplateValues); err != nil {
			return zero, err
		}
		params, pairs, offset, err := hybridChildSearchParams(child)
		if err != nil {
			return zero, err
		}
		group, err := searchPlaceholderGroup(child)
		if err != nil {
			return zero, err
		}
		children[i] = hybridChildParameters{search: params, group: group, originalOffset: offset}
		normalized[i] = pairs
	}
	// Every original repeated pointer, oneof and nested payload is now validated;
	// cloning cannot turn an invalid nil entry into an apparently valid message.
	frozen := proto.Clone(request).(*milvuspb.HybridSearchRequest)
	for i := range children {
		child := proto.Clone(frozen.Requests[i]).(*milvuspb.SearchRequest)
		child.CollectionName = frozen.CollectionName
		child.PartitionNames = append([]string(nil), partitions...)
		child.OutputFields = append([]string(nil), frozen.OutputFields...)
		child.ConsistencyLevel = frozen.ConsistencyLevel
		child.UseDefaultConsistency = frozen.UseDefaultConsistency
		child.SearchParams = normalized[i]
		children[i].request = child
	}
	return hybridParameters{request: frozen, children: children, rank: rank, nq: nq}, nil
}
