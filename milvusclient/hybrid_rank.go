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
	"encoding/json"
	"fmt"
	"io"
	"math"
	"sort"
	"strconv"
	"strings"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus/client/v3/entity"
)

// These helpers only rank one NQ's route candidates. Payload coordinates are
// source clues; they do not define HybridSearch's public projection semantics.
type hybridRankCandidate struct {
	PK    any
	Score float32
}
type hybridRankHit struct {
	PK                       any
	Score                    float32
	PayloadRoute, PayloadRow int
}
type hybridRankSpec struct {
	strategy                                string
	k                                       float64
	weights                                 []float64
	normalize                               bool
	limit, offset, roundDecimal, routeCount int
}

func hybridRankInvalid(detail string) error {
	return fmt.Errorf("%w: hybrid rank %s", ErrInvalidArgument, detail)
}

func hybridRankObject(encoded string) (map[string]json.RawMessage, error) {
	decoder := json.NewDecoder(strings.NewReader(encoded))
	first, err := decoder.Token()
	if err != nil {
		return nil, hybridRankInvalid("JSON object")
	}
	delimiter, ok := first.(json.Delim)
	if !ok || delimiter != '{' {
		return nil, hybridRankInvalid("JSON object")
	}
	result := map[string]json.RawMessage{}
	for decoder.More() {
		token, err := decoder.Token()
		if err != nil {
			return nil, hybridRankInvalid("JSON key")
		}
		key, ok := token.(string)
		if !ok {
			return nil, hybridRankInvalid("JSON key")
		}
		if _, duplicate := result[key]; duplicate {
			return nil, hybridRankInvalid("duplicate JSON key")
		}
		var value json.RawMessage
		if err = decoder.Decode(&value); err != nil {
			return nil, hybridRankInvalid("JSON value")
		}
		result[key] = value
	}
	last, err := decoder.Token()
	if err != nil || last != json.Delim('}') {
		return nil, hybridRankInvalid("JSON object end")
	}
	if _, err = decoder.Token(); err != io.EOF {
		return nil, hybridRankInvalid("trailing JSON")
	}
	return result, nil
}
func hybridRankNumber(raw json.RawMessage) (float64, error) {
	var value *float64
	if err := json.Unmarshal(raw, &value); err != nil {
		return 0, hybridRankInvalid("number")
	}
	if value == nil || math.IsNaN(*value) || math.IsInf(*value, 0) {
		return 0, hybridRankInvalid("finite number")
	}
	return *value, nil
}
func hybridRankWeights(raw json.RawMessage, count int) ([]float64, error) {
	var elements []json.RawMessage
	if err := json.Unmarshal(raw, &elements); err != nil || len(elements) != count || len(elements) == 0 {
		return nil, hybridRankInvalid("weight count or type")
	}
	weights := make([]float64, len(elements))
	for i, element := range elements {
		value, err := hybridRankNumber(element)
		if err != nil || value < 0 || value > 1 {
			return nil, hybridRankInvalid("weight range or type")
		}
		weights[i] = value
	}
	return weights, nil
}
func hybridRankNormalize(raw json.RawMessage) (bool, error) {
	var value any
	if err := json.Unmarshal(raw, &value); err != nil {
		return false, hybridRankInvalid("norm_score")
	}
	switch normalized := value.(type) {
	case bool:
		return normalized, nil
	case string:
		parsed, err := strconv.ParseBool(normalized)
		if err == nil {
			return parsed, nil
		}
	}
	return false, hybridRankInvalid("norm_score type")
}

func parseHybridRankParams(params []*commonpb.KeyValuePair, routeCount int) (hybridRankSpec, error) {
	zero := hybridRankSpec{}
	if routeCount < 1 {
		return zero, hybridRankInvalid("route count")
	}
	values, err := requestKeyValues(params)
	if err != nil {
		return zero, err
	}
	for key := range values {
		switch key {
		case "strategy", "params", "limit", "offset", "round_decimal":
		default:
			return zero, fmt.Errorf("%w: hybrid rank parameter %s", ErrUnsupported, key)
		}
	}
	spec := hybridRankSpec{strategy: "rrf", k: 60, normalize: strings.EqualFold(values["strategy"], "weighted"), roundDecimal: -1, routeCount: routeCount}
	if value, present := values["strategy"]; present {
		spec.strategy = strings.ToLower(value)
	}
	if spec.strategy != "rrf" && spec.strategy != "weighted" {
		return zero, fmt.Errorf("%w: hybrid rank strategy", ErrUnsupported)
	}
	limit, err := strconv.ParseInt(values["limit"], 0, 64)
	if err != nil || limit < 1 || limit > 16384 {
		return zero, hybridRankInvalid("limit")
	}
	spec.limit = int(limit)
	if encoded, present := values["offset"]; present {
		offset, err := strconv.ParseInt(encoded, 0, 64)
		if err != nil || offset < 0 || offset > 16384-limit {
			return zero, hybridRankInvalid("offset window")
		}
		spec.offset = int(offset)
	}
	if encoded, present := values["round_decimal"]; present {
		decimal, err := strconv.ParseInt(encoded, 0, 64)
		if err != nil || decimal < -1 || decimal > 6 {
			return zero, hybridRankInvalid("round_decimal")
		}
		spec.roundDecimal = int(decimal)
	}
	object := map[string]json.RawMessage{}
	if encoded, present := values["params"]; present {
		object, err = hybridRankObject(encoded)
		if err != nil {
			return zero, err
		}
	}
	if raw, present := object["weights"]; present {
		spec.weights, err = hybridRankWeights(raw, routeCount)
		if err != nil {
			return zero, err
		}
		delete(object, "weights")
	}
	for key, raw := range object {
		switch key {
		case "k":
			if spec.strategy != "rrf" {
				return zero, fmt.Errorf("%w: k requires RRF", ErrUnsupported)
			}
			spec.k, err = hybridRankNumber(raw)
			if err != nil || spec.k <= 0 || spec.k >= 16384 {
				return zero, hybridRankInvalid("k range or type")
			}
		case "norm_score":
			if spec.strategy != "weighted" {
				return zero, fmt.Errorf("%w: norm_score requires Weighted", ErrUnsupported)
			}
			spec.normalize, err = hybridRankNormalize(raw)
			if err != nil {
				return zero, err
			}
		default:
			return zero, fmt.Errorf("%w: hybrid rank JSON parameter %s", ErrUnsupported, key)
		}
	}
	if spec.strategy == "weighted" && len(spec.weights) != routeCount {
		return zero, hybridRankInvalid("weight count")
	}
	return spec, nil
}

type hybridRankKey struct {
	kind    entity.FieldType
	integer int64
	text    string
}

func hybridRankPrimaryKey(value any, kind entity.FieldType) (hybridRankKey, error) {
	switch kind {
	case entity.FieldTypeInt64:
		key, ok := value.(int64)
		if ok {
			return hybridRankKey{kind: kind, integer: key}, nil
		}
	case entity.FieldTypeVarChar:
		key, ok := value.(string)
		if ok {
			return hybridRankKey{kind: kind, text: key}, nil
		}
	default:
		return hybridRankKey{}, fmt.Errorf("%w: hybrid primary key type", ErrUnsupported)
	}
	return hybridRankKey{}, hybridRankInvalid("primary key value type")
}
func hybridRankMetric(metric string) (string, bool, error) {
	value := strings.ToUpper(metric)
	switch value {
	case "L2", "HAMMING", "JACCARD":
		return value, false, nil
	case "IP", "COSINE", "BM25":
		return value, true, nil
	}
	return "", false, fmt.Errorf("%w: hybrid score metric", ErrUnsupported)
}
func hybridRankFinite(score float32) bool {
	return !math.IsNaN(float64(score)) && !math.IsInf(float64(score), 0)
}
func hybridRankScore(score float32, metric string, normalize, mixed bool) float32 {
	if normalize {
		switch metric {
		case "COSINE":
			return (1 + score) * 0.5
		case "IP":
			return 0.5 + float32(math.Atan(float64(score)))/math.Pi
		case "BM25":
			return 2 * float32(math.Atan(float64(score))) / math.Pi
		default:
			return 1 - 2*float32(math.Atan(float64(score)))/math.Pi
		}
	}
	if mixed && (metric == "L2" || metric == "HAMMING" || metric == "JACCARD") {
		return 1 - 2*float32(math.Atan(float64(score)))/math.Pi
	}
	return score
}

func fuseHybridCandidates(routes [][]hybridRankCandidate, metrics []string, pkType entity.FieldType, spec hybridRankSpec) ([]hybridRankHit, error) {
	// The parser owns rank configuration validation; routes are execution data.
	if len(routes) < 1 || spec.routeCount != len(routes) {
		return nil, hybridRankInvalid("route count mismatch")
	}
	if len(metrics) != len(routes) {
		return nil, hybridRankInvalid("metric count")
	}
	if pkType != entity.FieldTypeInt64 && pkType != entity.FieldTypeVarChar {
		return nil, fmt.Errorf("%w: hybrid primary key type", ErrUnsupported)
	}
	normalizedMetrics := make([]string, len(metrics))
	positive, negative := false, false
	for i, metric := range metrics {
		name, higher, err := hybridRankMetric(metric)
		if err != nil {
			return nil, err
		}
		normalizedMetrics[i] = name
		if higher {
			positive = true
		} else {
			negative = true
		}
	}
	mixed := positive && negative
	descending := spec.strategy == "rrf" || spec.normalize || mixed || !negative
	fused := map[hybridRankKey]hybridRankHit{}
	for route, rows := range routes {
		local := make(map[hybridRankKey]bool, len(rows))
		for position, candidate := range rows {
			key, err := hybridRankPrimaryKey(candidate.PK, pkType)
			if err != nil {
				return nil, err
			}
			if local[key] {
				return nil, fmt.Errorf("%w: duplicate primary key in hybrid route", ErrConflict)
			}
			local[key] = true
			if !hybridRankFinite(candidate.Score) {
				return nil, hybridRankInvalid("finite candidate score")
			}
			var contribution float32
			if spec.strategy == "rrf" {
				weight := 1.0
				if len(spec.weights) > 0 {
					weight = spec.weights[route]
				}
				contribution = float32(weight / (spec.k + float64(position+1)))
			} else {
				score := hybridRankScore(candidate.Score, normalizedMetrics[route], spec.normalize, mixed)
				contribution = float32(spec.weights[route]) * score
			}
			if !hybridRankFinite(contribution) {
				return nil, hybridRankInvalid("finite contribution")
			}
			current, exists := fused[key]
			if exists {
				current.Score += contribution
			} else {
				current = hybridRankHit{PK: candidate.PK, Score: contribution, PayloadRoute: route, PayloadRow: position}
			}
			if !hybridRankFinite(current.Score) {
				return nil, hybridRankInvalid("finite accumulated score")
			}
			fused[key] = current
		}
	}
	hits := make([]hybridRankHit, 0, len(fused))
	for _, hit := range fused {
		hits = append(hits, hit)
	}
	sort.Slice(hits, func(i, j int) bool {
		if hits[i].Score != hits[j].Score {
			if descending {
				return hits[i].Score > hits[j].Score
			}
			return hits[i].Score < hits[j].Score
		}
		if pkType == entity.FieldTypeInt64 {
			return hits[i].PK.(int64) < hits[j].PK.(int64)
		}
		return hits[i].PK.(string) < hits[j].PK.(string)
	})
	start := spec.offset
	if start > len(hits) {
		start = len(hits)
	}
	end := start + spec.limit
	if end > len(hits) {
		end = len(hits)
	}
	selected := append([]hybridRankHit{}, hits[start:end]...)
	if spec.roundDecimal >= 0 {
		multiplier := math.Pow10(spec.roundDecimal)
		for i := range selected {
			selected[i].Score = float32(math.Floor(float64(selected[i].Score)*multiplier+0.5) / multiplier)
			if !hybridRankFinite(selected[i].Score) {
				return nil, hybridRankInvalid("finite rounded score")
			}
		}
	}
	return selected, nil
}
