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
	"encoding/json"
	"fmt"
	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
	"github.com/milvus-io/milvus/client/v3/entity"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
	"google.golang.org/grpc"
	"google.golang.org/protobuf/proto"
	"io"
	"math"
	"strconv"
	"strings"
)

type searchParameters struct {
	field, metric string
	topK, offset  int
	algorithm     map[string]any
	group         map[string]string
	snapshotBatch int
}

func searchParams(req *milvuspb.SearchRequest) (searchParameters, error) {
	params, err := requestKeyValues(req.SearchParams)
	if err != nil {
		return searchParameters{}, err
	}
	return parseSearchParameters(params)
}

func parseSearchParameters(params map[string]string) (searchParameters, error) {
	result := searchParameters{}
	for key, value := range params {
		var err error
		switch key {
		case "anns_field":
			result.field = value
		case "metric_type":
			result.metric = value
		case "topk":
			result.topK, err = strconv.Atoi(value)
		case "offset":
			result.offset, err = strconv.Atoi(value)
		case "group_by_field", "group_size", "strict_group_size":
			if result.group == nil {
				result.group = map[string]string{}
			}
			result.group[key] = value
		case "round_decimal":
			if value != "-1" {
				return result, fmt.Errorf("%w: round_decimal", ErrUnsupported)
			}
		case "ignore_growing":
			if value != "false" {
				return result, fmt.Errorf("%w: ignore_growing", ErrUnsupported)
			}
		case "params":
			decoder := json.NewDecoder(strings.NewReader(value))
			decoder.UseNumber()
			if e := decoder.Decode(&result.algorithm); e != nil {
				return result, ErrInvalidArgument
			}
			var trailing any
			if decoder.Decode(&trailing) != io.EOF {
				return result, ErrInvalidArgument
			}
		default:
			return result, fmt.Errorf("%w: search parameter %s", ErrUnsupported, key)
		}
		if err != nil {
			return result, ErrInvalidArgument
		}
	}
	if result.topK < 1 || result.offset < 0 || result.topK > 16384 || result.offset > 16384-result.topK {
		return result, ErrInvalidArgument
	}
	return result, nil
}
func (c *Client) Search(ctx context.Context, option SearchOption, callOptions ...grpc.CallOption) ([]ResultSet, error) {
	if err := noCallOptions(callOptions); err != nil {
		return nil, err
	}
	if isNil(option) {
		return nil, ErrInvalidArgument
	}
	req, err := option.Request()
	if err != nil {
		return nil, fmt.Errorf("%w: search option", ErrInvalidArgument)
	}
	if err := validateSearchRequest(req); err != nil {
		return nil, err
	}
	params, err := searchParams(req)
	if err != nil {
		return nil, err
	}
	group, err := searchPlaceholderGroup(req)
	if err != nil {
		return nil, err
	}
	var results []ResultSet
	err = c.transaction(ctx, "Search", true, func(tx *sql.Tx) error {
		var txErr error
		results, txErr = c.searchRequestTx(ctx, tx, req, params, group, false)
		return txErr
	})
	if err != nil {
		return nil, err
	}
	return results, nil
}

func validateSearchRequest(req *milvuspb.SearchRequest) error {
	if err := onlyFields(req, "collection_name", "partition_names", "dsl", "dsl_type", "placeholder_group", "nq", "output_fields", "search_params", "expr_template_values", "consistency_level", "use_default_consistency"); err != nil {
		return err
	}
	if req.DslType != commonpb.DslType_BoolExprV1 {
		return ErrUnsupported
	}
	return validateConsistency(req.ConsistencyLevel)
}

func searchPlaceholderGroup(req *milvuspb.SearchRequest) (*commonpb.PlaceholderGroup, error) {
	group := new(commonpb.PlaceholderGroup)
	if err := proto.Unmarshal(req.GetPlaceholderGroup(), group); err != nil {
		return nil, ErrInvalidArgument
	}
	if err := onlyFields(group, "placeholders"); err != nil {
		return nil, err
	}
	if len(group.Placeholders) != 1 || group.Placeholders[0] == nil || req.Nq < 1 || req.Nq > 16384 {
		return nil, fmt.Errorf("%w: vector placeholder batch", ErrInvalidArgument)
	}
	placeholder := group.Placeholders[0]
	if err := onlyFields(placeholder, "tag", "type", "values"); err != nil {
		return nil, err
	}
	if placeholder.Type == commonpb.PlaceholderType_VarChar && req.Nq > 1024 {
		return nil, fmt.Errorf("%w: text placeholder batch", ErrInvalidArgument)
	}
	if placeholder.Tag != "$0" || int64(len(placeholder.Values)) != req.Nq {
		return nil, fmt.Errorf("%w: vector placeholder tag or batch", ErrInvalidArgument)
	}
	if !isDenseVectorType(entity.FieldType(placeholder.Type)) && placeholder.Type != commonpb.PlaceholderType_BinaryVector && placeholder.Type != commonpb.PlaceholderType_SparseFloatVector && placeholder.Type != commonpb.PlaceholderType_VarChar {
		return nil, fmt.Errorf("%w: vector placeholder type", ErrUnsupported)
	}
	return group, nil
}

func searchProjection(schema *entity.Schema, outputs []string) ([]*entity.Field, error) {
	pk := schema.PKField()
	if pk == nil || (pk.DataType != entity.FieldTypeInt64 && pk.DataType != entity.FieldTypeVarChar) {
		return nil, ErrUnsupported
	}
	fields := []*entity.Field{pk}
	if len(outputs) == 0 {
		return fields, nil
	}
	selected, err := projection(schema, outputs)
	if err != nil {
		return nil, err
	}
	return append(fields, selected...), nil
}

type searchResultBuilder struct {
	columns []*resultColumnBuilder
	scores  []float32
}

func newSearchResultBuilder(fields []*entity.Field) (*searchResultBuilder, error) {
	columns, err := resultBuilders(fields)
	if err != nil {
		return nil, err
	}
	return &searchResultBuilder{columns: columns}, nil
}

func (builder *searchResultBuilder) append(fields []*entity.Field, values []sql.NullString, score float64) error {
	if !finiteResultScore(score) {
		return fmt.Errorf("%w: search score cannot be represented as a finite float32", ErrInvalidArgument)
	}
	for i, field := range fields {
		var value any
		if values[i].Valid {
			var err error
			value, err = parseCell(field, values[i].String)
			if err != nil {
				return err
			}
		}
		if err := builder.columns[i].append(value, values[i].Valid); err != nil {
			return err
		}
	}
	builder.scores = append(builder.scores, float32(score))
	return nil
}

func (builder *searchResultBuilder) result() (ResultSet, error) {
	cols, err := finishColumns(builder.columns)
	if err != nil {
		return ResultSet{}, err
	}
	return ResultSet{ResultSet: official.ResultSet{ResultCount: len(builder.scores), IDs: cols[0], Fields: official.DataSet(cols[1:]), Scores: builder.scores}}, nil
}

func scanSearch(rows *sql.Rows, fields []*entity.Field, limit int) (ResultSet, error) {
	result := ResultSet{}
	builder, err := newSearchResultBuilder(fields)
	if err != nil {
		return result, err
	}
	seen := map[string]bool{}
	for rows.Next() {
		values := make([]sql.NullString, len(fields))
		targets := make([]any, len(fields))
		for i := range values {
			targets[i] = &values[i]
		}
		var score float64
		targets = append(targets, &score)
		if err = rows.Scan(targets...); err != nil {
			return result, err
		}
		if !values[0].Valid {
			return result, fmt.Errorf("NULL primary key result")
		}
		key := values[0].String
		if seen[key] {
			continue
		}
		seen[key] = true
		if err = builder.append(fields, values, score); err != nil {
			return result, err
		}
		if len(builder.scores) == limit {
			break
		}
	}
	if err = rows.Err(); err != nil {
		return result, err
	}
	return builder.result()
}

func finiteResultScore(score float64) bool {
	return !math.IsNaN(score) && math.Abs(score) <= math.MaxFloat32
}

// SPARSE_EXACT does not prune coordinates or select a traversal algorithm.
func validateSparseSearchParams(params map[string]any) error {
	for key, value := range params {
		if key != "drop_ratio_search" {
			return fmt.Errorf("%w: sparse search parameter %s", ErrUnsupported, key)
		}
		number, ok := value.(json.Number)
		if !ok {
			return fmt.Errorf("%w: sparse drop ratio", ErrInvalidArgument)
		}
		ratio, err := number.Float64()
		if err != nil || math.IsNaN(ratio) || math.IsInf(ratio, 0) || ratio < 0 || ratio >= 1 {
			return fmt.Errorf("%w: sparse drop ratio", ErrInvalidArgument)
		}
		if ratio != 0 {
			return fmt.Errorf("%w: sparse drop ratio must be zero", ErrUnsupported)
		}
	}
	return nil
}
