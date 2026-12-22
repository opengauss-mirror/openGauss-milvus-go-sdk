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
	"fmt"
	"strconv"

	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
	"github.com/milvus-io/milvus/client/v3/entity"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
	"google.golang.org/grpc"
	"google.golang.org/protobuf/proto"
)

type SearchIteratorOption = official.SearchIteratorOption

var NewSearchIteratorOption = official.NewSearchIteratorOption

// SearchIterator reads pages from a fixed exact search result.
type SearchIterator interface {
	Next(context.Context) (ResultSet, error)
}

type searchIteratorParameters struct {
	request *milvuspb.SearchRequest
	search  searchParameters
	group   *commonpb.PlaceholderGroup
}

func parseSearchIteratorOption(option SearchIteratorOption) (params searchIteratorParameters, err error) {
	if isNil(option) {
		return params, ErrInvalidArgument
	}
	// Request construction is the only recovered boundary; never recover SQL.
	var request *milvuspb.SearchRequest
	var limit int64
	err = func() (err error) {
		defer func() {
			if recover() != nil {
				err = fmt.Errorf("%w: search iterator request construction failed", ErrInvalidArgument)
			}
		}()
		search := option.SearchOption()
		if isNil(search) {
			return ErrInvalidArgument
		}
		var errRequest error
		request, errRequest = search.Request()
		if errRequest != nil {
			return fmt.Errorf("%w: search iterator option", ErrInvalidArgument)
		}
		limit = option.Limit()
		return nil
	}()
	if err != nil {
		return params, err
	}
	params, err = prepareSearchIteratorRequest(request, limit)
	if err != nil {
		return searchIteratorParameters{}, err
	}
	if err = option.ValidateParams(); err != nil {
		return searchIteratorParameters{}, fmt.Errorf("%w: search iterator option", ErrInvalidArgument)
	}
	return params, nil
}

func prepareSearchIteratorRequest(request *milvuspb.SearchRequest, limit int64) (searchIteratorParameters, error) {
	zero := searchIteratorParameters{}
	if request == nil || !fixedIteratorLimit(limit) {
		return zero, ErrInvalidArgument
	}
	input, ok := request.SearchInput.(*milvuspb.SearchRequest_PlaceholderGroup)
	if !ok {
		if request.SearchInput == nil {
			return zero, ErrInvalidArgument
		}
		return zero, ErrUnsupported
	}
	if input == nil {
		return zero, ErrInvalidArgument
	}
	if err := validateSearchRequest(request); err != nil {
		return zero, err
	}
	if !validName(request.CollectionName) || request.Nq != 1 {
		return zero, ErrInvalidArgument
	}
	partitions, err := normalizePartitionNames(request.PartitionNames)
	if err != nil {
		return zero, err
	}
	group, err := searchPlaceholderGroup(request)
	if err != nil {
		return zero, err
	}
	placeholder := group.Placeholders[0]
	if placeholder.Type == commonpb.PlaceholderType_VarChar {
		return zero, ErrUnsupported
	}
	for _, name := range request.OutputFields {
		if name == "count(*)" {
			return zero, ErrUnsupported
		}
	}
	values, err := requestKeyValues(request.SearchParams)
	if err != nil {
		return zero, err
	}
	if values["iterator"] != "true" || values["search_iter_v2"] != "true" {
		return zero, fmt.Errorf("%w: search iterator protocol flags", ErrInvalidArgument)
	}
	batch, err := strconv.Atoi(values["search_iter_batch_size"])
	if err != nil || batch < 1 || batch > 16384 {
		return zero, ErrInvalidArgument
	}
	delete(values, "iterator")
	delete(values, "search_iter_v2")
	delete(values, "search_iter_batch_size")
	offset := 0
	if value, present := values["offset"]; present {
		offset, err = strconv.Atoi(value)
		if err != nil || offset < 0 {
			return zero, ErrInvalidArgument
		}
		delete(values, "offset")
	}
	params, err := parseSearchParameters(values)
	if err != nil {
		return zero, err
	}
	if params.topK != batch {
		return zero, ErrInvalidArgument
	}
	params.topK, params.offset, params.snapshotBatch = int(limit), offset, batch
	if len(params.group) > 0 || params.metric == "BM25" {
		return zero, ErrUnsupported
	}
	// Only range and exact Sparse drop=0 can affect this execution route.
	for key := range params.algorithm {
		if key != "radius" && key != "range_filter" && key != "drop_ratio_search" {
			return zero, fmt.Errorf("%w: exact search iterator parameter %s", ErrUnsupported, key)
		}
	}
	request = proto.Clone(request).(*milvuspb.SearchRequest)
	request.PartitionNames = partitions
	return searchIteratorParameters{request: request, search: params, group: group}, nil
}

func searchIteratorSQL(relation string, fields []*entity.Field, vectorName, primaryName, filter, score, metric string, args []any, limit, offset int) (string, []any, error) {
	if len(fields) == 0 || !validFieldReference(vectorName) || !validFieldReference(primaryName) || !fixedIteratorLimit(int64(limit)) || offset < 0 {
		return "", nil, ErrInvalidArgument
	}
	higher, err := validateSearchRange(searchRangeSpec{metric: metric})
	if err != nil {
		return "", nil, err
	}
	direction := "ASC"
	if higher {
		direction = "DESC"
	}
	pk := pq.QuoteIdentifier(primaryName)
	source := `SELECT *,` + score + ` AS "_og_score" FROM ` + relation + ` WHERE NOT "_og_deleted" AND ` + pq.QuoteIdentifier(vectorName) + ` IS NOT NULL AND (` + filter + `)`
	ranked := `SELECT *,ROW_NUMBER() OVER (PARTITION BY ` + pk + ` ORDER BY "_og_score" ` + direction + `,"_og_row_id" ASC) AS "_og_key_rank" FROM (` + source + `) AS "_og_iterator_source"`
	bound := append(append([]any(nil), args...), limit)
	query := `SELECT ` + textProjection(fields) + `,pg_catalog.encode(pg_catalog.float8send("_og_score"::pg_catalog.float8),'hex') FROM (` + ranked + `) AS "_og_iterator_keys" WHERE "_og_key_rank"=1 ORDER BY "_og_iterator_keys"."_og_score" ` + direction + `,"_og_iterator_keys".` + pk + ` ASC LIMIT $` + strconv.Itoa(len(bound))
	if offset > 0 {
		bound = append(bound, offset)
		query += fmt.Sprintf(" OFFSET $%d", len(bound))
	}
	return query, bound, nil
}

// SearchIterator validates scope and captures exact results for one vector
// before returning. The option must specify a limit from 1 through 16384.
func (c *Client) SearchIterator(ctx context.Context, option SearchIteratorOption, callOptions ...grpc.CallOption) (SearchIterator, error) {
	if err := noCallOptions(callOptions); err != nil {
		return nil, err
	}
	params, err := parseSearchIteratorOption(option)
	if err != nil {
		return nil, err
	}
	snapshot := &fixedResultIterator{client: c}
	err = c.transaction(ctx, "SearchIterator", true, func(tx *sql.Tx) error {
		var err error
		snapshot.pages, err = c.searchRequestTx(ctx, tx, params.request, params.search, params.group, false)
		return err
	})
	if err != nil {
		return nil, err
	}
	return snapshot, nil
}

func searchVectorSnapshot(ctx context.Context, tx *sql.Tx, relation, vectorName, metric string, fields []*entity.Field, filter string, filterArgs []any, vector searchVectorInput, params searchParameters, rangeSpec searchRangeSpec) ([]ResultSet, error) {
	args := append(append([]any(nil), filterArgs...), vector.text)
	parameter := fmt.Sprintf("$%d", len(args)) + vector.cast
	score, _, err := vectorDistanceExpressions(metric, pq.QuoteIdentifier(vectorName), parameter, vector.text, false)
	if err != nil {
		return nil, err
	}
	rangeFilter, rangeArgs, err := searchRangePredicate(rangeSpec, score, len(args)+1)
	if err != nil {
		return nil, err
	}
	filter = "(" + filter + ") AND (" + rangeFilter + ")"
	args = append(args, rangeArgs...)
	query, args, err := searchIteratorSQL(relation, fields, vectorName, fieldColumn(fields[0]), filter, score, metric, args, params.topK, params.offset)
	if err != nil {
		return nil, err
	}
	rows, err := tx.QueryContext(ctx, query, args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	scored, err := scanScoredRows(rows, fields, &iteratorSnapshotBudget{remaining: iteratorSnapshotMaxBytes})
	if err != nil {
		return nil, err
	}
	return searchIteratorPages(fields, scored, params.snapshotBatch)
}

func searchIteratorPages(fields []*entity.Field, rows []scoredRow, batch int) ([]ResultSet, error) {
	var pages []ResultSet
	for start := 0; start < len(rows); start += batch {
		end := min(start+batch, len(rows))
		page, err := scoredResult(fields, rows[start:end])
		if err != nil {
			return nil, err
		}
		pages = append(pages, page)
	}
	return pages, nil
}
