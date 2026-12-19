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

	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
	"github.com/milvus-io/milvus/client/v3/entity"
	"google.golang.org/grpc"
	"google.golang.org/protobuf/proto"
)

// HybridSearch executes every route and the final projection in one read
// transaction. No route re-enters a public method or borrows another connection.
func (c *Client) HybridSearch(ctx context.Context, option HybridSearchOption, callOptions ...grpc.CallOption) ([]ResultSet, error) {
	if err := noCallOptions(callOptions); err != nil {
		return nil, err
	}
	params, err := parseHybridOption(option)
	if err != nil {
		return nil, err
	}
	var results []ResultSet
	err = c.withCollection(ctx, "HybridSearch", true, params.request.CollectionName, false, func(tx *sql.Tx, record *collectionRecord) error {
		var err error
		if err = c.lockCollectionTable(ctx, tx, record.physical, "ACCESS SHARE"); err != nil {
			return err
		}
		partitions, err := c.partitionsForRead(ctx, tx, record, params.request.PartitionNames)
		if err != nil {
			return err
		}
		var fields []*entity.Field
		if len(params.request.OutputFields) > 0 {
			fields, err = projection(record.collection.Schema, params.request.OutputFields)
			if err != nil {
				return err
			}
		}
		prepared := make([]*preparedSearch, len(params.children))
		for route, child := range params.children {
			execution := proto.Clone(child.request).(*milvuspb.SearchRequest)
			execution.OutputFields = nil
			prepared[route], err = c.prepareSearchTx(ctx, tx, record, partitions, execution, child.search, child.group)
			if err != nil {
				return err
			}
		}
		routes := make([][]ResultSet, len(prepared))
		metrics := make([]string, len(prepared))
		for route, plan := range prepared {
			routes[route], err = c.executeSearchTx(ctx, tx, plan, true)
			if err != nil {
				return err
			}
			metrics[route] = plan.metric
			if int64(len(routes[route])) != params.nq {
				return fmt.Errorf("%w: hybrid route query count", ErrConflict)
			}
		}
		local := make([]ResultSet, int(params.nq))
		pk := record.collection.Schema.PKField()
		for query := range local {
			candidates := make([][]hybridRankCandidate, len(routes))
			for route := range routes {
				page := routes[route][query]
				if page.Err != nil || page.IDs == nil || page.IDs.Len() != page.ResultCount || len(page.Scores) != page.ResultCount {
					return fmt.Errorf("%w: hybrid route result shape", ErrConflict)
				}
				candidates[route] = make([]hybridRankCandidate, page.ResultCount)
				for row := range candidates[route] {
					id, err := page.IDs.Get(row)
					if err != nil {
						return err
					}
					candidates[route][row] = hybridRankCandidate{PK: id, Score: page.Scores[row]}
				}
			}
			hits, err := fuseHybridCandidates(candidates, metrics, pk.DataType, params.rank)
			if err != nil {
				return err
			}
			local[query], err = c.hydrateHybridTx(ctx, tx, record, partitions, fields, hits)
			if err != nil {
				return err
			}
		}
		results = local
		return nil
	})
	if err != nil {
		return nil, err
	}
	return results, nil
}
