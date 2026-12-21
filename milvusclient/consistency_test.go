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
	"errors"
	"github.com/stretchr/testify/require"
	"testing"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
	"github.com/milvus-io/milvus/client/v3/entity"
)

type consistencyQueryOption struct{ request *milvuspb.QueryRequest }

func (o consistencyQueryOption) Request() (*milvuspb.QueryRequest, error) { return o.request, nil }

type consistencySearchOption struct{ request *milvuspb.SearchRequest }

func (o consistencySearchOption) Request() (*milvuspb.SearchRequest, error) { return o.request, nil }

func TestCreateAndReadAdmitAllSupportedConsistencyLevels(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	c := new(Client)
	schema := entity.NewSchema().WithName("items").
		WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).
		WithField(entity.NewField().WithName("vector").WithDataType(entity.FieldTypeFloatVector).WithDim(2))
	for _, level := range []entity.ConsistencyLevel{entity.ClStrong, entity.ClBounded, entity.ClSession, entity.ClEventually} {
		if err := c.CreateCollection(ctx, NewCreateCollectionOption("items", schema).WithConsistencyLevel(level)); !errors.Is(err, context.Canceled) {
			t.Errorf("create level %v: %v", level, err)
		}
		if _, err := c.Query(ctx, NewQueryOption("items").WithConsistencyLevel(level)); !errors.Is(err, context.Canceled) {
			t.Errorf("query level %v: %v", level, err)
		}
		option := NewSearchOption("items", 1, []entity.Vector{entity.FloatVector{1, 0}}).
			WithANNSField("vector").WithConsistencyLevel(level)
		if _, err := c.Search(ctx, option); !errors.Is(err, context.Canceled) {
			t.Errorf("search level %v: %v", level, err)
		}
	}
}

func TestReadRejectsUnsupportedConsistencyAndTimestampsWithDefaultFlag(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	c := new(Client)
	for _, test := range []struct {
		level     commonpb.ConsistencyLevel
		timestamp uint64
	}{
		{level: commonpb.ConsistencyLevel_Customized},
		{level: commonpb.ConsistencyLevel(99)},
		{level: commonpb.ConsistencyLevel_Bounded, timestamp: 1},
	} {
		query, err := NewQueryOption("items").Request()
		require.NoError(t, err)
		search, err := NewSearchOption("items", 1, []entity.Vector{entity.FloatVector{1, 0}}).
			WithANNSField("vector").Request()
		require.NoError(t, err)
		query.UseDefaultConsistency = true
		query.ConsistencyLevel = test.level
		query.GuaranteeTimestamp = test.timestamp
		search.UseDefaultConsistency = true
		search.ConsistencyLevel = test.level
		search.GuaranteeTimestamp = test.timestamp
		if _, err := c.Query(ctx, consistencyQueryOption{query}); !errors.Is(err, ErrUnsupported) {
			t.Errorf("query level %v timestamp %d: %v", test.level, test.timestamp, err)
		}
		if _, err := c.Search(ctx, consistencySearchOption{search}); !errors.Is(err, ErrUnsupported) {
			t.Errorf("search level %v timestamp %d: %v", test.level, test.timestamp, err)
		}
	}
}
