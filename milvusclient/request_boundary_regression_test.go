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

package milvusclient_test

import (
	"context"
	"errors"
	"github.com/stretchr/testify/require"
	"testing"

	sdk "gitcode.com/opengauss/openGauss-milvus-go-sdk/milvusclient"
	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
	"google.golang.org/grpc"
)

var _ interface {
	GetServerVersion(context.Context, sdk.GetServerVersionOption, ...grpc.CallOption) (string, error)
	GetCollectionStats(context.Context, sdk.GetCollectionOption) (map[string]string, error)
	LoadCollection(context.Context, sdk.LoadCollectionOption, ...grpc.CallOption) (sdk.LoadTask, error)
	LoadPartitions(context.Context, sdk.LoadPartitionsOption, ...grpc.CallOption) (sdk.LoadTask, error)
	RefreshLoad(context.Context, sdk.RefreshLoadOption, ...grpc.CallOption) (sdk.LoadTask, error)
} = (*sdk.Client)(nil)

func requireRequestBoundaryInvalidArgument(t *testing.T, call func() error) {
	t.Helper()
	defer func() {
		if p := recover(); p != nil {
			t.Fatalf("public request boundary panicked instead of returning ErrInvalidArgument: %v", p)
		}
	}()
	if err := call(); !errors.Is(err, sdk.ErrInvalidArgument) {
		t.Fatalf("want ErrInvalidArgument before database access, got %v", err)
	}
}

func TestPublicCreateCollectionRejectsNilFunctionBeforeDatabase(t *testing.T) {
	// No pool or client constructor. If validation unexpectedly passes, the
	// canceled context stops transaction entry before any database access.
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	client := new(sdk.Client)
	schema := entity.NewSchema().WithName("request_nil_function").WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).WithField(entity.NewField().WithName("vec").WithDataType(entity.FieldTypeFloatVector).WithDim(2)).WithFunction(nil)
	requireRequestBoundaryInvalidArgument(t, func() error {
		return client.CreateCollection(ctx, sdk.NewCreateCollectionOption("request_nil_function", schema))
	})
}

func TestPublicSearchRejectsTypedNilTextBeforeDatabase(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	client := new(sdk.Client)
	var text *entity.Text
	option := sdk.NewSearchOption("request_typednil_text", 1, []entity.Vector{text}).WithANNSField("vec")
	requireRequestBoundaryInvalidArgument(t, func() error { _, err := client.Search(ctx, option); return err })
}

type customListIndexOption struct {
	sdk.ListIndexOption
	request *milvuspb.DescribeIndexRequest
}

func (opt customListIndexOption) Request() *milvuspb.DescribeIndexRequest {
	return opt.request
}

func TestListIndexesRejectsUnsupportedRequestFields(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	client := new(sdk.Client)
	option := sdk.NewListIndexOption("collection").WithFieldName("vector")

	indexName := option.Request()
	indexName.IndexName = "vector_idx"
	unknown := option.Request()
	unknown.ProtoReflect().SetUnknown([]byte{0x98, 0x06, 0x01})
	for _, request := range []*milvuspb.DescribeIndexRequest{indexName, unknown} {
		_, err := client.ListIndexes(ctx, customListIndexOption{ListIndexOption: option, request: request})
		require.Falsef(t, !errors.Is(err, sdk.ErrUnsupported), "unsupported request accepted: %v", err)
	}
}

type customQueryOption struct{ request *milvuspb.QueryRequest }

func (opt customQueryOption) Request() (*milvuspb.QueryRequest, error) { return opt.request, nil }

func TestQueryRequestRejectsNilParameterAndMixedCount(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	client := new(sdk.Client)
	for _, request := range []*milvuspb.QueryRequest{
		{QueryParams: []*commonpb.KeyValuePair{nil}},
		{OutputFields: []string{"count(*)", "id"}},
		{OutputFields: []string{"*", "count(*)"}},
		{OutputFields: []string{"count(*)", "count(*)"}},
	} {
		requireRequestBoundaryInvalidArgument(t, func() error {
			_, err := client.Get(ctx, customQueryOption{request})
			return err
		})
	}
	unknown := &commonpb.KeyValuePair{Key: "limit", Value: "1"}
	unknown.ProtoReflect().SetUnknown([]byte{0x18, 0x01})
	if _, err := client.Query(ctx, customQueryOption{&milvuspb.QueryRequest{QueryParams: []*commonpb.KeyValuePair{unknown}}}); !errors.Is(err, sdk.ErrUnsupported) {
		t.Fatalf("unexpected nested field accepted: %v", err)
	}
}

func TestQueryOptionIDsDoNotMutateCallerValues(t *testing.T) {
	values := []string{`a"b`, `c\d`}
	ids := column.NewColumnVarChar("id", values)
	first, err := sdk.NewQueryOption("collection").WithIDs(ids).Request()
	require.NoError(t, err)
	second, err := sdk.NewQueryOption("collection").WithIDs(ids).Request()
	require.NoError(t, err)
	if values[0] != `a"b` || values[1] != `c\d` || first.Expr != second.Expr {
		t.Fatalf("reusing ID column changed values or request: %q, %q, %q", values, first.Expr, second.Expr)
	}
}
