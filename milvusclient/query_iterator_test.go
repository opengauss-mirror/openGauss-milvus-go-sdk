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
	"reflect"
	"strings"
	"testing"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
	"github.com/milvus-io/milvus/client/v3/entity"
	"google.golang.org/grpc"
)

type rawQueryIteratorOption struct {
	request *milvuspb.QueryRequest
	batch   int
	limit   int64
	err     error
}

func (o *rawQueryIteratorOption) Request() (*milvuspb.QueryRequest, error) { return o.request, o.err }
func (o *rawQueryIteratorOption) BatchSize() int                           { return o.batch }
func (o *rawQueryIteratorOption) Limit() int64                             { return o.limit }
func (o *rawQueryIteratorOption) ValidateParams() error                    { return nil }

func TestQueryIteratorParseOfficialOptionAndFreezeInput(t *testing.T) {
	option := NewQueryIteratorOption("items").WithBatchSize(2).WithIteratorLimit(5).
		WithPartitions("p1").WithFilter("id >= 2").WithOutputFields("label")
	params, err := parseQueryIteratorOption(option)
	require.Falsef(t, err != nil || params.batch != 2 || params.limit != 5 || params.request.Expr != "id >= 2" || !reflect.DeepEqual(params.request.PartitionNames, []string{"p1"}), "%v %v", params, err)
	option.WithBatchSize(7).WithIteratorLimit(1).WithPartitions("p2").WithFilter("id < 0").WithOutputFields("vector")
	require.Falsef(t, params.batch != 2 || params.limit != 5 || params.request.Expr != "id >= 2" || params.request.OutputFields[0] != "label" || params.request.PartitionNames[0] != "p1", "%v %v", "iterator retained mutable caller option", params)
	defaults, err := parseQueryIteratorOption(NewQueryIteratorOption("items"))
	require.Falsef(t, err != nil || defaults.batch != 1000 || defaults.limit != -1, "%v %v", defaults, err)
	for _, limit := range []int64{1, 16384} {
		params, err := parseQueryIteratorOption(NewQueryIteratorOption("items").WithIteratorLimit(limit))
		require.Falsef(t, err != nil || params.limit != limit, "%v %v", params, err)
	}
	normalized, err := parseQueryIteratorOption(NewQueryIteratorOption("items").WithIteratorLimit(-9))
	require.Falsef(t, err != nil || normalized.limit != -1, "%v %v", normalized, err)
}

func TestQueryIteratorRejectsMalformedOrSnapshotRequests(t *testing.T) {
	var typedNil *rawQueryIteratorOption
	if _, err := parseQueryIteratorOption(typedNil); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
	for _, option := range []QueryIteratorOption{nil, NewQueryIteratorOption("items").WithBatchSize(0), NewQueryIteratorOption("items").WithBatchSize(16385)} {
		if _, err := parseQueryIteratorOption(option); !errors.Is(err, ErrInvalidArgument) {
			t.Fatal(err)
		}
	}
	tests := []struct {
		name   string
		change func(*rawQueryIteratorOption)
		want   error
	}{
		{"nil request", func(o *rawQueryIteratorOption) { o.request = nil }, ErrInvalidArgument},
		{"request error", func(o *rawQueryIteratorOption) { o.err = errors.New("request error") }, ErrInvalidArgument},
		{"bad name", func(o *rawQueryIteratorOption) { o.request.CollectionName = "bad.name" }, ErrInvalidArgument},
		{"zero limit", func(o *rawQueryIteratorOption) { o.limit = 0 }, ErrInvalidArgument},
		{"oversized limit", func(o *rawQueryIteratorOption) { o.limit = 16385 }, ErrInvalidArgument},
		{"raw negative limit", func(o *rawQueryIteratorOption) { o.limit = -2 }, ErrInvalidArgument},
		{"namespace", func(o *rawQueryIteratorOption) { s := ""; o.request.Namespace = &s }, ErrUnsupported},
		{"database", func(o *rawQueryIteratorOption) { o.request.DbName = "other" }, ErrUnsupported},
		{"travel timestamp", func(o *rawQueryIteratorOption) { o.request.TravelTimestamp = 123 }, ErrUnsupported},
		{"guarantee timestamp", func(o *rawQueryIteratorOption) { o.request.GuaranteeTimestamp = 123 }, ErrUnsupported},
		{"session timestamp", func(o *rawQueryIteratorOption) {
			o.request.QueryParams = append(o.request.QueryParams, &commonpb.KeyValuePair{Key: "iterator_session_ts", Value: "123"})
		}, ErrUnsupported},
		{"limit in query", func(o *rawQueryIteratorOption) {
			o.request.QueryParams = append(o.request.QueryParams, &commonpb.KeyValuePair{Key: "limit", Value: "2"})
		}, ErrUnsupported},
		{"offset", func(o *rawQueryIteratorOption) {
			o.request.QueryParams = append(o.request.QueryParams, &commonpb.KeyValuePair{Key: "offset", Value: "1"})
		}, ErrUnsupported},
		{"unknown proto", func(o *rawQueryIteratorOption) { o.request.ProtoReflect().SetUnknown([]byte{0xa0, 0x06, 1}) }, ErrUnsupported},
		{"unknown kv", func(o *rawQueryIteratorOption) {
			o.request.QueryParams[0].ProtoReflect().SetUnknown([]byte{0xa0, 0x06, 1})
		}, ErrUnsupported},
		{"nil kv", func(o *rawQueryIteratorOption) { o.request.QueryParams = append(o.request.QueryParams, nil) }, ErrInvalidArgument},
		{"duplicate flag", func(o *rawQueryIteratorOption) {
			o.request.QueryParams = append(o.request.QueryParams, &commonpb.KeyValuePair{Key: "iterator", Value: "true"})
		}, ErrInvalidArgument},
		{"disabled iterator", func(o *rawQueryIteratorOption) {
			o.request.QueryParams = []*commonpb.KeyValuePair{{Key: "iterator", Value: "false"}}
		}, ErrUnsupported},
		{"malformed flag", func(o *rawQueryIteratorOption) {
			o.request.QueryParams = []*commonpb.KeyValuePair{{Key: "iterator", Value: "yes"}}
		}, ErrInvalidArgument},
		{"unknown consistency", func(o *rawQueryIteratorOption) { o.request.ConsistencyLevel = commonpb.ConsistencyLevel(999) }, ErrUnsupported},
		{"unknown partition", func(o *rawQueryIteratorOption) { o.request.PartitionNames = []string{"bad.name"} }, ErrInvalidArgument},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			req, _ := NewQueryIteratorOption("items").Request()
			option := &rawQueryIteratorOption{request: req, batch: 2, limit: -1}
			test.change(option)
			if _, err := parseQueryIteratorOption(option); !errors.Is(err, test.want) {
				t.Fatal(err, test.want)
			}
		})
	}
}

func queryIteratorTestSchema(kind entity.FieldType) *entity.Schema {
	return entity.NewSchema().WithName("items").
		WithField(entity.NewField().WithName("id").WithIsPrimaryKey(true).WithDataType(kind)).
		WithField(entity.NewField().WithName("label").WithDataType(entity.FieldTypeVarChar).WithMaxLength(32))
}

func TestQueryIteratorProjectionAddsPKWithoutChangingCaller(t *testing.T) {
	schema := queryIteratorTestSchema(entity.FieldTypeInt64)
	names := []string{"label"}
	fields, err := queryIteratorFields(schema, names)
	require.Falsef(t, err != nil || len(fields) != 2 || fields[0].Name != "label" || fields[1].Name != "id" || !reflect.DeepEqual(names, []string{"label"}), "%v %v %v", fields, names, err)
	for _, requested := range [][]string{nil, {"*"}, {"label", "id", "id"}} {
		fields, err = queryIteratorFields(schema, requested)
		require.NoError(t, err)
		count := 0
		for _, f := range fields {
			if f.Name == "id" {
				count++
			}
		}
		require.Falsef(t, count != 1, "%v %v", "PK omitted or duplicated", fields)
	}
	if _, err = queryIteratorFields(schema, []string{"count(*)"}); !errors.Is(err, ErrUnsupported) {
		t.Fatal(err)
	}
}

func TestQueryIteratorPrimaryKeyTypes(t *testing.T) {
	for _, kind := range []entity.FieldType{entity.FieldTypeInt64, entity.FieldTypeVarChar} {
		pk := entity.NewField().WithName("id").WithDataType(kind)
		for _, value := range []any{int64(2), "2", int(2), nil} {
			want := kind == entity.FieldTypeInt64 && reflect.TypeOf(value) == reflect.TypeOf(int64(0)) || kind == entity.FieldTypeVarChar && reflect.TypeOf(value) == reflect.TypeOf("")
			require.Equal(t, want, queryIteratorPKValue(pk, value))
		}
	}
	require.False(t, queryIteratorPKValue(nil, int64(2)))
	require.False(t, queryIteratorPKValue(entity.NewField().WithDataType(entity.FieldTypeBool), true))
}

func TestQueryIteratorClosedAndCallOptions(t *testing.T) {
	c := &Client{closing: true}
	if _, err := c.QueryIterator(context.Background(), NewQueryIteratorOption("items")); !errors.Is(err, ErrClosed) {
		t.Fatal(err)
	}
	if _, err := c.QueryIterator(context.Background(), NewQueryIteratorOption("items"), grpc.WaitForReady(true)); !errors.Is(err, ErrUnsupported) {
		t.Fatal(err)
	}
}

type panicQueryIteratorOption struct{ *rawQueryIteratorOption }

func (panicQueryIteratorOption) Request() (*milvuspb.QueryRequest, error) {
	panic("private-request-value")
}

func TestQueryIteratorRequestConstructionPanicIsControlled(t *testing.T) {
	option := panicQueryIteratorOption{&rawQueryIteratorOption{batch: 2, limit: -1}}
	_, err := parseQueryIteratorOption(option)
	require.Falsef(t, !errors.Is(err, ErrInvalidArgument) || strings.Contains(err.Error(), "private-request-value"), "%v %v", "request panic escaped or disclosed its value", err)
}
