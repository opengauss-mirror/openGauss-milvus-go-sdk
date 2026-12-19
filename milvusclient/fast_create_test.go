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
	"reflect"
	"strings"
	"testing"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/index"
)

type fastCreateTestIndex struct{ request *milvuspb.CreateIndexRequest }

func (o *fastCreateTestIndex) Request() *milvuspb.CreateIndexRequest { return o.request }

func TestFastCreateIndexPreparationDefaultsOnlyInFastContext(t *testing.T) {
	option := SimpleCreateCollectionOptions("items", 3).WithMetricType(entity.IP)
	indexes, err := prepareCollectionIndexes("items", true, option.Indexes())
	require.Falsef(t, err != nil || len(indexes) != 1, "%v %v", indexes, err)
	require.Falsef(t, indexes[0].name != "vector" || indexes[0].field != "vector" || !reflect.DeepEqual(indexes[0].params, map[string]string{"index_type": "AUTOINDEX", "metric_type": "COSINE"}), "%v %v", "empty fast KV resolution changed", indexes)
	require.Falsef(t, len(option.Indexes()[0].Request().ExtraParams) != 0, "%v", "preparation mutated caller request")
	if _, err = prepareCollectionIndexes("items", false, option.Indexes()); !errors.Is(err, ErrUnsupported) {
		t.Fatal("custom schema inferred an empty index", err)
	}
	explicit := NewCreateIndexOption("items", "vector", index.NewHNSWIndex(entity.IP, 8, 32)).WithIndexName("explicit")
	indexes, err = prepareCollectionIndexes("items", true, []CreateIndexOption{explicit})
	require.Falsef(t, err != nil || indexes[0].params["metric_type"] != "IP" || indexes[0].params["index_type"] != "HNSW" || indexes[0].name != "explicit", "%v %v %v", "fast defaults overrode an explicit index", indexes, err)
	indexes, err = prepareCollectionIndexes("items", true, make([]CreateIndexOption, 0))
	require.Falsef(t, err != nil || len(indexes) != 0, "%v %v %v", "explicit empty list gained a default", indexes, err)
}

func TestFastCreateIndexPreparationRejectsMalformedRequests(t *testing.T) {
	valid := func() *milvuspb.CreateIndexRequest {
		return NewCreateIndexOption("items", "vector", index.NewFlatIndex(entity.L2)).Request()
	}
	var typedNil *fastCreateTestIndex
	cases := []struct {
		name    string
		options []CreateIndexOption
		want    error
	}{
		{"nil option", []CreateIndexOption{nil}, ErrInvalidArgument},
		{"typed nil option", []CreateIndexOption{typedNil}, ErrInvalidArgument},
		{"nil request", []CreateIndexOption{&fastCreateTestIndex{}}, ErrInvalidArgument},
		{"nil official index", []CreateIndexOption{NewCreateIndexOption("items", "vector", nil)}, ErrInvalidArgument},
	}
	mutations := []struct {
		name   string
		change func(*milvuspb.CreateIndexRequest)
		want   error
	}{
		{"other collection", func(r *milvuspb.CreateIndexRequest) { r.CollectionName = "other" }, ErrInvalidArgument},
		{"invalid field", func(r *milvuspb.CreateIndexRequest) { r.FieldName = "bad.field" }, ErrInvalidArgument},
		{"invalid name", func(r *milvuspb.CreateIndexRequest) { r.IndexName = "bad.name" }, ErrInvalidArgument},
		{"nil kv", func(r *milvuspb.CreateIndexRequest) { r.ExtraParams = append(r.ExtraParams, nil) }, ErrInvalidArgument},
		{"duplicate kv", func(r *milvuspb.CreateIndexRequest) {
			r.ExtraParams = append(r.ExtraParams, &commonpb.KeyValuePair{Key: "metric_type", Value: "IP"})
		}, ErrInvalidArgument},
		{"unknown protobuf", func(r *milvuspb.CreateIndexRequest) { r.ProtoReflect().SetUnknown([]byte{0xa0, 0x06, 1}) }, ErrUnsupported},
		{"unknown nested", func(r *milvuspb.CreateIndexRequest) {
			r.ExtraParams[0].ProtoReflect().SetUnknown([]byte{0xa0, 0x06, 1})
		}, ErrUnsupported},
		{"database", func(r *milvuspb.CreateIndexRequest) { r.DbName = "other" }, ErrUnsupported},
	}
	for _, mutation := range mutations {
		req := valid()
		mutation.change(req)
		cases = append(cases, struct {
			name    string
			options []CreateIndexOption
			want    error
		}{mutation.name, []CreateIndexOption{&fastCreateTestIndex{req}}, mutation.want})
	}
	first, duplicateField, duplicateName := valid(), valid(), valid()
	first.IndexName, duplicateField.IndexName = "first", "second"
	duplicateName.FieldName, duplicateName.IndexName = "other_vector", "first"
	cases = append(cases,
		struct {
			name    string
			options []CreateIndexOption
			want    error
		}{"duplicate field", []CreateIndexOption{&fastCreateTestIndex{first}, &fastCreateTestIndex{duplicateField}}, ErrInvalidArgument},
		struct {
			name    string
			options []CreateIndexOption
			want    error
		}{"duplicate name", []CreateIndexOption{&fastCreateTestIndex{first}, &fastCreateTestIndex{duplicateName}}, ErrInvalidArgument})
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			indexes, err := prepareCollectionIndexes("items", false, tc.options)
			if !errors.Is(err, tc.want) || len(indexes) != 0 {
				t.Fatal(indexes, err, tc.want)
			}
		})
	}
}

type fastCreatePanicIndex struct{}

func (fastCreatePanicIndex) Request() *milvuspb.CreateIndexRequest { panic("private-request-value") }

func TestFastCreateIndexPreparationConstructionPanicIsControlled(t *testing.T) {
	_, err := prepareCollectionIndexes("items", false, []CreateIndexOption{fastCreatePanicIndex{}})
	require.Falsef(t, !errors.Is(err, ErrInvalidArgument) || strings.Contains(err.Error(), "private-request-value"), "%v %v", "request-construction panic was not safely contained", err)
}
