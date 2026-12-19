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

	"google.golang.org/grpc"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/reflect/protoreflect"

	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
	"github.com/milvus-io/milvus/client/v3/entity"
)

// 只隔离官方请求构造阶段，不捕获后续 SQL 或事务运行错误。
// 不调整调用者列；含空值的 Sparse 结果重用前仍须由调用者显式 compact。
func buildInsertRequest(option InsertOption, collection *entity.Collection) (*milvuspb.InsertRequest, error) {
	return buildWriteRequest(option.InsertRequest, collection)
}
func buildUpsertRequest(option UpsertOption, collection *entity.Collection) (*milvuspb.UpsertRequest, error) {
	return buildWriteRequest(option.UpsertRequest, collection)
}
func buildWriteRequest[T any](build func(*entity.Collection) (*T, error), collection *entity.Collection) (request *T, err error) {
	returned := false
	defer func() {
		if !returned {
			_ = recover()
			request = nil
			// panic 内容可能包含凭证或业务数据，固定描述不拼接原始值。
			err = fmt.Errorf("%w: request construction failed; nullable Sparse inputs must call CompactNullableValues before reuse", ErrInvalidArgument)
		}
	}()
	request, err = build(collection)
	returned = true
	return request, err
}

// checkedRequest preserves the plain Request boundary without adding panic recovery.
func checkedRequest[T proto.Message](option interface{ Request() T }, callOptions []grpc.CallOption, fields ...protoreflect.Name) (T, error) {
	var zero T
	if err := noCallOptions(callOptions); err != nil {
		return zero, err
	}
	if isNil(option) {
		return zero, ErrInvalidArgument
	}
	request := option.Request()
	if err := onlyFields(request, fields...); err != nil {
		return zero, err
	}
	return request, nil
}
