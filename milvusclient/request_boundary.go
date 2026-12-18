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
	"google.golang.org/grpc"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/reflect/protoreflect"
)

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
