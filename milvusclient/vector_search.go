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

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus/client/v3/entity"
)

func searchVectorParameter(field *entity.Field, kind commonpb.PlaceholderType, raw []byte) (string, string, error) {
	if field == nil {
		return "", "", ErrInvalidArgument
	}
	if field.DataType == entity.FieldTypeSparseVector {
		capacity, err := field.GetDim()
		if err != nil || kind != commonpb.PlaceholderType_SparseFloatVector {
			return "", "", fmt.Errorf("%w: sparse search placeholder", ErrInvalidArgument)
		}
		text, err := sparseVectorText(raw, int(capacity))
		return text, "::pg_catalog.sparsevec", err
	}
	if field.DataType == entity.FieldTypeBinaryVector {
		dim, err := field.GetDim()
		if err != nil || kind != commonpb.PlaceholderType_BinaryVector {
			return "", "", fmt.Errorf("%w: binary search placeholder", ErrInvalidArgument)
		}
		text, err := binaryVectorText(raw, int(dim))
		return text, fmt.Sprintf("::pg_catalog.bit(%d)", dim), err
	}
	values, err := decodeDenseSearchVector(field, kind, raw)
	if err != nil {
		return "", "", err
	}
	dim, _ := field.GetDim()
	text, err := vectorText(values, int(dim))
	return text, "::pg_catalog.vector", err
}
