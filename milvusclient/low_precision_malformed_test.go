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
	"testing"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/client/v3/entity"
)

func TestLowPrecisionTypedNilFieldOneofReturnsError(t *testing.T) {
	for _, kind := range []entity.FieldType{entity.FieldTypeFloat16Vector, entity.FieldTypeBFloat16Vector} {
		t.Run(kind.String(), func(t *testing.T) {
			field := entity.NewField().WithName("v").WithDataType(kind).WithDim(1)
			fd := &schemapb.FieldData{Type: schemapb.DataType(kind), FieldName: "v", Field: (*schemapb.FieldData_Vectors)(nil)}
			defer func() {
				if p := recover(); p != nil {
					t.Fatalf("malformed vector field panicked: %v", p)
				}
			}()
			if err := validateLowPrecisionFieldData(field, fd, 1); !errors.Is(err, ErrInvalidArgument) {
				t.Fatal(err)
			}
		})
	}
}
