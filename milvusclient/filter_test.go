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
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/stretchr/testify/require"
	"testing"
)

func TestMalformedTemplatePayloadsAreRejected(t *testing.T) {
	long := &schemapb.LongArray{Data: []int64{1}}
	long.ProtoReflect().SetUnknown([]byte{0x10, 0x01})
	for _, value := range []*schemapb.TemplateValue{
		{Val: (*schemapb.TemplateValue_Int64Val)(nil)},
		{Val: &schemapb.TemplateValue_ArrayVal{ArrayVal: &schemapb.TemplateArrayValue{Data: (*schemapb.TemplateArrayValue_LongData)(nil)}}},
		{Val: &schemapb.TemplateValue_ArrayVal{ArrayVal: &schemapb.TemplateArrayValue{Data: &schemapb.TemplateArrayValue_LongData{LongData: long}}}},
	} {
		_, _, err := compileFilter(scalarSchema(), "id in {x}", map[string]*schemapb.TemplateValue{"x": value})
		require.Falsef(t, !errors.Is(err, ErrInvalidArgument) && !errors.Is(err, ErrUnsupported), "%v", err)
	}
}
