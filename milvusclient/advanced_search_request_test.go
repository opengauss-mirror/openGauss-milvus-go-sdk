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
	"github.com/milvus-io/milvus/client/v3/entity"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
	"github.com/stretchr/testify/require"
	"testing"
)

func TestAdvancedSearchRequestAcceptsOfficialGroupOptions(t *testing.T) {
	req, err := official.NewSearchOption("items", 2, []entity.Vector{entity.FloatVector{0, 0}}).WithANNSField("v").WithGroupByField("category").WithGroupSize(1).WithStrictGroupSize(true).Request()
	require.NoError(t, err)
	if _, err = searchParams(req); err != nil {
		t.Fatal(err)
	}
}
