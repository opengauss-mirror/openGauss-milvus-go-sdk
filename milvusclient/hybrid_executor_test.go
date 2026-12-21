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
	"testing"

	"github.com/milvus-io/milvus/client/v3/entity"
	"google.golang.org/grpc"
)

func TestHybridSearchRejectsBeforeDatabaseAccess(t *testing.T) {
	c := &Client{}
	if result, err := c.HybridSearch(context.Background(), nil); !errors.Is(err, ErrInvalidArgument) || result != nil {
		t.Fatal(result, err)
	}
	option := NewHybridSearchOption("items", 3, NewAnnRequest("a", 4, entity.FloatVector{1, 0}))
	if result, err := c.HybridSearch(context.Background(), option, grpc.EmptyCallOption{}); !errors.Is(err, ErrUnsupported) || result != nil {
		t.Fatal(result, err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if result, err := c.HybridSearch(ctx, option); !errors.Is(err, context.Canceled) || result != nil {
		t.Fatal(result, err)
	}
	closed := &Client{closing: true}
	if result, err := closed.HybridSearch(context.Background(), option); !errors.Is(err, ErrClosed) || result != nil {
		t.Fatal(result, err)
	}
}
