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
	"database/sql"
	"errors"
	"github.com/stretchr/testify/require"
	"io"
	"testing"

	official "github.com/milvus-io/milvus/client/v3/milvusclient"
)

func TestIteratorSnapshotBudgetAndClose(t *testing.T) {
	budget := iteratorSnapshotBudget{remaining: 256}
	require.NoError(t, budget.reserve([]sql.NullString{{String: "four", Valid: true}, {}}))
	if err := budget.reserve([]sql.NullString{{String: string(make([]byte, 256)), Valid: true}}); !errors.Is(err, ErrUnsupported) {
		t.Fatal(err)
	}
	it := &fixedResultIterator{client: new(Client), pages: []ResultSet{{ResultSet: official.ResultSet{ResultCount: 1}}, {ResultSet: official.ResultSet{ResultCount: 2}}}}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := it.Next(ctx); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	it.client.closing = true
	if _, err := it.Next(context.Background()); !errors.Is(err, ErrClosed) {
		t.Fatal(err)
	}
	it.client.closing = false
	page, err := it.Next(context.Background())
	require.Falsef(t, err != nil || page.Len() != 1, "%v %v", page, err)
	// Delivering or changing one page must not consume or alter the next page.
	page.ResultCount = 99
	page, err = it.Next(context.Background())
	require.Falsef(t, err != nil || page.Len() != 2, "%v %v", page, err)
	for i := 0; i < 2; i++ {
		if _, err = it.Next(context.Background()); !errors.Is(err, io.EOF) {
			t.Fatal(err)
		}
	}
	if _, err = it.Next(ctx); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	it.client.closing = true
	if _, err = it.Next(context.Background()); !errors.Is(err, ErrClosed) {
		t.Fatal(err)
	}
	it.client.closing = false
	err = it.Close()
	require.NoError(t, err)
	if _, err = it.Next(context.Background()); !errors.Is(err, io.EOF) {
		t.Fatal(err)
	}
}
