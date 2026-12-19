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
	"database/sql/driver"
	"errors"
	"testing"
	"time"
)

func TestQueryCursorCloseAcceptsDisposedConnections(t *testing.T) {
	for _, err := range []error{nil, sql.ErrTxDone, sql.ErrConnDone, driver.ErrBadConn} {
		if got := queryCursorCloseError(err); got != nil {
			t.Errorf("close after %v: %v", err, got)
		}
	}
	failure := errors.New("unexpected rollback failure")
	if err := queryCursorCloseError(failure); !errors.Is(err, ErrDatabase) || !errors.Is(err, failure) {
		t.Fatal(err)
	}
}

func TestQueryCursorLifetimeKeepsOnlyConstructorDeadline(t *testing.T) {
	deadline := time.Now().Add(time.Minute)
	constructor, cancel := context.WithDeadline(context.Background(), deadline)
	life, release := queryCursorLifetime(constructor)
	defer release()
	cancel()
	actual, ok := life.Deadline()
	if life.Err() != nil || !ok || !actual.Equal(deadline) {
		t.Fatal(actual, ok, life.Err())
	}
}

func TestQueryCursorStartupReportsLifetimeExpiry(t *testing.T) {
	life, cancel := context.WithDeadline(context.Background(), time.Now().Add(-time.Second))
	defer cancel()
	it := sqlQueryCursor{ctx: life}
	if err := it.startupError(context.Background(), "QueryIterator", context.Canceled); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatal(err)
	}
}
