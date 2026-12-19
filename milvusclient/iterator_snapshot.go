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
	"fmt"
	"io"
	"sync"
)

// ClosableIterator is implemented by SDK iterators that own snapshot results
// or a database cursor. Close discards pending results and is idempotent.
type ClosableIterator interface {
	Next(context.Context) (ResultSet, error)
	Close() error
}

const iteratorSnapshotMaxBytes int64 = 256 * 1024 * 1024

func fixedIteratorLimit(limit int64) bool {
	return limit > 0 && limit <= 16384
}

type iteratorSnapshotBudget struct {
	remaining int64
}

// Charge before decoding. SQL text is a lower bound for some Go values such
// as densely packed vector elements, and slices/nullable cells add overhead.
func (b *iteratorSnapshotBudget) reserve(values []sql.NullString) error {
	if b == nil {
		return nil
	}
	b.remaining -= 32
	for _, value := range values {
		b.remaining -= 32
		if b.remaining < 0 || int64(len(value.String)) > b.remaining/4 {
			return fmt.Errorf("%w: iterator snapshot exceeds the 256 MiB payload budget", ErrUnsupported)
		}
		b.remaining -= 4 * int64(len(value.String))
	}
	return nil
}

type fixedResultIterator struct {
	client *Client
	mu     sync.Mutex
	pages  []ResultSet
}

func (it *fixedResultIterator) Next(ctx context.Context) (ResultSet, error) {
	const op = "Iterator.Next"
	release, err := it.client.enter(ctx, op)
	if err != nil {
		return ResultSet{}, err
	}
	defer release()
	it.mu.Lock()
	defer it.mu.Unlock()
	if err = ctx.Err(); err != nil {
		return ResultSet{}, databaseOperationError(ctx, op, err)
	}
	if len(it.pages) == 0 {
		return ResultSet{}, io.EOF
	}
	page := it.pages[0]
	it.pages[0] = ResultSet{}
	it.pages = it.pages[1:]
	return page, nil
}

func (it *fixedResultIterator) Close() error {
	it.mu.Lock()
	defer it.mu.Unlock()
	it.pages = nil
	return nil
}
