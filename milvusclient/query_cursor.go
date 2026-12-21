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
	"fmt"
	"io"
	"strconv"
	"sync"
	"time"

	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
	"github.com/milvus-io/milvus/client/v3/entity"
)

const queryCursorName = `"_og_query_iterator"`

type sqlQueryCursor struct {
	client *Client
	ctx    context.Context
	cancel context.CancelFunc
	gate   chan struct{}
	once   sync.Once
	conn   *sql.Conn
	tx     *sql.Tx
	fields []*entity.Field
	batch  int
	err    error
}

func queryCursorLifetime(ctx context.Context) (context.Context, context.CancelFunc) {
	detached := context.WithoutCancel(ctx)
	if deadline, ok := ctx.Deadline(); ok {
		return context.WithDeadline(detached, deadline)
	}
	return context.WithCancel(detached)
}

func (c *Client) openQueryCursor(ctx context.Context, params queryIteratorParameters) (QueryIterator, error) {
	const op = "QueryIterator"
	done, err := c.enter(ctx, op)
	if err != nil {
		return nil, err
	}
	defer done()
	if c.cursorDB == nil {
		return nil, fmt.Errorf("%w: query cursor pool is unavailable", ErrUnsupported)
	}
	life, cancel := queryCursorLifetime(ctx)
	it := &sqlQueryCursor{client: c, ctx: life, cancel: cancel, gate: make(chan struct{}, 1), batch: params.batch}
	it.gate <- struct{}{}
	startup := context.AfterFunc(ctx, cancel)
	opened := false
	defer func() {
		startup()
		<-it.gate
		if !opened {
			_ = it.Close()
		}
	}()
	c.mu.Lock()
	if c.closing {
		c.mu.Unlock()
		return nil, ErrClosed
	}
	c.queryCursors[it] = struct{}{}
	c.mu.Unlock()

	// Wait for a dedicated cursor session before acquiring the client's
	// logical route, so a full cursor pool cannot block UseDatabase.
	it.conn, err = c.cursorDB.Conn(life)
	if err != nil {
		return nil, it.startupError(ctx, op, err)
	}
	unlock, err := c.route.read(life)
	if err != nil {
		return nil, it.startupError(ctx, op, err)
	}
	defer unlock()
	it.tx, err = c.beginCollectionTx(life, it.conn.BeginTx, true)
	if err != nil {
		c.maybeEvictMetaCacheOnError(err)
		return nil, it.startupError(ctx, op, err)
	}
	// MVCC freezes the catalog read. A long-lived row lock would prevent
	// ordinary writes while clients consume the cursor in separate calls.
	record, err := c.collectionWithRowLock(life, it.tx, params.request.CollectionName, "")
	if err != nil {
		c.maybeEvictMetaCacheOnError(err)
		return nil, it.startupError(ctx, op, err)
	}
	it.fields, err = queryIteratorFields(record.collection.Schema, params.request.OutputFields)
	if err != nil {
		return nil, it.startupError(ctx, op, err)
	}
	filter, args, err := compileFilter(record.collection.Schema, params.request.Expr, params.request.ExprTemplateValues)
	if err != nil {
		return nil, it.startupError(ctx, op, err)
	}
	if err = c.lockCollectionTable(life, it.tx, record.physical, "ACCESS SHARE"); err != nil {
		return nil, it.startupError(ctx, op, err)
	}
	partitions, err := c.partitionsForRead(life, it.tx, record, params.request.PartitionNames)
	if err != nil {
		c.maybeEvictMetaCacheOnError(err)
		return nil, it.startupError(ctx, op, err)
	}
	partition, bound := partitionSQLPredicate(partitions, len(args))
	predicate := "(" + filter + ") AND (" + partition + ")"
	selectSQL := queryIteratorStatement(c.relation(record.physical), it.fields, pq.QuoteIdentifier(fieldColumn(record.collection.Schema.PKField())), predicate)
	if _, err = it.tx.ExecContext(life, "DECLARE "+queryCursorName+" NO SCROLL CURSOR FOR "+selectSQL, append(args, bound...)...); err != nil {
		return nil, it.startupError(ctx, op, err)
	}
	// Detach later manual cancellation of the constructor context, but keep
	// its absolute deadline for every fetch and for abandoned idle cursors.
	if !startup() || ctx.Err() != nil || life.Err() != nil {
		return nil, it.startupError(ctx, op, context.Canceled)
	}
	opened = true
	if _, hasDeadline := life.Deadline(); hasDeadline {
		context.AfterFunc(life, func() {
			if errors.Is(life.Err(), context.DeadlineExceeded) {
				_ = it.Close()
			}
		})
	}
	return it, nil
}

func (it *sqlQueryCursor) startupError(ctx context.Context, op string, err error) error {
	if ctx.Err() == nil && errors.Is(it.ctx.Err(), context.DeadlineExceeded) {
		return databaseOperationError(it.ctx, op, context.DeadlineExceeded)
	}
	if ctx.Err() == nil && errors.Is(it.ctx.Err(), context.Canceled) {
		return ErrClosed
	}
	return databaseOperationError(ctx, op, err)
}

func (it *sqlQueryCursor) Next(ctx context.Context) (ResultSet, error) {
	const op = "QueryIterator.Next"
	done, err := it.client.enter(ctx, op)
	if err != nil {
		return ResultSet{}, err
	}
	defer done()
	select {
	case it.gate <- struct{}{}:
	case <-ctx.Done():
		return ResultSet{}, databaseOperationError(ctx, op, ctx.Err())
	case <-it.ctx.Done():
		return ResultSet{}, it.terminalError()
	}
	finish := false
	defer func() {
		<-it.gate
		if finish {
			_ = it.Close()
		}
	}()
	if err = ctx.Err(); err != nil {
		return ResultSet{}, databaseOperationError(ctx, op, err)
	}
	if it.ctx.Err() != nil {
		return ResultSet{}, it.terminalError()
	}
	fetch, cancel := context.WithCancel(ctx)
	stop := context.AfterFunc(it.ctx, cancel)
	defer cancel()
	defer stop()
	rows, err := it.tx.QueryContext(fetch, "FETCH FORWARD "+strconv.Itoa(it.batch)+" FROM "+queryCursorName)
	if err != nil {
		finish = true
		return ResultSet{}, it.fetchError(ctx, err)
	}
	columns, err := scanColumns(rows, it.fields)
	_ = rows.Close()
	if err == nil {
		err = fetch.Err()
	}
	if err == nil {
		err = it.ctx.Err()
	}
	if err != nil {
		finish = true
		return ResultSet{}, it.fetchError(ctx, err)
	}
	page := resultSet(columns)
	if page.Len() < it.batch {
		finish = true
	}
	if page.Len() == 0 {
		return ResultSet{}, io.EOF
	}
	return page, nil
}

func (it *sqlQueryCursor) terminalError() error {
	if errors.Is(it.ctx.Err(), context.DeadlineExceeded) {
		return databaseOperationError(it.ctx, "QueryIterator.Next", context.DeadlineExceeded)
	}
	return io.EOF
}

func (it *sqlQueryCursor) fetchError(ctx context.Context, err error) error {
	if ctx.Err() != nil {
		return databaseOperationError(ctx, "QueryIterator.Next", err)
	}
	if it.ctx.Err() != nil {
		return databaseOperationError(it.ctx, "QueryIterator.Next", err)
	}
	return databaseOperationError(ctx, "QueryIterator.Next", err)
}

func (it *sqlQueryCursor) Close() error {
	it.once.Do(func() {
		select {
		case it.gate <- struct{}{}:
		default:
			// Startup or FETCH is still using the session; abort it before
			// waiting for ownership. An idle session can roll back normally.
			it.cancel()
			it.gate <- struct{}{}
		}
		defer func() { <-it.gate }()
		defer it.cancel()
		if it.tx != nil {
			timeout := time.AfterFunc(5*time.Second, it.cancel)
			err := it.tx.Rollback()
			timeout.Stop()
			if it.ctx.Err() == nil {
				it.err = queryCursorCloseError(err)
			}
			it.tx = nil
		}
		if it.conn != nil {
			it.err = errors.Join(it.err, queryCursorCloseError(it.conn.Close()))
			it.conn = nil
		}
		it.client.mu.Lock()
		delete(it.client.queryCursors, it)
		it.client.mu.Unlock()
	})
	return it.err
}

func queryCursorCloseError(err error) error {
	// The driver can mark the connection bad on context cancellation.
	// database/sql discards it, so a bad connection is already disposed.
	if errors.Is(err, driver.ErrBadConn) || errors.Is(err, sql.ErrTxDone) || errors.Is(err, sql.ErrConnDone) {
		return nil
	}
	return databaseError("QueryIterator.Close", err)
}
