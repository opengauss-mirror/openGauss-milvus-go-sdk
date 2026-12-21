//go:build integration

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
	"fmt"
	"github.com/stretchr/testify/require"
	"io"
	"testing"
	"time"

	"github.com/milvus-io/milvus/client/v3/entity"
)

func TestFiniteIteratorsSQLKeepConstructorRowsAndScores(t *testing.T) {
	for _, kind := range []string{"query", "search"} {
		for _, afterFirst := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s_afterFirst_%t", kind, afterFirst), func(t *testing.T) {
				c := integrationClient(t)
				c.db.SetMaxOpenConns(1)
				ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
				defer cancel()
				name := fmt.Sprintf("iterator_finite_%s_%t", kind, afterFirst)
				iteratorSQLCollection(t, c, name, entity.FieldTypeInt64)
				iteratorSQLInsert(t, c, name, "", entity.FieldTypeInt64, iteratorSQLIntRows(1, 3))
				iteratorSQLLoad(t, c, name)
				open := func() ClosableIterator {
					t.Helper()
					var result interface {
						Next(context.Context) (ResultSet, error)
					}
					var err error
					if kind == "query" {
						result, err = c.QueryIterator(ctx, NewQueryIteratorOption(name).WithBatchSize(1).WithIteratorLimit(3).WithOutputFields("label"))
					} else {
						result, err = c.SearchIterator(ctx, NewSearchIteratorOption(name, entity.FloatVector{0, 0}).
							WithANNSField("vector").WithBatchSize(1).WithIteratorLimit(3).WithOutputFields("label"))
					}
					require.NoError(t, err)
					closable, ok := result.(ClosableIterator)
					if !ok {
						t.Fatal("finite iterator has no close affordance")
					}
					return closable
				}
				it := open()
				if c.db.Stats().InUse != 0 {
					t.Fatal("snapshot retained a pooled connection")
				}
				assertPage := func(i int) {
					t.Helper()
					page, err := it.Next(ctx)
					require.NoError(t, err)
					require.Equal(t, 1, page.Len())
					row, err := page.Row(0)
					require.NoError(t, err)
					require.Equal(t, int64(i+1), row["id"])
					require.Equal(t, []string{"row01", "row02", "row03"}[i], row["label"])
					if kind == "search" {
						require.Equal(t, []float32{1, 4, 9}[i:i+1], page.Scores)
					}
				}
				start := 0
				if afterFirst {
					assertPage(0)
					start = 1
				}
				if _, err := c.Upsert(ctx, NewRowBasedInsertOption(name, map[string]any{
					"id": int64(2), "label": "updated", "eligible": true, "vector": []float32{10, 0},
				})); err != nil {
					t.Fatal(err)
				}
				if _, err := c.Delete(ctx, NewDeleteOption(name).WithInt64IDs("id", []int64{3})); err != nil {
					t.Fatal(err)
				}
				if _, err := c.Insert(ctx, NewRowBasedInsertOption(name, map[string]any{
					"id": int64(4), "label": "inserted", "eligible": true, "vector": []float32{0, 0},
				})); err != nil {
					t.Fatal(err)
				}
				canceled, cancel := context.WithCancel(ctx)
				cancel()
				if _, err := it.Next(canceled); !errors.Is(err, context.Canceled) {
					t.Fatal(err)
				}
				for i := start; i < 3; i++ {
					assertPage(i)
				}
				if _, err := it.Next(ctx); !errors.Is(err, io.EOF) {
					t.Fatal(err)
				}
				fresh, err := c.Query(ctx, NewQueryOption(name).WithFilter("id >= 2").WithOutputFields("id", "label"))
				require.NoError(t, err)
				require.Equal(t, 2, fresh.Len())
				labels := map[int64]string{}
				for i := 0; i < fresh.Len(); i++ {
					row, err := fresh.Row(i)
					require.NoError(t, err)
					labels[row["id"].(int64)] = row["label"].(string)
				}
				require.Equal(t, map[int64]string{2: "updated", 4: "inserted"}, labels)
				early := open()
				if _, err := early.Next(ctx); err != nil {
					t.Fatal(err)
				}
				require.NoError(t, early.Close())
				if _, err := early.Next(ctx); !errors.Is(err, io.EOF) {
					t.Fatal("early close retained pending rows", err)
				}
			})
		}
	}
}

func TestUnboundedQueryIteratorSQLPinsRowsAndLogicalDatabase(t *testing.T) {
	c := integrationClient(t)
	c.db.SetMaxOpenConns(1)
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	const name, database = "query_cursor_snapshot", "query_cursor_other_db"
	iteratorSQLCollection(t, c, name, entity.FieldTypeInt64)
	iteratorSQLInsert(t, c, name, "", entity.FieldTypeInt64, iteratorSQLIntRows(1, 3))
	iteratorSQLLoad(t, c, name)
	newLogicalDatabase(t, c, database)
	require.NoError(t, c.UseDatabase(ctx, NewUseDatabaseOption(database)))
	iteratorSQLCollection(t, c, name, entity.FieldTypeInt64)
	iteratorSQLInsert(t, c, name, "", entity.FieldTypeInt64, iteratorSQLIntRows(101, 1))
	iteratorSQLLoad(t, c, name)
	require.NoError(t, c.UseDatabase(ctx, NewUseDatabaseOption("default")))
	openCtx, finish := context.WithTimeout(ctx, 15*time.Second)
	it, err := c.QueryIterator(openCtx, NewQueryIteratorOption(name).WithBatchSize(1).
		WithFilter("id > 0").WithOutputFields("label"))
	finish()
	require.NoError(t, err)
	closer, ok := it.(ClosableIterator)
	if !ok {
		t.Fatal("query cursor has no close affordance")
	}
	defer closer.Close()
	var firstPID int
	err = it.(*sqlQueryCursor).tx.QueryRowContext(ctx, "SELECT pg_backend_pid()").Scan(&firstPID)
	require.NoError(t, err)
	iteratorSQLPage(t, it, ctx, []any{int64(1)})
	if _, err = c.Upsert(ctx, NewRowBasedInsertOption(name, map[string]any{
		"id": int64(2), "label": "changed", "eligible": true, "vector": []float32{20, 0},
	})); err != nil {
		t.Fatal(err)
	}
	if _, err = c.Delete(ctx, NewDeleteOption(name).WithInt64IDs("id", []int64{3})); err != nil {
		t.Fatal(err)
	}
	iteratorSQLInsert(t, c, name, "", entity.FieldTypeInt64, iteratorSQLIntRows(4, 1))
	err = c.UseDatabase(ctx, NewUseDatabaseOption(database))
	require.NoError(t, err)
	canceled, stop := context.WithCancel(ctx)
	stop()
	if _, err = it.Next(canceled); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	for _, id := range []int64{2, 3} {
		page := iteratorSQLPage(t, it, ctx, []any{id})
		text, err := page.GetColumn("label").GetAsString(0)
		if err != nil || text != iteratorSQLIntRows(int(id), 1)[0].label {
			t.Fatal(text, err)
		}
	}
	if _, err = it.Next(ctx); !errors.Is(err, io.EOF) {
		t.Fatal(err)
	}
	if stats := c.cursorDB.Stats(); stats.InUse != 0 {
		t.Fatal("cursor retained a session after EOF", stats)
	}
	early := iteratorSQLNew(t, c, NewQueryIteratorOption(name).WithBatchSize(1))
	var reusedPID int
	if err = early.(*sqlQueryCursor).tx.QueryRowContext(ctx, "SELECT pg_backend_pid()").Scan(&reusedPID); err != nil || reusedPID != firstPID {
		t.Fatalf("cursor EOF discarded a healthy connection: first %d next %d, %v", firstPID, reusedPID, err)
	}
	earlyCloser, ok := early.(ClosableIterator)
	if !ok {
		t.Fatal("query cursor has no close affordance")
	}
	require.NoError(t, earlyCloser.Close())
	if _, err = early.Next(ctx); !errors.Is(err, io.EOF) {
		t.Fatal("explicit cursor close retained pending rows", err)
	}
}

func TestUnboundedQueryIteratorSQLPoolWaitAndClientClose(t *testing.T) {
	owner := integrationClient(t)
	const name = "query_cursor_close"
	iteratorSQLCollection(t, owner, name, entity.FieldTypeInt64)
	iteratorSQLInsert(t, owner, name, "", entity.FieldTypeInt64, iteratorSQLIntRows(1, 2))
	iteratorSQLLoad(t, owner, name)
	worker := integrationClient(t)
	worker.db.SetMaxOpenConns(1)
	worker.cursorDB.SetMaxOpenConns(1)
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	it := iteratorSQLNew(t, worker, NewQueryIteratorOption(name).WithBatchSize(1))
	iteratorSQLPage(t, it, ctx, []any{int64(1)})
	waitCtx, stopWait := context.WithTimeout(ctx, 200*time.Millisecond)
	defer stopWait()
	if _, err := worker.QueryIterator(waitCtx, NewQueryIteratorOption(name)); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatal("cursor pool wait ignored deadline", err)
	}
	waitCount := worker.cursorDB.Stats().WaitCount
	pending := make(chan error, 1)
	go func() {
		_, err := worker.QueryIterator(ctx, NewQueryIteratorOption(name))
		pending <- err
	}()
	poll := time.NewTicker(2 * time.Millisecond)
	defer poll.Stop()
	for worker.cursorDB.Stats().WaitCount == waitCount {
		select {
		case <-poll.C:
		case <-ctx.Done():
			t.Fatal("second constructor did not wait for the cursor slot")
		}
	}
	require.NoError(t, worker.Close(ctx))
	if err := <-pending; !errors.Is(err, ErrClosed) {
		t.Fatal("client close did not cancel the pending constructor", err)
	}
	if _, err := it.Next(ctx); !errors.Is(err, ErrClosed) {
		t.Fatal(err)
	}
	if stats := worker.cursorDB.Stats(); stats.OpenConnections != 0 || stats.InUse != 0 {
		t.Fatal("client close retained cursor sessions", stats)
	}
}

func TestUnboundedQueryIteratorSQLConstructorDeadlineReleasesIdleCursor(t *testing.T) {
	c := integrationClient(t)
	const name = "query_cursor_deadline"
	iteratorSQLCollection(t, c, name, entity.FieldTypeInt64)
	iteratorSQLInsert(t, c, name, "", entity.FieldTypeInt64, iteratorSQLIntRows(1, 2))
	iteratorSQLLoad(t, c, name)
	start, cancel := context.WithTimeout(context.Background(), time.Second)
	it, err := c.QueryIterator(start, NewQueryIteratorOption(name).WithBatchSize(1))
	cancel()
	require.NoError(t, err)
	closer, ok := it.(ClosableIterator)
	if !ok {
		t.Fatal("query cursor has no close affordance")
	}
	defer closer.Close()
	iteratorSQLPage(t, it, context.Background(), []any{int64(1)})
	if stats := c.cursorDB.Stats(); stats.InUse != 1 {
		t.Fatal("cursor not active before its deadline", stats)
	}
	wait, stop := context.WithTimeout(context.Background(), 5*time.Second)
	defer stop()
	poll := time.NewTicker(2 * time.Millisecond)
	defer poll.Stop()
	for c.cursorDB.Stats().InUse != 0 {
		select {
		case <-poll.C:
		case <-wait.Done():
			t.Fatal("expired idle cursor retained its session", c.cursorDB.Stats())
		}
	}
	if _, err = it.Next(context.Background()); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatal("cursor did not retain the elapsed absolute deadline", err)
	}
}
