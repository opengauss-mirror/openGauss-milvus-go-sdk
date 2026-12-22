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
	"reflect"
	"sort"
	"sync"
	"testing"
	"time"

	pq "gitcode.com/opengauss/openGauss-connector-go-pq"

	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/index"
)

// Finite results and unlimited cursors retain their constructor snapshot.
// EOF remains terminal after later inserts.
type iteratorSQLRow struct {
	key      any
	label    string
	optional any
	eligible bool
}

func iteratorSQLSchema(name string, kind entity.FieldType) *entity.Schema {
	pk := entity.NewField().WithName("id").WithDataType(kind).WithIsPrimaryKey(true)
	if kind == entity.FieldTypeVarChar {
		pk.WithMaxLength(32)
	}
	return entity.NewSchema().WithName(name).WithField(pk).
		WithField(entity.NewField().WithName("label").WithDataType(entity.FieldTypeVarChar).WithMaxLength(32)).
		WithField(entity.NewField().WithName("optional").WithDataType(entity.FieldTypeInt64).WithNullable(true)).
		WithField(entity.NewField().WithName("eligible").WithDataType(entity.FieldTypeBool)).
		WithField(entity.NewField().WithName("vector").WithDataType(entity.FieldTypeFloatVector).WithDim(2))
}
func iteratorSQLCollection(t *testing.T, c *Client, name string, kind entity.FieldType) {
	t.Helper()
	require.NoError(t, c.CreateCollection(context.Background(), NewCreateCollectionOption(name, iteratorSQLSchema(name, kind))))
	cleanupSQLCollection(t, c, name, 30*time.Second)
	task, err := c.CreateIndex(context.Background(), NewCreateIndexOption(name, "vector", index.NewFlatIndex(entity.L2)))
	require.NoError(t, err)
	err = task.Await(context.Background())
	require.NoError(t, err)
}
func iteratorSQLIntRows(start, count int) []iteratorSQLRow {
	rows := make([]iteratorSQLRow, count)
	for i := range rows {
		key := int64(start + i)
		rows[i] = iteratorSQLRow{key: key, label: fmt.Sprintf("row%02d", key), eligible: true}
	}
	return rows
}
func iteratorSQLInsert(t *testing.T, c *Client, name, partition string, kind entity.FieldType, rows []iteratorSQLRow) {
	t.Helper()
	integers := []int64{}
	texts := []string{}
	labels := []string{}
	values := []int64{}
	valid := []bool{}
	eligible := []bool{}
	vectors := [][]float32{}
	for i, row := range rows {
		if kind == entity.FieldTypeInt64 {
			integers = append(integers, row.key.(int64))
		} else {
			texts = append(texts, row.key.(string))
		}
		labels = append(labels, row.label)
		valid = append(valid, row.optional != nil)
		if row.optional != nil {
			values = append(values, row.optional.(int64))
		}
		eligible = append(eligible, row.eligible)
		vectors = append(vectors, []float32{float32(i + 1), 0})
	}
	var keys column.Column
	if kind == entity.FieldTypeInt64 {
		keys = column.NewColumnInt64("id", integers)
	} else {
		keys = column.NewColumnVarChar("id", texts)
	}
	optional, err := column.NewNullableColumnInt64("optional", values, valid)
	require.NoError(t, err)
	option := NewColumnBasedInsertOption(name, keys, column.NewColumnVarChar("label", labels), optional, column.NewColumnBool("eligible", eligible), column.NewColumnFloatVector("vector", 2, vectors))
	if partition != "" {
		option = option.WithPartition(partition)
	}
	result, err := c.Insert(context.Background(), option)
	if err != nil || result.InsertCount != int64(len(rows)) {
		t.Fatal(result, err)
	}
}
func iteratorSQLLoad(t *testing.T, c *Client, name string) {
	t.Helper()
	siterSQLLoad(t, c, name)
}
func iteratorSQLNew(t *testing.T, c *Client, option QueryIteratorOption) QueryIterator {
	t.Helper()
	iterator, err := c.QueryIterator(context.Background(), option)
	if err != nil || iterator == nil {
		t.Fatal(iterator, err)
	}
	if closer, ok := iterator.(ClosableIterator); ok {
		t.Cleanup(func() {
			if err := closer.Close(); err != nil {
				t.Error(err)
			}
		})
	}
	return iterator
}
func iteratorSQLKeys(page ResultSet) ([]any, error) {
	if page.Err != nil {
		return nil, page.Err
	}
	keys := page.GetColumn("id")
	if keys == nil || keys.Len() != page.Len() {
		return nil, errors.New("iterator omitted automatic primary-key output")
	}
	count := 0
	for _, field := range page.Fields {
		if field.Name() == "id" {
			count++
		}
	}
	if count != 1 {
		return nil, fmt.Errorf("iterator primary key appears %d times", count)
	}
	result := make([]any, page.Len())
	for i := range result {
		value, err := keys.Get(i)
		if err != nil {
			return nil, err
		}
		result[i] = value
	}
	return result, nil
}
func iteratorSQLPage(t *testing.T, iterator QueryIterator, ctx context.Context, want []any) ResultSet {
	t.Helper()
	page, err := iterator.Next(ctx)
	require.NoError(t, err)
	keys, err := iteratorSQLKeys(page)
	if err != nil || !reflect.DeepEqual(keys, want) {
		t.Fatal("iterator page", keys, want, err)
	}
	return page
}
func iteratorSQLDrain(t *testing.T, iterator QueryIterator) ([]any, []int) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	keys := []any{}
	sizes := []int{}
	for pages := 0; pages < 100; pages++ {
		page, err := iterator.Next(ctx)
		if errors.Is(err, io.EOF) {
			return keys, sizes
		}
		require.NoError(t, err)
		if page.Len() == 0 {
			t.Fatal("iterator returned an empty non-EOF page")
		}
		batch, err := iteratorSQLKeys(page)
		require.NoError(t, err)
		keys = append(keys, batch...)
		sizes = append(sizes, page.Len())
	}
	t.Fatal("iterator never reached EOF")
	return nil, nil
}
func iteratorSQLWantInt(start, count int) []any {
	keys := make([]any, count)
	for i := range keys {
		keys[i] = int64(start + i)
	}
	return keys
}
func TestQueryIteratorSQLIntAndVarcharKeysetPages(t *testing.T) {
	c := integrationClient(t)
	for _, tc := range []struct {
		name                  string
		kind                  entity.FieldType
		rows                  []iteratorSQLRow
		want                  []any
		batch                 int
		finite                int64
		finiteCount           int
		allSizes, finiteSizes []int
	}{
		{"int", entity.FieldTypeInt64, iteratorSQLIntRows(1, 17), iteratorSQLWantInt(1, 17), 3, 8, 8, []int{3, 3, 3, 3, 3, 2}, []int{3, 3, 2}},
		{"varchar", entity.FieldTypeVarChar, []iteratorSQLRow{{"k05", "five", nil, true}, {"k01", "one", nil, true}, {"k04", "four", nil, true}, {"k02", "two", nil, true}, {"k03", "three", nil, true}}, []any{"k01", "k02", "k03", "k04", "k05"}, 2, 4, 4, []int{2, 2, 1}, []int{2, 2}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			name := "qiter_pages_" + tc.name
			iteratorSQLCollection(t, c, name, tc.kind)
			iteratorSQLInsert(t, c, name, "", tc.kind, tc.rows)
			iteratorSQLLoad(t, c, name)
			for _, finite := range []bool{false, true} {
				limit := int64(Unlimited)
				want, sizes := tc.want, tc.allSizes
				if finite {
					limit, want, sizes = tc.finite, tc.want[:tc.finiteCount], tc.finiteSizes
				}
				iterator := iteratorSQLNew(t, c, NewQueryIteratorOption(name).WithBatchSize(tc.batch).WithIteratorLimit(limit).WithOutputFields("label"))
				got, actualSizes := iteratorSQLDrain(t, iterator)
				if !reflect.DeepEqual(got, want) || !reflect.DeepEqual(actualSizes, sizes) {
					t.Fatal(got, actualSizes, want, sizes)
				}
			}
			_, err := c.QueryIterator(context.Background(), NewQueryIteratorOption(name).WithBatchSize(tc.batch).WithIteratorLimit(0))
			if !errors.Is(err, ErrInvalidArgument) {
				t.Fatal("zero iterator limit", err)
			}
		})
	}
}

func TestQueryIteratorSQLFilterNullablePartitionsAndMatchingVersions(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "qiter_matching"
	iteratorSQLCollection(t, c, name, entity.FieldTypeInt64)
	for _, part := range []string{"p1", "p2"} {
		require.NoError(t, c.CreatePartition(ctx, NewCreatePartitionOption(name, part)))
	}
	iteratorSQLInsert(t, c, name, "", entity.FieldTypeInt64, []iteratorSQLRow{{int64(99), "default", nil, true}})
	iteratorSQLInsert(t, c, name, "p2", entity.FieldTypeInt64, []iteratorSQLRow{{int64(100), "unloaded", nil, true}})
	iteratorSQLInsert(t, c, name, "p1", entity.FieldTypeInt64, []iteratorSQLRow{{int64(1), "old_match", nil, true}, {int64(1), "new_match", int64(11), true}, {int64(1), "new_rejected", int64(12), false}, {int64(2), "nullable", nil, true}, {int64(3), "reject", nil, false}})
	task, err := c.LoadPartitions(ctx, NewLoadPartitionsOption(name, "p1"))
	require.NoError(t, err)
	err = task.Await(ctx)
	require.NoError(t, err)
	const filter = "eligible == true"
	rows, err := c.Query(ctx, NewQueryOption(name).WithPartitions("p1").WithFilter(filter).WithOutputFields("label"))
	require.NoError(t, err)
	require.Equal(t, 2, rows.Len())
	label, err := rows.GetColumn("label").GetAsString(0)
	require.NoError(t, err)
	require.Equal(t, "new_match", label)

	for _, option := range []QueryIteratorOption{
		NewQueryIteratorOption(name).WithBatchSize(1).WithIteratorLimit(2).WithFilter(filter).WithOutputFields("label", "optional"),
		NewQueryIteratorOption(name).WithBatchSize(1).WithFilter(filter).WithOutputFields("label", "optional"),
		NewQueryIteratorOption(name).WithBatchSize(1).WithIteratorLimit(Unlimited).WithPartitions("p1").
			WithFilter(filter).WithOutputFields("label", "optional"),
	} {
		iterator := iteratorSQLNew(t, c, option)
		first := iteratorSQLPage(t, iterator, ctx, []any{int64(1)})
		label, err := first.GetColumn("label").GetAsString(0)
		if err != nil || label != "new_match" {
			t.Fatal("latest matching PK version", label, err)
		}
		optional := first.GetColumn("optional")
		value, err := optional.GetAsInt64(0)
		if err != nil || value != 11 || !optional.Nullable() {
			t.Fatal(value, optional, err)
		}
		second := iteratorSQLPage(t, iterator, ctx, []any{int64(2)})
		isNull, err := second.GetColumn("optional").IsNull(0)
		if err != nil || !isNull {
			t.Fatal("nullable projection", isNull, err)
		}
		if _, err = iterator.Next(ctx); !errors.Is(err, io.EOF) {
			t.Fatal(err)
		}
	}
	if _, err = c.QueryIterator(ctx, NewQueryIteratorOption(name).WithPartitions("p2")); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal("unloaded partition iterator", err)
	}
}

func TestQueryIteratorSQLAbandonedCursorDoesNotHoldPoolRouteOrClose(t *testing.T) {
	owner := integrationClient(t)
	name := "qiter_abandoned"
	iteratorSQLCollection(t, owner, name, entity.FieldTypeInt64)
	iteratorSQLInsert(t, owner, name, "", entity.FieldTypeInt64, iteratorSQLIntRows(1, 3))
	iteratorSQLLoad(t, owner, name)
	worker := integrationClient(t)
	worker.db.SetMaxOpenConns(1)
	worker.db.SetMaxIdleConns(1)
	database := "qiter_abandoned_db"
	newLogicalDatabase(t, owner, database)
	iterator := iteratorSQLNew(t, worker, NewQueryIteratorOption(name).WithBatchSize(1))
	if worker.Stats().InUse != 0 {
		t.Fatal("abandoned iterator retained pool connection", worker.Stats())
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	if err := worker.UseDatabase(ctx, NewUseDatabaseOption(database)); err != nil {
		t.Fatal("abandoned iterator blocked database switch", err)
	}
	require.NoError(t, worker.UseDatabase(ctx, NewUseDatabaseOption("default")))
	// Close takes priority over the pending cursor rows, and an independent
	// owner cleans up the fixture after the cursor session is returned.
	if err := worker.Close(ctx); err != nil {
		t.Fatal("abandoned iterator blocked Close", err)
	}
	if _, err := iterator.Next(context.Background()); !errors.Is(err, ErrClosed) {
		t.Fatal("closed client returned cursor rows", err)
	}
	if worker.Stats().InUse != 0 || worker.Stats().OpenConnections != 0 {
		t.Fatal(worker.Stats())
	}
}

func TestQueryIteratorSQLConcurrentNextAndTerminalEOF(t *testing.T) {
	c := integrationClient(t)
	name := "qiter_concurrent"
	iteratorSQLCollection(t, c, name, entity.FieldTypeInt64)
	iteratorSQLInsert(t, c, name, "", entity.FieldTypeInt64, iteratorSQLIntRows(1, 17))
	iteratorSQLLoad(t, c, name)
	iterator := iteratorSQLNew(t, c, NewQueryIteratorOption(name).WithBatchSize(2).WithOutputFields("label"))
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	pages := make(chan ResultSet, 32)
	failures := make(chan error, 4)
	var workers sync.WaitGroup
	for i := 0; i < 4; i++ {
		workers.Add(1)
		go func() {
			defer workers.Done()
			for {
				page, err := iterator.Next(ctx)
				if errors.Is(err, io.EOF) {
					return
				}
				if err != nil {
					failures <- err
					return
				}
				select {
				case pages <- page:
				case <-ctx.Done():
					failures <- ctx.Err()
					return
				}
			}
		}()
	}
	workers.Wait()
	close(pages)
	close(failures)
	for err := range failures {
		t.Error(err)
	}
	keys := []int64{}
	for page := range pages {
		if page.Len() < 1 || page.Len() > 2 {
			t.Fatal("invalid concurrent page size", page.Len())
		}
		batch, err := iteratorSQLKeys(page)
		require.NoError(t, err)
		for _, value := range batch {
			key, ok := value.(int64)
			if !ok {
				t.Fatal(value)
			}
			keys = append(keys, key)
		}
	}
	sort.Slice(keys, func(i, j int) bool { return keys[i] < keys[j] })
	want := make([]int64, 17)
	for i := range want {
		want[i] = int64(i + 1)
	}
	if !reflect.DeepEqual(keys, want) {
		t.Fatal("concurrent Next duplicated or skipped keys", keys, want)
	}
	iteratorSQLInsert(t, c, name, "", entity.FieldTypeInt64, iteratorSQLIntRows(18, 1))
	for i := 0; i < 3; i++ {
		if _, err := iterator.Next(ctx); !errors.Is(err, io.EOF) {
			t.Fatal("EOF reopened after a later insert", err)
		}
	}
}

func restoreIteratorSQLTable(t *testing.T, c *Client, physical, backup string) {
	t.Helper()
	relation, original := c.relation(physical), c.relation(backup)
	t.Cleanup(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer cancel()
		tx, err := c.db.BeginTx(ctx, nil)
		if err != nil {
			t.Error(err)
			return
		}
		defer tx.Rollback()
		if _, err = tx.ExecContext(ctx, "DROP TABLE "+relation+" RESTRICT"); err != nil {
			t.Error(err)
			return
		}
		if _, err = tx.ExecContext(ctx, "ALTER TABLE "+original+" RENAME TO "+pq.QuoteIdentifier(physical)); err != nil {
			t.Error(err)
			return
		}
		if err = tx.Commit(); err != nil {
			t.Error(err)
		}
	})
}
