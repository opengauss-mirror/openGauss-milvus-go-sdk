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
	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/index"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
	"github.com/stretchr/testify/require"
	"testing"
	"time"
)

func TestPoolWaitHonorsDeadline(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	first, err := c.db.Conn(ctx)
	require.NoError(t, err)
	defer first.Close()
	second, err := c.db.Conn(ctx)
	require.NoError(t, err)
	defer second.Close()
	wait, cancel := context.WithTimeout(ctx, 100*time.Millisecond)
	defer cancel()
	if _, err = c.GetServerVersion(wait, NewGetServerVersionOption()); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatal(err)
	}
	if c.Stats().WaitCount == 0 || c.Stats().OpenConnections > 2 {
		t.Fatal("pool wait/limit not enforced")
	}
}
func TestCloseDeadlineDrainsRealQuery(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "close_wait"
	require.NoError(t, c.CreateCollection(ctx, official.NewCreateCollectionOption(name, testSchema())))
	fastCreateCleanup(t, integrationClient(t), name)
	createIndexAndLoad(t, c, name, "vector", index.NewFlatIndex(entity.L2))
	physical := collectionPhysicalName(t, c, name)
	blocker, err := c.db.BeginTx(ctx, nil)
	require.NoError(t, err)
	defer blocker.Rollback()
	if _, err = blocker.ExecContext(ctx, "LOCK TABLE "+c.relation(physical)+" IN ACCESS EXCLUSIVE MODE"); err != nil {
		t.Fatal(err)
	}
	queryCtx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	done := make(chan error, 1)
	go func() { _, err := c.Query(queryCtx, official.NewQueryOption(name)); done <- err }()
	ticker := time.NewTicker(5 * time.Millisecond)
	defer ticker.Stop()
	deadline := time.NewTimer(time.Second)
	defer deadline.Stop()
	for c.Stats().InUse < 2 {
		select {
		case <-ticker.C:
		case <-deadline.C:
			t.Fatal("query did not acquire its SQL connection")
		}
	}
	closeCtx, stop := context.WithTimeout(ctx, 60*time.Millisecond)
	defer stop()
	if err = c.Close(closeCtx); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("Close did not respect deadline: %v", err)
	}
	if _, err = c.GetServerVersion(ctx, NewGetServerVersionOption()); !errors.Is(err, ErrClosed) {
		t.Fatal(err)
	}
	err = blocker.Rollback()
	require.NoError(t, err)
	err = <-done
	require.NoError(t, err)
	err = c.Close(ctx)
	require.NoError(t, err)
	if c.Stats().OpenConnections != 0 {
		t.Fatal("pool not drained")
	}
}

func TestCatalogInitializationWaitHonorsDeadline(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	blocker, err := c.db.BeginTx(ctx, nil)
	require.NoError(t, err)
	defer blocker.Rollback()
	if _, err = blocker.ExecContext(ctx, "SELECT pg_catalog.pg_advisory_xact_lock(1330072907,pg_catalog.hashtext($1))", c.schema); err != nil {
		t.Fatal(err)
	}
	fallback := time.AfterFunc(1200*time.Millisecond, func() { _ = blocker.Rollback() })
	defer fallback.Stop()
	// Pure read paths must not call ensureCatalog or block on advisory lock 1330072907.
	readCtx, readCancel := context.WithTimeout(ctx, 300*time.Millisecond)
	defer readCancel()
	if _, err = c.ListCollections(readCtx, official.NewListCollectionOption()); err != nil {
		t.Fatalf("read path ListCollections blocked by catalog init lock: %v", err)
	}
	if _, err = c.HasCollection(readCtx, official.NewHasCollectionOption("not_present")); err != nil {
		t.Fatalf("read path HasCollection blocked by catalog init lock: %v", err)
	}
	// Write paths still serialize on catalogGate and honor caller deadlines.
	firstCtx, firstCancel := context.WithTimeout(ctx, 2*time.Second)
	defer firstCancel()
	done := make(chan error, 1)
	go func() {
		done <- c.CreateCollection(firstCtx, official.NewCreateCollectionOption("init_gate_first", testSchema()))
	}()
	ticker := time.NewTicker(5 * time.Millisecond)
	defer ticker.Stop()
	deadline := time.NewTimer(time.Second)
	defer deadline.Stop()
	for c.Stats().InUse < 2 {
		select {
		case <-ticker.C:
		case <-deadline.C:
			t.Fatal("catalog initialization did not acquire connection")
		}
	}
	secondCtx, cancel := context.WithTimeout(ctx, 80*time.Millisecond)
	defer cancel()
	started := time.Now()
	err = c.CreateCollection(secondCtx, official.NewCreateCollectionOption("init_gate_second", testSchema()))
	if err == nil {
		fastCreateCleanup(t, c, "init_gate_second")
	}
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatal(err)
	}
	if time.Since(started) > 500*time.Millisecond {
		t.Fatal("catalog initialization wait ignored context deadline")
	}
	firstCancel()
	err = blocker.Rollback()
	require.NoError(t, err)
	if err := <-done; err == nil {
		fastCreateCleanup(t, c, "init_gate_first")
	}
}

func TestRunningSQLCancellation(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "cancel_wait"
	require.NoError(t, c.CreateCollection(ctx, official.NewCreateCollectionOption(name, testSchema())))
	fastCreateCleanup(t, c, name)
	createIndexAndLoad(t, c, name, "vector", index.NewFlatIndex(entity.L2))
	physical := collectionPhysicalName(t, c, name)
	blocker, err := c.db.BeginTx(ctx, nil)
	require.NoError(t, err)
	defer blocker.Rollback()
	if _, err = blocker.ExecContext(ctx, "LOCK TABLE "+c.relation(physical)+" IN ACCESS EXCLUSIVE MODE"); err != nil {
		t.Fatal(err)
	}
	fallback := time.AfterFunc(1200*time.Millisecond, func() { _ = blocker.Rollback() })
	defer fallback.Stop()
	request, cancel := context.WithTimeout(ctx, 80*time.Millisecond)
	defer cancel()
	started := time.Now()
	_, err = c.Query(request, official.NewQueryOption(name))
	elapsed := time.Since(started)
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatal(err)
	}
	if elapsed > 500*time.Millisecond {
		t.Fatal("running SQL did not stop on context cancellation")
	}
	_ = blocker.Rollback()
	if _, err = c.GetServerVersion(ctx, NewGetServerVersionOption()); err != nil {
		t.Fatal(err)
	}
}
