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
	"runtime"
	"sync"
	"testing"
	"time"
)

func waitRouteWriter(t *testing.T, gate *routeGate) {
	t.Helper()
	deadline := time.Now().Add(time.Second)
	for time.Now().Before(deadline) {
		gate.mu.Lock()
		waiting := gate.waitingWriters
		gate.mu.Unlock()
		if waiting > 0 {
			return
		}
		runtime.Gosched()
	}
	t.Fatal("writer did not queue")
}

func TestRouteWriterCancellationReopensReaders(t *testing.T) {
	var gate routeGate
	release, err := gate.read(context.Background())
	require.NoError(t, err)
	defer release()
	ctx, cancel := context.WithCancel(context.Background())
	writer := make(chan error, 1)
	go func() {
		unlock, err := gate.write(ctx)
		if err == nil {
			unlock()
		}
		writer <- err
	}()
	waitRouteWriter(t, &gate)
	readerCtx, readerCancel := context.WithTimeout(context.Background(), 15*time.Millisecond)
	defer readerCancel()
	if _, err = gate.read(readerCtx); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("queued writer admitted reader: %v", err)
	}
	cancel()
	if err = <-writer; !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	next, err := gate.read(context.Background())
	require.NoError(t, err)
	next()
}

func TestRouteWriterDrainsReadersAndFreezesRoute(t *testing.T) {
	var gate routeGate
	release, _ := gate.read(context.Background())
	acquired, finish, done := make(chan struct{}), make(chan struct{}), make(chan struct{})
	go func() {
		unlock, err := gate.write(context.Background())
		if err != nil {
			panic(err)
		}
		close(acquired)
		<-finish
		unlock()
		close(done)
	}()
	waitRouteWriter(t, &gate)
	select {
	case <-acquired:
		t.Fatal("writer crossed an active reader")
	default:
	}
	release()
	<-acquired
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := gate.read(ctx); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	close(finish)
	<-done
	unlock, err := gate.read(context.Background())
	require.NoError(t, err)
	unlock()
	unlock()
}

func TestRouteCanceledWriterDoesNotBlockNextWriter(t *testing.T) {
	var gate routeGate
	release, _ := gate.write(context.Background())
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := gate.write(ctx); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	release()
	next, err := gate.write(context.Background())
	require.NoError(t, err)
	next()
}

func TestCloseDrainsCanceledSwitchWithoutWaitGroupRace(t *testing.T) {
	connector, err := newBoundedConnector("host=127.0.0.1 port=1 sslmode=disable", time.Second)
	require.NoError(t, err)
	c := &Client{db: sql.OpenDB(connector), schema: "root", baseSchema: "root", databaseName: "default", done: make(chan struct{})}
	accepted, err := c.enter(context.Background(), "test")
	require.NoError(t, err)
	reader, err := c.route.read(context.Background())
	require.NoError(t, err)
	ctx, cancel := context.WithCancel(context.Background())
	switched := make(chan error, 1)
	go func() { switched <- c.UseDatabase(ctx, NewUseDatabaseOption("other")) }()
	waitRouteWriter(t, &c.route)
	closeCtx, stop := context.WithTimeout(context.Background(), 15*time.Millisecond)
	defer stop()
	if err = c.Close(closeCtx); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatal(err)
	}
	if _, err = c.enter(context.Background(), "test"); !errors.Is(err, ErrClosed) {
		t.Fatal(err)
	}
	cancel()
	if err = <-switched; !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	if c.schema != "root" || c.databaseName != "default" {
		t.Fatal("canceled switch changed route")
	}
	reader()
	accepted()
	err = c.Close(context.Background())
	require.NoError(t, err)
	if c.Stats().OpenConnections != 0 {
		t.Fatal("connections remained open")
	}
}

func TestRouteConcurrentReadersAndSwitches(t *testing.T) {
	var gate routeGate
	var state int
	var workers sync.WaitGroup
	for i := 0; i < 8; i++ {
		workers.Add(1)
		go func() {
			defer workers.Done()
			for j := 0; j < 100; j++ {
				unlock, err := gate.read(context.Background())
				if err != nil {
					panic(err)
				}
				before := state
				runtime.Gosched()
				if state != before {
					t.Error("route changed within lease")
				}
				unlock()
			}
		}()
	}
	for i := 0; i < 100; i++ {
		unlock, err := gate.write(context.Background())
		require.NoError(t, err)
		state++
		unlock()
	}
	workers.Wait()
}
