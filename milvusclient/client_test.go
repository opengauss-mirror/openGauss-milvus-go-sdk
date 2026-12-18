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
	"github.com/stretchr/testify/require"
	"net"
	"testing"
	"time"
)

func TestInvalidConfig(t *testing.T) {
	for _, cfg := range []*ClientConfig{nil, {}, {DSN: "host=localhost", MaxOpenConns: -1}, {DSN: "host=localhost", Schema: "bad\x00name"}} {
		if _, err := New(context.Background(), cfg); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("expected invalid config, got %v", err)
		}
	}
}

func TestCanceledBeforeConnect(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := New(ctx, &ClientConfig{DSN: "host=127.0.0.1 port=1 sslmode=disable"}); !errors.Is(err, context.Canceled) {
		t.Fatalf("got %v", err)
	}
}

func TestHandshakeDeadlineClosesSocket(t *testing.T) {
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	defer listener.Close()
	finished := make(chan error, 1)
	go func() {
		conn, err := listener.Accept()
		if err != nil {
			finished <- err
			return
		}
		defer conn.Close()
		_ = conn.SetReadDeadline(time.Now().Add(2 * time.Second))
		buf := make([]byte, 8192)
		for {
			_, err = conn.Read(buf)
			if err != nil {
				finished <- err
				return
			}
		}
	}()
	_, port, _ := net.SplitHostPort(listener.Addr().String())
	ctx, cancel := context.WithTimeout(context.Background(), 120*time.Millisecond)
	defer cancel()
	started := time.Now()
	_, err = New(ctx, &ClientConfig{DSN: "host=127.0.0.1 port=" + port + " user=test dbname=postgres sslmode=disable", ConnectTimeout: time.Second})
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("expected deadline, got %v", err)
	}
	if time.Since(started) > time.Second {
		t.Fatal("handshake exceeded deadline")
	}
	select {
	case err = <-finished:
		if e, ok := err.(net.Error); ok && e.Timeout() {
			t.Fatal("server socket remained open")
		}
	case <-time.After(time.Second):
		t.Fatal("leaked handshake socket")
	}
}

func TestDSNConnectTimeoutCapsHandshake(t *testing.T) {
	connector, err := newBoundedConnector("host=127.0.0.1 connect_timeout=2 sslmode=disable", 5*time.Second)
	require.NoError(t, err)
	if connector.timeout != 2*time.Second {
		t.Fatalf("DSN connect_timeout ignored: %v", connector.timeout)
	}
}

type unpublishedDeadlineContext struct {
	context.Context
	deadline time.Time
}

func (c unpublishedDeadlineContext) Deadline() (time.Time, bool) { return c.deadline, true }
func TestExpiredHandshakeDeadlineBeforeContextTimer(t *testing.T) {
	ctx := unpublishedDeadlineContext{Context: context.Background(), deadline: time.Now().Add(-time.Second)}
	if !errors.Is(handshakeContextError(ctx), context.DeadlineExceeded) {
		t.Fatal("expired socket budget must not depend on context timer scheduling")
	}
}

func TestUpsertFillfactorValidation(t *testing.T) {
	factor, err := upsertFillfactor(nil)
	require.NoError(t, err)
	require.Equal(t, 100, factor)

	for _, valid := range []int{50, 75, 100} {
		v := valid
		got, err := upsertFillfactor(&v)
		require.NoError(t, err)
		require.Equal(t, valid, got)
	}
	for _, invalid := range []int{-1, 0, 49, 101} {
		v := invalid
		_, err := upsertFillfactor(&v)
		require.ErrorIs(t, err, ErrInvalidArgument)
		_, err = New(context.Background(), &ClientConfig{DSN: "host=127.0.0.1 sslmode=disable", UpsertFillfactor: &v})
		require.ErrorIs(t, err, ErrInvalidArgument)
	}
}
