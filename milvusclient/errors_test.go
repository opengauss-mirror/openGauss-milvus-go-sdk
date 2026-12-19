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
	"database/sql/driver"
	"encoding/binary"
	"fmt"
	"io"
	"net"
	"strings"
	"syscall"
	"testing"
	"time"

	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
	"github.com/stretchr/testify/require"
)

type stubTimeoutError struct {
	msg string
}

func (e stubTimeoutError) Error() string   { return e.msg }
func (e stubTimeoutError) Timeout() bool   { return true }
func (e stubTimeoutError) Temporary() bool { return true }

func TestStructuredSanitizedDiagnostics(t *testing.T) {
	const (
		secretPass = "S3cr3tP@ssw0rd!"
		secretHost = "db.internal.secret.local"
		secretIP   = "10.200.30.40"
		secretPort = "25488"
		secretUser = "priv_admin_user"
		secretRow  = "row-pii-ssn-999-88-7777"
		secretDSN  = "postgres://priv_admin_user:S3cr3tP@ssw0rd!@10.200.30.40:25488/prod_db"
	)
	secrets := []string{secretPass, secretHost, secretIP, secretPort, secretUser, secretRow, secretDSN}

	expiredCtx, expireFn := context.WithDeadline(context.Background(), time.Now().Add(-time.Second))
	defer expireFn()

	cases := []struct {
		name           string
		err            error
		wantIs         []error
		wantOp         string
		wantStage      string
		wantKind       error
		wantState      string
		connectionLost bool
		timedOut       bool
		diagContains   []string
	}{
		{
			name: "auth failure 28P01",
			err: connectOperationError(context.Background(), fmt.Errorf("failed to connect to `host=%s port=%s user=%s`: %w",
				secretHost, secretPort, secretUser,
				&pq.Error{Severity: "FATAL", Code: "28P01", Message: "password authentication failed for user " + secretUser + " password=" + secretPass})),
			wantIs: []error{ErrDatabase}, wantOp: "connect", wantStage: StageConnect, wantKind: ErrDatabase, wantState: "28P01",
			diagContains: []string{"authentication", "28p01"},
		},
		{
			name:         "auth failure without SQLSTATE",
			err:          connectOperationError(context.Background(), fmt.Errorf("connect %s: Invalid username/password,login denied. user=%s", secretDSN, secretUser)),
			wantStage:    StageConnect,
			diagContains: []string{"authentication"},
		},
		{
			name:      "dial timeout",
			err:       connectOperationError(context.Background(), stubTimeoutError{msg: fmt.Sprintf("dial tcp %s:%s: i/o timeout (%s)", secretIP, secretPort, secretDSN)}),
			wantIs:    []error{context.DeadlineExceeded},
			wantStage: StageConnect, wantKind: context.DeadlineExceeded, timedOut: true,
			diagContains: []string{"timed out"},
		},
		{
			name:         "connection refused",
			err:          connectOperationError(context.Background(), &net.OpError{Op: "dial", Net: "tcp", Addr: &net.TCPAddr{IP: net.ParseIP(secretIP), Port: 25488}, Err: syscall.ECONNREFUSED}),
			wantIs:       []error{ErrDatabase},
			wantStage:    StageConnect,
			diagContains: []string{"refused"},
		},
		{
			name:   "execution timeout via context deadline",
			err:    databaseOperationError(expiredCtx, "Query", &pq.Error{Code: "57014", Message: "canceling statement due to user request on value " + secretRow}),
			wantIs: []error{context.DeadlineExceeded},
			wantOp: "Query", wantStage: StageExecute, wantKind: context.DeadlineExceeded, wantState: "57014", timedOut: true,
			diagContains: []string{"timed out"},
		},
		{
			name:      "execution timeout via server statement_timeout 57014",
			err:       databaseOperationError(context.Background(), "Search", &pq.Error{Code: "57014", Message: "canceling statement due to statement timeout while reading " + secretRow}),
			wantIs:    []error{ErrDatabase},
			wantStage: StageExecute, wantState: "57014", timedOut: true,
			diagContains: []string{"timed out"},
		},
		{
			name:      "query canceled 57014",
			err:       databaseOperationError(context.Background(), "Query", &pq.Error{Code: "57014", Message: "canceling statement due to user request for " + secretRow}),
			wantIs:    []error{ErrDatabase},
			wantStage: StageExecute, wantState: "57014",
			diagContains: []string{"canceled"},
		},
		{
			name:      "lock unavailable 55P03 NOWAIT",
			err:       databaseOperationError(context.Background(), "Insert", &pq.Error{Code: "55P03", Message: "could not obtain lock on relation for " + secretRow}),
			wantIs:    []error{ErrDatabase},
			wantStage: StageExecute, wantState: "55P03",
			diagContains: []string{"lock unavailable"},
		},
		{
			name:      "lock unavailable 55P03 lock_timeout",
			err:       databaseOperationError(context.Background(), "Insert", &pq.Error{Code: "55P03", Message: "Lock wait timeout: thread 1 on relation " + secretRow}),
			wantStage: StageExecute, wantState: "55P03", timedOut: true,
			diagContains: []string{"lock unavailable"},
		},
		{
			name:      "disconnect/08006",
			err:       databaseOperationError(context.Background(), "Insert", &pq.Error{Severity: "FATAL", Code: "08006", Message: "connection failure " + secretHost}),
			wantIs:    []error{ErrDatabase},
			wantStage: StageExecute, wantState: "08006", connectionLost: true,
			diagContains: []string{"connection lost"},
		},
		{
			name:      "disconnect/57P01",
			err:       databaseOperationError(context.Background(), "Insert", &pq.Error{Severity: "FATAL", Code: "57P01", Message: "terminating connection due to administrator command " + secretUser}),
			wantIs:    []error{ErrDatabase},
			wantStage: StageExecute, wantState: "57P01", connectionLost: true,
			diagContains: []string{"connection lost"},
		},
		{
			name:      "disconnect/57P02",
			err:       databaseOperationError(context.Background(), "Insert", &pq.Error{Severity: "FATAL", Code: "57P02", Message: "crash shutdown " + secretRow}),
			wantIs:    []error{ErrDatabase},
			wantStage: StageExecute, wantState: "57P02", connectionLost: true,
			diagContains: []string{"connection lost"},
		},
		{
			name:      "disconnect/EOF",
			err:       databaseOperationError(context.Background(), "Insert", fmt.Errorf("read %s:%s: %w", secretIP, secretPort, io.EOF)),
			wantIs:    []error{ErrDatabase},
			wantStage: StageExecute, connectionLost: true,
			diagContains: []string{"connection lost"},
		},
		{
			name:      "disconnect/ErrBadConn",
			err:       databaseOperationError(context.Background(), "Insert", fmt.Errorf("conn %s: %w", secretHost, driver.ErrBadConn)),
			wantIs:    []error{ErrDatabase},
			wantStage: StageExecute, connectionLost: true,
			diagContains: []string{"connection lost"},
		},
		{
			name:      "disconnect/ECONNRESET",
			err:       databaseOperationError(context.Background(), "Insert", fmt.Errorf("read %s: %w", secretIP, syscall.ECONNRESET)),
			wantIs:    []error{ErrDatabase},
			wantStage: StageExecute, connectionLost: true,
			diagContains: []string{"connection lost"},
		},
		{
			name:      "commit disconnect retains ErrCommitUnknown",
			err:       commitOperationError(context.Background(), "Upsert", fmt.Errorf("write %s:%s: %w", secretIP, secretPort, io.EOF)),
			wantIs:    []error{ErrCommitUnknown, ErrDatabase},
			wantStage: StageCommit, connectionLost: true,
			diagContains: []string{"commit outcome may be unknown"},
		},
		{
			name:      "permission denied 42501",
			err:       databaseOperationError(context.Background(), "Insert", &pq.Error{Code: "42501", Message: "denied for " + secretUser + " value=" + secretRow}),
			wantIs:    []error{ErrPermissionDenied, ErrDatabase},
			wantStage: StageExecute, wantState: "42501",
		},
		{
			name:      "read-only 25006",
			err:       databaseOperationError(context.Background(), "Insert", &pq.Error{Code: "25006", Message: "denied for " + secretUser + " value=" + secretRow}),
			wantIs:    []error{ErrPermissionDenied, ErrDatabase},
			wantStage: StageExecute, wantState: "25006",
		},
		{
			name:      "row data in 23505 never leaks",
			err:       databaseOperationError(context.Background(), "Insert", &pq.Error{Code: "23505", Message: "duplicate key value violates unique constraint", Detail: "Key (id)=(" + secretRow + ") already exists."}),
			wantIs:    []error{ErrConflict},
			wantStage: StageExecute, wantState: "23505",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var sdkErr *Error
			require.ErrorAs(t, tc.err, &sdkErr)
			for _, target := range tc.wantIs {
				require.ErrorIs(t, tc.err, target)
			}
			if tc.wantOp != "" {
				require.Equal(t, tc.wantOp, sdkErr.Op)
			}
			require.Equal(t, tc.wantStage, sdkErr.Stage)
			if tc.wantKind != nil {
				require.Equal(t, tc.wantKind, sdkErr.Kind)
			}
			require.Equal(t, tc.wantState, sdkErr.SQLState())
			require.Equal(t, tc.connectionLost, sdkErr.ConnectionLost)
			require.Equal(t, tc.timedOut, sdkErr.TimedOut)
			for _, sub := range tc.diagContains {
				require.Contains(t, strings.ToLower(sdkErr.Diagnostic), sub)
			}
			for _, text := range []string{tc.err.Error(), sdkErr.Diagnostic} {
				for _, sensitive := range secrets {
					require.NotContains(t, text, sensitive, "leaked sensitive value %q in %q", sensitive, text)
				}
			}
		})
	}
}

func assertConnectDiag(t *testing.T, err error, wantIs error, wantState string, wantTimedOut bool, wantDiagSubstr string, redacted ...string) {
	t.Helper()
	require.Error(t, err)
	var sdkErr *Error
	require.ErrorAs(t, err, &sdkErr)
	if wantIs != nil {
		require.ErrorIs(t, err, wantIs)
	}
	require.Equal(t, StageConnect, sdkErr.Stage)
	if wantState != "" {
		require.Equal(t, wantState, sdkErr.SQLState())
	}
	require.False(t, sdkErr.ConnectionLost)
	require.Equal(t, wantTimedOut, sdkErr.TimedOut)
	require.Contains(t, strings.ToLower(sdkErr.Diagnostic), wantDiagSubstr)
	for _, text := range []string{err.Error(), sdkErr.Diagnostic} {
		for _, sensitive := range redacted {
			require.NotContains(t, text, sensitive)
		}
	}
}

func TestConnectStructuredDiagnosticsOverTCP(t *testing.T) {
	t.Run("connection refused", func(t *testing.T) {
		listener, err := net.Listen("tcp", "127.0.0.1:0")
		require.NoError(t, err)
		addr := listener.Addr().String()
		require.NoError(t, listener.Close())
		_, port, err := net.SplitHostPort(addr)
		require.NoError(t, err)

		const secret = "RefusedSecretPass99"
		_, err = New(context.Background(), &ClientConfig{
			DSN:            "host=127.0.0.1 port=" + port + " user=refused_user password=" + secret + " dbname=postgres sslmode=disable",
			ConnectTimeout: 2 * time.Second,
		})
		assertConnectDiag(t, err, nil, "", false, "refused", secret, "127.0.0.1", port, "refused_user")
	})

	t.Run("server 28P01 auth failure", func(t *testing.T) {
		listener, err := net.Listen("tcp", "127.0.0.1:0")
		require.NoError(t, err)
		defer listener.Close()

		const secret = "AuthFailSecret88!"
		done := make(chan struct{})
		go func() {
			defer close(done)
			peer, err := listener.Accept()
			if err != nil {
				return
			}
			defer peer.Close()
			_ = peer.SetDeadline(time.Now().Add(2 * time.Second))
			hdr := make([]byte, 4)
			if _, err := io.ReadFull(peer, hdr); err != nil {
				return
			}
			body := make([]byte, int(binary.BigEndian.Uint32(hdr))-4)
			if _, err := io.ReadFull(peer, body); err != nil {
				return
			}
			msg := "SFATAL\x00C28P01\x00MInvalid username/password,login denied. password=" + secret + "\x00\x00"
			frame := binary.BigEndian.AppendUint32([]byte{'E'}, uint32(len(msg)+4))
			_, _ = peer.Write(append(frame, msg...))
		}()

		_, port, err := net.SplitHostPort(listener.Addr().String())
		require.NoError(t, err)
		_, err = New(context.Background(), &ClientConfig{
			DSN:            "host=127.0.0.1 port=" + port + " user=auth_user password=" + secret + " dbname=postgres sslmode=disable",
			ConnectTimeout: 2 * time.Second,
		})
		<-done
		assertConnectDiag(t, err, nil, "28P01", false, "authentication", secret, "127.0.0.1", port, "auth_user")
	})

	t.Run("connect timeout via ConnectTimeout without parent deadline", func(t *testing.T) {
		listener, err := net.Listen("tcp", "127.0.0.1:0")
		require.NoError(t, err)
		defer listener.Close()

		go func() {
			peer, err := listener.Accept()
			if err != nil {
				return
			}
			defer peer.Close()
			_ = peer.SetReadDeadline(time.Now().Add(2 * time.Second))
			_, _ = io.Copy(io.Discard, peer)
		}()

		_, port, err := net.SplitHostPort(listener.Addr().String())
		require.NoError(t, err)
		_, err = New(context.Background(), &ClientConfig{
			DSN:            "host=127.0.0.1 port=" + port + " user=timeout_user password=secret_timeout dbname=postgres sslmode=disable",
			ConnectTimeout: 120 * time.Millisecond,
		})
		assertConnectDiag(t, err, context.DeadlineExceeded, "", true, "timed out", "secret_timeout", "127.0.0.1")
	})
}

func TestPreSQLContextErrorsStructuredWrapping(t *testing.T) {
	canceledCtx, cancelFn := context.WithCancel(context.Background())
	cancelFn()
	expiredCtx, expireFn := context.WithDeadline(context.Background(), time.Now().Add(-time.Second))
	defer expireFn()

	assertCtxError := func(t *testing.T, err error, wantOp string, wantErr error, wantTimedOut bool) {
		t.Helper()
		require.Error(t, err)
		var sdkErr *Error
		require.ErrorAs(t, err, &sdkErr)
		require.ErrorIs(t, err, wantErr)
		require.Equal(t, wantOp, sdkErr.Op)
		require.Equal(t, StageExecute, sdkErr.Stage)
		require.Equal(t, wantErr, sdkErr.Kind)
		require.Equal(t, wantTimedOut, sdkErr.TimedOut)
		require.False(t, sdkErr.ConnectionLost)
		require.NotEmpty(t, sdkErr.Diagnostic)
	}

	c := new(Client)
	enterOps := []struct {
		op   string
		call func(context.Context) error
	}{
		{"GetServerVersion", func(ctx context.Context) error {
			_, err := c.GetServerVersion(ctx, NewGetServerVersionOption())
			return err
		}},
		{"AnalyzeCollection", func(ctx context.Context) error { return c.AnalyzeCollection(ctx, "items") }},
		{"HasCollection", func(ctx context.Context) error {
			_, err := c.HasCollection(ctx, NewHasCollectionOption("items"))
			return err
		}},
		{"ListDatabase", func(ctx context.Context) error { _, err := c.ListDatabase(ctx, NewListDatabaseOption()); return err }},
		{"CreateDatabase", func(ctx context.Context) error { return c.CreateDatabase(ctx, NewCreateDatabaseOption("db1")) }},
		{"UseDatabase", func(ctx context.Context) error { return c.UseDatabase(ctx, NewUseDatabaseOption("default")) }},
		{"QueryIterator", func(ctx context.Context) error {
			_, err := c.QueryIterator(ctx, NewQueryIteratorOption("items"))
			return err
		}},
		{"QueryIterator.Next", func(ctx context.Context) error {
			cur := &sqlQueryCursor{client: c, ctx: context.Background(), gate: make(chan struct{}, 1)}
			_, err := cur.Next(ctx)
			return err
		}},
		{"Iterator.Next", func(ctx context.Context) error {
			fixed := &fixedResultIterator{client: c}
			_, err := fixed.Next(ctx)
			return err
		}},
	}
	for _, tc := range []struct {
		name     string
		ctx      context.Context
		wantErr  error
		timedOut bool
	}{
		{"canceled", canceledCtx, context.Canceled, false},
		{"expired", expiredCtx, context.DeadlineExceeded, true},
	} {
		t.Run("enter/"+tc.name, func(t *testing.T) {
			for _, op := range enterOps {
				assertCtxError(t, op.call(tc.ctx), op.op, tc.wantErr, tc.timedOut)
			}
		})
	}

	t.Run("route gate wait timeout wraps structured error", func(t *testing.T) {
		blocked := new(Client)
		unlockWrite, err := blocked.route.write(context.Background())
		require.NoError(t, err)
		defer unlockWrite()

		for _, op := range []struct {
			name string
			call func(context.Context) error
		}{
			{"HasCollection", func(ctx context.Context) error {
				_, err := blocked.HasCollection(ctx, NewHasCollectionOption("items"))
				return err
			}},
			{"ListDatabase", func(ctx context.Context) error {
				_, err := blocked.ListDatabase(ctx, NewListDatabaseOption())
				return err
			}},
			{"CreateDatabase", func(ctx context.Context) error {
				return blocked.CreateDatabase(ctx, NewCreateDatabaseOption("db_blocked"))
			}},
			{"UseDatabase", func(ctx context.Context) error { return blocked.UseDatabase(ctx, NewUseDatabaseOption("default")) }},
		} {
			shortCtx, cancel := context.WithTimeout(context.Background(), 15*time.Millisecond)
			assertCtxError(t, op.call(shortCtx), op.name, context.DeadlineExceeded, true)
			cancel()
		}
	})

	t.Run("query cursor startup, gate wait, and lifetime expiry wrap structured error", func(t *testing.T) {
		curExpired := &sqlQueryCursor{client: c, ctx: expiredCtx, gate: make(chan struct{}, 1)}
		assertCtxError(t, curExpired.startupError(context.Background(), "QueryIterator", context.Canceled), "QueryIterator", context.DeadlineExceeded, true)

		_, err := curExpired.Next(context.Background())
		assertCtxError(t, err, "QueryIterator.Next", context.DeadlineExceeded, true)

		curBusy := &sqlQueryCursor{client: c, ctx: context.Background(), gate: make(chan struct{}, 1)}
		curBusy.gate <- struct{}{}
		waitCtx, waitCancel := context.WithTimeout(context.Background(), 15*time.Millisecond)
		defer waitCancel()
		_, err = curBusy.Next(waitCtx)
		assertCtxError(t, err, "QueryIterator.Next", context.DeadlineExceeded, true)
	})
}

func TestTerminalErrorAndFailedTxCommitClassification(t *testing.T) {
	require.False(t, isTerminalError(nil))
	require.False(t, isTerminalError(&pq.Error{Severity: "ERROR", Code: "23514"}))
	require.True(t, isTerminalError(&pq.Error{Severity: "FATAL", Code: "57P01"}))
	require.True(t, isTerminalError(&pq.Error{Severity: pq.Epanic, Code: "XX000"}))

	err := commitOperationError(context.Background(), "Insert", pq.ErrInFailedTransaction)
	var sdkErr *Error
	require.ErrorAs(t, err, &sdkErr)
	require.Equal(t, StageCommit, sdkErr.Stage)
	require.ErrorIs(t, err, pq.ErrInFailedTransaction)
	require.NotErrorIs(t, err, ErrCommitUnknown)
}
