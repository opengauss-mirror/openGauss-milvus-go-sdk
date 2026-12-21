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
	"database/sql"
	"errors"
	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
	"github.com/stretchr/testify/require"
	"os"
	"strings"
	"testing"
	"time"
)

func integrationClient(t *testing.T) *Client {
	t.Helper()
	dsn := os.Getenv("OPENGAUSS_DSN")
	require.Falsef(t, dsn == "", "%v", "OPENGAUSS_DSN is required for integration tests")
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	c, err := New(ctx, &ClientConfig{DSN: dsn, Schema: os.Getenv("OPENGAUSS_SCHEMA"), MaxOpenConns: 2, MaxIdleConns: 2})
	if err != nil {
		var failure *Error
		if errors.As(err, &failure) {
			t.Logf("connect SQLSTATE %q, cause type %T", failure.SQLState(), failure.Unwrap())
		}
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := c.Close(context.Background()); err != nil {
			t.Error(err)
		}
	})
	return c
}

func TestRealConnectionAndClose(t *testing.T) {
	c := integrationClient(t)
	version, err := c.GetServerVersion(context.Background(), NewGetServerVersionOption())
	require.Falsef(t, err != nil || !strings.Contains(version, "openGauss"), "version=%q error=%v", version, err)
	require.Falsef(t, c.Stats().MaxOpenConnections != 2, "%v", "pool limit not applied")
	for i := 0; i < 2; i++ {
		err = c.Close(context.Background())
		require.NoError(t, err)
	}
	if _, err = c.GetServerVersion(context.Background(), NewGetServerVersionOption()); !errors.Is(err, ErrClosed) {
		t.Fatalf("request after close: %v", err)
	}
	require.Falsef(t, c.Stats().OpenConnections != 0, "%v", "connections remained open")
}

func TestTLSPreferFallback(t *testing.T) {
	dsn := strings.Replace(os.Getenv("OPENGAUSS_DSN"), "sslmode=disable", "sslmode=prefer", 1)
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	c, err := New(ctx, &ClientConfig{DSN: dsn, Schema: os.Getenv("OPENGAUSS_SCHEMA")})
	require.NoError(t, err)
	defer c.Close(context.Background())
	if _, err = c.GetServerVersion(ctx, NewGetServerVersionOption()); err != nil {
		t.Fatal(err)
	}
}

func TestAModeSessionAcceptEmptyStrAcrossPools(t *testing.T) {
	c := integrationClient(t)
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	// Inspect raw server defaults without boundedConnector session configuration.
	rawConnector, err := pq.NewConnector(os.Getenv("OPENGAUSS_DSN"))
	require.NoError(t, err)
	rawDB := sql.OpenDB(rawConnector)
	defer rawDB.Close()

	var compat string
	var rawCompatOptions sql.NullString
	require.NoError(t, rawDB.QueryRowContext(ctx, "SHOW sql_compatibility").Scan(&compat))
	require.NoError(t, rawDB.QueryRowContext(ctx, "SHOW behavior_compat_options").Scan(&rawCompatOptions))

	assertSession := func(label string, queryRow func(string, ...any) *sql.Row) {
		t.Helper()
		var emptyIsNull bool
		require.NoError(t, queryRow("SELECT ''::text IS NULL").Scan(&emptyIsNull), label)
		require.False(t, emptyIsNull, "%s: empty string must not become NULL", label)

		if strings.EqualFold(strings.TrimSpace(compat), "A") {
			var opts sql.NullString
			require.NoError(t, queryRow("SHOW behavior_compat_options").Scan(&opts), label)
			got := map[string]bool{}
			for _, part := range strings.Split(opts.String, ",") {
				if trimmed := strings.TrimSpace(part); trimmed != "" {
					got[strings.ToLower(trimmed)] = true
				}
			}
			require.True(t, got[acceptEmptyStrCompatOption], "%s: behavior_compat_options=%q missing %s", label, opts.String, acceptEmptyStrCompatOption)
			for _, part := range strings.Split(rawCompatOptions.String, ",") {
				if trimmed := strings.TrimSpace(part); trimmed != "" {
					require.True(t, got[strings.ToLower(trimmed)], "%s: existing option %q was clobbered (got %q)", label, trimmed, opts.String)
				}
			}
		}
	}

	// Main pool: hold two concurrent connections so pool expansion is exercised too.
	conn1, err := c.db.Conn(ctx)
	require.NoError(t, err)
	defer conn1.Close()
	conn2, err := c.db.Conn(ctx)
	require.NoError(t, err)
	defer conn2.Close()
	assertSession("main-pool-1", func(q string, args ...any) *sql.Row { return conn1.QueryRowContext(ctx, q, args...) })
	assertSession("main-pool-2-expanded", func(q string, args ...any) *sql.Row { return conn2.QueryRowContext(ctx, q, args...) })

	// Cursor pool.
	cursorConn, err := c.cursorDB.Conn(ctx)
	require.NoError(t, err)
	defer cursorConn.Close()
	assertSession("cursor-pool", func(q string, args ...any) *sql.Row { return cursorConn.QueryRowContext(ctx, q, args...) })

	// Utility connector (used by AnalyzeCollection).
	utilityDB := sql.OpenDB(c.connector)
	defer utilityDB.Close()
	utilityConn, err := utilityDB.Conn(ctx)
	require.NoError(t, err)
	defer utilityConn.Close()
	assertSession("utility-connector", func(q string, args ...any) *sql.Row { return utilityConn.QueryRowContext(ctx, q, args...) })
}
