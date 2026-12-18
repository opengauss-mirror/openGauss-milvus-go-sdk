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
	"fmt"
	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
	"io"
	"net"
	"strings"
	"sync/atomic"
	"time"
)

type boundedConnector struct {
	config  *pq.Config
	timeout time.Duration
}

func newBoundedConnector(dsn string, timeout time.Duration) (*boundedConnector, error) {
	cfg, err := pq.ParseConfig(dsn)
	if err != nil {
		return nil, err
	}
	if cfg.ConnectTimeout > 0 && cfg.ConnectTimeout < timeout {
		timeout = cfg.ConnectTimeout
	}
	return &boundedConnector{config: cfg, timeout: timeout}, nil
}
func (c *boundedConnector) Driver() driver.Driver { return &pq.Driver{} }
func (c *boundedConnector) Connect(parent context.Context) (driver.Conn, error) {
	ctx, cancel := context.WithTimeout(parent, c.timeout)
	defer cancel()
	cfg := c.config.Copy()
	var sockets []net.Conn
	var stops []func() bool
	var physical *physicalConn
	// pq expands all hosts before dialing serially. Count extra IPs as
	// attempts too, alongside the configured hosts and TLS fallbacks.
	remaining := 1 + len(cfg.Fallbacks)
	lookup := cfg.LookupFunc
	cfg.LookupFunc = func(ctx context.Context, host string) ([]string, error) {
		ips, err := lookup(ctx, host)
		remaining += len(ips) - 1
		return ips, err
	}
	deadline, _ := ctx.Deadline()
	dial := cfg.DialFunc
	handshakeDone := make(chan struct{})
	cfg.DialFunc = func(callCtx context.Context, network, address string) (net.Conn, error) {
		select {
		case <-handshakeDone:
			// The driver has already marked this connection bad. Unblock its
			// pending I/O before attempting the independent cancellation dial.
			_ = physical.Close()
			conn, err := dial(callCtx, network, address)
			if err != nil {
				return nil, err
			}
			if deadline, ok := callCtx.Deadline(); ok {
				if err := conn.SetDeadline(deadline); err != nil {
					_ = conn.Close()
					return nil, err
				}
			}
			stop := context.AfterFunc(callCtx, func() { _ = conn.Close() })
			return &cancelConn{Conn: conn, stop: stop}, nil
		default:
		}
		attempt := deadline
		if remaining > 1 {
			now := time.Now()
			attempt = now.Add(deadline.Sub(now) / time.Duration(remaining))
			var cancelDial context.CancelFunc
			callCtx, cancelDial = context.WithDeadline(callCtx, attempt)
			defer cancelDial()
		}
		remaining--
		conn, err := dial(callCtx, network, address)
		if err != nil {
			return nil, err
		}
		physical = &physicalConn{Conn: conn}
		conn = physical
		sockets = append(sockets, conn)
		if err = conn.SetDeadline(attempt); err != nil {
			_ = conn.Close()
			return nil, err
		}
		stops = append(stops, context.AfterFunc(ctx, func() { _ = conn.Close() }))
		return conn, nil
	}
	connector, err := pq.NewConnectorConfig(cfg)
	if err != nil {
		return nil, err
	}
	conn, err := connector.Connect(ctx)
	connected := err == nil && !isNil(conn)
	close(handshakeDone)
	if connected {
		// Address selection is complete. Session setup gets the remaining
		// overall budget even when the first handshake succeeded.
		if err = physical.SetDeadline(deadline); err == nil {
			err = configureSQLSession(ctx, conn)
		}
	}
	for _, stop := range stops {
		stop()
	}
	if contextErr := handshakeContextError(ctx); contextErr != nil {
		err = contextErr
	}
	if err != nil {
		for _, socket := range sockets {
			_ = socket.Close()
		}
		if connected {
			_ = conn.Close()
		}
		return nil, err
	}
	if len(sockets) > 0 {
		if err = sockets[len(sockets)-1].SetDeadline(time.Time{}); err != nil {
			for _, owned := range sockets {
				_ = owned.Close()
			}
			if connected {
				_ = conn.Close()
			}
			return nil, err
		}
	}
	return &transactionConnector{sqlDriverConn: conn.(sqlDriverConn), physical: physical}, nil
}

// Embed only interfaces implemented by the fixed driver; in particular it has
// no SessionResetter. Transaction and row lifetimes remain owned by the driver.
type sqlDriverConn interface {
	driver.Conn
	driver.Pinger
	driver.Queryer
	driver.Execer
	driver.QueryerContext
	driver.ExecerContext
	driver.ConnBeginTx
	driver.ConnPrepareContext
}

type physicalConn struct {
	net.Conn
	closed atomic.Bool
}

func (c *physicalConn) Close() error {
	c.closed.Store(true)
	return c.Conn.Close()
}

type cancelConn struct {
	net.Conn
	stop func() bool
}

func (c *cancelConn) Close() error {
	c.stop()
	return c.Conn.Close()
}

type transactionConnector struct {
	sqlDriverConn
	physical *physicalConn
}

func (c *transactionConnector) IsValid() bool { return !c.physical.closed.Load() }

func (c *transactionConnector) BeginTx(ctx context.Context, opts driver.TxOptions) (driver.Tx, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	finished := make(chan struct{})
	stop := context.AfterFunc(ctx, func() {
		_ = c.physical.Close()
		close(finished)
	})
	tx, err := c.sqlDriverConn.BeginTx(ctx, opts)
	if !stop() {
		// Join an already started callback before handing ownership back.
		<-finished
		if err == nil {
			_ = tx.Rollback()
		}
		return nil, ctx.Err()
	}
	return tx, err
}

const acceptEmptyStrCompatOption = "accept_empty_str"

func configureSQLSession(ctx context.Context, conn driver.Conn) error {
	queryer, ok := conn.(driver.QueryerContext)
	if !ok {
		return fmt.Errorf("connector: driver connection does not support QueryContext")
	}
	compat, err := queryDriverString(ctx, queryer, "SHOW sql_compatibility")
	if err != nil {
		return err
	}
	if !strings.EqualFold(strings.TrimSpace(compat), "A") {
		return nil
	}
	options, err := queryDriverString(ctx, queryer, "SHOW behavior_compat_options")
	if err != nil {
		return err
	}
	updated, changed := appendBehaviorCompatOption(options, acceptEmptyStrCompatOption)
	if !changed {
		return nil
	}
	_, err = queryDriverString(ctx, queryer, "SELECT pg_catalog.set_config('behavior_compat_options', $1, false)", driver.NamedValue{Ordinal: 1, Value: updated})
	return err
}

func appendBehaviorCompatOption(current, target string) (string, bool) {
	var options []string
	for _, part := range strings.Split(current, ",") {
		trimmed := strings.TrimSpace(part)
		if trimmed == "" {
			continue
		}
		if strings.EqualFold(trimmed, target) {
			return current, false
		}
		options = append(options, trimmed)
	}
	options = append(options, target)
	return strings.Join(options, ","), true
}

func queryDriverString(ctx context.Context, queryer driver.QueryerContext, query string, args ...driver.NamedValue) (string, error) {
	rows, err := queryer.QueryContext(ctx, query, args)
	if err != nil {
		return "", err
	}
	values := make([]driver.Value, 1)
	nextErr := rows.Next(values)
	closeErr := rows.Close()
	if nextErr != nil {
		if nextErr == io.EOF {
			return "", fmt.Errorf("session configuration query returned no rows")
		}
		return "", nextErr
	}
	if closeErr != nil {
		return "", closeErr
	}
	switch v := values[0].(type) {
	case nil:
		return "", nil
	case string:
		return v, nil
	case []byte:
		return string(v), nil
	default:
		return "", fmt.Errorf("unexpected session configuration value type %T", values[0])
	}
}

func handshakeContextError(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	// A socket deadline can fire before the context timer publishes its error.
	if deadline, ok := ctx.Deadline(); ok && !time.Now().Before(deadline) {
		return context.DeadlineExceeded
	}
	return nil
}
