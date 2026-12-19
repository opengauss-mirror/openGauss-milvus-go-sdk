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
	"fmt"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
	"google.golang.org/grpc"
	"net"
	"strings"
	"sync"
	"time"
)

// ClientConfig configures a private SQL connection pool, not a Milvus endpoint.
type ClientConfig struct {
	DSN              string
	Schema           string
	MaxOpenConns     int
	MaxIdleConns     int
	ConnMaxLifetime  time.Duration
	ConnectTimeout   time.Duration
	UpsertFillfactor *int
}

type metaTableKey struct {
	schema string
	table  string
}

// Client owns its SQL pool and accepts official Milvus option interfaces.
type Client struct {
	db           *sql.DB
	cursorDB     *sql.DB
	queryCursors map[*sqlQueryCursor]struct{}
	schema       string
	baseSchema   string
	databaseName string
	route        routeGate
	mu           sync.Mutex
	closing      bool
	active       sync.WaitGroup
	done         chan struct{}
	closeErr     error
	catalogGate  chan struct{}
	catalogReady bool
	metaMu       sync.RWMutex
	metaReady    map[metaTableKey]bool
	fillfactor   int
	connector    *boundedConnector
}

func New(ctx context.Context, config *ClientConfig) (*Client, error) {
	if config == nil || strings.TrimSpace(config.DSN) == "" {
		return nil, fmt.Errorf("%w: DSN is required", ErrInvalidArgument)
	}
	cfg := *config
	if cfg.Schema == "" {
		cfg.Schema = "milvus_go"
	}
	if strings.TrimSpace(cfg.Schema) == "" || strings.ContainsRune(cfg.Schema, 0) || len(cfg.Schema) > 63 || cfg.MaxOpenConns < 0 || cfg.MaxIdleConns < 0 || cfg.ConnMaxLifetime < 0 || cfg.ConnectTimeout < 0 {
		return nil, fmt.Errorf("%w: invalid pool, timeout or schema", ErrInvalidArgument)
	}
	if cfg.MaxOpenConns == 0 {
		cfg.MaxOpenConns = 16
	}
	if cfg.MaxIdleConns > cfg.MaxOpenConns {
		return nil, fmt.Errorf("%w: idle connections exceed maximum", ErrInvalidArgument)
	}
	if cfg.ConnectTimeout == 0 {
		cfg.ConnectTimeout = 10 * time.Second
	}
	fillfactor, err := upsertFillfactor(cfg.UpsertFillfactor)
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, connectOperationError(ctx, err)
	}
	connector, err := newBoundedConnector(cfg.DSN, cfg.ConnectTimeout)
	if err != nil {
		return nil, fmt.Errorf("%w: invalid openGauss DSN", ErrInvalidArgument)
	}
	db := sql.OpenDB(connector)
	db.SetMaxOpenConns(cfg.MaxOpenConns)
	db.SetMaxIdleConns(cfg.MaxIdleConns)
	db.SetConnMaxLifetime(cfg.ConnMaxLifetime)
	initCtx, cancel := context.WithTimeout(ctx, connector.timeout)
	defer cancel()
	if err = db.PingContext(initCtx); err != nil {
		_ = db.Close()
		return nil, connectOperationError(initCtx, err)
	}
	cursorDB := sql.OpenDB(connector)
	cursorDB.SetMaxOpenConns(cfg.MaxOpenConns)
	cursorDB.SetMaxIdleConns(cfg.MaxIdleConns)
	cursorDB.SetConnMaxLifetime(cfg.ConnMaxLifetime)
	return &Client{db: db, cursorDB: cursorDB, queryCursors: make(map[*sqlQueryCursor]struct{}), schema: cfg.Schema, baseSchema: cfg.Schema, databaseName: "default", done: make(chan struct{}), catalogGate: make(chan struct{}, 1), metaReady: make(map[metaTableKey]bool), fillfactor: fillfactor, connector: connector}, nil
}

func upsertFillfactor(override *int) (int, error) {
	fillfactor := 100
	if override != nil {
		fillfactor = *override
	}
	if fillfactor < 50 || fillfactor > 100 {
		return 0, fmt.Errorf("%w: upsert_fillfactor must be between 50 and 100", ErrInvalidArgument)
	}
	return fillfactor, nil
}

func (c *Client) enter(ctx context.Context, op string) (func(), error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closing {
		return nil, ErrClosed
	}
	if err := ctx.Err(); err != nil {
		return nil, databaseOperationError(ctx, op, err)
	}
	c.active.Add(1)
	return c.active.Done, nil
}

// Close prevents new operations, drains accepted work and closes owned connections.
// If ctx expires, draining continues; a later Close can wait for completion.
func (c *Client) Close(ctx context.Context) error {
	c.mu.Lock()
	if !c.closing {
		c.closing = true
		cursors := make([]*sqlQueryCursor, 0, len(c.queryCursors))
		for cursor := range c.queryCursors {
			cursors = append(cursors, cursor)
		}
		go func() {
			for _, cursor := range cursors {
				_ = cursor.Close()
			}
			c.active.Wait()
			err := ignoreClosedPoolError(c.db.Close())
			if c.cursorDB != nil {
				err = errors.Join(err, ignoreClosedPoolError(c.cursorDB.Close()))
			}
			c.mu.Lock()
			c.closeErr = err
			c.mu.Unlock()
			close(c.done)
		}()
	}
	c.mu.Unlock()
	select {
	case <-c.done:
		c.mu.Lock()
		defer c.mu.Unlock()
		return c.closeErr
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (c *Client) Stats() sql.DBStats { return c.db.Stats() }

func ignoreClosedPoolError(err error) error {
	if errors.Is(err, net.ErrClosed) {
		return nil
	}
	return err
}

type GetServerVersionOption = official.GetServerVersionOption

var NewGetServerVersionOption = official.NewGetServerVersionOption

func (c *Client) GetServerVersion(ctx context.Context, option GetServerVersionOption, callOptions ...grpc.CallOption) (string, error) {
	if _, err := checkedRequest(option, callOptions); err != nil {
		return "", err
	}
	release, err := c.enter(ctx, "GetServerVersion")
	if err != nil {
		return "", err
	}
	defer release()
	var version string
	err = c.db.QueryRowContext(ctx, "SELECT version()").Scan(&version)
	return version, databaseOperationError(ctx, "GetServerVersion", err)
}
