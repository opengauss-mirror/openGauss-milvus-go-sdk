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
	"strconv"
	"time"

	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
)

// AnalyzeCollection refreshes planner statistics for a collection in the
// current logical database. The collection may be unloaded.
func (c *Client) AnalyzeCollection(ctx context.Context, collectionName string) error {
	const op = "AnalyzeCollection"
	if !validName(collectionName) {
		return ErrInvalidArgument
	}
	done, err := c.enterCollectionOperation(ctx, op, false)
	if err != nil {
		return err
	}
	if c.connector == nil {
		done()
		return fmt.Errorf("%w: maintenance SQL connector", ErrUnsupported)
	}
	guardContext, cancelGuard := context.WithCancel(context.WithoutCancel(ctx))
	stopStartup := context.AfterFunc(ctx, cancelGuard)
	var tx *sql.Tx
	var utility *sql.Conn
	utilityDB := sql.OpenDB(c.connector)
	utilityDB.SetMaxOpenConns(1)
	utilityDB.SetMaxIdleConns(0)
	cleanup := func() {
		stopStartup()
		if utility != nil {
			_ = utility.Close()
		}
		_ = utilityDB.Close()
		if tx != nil {
			timer := time.AfterFunc(5*time.Second, cancelGuard)
			_ = tx.Rollback()
			timer.Stop()
		}
		cancelGuard()
		done()
	}
	defer cleanup()
	// Use a short-lived independent session so a pool of one still has
	// one connection for the guard and another for top-level ANALYZE.
	utility, err = utilityDB.Conn(ctx)
	if err != nil {
		return databaseOperationError(ctx, op, err)
	}
	tx, err = c.db.BeginTx(guardContext, nil)
	if err != nil {
		return databaseOperationError(ctx, op, err)
	}
	if _, err = c.lockCurrentDatabaseTx(ctx, tx, false); err != nil {
		c.maybeEvictMetaCacheOnError(err)
		return databaseOperationError(ctx, op, err)
	}
	record, err := c.collection(ctx, tx, collectionName, false)
	if err != nil {
		c.maybeEvictMetaCacheOnError(err)
		return databaseOperationError(ctx, op, err)
	}
	oid, err := c.lockCollectionTableOID(ctx, tx, record.physical, "ACCESS SHARE")
	if err != nil {
		return databaseOperationError(ctx, op, err)
	}
	table := c.relation(record.physical)
	scope, err := readAnalyzeScope(ctx, tx, table)
	if err != nil {
		return databaseOperationError(ctx, op, fmt.Errorf("read guard identity: %w", err))
	}
	onUtility, err := readAnalyzeScope(ctx, utility, table)
	if err != nil {
		return databaseOperationError(ctx, op, fmt.Errorf("read utility identity: %w", err))
	}
	if scope.relation != oid || scope != onUtility {
		return fmt.Errorf("%w: utility session resolved a different physical collection or SQL server", ErrConflict)
	}
	duration := 5 * time.Minute
	if deadline, ok := ctx.Deadline(); ok {
		duration = min(duration, time.Until(deadline))
	}
	if err = ctx.Err(); err != nil {
		return databaseOperationError(ctx, op, err)
	}
	if duration <= 0 {
		return databaseOperationError(ctx, op, context.DeadlineExceeded)
	}
	// statement_timeout covers both waiting behind queued table DDL and
	// execution. It can be set by an ordinary SDK role.
	milliseconds := strconv.FormatInt(max(1, duration.Milliseconds()), 10)
	if _, err = utility.ExecContext(ctx, "SET statement_timeout = "+milliseconds); err != nil {
		return databaseOperationError(ctx, op, fmt.Errorf("set utility statement timeout: %w", err))
	}
	if !stopStartup() || ctx.Err() != nil {
		err = ctx.Err()
		if err == nil {
			err = context.Canceled
		}
		return databaseOperationError(ctx, op, err)
	}
	// Keep the guard while reading the top-level response, also when the
	// caller cancels. Canceling execution triggers upstream pq's watchCancel
	// on the utility session while guardContext keeps tx intact until cleanup.
	execution, abort := context.WithTimeout(context.WithoutCancel(ctx), duration+time.Second)
	defer abort()
	result := make(chan error, 1)
	go func() {
		_, err := utility.ExecContext(execution, "ANALYZE "+table)
		result <- err
	}()
	select {
	case err := <-result:
		return analyzeOperationError(ctx, op, err)
	case <-ctx.Done():
		abort()
		return analyzeOperationError(ctx, op, <-result)
	}
}

func analyzeOperationError(ctx context.Context, op string, err error) error {
	if err == nil {
		return nil
	}
	var server *pq.Error
	if ctx.Err() == nil && errors.As(err, &server) && !isTerminalError(server) && server.Code != "57014" && server.Code != "55P03" && server.Code.Class() != "08" {
		return classifyDatabaseError(ctx, op, StageAnalyze, err)
	}
	if ctx.Err() != nil {
		err = errors.Join(ctx.Err(), err)
	}
	return classifyDatabaseError(ctx, op, StageAnalyze, fmt.Errorf("%w: %w", ErrAnalyzeOutcomeUnknown, err))
}

type analyzeScope struct {
	database, schema, relation int64
	host                       string
	port                       int
	start                      time.Time
}

type analyzeScopeReader interface {
	QueryRowContext(context.Context, string, ...any) *sql.Row
}

func readAnalyzeScope(ctx context.Context, session analyzeScopeReader, table string) (analyzeScope, error) {
	var scope analyzeScope
	const query = `SELECT d.oid::bigint,r.relnamespace::bigint,r.oid::bigint,
 COALESCE(pg_catalog.inet_server_addr()::text,'local'),COALESCE(pg_catalog.inet_server_port(),0),
 pg_catalog.pg_postmaster_start_time()
 FROM pg_catalog.pg_database d CROSS JOIN pg_catalog.pg_class r
 WHERE d.datname=pg_catalog.current_database() AND r.oid=$1::pg_catalog.regclass`
	err := session.QueryRowContext(ctx, query, table).Scan(&scope.database, &scope.schema, &scope.relation, &scope.host, &scope.port, &scope.start)
	scope.start = scope.start.UTC()
	return scope, err
}
