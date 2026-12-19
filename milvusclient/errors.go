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

// Package milvusclient provides a SQL-backed subset of the Milvus Go API.
package milvusclient

import (
	"context"
	"database/sql"
	"database/sql/driver"
	"errors"
	"fmt"
	"io"
	"net"
	"strings"
	"syscall"

	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
)

var (
	ErrUnsupported           = errors.New("unsupported Milvus operation or parameter")
	ErrInvalidArgument       = errors.New("invalid Milvus argument")
	ErrClosed                = errors.New("Milvus SQL client is closed")
	ErrNotFound              = errors.New("Milvus object not found")
	ErrConflict              = errors.New("Milvus object already exists or conflicts")
	ErrPermissionDenied      = errors.New("openGauss permission denied")
	ErrDatabase              = errors.New("openGauss operation failed")
	ErrCommitUnknown         = errors.New("openGauss commit outcome is unknown")
	ErrAnalyzeOutcomeUnknown = errors.New("openGauss analyze outcome is unknown")
)

// Lifecycle stage values exposed by Error.Stage.
const (
	StageConnect = "connect"
	StageExecute = "execute"
	StageCommit  = "commit"
	StageAnalyze = "analyze"
)

// Error keeps the original cause available while exposing structured, sanitized
// diagnostics without leaking credentials, endpoints, or business row values.
type Error struct {
	Op             string
	Stage          string
	Kind           error
	Cause          error
	ConnectionLost bool
	TimedOut       bool
	Diagnostic     string
	sqlState       string
}

func connectOperationError(ctx context.Context, err error) error {
	if err == nil {
		return nil
	}
	return classifyDatabaseError(ctx, "connect", StageConnect, err)
}

func isTerminalError(server *pq.Error) bool {
	return server != nil && (server.Fatal() || server.Severity == pq.Epanic)
}

func commitOperationError(ctx context.Context, op string, err error) error {
	if err == nil {
		return nil
	}
	if errors.Is(err, sql.ErrTxDone) || errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) || errors.Is(err, pq.ErrInFailedTransaction) {
		return classifyDatabaseError(ctx, op, StageCommit, err)
	}
	var server *pq.Error
	if errors.As(err, &server) && !isTerminalError(server) && server.Code.Class() != "08" {
		return classifyDatabaseError(context.WithoutCancel(ctx), op, StageCommit, err)
	}
	return classifyDatabaseError(ctx, op, StageCommit, fmt.Errorf("%w: %w", ErrCommitUnknown, err))
}

func (e *Error) Error() string {
	base := e.Op + ": " + e.Kind.Error()
	if e.Diagnostic != "" {
		return base + " (" + e.Diagnostic + ")"
	}
	return base
}

func (e *Error) Unwrap() error { return e.Cause }

func (e *Error) Is(target error) bool {
	if target == e.Kind {
		return true
	}
	return e.Kind == ErrPermissionDenied && target == ErrDatabase
}

func (e *Error) SQLState() string {
	if e.sqlState != "" {
		return e.sqlState
	}
	var p *pq.Error
	if errors.As(e.Cause, &p) {
		return string(p.Code)
	}
	return ""
}

func databaseError(op string, err error) error {
	if err == nil {
		return nil
	}
	return classifyDatabaseError(context.Background(), op, StageExecute, err)
}

func isNetTimeout(err error) bool {
	var netErr net.Error
	return errors.As(err, &netErr) && netErr.Timeout()
}

func formatDiagnostic(prefix, sqlState, suffix string) string {
	text := prefix + suffix
	if sqlState != "" {
		text += " (SQLSTATE " + sqlState + ")"
	}
	return text
}

func classifyDatabaseError(ctx context.Context, op, stage string, err error) error {
	if err == nil {
		return nil
	}
	var existing *Error
	if errors.As(err, &existing) && existing.Stage != "" {
		return err
	}
	var ctxErr error
	if ctx != nil {
		ctxErr = ctx.Err()
	}

	var pe *pq.Error
	hasPQ := errors.As(err, &pe)
	sqlState := ""
	rawMsg := ""
	if hasPQ {
		sqlState = string(pe.Code)
		rawMsg = pe.Message
	} else {
		rawMsg = err.Error()
	}
	lowerMsg := strings.ToLower(rawMsg)

	isAuth := strings.HasPrefix(sqlState, "28") ||
		(stage == StageConnect && sqlState == "" &&
			(strings.Contains(lowerMsg, "invalid username/password") ||
				strings.Contains(lowerMsg, "password authentication failed") ||
				strings.Contains(lowerMsg, "authentication failed") ||
				strings.Contains(lowerMsg, "login denied")))
	isRefused := errors.Is(err, syscall.ECONNREFUSED) ||
		(sqlState == "" && strings.Contains(lowerMsg, "connection refused"))
	isLockUnavailable := sqlState == "55P03"
	isTimedOut := errors.Is(ctxErr, context.DeadlineExceeded) ||
		errors.Is(err, context.DeadlineExceeded) ||
		isNetTimeout(err) ||
		((sqlState == "" || strings.HasPrefix(sqlState, "08") || sqlState == "57014") &&
			(strings.Contains(lowerMsg, "timed out") ||
				strings.Contains(lowerMsg, "statement timeout") ||
				strings.Contains(lowerMsg, "timeout expired") ||
				strings.Contains(lowerMsg, "timeout while")))
	isCanceled := !isTimedOut &&
		(sqlState == "57014" || errors.Is(ctxErr, context.Canceled) || errors.Is(err, context.Canceled))
	isServerDisconnect := strings.HasPrefix(sqlState, "08") ||
		sqlState == "57P01" || sqlState == "57P02" || sqlState == "57P03" ||
		(hasPQ && isTerminalError(pe))
	isTransportDisconnect := errors.Is(err, io.EOF) ||
		errors.Is(err, io.ErrUnexpectedEOF) ||
		errors.Is(err, driver.ErrBadConn) ||
		errors.Is(err, net.ErrClosed) ||
		errors.Is(err, syscall.ECONNRESET) ||
		errors.Is(err, syscall.EPIPE) ||
		errors.Is(err, syscall.ECONNABORTED) ||
		(sqlState == "" &&
			(strings.Contains(lowerMsg, "connection reset") ||
				strings.Contains(lowerMsg, "broken pipe") ||
				strings.Contains(lowerMsg, "closed network connection") ||
				strings.Contains(lowerMsg, "unexpected eof") ||
				strings.Contains(lowerMsg, "connection closed") ||
				strings.Contains(lowerMsg, "bad connection")))
	isConnectionLost := stage != StageConnect && (isServerDisconnect || (ctxErr == nil && isTransportDisconnect))

	unknownSuffix := ""
	if errors.Is(err, ErrCommitUnknown) {
		unknownSuffix = "; commit outcome may be unknown"
	} else if errors.Is(err, ErrAnalyzeOutcomeUnknown) {
		unknownSuffix = "; analyze outcome may be unknown"
	}

	result := &Error{
		Op:       op,
		Stage:    stage,
		Kind:     ErrDatabase,
		Cause:    err,
		sqlState: sqlState,
	}

	switch {
	case isAuth:
		result.Diagnostic = formatDiagnostic("openGauss authentication failed", sqlState, "")
	case stage == StageConnect:
		switch {
		case isTimedOut:
			result.Kind = context.DeadlineExceeded
			result.TimedOut = true
			result.Diagnostic = formatDiagnostic("openGauss connection timed out", sqlState, "")
		case isRefused:
			result.Diagnostic = "openGauss connection refused"
		case isCanceled:
			result.Kind = context.Canceled
			result.Diagnostic = formatDiagnostic("openGauss connection canceled", sqlState, "")
		default:
			result.Diagnostic = formatDiagnostic("openGauss connection failed", sqlState, "")
		}
	case isRefused:
		result.Diagnostic = "openGauss connection refused"
	case isLockUnavailable:
		if ctxErr != nil {
			result.Kind = ctxErr
		}
		result.TimedOut = isTimedOut || strings.Contains(lowerMsg, "timeout") || strings.Contains(lowerMsg, "timed out")
		result.Diagnostic = formatDiagnostic("openGauss lock unavailable", sqlState, unknownSuffix)
	case isTimedOut:
		if errors.Is(ctxErr, context.DeadlineExceeded) || errors.Is(err, context.DeadlineExceeded) {
			result.Kind = context.DeadlineExceeded
		}
		result.TimedOut = true
		result.ConnectionLost = isServerDisconnect
		result.Diagnostic = formatDiagnostic("openGauss execution timed out", sqlState, unknownSuffix)
	case isCanceled:
		if errors.Is(ctxErr, context.Canceled) || errors.Is(err, context.Canceled) {
			result.Kind = context.Canceled
		}
		result.Diagnostic = formatDiagnostic("openGauss query canceled", sqlState, unknownSuffix)
	case isConnectionLost:
		result.ConnectionLost = true
		prefix := "openGauss connection lost during execution"
		switch stage {
		case StageCommit:
			prefix = "openGauss connection lost during commit"
		case StageAnalyze:
			prefix = "openGauss connection lost during analyze"
		}
		result.Diagnostic = formatDiagnostic(prefix, sqlState, unknownSuffix)
	case sqlState == "23505" || sqlState == "2BP01":
		result.Kind = ErrConflict
		result.Diagnostic = formatDiagnostic("openGauss object conflict", sqlState, unknownSuffix)
	case sqlState == "42501" || sqlState == "25006" || errors.Is(err, ErrPermissionDenied):
		result.Kind = ErrPermissionDenied
		prefix := "openGauss permission denied"
		if sqlState == "25006" {
			prefix = "openGauss read-only transaction rejected write"
		}
		result.Diagnostic = formatDiagnostic(prefix, sqlState, unknownSuffix)
	default:
		prefix := "openGauss database error"
		if errors.Is(err, ErrCommitUnknown) {
			prefix = "openGauss commit outcome is unknown"
			unknownSuffix = ""
		} else if errors.Is(err, ErrAnalyzeOutcomeUnknown) {
			prefix = "openGauss analyze outcome is unknown"
			unknownSuffix = ""
		}
		result.Diagnostic = formatDiagnostic(prefix, sqlState, unknownSuffix)
	}
	return result
}
