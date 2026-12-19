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
	"testing"

	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
	"github.com/stretchr/testify/require"
)

func TestAnalyzeCollectionValidatesNameAndClientState(t *testing.T) {
	c := new(Client)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if err := c.AnalyzeCollection(ctx, "invalid.name"); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
	err := c.AnalyzeCollection(ctx, "items")
	var sdkErr *Error
	require.ErrorAs(t, err, &sdkErr)
	require.ErrorIs(t, err, context.Canceled)
	require.Equal(t, "AnalyzeCollection", sdkErr.Op)
	require.Equal(t, StageExecute, sdkErr.Stage)
	require.False(t, sdkErr.TimedOut)
	closed := &Client{closing: true}
	if err := closed.AnalyzeCollection(context.Background(), "items"); !errors.Is(err, ErrClosed) {
		t.Fatal(err)
	}
}

func TestAnalyzeTimeoutPreservesUnknownOutcome(t *testing.T) {
	for _, server := range []*pq.Error{
		{Code: "55P03", Message: "lock timeout"},
		{Code: "57014", Message: "canceling statement due to statement timeout"},
	} {
		err := analyzeOperationError(context.Background(), "AnalyzeCollection", server)
		var detail *Error
		require.ErrorAs(t, err, &detail)
		require.ErrorIs(t, err, ErrAnalyzeOutcomeUnknown)
		require.Equal(t, StageAnalyze, detail.Stage)
		require.Equal(t, string(server.Code), detail.SQLState())
		require.True(t, detail.TimedOut)
	}
}

func TestAnalyzeOperationErrorClassifiesPanicAsUnknown(t *testing.T) {
	panicErr := analyzeOperationError(context.Background(), "AnalyzeCollection", &pq.Error{
		Severity: pq.Epanic,
		Code:     "XX000",
		Message:  "server panic during analyze",
	})
	var sdkErr *Error
	require.ErrorAs(t, panicErr, &sdkErr)
	require.ErrorIs(t, panicErr, ErrAnalyzeOutcomeUnknown)
	require.ErrorIs(t, panicErr, ErrDatabase)
	require.Equal(t, "AnalyzeCollection", sdkErr.Op)
	require.Equal(t, StageAnalyze, sdkErr.Stage)
	require.True(t, sdkErr.ConnectionLost)
	require.Contains(t, sdkErr.Diagnostic, "analyze outcome may be unknown")

	permErr := analyzeOperationError(context.Background(), "AnalyzeCollection", &pq.Error{
		Severity: "ERROR",
		Code:     "42501",
		Message:  "permission denied",
	})
	var permSDKErr *Error
	require.ErrorAs(t, permErr, &permSDKErr)
	require.NotErrorIs(t, permErr, ErrAnalyzeOutcomeUnknown)
	require.ErrorIs(t, permErr, ErrPermissionDenied)
	require.Equal(t, StageAnalyze, permSDKErr.Stage)
	require.False(t, permSDKErr.ConnectionLost)
}
