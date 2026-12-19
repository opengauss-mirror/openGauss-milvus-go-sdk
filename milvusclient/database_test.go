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
	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
	"google.golang.org/grpc"
)

type createDatabaseRequest struct {
	request *milvuspb.CreateDatabaseRequest
}

func (o createDatabaseRequest) Request() *milvuspb.CreateDatabaseRequest { return o.request }

func TestDatabaseValidationBeforeSQL(t *testing.T) {
	c := new(Client)
	ctx := context.Background()
	cases := []struct {
		name string
		run  func() error
		want error
	}{
		{"create nil", func() error { return c.CreateDatabase(ctx, nil) }, ErrInvalidArgument},
		{"create nil request", func() error { return c.CreateDatabase(ctx, createDatabaseRequest{}) }, ErrInvalidArgument},
		{"create bad name", func() error { return c.CreateDatabase(ctx, NewCreateDatabaseOption("a.b")) }, ErrInvalidArgument},
		{"properties", func() error {
			return c.CreateDatabase(ctx, NewCreateDatabaseOption("db").WithProperty("database.replica.number", 2))
		}, ErrUnsupported},
		{"base", func() error {
			return c.CreateDatabase(ctx, createDatabaseRequest{&milvuspb.CreateDatabaseRequest{DbName: "db", Base: &commonpb.MsgBase{MsgID: 2}}})
		}, ErrUnsupported},
		{"drop default", func() error { return c.DropDatabase(ctx, NewDropDatabaseOption("default")) }, ErrConflict},
		{"drop nil", func() error { return c.DropDatabase(ctx, nil) }, ErrInvalidArgument},
		{"describe nil", func() error { _, err := c.DescribeDatabase(ctx, nil); return err }, ErrInvalidArgument},
		{"list nil", func() error { _, err := c.ListDatabase(ctx, nil); return err }, ErrInvalidArgument},
		{"use nil", func() error { return c.UseDatabase(ctx, nil) }, ErrInvalidArgument},
		{"use invalid", func() error { return c.UseDatabase(ctx, NewUseDatabaseOption("a.b")) }, ErrInvalidArgument},
		{"grpc", func() error { return c.CreateDatabase(ctx, NewCreateDatabaseOption("db"), grpc.WaitForReady(true)) }, ErrUnsupported},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if err := tc.run(); !errors.Is(err, tc.want) {
				t.Fatalf("got %v want %v", err, tc.want)
			}
		})
	}
}

func TestDatabaseOperationErrorMapsConflictSQLStates(t *testing.T) {
	ctx := context.Background()
	for _, code := range []pq.ErrorCode{"23505", "2BP01"} {
		t.Run(string(code), func(t *testing.T) {
			raw := &pq.Error{Code: code, Message: "conflict"}
			err := databaseOperationError(ctx, "DropCollection", raw)
			var sdkErr *Error
			if !errors.Is(err, ErrConflict) || !errors.As(err, &sdkErr) || sdkErr.SQLState() != string(code) {
				t.Fatalf("expected ErrConflict with SQLState %s, got %v", code, err)
			}
		})
	}
}
