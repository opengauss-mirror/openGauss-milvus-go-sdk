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
	"reflect"
	"testing"

	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
	"google.golang.org/grpc"
)

type createPartitionRequest struct {
	request *milvuspb.CreatePartitionRequest
}

func (o createPartitionRequest) Request() *milvuspb.CreatePartitionRequest { return o.request }

func TestPartitionNamesPreserveDefaultAndRejectInvalid(t *testing.T) {
	for _, tc := range []struct {
		input   []string
		want    []string
		invalid bool
	}{
		{nil, []string{}, false}, {[]string{"p2", "_default", "p2", "p1"}, []string{"_default", "p1", "p2"}, false},
		{[]string{""}, nil, true}, {[]string{"p.one"}, nil, true}, {[]string{"p;DROP TABLE x"}, nil, true},
	} {
		got, err := normalizePartitionNames(tc.input)
		if tc.invalid {
			if !errors.Is(err, ErrInvalidArgument) {
				t.Fatalf("%q: %v", tc.input, err)
			}
		} else if err != nil || !reflect.DeepEqual(got, tc.want) {
			t.Fatalf("%q: got %q %v want %q", tc.input, got, err, tc.want)
		}
	}
}
func TestPartitionPredicateBindsValuesAndNeverWidensEmptySelection(t *testing.T) {
	query, args := partitionSQLPredicate(nil, 3)
	require.Falsef(t, query != "FALSE" || len(args) != 0, "%v %v", query, args)
	query, args = partitionSQLPredicate([]string{"p1", "p2' OR TRUE --"}, 2)
	require.Falsef(t, query != `"_og_partition" IN ($3,$4)` || !reflect.DeepEqual(args, []any{"p1", "p2' OR TRUE --"}), "%v %v", query, args)
}
func TestPartitionValidationBeforeSQL(t *testing.T) {
	c := new(Client)
	ctx := context.Background()
	cases := []struct {
		name string
		run  func() error
		want error
	}{
		{"create nil", func() error { return c.CreatePartition(ctx, nil) }, ErrInvalidArgument},
		{"create nil request", func() error { return c.CreatePartition(ctx, createPartitionRequest{}) }, ErrInvalidArgument},
		{"create bad collection", func() error { return c.CreatePartition(ctx, NewCreatePartitionOption("a.b", "p")) }, ErrInvalidArgument},
		{"create bad partition", func() error { return c.CreatePartition(ctx, NewCreatePartitionOption("items", "")) }, ErrInvalidArgument},
		{"create db field", func() error {
			return c.CreatePartition(ctx, createPartitionRequest{&milvuspb.CreatePartitionRequest{CollectionName: "items", PartitionName: "p", DbName: "other"}})
		}, ErrUnsupported},
		{"drop default", func() error { return c.DropPartition(ctx, NewDropPartitionOption("items", "_default")) }, ErrInvalidArgument},
		{"drop nil", func() error { return c.DropPartition(ctx, nil) }, ErrInvalidArgument},
		{"has nil", func() error { _, e := c.HasPartition(ctx, nil); return e }, ErrInvalidArgument},
		{"list nil", func() error { _, e := c.ListPartitions(ctx, nil); return e }, ErrInvalidArgument},
		{"stats nil", func() error { _, e := c.GetPartitionStats(ctx, nil); return e }, ErrInvalidArgument},
		{"load nil", func() error { _, e := c.LoadPartitions(ctx, nil); return e }, ErrInvalidArgument},
		{"load empty", func() error { _, e := c.LoadPartitions(ctx, NewLoadPartitionsOption("items")); return e }, ErrInvalidArgument},
		{"load replica", func() error {
			_, e := c.LoadPartitions(ctx, NewLoadPartitionsOption("items", "p").WithReplica(2))
			return e
		}, ErrUnsupported},
		{"load refresh", func() error {
			_, e := c.LoadPartitions(ctx, NewLoadPartitionsOption("items", "p").WithRefresh(true))
			return e
		}, ErrUnsupported},
		{"load resource", func() error {
			_, e := c.LoadPartitions(ctx, NewLoadPartitionsOption("items", "p").WithResourceGroup("rg"))
			return e
		}, ErrUnsupported},
		{"release nil", func() error { return c.ReleasePartitions(ctx, nil) }, ErrInvalidArgument},
		{"release empty", func() error { return c.ReleasePartitions(ctx, NewReleasePartitionsOptions("items")) }, ErrInvalidArgument},
		{"grpc", func() error {
			return c.CreatePartition(ctx, NewCreatePartitionOption("items", "p"), grpc.WaitForReady(true))
		}, ErrUnsupported},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if err := tc.run(); !errors.Is(err, tc.want) {
				t.Fatalf("got %v want %v", err, tc.want)
			}
		})
	}
}

func TestPartitionReadSelectionRejectsUnloadedAndUnknown(t *testing.T) {
	states := map[string]bool{"_default": true, "p1": false, "p2": true}
	for _, tc := range []struct {
		names []string
		want  []string
		err   error
	}{
		{nil, []string{"_default", "p2"}, nil},
		{[]string{"p2", "p2"}, []string{"p2"}, nil},
		{[]string{"p1"}, nil, ErrInvalidArgument},
		{[]string{"missing"}, nil, ErrNotFound},
		{[]string{"p1", "missing"}, nil, ErrNotFound},
		{[]string{""}, nil, ErrInvalidArgument},
	} {
		got, err := selectPartitionsForRead(states, tc.names)
		if !errors.Is(err, tc.err) || !reflect.DeepEqual(got, tc.want) {
			t.Fatalf("%q got %q %v want %q %v", tc.names, got, err, tc.want, tc.err)
		}
	}
	if _, err := selectPartitionsForRead(map[string]bool{"_default": false}, nil); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal("unloaded collection read admitted", err)
	}
}
func TestPartitionWriteSelectionUsesDefaultWithoutRequiringLoad(t *testing.T) {
	states := map[string]bool{"_default": false, "p1": false}
	for _, tc := range []struct {
		name, want string
		err        error
	}{
		{"", "_default", nil}, {"p1", "p1", nil}, {"missing", "", ErrNotFound}, {"a.b", "", ErrInvalidArgument},
	} {
		got, err := selectPartitionForWrite(states, tc.name)
		if !errors.Is(err, tc.err) || got != tc.want {
			t.Fatalf("%q got %q %v want %q %v", tc.name, got, err, tc.want, tc.err)
		}
	}
}
