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
	"bytes"
	"context"
	"errors"
	"github.com/stretchr/testify/require"
	"math"
	"testing"

	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/index"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
)

func createBinaryTestCollection(t *testing.T, c *Client, name string, dim int64, metric entity.MetricType) {
	t.Helper()
	ctx := context.Background()
	schema := entity.NewSchema().WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).WithField(entity.NewField().WithName("v").WithDataType(entity.FieldTypeBinaryVector).WithDim(dim).WithNullable(true))
	require.NoError(t, c.CreateCollection(ctx, official.NewCreateCollectionOption(name, schema)))
	t.Cleanup(func() { _ = c.DropCollection(ctx, official.NewDropCollectionOption(name)) })
	createIndexAndLoad(t, c, name, "v", index.NewBinFlatIndex(metric))
}

func TestBinarySQLRoundtripNullablePhysicalBitsAndPartialUpsert(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "binary_roundtrip16"
	createBinaryTestCollection(t, c, name, 16, entity.HAMMING)
	vectors, err := column.NewNullableColumnBinaryVector("v", 16, [][]byte{{0, 0x80}, {0, 0}}, []bool{true, false, true})
	require.NoError(t, err)
	if _, err = c.Insert(ctx, official.NewColumnBasedInsertOption(name, column.NewColumnInt64("id", []int64{1, 2, 3}), vectors)); err != nil {
		t.Fatal(err)
	}
	physical := collectionPhysicalName(t, c, name)
	var stored string
	// This assertion intentionally verifies the real SQL bit::text format.
	if err = c.db.QueryRowContext(ctx, `SELECT "f101"::text FROM `+c.relation(physical)+` WHERE "f100"=1`).Scan(&stored); err != nil || stored != "0000000010000000" {
		t.Fatal("physical bit text or order", stored, err)
	}
	rows, err := c.Query(ctx, official.NewQueryOption(name).WithOutputFields("v"))
	require.Falsef(t, err != nil || rows.Len() != 3, "%v %v", rows, err)
	vcol, ok := rows.GetColumn("v").(*column.ColumnBinaryVector)
	if !ok || !vcol.Nullable() {
		t.Fatalf("expected nullable official binary column, got %T", rows.GetColumn("v"))
	}
	value, err := vcol.Get(0)
	require.Falsef(t, err != nil || !bytes.Equal(value.(entity.BinaryVector), []byte{0, 0x80}), "%v %v", value, err)
	null, err := vcol.IsNull(1)
	require.Falsef(t, err != nil || !null, "%v %v %v", "NULL changed", null, err)
	value, err = vcol.Get(2)
	require.Falsef(t, err != nil || !bytes.Equal(value.(entity.BinaryVector), []byte{0, 0}), "%v %v %v", "all-zero bytes changed", value, err)
	described, err := c.DescribeCollection(ctx, official.NewDescribeCollectionOption(name))
	require.NoError(t, err)
	field := schemaField(described.Schema, "v")
	dim, err := field.GetDim()
	require.Falsef(t, err != nil || field.DataType != entity.FieldTypeBinaryVector || dim != 16 || !field.Nullable, "%v %v", field, err)
	if _, err = c.Upsert(ctx, official.NewColumnBasedInsertOption(name, column.NewColumnInt64("id", []int64{1, 2})).WithPartialUpdate(true)); err != nil {
		t.Fatal(err)
	}
	rows, err = c.Get(ctx, official.NewQueryOption(name).WithFilter("id == 1").WithOutputFields("v"))
	require.Falsef(t, err != nil || rows.Len() != 1, "%v %v", rows, err)
	value, err = rows.GetColumn("v").Get(0)
	require.Falsef(t, err != nil || !bytes.Equal(value.(entity.BinaryVector), []byte{0, 0x80}), "%v %v %v", "partial upsert lost binary bytes", value, err)
	rows, err = c.Get(ctx, official.NewQueryOption(name).WithFilter("id == 2").WithOutputFields("v"))
	require.Falsef(t, err != nil || rows.Len() != 1 || rows.GetColumn("v").Type() != entity.FieldTypeBinaryVector, "%v %v %v", "all-NULL typed result", rows, err)
	null, err = rows.GetColumn("v").IsNull(0)
	require.Falsef(t, err != nil || !null, "%v %v %v", "partial upsert lost NULL", null, err)
	empty, err := c.Query(ctx, official.NewQueryOption(name).WithFilter("id < 0").WithOutputFields("v"))
	require.Falsef(t, err != nil || empty.Len() != 0 || empty.GetColumn("v").Type() != entity.FieldTypeBinaryVector, "%v %v %v", "empty typed result", empty, err)
	if _, err = c.Upsert(ctx, official.NewColumnBasedInsertOption(name, column.NewColumnInt64("id", []int64{1}), column.NewColumnBinaryVector("v", 16, [][]byte{{0x80, 0}}))); err != nil {
		t.Fatal(err)
	}
	rows, err = c.Get(ctx, official.NewQueryOption(name).WithFilter("id == 1").WithOutputFields("v"))
	require.Falsef(t, err != nil || rows.Len() != 1, "%v %v", rows, err)
	value, err = rows.GetColumn("v").Get(0)
	require.Falsef(t, err != nil || !bytes.Equal(value.(entity.BinaryVector), []byte{0x80, 0}), "%v %v %v", "full upsert did not replace bits", value, err)
}

func TestBinarySQLMetricDistancesAndEmptyJaccard(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	for _, tc := range []struct {
		name   string
		metric entity.MetricType
		want   float64
	}{{"binary_hamming", entity.HAMMING, 2}, {"binary_jaccard", entity.JACCARD, 2.0 / 3}} {
		t.Run(tc.name, func(t *testing.T) {
			createBinaryTestCollection(t, c, tc.name, 8, tc.metric)
			vectors, err := column.NewNullableColumnBinaryVector("v", 8, [][]byte{{0x05}}, []bool{true, false})
			require.NoError(t, err)
			if _, err = c.Insert(ctx, official.NewColumnBasedInsertOption(tc.name, column.NewColumnInt64("id", []int64{1, 2}), vectors)); err != nil {
				t.Fatal(err)
			}
			hits, err := c.Search(ctx, official.NewSearchOption(tc.name, 2, []entity.Vector{entity.BinaryVector{0x03}}).WithANNSField("v").WithSearchParam("metric_type", string(tc.metric)).WithOutputFields("v"))
			require.Falsef(t, err != nil || len(hits) != 1 || hits[0].Len() != 1 || math.Abs(float64(hits[0].Scores[0])-tc.want) > 1e-6, "%v %v", hits, err)
			value, err := hits[0].GetColumn("v").Get(0)
			require.Falsef(t, err != nil || !bytes.Equal(value.(entity.BinaryVector), []byte{0x05}), "%v %v", value, err)
			if _, err = c.Insert(ctx, official.NewColumnBasedInsertOption(tc.name, column.NewColumnInt64("id", []int64{3}), column.NewColumnBinaryVector("v", 8, [][]byte{{0}}))); err != nil {
				t.Fatal(err)
			}
			hits, err = c.Search(ctx, official.NewSearchOption(tc.name, 1, []entity.Vector{entity.BinaryVector{0}}).WithANNSField("v").WithSearchParam("metric_type", string(tc.metric)))
			require.Falsef(t, err != nil || len(hits) != 1 || hits[0].Len() != 1 || hits[0].Scores[0] != 0, "%v %v %v", "empty/empty distance", hits, err)
			id, err := hits[0].IDs.GetAsInt64(0)
			require.Falsef(t, err != nil || id != 3, "%v %v %v", "empty/empty ordering", id, err)
		})
	}
}

func TestBinarySQLInvalidLaterVectorRollsBackBatch(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "binary_atomic16"
	createBinaryTestCollection(t, c, name, 16, entity.HAMMING)
	for _, bad := range [][]byte{nil, {0x80}, {0, 0, 0}} {
		_, err := c.Insert(ctx, official.NewColumnBasedInsertOption(name, column.NewColumnInt64("id", []int64{1, 2}), column.NewColumnBinaryVector("v", 16, [][]byte{{0, 0x80}, bad})))
		require.Falsef(t, !errors.Is(err, ErrInvalidArgument), "%v %v", "invalid batch accepted", err)
		stats, err := c.GetCollectionStats(ctx, official.NewGetCollectionStatsOption(name))
		require.Falsef(t, err != nil || stats["row_count"] != "0", "%v %v %v", "failed batch left rows", stats, err)
	}
}

func TestBinarySQLStorageBeyondANNDimensionLimit(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "binary_large65536"
	createBinaryTestCollection(t, c, name, 65536, entity.HAMMING)
	raw := make([]byte, 8192)
	raw[0] = 0x80
	if _, err := c.Insert(ctx, official.NewColumnBasedInsertOption(name, column.NewColumnInt64("id", []int64{1}), column.NewColumnBinaryVector("v", 65536, [][]byte{raw}))); err != nil {
		t.Fatal(err)
	}
	rows, err := c.Query(ctx, official.NewQueryOption(name).WithOutputFields("v"))
	require.Falsef(t, err != nil || rows.Len() != 1, "%v %v", rows, err)
	value, err := rows.GetColumn("v").Get(0)
	require.Falsef(t, err != nil || !bytes.Equal(value.(entity.BinaryVector), raw), "%v %v", "large vector truncated", err)
	hits, err := c.Search(ctx, official.NewSearchOption(name, 1, []entity.Vector{entity.BinaryVector(make([]byte, 8192))}).WithANNSField("v").WithSearchParam("metric_type", "HAMMING"))
	require.Falsef(t, err != nil || len(hits) != 1 || hits[0].Len() != 1 || hits[0].Scores[0] != 1, "%v %v", hits, err)
}
