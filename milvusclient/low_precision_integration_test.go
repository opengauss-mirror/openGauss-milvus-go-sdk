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
	"testing"

	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/index"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
)

func lowPrecisionTestSchema(kind entity.FieldType) *entity.Schema {
	return entity.NewSchema().WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).WithField(entity.NewField().WithName("v").WithDataType(kind).WithDim(4).WithNullable(true))
}

func lowPrecisionTestColumn(kind entity.FieldType, values [][]byte) column.Column {
	if kind == entity.FieldTypeFloat16Vector {
		return column.NewColumnFloat16Vector("v", 4, values)
	}
	return column.NewColumnBFloat16Vector("v", 4, values)
}

func TestLowPrecisionSQLRoundtripNullableSearchAndPartialUpsert(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	for _, tc := range lowPrecisionFixtures() {
		t.Run(tc.name, func(t *testing.T) {
			name := "low_precision_roundtrip_" + tc.name
			require.NoError(t, c.CreateCollection(ctx, official.NewCreateCollectionOption(name, lowPrecisionTestSchema(tc.kind))))
			t.Cleanup(func() { _ = c.DropCollection(ctx, official.NewDropCollectionOption(name)) })
			if _, err := c.CreateIndex(ctx, official.NewCreateIndexOption(name, "v", index.NewFlatIndex(entity.IP))); err != nil {
				t.Fatal(err)
			}
			if _, err := c.LoadCollection(ctx, official.NewLoadCollectionOption(name)); err != nil {
				t.Fatal(err)
			}
			var vectors column.Column
			var err error
			if tc.kind == entity.FieldTypeFloat16Vector {
				vectors, err = column.NewNullableColumnFloat16Vector("v", 4, [][]byte{tc.raw}, []bool{true, false})
			} else {
				vectors, err = column.NewNullableColumnBFloat16Vector("v", 4, [][]byte{tc.raw}, []bool{true, false})
			}
			require.NoError(t, err)
			if _, err = c.Insert(ctx, official.NewColumnBasedInsertOption(name, column.NewColumnInt64("id", []int64{1, 2}), vectors)); err != nil {
				t.Fatal(err)
			}
			rows, err := c.Query(ctx, official.NewQueryOption(name).WithOutputFields("v"))
			require.Falsef(t, err != nil || rows.Len() != 2 || rows.GetColumn("v").Type() != tc.kind, "%v %v", rows, err)
			value, err := rows.GetColumn("v").Get(0)
			require.NoError(t, err)
			if vector, ok := value.(entity.Vector); !ok || vector.FieldType() != tc.kind || !bytes.Equal(vector.Serialize(), tc.raw) {
				t.Fatalf("raw words or signed zero changed: %T %v", value, value)
			}
			null, err := rows.GetColumn("v").IsNull(1)
			require.Falsef(t, err != nil || !null, "%v %v", null, err)
			described, err := c.DescribeCollection(ctx, official.NewDescribeCollectionOption(name))
			require.Falsef(t, err != nil || schemaField(described.Schema, "v").DataType != tc.kind || !schemaField(described.Schema, "v").Nullable, "%v %v", described, err)
			if _, err = c.Upsert(ctx, official.NewColumnBasedInsertOption(name, column.NewColumnInt64("id", []int64{1})).WithPartialUpdate(true)); err != nil {
				t.Fatal(err)
			}
			rows, err = c.Get(ctx, official.NewQueryOption(name).WithFilter("id == 1").WithOutputFields("v"))
			require.Falsef(t, err != nil || rows.Len() != 1, "%v %v", rows, err)
			value, err = rows.GetColumn("v").Get(0)
			require.Falsef(t, err != nil || !bytes.Equal(value.(entity.Vector).Serialize(), tc.raw), "%v %v %v", "partial upsert lost original words", value, err)
			queryRaw := make([]byte, 8)
			copy(queryRaw, tc.raw[:2])
			var query entity.Vector = entity.Float16Vector(queryRaw)
			if tc.kind == entity.FieldTypeBFloat16Vector {
				query = entity.BFloat16Vector(queryRaw)
			}
			hits, err := c.Search(ctx, official.NewSearchOption(name, 2, []entity.Vector{query}).WithANNSField("v").WithSearchParam("metric_type", "IP").WithOutputFields("v"))
			require.Falsef(t, err != nil || len(hits) != 1 || hits[0].Len() != 1 || hits[0].Scores[0] != 1, "%v %v", hits, err)
			value, err = hits[0].GetColumn("v").Get(0)
			require.Falsef(t, err != nil || !bytes.Equal(value.(entity.Vector).Serialize(), tc.raw), "%v %v %v", "search result lost words", value, err)
			var invalidQuery entity.Vector = entity.Float16Vector{0, 0, 1}
			if tc.kind == entity.FieldTypeBFloat16Vector {
				invalidQuery = entity.BFloat16Vector{0, 0, 1}
			}
			partialHits, err := c.Search(ctx, official.NewSearchOption(name, 2, []entity.Vector{query, invalidQuery}).WithANNSField("v").WithSearchParam("metric_type", "IP"))
			if !errors.Is(err, ErrInvalidArgument) || len(partialHits) != 0 {
				t.Fatalf("later invalid query returned %d partial batches: %v", len(partialHits), err)
			}
			empty, err := c.Query(ctx, official.NewQueryOption(name).WithFilter("id < 0").WithOutputFields("v"))
			require.Falsef(t, err != nil || empty.Len() != 0 || empty.GetColumn("v").Type() != tc.kind, "%v %v %v", "empty typed result", empty, err)
			if _, err = c.Upsert(ctx, official.NewColumnBasedInsertOption(name, column.NewColumnInt64("id", []int64{1}), lowPrecisionTestColumn(tc.kind, [][]byte{queryRaw}))); err != nil {
				t.Fatal(err)
			}
			rows, err = c.Query(ctx, official.NewQueryOption(name).WithFilter("id == 1").WithOutputFields("v"))
			require.Falsef(t, err != nil || rows.Len() != 1, "%v %v", rows, err)
			value, err = rows.GetColumn("v").Get(0)
			require.Falsef(t, err != nil || !bytes.Equal(value.(entity.Vector).Serialize(), queryRaw), "%v %v %v", "full upsert did not replace words", value, err)
		})
	}
}

func TestLowPrecisionSQLInvalidLaterVectorRollsBackBatch(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	for _, tc := range lowPrecisionFixtures() {
		name := "low_precision_atomic_" + tc.name
		require.NoError(t, c.CreateCollection(ctx, official.NewCreateCollectionOption(name, lowPrecisionTestSchema(tc.kind))))
		t.Cleanup(func() { _ = c.DropCollection(ctx, official.NewDropCollectionOption(name)) })
		nonfinite := bytes.Clone(tc.raw)
		if tc.kind == entity.FieldTypeFloat16Vector {
			copy(nonfinite, []byte{0, 0x7c})
		} else {
			copy(nonfinite, []byte{0x80, 0x7f})
		}
		for _, bad := range [][]byte{nil, {0, 0x3c, 1}, nonfinite} {
			_, err := c.Insert(ctx, official.NewColumnBasedInsertOption(name, column.NewColumnInt64("id", []int64{1, 2}), lowPrecisionTestColumn(tc.kind, [][]byte{tc.raw, bad})))
			if !errors.Is(err, ErrInvalidArgument) {
				t.Fatal(tc.name, "invalid batch accepted", err)
			}
			stats, err := c.GetCollectionStats(ctx, official.NewGetCollectionStatsOption(name))
			require.Falsef(t, err != nil || stats["row_count"] != "0", "%v %v %v", "failed batch left rows", stats, err)
		}
	}
}
