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
	"io"
	"strings"
	"testing"
	"time"

	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/index"
	"github.com/stretchr/testify/require"
)

func TestPRReviewFixesAliasDropAndWriteTargeting(t *testing.T) {
	c := integrationClient(t)
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	const orig = "prfix_alias_orig"
	const renamed = "prfix_alias_renamed"
	const alias = "prfix_alias_ptr"

	schema := func(name string) *entity.Schema {
		return entity.NewSchema().WithName(name).
			WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).
			WithField(entity.NewField().WithName("age").WithDataType(entity.FieldTypeInt64)).
			WithField(entity.NewField().WithName("vec").WithDataType(entity.FieldTypeFloatVector).WithDim(2))
	}
	require.NoError(t, c.CreateCollection(ctx, NewCreateCollectionOption(orig, schema(orig))))
	cleanupSQLCollection(t, c, orig, 15*time.Second)

	require.NoError(t, c.CreateAlias(ctx, NewCreateAliasOption(orig, alias)))
	t.Cleanup(func() { _ = c.DropAlias(context.Background(), NewDropAliasOption(alias)) })

	// Item 4: DropCollection via alias or with existing aliases must be rejected.
	require.ErrorIs(t, c.DropCollection(ctx, NewDropCollectionOption(alias)), ErrInvalidArgument)
	require.ErrorIs(t, c.DropCollection(ctx, NewDropCollectionOption(orig)), ErrConflict)

	// Item 1: Rename orig -> renamed and create a brand-new collection at orig.
	// Alias still points to renamed; write via alias must target renamed, not new orig.
	require.NoError(t, c.RenameCollection(ctx, NewRenameCollectionOption(orig, renamed)))
	require.NoError(t, c.CreateCollection(ctx, NewCreateCollectionOption(orig, schema(orig))))
	cleanupSQLCollection(t, c, orig, 15*time.Second)

	_, err := c.Insert(ctx, NewColumnBasedInsertOption(alias,
		column.NewColumnInt64("id", []int64{10, 20}),
		column.NewColumnInt64("age", []int64{15, 25}),
		column.NewColumnFloatVector("vec", 2, [][]float32{{1, 0}, {0, 1}}),
	))
	require.NoError(t, err)

	createIndexAndLoad(t, c, renamed, "vec", index.NewFlatIndex(entity.L2))
	createIndexAndLoad(t, c, orig, "vec", index.NewFlatIndex(entity.L2))

	// Item 5: Leading boolean literal logical expressions against live openGauss.
	rs, err := c.Query(ctx, NewQueryOption(alias).WithFilter("true and age >= 20").WithOutputFields("id", "age"))
	require.NoError(t, err)
	require.Equal(t, 1, rs.ResultCount)
	gotID, err := rs.GetColumn("id").GetAsInt64(0)
	require.NoError(t, err)
	require.Equal(t, int64(20), gotID)

	rsOr, err := c.Query(ctx, NewQueryOption(alias).WithFilter("false or age >= 20").WithOutputFields("id"))
	require.NoError(t, err)
	require.Equal(t, 1, rsOr.ResultCount)

	// New orig collection must remain completely empty.
	origRows, err := c.Query(ctx, NewQueryOption(orig).WithFilter("id > 0").WithOutputFields("id"))
	require.NoError(t, err)
	require.Equal(t, 0, origRows.ResultCount)

	// Item 3: Unconditional constant-truth delete guards reject all variants.
	for _, tc := range []struct {
		expr string
		opt  func() DeleteOption
	}{
		{"1 == 1", func() DeleteOption { return NewDeleteOption(renamed).WithExpr("1 == 1") }},
		{"'a' == 'a'", func() DeleteOption { return NewDeleteOption(renamed).WithExpr("'a' == 'a'") }},
		{"1 < 2", func() DeleteOption { return NewDeleteOption(renamed).WithExpr("1 < 2") }},
		{"(2 ** 53) / 9007199254740993 == 0", func() DeleteOption { return NewDeleteOption(renamed).WithExpr("(2 ** 53) / 9007199254740993 == 0") }},
		{"(id not in []) == true", func() DeleteOption { return NewDeleteOption(renamed).WithExpr("(id not in []) == true") }},
		{"null is null", func() DeleteOption { return NewDeleteOption(renamed).WithExpr("null is null") }},
		{"{a} == {b}", func() DeleteOption {
			return NewDeleteOption(renamed).WithExpr("{a} == {b}").WithTemplateParam("a", int64(7)).WithTemplateParam("b", int64(7))
		}},
	} {
		_, delErr := c.Delete(ctx, tc.opt())
		require.ErrorIs(t, delErr, ErrInvalidArgument, "expected unconditional delete rejection for %s", tc.expr)
	}

	// Dropping alias unblocks DropCollection.
	require.NoError(t, c.DropAlias(ctx, NewDropAliasOption(alias)))
	require.NoError(t, c.DropCollection(ctx, NewDropCollectionOption(renamed)))
}

func TestPRReviewFixesStringPKDeleteAndActivePartialIndex(t *testing.T) {
	c := integrationClient(t)
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	const col = "prfix_strpk_col"
	s := entity.NewSchema().WithName(col).
		WithField(entity.NewField().WithName("pk").WithDataType(entity.FieldTypeVarChar).WithMaxLength(65535).WithIsPrimaryKey(true)).
		WithField(entity.NewField().WithName("tag").WithDataType(entity.FieldTypeVarChar).WithMaxLength(64)).
		WithField(entity.NewField().WithName("vec").WithDataType(entity.FieldTypeFloatVector).WithDim(2))

	require.NoError(t, c.CreateCollection(ctx, NewCreateCollectionOption(col, s)))
	cleanupSQLCollection(t, c, col, 15*time.Second)

	// Item 6: Internal partial index exists in pg_class, is NOT exposed via ListIndexes,
	// and supports long VARCHAR PK (> 2704 bytes B-tree limit) via pg_catalog.md5.
	physical := collectionPhysicalName(t, c, col)
	require.True(t, relationExists(t, c, c.schema, physical+"_pk_act"))

	publicIndexes, err := c.ListIndexes(ctx, NewListIndexOption(col))
	require.NoError(t, err)
	require.Empty(t, publicIndexes)

	longPK := strings.Repeat("k", 10000)
	specialIDs := []string{`a"b`, `c\d`, `e'f\"g\\h`, longPK, `keep_me`}
	_, err = c.Insert(ctx, NewColumnBasedInsertOption(col,
		column.NewColumnVarChar("pk", specialIDs),
		column.NewColumnVarChar("tag", []string{"t1", "t2", "t3", "t4", "t5"}),
		column.NewColumnFloatVector("vec", 2, [][]float32{{1, 0}, {1, 0}, {1, 0}, {1, 0}, {0, 1}}),
	))
	require.NoError(t, err)

	// Upsert with long VARCHAR PK + partial update exercises retireUpsertRows & upsertCurrentRows.
	_, err = c.Upsert(ctx, NewColumnBasedInsertOption(col,
		column.NewColumnVarChar("pk", []string{longPK}),
		column.NewColumnVarChar("tag", []string{"t4_updated"}),
	).WithPartialUpdate(true))
	require.NoError(t, err)

	createIndexAndLoad(t, c, col, "vec", index.NewFlatIndex(entity.COSINE))

	// Item 2: Delete with quotes/backslashes via WithStringIDs + WithPartition.
	delRes, err := c.Delete(ctx, NewDeleteOption(col).
		WithStringIDs("pk", []string{`a"b`, `c\d`, `e'f\"g\\h`}).
		WithPartition(defaultPartitionName))
	require.NoError(t, err)
	require.Equal(t, int64(3), delRes.DeleteCount)

	// Empty string IDs delete succeeds with 0 count.
	emptyRes, err := c.Delete(ctx, NewDeleteOption(col).WithStringIDs("pk", nil))
	require.NoError(t, err)
	require.Equal(t, int64(0), emptyRes.DeleteCount)

	rs, err := c.Query(ctx, NewQueryOption(col).WithFilter(`tag != ""`).WithOutputFields("pk", "tag"))
	require.NoError(t, err)
	require.Equal(t, 2, rs.ResultCount)
	got := map[string]string{}
	for i := 0; i < rs.ResultCount; i++ {
		pkVal, e1 := rs.GetColumn("pk").GetAsString(i)
		require.NoError(t, e1)
		tagVal, e2 := rs.GetColumn("tag").GetAsString(i)
		require.NoError(t, e2)
		got[pkVal] = tagVal
	}
	require.Equal(t, map[string]string{longPK: "t4_updated", "keep_me": "t5"}, got)

	// Verify planner uses the internal PK index (md5(pk)) for PK lookups.
	var explainLines []string
	err = c.transaction(ctx, "active PK index EXPLAIN", true, func(tx *sql.Tx) error {
		if _, err := tx.ExecContext(ctx, "SET LOCAL enable_seqscan TO off"); err != nil {
			return err
		}
		rows, err := tx.QueryContext(ctx,
			"EXPLAIN SELECT \"f100\" FROM "+c.relation(physical)+` WHERE NOT "_og_deleted" AND ("_og_partition" = $2) AND "f100" IN ($1) AND pg_catalog.md5("f100") IN (pg_catalog.md5($1::text))`,
			longPK, defaultPartitionName,
		)
		if err != nil {
			return err
		}
		defer rows.Close()
		for rows.Next() {
			var line string
			if err := rows.Scan(&line); err != nil {
				return err
			}
			explainLines = append(explainLines, line)
		}
		return rows.Err()
	})
	require.NoError(t, err)
	require.Contains(t, strings.Join(explainLines, "\n"), physical+"_pk_act")

	// Legacy compatibility: dropping internal partial index does not break Upsert.
	_, err = c.db.ExecContext(ctx, "DROP INDEX "+c.relation(physical+"_pk_act"))
	require.NoError(t, err)
	_, err = c.Upsert(ctx, NewColumnBasedInsertOption(col,
		column.NewColumnVarChar("pk", []string{`keep_me`}),
		column.NewColumnVarChar("tag", []string{"t5_legacy"}),
	).WithPartialUpdate(true))
	require.NoError(t, err)
}

func TestPRReviewFixesSingleVectorANNSAndFlatCosineZeroVector(t *testing.T) {
	c := integrationClient(t)
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	const col = "prfix_flat_cosine_zero"
	s := entity.NewSchema().WithName(col).
		WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).
		WithField(entity.NewField().WithName("vec").WithDataType(entity.FieldTypeFloatVector).WithDim(2))

	require.NoError(t, c.CreateCollection(ctx, NewCreateCollectionOption(col, s)))
	cleanupSQLCollection(t, c, col, 15*time.Second)

	_, err := c.Insert(ctx, NewColumnBasedInsertOption(col,
		column.NewColumnInt64("id", []int64{1, 2, 3}),
		column.NewColumnFloatVector("vec", 2, [][]float32{
			{1, 0},  // cosine with [1,0] = 1.0
			{0, 0},  // zero-norm -> cosine score = 0.0
			{-1, 0}, // cosine with [1,0] = -1.0
		}),
	))
	require.NoError(t, err)
	createIndexAndLoad(t, c, col, "vec", index.NewFlatIndex(entity.COSINE))

	// Item 7 & Item 8: Search omitting WithANNSField on single-vector FLAT+COSINE collection.
	hits, err := c.Search(ctx, NewSearchOption(col, 3, []entity.Vector{entity.FloatVector{1, 0}}))
	require.NoError(t, err)
	require.Len(t, hits, 1)
	require.Equal(t, 3, hits[0].ResultCount)

	id0, _ := hits[0].IDs.GetAsInt64(0)
	id1, _ := hits[0].IDs.GetAsInt64(1)
	id2, _ := hits[0].IDs.GetAsInt64(2)
	require.Equal(t, []int64{1, 2, 3}, []int64{id0, id1, id2})
	require.InDelta(t, float32(1.0), hits[0].Scores[0], 1e-5)
	require.InDelta(t, float32(0.0), hits[0].Scores[1], 1e-5)
	require.InDelta(t, float32(-1.0), hits[0].Scores[2], 1e-5)

	// Pagination puts zero-norm row at offset=1 with score 0.0.
	paged, err := c.Search(ctx, NewSearchOption(col, 1, []entity.Vector{entity.FloatVector{1, 0}}).WithOffset(1))
	require.NoError(t, err)
	require.Equal(t, 1, paged[0].ResultCount)
	pagedID, _ := paged[0].IDs.GetAsInt64(0)
	require.Equal(t, int64(2), pagedID)
	require.InDelta(t, float32(0.0), paged[0].Scores[0], 1e-5)

	// Zero-norm query vector returns finite 0.0 scores for all rows.
	zeroQueryHits, err := c.Search(ctx, NewSearchOption(col, 3, []entity.Vector{entity.FloatVector{0, 0}}))
	require.NoError(t, err)
	require.Equal(t, 3, zeroQueryHits[0].ResultCount)
	for i := 0; i < 3; i++ {
		require.InDelta(t, float32(0.0), zeroQueryHits[0].Scores[i], 1e-5)
	}

	// Range filter radius=0.0 excludes zero-norm vector (0.0 is NOT > 0.0).
	posAnn := index.NewCustomAnnParam()
	posAnn.WithExtraParam("radius", 0.0)
	rangePos, err := c.Search(ctx, NewSearchOption(col, 3, []entity.Vector{entity.FloatVector{1, 0}}).
		WithAnnParam(posAnn))
	require.NoError(t, err)
	require.Equal(t, 1, rangePos[0].ResultCount)
	posID, _ := rangePos[0].IDs.GetAsInt64(0)
	require.Equal(t, int64(1), posID)

	// Range filter radius=-0.5, range_filter=0.5 includes zero-norm vector (score=0.0).
	midAnn := index.NewCustomAnnParam()
	midAnn.WithExtraParam("radius", -0.5)
	midAnn.WithExtraParam("range_filter", 0.5)
	rangeMid, err := c.Search(ctx, NewSearchOption(col, 3, []entity.Vector{entity.FloatVector{1, 0}}).
		WithAnnParam(midAnn))
	require.NoError(t, err)
	require.Equal(t, 1, rangeMid[0].ResultCount)
	midID, _ := rangeMid[0].IDs.GetAsInt64(0)
	require.Equal(t, int64(2), midID)
	require.InDelta(t, float32(0.0), rangeMid[0].Scores[0], 1e-5)

	// SearchIterator omitting WithANNSField on FLAT+COSINE also returns exact 0.0 score & order.
	iter, err := c.SearchIterator(ctx, NewSearchIteratorOption(col, entity.FloatVector{1, 0}).
		WithBatchSize(2).
		WithIteratorLimit(3))
	require.NoError(t, err)
	var iterIDs []int64
	var iterScores []float32
	for {
		page, iterErr := iter.Next(ctx)
		if iterErr == io.EOF {
			break
		}
		require.NoError(t, iterErr)
		for i := 0; i < page.ResultCount; i++ {
			id, _ := page.IDs.GetAsInt64(i)
			iterIDs = append(iterIDs, id)
			iterScores = append(iterScores, page.Scores[i])
		}
	}
	require.Equal(t, []int64{1, 2, 3}, iterIDs)
	require.InDelta(t, float32(1.0), iterScores[0], 1e-5)
	require.InDelta(t, float32(0.0), iterScores[1], 1e-5)
	require.InDelta(t, float32(-1.0), iterScores[2], 1e-5)

	// Multi-vector collection omitting WithANNSField must still return ErrInvalidArgument.
	const multiCol = "prfix_multi_vec"
	ms := entity.NewSchema().WithName(multiCol).
		WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).
		WithField(entity.NewField().WithName("v1").WithDataType(entity.FieldTypeFloatVector).WithDim(2)).
		WithField(entity.NewField().WithName("v2").WithDataType(entity.FieldTypeFloatVector).WithDim(2))
	require.NoError(t, c.CreateCollection(ctx, NewCreateCollectionOption(multiCol, ms)))
	cleanupSQLCollection(t, c, multiCol, 15*time.Second)
	task, err := c.CreateIndex(ctx, NewCreateIndexOption(multiCol, "v1", index.NewFlatIndex(entity.L2)))
	require.NoError(t, err)
	require.NoError(t, task.Await(ctx))

	_, err = c.Search(ctx, NewSearchOption(multiCol, 3, []entity.Vector{entity.FloatVector{1, 0}}))
	require.ErrorIs(t, err, ErrInvalidArgument)
}
