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
	"errors"
	"fmt"
	"io"
	"math"
	"testing"

	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/index"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
	"github.com/stretchr/testify/require"
)

func TestCoreDataLifecycle(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	for _, metric := range []entity.MetricType{entity.L2, entity.IP, entity.COSINE} {
		name := "data_" + string(metric)
		require.NoError(t, c.CreateCollection(ctx, official.NewCreateCollectionOption(name, testSchema())))
		createIndexAndLoad(t, c, name, "vector", index.NewFlatIndex(metric))
		inserted, err := c.Insert(ctx, official.NewColumnBasedInsertOption(name).WithInt64Column("id", []int64{1, 2, 3}).WithVarcharColumn("label", []string{"red", "blue", "中文'"}).WithFloatVectorColumn("vector", 2, [][]float32{{3, 4}, {1, 0}, {-2, 1}}))
		require.NoError(t, err)
		require.Falsef(t, inserted.InsertCount != 3 || inserted.IDs.Len() != 3, "%v", inserted)
		rows, err := c.Get(ctx, official.NewQueryOption(name).WithIDs(column.NewColumnInt64("id", []int64{1, 3})).WithOutputFields("id", "label", "vector"))
		require.Falsef(t, err != nil || rows.Len() != 2, "%v %v", rows, err)
		var decoded []*struct {
			ID    int64  `milvus:"name:id"`
			Label string `milvus:"name:label"`
		}
		if err = rows.Unmarshal(&decoded); err != nil || len(decoded) != 2 {
			t.Fatal(decoded, err)
		}
		query := entity.FloatVector{0, 0}
		wantIDs := []int64{2, 3, 1}
		wantScores := []float32{1, 5, 25}
		if metric == entity.IP {
			query = entity.FloatVector{1, 0}
			wantIDs = []int64{1, 2, 3}
			wantScores = []float32{3, 1, -2}
		}
		if metric == entity.COSINE {
			query = entity.FloatVector{0, 1}
			wantIDs = []int64{1, 3, 2}
			wantScores = []float32{.8, float32(1 / math.Sqrt(5)), 0}
		}
		results, err := c.Search(ctx, official.NewSearchOption(name, 3, []entity.Vector{query}).WithANNSField("vector").WithOutputFields("label"))
		require.Falsef(t, err != nil || len(results) != 1, "%v %v", results, err)
		for i, id := range wantIDs {
			got, e := results[0].IDs.GetAsInt64(i)
			if e != nil || got != id || math.Abs(float64(results[0].Scores[i]-wantScores[i])) > 1e-5 {
				t.Fatalf("%s row%d id=%d score=%g", metric, i, got, results[0].Scores[i])
			}
		}
		decoded = nil
		if err = results[0].Unmarshal(&decoded); err != nil || len(decoded) != 3 || decoded[0].ID != wantIDs[0] {
			t.Fatal(decoded, err)
		}
		sliced := results[0].Slice(1, 2)
		decoded = nil
		if err = sliced.Unmarshal(&decoded); err != nil || len(decoded) != 1 || decoded[0].ID != wantIDs[1] {
			t.Fatal(decoded, err)
		}
		if _, err = c.Insert(ctx, official.NewColumnBasedInsertOption(name).WithInt64Column("id", []int64{4, 5}).WithVarcharColumn("label", []string{"ok", "bad"}).WithFloatVectorColumn("vector", 2, [][]float32{{1, 1}, {1}})); err == nil {
			t.Fatal("bad dimension accepted")
		}
		rows, err = c.Query(ctx, official.NewQueryOption(name).WithOutputFields("id"))
		require.Falsef(t, err != nil || rows.Len() != 3, "%v %v %v", "partial write", rows, err)
		_, err = c.Search(ctx, official.NewSearchOption(name, 1, []entity.Vector{query}).WithANNSField("vector").WithSearchParam("unknown", "1"))
		require.Falsef(t, !errors.Is(err, ErrUnsupported), "%v", err)
		err = c.DropCollection(ctx, official.NewDropCollectionOption(name))
		require.NoError(t, err)
	}
}

func TestFillfactorAndLargeBatchWriteRollback(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	c.fillfactor = 50

	const size = 512
	name := "fillfactor_large_batch"
	require.NoError(t, c.CreateCollection(ctx, NewCreateCollectionOption(name, testSchema())))
	fastCreateCleanup(t, c, name)

	physical := collectionPhysicalName(t, c, name)
	var options string
	require.NoError(t, c.db.QueryRowContext(ctx, "SELECT reloptions::text FROM pg_catalog.pg_class WHERE oid=$1::regclass", c.relation(physical)).Scan(&options))
	require.Contains(t, options, "fillfactor=50")

	ids := make([]int64, size)
	labels := make([]string, size)
	vectors := make([][]float32, size)
	for i := range ids {
		ids[i], labels[i], vectors[i] = int64(i), "批量中文", []float32{float32(i), -.125}
	}
	insert := NewColumnBasedInsertOption(name, column.NewColumnInt64("id", ids), column.NewColumnVarChar("label", labels), column.NewColumnFloatVector("vector", 2, vectors))
	result, err := c.Insert(ctx, insert)
	require.NoError(t, err)
	require.Equal(t, int64(size), result.InsertCount)
	require.Equal(t, size, result.IDs.Len())

	updated, err := c.Upsert(ctx, insert)
	require.NoError(t, err)
	require.Equal(t, int64(size), updated.UpsertCount)
	require.Equal(t, size, updated.IDs.Len())

	var active, all int
	query := "SELECT count(CASE WHEN NOT \"_og_deleted\" AND label='批量中文' THEN 1 END), count(*) FROM " + c.relation(physical)
	require.NoError(t, c.db.QueryRowContext(ctx, query).Scan(&active, &all))
	require.Equal(t, size, active)
	require.Equal(t, 2*size, all)

	_, err = c.db.ExecContext(ctx, "ALTER TABLE "+c.relation(physical)+" ADD CHECK (label<>'rejected')")
	require.NoError(t, err)
	labels[size-1] = "rejected"
	invalid := NewColumnBasedInsertOption(name, column.NewColumnInt64("id", ids), column.NewColumnVarChar("label", labels), column.NewColumnFloatVector("vector", 2, vectors))
	for _, run := range []func() error{
		func() error { _, err := c.Insert(ctx, invalid); return err },
		func() error { _, err := c.Upsert(ctx, invalid); return err },
	} {
		err = run()
		var server *pq.Error
		require.ErrorAs(t, err, &server)
		require.Equal(t, pq.ErrorCode("23514"), server.Code)
		require.NoError(t, c.db.QueryRowContext(ctx, query).Scan(&active, &all))
		require.Equal(t, size, active)
		require.Equal(t, 2*size, all)
	}
}

func TestEmptyVarcharRoundTrip(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	var textEmptyIsNull bool
	require.NoError(t, c.db.QueryRowContext(ctx, "SELECT ''::text IS NULL").Scan(&textEmptyIsNull))
	require.False(t, textEmptyIsNull, "SDK sessions must preserve empty strings instead of converting them to NULL")
	for _, nullable := range []bool{true, false} {
		name := fmt.Sprintf("empty_varchar_%t", nullable)
		schema := testSchema()
		schemaField(schema, "label").WithNullable(nullable)
		require.NoError(t, c.CreateCollection(ctx, NewCreateCollectionOption(name, schema)))
		fastCreateCleanup(t, c, name)
		physical := collectionPhysicalName(t, c, name)
		option := NewColumnBasedInsertOption(name).WithInt64Column("id", []int64{1, 2}).
			WithVarcharColumn("label", []string{"retained", ""}).
			WithFloatVectorColumn("vector", 2, [][]float32{{1, 0}, {2, 0}})
		inserted, err := c.Insert(ctx, option)
		require.NoError(t, err, name)
		require.Equal(t, int64(2), inserted.InsertCount, name)
		upserted, err := c.Upsert(ctx, option)
		require.NoError(t, err, name)
		require.Equal(t, int64(2), upserted.UpsertCount, name)
		var label sql.NullString
		require.NoError(t, c.db.QueryRowContext(ctx, "SELECT label FROM "+c.relation(physical)+` WHERE id=2 AND NOT "_og_deleted"`).Scan(&label), name)
		require.True(t, label.Valid, "%s: empty VARCHAR became NULL", name)
		require.Equal(t, "", label.String, name)
	}
}

func TestLargeBatchEmptyVarcharDynamicAndPartition(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	const batchSize = 512

	name := "amode_empty_dyn_part"
	schema := entity.NewSchema().WithName(name).WithDynamicFieldEnabled(true).
		WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).
		WithField(entity.NewField().WithName("label").WithDataType(entity.FieldTypeVarChar).WithMaxLength(64)).
		WithField(entity.NewField().WithName("opt_label").WithDataType(entity.FieldTypeVarChar).WithMaxLength(64).WithNullable(true)).
		WithField(entity.NewField().WithName("vector").WithDataType(entity.FieldTypeFloatVector).WithDim(2))

	require.NoError(t, c.CreateCollection(ctx, NewCreateCollectionOption(name, schema)))
	fastCreateCleanup(t, c, name)
	require.NoError(t, c.CreatePartition(ctx, NewCreatePartitionOption(name, "p1")))

	rows := make([]any, batchSize)
	for i := 0; i < batchSize; i++ {
		label := fmt.Sprintf("v-%d", i)
		if i%2 == 0 {
			label = ""
		}
		row := map[string]any{
			"id":     int64(i),
			"label":  label,
			"vector": []float32{float32(i), 0.5},
			"dyn":    label,
		}
		switch i % 3 {
		case 0:
			row["opt_label"] = ""
		case 1:
			row["opt_label"] = fmt.Sprintf("opt-%d", i)
		case 2:
			row["opt_label"] = nil
		}
		rows[i] = row
	}

	inserted, err := c.Insert(ctx, NewRowBasedInsertOption(name, rows...).WithPartition("p1"))
	require.NoError(t, err)
	require.Equal(t, int64(batchSize), inserted.InsertCount)

	upserted, err := c.Upsert(ctx, NewRowBasedInsertOption(name, rows...).WithPartition("p1"))
	require.NoError(t, err)
	require.Equal(t, int64(batchSize), upserted.UpsertCount)

	physical := collectionPhysicalName(t, c, name)
	var emptyLabels, emptyOptLabels, nullOptLabels int
	require.NoError(t, c.db.QueryRowContext(ctx, `SELECT
		count(CASE WHEN NOT "_og_deleted" AND label IS NOT NULL AND label = '' THEN 1 END),
		count(CASE WHEN NOT "_og_deleted" AND opt_label IS NOT NULL AND opt_label = '' THEN 1 END),
		count(CASE WHEN NOT "_og_deleted" AND opt_label IS NULL THEN 1 END)
		FROM `+c.relation(physical)+` WHERE "_og_partition"='p1'`).Scan(&emptyLabels, &emptyOptLabels, &nullOptLabels))
	require.Equal(t, batchSize/2, emptyLabels)
	require.Equal(t, (batchSize+2)/3, emptyOptLabels)
	require.Equal(t, batchSize/3, nullOptLabels)

	createIndexAndLoad(t, c, name, "vector", index.NewFlatIndex(entity.L2))
	require.NoError(t, c.AnalyzeCollection(ctx, name))

	rs, err := c.Query(ctx, NewQueryOption(name).WithPartitions("p1").WithFilter(`label == ""`).WithOutputFields("id", "label", "opt_label", "dyn"))
	require.NoError(t, err)
	require.Equal(t, batchSize/2, rs.Len())

	iter, err := c.QueryIterator(ctx, NewQueryIteratorOption(name).WithPartitions("p1").WithBatchSize(128).WithIteratorLimit(-1).WithOutputFields("id", "label", "opt_label", "dyn"))
	require.NoError(t, err)
	if closer, ok := iter.(io.Closer); ok {
		defer closer.Close()
	}

	seen := 0
	for {
		batch, err := iter.Next(ctx)
		if errors.Is(err, io.EOF) {
			break
		}
		require.NoError(t, err)
		idCol := batch.GetColumn("id")
		labelCol := batch.GetColumn("label")
		optCol := batch.GetColumn("opt_label")
		dynCol := batch.GetColumn("dyn")
		for j := 0; j < batch.Len(); j++ {
			idVal, err := idCol.GetAsInt64(j)
			require.NoError(t, err)
			i := int(idVal)
			wantLabel := fmt.Sprintf("v-%d", i)
			if i%2 == 0 {
				wantLabel = ""
			}
			isNull, err := labelCol.IsNull(j)
			require.NoError(t, err)
			require.False(t, isNull)
			gotLabel, err := labelCol.GetAsString(j)
			require.NoError(t, err)
			require.Equal(t, wantLabel, gotLabel)

			gotDyn, err := dynCol.GetAsString(j)
			require.NoError(t, err)
			require.Equal(t, wantLabel, gotDyn)

			optNull, err := optCol.IsNull(j)
			require.NoError(t, err)
			switch i % 3 {
			case 0:
				require.False(t, optNull, "id=%d: empty opt_label must not be NULL", i)
				gotOpt, err := optCol.GetAsString(j)
				require.NoError(t, err)
				require.Equal(t, "", gotOpt)
			case 1:
				require.False(t, optNull)
				gotOpt, err := optCol.GetAsString(j)
				require.NoError(t, err)
				require.Equal(t, fmt.Sprintf("opt-%d", i), gotOpt)
			case 2:
				require.True(t, optNull, "id=%d: omitted nullable opt_label must be NULL", i)
			}
			seen++
		}
	}
	require.Equal(t, batchSize, seen)
}
