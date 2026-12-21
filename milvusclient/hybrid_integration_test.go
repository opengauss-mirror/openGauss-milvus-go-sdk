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
	"encoding/binary"
	"errors"
	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/stretchr/testify/require"
	"math"
	"reflect"
	"testing"
	"time"

	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/index"
)

func hybridSQLFixture(t *testing.T, c *Client, name string) {
	t.Helper()
	ctx := context.Background()
	schema := entity.NewSchema().WithName(name).
		WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).
		WithField(entity.NewField().WithName("label").WithDataType(entity.FieldTypeVarChar).WithMaxLength(32)).
		WithField(entity.NewField().WithName("a").WithDataType(entity.FieldTypeFloatVector).WithDim(2)).
		WithField(entity.NewField().WithName("b").WithDataType(entity.FieldTypeFloatVector).WithDim(2))
	require.NoError(t, c.CreateCollection(ctx, NewCreateCollectionOption(name, schema)))
	fastCreateCleanup(t, c, name)
	if _, err := c.Insert(ctx, NewColumnBasedInsertOption(name,
		column.NewColumnInt64("id", []int64{1, 2, 10, 11}),
		column.NewColumnVarChar("label", []string{"one", "two", "ten", "eleven"}),
		column.NewColumnFloatVector("a", 2, [][]float32{{1, 0}, {2, 0}, {3, 0}, {4, 0}}),
		column.NewColumnFloatVector("b", 2, [][]float32{{0, 2}, {0, 1}, {0, 3}, {0, -1}}))); err != nil {
		t.Fatal(err)
	}
	for field, metric := range map[string]entity.MetricType{"a": entity.L2, "b": entity.IP} {
		task, err := c.CreateIndex(ctx, NewCreateIndexOption(name, field, index.NewFlatIndex(metric)))
		require.NoError(t, err)
		err = task.Await(ctx)
		require.NoError(t, err)
	}
	load, err := c.LoadCollection(ctx, NewLoadCollectionOption(name))
	require.NoError(t, err)
	err = load.Await(ctx)
	require.NoError(t, err)
}

func hybridSQLOption(name string) HybridSearchOption {
	return NewHybridSearchOption(name, 3,
		NewAnnRequest("a", 4, entity.FloatVector{0, 0}, entity.FloatVector{4, 0}),
		NewAnnRequest("b", 4, entity.FloatVector{0, 1}, entity.FloatVector{0, -1})).WithOutputFields("id", "label")
}

func hybridSQLAssertIDs(t *testing.T, result []ResultSet) {
	t.Helper()
	require.Falsef(t, len(result) != 2, "%v", result)
	for q, expected := range [][]int64{{1, 10, 2}, {11, 2, 10}} {
		ids, ok := result[q].IDs.(*column.ColumnInt64)
		if !ok || !reflect.DeepEqual(ids.Data(), expected) || result[q].GetColumn("label").Len() != 3 || result[q].GetColumn("id").Len() != 3 {
			t.Fatal(q, result[q], expected)
		}
	}
}

func TestHybridSQLRRFMultipleQueriesWithSingleConnection(t *testing.T) {
	c := integrationClient(t)
	c.db.SetMaxOpenConns(1)
	c.db.SetMaxIdleConns(1)
	name := "hybrid_rrf_single_pool"
	hybridSQLFixture(t, c, name)
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	result, err := c.HybridSearch(ctx, hybridSQLOption(name))
	require.NoError(t, err)
	hybridSQLAssertIDs(t, result)
	if c.Stats().InUse != 0 {
		t.Fatal("HybridSearch retained its connection", c.Stats())
	}
}

func TestHybridSQLBM25AndDenseRoutesFuseLoadedPartition(t *testing.T) {
	c := integrationClient(t)
	c.db.SetMaxOpenConns(1)
	ctx := context.Background()
	name := "hybrid_bm25_dense"
	schema, _, text, generated := bm25MutationSchema(name, false, false)
	schema.WithField(entity.NewField().WithName("vector").WithDataType(entity.FieldTypeFloatVector).WithDim(2))
	require.NoError(t, c.CreateCollection(ctx, NewCreateCollectionOption(name, schema)))
	fastCreateCleanup(t, c, name)
	require.NoError(t, c.CreatePartition(ctx, NewCreatePartitionOption(name, "p1")))
	if _, err := c.Insert(ctx, NewColumnBasedInsertOption(name,
		column.NewColumnInt64("id", []int64{1, 4, 5}),
		column.NewColumnVarChar(text, []string{"quartz", "garden", "green"}),
		column.NewColumnFloatVector("vector", 2, [][]float32{{10, 0}, {100, 0}, {100, 0}}))); err != nil {
		t.Fatal(err)
	}
	if _, err := c.Insert(ctx, NewColumnBasedInsertOption(name,
		column.NewColumnInt64("id", []int64{2, 3}),
		column.NewColumnVarChar(text, []string{"quartz", "saffron"}),
		column.NewColumnFloatVector("vector", 2, [][]float32{{1, 0}, {3, 0}})).WithPartition("p1")); err != nil {
		t.Fatal(err)
	}
	for _, option := range []CreateIndexOption{
		NewCreateIndexOption(name, "vector", index.NewFlatIndex(entity.IP)),
		NewCreateIndexOption(name, generated, index.NewAutoIndex(entity.BM25)),
	} {
		task, err := c.CreateIndex(ctx, option)
		require.NoError(t, err)
		err = task.Await(ctx)
		require.NoError(t, err)
	}
	load, err := c.LoadPartitions(ctx, NewLoadPartitionsOption(name, "p1"))
	require.NoError(t, err)
	err = load.Await(ctx)
	require.NoError(t, err)
	textQueries := []entity.Vector{entity.Text("quartz"), entity.Text("saffron")}
	textOnly, err := c.Search(ctx, NewSearchOption(name, 1, textQueries).WithANNSField(generated).WithPartitions("p1"))
	require.Falsef(t, err != nil || len(textOnly) != 2 || textOnly[0].ResultCount != 1 || textOnly[1].ResultCount != 1, "%v %v", textOnly, err)
	option := func(ranker Reranker) HybridSearchOption {
		return NewHybridSearchOption(name, 2,
			NewAnnRequest(generated, 1, textQueries...),
			NewAnnRequest("vector", 1, entity.FloatVector{1, 0}, entity.FloatVector{1, 0}),
		).WithPartitions("p1").WithOutputFields("*").WithReranker(ranker)
	}
	assertScores := func(ranker Reranker, expected []map[int64]float32) {
		t.Helper()
		result, err := c.HybridSearch(ctx, option(ranker))
		require.Falsef(t, err != nil || len(result) != 2, "%v %v", result, err)
		for q, page := range result {
			require.Falsef(t, page.ResultCount != len(expected[q]) || page.GetColumn(generated) != nil, "%v %v", q, page)
			for i, score := range page.Scores {
				id, err := page.IDs.GetAsInt64(i)
				require.NoError(t, err)
				want, ok := expected[q][id]
				if !ok || math.Abs(float64(score-want)) > 1e-6 {
					t.Fatal(q, id, score, expected[q])
				}
				body, err := page.GetColumn(text).GetAsString(i)
				require.Falsef(t, err != nil || body != map[int64]string{2: "quartz", 3: "saffron"}[id], "%v %v %v %v", q, id, body, err)
				delete(expected[q], id)
			}
		}
	}
	assertScores(NewRRFReranker(), []map[int64]float32{{2: 1.0 / 61, 3: 1.0 / 61}, {3: 2.0 / 61}})
	assertScores(hybridRawWeightedRanker{}, []map[int64]float32{
		{2: 0.75 * textOnly[0].Scores[0], 3: 0.75},
		{3: 0.75*textOnly[1].Scores[0] + 0.75},
	})
	for _, invalid := range []*AnnRequest{
		NewAnnRequest("vector", 1, entity.Text("quartz")),
		NewAnnRequest(generated, 1, entity.FloatVector{1, 0}),
	} {
		req := NewHybridSearchOption(name, 1,
			NewAnnRequest(generated, 1, entity.Text("quartz")), invalid).WithPartitions("p1")
		result, err := c.HybridSearch(ctx, req)
		require.Falsef(t, result != nil || !errors.Is(err, ErrInvalidArgument), "%v %v %v", "mismatched route must fail the whole request", result, err)
	}
}

func TestHybridSQLDistinctCandidateWindowRemainsBounded(t *testing.T) {
	c := integrationClient(t)
	c.db.SetMaxOpenConns(1)
	ctx := context.Background()
	name := "hybrid_duplicate_window"
	hybridSQLFixture(t, c, name)
	if _, err := c.Insert(ctx, NewColumnBasedInsertOption(name,
		column.NewColumnInt64("id", []int64{1, 1, 1, 1, 1}),
		column.NewColumnVarChar("label", []string{"duplicate0", "duplicate1", "duplicate2", "duplicate3", "duplicate4"}),
		column.NewColumnFloatVector("a", 2, [][]float32{{.1, 0}, {.1, 0}, {.1, 0}, {.1, 0}, {.1, 0}}),
		column.NewColumnFloatVector("b", 2, [][]float32{{0, 100}, {0, 100}, {0, 100}, {0, 100}, {0, 100}}))); err != nil {
		t.Fatal(err)
	}
	result, err := c.HybridSearch(ctx, NewHybridSearchOption(name, 3,
		NewAnnRequest("a", 3, entity.FloatVector{0, 0}),
		NewAnnRequest("b", 3, entity.FloatVector{0, 1})).WithOutputFields("label"))
	require.Falsef(t, err != nil || len(result) != 1, "%v %v", result, err)
	ids, ok := result[0].IDs.(*column.ColumnInt64)
	require.Falsef(t, !ok || !reflect.DeepEqual(ids.Data(), []int64{1}), "%v %v", "route candidate window refilled beyond its limit", result)
	label, err := result[0].GetColumn("label").GetAsString(0)
	require.Falsef(t, err != nil || label != "duplicate4", "%v %v %v", "final projection did not select the latest visible version", label, err)
}

func TestHybridSQLLaterRouteFailureReturnsNoQueriesAndCanRetry(t *testing.T) {
	c := integrationClient(t)
	c.db.SetMaxOpenConns(1)
	name := "hybrid_later_failure"
	hybridSQLFixture(t, c, name)
	var physical string
	err := c.db.QueryRowContext(context.Background(), "SELECT physical_name FROM "+c.relation(catalogName)+" WHERE name=$1", name).Scan(&physical)
	require.NoError(t, err)
	if _, err = c.db.ExecContext(context.Background(), "ALTER TABLE "+c.relation(physical)+` RENAME COLUMN "f103" TO "b_moved"`); err != nil {
		t.Fatal(err)
	}
	restored := false
	t.Cleanup(func() {
		if !restored {
			if _, err := c.db.ExecContext(context.Background(), "ALTER TABLE "+c.relation(physical)+` RENAME COLUMN "b_moved" TO "f103"`); err != nil {
				t.Error(err)
			}
		}
	})
	result, err := c.HybridSearch(context.Background(), hybridSQLOption(name))
	var databaseError *pq.Error
	require.Falsef(t, result != nil || !errors.As(err, &databaseError) || string(databaseError.Code) != "42703", "%v %v %v", "failed later route published earlier queries", result, err)
	if _, err = c.db.ExecContext(context.Background(), "ALTER TABLE "+c.relation(physical)+` RENAME COLUMN "b_moved" TO "f103"`); err != nil {
		t.Fatal(err)
	}
	restored = true
	result, err = c.HybridSearch(context.Background(), hybridSQLOption(name))
	require.NoError(t, err)
	hybridSQLAssertIDs(t, result)
}

// SET LOCAL lasts for the whole transaction. A successful route must restore
// the actual incoming values before the next route; a failed route aborts the
// transaction instead of issuing more SQL on an aborted connection.
func withHybridANNSettingsTx(ctx context.Context, tx *sql.Tx, settings annSearchSpec, run func() error) error {
	restore, err := beginANNSettings(ctx, tx, settings, true)
	if err != nil {
		return err
	}
	if err := run(); err != nil {
		return err
	}
	return restore()
}

func TestHybridSQLANNSettingsRestoreBeforeNextRoute(t *testing.T) {
	c := integrationClient(t)
	c.db.SetMaxOpenConns(1)
	c.db.SetMaxIdleConns(1)
	ctx := context.Background()
	var baseline string
	var pid int64
	require.NoError(t, c.db.QueryRowContext(ctx, "SELECT current_setting('hnsw_ef_search'),pg_backend_pid()").Scan(&baseline, &pid))
	err := c.transaction(ctx, "HybridGUCRegression", true, func(tx *sql.Tx) error {
		if err := withHybridANNSettingsTx(ctx, tx, annSearchSpec{Settings: map[string]string{"hnsw_ef_search": "53"}}, func() error {
			var actual string
			var currentPID int64
			if err := tx.QueryRowContext(ctx, "SELECT current_setting('hnsw_ef_search'),pg_backend_pid()").Scan(&actual, &currentPID); err != nil {
				return err
			}
			if actual != "53" || currentPID != pid {
				t.Errorf("route tuning not applied on the same connection: %s %d", actual, currentPID)
			}
			return nil
		}); err != nil {
			return err
		}
		return withHybridANNSettingsTx(ctx, tx, annSearchSpec{}, func() error {
			var actual string
			if err := tx.QueryRowContext(ctx, "SELECT current_setting('hnsw_ef_search')").Scan(&actual); err != nil {
				return err
			}
			if actual != baseline {
				t.Errorf("next untuned route inherited %s, want %s", actual, baseline)
			}
			return nil
		})
	})
	require.NoError(t, err)
	var after string
	if err = c.db.QueryRowContext(ctx, "SELECT current_setting('hnsw_ef_search')").Scan(&after); err != nil || after != baseline {
		t.Fatal(after, baseline, err)
	}
}

func TestHybridSQLPhysicalANNAndFailureRestorePoolSettings(t *testing.T) {
	c := integrationClient(t)
	c.db.SetMaxOpenConns(1)
	c.db.SetMaxIdleConns(1)
	ctx := context.Background()
	name := "hybrid_physical_ann"
	hybridSQLFixture(t, c, name)
	require.NoError(t, c.ReleaseCollection(ctx, NewReleaseCollectionOption(name)))
	for _, field := range []string{"a", "b"} {
		require.NoError(t, c.DropIndex(ctx, NewDropIndexOption(name, field)))
	}
	for field, definition := range map[string]index.Index{"a": index.NewHNSWIndex(entity.L2, 4, 16), "b": index.NewIvfFlatIndex(entity.IP, 2)} {
		task, err := c.CreateIndex(ctx, NewCreateIndexOption(name, field, definition))
		require.NoError(t, err)
		err = task.Await(ctx)
		require.NoError(t, err)
	}
	load, err := c.LoadCollection(ctx, NewLoadCollectionOption(name))
	require.NoError(t, err)
	err = load.Await(ctx)
	require.NoError(t, err)
	var baselineEF, baselineProbe string
	var pid int64
	err = c.db.QueryRowContext(ctx, "SELECT current_setting('hnsw_ef_search'),current_setting('ivfflat_probes'),pg_backend_pid()").Scan(&baselineEF, &baselineProbe, &pid)
	require.NoError(t, err)
	option := NewHybridSearchOption(name, 3,
		NewAnnRequest("a", 4, entity.FloatVector{0, 0}, entity.FloatVector{4, 0}).WithAnnParam(index.NewHNSWAnnParam(53)),
		NewAnnRequest("b", 4, entity.FloatVector{0, 1}, entity.FloatVector{0, -1}).WithAnnParam(index.NewIvfAnnParam(2))).WithOutputFields("id", "label")
	result, err := c.HybridSearch(ctx, option)
	require.NoError(t, err)
	hybridSQLAssertIDs(t, result)
	assertSettings := func() {
		t.Helper()
		var ef, probes string
		var currentPID int64
		if err := c.db.QueryRowContext(ctx, "SELECT current_setting('hnsw_ef_search'),current_setting('ivfflat_probes'),pg_backend_pid()").Scan(&ef, &probes, &currentPID); err != nil || ef != baselineEF || probes != baselineProbe || currentPID != pid {
			t.Fatal("hybrid route polluted pooled settings", ef, probes, currentPID, err)
		}
	}
	assertSettings()
	var physical string
	err = c.db.QueryRowContext(ctx, "SELECT physical_name FROM "+c.relation(catalogName)+" WHERE name=$1", name).Scan(&physical)
	require.NoError(t, err)
	if _, err = c.db.ExecContext(ctx, "ALTER TABLE "+c.relation(physical)+` RENAME COLUMN "f101" TO "label_moved"`); err != nil {
		t.Fatal(err)
	}
	defer func() {
		if _, err := c.db.ExecContext(ctx, "ALTER TABLE "+c.relation(physical)+` RENAME COLUMN "label_moved" TO "f101"`); err != nil {
			t.Error(err)
		}
	}()
	result, err = c.HybridSearch(ctx, option)
	var databaseError *pq.Error
	require.Falsef(t, result != nil || !errors.As(err, &databaseError) || string(databaseError.Code) != "42703", "%v %v %v", "failed final projection published fused results", result, err)
	assertSettings()
}

// Keep the raw-score integration contract explicit when the official default normalizes.
type hybridRawWeightedRanker struct{}

func (hybridRawWeightedRanker) GetParams() []*commonpb.KeyValuePair {
	return []*commonpb.KeyValuePair{{Key: "strategy", Value: "weighted"}, {Key: "params", Value: `{"weights":[0.75,0.25],"norm_score":false}`}}
}
func TestHybridSQLPreparesEveryRouteBeforeExecutingFirst(t *testing.T) {
	c := integrationClient(t)
	c.db.SetMaxOpenConns(1)
	name := "hybrid_prepare_all"
	hybridSQLFixture(t, c, name)
	ctx := context.Background()
	var physical string
	require.NoError(t, c.db.QueryRowContext(ctx, "SELECT physical_name FROM "+c.relation(catalogName)+" WHERE name=$1", name).Scan(&physical))
	damaged := false
	t.Cleanup(func() {
		if !damaged {
			return
		}
		cleanup, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer cancel()
		if _, err := c.db.ExecContext(cleanup, "ALTER TABLE "+c.relation(physical)+` RENAME COLUMN a_moved TO f102`); err != nil {
			t.Error(err)
		}
	})
	_, err := c.db.ExecContext(ctx, "ALTER TABLE "+c.relation(physical)+` RENAME COLUMN f102 TO a_moved`)
	require.NoError(t, err)
	damaged = true
	// Executing route a would fail with SQLSTATE 42703; route b must reject during preparation first.
	for _, mode := range []string{"late NaN", "late wrong dimension"} {
		request, err := hybridSQLOption(name).HybridRequest()
		require.NoError(t, err)
		hybridRequestPlaceholder(t, request.Requests[1], func(group *commonpb.PlaceholderGroup) {
			if mode == "late NaN" {
				binary.LittleEndian.PutUint32(group.Placeholders[0].Values[1], math.Float32bits(float32(math.NaN())))
			} else {
				group.Placeholders[0].Values[1] = []byte{0, 0, 0, 0}
			}
		})
		result, err := c.HybridSearch(ctx, &hybridRawTestOption{request: request})
		require.ErrorIs(t, err, ErrInvalidArgument)
		require.Nil(t, result)
		var alive int
		require.NoError(t, c.db.QueryRowContext(ctx, "SELECT 1").Scan(&alive))
		require.Equal(t, 1, alive)
	}
	_, err = c.db.ExecContext(ctx, "ALTER TABLE "+c.relation(physical)+` RENAME COLUMN a_moved TO f102`)
	require.NoError(t, err)
	damaged = false
	result, err := c.HybridSearch(ctx, hybridSQLOption(name))
	require.NoError(t, err)
	hybridSQLAssertIDs(t, result)
}
