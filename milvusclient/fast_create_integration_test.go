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
	"encoding/json"
	"errors"
	"github.com/stretchr/testify/require"
	"reflect"
	"strconv"
	"testing"
	"time"

	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/index"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
)

func fastCreateName(prefix string) string {
	return prefix + "_" + strconv.FormatInt(time.Now().UnixNano(), 36)
}

func fastCreateSchema(name string) *entity.Schema {
	return entity.NewSchema().WithName(name).WithAutoID(true).
		WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true).WithIsAutoID(true)).
		WithField(entity.NewField().WithName("v1").WithDataType(entity.FieldTypeFloatVector).WithDim(3)).
		WithField(entity.NewField().WithName("v2").WithDataType(entity.FieldTypeFloatVector).WithDim(3))
}

func fastCreateAssertUnchanged(t *testing.T, c *Client, before [][]string) {
	t.Helper()
	if after := schemaCatalogSnapshot(t, c); !reflect.DeepEqual(after, before) {
		t.Fatalf("failed create left collection/partition/table/sequence/index artifacts: before=%v after=%v", before, after)
	}
}

func TestFastCreateSQLDefaultIndexMetricAndAutoLoad(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	// Official Go v3.0.0 drops WithMetricType from both Request and Indexes.
	// Native Milvus 3.0.2 observes AUTO/COSINE for all three inputs.
	for _, requested := range []entity.MetricType{"", entity.L2, entity.IP} {
		t.Run(string(requested), func(t *testing.T) {
			name := fastCreateName("fast_default_" + string(requested))
			option := SimpleCreateCollectionOptions(name, 3)
			if requested != "" {
				option.WithMetricType(requested)
			}
			require.NoError(t, c.CreateCollection(ctx, option))
			fastCreateCleanup(t, c, name)
			def, err := c.DescribeIndex(ctx, NewDescribeIndexOption(name, "vector"))
			require.NoError(t, err)
			params := def.Index.Params()
			require.Falsef(t, params["index_type"] != "AUTOINDEX" || params["metric_type"] != "COSINE" || params["M"] != "16" || params["efConstruction"] != "128", "%v %v", "fast empty KV did not resolve to AUTO/COSINE", params)
			state, err := c.GetLoadState(ctx, NewGetLoadStateOption(name))
			require.Falsef(t, err != nil || state.State != entity.LoadStateLoaded, "%v %v", state, err)
			inserted, err := c.Insert(ctx, NewRowBasedInsertOption(name, map[string]any{"vector": []float32{1, 0, 0}, "tag": "dynamic"}))
			require.Falsef(t, err != nil || inserted.InsertCount != 1 || inserted.IDs.Len() != 1, "%v %v", inserted, err)
			hits, err := c.Search(ctx, NewSearchOption(name, 1, []entity.Vector{entity.FloatVector{1, 0, 0}}).WithANNSField("vector").WithAnnParam(index.NewHNSWAnnParam(64)).WithOutputFields("tag"))
			require.Falsef(t, err != nil || len(hits) != 1 || hits[0].ResultCount != 1 || hits[0].Scores[0] != 1, "%v %v", hits, err)
		})
	}
}

func TestFastCreateSQLExplicitIndexAndRenamedVarcharPK(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := fastCreateName("fast_explicit_renamed")
	option := SimpleCreateCollectionOptions(name, 3).WithAutoID(false).WithVarcharPK(true, 32).
		WithPKFieldName("key").WithVectorFieldName("embedding").WithDynamicSchema(false).
		WithMetricType(entity.COSINE).WithIndexOptions(NewCreateIndexOption(name, "embedding", index.NewHNSWIndex(entity.IP, 8, 32)).WithIndexName("explicit_ip"))
	require.NoError(t, c.CreateCollection(ctx, option))
	fastCreateCleanup(t, c, name)
	description, err := c.DescribeCollection(ctx, NewDescribeCollectionOption(name))
	require.NoError(t, err)
	pk := description.Schema.PKField()
	if description.Schema.AutoID || description.Schema.EnableDynamicField || pk.Name != "key" || pk.DataType != entity.FieldTypeVarChar || pk.TypeParams["max_length"] != "32" {
		t.Fatal(description.Schema, pk)
	}
	def, err := c.DescribeIndex(ctx, NewDescribeIndexOption(name, "explicit_ip"))
	require.Falsef(t, err != nil || def.Index.Params()["metric_type"] != "IP", "%v %v", def, err)
	if _, err = c.Insert(ctx, NewRowBasedInsertOption(name, map[string]any{"key": "a", "embedding": []float32{1, 0, 0}})); err != nil {
		t.Fatal(err)
	}
	hits, err := c.Search(ctx, NewSearchOption(name, 1, []entity.Vector{entity.FloatVector{1, 0, 0}}).WithANNSField("embedding"))
	require.Falsef(t, err != nil || len(hits) != 1 || hits[0].ResultCount != 1, "%v %v", hits, err)
}

func TestFastCreateSQLCustomAttachedIndexesDoNotLoad(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := fastCreateName("fast_custom_indexes")
	option := NewCreateCollectionOption(name, fastCreateSchema(name)).WithIndexOptions(
		NewCreateIndexOption(name, "v1", index.NewHNSWIndex(entity.L2, 8, 32)).WithIndexName("first"),
		NewCreateIndexOption(name, "v2", index.NewFlatIndex(entity.IP)).WithIndexName("second"))
	require.NoError(t, c.CreateCollection(ctx, option))
	fastCreateCleanup(t, c, name)
	names, err := c.ListIndexes(ctx, NewListIndexOption(name))
	require.Falsef(t, err != nil || !reflect.DeepEqual(names, []string{"first", "second"}), "%v %v", names, err)
	state, err := c.GetLoadState(ctx, NewGetLoadStateOption(name))
	require.Falsef(t, err != nil || state.State != entity.LoadStateNotLoad, "%v %v %v", "custom schema was automatically loaded", state, err)
	if _, err = c.Query(ctx, NewQueryOption(name)); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal("unloaded custom collection admitted reads", err)
	}
}

func TestFastCreateSQLPreflightsLaterInvalidIndex(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := fastCreateName("fast_invalid_later")
	before := schemaCatalogSnapshot(t, c)
	err := c.CreateCollection(ctx, NewCreateCollectionOption(name, fastCreateSchema(name)).WithIndexOptions(
		NewCreateIndexOption(name, "v1", index.NewHNSWIndex(entity.L2, 8, 32)),
		NewCreateIndexOption(name, "v2", index.NewBinIvfFlatIndex(entity.HAMMING, 4))))
	require.Falsef(t, !errors.Is(err, ErrUnsupported), "%v %v", "later field/index mismatch not rejected", err)
	fastCreateAssertUnchanged(t, c, before)
}

func fastCreateGuard(t *testing.T, c *Client, name, clause string) {
	t.Helper()
	constraint := "fast_guard_" + name
	ddl := "ALTER TABLE " + c.relation(catalogName) + " ADD CONSTRAINT " + pq.QuoteIdentifier(constraint) + " CHECK (name <> " + pq.QuoteLiteral(name) + " OR (" + clause + "))"
	if _, err := c.db.ExecContext(context.Background(), ddl); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if _, err := c.db.ExecContext(context.Background(), "ALTER TABLE "+c.relation(catalogName)+" DROP CONSTRAINT IF EXISTS "+pq.QuoteIdentifier(constraint)); err != nil {
			t.Error(err)
		}
	})
}

func fastCreateAssertCommitted(t *testing.T, c *Client, name string, indexes []string) string {
	t.Helper()
	ctx := context.Background()
	description, err := c.DescribeCollection(ctx, NewDescribeCollectionOption(name))
	require.Falsef(t, err != nil || description.Loaded || description.Schema.PKField().ID != 100, "%v %v %v", "base collection and field identities must be committed and unloaded", description, err)
	names, err := c.ListIndexes(ctx, NewListIndexOption(name))
	require.Falsef(t, err != nil || !reflect.DeepEqual(names, indexes), "%v %v %v", "unexpected committed indexes", names, err)
	physical := collectionPhysicalName(t, c, name)
	var data string
	require.NoError(t, c.db.QueryRowContext(ctx, "SELECT definition FROM "+c.relation(catalogName)+" WHERE physical_name=$1", physical).Scan(&data))
	var def collectionDefinition
	require.NoError(t, json.Unmarshal([]byte(data), &def))
	if loaded, ok := def.SQL.Partitions[defaultPartitionName]; !ok || loaded {
		t.Fatal("default partition must be committed and unloaded")
	}
	return physical
}

func TestFastCreateSQLSecondIndexFailurePreservesCommittedStages(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := fastCreateName("fast_second_sql_failure")
	require.NoError(t, c.ensureCatalog(ctx))
	fastCreateGuard(t, c, name, "position("+pq.QuoteLiteral(`"v2"`)+" in indexes) = 0")
	err := c.CreateCollection(ctx, NewCreateCollectionOption(name, fastCreateSchema(name)).WithIndexOptions(
		NewCreateIndexOption(name, "v1", index.NewHNSWIndex(entity.L2, 8, 32)),
		NewCreateIndexOption(name, "v2", index.NewHNSWIndex(entity.IP, 8, 32))))
	var dbError *Error
	require.Falsef(t, !errors.As(err, &dbError) || dbError.SQLState() != "23514", "%v %v", "did not reach second index metadata CHECK", err)
	fastCreateCleanup(t, c, name)
	physical := fastCreateAssertCommitted(t, c, name, []string{"v1"})
	var first, second, sequence bool
	const presence = " FROM pg_catalog.pg_class r JOIN pg_catalog.pg_namespace n ON n.oid=r.relnamespace WHERE n.nspname=$1 AND r.relname="
	query := "SELECT EXISTS(SELECT 1" + presence + "$2),EXISTS(SELECT 1" + presence + "$3),EXISTS(SELECT 1" + presence + "$4)"
	if err = c.db.QueryRowContext(ctx, query, c.schema, physicalANNIndexName(physical, "v1", 101), physicalANNIndexName(physical, "v2", 102), physical+"_auto").Scan(&first, &second, &sequence); err != nil || !first || second || !sequence {
		t.Fatal("expected base AutoID sequence and first index, with failed DDL rolled back", first, second, sequence, err)
	}
}

func TestFastCreateSQLLoadFailurePreservesCommittedStages(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := fastCreateName("fast_load_sql_failure")
	require.NoError(t, c.ensureCatalog(ctx))
	fastCreateGuard(t, c, name, "NOT loaded")
	err := c.CreateCollection(ctx, SimpleCreateCollectionOptions(name, 3).WithIndexOptions(
		NewCreateIndexOption(name, "vector", index.NewHNSWIndex(entity.L2, 8, 32))))
	var dbError *Error
	require.Falsef(t, !errors.As(err, &dbError) || dbError.SQLState() != "23514", "%v %v", "did not reach fast load metadata CHECK", err)
	fastCreateCleanup(t, c, name)
	fastCreateAssertCommitted(t, c, name, []string{"vector"})
}

func TestFastCreateSQLPreflightsExplicitEmptyIndexList(t *testing.T) {
	c := integrationClient(t)
	name := fastCreateName("fast_explicit_empty")
	before := schemaCatalogSnapshot(t, c)
	indexes := make([]official.CreateIndexOption, 0)
	err := c.CreateCollection(context.Background(), SimpleCreateCollectionOptions(name, 3).WithIndexOptions(indexes...))
	require.Falsef(t, !errors.Is(err, ErrInvalidArgument), "%v %v", "fast load accepted a vector without an index", err)
	fastCreateAssertUnchanged(t, c, before)
}

// Wire malformed requests are covered by TestFastCreateIndexPreparationRejectsMalformedRequests.
// This schema-dependent failure still runs through public DDL preflight.
func TestFastCreateSQLRejectsUnknownAttachedField(t *testing.T) {
	c := integrationClient(t)
	const name = "fast_unknown_field"
	before := schemaCatalogSnapshot(t, c)
	err := c.CreateCollection(context.Background(), NewCreateCollectionOption(name, fastCreateSchema(name)).WithIndexOptions(
		NewCreateIndexOption(name, "absent", index.NewFlatIndex(entity.L2))))
	require.ErrorIs(t, err, ErrInvalidArgument)
	fastCreateAssertUnchanged(t, c, before)
}
func TestFastCreateSQLStageRejectsMovedCollectionAndReboundOID(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name, moved := fastCreateName("fast_stage_original"), fastCreateName("fast_stage_moved")
	require.NoError(t, c.CreateCollection(ctx, NewCreateCollectionOption(name, fastCreateSchema(name))))
	fastCreateCleanup(t, c, name)
	var physical string
	var oid int64
	if err := c.transaction(ctx, "FastCreateTestReadOID", true, func(tx *sql.Tx) error {
		record, err := c.collection(ctx, tx, name, false)
		if err != nil {
			return err
		}
		physical = record.physical
		oid, err = c.lockCollectionTableOID(ctx, tx, record.physical, "ACCESS SHARE")
		return err
	}); err != nil {
		t.Fatal(err)
	}
	require.NoError(t, c.RenameCollection(ctx, NewRenameCollectionOption(name, moved)))
	require.NoError(t, c.CreateAlias(ctx, NewCreateAliasOption(moved, name)))
	if err := c.transaction(ctx, "FastCreateTestMovedStage", false, func(tx *sql.Tx) error {
		_, err := c.createdCollectionForStage(ctx, tx, name, physical)
		return err
	}); !errors.Is(err, ErrNotFound) {
		t.Fatal("creation stage followed alias to renamed collection", err)
	}
	require.NoError(t, c.DropAlias(ctx, NewDropAliasOption(name)))
	require.NoError(t, c.CreateCollection(ctx, NewCreateCollectionOption(name, fastCreateSchema(name))))
	fastCreateCleanup(t, c, name)
	if err := c.transaction(ctx, "FastCreateTestRecreatedStage", false, func(tx *sql.Tx) error {
		_, err := c.createdCollectionForStage(ctx, tx, name, physical)
		return err
	}); !errors.Is(err, ErrConflict) {
		t.Fatal("creation stage followed replacement collection", err)
	}
	if err := c.transaction(ctx, "FastCreateTestReboundOID", false, func(tx *sql.Tx) error {
		record, err := c.collection(ctx, tx, name, true)
		if err != nil {
			return err
		}
		return c.lockCollectionExpectedOID(ctx, tx, record, "ACCESS SHARE", oid)
	}); !errors.Is(err, ErrConflict) {
		t.Fatal("creation stage accepted an SDK-owned table with a different OID", err)
	}
}
