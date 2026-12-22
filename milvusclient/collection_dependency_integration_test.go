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
	"errors"
	"fmt"
	"github.com/stretchr/testify/require"
	"reflect"
	"strings"
	"testing"
	"time"

	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/index"
)

type collectionDependencyRow struct {
	ID    int64
	Label string
}
type collectionDependencyState struct {
	Physical    string
	Schema      []byte
	Indexes     string
	Loaded      bool
	Consistency int32
	OID         int64
	Partitions  map[string]bool
	Rows        []collectionDependencyRow
}

func collectionDependencyRows(ctx context.Context, c *Client, relation string) ([]collectionDependencyRow, error) {
	rows, err := c.db.QueryContext(ctx, `SELECT "f100","f101" FROM `+relation+` ORDER BY "f100"`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	result := []collectionDependencyRow{}
	for rows.Next() {
		var row collectionDependencyRow
		if err = rows.Scan(&row.ID, &row.Label); err != nil {
			return nil, err
		}
		result = append(result, row)
	}
	return result, rows.Err()
}
func collectionDependencySnapshot(ctx context.Context, c *Client, name string) (collectionDependencyState, error) {
	var state collectionDependencyState
	err := c.db.QueryRowContext(ctx, "SELECT physical_name,definition,indexes,loaded FROM "+c.relation(catalogName)+" WHERE name=$1", name).Scan(&state.Physical, &state.Schema, &state.Indexes, &state.Loaded)
	if err != nil {
		return state, err
	}
	if err = c.db.QueryRowContext(ctx, `SELECT r.oid::bigint FROM pg_catalog.pg_class r JOIN pg_catalog.pg_namespace n ON n.oid=r.relnamespace WHERE n.nspname=$1 AND r.relname=$2`, c.schema, state.Physical).Scan(&state.OID); err != nil {
		return state, err
	}
	_, meta, _, err := decodeDefinition(string(state.Schema), name, state.Loaded)
	if err != nil {
		return state, err
	}
	state.Consistency = int32(meta.Consistency)
	state.Partitions = meta.Partitions
	state.Rows, err = collectionDependencyRows(ctx, c, c.relation(state.Physical))
	return state, err
}
func collectionDependencyPublicRows(ctx context.Context, c *Client, name string) (map[int64]string, error) {
	result, err := c.Query(ctx, NewQueryOption(name).WithOutputFields("id", "label"))
	if err != nil {
		return nil, err
	}
	ids, labels := result.GetColumn("id"), result.GetColumn("label")
	if ids == nil || labels == nil || ids.Len() != result.Len() || labels.Len() != result.Len() {
		return nil, fmt.Errorf("query returned incomplete columns")
	}
	values := map[int64]string{}
	for i := 0; i < result.Len(); i++ {
		key, err := ids.GetAsInt64(i)
		if err != nil {
			return nil, err
		}
		label, err := labels.GetAsString(i)
		if err != nil {
			return nil, err
		}
		values[key] = label
	}
	return values, nil
}

// Run with the harness's ordinary integration role. The test creates only its
// own collection/view and never creates a role or elevates privileges.
func TestDropCollectionProtectsExternalView(t *testing.T) {
	c := integrationClient(t)
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	var role string
	require.NoError(t, c.db.QueryRowContext(ctx, "SELECT current_user").Scan(&role))
	t.Logf("ordinary integration role=%s", role)
	name := "collection_dependency_guard"
	schema := entity.NewSchema().WithName(name).
		WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).
		WithField(entity.NewField().WithName("label").WithDataType(entity.FieldTypeVarChar).WithMaxLength(32)).
		WithField(entity.NewField().WithName("vector").WithDataType(entity.FieldTypeFloatVector).WithDim(2))
	require.NoError(t, c.CreateCollection(ctx, NewCreateCollectionOption(name, schema)))
	cleanupSQLCollection(t, c, name, 30*time.Second)
	inserted, err := c.Insert(ctx, NewColumnBasedInsertOption(name, column.NewColumnInt64("id", []int64{1, 2}), column.NewColumnVarChar("label", []string{"one", "two"}), column.NewColumnFloatVector("vector", 2, [][]float32{{1, 0}, {2, 0}})))
	require.Falsef(t, err != nil || inserted.InsertCount != 2, "%v %v", inserted, err)
	dependencyIndexAndLoad(t, c, ctx, name)
	before, err := collectionDependencySnapshot(ctx, c, name)
	require.NoError(t, err)
	expectedRows := []collectionDependencyRow{{1, "one"}, {2, "two"}}
	expectedPublic := map[int64]string{1: "one", 2: "two"}
	require.Falsef(t, !reflect.DeepEqual(before.Rows, expectedRows) || !before.Loaded, "%v %v", "collection fixture is not readable/loaded", before)
	public, err := collectionDependencyPublicRows(ctx, c, name)
	require.Falsef(t, err != nil || !reflect.DeepEqual(public, expectedPublic), "%v %v", public, err)
	view := c.relation("collection_dependency_external_view")
	if _, err = c.db.ExecContext(ctx, "CREATE VIEW "+view+` AS SELECT "f100","f101" FROM `+c.relation(before.Physical)); err != nil {
		t.Fatal(err)
	}
	viewExists := true
	t.Cleanup(func() {
		if viewExists {
			cleanup, stop := context.WithTimeout(context.Background(), 30*time.Second)
			defer stop()
			if _, err := c.db.ExecContext(cleanup, "DROP VIEW "+view); err != nil {
				t.Error(err)
			}
		}
	})
	viewBefore, err := collectionDependencyRows(ctx, c, view)
	require.Falsef(t, err != nil || !reflect.DeepEqual(viewBefore, expectedRows), "%v %v %v", "external view fixture is not readable", viewBefore, err)
	dropErr := c.DropCollection(ctx, NewDropCollectionOption(name))
	if !errors.Is(dropErr, ErrConflict) {
		t.Errorf("DropCollection must reject external view dependency with ErrConflict: %v", dropErr)
	}
	// Check all three independently, even when the error contract itself failed.
	// Merely keeping the view's pg_class entry would miss an invalidated view.
	after, err := collectionDependencySnapshot(ctx, c, name)
	if err != nil || !reflect.DeepEqual(after, before) {
		t.Errorf("rejected drop changed catalog/schema/data/partitions: before=%+v after=%+v err=%v", before, after, err)
	}
	viewAfter, err := collectionDependencyRows(ctx, c, view)
	if err != nil || !reflect.DeepEqual(viewAfter, viewBefore) {
		t.Errorf("external view became unreadable or changed: before=%v after=%v err=%v", viewBefore, viewAfter, err)
	}
	public, err = collectionDependencyPublicRows(ctx, c, name)
	if err != nil || !reflect.DeepEqual(public, expectedPublic) {
		t.Errorf("collection became unreadable through public Query: rows=%v err=%v", public, err)
	}
	if t.Failed() {
		return
	}
	if _, err = c.db.ExecContext(ctx, "DROP VIEW "+view); err != nil {
		t.Fatal(err)
	}
	viewExists = false
	if err = c.DropCollection(ctx, NewDropCollectionOption(name)); err != nil {
		t.Fatal("drop still failed after explicitly removing the dependent view", err)
	}
	exists, err := c.HasCollection(ctx, NewHasCollectionOption(name))
	require.Falsef(t, err != nil || exists, "%v %v %v", "collection catalog row remained", exists, err)
	var physicalExists bool
	if err = c.db.QueryRowContext(ctx, `SELECT EXISTS(SELECT 1 FROM pg_catalog.pg_class r JOIN pg_catalog.pg_namespace n ON n.oid=r.relnamespace WHERE n.nspname=$1 AND r.relname=$2)`, c.schema, before.Physical).Scan(&physicalExists); err != nil || physicalExists {
		t.Fatal("physical collection remained", physicalExists, err)
	}
	var partitions int
	if err = c.db.QueryRowContext(ctx, "SELECT count(*) FROM "+c.relation(catalogName)+" WHERE physical_name=$1", before.Physical).Scan(&partitions); err != nil || partitions != 0 {
		t.Fatal("collection partition metadata remained", partitions, err)
	}
}

func dependencyIndexAndLoad(t *testing.T, c *Client, ctx context.Context, name string) {
	t.Helper()
	task, err := c.CreateIndex(ctx, NewCreateIndexOption(name, "vector", index.NewFlatIndex(entity.L2)))
	require.NoError(t, err)
	require.NoError(t, task.Await(ctx))
	load, err := c.LoadCollection(ctx, NewLoadCollectionOption(name))
	require.NoError(t, err)
	require.NoError(t, load.Await(ctx))
}

type collectionDependencySequence struct {
	OID    int64
	Name   string
	Column string
}

func collectionDependencyAutoCollection(t *testing.T, c *Client, name string) (collectionDependencyState, []collectionDependencySequence) {
	t.Helper()
	ctx := context.Background()
	schema := entity.NewSchema().WithName(name).WithAutoID(true).
		WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true).WithIsAutoID(true)).
		WithField(entity.NewField().WithName("label").WithDataType(entity.FieldTypeVarChar).WithMaxLength(32)).
		WithField(entity.NewField().WithName("vector").WithDataType(entity.FieldTypeFloatVector).WithDim(2))
	require.NoError(t, c.CreateCollection(ctx, NewCreateCollectionOption(name, schema)))
	t.Cleanup(func() {
		cleanup, stop := context.WithTimeout(context.Background(), 30*time.Second)
		defer stop()
		exists, err := c.HasCollection(cleanup, NewHasCollectionOption(name))
		if err != nil {
			t.Error(err)
			return
		}
		if exists {
			if err = c.DropCollection(cleanup, NewDropCollectionOption(name)); err != nil {
				t.Error(err)
			}
		}
	})
	inserted, err := c.Insert(ctx, NewColumnBasedInsertOption(name,
		column.NewColumnVarChar("label", []string{"one", "two"}),
		column.NewColumnFloatVector("vector", 2, [][]float32{{1, 0}, {2, 0}})))
	require.Falsef(t, err != nil || inserted.InsertCount != 2 || inserted.IDs == nil || inserted.IDs.Len() != 2, "%v %v", inserted, err)
	dependencyIndexAndLoad(t, c, ctx, name)
	state, err := collectionDependencySnapshot(ctx, c, name)
	require.Falsef(t, err != nil || len(state.Rows) != 2, "%v %v", state, err)
	rows, err := c.db.QueryContext(ctx, `SELECT s.oid::bigint,s.relname,a.attname
 FROM pg_catalog.pg_class s JOIN pg_catalog.pg_depend d ON d.objid=s.oid
 JOIN pg_catalog.pg_attribute a ON a.attrelid=d.refobjid AND a.attnum=d.refobjsubid
 WHERE s.relkind IN ('S','z') AND d.classid='pg_catalog.pg_class'::regclass
 AND d.refclassid='pg_catalog.pg_class'::regclass AND d.refobjid=$1::oid
 AND d.deptype IN ('a','i') ORDER BY a.attname`, state.OID)
	require.NoError(t, err)
	defer rows.Close()
	sequences := []collectionDependencySequence{}
	for rows.Next() {
		var sequence collectionDependencySequence
		err = rows.Scan(&sequence.OID, &sequence.Name, &sequence.Column)
		require.NoError(t, err)
		sequences = append(sequences, sequence)
	}
	err = rows.Err()
	require.NoError(t, err)
	require.Falsef(t, len(sequences) != 2 || sequences[0].Column != "_og_row_id" || sequences[1].Column != "f100", "%v %v", "fixture must have distinct internal BIGSERIAL and public AutoID owned sequences", sequences)
	return state, sequences
}

func collectionDependencyAssertRemoved(t *testing.T, c *Client, name string, state collectionDependencyState, sequences []collectionDependencySequence) {
	t.Helper()
	ctx := context.Background()
	exists, err := c.HasCollection(ctx, NewHasCollectionOption(name))
	require.Falsef(t, err != nil || exists, "%v %v %v", "collection catalog remained", exists, err)
	oids := []int64{state.OID}
	for _, sequence := range sequences {
		oids = append(oids, sequence.OID)
	}
	for _, oid := range oids {
		var relationExists bool
		if err = c.db.QueryRowContext(ctx, "SELECT EXISTS(SELECT 1 FROM pg_catalog.pg_class WHERE oid=$1::oid)", oid).Scan(&relationExists); err != nil || relationExists {
			t.Fatal("dropped collection relation or owned sequence remained", oid, relationExists, err)
		}
	}
}

func TestDropCollectionRejectsUnexpectedColumns(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	const name = "drop_column_drift"
	state, _ := collectionDependencyAutoCollection(t, c, name)
	table := c.relation(state.Physical)
	for _, change := range [][2]string{
		{"ADD COLUMN extra integer DEFAULT 7", "DROP COLUMN extra"},
		{"ALTER COLUMN f101 DROP NOT NULL", "ALTER COLUMN f101 SET NOT NULL"},
		{"ALTER COLUMN f101 TYPE varchar(32)", "ALTER COLUMN f101 TYPE text"},
	} {
		_, err := c.db.ExecContext(ctx, "ALTER TABLE "+table+" "+change[0])
		require.NoError(t, err)
		require.ErrorIs(t, c.DropCollection(ctx, NewDropCollectionOption(name)), ErrConflict)
		require.ErrorIs(t, c.TruncateCollection(ctx, NewTruncateCollectionOption(name)), ErrConflict)
		got, err := collectionDependencySnapshot(ctx, c, name)
		require.NoError(t, err)
		require.Equal(t, state.Rows, got.Rows)
		_, err = c.db.ExecContext(ctx, "ALTER TABLE "+table+" "+change[1])
		require.NoError(t, err)
	}
}

func TestDropCollectionAllowsOwnedSequences(t *testing.T) {
	c := integrationClient(t)
	name := "collection_owned_sequences"
	state, sequences := collectionDependencyAutoCollection(t, c, name)
	if err := c.DropCollection(context.Background(), NewDropCollectionOption(name)); err != nil {
		t.Fatal("own BIGSERIAL/default and public AutoID dependencies must not prevent drop", err)
	}
	collectionDependencyAssertRemoved(t, c, name, state, sequences)
}

func TestDropCollectionCleansCatalogWhenPhysicalTableMissing(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	const name = "collection_missing_physical_drop"
	const alias = "collection_missing_physical_alias"
	original, _ := collectionDependencyAutoCollection(t, c, name)
	require.NoError(t, c.CreateAlias(ctx, NewCreateAliasOption(name, alias)))
	require.NoError(t, c.CreatePartition(ctx, NewCreatePartitionOption(name, "p1")))

	// Simulate an externally dropped physical table while catalog metadata remains.
	if _, err := c.db.ExecContext(ctx, "DROP TABLE "+c.relation(original.Physical)+" RESTRICT"); err != nil {
		t.Fatal(err)
	}
	if err := c.DropCollection(ctx, NewDropCollectionOption(alias)); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("DropCollection via alias must be rejected, got: %v", err)
	}
	if err := c.DropCollection(ctx, NewDropCollectionOption(name)); !errors.Is(err, ErrConflict) {
		t.Fatalf("DropCollection with existing alias must be rejected, got: %v", err)
	}
	require.NoError(t, c.DropAlias(ctx, NewDropAliasOption(alias)))
	if err := c.DropCollection(ctx, NewDropCollectionOption(name)); err != nil {
		t.Fatalf("DropCollection must succeed with DROP TABLE IF EXISTS and clean catalog: %v", err)
	}
	exists, err := c.HasCollection(ctx, NewHasCollectionOption(name))
	require.NoError(t, err)
	require.False(t, exists)
	aliasExists, err := c.HasCollection(ctx, NewHasCollectionOption(alias))
	require.NoError(t, err)
	require.False(t, aliasExists)
	var partitions int
	require.NoError(t, c.db.QueryRowContext(ctx, "SELECT count(*) FROM "+c.relation(catalogName)+" WHERE physical_name=$1", original.Physical).Scan(&partitions))
	require.Equal(t, 0, partitions)
}

func TestLegacyCatalogMarkerRejectedClearly(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	require.NoError(t, c.ensureCatalog(ctx))
	if _, err := c.db.ExecContext(ctx, "COMMENT ON TABLE "+c.relation(catalogName)+" IS 'opengauss.milvus.go.catalog.v1'"); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		_, _ = c.db.ExecContext(context.Background(), "COMMENT ON TABLE "+c.relation(catalogName)+" IS '"+catalogMarker+"'")
	})
	_, err := c.ListCollections(ctx, NewListCollectionOption())
	require.ErrorIs(t, err, ErrConflict, "cached readiness cannot authenticate a replaced object")
	fresh := integrationClient(t)
	_, err = fresh.ListCollections(ctx, NewListCollectionOption())
	if !errors.Is(err, ErrConflict) {
		t.Fatalf("expected ErrConflict for legacy catalog.v1 marker, got %v", err)
	}
	if strings.Contains(err.Error(), "UpgradeCollectionStorage") {
		t.Fatalf("legacy catalog error must not refer to removed UpgradeCollectionStorage: %v", err)
	}
}

func TestDropCollectionProtectsExternalOwnedSequenceDefault(t *testing.T) {
	for _, target := range []string{"_og_row_id", "f100"} {
		t.Run(target, func(t *testing.T) {
			c := integrationClient(t)
			ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
			defer cancel()
			name := "collection_external_sequence"
			before, sequences := collectionDependencyAutoCollection(t, c, name)
			var sequence collectionDependencySequence
			for _, candidate := range sequences {
				if candidate.Column == target {
					sequence = candidate
				}
			}
			require.Falsef(t, sequence.OID == 0, "%v %v", "owned sequence missing", target)
			external := c.relation("collection_sequence_external_default")
			if _, err := c.db.ExecContext(ctx, "CREATE TABLE "+external+` ("value" BIGINT DEFAULT nextval(`+pq.QuoteLiteral(c.relation(sequence.Name))+`::regclass))`); err != nil {
				t.Fatal(err)
			}
			externalExists := true
			t.Cleanup(func() {
				if externalExists {
					cleanup, stop := context.WithTimeout(context.Background(), 30*time.Second)
					defer stop()
					if _, err := c.db.ExecContext(cleanup, "DROP TABLE "+external); err != nil {
						t.Error(err)
					}
				}
			})
			var first int64
			if err := c.db.QueryRowContext(ctx, "INSERT INTO "+external+` DEFAULT VALUES RETURNING "value"`).Scan(&first); err != nil {
				t.Fatal("external default must work before drop", err)
			}
			var hasDependency bool
			if err := c.db.QueryRowContext(ctx, `SELECT EXISTS(SELECT 1 FROM pg_catalog.pg_depend d
 JOIN pg_catalog.pg_attrdef a ON d.classid='pg_catalog.pg_attrdef'::regclass AND d.objid=a.oid
 WHERE a.adrelid=$1::regclass AND d.refclassid='pg_catalog.pg_class'::regclass AND d.refobjid=$2::oid)`, external, sequence.OID).Scan(&hasDependency); err != nil || !hasDependency {
				t.Fatal("external default lacks real sequence dependency", hasDependency, err)
			}
			if err := c.DropCollection(ctx, NewDropCollectionOption(name)); !errors.Is(err, ErrConflict) {
				t.Errorf("external default referencing owned sequence must prevent drop: %v", err)
			}
			after, err := collectionDependencySnapshot(ctx, c, name)
			if err != nil || !reflect.DeepEqual(after, before) {
				t.Errorf("rejected drop changed collection state: before=%+v after=%+v err=%v", before, after, err)
			}
			var second int64
			if err = c.db.QueryRowContext(ctx, "INSERT INTO "+external+` DEFAULT VALUES RETURNING "value"`).Scan(&second); err != nil || second <= first {
				t.Errorf("external default/sequence stopped working: first=%d second=%d err=%v", first, second, err)
			}
			public, err := collectionDependencyPublicRows(ctx, c, name)
			if err != nil || len(public) != len(before.Rows) {
				t.Errorf("rejected drop made public Query unreadable: rows=%v err=%v", public, err)
			}
			for _, row := range before.Rows {
				if public[row.ID] != row.Label {
					t.Errorf("rejected drop changed public row: want=%+v rows=%v", row, public)
				}
			}
			if t.Failed() {
				return
			}
			if _, err = c.db.ExecContext(ctx, "DROP TABLE "+external); err != nil {
				t.Fatal(err)
			}
			externalExists = false
			if err = c.DropCollection(ctx, NewDropCollectionOption(name)); err != nil {
				t.Fatal("drop failed after explicitly removing external default", err)
			}
			collectionDependencyAssertRemoved(t, c, name, before, sequences)
		})
	}
}
