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
	"encoding/json"
	"errors"
	"github.com/stretchr/testify/require"
	"os"
	"path/filepath"
	"testing"

	"github.com/milvus-io/milvus/client/v3/entity"
)

func TestUpgradeSparseFieldRejectsMissingCoordinateColumn(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	const name = "sparse_missing_coordinates"
	createSparseSQLTestCollection(t, c, name, 8)
	table := c.relation(collectionPhysicalName(t, c, name))
	_, err := c.db.ExecContext(ctx, "ALTER TABLE "+table+" RENAME COLUMN f102 TO detached")
	require.NoError(t, err)
	opts := SparseFieldUpgradeOptions{CollectionName: name, FieldName: "v", Dimension: 16,
		ManifestPath: filepath.Join(t.TempDir(), "upgrade.json"), Apply: true}
	_, err = c.UpgradeSparseField(ctx, opts)
	require.ErrorIs(t, err, ErrConflict)
	require.NoFileExists(t, opts.ManifestPath)
	_, err = c.db.ExecContext(ctx, "ALTER TABLE "+table+" RENAME COLUMN detached TO f102")
	require.NoError(t, err)
	opts.Apply = false
	plan, err := c.UpgradeSparseField(ctx, opts)
	require.NoError(t, err)
	require.EqualValues(t, 8, plan.OldDimension)
}

func TestUpgradeSparseFieldPreviewsAndExpandsOwnedField(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	const name = "sparse_expand_owned"
	createSparseSQLTestCollection(t, c, name, 8)
	value := sparseSQLEmbedding(t, []uint32{0, 7}, []float32{-1, 2})
	empty := sparseSQLEmbedding(t, nil, nil)
	if _, err := c.Insert(ctx, sparseSQLMixedOption(t, name, []int64{1, 2, 3}, []string{"signed", "empty", "null"},
		[]entity.SparseEmbedding{value, empty}, []bool{true, true, false})); err != nil {
		t.Fatal(err)
	}
	manifest := filepath.Join(t.TempDir(), "sparse-upgrade.json")
	options := SparseFieldUpgradeOptions{CollectionName: name, FieldName: "v", Dimension: 16, ManifestPath: manifest}
	plan, err := c.UpgradeSparseField(ctx, options)
	require.Falsef(t, err != nil || plan.OldDimension != 8 || plan.NewDimension != 16 || plan.RowCount != 3 || plan.PhysicalOID <= 0 || plan.Applied || plan.NoOp, "%v %v", plan, err)
	if _, err = os.Stat(manifest); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("dry run wrote the manifest", err)
	}
	options.Apply = true
	plan, err = c.UpgradeSparseField(ctx, options)
	require.Falsef(t, err != nil || !plan.Applied, "%v %v", plan, err)
	data, err := os.ReadFile(manifest)
	require.NoError(t, err)
	var saved struct {
		BackupKind   string                 `json:"backup_kind"`
		Plan         SparseFieldUpgradePlan `json:"plan"`
		SchemaBefore json.RawMessage        `json:"schema_before"`
	}
	if err = json.Unmarshal(data, &saved); err != nil || saved.BackupKind != "migration_manifest_not_data_backup" ||
		len(saved.SchemaBefore) == 0 || saved.Plan.PhysicalOID != plan.PhysicalOID || saved.Plan.Applied {
		t.Fatal(saved, err)
	}
	description, err := c.DescribeCollection(ctx, NewDescribeCollectionOption(name))
	require.NoError(t, err)
	dim, err := schemaField(description.Schema, "v").GetDim()
	require.Falsef(t, err != nil || dim != 16, "%v %v", dim, err)
	assertSparseSQLRow(t, c, name, 1, value)
	assertSparseSQLRow(t, c, name, 2, empty)
	assertSparseSQLRow(t, c, name, 3, nil)
	high := sparseSQLEmbedding(t, []uint32{15}, []float32{4})
	if _, err = c.Insert(ctx, sparseSQLMixedOption(t, name, []int64{4}, []string{"high"}, []entity.SparseEmbedding{high}, []bool{true})); err != nil {
		t.Fatal(err)
	}
	hits, err := c.Search(ctx, NewSearchOption(name, 1, []entity.Vector{high}).WithANNSField("v"))
	require.Falsef(t, err != nil || len(hits) != 1, "%v %v", hits, err)
	advancedSQLHits(t, hits[0], []int64{4}, []float32{16})
	repeat, err := c.UpgradeSparseField(ctx, options)
	require.Falsef(t, err != nil || !repeat.NoOp || repeat.Applied, "%v %v", repeat, err)
}

func TestUpgradeSparseFieldRejectsShrinkDependentAndExistingManifest(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	const name = "sparse_expand_rejections"
	createSparseSQLTestCollection(t, c, name, 8)
	physical := collectionPhysicalName(t, c, name)
	manifest := filepath.Join(t.TempDir(), "existing.json")
	require.NoError(t, os.WriteFile(manifest, []byte("existing"), 0o600))
	options := SparseFieldUpgradeOptions{CollectionName: name, FieldName: "v", Dimension: 7, Apply: true, ManifestPath: manifest}
	if _, err := c.UpgradeSparseField(ctx, options); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
	options.Dimension = 16
	if _, err := c.UpgradeSparseField(ctx, options); !errors.Is(err, ErrConflict) {
		t.Fatal(err)
	}
	if data, err := os.ReadFile(manifest); err != nil || string(data) != "existing" {
		t.Fatal(string(data), err)
	}
	view := c.relation("sparse_expand_external_view")
	if _, err := c.db.ExecContext(ctx, "CREATE VIEW "+view+" AS SELECT f102_sparse FROM "+c.relation(physical)); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if _, err := c.db.ExecContext(context.Background(), "DROP VIEW "+view); err != nil {
			t.Error(err)
		}
	})
	options.ManifestPath = filepath.Join(t.TempDir(), "unused.json")
	if _, err := c.UpgradeSparseField(ctx, options); !errors.Is(err, ErrConflict) {
		t.Fatal(err)
	}
	if _, err := os.Stat(options.ManifestPath); !errors.Is(err, os.ErrNotExist) {
		t.Fatal(err)
	}
	description, err := c.DescribeCollection(ctx, NewDescribeCollectionOption(name))
	require.NoError(t, err)
	dim, err := schemaField(description.Schema, "v").GetDim()
	require.Falsef(t, err != nil || dim != 8, "%v %v", dim, err)
}
