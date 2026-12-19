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
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
	"github.com/stretchr/testify/require"
)

func TestUpgradeSparseFieldRejectsInvalidScopeAndApplyWithoutManifest(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	c := new(Client)
	for _, options := range []SparseFieldUpgradeOptions{
		{CollectionName: "wrong.name", FieldName: "v", Dimension: 16},
		{CollectionName: "items", FieldName: "wrong.name", Dimension: 16},
		{CollectionName: "items", FieldName: "v", Dimension: 0},
		{CollectionName: "items", FieldName: "v", Dimension: 1000000001},
		{CollectionName: "items", FieldName: "v", Dimension: 16, Apply: true},
	} {
		if _, err := c.UpgradeSparseField(ctx, options); !errors.Is(err, ErrInvalidArgument) {
			t.Fatal(options, err)
		}
	}
}

func TestSparseUpgradeManifestDirectCreateAndCommitOutcome(t *testing.T) {
	path := filepath.Join(t.TempDir(), "sparse-manifest.json")

	// Creating a new manifest writes directly via O_EXCL; known rollback removes it.
	manifest, err := writeNewSparseUpgradeManifest(path, []byte("evidence"))
	require.NoError(t, err)
	data, err := os.ReadFile(path)
	require.NoError(t, err)
	require.Equal(t, "evidence", string(data))

	// Refuses to overwrite an existing file and leaves its contents intact.
	if _, err = writeNewSparseUpgradeManifest(path, []byte("overwrite")); !errors.Is(err, ErrConflict) {
		t.Fatalf("expected ErrConflict for existing manifest, got %v", err)
	}
	data, err = os.ReadFile(path)
	require.NoError(t, err)
	require.Equal(t, "evidence", string(data))

	// Known failure removes the file we created.
	if err = manifest.finish(ErrConflict); !errors.Is(err, ErrConflict) {
		t.Fatal(err)
	}
	if _, err = os.Stat(path); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("known rollback kept manifest: %v", err)
	}

	// Commit success retains the written manifest untouched.
	manifest, err = writeNewSparseUpgradeManifest(path, []byte("committed"))
	require.NoError(t, err)
	require.NoError(t, manifest.finish(nil))
	data, err = os.ReadFile(path)
	require.NoError(t, err)
	require.Equal(t, "committed", string(data))
}

func TestSparseUpgradeManifestRetainsFileOnUnknownCommit(t *testing.T) {
	path := filepath.Join(t.TempDir(), "sparse-unknown.json")
	manifest, err := writeNewSparseUpgradeManifest(path, []byte("evidence"))
	require.NoError(t, err)

	serverErr := &pq.Error{Severity: pq.Epanic, Code: "XX000", Message: "server panic"}
	err = manifest.finish(commitOperationError(context.Background(), "UpgradeSparseField", errors.Join(serverErr, io.EOF)))
	var sdkErr *Error
	var pg *pq.Error
	if !errors.Is(err, ErrCommitUnknown) || !errors.As(err, &sdkErr) || sdkErr.SQLState() != "XX000" ||
		!errors.As(err, &pg) || pg != serverErr || !errors.Is(err, io.EOF) || !strings.Contains(err.Error(), path) {
		t.Fatalf("expected unknown commit outcome naming manifest path with original causes: %v", err)
	}
	data, readErr := os.ReadFile(path)
	require.NoError(t, readErr)
	require.Equal(t, "evidence", string(data))
}
