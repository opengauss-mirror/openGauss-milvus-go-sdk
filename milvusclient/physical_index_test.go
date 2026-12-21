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
	"errors"
	"github.com/stretchr/testify/require"
	"reflect"
	"strings"
	"testing"

	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/index"
)

func TestPhysicalANNDefinitionCanonicalizesDefaultsAndNames(t *testing.T) {
	field := annTestField(entity.FieldTypeFloatVector, 3)
	omitted := map[string]string{"index_type": "HNSW", "metric_type": "L2"}
	explicit := index.NewHNSWIndex(entity.L2, 16, 64).Params()
	a, spec, err := newANNIndexDefinition(field, "_og_data_0123456789abcdef", "logical", omitted)
	require.NoError(t, err)
	b, _, err := newANNIndexDefinition(field, "_og_data_0123456789abcdef", "logical", explicit)
	require.Falsef(t, err != nil || a != b, "%v %v %v", a, b, err)
	require.Falsef(t, a.Type != "HNSW" || a.Execution != "HNSW" || a.BuildParams != `{"M":16,"efConstruction":64}` || len(a.Physical) != 48 || !strings.HasPrefix(a.Physical, "_og_idx_"), "%v", a)
	require.Falsef(t, a.Physical != physicalANNIndexName("_og_data_0123456789abcdef", "logical", field.ID), "%v", "nondeterministic physical identity")
	require.Falsef(t, a.Physical == physicalANNIndexName("_og_data_0123456789abcdef", "other", field.ID) || physicalANNIndexName("ab", "c", field.ID) == physicalANNIndexName("a", "bc", field.ID), "%v", "physical names collide")
	if !reflect.DeepEqual(a.params(), map[string]string{"index_type": "HNSW", "metric_type": "L2", "M": "16", "efConstruction": "64"}) {
		t.Fatal(a.params())
	}
	restored, err := storedANNIndexSpec(field, a)
	require.Falsef(t, err != nil || !reflect.DeepEqual(restored.BuildParams, spec.BuildParams) || restored.ExecutionType != spec.ExecutionType, "%v %v", restored, err)
}
func TestPhysicalANNAutoRetainsRequestedTypeAndRejectsStoredTampering(t *testing.T) {
	for _, tc := range []struct {
		kind             entity.FieldType
		metric           entity.MetricType
		dim              int64
		execution, build string
		physical         bool
	}{
		{entity.FieldTypeFloat16Vector, entity.IP, 3, "HNSW", `{"M":16,"efConstruction":128}`, true},
		{entity.FieldTypeBinaryVector, entity.HAMMING, 16, "BIN_IVF_FLAT", `{"nlist":100}`, true},
		{entity.FieldTypeSparseVector, entity.IP, 1000000000, "SPARSE_EXACT", `{}`, false},
	} {
		field := annTestField(tc.kind, tc.dim)
		def, _, err := newANNIndexDefinition(field, "_og_data_auto", "automatic", index.NewAutoIndex(tc.metric).Params())
		require.NoError(t, err)
		require.Falsef(t, def.Type != "AUTOINDEX" || def.Execution != tc.execution || def.BuildParams != tc.build || (def.Physical != "") != tc.physical, "%v", def)
		if _, err = storedANNIndexSpec(field, def); err != nil {
			t.Fatal("AUTO resolved defaults were mistaken for explicit knobs", err)
		}

	}
	params := index.WithExtraIndexParams(index.NewAutoIndex(entity.IP), map[string]string{"drop_ratio_build": "0.2"}).Params()
	if _, _, err := newANNIndexDefinition(annTestField(entity.FieldTypeSparseVector, 3), "_og_data_sparse", "auto", params); !errors.Is(err, ErrUnsupported) {
		t.Fatal("sparse AUTO silently ignored pruning", err)
	}
}
func TestPhysicalANNDDLOwnershipAndIntegerWhitelist(t *testing.T) {
	spec, err := parseANNIndexSpec(annTestField(entity.FieldTypeFloatVector, 3), index.NewHNSWIndex(entity.L2, 16, 64).Params())
	require.NoError(t, err)
	query, err := physicalIndexCreateSQL("a\"schema", "_og_data_test", "vector", "_og_idx_test", spec)
	want := `CREATE INDEX "_og_idx_test" ON "a""schema"."_og_data_test" USING "hnsw" ("vector" "pg_catalog"."vector_l2_ops") WITH (ef_construction=64,m=16)`
	require.Falsef(t, err != nil || query != want, "%v %v", query, err)
	mutations := []func(*annIndexSpec){
		func(s *annIndexSpec) { s.SQLMethod = "hnsw; DROP TABLE x" },
		func(s *annIndexSpec) { s.SQLOpClass = "vector_l2_ops; DROP" },
		func(s *annIndexSpec) { s.SQLParams = map[string]int{"m": 16, "ef_construction": 64, "injected": 1} },
	}
	for _, mutate := range mutations {
		bad := spec
		mutate(&bad)
		if _, err := physicalIndexCreateSQL("s", "t", "vector", "i", bad); !errors.Is(err, ErrConflict) {
			t.Fatal("unsafe DDL specification accepted", err)
		}
	}
}
func TestPhysicalANNSearchDefinitionRejectsTypeDowngrade(t *testing.T) {
	field := annTestField(entity.FieldTypeFloatVector, 3)
	original, _, err := newANNIndexDefinition(field, "_og_data_test", "nearest", index.NewHNSWIndex(entity.L2, 16, 64).Params())
	require.NoError(t, err)
	_, err = resolveStoredIndex(field, original)
	require.NoError(t, err)
	for _, kind := range []string{"FLAT", "unknown", ""} {
		bad := original
		bad.Type = kind
		if _, err = resolveStoredIndex(field, bad); !errors.Is(err, ErrConflict) {
			t.Fatal("physical ANN silently downgraded", kind, err)
		}
	}
	bad := original
	bad.Physical = ""
	if _, err = resolveStoredIndex(field, bad); !errors.Is(err, ErrConflict) {
		t.Fatal("physical route lost ownership metadata", err)
	}
}
