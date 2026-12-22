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
	"github.com/stretchr/testify/require"
	"reflect"
	"testing"

	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/index"
)

func TestBM25IndexPreparationAcceptsOfficialParamsWithoutMutatingInput(t *testing.T) {
	for _, definition := range []index.Index{
		index.NewSparseInvertedIndex(entity.BM25, 0),
		index.NewAutoIndex(entity.BM25),
		index.WithExtraIndexParams(index.NewAutoIndex(entity.BM25), map[string]string{"bm25_k1": "0.6", "bm25_b": "0.4", "drop_ratio_build": "0"}),
		index.NewGenericIndex("", map[string]string{"index_type": "SPARSE_INVERTED_INDEX"}),
		index.NewGenericIndex("", map[string]string{"index_type": "AUTOINDEX"}),
	} {
		before := definition.Params()
		prepared, err := prepareIndexRequest(NewCreateIndexOption("documents", "sparse", definition).WithIndexName("text_index"), false)
		if err != nil || prepared.field != "sparse" || prepared.name != "text_index" || !reflect.DeepEqual(before, prepared.params) || !reflect.DeepEqual(before, definition.Params()) {
			t.Fatal(prepared, err, definition.Params())
		}
	}
}

func TestBM25AutoReplayUsesStoredTuning(t *testing.T) {
	record, _, _, _ := bm25CorpusTestDefinition(t)
	params := map[string]string{"index_type": "AUTOINDEX", "bm25_k1": "0.6", "bm25_b": "0.4"}
	old, _, _, err := newBM25IndexDefinition(record, "sparse", "text_index", params)
	require.NoError(t, err)
	record.indexes = map[string]indexDefinition{"sparse": old}
	for _, key := range []string{"bm25_b", "bm25_k1"} {
		delete(params, key)
		got, _, spec, err := newBM25IndexDefinition(record, "sparse", "text_index", params)
		require.NoError(t, err)
		require.Equal(t, old, got)
		require.Equal(t, "0.4", spec.Settings["bm25_b"])
	}
	params["bm25_b"] = "0.75"
	_, _, _, err = newBM25IndexDefinition(record, "sparse", "text_index", params)
	require.ErrorIs(t, err, ErrConflict)
}

func TestBM25IndexDefinitionRestoresCanonicalFloatParamsAndFunction(t *testing.T) {
	record, originalFunction, _, _ := bm25CorpusTestDefinition(t)
	for _, indexType := range []string{"SPARSE_INVERTED_INDEX", "AUTOINDEX"} {
		params := map[string]string{"index_type": indexType, "bm25_k1": "0.6", "bm25_b": "0.4", "drop_ratio_build": "0"}
		definition, function, spec, err := newBM25IndexDefinition(record, "sparse", "text_index", params)
		require.Falsef(t, err != nil || function != originalFunction || definition.Metric != "BM25" || definition.Execution != "BM25" || definition.Type != indexType || definition.Physical != physicalBM25IndexName(record.physical, "text_index") || definition.BuildParams != `{"bm25_b":0.4,"bm25_k1":0.6}`, "%v %v %v %v", definition, function, spec, err)
		restoredFunction, restored, err := storedBM25Index(record, definition)
		require.Falsef(t, err != nil || restoredFunction != function || !reflect.DeepEqual(restored, spec) || spec.BuildParams["bm25_k1"] != 0.6 || spec.BuildParams["bm25_b"] != 0.4 || spec.RequestParams["metric_type"] != "BM25", "%v %v %v", restoredFunction, restored, err)
		if _, err := newBM25CorpusPlan("sdk_schema", record, function, definition, spec); err != nil {
			t.Fatal("restored specification is not usable by the real corpus executor", err)
		}
		if _, exists := params["metric_type"]; exists {
			t.Fatal("inference mutated caller parameters")
		}
	}
}

func TestBM25StoredIndexRejectsTamperedIdentityAndFloatMetadata(t *testing.T) {
	record, _, definition, _ := bm25CorpusTestDefinition(t)
	definition.BuildParams = `{"bm25_b":0.75,"bm25_k1":1e999}`
	function, spec, err := storedBM25Index(record, definition)
	require.Falsef(t, !errors.Is(err, ErrConflict) || function != (bm25FunctionSpec{}) || spec.Metric != "" || spec.BuildParams != nil, "%v %v %v", function, spec, err)
}

func TestBM25IndexDoesNotInferMetricOrIgnoreParametersForOrdinaryFields(t *testing.T) {
	for _, kind := range []entity.FieldType{entity.FieldTypeFloatVector, entity.FieldTypeSparseVector} {
		field := entity.NewField().WithName("vector").WithDataType(kind).WithDim(8)
		record := &collectionRecord{physical: "ordinary_table", collection: &entity.Collection{Schema: entity.NewSchema().WithField(field)}, indexes: map[string]indexDefinition{}}
		for _, indexType := range []string{"AUTOINDEX", "SPARSE_INVERTED_INDEX"} {
			prepared, err := prepareIndexRequest(NewCreateIndexOption("items", "vector", index.NewGenericIndex("", map[string]string{"index_type": indexType})), false)
			require.Falsef(t, err != nil, "%v %v", "schema-dependent missing metric must reach the actual field check", err)
			if err = (&Client{}).createIndexTx(context.Background(), nil, record, prepared); !errors.Is(err, ErrInvalidArgument) {
				t.Fatal("ordinary field inferred missing BM25 metric", kind, err)
			}
		}
		prepared, err := prepareIndexRequest(NewCreateIndexOption("items", "vector", index.NewAutoIndex(entity.BM25)), false)
		require.NoError(t, err)
		if err = (&Client{}).createIndexTx(context.Background(), nil, record, prepared); !errors.Is(err, ErrUnsupported) {
			t.Fatal("ordinary field accepted BM25", kind, err)
		}
	}
	for _, params := range []map[string]string{
		{"index_type": "SPARSE_INVERTED_INDEX", "metric_type": "IP", "bm25_k1": "1"},
		{"index_type": "AUTOINDEX", "metric_type": "L2", "bm25_b": "0.5"},
	} {
		if _, err := prepareIndexRequest(NewCreateIndexOption("items", "vector", index.NewGenericIndex("", params)), false); !errors.Is(err, ErrUnsupported) {
			t.Fatal("BM25 parameter was ignored by an ordinary metric", params, err)
		}
	}
}

func TestBM25IndexRejectsUnsupportedGeneratedCombinationsAndValidatesRepeat(t *testing.T) {
	record, _, definition, _ := bm25CorpusTestDefinition(t)
	for _, test := range []struct {
		params map[string]string
		want   error
	}{
		{map[string]string{"index_type": "SPARSE_INVERTED_INDEX", "metric_type": "IP"}, ErrUnsupported},
		{map[string]string{"index_type": "SPARSE_INVERTED_INDEX", "metric_type": ""}, ErrInvalidArgument},
		{map[string]string{"index_type": "SPARSE_WAND", "metric_type": "BM25"}, ErrUnsupported},
		{map[string]string{"index_type": "FLAT", "metric_type": "BM25"}, ErrUnsupported},
		{map[string]string{"index_type": "AUTOINDEX", "metric_type": "BM25", "drop_ratio_build": "0.1"}, ErrUnsupported},
		{map[string]string{"index_type": "AUTOINDEX", "metric_type": "BM25", "bm25_k1": "NaN"}, ErrInvalidArgument},
		{map[string]string{"index_type": "AUTOINDEX", "metric_type": "BM25", "bm25_b": "1.1"}, ErrInvalidArgument},
		{map[string]string{"index_type": "AUTOINDEX", "metric_type": "BM25", "unknown": "1"}, ErrUnsupported},
	} {
		_, _, _, err := newBM25IndexDefinition(record, "sparse", "text_index", test.params)
		if !errors.Is(err, test.want) {
			t.Fatal(test.params, err, test.want)
		}
	}
	record.indexes = map[string]indexDefinition{"sparse": definition}
	prepared, err := prepareIndexRequest(NewCreateIndexOption("documents", "sparse", index.NewSparseInvertedIndex(entity.BM25, 0)).WithIndexName("text_index"), false)
	require.NoError(t, err)
	// A nil transaction cannot validate the real corpus. Repeated metadata alone
	// must not short-circuit to success or attempt to create/adopt a new object.
	if err = (&Client{}).createIndexTx(context.Background(), nil, record, prepared); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal("repeat creation trusted metadata without real corpus validation", err)
	}
}
