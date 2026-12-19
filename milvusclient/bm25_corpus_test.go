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
	"github.com/stretchr/testify/require"

	"testing"

	"github.com/milvus-io/milvus/client/v3/entity"
)

func bm25CorpusTestDefinition(t *testing.T) (*collectionRecord, bm25FunctionSpec, indexDefinition, bm25IndexSpec) {
	t.Helper()
	wire, _, err := prepareBM25Schema(bm25TestWire())
	require.NoError(t, err)
	for i, field := range wire.Fields {
		field.FieldID = int64(100 + i)
	}
	wire, function, err := bindBM25FunctionIDs(wire)
	require.NoError(t, err)
	spec, err := parseBM25IndexSpec(function, wire.Fields[2], map[string]string{"index_type": "SPARSE_INVERTED_INDEX", "metric_type": "BM25"})
	require.NoError(t, err)
	record := &collectionRecord{physical: "_og_collection_abc123", collection: &entity.Collection{Name: "documents", Schema: entity.NewSchema().ReadProto(wire)}}
	def := indexDefinition{Name: "text_index", Field: "sparse", Type: spec.RequestedType, Metric: spec.Metric, Execution: spec.ExecutionType, Physical: physicalBM25IndexName(record.physical, "text_index"), BuildParams: canonicalBM25BuildParams(spec.BuildParams)}
	return record, function, def, spec
}
