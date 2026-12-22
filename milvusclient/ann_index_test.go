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
	"encoding/json"
	"errors"
	"github.com/stretchr/testify/require"
	"math"
	"reflect"
	"strings"
	"testing"

	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/index"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
)

func annTestField(kind entity.FieldType, dim int64) *entity.Field {
	return entity.NewField().WithName("vector").WithDataType(kind).WithDim(dim).WithNullable(true)
}

func TestANNOfficialBuildParametersMapToPhysicalSpec(t *testing.T) {
	for _, kind := range []entity.FieldType{entity.FieldTypeFloatVector, entity.FieldTypeFloat16Vector, entity.FieldTypeBFloat16Vector} {
		for _, metric := range []entity.MetricType{entity.L2, entity.IP, entity.COSINE} {
			opclass := map[entity.MetricType]string{entity.L2: "vector_l2_ops", entity.IP: "vector_ip_ops", entity.COSINE: "vector_cosine_ops"}[metric]
			for _, definition := range []index.Index{index.NewHNSWIndex(metric, 16, 64), index.NewIvfFlatIndex(metric, 100)} {
				params := definition.Params()
				request := official.NewCreateIndexOption("collection", "vector", definition).Request()
				wire := map[string]string{}
				for _, pair := range request.ExtraParams {
					wire[pair.Key] = pair.Value
				}
				require.Falsef(t, !reflect.DeepEqual(params, wire), "%v %v %v", "official request parameter shape changed", params, wire)
				before := make(map[string]string, len(wire))
				for key, value := range wire {
					before[key] = value
				}
				spec, err := parseANNIndexSpec(annTestField(kind, 2000), wire)
				require.Falsef(t, err != nil, "%v %v %v %v", kind, metric, params, err)
				require.Falsef(t, spec.RequestedType != params["index_type"] || spec.ExecutionType != params["index_type"] || spec.Metric != string(metric) || !spec.Physical || spec.Degraded || spec.SQLOpClass != opclass || spec.FieldName != "vector" || spec.FieldType != kind || spec.Dimension != 2000, "incorrect spec %+v", spec)
				want := map[string]int{"lists": 100}
				method := "ivfflat"
				if params["index_type"] == "HNSW" {
					want = map[string]int{"m": 16, "ef_construction": 64}
					method = "hnsw"
				}
				require.Falsef(t, spec.SQLMethod != method || !reflect.DeepEqual(spec.SQLParams, want) || !reflect.DeepEqual(wire, before), "%v %v", spec, wire)
				spec.RequestParams["changed"] = "1"
				require.Falsef(t, !reflect.DeepEqual(wire, before), "%v", "request map was retained by reference")
			}
		}
	}
	definition := index.NewBinIvfFlatIndex(entity.HAMMING, 32768)
	spec, err := parseANNIndexSpec(annTestField(entity.FieldTypeBinaryVector, 64000), definition.Params())
	require.Falsef(t, err != nil || spec.SQLMethod != "ivfflat" || spec.SQLOpClass != "bit_hamming_ops" || spec.SQLParams["lists"] != 32768, "%v %v", spec, err)
}

func TestANNAutoMappingIsExplicitAndKeepsRequest(t *testing.T) {
	for _, tc := range []struct {
		kind      entity.FieldType
		metric    entity.MetricType
		dim       int64
		execution string
		build     map[string]int
		physical  bool
	}{
		{entity.FieldTypeFloatVector, entity.L2, 3, "HNSW", map[string]int{"M": 16, "efConstruction": 128}, true},
		{entity.FieldTypeFloat16Vector, entity.IP, 3, "HNSW", map[string]int{"M": 16, "efConstruction": 128}, true},
		{entity.FieldTypeBFloat16Vector, entity.COSINE, 3, "HNSW", map[string]int{"M": 16, "efConstruction": 128}, true},
		{entity.FieldTypeBinaryVector, entity.HAMMING, 16, "BIN_IVF_FLAT", map[string]int{"nlist": 100}, true},
		{entity.FieldTypeSparseVector, entity.IP, 1000000000, "SPARSE_EXACT", map[string]int{}, false},
	} {
		params := index.NewAutoIndex(tc.metric).Params()
		spec, err := parseANNIndexSpec(annTestField(tc.kind, tc.dim), params)
		require.Falsef(t, err != nil || spec.RequestedType != "AUTOINDEX" || spec.ExecutionType != tc.execution || spec.Physical != tc.physical || spec.Degraded == tc.physical || !reflect.DeepEqual(spec.BuildParams, tc.build) || len(spec.RequestParams) != 0, "%v %v", spec, err)
		require.Falsef(t, !tc.physical && (spec.SQLMethod != "" || spec.SQLOpClass != "" || len(spec.SQLParams) != 0), "%v %v", "sparse AUTO pretended to own a physical index", spec)
	}
}

func TestANNBuildDefaultsAndSparseAutoRatio(t *testing.T) {
	for _, tc := range []struct {
		kind string
		want map[string]int
	}{{"HNSW", map[string]int{"M": 16, "efConstruction": 64}}, {"IVF_FLAT", map[string]int{"nlist": 100}}} {
		params := index.NewGenericIndex("", map[string]string{"index_type": tc.kind, "metric_type": "L2"}).Params()
		spec, err := parseANNIndexSpec(annTestField(entity.FieldTypeFloatVector, 3), params)
		require.Falsef(t, err != nil || !reflect.DeepEqual(spec.BuildParams, tc.want) || len(spec.RequestParams) != 0, "%v %v", spec, err)
	}
	params := index.WithExtraIndexParams(index.NewAutoIndex(entity.IP), map[string]string{"drop_ratio_build": "0.2"}).Params()
	spec, err := parseANNIndexSpec(annTestField(entity.FieldTypeSparseVector, 3), params)
	require.Falsef(t, !errors.Is(err, ErrUnsupported), "%v %v", spec, err)
}

func TestANNMissingConstructionBudgetStillChecksDegreeRelation(t *testing.T) {
	params := index.NewGenericIndex("", map[string]string{"index_type": "HNSW", "metric_type": "L2", "M": "100"}).Params()
	if _, err := parseANNIndexSpec(annTestField(entity.FieldTypeFloatVector, 3), params); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal("default budget 64 is below 2*M", err)
	}
}

func TestANNBuildAndSearchBoundaryParameters(t *testing.T) {
	for _, definition := range []index.Index{index.NewHNSWIndex(entity.L2, 2, 4), index.NewHNSWIndex(entity.L2, 100, 1000), index.NewIvfFlatIndex(entity.IP, 1), index.NewIvfFlatIndex(entity.COSINE, 32768)} {
		spec, err := parseANNIndexSpec(annTestField(entity.FieldTypeFloatVector, 1), definition.Params())
		if err != nil {
			t.Fatal(definition.Params(), err)
		}
		var queries []index.AnnParam
		if spec.ExecutionType == "HNSW" {
			queries = []index.AnnParam{index.NewHNSWAnnParam(1), index.NewHNSWAnnParam(1000000)}
		} else {
			queries = []index.AnnParam{index.NewIvfAnnParam(1), index.NewIvfAnnParam(32768)}
		}
		for _, query := range queries {
			if _, err = parseANNSearchParams(spec, query.Params()); err != nil {
				t.Fatal(query.Params(), err)
			}
		}
	}
}

func TestANNUnsupportedRoutesAndUnknownKeysNeverFallBack(t *testing.T) {
	for _, tc := range []struct {
		name  string
		field *entity.Field
		index index.Index
	}{
		{"binary hnsw", annTestField(entity.FieldTypeBinaryVector, 16), index.NewHNSWIndex(entity.HAMMING, 16, 64)},
		{"dense binary IVF", annTestField(entity.FieldTypeFloatVector, 3), index.NewBinIvfFlatIndex(entity.HAMMING, 100)},
		{"binary dense IVF", annTestField(entity.FieldTypeBinaryVector, 16), index.NewIvfFlatIndex(entity.L2, 100)},
		{"missing Jaccard IVF class", annTestField(entity.FieldTypeBinaryVector, 16), index.NewBinIvfFlatIndex(entity.JACCARD, 100)},
		{"AUTO missing Jaccard class", annTestField(entity.FieldTypeBinaryVector, 16), index.NewAutoIndex(entity.JACCARD)},
		{"wrong metric", annTestField(entity.FieldTypeFloatVector, 3), index.NewHNSWIndex(entity.HAMMING, 16, 64)},
		{"scalar", annTestField(entity.FieldTypeInt64, 3), index.NewAutoIndex(entity.L2)},
		{"scalar primary", annTestField(entity.FieldTypeInt64, 3).WithIsPrimaryKey(true), index.NewHNSWIndex(entity.L2, 16, 64)},
		{"sparse hnsw", annTestField(entity.FieldTypeSparseVector, 3), index.NewHNSWIndex(entity.IP, 16, 64)},
		{"dense capacity", annTestField(entity.FieldTypeFloat16Vector, 4001), index.NewHNSWIndex(entity.L2, 16, 64)},
		{"IVF capacity", annTestField(entity.FieldTypeFloatVector, 2001), index.NewIvfFlatIndex(entity.L2, 100)},
		{"binary capacity", annTestField(entity.FieldTypeBinaryVector, 64008), index.NewBinIvfFlatIndex(entity.HAMMING, 100)},
		{"unknown build", annTestField(entity.FieldTypeFloatVector, 3), index.WithExtraIndexParams(index.NewHNSWIndex(entity.L2, 16, 64), map[string]string{"refine": "true"})},
		{"Python nested shape", annTestField(entity.FieldTypeFloatVector, 3), index.WithExtraIndexParams(index.NewHNSWIndex(entity.L2, 16, 64), map[string]string{"params": `{"M":16}`})},
		{"AUTO knobs", annTestField(entity.FieldTypeFloatVector, 3), index.WithExtraIndexParams(index.NewAutoIndex(entity.L2), map[string]string{"M": "16"})},
		{"quantized hnsw", annTestField(entity.FieldTypeFloatVector, 3), index.NewHNSWSQIndex(entity.L2, 16, 64, "sq8")},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := parseANNIndexSpec(tc.field, tc.index.Params())
			require.Falsef(t, !errors.Is(err, ErrUnsupported) || got.RequestedType != "", "%v %v", got, err)
		})
	}
}

func TestANNBuildRejectsMalformedNumbersAndSchema(t *testing.T) {
	for _, overrides := range []map[string]string{{"M": "1"}, {"M": "101"}, {"M": "2.0"}, {"M": "+2"}, {"M": "true"}, {"M": "4", "efConstruction": "7"}, {"efConstruction": "31"}, {"efConstruction": "1001"}} {
		params := index.WithExtraIndexParams(index.NewHNSWIndex(entity.L2, 16, 64), overrides).Params()
		if _, err := parseANNIndexSpec(annTestField(entity.FieldTypeFloatVector, 3), params); !errors.Is(err, ErrInvalidArgument) {
			t.Fatal(params, err)
		}
	}
	for _, nlist := range []int{0, 32769} {
		if _, err := parseANNIndexSpec(annTestField(entity.FieldTypeFloatVector, 3), index.NewIvfFlatIndex(entity.L2, nlist).Params()); !errors.Is(err, ErrInvalidArgument) {
			t.Fatal(nlist, err)
		}
	}
	params := index.NewAutoIndex(entity.L2).Params()
	for _, f := range []*entity.Field{nil, annTestField(entity.FieldTypeFloatVector, 0), annTestField(entity.FieldTypeBinaryVector, 9)} {
		if _, err := parseANNIndexSpec(f, params); !errors.Is(err, ErrInvalidArgument) {
			t.Fatal(f, err)
		}
	}
	if _, err := parseANNIndexSpec(annTestField(entity.FieldTypeFloatVector, 3), nil); !errors.Is(err, ErrInvalidArgument) {
		t.Fatal(err)
	}
}

func TestANNOfficialSearchParametersResolveAgainstExecutionType(t *testing.T) {
	for _, tc := range []struct {
		kind  entity.FieldType
		build index.Index
		query index.AnnParam
		key   string
		value string
	}{
		{entity.FieldTypeFloatVector, index.NewHNSWIndex(entity.L2, 16, 64), index.NewHNSWAnnParam(77), "hnsw_ef_search", "77"},
		{entity.FieldTypeFloat16Vector, index.NewAutoIndex(entity.L2), index.NewHNSWAnnParam(78), "hnsw_ef_search", "78"},
		{entity.FieldTypeFloatVector, index.NewIvfFlatIndex(entity.L2, 100), index.NewIvfAnnParam(2), "ivfflat_probes", "2"},
		{entity.FieldTypeBinaryVector, index.NewBinIvfFlatIndex(entity.HAMMING, 100), index.NewIvfAnnParam(3), "ivfflat_probes", "3"},
		{entity.FieldTypeBinaryVector, index.NewAutoIndex(entity.HAMMING), index.NewIvfAnnParam(4), "ivfflat_probes", "4"},
	} {
		dim := int64(3)
		if tc.kind == entity.FieldTypeBinaryVector {
			dim = 16
		}
		spec, err := parseANNIndexSpec(annTestField(tc.kind, dim), tc.build.Params())
		require.NoError(t, err)
		params := tc.query.Params()
		before := make(map[string]any, len(params))
		for key, value := range params {
			before[key] = value
		}
		got, err := parseANNSearchParams(spec, params)
		require.Falsef(t, err != nil || !reflect.DeepEqual(got.Settings, map[string]string{tc.key: tc.value}) || !reflect.DeepEqual(params, before), "%v %v", got, err)
	}
}

func TestANNSearchRejectsWrongRoutesAndUnsupportedOfficialKnobs(t *testing.T) {
	spec, err := parseANNIndexSpec(annTestField(entity.FieldTypeFloatVector, 3), index.NewAutoIndex(entity.L2).Params())
	require.NoError(t, err)
	for _, params := range []map[string]any{index.NewIvfAnnParam(2).Params(), index.NewAutoAnnParam(3).Params(), index.NewHNSWAnnParam(64).WithSeedEf(40).Params(), {"refine_k": 2}, {"drop_ratio_search": .1}, {"ef": 64, "nprobe": 2}} {
		if _, err = parseANNSearchParams(spec, params); !errors.Is(err, ErrUnsupported) {
			t.Fatal(params, err)
		}
	}
	for _, params := range []map[string]any{{"ef": true}, {"ef": 0}, {"ef": 1000001}, {"ef": 64.0}, {"ef": "64"}, {"ef": json.Number("1.0")}, {"drop_ratio_search": math.NaN()}, {"drop_ratio_search": math.Inf(1)}, {"drop_ratio_search": true}, {"M": 1}} {
		if _, err = parseANNSearchParams(spec, params); !errors.Is(err, ErrInvalidArgument) {
			t.Fatal(params, err)
		}
	}
}

func TestANNSearchRejectsBuildOptionsAndAcceptsJSONIntegerTokens(t *testing.T) {
	spec, err := parseANNIndexSpec(annTestField(entity.FieldTypeFloatVector, 3), index.NewHNSWIndex(entity.L2, 16, 64).Params())
	require.NoError(t, err)
	for key, value := range map[string]json.Number{"M": "16", "efConstruction": "64", "drop_ratio_search": "0"} {
		if _, err = parseANNSearchParams(spec, map[string]any{key: value}); !errors.Is(err, ErrUnsupported) {
			t.Fatal(key, err)
		}
	}
	decoder := json.NewDecoder(strings.NewReader(`{"ef":64}`))
	decoder.UseNumber()
	params := map[string]any{}
	err = decoder.Decode(&params)
	require.NoError(t, err)
	got, err := parseANNSearchParams(spec, params)
	require.Falsef(t, err != nil || !reflect.DeepEqual(got.Settings, map[string]string{"hnsw_ef_search": "64"}), "%v %v", got, err)
}

func TestStoredANNRejectsRoundedFraction(t *testing.T) {
	field := annTestField(entity.FieldTypeFloatVector, 8)
	field.ID = 100
	schema := entity.NewSchema().WithField(field)
	raw := `{"100":{"indexName":"idx","indexType":"HNSW","metricType":"L2","executionMode":"HNSW","physicalName":"_og_idx_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","params":{"M":16.0,"efConstruction":64}}}`
	_, err := decodeIndexes(raw, schema)
	require.NoError(t, err)
	_, err = decodeIndexes(strings.Replace(raw, "16.0", "16.000000000000001", 1), schema)
	require.ErrorIs(t, err, ErrConflict)
}

func TestSparseExactCatalogRatio(t *testing.T) {
	require.ErrorIs(t, parseSparseBuildRatio("1e-500"), ErrUnsupported)
	require.NoError(t, parseSparseBuildRatio("0.0e-500"))
	field := annTestField(entity.FieldTypeSparseVector, 8)
	field.ID = 100
	schema := entity.NewSchema().WithField(field)
	for _, kind := range []string{"SPARSE_INVERTED_INDEX", "SPARSE_WAND", "AUTOINDEX"} {
		t.Run(kind, func(t *testing.T) {
			raw := `{"100":{"indexName":"idx","indexType":"` + kind + `","metricType":"IP","executionMode":"SPARSE_EXACT","physicalName":null,"params":{"drop_ratio_build":0}}}`
			_, err := decodeIndexes(raw, schema)
			require.NoError(t, err)
			for _, ratio := range []string{"0.25", "-1", "1", "null", "1e-500", "-1e-500"} {
				_, err = decodeIndexes(strings.Replace(raw, ":0}", ":"+ratio+"}", 1), schema)
				require.ErrorIs(t, err, ErrConflict, ratio)
			}
		})
	}
}

func TestAutoReplayUsesPeerPhysicalPlan(t *testing.T) {
	field := annTestField(entity.FieldTypeFloatVector, 8)
	old := indexDefinition{Name: "nearest", Field: field.Name, Type: "AUTOINDEX", Metric: "L2", Execution: "HNSW", BuildParams: `{"M":8,"efConstruction":64}`, Physical: physicalANNIndexName("items", "nearest", field.ID)}
	record := &collectionRecord{physical: "items", collection: &entity.Collection{Schema: entity.NewSchema().WithField(field)}, indexes: map[string]indexDefinition{field.Name: old}}
	req := preparedIndex{name: old.Name, field: field.Name, params: map[string]string{"index_type": old.Type, "metric_type": old.Metric}}
	plan, err := resolveCollectionIndex(record, req)
	require.NoError(t, err)
	require.Equal(t, old, plan.definition)
	require.Equal(t, 64, plan.ann.SQLParams["ef_construction"])
	req.params["metric_type"] = "IP"
	plan, err = resolveCollectionIndex(record, req)
	require.NoError(t, err)
	require.NotEqual(t, old, plan.definition)
}

func TestStoredAutoUsesRegisteredParameters(t *testing.T) {
	field := annTestField(entity.FieldTypeFloatVector, 8)
	def := indexDefinition{Name: "nearest", Field: field.Name, Type: "AUTOINDEX", Execution: "HNSW", Metric: "L2", BuildParams: `{"M":48,"efConstruction":96}`}
	spec, err := storedANNIndexSpec(field, def)
	require.NoError(t, err)
	require.Equal(t, "AUTOINDEX", spec.RequestedType)
	require.Equal(t, 96, spec.SQLParams["ef_construction"])
	def.BuildParams = `{"M":48,"efConstruction":48}`
	_, err = storedANNIndexSpec(field, def)
	require.ErrorIs(t, err, ErrConflict)
}
