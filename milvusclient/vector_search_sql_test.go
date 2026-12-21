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
	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/stretchr/testify/require"
	"math"
	"strings"
	"testing"
)

func TestVectorSearchSQLUsesRawANNOrderAndLogicalScores(t *testing.T) {
	for _, tc := range []struct{ metric, op, prefix string }{{"L2", "<->", "power("}, {"IP", "<#>", "-("}, {"COSINE", "<=>", "1-("}, {"HAMMING", "<~>", "("}} {
		score, raw, err := vectorDistanceExpressions(tc.metric, `"v"`, "$1::pg_catalog.vector", "[1,0]", true)
		require.Falsef(t, err != nil || !strings.HasPrefix(score, tc.prefix) || !strings.Contains(raw, tc.op), "%v %v %v", score, raw, err)
		statement, _ := vectorSearchWindowSQL(`"s"."t"`, []*entity.Field{entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64)}, "v", "TRUE", score, raw, true, 2)
		if !strings.Contains(statement, raw+` AS "_og_raw"`) ||
			!strings.Contains(statement, `ORDER BY "_og_raw" ASC LIMIT $2)`) ||
			!strings.Contains(statement, `PARTITION BY "_og_pk" ORDER BY "_og_raw" ASC,"_og_row_id" DESC`) ||
			!strings.HasSuffix(statement, "LIMIT $3 OFFSET $4") {
			t.Fatal(statement)
		}
	}
	score, raw, err := vectorDistanceExpressions("JACCARD", `"v"`, "$1::pg_catalog.bit(8)", "00000000", true)
	require.Falsef(t, err != nil || !strings.HasPrefix(score, "CASE WHEN") || score != raw, "%v %v %v", score, raw, err)
}

func TestSearchResultScoreRequiresFiniteFloat32(t *testing.T) {
	for _, score := range []float64{math.NaN(), math.Inf(1), -math.MaxFloat64, math.Nextafter(math.MaxFloat32, math.Inf(1))} {
		require.Falsef(t, finiteResultScore(score), "accepted out-of-range score %v", score)
	}
	require.Falsef(t, !finiteResultScore(math.MaxFloat32) || !finiteResultScore(-math.MaxFloat32), "%v", "rejected valid float32 endpoints")
}

func TestNonzeroJaccardBatchKeepsRawKNNOperator(t *testing.T) {
	fields := []*entity.Field{entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64)}
	input := []searchVectorInput{{"10000000", "::pg_catalog.bit(8)"}, {"01000000", "::pg_catalog.bit(8)"}}
	query, _, err := searchVectorBatchSQL(`"s"."t"`, "v", "JACCARD", fields, "TRUE", nil, input, searchParameters{topK: 3}, searchRangeSpec{metric: "JACCARD"}, true)
	require.Falsef(t, err != nil || !strings.Contains(query, `"v" <%> "_og_input"::pg_catalog.bit(8)`) || strings.Contains(query, "CASE WHEN"), "%v %v", query, err)
}

func TestFlatCosineNormalizesNaNAndPreservesANNRawOperator(t *testing.T) {
	fields := []*entity.Field{entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64)}
	input := []searchVectorInput{{"[0,0]", "::pg_catalog.vector"}}
	radius := 0.0
	rangeSpec := searchRangeSpec{metric: "COSINE", radius: &radius}

	// FLAT + COSINE (physicalANN=false) must normalize NaN cosine distance to 1.0 -> score 0.0.
	flatQuery, flatArgs, err := searchVectorBatchSQL(`"s"."t"`, "v", "COSINE", fields, "TRUE", nil, input, searchParameters{topK: 5}, rangeSpec, false)
	require.NoError(t, err)
	wantNorm := `COALESCE(NULLIF(("v" <=> $1::pg_catalog.vector), 'NaN'::float8), 1.0::float8)`
	require.Contains(t, flatQuery, wantNorm+` AS "_og_raw"`)
	require.Contains(t, flatQuery, `1-`+wantNorm+` AS "_og_score"`)
	require.Contains(t, flatQuery, `(1-`+wantNorm+`) > $2`)
	require.Len(t, flatArgs, 5) // vector, radius, window, topK, offset

	// Physical ANN (HNSW/IVF) + COSINE (physicalANN=true) must keep raw <=> untouched.
	annQuery, _, err := searchVectorBatchSQL(`"s"."t"`, "v", "COSINE", fields, "TRUE", nil, input, searchParameters{topK: 5}, rangeSpec, true)
	require.NoError(t, err)
	require.Contains(t, annQuery, `("v" <=> $1::pg_catalog.vector) AS "_og_raw"`)
	require.NotContains(t, annQuery, "COALESCE(NULLIF")

	// SearchIterator on FLAT+COSINE uses the normalized score for ordering and range filtering.
	iterScore, _, err := vectorDistanceExpressions("COSINE", `"v"`, "$1::pg_catalog.vector", "[0,0]", false)
	require.NoError(t, err)
	iterSQL, _, err := searchIteratorSQL(`"s"."t"`, fields, "v", "id", "TRUE", iterScore, "COSINE", []any{"[0,0]"}, 5, 0)
	require.NoError(t, err)
	require.Contains(t, iterSQL, `1-`+wantNorm+` AS "_og_score"`)
}

func TestVectorSearchTopKOneTieOrder(t *testing.T) {
	fields := []*entity.Field{entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64)}
	input := []searchVectorInput{{"[1,0]", "::pg_catalog.vector"}, {"[0,1]", "::pg_catalog.vector"}}
	const order = `"_og_raw" ASC,"_og_row_id" DESC`
	for _, tc := range []struct {
		n         int
		ann       bool
		candidate string
		outer     string
	}{
		{1, false, order, order},
		{2, false, order, `"_og_pos",` + order},
		{1, true, `"_og_raw" ASC`, order},
	} {
		query, args, err := searchVectorBatchSQL(`"s"."t"`, "v", "L2", fields, "TRUE", nil, input[:tc.n], searchParameters{topK: 1}, searchRangeSpec{metric: "L2"}, tc.ann)
		require.NoError(t, err)
		require.Equal(t, []any{1, 1, 0}, args[1:])
		require.Contains(t, query, "ORDER BY "+tc.candidate+` LIMIT $2) AS "_og_nearest"`)
		require.Contains(t, query, `WHERE "_og_rank"=1 ORDER BY `+order+` LIMIT $3 OFFSET $4) AS "_og_page" ORDER BY `+tc.outer)
	}
}
