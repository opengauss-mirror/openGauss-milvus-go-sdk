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
	"fmt"
	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
	"github.com/milvus-io/milvus/client/v3/entity"
	"strings"
)

// Scores keep the public metric meaning; ANN ordering uses the raw operator.
// Non-ANN (FLAT) COSINE normalizes NaN distances (zero-norm vectors) to 1.0 so
// score evaluates to 0.0 and ordering/range/tie-breaking stay consistent with Milvus.
func vectorDistanceExpressions(metric, field, parameter, text string, physicalANN bool) (score, distance string, err error) {
	operator := map[string]string{"L2": "<->", "IP": "<#>", "COSINE": "<=>", "HAMMING": "<~>", "JACCARD": "<%>"}[metric]
	if operator == "" {
		return "", "", ErrUnsupported
	}
	distance = "(" + field + " " + operator + " " + parameter + ")"
	score = distance
	switch metric {
	case "L2":
		score = "power(" + distance + ",2)"
	case "IP":
		score = "-" + distance
	case "COSINE":
		if !physicalANN {
			distance = "COALESCE(NULLIF(" + distance + ", 'NaN'::float8), 1.0::float8)"
		}
		score = "1-" + distance
	case "JACCARD":
		if !strings.Contains(text, "1") {
			score = "CASE WHEN " + field + "=" + parameter + " THEN 0.0 ELSE " + distance + " END"
			distance = score
		}
	}
	return score, distance, nil
}

// The closest physical rows establish the candidate window. Rank versions
// within that window by distance and then newest row ID before paginating.
func vectorSearchWindowSQL(relation string, fields []*entity.Field, vectorName, filter, score, raw string, physicalANN bool, position int) (string, string) {
	columns := make([]string, len(fields))
	nearestProjection := make([]string, len(fields))
	for i, field := range fields {
		columns[i] = fmt.Sprintf("_og_col%d", i)
		nearestProjection[i] = textProjectionField(field) + " AS " + columns[i]
	}
	pk := pq.QuoteIdentifier(fieldColumn(fields[0]))
	order := `"_og_raw" ASC`
	if !physicalANN {
		order += `,"_og_row_id" DESC`
	}
	nearest := "SELECT " + strings.Join(nearestProjection, ",") + "," + pk + ` AS "_og_pk","_og_row_id",` + score + ` AS "_og_score",` + raw + ` AS "_og_raw" FROM ` +
		relation + ` WHERE NOT "_og_deleted" AND ` + pq.QuoteIdentifier(vectorName) + " IS NOT NULL AND (" + filter + ") ORDER BY " + order + fmt.Sprintf(" LIMIT $%d", position)
	ranked := `SELECT *,ROW_NUMBER() OVER (PARTITION BY "_og_pk" ORDER BY "_og_raw" ASC,"_og_row_id" DESC) AS "_og_rank" FROM (` + nearest + `) AS "_og_nearest"`
	projected := strings.Join(columns, ",") + `,"_og_score"`
	page := "SELECT " + projected + `,"_og_raw","_og_row_id" FROM (` + ranked + `) AS "_og_versions" WHERE "_og_rank"=1 ORDER BY "_og_raw" ASC,"_og_row_id" DESC` +
		fmt.Sprintf(" LIMIT $%d OFFSET $%d", position+1, position+2)
	return page, projected
}
