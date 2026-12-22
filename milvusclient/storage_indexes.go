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
	"fmt"
	"strconv"
	"strings"

	"github.com/milvus-io/milvus/client/v3/entity"
)

// storedIndex is the language-independent index contract, keyed by field ID.
type storedIndex struct {
	Name     string             `json:"indexName"`
	Type     string             `json:"indexType"`
	Metric   string             `json:"metricType"`
	Mode     string             `json:"executionMode"`
	Physical *string            `json:"physicalName"`
	Params   map[string]float64 `json:"params"`
}

func encodeIndexes(indexes map[string]indexDefinition, schema *entity.Schema) (string, error) {
	out := make(map[string]storedIndex, len(indexes))
	for name, d := range indexes {
		f := schemaField(schema, name)
		if f == nil || d.Field != name {
			return "", fmt.Errorf("%w: index field", ErrConflict)
		}
		v := storedIndex{Name: d.Name, Type: d.Type, Metric: d.Metric, Mode: d.Execution, Params: map[string]float64{}}
		if v.Mode == "" {
			v.Mode = d.Type
		}
		if d.Physical != "" {
			v.Physical = &d.Physical
		}
		if d.BuildParams != "" {
			if err := json.Unmarshal([]byte(d.BuildParams), &v.Params); err != nil {
				return "", fmt.Errorf("%w: index parameters", ErrConflict)
			}
		}
		if d.Execution == "SPARSE_EXACT" {
			v.Params["drop_ratio_build"] = 0
		}
		out[strconv.FormatInt(f.ID, 10)] = v
	}
	encoded, err := json.Marshal(out)
	return string(encoded), err
}

func decodeIndexes(data string, schema *entity.Schema) (map[string]indexDefinition, error) {
	var stored map[string]storedIndex
	bad := fmt.Errorf("%w: invalid index metadata", ErrConflict)
	if json.Unmarshal([]byte(data), &stored) != nil || stored == nil || !validMetadataObject(json.NewDecoder(strings.NewReader(data)), true) {
		return nil, bad
	}
	out := make(map[string]indexDefinition, len(stored))
	names := map[string]bool{}
	for _, f := range schema.Fields {
		v, ok := stored[strconv.FormatInt(f.ID, 10)]
		if !ok {
			continue
		}
		if !validFieldReference(v.Name) || names[v.Name] || v.Params == nil || v.Mode == "" {
			return nil, bad
		}
		names[v.Name] = true
		d := indexDefinition{Name: v.Name, Field: f.Name, Type: v.Type, Metric: v.Metric, Execution: v.Mode}
		if v.Physical != nil {
			if !validPhysicalName(*v.Physical) {
				return nil, bad
			}
			d.Physical = *v.Physical
		}
		switch v.Mode {
		case "BIN_FLAT", "FLAT":
			if v.Type != v.Mode || len(v.Params) != 0 {
				return nil, bad
			}
			d.Execution = ""
		case "SPARSE_EXACT":
			// validMetadataObject checked the original decimal token before rounding.
			_, exists := v.Params["drop_ratio_build"]
			if !exists || len(v.Params) != 1 {
				return nil, bad
			}

			if d.Type == "AUTOINDEX" {
				d.BuildParams = "{}"
			}
		case "HNSW", "IVF_FLAT", "BIN_IVF_FLAT", "BM25":
			d.BuildParams = canonicalBM25BuildParams(v.Params)
		default:
			return nil, bad
		}
		if isBM25GeneratedField(schema, f.Name) {
			if v.Mode != "BM25" || d.Metric != "BM25" || d.Physical == "" {
				return nil, bad
			}
		} else if _, err := resolveStoredIndex(f, d); err != nil {
			return nil, err
		}
		out[f.Name] = d
	}
	if len(out) != len(stored) {
		return nil, bad
	}
	return out, nil
}
