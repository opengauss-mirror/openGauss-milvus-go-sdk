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
	"database/sql"
	"fmt"
	"strings"

	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
	"github.com/milvus-io/milvus/client/v3/entity"
)

type preparedSearch struct {
	record                   *collectionRecord
	params                   searchParameters
	field                    *entity.Field
	metric                   string
	scanFields               []*entity.Field
	filter                   string
	filterArgs               []any
	vectors                  []searchVectorInput
	rangeSpec                searchRangeSpec
	grouping                 searchGroupSpec
	hiddenGroup, physicalANN bool
	tuning                   *annSearchSpec
	bm25                     *preparedBM25Search
}

func (c *Client) searchRequestTx(ctx context.Context, tx *sql.Tx, req *milvuspb.SearchRequest, params searchParameters, group *commonpb.PlaceholderGroup, scopedANN bool) ([]ResultSet, error) {
	record, err := c.collection(ctx, tx, req.CollectionName, false)
	if err != nil {
		return nil, err
	}
	if err = c.lockCollectionTable(ctx, tx, record.physical, "ACCESS SHARE"); err != nil {
		return nil, err
	}
	partitions, err := c.partitionsForRead(ctx, tx, record, req.PartitionNames)
	if err != nil {
		return nil, err
	}
	prepared, err := c.prepareSearchTx(ctx, tx, record, partitions, req, params, group)
	if err != nil {
		return nil, err
	}
	return c.executeSearchTx(ctx, tx, prepared, scopedANN)
}

func (c *Client) prepareSearchTx(ctx context.Context, tx *sql.Tx, record *collectionRecord, partitions []string, req *milvuspb.SearchRequest, params searchParameters, group *commonpb.PlaceholderGroup) (*preparedSearch, error) {
	snapshot := params.snapshotBatch > 0
	placeholder := group.Placeholders[0]
	if strings.TrimSpace(params.field) == "" {
		var matched string
		count := 0
		for _, candidate := range record.collection.Schema.Fields {
			if candidate != nil && candidate.DataType.IsVectorType() {
				matched = candidate.Name
				count++
			}
		}
		if count != 1 {
			return nil, fmt.Errorf("%w: anns field", ErrInvalidArgument)
		}
		params.field = matched
	}
	field := schemaField(record.collection.Schema, params.field)
	if field == nil || !ordinaryGroupingVector(field.DataType) {
		return nil, fmt.Errorf("%w: anns field", ErrInvalidArgument)
	}
	def, ok := record.indexes[params.field]
	if !ok {
		return nil, fmt.Errorf("%w: vector index missing", ErrInvalidArgument)
	}
	if isBM25GeneratedField(record.collection.Schema, field.Name) {
		if snapshot {
			return nil, ErrUnsupported
		}
		return c.prepareBM25SearchTx(ctx, tx, record, req, params, group, partitions)
	}
	spec, err := resolveStoredIndex(field, def)
	if err != nil {
		return nil, err
	}
	if field.DataType == entity.FieldTypeSparseVector && (def.Metric != "IP" || def.Execution != "SPARSE_EXACT") {
		return nil, fmt.Errorf("%w: sparse index execution mapping", ErrConflict)
	}
	metric := params.metric
	if metric == "" {
		metric = def.Metric
	}
	if metric != def.Metric {
		return nil, fmt.Errorf("%w: metric does not match index", ErrInvalidArgument)
	}
	rangeSpec, algorithm, err := parseSearchRange(metric, params.algorithm)
	if err != nil {
		return nil, err
	}
	grouping, err := parseSearchGrouping(record.collection.Schema, field.DataType, params.group)
	if err != nil {
		return nil, err
	}
	var tuning *annSearchSpec
	physicalANN := false
	if isANNRequestType(def.Type) {
		physicalANN = spec.Physical
		if physicalANN {
			if !snapshot && grouping.field != nil && len(algorithm) > 0 {
				return nil, fmt.Errorf("%w: grouped search uses exact SQL and does not accept ANN tuning", ErrUnsupported)
			}
			if err = c.validatePhysicalIndex(ctx, tx, record, def, spec); err != nil {
				return nil, err
			}
			if !snapshot {
				parsed, err := parseANNSearchParams(spec, algorithm)
				if err != nil {
					return nil, err
				}
				tuning = &parsed
			}
		}
	}
	if field.DataType == entity.FieldTypeSparseVector {
		if err := validateSparseSearchParams(algorithm); err != nil {
			return nil, err
		}
	} else if snapshot && len(algorithm) > 0 {
		return nil, fmt.Errorf("%w: exact search iterator tuning", ErrUnsupported)
	} else if !physicalANN && len(algorithm) > 0 {
		return nil, fmt.Errorf("%w: ANN parameters for FLAT", ErrUnsupported)
	}

	scanFields, err := searchProjection(record.collection.Schema, req.OutputFields)
	if err != nil {
		return nil, err
	}
	hiddenGroup := false
	if grouping.field != nil {
		found := false
		for _, f := range scanFields {
			if f.Name == grouping.field.Name {
				found = true
				break
			}
		}
		if !found {
			scanFields = append(scanFields, grouping.field)
			hiddenGroup = true
		}
	}
	filter, filterArgs, err := compileFilter(record.collection.Schema, req.Dsl, req.ExprTemplateValues)
	if err != nil {
		return nil, err
	}
	partitionFilter, partitionArgs := partitionSQLPredicate(partitions, len(filterArgs))
	filter = "(" + filter + ") AND (" + partitionFilter + ")"
	filterArgs = append(filterArgs, partitionArgs...)
	vectors := make([]searchVectorInput, len(placeholder.Values))
	for i, encoded := range placeholder.Values {
		text, cast, err := searchVectorParameter(field, placeholder.Type, encoded)
		if err != nil {
			return nil, err
		}
		if physicalANN && !snapshot && grouping.field == nil && spec.halfExpression() {
			cast = spec.halfCast()
		}
		vectors[i] = searchVectorInput{text: text, cast: cast}
	}
	return &preparedSearch{record: record, params: params, field: field, metric: metric, scanFields: scanFields, filter: filter, filterArgs: filterArgs, vectors: vectors, rangeSpec: rangeSpec, grouping: grouping, hiddenGroup: hiddenGroup, physicalANN: physicalANN, tuning: tuning}, nil
}

func (c *Client) executeSearchTx(ctx context.Context, tx *sql.Tx, prepared *preparedSearch, scopedANN bool) (results []ResultSet, returnErr error) {
	if prepared.bm25 != nil {
		return c.executeBM25SearchTx(ctx, tx, prepared)
	}
	record, params, field, metric := prepared.record, prepared.params, prepared.field, prepared.metric
	scanFields, filter, filterArgs, vectors := prepared.scanFields, prepared.filter, prepared.filterArgs, prepared.vectors
	rangeSpec, grouping := prepared.rangeSpec, prepared.grouping
	hiddenGroup, physicalANN := prepared.hiddenGroup, prepared.physicalANN
	pk := scanFields[0]
	if prepared.tuning != nil {
		restore, err := beginANNSettings(ctx, tx, *prepared.tuning, scopedANN)
		if err != nil {
			return nil, err
		}
		if scopedANN {
			defer func() {
				if returnErr == nil {
					returnErr = restore()
					if returnErr != nil {
						results = nil
					}
				}
			}()
		}
	}
	if params.snapshotBatch > 0 {
		return searchVectorSnapshot(ctx, tx, c.relation(record.physical), searchColumn(field), metric, scanFields, filter, filterArgs, vectors[0], params, rangeSpec)
	}
	if grouping.field == nil {
		return searchVectorBatches(ctx, tx, c.relation(record.physical), searchColumn(field), metric, scanFields, filter, filterArgs, vectors, params, rangeSpec, physicalANN)
	}
	results = make([]ResultSet, len(vectors))
	for i, vector := range vectors {
		args := append([]any(nil), filterArgs...)
		args = append(args, vector.text)
		parameter := fmt.Sprintf("$%d", len(args)) + vector.cast
		vf := pq.QuoteIdentifier(searchColumn(field))
		expression, _, err := vectorDistanceExpressions(metric, vf, parameter, vector.text, false)
		if err != nil {
			return nil, err
		}
		rangeFilter, rangeArgs, err := searchRangePredicate(rangeSpec, expression, len(args)+1)
		if err != nil {
			return nil, err
		}
		requestFilter := "(" + filter + ") AND (" + rangeFilter + ")"
		args = append(args, rangeArgs...)
		args = append(args, params.topK, params.offset)
		query, err := groupedVectorSearchStatement(c.relation(record.physical), scanFields, searchColumn(field), fieldColumn(pk), requestFilter, expression, metric, grouping, len(args)-1)
		if err != nil {
			return nil, err
		}
		rows, err := tx.QueryContext(ctx, query, args...)
		if err != nil {
			return nil, err
		}
		result, err := scanSearch(rows, scanFields, params.topK)
		_ = rows.Close()
		if err != nil {
			return nil, err
		}
		if grouping.field.Name == pk.Name {
			result.GroupByValue = result.IDs
		} else {
			result.GroupByValue = result.GetColumn(grouping.field.Name)
		}
		if result.GroupByValue == nil {
			return nil, fmt.Errorf("%w: group result column missing", ErrConflict)
		}
		if hiddenGroup {
			result.Fields = result.Fields[:len(result.Fields)-1]
		}
		results[i] = result
	}
	return results, nil
}
