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
	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
	"github.com/milvus-io/milvus/client/v3/entity"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
	"google.golang.org/grpc"
	"math"
	"regexp"
	"strconv"
)

type CreateIndexOption = official.CreateIndexOption
type LoadCollectionOption = official.LoadCollectionOption

var NewCreateIndexOption = official.NewCreateIndexOption
var NewLoadCollectionOption = official.NewLoadCollectionOption

// CreateIndexTask represents a SQL operation already completed before return.
type CreateIndexTask struct{}

func (*CreateIndexTask) Await(ctx context.Context) error { return ctx.Err() }

type LoadTask struct{}

func (LoadTask) Await(ctx context.Context) error { return ctx.Err() }

type preparedIndex struct {
	collection, field, name string
	params                  map[string]string
}

// Recover only while constructing the upstream request; do not include a panic
// value that could contain caller data, and do not catch SQL/runtime failures.
func buildCreateIndexRequest(option CreateIndexOption) (request *milvuspb.CreateIndexRequest, err error) {
	if isNil(option) {
		return nil, ErrInvalidArgument
	}
	defer func() {
		if recover() != nil {
			request = nil
			err = fmt.Errorf("%w: index request construction failed", ErrInvalidArgument)
		}
	}()
	return option.Request(), nil
}

// Check the decimal significand before conversion: 1e-500 rounds to float64 zero.
var zeroBuildRatio = regexp.MustCompile(`^[+-]?(0+([.]0*)?|[.]0+)([eE][+-]?[0-9]+)?$`)

func parseSparseBuildRatio(text string) error {
	if zeroBuildRatio.MatchString(text) {
		return nil
	}
	value, err := strconv.ParseFloat(text, 64)
	if err != nil || math.IsNaN(value) || value < 0 || value >= 1 {
		return fmt.Errorf("%w: drop_ratio_build", ErrInvalidArgument)
	}
	return fmt.Errorf("%w: only drop_ratio_build=0 is supported", ErrUnsupported)
}

func prepareIndexRequest(option CreateIndexOption, fastDefaults bool) (preparedIndex, error) {
	zero := preparedIndex{}
	req, err := buildCreateIndexRequest(option)
	if err != nil {
		return zero, err
	}
	if err := onlyFields(req, "collection_name", "field_name", "index_name", "extra_params"); err != nil {
		return zero, err
	}
	params, err := requestKeyValues(req.ExtraParams)
	if err != nil {
		return zero, err
	}
	// Official SimpleCreateCollectionOptions emits no index KV, including when
	// WithMetricType is called. Native Go v3.0.0 resolves this to AUTO/COSINE.
	// This default is confined to fast collection creation, never CreateIndex.
	if fastDefaults && len(params) == 0 {
		params["index_type"], params["metric_type"] = "AUTOINDEX", "COSINE"
	}
	sparseType := params["index_type"] == "SPARSE_INVERTED_INDEX" || params["index_type"] == "SPARSE_WAND"
	annType := isANNRequestType(params["index_type"])
	bm25Type := params["index_type"] == "SPARSE_INVERTED_INDEX" || params["index_type"] == "AUTOINDEX"
	metric, metricPresent := params["metric_type"]
	for key := range params {
		if key == "bm25_k1" || key == "bm25_b" {
			if !bm25Type || (metricPresent && metric != "BM25") {
				return zero, fmt.Errorf("%w: BM25 parameter requires a BM25 index", ErrUnsupported)
			}
			continue
		}
		if !annType && key != "index_type" && key != "metric_type" && !(sparseType && key == "drop_ratio_build") {
			return zero, fmt.Errorf("%w: index parameter %s", ErrUnsupported, key)
		}
	}
	if params["index_type"] != "FLAT" && params["index_type"] != "BIN_FLAT" && !sparseType && !annType {
		return zero, fmt.Errorf("%w: index type", ErrUnsupported)
	}
	if ratio, present := params["drop_ratio_build"]; present && !annType {
		if err := parseSparseBuildRatio(ratio); err != nil {
			return zero, err
		}
	}
	// Only a generated BM25 output can infer an omitted metric. Preparation has
	// no schema, so defer that decision to createIndexTx's actual-field check.
	deferBM25Metric := !metricPresent && bm25Type
	if !deferBM25Metric && metric != "BM25" && metric != "L2" && metric != "IP" && metric != "COSINE" && metric != "HAMMING" && metric != "JACCARD" {
		return zero, fmt.Errorf("%w: metric type", ErrInvalidArgument)
	}
	name := req.IndexName
	if name == "" {
		name = req.FieldName
	}
	if !validFieldReference(name) || !validFieldReference(req.FieldName) {
		return zero, ErrInvalidArgument
	}
	return preparedIndex{collection: req.CollectionName, field: req.FieldName, name: name, params: params}, nil
}

func prepareCollectionIndexes(collection string, fast bool, options []CreateIndexOption) ([]preparedIndex, error) {
	result := make([]preparedIndex, 0, len(options))
	fields, names := map[string]bool{}, map[string]bool{}
	for _, option := range options {
		prepared, err := prepareIndexRequest(option, fast)
		if err != nil {
			return nil, err
		}
		if prepared.collection != collection || fields[prepared.field] || names[prepared.name] {
			return nil, fmt.Errorf("%w: attached index collection or duplicate field/name", ErrInvalidArgument)
		}
		fields[prepared.field], names[prepared.name] = true, true
		result = append(result, prepared)
	}
	return result, nil
}

func (c *Client) CreateIndex(ctx context.Context, option CreateIndexOption, callOptions ...grpc.CallOption) (*CreateIndexTask, error) {
	if err := noCallOptions(callOptions); err != nil {
		return nil, err
	}
	prepared, err := prepareIndexRequest(option, false)
	if err != nil {
		return nil, err
	}
	err = c.withCollection(ctx, "CreateIndex", false, prepared.collection, true, func(tx *sql.Tx, record *collectionRecord) error {
		return c.createIndexTx(ctx, tx, record, prepared)
	})
	if err != nil {
		return nil, err
	}
	return &CreateIndexTask{}, nil
}

type collectionIndexPlan struct {
	definition indexDefinition
	ann        annIndexSpec
	function   bm25FunctionSpec
	bm25       bm25IndexSpec
}

func resolveCollectionIndex(record *collectionRecord, prepared preparedIndex) (collectionIndexPlan, error) {
	params := prepared.params
	def := indexDefinition{Name: prepared.name, Field: prepared.field, Type: params["index_type"], Metric: params["metric_type"]}
	if def.Type == "SPARSE_INVERTED_INDEX" || def.Type == "SPARSE_WAND" {
		def.Execution = "SPARSE_EXACT"
	}
	field := schemaField(record.collection.Schema, prepared.field)
	if field == nil {
		return collectionIndexPlan{}, fmt.Errorf("%w: vector field", ErrInvalidArgument)
	}
	var spec annIndexSpec
	var function bm25FunctionSpec
	var bm25Spec bm25IndexSpec
	var err error
	if isBM25GeneratedField(record.collection.Schema, field.Name) {
		def, function, bm25Spec, err = newBM25IndexDefinition(record, prepared.field, prepared.name, params)
		if err != nil {
			return collectionIndexPlan{}, err
		}
	} else if def.Metric == "" {
		return collectionIndexPlan{}, fmt.Errorf("%w: ordinary vector index requires a metric", ErrInvalidArgument)
	} else if def.Metric == "BM25" {
		return collectionIndexPlan{}, fmt.Errorf("%w: BM25 requires a generated output", ErrUnsupported)
	} else if isANNRequestType(def.Type) {
		def, spec, err = newANNIndexDefinition(field, record.physical, prepared.name, params)
		// AUTO requests specify the logical index only. Replay must verify
		// the peer's physical algorithm and settings, including its reloptions.
		if old, ok := record.indexes[field.Name]; err == nil && ok && def.Type == "AUTOINDEX" && old.Type == def.Type && old.Name == def.Name && old.Metric == def.Metric {
			def = old
			spec, err = storedANNIndexSpec(field, old)
		}
		if err != nil {
			return collectionIndexPlan{}, err
		}
	} else {
		dense := isDenseVectorType(field.DataType) && def.Type == "FLAT" && (def.Metric == "L2" || def.Metric == "IP" || def.Metric == "COSINE")
		binary := field.DataType == entity.FieldTypeBinaryVector && def.Type == "BIN_FLAT" && (def.Metric == "HAMMING" || def.Metric == "JACCARD")
		sparse := field.DataType == entity.FieldTypeSparseVector && def.Execution == "SPARSE_EXACT" && def.Metric == "IP"
		if !dense && !binary && !sparse {
			return collectionIndexPlan{}, fmt.Errorf("%w: index type or metric does not match field", ErrInvalidArgument)
		}
	}
	return collectionIndexPlan{definition: def, ann: spec, function: function, bm25: bm25Spec}, nil
}

func (c *Client) createIndexTx(ctx context.Context, tx *sql.Tx, record *collectionRecord, prepared preparedIndex) error {
	plan, err := resolveCollectionIndex(record, prepared)
	if err != nil {
		return err
	}
	return c.applyCollectionIndex(ctx, tx, record, plan, 0)
}

// A nonzero expectedOID binds an attached index to the base create stage.
func (c *Client) applyCollectionIndex(ctx context.Context, tx *sql.Tx, record *collectionRecord, plan collectionIndexPlan, expectedOID int64) error {
	if c == nil || tx == nil || record == nil {
		return ErrInvalidArgument
	}
	def, spec := plan.definition, plan.ann
	bm25 := def.Execution == "BM25"
	old, exists := record.indexes[def.Field]
	if exists && old != def {
		return ErrConflict
	}
	// Every physical DDL takes the source lock before inspecting indexes or
	// touching the BM25 corpus, including attached creation stages.
	if bm25 || spec.Physical || expectedOID != 0 {
		if err := c.lockCollectionExpectedOID(ctx, tx, record, collectionLockMode(bm25 || spec.Physical), expectedOID); err != nil {
			return err
		}
	}
	if exists {
		if bm25 {
			return c.validateBM25CorpusTx(ctx, tx, record, plan.function, old, plan.bm25, expectedOID)
		}
		if spec.Physical {
			return c.validatePhysicalIndex(ctx, tx, record, old, spec)
		}
		return nil
	}
	for field, other := range record.indexes {
		if field != def.Field && other.Name == def.Name {
			return ErrConflict
		}
	}
	if bm25 {
		if err := c.createBM25CorpusTx(ctx, tx, record, plan.function, def, plan.bm25, expectedOID); err != nil {
			return err
		}
	} else if spec.Physical {
		if err := c.createLockedPhysicalIndex(ctx, tx, record, def, spec); err != nil {
			return err
		}
	}
	record.indexes[def.Field] = def
	data, err := encodeIndexes(record.indexes, record.collection.Schema)
	if err != nil {
		return err
	}
	_, err = tx.ExecContext(ctx, "UPDATE "+c.relation(catalogName)+" SET indexes=$1 WHERE physical_name=$2", data, record.physical)
	return err
}

// Validate each physical index with the source relation pinned. BM25 also
// locks and verifies its corpus. Logical exact scans need no SQL index.
func (c *Client) verifyCollectionIndexes(ctx context.Context, tx *sql.Tx, record *collectionRecord, includeCorpus bool) error {
	return c.verifyIndexes(ctx, tx, record, record.indexes, includeCorpus)
}

func (c *Client) verifyIndexes(ctx context.Context, tx *sql.Tx, record *collectionRecord, indexes map[string]indexDefinition, includeCorpus bool) error {
	locked := false
	for _, def := range indexes {
		if def.Physical == "" {
			continue
		}
		if def.Execution == "BM25" {
			if !includeCorpus {
				continue
			}
			function, spec, err := storedBM25Index(record, def)
			if err != nil {
				return err
			}
			if err = c.validateBM25CorpusTx(ctx, tx, record, function, def, spec, 0); err != nil {
				return err
			}
			locked = true
			continue
		}
		if !locked {
			if _, err := c.lockCollectionTableOID(ctx, tx, record.physical, "ACCESS SHARE"); err != nil {
				return err
			}
			locked = true
		}
		spec, err := resolveStoredIndex(schemaField(record.collection.Schema, def.Field), def)
		if err != nil {
			return err
		}
		// DropCollection holds ACCESS EXCLUSIVE on the verified table.
		// Missing indexes need no cleanup, but a relation of any kind at
		// the expected name must still pass the full ownership checks.
		if !includeCorpus && def.Physical == physicalANNIndexName(record.physical, def.Name, spec.FieldID) {
			occupied, err := c.physicalNameOccupied(ctx, tx, def.Physical)
			if err != nil {
				return err
			}
			if !occupied {
				continue
			}
		}
		if err = c.validatePhysicalIndex(ctx, tx, record, def, spec); err != nil {
			return err
		}
	}
	return nil
}

func collectionIndexesReadyForLoad(record *collectionRecord) error {
	for _, field := range record.collection.Schema.Fields {
		if field.DataType.IsVectorType() {
			if _, ok := record.indexes[field.Name]; !ok {
				return fmt.Errorf("%w: vector index is required before loading", ErrInvalidArgument)
			}
		}
	}
	return nil
}
func (c *Client) LoadCollection(ctx context.Context, option LoadCollectionOption, callOptions ...grpc.CallOption) (LoadTask, error) {
	req, requestErr := checkedRequest(option, callOptions, "collection_name", "replica_number")
	if requestErr != nil {
		return LoadTask{}, requestErr
	}
	if req.ReplicaNumber != 0 && req.ReplicaNumber != 1 {
		return LoadTask{}, fmt.Errorf("%w: replica number", ErrUnsupported)
	}
	if option.IsRefresh() {
		return LoadTask{}, fmt.Errorf("%w: refresh load", ErrUnsupported)
	}
	err := c.withCollection(ctx, "LoadCollection", false, req.CollectionName, true, func(tx *sql.Tx, record *collectionRecord) error {
		return c.loadCollectionTx(ctx, tx, record)
	})
	return LoadTask{}, err
}
func (c *Client) loadCollectionTx(ctx context.Context, tx *sql.Tx, record *collectionRecord) error {
	if err := collectionIndexesReadyForLoad(record); err != nil {
		return err
	}
	if err := c.verifyCollectionIndexes(ctx, tx, record, true); err != nil {
		return err
	}
	return c.setCollectionPartitionsLoaded(ctx, tx, record, true)
}

func schemaField(schema *entity.Schema, name string) *entity.Field {
	for _, field := range schema.Fields {
		if field.Name == name {
			return field
		}
	}
	return nil
}
