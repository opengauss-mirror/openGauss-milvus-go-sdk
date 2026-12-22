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
	"crypto/rand"
	"database/sql"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"math"
	"math/big"
	"regexp"
	"strconv"
	"strings"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/client/v3/entity"
	"google.golang.org/protobuf/proto"
)

const maxLogicalSchemaBase64 = 4 << 20

var collectionPhysicalPattern = regexp.MustCompile("^_og_data_[0-9a-f]{32}$")

type collectionDefinition struct {
	Format        int           `json:"format"`
	LogicalSchema string        `json:"logicalSchema"`
	SQL           collectionSQL `json:"sql"`
}

type collectionSQL struct {
	CollectionID   string                    `json:"collectionId"`
	SchemaRevision int64                     `json:"schemaRevision"`
	NextFieldID    int64                     `json:"nextFieldId"`
	Consistency    commonpb.ConsistencyLevel `json:"consistencyLevel"`
	Partitions     map[string]bool           `json:"partitions"`
	SparseCapacity map[string]int            `json:"sparseCapacity"`
}

func newDefinition(schema *schemapb.CollectionSchema, consistency commonpb.ConsistencyLevel) (string, error) {
	id, err := rand.Int(rand.Reader, big.NewInt(math.MaxInt64))
	if err != nil {
		return "", err
	}
	return encodeDefinition(schema, collectionSQL{
		CollectionID: strconv.FormatInt(id.Int64()+1, 10), SchemaRevision: 1,
		NextFieldID: int64(100 + len(schema.Fields)), Consistency: consistency,
		Partitions: map[string]bool{defaultPartitionName: false},
	})
}

// Keep sparse dimensions in the SQL envelope only. Clone the original wire
// message to preserve unknown protobuf fields during schema evolution.
func encodeDefinition(schema *schemapb.CollectionSchema, meta collectionSQL) (string, error) {
	wire := proto.Clone(schema).(*schemapb.CollectionSchema)
	meta.SparseCapacity = make(map[string]int)
	for _, f := range wire.Fields {
		if f.DataType != schemapb.DataType_SparseFloatVector || f.IsFunctionOutput {
			continue
		}
		key := strconv.FormatInt(f.FieldID, 10)
		params := f.TypeParams[:0]
		for _, p := range f.TypeParams {
			if p.Key != "dim" {
				params = append(params, p)
				continue
			}
			n, err := strconv.Atoi(p.Value)
			if err != nil || n < 1 || n > sparseMaxCapacity || meta.SparseCapacity[key] != 0 {
				return "", fmt.Errorf("%w: sparse capacity", ErrConflict)
			}
			meta.SparseCapacity[key] = n
		}
		if meta.SparseCapacity[key] == 0 {
			return "", fmt.Errorf("%w: missing sparse capacity", ErrConflict)
		}
		f.TypeParams = params
	}
	if base64.StdEncoding.EncodedLen(proto.Size(wire)) > maxLogicalSchemaBase64 {
		return "", fmt.Errorf("%w: collection schema exceeds shared storage limit", ErrInvalidArgument)
	}
	raw, err := proto.Marshal(wire)
	if err != nil {
		return "", err
	}
	data, err := json.Marshal(collectionDefinition{1, base64.StdEncoding.EncodeToString(raw), meta})
	return string(data), err
}

func (m collectionSQL) loaded() bool {
	for _, loaded := range m.Partitions {
		if loaded {
			return true
		}
	}
	return false
}

// encoding/json otherwise accepts duplicate keys and null booleans. A
// silently overwritten partition or field ID changes which writes are legal.
func validMetadataObject(dec *json.Decoder, indexes bool) bool {
	dec.UseNumber()
	token, err := dec.Token()
	if err != nil || token != json.Delim('{') {
		return false
	}
	return validDefinitionMembers(dec, 0, indexes)
}

func validDefinitionMembers(dec *json.Decoder, depth int, indexes bool) bool {
	if depth > 2 {
		return false
	}
	seen := map[string]bool{}
	for dec.More() {
		key, err := dec.Token()
		name, ok := key.(string)
		if err != nil || !ok || seen[name] {
			return false
		}
		seen[name] = true
		token, err := dec.Token()
		if err != nil || (token == nil && !(indexes && depth == 1 && name == "physicalName")) {
			return false
		}
		if indexes && depth == 2 && (name == "M" || name == "efConstruction" || name == "nlist") {
			// A fractional decimal may round to an integer when decoded into float64.
			raw, ok := token.(json.Number)
			if !ok {
				return false
			}
			if value, valid := new(big.Rat).SetString(raw.String()); !valid || !value.IsInt() {
				return false
			}
		}
		if indexes && depth == 2 && name == "drop_ratio_build" {
			ratio, ok := token.(json.Number)
			if !ok || parseSparseBuildRatio(ratio.String()) != nil {
				return false
			}
		}
		if delim, ok := token.(json.Delim); ok && (delim != '{' || !validDefinitionMembers(dec, depth+1, indexes)) {
			return false
		}
	}
	// encoding/json matches struct keys case-insensitively. Check exact
	// spellings before unmarshalling maps to prevent merged definitions.
	var required []string
	switch {
	case !indexes && depth == 0:
		required = []string{"format", "logicalSchema", "sql"}
	case !indexes && depth == 1:
		required = []string{"collectionId", "schemaRevision", "nextFieldId", "consistencyLevel", "partitions", "sparseCapacity"}
	case indexes && depth == 1:
		required = []string{"indexName", "indexType", "metricType", "executionMode", "physicalName", "params"}
	}
	for _, key := range required {
		if !seen[key] {
			return false
		}
	}
	if required != nil && len(seen) != len(required) {
		return false
	}
	end, err := dec.Token()
	return err == nil && end == json.Delim('}')
}

// Validate the known shape on a copy. The original wire message remains
// authoritative for catalog mutations, including opaque peer extensions.
// Do not discard unknown default values: those affect inserted data.
func storedSchemaForValidation(wire *schemapb.CollectionSchema) *schemapb.CollectionSchema {
	check := proto.Clone(wire).(*schemapb.CollectionSchema)
	check.ProtoReflect().SetUnknown(nil)
	for _, field := range check.Fields {
		field.ProtoReflect().SetUnknown(nil)
		for _, param := range field.TypeParams {
			param.ProtoReflect().SetUnknown(nil)
		}
	}
	for _, fn := range check.Functions {
		fn.ProtoReflect().SetUnknown(nil)
	}
	return check
}

func decodeDefinition(data, name string, loaded bool) (*schemapb.CollectionSchema, collectionSQL, int64, error) {
	var def collectionDefinition
	def.SQL.Consistency = -1
	bad := fmt.Errorf("%w: malformed collection definition for %q", ErrConflict, name)
	dec := json.NewDecoder(strings.NewReader(data))
	dec.DisallowUnknownFields()
	if !json.Valid([]byte(data)) || !validMetadataObject(json.NewDecoder(strings.NewReader(data)), false) || dec.Decode(&def) != nil || def.Format != 1 {
		return nil, collectionSQL{}, 0, bad
	}
	m := def.SQL
	id, err := strconv.ParseInt(m.CollectionID, 10, 64)
	if err != nil || id <= 0 || strconv.FormatInt(id, 10) != m.CollectionID || m.SchemaRevision < 1 || m.SparseCapacity == nil || validateConsistency(m.Consistency) != nil {
		return nil, m, 0, bad
	}
	if _, ok := m.Partitions[defaultPartitionName]; !ok || m.loaded() != loaded {
		return nil, m, 0, bad
	}
	for key := range m.Partitions {
		if !validName(key) {
			return nil, m, 0, bad
		}
	}
	if len(def.LogicalSchema) > maxLogicalSchemaBase64 {
		return nil, m, 0, bad
	}
	raw, err := base64.StdEncoding.Strict().DecodeString(def.LogicalSchema)
	wire := new(schemapb.CollectionSchema)
	if err != nil || strings.ContainsAny(def.LogicalSchema, "\r\n") || proto.Unmarshal(raw, wire) != nil || wire.Name != name {
		return nil, m, 0, bad
	}
	if len(wire.Functions) == 0 {
		if err := knownFieldsOnly(wire.ProtoReflect(), "name", "description", "autoID", "fields", "enable_dynamic_field"); err != nil {
			return nil, m, 0, bad
		}
	}
	last := int64(99)
	names := map[string]bool{}
	primary, sparse, vectors := 0, 0, 0
	for _, f := range wire.Fields {
		if f.FieldID <= last || f.FieldID >= m.NextFieldID || f.Name == "" || names[f.Name] || strings.HasPrefix(f.Name, "_og_") || (f.AutoID && !f.IsPrimaryKey) {
			return nil, m, 0, bad
		}
		if f.DataType == schemapb.DataType_FloatVector && f.Nullable {
			return nil, m, 0, bad
		}
		if len(wire.Functions) == 0 {
			if err := knownFieldsOnly(f.ProtoReflect(), "fieldID", "name", "description", "is_primary_key", "data_type", "type_params", "autoID", "nullable", "default_value", "element_type"); err != nil || validateDefaultWire(f) != nil {
				return nil, m, 0, bad
			}
		}
		last = f.FieldID
		names[f.Name] = true
		if f.IsPrimaryKey {
			if f.Nullable || f.DefaultValue != nil || f.AutoID != wire.AutoID || (f.DataType != schemapb.DataType_Int64 && f.DataType != schemapb.DataType_VarChar) {
				return nil, m, 0, bad
			}
			primary++
		}
		if _, ok := schemapb.DataType_name[int32(f.DataType)]; !ok || f.DataType == schemapb.DataType_None {
			return nil, m, 0, bad
		}
		if entity.FieldType(f.DataType).IsVectorType() {
			if f.DefaultValue != nil {
				return nil, m, 0, bad
			}
			vectors++
		}
		if f.IsFunctionOutput {
			continue
		}
		if f.DataType == schemapb.DataType_SparseFloatVector {
			n := m.SparseCapacity[strconv.FormatInt(f.FieldID, 10)]
			if n < 1 || n > sparseMaxCapacity {
				return nil, m, 0, bad
			}
			for _, param := range f.TypeParams {
				if param.Key == "dim" {
					return nil, m, 0, bad
				}
			}
			f.TypeParams = append(f.TypeParams, &commonpb.KeyValuePair{Key: "dim", Value: strconv.Itoa(n)})
			sparse++
		}
	}
	if primary != 1 || vectors == 0 || sparse != len(m.SparseCapacity) || validateManagedFieldSchema(wire) != nil {
		return nil, m, 0, bad
	}
	if len(wire.Functions) > 0 {
		check := storedSchemaForValidation(wire)
		normalized, _, err := bindBM25FunctionIDs(check)
		if err != nil || !proto.Equal(check, normalized) {
			return nil, m, 0, bad
		}
	}
	return wire, m, id, nil
}

// The caller holds the structure lock and the collection row FOR UPDATE.
func (c *Client) persistDefinition(ctx context.Context, tx *sql.Tx, record *collectionRecord) error {
	data, err := encodeDefinition(record.wire, record.meta)
	if err != nil {
		return err
	}
	_, err = tx.ExecContext(ctx, "UPDATE "+c.relation(catalogName)+" SET definition=$1,loaded=$2,name=$3 WHERE physical_name=$4", data, record.meta.loaded(), record.wire.Name, record.physical)
	return err
}
