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
	"math"
	"reflect"
	"strings"
	"testing"

	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
)

func hybridResultsPK(kind entity.FieldType) *entity.Field {
	return entity.NewField().WithName("id").WithDataType(kind).WithIsPrimaryKey(true)
}

func hybridResultsNoPartial(t *testing.T, result ResultSet, err, want error) {
	t.Helper()
	require.Falsef(t, !errors.Is(err, want) || result.Len() != 0 || result.IDs != nil || len(result.Fields) != 0 || len(result.Scores) != 0, "%v %v %v %v", "error returned a partial result or wrong kind", result, err, want)
}

func TestHybridResultsPreservesOrderedTypedKeysScoresAndExplicitPK(t *testing.T) {
	pk := hybridResultsPK(entity.FieldTypeInt64)
	label := entity.NewField().WithName("label").WithDataType(entity.FieldTypeVarChar).WithNullable(true)
	labels, err := column.NewNullableColumnVarChar("label", []string{"ten", "one"}, []bool{true, true, false})
	require.NoError(t, err)
	hits := []hybridRankHit{{PK: int64(10), Score: 0.9}, {PK: int64(1), Score: 0.7}, {PK: int64(2), Score: 0.3}}
	keys := column.NewColumnInt64("id", []int64{10, 1, 2})
	result, err := assembleHybridResult(pk, []*entity.Field{pk, label}, hits, []column.Column{keys, keys, labels})
	require.Falsef(t, err != nil || result.Len() != 3 || !reflect.DeepEqual(result.Scores, []float32{0.9, 0.7, 0.3}) || len(result.Fields) != 2, "%v %v", result, err)
	for i, want := range []int64{10, 1, 2} {
		id, err := result.IDs.GetAsInt64(i)
		projected, projectErr := result.Fields[0].GetAsInt64(i)
		require.Falsef(t, err != nil || projectErr != nil || id != want || projected != want, "%v %v %v %v %v", i, id, projected, err, projectErr)
	}
	if value, err := result.Fields[1].GetAsString(0); err != nil || value != "ten" {
		t.Fatal(value, err)
	}
	if null, err := result.Fields[1].IsNull(2); err != nil || !null {
		t.Fatal(null, err)
	}
	if value, _ := keys.GetAsInt64(0); value != 10 || hits[0].PK != int64(10) {
		t.Fatal("input columns or hits were mutated")
	}
}

func TestHybridResultsPreservesVarcharKeysWithoutStringCoercion(t *testing.T) {
	pk := hybridResultsPK(entity.FieldTypeVarChar)
	field := entity.NewField().WithName("label").WithDataType(entity.FieldTypeVarChar)
	hits := []hybridRankHit{{PK: "2", Score: 3}, {PK: "10", Score: 2}, {PK: "1", Score: 1}}
	result, err := assembleHybridResult(pk, []*entity.Field{field}, hits, []column.Column{
		column.NewColumnVarChar("id", []string{"2", "10", "1"}),
		column.NewColumnVarChar("label", []string{"two", "ten", "one"}),
	})
	require.Falsef(t, err != nil || result.IDs.Type() != entity.FieldTypeVarChar, "%v %v", result, err)
	for i, want := range []string{"2", "10", "1"} {
		if value, err := result.IDs.GetAsString(i); err != nil || value != want {
			t.Fatal(value, err)
		}
	}
	result, err = assembleHybridResult(pk, nil, []hybridRankHit{{PK: int64(2), Score: 1}}, nil)
	hybridResultsNoPartial(t, result, err, ErrInvalidArgument)
}

func TestHybridResultsPreservesExpandedNullableSparseAndNamedVectors(t *testing.T) {
	pk := hybridResultsPK(entity.FieldTypeInt64)
	valid := []bool{true, false, true}
	sparse, err := entity.NewSliceSparseEmbedding([]uint32{0, 7}, []float32{1, 2})
	require.NoError(t, err)
	for _, kind := range []entity.FieldType{entity.FieldTypeSparseVector, entity.FieldTypeFloat16Vector, entity.FieldTypeBFloat16Vector, entity.FieldTypeBinaryVector} {
		for _, allNull := range []bool{false, true} {
			t.Run(kind.String()+"/allnull="+map[bool]string{false: "false", true: "true"}[allNull], func(t *testing.T) {
				field := entity.NewField().WithName("payload").WithDataType(kind).WithDim(8).WithNullable(true)
				bitmap := valid
				if allNull {
					bitmap = []bool{false, false, false}
				}
				encoded := [][]byte{}
				sparseValues := []entity.SparseEmbedding{}
				if !allNull {
					sparseValues = []entity.SparseEmbedding{sparse, sparse}
					var vector entity.Vector
					switch kind {
					case entity.FieldTypeFloat16Vector:
						vector = entity.FloatVector{1, 2, 0, 0, 0, 0, 0, 0}.ToFloat16Vector()
					case entity.FieldTypeBFloat16Vector:
						vector = entity.FloatVector{1, 2, 0, 0, 0, 0, 0, 0}.ToBFloat16Vector()
					case entity.FieldTypeBinaryVector:
						vector = entity.BinaryVector{0x81}
					}
					if vector != nil {
						encoded = [][]byte{vector.Serialize(), vector.Serialize()}
					}
				}
				var compact column.Column
				var err error
				switch kind {
				case entity.FieldTypeSparseVector:
					compact, err = column.NewNullableColumnSparseFloatVector("payload", sparseValues, bitmap)
				case entity.FieldTypeFloat16Vector:
					compact, err = column.NewNullableColumnFloat16Vector("payload", 8, encoded, bitmap)
				case entity.FieldTypeBFloat16Vector:
					compact, err = column.NewNullableColumnBFloat16Vector("payload", 8, encoded, bitmap)
				case entity.FieldTypeBinaryVector:
					compact, err = column.NewNullableColumnBinaryVector("payload", 8, encoded, bitmap)
				}
				require.NoError(t, err)
				// This official conversion expands NULL rows. Calling FieldData on
				// the expanded Sparse column would dereference nil embeddings.
				expanded, err := column.FieldDataColumn(compact.FieldData(), 0, -1)
				require.NoError(t, err)
				result, err := assembleHybridResult(pk, []*entity.Field{field}, []hybridRankHit{{PK: int64(1), Score: 3}, {PK: int64(2), Score: 2}, {PK: int64(10), Score: 1}}, []column.Column{column.NewColumnInt64("id", []int64{1, 2, 10}), expanded})
				require.Falsef(t, err != nil || result.Len() != 3 || result.Fields[0].Type() != kind || !result.Fields[0].Nullable(), "%v %v", result, err)
				for i, source := range []int{0, 1, 2} {
					null, err := result.Fields[0].IsNull(i)
					require.Falsef(t, err != nil || null != !bitmap[source], "%v %v %v", i, null, err)
					if !null {
						value, err := result.Fields[0].Get(i)
						require.NoError(t, err)
						switch kind {
						case entity.FieldTypeSparseVector:
							if value, ok := value.(entity.SparseEmbedding); !ok || !reflect.DeepEqual(value.Serialize(), sparse.Serialize()) {
								t.Fatal(value)
							}
						case entity.FieldTypeFloat16Vector:
							if vector, ok := value.(entity.Float16Vector); !ok || !reflect.DeepEqual(vector.Serialize(), encoded[0]) {
								t.Fatalf("lost named vector type: %T", value)
							}
						case entity.FieldTypeBFloat16Vector:
							if vector, ok := value.(entity.BFloat16Vector); !ok || !reflect.DeepEqual(vector.Serialize(), encoded[0]) {
								t.Fatalf("lost named vector type: %T", value)
							}
						case entity.FieldTypeBinaryVector:
							if vector, ok := value.(entity.BinaryVector); !ok || !reflect.DeepEqual(vector.Serialize(), encoded[0]) {
								t.Fatalf("lost named vector type: %T", value)
							}
						}
					}
				}
			})
		}
	}
}

func TestHybridResultsPreservesDynamicJSONForPathAndRawColumns(t *testing.T) {
	pk := hybridResultsPK(entity.FieldTypeInt64)
	raw := column.NewColumnJSONBytes("$meta", [][]byte{[]byte(`{"extra":2}`), []byte(`{"tag":"one","extra":1}`)}).WithIsDynamic(true)
	fields := []*entity.Field{dynamicField("tag", false), dynamicField("$meta", true)}
	result, err := assembleHybridResult(pk, fields, []hybridRankHit{{PK: int64(2), Score: 2}, {PK: int64(1), Score: 1}}, []column.Column{column.NewColumnInt64("id", []int64{2, 1}), column.NewColumnDynamic(raw, "tag"), raw})
	require.Falsef(t, err != nil || result.Len() != 2, "%v %v", result, err)
	if value, err := result.Fields[0].GetAsString(1); err != nil || value != "one" {
		t.Fatal(value, err)
	}
	if _, err := result.Fields[0].Get(0); err == nil {
		t.Fatal("missing dynamic path was invented")
	}
	if value, err := result.Fields[1].Get(0); err != nil || string(value.([]byte)) != `{"extra":2}` {
		t.Fatal(value, err)
	}
}

func TestHybridResultsNoFieldsAndEmptyHitsDoNotUseSQL(t *testing.T) {
	pk := hybridResultsPK(entity.FieldTypeInt64)
	record := &collectionRecord{collection: &entity.Collection{Schema: entity.NewSchema().WithField(pk)}}
	c := &Client{}
	result, err := c.hydrateHybridTx(context.Background(), nil, record, nil, nil, []hybridRankHit{{PK: int64(10), Score: 1}})
	require.Falsef(t, err != nil || result.Len() != 1 || result.IDs.Type() != entity.FieldTypeInt64 || len(result.Fields) != 0 || result.Scores[0] != 1, "%v %v", result, err)
	fields := []*entity.Field{entity.NewField().WithName("sparse").WithDataType(entity.FieldTypeSparseVector).WithDim(8).WithNullable(true), pk}
	result, err = c.hydrateHybridTx(context.Background(), nil, record, nil, fields, nil)
	require.Falsef(t, err != nil || result.IDs == nil || result.IDs.Type() != entity.FieldTypeInt64 || result.Len() != 0 || len(result.Fields) != 2 || result.Fields[0].Type() != entity.FieldTypeSparseVector || !result.Fields[0].Nullable() || result.Fields[1].Type() != entity.FieldTypeInt64, "%v %v", result, err)
}

func TestHybridResultsRejectsCorruptRowsWithoutPartialResult(t *testing.T) {
	pk := hybridResultsPK(entity.FieldTypeInt64)
	field := entity.NewField().WithName("label").WithDataType(entity.FieldTypeVarChar)
	hits := []hybridRankHit{{PK: int64(1), Score: 2}, {PK: int64(2), Score: 1}}
	nullKey, err := column.NewNullableColumnInt64("id", []int64{1}, []bool{true, false})
	require.NoError(t, err)
	var typedNil *column.ColumnVarChar
	for _, test := range []struct {
		name    string
		columns []column.Column
	}{
		{"missing", []column.Column{column.NewColumnInt64("id", []int64{1}), column.NewColumnVarChar("label", []string{"one"})}},
		{"duplicate", []column.Column{column.NewColumnInt64("id", []int64{1, 1}), column.NewColumnVarChar("label", []string{"one", "again"})}},
		{"unknown", []column.Column{column.NewColumnInt64("id", []int64{1, 10}), column.NewColumnVarChar("label", []string{"one", "ten"})}},
		{"length", []column.Column{column.NewColumnInt64("id", []int64{1, 2}), column.NewColumnVarChar("label", []string{"one"})}},
		{"wrong typed key", []column.Column{column.NewColumnVarChar("id", []string{"1", "2"}), column.NewColumnVarChar("label", []string{"one", "two"})}},
		{"nil column", []column.Column{column.NewColumnInt64("id", []int64{1, 2}), nil}},
		{"typed nil column", []column.Column{column.NewColumnInt64("id", []int64{1, 2}), typedNil}},
		{"null key", []column.Column{nullKey, column.NewColumnVarChar("label", []string{"one", "two"})}},
		{"no columns", nil},
	} {
		t.Run(test.name, func(t *testing.T) {
			result, err := assembleHybridResult(pk, []*entity.Field{field}, hits, test.columns)
			hybridResultsNoPartial(t, result, err, ErrConflict)
		})
	}
	for _, invalid := range [][]hybridRankHit{
		{{PK: int64(1), Score: float32(math.NaN())}},
		{{PK: int64(1), Score: float32(math.Inf(1))}},
		{{PK: int64(1), Score: 2}, {PK: int64(1), Score: 1}},
	} {
		result, err := assembleHybridResult(pk, nil, invalid, nil)
		hybridResultsNoPartial(t, result, err, ErrInvalidArgument)
	}
}

func TestHybridResultsSQLBindsKeysAndSelectsLatestVisibleVersion(t *testing.T) {
	pk := hybridResultsPK(entity.FieldTypeVarChar)
	field := entity.NewField().WithName("label").WithDataType(entity.FieldTypeVarChar)
	pk.ID, field.ID = 100, 101
	malicious := "x') OR TRUE --"
	statement, args, err := hybridHydrationSQL(`"schema"."table"`, pk, []*entity.Field{field}, []string{"p1", "p2"}, []hybridRankHit{{PK: "2", Score: 2}, {PK: malicious, Score: 1}})
	require.NoError(t, err)
	require.Falsef(t, strings.Contains(statement, malicious) || !reflect.DeepEqual(args, []any{"p1", "p2", "2", malicious}) || !strings.Contains(statement, `SELECT DISTINCT ON ("f100") * FROM "schema"."table" WHERE NOT "_og_deleted"`) || !strings.Contains(statement, `"_og_partition" IN ($1,$2)`) || !strings.Contains(statement, `"f100" IN ($3,$4)`) || !strings.Contains(statement, `ORDER BY "f100","_og_row_id" DESC`) || !strings.HasPrefix(statement, `SELECT "f100"::text,"f101"::text FROM (`), "%v %v", statement, args)
}
