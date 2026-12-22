//go:build integration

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
	"encoding/json"
	"errors"
	"fmt"
	"github.com/stretchr/testify/require"
	"math"
	"reflect"
	"sort"
	"strconv"
	"strings"
	"testing"
	"time"

	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/index"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
)

const annTestRows = 256

type annTestMetadata struct{ Name, Field, Type, Metric, Execution, Physical, BuildParams string }
type annTestCatalog struct {
	Name, Namespace, Table, Field, Method, OpClass, OpNamespace, Options string
	Marker                                                               sql.NullString
	Valid, SameRole                                                      bool
	Columns                                                              int
}

func annTestCreateCollection(t *testing.T, c *Client, name string, kind entity.FieldType) string {
	t.Helper()
	ctx := context.Background()
	dim := int64(3)
	if kind == entity.FieldTypeBinaryVector {
		dim = 16
	}
	schema := entity.NewSchema().WithName(name).
		WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).
		WithField(entity.NewField().WithName("label").WithDataType(entity.FieldTypeVarChar).WithMaxLength(64)).
		WithField(entity.NewField().WithName("vector").WithDataType(kind).WithDim(dim))
	require.NoError(t, c.CreateCollection(ctx, official.NewCreateCollectionOption(name, schema)))
	cleanupSQLCollection(t, c, name, 60*time.Second)
	ids := make([]int64, annTestRows)
	labels := make([]string, annTestRows)
	dense := make([][]float32, annTestRows)
	encoded := make([][]byte, annTestRows)
	for i := range ids {
		ids[i] = int64(i + 1)
		labels[i] = fmt.Sprintf("row_%03d", i)
		dense[i] = []float32{float32(i) / 16, 1, 0}
		switch kind {
		case entity.FieldTypeFloat16Vector:
			encoded[i] = entity.FloatVector(dense[i]).ToFloat16Vector()
		case entity.FieldTypeBFloat16Vector:
			encoded[i] = entity.FloatVector(dense[i]).ToBFloat16Vector()
		case entity.FieldTypeBinaryVector:
			encoded[i] = []byte{byte(i), byte(i ^ 0x55)}
		}
	}
	var vectors column.Column
	switch kind {
	case entity.FieldTypeFloatVector:
		vectors = column.NewColumnFloatVector("vector", 3, dense)
	case entity.FieldTypeFloat16Vector:
		vectors = column.NewColumnFloat16Vector("vector", 3, encoded)
	case entity.FieldTypeBFloat16Vector:
		vectors = column.NewColumnBFloat16Vector("vector", 3, encoded)
	case entity.FieldTypeBinaryVector:
		vectors = column.NewColumnBinaryVector("vector", 16, encoded)
	default:
		t.Fatal("unsupported ANN fixture kind", kind)
	}
	inserted, err := c.Insert(ctx, official.NewColumnBasedInsertOption(name, column.NewColumnInt64("id", ids), column.NewColumnVarChar("label", labels), vectors))
	if err != nil || inserted.InsertCount != annTestRows {
		t.Fatal(inserted, err)
	}
	task, err := c.Flush(ctx, official.NewFlushOption(name))
	require.NoError(t, err)
	err = task.Await(ctx)
	require.NoError(t, err)
	return collectionPhysicalName(t, c, name)
}
func annTestCreateIndex(t *testing.T, c *Client, name string, definition index.Index) {
	t.Helper()
	task, err := c.CreateIndex(context.Background(), official.NewCreateIndexOption(name, "vector", definition).WithIndexName("nearest"))
	require.NoError(t, err)
	if task == nil {
		t.Fatal("missing completed index task")
	}
	err = task.Await(context.Background())
	require.NoError(t, err)
}
func annTestLoad(t *testing.T, c *Client, name string) {
	t.Helper()
	siterSQLLoad(t, c, name)
}
func annTestReadMetadata(t *testing.T, c *Client, name string) (annTestMetadata, string) {
	t.Helper()
	var raw string
	require.NoError(t, c.db.QueryRowContext(context.Background(), "SELECT indexes FROM "+c.relation(catalogName)+" WHERE name=$1", name).Scan(&raw))
	definitions := map[string]storedIndex{}
	require.NoError(t, json.Unmarshal([]byte(raw), &definitions))
	v, ok := definitions["102"]
	require.NotNil(t, v.Physical)
	meta := annTestMetadata{Name: v.Name, Field: "vector", Type: v.Type, Metric: v.Metric, Execution: v.Mode, Physical: *v.Physical, BuildParams: canonicalBM25BuildParams(v.Params)}
	if !ok || meta.Name != "nearest" || meta.Field != "vector" || meta.Physical == "" {
		t.Fatalf("missing owned physical metadata: %s", raw)
	}
	var build map[string]any
	decoder := json.NewDecoder(strings.NewReader(meta.BuildParams))
	decoder.UseNumber()
	if err := decoder.Decode(&build); err != nil {
		t.Fatal("BuildParams must be normalized JSON", meta.BuildParams, err)
	}
	canonical, err := json.Marshal(build)
	if err != nil || string(canonical) != meta.BuildParams {
		t.Fatal("noncanonical BuildParams", meta.BuildParams, err)
	}
	return meta, raw
}
func annTestCatalogIndex(t *testing.T, c *Client, physical string) annTestCatalog {
	t.Helper()
	const query = `SELECT ix.relname,ns.nspname,t.relname,a.attname,am.amname,op.opcname,onsp.nspname,COALESCE(ix.reloptions::text,'{}'),obj_description(ix.oid,'pg_class'),i.indisvalid,i.indnatts,ix.relowner=(SELECT oid FROM pg_catalog.pg_roles WHERE rolname=current_user)
 FROM pg_catalog.pg_class ix JOIN pg_catalog.pg_namespace ns ON ns.oid=ix.relnamespace
 JOIN pg_catalog.pg_index i ON i.indexrelid=ix.oid JOIN pg_catalog.pg_class t ON t.oid=i.indrelid
 JOIN pg_catalog.pg_namespace tn ON tn.oid=t.relnamespace
 JOIN pg_catalog.pg_attribute a ON a.attrelid=t.oid AND a.attnum=i.indkey[0]
 JOIN pg_catalog.pg_opclass op ON op.oid=i.indclass[0] JOIN pg_catalog.pg_namespace onsp ON onsp.oid=op.opcnamespace
 JOIN pg_catalog.pg_am am ON am.oid=ix.relam
 WHERE tn.nspname=$1 AND t.relname=$2 AND a.attname='f102' AND am.amname IN ('hnsw','ivfflat')`
	rows, err := c.db.QueryContext(context.Background(), query, c.schema, physical)
	require.NoError(t, err)
	defer rows.Close()
	all := []annTestCatalog{}
	for rows.Next() {
		var item annTestCatalog
		err = rows.Scan(&item.Name, &item.Namespace, &item.Table, &item.Field, &item.Method, &item.OpClass, &item.OpNamespace, &item.Options, &item.Marker, &item.Valid, &item.Columns, &item.SameRole)
		require.NoError(t, err)
		all = append(all, item)
	}
	err = rows.Err()
	require.NoError(t, err)
	if len(all) != 1 {
		t.Fatalf("expected exactly one owned ANN index on %s, got %+v", physical, all)
	}
	return all[0]
}
func annTestOptions(text string) map[string]string {
	out := map[string]string{}
	for _, item := range strings.Split(strings.Trim(text, "{}"), ",") {
		if item == "" {
			continue
		}
		key, value, ok := strings.Cut(item, "=")
		if ok {
			out[strings.Trim(key, `"`)] = strings.Trim(value, `"`)
		}
	}
	return out
}
func annTestAssertCatalog(t *testing.T, c *Client, name, physical, requestType, execution, method, opclass string, options map[string]string) annTestCatalog {
	t.Helper()
	meta, _ := annTestReadMetadata(t, c, name)
	actual := annTestCatalogIndex(t, c, physical)
	resolved := meta.Execution
	if resolved == "" {
		resolved = meta.Type
	}
	if meta.Type != requestType || resolved != execution || actual.Name != meta.Physical || actual.Namespace != c.schema || actual.Table != physical || actual.Field != "f102" || actual.Method != method || actual.OpClass != opclass || actual.OpNamespace != "pg_catalog" || !actual.Valid || actual.Columns != 1 || !actual.SameRole || !actual.Marker.Valid || actual.Marker.String != physicalIndexMarker(physical, 102) || !reflect.DeepEqual(annTestOptions(actual.Options), options) {
		t.Fatalf("metadata=%+v physical=%+v options=%v", meta, actual, options)
	}
	description, err := c.DescribeIndex(context.Background(), official.NewDescribeIndexOption(name, "nearest"))
	require.NoError(t, err)
	if description.Index.Params()["index_type"] != requestType || description.Index.Params()["metric_type"] != meta.Metric {
		t.Fatal("public description lost requested type/metric", description.Index.Params())
	}
	return actual
}
func annTestProbe(kind entity.FieldType, metric entity.MetricType) (entity.Vector, string, string, int64, float32) {
	dense := entity.FloatVector{8, 1, 0}
	id, score := int64(129), float32(0)
	operator := "<->"
	if metric == entity.IP {
		dense = entity.FloatVector{1, 0, 0}
		id, score, operator = annTestRows, 15.9375, "<#>"
	}
	if metric == entity.COSINE {
		score, operator = 1, "<=>"
	}
	switch kind {
	case entity.FieldTypeFloat16Vector:
		return dense.ToFloat16Vector(), fmt.Sprintf("[%g,%g,%g]", dense[0], dense[1], dense[2]), operator, id, score
	case entity.FieldTypeBFloat16Vector:
		return dense.ToBFloat16Vector(), fmt.Sprintf("[%g,%g,%g]", dense[0], dense[1], dense[2]), operator, id, score
	case entity.FieldTypeBinaryVector:
		return entity.BinaryVector{0x80, 0xd5}, "1000000011010101", "<~>", 129, 0
	}
	return dense, fmt.Sprintf("[%g,%g,%g]", dense[0], dense[1], dense[2]), operator, id, score
}

// This exercises the product SQL generator in a forced-index planning transaction.
// It proves index eligibility, not that the default planner always selects ANN.
func annTestRawPlan(t *testing.T, c *Client, name, indexName, queryText string, metric entity.MetricType, binary bool) {
	t.Helper()
	ctx := context.Background()
	err := c.transaction(ctx, "ANN product-SQL EXPLAIN", true, func(tx *sql.Tx) error {
		record, err := c.collection(ctx, tx, name, false)
		if err != nil {
			return err
		}
		partitions, err := c.partitionsForRead(ctx, tx, record, nil)
		if err != nil {
			return err
		}
		fields, err := projection(record.collection.Schema, []string{"label"})
		if err != nil {
			return err
		}
		scanFields := append([]*entity.Field{record.collection.Schema.PKField()}, fields...)
		filter, args, err := compileFilter(record.collection.Schema, "", nil)
		if err != nil {
			return err
		}
		partitionFilter, partitionArgs := partitionSQLPredicate(partitions, len(args))
		filter = "(" + filter + ") AND (" + partitionFilter + ")"
		args = append(args, partitionArgs...)
		cast := "::pg_catalog.vector"
		if binary {
			cast = "::pg_catalog.bit(16)"
		}
		if _, err = tx.ExecContext(ctx, "SET LOCAL enable_seqscan TO off"); err != nil {
			return err
		}
		for _, length := range []int{1, 2} {
			batch := make([]searchVectorInput, length)
			for i := range batch {
				batch[i] = searchVectorInput{text: queryText, cast: cast}
			}
			query, bound, err := searchVectorBatchSQL(c.relation(record.physical), "f102", string(metric), scanFields,
				filter, args, batch, searchParameters{topK: 5}, searchRangeSpec{metric: string(metric)}, true)
			if err != nil {
				return err
			}
			rows, err := tx.QueryContext(ctx, "EXPLAIN "+query, bound...)
			if err != nil {
				return err
			}
			var lines []string
			for rows.Next() {
				var line string
				if err = rows.Scan(&line); err != nil {
					rows.Close()
					return err
				}
				lines = append(lines, line)
			}
			if err = rows.Err(); err != nil {
				rows.Close()
				return err
			}
			if err = rows.Close(); err != nil {
				return err
			}
			plan := strings.Join(lines, "\n")
			t.Logf("product SQL generator NQ=%d, forced index eligibility:\n%s", length, plan)
			if !strings.Contains(plan, indexName) {
				return fmt.Errorf("owned physical index %s absent from product SQL plan at NQ=%d", indexName, length)
			}
		}
		return nil
	})
	require.NoError(t, err)
}
func annTestSearch(c *Client, ctx context.Context, name string, kind entity.FieldType, metric entity.MetricType, params index.AnnParam) error {
	query, _, _, wantID, wantScore := annTestProbe(kind, metric)
	option := official.NewSearchOption(name, 1, []entity.Vector{query}).WithANNSField("vector").WithOutputFields("label")
	if params != nil {
		option = option.WithAnnParam(params)
	}
	hits, err := c.Search(ctx, option)
	if err != nil {
		return err
	}
	if len(hits) != 1 || hits[0].Len() != 1 || hits[0].IDs == nil || len(hits[0].Scores) != 1 {
		return errors.New("ANN search result shape")
	}
	id, err := hits[0].IDs.GetAsInt64(0)
	if err != nil {
		return err
	}
	if id != wantID || math.Abs(float64(hits[0].Scores[0]-wantScore)) > 1e-5 {
		return fmt.Errorf("ANN result id=%d score=%g want id=%d score=%g", id, hits[0].Scores[0], wantID, wantScore)
	}
	return nil
}
func annTestPhysicalCount(t *testing.T, c *Client, physical string) int {
	t.Helper()
	var count int
	err := c.db.QueryRowContext(context.Background(), `SELECT count(*) FROM pg_catalog.pg_index i JOIN pg_catalog.pg_class ix ON ix.oid=i.indexrelid JOIN pg_catalog.pg_class t ON t.oid=i.indrelid JOIN pg_catalog.pg_namespace n ON n.oid=t.relnamespace JOIN pg_catalog.pg_am am ON am.oid=ix.relam WHERE n.nspname=$1 AND t.relname=$2 AND am.amname IN ('hnsw','ivfflat')`, c.schema, physical).Scan(&count)
	require.NoError(t, err)
	return count
}
func annTestRelationExists(t *testing.T, c *Client, name string) bool {
	t.Helper()
	return relationExists(t, c, c.schema, name)
}
func annTestMetadataGuard(t *testing.T, c *Client, name, before string) {
	t.Helper()
	constraint := name + "_metadata_guard"
	catalog := c.relation(catalogName)
	ddl := "ALTER TABLE " + catalog + " ADD CONSTRAINT " + pq.QuoteIdentifier(constraint) + " CHECK (name <> " + pq.QuoteLiteral(name) + " OR indexes=" + pq.QuoteLiteral(before) + ")"
	if _, err := c.db.ExecContext(context.Background(), ddl); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if _, err := c.db.ExecContext(context.Background(), "ALTER TABLE "+catalog+" DROP CONSTRAINT IF EXISTS "+pq.QuoteIdentifier(constraint)); err != nil {
			t.Error(err)
		}
	})
}
func annTestSQLState(t *testing.T, err error, want string) {
	t.Helper()
	var databaseErr *Error
	if !errors.As(err, &databaseErr) || databaseErr.SQLState() != want {
		t.Fatalf("SQL failure state got %v (%T), want %s", err, err, want)
	}
}

func TestANNPhysicalDenseCatalogAndRawOperatorPlan(t *testing.T) {
	c := integrationClient(t)
	for _, kind := range []entity.FieldType{entity.FieldTypeFloatVector, entity.FieldTypeFloat16Vector, entity.FieldTypeBFloat16Vector} {
		for _, metric := range []entity.MetricType{entity.L2, entity.IP, entity.COSINE} {
			for _, route := range []string{"hnsw", "ivf"} {
				t.Run(fmt.Sprintf("%s_%d_%s", route, kind, metric), func(t *testing.T) {
					name := fmt.Sprintf("ann_dense_%s_%d_%s", route, kind, strings.ToLower(string(metric)))
					physical := annTestCreateCollection(t, c, name, kind)
					var definition index.Index = index.NewHNSWIndex(metric, 8, 32)
					execution, method := "HNSW", "hnsw"
					options := map[string]string{"m": "8", "ef_construction": "32"}
					var tuning index.AnnParam = index.NewHNSWAnnParam(128)
					if route == "ivf" {
						definition = index.NewIvfFlatIndex(metric, 4)
						execution, method = "IVF_FLAT", "ivfflat"
						options = map[string]string{"lists": "4"}
						tuning = index.NewIvfAnnParam(4)
					}
					opclass := map[entity.MetricType]string{entity.L2: "vector_l2_ops", entity.IP: "vector_ip_ops", entity.COSINE: "vector_cosine_ops"}[metric]
					annTestCreateIndex(t, c, name, definition)
					actual := annTestAssertCatalog(t, c, name, physical, execution, execution, method, opclass, options)
					description, err := c.DescribeIndex(context.Background(), official.NewDescribeIndexOption(name, "nearest"))
					require.NoError(t, err)
					for key, value := range definition.Params() {
						require.Equal(t, value, description.Index.Params()[key], key)
					}
					_, text, _, _, _ := annTestProbe(kind, metric)
					annTestLoad(t, c, name)
					annTestRawPlan(t, c, name, actual.Name, text, metric, false)
					require.NoError(t, annTestSearch(c, context.Background(), name, kind, metric, tuning))
				})
			}
		}
	}
}
func TestANNPhysicalBinaryIVFCatalogAndRawPlan(t *testing.T) {
	c := integrationClient(t)
	name := "ann_binary_ivf"
	physical := annTestCreateCollection(t, c, name, entity.FieldTypeBinaryVector)
	annTestCreateIndex(t, c, name, index.NewBinIvfFlatIndex(entity.HAMMING, 4))
	actual := annTestAssertCatalog(t, c, name, physical, "BIN_IVF_FLAT", "BIN_IVF_FLAT", "ivfflat", "bit_hamming_ops", map[string]string{"lists": "4"})
	_, text, _, _, _ := annTestProbe(entity.FieldTypeBinaryVector, entity.HAMMING)
	annTestLoad(t, c, name)
	annTestRawPlan(t, c, name, actual.Name, text, entity.HAMMING, true)
	require.NoError(t, annTestSearch(c, context.Background(), name, entity.FieldTypeBinaryVector, entity.HAMMING, index.NewIvfAnnParam(4)))
}
func TestANNPhysicalAutoMapping(t *testing.T) {
	c := integrationClient(t)
	for _, kind := range []entity.FieldType{entity.FieldTypeFloatVector, entity.FieldTypeFloat16Vector, entity.FieldTypeBFloat16Vector, entity.FieldTypeBinaryVector} {
		t.Run(strconv.Itoa(int(kind)), func(t *testing.T) {
			name := fmt.Sprintf("ann_auto_%d", kind)
			physical := annTestCreateCollection(t, c, name, kind)
			metric := entity.L2
			execution, method, opclass := "HNSW", "hnsw", "vector_l2_ops"
			options := map[string]string{"m": "16", "ef_construction": "128"}
			var tuning index.AnnParam = index.NewHNSWAnnParam(128)
			if kind == entity.FieldTypeBinaryVector {
				metric = entity.HAMMING
				execution, method, opclass = "BIN_IVF_FLAT", "ivfflat", "bit_hamming_ops"
				options = map[string]string{"lists": "100"}
				tuning = index.NewIvfAnnParam(100)
			}
			annTestCreateIndex(t, c, name, index.NewAutoIndex(metric))
			annTestAssertCatalog(t, c, name, physical, "AUTOINDEX", execution, method, opclass, options)
			annTestLoad(t, c, name)
			require.NoError(t, annTestSearch(c, context.Background(), name, kind, metric, tuning))
		})
	}
}
func TestANNCreateRejectsChangedVectorDimension(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	const name = "ann_dimension_drift"
	physical := annTestCreateCollection(t, c, name, entity.FieldTypeFloatVector)
	require.NoError(t, c.TruncateCollection(ctx, NewTruncateCollectionOption(name)))
	alter := "ALTER TABLE " + c.relation(physical) + " ALTER COLUMN f102 TYPE vector"
	_, err := c.db.ExecContext(ctx, alter+"(4)")
	require.NoError(t, err)
	_, err = c.CreateIndex(ctx, official.NewCreateIndexOption(name, "vector", index.NewHNSWIndex(entity.L2, 8, 32)))
	_, restoreErr := c.db.ExecContext(ctx, alter+"(3)")
	require.NoError(t, restoreErr)
	require.ErrorIs(t, err, ErrConflict)
	require.Zero(t, annTestPhysicalCount(t, c, physical))
}

func TestANNPhysicalMetadataFailureRollsBackCreate(t *testing.T) {
	c := integrationClient(t)
	name := "ann_create_rollback"
	physical := annTestCreateCollection(t, c, name, entity.FieldTypeFloatVector)
	var before string
	require.NoError(t, c.db.QueryRowContext(context.Background(), "SELECT indexes FROM "+c.relation(catalogName)+" WHERE name=$1", name).Scan(&before))
	annTestMetadataGuard(t, c, name, before)
	_, err := c.CreateIndex(context.Background(), official.NewCreateIndexOption(name, "vector", index.NewHNSWIndex(entity.L2, 8, 32)).WithIndexName("nearest"))
	annTestSQLState(t, err, "23514")
	var after string
	err = c.db.QueryRowContext(context.Background(), "SELECT indexes FROM "+c.relation(catalogName)+" WHERE name=$1", name).Scan(&after)
	require.NoError(t, err)
	if before != after || annTestPhysicalCount(t, c, physical) != 0 {
		t.Fatal("failed CreateIndex left DDL or metadata", before, after)
	}
}
func TestANNPhysicalDropFailureRollsBackDDL(t *testing.T) {
	c := integrationClient(t)
	name := "ann_drop_rollback"
	physical := annTestCreateCollection(t, c, name, entity.FieldTypeFloatVector)
	annTestCreateIndex(t, c, name, index.NewHNSWIndex(entity.L2, 8, 32))
	meta, before := annTestReadMetadata(t, c, name)
	annTestMetadataGuard(t, c, name, before)
	err := c.DropIndex(context.Background(), official.NewDropIndexOption(name, "nearest"))
	annTestSQLState(t, err, "23514")
	_, after := annTestReadMetadata(t, c, name)
	if after != before || !annTestRelationExists(t, c, meta.Physical) || annTestPhysicalCount(t, c, physical) != 1 {
		t.Fatal("failed DropIndex did not retain DDL and metadata")
	}
	annTestAssertCatalog(t, c, name, physical, "HNSW", "HNSW", "hnsw", "vector_l2_ops", map[string]string{"m": "8", "ef_construction": "32"})
}
func TestANNPhysicalOwnershipMarkerAndRedirectProtectDrop(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "ann_owned_guard"
	physical := annTestCreateCollection(t, c, name, entity.FieldTypeFloatVector)
	annTestCreateIndex(t, c, name, index.NewHNSWIndex(entity.L2, 8, 32))
	meta, before := annTestReadMetadata(t, c, name)
	relation := c.relation(meta.Physical)
	t.Cleanup(func() {
		if annTestRelationExists(t, c, meta.Physical) {
			if _, err := c.db.ExecContext(context.Background(), "COMMENT ON INDEX "+relation+" IS "+pq.QuoteLiteral(physicalIndexMarker(physical, 102))); err != nil {
				t.Error(err)
			}
		}
		if _, err := c.db.ExecContext(context.Background(), "UPDATE "+c.relation(catalogName)+" SET indexes=$1 WHERE name=$2", before, name); err != nil {
			t.Error(err)
		}
	})
	if _, err := c.db.ExecContext(ctx, "COMMENT ON INDEX "+relation+" IS 'external-owner'"); err != nil {
		t.Fatal(err)
	}
	if err := c.DropIndex(ctx, official.NewDropIndexOption(name, "nearest")); !errors.Is(err, ErrConflict) {
		t.Fatal("foreign marker accepted", err)
	}
	if !annTestRelationExists(t, c, meta.Physical) {
		t.Fatal("foreign-marked index deleted")
	}
	if _, err := c.db.ExecContext(ctx, "COMMENT ON INDEX "+relation+" IS "+pq.QuoteLiteral(physicalIndexMarker(physical, 102))); err != nil {
		t.Fatal(err)
	}
	external := "ann_external_label_index"
	if _, err := c.db.ExecContext(ctx, "CREATE INDEX "+pq.QuoteIdentifier(external)+" ON "+c.relation(physical)+` ("f101")`); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if _, err := c.db.ExecContext(context.Background(), "DROP INDEX IF EXISTS "+c.relation(external)); err != nil {
			t.Error(err)
		}
	})
	var definitions map[string]map[string]json.RawMessage
	require.NoError(t, json.Unmarshal([]byte(before), &definitions))
	definitions["102"]["physicalName"], _ = json.Marshal(external)
	tampered, err := json.Marshal(definitions)
	require.NoError(t, err)
	if _, err = c.db.ExecContext(ctx, "UPDATE "+c.relation(catalogName)+" SET indexes=$1 WHERE name=$2", string(tampered), name); err != nil {
		t.Fatal(err)
	}
	if err = c.DropIndex(ctx, official.NewDropIndexOption(name, "nearest")); !errors.Is(err, ErrConflict) {
		t.Fatal("redirect to unmanaged index accepted", err)
	}
	if !annTestRelationExists(t, c, external) || !annTestRelationExists(t, c, meta.Physical) {
		t.Fatal("ownership rejection destroyed an index")
	}
	if _, err = c.db.ExecContext(ctx, "UPDATE "+c.relation(catalogName)+" SET indexes=$1 WHERE name=$2", before, name); err != nil {
		t.Fatal(err)
	}
}
func TestANNPhysicalDropIndexLeavesNoObjects(t *testing.T) {
	c := integrationClient(t)
	name := "ann_drop_clean"
	physical := annTestCreateCollection(t, c, name, entity.FieldTypeFloatVector)
	annTestCreateIndex(t, c, name, index.NewHNSWIndex(entity.L2, 8, 32))
	meta, _ := annTestReadMetadata(t, c, name)
	annTestLoad(t, c, name)
	require.NoError(t, c.ReleaseCollection(context.Background(), official.NewReleaseCollectionOption(name)))
	require.NoError(t, c.DropIndex(context.Background(), official.NewDropIndexOption(name, "nearest")))
	names, err := c.ListIndexes(context.Background(), official.NewListIndexOption(name))
	if err != nil || len(names) != 0 || annTestRelationExists(t, c, meta.Physical) || annTestPhysicalCount(t, c, physical) != 0 {
		t.Fatal("DropIndex residual", names, err)
	}
}

func TestANNPhysicalFieldAndDatabaseDropProtection(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	database := "ann_drop_guard_db"
	newLogicalDatabase(t, c, database)
	require.NoError(t, c.UseDatabase(ctx, NewUseDatabaseOption(database)))
	name := "ann_drop_guard_collection"
	physical := annTestCreateCollection(t, c, name, entity.FieldTypeFloatVector)
	annTestCreateIndex(t, c, name, index.NewHNSWIndex(entity.L2, 8, 32))
	meta, before := annTestReadMetadata(t, c, name)
	if err := c.DropCollectionField(ctx, NewDropCollectionFieldOption(name, "vector")); !errors.Is(err, ErrUnsupported) {
		t.Fatal("vector field drop accepted", err)
	}
	external := c.relation("ann_drop_guard_external")
	if _, err := c.db.ExecContext(ctx, "CREATE INDEX "+pq.QuoteIdentifier("ann_drop_guard_external")+" ON "+c.relation(physical)+` ("f101")`); err != nil {
		t.Fatal(err)
	}
	externalExists := true
	t.Cleanup(func() {
		if externalExists {
			if _, err := c.db.ExecContext(context.Background(), "DROP INDEX "+external); err != nil {
				t.Error(err)
			}
		}
	})
	if err := c.DropCollectionField(ctx, NewDropCollectionFieldOption(name, "label")); !errors.Is(err, ErrConflict) {
		t.Fatal("SQL-dependent field drop accepted", err)
	}
	if err := c.DropDatabase(ctx, NewDropDatabaseOption(database)); !errors.Is(err, ErrConflict) {
		t.Fatal("nonempty logical database drop accepted", err)
	}
	_, after := annTestReadMetadata(t, c, name)
	if before != after || !annTestRelationExists(t, c, meta.Physical) {
		t.Fatal("rejected drop changed ANN metadata or DDL")
	}
	if _, err := c.db.ExecContext(ctx, "DROP INDEX "+external); err != nil {
		t.Fatal(err)
	}
	externalExists = false
	require.NoError(t, c.DropCollection(ctx, NewDropCollectionOption(name)))
	if annTestRelationExists(t, c, meta.Physical) || annTestRelationExists(t, c, physical) {
		t.Fatal("collection drop retained ANN objects")
	}
	require.NoError(t, c.UseDatabase(ctx, NewUseDatabaseOption("default")))
	require.NoError(t, c.DropDatabase(ctx, NewDropDatabaseOption(database)))
}

func TestANNPhysicalSearchRejectsTamperedExecutionRoute(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "ann_route_tamper"
	physical := annTestCreateCollection(t, c, name, entity.FieldTypeFloatVector)
	annTestCreateIndex(t, c, name, index.NewHNSWIndex(entity.L2, 8, 32))
	meta, original := annTestReadMetadata(t, c, name)
	annTestLoad(t, c, name)
	for _, route := range []string{"FLAT", "UNKNOWN_ANN_ROUTE"} {
		t.Run(route, func(t *testing.T) {
			var definitions map[string]map[string]json.RawMessage
			require.NoError(t, json.Unmarshal([]byte(original), &definitions))
			encoded, err := json.Marshal(route)
			require.NoError(t, err)
			// Change only Type. Keep the original Physical, Execution and
			// BuildParams so an ANN definition cannot become an implicit FLAT.
			definitions["102"]["indexType"] = encoded
			tampered, err := json.Marshal(definitions)
			require.NoError(t, err)
			t.Cleanup(func() {
				if _, err := c.db.ExecContext(context.Background(), "UPDATE "+c.relation(catalogName)+" SET indexes=$1 WHERE name=$2", original, name); err != nil {
					t.Error(err)
				}
			})
			if _, err = c.db.ExecContext(ctx, "UPDATE "+c.relation(catalogName)+" SET indexes=$1 WHERE name=$2", string(tampered), name); err != nil {
				t.Fatal(err)
			}
			// Omit AnnParam: nonempty parameters would reject the fallback
			// for a separate reason and conceal the metadata route bypass.
			if err = annTestSearch(c, ctx, name, entity.FieldTypeFloatVector, entity.L2, nil); !errors.Is(err, ErrConflict) {
				t.Errorf("tampered ANN route %q did not return ErrConflict: %v", route, err)
			}
			if !annTestRelationExists(t, c, meta.Physical) || annTestPhysicalCount(t, c, physical) != 1 {
				t.Fatal("Search changed the physical index while rejecting its route")
			}
		})
	}
}

func TestANNPhysicalCreateLockDeadlineLeavesNoObjects(t *testing.T) {
	c := integrationClient(t)
	name := "ann_lock_cancel"
	physical := annTestCreateCollection(t, c, name, entity.FieldTypeFloatVector)
	ctx := context.Background()
	var before string
	require.NoError(t, c.db.QueryRowContext(ctx, "SELECT indexes FROM "+c.relation(catalogName)+" WHERE name=$1", name).Scan(&before))
	blocker, err := c.db.BeginTx(ctx, nil)
	require.NoError(t, err)
	defer blocker.Rollback()
	if _, err = blocker.ExecContext(ctx, "LOCK TABLE "+c.relation(physical)+" IN ACCESS EXCLUSIVE MODE"); err != nil {
		t.Fatal(err)
	}
	deadline, cancel := context.WithTimeout(ctx, 150*time.Millisecond)
	defer cancel()
	_, err = c.CreateIndex(deadline, NewCreateIndexOption(name, "vector", index.NewHNSWIndex(entity.L2, 8, 32)).WithIndexName("nearest"))
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatal("blocked CreateIndex did not honor deadline", err)
	}
	err = blocker.Rollback()
	require.NoError(t, err)
	var after string
	err = c.db.QueryRowContext(ctx, "SELECT indexes FROM "+c.relation(catalogName)+" WHERE name=$1", name).Scan(&after)
	require.NoError(t, err)
	if before != after || annTestPhysicalCount(t, c, physical) != 0 {
		t.Fatal("canceled CreateIndex retained DDL or metadata", before, after)
	}
}

type annTestSession struct {
	PID       int
	HNSW, IVF string
}

func annTestSessionOn(ctx context.Context, connection *sql.Conn) (annTestSession, error) {
	var value annTestSession
	err := connection.QueryRowContext(ctx, `SELECT pg_backend_pid(),current_setting('hnsw_ef_search'),current_setting('ivfflat_probes')`).Scan(&value.PID, &value.HNSW, &value.IVF)
	return value, err
}
func annTestSessions(t *testing.T, c *Client, count int) []annTestSession {
	t.Helper()
	ctx := context.Background()
	connections := make([]*sql.Conn, 0, count)
	defer func() {
		for _, connection := range connections {
			if err := connection.Close(); err != nil {
				t.Error(err)
			}
		}
	}()
	result := make([]annTestSession, 0, count)
	for i := 0; i < count; i++ {
		connection, err := c.db.Conn(ctx)
		require.NoError(t, err)
		connections = append(connections, connection)
		session, err := annTestSessionOn(ctx, connection)
		require.NoError(t, err)
		result = append(result, session)
	}
	sort.Slice(result, func(i, j int) bool { return result[i].PID < result[j].PID })
	return result
}
func annTestAssertSessions(t *testing.T, c *Client, before []annTestSession) {
	t.Helper()
	after := annTestSessions(t, c, len(before))
	if !reflect.DeepEqual(before, after) {
		t.Fatalf("session identity or GUC leaked: before=%+v after=%+v", before, after)
	}
}

func TestANNPhysicalSearchSettingsRestoreSuccessAndSQLFailure(t *testing.T) {
	c := integrationClient(t)
	c.db.SetMaxOpenConns(1)
	c.db.SetMaxIdleConns(1)
	ctx := context.Background()
	name := "ann_guc_single"
	physical := annTestCreateCollection(t, c, name, entity.FieldTypeFloatVector)
	annTestCreateIndex(t, c, name, index.NewHNSWIndex(entity.L2, 8, 32))
	annTestLoad(t, c, name)
	before := annTestSessions(t, c, 1)
	ef := 77
	if before[0].HNSW == strconv.Itoa(ef) {
		ef = 78
	}
	require.NoError(t, annTestSearch(c, ctx, name, entity.FieldTypeFloatVector, entity.L2, index.NewHNSWAnnParam(ef)))
	annTestAssertSessions(t, c, before)
	relation := c.relation(physical)
	broken := false
	t.Cleanup(func() {
		if broken {
			if _, err := c.db.ExecContext(context.Background(), "ALTER TABLE "+relation+` RENAME COLUMN "label_broken" TO "f101"`); err != nil {
				t.Error(err)
			}
		}
	})
	// Keep the indexed vector intact; force a real SQL projection error after SET LOCAL.
	if _, err := c.db.ExecContext(ctx, "ALTER TABLE "+relation+` RENAME COLUMN "f101" TO "label_broken"`); err != nil {
		t.Fatal(err)
	}
	broken = true
	err := annTestSearch(c, ctx, name, entity.FieldTypeFloatVector, entity.L2, index.NewHNSWAnnParam(ef))
	annTestSQLState(t, err, "42703")
	annTestAssertSessions(t, c, before)
	if _, err = c.db.ExecContext(ctx, "ALTER TABLE "+relation+` RENAME COLUMN "label_broken" TO "f101"`); err != nil {
		t.Fatal(err)
	}
	broken = false
	err = annTestSearch(c, ctx, name, entity.FieldTypeFloatVector, entity.L2, index.NewHNSWAnnParam(ef))
	require.NoError(t, err)
	annTestAssertSessions(t, c, before)
}

func TestANNPhysicalConcurrentPoolSettingsIsolation(t *testing.T) {
	c := integrationClient(t)
	ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
	defer cancel()
	hnsw := "ann_guc_parallel_hnsw"
	ivf := "ann_guc_parallel_ivf"
	hp := annTestCreateCollection(t, c, hnsw, entity.FieldTypeFloatVector)
	ip := annTestCreateCollection(t, c, ivf, entity.FieldTypeFloatVector)
	annTestCreateIndex(t, c, hnsw, index.NewHNSWIndex(entity.L2, 8, 32))
	annTestCreateIndex(t, c, ivf, index.NewIvfFlatIndex(entity.L2, 4))
	annTestLoad(t, c, hnsw)
	annTestLoad(t, c, ivf)
	before := annTestSessions(t, c, 2)
	if before[0].PID == before[1].PID {
		t.Fatal("fixture did not reserve two distinct physical sessions")
	}
	// A separate pool holds only data-table locks. Both public Search calls must
	// occupy their own main-pool session before either can execute its vector scan.
	other := integrationClient(t)
	blocker, err := other.db.BeginTx(ctx, nil)
	require.NoError(t, err)
	defer blocker.Rollback()
	if _, err = blocker.ExecContext(ctx, "LOCK TABLE "+c.relation(hp)+", "+c.relation(ip)+" IN ACCESS EXCLUSIVE MODE"); err != nil {
		t.Fatal(err)
	}
	done := make(chan error, 2)
	go func() {
		done <- annTestSearch(c, ctx, hnsw, entity.FieldTypeFloatVector, entity.L2, index.NewHNSWAnnParam(77))
	}()
	go func() {
		done <- annTestSearch(c, ctx, ivf, entity.FieldTypeFloatVector, entity.L2, index.NewIvfAnnParam(4))
	}()
	reached := false
	deadline := time.NewTimer(10 * time.Second)
	ticker := time.NewTicker(10 * time.Millisecond)
wait:
	for {
		select {
		case <-ticker.C:
			if c.Stats().InUse == 2 {
				reached = true
				break wait
			}
		case err = <-done:
			t.Errorf("Search returned while fixture still held its data lock: %v", err)
			break wait
		case <-deadline.C:
			break wait
		case <-ctx.Done():
			break wait
		}
	}
	ticker.Stop()
	deadline.Stop()
	err = blocker.Rollback()
	require.NoError(t, err)
	if !reached {
		cancel()
		t.Fatal("both Search calls never concurrently occupied the two pooled sessions")
	}
	for i := 0; i < 2; i++ {
		err = <-done
		require.NoError(t, err)
	}
	annTestAssertSessions(t, c, before)
}

func TestANNPhysicalUnsupportedParamsDoNotCommit(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	name := "ann_strict_search"
	physical := annTestCreateCollection(t, c, name, entity.FieldTypeFloatVector)
	annTestCreateIndex(t, c, name, index.NewHNSWIndex(entity.L2, 8, 32))
	annTestLoad(t, c, name)
	_, before := annTestReadMetadata(t, c, name)
	for _, key := range []string{"M", "efConstruction"} {
		t.Run(key, func(t *testing.T) {
			params := index.NewCustomAnnParam()
			params.WithExtraParam(key, 16)
			if err := annTestSearch(c, ctx, name, entity.FieldTypeFloatVector, entity.L2, params); !errors.Is(err, ErrUnsupported) {
				t.Fatal("build-only search parameter was ignored", key, err)
			}
		})
	}
	_, after := annTestReadMetadata(t, c, name)
	if before != after || annTestPhysicalCount(t, c, physical) != 1 {
		t.Fatal("unsupported Search changed stored index")
	}
	sparse := "ann_strict_sparse_auto"
	schema := entity.NewSchema().WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).WithField(entity.NewField().WithName("vector").WithDataType(entity.FieldTypeSparseVector).WithDim(3))
	require.NoError(t, c.CreateCollection(ctx, NewCreateCollectionOption(sparse, schema)))
	t.Cleanup(func() {
		if err := c.DropCollection(context.Background(), NewDropCollectionOption(sparse)); err != nil {
			t.Error(err)
		}
	})
	definition := index.WithExtraIndexParams(index.NewAutoIndex(entity.IP), map[string]string{"drop_ratio_build": "0.25"})
	if _, err := c.CreateIndex(ctx, NewCreateIndexOption(sparse, "vector", definition).WithIndexName("nearest")); !errors.Is(err, ErrUnsupported) {
		t.Fatal("nonzero sparse AUTO build ratio was ignored", err)
	}
	definitions, err := c.ListIndexes(ctx, NewListIndexOption(sparse))
	if err != nil || len(definitions) != 0 {
		t.Fatal("rejected sparse AUTO left metadata", definitions, err)
	}
}

func TestFloat16HNSWExpression(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	for _, dim := range []int{2000, 2001, 4000} {
		for _, metric := range []entity.MetricType{entity.L2, entity.IP, entity.COSINE} {
			name := fmt.Sprintf("half_%d_%s", dim, metric)
			t.Run(name, func(t *testing.T) {
				schema := entity.NewSchema().WithName(name).
					WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).
					WithField(entity.NewField().WithName("vector").WithDataType(entity.FieldTypeFloat16Vector).WithDim(int64(dim)))
				require.NoError(t, c.CreateCollection(ctx, official.NewCreateCollectionOption(name, schema)))
				cleanupSQLCollection(t, c, name, 60*time.Second)
				x, y := make(entity.FloatVector, dim), make(entity.FloatVector, dim)
				x[0], y[1] = 1, 1
				q := x.ToFloat16Vector()
				_, err := c.Insert(ctx, official.NewColumnBasedInsertOption(name, column.NewColumnInt64("id", []int64{7, 9}), column.NewColumnFloat16Vector("vector", dim, [][]byte{q, y.ToFloat16Vector()})))
				require.NoError(t, err)
				annTestCreateIndex(t, c, name, index.NewHNSWIndex(metric, 16, 64))
				annTestLoad(t, c, name)
				hits, err := c.Search(ctx, official.NewSearchOption(name, 1, []entity.Vector{q}).WithANNSField("vector"))
				require.NoError(t, err)
				require.Len(t, hits, 1)
				id, err := hits[0].IDs.GetAsInt64(0)
				require.NoError(t, err)
				require.Equal(t, int64(7), id)
			})
		}
	}
}

func TestDropCollectionWithMissingANNIndex(t *testing.T) {
	ctx := context.Background()
	c := integrationClient(t)
	const name = "missing_ann_cleanup"
	annTestCreateCollection(t, c, name, entity.FieldTypeFloatVector)
	annTestCreateIndex(t, c, name, index.NewHNSWIndex(entity.L2, 16, 64))
	meta, _ := annTestReadMetadata(t, c, name)
	relation := c.relation(meta.Physical)
	_, err := c.db.ExecContext(ctx, "DROP INDEX "+relation)
	require.NoError(t, err)
	_, err = c.db.ExecContext(ctx, "CREATE TABLE "+relation+" (sentinel integer)")
	require.NoError(t, err)
	require.ErrorIs(t, c.DropCollection(ctx, NewDropCollectionOption(name)), ErrConflict)
	_, err = c.db.ExecContext(ctx, "DROP TABLE "+relation+" RESTRICT")
	require.NoError(t, err)
	require.NoError(t, c.DropCollection(ctx, NewDropCollectionOption(name)))
}
