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
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"github.com/stretchr/testify/require"
	"math"
	"reflect"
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

// Public mutation fixtures are independent of the detached corpus tests and
// pure test factories. All temporary references use the same current SQL data;
// they do not assert Milvus flush/IDF timing or general tokenizer equivalence.
type bm25MutationFixture struct {
	c                                   *Client
	name, pk, text, generated, physical string
	auto, extras                        bool
	views                               []string
}

func bm25MutationSchema(name string, auto, extras bool) (*entity.Schema, string, string, string) {
	pk, text, generated := "id", "text", "sparse"
	if auto {
		pk, text, generated = "document_id", "body", "tokens"
	}
	schema := entity.NewSchema().WithName(name).WithAutoID(auto).
		WithField(entity.NewField().WithName(pk).WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true).WithIsAutoID(auto)).
		WithField(entity.NewField().WithName(text).WithDataType(entity.FieldTypeVarChar).WithMaxLength(1024).WithNullable(true).WithEnableAnalyzer(true)).
		WithField(entity.NewField().WithName(generated).WithDataType(entity.FieldTypeSparseVector))
	if extras {
		// These real writable fields follow the generated field in schema order.
		schema.WithField(entity.NewField().WithName("payload").WithDataType(entity.FieldTypeJSON)).
			WithField(entity.NewField().WithName("numbers").WithDataType(entity.FieldTypeArray).WithElementType(entity.FieldTypeInt64).WithMaxCapacity(8))
	}
	function := entity.NewFunction().WithName("text_bm25").WithType(entity.FunctionTypeBM25).WithInputFields(text).WithOutputFields(generated)
	return schema.WithFunction(function), pk, text, generated
}
func bm25MutationNew(t *testing.T, c *Client, auto, extras bool) *bm25MutationFixture {
	t.Helper()
	name := "bm25_mut_" + strconv.FormatInt(time.Now().UnixNano(), 36)
	schema, pk, text, generated := bm25MutationSchema(name, auto, extras)
	require.NoError(t, c.CreateCollection(context.Background(), NewCreateCollectionOption(name, schema)))
	f := &bm25MutationFixture{c: c, name: name, pk: pk, text: text, generated: generated, auto: auto, extras: extras}
	cleanupSQLCollection(t, c, name, 30*time.Second)
	t.Cleanup(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer cancel()
		for i := len(f.views) - 1; i >= 0; i-- {
			if _, err := c.db.ExecContext(ctx, "DROP VIEW IF EXISTS "+c.relation(f.views[i])+" RESTRICT"); err != nil {
				t.Error(err)
			}
		}
	})
	f.physical = collectionPhysicalName(t, c, name)
	return f
}
func (f *bm25MutationFixture) indexAndLoad(t *testing.T) {
	t.Helper()
	ctx := context.Background()
	task, err := f.c.CreateIndex(ctx, NewCreateIndexOption(f.name, f.generated, index.NewSparseInvertedIndex(entity.BM25, 0)).WithIndexName("text_index"))
	require.NoError(t, err)
	err = task.Await(ctx)
	require.NoError(t, err)
	load, err := f.c.LoadCollection(ctx, NewLoadCollectionOption(f.name))
	require.NoError(t, err)
	err = load.Await(ctx)
	require.NoError(t, err)
}
func (f *bm25MutationFixture) insert(t *testing.T, ids []int64, texts []string, partition string) {
	t.Helper()
	option := NewColumnBasedInsertOption(f.name, column.NewColumnInt64(f.pk, ids), column.NewColumnVarChar(f.text, texts))
	if partition != "" {
		option.WithPartition(partition)
	}
	result, err := f.c.Insert(context.Background(), option)
	require.Falsef(t, err != nil || result.InsertCount != int64(len(ids)), "%v %v", result, err)
}
func (f *bm25MutationFixture) record(t *testing.T) *collectionRecord {
	t.Helper()
	var record *collectionRecord
	err := f.c.transaction(context.Background(), "BM25MutationMetadata", true, func(tx *sql.Tx) error {
		var err error
		record, err = f.c.collection(context.Background(), tx, f.name, false)
		return err
	})
	require.NoError(t, err)
	return record
}
func bm25MutationRows(ctx context.Context, q interface {
	QueryContext(context.Context, string, ...any) (*sql.Rows, error)
}, query string, args ...any) ([][]sql.NullString, error) {
	rows, err := q.QueryContext(ctx, query, args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	columns, err := rows.Columns()
	if err != nil {
		return nil, err
	}
	result := [][]sql.NullString{}
	for rows.Next() {
		values := make([]sql.NullString, len(columns))
		targets := make([]any, len(columns))
		for i := range values {
			targets[i] = &values[i]
		}
		if err = rows.Scan(targets...); err != nil {
			return nil, err
		}
		result = append(result, values)
	}
	return result, rows.Err()
}
func (f *bm25MutationFixture) snapshot(t *testing.T) [][][]sql.NullString {
	t.Helper()
	record := f.record(t)
	definition := record.indexes[f.generated]
	projection := `"_og_row_id"::text,"_og_deleted"::text,` + pq.QuoteIdentifier("f100") + `::text,` + pq.QuoteIdentifier("f101") + `::text,"_og_partition"::text`
	if f.extras {
		projection += `,"f103"::text,"f104"::text`
	}
	queries := []string{
		"SELECT " + projection + " FROM " + f.c.relation(f.physical) + ` ORDER BY "_og_row_id"`,
		`SELECT "_og_row_id"::text,"_og_text" FROM ` + f.c.relation(bm25CorpusName(f.physical)) + ` ORDER BY "_og_row_id"`,
		"SELECT indexes,loaded::text FROM " + f.c.relation(catalogName) + " WHERE name=" + pq.QuoteLiteral(f.name),
		`SELECT c.relname,c.oid::text FROM pg_catalog.pg_class c JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace WHERE n.nspname=` + pq.QuoteLiteral(f.c.schema) + " AND c.relname IN (" + pq.QuoteLiteral(f.physical) + "," + pq.QuoteLiteral(bm25CorpusName(f.physical)) + "," + pq.QuoteLiteral(definition.Physical) + ") ORDER BY c.relname",
	}
	if f.auto {
		queries = append(queries, "SELECT last_value::text,is_called::text FROM "+f.c.relation(f.physical+"_auto"))
	}
	result := make([][][]sql.NullString, len(queries))
	for i, query := range queries {
		rows, err := bm25MutationRows(context.Background(), f.c.db, query)
		require.NoError(t, err)
		result[i] = rows
	}
	return result
}

type bm25MutationHit struct {
	id    int64
	score float64
}

func (f *bm25MutationFixture) freshOracle(t *testing.T, queries []string) [][]bm25MutationHit {
	t.Helper()
	result := make([][]bm25MutationHit, len(queries))
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	err := f.c.transaction(ctx, "BM25MutationFreshNativeOracle", false, func(tx *sql.Tx) error {
		source := "bm25_ref_" + strconv.FormatInt(time.Now().UnixNano(), 36)
		reference := f.c.relation(source)
		// Independent native corpus: no SDK corpus builder or validator.
		for _, statement := range []string{
			"SET LOCAL bm25_k1=1.2", "SET LOCAL bm25_b=0.75",
			"SET LOCAL enable_bm25_taat=on", "SET LOCAL enable_bm25_global_idf=off", "SET LOCAL enable_seqscan=off",
			"CREATE TABLE " + reference + ` ("_og_row_id" BIGINT PRIMARY KEY,"_og_text" TEXT NOT NULL)`,
			"INSERT INTO " + reference + ` SELECT "_og_row_id",` + pq.QuoteIdentifier("f101") + "::text FROM " + f.c.relation(f.physical) + ` WHERE NOT "_og_deleted" AND ` + pq.QuoteIdentifier("f101") + " IS NOT NULL",
			"CREATE INDEX " + pq.QuoteIdentifier(source+"_idx") + " ON " + reference + ` USING bm25 ("_og_text")`,
		} {
			if _, err := tx.ExecContext(ctx, statement); err != nil {
				return err
			}
		}
		err := func() error {
			for i, text := range queries {
				query := `WITH candidates AS (SELECT "_og_row_id","_og_text" <&> $1::text AS score FROM ` + reference + ` ORDER BY score DESC LIMIT 50) SELECT source.` + pq.QuoteIdentifier("f100") + `,pg_catalog.encode(pg_catalog.float8send(candidates.score::float8),'hex') FROM candidates JOIN ` + f.c.relation(f.physical) + ` source ON source."_og_row_id"=candidates."_og_row_id" ORDER BY candidates.score DESC,candidates."_og_row_id" DESC`
				rows, err := tx.QueryContext(ctx, query, text)
				if err != nil {
					return err
				}
				seen := map[int64]bool{}
				for rows.Next() {
					var hit bm25MutationHit
					var encoded string
					if err = rows.Scan(&hit.id, &encoded); err != nil {
						_ = rows.Close()
						return err
					}
					data, err := hex.DecodeString(encoded)
					if err != nil || len(data) != 8 {
						_ = rows.Close()
						return fmt.Errorf("native oracle invalid score bytes")
					}
					hit.score = math.Float64frombits(binary.BigEndian.Uint64(data))
					if math.IsNaN(hit.score) || math.IsInf(hit.score, 0) {
						_ = rows.Close()
						return fmt.Errorf("native oracle nonfinite score")
					}
					if hit.score > 0 && !seen[hit.id] {
						result[i] = append(result[i], hit)
						seen[hit.id] = true
					}
				}
				err = rows.Err()
				_ = rows.Close()
				if err != nil {
					return err
				}
			}
			return nil
		}()
		if err != nil {
			return err
		}
		_, err = tx.ExecContext(ctx, "DROP TABLE "+reference+" RESTRICT")
		return err
	})
	require.NoError(t, err)
	return result
}
func (f *bm25MutationFixture) assertCorpusAndSearch(t *testing.T) {
	t.Helper()
	text := pq.QuoteIdentifier("f101")
	source := `SELECT "_og_row_id",` + text + "::text FROM " + f.c.relation(f.physical) + ` WHERE NOT "_og_deleted" AND ` + text + " IS NOT NULL"
	corpus := `SELECT "_og_row_id","_og_text" FROM ` + f.c.relation(bm25CorpusName(f.physical))
	var equal bool
	if err := f.c.db.QueryRowContext(context.Background(), "SELECT NOT EXISTS(("+source+") EXCEPT ("+corpus+")) AND NOT EXISTS(("+corpus+") EXCEPT ("+source+"))").Scan(&equal); err != nil || !equal {
		t.Fatal("public mutation corpus differs from live physical rowid/text", equal, err)
	}
	queries := []string{"database", "transaction", "absent"}
	vectors := make([]entity.Vector, len(queries))
	for i, q := range queries {
		vectors[i] = entity.Text(q)
	}
	actual, err := f.c.Search(context.Background(), NewSearchOption(f.name, 50, vectors).WithANNSField(f.generated).WithOutputFields(f.pk, f.text))
	require.Falsef(t, err != nil || len(actual) != len(queries), "%v %v", actual, err)
	want := f.freshOracle(t, queries)
	for q := range queries {
		if actual[q].Len() != len(want[q]) || actual[q].IDs == nil || actual[q].IDs.Len() != len(want[q]) || len(actual[q].Scores) != len(want[q]) {
			t.Fatal("public/fresh native corpus cardinality", queries[q], actual[q], want[q])
		}
		for i, hit := range want[q] {
			id, err := actual[q].IDs.GetAsInt64(i)
			if err != nil || id != hit.id || math.Abs(float64(actual[q].Scores[i])-hit.score) > 2e-6 {
				t.Fatal("public result differs from current-data fresh native corpus", queries[q], actual[q], want[q], err)
			}
		}
	}
}

func (f *bm25MutationFixture) assertText(t *testing.T, id int64, want *string) {
	t.Helper()
	row, err := f.c.Get(context.Background(), NewQueryOption(f.name).WithIDs(column.NewColumnInt64(f.pk, []int64{id})).WithOutputFields(f.text))
	require.Falsef(t, err != nil || row.Len() != 1, "%v %v", row, err)
	null, err := row.GetColumn(f.text).IsNull(0)
	require.Falsef(t, err != nil || null != (want == nil), "%v %v %v %v", "public text nullness", null, want, err)
	if want != nil {
		value, err := row.GetColumn(f.text).GetAsString(0)
		if err != nil || value != *want {
			t.Fatal("public text value", value, *want, err)
		}
	}
}

func TestBM25SQLPublicInsertFullPartialUpsertDeleteRefresh(t *testing.T) {
	c := integrationClient(t)
	f := bm25MutationNew(t, c, false, false)
	ctx := context.Background()
	f.insert(t, []int64{1, 2, 3}, []string{"database vector search", "database transaction", "unrelated text"}, "")
	f.indexAndLoad(t)
	f.assertCorpusAndSearch(t)
	f.insert(t, []int64{4, 1}, []string{"database supplementary", "database duplicate version"}, "")
	f.assertCorpusAndSearch(t)
	full, err := c.Upsert(ctx, NewColumnBasedInsertOption(f.name, column.NewColumnInt64("id", []int64{1}), column.NewColumnVarChar("text", []string{"transaction full replacement"})))
	require.Falsef(t, err != nil || full.UpsertCount != 1, "%v %v", full, err)
	fullText := "transaction full replacement"
	f.assertText(t, 1, &fullText)
	f.assertCorpusAndSearch(t)
	partial, err := c.Upsert(ctx, NewRowBasedInsertOption(f.name, map[string]any{"id": int64(2), "text": "database partial replacement"}).WithPartialUpdate(true))
	require.Falsef(t, err != nil || partial.UpsertCount != 1, "%v %v", partial, err)
	partialText := "database partial replacement"
	f.assertText(t, 2, &partialText)
	f.assertCorpusAndSearch(t)
	if _, err = c.Upsert(ctx, NewRowBasedInsertOption(f.name, map[string]any{"id": int64(2), "text": nil}).WithPartialUpdate(true)); err != nil {
		t.Fatal(err)
	}
	f.assertText(t, 2, nil)
	f.assertCorpusAndSearch(t)
	if _, err = c.Upsert(ctx, NewRowBasedInsertOption(f.name, map[string]any{"id": int64(2), "text": partialText}).WithPartialUpdate(true)); err != nil {
		t.Fatal(err)
	}
	f.assertText(t, 2, &partialText)
	f.assertCorpusAndSearch(t)
	// An omitted source in a partial update keeps the last text and corpus row.
	if _, err = c.Upsert(ctx, NewColumnBasedInsertOption(f.name, column.NewColumnInt64("id", []int64{2})).WithPartialUpdate(true)); err != nil {
		t.Fatal(err)
	}
	f.assertCorpusAndSearch(t)
	f.assertText(t, 2, &partialText)
	deleted, err := c.Delete(ctx, NewDeleteOption(f.name).WithExpr(`id in [1,4]`))
	require.Falsef(t, err != nil || deleted.DeleteCount != 2, "%v %v", deleted, err)
	f.assertCorpusAndSearch(t)
	remaining, err := c.Query(ctx, NewQueryOption(f.name).WithOutputFields("id"))
	require.Falsef(t, err != nil || remaining.Len() != 2, "%v %v", remaining, err)
	for i, want := range []int64{2, 3} {
		value, err := remaining.GetColumn("id").GetAsInt64(i)
		require.Falsef(t, err != nil || value != want, "%v %v %v %v", "public delete keys", value, want, err)
	}
	var live, retired int
	if err = c.db.QueryRowContext(ctx, "SELECT sum(CASE WHEN NOT \"_og_deleted\" THEN 1 ELSE 0 END),sum(CASE WHEN \"_og_deleted\" THEN 1 ELSE 0 END) FROM "+c.relation(f.physical)).Scan(&live, &retired); err != nil || live != 2 || retired < 4 {
		t.Fatal("retired versions must leave the corpus", live, retired, err)
	}
}
func TestBM25SQLPublicEmptyIndexAndTruncateRefresh(t *testing.T) {
	c := integrationClient(t)
	f := bm25MutationNew(t, c, false, false)
	f.indexAndLoad(t)
	f.assertCorpusAndSearch(t)
	f.insert(t, []int64{1, 2}, []string{"database vector search", "database transaction"}, "")
	f.assertCorpusAndSearch(t)
	require.NoError(t, c.TruncateCollection(context.Background(), NewTruncateCollectionOption(f.name)))
	f.assertCorpusAndSearch(t)
	var physicalRows int
	if err := c.db.QueryRowContext(context.Background(), "SELECT count(*) FROM "+c.relation(f.physical)).Scan(&physicalRows); err != nil || physicalRows != 0 {
		t.Fatal(physicalRows, err)
	}
	f.insert(t, []int64{9}, []string{"database after truncate"}, "")
	f.assertCorpusAndSearch(t)
}
func TestBM25SQLPublicDropPartitionRefresh(t *testing.T) {
	c := integrationClient(t)
	f := bm25MutationNew(t, c, false, false)
	ctx := context.Background()
	require.NoError(t, c.CreatePartition(ctx, NewCreatePartitionOption(f.name, "p1")))
	f.insert(t, []int64{1}, []string{"database default"}, "")
	f.insert(t, []int64{2, 3}, []string{"database partition", "transaction partition"}, "p1")
	f.indexAndLoad(t)
	f.assertCorpusAndSearch(t)
	require.NoError(t, c.ReleasePartitions(ctx, NewReleasePartitionsOptions(f.name, "p1")))
	require.NoError(t, c.DropPartition(ctx, NewDropPartitionOption(f.name, "p1")))
	f.assertCorpusAndSearch(t)
	var removed int
	if err := c.db.QueryRowContext(ctx, "SELECT count(*) FROM "+c.relation(f.physical)+` WHERE "_og_partition"='p1'`).Scan(&removed); err != nil || removed != 0 {
		t.Fatal("dropped partition retained source versions", removed, err)
	}
}

func TestBM25SQLPublicNullableAutoIDGeneratedAndFollowingCasts(t *testing.T) {
	c := integrationClient(t)
	emptyIsNull := bm25EmptyStringIsNull(t, c)
	f := bm25MutationNew(t, c, true, true)
	ctx := context.Background()
	f.indexAndLoad(t)
	body, err := column.NewNullableColumnVarChar(f.text, []string{"", "database transaction"}, []bool{false, true, true})
	require.NoError(t, err)
	numbers := [][]int64{{9007199254740993, -1}, {}, {7}}
	payload := [][]byte{[]byte(`{"tag":"null"}`), []byte(`{"tag":"empty"}`), []byte(`{"tag":"text"}`)}
	inserted, err := c.Insert(ctx, NewColumnBasedInsertOption(f.name, body, column.NewColumnJSONBytes("payload", payload), column.NewColumnInt64Array("numbers", numbers)))
	require.Falsef(t, err != nil || inserted.InsertCount != 3 || inserted.IDs == nil || inserted.IDs.Len() != 3, "%v %v", inserted, err)
	ids := make([]int64, 3)
	for i := range ids {
		ids[i], err = inserted.IDs.GetAsInt64(i)
		require.NoError(t, err)
	}
	rows, err := c.Get(ctx, NewQueryOption(f.name).WithIDs(column.NewColumnInt64(f.pk, ids)).WithOutputFields("*"))
	require.Falsef(t, err != nil || rows.Len() != 3 || rows.GetColumn(f.generated) != nil, "%v %v", rows, err)
	for row, id := range ids {
		one, err := c.Get(ctx, NewQueryOption(f.name).WithIDs(column.NewColumnInt64(f.pk, []int64{id})).WithOutputFields("*"))
		require.Falsef(t, err != nil || one.Len() != 1, "%v %v", one, err)
		null, err := one.GetColumn(f.text).IsNull(0)
		require.Falsef(t, err != nil || null != (row == 0 || (row == 1 && emptyIsNull)), "%v %v %v", row, null, err)
		if row == 1 && !emptyIsNull {
			empty, err := one.GetColumn(f.text).GetAsString(0)
			require.Falsef(t, err != nil || empty != "", "%v %v", empty, err)
		}
		got, err := one.GetColumn("numbers").Get(0)
		values, ok := got.([]int64)
		if err != nil || !ok || len(values) != len(numbers[row]) {
			t.Fatal("array after generated field", got, numbers[row], err)
		}
		for i, value := range values {
			if value != numbers[row][i] {
				t.Fatal("array element after generated field", values, numbers[row])
			}
		}
		value, err := one.GetColumn("payload").Get(0)
		require.NoError(t, err)
		var actual, want map[string]any
		err = json.Unmarshal(value.([]byte), &actual)
		require.NoError(t, err)
		if err = json.Unmarshal(payload[row], &want); err != nil || !reflect.DeepEqual(actual, want) {
			t.Fatal("JSON after generated field", actual, want, err)
		}
	}
	f.assertCorpusAndSearch(t)
	var corpusRows int
	wantCorpusRows := 2
	if emptyIsNull {
		wantCorpusRows = 1
	}
	if err = c.db.QueryRowContext(ctx, "SELECT count(*) FROM "+c.relation(bm25CorpusName(f.physical))).Scan(&corpusRows); err != nil || corpusRows != wantCorpusRows {
		t.Fatal("unexpected corpus row count", corpusRows, wantCorpusRows, err)
	}
	for _, operation := range []string{"Query", "Get"} {
		option := NewQueryOption(f.name).WithIDs(column.NewColumnInt64(f.pk, []int64{ids[2]})).WithOutputFields(f.generated)
		if operation == "Query" {
			_, err = c.Query(ctx, option)
		} else {
			_, err = c.Get(ctx, option)
		}
		require.Falsef(t, !errors.Is(err, ErrUnsupported), "%v %v %v", "explicit generated projection", operation, err)
	}
	embedding, err := entity.NewSliceSparseEmbedding([]uint32{1}, []float32{1})
	require.NoError(t, err)
	nullGenerated, err := column.NewNullableColumnSparseFloatVector(f.generated, nil, []bool{false})
	require.NoError(t, err)
	for _, generated := range []column.Column{nullGenerated, column.NewColumnSparseVectors(f.generated, []entity.SparseEmbedding{embedding})} {
		for _, operation := range []string{"Insert", "Upsert"} {
			before := f.snapshot(t)
			columns := []column.Column{column.NewColumnVarChar(f.text, []string{"database forbidden"}), column.NewColumnJSONBytes("payload", [][]byte{[]byte(`{"bad":true}`)}), column.NewColumnInt64Array("numbers", [][]int64{{99}}), generated}
			if operation == "Insert" {
				_, err = c.Insert(ctx, NewColumnBasedInsertOption(f.name, columns...))
			} else {
				columns = append(columns, column.NewColumnInt64(f.pk, []int64{ids[2]}))
				_, err = c.Upsert(ctx, NewColumnBasedInsertOption(f.name, columns...))
			}
			require.Falsef(t, !errors.Is(err, ErrInvalidArgument), "%v %v %v", "generated value/NULL write accepted", operation, err)
			if after := f.snapshot(t); !reflect.DeepEqual(before, after) {
				t.Fatal("generated write rejection changed source/corpus/metadata", operation, before, after)
			}
		}
	}
	full, err := c.Upsert(ctx, NewRowBasedInsertOption(f.name, map[string]any{f.pk: ids[2], f.text: "database replaced", "payload": map[string]any{"updated": true}, "numbers": []int64{8}}).WithKeepAutoIDPk(true))
	require.Falsef(t, err != nil || full.UpsertCount != 1 || full.IDs == nil || full.IDs.Len() != 1, "%v %v", full, err)
	// Full AutoID Upsert returns a new key in the verified official Go route.
	// Continue with that returned identity; the superseded key must disappear.
	currentID, err := full.IDs.GetAsInt64(0)
	require.NoError(t, err)
	old, err := c.Get(ctx, NewQueryOption(f.name).WithIDs(column.NewColumnInt64(f.pk, []int64{ids[2]})).WithOutputFields(f.pk))
	require.Falsef(t, err != nil || old.Len() != 0, "%v %v %v", "full AutoID Upsert retained the old key", old, err)
	if _, err = c.Upsert(ctx, NewRowBasedInsertOption(f.name, map[string]any{f.pk: currentID, "numbers": []int64{9}}).WithKeepAutoIDPk(true).WithPartialUpdate(true)); err != nil {
		t.Fatal(err)
	}
	f.assertCorpusAndSearch(t)
	last, err := c.Get(ctx, NewQueryOption(f.name).WithIDs(column.NewColumnInt64(f.pk, []int64{currentID})).WithOutputFields("payload", "numbers", f.text))
	require.Falsef(t, err != nil || last.Len() != 1, "%v %v", last, err)
	updatedText := "database replaced"
	f.assertText(t, currentID, &updatedText)
	value, err := last.GetColumn("payload").Get(0)
	require.NoError(t, err)
	var updatedJSON map[string]any
	if err = json.Unmarshal(value.([]byte), &updatedJSON); err != nil || !reflect.DeepEqual(updatedJSON, map[string]any{"updated": true}) {
		t.Fatal(updatedJSON, err)
	}
	got, err := last.GetColumn("numbers").Get(0)
	require.Falsef(t, err != nil || !reflect.DeepEqual(got, []int64{9}), "%v %v", got, err)
}

func TestBM25SQLPublicCorpusViewRollsBackInsertUpsertDelete(t *testing.T) {
	c := integrationClient(t)
	f := bm25MutationNew(t, c, false, false)
	ctx := context.Background()
	f.insert(t, []int64{1, 2}, []string{"database vector search", "database transaction"}, "")
	f.indexAndLoad(t)
	view := f.name + "_guard"
	if _, err := c.db.ExecContext(ctx, "CREATE VIEW "+c.relation(view)+` AS SELECT "_og_row_id","_og_text" FROM `+c.relation(bm25CorpusName(f.physical))); err != nil {
		t.Fatal(err)
	}
	f.views = append(f.views, view)
	for _, operation := range []string{"Insert", "FullUpsert", "PartialUpsert", "Delete", "Truncate"} {
		before := f.snapshot(t)
		var err error
		switch operation {
		case "Insert":
			_, err = c.Insert(ctx, NewRowBasedInsertOption(f.name, map[string]any{"id": int64(3), "text": "database rejected insert"}))
		case "FullUpsert":
			_, err = c.Upsert(ctx, NewRowBasedInsertOption(f.name, map[string]any{"id": int64(1), "text": "database rejected full"}))
		case "PartialUpsert":
			_, err = c.Upsert(ctx, NewRowBasedInsertOption(f.name, map[string]any{"id": int64(1), "text": "database rejected partial"}).WithPartialUpdate(true))
		case "Truncate":
			err = c.TruncateCollection(ctx, NewTruncateCollectionOption(f.name))
		case "Delete":
			_, err = c.Delete(ctx, NewDeleteOption(f.name).WithExpr("id == 1"))
		}
		require.Falsef(t, !errors.Is(err, ErrConflict), "%v %v %v", "external corpus dependency did not reject refresh", operation, err)
		if after := f.snapshot(t); !reflect.DeepEqual(before, after) {
			t.Fatal("failed refresh retained source mutation or changed corpus", operation, before, after)
		}
		var count int
		if err = c.db.QueryRowContext(ctx, "SELECT count(*) FROM "+c.relation(view)).Scan(&count); err != nil || count != 2 {
			t.Fatal("view became invalid", count, err)
		}
		f.assertCorpusAndSearch(t)
	}
}
func TestBM25SQLPublicSourceViewProtectsCorpusAndDropCleanup(t *testing.T) {
	c := integrationClient(t)
	f := bm25MutationNew(t, c, false, false)
	ctx := context.Background()
	f.insert(t, []int64{1, 2}, []string{"database vector search", "database transaction"}, "")
	f.indexAndLoad(t)
	view := f.name + "_source_guard"
	if _, err := c.db.ExecContext(ctx, "CREATE VIEW "+c.relation(view)+` AS SELECT "f100","f101" FROM `+c.relation(f.physical)); err != nil {
		t.Fatal(err)
	}
	f.views = append(f.views, view)
	require.NoError(t, c.ReleaseCollection(ctx, NewReleaseCollectionOption(f.name)))
	before := f.snapshot(t)
	if err := c.DropCollection(ctx, NewDropCollectionOption(f.name)); !errors.Is(err, ErrConflict) {
		t.Fatal(err)
	}
	if after := f.snapshot(t); !reflect.DeepEqual(before, after) {
		t.Fatal("source dependency rejection changed corpus/source/metadata", before, after)
	}
	var rows int
	if err := c.db.QueryRowContext(ctx, "SELECT count(*) FROM "+c.relation(view)).Scan(&rows); err != nil || rows != 2 {
		t.Fatal(rows, err)
	}
	if _, err := c.db.ExecContext(ctx, "DROP VIEW "+c.relation(view)+" RESTRICT"); err != nil {
		t.Fatal(err)
	}
	record := f.record(t)
	definition := record.indexes[f.generated]
	require.NoError(t, c.DropCollection(ctx, NewDropCollectionOption(f.name)))
	exists, err := c.HasCollection(ctx, NewHasCollectionOption(f.name))
	require.Falsef(t, err != nil || exists, "%v %v", exists, err)
	var remaining int
	if err = c.db.QueryRowContext(ctx, `SELECT count(*) FROM pg_catalog.pg_class r JOIN pg_catalog.pg_namespace n ON n.oid=r.relnamespace WHERE n.nspname=$1 AND (r.relname=$2 OR r.relname=$3 OR r.relname=$4 OR r.relname LIKE $5)`, c.schema, f.physical, bm25CorpusName(f.physical), definition.Physical, f.physical+"_%").Scan(&remaining); err != nil || remaining != 0 {
		t.Fatal("source/corpus/index/owned sequence residue", remaining, err)
	}
}

func TestBM25SQLPublicAttachedIndexesArePreflighted(t *testing.T) {
	c := integrationClient(t)
	name := "bm25_attach_" + strconv.FormatInt(time.Now().UnixNano(), 36)
	schema, _, text, generated := bm25MutationSchema(name, true, false)
	before := schemaCatalogSnapshot(t, c)
	err := c.CreateCollection(context.Background(), NewCreateCollectionOption(name, schema).WithIndexOptions(
		NewCreateIndexOption(name, generated, index.NewSparseInvertedIndex(entity.BM25, 0)).WithIndexName("text_index"),
		NewCreateIndexOption(name, text, index.NewHNSWIndex(entity.L2, 16, 64)).WithIndexName("later_invalid_scalar"),
	))
	require.Falsef(t, !errors.Is(err, ErrUnsupported) || !strings.Contains(err.Error(), "ANN field type"), "%v %v", "expected later scalar HNSW rejection before executing attached indexes", err)
	if after := schemaCatalogSnapshot(t, c); !reflect.DeepEqual(before, after) {
		t.Fatal("later attached index failure left table/catalog/partition/sequence/native corpus artifacts", before, after)
	}
}

func bm25EmptyStringIsNull(t *testing.T, c *Client) bool {
	t.Helper()
	var null bool
	require.NoError(t, c.db.QueryRowContext(context.Background(), "SELECT ''::varchar IS NULL").Scan(&null))
	return null
} // Real owned objects, exercised through public operations rather than fake catalog rows.
func TestBM25SQLPublicCorpusOwnershipAndNativeCatalog(t *testing.T) {
	c := integrationClient(t)
	f := bm25MutationNew(t, c, false, false)
	f.insert(t, []int64{1}, []string{"database transaction"}, "")
	f.indexAndLoad(t)
	ctx := context.Background()
	record := f.record(t)
	nativeIndex := record.indexes[f.generated].Physical
	var method, input, opclass string
	require.NoError(t, c.db.QueryRowContext(ctx, `SELECT am.amname,ty.typname,op.opcname FROM pg_catalog.pg_class r JOIN pg_catalog.pg_namespace n ON n.oid=r.relnamespace JOIN pg_catalog.pg_index i ON i.indexrelid=r.oid JOIN pg_catalog.pg_am am ON am.oid=r.relam JOIN pg_catalog.pg_opclass op ON op.oid=i.indclass[0] JOIN pg_catalog.pg_type ty ON ty.oid=op.opcintype WHERE n.nspname=$1 AND r.relname=$2`, c.schema, nativeIndex).Scan(&method, &input, &opclass))
	require.Equal(t, "bm25", method)
	require.Equal(t, "text", input)
	require.Equal(t, "bm25_text_ops", opclass)
	corpus := c.relation(bm25CorpusName(f.physical))
	var marker string
	require.NoError(t, c.db.QueryRowContext(ctx, "SELECT pg_catalog.obj_description($1::regclass,'pg_class')", corpus).Scan(&marker))
	t.Cleanup(func() {
		cleanup, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer cancel()
		if _, err := c.db.ExecContext(cleanup, "COMMENT ON TABLE "+corpus+" IS "+pq.QuoteLiteral(marker)); err != nil {
			t.Error("restore corpus marker", err)
		}
	})
	for _, foreign := range []string{"", "foreign marker"} {
		_, err := c.db.ExecContext(ctx, "COMMENT ON TABLE "+corpus+" IS "+pq.QuoteLiteral(foreign))
		require.NoError(t, err)
		before := f.snapshot(t)
		_, err = c.Insert(ctx, NewRowBasedInsertOption(f.name, map[string]any{"id": int64(2), "text": "database forbidden"}))
		require.ErrorIs(t, err, ErrConflict)
		require.Equal(t, before, f.snapshot(t))
		_, err = c.Search(ctx, NewSearchOption(f.name, 2, []entity.Vector{entity.Text("database")}).WithANNSField(f.generated))
		require.ErrorIs(t, err, ErrConflict)
		_, err = c.db.ExecContext(ctx, "COMMENT ON TABLE "+corpus+" IS "+pq.QuoteLiteral(marker))
		require.NoError(t, err)
	}
	// Replace the expected physical index name with a foreign access method.
	saved := f.name + "_saved"
	renamed, replaced := false, false
	t.Cleanup(func() {
		cleanup, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer cancel()
		if replaced {
			if _, err := c.db.ExecContext(cleanup, "DROP INDEX "+c.relation(nativeIndex)); err != nil {
				t.Error("remove foreign index", err)
			}
		}
		if renamed {
			if _, err := c.db.ExecContext(cleanup, "ALTER INDEX "+c.relation(saved)+" RENAME TO "+pq.QuoteIdentifier(nativeIndex)); err != nil {
				t.Error("restore native index", err)
			}
		}
	})
	_, err := c.db.ExecContext(ctx, "ALTER INDEX "+c.relation(nativeIndex)+" RENAME TO "+pq.QuoteIdentifier(saved))
	require.NoError(t, err)
	renamed = true
	_, err = c.db.ExecContext(ctx, "CREATE INDEX "+pq.QuoteIdentifier(nativeIndex)+" ON "+corpus+` USING btree ("_og_text")`)
	require.NoError(t, err)
	replaced = true
	before := f.snapshot(t)
	_, err = c.Insert(ctx, NewRowBasedInsertOption(f.name, map[string]any{"id": int64(2), "text": "database forbidden"}))
	require.ErrorIs(t, err, ErrConflict)
	require.Equal(t, before, f.snapshot(t))
	require.NoError(t, c.ReleaseCollection(ctx, NewReleaseCollectionOption(f.name)))
	require.ErrorIs(t, c.DropIndex(ctx, official.NewDropIndexOption(f.name, "text_index")), ErrConflict)
	_, err = c.db.ExecContext(ctx, "DROP INDEX "+c.relation(nativeIndex))
	require.NoError(t, err)
	replaced = false
	_, err = c.db.ExecContext(ctx, "ALTER INDEX "+c.relation(saved)+" RENAME TO "+pq.QuoteIdentifier(nativeIndex))
	require.NoError(t, err)
	renamed = false
	load, err := c.LoadCollection(ctx, NewLoadCollectionOption(f.name))
	require.NoError(t, err)
	require.NoError(t, load.Await(ctx))
	f.assertCorpusAndSearch(t)
}

func TestBM25SQLPublicSettingsRestoreOnSuccessAndFailure(t *testing.T) {
	c := integrationClient(t)
	c.db.SetMaxOpenConns(1)
	f := bm25MutationNew(t, c, false, false)
	f.insert(t, []int64{1}, []string{"database transaction"}, "")
	ctx := context.Background()
	read := func() []string {
		var values [6]string
		require.NoError(t, c.db.QueryRowContext(ctx, `SELECT pg_backend_pid()::text,current_setting('bm25_k1'),current_setting('bm25_b'),current_setting('enable_bm25_taat'),current_setting('enable_bm25_global_idf'),current_setting('enable_seqscan')`).Scan(&values[0], &values[1], &values[2], &values[3], &values[4], &values[5]))
		return values[:]
	}
	before := read()
	f.indexAndLoad(t)
	require.Equal(t, before, read())
	f.assertCorpusAndSearch(t)
	require.Equal(t, before, read())
	corpus := c.relation(bm25CorpusName(f.physical))
	damaged := false
	t.Cleanup(func() {
		if !damaged {
			return
		}
		cleanup, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer cancel()
		if _, err := c.db.ExecContext(cleanup, "ALTER TABLE "+corpus+` RENAME COLUMN damaged TO "_og_text"`); err != nil {
			t.Error("restore corpus column", err)
		}
	})
	_, err := c.db.ExecContext(ctx, "ALTER TABLE "+corpus+` RENAME COLUMN "_og_text" TO damaged`)
	require.NoError(t, err)
	damaged = true
	_, err = c.Search(ctx, NewSearchOption(f.name, 2, []entity.Vector{entity.Text("database")}).WithANNSField(f.generated))
	require.Error(t, err)
	require.Equal(t, before, read())
	_, err = c.db.ExecContext(ctx, "ALTER TABLE "+corpus+` RENAME COLUMN damaged TO "_og_text"`)
	require.NoError(t, err)
	damaged = false
	f.assertCorpusAndSearch(t)
}
func TestBM25SQLPublicOccupiedCorpusIsNotAdopted(t *testing.T) {
	c := integrationClient(t)
	f := bm25MutationNew(t, c, false, false)
	ctx := context.Background()
	corpus := c.relation(bm25CorpusName(f.physical))
	var before string
	require.NoError(t, c.db.QueryRowContext(ctx, "SELECT indexes FROM "+c.relation(catalogName)+" WHERE name=$1", f.name).Scan(&before))
	created := false
	t.Cleanup(func() {
		if !created {
			return
		}
		cleanup, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer cancel()
		if _, err := c.db.ExecContext(cleanup, "DROP TABLE "+corpus+" RESTRICT"); err != nil {
			t.Error("remove test-created foreign corpus", err)
		}
	})
	_, err := c.db.ExecContext(ctx, "CREATE TABLE "+corpus+" (sentinel integer)")
	require.NoError(t, err)
	created = true
	_, err = c.db.ExecContext(ctx, "INSERT INTO "+corpus+" VALUES (19)")
	require.NoError(t, err)
	_, err = c.CreateIndex(ctx, NewCreateIndexOption(f.name, f.generated, index.NewSparseInvertedIndex(entity.BM25, 0)))
	require.ErrorIs(t, err, ErrConflict)
	var sentinel int
	require.NoError(t, c.db.QueryRowContext(ctx, "SELECT sentinel FROM "+corpus).Scan(&sentinel))
	require.Equal(t, 19, sentinel)
	var after string
	require.NoError(t, c.db.QueryRowContext(ctx, "SELECT indexes FROM "+c.relation(catalogName)+" WHERE name=$1", f.name).Scan(&after))
	require.Equal(t, before, after)
}
func bm25AttachedIndexStage(t *testing.T, c *Client, f *bm25MutationFixture) (int64, func(context.Context, int64) error) {
	t.Helper()
	var oid int64
	require.NoError(t, c.db.QueryRowContext(context.Background(), "SELECT $1::pg_catalog.regclass::pg_catalog.oid::bigint", c.relation(f.physical)).Scan(&oid))
	prepared, err := prepareIndexRequest(NewCreateIndexOption(f.name, f.generated, index.NewSparseInvertedIndex(entity.BM25, 0)), false)
	require.NoError(t, err)
	return oid, func(ctx context.Context, expectedOID int64) error {
		return c.transaction(ctx, "BM25AttachedIndexStage", false, func(tx *sql.Tx) error {
			record, err := c.createdCollectionForStage(ctx, tx, f.name, f.physical)
			if err != nil {
				return err
			}
			plan, err := resolveCollectionIndex(record, prepared)
			if err != nil {
				return err
			}
			return c.applyCollectionIndex(ctx, tx, record, plan, expectedOID)
		})
	}
}

func TestBM25SQLAttachedIndexStageRejectsChangedSourceOID(t *testing.T) {
	c := integrationClient(t)
	f := bm25MutationNew(t, c, false, false)
	oid, run := bm25AttachedIndexStage(t, c, f)
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	if err := run(ctx, oid+1); !errors.Is(err, ErrConflict) {
		t.Fatal("expected stale source OID to reject index creation", err)
	}
	if names, err := c.ListIndexes(ctx, NewListIndexOption(f.name)); err != nil || len(names) != 0 {
		t.Fatal("OID mismatch registered an index", names, err)
	}
	var occupied bool
	const objects = "SELECT EXISTS(SELECT 1 FROM pg_catalog.pg_class r JOIN pg_catalog.pg_namespace n ON n.oid=r.relnamespace WHERE n.nspname=$1 AND r.relname IN ($2,$3))"
	if err := c.db.QueryRowContext(ctx, objects, c.schema, bm25CorpusName(f.physical), physicalBM25IndexName(f.physical, f.generated)).Scan(&occupied); err != nil || occupied {
		t.Fatal("OID mismatch left BM25 storage", occupied, err)
	}
	require.NoError(t, run(ctx, oid))
	blocker, err := c.db.BeginTx(ctx, nil)
	require.NoError(t, err)
	defer blocker.Rollback()
	if _, err = blocker.ExecContext(ctx, "LOCK TABLE "+c.relation(bm25CorpusName(f.physical))+" IN ACCESS EXCLUSIVE MODE"); err != nil {
		t.Fatal(err)
	}
	call, stop := context.WithTimeout(ctx, 5*time.Second)
	defer stop()
	if err = run(call, oid+1); !errors.Is(err, ErrConflict) {
		t.Fatal("expected stale source OID to reject before locking the corpus", err)
	}
}

// Observe restoration before transaction end: SET LOCAL rollback cannot hide a missing restore.
func TestBM25SQLSettingsGuardRestoresWithinTransaction(t *testing.T) {
	c := integrationClient(t)
	f := bm25MutationNew(t, c, false, false)
	f.insert(t, []int64{1}, []string{"database transaction"}, "")
	f.indexAndLoad(t)
	record := f.record(t)
	_, spec, err := storedBM25Index(record, record.indexes[f.generated])
	require.NoError(t, err)
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	tx, err := c.db.BeginTx(ctx, nil)
	require.NoError(t, err)
	defer tx.Rollback()
	read := func() [5]string {
		var values [5]string
		require.NoError(t, tx.QueryRowContext(ctx, `SELECT current_setting('bm25_k1'),current_setting('bm25_b'),current_setting('enable_bm25_taat'),current_setting('enable_bm25_global_idf'),current_setting('enable_seqscan')`).Scan(&values[0], &values[1], &values[2], &values[3], &values[4]))
		return values
	}
	for _, statement := range []string{"SET LOCAL bm25_k1=2.5", "SET LOCAL bm25_b=0.25", "SET LOCAL enable_bm25_taat=off", "SET LOCAL enable_bm25_global_idf=on", "SET LOCAL enable_seqscan=on"} {
		_, err = tx.ExecContext(ctx, statement)
		require.NoError(t, err)
	}
	prior := read()
	corpus := c.relation(bm25CorpusName(f.physical))
	search := func() error {
		require.Equal(t, [5]string{"1.2", "0.75", "on", "off", "off"}, read())
		var hits int
		err := tx.QueryRowContext(ctx, `SELECT count(*) FROM (SELECT "_og_text" <&> 'database'::text AS score FROM `+corpus+` ORDER BY score DESC LIMIT 10) hits WHERE score > 0`).Scan(&hits)
		require.Equal(t, 1, hits)
		return err
	}
	require.NoError(t, withBM25SettingsTx(ctx, tx, spec, search))
	require.Equal(t, prior, read())
	_, err = tx.ExecContext(ctx, "SAVEPOINT bm25_failure")
	require.NoError(t, err)
	err = withBM25SettingsTx(ctx, tx, spec, func() error {
		require.Equal(t, [5]string{"1.2", "0.75", "on", "off", "off"}, read())
		_, err := tx.ExecContext(ctx, `SELECT missing_bm25_column FROM `+corpus)
		return err
	})
	var cause *pq.Error
	require.ErrorAs(t, err, &cause)
	require.Equal(t, "42703", cause.SQLState())
	// SQL errors abort the transaction; rollback to the caller's savepoint restores it.
	_, err = tx.ExecContext(ctx, "ROLLBACK TO SAVEPOINT bm25_failure")
	require.NoError(t, err)
	require.Equal(t, prior, read())
	require.NoError(t, withBM25SettingsTx(ctx, tx, spec, search))
	require.Equal(t, prior, read())
}

func TestTruncateRejectsReplacedTable(t *testing.T) {
	c := integrationClient(t)
	f := bm25MutationNew(t, c, false, false)
	ctx := context.Background()
	table := c.relation(f.physical)
	_, err := c.db.ExecContext(ctx, "ALTER TABLE "+table+" RENAME TO "+f.physical+"_saved")
	require.NoError(t, err)
	defer func() {
		_, err := c.db.ExecContext(ctx, "ALTER TABLE "+c.relation(f.physical+"_saved")+" RENAME TO "+f.physical)
		require.NoError(t, err)
	}()
	_, err = c.db.ExecContext(ctx, "CREATE TABLE "+table+" (sentinel integer)")
	require.NoError(t, err)
	defer func() {
		_, err := c.db.ExecContext(ctx, "DROP TABLE "+table+" RESTRICT")
		require.NoError(t, err)
	}()
	_, err = c.db.ExecContext(ctx, "INSERT INTO "+table+" VALUES (19)")
	require.NoError(t, err)
	err = c.TruncateCollection(ctx, NewTruncateCollectionOption(f.name))
	require.ErrorIs(t, err, ErrConflict)
	var sentinel int
	require.NoError(t, c.db.QueryRowContext(ctx, "SELECT sentinel FROM "+table).Scan(&sentinel))
	require.Equal(t, 19, sentinel)
}

func TestBM25WriteRechecksCorpusUnderLock(t *testing.T) {
	c := integrationClient(t)
	f := bm25MutationNew(t, c, false, false)
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	tx, err := c.db.BeginTx(ctx, &sql.TxOptions{Isolation: sql.LevelReadCommitted})
	require.NoError(t, err)
	defer tx.Rollback()
	// Simulate a visible corpus with the previous catalog state. Only the
	// locked lookup may decide whether the inconsistency is persistent.
	_, err = tx.ExecContext(ctx, "CREATE TABLE "+c.relation(bm25CorpusName(f.physical))+" (sentinel integer)")
	require.NoError(t, err)
	before, err := c.readCollectionMetadata(ctx, tx, f.name, "", true)
	require.NoError(t, err)
	_, err = c.lockWriteTarget(ctx, tx, "Insert", f.name, before)
	require.ErrorIs(t, err, ErrConflict)
	require.NoError(t, tx.Rollback())

	tx2, err := c.db.BeginTx(ctx, &sql.TxOptions{Isolation: sql.LevelReadCommitted})
	require.NoError(t, err)
	defer tx2.Rollback()
	before, err = c.readCollectionMetadata(ctx, tx2, f.name, "", true)
	require.NoError(t, err)
	require.Empty(t, before.indexes)
	f.indexAndLoad(t)
	for _, op := range []string{"Insert", "Upsert", "Delete"} {
		after, err := c.lockWriteTarget(ctx, tx2, op, f.name, before)
		require.NoError(t, err)
		require.Equal(t, "BM25", after.indexes[f.generated].Execution)
	}
}
