//go:build interop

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
	"bufio"
	"context"
	"fmt"
	"io"
	"net/url"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/index"
	"github.com/stretchr/testify/require"
)

// TestInterop retains the writer pool between commands from the paired runner.
func TestInterop(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()
	open := func(role string) *Client {
		u := url.URL{Scheme: "postgres", Host: os.Getenv("INTEROP_HOST"), Path: "/" + os.Getenv("INTEROP_DB"), RawQuery: "sslmode=disable", User: url.UserPassword("milvus_"+role, os.Getenv("INTEROP_"+role))}
		c, err := New(ctx, &ClientConfig{DSN: u.String(), Schema: os.Getenv("INTEROP_ROOT"), MaxOpenConns: 1})
		require.NoError(t, err)
		t.Cleanup(func() { require.NoError(t, c.Close(context.Background())) })
		return c
	}
	c := open("writer")
	input := bufio.NewScanner(os.Stdin)
	for input.Scan() {
		cmd := input.Text()
		switch cmd {
		case "create":
			require.NoError(t, c.CreateDatabase(ctx, NewCreateDatabaseOption("bridge")))
			require.NoError(t, c.UseDatabase(ctx, NewUseDatabaseOption("bridge")))
			interopCreate(t, ctx, c, "docs")
			interopCreate(t, ctx, c, "plain")
			interopCreateVectors(t, ctx, c)
			require.NoError(t, c.CreateAlias(ctx, NewCreateAliasOption("docs", "articles")))
			interopMutate(t, ctx, c, 1)
		case "binary-limit":
			const dim = maxBinaryVectorDimension
			schema := entity.NewSchema().WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).
				WithField(entity.NewField().WithName("v").WithDataType(entity.FieldTypeBinaryVector).WithDim(dim))
			require.NoError(t, c.CreateCollection(ctx, NewCreateCollectionOption("wide_bits", schema)))
			task, err := c.CreateIndex(ctx, NewCreateIndexOption("wide_bits", "v", index.NewBinFlatIndex(entity.HAMMING)))
			require.NoError(t, err)
			require.NoError(t, task.Await(ctx))
			data := make([]byte, dim/8)
			data[len(data)-1] = 129
			_, err = c.Insert(ctx, NewColumnBasedInsertOption("wide_bits", column.NewColumnInt64("id", []int64{1}), column.NewColumnBinaryVector("v", dim, [][]byte{data})))
			require.NoError(t, err)
			load, err := c.LoadCollection(ctx, NewLoadCollectionOption("wide_bits"))
			require.NoError(t, err)
			require.NoError(t, load.Await(ctx))
		case "join":
			require.NoError(t, c.UseDatabase(ctx, NewUseDatabaseOption("bridge")))
		case "read":
			interopRead(t, ctx, c)
			reader := open("reader")
			require.NoError(t, reader.UseDatabase(ctx, NewUseDatabaseOption("bridge")))
			interopRead(t, ctx, reader)
		case "cursor":
			interopCursor(t, ctx, c, input)
		case "mutate":
			interopMutate(t, ctx, c, 4)
			_, err := c.Upsert(ctx, NewColumnBasedInsertOption("vectors", column.NewColumnInt64("id", []int64{1}), column.NewColumnVarChar("label", []string{"updated"})).WithPartialUpdate(true))
			require.NoError(t, err)
		case "plain", "docs":
			_, err := c.Insert(ctx, interopRow(cmd, 10, "golang", 0))
			require.NoError(t, err)
		case "verify":
			interopCheckVectors(t, ctx, c, "updated")
			for _, name := range []string{"plain", "docs"} {
				rows, err := c.Query(ctx, NewQueryOption(name).WithFilter("id >= 10").WithOutputFields("id", "body"))
				require.NoError(t, err)
				require.Equal(t, []int64{10, 11}, rows.GetColumn("id").(*column.ColumnInt64).Data())
				require.Equal(t, []string{"golang", "java"}, rows.GetColumn("body").(*column.ColumnVarChar).Data())
			}
			rows, err := c.Query(ctx, NewQueryOption("articles").WithOutputFields("id"))
			require.NoError(t, err)
			require.Equal(t, []int64{1, 2, 4, 5, 10, 11}, rows.GetColumn("id").(*column.ColumnInt64).Data())
		case "clean":
			require.NoError(t, c.DropCollection(ctx, NewDropCollectionOption("vectors")))
			require.NoError(t, c.DropAlias(ctx, NewDropAliasOption("articles")))
			for _, name := range []string{"plain", "docs"} {
				require.NoError(t, c.DropCollection(ctx, NewDropCollectionOption(name)))
			}
			require.NoError(t, c.UseDatabase(ctx, NewUseDatabaseOption("default")))
			require.NoError(t, c.DropDatabase(ctx, NewDropDatabaseOption("bridge")))
		default:
			t.Fatalf("unexpected command %q", cmd)
		}
		fmt.Println("PASS", cmd)
	}
	require.NoError(t, input.Err())
}

func interopCreate(t *testing.T, ctx context.Context, c *Client, name string) {
	body := entity.NewField().WithName("body").WithDataType(entity.FieldTypeVarChar).WithMaxLength(256)
	if name == "docs" {
		body.WithEnableAnalyzer(true)
	}
	schema := entity.NewSchema().WithName(name).
		WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).
		WithField(body).
		WithField(entity.NewField().WithName("dense").WithDataType(entity.FieldTypeFloatVector).WithDim(2))
	if name == "docs" {
		schema.WithField(entity.NewField().WithName("words").WithDataType(entity.FieldTypeSparseVector)).
			WithFunction(entity.NewFunction().WithName("text_fn").WithType(entity.FunctionTypeBM25).WithInputFields("body").WithOutputFields("words"))
	}
	require.NoError(t, c.CreateCollection(ctx, NewCreateCollectionOption(name, schema)))
	added := entity.NewField().WithName("extra").WithDataType(entity.FieldTypeInt64).WithDefaultValueLong(7)
	require.NoError(t, c.AddCollectionField(ctx, NewAddCollectionFieldOption(name, added)))
	require.NoError(t, c.DropCollectionField(ctx, NewDropCollectionFieldOption(name, "extra")))
	require.NoError(t, c.CreatePartition(ctx, NewCreatePartitionOption(name, "archive")))
	for _, n := range []int{63, 64} {
		require.NoError(t, c.CreatePartition(ctx, NewCreatePartitionOption(name, strings.Repeat("p", n))))
	}
	task, err := c.CreateIndex(ctx, NewCreateIndexOption(name, "dense", index.NewHNSWIndex(entity.L2, 8, 32)).WithIndexName("idx_dense"))
	require.NoError(t, err)
	require.NoError(t, task.Await(ctx))
	if name == "docs" {
		task, err = c.CreateIndex(ctx, NewCreateIndexOption(name, "words", index.NewSparseInvertedIndex(entity.BM25, 0)).WithIndexName("idx_text"))
		require.NoError(t, err)
		require.NoError(t, task.Await(ctx))
	}
	load, err := c.LoadCollection(ctx, NewLoadCollectionOption(name))
	require.NoError(t, err)
	require.NoError(t, load.Await(ctx))
}

func interopRow(name string, id int64, body string, x float32) interface {
	InsertOption
	UpsertOption
} {
	return NewColumnBasedInsertOption(name, column.NewColumnInt64("id", []int64{id}), column.NewColumnVarChar("body", []string{body}), column.NewColumnFloatVector("dense", 2, [][]float32{{x, 1 - x}})).WithPartition("archive")
}

func interopMutate(t *testing.T, ctx context.Context, c *Client, id int64) {
	for i := id; i < id+3; i++ {
		_, err := c.Insert(ctx, interopRow("docs", i, "other", 0))
		require.NoError(t, err)
	}
	_, err := c.Upsert(ctx, interopRow("docs", id, "database", 1))
	require.NoError(t, err)
	_, err = c.Delete(ctx, NewDeleteOption("docs").WithExpr(fmt.Sprintf("id == %d", id+2)))
	require.NoError(t, err)
}

func interopCursor(t *testing.T, ctx context.Context, c *Client, input *bufio.Scanner) {
	q, err := c.QueryIterator(ctx, NewQueryIteratorOption("articles").WithBatchSize(1).WithIteratorLimit(Unlimited).WithOutputFields("id"))
	require.NoError(t, err)
	defer q.(ClosableIterator).Close()
	for _, id := range []int64{1, 2} {
		page, err := q.Next(ctx)
		require.NoError(t, err)
		require.Equal(t, []int64{id}, page.GetColumn("id").(*column.ColumnInt64).Data())
		if id == 1 {
			fmt.Println("READY cursor")
			require.True(t, input.Scan())
			require.Equal(t, "resume", input.Text())
		}
	}
	_, err = q.Next(ctx)
	require.ErrorIs(t, err, io.EOF)
}

func interopCreateVectors(t *testing.T, ctx context.Context, c *Client) {
	t.Helper()
	schema := entity.NewSchema().WithName("vectors").
		WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).
		WithField(entity.NewField().WithName("label").WithDataType(entity.FieldTypeVarChar).WithMaxLength(32)).
		WithField(entity.NewField().WithName("weights").WithDataType(entity.FieldTypeSparseVector)).
		WithField(entity.NewField().WithName("half").WithDataType(entity.FieldTypeFloat16Vector).WithDim(2001))
	require.NoError(t, c.CreateCollection(ctx, NewCreateCollectionOption("vectors", schema)))
	weights, err := entity.NewSliceSparseEmbedding([]uint32{0, 7}, []float32{0, 2})
	require.NoError(t, err)
	_, err = c.Insert(ctx, NewColumnBasedInsertOption("vectors", column.NewColumnInt64("id", []int64{1}),
		column.NewColumnVarChar("label", []string{"original"}), column.NewColumnSparseVectors("weights", []entity.SparseEmbedding{weights}),
		column.NewColumnFloat16Vector("half", 2001, [][]byte{make([]byte, 4002)})))
	require.NoError(t, err)
	task, err := c.CreateIndex(ctx, NewCreateIndexOption("vectors", "weights", index.NewSparseInvertedIndex(entity.IP, 0)).WithIndexName("weight_idx"))
	require.NoError(t, err)
	require.NoError(t, task.Await(ctx))
	task, err = c.CreateIndex(ctx, NewCreateIndexOption("vectors", "half", index.NewHNSWIndex(entity.L2, 16, 64)).WithIndexName("half_idx"))
	require.NoError(t, err)
	require.NoError(t, task.Await(ctx))
	load, err := c.LoadCollection(ctx, NewLoadCollectionOption("vectors"))
	require.NoError(t, err)
	require.NoError(t, load.Await(ctx))
}

func interopCheckVectors(t *testing.T, ctx context.Context, c *Client, label string) {
	t.Helper()
	row, err := c.Get(ctx, NewQueryOption("vectors").WithIDs(column.NewColumnInt64("id", []int64{1})).WithOutputFields("label", "weights"))
	require.NoError(t, err)
	require.Equal(t, []string{label}, row.GetColumn("label").(*column.ColumnVarChar).Data())
	value, err := row.GetColumn("weights").Get(0)
	require.NoError(t, err)
	weights := value.(entity.SparseEmbedding)
	require.Equal(t, 2, weights.Len())
	for i, key := range []uint32{0, 7} {
		pos, w, ok := weights.Get(i)
		require.True(t, ok)
		require.Equal(t, key, pos)
		require.Equal(t, float32(2*i), w)
	}
	hits, err := c.Search(ctx, NewSearchOption("vectors", 1, []entity.Vector{make(entity.FloatVector, 2001).ToFloat16Vector()}).WithANNSField("half"))
	require.NoError(t, err)
	require.Equal(t, []int64{1}, hits[0].IDs.(*column.ColumnInt64).Data())
	require.Equal(t, []float32{0}, hits[0].Scores)
}

func interopRead(t *testing.T, ctx context.Context, c *Client) {
	interopCheckVectors(t, ctx, c, "original")
	const name = "articles"
	meta, err := c.DescribeCollection(ctx, NewDescribeCollectionOption(name))
	require.NoError(t, err)
	fmt.Println("ID", meta.ID)
	get, err := c.Get(ctx, NewQueryOption(name).WithIDs(column.NewColumnInt64("id", []int64{1, 3})).WithOutputFields("body"))
	require.NoError(t, err)
	require.Equal(t, []string{"database"}, get.GetColumn("body").(*column.ColumnVarChar).Data())
	rows, err := c.Query(ctx, NewQueryOption(name).WithPartitions("archive").WithOutputFields("id"))
	require.NoError(t, err)
	require.Equal(t, []int64{1, 2}, rows.GetColumn("id").(*column.ColumnInt64).Data())
	v := entity.FloatVector{1, 0}
	txt := entity.Text("database")
	dense, err := c.Search(ctx, NewSearchOption(name, 2, []entity.Vector{v}).WithANNSField("dense"))
	require.NoError(t, err)
	require.Equal(t, []int64{1, 2}, dense[0].IDs.(*column.ColumnInt64).Data())
	require.Equal(t, []float32{0, 2}, dense[0].Scores)
	bm, err := c.Search(ctx, NewSearchOption(name, 2, []entity.Vector{txt}).WithANNSField("words"))
	require.NoError(t, err)
	require.Equal(t, []int64{1}, bm[0].IDs.(*column.ColumnInt64).Data())
	require.Positive(t, bm[0].Scores[0])
	hybrid, err := c.HybridSearch(ctx, NewHybridSearchOption(name, 2, NewAnnRequest("dense", 2, v), NewAnnRequest("words", 2, txt)).WithReranker(NewRRFReranker()))
	require.NoError(t, err)
	require.Equal(t, []int64{1, 2}, hybrid[0].IDs.(*column.ColumnInt64).Data())
	require.InDelta(t, 2.0/61, hybrid[0].Scores[0], 1e-6)
	q, err := c.QueryIterator(ctx, NewQueryIteratorOption(name).WithBatchSize(1).WithIteratorLimit(2).WithOutputFields("id"))
	require.NoError(t, err)
	defer q.(ClosableIterator).Close()
	s, err := c.SearchIterator(ctx, NewSearchIteratorOption(name, v).WithANNSField("dense").WithBatchSize(1).WithIteratorLimit(2))
	require.NoError(t, err)
	defer s.(ClosableIterator).Close()
	for _, id := range []int64{1, 2} {
		page, err := q.Next(ctx)
		require.NoError(t, err)
		require.Equal(t, []int64{id}, page.GetColumn("id").(*column.ColumnInt64).Data())
		hit, err := s.Next(ctx)
		require.NoError(t, err)
		require.Equal(t, []int64{id}, hit.IDs.(*column.ColumnInt64).Data())
	}
}
