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

package main

import (
	"context"
	"encoding/json"
	"fmt"
	"gitcode.com/opengauss/openGauss-milvus-go-sdk/milvusclient"
	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/index"
	"os"
	"time"
)

type Entity struct {
	ID     int64     `milvus:"name:id"`
	Label  string    `milvus:"name:label"`
	Vector []float32 `milvus:"name:vector"`
}
type observation struct {
	Metric    string
	InsertIDs []int64
	Query     []*Entity
	Search    []*Entity
	Scores    []float32
}

func business(ctx context.Context, client *milvusclient.Client) ([]observation, error) {
	result := []observation{}
	for _, metric := range []entity.MetricType{entity.L2, entity.IP, entity.COSINE} {
		item, err := oneMetric(ctx, client, metric)
		if err != nil {
			return nil, err
		}
		result = append(result, item)
	}
	return result, nil
}
func oneMetric(ctx context.Context, client *milvusclient.Client, metric entity.MetricType) (observation, error) {
	result := observation{Metric: string(metric)}
	name := "go_business_" + string(metric)
	schema := entity.NewSchema().WithName(name).
		WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)).
		WithField(entity.NewField().WithName("label").WithDataType(entity.FieldTypeVarChar).WithMaxLength(64)).
		WithField(entity.NewField().WithName("vector").WithDataType(entity.FieldTypeFloatVector).WithDim(2))
	if err := client.CreateCollection(ctx, milvusclient.NewCreateCollectionOption(name, schema)); err != nil {
		return result, err
	}
	defer client.DropCollection(context.Background(), milvusclient.NewDropCollectionOption(name))
	task, err := client.CreateIndex(ctx, milvusclient.NewCreateIndexOption(name, "vector", index.NewFlatIndex(metric)).WithIndexName("vector_idx"))
	if err != nil {
		return result, err
	}
	if err = task.Await(ctx); err != nil {
		return result, err
	}
	names, err := client.ListIndexes(ctx, milvusclient.NewListIndexOption(name))
	if err != nil || len(names) != 1 || names[0] != "vector_idx" {
		return result, fmt.Errorf("list indexes: %v", err)
	}
	description, err := client.DescribeIndex(ctx, milvusclient.NewDescribeIndexOption(name, "vector_idx"))
	if err != nil || description.Params()["metric_type"] != string(metric) {
		return result, fmt.Errorf("describe index: %v", err)
	}
	state, err := client.GetLoadState(ctx, milvusclient.NewGetLoadStateOption(name))
	if err != nil || state.State != entity.LoadStateNotLoad {
		return result, fmt.Errorf("initial load state: %v", err)
	}
	load, err := client.LoadCollection(ctx, milvusclient.NewLoadCollectionOption(name))
	if err != nil {
		return result, err
	}
	if err = load.Await(ctx); err != nil {
		return result, err
	}
	state, err = client.GetLoadState(ctx, milvusclient.NewGetLoadStateOption(name))
	if err != nil || state.State != entity.LoadStateLoaded {
		return result, fmt.Errorf("loaded state: %v", err)
	}
	inserted, err := client.Insert(ctx, milvusclient.NewColumnBasedInsertOption(name).WithInt64Column("id", []int64{1, 2, 3}).WithVarcharColumn("label", []string{"red", "blue", "中文'"}).WithFloatVectorColumn("vector", 2, [][]float32{{3, 4}, {1, 0}, {-2, 1}}))
	if err != nil {
		return result, err
	}
	if inserted.InsertCount != 3 {
		return result, fmt.Errorf("insert count=%d", inserted.InsertCount)
	}
	for i := 0; i < inserted.IDs.Len(); i++ {
		id, err := inserted.IDs.GetAsInt64(i)
		if err != nil {
			return result, err
		}
		result.InsertIDs = append(result.InsertIDs, id)
	}
	flush, err := client.Flush(ctx, milvusclient.NewFlushOption(name))
	if err != nil {
		return result, err
	}
	if err = flush.Await(ctx); err != nil {
		return result, err
	}
	stats, err := client.GetCollectionStats(ctx, milvusclient.NewGetCollectionStatsOption(name))
	if err != nil || stats["row_count"] != "3" {
		return result, fmt.Errorf("row count: %v / %v", stats, err)
	}
	refresh, err := client.RefreshLoad(ctx, milvusclient.NewRefreshLoadOption(name))
	if err != nil {
		return result, err
	}
	if err = refresh.Await(ctx); err != nil {
		return result, err
	}
	rows, err := client.Get(ctx, milvusclient.NewQueryOption(name).WithIDs(column.NewColumnInt64("id", []int64{1, 3})).WithOutputFields("id", "label", "vector").WithConsistencyLevel(entity.ClStrong))
	if err != nil {
		return result, err
	}
	if err = rows.Unmarshal(&result.Query); err != nil {
		return result, err
	}
	query := entity.FloatVector{0, 0}
	if metric == entity.IP {
		query = entity.FloatVector{1, 0}
	}
	if metric == entity.COSINE {
		query = entity.FloatVector{0, 1}
	}
	hits, err := client.Search(ctx, milvusclient.NewSearchOption(name, 3, []entity.Vector{query}).WithANNSField("vector").WithOutputFields("label", "vector").WithConsistencyLevel(entity.ClStrong))
	if err != nil {
		return result, err
	}
	if len(hits) != 1 {
		return result, fmt.Errorf("search batch count=%d", len(hits))
	}
	if err = hits[0].Unmarshal(&result.Search); err != nil {
		return result, err
	}
	result.Scores = hits[0].Scores
	if err = client.ReleaseCollection(ctx, milvusclient.NewReleaseCollectionOption(name)); err != nil {
		return result, err
	}
	if err = client.DropIndex(ctx, milvusclient.NewDropIndexOption(name, "vector_idx")); err != nil {
		return result, err
	}
	return result, nil
}
func main() {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	client, err := connect(ctx)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	version, err := client.GetServerVersion(ctx, milvusclient.NewGetServerVersionOption())
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		_ = client.Close(context.Background())
		os.Exit(1)
	}
	result, err := business(ctx, client)
	closeErr := client.Close(context.Background())
	if err == nil {
		err = closeErr
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	if err = json.NewEncoder(os.Stdout).Encode(map[string]any{"server_version": version, "observations": result}); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
