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
	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/index"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
	"google.golang.org/grpc"
	"slices"
	"sort"
	"strconv"
)

type ListIndexOption = official.ListIndexOption
type DescribeIndexOption = official.DescribeIndexOption
type DropIndexOption = official.DropIndexOption
type GetLoadStateOption = official.GetLoadStateOption
type ReleaseCollectionOption = official.ReleaseCollectionOption
type RefreshLoadOption = official.RefreshLoadOption
type FlushOption = official.FlushOption
type GetCollectionOption = official.GetCollectionOption
type IndexDescription = official.IndexDescription

var (
	NewListIndexOption          = official.NewListIndexOption
	NewDescribeIndexOption      = official.NewDescribeIndexOption
	NewDropIndexOption          = official.NewDropIndexOption
	NewGetLoadStateOption       = official.NewGetLoadStateOption
	NewReleaseCollectionOption  = official.NewReleaseCollectionOption
	NewRefreshLoadOption        = official.NewRefreshLoadOption
	NewFlushOption              = official.NewFlushOption
	NewGetCollectionStatsOption = official.NewGetCollectionStatsOption
)

func (c *Client) ListIndexes(ctx context.Context, option ListIndexOption, callOptions ...grpc.CallOption) ([]string, error) {
	req, requestErr := checkedRequest(option, callOptions, "collection_name", "field_name")
	if requestErr != nil {
		return nil, requestErr
	}
	names := []string{}
	err := c.withCollection(ctx, "ListIndexes", true, req.CollectionName, false, func(tx *sql.Tx, record *collectionRecord) error {
		selected := make(map[string]indexDefinition)
		for _, def := range record.indexes {
			description := &milvuspb.IndexDescription{IndexName: def.Name, FieldName: def.Field, Params: entity.MapKvPairs(def.params())}
			if option.Matches(description) {
				selected[def.Field] = def
				names = append(names, def.Name)
			}
		}
		if err := c.verifyIndexes(ctx, tx, record, selected, true); err != nil {
			names = nil
			return err
		}
		sort.Strings(names)
		return nil
	})
	return names, err
}
func (c *Client) DescribeIndex(ctx context.Context, option DescribeIndexOption, callOptions ...grpc.CallOption) (IndexDescription, error) {
	var result IndexDescription
	req, requestErr := checkedRequest(option, callOptions, "collection_name", "index_name")
	if requestErr != nil {
		return result, requestErr
	}
	err := c.withCollection(ctx, "DescribeIndex", true, req.CollectionName, false, func(tx *sql.Tx, record *collectionRecord) error {
		var err error
		for _, def := range record.indexes {
			if def.Name == req.IndexName {
				if err = c.verifyIndexes(ctx, tx, record, map[string]indexDefinition{def.Field: def}, true); err != nil {
					return err
				}
				var count int64
				if err = c.lockCollectionTable(ctx, tx, record.physical, "ACCESS SHARE"); err != nil {
					return err
				}
				if err = tx.QueryRowContext(ctx, "SELECT count(*) FROM "+c.relation(record.physical)).Scan(&count); err != nil {
					return err
				}
				result = IndexDescription{Index: index.NewGenericIndex(def.Name, def.params()), State: index.IndexState(commonpb.IndexState_Finished), TotalRows: count, IndexedRows: count}
				return nil
			}
		}
		return ErrNotFound
	})
	return result, err
}
func (c *Client) DropIndex(ctx context.Context, option DropIndexOption, callOptions ...grpc.CallOption) error {
	req, requestErr := checkedRequest(option, callOptions, "collection_name", "index_name")
	if requestErr != nil {
		return requestErr
	}
	return c.withCollection(ctx, "DropIndex", false, req.CollectionName, true, func(tx *sql.Tx, record *collectionRecord) error {
		var err error
		if record.collection.Loaded {
			return fmt.Errorf("%w: release collection before dropping index", ErrInvalidArgument)
		}
		key := ""
		var selected indexDefinition
		for field, def := range record.indexes {
			if def.Name == req.IndexName {
				if key != "" || def.Field != field {
					return fmt.Errorf("%w: duplicate or retargeted index metadata", ErrConflict)
				}
				key, selected = field, def
			}
		}
		if key == "" {
			return ErrNotFound
		}
		if selected.Physical != "" {
			if _, err = c.lockCollectionTableOID(ctx, tx, record.physical, "ACCESS EXCLUSIVE"); err != nil {
				return err
			}
		}
		if isBM25GeneratedField(record.collection.Schema, selected.Field) || selected.Metric == "BM25" || selected.Execution == "BM25" {
			function, spec, err := storedBM25Index(record, selected)
			if err != nil {
				return err
			}
			if err = c.dropBM25CorpusTx(ctx, tx, record, function, selected, spec); err != nil {
				return err
			}
		} else if err = c.dropIndexDefinition(ctx, tx, record, selected); err != nil {
			return err
		}
		delete(record.indexes, key)
		data, err := encodeIndexes(record.indexes, record.collection.Schema)
		if err != nil {
			return err
		}
		_, err = tx.ExecContext(ctx, "UPDATE "+c.relation(catalogName)+" SET indexes=$1 WHERE physical_name=$2", data, record.physical)
		return err
	})
}
func (c *Client) GetLoadState(ctx context.Context, option GetLoadStateOption, callOptions ...grpc.CallOption) (entity.LoadState, error) {
	result := entity.LoadState{}
	req, requestErr := checkedRequest(option, callOptions, "collection_name", "partition_names")
	if requestErr != nil {
		return result, requestErr
	}
	if err := onlyFields(option.ProgressRequest(), "collection_name", "partition_names"); err != nil {
		return result, err
	}
	if option.ProgressRequest().CollectionName != req.CollectionName {
		return result, ErrInvalidArgument
	}
	names, err := normalizePartitionNames(req.PartitionNames)
	if err != nil {
		return result, err
	}
	progressNames, err := normalizePartitionNames(option.ProgressRequest().PartitionNames)
	if err != nil || !slices.Equal(names, progressNames) {
		return result, ErrInvalidArgument
	}
	err = c.withCollection(ctx, "GetLoadState", true, req.CollectionName, false, func(tx *sql.Tx, record *collectionRecord) error {
		result.State = entity.LoadStateNotLoad
		loaded := record.collection.Loaded
		if len(names) > 0 {
			states, err := c.collectionPartitionStates(ctx, tx, record)
			if err != nil {
				return err
			}
			loaded = true
			for _, name := range names {
				state, exists := states[name]
				if !exists {
					return ErrNotFound
				}
				loaded = loaded && state
			}
		}
		if loaded {
			result.State = entity.LoadStateLoaded
		}
		return nil
	})
	return result, err
}
func (c *Client) ReleaseCollection(ctx context.Context, option ReleaseCollectionOption, callOptions ...grpc.CallOption) error {
	req, requestErr := checkedRequest(option, callOptions, "collection_name")
	if requestErr != nil {
		return requestErr
	}
	return c.withCollection(ctx, "ReleaseCollection", false, req.CollectionName, true, func(tx *sql.Tx, record *collectionRecord) error {
		return c.setCollectionPartitionsLoaded(ctx, tx, record, false)
	})
}
func (c *Client) RefreshLoad(ctx context.Context, option RefreshLoadOption, callOptions ...grpc.CallOption) (LoadTask, error) {
	result := LoadTask{}
	req, requestErr := checkedRequest(option, callOptions, "collection_name", "refresh")
	if requestErr != nil {
		return result, requestErr
	}
	if !req.Refresh {
		return result, ErrInvalidArgument
	}
	err := c.withCollection(ctx, "RefreshLoad", true, req.CollectionName, false, func(tx *sql.Tx, record *collectionRecord) error {
		if !record.collection.Loaded {
			return fmt.Errorf("%w: collection is not loaded", ErrInvalidArgument)
		}
		return nil
	})
	return result, err
}

// FlushTask confirms already committed SQL writes; no Milvus segment timestamp is fabricated.
type FlushTask struct{}

func (*FlushTask) Await(ctx context.Context) error { return ctx.Err() }
func (c *Client) Flush(ctx context.Context, option FlushOption, callOptions ...grpc.CallOption) (*FlushTask, error) {
	req, requestErr := checkedRequest(option, callOptions, "collection_names")
	if requestErr != nil {
		return nil, requestErr
	}
	if len(req.CollectionNames) != 1 {
		return nil, ErrUnsupported
	}
	err := c.transaction(ctx, "Flush", true, func(tx *sql.Tx) error { _, err := c.collection(ctx, tx, req.CollectionNames[0], false); return err })
	if err != nil {
		return nil, err
	}
	return &FlushTask{}, nil
}
func (c *Client) GetCollectionStats(ctx context.Context, option GetCollectionOption) (map[string]string, error) {
	req, err := checkedRequest(option, nil, "collection_name")
	if err != nil {
		return nil, err
	}
	var count int64
	err = c.withCollection(ctx, "GetCollectionStats", true, req.CollectionName, false, func(tx *sql.Tx, record *collectionRecord) error {
		var err error
		if err = c.lockCollectionTable(ctx, tx, record.physical, "ACCESS SHARE"); err != nil {
			return err
		}
		return tx.QueryRowContext(ctx, "SELECT count(*) FROM "+c.relation(record.physical)).Scan(&count)
	})
	if err != nil {
		return nil, err
	}
	return map[string]string{"row_count": strconv.FormatInt(count, 10)}, nil
}
