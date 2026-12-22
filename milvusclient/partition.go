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
	"sort"
	"strconv"
	"strings"

	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
	"google.golang.org/grpc"
)

const partitionColumnName = "_og_partition"
const defaultPartitionName = "_default"

type CreatePartitionOption = official.CreatePartitionOption
type DropPartitionOption = official.DropPartitionOption
type HasPartitionOption = official.HasPartitionOption
type ListPartitionsOption = official.ListPartitionsOption
type GetPartitionStatsOption = official.GetPartitionStatsOption
type LoadPartitionsOption = official.LoadPartitionsOption
type ReleasePartitionsOption = official.ReleasePartitionsOption

var NewCreatePartitionOption = official.NewCreatePartitionOption
var NewDropPartitionOption = official.NewDropPartitionOption
var NewHasPartitionOption = official.NewHasPartitionOption
var NewListPartitionOption = official.NewListPartitionOption
var NewGetPartitionStatsOption = official.NewGetPartitionStatsOption
var NewLoadPartitionsOption = official.NewLoadPartitionsOption
var NewReleasePartitionsOptions = official.NewReleasePartitionsOptions

func normalizePartitionNames(names []string) ([]string, error) {
	result := []string{}
	seen := map[string]bool{}
	for _, name := range names {
		if !validName(name) {
			return nil, fmt.Errorf("%w: partition name", ErrInvalidArgument)
		}
		if !seen[name] {
			result = append(result, name)
			seen[name] = true
		}
	}
	sort.Strings(result)
	return result, nil
}

// startIndex is the number of arguments already bound in the surrounding SQL.
// An empty selection deliberately matches no rows.
func partitionSQLPredicate(names []string, startIndex int) (string, []any) {
	if len(names) == 0 {
		return "FALSE", []any{}
	}
	params := make([]string, len(names))
	args := make([]any, len(names))
	for i, name := range names {
		params[i] = fmt.Sprintf("$%d", startIndex+i+1)
		args[i] = name
	}
	return pq.QuoteIdentifier(partitionColumnName) + " IN (" + strings.Join(params, ",") + ")", args
}

func (c *Client) collectionPartitionStates(ctx context.Context, tx *sql.Tx, record *collectionRecord) (map[string]bool, error) {
	return record.meta.Partitions, nil
}
func selectPartitionForWrite(states map[string]bool, name string) (string, error) {
	if name == "" {
		name = defaultPartitionName
	}
	if !validName(name) {
		return "", ErrInvalidArgument
	}
	if _, ok := states[name]; !ok {
		return "", fmt.Errorf("%w: partition %s", ErrNotFound, name)
	}
	return name, nil
}
func (c *Client) partitionForWrite(ctx context.Context, tx *sql.Tx, record *collectionRecord, name string) (string, error) {
	states, err := c.collectionPartitionStates(ctx, tx, record)
	if err != nil {
		return "", err
	}
	return selectPartitionForWrite(states, name)
}
func selectPartitionsForRead(states map[string]bool, names []string) ([]string, error) {
	selected, err := normalizePartitionNames(names)
	if err != nil {
		return nil, err
	}
	if len(names) == 0 {
		for name, loaded := range states {
			if loaded {
				selected = append(selected, name)
			}
		}
		sort.Strings(selected)
		if len(selected) == 0 {
			return nil, fmt.Errorf("%w: collection is not loaded", ErrInvalidArgument)
		}
		return selected, nil
	}
	// Check existence before load admission so a mixed invalid selection never
	// reports an unloaded existing partition while masking an unknown name.
	for _, name := range selected {
		if _, ok := states[name]; !ok {
			return nil, fmt.Errorf("%w: partition %s", ErrNotFound, name)
		}
	}
	for _, name := range selected {
		if !states[name] {
			return nil, fmt.Errorf("%w: partition %s is not loaded", ErrInvalidArgument, name)
		}
	}
	return selected, nil
}
func (c *Client) partitionsForRead(ctx context.Context, tx *sql.Tx, record *collectionRecord, names []string) ([]string, error) {
	states, err := c.collectionPartitionStates(ctx, tx, record)
	if err != nil {
		return nil, err
	}
	return selectPartitionsForRead(states, names)
}

// Empty names select every partition for Delete, including unloaded partitions.
// Upsert uses partitionForWrite instead: its default target is _default.
func (c *Client) partitionsForMutation(ctx context.Context, tx *sql.Tx, record *collectionRecord, name string) ([]string, error) {
	if name != "" {
		p, err := c.partitionForWrite(ctx, tx, record, name)
		if err != nil {
			return nil, err
		}
		return []string{p}, nil
	}
	states, err := c.collectionPartitionStates(ctx, tx, record)
	if err != nil {
		return nil, err
	}
	names := []string{}
	for name := range states {
		names = append(names, name)
	}
	sort.Strings(names)
	return names, nil
}
func (c *Client) setCollectionPartitionsLoaded(ctx context.Context, tx *sql.Tx, record *collectionRecord, loaded bool) error {
	for name := range record.meta.Partitions {
		record.meta.Partitions[name] = loaded
	}
	return c.persistDefinition(ctx, tx, record)
}
func (c *Client) setPartitionsLoaded(ctx context.Context, tx *sql.Tx, record *collectionRecord, names []string, loaded bool) error {
	states, err := c.collectionPartitionStates(ctx, tx, record)
	if err != nil {
		return err
	}
	for _, name := range names {
		if _, ok := states[name]; !ok {
			return fmt.Errorf("%w: partition %s", ErrNotFound, name)
		}
	}
	for _, name := range names {
		states[name] = loaded
	}
	return c.persistDefinition(ctx, tx, record)
}
func validatePartitionRequest(collection, partition string) error {
	if !validName(collection) || !validName(partition) {
		return ErrInvalidArgument
	}
	return nil
}
func (c *Client) CreatePartition(ctx context.Context, option CreatePartitionOption, callOptions ...grpc.CallOption) error {
	req, requestErr := checkedRequest(option, callOptions, "collection_name", "partition_name")
	if requestErr != nil {
		return requestErr
	}
	if err := validatePartitionRequest(req.CollectionName, req.PartitionName); err != nil {
		return err
	}
	return c.withCollection(ctx, "CreatePartition", false, req.CollectionName, true, func(tx *sql.Tx, record *collectionRecord) error {
		var err error
		states, err := c.collectionPartitionStates(ctx, tx, record)
		if err != nil {
			return err
		}
		if _, exists := states[req.PartitionName]; exists {
			return nil
		}
		states[req.PartitionName] = record.collection.Loaded
		return c.persistDefinition(ctx, tx, record)
	})
}
func (c *Client) DropPartition(ctx context.Context, option DropPartitionOption, callOptions ...grpc.CallOption) error {
	req, requestErr := checkedRequest(option, callOptions, "collection_name", "partition_name")
	if requestErr != nil {
		return requestErr
	}
	if err := validatePartitionRequest(req.CollectionName, req.PartitionName); err != nil {
		return err
	}
	if req.PartitionName == defaultPartitionName {
		return fmt.Errorf("%w: default partition cannot be dropped", ErrInvalidArgument)
	}
	return c.withCollection(ctx, "DropPartition", false, req.CollectionName, true, func(tx *sql.Tx, record *collectionRecord) error {
		var err error
		states, err := c.collectionPartitionStates(ctx, tx, record)
		if err != nil {
			return err
		}
		loaded, exists := states[req.PartitionName]
		if !exists {
			return nil
		}
		if loaded {
			return fmt.Errorf("%w: release partition before dropping", ErrInvalidArgument)
		}
		if _, err = tx.ExecContext(ctx, "DELETE FROM "+c.relation(record.physical)+" WHERE "+pq.QuoteIdentifier(partitionColumnName)+"=$1", req.PartitionName); err != nil {
			return err
		}
		delete(states, req.PartitionName)
		if err = c.persistDefinition(ctx, tx, record); err != nil {
			return err
		}
		return c.refreshBM25IfIndexedTx(ctx, tx, record)
	})
}
func (c *Client) HasPartition(ctx context.Context, option HasPartitionOption, callOptions ...grpc.CallOption) (bool, error) {
	req, requestErr := checkedRequest(option, callOptions, "collection_name", "partition_name")
	if requestErr != nil {
		return false, requestErr
	}
	if err := validatePartitionRequest(req.CollectionName, req.PartitionName); err != nil {
		return false, err
	}
	var exists bool
	err := c.withCollection(ctx, "HasPartition", true, req.CollectionName, false, func(tx *sql.Tx, record *collectionRecord) error {
		_, exists = record.meta.Partitions[req.PartitionName]
		return nil
	})
	return exists, err
}
func (c *Client) ListPartitions(ctx context.Context, option ListPartitionsOption, callOptions ...grpc.CallOption) ([]string, error) {
	req, requestErr := checkedRequest(option, callOptions, "collection_name", "type")
	if requestErr != nil {
		return nil, requestErr
	}
	if !validName(req.CollectionName) {
		return nil, ErrInvalidArgument
	}
	if req.Type != milvuspb.ShowType_All {
		return nil, ErrUnsupported
	}
	names := []string{}
	err := c.withCollection(ctx, "ListPartitions", true, req.CollectionName, false, func(tx *sql.Tx, record *collectionRecord) error {
		states, err := c.collectionPartitionStates(ctx, tx, record)
		if err != nil {
			return err
		}
		for name := range states {
			names = append(names, name)
		}
		sort.Strings(names)
		return nil
	})
	return names, err
}
func (c *Client) GetPartitionStats(ctx context.Context, option GetPartitionStatsOption, callOptions ...grpc.CallOption) (map[string]string, error) {
	req, requestErr := checkedRequest(option, callOptions, "collection_name", "partition_name")
	if requestErr != nil {
		return nil, requestErr
	}
	if err := validatePartitionRequest(req.CollectionName, req.PartitionName); err != nil {
		return nil, err
	}
	var count int64
	err := c.withCollection(ctx, "GetPartitionStats", true, req.CollectionName, false, func(tx *sql.Tx, record *collectionRecord) error {
		var err error
		name, err := c.partitionForWrite(ctx, tx, record, req.PartitionName)
		if err != nil {
			return err
		}
		if err = c.lockCollectionTable(ctx, tx, record.physical, "ACCESS SHARE"); err != nil {
			return err
		}
		return tx.QueryRowContext(ctx, "SELECT count(*) FROM "+c.relation(record.physical)+" WHERE "+pq.QuoteIdentifier(partitionColumnName)+"=$1", name).Scan(&count)
	})
	if err != nil {
		return nil, err
	}
	return map[string]string{"row_count": strconv.FormatInt(count, 10)}, nil
}
func (c *Client) LoadPartitions(ctx context.Context, option LoadPartitionsOption, callOptions ...grpc.CallOption) (LoadTask, error) {
	result := LoadTask{}
	req, requestErr := checkedRequest(option, callOptions, "collection_name", "partition_names", "replica_number")
	if requestErr != nil {
		return result, requestErr
	}
	if !validName(req.CollectionName) {
		return result, ErrInvalidArgument
	}
	names, err := normalizePartitionNames(req.PartitionNames)
	if err != nil {
		return result, err
	}
	if len(names) == 0 {
		return result, ErrInvalidArgument
	}
	if req.ReplicaNumber != 0 && req.ReplicaNumber != 1 {
		return result, fmt.Errorf("%w: replica number", ErrUnsupported)
	}
	if option.IsRefresh() {
		return result, fmt.Errorf("%w: refresh partition load", ErrUnsupported)
	}
	err = c.withCollection(ctx, "LoadPartitions", false, req.CollectionName, true, func(tx *sql.Tx, record *collectionRecord) error {
		if err := collectionIndexesReadyForLoad(record); err != nil {
			return err
		}
		if err := c.verifyCollectionIndexes(ctx, tx, record, true); err != nil {
			return err
		}
		return c.setPartitionsLoaded(ctx, tx, record, names, true)
	})
	return result, err
}
func (c *Client) ReleasePartitions(ctx context.Context, option ReleasePartitionsOption, callOptions ...grpc.CallOption) error {
	req, requestErr := checkedRequest(option, callOptions, "collection_name", "partition_names")
	if requestErr != nil {
		return requestErr
	}
	if !validName(req.CollectionName) {
		return ErrInvalidArgument
	}
	names, err := normalizePartitionNames(req.PartitionNames)
	if err != nil {
		return err
	}
	if len(names) == 0 {
		return ErrInvalidArgument
	}
	return c.withCollection(ctx, "ReleasePartitions", false, req.CollectionName, true, func(tx *sql.Tx, record *collectionRecord) error {
		return c.setPartitionsLoaded(ctx, tx, record, names, false)
	})
}
