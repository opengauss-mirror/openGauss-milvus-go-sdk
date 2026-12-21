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
	"errors"

	"github.com/milvus-io/milvus/client/v3/entity"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
	"google.golang.org/grpc"
	"sort"
)

const aliasCatalogName = "_og_milvus_aliases"
const aliasCatalogMarker = "og_milvus:v1:catalog:aliases"

type CreateAliasOption = official.CreateAliasOption
type DescribeAliasOption = official.DescribeAliasOption
type AlterAliasOption = official.AlterAliasOption
type DropAliasOption = official.DropAliasOption
type ListAliasesOption = official.ListAliasesOption
type RenameCollectionOption = official.RenameCollectionOption

var NewCreateAliasOption = official.NewCreateAliasOption
var NewDescribeAliasOption = official.NewDescribeAliasOption
var NewAlterAliasOption = official.NewAlterAliasOption
var NewDropAliasOption = official.NewDropAliasOption
var NewListAliasesOption = official.NewListAliasesOption
var NewRenameCollectionOption = official.NewRenameCollectionOption

func (c *Client) ensureAliasCatalog(ctx context.Context, tx *sql.Tx) error {
	ddl := "CREATE TABLE " + c.relation(aliasCatalogName) + ` (alias TEXT PRIMARY KEY,collection_physical TEXT NOT NULL REFERENCES ` + c.relation(catalogName) + "(physical_name) ON DELETE CASCADE)"
	_, err := c.ensureMetaTableTx(ctx, tx, c.schema, aliasCatalogName, aliasCatalogMarker, "alias catalog ownership marker mismatch", ddl, false)
	return err
}
func (c *Client) lockCollectionNames(ctx context.Context, tx *sql.Tx) error {
	_, err := tx.ExecContext(ctx, "SELECT pg_catalog.pg_advisory_xact_lock(1330072908,pg_catalog.hashtext($1))", c.schema)
	return err
}
func (c *Client) nameAvailable(ctx context.Context, tx *sql.Tx, name string) error {
	var exists bool
	err := tx.QueryRowContext(ctx, "SELECT EXISTS(SELECT 1 FROM "+c.relation(catalogName)+" WHERE name=$1) OR EXISTS(SELECT 1 FROM "+c.relation(aliasCatalogName)+" WHERE alias=$1)", name).Scan(&exists)
	if err != nil {
		return err
	}
	if exists {
		return ErrConflict
	}
	return nil
}
func (c *Client) realCollectionPhysical(ctx context.Context, tx *sql.Tx, name string) (string, error) {
	record, err := c.readCollection(ctx, tx, name, " FOR UPDATE", false)
	if err != nil {
		return "", err
	}
	return record.physical, nil
}

// The schema structure lock serializes alias changes. Drain writers on both
// the previous and new targets in physical-name order before retargeting.
func (c *Client) lockAliasTargets(ctx context.Context, tx *sql.Tx, alias, target string) error {
	var old string
	err := tx.QueryRowContext(ctx, "SELECT collection_physical FROM "+c.relation(aliasCatalogName)+" WHERE alias=$1 FOR UPDATE", alias).Scan(&old)
	if errors.Is(err, sql.ErrNoRows) {
		return nil
	}
	if err != nil {
		return err
	}
	names := []string{old}
	if target != "" && target != old {
		names = append(names, target)
		sort.Strings(names)
	}
	for _, name := range names {
		if !collectionPhysicalPattern.MatchString(name) {
			return ErrConflict
		}
		if name == old && old != target {
			// An externally dropped source has no writers to drain. Keep orphan aliases removable.
			var exists bool
			if err = tx.QueryRowContext(ctx, "SELECT EXISTS(SELECT 1 FROM pg_catalog.pg_class r JOIN pg_catalog.pg_namespace n ON n.oid=r.relnamespace WHERE n.nspname=$1 AND r.relname=$2)", c.schema, name).Scan(&exists); err != nil {
				return err
			}
			if !exists {
				continue
			}
		}
		if err = c.lockCollectionTable(ctx, tx, name, "SHARE ROW EXCLUSIVE"); err != nil {
			return err
		}
	}
	return nil
}
func (c *Client) CreateAlias(ctx context.Context, option CreateAliasOption, callOptions ...grpc.CallOption) error {
	req, requestErr := checkedRequest(option, callOptions, "collection_name", "alias")
	if requestErr != nil {
		return requestErr
	}
	if !validName(req.CollectionName) || !validName(req.Alias) {
		return ErrInvalidArgument
	}
	return c.transaction(ctx, "CreateAlias", false, func(tx *sql.Tx) error {

		if err := c.nameAvailable(ctx, tx, req.Alias); err != nil {
			return err
		}
		physical, err := c.realCollectionPhysical(ctx, tx, req.CollectionName)
		if err != nil {
			return err
		}
		_, err = tx.ExecContext(ctx, "INSERT INTO "+c.relation(aliasCatalogName)+" (alias,collection_physical) VALUES ($1,$2)", req.Alias, physical)
		return err
	})
}
func (c *Client) DescribeAlias(ctx context.Context, option DescribeAliasOption, callOptions ...grpc.CallOption) (*entity.Alias, error) {
	req, requestErr := checkedRequest(option, callOptions, "alias")
	if requestErr != nil {
		return nil, requestErr
	}
	if !validName(req.Alias) {
		return nil, ErrInvalidArgument
	}
	result := &entity.Alias{Alias: req.Alias}
	err := c.transaction(ctx, "DescribeAlias", true, func(tx *sql.Tx) error {
		result.DbName = c.databaseName
		hasCatalog, err := c.hasCollectionCatalog(ctx, tx, true)
		if err != nil {
			return err
		}
		if !hasCatalog {
			return ErrNotFound
		}
		hasAlias, err := c.hasAliasCatalog(ctx, tx, true)
		if err != nil {
			return err
		}
		if !hasAlias {
			return ErrNotFound
		}
		err = tx.QueryRowContext(ctx, "SELECT c.name FROM "+c.relation(aliasCatalogName)+" a JOIN "+c.relation(catalogName)+" c ON c.physical_name=a.collection_physical WHERE a.alias=$1", req.Alias).Scan(&result.CollectionName)
		if errors.Is(err, sql.ErrNoRows) {
			return ErrNotFound
		}
		return err
	})
	if err != nil {
		return nil, err
	}
	return result, nil
}
func (c *Client) AlterAlias(ctx context.Context, option AlterAliasOption, callOptions ...grpc.CallOption) error {
	req, requestErr := checkedRequest(option, callOptions, "alias", "collection_name")
	if requestErr != nil {
		return requestErr
	}
	if !validName(req.CollectionName) || !validName(req.Alias) {
		return ErrInvalidArgument
	}
	return c.transaction(ctx, "AlterAlias", false, func(tx *sql.Tx) error {

		physical, err := c.realCollectionPhysical(ctx, tx, req.CollectionName)
		if err != nil {
			return err
		}
		if err = c.lockAliasTargets(ctx, tx, req.Alias, physical); err != nil {
			return err
		}
		result, err := tx.ExecContext(ctx, "UPDATE "+c.relation(aliasCatalogName)+" SET collection_physical=$1 WHERE alias=$2", physical, req.Alias)
		if err != nil {
			return err
		}
		n, err := result.RowsAffected()
		if err != nil {
			return err
		}
		if n == 0 {
			return ErrNotFound
		}
		return nil
	})
}
func (c *Client) DropAlias(ctx context.Context, option DropAliasOption, callOptions ...grpc.CallOption) error {
	req, requestErr := checkedRequest(option, callOptions, "alias")
	if requestErr != nil {
		return requestErr
	}
	if !validName(req.Alias) {
		return ErrInvalidArgument
	}
	return c.transaction(ctx, "DropAlias", false, func(tx *sql.Tx) error {

		if err := c.lockAliasTargets(ctx, tx, req.Alias, ""); err != nil {
			return err
		}
		_, err := tx.ExecContext(ctx, "DELETE FROM "+c.relation(aliasCatalogName)+" WHERE alias=$1", req.Alias)
		return err
	})
}
func (c *Client) ListAliases(ctx context.Context, option ListAliasesOption, callOptions ...grpc.CallOption) ([]string, error) {
	req, requestErr := checkedRequest(option, callOptions, "collection_name")
	if requestErr != nil {
		return nil, requestErr
	}
	result := []string{}
	err := c.withCollection(ctx, "ListAliases", true, req.CollectionName, false, func(tx *sql.Tx, record *collectionRecord) error {
		hasAlias, err := c.hasAliasCatalog(ctx, tx, true)
		if err != nil || !hasAlias {
			return err
		}
		rows, err := tx.QueryContext(ctx, "SELECT alias FROM "+c.relation(aliasCatalogName)+" WHERE collection_physical=$1 ORDER BY alias", record.physical)
		if err != nil {
			return err
		}
		result, err = scanStringRows(rows)
		return err
	})
	return result, err
}
func (c *Client) RenameCollection(ctx context.Context, option RenameCollectionOption, callOptions ...grpc.CallOption) error {
	req, requestErr := checkedRequest(option, callOptions, "oldName", "newName")
	if requestErr != nil {
		return requestErr
	}
	if !validName(req.OldName) || !validName(req.NewName) {
		return ErrInvalidArgument
	}
	return c.transaction(ctx, "RenameCollection", false, func(tx *sql.Tx) error {

		if err := c.nameAvailable(ctx, tx, req.NewName); err != nil {
			return err
		}
		record, err := c.readCollection(ctx, tx, req.OldName, " FOR UPDATE", false)
		if err != nil {
			return err
		}
		if err = c.lockCollectionTable(ctx, tx, record.physical, "SHARE ROW EXCLUSIVE"); err != nil {
			return err
		}
		record.wire.Name = req.NewName
		return c.persistDefinition(ctx, tx, record)
	})
}
