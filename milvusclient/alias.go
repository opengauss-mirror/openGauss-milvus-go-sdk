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

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/client/v3/entity"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
	"google.golang.org/grpc"
	"google.golang.org/protobuf/proto"
)

const aliasCatalogName = "_og_milvus_aliases"
const aliasCatalogMarker = "opengauss.milvus.go.aliases.v1"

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
	var physical string
	err := tx.QueryRowContext(ctx, "SELECT physical_name FROM "+c.relation(catalogName)+" WHERE name=$1 FOR UPDATE", name).Scan(&physical)
	if errors.Is(err, sql.ErrNoRows) {
		return "", ErrNotFound
	}
	return physical, err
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
		if err := c.lockCollectionNames(ctx, tx); err != nil {
			return err
		}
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
		if err := c.lockCollectionNames(ctx, tx); err != nil {
			return err
		}
		physical, err := c.realCollectionPhysical(ctx, tx, req.CollectionName)
		if err != nil {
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
		if err := c.lockCollectionNames(ctx, tx); err != nil {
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
		if err := c.lockCollectionNames(ctx, tx); err != nil {
			return err
		}
		if err := c.nameAvailable(ctx, tx, req.NewName); err != nil {
			return err
		}
		var data []byte
		err := tx.QueryRowContext(ctx, "SELECT schema_data FROM "+c.relation(catalogName)+" WHERE name=$1 FOR UPDATE", req.OldName).Scan(&data)
		if errors.Is(err, sql.ErrNoRows) {
			return ErrNotFound
		}
		if err != nil {
			return err
		}
		schema := new(schemapb.CollectionSchema)
		if err = proto.Unmarshal(data, schema); err != nil {
			return err
		}
		schema.Name = req.NewName
		data, err = proto.Marshal(schema)
		if err != nil {
			return err
		}
		_, err = tx.ExecContext(ctx, "UPDATE "+c.relation(catalogName)+" SET name=$1,schema_data=$2 WHERE name=$3", req.NewName, data, req.OldName)
		return err
	})
}
