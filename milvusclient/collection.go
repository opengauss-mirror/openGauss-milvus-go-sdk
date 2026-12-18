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
	"encoding/hex"
	"errors"
	"fmt"
	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/client/v3/entity"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
	"google.golang.org/grpc"
	"google.golang.org/protobuf/proto"
	"strconv"
	"strings"
)

type CreateCollectionOption = official.CreateCollectionOption
type DescribeCollectionOption = official.DescribeCollectionOption
type HasCollectionOption = official.HasCollectionOption
type ListCollectionOption = official.ListCollectionOption
type DropCollectionOption = official.DropCollectionOption

var (
	NewCreateCollectionOption     = official.NewCreateCollectionOption
	SimpleCreateCollectionOptions = official.SimpleCreateCollectionOptions
	NewDescribeCollectionOption   = official.NewDescribeCollectionOption
	NewHasCollectionOption        = official.NewHasCollectionOption
	NewListCollectionOption       = official.NewListCollectionOption
	NewDropCollectionOption       = official.NewDropCollectionOption
)

// Limit recovery to upstream validation/request construction. The panic value
// may contain caller data; SQL and runtime failures remain outside this guard.
func buildCreateCollectionRequest(option CreateCollectionOption) (request *milvuspb.CreateCollectionRequest, err error) {
	defer func() {
		if recover() != nil {
			request = nil
			err = fmt.Errorf("%w: collection request construction failed", ErrInvalidArgument)
		}
	}()
	if v, ok := option.(interface{ Validate() error }); ok {
		if err := v.Validate(); err != nil {
			return nil, fmt.Errorf("%w: invalid schema", ErrInvalidArgument)
		}
	}
	return option.Request(), nil
}

func (c *Client) CreateCollection(ctx context.Context, option CreateCollectionOption, callOptions ...grpc.CallOption) error {
	if err := noCallOptions(callOptions); err != nil {
		return err
	}
	if isNil(option) {
		return ErrInvalidArgument
	}
	req, err := buildCreateCollectionRequest(option)
	if err != nil {
		return err
	}
	if err := onlyFields(req, "collection_name", "schema", "shards_num", "consistency_level"); err != nil {
		return err
	}
	if req.ShardsNum != 0 && req.ShardsNum != 1 {
		return fmt.Errorf("%w: shards_num", ErrUnsupported)
	}
	if err = validateConsistency(req.ConsistencyLevel); err != nil {
		return err
	}
	if !validName(req.CollectionName) {
		return fmt.Errorf("%w: collection name", ErrInvalidArgument)
	}
	fast := option.IsFast()
	indexes, err := prepareCollectionIndexes(req.CollectionName, fast, option.Indexes())
	if err != nil {
		return err
	}
	schema := new(schemapb.CollectionSchema)
	if err := proto.Unmarshal(req.Schema, schema); err != nil {
		return fmt.Errorf("%w: schema encoding", ErrInvalidArgument)
	}
	schema.Name = req.CollectionName
	validated, columns, err := validateSchema(schema)
	if err != nil {
		return err
	}
	if len(schema.Functions) > 0 {
		// BM25 validation clones the request. Persist its normalized ordinary
		// fields too (including default Sparse capacity), then bind identities.
		schema = validated.ProtoMessage()
	}
	for i, field := range schema.Fields {
		field.FieldID = int64(100 + i)
	}
	if len(schema.Functions) > 0 {
		schema, _, err = bindBM25FunctionIDs(schema)
		if err != nil {
			return err
		}
	}
	validated = entity.NewSchema().ReadProto(schema)
	data, err := proto.Marshal(schema)
	if err != nil {
		return err
	}
	physical, err := newCollectionPhysicalName()
	if err != nil {
		return err
	}
	creation := &collectionRecord{physical: physical, indexes: map[string]indexDefinition{}, collection: &entity.Collection{Name: req.CollectionName, Schema: validated}}
	for _, prepared := range indexes {
		plan, err := resolveCollectionIndex(creation, prepared)
		if err != nil {
			return err
		}
		creation.indexes[prepared.field] = plan.definition
	}
	if fast {
		if err := collectionIndexesReadyForLoad(creation); err != nil {
			return err
		}
	}

	const op = "CreateCollection"
	done, err := c.enterCollectionOperation(ctx, op, true)
	if err != nil {
		return err
	}
	defer done()
	var oid int64
	err = c.collectionTransactionOnRoute(ctx, op, false, func(tx *sql.Tx) error {
		if (c.databaseName != "default" && c.databaseName != "") && !c.hasAllCatalogMetaReady(c.schema) {
			if err := c.ensureCatalogTx(ctx, tx); err != nil {
				return err
			}
		}
		if err := c.lockCollectionNames(ctx, tx); err != nil {
			return err
		}
		if err := c.nameAvailable(ctx, tx, req.CollectionName); err != nil {
			return err
		}
		if _, err := tx.ExecContext(ctx, "INSERT INTO "+c.relation(catalogName)+" (name,physical_name,schema_data,consistency_level) VALUES ($1,$2,$3,$4)", req.CollectionName, physical, data, int(req.ConsistencyLevel)); err != nil {
			return err
		}
		_, err := tx.ExecContext(ctx, "CREATE TABLE "+c.relation(physical)+" ("+strings.Join(columns, ",")+") WITH (fillfactor="+strconv.Itoa(c.fillfactor)+")")
		if err != nil {
			return err
		}
		oid, err = c.markCollectionTableOID(ctx, tx, physical)
		if err != nil {
			return err
		}
		if validated.AutoID {
			sequence := c.relation(physical + "_auto")
			if _, err = tx.ExecContext(ctx, "CREATE SEQUENCE "+sequence); err != nil {
				return err
			}
			marker := collectionSequenceIdentity(physical)
			if _, err = tx.ExecContext(ctx, "COMMENT ON SEQUENCE "+sequence+" IS "+pq.QuoteLiteral(marker)); err != nil {
				return err
			}
			if _, err = tx.ExecContext(ctx, "ALTER SEQUENCE "+sequence+" OWNED BY "+c.relation(physical)+"."+pq.QuoteIdentifier(validated.PKField().Name)); err != nil {
				return err
			}
		}
		if err = c.initializeCollectionPartition(ctx, tx, physical, false); err != nil {
			return err
		}
		_, err = tx.ExecContext(ctx, activePKIndexDDL(c.relation(physical), physical, validated.PKField()))
		return err
	})
	if err != nil {
		return err
	}
	c.markMetaTableReady(c.schema, catalogName)
	c.markMetaTableReady(c.schema, aliasCatalogName)
	c.markMetaTableReady(c.schema, partitionCatalogName)
	for _, prepared := range indexes {
		err = c.collectionTransactionOnRoute(ctx, op, false, func(tx *sql.Tx) error {
			record, err := c.createdCollectionForStage(ctx, tx, req.CollectionName, physical)
			if err != nil {
				return err
			}
			plan, err := resolveCollectionIndex(record, prepared)
			if err != nil {
				return err
			}
			return c.applyCollectionIndex(ctx, tx, record, plan, oid)
		})
		if err != nil {
			return err
		}
	}
	if !fast {
		return nil
	}
	return c.collectionTransactionOnRoute(ctx, op, false, func(tx *sql.Tx) error {
		record, err := c.createdCollectionForStage(ctx, tx, req.CollectionName, physical)
		if err != nil {
			return err
		}
		if err = c.lockCollectionExpectedOID(ctx, tx, record, "ACCESS SHARE", oid); err != nil {
			return err
		}
		return c.loadCollectionTx(ctx, tx, record)
	})
}

// A rename may leave an alias at the original name. Stages require the same
// canonical catalog row and hold it until the transaction ends.
func (c *Client) createdCollectionForStage(ctx context.Context, tx *sql.Tx, name, physical string) (*collectionRecord, error) {
	record, err := c.readCollection(ctx, tx, name, " FOR UPDATE", false)
	if err != nil {
		return nil, err
	}
	if record.physical != physical {
		return nil, fmt.Errorf("%w: collection storage changed after creation", ErrConflict)
	}
	return record, nil
}

func newCollectionPhysicalName() (string, error) {
	id := make([]byte, 16)
	if _, err := rand.Read(id); err != nil {
		return "", err
	}
	return "_og_data_" + hex.EncodeToString(id), nil
}

// activePKIndexDDL builds the internal B-tree PK index used by Upsert/Delete.
// Keep it keyed solely on the PK expression (without "_og_partition" or a
// "WHERE NOT _og_deleted" predicate): openGauss otherwise considers this index
// eligible for partition/active-only vector searches and can pick it over an
// Ann Index Scan (or emit a Bitmap Heap Scan on large iterator snapshots).
func activePKIndexDDL(tableRelation, physical string, pk *entity.Field) string {
	indexName := pq.QuoteIdentifier(physical + "_pk_act")
	pkIdent := pq.QuoteIdentifier(pk.Name)
	keyExpr := pkIdent
	if pk.DataType == entity.FieldTypeVarChar {
		keyExpr = "pg_catalog.md5(" + pkIdent + ")"
	}
	return "CREATE INDEX " + indexName + " ON " + tableRelation + " (" + keyExpr + ")"
}

func (c *Client) DescribeCollection(ctx context.Context, option DescribeCollectionOption, callOptions ...grpc.CallOption) (*entity.Collection, error) {
	req, requestErr := checkedRequest(option, callOptions, "collection_name")
	if requestErr != nil {
		return nil, requestErr
	}
	var result *entity.Collection
	err := c.transaction(ctx, "DescribeCollection", true, func(tx *sql.Tx) error {
		record, err := c.collection(ctx, tx, req.CollectionName, false)
		if err == nil {
			result = record.collection
			result.Name = result.Schema.CollectionName
		}
		return err
	})
	return result, err
}
func (c *Client) HasCollection(ctx context.Context, option HasCollectionOption, callOptions ...grpc.CallOption) (bool, error) {
	req, requestErr := checkedRequest(option, callOptions, "collection_name")
	if requestErr != nil {
		return false, requestErr
	}
	if !validName(req.CollectionName) {
		return false, ErrInvalidArgument
	}
	var result bool
	err := c.transaction(ctx, "HasCollection", true, func(tx *sql.Tx) error {
		hasCatalog, err := c.hasCollectionCatalog(ctx, tx, true)
		if err != nil || !hasCatalog {
			return err
		}
		if err = tx.QueryRowContext(ctx, "SELECT EXISTS(SELECT 1 FROM "+c.relation(catalogName)+" WHERE name=$1)", req.CollectionName).Scan(&result); err != nil || result {
			return err
		}
		hasAlias, err := c.hasAliasCatalog(ctx, tx, true)
		if err != nil || !hasAlias {
			return err
		}
		return tx.QueryRowContext(ctx, "SELECT EXISTS(SELECT 1 FROM "+c.relation(aliasCatalogName)+" WHERE alias=$1)", req.CollectionName).Scan(&result)
	})
	return result, err
}
func (c *Client) ListCollections(ctx context.Context, option ListCollectionOption, callOptions ...grpc.CallOption) ([]string, error) {
	if _, err := checkedRequest(option, callOptions); err != nil {
		return nil, err
	}
	result := []string{}
	err := c.transaction(ctx, "ListCollections", true, func(tx *sql.Tx) error {
		hasCatalog, err := c.hasCollectionCatalog(ctx, tx, true)
		if err != nil || !hasCatalog {
			return err
		}
		rows, err := tx.QueryContext(ctx, "SELECT name FROM "+c.relation(catalogName)+" ORDER BY name")
		if err != nil {
			return err
		}
		result, err = scanStringRows(rows)
		return err
	})
	return result, err
}
func (c *Client) DropCollection(ctx context.Context, option DropCollectionOption, callOptions ...grpc.CallOption) error {
	req, requestErr := checkedRequest(option, callOptions, "collection_name")
	if requestErr != nil {
		return requestErr
	}
	return c.transaction(ctx, "DropCollection", false, func(tx *sql.Tx) error {
		if err := c.lockCollectionNames(ctx, tx); err != nil {
			return err
		}
		record, err := c.readCollection(ctx, tx, req.CollectionName, " FOR UPDATE", false)
		if errors.Is(err, ErrNotFound) {
			hasAlias, aliasErr := c.hasAliasCatalog(ctx, tx, false)
			if aliasErr != nil {
				return aliasErr
			}
			if hasAlias {
				var isAlias bool
				if aliasErr = tx.QueryRowContext(ctx, "SELECT EXISTS(SELECT 1 FROM "+c.relation(aliasCatalogName)+" WHERE alias=$1)", req.CollectionName).Scan(&isAlias); aliasErr != nil {
					return aliasErr
				}
				if isAlias {
					return fmt.Errorf("%w: cannot drop collection through an alias", ErrInvalidArgument)
				}
			}
			return ErrNotFound
		}
		if err != nil {
			return err
		}
		hasAlias, err := c.hasAliasCatalog(ctx, tx, false)
		if err != nil {
			return err
		}
		if hasAlias {
			var hasAliases bool
			if err = tx.QueryRowContext(ctx, "SELECT EXISTS(SELECT 1 FROM "+c.relation(aliasCatalogName)+" WHERE collection_physical=$1)", record.physical).Scan(&hasAliases); err != nil {
				return err
			}
			if hasAliases {
				return fmt.Errorf("%w: cannot drop collection with existing aliases", ErrConflict)
			}
		}
		if !validName(record.physical) {
			return fmt.Errorf("%w: invalid physical collection", ErrConflict)
		}
		var relkind string
		err = tx.QueryRowContext(ctx, `SELECT r.relkind::text FROM pg_catalog.pg_class r
 JOIN pg_catalog.pg_namespace n ON n.oid=r.relnamespace
 WHERE n.nspname=$1 AND r.relname=$2`, c.schema, record.physical).Scan(&relkind)
		physicalExists := err == nil
		if err != nil && !errors.Is(err, sql.ErrNoRows) {
			return err
		}
		if physicalExists {
			if relkind != "r" {
				return fmt.Errorf("%w: physical collection is not a table", ErrConflict)
			}
			oid, err := c.lockCollectionTableOID(ctx, tx, record.physical, "ACCESS EXCLUSIVE")
			if err != nil {
				return err
			}
			var marker sql.NullString
			if err = tx.QueryRowContext(ctx, "SELECT pg_catalog.obj_description($1::oid,'pg_class')", oid).Scan(&marker); err != nil {
				return err
			}
			if !marker.Valid || marker.String != collectionTableIdentity(record.physical) {
				return fmt.Errorf("%w: physical collection identity mismatch", ErrConflict)
			}
			if err = protectCollectionViews(ctx, tx, oid); err != nil {
				return err
			}
		}
		sequence, err := c.lockCollectionSequence(ctx, tx, record)
		if err != nil {
			return err
		}
		function, hasBM25, err := collectionBM25Function(record)
		if err != nil {
			return err
		}
		if hasBM25 {
			if definition, exists := record.indexes[function.OutputField]; exists {
				function, specification, err := storedBM25Index(record, definition)
				if err != nil {
					return err
				}
				if physicalExists {
					if err = c.dropBM25CorpusTx(ctx, tx, record, function, definition, specification); err != nil {
						return err
					}
				} else if err = c.dropBM25CorpusIfExistsTx(ctx, tx, record, function, definition, specification); err != nil {
					return err
				}
			}
		}
		if physicalExists {
			if _, err = tx.ExecContext(ctx, "DROP TABLE "+c.relation(record.physical)+" RESTRICT"); err != nil {
				return err
			}
		}
		// DROP TABLE may already have removed the locked sequence via OWNED BY.
		if sequence != "" {
			if _, err = tx.ExecContext(ctx, "DROP SEQUENCE IF EXISTS "+sequence+" RESTRICT"); err != nil {
				return err
			}
		}
		_, err = tx.ExecContext(ctx, "DELETE FROM "+c.relation(catalogName)+" WHERE physical_name=$1", record.physical)
		return err
	})
}
