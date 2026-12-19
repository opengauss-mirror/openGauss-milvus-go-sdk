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
)

func (c *Client) lockBM25WriteIfNeededTx(ctx context.Context, tx *sql.Tx, record *collectionRecord) error {
	_, present, err := collectionBM25Function(record)
	if err != nil {
		return err
	}
	if !present {
		return c.lockCollectionTable(ctx, tx, record.physical, "ACCESS SHARE")
	}
	return c.lockBM25SourceTx(ctx, tx, record, true, 0)
}

func (c *Client) refreshBM25IfIndexedTx(ctx context.Context, tx *sql.Tx, record *collectionRecord) error {
	function, present, err := collectionBM25Function(record)
	if err != nil || !present {
		return err
	}
	definition, exists := record.indexes[function.OutputField]
	if !exists {
		return nil
	}
	function, specification, err := storedBM25Index(record, definition)
	if err != nil {
		return err
	}
	return c.refreshLockedBM25CorpusTx(ctx, tx, record, function, definition, specification)
}
