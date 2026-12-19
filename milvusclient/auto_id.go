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
	"fmt"
	"strconv"

	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
)

const (
	varCharDecimalAutoIDMinLength = 20
	varCharBase36ExactMaxLength   = 12
)

// varCharAutoIDCapacity returns the exact number of unique lowercase base36
// keys (0-9a-z) that fit in maxLength characters when 1 <= maxLength <= 12.
func varCharAutoIDCapacity(maxLength int) (int64, bool) {
	if maxLength < 1 || maxLength > varCharBase36ExactMaxLength {
		return 0, false
	}
	capacity := int64(1)
	for i := 0; i < maxLength; i++ {
		capacity *= 36
	}
	return capacity, true
}

// formatVarCharAutoID formats a positive sequence value (starting at 1) into a
// VARCHAR primary key: decimal for max_length >= 20 (matching native Milvus),
// and lowercase base36 (0-9a-z, zero-based id-1) for max_length < 20 to expand
// the unique key space without table locks.
func formatVarCharAutoID(id int64, maxLength int) (string, error) {
	if maxLength < 1 {
		return "", fmt.Errorf("%w: invalid VARCHAR primary key max_length", ErrConflict)
	}
	if id < 1 {
		return "", fmt.Errorf("%w: invalid AutoID sequence value", ErrConflict)
	}
	var encoded string
	if maxLength >= varCharDecimalAutoIDMinLength {
		encoded = strconv.FormatInt(id, 10)
	} else {
		encoded = strconv.FormatInt(id-1, 36)
	}
	if len(encoded) > maxLength {
		return "", fmt.Errorf("%w: VARCHAR AutoID capacity exhausted for max_length %d", ErrInvalidArgument, maxLength)
	}
	return encoded, nil
}

func (c *Client) automaticIDs(ctx context.Context, tx *sql.Tx, record *collectionRecord, count int) (column.Column, error) {
	pk := record.collection.Schema.PKField()
	result, err := emptyColumn(pk)
	if err != nil {
		return nil, err
	}
	var maxLength int
	if pk.DataType == entity.FieldTypeVarChar {
		maxLength, err = strconv.Atoi(pk.TypeParams["max_length"])
		if err != nil || maxLength < 1 {
			return nil, fmt.Errorf("%w: missing VARCHAR primary key max_length", ErrConflict)
		}
		if capacity, bounded := varCharAutoIDCapacity(maxLength); bounded && int64(count) > capacity {
			return nil, fmt.Errorf("%w: VARCHAR AutoID capacity exhausted for max_length %d", ErrInvalidArgument, maxLength)
		}
	}
	query := "SELECT nextval($1::regclass) FROM generate_series(1,$2) AS ordinal ORDER BY ordinal"
	rows, err := tx.QueryContext(ctx, query, c.relation(record.physical+"_auto"), count)
	if err != nil {
		var pe *pq.Error
		if errors.As(err, &pe) && string(pe.Code) == "2200H" {
			return nil, fmt.Errorf("%w: AutoID sequence capacity exhausted", ErrInvalidArgument)
		}
		return nil, err
	}
	defer rows.Close()
	for rows.Next() {
		var id int64
		if err = rows.Scan(&id); err != nil {
			return nil, err
		}
		var value any = id
		if pk.DataType == entity.FieldTypeVarChar {
			value, err = formatVarCharAutoID(id, maxLength)
			if err != nil {
				return nil, err
			}
		}
		if err = result.AppendValue(value); err != nil {
			return nil, err
		}
	}
	if err = rows.Err(); err != nil {
		var pe *pq.Error
		if errors.As(err, &pe) && string(pe.Code) == "2200H" {
			return nil, fmt.Errorf("%w: AutoID sequence capacity exhausted", ErrInvalidArgument)
		}
		return nil, err
	}
	if result.Len() != count {
		return nil, fmt.Errorf("unexpected AutoID count")
	}
	return result, nil
}
