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
	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
	"sort"
	"strconv"
)

func beginANNSettings(ctx context.Context, tx *sql.Tx, spec annSearchSpec, scoped bool) (func() error, error) {
	keys := make([]string, 0, len(spec.Settings))
	for key := range spec.Settings {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	values := make([]string, len(keys))
	for i, key := range keys {
		value := spec.Settings[key]
		upper := 1000000
		if key == "ivfflat_probes" {
			upper = 32768
		} else if key != "hnsw_ef_search" {
			return nil, fmt.Errorf("%w: unknown ANN setting", ErrUnsupported)
		}
		n, err := strconv.Atoi(value)
		if err != nil || n < 1 || n > upper || strconv.Itoa(n) != value {
			return nil, fmt.Errorf("%w: invalid ANN setting", ErrInvalidArgument)
		}
		values[i] = value
	}
	return beginLocalSettings(ctx, tx, keys, values, scoped)
}

func beginLocalSettings(ctx context.Context, tx *sql.Tx, keys, values []string, scoped bool) (func() error, error) {
	var previous []string
	if scoped {
		previous = make([]string, len(keys))
		for i, key := range keys {
			if err := tx.QueryRowContext(ctx, "SELECT pg_catalog.current_setting($1)", key).Scan(&previous[i]); err != nil {
				return nil, err
			}
		}
	}
	for i, key := range keys {
		if _, err := tx.ExecContext(ctx, "SET LOCAL "+pq.QuoteIdentifier(key)+" = "+pq.QuoteLiteral(values[i])); err != nil {
			return nil, err
		}
	}
	return func() error {
		for i := len(previous) - 1; i >= 0; i-- {
			if _, err := tx.ExecContext(ctx, "SET LOCAL "+pq.QuoteIdentifier(keys[i])+" = "+pq.QuoteLiteral(previous[i])); err != nil {
				return err
			}
		}
		return nil
	}, nil
}
