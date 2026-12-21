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

package filter

import (
	"github.com/stretchr/testify/require"
	"reflect"
	"testing"
)

func TestDeletePlanRecognizesKeysAndConstantTrue(t *testing.T) {
	sql, args, keys, direct, always, err := CompileDelete(schema(), "id in {keys}", map[string]any{"keys": []int64{1, 999, 999}})
	want := []any{int64(1), int64(999), int64(999)}
	require.Falsef(t, err != nil || !direct || always || sql != `("f100" IN ($1,$2,$3))` || !reflect.DeepEqual(args, want) || !reflect.DeepEqual(keys, want), "%v %v %v %v %v %v", sql, args, keys, direct, always, err)
	_, _, keys, direct, always, err = CompileDelete(schema(), "id > 0 or true", nil)
	require.Falsef(t, err != nil || direct || !always || len(keys) != 0, "%v %v %v %v", keys, direct, always, err)
	sql, args, keys, direct, always, err = CompileDelete(schema(), "id in [1] and age > 0", nil)
	require.Falsef(t, err != nil || direct || always || len(keys) != 0 || sql != `(("f100" IN ($1)) AND ("f101" > $2))` || !reflect.DeepEqual(args, []any{int64(1), int64(0)}), "%v %v %v %v %v %v", sql, args, keys, direct, always, err)
}
