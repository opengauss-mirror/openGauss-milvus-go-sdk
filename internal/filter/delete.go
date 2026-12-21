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

import "github.com/milvus-io/milvus/client/v3/entity"

// CompileDelete compiles the predicate and classifies it using the same AST.
func CompileDelete(schema *entity.Schema, expression string, templates map[string]any) (sql string, args, keys []any, direct, always bool, err error) {
	result, args, root, err := compileExpression(schema, expression, templates)
	if err != nil {
		return
	}
	sql = result.sql
	always = result.truth == trueTruth
	if root == nil || root.kind != "binary" || root.text != "in" {
		return
	}
	pk := schema.PKField()
	if pk == nil || root.children[0].kind != "field" || root.children[0].text != pk.Name {
		return
	}
	c := compiler{templates: templates, used: map[string]bool{}}
	list, e := c.resolve(root.children[1])
	if e != nil {
		err = e
		return
	}
	if list.kind != "list" {
		return
	}
	for _, item := range list.children {
		n, e := c.resolve(item)
		if e != nil {
			err = e
			return
		}
		if n.kind != "number" && n.kind != "string" {
			return
		}
		if _, e = c.literal(n, pk); e != nil {
			err = e
			return
		}
	}
	return sql, args, c.args, true, always, nil
}
