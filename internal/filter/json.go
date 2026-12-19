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
	"encoding/json"
	"fmt"
	"math"
	"strconv"
	"strings"

	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
	"github.com/milvus-io/milvus/client/v3/entity"
)

func (c *compiler) bind(value any, cast string) (string, error) {
	if len(c.args) >= 16384 {
		return "", invalid("parameter budget")
	}
	c.args = append(c.args, value)
	sql := fmt.Sprintf("$%d", len(c.args))
	if cast != "" {
		sql += "::" + cast
	}
	return sql, nil
}

func scalarCast(field *entity.Field) string {
	switch field.DataType {
	case entity.FieldTypeBool:
		return "boolean"
	case entity.FieldTypeInt8, entity.FieldTypeInt16:
		return "smallint"
	case entity.FieldTypeInt32:
		return "integer"
	case entity.FieldTypeInt64:
		return "bigint"
	case entity.FieldTypeFloat:
		return "real"
	case entity.FieldTypeDouble:
		return "double precision"
	case entity.FieldTypeVarChar:
		return "text"
	}
	return ""
}

func (c *compiler) path(n *node) (compiled, error) {
	base, err := c.build(n.children[0], nil)
	if err != nil {
		return compiled{}, err
	}
	key := n.children[1]
	if base.kind != "json" && base.kind != "array" {
		return compiled{}, invalid("subscript requires JSON or ARRAY")
	}
	if base.kind == "array" && key.kind != "number" {
		return compiled{}, invalid("ARRAY subscript requires integer")
	}
	var keyValue any = key.text
	cast := "text"
	if key.kind == "number" {
		index, err := strconv.ParseInt(key.text, 10, 32)
		if err != nil || index < 0 {
			return compiled{}, invalid("path index range")
		}
		keyValue = index
		cast = "integer"
	}
	if strings.ContainsRune(key.text, 0) {
		return compiled{}, invalid("NUL path key")
	}
	keySQL, err := c.bind(keyValue, cast)
	if err != nil {
		return compiled{}, err
	}
	raw := "(" + base.sql + " -> " + keySQL + ")"
	if base.kind == "json" {
		return compiled{sql: raw, kind: "json", hasField: base.hasField}, nil
	}
	field := &entity.Field{DataType: base.field.ElementType}
	kind := fieldKind(field)
	cast = scalarCast(field)
	if cast == "" {
		return compiled{}, fmt.Errorf("%w: ARRAY element type", ErrUnsupported)
	}
	jsonKind := kind
	if kind == "bool" {
		jsonKind = "boolean"
	}
	extracted := "(" + base.sql + " ->> " + keySQL + ")"
	sql := "(CASE WHEN jsonb_typeof(" + raw + ") = '" + jsonKind + "' THEN " + extracted + "::" + cast + " ELSE NULL END)"
	return compiled{sql: sql, kind: kind, field: field, hasField: base.hasField}, nil
}

func (c *compiler) isJSON(n *node) bool {
	switch n.kind {
	case "field":
		f := c.fields[n.text]
		return (f != nil && f.DataType == entity.FieldTypeJSON) || (f == nil && c.dynamic)
	case "path":
		return c.isJSON(n.children[0])
	}
	return false
}

// jsonLiteral accepts only data nodes, never expressions or column references.
// Numbers remain decimal text until JSONB input, preserving all int64 digits.
func (c *compiler) jsonLiteral(input *node, hint *entity.Field, depth int) (any, error) {
	if depth > 64 {
		return nil, invalid("JSON literal depth budget")
	}
	n, err := c.resolve(input)
	if err != nil {
		return nil, err
	}
	switch n.kind {
	case "list":
		if hint != nil {
			return nil, invalid("ARRAY element must be scalar")
		}
		list := make([]any, len(n.children))
		for i, child := range n.children {
			list[i], err = c.jsonLiteral(child, nil, depth+1)
			if err != nil {
				return nil, err
			}
		}
		return list, nil
	case "null":
		return nil, invalid("NULL literal requires IS NULL or IS NOT NULL")
	case "number", "string", "bool":
		// Reuse scalar range/type validation without allocating a SQL parameter.
		count := len(c.args)
		_, err := c.literal(n, hint)
		c.args = c.args[:count]
		if err != nil {
			return nil, err
		}
		switch n.kind {
		case "number":
			if hint != nil && hint.DataType == entity.FieldTypeFloat {
				number, err := strconv.ParseFloat(n.text, 64)
				if err != nil || math.Abs(number) > math.MaxFloat32 {
					return nil, invalid("float32 literal range")
				}
				return json.Number(strconv.FormatFloat(float64(float32(number)), 'g', -1, 32)), nil
			}
			return json.Number(normalizeJSONNumber(n.text)), nil
		case "string":
			return n.text, nil
		default:
			return n.text == "true", nil
		}
	default:
		return nil, invalid("JSON operand must be a literal or template value")
	}
}

func (c *compiler) bindJSON(input *node, hint *entity.Field) (compiled, error) {
	value, err := c.jsonLiteral(input, hint, 0)
	if err != nil {
		return compiled{}, err
	}
	data, err := json.Marshal(value)
	if err != nil {
		return compiled{}, invalid("JSON literal encoding")
	}
	sql, err := c.bind(string(data), "jsonb")
	if err != nil {
		return compiled{}, err
	}
	kind := "null"
	switch value.(type) {
	case string:
		kind = "string"
	case bool:
		kind = "boolean"
	case json.Number:
		kind = "number"
	case []any:
		kind = "array"
	}
	return compiled{sql: sql, kind: kind}, nil
}

func (c *compiler) function(n *node) (compiled, error) {
	name := n.text
	switch name {
	case "array_length":
		if len(n.children) != 1 {
			return compiled{}, invalid("array_length requires one argument")
		}
		target, err := c.build(n.children[0], nil)
		if err != nil {
			return compiled{}, err
		}
		if target.kind != "array" {
			return compiled{}, invalid("array_length requires declared ARRAY")
		}
		return compiled{sql: "jsonb_array_length(" + target.sql + ")", kind: "number", field: &entity.Field{DataType: entity.FieldTypeInt64}, hasField: target.hasField}, nil
	case "json_contains", "json_contains_all", "json_contains_any", "array_contains", "array_contains_all", "array_contains_any":
		return c.contains(n)
	default:
		return compiled{}, fmt.Errorf("%w: function %s", ErrUnsupported, name)
	}
}

func (c *compiler) contains(n *node) (compiled, error) {
	parameterStart := len(c.args)
	if len(n.children) != 2 {
		return compiled{}, invalid("contains requires two arguments")
	}
	target, err := c.build(n.children[0], nil)
	if err != nil {
		return compiled{}, err
	}
	isArray := strings.HasPrefix(n.text, "array_")
	expected := "json"
	if isArray {
		expected = "array"
	}
	if target.kind != expected {
		return compiled{}, invalid("contains target type")
	}
	var hint *entity.Field
	if isArray {
		hint = &entity.Field{DataType: target.field.ElementType}
		if scalarCast(hint) == "" {
			return compiled{}, fmt.Errorf("%w: ARRAY element type", ErrUnsupported)
		}
	}
	values, err := c.resolve(n.children[1])
	if err != nil {
		return compiled{}, err
	}
	all := strings.HasSuffix(n.text, "_all")
	anyMode := strings.HasSuffix(n.text, "_any")
	items := []*node{values}
	if all || anyMode {
		if values.kind != "list" {
			return compiled{}, invalid("contains_all/any requires a list")
		}
		items = values.children
	}
	if len(items) == 0 {
		truth := "FALSE"
		if all {
			truth = "TRUE"
		}
		if isArray {
			// Nullable ARRAY must stay unknown even for an empty condition.
			sql := "(CASE WHEN " + target.sql + " IS NOT NULL THEN " + truth + " ELSE NULL END)"
			return compiled{sql: sql, kind: "bool", hasField: target.hasField}, nil
		}
		// JSON empty all/any are constants, including a missing target. Reclaim
		// target-path parameters because the resulting SQL no longer refers to it.
		c.args = c.args[:parameterStart]
		return compiled{sql: truth, kind: "bool", truth: knownTruth(all), hasConst: true, constVal: all}, nil
	}

	// Keep list compilation bounded: one bound JSON array, independent of its
	// element count. Equality still compares complete elements, including arrays.
	element := pq.QuoteIdentifier("_og_element") + "." + pq.QuoteIdentifier("value")
	targetRows := "jsonb_array_elements(CASE WHEN jsonb_typeof(" + target.sql + ") = 'array' THEN " + target.sql + " ELSE '[]'::jsonb END) AS " + pq.QuoteIdentifier("_og_element") + "(" + pq.QuoteIdentifier("value") + ")"
	var predicate string
	if all || anyMode {
		data := make([]any, len(items))
		for i, item := range items {
			data[i], err = c.jsonLiteral(item, hint, 0)
			if err != nil {
				return compiled{}, err
			}
		}
		encoded, err := json.Marshal(data)
		if err != nil {
			return compiled{}, invalid("JSON list encoding")
		}
		parameter, err := c.bind(string(encoded), "jsonb")
		if err != nil {
			return compiled{}, err
		}
		needed := pq.QuoteIdentifier("_og_needed") + "." + pq.QuoteIdentifier("value")
		neededRows := "jsonb_array_elements(" + parameter + ") AS " + pq.QuoteIdentifier("_og_needed") + "(" + pq.QuoteIdentifier("value") + ")"
		match := "EXISTS (SELECT 1 FROM " + targetRows + " WHERE " + element + " = " + needed + ")"
		if all {
			predicate = "NOT EXISTS (SELECT 1 FROM " + neededRows + " WHERE NOT " + match + ")"
		} else {
			predicate = "EXISTS (SELECT 1 FROM " + neededRows + " WHERE " + match + ")"
		}
	} else {
		value, err := c.bindJSON(items[0], hint)
		if err != nil {
			return compiled{}, err
		}
		predicate = "EXISTS (SELECT 1 FROM " + targetRows + " WHERE " + element + " = " + value.sql + ")"
	}
	sql := "(CASE WHEN jsonb_typeof(" + target.sql + ") = 'array' THEN " + predicate + " ELSE NULL END)"
	return compiled{sql: sql, kind: "bool", hasField: true}, nil
}

func (c *compiler) jsonBinary(n *node) (compiled, error) {
	parameterStart := len(c.args)
	op := n.text
	leftNode, rightNode := n.children[0], n.children[1]
	if !c.isJSON(leftNode) {
		if op == "in" || op == "not in" || op == "like" {
			return compiled{}, invalid("JSON operand position")
		}
		leftNode, rightNode = rightNode, leftNode
		switch op {
		case ">":
			op = "<"
		case ">=":
			op = "<="
		case "<":
			op = ">"
		case "<=":
			op = ">="
		}
	}
	left, err := c.build(leftNode, nil)
	if err != nil {
		return compiled{}, err
	}
	if op == "in" || op == "not in" {
		values, err := c.resolve(rightNode)
		if err != nil {
			return compiled{}, err
		}
		if values.kind != "list" {
			return compiled{}, invalid("in requires a list")
		}
		if len(values.children) == 0 {
			val := op == "not in"
			sql := "FALSE"
			if val {
				sql = "TRUE"
			}
			c.args = c.args[:parameterStart]
			return compiled{sql: sql, kind: "bool", truth: knownTruth(val), hasConst: true, constVal: val}, nil
		}
		params := make([]string, len(values.children))
		kinds := []string{}
		seen := map[string]bool{}
		for i, item := range values.children {
			value, err := c.bindJSON(item, nil)
			if err != nil {
				return compiled{}, err
			}
			if value.kind == "array" || value.kind == "null" {
				return compiled{}, invalid("JSON in requires nonnull scalar elements")
			}
			params[i] = value.sql
			if !seen[value.kind] {
				seen[value.kind] = true
				kinds = append(kinds, "'"+value.kind+"'")
			}
		}
		sql := "(CASE WHEN jsonb_typeof(" + left.sql + ") IN (" + strings.Join(kinds, ",") + ") THEN " + left.sql + " " + strings.ToUpper(op) + " (" + strings.Join(params, ",") + ") ELSE NULL END)"
		return compiled{sql: sql, kind: "bool", hasField: true}, nil
	}
	rightResolved, err := c.resolve(rightNode)
	if err != nil {
		return compiled{}, err
	}
	if op == "is" || op == "is not" {
		if rightResolved.kind != "null" {
			return compiled{}, invalid("is requires null")
		}
		sql := "(" + left.sql + " IS NULL OR " + left.sql + " = 'null'::jsonb)"
		if op == "is not" {
			sql = "(" + left.sql + " IS NOT NULL AND " + left.sql + " <> 'null'::jsonb)"
		}
		return compiled{sql: sql, kind: "bool", hasField: true}, nil
	}
	if op != "==" && op != "!=" && op != "<" && op != "<=" && op != ">" && op != ">=" && op != "like" {
		return compiled{}, fmt.Errorf("%w: JSON operator %s", ErrUnsupported, op)
	}
	var right compiled
	isPath := c.isJSON(rightNode)
	if isPath {
		right, err = c.build(rightNode, nil)
		if err != nil {
			return compiled{}, err
		}
	} else {
		right, err = c.bindJSON(rightResolved, nil)
		if err != nil {
			return compiled{}, err
		}
		if right.kind == "array" {
			return compiled{}, fmt.Errorf("%w: JSON array comparison", ErrUnsupported)
		}
	}
	if op == "==" {
		op = "="
	}
	if op == "!=" {
		op = "<>"
	}
	if right.kind == "null" {
		if op != "=" && op != "<>" {
			return compiled{}, invalid("JSON null comparison")
		}
		return compiled{sql: "(" + left.sql + " " + op + " " + right.sql + ")", kind: "bool", hasField: true}, nil
	}
	guard := "jsonb_typeof(" + left.sql + ") = "
	if isPath {
		guard += "jsonb_typeof(" + right.sql + ")"
	} else {
		guard += "'" + right.kind + "'"
	}
	leftSQL, rightSQL := left.sql, right.sql
	if op == "like" {
		if isPath || right.kind != "string" {
			return compiled{}, invalid("JSON like requires a literal string pattern")
		}
		leftSQL = "(('[' || " + leftSQL + "::text || ']')::jsonb ->> 0)"
		rightSQL = "(('[' || " + rightSQL + "::text || ']')::jsonb ->> 0)"
	} else if op != "=" && op != "<>" {
		if right.kind == "boolean" {
			return compiled{}, invalid("boolean ordering")
		}
		if isPath {
			guard += " AND jsonb_typeof(" + left.sql + ") IN ('number','string')"
		}
	}
	return compiled{sql: "(CASE WHEN " + guard + " THEN " + leftSQL + " " + strings.ToUpper(op) + " " + rightSQL + " ELSE NULL END)", kind: "bool", hasField: true}, nil
}

func normalizeJSONNumber(text string) string {
	exponent := ""
	if i := strings.IndexAny(text, "eE"); i >= 0 {
		exponent, text = text[i:], text[:i]
	}
	sign := ""
	if strings.HasPrefix(text, "-") {
		sign, text = "-", text[1:]
	}
	parts := strings.SplitN(text, ".", 2)
	whole := strings.TrimLeft(parts[0], "0")
	if whole == "" {
		whole = "0"
	}
	if len(parts) == 2 {
		fraction := parts[1]
		if fraction == "" {
			fraction = "0"
		}
		whole += "." + fraction
	}
	return sign + whole + exponent
}
