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
	"fmt"
	pq "gitcode.com/opengauss/openGauss-connector-go-pq"
	"github.com/milvus-io/milvus/client/v3/entity"
	"math"
	"math/big"
	"reflect"
	"strconv"
	"strings"
	"unicode/utf8"
)

type compiler struct {
	fields    map[string]*entity.Field
	templates map[string]any
	used      map[string]bool
	args      []any
	depth     int
	dynamic   bool
}
type compiled struct {
	sql, kind string
	field     *entity.Field
	truth     booleanTruth
	hasField  bool
	hasConst  bool
	constVal  any
}

type booleanTruth int8

const (
	unknownTruth booleanTruth = iota
	falseTruth
	trueTruth
)

func (x compiled) constValue() (any, bool) {
	if x.truth != unknownTruth {
		return x.truth == trueTruth, true
	}
	if !x.hasField && x.hasConst {
		return x.constVal, true
	}
	return nil, false
}

func knownTruth(value bool) booleanTruth {
	if value {
		return trueTruth
	}
	return falseTruth
}

func Compile(schema *entity.Schema, expression string, templates map[string]any) (string, []any, error) {
	result, args, _, err := compileExpression(schema, expression, templates)
	return result.sql, args, err
}

func compileExpression(schema *entity.Schema, expression string, templates map[string]any) (compiled, []any, *node, error) {
	if schema == nil {
		return compiled{}, nil, nil, invalid("nil schema")
	}
	if len(expression) > 65536 {
		return compiled{}, nil, nil, invalid("expression size budget")
	}
	if strings.TrimSpace(expression) == "" {
		if len(templates) > 0 {
			return compiled{}, nil, nil, invalid("unused template")
		}
		return compiled{sql: "TRUE", truth: trueTruth, hasConst: true, constVal: true}, nil, nil, nil
	}
	tokens, err := tokenize(expression)
	if err != nil {
		return compiled{}, nil, nil, err
	}
	p := parser{tokens: tokens}
	root, err := p.expression(1)
	if err != nil {
		return compiled{}, nil, nil, err
	}
	if p.peek().kind != "eof" {
		return compiled{}, nil, nil, invalid("trailing expression")
	}
	c := compiler{fields: map[string]*entity.Field{}, templates: templates, used: map[string]bool{}, dynamic: schema.EnableDynamicField}
	for _, field := range schema.Fields {
		if field == nil || field.Name == "" || strings.ContainsRune(field.Name, 0) {
			return compiled{}, nil, nil, invalid("invalid schema field")
		}
		if _, exists := c.fields[field.Name]; exists {
			return compiled{}, nil, nil, invalid("duplicate schema field")
		}
		c.fields[field.Name] = field
	}
	result, err := c.build(root, nil)
	if err != nil {
		return compiled{}, nil, nil, err
	}
	if result.kind != "bool" {
		return compiled{}, nil, nil, invalid("filter must be boolean")
	}
	if len(c.used) != len(templates) {
		return compiled{}, nil, nil, invalid("unused template")
	}
	return result, c.args, root, nil
}
func fieldKind(field *entity.Field) string {
	if field == nil {
		return ""
	}
	switch field.DataType {
	case entity.FieldTypeBool:
		return "bool"
	case entity.FieldTypeInt8, entity.FieldTypeInt16, entity.FieldTypeInt32, entity.FieldTypeInt64, entity.FieldTypeFloat, entity.FieldTypeDouble:
		return "number"
	case entity.FieldTypeVarChar:
		return "string"
	case entity.FieldTypeJSON:
		return "json"
	case entity.FieldTypeArray:
		return "array"
	}
	return "unsupported"
}
func (c *compiler) infer(n *node) *entity.Field {
	if n.kind == "field" {
		f := c.fields[n.text]
		if f != nil && fieldKind(f) != "json" && fieldKind(f) != "array" {
			return f
		}
		return nil
	}
	if n.kind == "function" {
		if n.text == "array_length" {
			return &entity.Field{DataType: entity.FieldTypeInt64}
		}
		return nil
	}
	if n.kind == "path" {
		base := n.children[0]
		if base.kind == "field" {
			if f := c.fields[base.text]; f != nil && f.DataType == entity.FieldTypeArray {
				return &entity.Field{DataType: f.ElementType}
			}
		}
		return nil
	}
	for _, child := range n.children {
		if f := c.infer(child); f != nil {
			return f
		}
	}
	return nil
}
func (c *compiler) resolve(n *node) (*node, error) {
	if n.kind != "template" {
		return n, nil
	}
	value, ok := c.templates[n.text]
	if !ok {
		return nil, invalid("missing template")
	}
	c.used[n.text] = true
	return valueNode(value)
}
func valueNode(value any) (*node, error) {
	budget := 32768
	return valueNodeBounded(value, 0, &budget)
}
func valueNodeBounded(value any, depth int, budget *int) (*node, error) {
	*budget--
	if depth > 64 || *budget < 0 {
		return nil, invalid("template value budget")
	}
	if value == nil {
		return &node{kind: "null"}, nil
	}
	switch v := value.(type) {
	case string:
		if !utf8.ValidString(v) || strings.ContainsRune(v, 0) {
			return nil, invalid("NUL string")
		}
		return &node{kind: "string", text: v}, nil
	case bool:
		return &node{kind: "bool", text: strconv.FormatBool(v)}, nil
	}
	r := reflect.ValueOf(value)
	switch r.Kind() {
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		return &node{kind: "number", text: strconv.FormatInt(r.Int(), 10)}, nil
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
		if r.Uint() > math.MaxInt64 {
			return nil, invalid("integer template range")
		}
		return &node{kind: "number", text: strconv.FormatUint(r.Uint(), 10)}, nil
	case reflect.Float32, reflect.Float64:
		v := r.Float()
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return nil, invalid("nonfinite template")
		}
		return &node{kind: "number", text: strconv.FormatFloat(v, 'g', -1, r.Type().Bits())}, nil
	case reflect.Slice, reflect.Array:
		if r.Len() > 16384 {
			return nil, invalid("template list budget")
		}
		list := &node{kind: "list"}
		for i := 0; i < r.Len(); i++ {
			n, err := valueNodeBounded(r.Index(i).Interface(), depth+1, budget)
			if err != nil {
				return nil, err
			}
			list.children = append(list.children, n)
		}
		return list, nil
	default:
		return nil, invalid("template value type")
	}
}
func (c *compiler) literal(n *node, hint *entity.Field) (compiled, error) {
	result := compiled{kind: n.kind}
	var value any
	if n.kind == "null" {
		result.sql = "NULL"
		result.hasConst = true
		return result, nil
	}
	kind := fieldKind(hint)
	if kind != "" && kind != n.kind {
		return result, invalid("literal type does not match field")
	}
	switch n.kind {
	case "string":
		if !utf8.ValidString(n.text) || strings.ContainsRune(n.text, 0) {
			return result, invalid("NUL string")
		}
		value = n.text
	case "bool":
		value = n.text == "true"
		result.truth = knownTruth(n.text == "true")
	case "number":
		integer := !strings.ContainsAny(n.text, ".eE")
		if hint != nil && hint.DataType != entity.FieldTypeFloat && hint.DataType != entity.FieldTypeDouble {
			if !integer {
				return result, invalid("integer field requires integer literal")
			}
			bits := 64
			switch hint.DataType {
			case entity.FieldTypeInt8:
				bits = 8
			case entity.FieldTypeInt16:
				bits = 16
			case entity.FieldTypeInt32:
				bits = 32
			}
			v, err := strconv.ParseInt(n.text, 10, bits)
			if err != nil {
				return result, invalid("integer literal range")
			}
			value = v
		} else if integer {
			v, err := strconv.ParseInt(n.text, 10, 64)
			if err != nil {
				return result, invalid("integer literal range")
			}
			value = v
		} else {
			v, err := strconv.ParseFloat(n.text, 64)
			if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
				return result, invalid("number literal")
			}
			value = v
		}
	default:
		return result, invalid("literal")
	}
	if hint != nil && hint.DataType == entity.FieldTypeFloat && n.kind == "number" {
		f, err := strconv.ParseFloat(n.text, 64)
		if err != nil || math.Abs(f) > math.MaxFloat32 {
			return result, invalid("float32 literal range")
		}
	}
	cast := ""
	if hint == nil {
		switch value.(type) {
		case string:
			cast = "text"
		case bool:
			cast = "boolean"
		case int64:
			cast = "bigint"
		case float64:
			cast = "double precision"
		}
	}
	sql, err := c.bind(value, cast)
	if err != nil {
		return result, err
	}
	result.sql = sql
	result.field = hint
	result.hasConst = true
	result.constVal = value
	if result.field == nil && n.kind == "number" {
		kind := entity.FieldTypeDouble
		if _, ok := value.(int64); ok {
			kind = entity.FieldTypeInt64
		}
		result.field = &entity.Field{DataType: kind}
	}
	return result, nil
}
func (c *compiler) build(input *node, hint *entity.Field) (compiled, error) {
	c.depth++
	defer func() { c.depth-- }()
	if c.depth > 64 {
		return compiled{}, invalid("expression depth budget")
	}
	n, err := c.resolve(input)
	if err != nil {
		return compiled{}, err
	}
	switch n.kind {
	case "field":
		field := c.fields[n.text]
		if field == nil {
			if c.dynamic && !strings.HasPrefix(n.text, "_og_") {
				key, err := c.bind(n.text, "text")
				if err != nil {
					return compiled{}, err
				}
				return compiled{sql: "(" + pq.QuoteIdentifier("_og_dynamic") + " -> " + key + ")", kind: "json", hasField: true}, nil
			}
			return compiled{}, invalid("unknown field")
		}
		kind := fieldKind(field)
		if kind == "unsupported" {
			return compiled{}, fmt.Errorf("%w: field type", ErrUnsupported)
		}
		column := "f" + strconv.FormatInt(field.ID, 10)
		return compiled{sql: pq.QuoteIdentifier(column), kind: kind, field: field, hasField: true}, nil
	case "string", "number", "bool", "null":
		return c.literal(n, hint)
	case "unary":
		value, err := c.build(n.children[0], hint)
		if err != nil {
			return compiled{}, err
		}
		if n.text == "EXISTS" {
			if value.kind != "json" {
				return compiled{}, invalid("EXISTS requires a JSON field or path")
			}
			return compiled{sql: "(" + value.sql + " IS NOT NULL)", kind: "bool", hasField: value.hasField}, nil
		}
		expected := "number"
		if n.text == "NOT" {
			expected = "bool"
			if value.truth != unknownTruth {
				value.truth = knownTruth(value.truth == falseTruth)
				value.hasConst = true
				value.constVal = value.truth == trueTruth
			} else {
				value.hasConst = false
				value.constVal = nil
			}
		} else if !value.hasField && value.hasConst {
			if n.text == "-" {
				switch v := value.constVal.(type) {
				case int64:
					if v == math.MinInt64 {
						value.hasConst = false
						value.constVal = nil
					} else {
						value.constVal = -v
					}
				case float64:
					value.constVal = -v
				default:
					value.hasConst = false
					value.constVal = nil
				}
			}
		} else {
			value.hasConst = false
			value.constVal = nil
		}
		if value.kind != expected {
			return compiled{}, invalid("unary operand type")
		}
		value.sql = "(" + n.text + " " + value.sql + ")"
		return value, nil
	case "binary":
		return c.binary(n)
	case "path":
		return c.path(n)
	case "function":
		return c.function(n)
	default:
		return compiled{}, invalid("unexpected list")
	}
}
func (c *compiler) binary(n *node) (compiled, error) {
	parameterStart := len(c.args)
	result := compiled{}
	op := n.text
	leftNode, rightNode := n.children[0], n.children[1]
	if op == "and" || op == "&&" || op == "or" || op == "||" {
		left, err := c.build(leftNode, nil)
		if err != nil {
			return result, err
		}
		right, err := c.build(rightNode, nil)
		if err != nil {
			return result, err
		}
		if left.kind != "bool" || right.kind != "bool" {
			return result, invalid("logical operand type")
		}
		if op == "&&" {
			op = "and"
		}
		if op == "||" {
			op = "or"
		}
		truth := unknownTruth
		switch op {
		case "and":
			if left.truth == falseTruth || right.truth == falseTruth {
				truth = falseTruth
			} else if left.truth == trueTruth && right.truth == trueTruth {
				truth = trueTruth
			}
		case "or":
			if left.truth == trueTruth || right.truth == trueTruth {
				truth = trueTruth
			} else if left.truth == falseTruth && right.truth == falseTruth {
				truth = falseTruth
			}
		}
		hasField := left.hasField || right.hasField
		res := compiled{sql: "(" + left.sql + " " + strings.ToUpper(op) + " " + right.sql + ")", kind: "bool", truth: truth, hasField: hasField}
		if truth != unknownTruth {
			res.hasConst = true
			res.constVal = truth == trueTruth
		}
		return res, nil
	}
	if c.isJSON(leftNode) || c.isJSON(rightNode) {
		return c.jsonBinary(n)
	}
	left, err := c.build(leftNode, c.infer(rightNode))
	if err != nil {
		return result, err
	}
	if op == "in" || op == "not in" {
		list, err := c.resolve(rightNode)
		if err != nil {
			return result, err
		}
		if list.kind != "list" {
			return result, invalid("in requires a list")
		}
		if len(list.children) == 0 {
			val := op == "not in"
			sql := "FALSE"
			if val {
				sql = "TRUE"
			}
			c.args = c.args[:parameterStart]
			return compiled{sql: sql, kind: "bool", truth: knownTruth(val), hasConst: true, constVal: val}, nil
		}
		params := make([]string, len(list.children))
		hasField := left.hasField
		leftConst, allConst := left.constValue()
		constItems := make([]any, 0, len(list.children))
		itemHint := left.field
		if !left.hasField {
			itemHint = nil
		}
		for i, item := range list.children {
			value, err := c.build(item, itemHint)
			if err != nil {
				return result, err
			}
			if value.kind != left.kind || value.kind == "null" {
				return result, invalid("in element type")
			}
			if value.hasField {
				hasField = true
			}
			if allConst {
				if itemConst, ok := value.constValue(); ok {
					constItems = append(constItems, itemConst)
				} else {
					allConst = false
				}
			}
			params[i] = value.sql
		}
		res := compiled{sql: "(" + left.sql + " " + strings.ToUpper(op) + " (" + strings.Join(params, ",") + "))", kind: "bool", hasField: hasField}
		if allConst {
			matched := false
			ok := true
			for _, itemVal := range constItems {
				eq, eqOK := evalConstComparison("==", leftConst, itemVal)
				if !eqOK {
					ok = false
					break
				}
				if eq {
					matched = true
					break
				}
			}
			if ok {
				val := matched
				if op == "not in" {
					val = !matched
				}
				res.truth = knownTruth(val)
				res.hasConst = true
				res.constVal = val
			}
		}
		return res, nil
	}
	rightHint := left.field
	if !left.hasField {
		rightHint = nil
	}
	right, err := c.build(rightNode, rightHint)
	if err != nil {
		return result, err
	}
	if right.kind == "null" || left.kind == "null" {
		var value compiled
		if left.kind == "null" {
			value = right
		} else {
			value = left
		}
		if op == "is" {
			op = "IS NULL"
		} else if op == "is not" {
			op = "IS NOT NULL"
		} else {
			return result, invalid("null comparison")
		}
		hasField := left.hasField || right.hasField
		res := compiled{sql: "(" + value.sql + " " + op + ")", kind: "bool", hasField: hasField}
		if constVal, ok := value.constValue(); ok {
			isNull := constVal == nil
			val := isNull
			if op == "IS NOT NULL" {
				val = !isNull
			}
			res.truth = knownTruth(val)
			res.hasConst = true
			res.constVal = val
		}
		return res, nil
	}
	if left.kind == "array" || right.kind == "array" {
		return result, fmt.Errorf("%w: whole ARRAY comparison", ErrUnsupported)
	}
	if op == "+" || op == "-" || op == "*" || op == "/" || op == "%" || op == "**" {
		if left.kind != "number" || right.kind != "number" {
			return result, invalid("arithmetic operand type")
		}
		sql := "(" + left.sql + " " + op + " " + right.sql + ")"
		if op == "**" {
			sql = "power(" + left.sql + "," + right.sql + ")"
		}
		intDiv := op == "/" && integerField(left.field) && integerField(right.field)
		if intDiv {
			sql = "pg_catalog.div((" + left.sql + ")::numeric,(" + right.sql + ")::numeric)::bigint"
		}
		field := left.field
		if field == nil {
			field = right.field
		}
		if intDiv {
			field = &entity.Field{DataType: entity.FieldTypeInt64}
		}
		hasField := left.hasField || right.hasField
		res := compiled{sql: sql, kind: "number", field: field, hasField: hasField}
		if !hasField && left.hasConst && right.hasConst {
			if val, ok := evalConstArithmetic(op, left.constVal, right.constVal, intDiv); ok {
				res.hasConst = true
				res.constVal = val
			}
		}
		return res, nil
	}
	if left.kind != right.kind {
		return result, invalid("comparison operand type")
	}
	if op == "like" && left.kind != "string" {
		return result, invalid("like requires string")
	}
	if (op == ">" || op == ">=" || op == "<" || op == "<=") && left.kind == "bool" {
		return result, invalid("boolean ordering")
	}
	if op == "is" || op == "is not" {
		return result, invalid("is requires null")
	}
	origOp := op
	if op == "==" {
		op = "="
	}
	if op == "!=" {
		op = "<>"
	}
	hasField := left.hasField || right.hasField
	res := compiled{sql: "(" + left.sql + " " + strings.ToUpper(op) + " " + right.sql + ")", kind: "bool", hasField: hasField}
	if leftConst, okL := left.constValue(); okL {
		if rightConst, okR := right.constValue(); okR {
			if val, ok := evalConstComparison(origOp, leftConst, rightConst); ok {
				res.truth = knownTruth(val)
				res.hasConst = true
				res.constVal = val
			}
		}
	}
	return res, nil
}

func evalConstArithmetic(op string, left, right any, intDiv bool) (any, bool) {
	if op == "/" && intDiv {
		return evalConstIntDiv(left, right)
	}
	if li, okL := left.(int64); okL {
		if ri, okR := right.(int64); okR {
			switch op {
			case "+":
				if (ri > 0 && li > math.MaxInt64-ri) || (ri < 0 && li < math.MinInt64-ri) {
					return nil, false
				}
				return li + ri, true
			case "-":
				if (ri < 0 && li > math.MaxInt64+ri) || (ri > 0 && li < math.MinInt64+ri) {
					return nil, false
				}
				return li - ri, true
			case "*":
				if li == 0 || ri == 0 {
					return int64(0), true
				}
				if (li == -1 && ri == math.MinInt64) || (ri == -1 && li == math.MinInt64) {
					return nil, false
				}
				prod := li * ri
				if prod/li != ri {
					return nil, false
				}
				return prod, true
			case "/":
				if ri == 0 || (li == math.MinInt64 && ri == -1) {
					return nil, false
				}
				if intDiv {
					return li / ri, true
				}
				res := float64(li) / float64(ri)
				if math.IsNaN(res) || math.IsInf(res, 0) {
					return nil, false
				}
				return res, true
			case "%":
				if ri == 0 {
					return nil, false
				}
				if li == math.MinInt64 && ri == -1 {
					return int64(0), true
				}
				return li % ri, true
			case "**":
				res := math.Pow(float64(li), float64(ri))
				if math.IsNaN(res) || math.IsInf(res, 0) {
					return nil, false
				}
				return res, true
			}
			return nil, false
		}
	}
	lf, okL := toFloat64(left)
	rf, okR := toFloat64(right)
	if !okL || !okR {
		return nil, false
	}
	var res float64
	switch op {
	case "+":
		res = lf + rf
	case "-":
		res = lf - rf
	case "*":
		res = lf * rf
	case "/":
		if rf == 0 {
			return nil, false
		}
		res = lf / rf
	case "**":
		res = math.Pow(lf, rf)
	default:
		return nil, false
	}
	if math.IsNaN(res) || math.IsInf(res, 0) {
		return nil, false
	}
	return res, true
}

func toNumericRat(v any) (*big.Rat, bool) {
	switch x := v.(type) {
	case int64:
		return new(big.Rat).SetInt64(x), true
	case float64:
		if math.IsNaN(x) || math.IsInf(x, 0) {
			return nil, false
		}
		r, ok := new(big.Rat).SetString(strconv.FormatFloat(x, 'g', -1, 64))
		return r, ok
	default:
		return nil, false
	}
}

func evalConstIntDiv(left, right any) (int64, bool) {
	lr, okL := toNumericRat(left)
	rr, okR := toNumericRat(right)
	if !okL || !okR || rr.Sign() == 0 {
		return 0, false
	}
	q := new(big.Rat).Quo(lr, rr)
	quot := new(big.Int).Quo(q.Num(), q.Denom())
	if !quot.IsInt64() {
		return 0, false
	}
	return quot.Int64(), true
}

func toFloat64(v any) (float64, bool) {
	switch x := v.(type) {
	case float64:
		return x, true
	case int64:
		return float64(x), true
	default:
		return 0, false
	}
}

func evalConstComparison(op string, left, right any) (bool, bool) {
	switch lv := left.(type) {
	case bool:
		rv, ok := right.(bool)
		if !ok {
			return false, false
		}
		switch op {
		case "==":
			return lv == rv, true
		case "!=":
			return lv != rv, true
		}
	case string:
		rv, ok := right.(string)
		if !ok {
			return false, false
		}
		switch op {
		case "==":
			return lv == rv, true
		case "!=":
			return lv != rv, true
		case "<":
			return lv < rv, true
		case "<=":
			return lv <= rv, true
		case ">":
			return lv > rv, true
		case ">=":
			return lv >= rv, true
		case "like":
			return sqlLikeMatch(lv, rv)
		}
	case int64:
		if rv, ok := right.(int64); ok {
			return compareOrdered(op, lv, rv)
		}
		if rv, ok := right.(float64); ok {
			return compareOrdered(op, float64(lv), rv)
		}
	case float64:
		if rv, ok := right.(float64); ok {
			return compareOrdered(op, lv, rv)
		}
		if rv, ok := right.(int64); ok {
			return compareOrdered(op, lv, float64(rv))
		}
	}
	return false, false
}

func compareOrdered[T int64 | float64](op string, left, right T) (bool, bool) {
	switch op {
	case "==":
		return left == right, true
	case "!=":
		return left != right, true
	case "<":
		return left < right, true
	case "<=":
		return left <= right, true
	case ">":
		return left > right, true
	case ">=":
		return left >= right, true
	}
	return false, false
}

func sqlLikeMatch(text, pattern string) (bool, bool) {
	type likeAtom struct {
		anySeq bool
		anyOne bool
		ch     rune
	}
	atoms := make([]likeAtom, 0, len(pattern))
	escaped := false
	for _, r := range pattern {
		if escaped {
			atoms = append(atoms, likeAtom{ch: r})
			escaped = false
			continue
		}
		switch r {
		case '\\':
			escaped = true
		case '%':
			if len(atoms) == 0 || !atoms[len(atoms)-1].anySeq {
				atoms = append(atoms, likeAtom{anySeq: true})
			}
		case '_':
			atoms = append(atoms, likeAtom{anyOne: true})
		default:
			atoms = append(atoms, likeAtom{ch: r})
		}
	}
	if escaped {
		return false, false
	}
	runes := []rune(text)
	ti, pi := 0, 0
	starIdx, matchIdx := -1, 0
	for ti < len(runes) {
		if pi < len(atoms) && (atoms[pi].anyOne || (!atoms[pi].anySeq && atoms[pi].ch == runes[ti])) {
			ti++
			pi++
		} else if pi < len(atoms) && atoms[pi].anySeq {
			starIdx = pi
			matchIdx = ti
			pi++
		} else if starIdx != -1 {
			pi = starIdx + 1
			matchIdx++
			ti = matchIdx
		} else {
			return false, true
		}
	}
	for pi < len(atoms) && atoms[pi].anySeq {
		pi++
	}
	return pi == len(atoms), true
}

func integerField(field *entity.Field) bool {
	if field == nil {
		return false
	}
	switch field.DataType {
	case entity.FieldTypeInt8, entity.FieldTypeInt16, entity.FieldTypeInt32, entity.FieldTypeInt64:
		return true
	}
	return false
}
