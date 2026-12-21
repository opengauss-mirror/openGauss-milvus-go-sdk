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

// Package filter translates a validated Milvus scalar expression into bound SQL.
package filter

import (
	"errors"
	"fmt"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"
)

var ErrInvalidArgument = errors.New("invalid filter argument")
var ErrUnsupported = errors.New("unsupported filter expression")

type token struct{ kind, text string }
type node struct {
	kind, text string
	children   []*node
}
type parser struct {
	tokens     []token
	pos, depth int
}

func invalid(reason string) error { return fmt.Errorf("%w: %s", ErrInvalidArgument, reason) }
func tokenize(input string) ([]token, error) {
	if len(input) > 65536 || !utf8.ValidString(input) {
		return nil, invalid("expression size or encoding")
	}
	tokens := []token{}
	for i := 0; i < len(input); {
		c := input[i]
		if c == ' ' || c == '\t' || c == '\n' || c == '\r' {
			i++
			continue
		}
		start := i
		r, size := utf8.DecodeRuneInString(input[i:])
		if unicode.IsLetter(r) || r == '_' {
			i += size
			for i < len(input) {
				next, nextSize := utf8.DecodeRuneInString(input[i:])
				if !unicode.IsLetter(next) && !unicode.IsDigit(next) && next != '_' {
					break
				}
				i += nextSize
			}
			tokens = append(tokens, token{kind: "identifier", text: input[start:i]})
		} else if (c >= '0' && c <= '9') || (c == '.' && i+1 < len(input) && input[i+1] >= '0' && input[i+1] <= '9') {
			i++
			for i < len(input) && ((input[i] >= '0' && input[i] <= '9') || input[i] == '.') {
				i++
			}
			if i < len(input) && (input[i] == 'e' || input[i] == 'E') {
				i++
				if i < len(input) && (input[i] == '+' || input[i] == '-') {
					i++
				}
				for i < len(input) && input[i] >= '0' && input[i] <= '9' {
					i++
				}
			}
			text := input[start:i]
			if _, err := strconv.ParseFloat(text, 64); err != nil {
				return nil, invalid("number")
			}
			tokens = append(tokens, token{kind: "number", text: text})
		} else if c == '\'' || c == '"' {
			quote := c
			i++
			content := i
			for i < len(input) && input[i] != quote {
				if input[i] == '\\' {
					i++
					if i == len(input) {
						return nil, invalid("string escape")
					}
				}
				i++
			}
			if i == len(input) {
				return nil, invalid("unterminated string")
			}
			raw := input[content:i]
			var out strings.Builder
			for raw != "" {
				value, _, tail, err := strconv.UnquoteChar(raw, quote)
				if err != nil {
					return nil, invalid("string escape")
				}
				out.WriteRune(value)
				raw = tail
			}
			i++
			tokens = append(tokens, token{kind: "string", text: out.String()})
		} else {
			op := string(c)
			i++
			if i < len(input) {
				pair := input[start : i+1]
				switch pair {
				case "==", "!=", ">=", "<=", "&&", "||", "**":
					op = pair
					i++
				}
			}
			if !strings.Contains("()[]{},+-*/%<>!", string(c)) && op != "==" && op != "&&" && op != "||" {
				return nil, invalid("unexpected token")
			}
			tokens = append(tokens, token{kind: "operator", text: op})
		}
		if len(tokens) > 4096 {
			return nil, invalid("token budget")
		}
	}
	return append(tokens, token{kind: "eof"}), nil
}
func (p *parser) peek() token { return p.tokens[p.pos] }
func (p *parser) take() token {
	t := p.peek()
	if t.kind != "eof" {
		p.pos++
	}
	return t
}
func (p *parser) at(text string) bool { return p.peek().kind == "operator" && p.peek().text == text }
func (p *parser) expect(text string) error {
	t := p.take()
	if t.kind != "operator" || t.text != text {
		return invalid("expected " + text)
	}
	return nil
}
func precedence(op string) int {
	switch op {
	case "or", "||":
		return 1
	case "and", "&&":
		return 2
	case "==", "!=", ">", ">=", "<", "<=", "in", "not in", "like", "is", "is not":
		return 4
	case "+", "-":
		return 5
	case "*", "/", "%":
		return 6
	case "**":
		return 7
	}
	return 0
}
func (p *parser) expression(minimum int) (*node, error) {
	p.depth++
	defer func() { p.depth-- }()
	if p.depth > 64 {
		return nil, invalid("nesting budget")
	}
	left, err := p.prefix()
	if err != nil {
		return nil, err
	}
	for {
		if p.peek().kind != "operator" && p.peek().kind != "identifier" {
			break
		}
		op := strings.ToLower(p.peek().text)
		advance := 1
		if op == "not" && p.pos+1 < len(p.tokens) && strings.ToLower(p.tokens[p.pos+1].text) == "in" {
			op = "not in"
			advance = 2
		}
		if op == "is" && p.pos+1 < len(p.tokens) && strings.ToLower(p.tokens[p.pos+1].text) == "not" {
			op = "is not"
			advance = 2
		}
		priority := precedence(op)
		if priority == 0 || priority < minimum {
			break
		}
		p.pos += advance
		right, err := p.expression(priority + 1)
		if err != nil {
			return nil, err
		}
		left = &node{kind: "binary", text: op, children: []*node{left, right}}
	}
	return left, nil
}
func (p *parser) prefix() (*node, error) {
	t := p.take()
	switch {
	case t.kind == "operator" && t.text == "(":
		n, err := p.expression(1)
		if err != nil {
			return nil, err
		}
		if err = p.expect(")"); err != nil {
			return nil, err
		}
		return n, nil
	case t.kind == "operator" && t.text == "[":
		n := &node{kind: "list"}
		if p.at("]") {
			p.take()
			return n, nil
		}
		for {
			item, err := p.expression(1)
			if err != nil {
				return nil, err
			}
			n.children = append(n.children, item)
			if p.at("]") {
				p.take()
				break
			}
			if err = p.expect(","); err != nil {
				return nil, err
			}
		}
		return n, nil
	case t.kind == "operator" && t.text == "{":
		name := p.take()
		if name.kind != "identifier" {
			return nil, invalid("template name")
		}
		if err := p.expect("}"); err != nil {
			return nil, err
		}
		return &node{kind: "template", text: name.text}, nil
	case t.kind == "operator" && (t.text == "-" || t.text == "+"):
		value, err := p.expression(7)
		if err != nil {
			return nil, err
		}
		if value.kind == "number" {
			if t.text == "-" {
				value.text = "-" + value.text
			}
			return value, nil
		}
		return &node{kind: "unary", text: t.text, children: []*node{value}}, nil
	case (t.kind == "identifier" && strings.EqualFold(t.text, "not")) || (t.kind == "operator" && t.text == "!"):
		value, err := p.expression(3)
		if err != nil {
			return nil, err
		}
		return &node{kind: "unary", text: "NOT", children: []*node{value}}, nil
	case t.kind == "number" || t.kind == "string":
		return &node{kind: t.kind, text: t.text}, nil
	case t.kind == "identifier":
		lower := strings.ToLower(t.text)
		next := strings.ToLower(p.peek().text)
		existsTarget := p.peek().kind == "identifier" && precedence(next) == 0 && next != "not"
		if lower == "exists" && (existsTarget || p.at("(")) {
			value, err := p.expression(8)
			if err != nil {
				return nil, err
			}
			return &node{kind: "unary", text: "EXISTS", children: []*node{value}}, nil
		}
		if lower == "true" || lower == "false" {
			return &node{kind: "bool", text: lower}, nil
		}
		if lower == "null" {
			return &node{kind: "null"}, nil
		}
		n := &node{kind: "field", text: t.text}
		if p.peek().text == "(" && p.peek().kind == "operator" {
			p.take()
			n = &node{kind: "function", text: lower}
			if !p.at(")") {
				for {
					arg, err := p.expression(1)
					if err != nil {
						return nil, err
					}
					n.children = append(n.children, arg)
					if p.at(")") {
						break
					}
					if err = p.expect(","); err != nil {
						return nil, err
					}
				}
			}
			if err := p.expect(")"); err != nil {
				return nil, err
			}
		}
		for steps := 0; p.peek().text == "[" && p.peek().kind == "operator"; steps++ {
			if steps >= 64 {
				return nil, invalid("path depth budget")
			}
			p.take()
			key := p.take()
			if key.kind != "string" && key.kind != "number" {
				return nil, invalid("path requires a literal key or index")
			}
			if key.kind == "number" {
				if _, err := strconv.ParseUint(key.text, 10, 31); err != nil {
					return nil, invalid("path requires a nonnegative integer index")
				}
			}
			if err := p.expect("]"); err != nil {
				return nil, err
			}
			n = &node{kind: "path", children: []*node{n, {kind: key.kind, text: key.text}}}
		}
		return n, nil
	default:
		return nil, invalid("expected value")
	}
}
