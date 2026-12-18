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
	"fmt"
	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"google.golang.org/grpc"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/reflect/protoreflect"
	"reflect"
	"regexp"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"
)

func requestKeyValues(values []*commonpb.KeyValuePair) (map[string]string, error) {
	result := make(map[string]string, len(values))
	for _, kv := range values {
		if err := onlyFields(kv, "key", "value"); err != nil {
			return nil, err
		}
		if _, duplicate := result[kv.Key]; duplicate {
			return nil, ErrInvalidArgument
		}
		result[kv.Key] = kv.Value
	}
	return result, nil
}

var namePattern = regexp.MustCompile(`^[A-Za-z_][A-Za-z0-9_]{0,62}$`)

var filterReservedFieldNames = map[string]struct{}{
	"and":    {},
	"or":     {},
	"not":    {},
	"in":     {},
	"like":   {},
	"is":     {},
	"null":   {},
	"none":   {},
	"true":   {},
	"false":  {},
	"exists": {},
}

func validName(name string) bool { return namePattern.MatchString(name) }

// validFieldName enforces the unified Unicode identifier contract for
// CreateCollection and AddCollectionField: 1..63 UTF-8 bytes, valid UTF-8,
// no NUL, starts with a Unicode letter (excluding '_'), continues with Unicode
// letter/digit/'_', and is not one of the 11 case-insensitive filter reserved words.
func validFieldName(name string) bool {
	if len(name) == 0 || len(name) > 63 || !utf8.ValidString(name) {
		return false
	}
	if strings.ContainsRune(name, 0) {
		return false
	}
	if _, reserved := filterReservedFieldNames[strings.ToLower(name)]; reserved {
		return false
	}
	for i, r := range name {
		if i == 0 {
			if !unicode.IsLetter(r) {
				return false
			}
			continue
		}
		if !unicode.IsLetter(r) && !unicode.IsDigit(r) && r != '_' {
			return false
		}
	}
	return true
}

// validFieldReference validates field names on read, query, index, and schema
// maintenance paths so both new Unicode fields and pre-existing legacy fields
// (such as leading '_' or filter keywords) remain accessible while internal
// "_og_" columns and invalid identifiers stay rejected.
func validFieldReference(name string) bool {
	if strings.HasPrefix(name, "_og_") {
		return false
	}
	return validFieldName(name) || validName(name)
}
func isNil(value any) bool {
	return value == nil || (reflect.ValueOf(value).Kind() == reflect.Ptr && reflect.ValueOf(value).IsNil())
}
func noCallOptions(options []grpc.CallOption) error {
	if len(options) > 0 {
		return fmt.Errorf("%w: gRPC CallOption", ErrUnsupported)
	}
	return nil
}
func onlyFields(message proto.Message, names ...protoreflect.Name) error {
	if isNil(message) {
		return fmt.Errorf("%w: nil request", ErrInvalidArgument)
	}
	reflected := message.ProtoReflect()
	var unsupported protoreflect.Name
	reflected.Range(func(field protoreflect.FieldDescriptor, _ protoreflect.Value) bool {
		if !slices.Contains(names, field.Name()) {
			unsupported = field.Name()
			return false
		}
		return true
	})
	if unsupported != "" {
		return fmt.Errorf("%w: %s.%s", ErrUnsupported, reflected.Descriptor().Name(), unsupported)
	}
	if len(reflected.GetUnknown()) > 0 {
		return fmt.Errorf("%w: unknown protobuf fields", ErrUnsupported)
	}
	return nil
}

func validateConsistency(level commonpb.ConsistencyLevel) error {
	switch level {
	case commonpb.ConsistencyLevel_Strong, commonpb.ConsistencyLevel_Bounded, commonpb.ConsistencyLevel_Session, commonpb.ConsistencyLevel_Eventually:
		return nil
	default:
		return fmt.Errorf("%w: consistency level %d", ErrUnsupported, level)
	}
}
