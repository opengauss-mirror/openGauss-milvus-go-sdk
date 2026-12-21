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
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
)

// Build validity in one pass; some official JSON/vector AppendValue methods do
// not update nullable metadata when appending incrementally.
type resultColumnBuilder struct {
	field  *entity.Field
	column column.Column
	valid  []bool
}

func newResultColumnBuilder(field *entity.Field) (*resultColumnBuilder, error) {
	col, err := emptyBaseColumn(field)
	if err != nil {
		return nil, err
	}
	return &resultColumnBuilder{field: field, column: col}, nil
}
func (b *resultColumnBuilder) append(value any, valid bool) error {
	if !valid {
		if !b.field.Nullable {
			return fmt.Errorf("unexpected NULL result")
		}
		b.valid = append(b.valid, false)
		return nil
	}
	if err := b.column.AppendValue(value); err != nil {
		return err
	}
	b.valid = append(b.valid, true)
	return nil
}
func (b *resultColumnBuilder) finish() (column.Column, error) {
	if !b.field.Nullable {
		return b.column, nil
	}
	result, err := column.FieldDataColumn(b.fieldData(), 0, -1)
	if err != nil {
		return nil, err
	}
	result.SetNullable(true)
	if err = result.ValidateNullable(); err != nil {
		return nil, err
	}
	return result, nil
}

// The builder already stores only non-NULL values. Internal writes can use
// this compact wire data without expanding and compacting an official column.
func (b *resultColumnBuilder) fieldData() *schemapb.FieldData {
	data := b.column.FieldData()
	if b.field.Nullable {
		data.ValidData = b.valid
	}
	return data
}

func resultBuilders(fields []*entity.Field) ([]*resultColumnBuilder, error) {
	result := make([]*resultColumnBuilder, len(fields))
	for i, field := range fields {
		b, err := newResultColumnBuilder(field)
		if err != nil {
			return nil, err
		}
		result[i] = b
	}
	return result, nil
}
func finishColumns(builders []*resultColumnBuilder) ([]column.Column, error) {
	result := make([]column.Column, len(builders))
	for i, b := range builders {
		col, err := b.finish()
		if err != nil {
			return nil, err
		}
		result[i] = col
	}
	return result, nil
}
