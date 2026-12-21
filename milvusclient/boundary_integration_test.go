//go:build integration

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
	"errors"
	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
	official "github.com/milvus-io/milvus/client/v3/milvusclient"
	"github.com/stretchr/testify/require"
	"testing"
)

type overflowInsertOption struct {
	official.InsertOption
	value int32
}

func (o overflowInsertOption) InsertRequest(collection *entity.Collection) (*milvuspb.InsertRequest, error) {
	req, err := o.InsertOption.InsertRequest(collection)
	if err != nil {
		return nil, err
	}
	for _, fd := range req.FieldsData {
		if fd.FieldName == "tiny" {
			fd.GetScalars().GetIntData().Data[0] = o.value
		}
	}
	return req, nil
}
func TestRawSmallIntegerOverflowRollsBack(t *testing.T) {
	c := integrationClient(t)
	ctx := context.Background()
	for _, kind := range []entity.FieldType{entity.FieldTypeInt8, entity.FieldTypeInt16} {
		name := "overflow8"
		value := int32(128)
		var tiny column.Column = column.NewColumnInt8("tiny", []int8{1})
		if kind == entity.FieldTypeInt16 {
			name = "overflow16"
			value = 32768
			tiny = column.NewColumnInt16("tiny", []int16{1})
		}
		schema := testSchema().WithField(entity.NewField().WithName("tiny").WithDataType(kind))
		require.NoError(t, c.CreateCollection(ctx, official.NewCreateCollectionOption(name, schema)))
		option := official.NewColumnBasedInsertOption(name).WithInt64Column("id", []int64{1}).WithVarcharColumn("label", []string{"overflow"}).WithFloatVectorColumn("vector", 2, [][]float32{{1, 2}}).WithColumns(tiny)
		if _, err := c.Insert(ctx, overflowInsertOption{InsertOption: option, value: value}); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("overflow accepted: %v", err)
		}
		physical := collectionPhysicalName(t, c, name)
		var count int
		if err := c.db.QueryRowContext(ctx, "SELECT count(*) FROM "+c.relation(physical)).Scan(&count); err != nil || count != 0 {
			t.Fatal("partial overflow write", count, err)
		}
		require.NoError(t, c.DropCollection(ctx, official.NewDropCollectionOption(name)))
	}
}
