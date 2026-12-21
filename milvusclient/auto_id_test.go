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
	"math"
	"testing"

	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/stretchr/testify/require"
)

func TestFormatVarCharAutoID(t *testing.T) {
	t.Run("max_length >= 20 uses decimal", func(t *testing.T) {
		for _, maxLen := range []int{20, 32, 64} {
			got1, err := formatVarCharAutoID(1, maxLen)
			require.NoError(t, err)
			require.Equal(t, "1", got1)

			got36, err := formatVarCharAutoID(36, maxLen)
			require.NoError(t, err)
			require.Equal(t, "36", got36)

			gotMax, err := formatVarCharAutoID(math.MaxInt64, maxLen)
			require.NoError(t, err)
			require.Equal(t, "9223372036854775807", gotMax)
			require.LessOrEqual(t, len(gotMax), maxLen)
		}
	})

	t.Run("max_length < 20 uses lowercase base36 and detects exhaustion", func(t *testing.T) {
		// max_length=1 has 36 unique base36 values: "0".."z" for sequence IDs 1..36.
		seen := make(map[string]bool, 36)
		for id := int64(1); id <= 36; id++ {
			got, err := formatVarCharAutoID(id, 1)
			require.NoError(t, err)
			require.Len(t, got, 1)
			require.False(t, seen[got], "duplicate base36 id %q", got)
			seen[got] = true
		}
		require.True(t, seen["0"])
		require.True(t, seen["9"])
		require.True(t, seen["a"])
		require.True(t, seen["z"])

		_, err := formatVarCharAutoID(37, 1)
		require.ErrorIs(t, err, ErrInvalidArgument)

		// max_length=2 has 36^2 = 1296 unique values: id=1296 -> "zz", id=1297 -> overflow.
		gotLast, err := formatVarCharAutoID(1296, 2)
		require.NoError(t, err)
		require.Equal(t, "zz", gotLast)
		_, err = formatVarCharAutoID(1297, 2)
		require.ErrorIs(t, err, ErrInvalidArgument)

		// max_length=19 still uses base36 (id=1 -> "0", id=36 -> "z", id=37 -> "10").
		got19First, err := formatVarCharAutoID(1, 19)
		require.NoError(t, err)
		require.Equal(t, "0", got19First)
		got19Max, err := formatVarCharAutoID(math.MaxInt64, 19)
		require.NoError(t, err)
		require.LessOrEqual(t, len(got19Max), 19)
	})

	t.Run("invalid inputs", func(t *testing.T) {
		_, err := formatVarCharAutoID(0, 10)
		require.ErrorIs(t, err, ErrConflict)
		_, err = formatVarCharAutoID(1, 0)
		require.ErrorIs(t, err, ErrConflict)
	})
}

func TestVarCharAutoIDCapacity(t *testing.T) {
	cap1, ok := varCharAutoIDCapacity(1)
	require.True(t, ok)
	require.Equal(t, int64(36), cap1)

	cap2, ok := varCharAutoIDCapacity(2)
	require.True(t, ok)
	require.Equal(t, int64(1296), cap2)

	cap12, ok := varCharAutoIDCapacity(12)
	require.True(t, ok)
	require.Equal(t, int64(4738381338321616896), cap12)

	_, ok = varCharAutoIDCapacity(13)
	require.False(t, ok)
	_, ok = varCharAutoIDCapacity(20)
	require.False(t, ok)
}

func TestSchemaNormalizesFieldLevelAutoID(t *testing.T) {
	schema := entity.NewSchema().
		WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeVarChar).WithMaxLength(16).WithIsPrimaryKey(true).WithIsAutoID(true)).
		WithField(entity.NewField().WithName("vec").WithDataType(entity.FieldTypeFloatVector).WithDim(2))
	protoSchema := schema.ProtoMessage()
	require.False(t, protoSchema.AutoID)

	validated, _, err := validateSchema(protoSchema)
	require.NoError(t, err)
	require.True(t, protoSchema.AutoID)
	require.True(t, validated.AutoID)
	require.True(t, validated.PKField().AutoID)
}

func TestWriteDecodedRowsAutoIDBatchGuards(t *testing.T) {
	c := new(Client)
	ctx := context.Background()

	t.Run("mixed explicit and omitted PK rejected for VARCHAR AutoID", func(t *testing.T) {
		schema := entity.NewSchema().WithAutoID(true).
			WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeVarChar).WithMaxLength(16).WithIsPrimaryKey(true).WithIsAutoID(true)).
			WithField(entity.NewField().WithName("vec").WithDataType(entity.FieldTypeFloatVector).WithDim(2))
		record := &collectionRecord{physical: "_og_data_test", collection: &entity.Collection{Name: "t", Schema: schema}}
		rows := []upsertRow{
			{"id": "explicit_1", "vec": []float32{1, 0}},
			{"vec": []float32{0, 1}},
		}
		_, err := c.writeDecodedRows(ctx, nil, record, rows, defaultPartitionName, true, nil)
		require.Error(t, err)
		require.True(t, errors.Is(err, ErrInvalidArgument), "got %v", err)
	})

	t.Run("explicit PK still rejected for INT64 AutoID", func(t *testing.T) {
		schema := entity.NewSchema().WithAutoID(true).
			WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true).WithIsAutoID(true)).
			WithField(entity.NewField().WithName("vec").WithDataType(entity.FieldTypeFloatVector).WithDim(2))
		record := &collectionRecord{physical: "_og_data_test", collection: &entity.Collection{Name: "t", Schema: schema}}
		rows := []upsertRow{
			{"id": int64(42), "vec": []float32{1, 0}},
		}
		_, err := c.writeDecodedRows(ctx, nil, record, rows, defaultPartitionName, true, nil)
		require.Error(t, err)
		require.True(t, errors.Is(err, ErrInvalidArgument), "got %v", err)
	})
}
