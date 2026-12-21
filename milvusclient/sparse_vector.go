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
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/client/v3/entity"
)

const sparseMaxCapacity = 1000000000
const sparseMaxNonzero = 16000
const sparseMaxCoordinates = 32768

type sparseVectorEntry struct {
	position uint32
	weight   float32
}
type sparseVectorAccumulator struct {
	capacity uint32
	seen     map[uint32]struct{}
	entries  []sparseVectorEntry
}

func newSparseVectorAccumulator(capacity int) (*sparseVectorAccumulator, error) {
	if capacity < 1 || capacity > sparseMaxCapacity {
		return nil, fmt.Errorf("%w: sparse capacity", ErrInvalidArgument)
	}
	return &sparseVectorAccumulator{capacity: uint32(capacity), seen: make(map[uint32]struct{}), entries: []sparseVectorEntry{}}, nil
}
func (a *sparseVectorAccumulator) append(position uint32, weight float32) error {
	// 零权重也必须校验坐标范围与重复。
	if position >= a.capacity {
		return fmt.Errorf("%w: sparse coordinate", ErrInvalidArgument)
	}
	if _, exists := a.seen[position]; exists {
		return fmt.Errorf("%w: duplicate sparse coordinate", ErrInvalidArgument)
	}
	if math.IsNaN(float64(weight)) || math.IsInf(float64(weight), 0) {
		return fmt.Errorf("%w: sparse weight must be finite", ErrInvalidArgument)
	}
	a.seen[position] = struct{}{}
	if weight != 0 {
		if len(a.entries) >= sparseMaxNonzero {
			return fmt.Errorf("%w: sparse nonzero limit", ErrInvalidArgument)
		}
		a.entries = append(a.entries, sparseVectorEntry{position: position, weight: weight})
	}
	return nil
}
func (a *sparseVectorAccumulator) sort() {
	sort.Slice(a.entries, func(i, j int) bool { return a.entries[i].position < a.entries[j].position })
}

// 将 Go 零基坐标转为 SQL 一基文本。空 Sparse 是有值，与外层 NULL 处理分开。
func sparseInput(value any, capacity int) (*sparseVectorAccumulator, error) {
	accumulator, err := newSparseVectorAccumulator(capacity)
	if err != nil {
		return nil, err
	}
	switch input := value.(type) {
	case []byte:
		if len(input)%8 != 0 || len(input)/8 > sparseMaxCoordinates {
			return nil, fmt.Errorf("%w: sparse wire length", ErrInvalidArgument)
		}
		for start := 0; start < len(input); start += 8 {
			position := binary.LittleEndian.Uint32(input[start : start+4])
			weight := math.Float32frombits(binary.LittleEndian.Uint32(input[start+4 : start+8]))
			if err = accumulator.append(position, weight); err != nil {
				return nil, err
			}
		}
	case entity.SparseEmbedding:
		if isNil(input) || input.FieldType() != entity.FieldTypeSparseVector || input.Len() < 0 || input.Len() > sparseMaxCoordinates {
			return nil, fmt.Errorf("%w: sparse embedding", ErrInvalidArgument)
		}
		// 不使用 embedding.Dim 推导字段的固定容量。
		for i, count := 0, input.Len(); i < count; i++ {
			position, weight, ok := input.Get(i)
			if !ok {
				return nil, fmt.Errorf("%w: sparse embedding entry", ErrInvalidArgument)
			}
			if err = accumulator.append(position, weight); err != nil {
				return nil, err
			}
		}
	default:
		return nil, fmt.Errorf("%w: sparse vector value", ErrInvalidArgument)
	}
	return accumulator, nil
}

func sparseVectorText(value any, capacity int) (string, error) {
	a, err := sparseInput(value, capacity)
	if err != nil {
		return "", err
	}
	return a.sqlText(), nil
}

func sparseColumns(value any, capacity int) (string, string, error) {
	a, err := sparseInput(value, capacity)
	if err != nil {
		return "", "", err
	}
	weights := make(map[uint32]float32, len(a.seen))
	for pos := range a.seen {
		weights[pos] = 0
	}
	for _, e := range a.entries {
		weights[e.position] = e.weight
	}
	raw, err := json.Marshal(weights)
	if err != nil {
		return "", "", err
	}
	return string(raw), a.sqlText(), nil
}

func parseSparseJSON(text string, capacity int) (entity.SparseEmbedding, error) {
	dec := json.NewDecoder(strings.NewReader(text))
	start, err := dec.Token()
	if err != nil || start != json.Delim('{') {
		return nil, fmt.Errorf("%w: invalid sparse JSON", ErrConflict)
	}
	seen := make(map[uint32]bool)
	var positions []uint32
	var values []float32
	nonzero := 0
	for dec.More() {
		key, err := dec.Token()
		name, ok := key.(string)
		if err != nil || !ok {
			return nil, fmt.Errorf("%w: invalid sparse coordinate", ErrConflict)
		}
		n, err := strconv.ParseUint(name, 10, 32)
		pos := uint32(n)
		if err != nil || strconv.FormatUint(n, 10) != name || seen[pos] || len(seen) >= sparseMaxCoordinates || int64(pos) >= int64(capacity) {
			return nil, fmt.Errorf("%w: invalid or repeated sparse coordinate", ErrConflict)
		}
		seen[pos] = true
		var w *float32
		if err := dec.Decode(&w); err != nil || w == nil {
			return nil, fmt.Errorf("%w: invalid sparse weight", ErrConflict)
		}
		if *w != 0 {
			nonzero++
		}
		positions = append(positions, pos)
		values = append(values, *w)
	}
	if end, err := dec.Token(); err != nil || end != json.Delim('}') || strings.TrimSpace(text[dec.InputOffset():]) != "" {
		return nil, fmt.Errorf("%w: invalid sparse JSON", ErrConflict)
	}
	if nonzero > sparseMaxNonzero {
		return nil, fmt.Errorf("%w: sparse nonzero limit", ErrConflict)
	}
	return entity.NewSliceSparseEmbedding(positions, values)
}

func (accumulator *sparseVectorAccumulator) sqlText() string {
	accumulator.sort()
	entries := make([]string, len(accumulator.entries))
	for i, entry := range accumulator.entries {
		entries[i] = strconv.FormatUint(uint64(entry.position)+1, 10) + ":" + strconv.FormatFloat(float64(entry.weight), 'g', -1, 32)
	}
	return "{" + strings.Join(entries, ",") + "}/" + strconv.Itoa(int(accumulator.capacity))
}

// 校验 SQL 声明容量并返回官方 SparseEmbedding。官方构造器会就地排序，
// 因此只传新建切片，保留输入。
func parseSparseVector(text string, capacity int) (entity.SparseEmbedding, error) {
	accumulator, err := newSparseVectorAccumulator(capacity)
	if err != nil {
		return nil, err
	}
	text = strings.TrimSpace(text)
	slash := strings.LastIndexByte(text, '/')
	if slash < 0 {
		return nil, fmt.Errorf("%w: sparse result format", ErrInvalidArgument)
	}
	declared, err := strconv.ParseInt(strings.TrimSpace(text[slash+1:]), 10, 64)
	if err != nil || declared != int64(capacity) {
		return nil, fmt.Errorf("%w: sparse result capacity", ErrInvalidArgument)
	}
	body := strings.TrimSpace(text[:slash])
	if len(body) < 2 || body[0] != '{' || body[len(body)-1] != '}' {
		return nil, fmt.Errorf("%w: sparse result format", ErrInvalidArgument)
	}
	body = strings.TrimSpace(body[1 : len(body)-1])
	if body != "" {
		for _, entry := range strings.Split(body, ",") {
			coordinate, weightText, found := strings.Cut(entry, ":")
			if !found {
				return nil, fmt.Errorf("%w: sparse result entry", ErrInvalidArgument)
			}
			position, err := strconv.ParseUint(strings.TrimSpace(coordinate), 10, 32)
			if err != nil || position < 1 || position > uint64(capacity) {
				return nil, fmt.Errorf("%w: sparse result coordinate", ErrInvalidArgument)
			}
			weight, err := strconv.ParseFloat(strings.TrimSpace(weightText), 32)
			if err != nil {
				return nil, fmt.Errorf("%w: sparse result weight", ErrInvalidArgument)
			}
			if err = accumulator.append(uint32(position-1), float32(weight)); err != nil {
				return nil, err
			}
		}
	}
	positions := make([]uint32, len(accumulator.entries))
	values := make([]float32, len(accumulator.entries))
	for i, entry := range accumulator.entries {
		positions[i] = entry.position
		values[i] = entry.weight
	}
	embedding, err := entity.NewSliceSparseEmbedding(positions, values)
	if err != nil {
		return nil, fmt.Errorf("%w: sparse result embedding", ErrInvalidArgument)
	}
	return embedding, nil
}

// 校验紧凑 Sparse wire 后再交给官方列解码，避免错误 oneof 或位图导致 panic。
func validateSparseFieldData(field *entity.Field, fd *schemapb.FieldData, rowCount int) error {
	if field == nil || fd == nil || rowCount < 0 {
		return fmt.Errorf("%w: sparse field data", ErrInvalidArgument)
	}
	if field.DataType != entity.FieldTypeSparseVector || fd.Type != schemapb.DataType_SparseFloatVector || fd.FieldName != field.Name || (fd.FieldId != 0 && fd.FieldId != field.ID) {
		return fmt.Errorf("%w: sparse field identity", ErrInvalidArgument)
	}
	capacity, err := field.GetDim()
	if err != nil || capacity < 1 || capacity > sparseMaxCapacity {
		return fmt.Errorf("%w: sparse field capacity", ErrInvalidArgument)
	}
	// 不使用生成的 GetVectors/GetSparseFloatVector 解开 oneof；typed-nil wrapper
	// 会在生成的 getter 内解引用 nil，必须逐层检查 wrapper 和内部指针。
	outer, ok := fd.Field.(*schemapb.FieldData_Vectors)
	if !ok || outer == nil || outer.Vectors == nil {
		return fmt.Errorf("%w: sparse field vector encoding", ErrInvalidArgument)
	}
	vectors := outer.Vectors
	inner, ok := vectors.Data.(*schemapb.VectorField_SparseFloatVector)
	if !ok || inner == nil || inner.SparseFloatVector == nil {
		return fmt.Errorf("%w: sparse field array encoding", ErrInvalidArgument)
	}
	array := inner.SparseFloatVector
	if err = onlyFields(fd, "type", "field_name", "field_id", "vectors", "valid_data"); err != nil {
		return err
	}
	if err = onlyFields(vectors, "dim", "sparse_float_vector"); err != nil {
		return err
	}
	if err = onlyFields(array, "contents", "dim"); err != nil {
		return err
	}
	// wire Dim 是批内的上界提示，不是持久化 capacity；官方反序列化值可能为 0。
	if vectors.Dim < 0 || vectors.Dim > capacity || array.Dim < 0 || array.Dim > capacity {
		return fmt.Errorf("%w: sparse wire dimension", ErrInvalidArgument)
	}
	validCount := rowCount
	if len(fd.ValidData) > 0 {
		if !field.Nullable || len(fd.ValidData) != rowCount {
			return fmt.Errorf("%w: sparse field validity", ErrInvalidArgument)
		}
		validCount = 0
		for _, valid := range fd.ValidData {
			if valid {
				validCount++
			}
		}
	}
	// Contents 的每个槽位是一条非 NULL 行；nil/空 wire 仍是一条合法的空 Sparse。
	if len(array.Contents) != validCount {
		return fmt.Errorf("%w: sparse field row count", ErrInvalidArgument)
	}
	for _, raw := range array.Contents {
		if _, err = sparseVectorText(raw, int(capacity)); err != nil {
			return err
		}
	}
	return nil
}
