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
	"encoding/json"
	"errors"
	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
	"github.com/stretchr/testify/require"
	"testing"
)

func TestSearchParameterRejectsNilAndUnknown(t *testing.T) {
	for _, unknown := range []bool{false, true} {
		t.Run(map[bool]string{false: "nil", true: "unknown"}[unknown], func(t *testing.T) {
			defer func() {
				if p := recover(); p != nil {
					t.Fatalf("search parameter panicked: %v", p)
				}
			}()
			var kv *commonpb.KeyValuePair
			want := ErrInvalidArgument
			if unknown {
				kv = &commonpb.KeyValuePair{Key: "anns_field", Value: "v"}
				kv.ProtoReflect().SetUnknown([]byte{0xa0, 0x06, 1})
				want = ErrUnsupported
			}
			_, err := searchParams(&milvuspb.SearchRequest{SearchParams: []*commonpb.KeyValuePair{{Key: "topk", Value: "1"}, kv}})
			require.Falsef(t, !errors.Is(err, want), "want %v got %v", want, err)
		})
	}
}

func TestSparseSearchZeroDropOnly(t *testing.T) {
	for _, tc := range []struct {
		value any
		want  error
	}{{json.Number("0"), nil}, {json.Number("0.0"), nil}, {json.Number("0.1"), ErrUnsupported}, {"0", ErrInvalidArgument}, {nil, ErrInvalidArgument}} {
		if err := validateSparseSearchParams(map[string]any{"drop_ratio_search": tc.value}); !errors.Is(err, tc.want) {
			t.Fatalf("value %v want %v got %v", tc.value, tc.want, err)
		}
	}
	if err := validateSparseSearchParams(map[string]any{"search_algo": "DAAT_MAXSCORE"}); !errors.Is(err, ErrUnsupported) {
		t.Fatal(err)
	}
}
