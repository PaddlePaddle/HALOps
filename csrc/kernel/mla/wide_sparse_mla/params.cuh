// Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <cuda.h>

#include <cstdint>

#include "kernel/mla/wide_sparse_mla/config.cuh"

namespace halops::mla::wide_sparse {

struct TokJob {
    int tok;
    int start_b;
    int end_b;
    int topk_len;
    bool is_no_split;
    int accum_slot;
    bool tok_phase;
    bool is_last_tok;
};

// Runtime parameters common to decode and prefill wide sparse MLA kernels.
struct WideMlaBaseParams {
    const int* indices_ptr;
    const int* topk_len_ptr;
    const float* sink_ptr;
    bf16* out_ptr;
    bf16* o_accum_ptr;
    float* lse_accum_ptr;
    int T;
    int K;
    int num_kv_rows;
    int blocks_per_tok;
    int num_ctas;
    int total_blocks;
    int swizzle_P;
    float sm_scale;
    CUtensorMap tmap_k_rope;
    CUtensorMap tmap_o;
    CUtensorMap tmap_o_accum;
    CUtensorMap tmap_q_cz;
    CUtensorMap tmap_q_rope;
};

struct DecodeParams : WideMlaBaseParams {
    const uint8_t* kv_fp8_ptr;
    CUtensorMap tmap_k_raw;
    CUtensorMap tmap_z;
};

struct DecodeFp4Params : WideMlaBaseParams {
    const uint8_t* kv_s16_ptr;
    const float* kv_ts_ptr;
    const uint8_t* kv_rope_codes_ptr;
    const uint8_t* kv_rope_scales_ptr;
    const uint8_t* z_fp8_ptr;
    int64_t z_stride_bytes;
    CUtensorMap tmap_k_codes;
    CUtensorMap tmap_z;
};

struct DecodeFp4F8Params : DecodeFp4Params {
    const float* q_scale_ptr;
    CUtensorMap tmap_k_rope_codes;
};

struct PrefillParams : WideMlaBaseParams {
    const bf16* k_c_ptr;
    int64_t k_c_row_stride_bytes;
    CUtensorMap tmap_k_c;
    CUtensorMap tmap_k_z;
};

}  // namespace halops::mla::wide_sparse
