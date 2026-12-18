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
#include <cuda_bf16.h>

#include <cstdint>

namespace halops::mla::detail {

// TMA tensor maps for raw KV caches, queries, and outputs.
struct HcaMaps {
    CUtensorMap raw[2][2];
    CUtensorMap q;
    CUtensorMap out;
    CUtensorMap dsa_rope[2];  // indexed by segment, like raw[cta]
};

// Split-pair work item consumed by the standalone combine kernel.
struct HcaMergeJob {
    int a, has_b, w0, wn;
};

// Runtime kernel parameters shared by HCA decode, DSA decode, and combine.
struct HcaParams {
    const int* idx[2];
    const int* len[2];
    int ld[2];
    const uint8_t* pool[2];
    int64_t pool_stride[2];
    int page_shift[2];
    int page_rows[2];
    int64_t pool_tokens[2];
    const __nv_bfloat16* q;
    const float* sink;
    __nv_bfloat16* out;
    float* o_part;
    float* lse_part;
    int* counter;
    int tokens;
    int tokens_per_req;
    int clusters;
    int smax;
    int combine;
    int fuse;
    HcaMergeJob* jobs;
    int* total_g;
    int eff;
    int tpc;
    int ks_kmax;
    float ks_b, ks_a, ks_rp;
    int* eff_g;
    float scale_log2;
};

struct PairGeom {
    int a, primary_row, len[2][2], n_c4, n_s, n_tiles;
    bool has_b;
};

struct PairLens {
    int v[2][2];
};

struct PairMap {
    int a, request;
    bool has_b;
};

struct Unit {
    PairGeom g;
    int off, n;
    int w0, wn;
    int pair;
    bool split;
};

struct UnitCursor {
    int pair, off, left, wpair0, first_pair, cap, overhead;
};

}  // namespace halops::mla::detail
