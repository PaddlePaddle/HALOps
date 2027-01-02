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

#include <cuda_bf16.h>

#include <cute/algorithm/tuple_algorithms.hpp>
#include <cute/arch/copy_sm75.hpp>
#include <cute/arch/copy_sm80.hpp>
#include <cute/arch/mma_sm80.hpp>

#include "common/pdl.cuh"

namespace halops::bf16 {

// Each warp computes one contiguous K=512 slice, preserving the eight
// partials and FP32 sum order of the split-K path without a global
// workspace or a second kernel launch.
inline constexpr int kWarpSplitBytes = 192 * 1024;

template <int TileN>
static __global__ __launch_bounds__(256) void WarpSplitKN128K4096(
    const cute::uint128_t* __restrict__ a,
    const cute::uint128_t* __restrict__ b, __nv_bfloat162* __restrict__ d,
    bool use_pdl) {
    using Vec = cute::uint128_t;
    using Copy = cute::SM80_CP_ASYNC_CACHEGLOBAL<Vec>;
    constexpr int kStride = 4096 / 8;  // 8 BF16 values per vector
    static_assert(TileN == 8 || TileN == 16);
    constexpr int kStages = TileN == 8 ? 8 : 6;
    constexpr int kStageVecs = (16 + TileN) * 8;
    static_assert(kWarpSplitBytes == 8 * kStages * kStageVecs * sizeof(Vec));
    constexpr int kPanels = TileN / 8;
    extern __shared__ __align__(128) unsigned char warp_storage[];
    __shared__ float2 partial[8][64 * kPanels];

    const int tid = threadIdx.x;
    const int warp = tid / 32, lane = tid % 32;
    const int row = lane / 4, col = lane % 4;
    const int m = blockIdx.x * 16, n = blockIdx.y * TileN;
    const int k = warp * (512 / 8);
    a += (m + row) * kStride + k;
    b += (n + row) * kStride + k;
    Vec* smem =
        reinterpret_cast<Vec*>(warp_storage) + warp * kStages * kStageVecs;

    // XOR the vector index with the low row bits to avoid bank conflicts.
    auto load = [&](int step, int slot) {
#pragma unroll
        for (int i = 0; i < 2 + kPanels; ++i) {
            const Vec* src = (i < 2 ? a : b) + (i % 2) * 8 * kStride + step * 8;
            Vec* dst = smem + slot * kStageVecs + (8 * i + row) * 8;
            Copy::copy(src[col], dst[col ^ row]);
            Copy::copy(src[col + 4], dst[(col + 4) ^ row]);
        }
        cute::cp_async_fence();
    };
    if (use_pdl) pdl_wait();
#pragma unroll
    for (int j = 0; j < kStages; ++j) load(j, j);

    float acc[kPanels][4] = {};
    cute::for_each(cute::make_seq<8>{}, [&](auto stage) {
        constexpr int j = decltype(stage)::value;
        constexpr int pending = j + kStages < 8 ? kStages - 1 : 7 - j;
        cute::cp_async_wait<pending>();
        __syncwarp();
        const Vec* tile = smem + (j % kStages) * kStageVecs;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t x[4];
            const int x_col = (2 * i + lane / 16) ^ (lane % 8);
            const int w_col = (2 * i + (lane / 8) % 2) ^ (lane % 8);
            cute::SM75_U32x4_LDSM_N::copy(tile[(lane % 16) * 8 + x_col], x[0],
                                          x[1], x[2], x[3]);
#pragma unroll
            for (int p = 0; p < kPanels; ++p) {
                uint32_t w[2];
                cute::SM75_U32x2_LDSM_N::copy(
                    tile[(16 + p * 8 + lane % 8) * 8 + w_col], w[0], w[1]);
                auto& f = acc[p];
                cute::SM80_16x8x16_F32BF16BF16F32_TN::fma(
                    f[0], f[1], f[2], f[3], x[0], x[1], x[2], x[3], w[0], w[1],
                    f[0], f[1], f[2], f[3]);
            }
        }
        // A 16x16 tile fits six K=64 steps. Reuse the first two slots
        // only after every lane in this warp has finished reading them.
        if constexpr (j + kStages < 8) {
            __syncwarp();
            load(j + kStages, j);
        }
    });
    if (use_pdl) pdl_trigger();

#pragma unroll
    for (int p = 0; p < kPanels; ++p) {
        partial[warp][p * 64 + lane] = {acc[p][0], acc[p][1]};
        partial[warp][p * 64 + lane + 32] = {acc[p][2], acc[p][3]};
    }
    __syncthreads();
    if (tid < 64 * kPanels) {
        float2 sum = {0, 0};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            sum.x += partial[i][tid].x;
            sum.y += partial[i][tid].y;
        }
        const int out_row = m + (tid % 64) / 4;
        const int out_pair = n / 2 + (tid / 64) * 4 + col;
        d[out_row * 64 + out_pair] = __floats2bfloat162_rn(sum.x, sum.y);
    }
}

}  // namespace halops::bf16
