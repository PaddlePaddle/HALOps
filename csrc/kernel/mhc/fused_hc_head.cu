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

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cutlass/cutlass.h>
#include <torch/extension.h>

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "common/cuda_utils.h"
#include "common/pdl.cuh"
#include "common/ptx.cuh"

namespace halops {

namespace {

constexpr int kHc = 4;
constexpr int kHidden = 4096;
constexpr int kKTotal = kHc * kHidden;
constexpr float kInvKTotal = 1.0f / static_cast<float>(kKTotal);
constexpr float kInvHc = 1.0f / static_cast<float>(kHc);
constexpr float kNegLog2e = -1.4426950408889634f;
constexpr int kWarpSize = cutlass::NumThreadsPerWarp;
constexpr int kVec = sizeof(float4) / sizeof(float);
constexpr int kTileK = 512;
constexpr int kTilesPerStream = kHidden / kTileK;
constexpr int kNumKTiles = kKTotal / kTileK;
constexpr int kPairsPerTile = 2;
constexpr int kWarps = kTilesPerStream * kPairsPerTile;
constexpr int kThreads = kWarps * kWarpSize;
constexpr int kHalfWarp = kWarpSize / 2;
constexpr int kSubWarpCols = kTileK / 4;
constexpr int kQuadStride = kHalfWarp * kVec;
constexpr int kThreadQuads = kSubWarpCols / kQuadStride;
constexpr std::size_t kDefaultMaxSmemBytes = 48u * 1024u;

static_assert(kHidden % kTileK == 0);
static_assert(kThreads == 512);
static_assert(kNumKTiles == kWarpSize);
static_assert(kThreadQuads == 2);
static_assert(kQuadStride == 64);
static_assert(sizeof(uint2) == kVec * sizeof(__nv_bfloat16));

// Matches Triton's 512-element tile butterfly after in-register xor-16 fold:
// shfl_xor(8, 4, 2, 1) finishes each 128-element sub-warp, then shfl_xor(16)
// pairs sub-warps (0, 2) or (1, 3) within the same warp.
CUTE_DEVICE float warp_reduce_halfpair(float v) {
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 16));
    return v;
}

CUTE_DEVICE void warp_reduce_halfpair_x2(float& v0, float& v1) {
    constexpr int kOffsets[5] = {8, 4, 2, 1, 16};
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < 5; ++i) {
        const float s0 = __shfl_xor_sync(0xffffffffu, v0, kOffsets[i]);
        const float s1 = __shfl_xor_sync(0xffffffffu, v1, kOffsets[i]);
        v0 = __fadd_rn(v0, s0);
        v1 = __fadd_rn(v1, s1);
    }
}

CUTE_DEVICE float sumsq_vec4(uint2 raw) {
    const float2 f0 = bf16x2_to_float2_opaque(raw.x);
    const float2 f1 = bf16x2_to_float2_opaque(raw.y);
    const float2 s01 =
        make_float2(__fmul_rn(f0.x, f0.x), __fmul_rn(f0.y, f0.y));
    const float2 s23 =
        make_float2(__fmul_rn(f1.x, f1.x), __fmul_rn(f1.y, f1.y));
    const float2 sum = __fadd2_rn(s01, s23);
    return __fadd_rn(sum.x, sum.y);
}

template <bool kUseFma>
CUTE_DEVICE float dot_vec4(uint2 raw, float4 w) {
    const float2 f0 = bf16x2_to_float2_opaque(raw.x);
    const float2 f1 = bf16x2_to_float2_opaque(raw.y);
    const float2 w01 = make_float2(w.x, w.y);
    const float2 w23 = make_float2(w.z, w.w);
    float2 sum;
    if constexpr (kUseFma) {
        const float2 p23 = __fmul2_rn(f1, w23);
        sum = __ffma2_rn(f0, w01, p23);
    } else {
        const float2 p01 = __fmul2_rn(f0, w01);
        const float2 p23 = __fmul2_rn(f1, w23);
        sum = __fadd2_rn(p01, p23);
    }
    return __fadd_rn(sum.x, sum.y);
}

CUTE_DEVICE float fold_pair_sumsq(uint2 x0, uint2 x1) {
    return __fadd_rn(sumsq_vec4(x0), sumsq_vec4(x1));
}

template <bool kUseFma>
CUTE_DEVICE float fold_pair_dot(uint2 x0, uint2 x1, float4 w0, float4 w1) {
    return __fadd_rn(dot_vec4<kUseFma>(x0, w0), dot_vec4<kUseFma>(x1, w1));
}

template <int kMTile>
CUTE_DEVICE void reduce_sumsq_tokens(
    const uint2 (&xm)[kMTile][kThreadQuads], int lane, int k_tile, int pair,
    float (&s_tile)[kMTile][kHc + 1][kNumKTiles][kPairsPerTile]) {
    CUTLASS_PRAGMA_UNROLL
    for (int t = 0; t + 1 < kMTile; t += 2) {
        float s0 = fold_pair_sumsq(xm[t][0], xm[t][1]);
        float s1 = fold_pair_sumsq(xm[t + 1][0], xm[t + 1][1]);
        warp_reduce_halfpair_x2(s0, s1);
        if (lane == 0) {
            s_tile[t][kHc][k_tile][pair] = s0;
            s_tile[t + 1][kHc][k_tile][pair] = s1;
        }
    }
    if constexpr (kMTile % 2 == 1) {
        const float sq = warp_reduce_halfpair(
            fold_pair_sumsq(xm[kMTile - 1][0], xm[kMTile - 1][1]));
        if (lane == 0) s_tile[kMTile - 1][kHc][k_tile][pair] = sq;
    }
}

template <int kMTile, bool kUseFma>
CUTE_DEVICE void reduce_row_tokens(
    const uint2 (&xm)[kMTile][kThreadQuads], float4 w0, float4 w1, int lane,
    int r, int k_tile, int pair,
    float (&s_tile)[kMTile][kHc + 1][kNumKTiles][kPairsPerTile]) {
    CUTLASS_PRAGMA_UNROLL
    for (int t = 0; t + 1 < kMTile; t += 2) {
        float m0 = fold_pair_dot<kUseFma>(xm[t][0], xm[t][1], w0, w1);
        float m1 = fold_pair_dot<kUseFma>(xm[t + 1][0], xm[t + 1][1], w0, w1);
        warp_reduce_halfpair_x2(m0, m1);
        if (lane == 0) {
            s_tile[t][r][k_tile][pair] = m0;
            s_tile[t + 1][r][k_tile][pair] = m1;
        }
    }
    if constexpr (kMTile % 2 == 1) {
        const float mr = warp_reduce_halfpair(fold_pair_dot<kUseFma>(
            xm[kMTile - 1][0], xm[kMTile - 1][1], w0, w1));
        if (lane == 0) s_tile[kMTile - 1][r][k_tile][pair] = mr;
    }
}

CUTE_DEVICE float compute_pre_weight(float mix_r, float sumsq, float scale_v,
                                     float base_r, float norm_eps,
                                     float hc_eps) {
    const float mean_sq = __fadd_rn(__fmul_rn(sumsq, kInvKTotal), norm_eps);
    float inv_rms;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv_rms) : "f"(mean_sq));
    const float logit = __fmaf_rn(__fmul_rn(mix_r, inv_rms), scale_v, base_r);
    const float neg_scaled = __fmul_rn(logit, kNegLog2e);
    float ex;
    asm("ex2.approx.f32 %0, %1;" : "=f"(ex) : "f"(neg_scaled));
    const float denom = __fadd_rn(ex, 1.0f);
    float sig;
    asm("div.full.f32 %0, %1, %2;" : "=f"(sig) : "f"(1.0f), "f"(denom));
    return __fadd_rn(sig, hc_eps);
}

CUTE_DEVICE float weighted_sum4(float a0, float a1, float a2, float a3,
                                const float (&pre)[kHc]) {
    float acc = __fadd_rn(__fmul_rn(pre[0], a0), __fmul_rn(pre[1], a1));
    acc = __fmaf_rn(pre[2], a2, acc);
    return __fmaf_rn(pre[3], a3, acc);
}

CUTE_DEVICE float mean4(float a0, float a1, float a2, float a3) {
    return __fmul_rn(__fadd_rn(__fadd_rn(__fadd_rn(a0, a1), a2), a3), kInvHc);
}

template <bool kReturnMean>
CUTE_DEVICE void combine_bf16x2(uint32_t x0, uint32_t x1, uint32_t x2,
                                uint32_t x3, const float (&pre)[kHc],
                                uint32_t& y_word, uint32_t& mean_word) {
    const float2 f0 = bf16x2_to_float2_opaque(x0);
    const float2 f1 = bf16x2_to_float2_opaque(x1);
    const float2 f2 = bf16x2_to_float2_opaque(x2);
    const float2 f3 = bf16x2_to_float2_opaque(x3);
    y_word = pack_bf16_rn(weighted_sum4(f0.x, f1.x, f2.x, f3.x, pre),
                          weighted_sum4(f0.y, f1.y, f2.y, f3.y, pre));
    if constexpr (kReturnMean) {
        mean_word = pack_bf16_rn(mean4(f0.x, f1.x, f2.x, f3.x),
                                 mean4(f0.y, f1.y, f2.y, f3.y));
    }
}

template <int kMTile, int kRegTokens, bool kReturnMean>
__global__ void __launch_bounds__(kThreads, 1)
    fused_hc_head_kernel(const __nv_bfloat16* __restrict__ x,
                         const float* __restrict__ hc_fn,
                         const float* __restrict__ hc_scale,
                         const float* __restrict__ hc_base,
                         __nv_bfloat16* __restrict__ y,
                         __nv_bfloat16* __restrict__ aux_mean,
                         int64_t num_tokens, float norm_eps, float hc_eps) {
    constexpr int kSmemTokens = kMTile - kRegTokens;
    static_assert(kRegTokens >= 1 && kRegTokens <= kMTile);

    extern __shared__ __align__(16) uint2 s_x_extra[];
    __shared__ float s_scale;
    __shared__ float s_base[kHc];
    __shared__ alignas(
        16) float s_tile[kMTile][kHc + 1][kNumKTiles][kPairsPerTile];
    __shared__ float s_chunk[kMTile][kNumKTiles][kHc + 1];
    __shared__ float s_pre[kMTile][kHc];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / kWarpSize;
    const int lane = tid % kWarpSize;
    const int tile_in_stream = warp >> 1;
    const int pair = warp & 1;
    const int half = lane >> 4;
    const int g = lane & 15;
    const int sw = pair + 2 * half;
    const int d0 = tile_in_stream * kTileK + sw * kSubWarpCols + g * kVec;
    const int d1 = d0 + kQuadStride;
    const int64_t tok0 = static_cast<int64_t>(blockIdx.x) * kMTile;

    pdl_wait();
    if (tid == 0) s_scale = __ldg(hc_scale);
    if (tid < kHc) s_base[tid] = __ldg(hc_base + tid);

    // Keep kRegTokens in registers and kSmemTokens in dynamic SMEM so every
    // tier has register headroom for wide hc_fn load rotation and zero spills.
    uint2 xv[kRegTokens][kHc][kThreadQuads];
    CUTLASS_PRAGMA_UNROLL
    for (int t = 0; t < kRegTokens; ++t) {
        const int64_t tok = tok0 + t;
        const bool valid = tok < num_tokens;
        CUTLASS_PRAGMA_UNROLL
        for (int m = 0; m < kHc; ++m) {
            const __nv_bfloat16* x_stream = x + (tok * kHc + m) * kHidden;
            xv[t][m][0] = valid ? *reinterpret_cast<const uint2*>(x_stream + d0)
                                : make_uint2(0u, 0u);
            xv[t][m][1] = valid ? *reinterpret_cast<const uint2*>(x_stream + d1)
                                : make_uint2(0u, 0u);
        }
    }
    if constexpr (kSmemTokens > 0) {
        CUTLASS_PRAGMA_UNROLL
        for (int e = 0; e < kSmemTokens; ++e) {
            const int64_t tok = tok0 + kRegTokens + e;
            const bool valid = tok < num_tokens;
            CUTLASS_PRAGMA_UNROLL
            for (int m = 0; m < kHc; ++m) {
                const __nv_bfloat16* x_stream = x + (tok * kHc + m) * kHidden;
                s_x_extra[((e * kHc + m) * kThreadQuads + 0) * kThreads + tid] =
                    valid ? *reinterpret_cast<const uint2*>(x_stream + d0)
                          : make_uint2(0u, 0u);
                s_x_extra[((e * kHc + m) * kThreadQuads + 1) * kThreads + tid] =
                    valid ? *reinterpret_cast<const uint2*>(x_stream + d1)
                          : make_uint2(0u, 0u);
            }
        }
    }

    // Software-pipeline hc_fn loads ahead of reductions to overlap L2 latency
    // with compute and warp shuffles.
    float4 w0_a = __ldg(reinterpret_cast<const float4*>(hc_fn + d0));
    float4 w0_b = __ldg(reinterpret_cast<const float4*>(hc_fn + d1));
    CUTLASS_PRAGMA_UNROLL
    for (int m = 0; m < kHc; ++m) {
        const int k_tile = m * kTilesPerStream + tile_in_stream;
        uint2 xm[kMTile][kThreadQuads];
        CUTLASS_PRAGMA_UNROLL
        for (int t = 0; t < kRegTokens; ++t) {
            xm[t][0] = xv[t][m][0];
            xm[t][1] = xv[t][m][1];
        }
        if constexpr (kSmemTokens > 0) {
            CUTLASS_PRAGMA_UNROLL
            for (int e = 0; e < kSmemTokens; ++e) {
                xm[kRegTokens + e][0] =
                    s_x_extra[((e * kHc + m) * kThreadQuads + 0) * kThreads +
                              tid];
                xm[kRegTokens + e][1] =
                    s_x_extra[((e * kHc + m) * kThreadQuads + 1) * kThreads +
                              tid];
            }
        }

        reduce_sumsq_tokens<kMTile>(xm, lane, k_tile, pair, s_tile);

        const float* fn_r1 = hc_fn + (1 * kHc + m) * kHidden;
        const float4 w1_a = __ldg(reinterpret_cast<const float4*>(fn_r1 + d0));
        const float4 w1_b = __ldg(reinterpret_cast<const float4*>(fn_r1 + d1));
        reduce_row_tokens<kMTile, false>(xm, w0_a, w0_b, lane, 0, k_tile, pair,
                                         s_tile);

        const float* fn_r2 = hc_fn + (2 * kHc + m) * kHidden;
        const float4 w2_a = __ldg(reinterpret_cast<const float4*>(fn_r2 + d0));
        const float4 w2_b = __ldg(reinterpret_cast<const float4*>(fn_r2 + d1));
        reduce_row_tokens<kMTile, false>(xm, w1_a, w1_b, lane, 1, k_tile, pair,
                                         s_tile);

        const float* fn_r3 = hc_fn + (3 * kHc + m) * kHidden;
        const float4 w3_a = __ldg(reinterpret_cast<const float4*>(fn_r3 + d0));
        const float4 w3_b = __ldg(reinterpret_cast<const float4*>(fn_r3 + d1));
        reduce_row_tokens<kMTile, false>(xm, w2_a, w2_b, lane, 2, k_tile, pair,
                                         s_tile);

        if (m + 1 < kHc) {
            const float* fn_next = hc_fn + (0 * kHc + (m + 1)) * kHidden;
            w0_a = __ldg(reinterpret_cast<const float4*>(fn_next + d0));
            w0_b = __ldg(reinterpret_cast<const float4*>(fn_next + d1));
        }
        reduce_row_tokens<kMTile, true>(xm, w3_a, w3_b, lane, 3, k_tile, pair,
                                        s_tile);
    }
    __syncthreads();

    if (warp < kMTile) {
        CUTLASS_PRAGMA_UNROLL
        for (int r = 0; r < kHc + 1; ++r) {
            const float2 tv =
                *reinterpret_cast<const float2*>(&s_tile[warp][r][lane][0]);
            s_chunk[warp][lane][r] = __fadd_rn(tv.x, tv.y);
        }
        __syncwarp();
        float acc = 0.0f;
        if (lane < kHc + 1) {
#pragma unroll 8
            for (int k = 0; k < kNumKTiles; ++k) {
                acc = __fadd_rn(acc, s_chunk[warp][k][lane]);
            }
        }
        const float sq_tot = __shfl_sync(0xffffffffu, acc, kHc);
        if (lane < kHc) {
            s_pre[warp][lane] = compute_pre_weight(
                acc, sq_tot, s_scale, s_base[lane], norm_eps, hc_eps);
        }
    }
    __syncthreads();
    pdl_trigger();

    CUTLASS_PRAGMA_UNROLL
    for (int t = 0; t < kMTile; ++t) {
        const int64_t tok = tok0 + t;
        if (tok >= num_tokens) break;
        float pre[kHc];
        CUTLASS_PRAGMA_UNROLL
        for (int r = 0; r < kHc; ++r) pre[r] = s_pre[t][r];

        __nv_bfloat16* y_tok = y + tok * kHidden;
        __nv_bfloat16* mean_tok =
            kReturnMean ? (aux_mean + tok * kHidden) : nullptr;
        CUTLASS_PRAGMA_UNROLL
        for (int q = 0; q < kThreadQuads; ++q) {
            const int d = q == 0 ? d0 : d1;
            uint2 r0, r1, r2, r3;
            if constexpr (kSmemTokens > 0) {
                if (t < kRegTokens) {
                    r0 = xv[t][0][q];
                    r1 = xv[t][1][q];
                    r2 = xv[t][2][q];
                    r3 = xv[t][3][q];
                } else {
                    const int e = t - kRegTokens;
                    r0 = s_x_extra[((e * kHc + 0) * kThreadQuads + q) *
                                       kThreads +
                                   tid];
                    r1 = s_x_extra[((e * kHc + 1) * kThreadQuads + q) *
                                       kThreads +
                                   tid];
                    r2 = s_x_extra[((e * kHc + 2) * kThreadQuads + q) *
                                       kThreads +
                                   tid];
                    r3 = s_x_extra[((e * kHc + 3) * kThreadQuads + q) *
                                       kThreads +
                                   tid];
                }
            } else {
                r0 = xv[t][0][q];
                r1 = xv[t][1][q];
                r2 = xv[t][2][q];
                r3 = xv[t][3][q];
            }
            uint2 y_out;
            uint2 m_out;
            combine_bf16x2<kReturnMean>(r0.x, r1.x, r2.x, r3.x, pre, y_out.x,
                                        m_out.x);
            combine_bf16x2<kReturnMean>(r0.y, r1.y, r2.y, r3.y, pre, y_out.y,
                                        m_out.y);
            *reinterpret_cast<uint2*>(y_tok + d) = y_out;
            if constexpr (kReturnMean) {
                *reinterpret_cast<uint2*>(mean_tok + d) = m_out;
            }
        }
    }
}

void CheckComputeCapability(int device_index) {
    static std::atomic<uint64_t> verified_mask{0};
    const uint64_t bit = device_index >= 0 && device_index < 64
                             ? (uint64_t{1} << device_index)
                             : 0;
    if (bit != 0 &&
        (verified_mask.load(std::memory_order_acquire) & bit) != 0) {
        return;
    }
    int major = 0;
    HALOPS_CUDA_CHECK(cudaDeviceGetAttribute(
        &major, cudaDevAttrComputeCapabilityMajor, device_index));
    TORCH_CHECK(major >= 10,
                "fused_hc_head requires compute capability >= 10.0, got ",
                major, ".x");
    if (bit != 0) verified_mask.fetch_or(bit, std::memory_order_release);
}

void CheckFusedHcHeadInputs(const torch::Tensor& x, const torch::Tensor& hc_fn,
                            const torch::Tensor& hc_scale,
                            const torch::Tensor& hc_base, double norm_eps,
                            double hc_eps) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor, got ", x.device());
    TORCH_CHECK(x.dim() == 3, "x must be 3D [T, 4, 4096], got ", x.sizes());
    TORCH_CHECK(x.size(0) <= std::numeric_limits<int>::max(),
                "fused_hc_head: num_tokens (", x.size(0),
                ") exceeds maximum supported int32 bound (",
                std::numeric_limits<int>::max(), ")");
    TORCH_CHECK(x.size(1) == kHc && x.size(2) == kHidden,
                "fused_hc_head only supports hc=4 and hidden=4096, got ",
                x.sizes());
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && x.is_contiguous(),
                "x must be a contiguous BFloat16 tensor, got ", x.scalar_type(),
                " contiguous=", x.is_contiguous());
    TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % alignof(uint2) == 0,
                "x data pointer must be 8-byte aligned");

    const auto dev = x.device();
    TORCH_CHECK(hc_fn.device() == dev && hc_fn.dim() == 2 &&
                    hc_fn.size(0) == kHc && hc_fn.size(1) == kKTotal &&
                    hc_fn.scalar_type() == torch::kFloat32 &&
                    hc_fn.is_contiguous(),
                "hc_fn must be a contiguous Float tensor of shape [4, 16384] "
                "on ",
                dev, ", got ", hc_fn.scalar_type(), " ", hc_fn.sizes(), " on ",
                hc_fn.device());
    TORCH_CHECK(
        reinterpret_cast<uintptr_t>(hc_fn.data_ptr()) % alignof(float4) == 0,
        "hc_fn data pointer must be 16-byte aligned");

    TORCH_CHECK(hc_scale.device() == dev && hc_scale.numel() == 1 &&
                    hc_scale.scalar_type() == torch::kFloat32 &&
                    hc_scale.is_contiguous(),
                "hc_scale must be a contiguous 1-element Float tensor on ", dev,
                ", got ", hc_scale.scalar_type(), " ", hc_scale.sizes(), " on ",
                hc_scale.device());

    TORCH_CHECK(hc_base.device() == dev && hc_base.dim() == 1 &&
                    hc_base.size(0) == kHc &&
                    hc_base.scalar_type() == torch::kFloat32 &&
                    hc_base.is_contiguous(),
                "hc_base must be a contiguous Float tensor of shape [4] on ",
                dev, ", got ", hc_base.scalar_type(), " ", hc_base.sizes(),
                " on ", hc_base.device());

    TORCH_CHECK(std::isfinite(norm_eps) && norm_eps >= 0.0,
                "norm_eps must be finite and non-negative, got ", norm_eps);
    TORCH_CHECK(std::isfinite(hc_eps), "hc_eps must be finite, got ", hc_eps);
}

template <int kMTile, int kRegTokens>
void LaunchFusedHcHeadTile(const __nv_bfloat16* x_ptr, const float* fn_ptr,
                           const float* scale_ptr, const float* base_ptr,
                           __nv_bfloat16* y_ptr, __nv_bfloat16* mean_ptr,
                           int64_t num_tokens, float norm_eps, float hc_eps,
                           bool return_mean, bool use_pdl,
                           cudaStream_t stream) {
    const int64_t blocks = (num_tokens + kMTile - 1) / kMTile;
    TORCH_CHECK(blocks <= std::numeric_limits<int>::max(),
                "fused_hc_head: gridDim.x (", blocks, ") exceeds int32 bound");
    const dim3 grid(static_cast<unsigned int>(blocks));
    const dim3 block(kThreads);
    const auto kernel = return_mean
                            ? fused_hc_head_kernel<kMTile, kRegTokens, true>
                            : fused_hc_head_kernel<kMTile, kRegTokens, false>;
    constexpr int kSmemTokens = kMTile - kRegTokens;
    constexpr std::size_t kDynSmemBytes =
        static_cast<std::size_t>(kSmemTokens) * kHc * kThreadQuads * kThreads *
        sizeof(uint2);
    if constexpr (kDynSmemBytes > kDefaultMaxSmemBytes) {
        HALOPS_CUDA_CHECK(cudaFuncSetAttribute(
            kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kDynSmemBytes)));
    }
    HALOPS_CUDA_CHECK(
        LaunchKernelWithPdl(kernel, grid, block, kNoCluster, kDynSmemBytes,
                            stream, use_pdl, x_ptr, fn_ptr, scale_ptr, base_ptr,
                            y_ptr, mean_ptr, num_tokens, norm_eps, hc_eps));
}

}  // namespace

std::vector<torch::Tensor> FusedHcHead(const torch::Tensor& x,
                                       const torch::Tensor& hc_fn,
                                       const torch::Tensor& hc_scale,
                                       const torch::Tensor& hc_base,
                                       double norm_eps, double hc_eps,
                                       bool return_mean, bool use_pdl) {
    CheckFusedHcHeadInputs(x, hc_fn, hc_scale, hc_base, norm_eps, hc_eps);
    const CudaDeviceGuard device_guard(x.device());
    CheckComputeCapability(x.get_device());
    const int64_t num_tokens = x.size(0);

    torch::Tensor y = torch::empty({num_tokens, kHidden}, x.options());
    torch::Tensor aux_mean;
    if (return_mean) {
        aux_mean = torch::empty({num_tokens, kHidden}, x.options());
    }
    if (num_tokens == 0) {
        if (return_mean) return {y, aux_mean};
        return {y};
    }

    const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    const float* fn_ptr = hc_fn.const_data_ptr<float>();
    const float* scale_ptr = hc_scale.const_data_ptr<float>();
    const float* base_ptr = hc_base.const_data_ptr<float>();
    auto* y_ptr = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
    auto* mean_ptr = return_mean
                         ? reinterpret_cast<__nv_bfloat16*>(aux_mean.data_ptr())
                         : nullptr;
    const cudaStream_t stream = GetCurrentCUDAStream(x);
    const float norm_eps_f = static_cast<float>(norm_eps);
    const float hc_eps_f = static_cast<float>(hc_eps);
    const int sm_count = CurrentDeviceSmCount();

    if (num_tokens <= sm_count) {
        LaunchFusedHcHeadTile<1, 1>(x_ptr, fn_ptr, scale_ptr, base_ptr, y_ptr,
                                    mean_ptr, num_tokens, norm_eps_f, hc_eps_f,
                                    return_mean, use_pdl, stream);
    } else if (num_tokens <= 2 * sm_count) {
        LaunchFusedHcHeadTile<2, 1>(x_ptr, fn_ptr, scale_ptr, base_ptr, y_ptr,
                                    mean_ptr, num_tokens, norm_eps_f, hc_eps_f,
                                    return_mean, use_pdl, stream);
    } else if (num_tokens <= 3 * sm_count) {
        LaunchFusedHcHeadTile<3, 2>(x_ptr, fn_ptr, scale_ptr, base_ptr, y_ptr,
                                    mean_ptr, num_tokens, norm_eps_f, hc_eps_f,
                                    return_mean, use_pdl, stream);
    } else {
        LaunchFusedHcHeadTile<4, 2>(x_ptr, fn_ptr, scale_ptr, base_ptr, y_ptr,
                                    mean_ptr, num_tokens, norm_eps_f, hc_eps_f,
                                    return_mean, use_pdl, stream);
    }

    if (return_mean) return {y, aux_mean};
    return {y};
}

}  // namespace halops
