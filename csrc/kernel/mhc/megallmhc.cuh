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
#include <cutlass/arch/barrier.h>

#include <cstddef>
#include <cstdint>
#include <cute/arch/copy_sm100.hpp>
#include <cute/arch/copy_sm75.hpp>
#include <cute/arch/copy_sm90.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <cute/arch/mma_sm80.hpp>

#include "common/mx_quant.cuh"
#include "common/pdl.cuh"
#include "common/ptx.cuh"
#include "kernel/mhc/megallmhc_utils.cuh"

namespace halops::mhc {

template <int Hidden, int Hc = 4, int Ring = 2, int FinCols = 16>
struct MhcKernelTraits {
    static constexpr int kHidden = Hidden;
    static constexpr int kHc = Hc;
    static constexpr int kRing = Ring;
    static constexpr int kFinCols = FinCols;
    static constexpr int kFinNumRegs = 56;
    static constexpr int kPartMinBlocks = 3;

    static constexpr int kMixDim = kHc * 2 + kHc * kHc;
    static constexpr int kPC = kHc + kHc * kHc;
    static constexpr int kScaleGroups = 3;
    static constexpr int kSqSlot = kMixDim;
    static constexpr int kSfCols = kHidden / mxfp8::kGroup;
    static constexpr int kSfWords = kSfCols / mxfp8::kAtomCols;
    static constexpr uint32_t kSharedSfPad = 0x7F7F7F7Fu;
    static constexpr int64_t kStaticPartMaxTokens = 1024;
    static constexpr size_t kMaxCachedPartStreams = 16;
    static constexpr size_t kMoeAlignBytes = 32;
    static constexpr size_t kVecAlignBytes = 16;
    static constexpr size_t kFnAlignBytes = 8;

    static constexpr int kMTile = 16;
    static constexpr int kNTile = 8;
    static constexpr int kNTiles = kMixDim / kNTile;
    static constexpr int kSwizzleRowBytes = 128;
    static constexpr int kSwizzleAtomBytes = 8 * kSwizzleRowBytes;
    static constexpr int kCtaCols = kSwizzleRowBytes / sizeof(__nv_bfloat16);
    static constexpr int kWarpCols = 16;
    static constexpr int kChunks = kHidden / kCtaCols;
    static constexpr int kPartComputeWarps = kCtaCols / kWarpCols;
    static constexpr int kPartLoadWarpId = 0;
    static constexpr int kPartNumWarp = kPartComputeWarps + 1;
    static constexpr int kPartComputeThreads = 32 * kPartComputeWarps;
    static constexpr int kPartThreads = 32 * kPartNumWarp;
    static constexpr int kPartW = 32;
    static constexpr int kPartVecs = kPartW * sizeof(float) / sizeof(uint4);

    static constexpr int kQBytes = kMTile * kSwizzleRowBytes;
    static constexpr int kRedStride = 28;
    static constexpr int kInFullArrivals = 1 + kMTile;

    template <bool kHasShared>
    struct alignas(kSwizzleAtomBytes) PartSmem {
        static constexpr int kSharedStages = kHasShared ? kRing : 1;
        static constexpr int kSharedElems =
            kHasShared ? (kMTile * kCtaCols) : 1;
        alignas(kSwizzleAtomBytes) __nv_bfloat16 x_in[kRing][kMTile * kCtaCols];
        alignas(kSwizzleAtomBytes)
            __nv_bfloat16 res_in[kRing][kHc][kMTile * kCtaCols];
        alignas(kSwizzleAtomBytes)
            __nv_bfloat16 res_out[kRing][kHc][kMTile * kCtaCols];
        __nv_bfloat16 shared_in[kSharedStages][kSharedElems];
        alignas(16) float post_s[kRing][kMTile][kHc];
        alignas(16) float comb_s[kRing][kMTile][kHc][kHc];
        alignas(16) float red[kRing][kPartComputeWarps][kMTile][kRedStride];
        alignas(8) uint64_t in_full[kRing];
        alignas(8) uint64_t in_empty[kRing];
        alignas(8) uint64_t out_full[kRing];
        alignas(8) uint64_t out_empty[kRing];
    };

    template <bool kHasShared>
    struct PartLayout {
        static constexpr size_t kPartSmem = sizeof(PartSmem<kHasShared>);
    };

    static constexpr int kFinComputeWarps = kHidden / kFinCols / 32;
    static constexpr int kFinSinkhornWarpId = kFinComputeWarps;
    static constexpr int kFinNumWarp = kFinSinkhornWarpId + 1;
    static constexpr int kFinComputeThreads = 32 * kFinComputeWarps;
    static constexpr int kFinThreads = 32 * kFinNumWarp;
    static constexpr int kSmRegs = 65536;
    static constexpr int kSmThreads = 2048;
    static constexpr int kFinBlocksByRegs =
        kSmRegs / (kFinThreads * kFinNumRegs);
    static constexpr int kFinBlocksByThreads = kSmThreads / kFinThreads;
    static constexpr int kFinMinBlocks = kFinBlocksByRegs < kFinBlocksByThreads
                                             ? kFinBlocksByRegs
                                             : kFinBlocksByThreads;
    static constexpr int kBf16PerVec = sizeof(uint4) / sizeof(__nv_bfloat16);
    static constexpr int kFinVecs = kFinCols / kBf16PerVec;
    static constexpr int kFinQVecs = kFinCols / sizeof(uint4);
    static constexpr int kGroupThreads = mxfp8::kGroup / kFinCols;

    static_assert(kRing >= 2);
    static_assert(kMTile < 32);
    static_assert((kMTile * kMixDim / 4) % 32 == 0);
    static_assert(kHc * sizeof(float) % sizeof(uint4) == 0);
    static_assert(kMixDim % kNTile == 0);
    static_assert(kPartW >= kMixDim + 1 && 32 % kPartVecs == 0);
    static_assert(kRedStride >= kMixDim && kRedStride % 4 == 0);
    static_assert(kHidden % kCtaCols == 0);
    static_assert(kFinCols % sizeof(uint4) == 0 &&
                  mxfp8::kGroup % kFinCols == 0);
    static_assert(kHidden % (32 * kFinCols) == 0);
    static_assert(kFinThreads <= 1024);
    static_assert(kFinMinBlocks >= 1);
    static_assert((kChunks * kPartVecs) % kFinComputeThreads == 0);
    static_assert(offsetof(PartSmem<true>, shared_in) % kSwizzleAtomBytes == 0);
    static_assert(PartLayout<true>::kPartSmem <= 64 * 1024);
};

struct PartialParams {
    const float* __restrict__ post;
    const float* __restrict__ comb;
    const float* __restrict__ fn;
    float* __restrict__ part;
    int num_tokens;
    int num_m_tiles;
    int subs;
};

struct Params {
    const __nv_bfloat16* __restrict__ x;
    const __nv_bfloat16* __restrict__ shared;
    const __nv_bfloat16* __restrict__ residual;
    const float* __restrict__ post;
    const float* __restrict__ comb;
    const float* __restrict__ fn;
    const float* __restrict__ hc_scale;
    const float* __restrict__ hc_base;
    const __nv_bfloat16* __restrict__ norm_weight;
    __nv_bfloat16* __restrict__ residual_out;
    __nv_bfloat16* __restrict__ layer_out;
    float* __restrict__ post_out;
    float* __restrict__ comb_out;
    uint8_t* __restrict__ q_out;
    uint8_t* __restrict__ sf_out;
    uint32_t* __restrict__ shared_sf;
    __nv_bfloat16* __restrict__ moe_out;
    const int32_t* __restrict__ valid_count;
    int64_t shared_sf_pitch;
    int num_tokens;
    int sf_swizzle;
    int sinkhorn_repeat;
    float rms_eps;
    float hc_pre_eps;
    float hc_sinkhorn_eps;
    float hc_post_mult;
    float norm_eps;
};

struct TmaMaps {
    CUtensorMap x, shared, res, out;
};

template <typename Traits, bool kAlignFleet>
CUTE_DEVICE float mix_rms(float sqrsum, float eps) {
    constexpr float kN = static_cast<float>(Traits::kHc * Traits::kHidden);
    if constexpr (kAlignFleet)
        return 1.0f / (sqrtf(sqrsum / kN) + eps);
    else
        return rsqrtf(sqrsum / kN + eps);
}

CUTE_DEVICE cute::uint128_t& frag_at(void* slot, uint32_t byte_off) {
    return *reinterpret_cast<cute::uint128_t*>(static_cast<uint8_t*>(slot) +
                                               byte_off);
}

template <typename Traits, bool kHasShared>
CUTE_DEVICE void mix_tile(
    typename Traits::template PartSmem<kHasShared>& smem, int slot, int cw,
    uint32_t mat_off, const uint32_t (&wb)[Traits::kNTiles][Traits::kHc][2][2],
    int lane, bool wait_out_empty, int out_empty_phase) {
    using Ldsm = cute::SM75_U32x4_LDSM_N;
    using Mma = cute::SM80_16x8x16_F32BF16BF16F32_TN;
    constexpr int kHc = Traits::kHc, kNTiles = Traits::kNTiles;
    const int g = lane >> 2, t = lane & 3;
    uint32_t xa[4], sa[4], ra[kHc][4];
    copy_to_regs<Ldsm>(frag_at(smem.x_in[slot], mat_off), xa);
    if constexpr (kHasShared)
        copy_to_regs<Ldsm>(frag_at(smem.shared_in[slot], mat_off), sa);
#pragma unroll
    for (int j = 0; j < kHc; ++j)
        copy_to_regs<Ldsm>(frag_at(smem.res_in[slot][j], mat_off), ra[j]);
    uint32_t a[kHc][4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int ridx = g + 8 * (k & 1);
        const float* pp = smem.post_s[slot][ridx];
        const float* cp = smem.comb_s[slot][ridx][0];
        float2 hin = bf16x2_to_float2(xa[k]);
        if constexpr (kHasShared)
            hin = __fadd2_rn(hin, bf16x2_to_float2(sa[k]));
        float2 r[kHc];
#pragma unroll
        for (int i = 0; i < kHc; ++i) r[i] = bf16x2_to_float2(ra[i][k]);
#pragma unroll
        for (int j = 0; j < kHc; ++j) {
            float2 acc =
                __ffma2_rn(splat(pp[j]), hin, __fmul2_rn(splat(cp[j]), r[0]));
#pragma unroll
            for (int i = 1; i < kHc; ++i)
                acc = __ffma2_rn(splat(cp[i * kHc + j]), r[i], acc);
            a[j][k] = pack_bf16_rn(acc.x, acc.y);
        }
    }
    __syncwarp();
    if (lane == 0) cutlass::arch::ClusterBarrier::arrive(&smem.in_empty[slot]);
    if (wait_out_empty) {
        cutlass::arch::ClusterBarrier::wait(&smem.out_empty[slot],
                                            out_empty_phase);
    }
#pragma unroll
    for (int j = 0; j < kHc; ++j)
        cute::SM90_U32x4_STSM_N::copy(a[j][0], a[j][1], a[j][2], a[j][3],
                                      frag_at(smem.res_out[slot][j], mat_off));
    float cc0[kNTiles][4], cc1[kNTiles][4];
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
        for (int j = 0; j < kHc; ++j) {
            float(&d)[4] = (j & 1) ? cc1[nt] : cc0[nt];
            if (j < 2) {
                Mma::fma(d[0], d[1], d[2], d[3], a[j][0], a[j][1], a[j][2],
                         a[j][3], wb[nt][j][1][0], wb[nt][j][1][1], 0.0f, 0.0f,
                         0.0f, 0.0f);
            } else {
                Mma::fma(d[0], d[1], d[2], d[3], a[j][0], a[j][1], a[j][2],
                         a[j][3], wb[nt][j][1][0], wb[nt][j][1][1], d[0], d[1],
                         d[2], d[3]);
            }
        }
    }
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
        for (int j = 0; j < kHc; ++j) {
            float(&d)[4] = (j & 1) ? cc1[nt] : cc0[nt];
            Mma::fma(d[0], d[1], d[2], d[3], a[j][0], a[j][1], a[j][2], a[j][3],
                     wb[nt][j][0][0], wb[nt][j][0][1], d[0], d[1], d[2], d[3]);
        }
    }
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
        *reinterpret_cast<float2*>(
            &smem.red[slot][cw][g][Traits::kNTile * nt + 2 * t]) =
            make_float2(cc0[nt][0] + cc1[nt][0], cc0[nt][1] + cc1[nt][1]);
        *reinterpret_cast<float2*>(
            &smem.red[slot][cw][g + 8][Traits::kNTile * nt + 2 * t]) =
            make_float2(cc0[nt][2] + cc1[nt][2], cc0[nt][3] + cc1[nt][3]);
    }
}

template <typename Traits>
CUTE_DEVICE void store_part(
    const float (
        &red)[Traits::kPartComputeWarps][Traits::kMTile][Traits::kRedStride],
    float* part, int m0, int num_tokens, int chunk, int lane) {
    constexpr int kVecsPerRow = Traits::kMixDim / 4;
    constexpr int kPasses = (Traits::kMTile * kVecsPerRow) / 32;
#pragma unroll
    for (int c = 0; c < kPasses; ++c) {
        const int idx = c * 32 + lane;
        const int tk = idx / kVecsPerRow;
        const int q4 = idx - tk * kVecsPerRow;
        const int tok = m0 + tk;
        if (tok < num_tokens) {
            float4 s = *reinterpret_cast<const float4*>(&red[0][tk][4 * q4]);
#pragma unroll
            for (int w = 1; w < Traits::kPartComputeWarps; ++w) {
                const float4 v =
                    *reinterpret_cast<const float4*>(&red[w][tk][4 * q4]);
                s.x += v.x;
                s.y += v.y;
                s.z += v.z;
                s.w += v.w;
            }
            *reinterpret_cast<float4*>(
                &part[(static_cast<int64_t>(tok) * Traits::kChunks + chunk) *
                          Traits::kPartW +
                      4 * q4]) = s;
        }
    }
}

template <typename Traits, bool kHasShared>
CUTE_DEVICE void issue_stage(
    const PartialParams& p, const TmaMaps& tm,
    typename Traits::template PartSmem<kHasShared>& smem, int slot, int m_tile,
    int col0, int lane) {
    constexpr int kHc = Traits::kHc;
    constexpr int kTxBytes = (kHc + 1 + (kHasShared ? 1 : 0)) * Traits::kQBytes;
    constexpr auto kHint =
        static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_FIRST);
    const int m0 = m_tile * Traits::kMTile;
    uint64_t* const bar = &smem.in_full[slot];
    if (lane == 0) {
        cutlass::arch::ClusterTransactionBarrier::arrive_and_expect_tx(
            bar, kTxBytes);
        cute::SM90_TMA_LOAD_2D::copy(&tm.x, bar, kHint, smem.x_in[slot], col0,
                                     m0);
        if constexpr (kHasShared)
            cute::SM90_TMA_LOAD_2D::copy(&tm.shared, bar, kHint,
                                         smem.shared_in[slot], col0, m0);
#pragma unroll
        for (int j = 0; j < kHc; ++j)
            cute::SM90_TMA_LOAD_3D::copy(&tm.res, bar, kHint,
                                         smem.res_in[slot][j], col0, j, m0);
    } else if (lane <= Traits::kMTile) {
        const int r = lane - 1;
        const int row = m0 + r;
        if (row < p.num_tokens) {
            *reinterpret_cast<float4*>(smem.post_s[slot][r]) =
                __ldg(reinterpret_cast<const float4*>(
                    p.post + static_cast<int64_t>(row) * kHc));
#pragma unroll
            for (int i = 0; i < kHc; ++i)
                *reinterpret_cast<float4*>(smem.comb_s[slot][r][i]) =
                    __ldg(reinterpret_cast<const float4*>(
                        p.comb + (static_cast<int64_t>(row) * kHc + i) * kHc));
        } else {
            *reinterpret_cast<float4*>(smem.post_s[slot][r]) =
                make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int i = 0; i < kHc; ++i)
                *reinterpret_cast<float4*>(smem.comb_s[slot][r][i]) =
                    make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        cutlass::arch::ClusterBarrier::arrive(bar);
    }
}

template <typename Traits, bool kHasShared>
CUTE_DEVICE void store_residual(
    const TmaMaps& tm, typename Traits::template PartSmem<kHasShared>& smem,
    int slot, int col0, int m0) {
#pragma unroll
    for (int j = 0; j < Traits::kHc; ++j)
        cute::SM90_TMA_STORE_3D::copy(&tm.out, smem.res_out[slot][j], col0, j,
                                      m0);
    cute::tma_store_arrive();
}

template <typename Traits, bool kHasShared>
__global__ void __launch_bounds__(Traits::kPartThreads, Traits::kPartMinBlocks)
    megallmhc_partial_kernel(const __grid_constant__ PartialParams p,
                             const __grid_constant__ TmaMaps tm) {
    using Barrier = cutlass::arch::ClusterBarrier;
    using Smem = typename Traits::template PartSmem<kHasShared>;
    constexpr int kHc = Traits::kHc, kRing = Traits::kRing;
    extern __shared__ __align__(Traits::kSwizzleAtomBytes) uint8_t smem_raw[];
    auto& smem = *reinterpret_cast<Smem*>(smem_raw);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int tile_slot = static_cast<int>(blockIdx.x);
    const int chunk = static_cast<int>(blockIdx.y);
    const int col0 = chunk * Traits::kCtaCols;
    const int nmt = tile_slot < p.num_m_tiles
                        ? ((p.num_m_tiles - tile_slot - 1) / p.subs + 1)
                        : 0;
    if (nmt == 0) {
        pdl_wait();
        pdl_trigger();
        return;
    }
    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < kRing; ++s) {
            Barrier::init(&smem.in_full[s], Traits::kInFullArrivals);
            Barrier::init(&smem.in_empty[s], Traits::kPartComputeWarps);
            Barrier::init(&smem.out_full[s], Traits::kPartComputeWarps);
            Barrier::init(&smem.out_empty[s], 1);
        }
        cutlass::arch::fence_barrier_init();
    }
    __syncthreads();
    if (warp == Traits::kPartLoadWarpId) {
        pdl_wait();
        issue_stage<Traits, kHasShared>(p, tm, smem, 0, tile_slot, col0, lane);
        if constexpr (kRing == 2) {
            if (nmt > 1)
                issue_stage<Traits, kHasShared>(p, tm, smem, 1,
                                                tile_slot + p.subs, col0, lane);
        } else {
            for (int s = 1; s < kRing && s < nmt; ++s)
                issue_stage<Traits, kHasShared>(
                    p, tm, smem, s, tile_slot + s * p.subs, col0, lane);
        }
        for (int mt = 0; mt < nmt; ++mt) {
            const int slot = mt % kRing;
            const int phase = (mt / kRing) & 1;
            const int m0 = (tile_slot + mt * p.subs) * Traits::kMTile;
            const int nx = mt + kRing;
            if (nx < nmt) {
                Barrier::wait(&smem.in_empty[slot], phase);
                issue_stage<Traits, kHasShared>(
                    p, tm, smem, slot, tile_slot + nx * p.subs, col0, lane);
            }
            Barrier::wait(&smem.out_full[slot], phase);
            if (mt == nmt - 1) pdl_trigger();
            if (lane == 0) {
                store_residual<Traits, kHasShared>(tm, smem, slot, col0, m0);
                if (mt >= kRing - 1 && mt + 1 < nmt) {
                    cute::tma_store_wait<kRing - 1>();
                    Barrier::arrive(
                        &smem.out_empty[(mt - (kRing - 1)) % kRing]);
                }
            }
            store_part<Traits>(smem.red[slot], p.part, m0, p.num_tokens, chunk,
                               lane);
            __syncwarp();
        }
        if (lane == 0) bulk_store_wait_all();
        return;
    }
    const int cw = warp - 1;
    const int g = lane >> 2, t = lane & 3;
    uint32_t wb[Traits::kNTiles][kHc][2][2];
    {
        const int colw = col0 + cw * Traits::kWarpCols;
#pragma unroll
        for (int nt = 0; nt < Traits::kNTiles; ++nt)
#pragma unroll
            for (int j = 0; j < kHc; ++j) {
                const float* src =
                    p.fn +
                    ((Traits::kNTile * nt + g) * kHc + j) * Traits::kHidden +
                    colw + 2 * t;
                uint32_t lo[2], hi[2];
                split_bf16x2(__ldg(reinterpret_cast<const float2*>(src)), lo);
                split_bf16x2(__ldg(reinterpret_cast<const float2*>(src + 8)),
                             hi);
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    wb[nt][j][s][0] = lo[s];
                    wb[nt][j][s][1] = hi[s];
                }
            }
    }
    const uint32_t mat_row = static_cast<uint32_t>(lane & 15);
    const uint32_t mat_c =
        static_cast<uint32_t>(2 * cw + (lane >> 4)) ^ (mat_row & 7u);
    const uint32_t mat_off = mat_row * Traits::kSwizzleRowBytes + (mat_c << 4);
    for (int mt = 0; mt < nmt; ++mt) {
        const int slot = mt % kRing;
        const int phase = (mt / kRing) & 1;
        Barrier::wait(&smem.in_full[slot], phase);
        mix_tile<Traits, kHasShared>(smem, slot, cw, mat_off, wb, lane,
                                     mt >= kRing, ((mt - kRing) / kRing) & 1);
        cutlass::arch::fence_view_async_shared();
        __syncwarp();
        if (lane == 0) Barrier::arrive(&smem.out_full[slot]);
    }
    pdl_trigger();
}

template <typename Traits>
CUTE_DEVICE void store_sf_quad(uint8_t* sf, int tok, int kb, uint32_t word,
                               int num_tokens) {
    constexpr int kSfCols = Traits::kSfCols;
    *reinterpret_cast<uint32_t*>(sf + mxfp8::sf_atom_offset(tok, kb, kSfCols)) =
        word;
    // Padding rows all lie in the last atom: add its base once, then index
    // rows inside it.
    const int last = (num_tokens - 1) / mxfp8::kAtomRows * mxfp8::kAtomRows;
    uint8_t* pad = sf + mxfp8::sf_atom_offset(last, kb, kSfCols);
    for (uint32_t r = tok + num_tokens - last; r < mxfp8::kAtomRows;
         r += num_tokens)
        *reinterpret_cast<uint32_t*>(
            pad + mxfp8::sf_atom_offset(r, 0, mxfp8::kAtomCols)) = 0;
}

template <typename Traits, bool kAlignFleet>
__global__ void __launch_bounds__(Traits::kFinThreads, Traits::kFinMinBlocks)
    megallmhc_finish_kernel(const __grid_constant__ Params p,
                            const float* __restrict__ part) {
    constexpr int kHidden = Traits::kHidden, kHc = Traits::kHc,
                  kMixDim = Traits::kMixDim, kFinCols = Traits::kFinCols;
    constexpr int kChunks = Traits::kChunks,
                  kFinComputeThreads = Traits::kFinComputeThreads,
                  kFinComputeWarps = Traits::kFinComputeWarps,
                  kFinVecs = Traits::kFinVecs;
    __shared__ alignas(16) float red[kFinComputeWarps][Traits::kPartW];
    __shared__ float pre_s[kHc];
    __shared__ float ysq_w[kFinComputeWarps];
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int64_t tok = blockIdx.x;
    const bool compute = tid < kFinComputeThreads;
    const int h0 = tid * kFinCols;
    const int e = lane;
    float hcs = 0.0f, hcb = 0.0f;
    if ((warp == 0 || !compute) && e < kMixDim) {
        hcs = __ldg(p.hc_scale + (e < kHc ? 0 : e < 2 * kHc ? 1 : 2));
        hcb = __ldg(p.hc_base + e);
    }
    pdl_trigger();
    pdl_wait();
    uint4 rv[kHc][kFinVecs];
    if (compute) {
#pragma unroll
        for (int j = 0; j < kHc; ++j) {
            if constexpr (kFinVecs == 2) {
                copy_to_regs<cute::SM100_LOAD_256bit_CACHE_NOALLOCATION>(
                    *reinterpret_cast<const cute::uint256_t*>(
                        p.residual_out + (tok * kHc + j) * kHidden + h0),
                    reinterpret_cast<uint32_t(&)[8]>(rv[j]));
            } else {
#pragma unroll
                for (int k = 0; k < kFinVecs; ++k)
                    rv[j][k] = reinterpret_cast<const uint4*>(
                        p.residual_out + (tok * kHc + j) * kHidden + h0)[k];
            }
        }
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if ((tid & (Traits::kPartVecs - 1)) < kMixDim / 4) {
            const float4* src = reinterpret_cast<const float4*>(
                part + tok * kChunks * Traits::kPartW);
            s = ld_global_ef_f4(src + tid);
#pragma unroll
            for (int u = 1;
                 u < kChunks * Traits::kPartVecs / kFinComputeThreads; ++u) {
                const float4 v =
                    ld_global_ef_f4(src + tid + u * kFinComputeThreads);
                s.x += v.x;
                s.y += v.y;
                s.z += v.z;
                s.w += v.w;
            }
        }
#pragma unroll
        for (int o = Traits::kPartVecs; o < 32; o <<= 1) {
            s.x += __shfl_xor_sync(0xffffffffu, s.x, o);
            s.y += __shfl_xor_sync(0xffffffffu, s.y, o);
            s.z += __shfl_xor_sync(0xffffffffu, s.z, o);
            s.w += __shfl_xor_sync(0xffffffffu, s.w, o);
        }
        float2 sq2[kFinVecs];
#pragma unroll
        for (int k = 0; k < kFinVecs; ++k) sq2[k] = make_float2(0.0f, 0.0f);
#pragma unroll
        for (int j = 0; j < kHc; ++j)
#pragma unroll
            for (int k = 0; k < kFinVecs; ++k) {
                const uint32_t* u =
                    reinterpret_cast<const uint32_t*>(&rv[j][k]);
#pragma unroll
                for (int q = 0; q < Traits::kBf16PerVec / 2; ++q) {
                    const float2 v = bf16x2_to_float2_opaque(u[q]);
                    sq2[k] = __ffma2_rn(v, v, sq2[k]);
                }
            }
#pragma unroll
        for (int k = 1; k < kFinVecs; ++k) sq2[0] = __fadd2_rn(sq2[0], sq2[k]);
        float sq = sq2[0].x + sq2[0].y;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if (lane == Traits::kSqSlot / 4) s.x = sq;
        if (lane < Traits::kPartVecs)
            *reinterpret_cast<float4*>(&red[warp][4 * lane]) = s;
    }
    __syncthreads();
    if (warp == 0 || !compute) {
        float t = red[0][lane];
#pragma unroll
        for (int r = 1; r < kFinComputeWarps; ++r) t += red[r][lane];
        const float sq = __shfl_sync(0xffffffffu, t, Traits::kSqSlot);
        const float rms = mix_rms<Traits, kAlignFleet>(sq, p.rms_eps);
        const float z = fmaf(t * rms, hcs, hcb);
        if (!compute) {
            float c[kHc * kHc];
#pragma unroll
            for (int k = 0; k < kHc * kHc; ++k)
                c[k] = __shfl_sync(0xffffffffu, z, 2 * kHc + k);
            if (lane == 0) {
                sinkhorn<kHc, kAlignFleet>(c, p.hc_sinkhorn_eps,
                                           p.sinkhorn_repeat);
                float4* dst =
                    reinterpret_cast<float4*>(p.comb_out + tok * kHc * kHc);
#pragma unroll
                for (int k = 0; k < kHc * kHc / 4; ++k)
                    dst[k] = make_float4(c[4 * k], c[4 * k + 1], c[4 * k + 2],
                                         c[4 * k + 3]);
            }
            return;
        }
        if (e < kHc)
            pre_s[e] = sigmoid(z) + p.hc_pre_eps;
        else if (e < 2 * kHc)
            p.post_out[tok * kHc + e - kHc] = sigmoid(z) * p.hc_post_mult;
    }
    cutlass::arch::NamedBarrier::sync(
        kFinComputeThreads,
        cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
    float pre[kHc];
#pragma unroll
    for (int j = 0; j < kHc; ++j) pre[j] = pre_s[j];
    __nv_bfloat162 y2[kFinCols / 2];
    float ysq = 0.0f;
#pragma unroll
    for (int k = 0; k < kFinVecs; ++k) {
        const uint32_t* r[kHc];
#pragma unroll
        for (int j = 0; j < kHc; ++j)
            r[j] = reinterpret_cast<const uint32_t*>(&rv[j][k]);
#pragma unroll
        for (int q = 0; q < Traits::kBf16PerVec / 2; ++q) {
            float2 v = __fmul2_rn(splat(pre[0]), bf16x2_to_float2(r[0][q]));
#pragma unroll
            for (int j = 1; j < kHc; ++j)
                v = __ffma2_rn(splat(pre[j]), bf16x2_to_float2(r[j][q]), v);
            y2[k * (Traits::kBf16PerVec / 2) + q] =
                __floats2bfloat162_rn(v.x, v.y);
            ysq = fmaf(v.x, v.x, ysq);
            ysq = fmaf(v.y, v.y, ysq);
        }
    }
    uint4 wv[kFinVecs];
#pragma unroll
    for (int k = 0; k < kFinVecs; ++k)
        wv[k] = __ldg(reinterpret_cast<const uint4*>(p.norm_weight + h0) + k);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        ysq += __shfl_xor_sync(0xffffffffu, ysq, o);
    if (lane == 0) ysq_w[warp] = ysq;
    cutlass::arch::NamedBarrier::sync(
        kFinComputeThreads,
        cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
    float ytot = ysq_w[0];
#pragma unroll
    for (int w = 1; w < kFinComputeWarps; ++w) ytot += ysq_w[w];
    const float rn = rsqrtf(ytot / static_cast<float>(kHidden) + p.norm_eps);
    const float2 rn2 = splat(rn);
    uint4 ov[kFinVecs];
    auto* ov2 = reinterpret_cast<__nv_bfloat162*>(ov);
    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(wv);
#pragma unroll
    for (int c = 0; c < kFinCols / 2; ++c) {
        const float2 yb = __bfloat1622float2(y2[c]);
        const float2 wn = bf16x2_to_float2(w32[c]);
        const float2 o2 = __fmul2_rn(__fmul2_rn(yb, rn2), wn);
        ov2[c] = __floats2bfloat162_rn(o2.x, o2.y);
    }
    const __nv_bfloat162 m2 = mxfp8::abs_max<kFinCols / 2>(ov2);
    float amax = fmaxf(__low2float(m2), __high2float(m2));
    constexpr int kGroupThreads = Traits::kGroupThreads;
#pragma unroll
    for (int o = 1; o < kGroupThreads; o <<= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    float inv;
    const uint8_t be = mxfp8::ue8m0_scale(
        fmaxf(amax, mxfp8::kAmaxFloor) / mxfp8::kE4m3Max, inv);
    const __nv_bfloat162 sc = __float2bfloat162_rn(inv);
    uint4 qv[Traits::kFinQVecs];
    uint32_t* qp = reinterpret_cast<uint32_t*>(qv);
#pragma unroll
    for (int c = 0; c < kFinCols / 2; c += 2)
        qp[c / 2] = mxfp8::e4m3x4(ov2[c], ov2[c + 1], sc);
    if constexpr (kFinVecs == 2) {
        const uint32_t* o32 = reinterpret_cast<const uint32_t*>(ov);
        cute::SM100_STORE_256bit_CACHE_NOALLOCATION::copy(
            o32[0], o32[1], o32[2], o32[3], o32[4], o32[5], o32[6], o32[7],
            *reinterpret_cast<cute::uint256_t*>(p.layer_out + tok * kHidden +
                                                h0));
    } else {
        uint4* lo = reinterpret_cast<uint4*>(p.layer_out + tok * kHidden + h0);
#pragma unroll
        for (int k = 0; k < kFinVecs; ++k) lo[k] = ov[k];
    }
    uint4* qo = reinterpret_cast<uint4*>(p.q_out + tok * kHidden + h0);
#pragma unroll
    for (int k = 0; k < Traits::kFinQVecs; ++k) qo[k] = qv[k];
    uint32_t w = be;
    w |= __shfl_down_sync(0xffffffffu, w, kGroupThreads) << 8;
    w |= __shfl_down_sync(0xffffffffu, w, 2 * kGroupThreads) << 16;
    const bool is_quad = (tid & (4 * kGroupThreads - 1)) == 0;
    const int word = h0 / (mxfp8::kGroup * mxfp8::kAtomCols);
    if (is_quad) {
        if (p.sf_swizzle) {
            store_sf_quad<Traits>(p.sf_out, tok, h0 / mxfp8::kGroup, w,
                                  p.num_tokens);
        } else {
            reinterpret_cast<uint32_t*>(
                p.sf_out)[tok * Traits::kSfWords + word] = w;
        }
    }
    if (p.shared_sf != nullptr) {
        if (is_quad) {
            const int64_t r = tok & (mxfp8::kAtomRows - 1);
            const int64_t dst =
                (tok - r) + (r & (mxfp8::kAtomColRows - 1)) * mxfp8::kAtomCols +
                (r / mxfp8::kAtomColRows);
            p.shared_sf[word * p.shared_sf_pitch + dst] = w;
        }
        const int rem = p.num_tokens & (mxfp8::kAtomRows - 1);
        if (rem != 0) {
            constexpr int64_t kTotalSlots =
                int64_t{Traits::kSfWords} * mxfp8::kAtomRows;
            const int64_t stride =
                static_cast<int64_t>(p.num_tokens) * kFinComputeThreads;
            const int64_t base_row = p.num_tokens - rem;
            for (int64_t idx = tok * kFinComputeThreads + tid;
                 idx < kTotalSlots; idx += stride) {
                const int64_t sw = idx / mxfp8::kAtomRows;
                const int d = static_cast<int>(idx & (mxfp8::kAtomRows - 1));
                const int r =
                    (d & (mxfp8::kAtomCols - 1)) * mxfp8::kAtomColRows +
                    (d / mxfp8::kAtomCols);
                if (r >= rem) {
                    p.shared_sf[sw * p.shared_sf_pitch + base_row + d] =
                        Traits::kSharedSfPad;
                }
            }
        }
    }
    if (p.valid_count != nullptr) {
        const int valid = max(0, *p.valid_count);
        if (tok >= valid) {
            if constexpr (kFinVecs == 2) {
                cute::SM100_STORE_256bit_CACHE_NOALLOCATION::copy(
                    0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
                    *reinterpret_cast<cute::uint256_t*>(p.moe_out +
                                                        tok * kHidden + h0));
            } else {
                uint4* mo =
                    reinterpret_cast<uint4*>(p.moe_out + tok * kHidden + h0);
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                for (int k = 0; k < kFinVecs; ++k) mo[k] = z;
            }
        }
    }
}

}  // namespace halops::mhc
