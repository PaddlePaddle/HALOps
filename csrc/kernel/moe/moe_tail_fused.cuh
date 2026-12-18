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
#include <cuda_fp16.h>

#include <cstdint>

#include "common/kernel_timer.hpp"
#include "moe_tail_prims.cuh"

namespace halops::moe {
namespace tail {
template <int ROWS, int L, int PAD>
constexpr int stage_smem_bytes() {
    return ROWS * (L + PAD);
}

template <class TC, int L>
struct Fp8Block128 {
    using Scale = float;
    using Frag = uint4;
    static constexpr int kTigStride = 16;
    static constexpr int SCALE_BLOCK = TC::kScaleBlock;
    static constexpr int KR = L / TC::kKSplitCount;
    static constexpr int kNG = KR / SCALE_BLOCK;
    static_assert(SCALE_BLOCK == 128, "scale group = two 64-wide super-blocks");
    static_assert(KR % SCALE_BLOCK == 0 &&
                      (KR / TC::kKSuperBlockSize) % TC::kSuperBlocksPerKChunk ==
                          0,
                  "K blocks must tile into batches");

    struct State {
        const float* scale_row;
        int first_group;
        float4 g0;
        float4 g1;
    };

    __device__ static State init(const float* scale, int row, int ks,
                                 uint32_t /*tig*/, int grow) {
        State s;
        s.scale_row = scale + ((grow + row) / SCALE_BLOCK) * TC::kScaleCols;
        s.first_group = ks * kNG;
        s.g0 = make_float4(0.f, 0.f, 0.f, 0.f);
        s.g1 = make_float4(0.f, 0.f, 0.f, 0.f);
        return s;
    }

    __device__ static int x_row(uint32_t grp, uint32_t /*tig*/) {
        return grp < uint32_t(TC::kTpg) ? int(grp) : -1;
    }

    __device__ static void finish(float4& /*total*/) {}

    template <bool STAGED>
    __device__ static Frag load_w(const uint8_t* p, int sb) {
        Frag f;
        if constexpr (STAGED) {
            f = *reinterpret_cast<const uint4*>(p + sb * TC::kKSuperBlockSize);
        } else {
            ld_global_16B(f, p + sb * TC::kKSuperBlockSize, 0);
        }
        return f;
    }

    __device__ static void load_x(const uint16_t* xs, int sb, bool has_x,
                                  uint32_t (&xb)[8]) {
        uint4 xlo = make_uint4(0u, 0u, 0u, 0u);
        uint4 xhi = make_uint4(0u, 0u, 0u, 0u);
        if (has_x) {
            xlo =
                *reinterpret_cast<const uint4*>(xs + sb * TC::kKSuperBlockSize);
            xhi = *reinterpret_cast<const uint4*>(
                xs + sb * TC::kKSuperBlockSize + 8);
        }
        xb[0] = xlo.x;
        xb[1] = xlo.y;
        xb[2] = xlo.z;
        xb[3] = xlo.w;
        xb[4] = xhi.x;
        xb[5] = xhi.y;
        xb[6] = xhi.z;
        xb[7] = xhi.w;
    }

    __device__ static void step(State& s, float4& total, int sb, const Frag& A,
                                const Frag& B, const uint32_t (&xb)[8]) {
        const uint32_t aw[4] = {A.x, A.y, A.z, A.w};
        const uint32_t bw[4] = {B.x, B.y, B.z, B.w};
#pragma unroll
        for (int mm = 0; mm < 4; ++mm) {
            uint32_t a0;
            uint32_t a1;
            uint32_t a2;
            uint32_t a3;
            e4m3x4_to_f16x2x2(aw[mm], a0, a2);
            e4m3x4_to_f16x2x2(bw[mm], a1, a3);
            mma_f16_m16n8k16((mm & 1) ? s.g1 : s.g0, a0, a1, a2, a3, xb[2 * mm],
                             xb[2 * mm + 1]);
        }
        if (sb & 1) {
            const int group = s.first_group + (sb >> 1);
            const float sc = (L == TC::L || group < TC::kScaleCols)
                                 ? __ldg(s.scale_row + group)
                                 : 0.f;
            total.x += sc * (s.g0.x + s.g1.x);
            total.y += sc * (s.g0.y + s.g1.y);
            total.z += sc * (s.g0.z + s.g1.z);
            total.w += sc * (s.g0.w + s.g1.w);
            s.g0 = make_float4(0.f, 0.f, 0.f, 0.f);
            s.g1 = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
};

template <class TC, int L>
struct Mxfp8 {
    using Scale = uint8_t;
    using Frag = uint4;
    static constexpr int kTigStride = 16;
    static constexpr int KR = L / TC::kKSplitCount;
    static constexpr int kNG = KR / 32;
    static_assert(TC::kTpg == 2 || TC::kTpg == 4,
                  "both group parities must fit the 8 mma columns");
    static_assert(KR % TC::kKSuperBlockSize == 0 &&
                      (KR / TC::kKSuperBlockSize) % TC::kSuperBlocksPerKChunk ==
                          0,
                  "K blocks must tile into batches");

    struct State {
        const uint8_t* sfa;
        const uint8_t* sfb;
    };

    __device__ static uint32_t parity(uint32_t tig) {
        return (2u * tig / uint32_t(TC::kTpg)) & 1u;
    }

    __device__ static State init(const uint8_t* sf, int row, int ks,
                                 uint32_t tig, int /*grow*/) {
        const uint8_t* const a = sf + row * (L / 32) + ks * kNG + parity(tig);
        return State{a, a + 8 * (L / 32)};
    }

    __device__ static int x_row(uint32_t grp, uint32_t tig) {
        constexpr uint32_t TPG = TC::kTpg;
        return grp < 2u * TPG && grp / TPG == tig / 2u ? int(grp % TPG) : -1;
    }

    template <bool STAGED>
    __device__ static Frag load_w(const uint8_t* p, int sb) {
        Frag f;
        if constexpr (STAGED) {
            f = *reinterpret_cast<const uint4*>(p + sb * TC::kKSuperBlockSize);
        } else {
            ld_global_16B(f, p + sb * TC::kKSuperBlockSize, 0);
        }
        return f;
    }

    __device__ static void load_x(const uint16_t* xs, int sb, bool has_x,
                                  uint32_t (&xb)[8]) {
        uint4 xlo = make_uint4(0u, 0u, 0u, 0u);
        uint4 xhi = make_uint4(0u, 0u, 0u, 0u);
        if (has_x) {
            xlo =
                *reinterpret_cast<const uint4*>(xs + sb * TC::kKSuperBlockSize);
            xhi = *reinterpret_cast<const uint4*>(
                xs + sb * TC::kKSuperBlockSize + 8);
        }
        xb[0] = xlo.x;
        xb[1] = xlo.y;
        xb[2] = xlo.z;
        xb[3] = xlo.w;
        xb[4] = xhi.x;
        xb[5] = xhi.y;
        xb[6] = xhi.z;
        xb[7] = xhi.w;
    }

    __device__ static float scale_of(const uint8_t* sf, int sb) {
        return __uint_as_float(uint32_t(sf[2 * sb]) << 23);
    }

    __device__ static void step(State& s, float4& total, int sb, const Frag& A,
                                const Frag& B, const uint32_t (&xb)[8]) {
        const uint32_t aw[4] = {A.x, A.y, A.z, A.w};
        const uint32_t bw[4] = {B.x, B.y, B.z, B.w};
        float4 g = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int mm = 0; mm < 4; ++mm) {
            uint32_t a0;
            uint32_t a1;
            uint32_t a2;
            uint32_t a3;
            e4m3x4_to_f16x2x2(aw[mm], a0, a2);
            e4m3x4_to_f16x2x2(bw[mm], a1, a3);
            mma_f16_m16n8k16(g, a0, a1, a2, a3, xb[2 * mm], xb[2 * mm + 1]);
        }
        const float sA = scale_of(s.sfa, sb);
        const float sB = scale_of(s.sfb, sb);
        total.x += sA * g.x;
        total.y += sA * g.y;
        total.z += sB * g.z;
        total.w += sB * g.w;
    }

    __device__ static void finish(float4& total) {
        constexpr int kOther = TC::kTpg / 2;
        total.x += __shfl_xor_sync(0xffffffffu, total.x, kOther);
        total.y += __shfl_xor_sync(0xffffffffu, total.y, kOther);
        total.z += __shfl_xor_sync(0xffffffffu, total.z, kOther);
        total.w += __shfl_xor_sync(0xffffffffu, total.w, kOther);
    }
};

// A warm-up pass (see TailGroup::Ctx) leaves s_part alone.
template <template <class, int> class Recipe, class TC, int PaddedL,
          bool STAGED = false, int LD = PaddedL, int LTRUE = PaddedL>
__device__ __forceinline__ void run_mma_gemv(
    const uint8_t* __restrict__ w,
    const typename Recipe<TC, PaddedL>::Scale* __restrict__ sf,
    const uint16_t* s_x, const uint8_t* s_w, float* s_part, int x_stride,
    int w_stride, uint32_t warp, uint32_t lane, int grow, bool warm_up) {
    constexpr int KR = PaddedL / TC::kKSplitCount;
    constexpr int kNSB = KR / TC::kKSuperBlockSize;
    constexpr int kNC = kNSB / TC::kSuperBlocksPerKChunk;
    constexpr bool kMask = !STAGED && LTRUE < PaddedL;
    constexpr bool kExactMmaWork = TC::kTotalMmaWorkItems % TC::kWarps == 0;
    static_assert(TC::kTpg >= 1 && TC::kTpg <= 8, "mma N <= 8");

    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3;
    const int x_row = Recipe<TC, PaddedL>::x_row(grp, tig);
    const bool has_x = x_row >= 0;
#pragma unroll
    for (int i = 0; i < TC::kMmaWorkItemsPerWarp; ++i) {
        const int item = int(warp) + i * int(TC::kWarps);
        if constexpr (!kExactMmaWork) {
            if (item >= TC::kTotalMmaWorkItems) continue;
        }
        const int tile = item % TC::kHiddenMmaTiles;
        const int ks = item / TC::kHiddenMmaTiles;
        const int row = tile * 16 + int(grp);
        const int row_stride = STAGED ? w_stride : LD;
        const uint8_t* wa = (STAGED ? s_w : w) + int64_t(row) * row_stride +
                            ks * KR + tig * Recipe<TC, PaddedL>::kTigStride;
        const uint8_t* wb = wa + int64_t(8) * row_stride;
        const uint16_t* xs = s_x + (has_x ? x_row : 0) * x_stride + ks * KR +
                             tig * Recipe<TC, PaddedL>::kTigStride;
        float4 total = make_float4(0.f, 0.f, 0.f, 0.f);
        auto load_chunk = [&](int c,
                              typename Recipe<TC, PaddedL>::Frag(
                                  &da)[TC::kSuperBlocksPerKChunk],
                              typename Recipe<TC, PaddedL>::Frag(
                                  &db)[TC::kSuperBlocksPerKChunk]) {
#pragma unroll
            for (int k = 0; k < TC::kSuperBlocksPerKChunk; ++k) {
                const int sb = c * TC::kSuperBlocksPerKChunk + k;
                const int col = ks * KR +
                                int(tig) * Recipe<TC, PaddedL>::kTigStride +
                                sb * TC::kKSuperBlockSize;
                if (kMask && col >= LTRUE) {
                    da[k] = make_uint4(0u, 0u, 0u, 0u);
                    db[k] = make_uint4(0u, 0u, 0u, 0u);
                } else {
                    da[k] =
                        Recipe<TC, PaddedL>::template load_w<STAGED>(wa, sb);
                    db[k] =
                        Recipe<TC, PaddedL>::template load_w<STAGED>(wb, sb);
                }
            }
        };
        typename Recipe<TC, PaddedL>::Frag ca[TC::kSuperBlocksPerKChunk];
        typename Recipe<TC, PaddedL>::Frag cb[TC::kSuperBlocksPerKChunk];
        load_chunk(0, ca, cb);
        typename Recipe<TC, PaddedL>::State state =
            Recipe<TC, PaddedL>::init(sf, row, ks, tig, grow);
#pragma unroll 2
        for (int c = 0; c < kNC; ++c) {
            typename Recipe<TC, PaddedL>::Frag na[TC::kSuperBlocksPerKChunk];
            typename Recipe<TC, PaddedL>::Frag nb[TC::kSuperBlocksPerKChunk];
            if (c + 1 < kNC) load_chunk(c + 1, na, nb);
#pragma unroll
            for (int k = 0; k < TC::kSuperBlocksPerKChunk; ++k) {
                const int sb = c * TC::kSuperBlocksPerKChunk + k;
                uint32_t xb[8];
                Recipe<TC, PaddedL>::load_x(xs, sb, has_x, xb);
                Recipe<TC, PaddedL>::step(state, total, sb, ca[k], cb[k], xb);
            }
            if (c + 1 < kNC) {
#pragma unroll
                for (int k = 0; k < TC::kSuperBlocksPerKChunk; ++k) {
                    ca[k] = na[k];
                    cb[k] = nb[k];
                }
            }
        }
        Recipe<TC, PaddedL>::finish(total);
        if (warm_up) continue;
        float* dst = s_part + ks * (TC::kTpg * TC::kHiddenRows);
        const int r = tile * 16 + int(grp);
        if (2 * int(tig) < TC::kTpg) {
            dst[(2 * tig) * TC::kHiddenRows + r] = total.x;
            dst[(2 * tig) * TC::kHiddenRows + r + 8] = total.z;
        }
        if (2 * int(tig) + 1 < TC::kTpg) {
            dst[(2 * tig + 1) * TC::kHiddenRows + r] = total.y;
            dst[(2 * tig + 1) * TC::kHiddenRows + r + 8] = total.w;
        }
    }
}

template <int WORLD, int L, int H, int MAXM, class TC, class P, class Sync>
struct TailGroup {
    // Round-A latent input and x-buffer geometry.
    static constexpr int kLGV = TC::Lg / int(kElementsPerVector);
    static constexpr int kXBufBytes = MAXM * L * 2;
    static constexpr int kXBufVec = kXBufBytes / kVectorBytes;
    static constexpr int kSliceVec =
        (kXBufVec + int(TC::kNumCtas) - 1) / int(TC::kNumCtas);
    static constexpr int kLV = L / int(kElementsPerVector);
    static constexpr int kLIters =
        (kLV + int(TC::kThreads) - 1) / int(TC::kThreads);

    // Round-B weight staging and scale-factor geometry.
    static constexpr bool kStageSf = TC::kMxfp8;
    static constexpr bool kStaged = TC::kStage != 0 || kStageSf;
    static constexpr int kSfStride = TC::Lg / 32;

    // Round-C output prefetch geometry.
    static constexpr int kPer = TC::kOwnMaxHV + TC::kNonOwnMaxHV;
    static constexpr bool kPrefetchShared =
        TC::kTpg * kPer <= int(TC::kThreads);

    static_assert(WORLD == TC::kTpSize && L == TC::L && H == TC::H &&
                      TC::kXStride == TC::Lg + TC::kXPad,
                  "TC geometry must match the WORLD/L/H template arguments");
    static_assert(kElementsPerVector * sizeof(__nv_bfloat16) == sizeof(Vec16),
                  "kElementsPerVector bf16 fill exactly one 16B vector");
    static_assert(MAXM % TC::kTpg == 0, "group tiling");
    static_assert(TC::kTpg <= TC::kGroupSize && TC::kTpg <= 8,
                  "round A needs one CTA per token; mma N = 8");
    static_assert(TC::kStage == 0 ||
                      (TC::kStage == 1 && TC::kSmemWStageBytes <=
                                              uint32_t(TC::kMaxStageSmemBytes)),
                  "weight staging: the buffers must fit in shared memory");

    struct Ctx {
        const P& p;
        Sync sync;
        halops::DeviceTimer timer;
        const DataType::ElementOut* shared;
        uint8_t* xbuf;
        uint8_t* s_wstage;
        uint64_t* s_wbar;
        uint8_t* s_sf;
        __nv_bfloat16* s_x;
        float* s_warp;
        float* s_part;
        float* s_col;
        uint32_t m;
        uint32_t cta;
        uint32_t tid;
        uint32_t grank;
        uint32_t t0;
        uint32_t own_beg;
        uint32_t non_beg;
        uint32_t shard_beg;
        int launchParity;
        // The tail runs once per launch, so every SM runs its code cold and
        // pays the instruction cache misses on the critical path. With more
        // than one rank the warps that are idle in the tail run the same code
        // first, as a warm-up pass: it skips every wait and every shared or
        // global memory write.
        bool warm_up;
    };

    __device__ static __forceinline__ Ctx make_ctx(const P& p, uint32_t cta,
                                                   uint32_t tid,
                                                   uint8_t* scratch, Sync sync,
                                                   uint32_t launch_parity,
                                                   bool warm_up) {
        const int rank = int(p.tail_rank);
        const int grank = int(cta % TC::kGroupSize);
        const int chunk = rank * TC::kGroupSize + grank;
        return Ctx{p,
                   sync,
                   halops::DeviceTimer::ambient(p.timer_events),
                   p.shared_out,
                   p.tail_uc_base[p.tail_rank] + TC::kSlotRegionBytes,
                   scratch + TC::kSmemWStage,
                   reinterpret_cast<uint64_t*>(scratch + TC::kSmemWBar),
                   scratch + TC::kSmemSf,
                   reinterpret_cast<__nv_bfloat16*>(scratch + TC::kSmemX),
                   reinterpret_cast<float*>(scratch + TC::kSmemWarp),
                   reinterpret_cast<float*>(scratch + TC::kSmemPart),
                   reinterpret_cast<float*>(scratch + TC::kSmemCol),
                   p.num_tokens,
                   cta,
                   tid,
                   uint32_t(grank),
                   (cta / TC::kGroupSize) * TC::kTpg,
                   uint32_t(TC::Chunks::chunk_start(chunk)),
                   uint32_t(grank * TC::kNonOwnMaxHV),
                   uint32_t(TC::Chunks::shard_start(rank)),
                   int(launch_parity & 1u),
                   warm_up};
    }

    __device__ static __forceinline__ int64_t row0(const Ctx& c) {
        return int64_t(kElementsPerVector) * c.own_beg;
    }

    __device__ static __forceinline__ bool gathers_sf(const Ctx& c) {
        return kStageSf && (!TC::kSfBulk ||
                            c.p.layouts.tail_fc2_scale == ScaleLayout::kSfAtom);
    }

    __device__ static __forceinline__ void arm_block(const Ctx& c, int tile,
                                                     int buf) {
        const bool gather_sf = tile == 0 && gathers_sf(c);
        mbar_expect_tx(
            c.s_wbar + buf,
            (TC::kStage != 0 ? uint32_t(TC::kHiddenTileRows) * TC::kTailFc2Ld
                             : 0u) +
                (kStageSf && tile == 0 && !gather_sf ? TC::kSmemSfBytes : 0u));
    }

    __device__ static __forceinline__ void load_block(const Ctx& c, int tile,
                                                      int buf) {
        uint64_t* const bar = c.s_wbar + buf;
        const bool with_sf = kStageSf && tile == 0;
        if constexpr (TC::kStage != 0) {
            constexpr int kLd = TC::kTailFc2Ld;
            const int r = int(c.tid & 31u) * int(TC::kWarps) + int(c.tid >> 5);
            if (r < TC::kHiddenTileRows)
                bulk_g2s(
                    c.s_wstage + buf * TC::kStageBufBytes +
                        r * (TC::kStageLd + TC::kWStagePad),
                    reinterpret_cast<const uint8_t*>(c.p.tail_fc2_w8) +
                        (row0(c) + int64_t(tile) * TC::kHiddenTileRows + r) *
                            kLd,
                    kLd, bar);
        }
        if (!with_sf) return;
        if (gathers_sf(c)) {
            constexpr int kGroups = TC::kScaleCols;
            constexpr int kAtomBytes = (TC::kSfAtomGroups / 4) * 512;
            const auto* sf =
                reinterpret_cast<const uint8_t*>(c.p.tail_fc2_scale);
            const bool atom =
                c.p.layouts.tail_fc2_scale == ScaleLayout::kSfAtom;
#pragma unroll 1
            for (int i = int(c.tid); i < TC::kHiddenRows * kSfStride;
                 i += int(TC::kThreads)) {
                const int r = i / kSfStride;
                const int64_t row = row0(c) + r;
                const int g = i % kSfStride;
                std::uint8_t s = 0;
                if (g < kGroups) {
                    s = atom ? sf[(row / 128) * kAtomBytes +
                                  sf_atom_offset(uint32_t(row % 128),
                                                 uint32_t(g))]
                             : sf[row * kGroups + g];
                }
                c.s_sf[i] = s;
            }
        } else if (c.tid == 0u) {
            bulk_g2s(c.s_sf, c.p.tail_fc2_scale + row0(c) * (L / 32),
                     TC::kSmemSfBytes, bar);
        }
    }

    __device__ static __forceinline__ void zero_stage_padding(const Ctx& c) {
        if constexpr (TC::kStage != 0 && TC::kStageLd > TC::kTailFc2Ld) {
            constexpr int kPadVec =
                (TC::kStageLd - TC::kTailFc2Ld) / kVectorBytes;
            constexpr int kRowStride = TC::kStageLd + TC::kWStagePad;
            for (int i = int(c.tid);
                 i < TC::kStageBufs * TC::kHiddenTileRows * kPadVec;
                 i += int(TC::kThreads)) {
                const int row = i / kPadVec;
                const int j = i % kPadVec;
                const int buf = row / TC::kHiddenTileRows;
                const int r = row % TC::kHiddenTileRows;
                *reinterpret_cast<uint4*>(
                    c.s_wstage + buf * TC::kStageBufBytes + r * kRowStride +
                    TC::kTailFc2Ld + j * kVectorBytes) =
                    make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }

    __device__ static __forceinline__ void stage_weights(const Ctx& c) {
        if constexpr (kStaged) {
            const auto span = KERNEL_TIMER_BEGIN(c.timer, "tail_stage_weights");
            if (c.tid < uint32_t(TC::kStageBufs)) {
                mbar_init_1(c.s_wbar + c.tid);
                arm_block(c, int(c.tid), int(c.tid));
            }
            zero_stage_padding(c);
            c.sync();
#pragma unroll
            for (int b = 0; b < TC::kStageBufs; ++b) load_block(c, b, b);
            if (kStageSf && gathers_sf(c)) c.sync();
            KERNEL_TIMER_END(c.timer, span);
        }
    }

    __device__ static __forceinline__ void clear_xbuf(const Ctx& c) {
        const auto span = KERNEL_TIMER_BEGIN(c.timer, "tail_clear_xbuf");
        Vec16 z;
        z.fill(__nv_bfloat162{get_pos_zero<__nv_bfloat16>(),
                              get_pos_zero<__nv_bfloat16>()});
#pragma unroll
        for (int i = 0;
             i < (kSliceVec + int(TC::kThreads) - 1) / int(TC::kThreads); ++i) {
            const int v = int(c.tid) + i * int(TC::kThreads);
            const int idx = int(c.cta) * kSliceVec + v;
            if (v < kSliceVec && idx < kXBufVec && !c.warm_up)
                st_global_16B(
                    z, c.xbuf + int64_t(c.launchParity ^ 1) * kXBufBytes, idx);
        }
        KERNEL_TIMER_END(c.timer, span);
    }

    __device__ static __forceinline__ void latent_allreduce_norm(const Ctx& c) {
        const auto span =
            KERNEL_TIMER_BEGIN(c.timer, "tail_latent_allreduce_norm");
        const P& p = c.p;
        const uint32_t tid = c.tid;
        uint4 xrow[kLIters];
#pragma unroll
        for (int i = 0; i < kLIters; ++i) xrow[i] = make_uint4(0u, 0u, 0u, 0u);
        const uint32_t t = c.t0 + c.grank;
        if (t < c.m) {
            // The norm weight does not depend on the reduction: load it before
            // polling so its latency overlaps the wait.
            Vec16 norm_weight[kLIters];
            Vec16 lat[kLIters];
#pragma unroll
            for (int iter = 0; iter < kLIters; ++iter) {
                const int vec_idx = int(tid) + iter * int(TC::kThreads);
                if (vec_idx >= kLV) continue;
                ld_global_16B(norm_weight[iter], p.tail_norm_weight, vec_idx);
                const auto poll_span =
                    KERNEL_TIMER_BEGIN(c.timer, "tail_latent_allreduce_wait");
                lat[iter] = poll_reduce<WORLD, L, H, MAXM>(
                    p, Reduction::kLatent, c.launchParity, t, L, vec_idx,
                    c.warm_up);
                KERNEL_TIMER_END(c.timer, poll_span);
            }
            const auto norm_span = KERNEL_TIMER_BEGIN(c.timer, "tail_rmsnorm");
            float sq = 0.f;
#pragma unroll
            for (int i = 0; i < kLIters; ++i) {
                const int v = int(tid) + i * int(TC::kThreads);
                if (v >= kLV) continue;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const auto f = cast<float2>(lat[i][j]);
                    const float a = float(__nv_bfloat16(f.x));
                    const float b = float(__nv_bfloat16(f.y));
                    sq += a * a + b * b;
                }
            }
            sq = warp_reduce_sum(sq);
            if ((tid & 31) == 0 && !c.warm_up) c.s_warp[tid >> 5] = sq;
            c.sync();
            float total = 0.f;
#pragma unroll
            for (int w = 0; w < TC::kWarps; ++w) total += c.s_warp[w];
            const float inv = rsqrtf(total / float(L) + p.tail_eps);
#pragma unroll
            for (int i = 0; i < kLIters; ++i) {
                const int v = int(tid) + i * int(TC::kThreads);
                if (v >= kLV) continue;
                Vec16 normed;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const auto x = cast<float2>(lat[i][j]);
                    const auto g = cast<float2>(norm_weight[i][j]);
                    normed[j] = cast<__nv_bfloat162>(
                        float2{x.x * inv * g.x, x.y * inv * g.y});
                }
                uint4 h;
                uint32_t* hw = reinterpret_cast<uint32_t*>(&h);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const auto f = cast<float2>(normed[j]);
                    const __half2 h2 = __floats2half2_rn(f.x, f.y);
                    hw[j] = *reinterpret_cast<const uint32_t*>(&h2);
                }
                xrow[i] = h;
            }
            KERNEL_TIMER_END(c.timer, norm_span);
        }
        if (!c.warm_up) {
#pragma unroll
            for (int i = 0; i < kLIters; ++i) {
                const int v = int(tid) + i * int(TC::kThreads);
                if (v >= kLV) continue;
                *reinterpret_cast<uint4*>(
                    reinterpret_cast<uint8_t*>(&c.s_x[c.grank * TC::kXStride]) +
                    v * kVectorBytes) = xrow[i];
                Vec16 pv = *reinterpret_cast<const Vec16*>(&xrow[i]);
                sanitize(pv);
                if (t < c.m)
                    st_global_16B(
                        pv,
                        c.xbuf + (int64_t(c.launchParity) * MAXM + t) * (L * 2),
                        v);
            }
        }
        KERNEL_TIMER_END(c.timer, span);
    }

    __device__ static __forceinline__ void gather_latents(const Ctx& c) {
        const auto span = KERNEL_TIMER_BEGIN(c.timer, "tail_gather_latents");
        // Poll all peer rows in each pass, so their loads overlap instead of
        // each row waiting behind the previous one.
#pragma unroll
        for (int iter = 0; iter < kLIters; ++iter) {
            const int vec_idx = int(c.tid) + iter * int(TC::kThreads);
            if (vec_idx >= kLV) continue;
            Vec16 pv[TC::kTpg];
            bool pending[TC::kTpg];
#pragma unroll
            for (int peer = 0; peer < TC::kTpg; ++peer) {
                pending[peer] = c.grank != uint32_t(peer) && c.t0 + peer < c.m;
            }
            bool any_pending;
            do {
#pragma unroll
                for (int peer = 0; peer < TC::kTpg; ++peer) {
                    if (pending[peer]) {
                        ld_relaxed_16B(
                            pv[peer],
                            c.xbuf +
                                (int64_t(c.launchParity) * MAXM + c.t0 + peer) *
                                    (L * 2),
                            vec_idx);
                    }
                }
                any_pending = false;
#pragma unroll
                for (int peer = 0; peer < TC::kTpg; ++peer) {
                    if (pending[peer]) {
                        const auto bits =
                            *reinterpret_cast<const uint4*>(&pv[peer]);
                        pending[peer] = !((bits.x != 0) & (bits.y != 0) &
                                          (bits.z != 0) & (bits.w != 0));
                        any_pending |= pending[peer];
                    }
                }
            } while (any_pending && !c.warm_up);
#pragma unroll
            for (int peer = 0; peer < TC::kTpg; ++peer) {
                if (c.grank == uint32_t(peer) || c.warm_up) continue;
                const uint4 row =
                    c.t0 + peer < c.m
                        ? *reinterpret_cast<const uint4*>(&pv[peer])
                        : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(
                    reinterpret_cast<uint8_t*>(&c.s_x[peer * TC::kXStride]) +
                    vec_idx * kVectorBytes) = row;
            }
        }
        KERNEL_TIMER_END(c.timer, span);
    }

    __device__ static __forceinline__ uint32_t combine_vec(const Ctx& c,
                                                           uint32_t j) {
        if (j < TC::kOwnMaxHV) return c.own_beg + j;
        const uint32_t q = c.non_beg + (j - TC::kOwnMaxHV);
        return q < c.shard_beg ? q : q + TC::Chunks::kVectorsPerShard;
    }

    // Load this CTA's slice of the partial shared expert output, so the load
    // overlaps the fc2 GEMV. A warm-up pass may run before the shared expert
    // is done, so it must not pull the slice into L1.
    __device__ static __forceinline__ Vec16 prefetch_shared(const Ctx& c) {
        Vec16 vpre{};
        if constexpr (kPrefetchShared) {
            const auto span =
                KERNEL_TIMER_BEGIN(c.timer, "tail_prefetch_shared");
            if (c.tid < TC::kTpg * kPer && !c.warm_up) {
                const uint32_t tt = c.tid / kPer;
                const uint32_t j = c.tid % kPer;
                if (c.t0 + tt < c.m)
                    ld_global_16B(vpre, c.shared + int64_t(c.t0 + tt) * H,
                                  combine_vec(c, j));
            }
            KERNEL_TIMER_END(c.timer, span);
        }
        return vpre;
    }

    __device__ static __forceinline__ void gemv_output_tile(const Ctx& c,
                                                            const uint16_t* s_x,
                                                            int tile, int buf) {
        const P& p = c.p;
        constexpr int kLd = TC::kTailFc2Ld;
        constexpr int kWStride = TC::kStageLd + TC::kWStagePad;
        const uint8_t* w_global =
            reinterpret_cast<const uint8_t*>(p.tail_fc2_w8) +
            (row0(c) + int64_t(tile) * TC::kHiddenTileRows) * kLd;
        const uint8_t* s_w = c.s_wstage + buf * TC::kStageBufBytes;
        const int grow = int(row0(c)) + tile * TC::kHiddenTileRows;
        float* const part = c.s_part + tile * TC::kHiddenTileRows;
        const uint32_t warp = c.tid >> 5;
        const uint32_t lane = c.tid & 31;
        if constexpr (TC::kMxfp8) {
            const uint8_t* sf = c.s_sf + tile * TC::kHiddenTileRows * kSfStride;
            if constexpr (TC::kStage != 0) {
                run_mma_gemv<Mxfp8, TC, TC::Lg, true, TC::Lg, L>(
                    nullptr, sf, s_x, s_w, part, TC::kXStride, kWStride, warp,
                    lane, grow, c.warm_up);
            } else {
                run_mma_gemv<Mxfp8, TC, TC::Lg, false, kLd, L>(
                    w_global, sf, s_x, nullptr, part, TC::kXStride, 0, warp,
                    lane, grow, c.warm_up);
            }
        } else {
            const float* sf = p.tail_fc2_scale;
            if constexpr (TC::kStage != 0) {
                run_mma_gemv<Fp8Block128, TC, TC::Lg, true, TC::Lg, L>(
                    nullptr, sf, s_x, s_w, part, TC::kXStride, kWStride, warp,
                    lane, grow, c.warm_up);
            } else {
                run_mma_gemv<Fp8Block128, TC, TC::Lg, false, kLd, L>(
                    w_global, sf, s_x, nullptr, part, TC::kXStride, 0, warp,
                    lane, grow, c.warm_up);
            }
        }
    }

    __device__ static __forceinline__ void fc2_gemv(const Ctx& c) {
        const auto span = KERNEL_TIMER_BEGIN(c.timer, "tail_fc2");
        const auto gemv_span = KERNEL_TIMER_BEGIN(c.timer, "tail_fc2_gemv");
        const uint16_t* s_x = reinterpret_cast<const uint16_t*>(c.s_x);
#pragma unroll 1
        for (int tile = 0; tile < TC::kNumHiddenTiles; ++tile) {
            const int buf = tile % TC::kStageBufs;
            if constexpr (kStaged) {
                const auto wait_span =
                    KERNEL_TIMER_BEGIN(c.timer, "tail_fc2_wait_weights", tile);
                if (!c.warm_up) {
                    mbar_wait_parity(c.s_wbar + buf,
                                     uint32_t(tile / TC::kStageBufs) & 1u);
                }
                KERNEL_TIMER_END(c.timer, wait_span);
            }
            gemv_output_tile(c, s_x, tile, buf);
            // One pass runs the loop's code; a warm-up refills nothing.
            if (c.warm_up) break;
            if (tile + TC::kStageBufs < TC::kNumHiddenTiles) {
                // Refill `buf` once every warp is done with it. Arming ahead
                // of the sync is safe: only the copies after it complete the
                // phase.
                if (c.tid == 0u) arm_block(c, tile + TC::kStageBufs, buf);
                c.sync();
                KERNEL_TIMER_MARK(c.timer, "tail_fc2_refill_weights",
                                  tile + TC::kStageBufs);
                load_block(c, tile + TC::kStageBufs, buf);
            }
        }
        KERNEL_TIMER_END(c.timer, gemv_span);
        const auto reduce_span = KERNEL_TIMER_BEGIN(c.timer, "tail_fc2_reduce");
        c.sync();
        for (int i = c.tid; i < TC::kTpg * TC::kHiddenRows; i += TC::kThreads) {
            float a = 0.f;
#pragma unroll
            for (int ks = 0; ks < TC::kKSplitCount; ++ks) {
                a += c.s_part[ks * (TC::kTpg * TC::kHiddenRows) + i];
            }
            if (!c.warm_up) c.s_col[i] = a;
        }
        c.sync();
        KERNEL_TIMER_END(c.timer, reduce_span);
        KERNEL_TIMER_END(c.timer, span);
    }

    // Add this CTA's fc2 results to the rank's partial shared expert output,
    // AllReduce the sums over the ranks and store the output.
    __device__ static __forceinline__ void combine_allreduce(
        const Ctx& c, const Vec16& vpre) {
        const auto span = KERNEL_TIMER_BEGIN(c.timer, "tail_combine_allreduce");
        const P& p = c.p;
        for (uint32_t i = c.tid; i < TC::kTpg * kPer; i += TC::kThreads) {
            const uint32_t tt = i / kPer;
            const uint32_t j = i % kPer;
            const uint32_t t = c.t0 + tt;
            if (t >= c.m) continue;
            const bool owned = j < TC::kOwnMaxHV;
            const uint32_t hv = combine_vec(c, j);
            Vec16 v{};
            if constexpr (kPrefetchShared) {
                v = vpre;
            } else if (!c.warm_up) {
                ld_global_16B(v, c.shared + int64_t(t) * H, hv);
            }
            if (owned) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const auto a = cast<float2>(v[e]);
                    v[e] = cast<__nv_bfloat162>(float2{
                        a.x + c.s_col[tt * TC::kHiddenRows +
                                      j * kElementsPerVector + 2 * e],
                        a.y + c.s_col[tt * TC::kHiddenRows +
                                      j * kElementsPerVector + 2 * e + 1]});
                }
            }
            if constexpr (WORLD == 1) {
                // One rank: the AllReduce is the identity. Its fp32 sum turns
                // -0.0 into +0.0, so do the same to keep the output bits.
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const auto a = cast<float2>(v[e]);
                    v[e] = cast<__nv_bfloat162>(float2{0.f + a.x, 0.f + a.y});
                }
            } else {
                v = push_reduce<WORLD, L, H, MAXM>(p, v, Reduction::kOutput,
                                                   c.launchParity, t, H, hv,
                                                   c.warm_up);
            }
            if (!c.warm_up) st_global_16B(v, p.tail_out + int64_t(t) * H, hv);
        }
        KERNEL_TIMER_END(c.timer, span);
    }

    __device__ static __forceinline__ void zero_x_padding(const Ctx& c) {
        if constexpr (kLGV > kLV) {
#pragma unroll
            for (int r = 0; r < TC::kTpg; ++r) {
                for (int v = kLV + int(c.tid); v < kLGV;
                     v += int(TC::kThreads)) {
                    *reinterpret_cast<uint4*>(
                        reinterpret_cast<uint8_t*>(&c.s_x[r * TC::kXStride]) +
                        v * kVectorBytes) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
    }

    __device__ static __forceinline__ void run(const P& p, uint32_t cta,
                                               uint32_t tid, uint8_t* scratch,
                                               Sync sync,
                                               uint32_t launch_parity,
                                               bool warm_up) {
        const Ctx c =
            make_ctx(p, cta, tid, scratch, sync, launch_parity, warm_up);
        const bool active = c.t0 < c.m;
        if (active && !warm_up) stage_weights(c);
        clear_xbuf(c);
        if (!active) return;

        if (!warm_up) zero_x_padding(c);
        if (c.grank < TC::kTpg) latent_allreduce_norm(c);
        gather_latents(c);
        sync();
        const Vec16 vpre = prefetch_shared(c);
        fc2_gemv(c);
        combine_allreduce(c, vpre);
    }
};

template <int WORLD, int L, int H, int MAXM, class TC, class P, class Sync>
__device__ __forceinline__ void eb5_tail_group_body(const P& p, uint32_t cta,
                                                    uint32_t tid,
                                                    uint8_t* scratch, Sync sync,
                                                    uint32_t launch_parity,
                                                    bool warm_up) {
    TailGroup<WORLD, L, H, MAXM, TC, P, Sync>::run(p, cta, tid, scratch, sync,
                                                   launch_parity, warm_up);
}

}  // namespace tail
}  // namespace halops::moe
