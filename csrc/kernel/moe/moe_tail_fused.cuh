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

#include "moe_tail_prims.cuh"

namespace halops::moe {
namespace tail {
template <class TC>
__device__ __forceinline__ void load_x(const uint16_t* xs, int sb, bool has_x,
                                       uint32_t (&xb)[8]) {
    uint4 xlo{};
    uint4 xhi{};
    if (has_x) {
        const auto* src = xs + sb * TC::kKSuperBlockSize;
        xlo = *reinterpret_cast<const uint4*>(src);
        if constexpr (TC::kKSuperBlockSize == 64)
            xhi = *reinterpret_cast<const uint4*>(src + 8);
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
    static constexpr int kTigStride = TC::kKSuperBlockSize / 4;
    static constexpr int kGroupsPerStep = TC::kKSuperBlockSize / 32;
    struct alignas(kTigStride) Frag {
        uint32_t words[kTigStride / 4];
    };
    static constexpr int KR = L / TC::kKSplitCount;
    static constexpr int kNG = KR / 32;
    static_assert(TC::kTpg * kGroupsPerStep <= 8,
                  "token and scale groups must fit the 8 mma columns");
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
        if constexpr (kGroupsPerStep == 1) return int(grp);
        return grp < 2u * TPG && grp / TPG == tig / 2u ? int(grp % TPG) : -1;
    }

    template <bool STAGED>
    __device__ static Frag load_w(const uint8_t* p, int sb) {
        const auto* src = p + sb * TC::kKSuperBlockSize;
        if constexpr (STAGED || sizeof(Frag) == 8) {
            return *reinterpret_cast<const Frag*>(src);
        } else {
            Frag frag;
            ld_global_16B(frag, src, 0);
            return frag;
        }
    }

    __device__ static float scale_of(const uint8_t* sf, int sb) {
        return __uint_as_float(uint32_t(sf[kGroupsPerStep * sb]) << 23);
    }

    __device__ static void step(State& s, float4& total, int sb, const Frag& A,
                                const Frag& B, const uint32_t (&xb)[8]) {
        float4 g = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int mm = 0; mm < kTigStride / 4; ++mm) {
            uint32_t a0;
            uint32_t a1;
            uint32_t a2;
            uint32_t a3;
            e4m3x4_to_f16x2x2(A.words[mm], a0, a2);
            e4m3x4_to_f16x2x2(B.words[mm], a1, a3);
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
        if constexpr (kGroupsPerStep == 2) {
            constexpr int kOther = TC::kTpg / 2;
            total.x += __shfl_xor_sync(0xffffffffu, total.x, kOther);
            total.y += __shfl_xor_sync(0xffffffffu, total.y, kOther);
            total.z += __shfl_xor_sync(0xffffffffu, total.z, kOther);
            total.w += __shfl_xor_sync(0xffffffffu, total.w, kOther);
        }
    }
};

template <class TC, int L>
struct Bf16 {
    using Scale = void;
    struct Frag {
        uint4 lo;
        uint4 hi;
    };
    static constexpr int kTigStride = 16;

    struct State {};

    __device__ static State init(const void*, int, int, uint32_t, int) {
        return {};
    }

    __device__ static int x_row(uint32_t grp, uint32_t /*tig*/) {
        return grp < uint32_t(TC::kTpg) ? int(grp) : -1;
    }

    template <bool STAGED>
    __device__ static Frag load_w(const uint8_t* ptr, int sb) {
        const uint8_t* src =
            ptr + sb * TC::kKSuperBlockSize * TC::kElementBytes;
        if constexpr (STAGED) {
            return *reinterpret_cast<const Frag*>(src);
        } else {
            Frag frag;
            ld_global_16B(frag.lo, src, 0);
            ld_global_16B(frag.hi, src, 1);
            return frag;
        }
    }

    __device__ static void step(State&, float4& total, int, const Frag& A,
                                const Frag& B, const uint32_t (&xb)[8]) {
        const uint32_t aw[8] = {A.lo.x, A.lo.y, A.lo.z, A.lo.w,
                                A.hi.x, A.hi.y, A.hi.z, A.hi.w};
        const uint32_t bw[8] = {B.lo.x, B.lo.y, B.lo.z, B.lo.w,
                                B.hi.x, B.hi.y, B.hi.z, B.hi.w};
#pragma unroll
        for (int mm = 0; mm < 4; ++mm) {
            mma_bf16_m16n8k16(total, aw[2 * mm], bw[2 * mm], aw[2 * mm + 1],
                              bw[2 * mm + 1], xb[2 * mm], xb[2 * mm + 1]);
        }
    }

    __device__ static void finish(float4& /*total*/) {}
};

template <template <class, int> class Recipe, class TC, int PaddedL,
          bool STAGED = false, int LD = PaddedL, int LTRUE = PaddedL>
__device__ __forceinline__ void run_mma_gemv(
    const uint8_t* __restrict__ w,
    const typename Recipe<TC, PaddedL>::Scale* __restrict__ sf,
    const uint16_t* s_x, const uint8_t* s_w, float* s_part, int x_stride,
    int w_stride, uint32_t warp, uint32_t lane, int grow) {
    constexpr int KR = PaddedL / TC::kKSplitCount;
    constexpr int kNSB = KR / TC::kKSuperBlockSize;
    constexpr int kNC = kNSB / TC::kSuperBlocksPerKChunk;
    constexpr bool kMask = !STAGED && LTRUE < PaddedL;
    constexpr bool kExactMmaWork = TC::kTotalMmaWorkItems % TC::kWarps == 0;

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
        const int col0 = ks * KR + int(tig) * Recipe<TC, PaddedL>::kTigStride;
        const uint8_t* wa =
            (STAGED ? s_w : w) +
            (int64_t(row) * row_stride + col0) * TC::kElementBytes;
        const uint8_t* wb = wa + int64_t(8) * row_stride * TC::kElementBytes;
        const uint16_t* xs = s_x + (has_x ? x_row : 0) * x_stride + col0;
        float4 total = make_float4(0.f, 0.f, 0.f, 0.f);
        auto load_chunk = [&](int c,
                              typename Recipe<TC, PaddedL>::Frag(
                                  &da)[TC::kSuperBlocksPerKChunk],
                              typename Recipe<TC, PaddedL>::Frag(
                                  &db)[TC::kSuperBlocksPerKChunk]) {
#pragma unroll
            for (int k = 0; k < TC::kSuperBlocksPerKChunk; ++k) {
                const int sb = c * TC::kSuperBlocksPerKChunk + k;
                const int col = col0 + sb * TC::kKSuperBlockSize;
                if (kMask && col >= LTRUE) {
                    da[k] = {};
                    db[k] = {};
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
                load_x<TC>(xs, sb, has_x, xb);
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
    static constexpr bool kPrefetchC = TC::kTpg * kPer <= int(TC::kThreads);

    static_assert(WORLD == TC::kTpSize && L == TC::L && H == TC::H &&
                      TC::kXStride == TC::Lg + TC::kXPad,
                  "TC geometry must match the WORLD/L/H template arguments");
    static_assert(kElementsPerVector * sizeof(__nv_bfloat16) == sizeof(Vec16),
                  "kElementsPerVector bf16 fill exactly one 16B vector");
    static_assert(MAXM % TC::kTpg == 0, "group tiling");
    static_assert(TC::kTpg <= TC::kGroupSize &&
                      (TC::kTpg <= 8 || (TC::kNoQuant && TC::kTpg == 16)),
                  "round A needs one CTA per token; only BF16 tiles N = 16");
    static_assert(TC::kStage == 0 ||
                      (TC::kStage == 1 && TC::kSmemWStageBytes <=
                                              uint32_t(TC::kMaxStageSmemBytes)),
                  "weight staging: the buffers must fit in shared memory");

    struct Ctx {
        const P& p;
        Sync sync;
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
    };

    __device__ static __forceinline__ Ctx make_ctx(const P& p, uint32_t cta,
                                                   uint32_t tid,
                                                   uint8_t* scratch, Sync sync,
                                                   uint32_t launch_parity) {
        const int rank = int(p.tail_rank);
        const int grank = int(cta % TC::kGroupSize);
        const int chunk = rank * TC::kGroupSize + grank;
        return Ctx{p,
                   sync,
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
                   int(launch_parity & 1u)};
    }

    __device__ static __forceinline__ int64_t row0(const Ctx& c) {
        return int64_t(kElementsPerVector) * c.own_beg;
    }

    __device__ static __forceinline__ bool gathers_sf(const Ctx& c) {
        if constexpr (!kStageSf) {
            return false;
        } else {
            return !TC::kSfBulk ||
                   c.p.layouts.tail_fc2_scale == ScaleLayout::kSfAtom;
        }
    }

    __device__ static __forceinline__ void arm_block(const Ctx& c, int tile,
                                                     int buf) {
        const bool gather_sf = tile == 0 && gathers_sf(c);
        std::uint32_t bytes = 0;
        if constexpr (TC::kStage != 0) {
            bytes += TC::kHiddenTileRows * TC::kWRowBytes;
        }
        if constexpr (kStageSf) {
            if (tile == 0 && !gather_sf) bytes += TC::kSmemSfBytes;
        }
        mbar_expect_tx(c.s_wbar + buf, bytes);
    }

    __device__ static __forceinline__ void load_block(const Ctx& c, int tile,
                                                      int buf) {
        uint64_t* const bar = c.s_wbar + buf;
        const bool with_sf = kStageSf && tile == 0;
        if constexpr (TC::kStage != 0) {
            const int r = int(c.tid & 31u) * int(TC::kWarps) + int(c.tid >> 5);
            if (r < TC::kHiddenTileRows)
                bulk_g2s(
                    c.s_wstage + buf * TC::kStageBufBytes +
                        r * TC::kWStrideBytes,
                    reinterpret_cast<const uint8_t*>(c.p.tail_fc2_w8) +
                        (row0(c) + int64_t(tile) * TC::kHiddenTileRows + r) *
                            TC::kWRowBytes,
                    TC::kWRowBytes, bar);
        }
        if constexpr (!TC::kNoQuant) {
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
    }

    __device__ static __forceinline__ void zero_stage_padding(const Ctx& c) {
        if constexpr (TC::kStage != 0 && TC::kStageLd > TC::kTailFc2Ld) {
            constexpr int kPadVec = (TC::kStageLd - TC::kTailFc2Ld) *
                                    TC::kElementBytes / kVectorBytes;
            for (int i = int(c.tid);
                 i < TC::kStageBufs * TC::kHiddenTileRows * kPadVec;
                 i += int(TC::kThreads)) {
                const int row = i / kPadVec;
                const int j = i % kPadVec;
                const int buf = row / TC::kHiddenTileRows;
                const int r = row % TC::kHiddenTileRows;
                *reinterpret_cast<uint4*>(
                    c.s_wstage + buf * TC::kStageBufBytes +
                    r * TC::kWStrideBytes + TC::kWRowBytes + j * kVectorBytes) =
                    make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }

    __device__ static __forceinline__ void stage_weights(const Ctx& c) {
        if constexpr (kStaged) {
            if (c.tid < uint32_t(TC::kStageBufs)) {
                mbar_init_1(c.s_wbar + c.tid);
                arm_block(c, int(c.tid), int(c.tid));
            }
            zero_stage_padding(c);
            c.sync();
#pragma unroll
            for (int b = 0; b < TC::kStageBufs; ++b) load_block(c, b, b);
            if (kStageSf && gathers_sf(c)) c.sync();
        }
    }

    __device__ static __forceinline__ void clear_xbuf(const Ctx& c) {
        Vec16 z;
        z.fill(__nv_bfloat162{get_pos_zero<__nv_bfloat16>(),
                              get_pos_zero<__nv_bfloat16>()});
#pragma unroll
        for (int i = 0;
             i < (kSliceVec + int(TC::kThreads) - 1) / int(TC::kThreads); ++i) {
            const int v = int(c.tid) + i * int(TC::kThreads);
            const int idx = int(c.cta) * kSliceVec + v;
            if (v < kSliceVec && idx < kXBufVec)
                st_global_16B(
                    z, c.xbuf + int64_t(c.launchParity ^ 1) * kXBufBytes, idx);
        }
    }

    template <class LoadLatent>
    __device__ static __forceinline__ void round_a_produce(
        const Ctx& c, LoadLatent load_latent) {
        const P& p = c.p;
        const uint32_t tid = c.tid;
        uint4 xrow[kLIters];
#pragma unroll
        for (int i = 0; i < kLIters; ++i) xrow[i] = make_uint4(0u, 0u, 0u, 0u);
        const uint32_t t = c.t0 + c.grank;
        if (t < c.m) {
            Vec16 lat[kLIters];
            float sq = 0.f;
#pragma unroll
            for (int i = 0; i < kLIters; ++i) {
                const int v = int(tid) + i * int(TC::kThreads);
                if (v >= kLV) continue;
                lat[i] = load_latent(t, v);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const auto f = cast<float2>(lat[i][j]);
                    const float a = float(__nv_bfloat16(f.x));
                    const float b = float(__nv_bfloat16(f.y));
                    sq += a * a + b * b;
                }
            }
            sq = warp_reduce_sum(sq);
            if ((tid & 31) == 0) c.s_warp[tid >> 5] = sq;
            c.sync();
            float total = 0.f;
#pragma unroll
            for (int w = 0; w < TC::kWarps; ++w) total += c.s_warp[w];
            const float inv = rsqrtf(total / float(L) + p.tail_eps);
#pragma unroll
            for (int i = 0; i < kLIters; ++i) {
                const int v = int(tid) + i * int(TC::kThreads);
                if (v >= kLV) continue;
                Vec16 nw;
                ld_global_16B(nw, p.tail_norm_weight, v);
                Vec16 normed;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const auto x = cast<float2>(lat[i][j]);
                    const auto g = cast<float2>(nw[j]);
                    normed[j] = cast<__nv_bfloat162>(
                        float2{x.x * inv * g.x, x.y * inv * g.y});
                }
                if constexpr (TC::kNoQuant) {
                    xrow[i] = *reinterpret_cast<const uint4*>(&normed);
                } else {
                    uint4 half_row;
                    uint32_t* half_words =
                        reinterpret_cast<uint32_t*>(&half_row);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const auto f = cast<float2>(normed[j]);
                        const __half2 h2 = __floats2half2_rn(f.x, f.y);
                        half_words[j] = *reinterpret_cast<const uint32_t*>(&h2);
                    }
                    xrow[i] = half_row;
                }
            }
        }
#pragma unroll
        for (int i = 0; i < kLIters; ++i) {
            const int v = int(tid) + i * int(TC::kThreads);
            if (v >= kLV) continue;
            if constexpr (WORLD > 1) {
                *reinterpret_cast<uint4*>(c.s_x + c.grank * TC::kXStride +
                                          v * kElementsPerVector) = xrow[i];
            }
            Vec16 pv = *reinterpret_cast<const Vec16*>(&xrow[i]);
            sanitize(pv);
            if (t < c.m)
                st_global_16B(
                    pv, c.xbuf + (int64_t(c.launchParity) * MAXM + t) * (L * 2),
                    v);
        }
    }

    __device__ static __forceinline__ void round_a_gather_group(const Ctx& c) {
        static_assert(kLV == TC::kThreads);
        const auto* xbuf =
            c.xbuf + (int64_t(c.launchParity) * MAXM + c.t0) * (L * 2);
        uint4 rows[TC::kTpg]{};
        bool ready;
        do {
#pragma unroll
            for (int row = 0; row < TC::kTpg; ++row) {
                if (c.t0 + row < c.m)
                    ld_relaxed_16B(rows[row], xbuf + row * (L * 2), c.tid);
            }
            ready = true;
#pragma unroll
            for (int row = 0; row < TC::kTpg; ++row) {
                const auto& value = rows[row];
                ready &=
                    (c.t0 + row >= c.m) | ((value.x != 0) & (value.y != 0) &
                                           (value.z != 0) & (value.w != 0));
            }
        } while (!ready);
#pragma unroll
        for (int row = 0; row < TC::kTpg; ++row) {
            *reinterpret_cast<uint4*>(c.s_x + row * TC::kXStride +
                                      c.tid * kElementsPerVector) = rows[row];
        }
    }

    __device__ static __forceinline__ void round_a_gather(const Ctx& c) {
#pragma unroll
        for (int r = 0; r < TC::kTpg; ++r) {
            if (c.grank == uint32_t(r)) continue;
#pragma unroll
            for (int i = 0; i < kLIters; ++i) {
                const int v = int(c.tid) + i * int(TC::kThreads);
                if (v >= kLV) continue;
                uint4 row = make_uint4(0u, 0u, 0u, 0u);
                if (c.t0 + r < c.m) {
                    Vec16 pv;
                    do {
                        ld_relaxed_16B(
                            pv,
                            c.xbuf +
                                (int64_t(c.launchParity) * MAXM + c.t0 + r) *
                                    (L * 2),
                            v);
                        const auto b = *reinterpret_cast<const uint4*>(&pv);
                        if ((b.x != 0) & (b.y != 0) & (b.z != 0) & (b.w != 0))
                            break;
                    } while (true);
                    row = *reinterpret_cast<const uint4*>(&pv);
                }
                *reinterpret_cast<uint4*>(
                    reinterpret_cast<uint8_t*>(&c.s_x[r * TC::kXStride]) +
                    v * kVectorBytes) = row;
            }
        }
    }

    __device__ static __forceinline__ uint32_t round_c_vec(const Ctx& c,
                                                           uint32_t j) {
        if (j < TC::kOwnMaxHV) return c.own_beg + j;
        const uint32_t q = c.non_beg + (j - TC::kOwnMaxHV);
        return q < c.shard_beg ? q : q + TC::Chunks::kVectorsPerShard;
    }

    // Round-C input prefetch
    __device__ static __forceinline__ Vec16 prefetch_round_c(const Ctx& c) {
        Vec16 vpre;
        if constexpr (kPrefetchC) {
            if (c.tid < TC::kTpg * kPer) {
                const uint32_t tt = c.tid / kPer;
                const uint32_t j = c.tid % kPer;
                if (c.t0 + tt < c.m)
                    ld_global_16B(vpre, c.shared + int64_t(c.t0 + tt) * H,
                                  round_c_vec(c, j));
            }
        }
        return vpre;
    }

    __device__ static __forceinline__ void gemv_output_tile(const Ctx& c,
                                                            const uint16_t* s_x,
                                                            int tile, int buf) {
        const P& p = c.p;
        constexpr int kLd = TC::kTailFc2Ld;
        constexpr int kWStride = TC::kWStride;
        const uint8_t* w_global =
            reinterpret_cast<const uint8_t*>(p.tail_fc2_w8) +
            (row0(c) + int64_t(tile) * TC::kHiddenTileRows) * TC::kWRowBytes;
        const uint8_t* s_w = c.s_wstage + buf * TC::kStageBufBytes;
        const int grow = int(row0(c)) + tile * TC::kHiddenTileRows;
        float* const part = c.s_part + tile * TC::kHiddenTileRows;
        const uint32_t warp = c.tid >> 5;
        const uint32_t lane = c.tid & 31;
        if constexpr (TC::kNoQuant) {
#pragma unroll
            for (int token = 0; token < TC::kTpg; token += 8) {
                run_mma_gemv<Bf16, TC, TC::Lg, TC::kStage != 0, kLd, L>(
                    w_global, nullptr, s_x + token * TC::kXStride, s_w,
                    part + token * TC::kHiddenRows, TC::kXStride, kWStride,
                    warp, lane, grow);
            }
        } else if constexpr (TC::kMxfp8) {
            const uint8_t* sf = c.s_sf + tile * TC::kHiddenTileRows * kSfStride;
            if constexpr (TC::kStage != 0) {
                run_mma_gemv<Mxfp8, TC, TC::Lg, true, TC::Lg, L>(
                    nullptr, sf, s_x, s_w, part, TC::kXStride, kWStride, warp,
                    lane, grow);
            } else {
                run_mma_gemv<Mxfp8, TC, TC::Lg, false, kLd, L>(
                    w_global, sf, s_x, nullptr, part, TC::kXStride, 0, warp,
                    lane, grow);
            }
        } else {
            const float* sf = p.tail_fc2_scale;
            if constexpr (TC::kStage != 0) {
                run_mma_gemv<Fp8Block128, TC, TC::Lg, true, TC::Lg, L>(
                    nullptr, sf, s_x, s_w, part, TC::kXStride, kWStride, warp,
                    lane, grow);
            } else {
                run_mma_gemv<Fp8Block128, TC, TC::Lg, false, kLd, L>(
                    w_global, sf, s_x, nullptr, part, TC::kXStride, 0, warp,
                    lane, grow);
            }
        }
    }

    __device__ static __forceinline__ void round_b(const Ctx& c) {
        const uint16_t* s_x = reinterpret_cast<const uint16_t*>(c.s_x);
#pragma unroll 1
        for (int tile = 0; tile < TC::kNumHiddenTiles; ++tile) {
            const int buf = tile % TC::kStageBufs;
            if constexpr (kStaged) {
                mbar_wait_parity(c.s_wbar + buf,
                                 uint32_t(tile / TC::kStageBufs) & 1u);
            }
            gemv_output_tile(c, s_x, tile, buf);
            if (tile + TC::kStageBufs < TC::kNumHiddenTiles) {
                if (c.tid == 0u) arm_block(c, tile + TC::kStageBufs, buf);
                c.sync();
                load_block(c, tile + TC::kStageBufs, buf);
            }
        }
        c.sync();
        for (int i = c.tid; i < TC::kTpg * TC::kHiddenRows; i += TC::kThreads) {
            float a = 0.f;
#pragma unroll
            for (int ks = 0; ks < TC::kKSplitCount; ++ks) {
                a += c.s_part[ks * (TC::kTpg * TC::kHiddenRows) + i];
            }
            c.s_col[i] = a;
        }
        c.sync();
    }

    // Round C: distributed combine (shard result + shared partial) + AllReduce.
    __device__ static __forceinline__ void round_c(const Ctx& c,
                                                   const Vec16& vpre) {
        const P& p = c.p;
        for (uint32_t i = c.tid; i < TC::kTpg * kPer; i += TC::kThreads) {
            const uint32_t tt = i / kPer;
            const uint32_t j = i % kPer;
            const uint32_t t = c.t0 + tt;
            if (t >= c.m) continue;
            const bool owned = j < TC::kOwnMaxHV;
            const uint32_t hv = round_c_vec(c, j);
            Vec16 v;
            if constexpr (kPrefetchC) {
                v = vpre;
            } else {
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
            if constexpr (WORLD > 1) {
                v = push_reduce<WORLD, L, H, MAXM>(p, v, /*round=*/1,
                                                   c.launchParity, t, H, hv);
            }
            st_global_16B(v, p.tail_out + int64_t(t) * H, hv);
        }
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

    template <class LoadLatent>
    __device__ static __forceinline__ void run(const P& p, uint32_t cta,
                                               uint32_t tid, uint8_t* scratch,
                                               Sync sync,
                                               uint32_t launch_parity,
                                               LoadLatent load_latent) {
        const Ctx c = make_ctx(p, cta, tid, scratch, sync, launch_parity);
        const bool active = c.t0 < c.m;
        if (active) stage_weights(c);
        clear_xbuf(c);
        if (!active) return;

        zero_x_padding(c);
        if (c.grank < TC::kTpg) round_a_produce(c, load_latent);
        if constexpr (WORLD == 1) {
            round_a_gather_group(c);
        } else {
            round_a_gather(c);
        }
        sync();
        const Vec16 vpre = prefetch_round_c(c);
        round_b(c);
        round_c(c, vpre);
    }
};

}  // namespace tail
}  // namespace halops::moe
