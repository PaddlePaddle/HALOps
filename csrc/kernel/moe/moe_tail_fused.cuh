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
                                 uint32_t /*tig*/, int grow, int hidden_size) {
        State s;
        const int r =
            (grow + row < hidden_size) ? (grow + row) : (hidden_size - 1);
        s.scale_row = scale + (r / SCALE_BLOCK) * TC::kScaleCols;
        s.first_group = ks * kNG;
        s.g0 = make_float4(0.f, 0.f, 0.f, 0.f);
        s.g1 = make_float4(0.f, 0.f, 0.f, 0.f);
        return s;
    }

    __device__ static int x_row(uint32_t grp, uint32_t /*tig*/) {
        return grp < static_cast<uint32_t>(TC::kTpg) ? static_cast<int>(grp)
                                                     : -1;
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
        return (2u * tig / static_cast<uint32_t>(TC::kTpg)) & 1u;
    }

    __device__ static State init(const uint8_t* sf, int row, int ks,
                                 uint32_t tig, int /*grow*/,
                                 int /*hidden_size*/) {
        const uint8_t* const a = sf + row * (L / 32) + ks * kNG + parity(tig);
        return State{a, a + 8 * (L / 32)};
    }

    __device__ static int x_row(uint32_t grp, uint32_t tig) {
        constexpr uint32_t TPG = TC::kTpg;
        return grp < 2u * TPG && grp / TPG == tig / 2u
                   ? static_cast<int>(grp % TPG)
                   : -1;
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
        return __uint_as_float(static_cast<uint32_t>(sf[2 * sb]) << 23);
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

template <template <class, int> class Recipe, class TC, int PaddedL,
          bool STAGED = false, int LD = PaddedL, int LTRUE = PaddedL>
__device__ __forceinline__ void run_mma_gemv(
    const uint8_t* __restrict__ w,
    const typename Recipe<TC, PaddedL>::Scale* __restrict__ sf,
    const uint16_t* s_x, const uint8_t* s_w, float* s_part, int x_stride,
    int w_stride, uint32_t warp, uint32_t lane, int grow, int rows_in_tile,
    int part_row_stride, int hidden_size) {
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
        const int item =
            static_cast<int>(warp) + i * static_cast<int>(TC::kWarps);
        if constexpr (!kExactMmaWork) {
            if (item >= TC::kTotalMmaWorkItems) continue;
        }
        const int tile = item % TC::kHiddenMmaTiles;
        const int ks = item / TC::kHiddenMmaTiles;
        const int row = tile * 16 + static_cast<int>(grp);
        if constexpr (!STAGED) {
            if (row >= rows_in_tile) continue;
        }
        const int row_stride = STAGED ? w_stride : LD;
        const uint8_t* wa = (STAGED ? s_w : w) +
                            static_cast<int64_t>(row) * row_stride + ks * KR +
                            tig * Recipe<TC, PaddedL>::kTigStride;
        const uint8_t* wb = wa + static_cast<int64_t>(8) * row_stride;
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
                const int col =
                    ks * KR +
                    static_cast<int>(tig) * Recipe<TC, PaddedL>::kTigStride +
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
            Recipe<TC, PaddedL>::init(sf, row, ks, tig, grow, hidden_size);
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
        float* dst = s_part + ks * (TC::kTpg * part_row_stride);
        const int r = tile * 16 + static_cast<int>(grp);
        if (2 * static_cast<int>(tig) < TC::kTpg) {
            dst[(2 * tig) * part_row_stride + r] = total.x;
            dst[(2 * tig) * part_row_stride + r + 8] = total.z;
        }
        if (2 * static_cast<int>(tig) + 1 < TC::kTpg) {
            dst[(2 * tig + 1) * part_row_stride + r] = total.y;
            dst[(2 * tig + 1) * part_row_stride + r + 8] = total.w;
        }
    }
}

template <int WORLD, int L, int MAXM, class TC, class P>
struct TailGroup {
    // Round-A latent input and x-buffer geometry.
    static constexpr int kLGV = TC::Lg / static_cast<int>(kElementsPerVector);
    static constexpr int kXBufBytes = MAXM * L * 2;
    static constexpr int kXBufVec = kXBufBytes / kVectorBytes;
    static constexpr int kSliceVec =
        (kXBufVec + static_cast<int>(TC::kNumCtas) - 1) /
        static_cast<int>(TC::kNumCtas);
    static constexpr int kLV = L / static_cast<int>(kElementsPerVector);
    static constexpr int kLIters = (kLV + static_cast<int>(TC::kThreads) - 1) /
                                   static_cast<int>(TC::kThreads);

    // Round-B weight staging and scale-factor geometry.
    static constexpr bool kStageSf = TC::kMxfp8;
    static constexpr bool kStaged = TC::kStage != 0 || kStageSf;
    static constexpr int kSfStride = TC::Lg / 32;

    static_assert(WORLD == TC::kTpSize && L == TC::L &&
                      TC::kXStride == TC::Lg + TC::kXPad,
                  "TC geometry must match the WORLD/L template arguments");
    static_assert(kElementsPerVector * sizeof(__nv_bfloat16) == sizeof(Vec16),
                  "kElementsPerVector bf16 fill exactly one 16B vector");
    static_assert(MAXM % TC::kTpg == 0, "group tiling");
    static_assert(TC::kTpg <= TC::kGroupSize && TC::kTpg <= 8,
                  "round A needs one CTA per token; mma N = 8");
    static_assert(TC::kStage == 0 ||
                      (TC::kStage == 1 &&
                       TC::kSmemWStageBytes <=
                           static_cast<uint32_t>(TC::kMaxStageSmemBytes)),
                  "weight staging: the buffers must fit in shared memory");

    struct Ctx {
        const P& p;
        const DataType::ElementOut* shared;
        uint8_t* scratch;
        uint32_t m;
        uint32_t cta;
        uint32_t tid;
        uint32_t grank;
        uint32_t t0;
        uint32_t own_beg;
        int hidden_rows;
        int padded_rows;
        int num_tiles;
        int launchParity;
    };

    __device__ static __forceinline__ uint8_t* s_wstage(const Ctx& c) {
        return c.scratch + TC::kSmemWStage;
    }
    __device__ static __forceinline__ uint64_t* s_wbar(const Ctx& c) {
        return reinterpret_cast<uint64_t*>(c.scratch + TC::kSmemWBar);
    }
    __device__ static __forceinline__ __nv_bfloat16* s_x(const Ctx& c) {
        return reinterpret_cast<__nv_bfloat16*>(c.scratch + TC::kSmemX);
    }
    __device__ static __forceinline__ float* s_warp(const Ctx& c) {
        return reinterpret_cast<float*>(c.scratch + TC::kSmemWarp);
    }
    __device__ static __forceinline__ uint8_t* s_sf(const Ctx& c) {
        return c.scratch + TC::kSmemSf;
    }
    __device__ static __forceinline__ float* s_part(const Ctx& c) {
        return reinterpret_cast<float*>(c.scratch +
                                        TC::part_offset(c.padded_rows));
    }
    __device__ static __forceinline__ float* s_col(const Ctx& c) {
        return reinterpret_cast<float*>(c.scratch +
                                        TC::col_offset(c.padded_rows));
    }

    __device__ static __forceinline__ Ctx
    make_ctx(const P& p, const DataType::ElementOut* shared, uint32_t cta,
             uint32_t tid, uint8_t* scratch, uint32_t launch_parity) {
        const uint32_t grank = cta % TC::kGroupSize;
        const uint32_t chunk = p.tail_rank * TC::kGroupSize + grank;
        const uint32_t own_beg = p.tail_runtime.chunk_start_vector(chunk);
        const int hidden_rows = p.tail_runtime.chunk_row_count(chunk);
        const int num_tiles =
            (hidden_rows + TC::kHiddenTileRows - 1) / TC::kHiddenTileRows;
        const int padded_rows = num_tiles * TC::kHiddenTileRows;
        return Ctx{p,
                   shared,
                   scratch,
                   p.problem_size.num_tokens,
                   cta,
                   tid,
                   grank,
                   (cta / TC::kGroupSize) * TC::kTpg,
                   own_beg,
                   hidden_rows,
                   padded_rows,
                   num_tiles,
                   static_cast<int>(launch_parity & 1u)};
    }

    __device__ static __forceinline__ int64_t row0(const Ctx& c) {
        return static_cast<int64_t>(kElementsPerVector) * c.own_beg;
    }

    __device__ static __forceinline__ int tile_rows(const Ctx& c, int tile) {
        const int rem = c.hidden_rows - tile * TC::kHiddenTileRows;
        return rem < TC::kHiddenTileRows ? rem : TC::kHiddenTileRows;
    }

    __device__ static __forceinline__ bool gathers_sf(const Ctx& c) {
        return kStageSf && (!TC::kSfBulk ||
                            c.p.layouts.tail_fc2_scale == ScaleLayout::kSfAtom);
    }

    __device__ static __forceinline__ void arm_block_w(const Ctx& c, int tile,
                                                       int buf) {
        const int rows = tile_rows(c, tile);
        mbar_expect_tx(s_wbar(c) + buf,
                       TC::kStage != 0
                           ? static_cast<uint32_t>(rows) * TC::kTailFc2Ld
                           : 0u);
    }

    __device__ static __forceinline__ void arm_block(const Ctx& c, int tile,
                                                     int buf) {
        const int rows = tile_rows(c, tile);
        const bool gather_sf = tile == 0 && gathers_sf(c);
        mbar_expect_tx(
            s_wbar(c) + buf,
            (TC::kStage != 0 ? static_cast<uint32_t>(rows) * TC::kTailFc2Ld
                             : 0u) +
                (kStageSf && tile == 0 && !gather_sf
                     ? static_cast<uint32_t>(c.hidden_rows) * (L / 32)
                     : 0u));
    }

    __device__ static __forceinline__ void load_block_w(const Ctx& c, int tile,
                                                        int buf) {
        if constexpr (TC::kStage != 0) {
            constexpr int kLd = TC::kTailFc2Ld;
            const int rows = tile_rows(c, tile);
            const int r =
                static_cast<int>(c.tid & 31u) * static_cast<int>(TC::kWarps) +
                static_cast<int>(c.tid >> 5);
            if (r < rows)
                bulk_g2s(
                    s_wstage(c) + buf * TC::kStageBufBytes +
                        r * (TC::kStageLd + TC::kWStagePad),
                    reinterpret_cast<const uint8_t*>(c.p.tail_fc2_w8) +
                        (row0(c) +
                         static_cast<int64_t>(tile) * TC::kHiddenTileRows + r) *
                            kLd,
                    kLd, s_wbar(c) + buf);
        }
    }

    __device__ static __forceinline__ void load_sf(const Ctx& c) {
        if constexpr (!kStageSf) return;
        uint8_t* const sf_dst = s_sf(c);
        if (gathers_sf(c)) {
            constexpr int kGroups = TC::kScaleCols;
            constexpr int kAtomBytes = (TC::kSfAtomGroups / 4) * 512;
            const auto* sf =
                reinterpret_cast<const uint8_t*>(c.p.tail_fc2_scale);
            const bool atom =
                c.p.layouts.tail_fc2_scale == ScaleLayout::kSfAtom;
#pragma unroll 1
            for (int i = static_cast<int>(c.tid); i < c.hidden_rows * kSfStride;
                 i += static_cast<int>(TC::kThreads)) {
                const int r = i / kSfStride;
                const int64_t row = row0(c) + r;
                const int g = i % kSfStride;
                std::uint8_t s = 0;
                if (g < kGroups) {
                    s = atom ? sf[(row / 128) * kAtomBytes +
                                  sf_atom_offset(
                                      static_cast<uint32_t>(row % 128),
                                      static_cast<uint32_t>(g))]
                             : sf[row * kGroups + g];
                }
                sf_dst[i] = s;
            }
        } else if (c.tid == 0u) {
            bulk_g2s(sf_dst, c.p.tail_fc2_scale + row0(c) * (L / 32),
                     static_cast<uint32_t>(c.hidden_rows) * (L / 32),
                     s_wbar(c));
        }
    }

    __device__ static __forceinline__ void zero_stage_padding(const Ctx& c) {
        if constexpr (TC::kStage != 0 && TC::kStageLd > TC::kTailFc2Ld) {
            constexpr int kPadVec =
                (TC::kStageLd - TC::kTailFc2Ld) / kVectorBytes;
            constexpr int kRowStride = TC::kStageLd + TC::kWStagePad;
            const int stage_bufs = c.num_tiles < TC::kMaxStageBufs
                                       ? c.num_tiles
                                       : TC::kMaxStageBufs;
            for (int i = static_cast<int>(c.tid);
                 i < stage_bufs * TC::kHiddenTileRows * kPadVec;
                 i += static_cast<int>(TC::kThreads)) {
                const int row = i / kPadVec;
                const int j = i % kPadVec;
                const int buf = row / TC::kHiddenTileRows;
                const int r = row % TC::kHiddenTileRows;
                *reinterpret_cast<uint4*>(
                    s_wstage(c) + buf * TC::kStageBufBytes + r * kRowStride +
                    TC::kTailFc2Ld + j * kVectorBytes) =
                    make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }

    __device__ static __forceinline__ void stage_weights(const Ctx& c) {
        if constexpr (kStaged) {
            const uint32_t stage_bufs =
                c.num_tiles < TC::kMaxStageBufs
                    ? static_cast<uint32_t>(c.num_tiles)
                    : static_cast<uint32_t>(TC::kMaxStageBufs);
            if (c.tid < stage_bufs) {
                mbar_init_1(s_wbar(c) + c.tid);
                arm_block(c, static_cast<int>(c.tid), static_cast<int>(c.tid));
            }
            zero_stage_padding(c);
            WarpRole::sync_calc_threads();
            load_block_w(c, 0, 0);
            load_sf(c);
            if (c.num_tiles >= 2) load_block_w(c, 1, 1);
            if (kStageSf && gathers_sf(c)) WarpRole::sync_calc_threads();
        }
    }

    __device__ static __forceinline__ void clear_xbuf(const Ctx& c) {
        Vec16 z;
        z.fill(__nv_bfloat162{get_pos_zero<__nv_bfloat16>(),
                              get_pos_zero<__nv_bfloat16>()});
#pragma unroll
        for (int i = 0; i < (kSliceVec + static_cast<int>(TC::kThreads) - 1) /
                                static_cast<int>(TC::kThreads);
             ++i) {
            const int v =
                static_cast<int>(c.tid) + i * static_cast<int>(TC::kThreads);
            const int idx = static_cast<int>(c.cta) * kSliceVec + v;
            if (v < kSliceVec && idx < kXBufVec)
                st_global_16B(
                    z,
                    c.p.tail_runtime.xbuf +
                        static_cast<int64_t>(c.launchParity ^ 1) * kXBufBytes,
                    idx);
        }
    }

    __device__ static __forceinline__ void round_a_produce(const Ctx& c) {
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
                const int v =
                    static_cast<int>(tid) + i * static_cast<int>(TC::kThreads);
                if (v >= kLV) continue;
                lat[i] = poll_reduce<WORLD, L, MAXM>(p, /*round=*/0,
                                                     c.launchParity, t, L, v);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const auto f = cast<float2>(lat[i][j]);
                    const float a =
                        static_cast<float>(static_cast<__nv_bfloat16>(f.x));
                    const float b =
                        static_cast<float>(static_cast<__nv_bfloat16>(f.y));
                    sq += a * a + b * b;
                }
            }
            sq = warp_reduce_sum(sq);
            if ((tid & 31) == 0) s_warp(c)[tid >> 5] = sq;
            WarpRole::sync_calc_threads();
            float total = 0.f;
#pragma unroll
            for (int w = 0; w < TC::kWarps; ++w) total += s_warp(c)[w];
            const float inv =
                rsqrtf(total / static_cast<float>(L) + p.tail_eps);
#pragma unroll
            for (int i = 0; i < kLIters; ++i) {
                const int v =
                    static_cast<int>(tid) + i * static_cast<int>(TC::kThreads);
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
        }
#pragma unroll
        for (int i = 0; i < kLIters; ++i) {
            const int v =
                static_cast<int>(tid) + i * static_cast<int>(TC::kThreads);
            if (v >= kLV) continue;
            *reinterpret_cast<uint4*>(
                reinterpret_cast<uint8_t*>(&s_x(c)[c.grank * TC::kXStride]) +
                v * kVectorBytes) = xrow[i];
            Vec16 pv = *reinterpret_cast<const Vec16*>(&xrow[i]);
            sanitize(pv);
            if (t < c.m)
                st_global_16B(
                    pv,
                    c.p.tail_runtime.xbuf +
                        (static_cast<int64_t>(c.launchParity) * MAXM + t) *
                            (L * 2),
                    v);
        }
    }

    __device__ static __forceinline__ void round_a_gather(const Ctx& c) {
#pragma unroll
        for (int r = 0; r < TC::kTpg; ++r) {
            if (c.grank == static_cast<uint32_t>(r)) continue;
#pragma unroll
            for (int i = 0; i < kLIters; ++i) {
                const int v = static_cast<int>(c.tid) +
                              i * static_cast<int>(TC::kThreads);
                if (v >= kLV) continue;
                uint4 row = make_uint4(0u, 0u, 0u, 0u);
                if (c.t0 + r < c.m) {
                    Vec16 pv;
                    do {
                        ld_relaxed_16B(
                            pv,
                            c.p.tail_runtime.xbuf +
                                (static_cast<int64_t>(c.launchParity) * MAXM +
                                 c.t0 + r) *
                                    (L * 2),
                            v);
                        const auto b = *reinterpret_cast<const uint4*>(&pv);
                        if ((b.x != 0) & (b.y != 0) & (b.z != 0) & (b.w != 0))
                            break;
                    } while (true);
                    row = *reinterpret_cast<const uint4*>(&pv);
                }
                *reinterpret_cast<uint4*>(
                    reinterpret_cast<uint8_t*>(&s_x(c)[r * TC::kXStride]) +
                    v * kVectorBytes) = row;
            }
        }
    }

    struct RoundCPlan {
        uint32_t own_hv;
        uint32_t non_beg;
        uint32_t per;
        bool prefetch_c;
    };

    __device__ static __forceinline__ RoundCPlan
    make_round_c_plan(const Ctx& c) {
        const uint32_t own_hv =
            static_cast<uint32_t>(c.hidden_rows / kElementsPerVector);
        const uint32_t non_beg =
            c.p.tail_runtime.non_owned_start_vector(c.grank);
        const uint32_t non_own_hv =
            c.p.tail_runtime.non_owned_vector_count(c.grank);
        const uint32_t per = own_hv + non_own_hv;
        return RoundCPlan{own_hv, non_beg, per,
                          static_cast<uint32_t>(TC::kTpg) * per <=
                              static_cast<uint32_t>(TC::kThreads)};
    }

    __device__ static __forceinline__ uint32_t
    round_c_vec(const Ctx& c, const RoundCPlan& plan, uint32_t j) {
        if (j < plan.own_hv) return c.own_beg + j;
        const uint32_t q = plan.non_beg + (j - plan.own_hv);
        return q < c.p.tail_runtime.rank_shard_start_vector
                   ? q
                   : q + c.p.tail_runtime.rank_shard_vector_count;
    }

    __device__ static __forceinline__ void decode_round_c_idx(uint32_t i,
                                                              uint32_t per,
                                                              uint32_t& tt,
                                                              uint32_t& j) {
        static_assert(TC::kTpg == 2 || TC::kTpg == 4,
                      "fast round-C index decode assumes kTpg in {2, 4}");
        tt = 0u;
        j = i;
        if constexpr (TC::kTpg == 4) {
            if (j >= 2u * per) {
                j -= 2u * per;
                tt += 2u;
            }
        }
        if (j >= per) {
            j -= per;
            tt += 1u;
        }
    }

    // Round-C input prefetch
    __device__ static __forceinline__ Vec16 prefetch_round_c(const Ctx& c) {
        Vec16 vpre;
        const RoundCPlan plan = make_round_c_plan(c);
        if (plan.prefetch_c &&
            c.tid < static_cast<uint32_t>(TC::kTpg) * plan.per) {
            uint32_t tt;
            uint32_t j;
            decode_round_c_idx(c.tid, plan.per, tt, j);
            if (c.t0 + tt < c.m) {
                ld_global_16B(vpre,
                              c.shared + static_cast<int64_t>(c.t0 + tt) *
                                             c.p.problem_size.hidden_size,
                              round_c_vec(c, plan, j));
            }
        }
        return vpre;
    }

    __device__ static __forceinline__ void gemv_output_tile(const Ctx& c,
                                                            const uint16_t* sx,
                                                            float* part_base,
                                                            int tile, int buf) {
        const P& p = c.p;
        constexpr int kLd = TC::kTailFc2Ld;
        constexpr int kWStride = TC::kStageLd + TC::kWStagePad;
        const uint8_t* w_global =
            reinterpret_cast<const uint8_t*>(p.tail_fc2_w8) +
            (row0(c) + static_cast<int64_t>(tile) * TC::kHiddenTileRows) * kLd;
        const uint8_t* s_w = s_wstage(c) + buf * TC::kStageBufBytes;
        const int grow = static_cast<int>(row0(c)) + tile * TC::kHiddenTileRows;
        const int rows = tile_rows(c, tile);
        const int H = static_cast<int>(p.problem_size.hidden_size);
        float* const part = part_base + tile * (TC::kKSplitCount * TC::kTpg *
                                                TC::kHiddenTileRows);
        const uint32_t warp = c.tid >> 5;
        const uint32_t lane = c.tid & 31;
        if constexpr (TC::kMxfp8) {
            const uint8_t* sf =
                s_sf(c) + tile * TC::kHiddenTileRows * kSfStride;
            if constexpr (TC::kStage != 0) {
                run_mma_gemv<Mxfp8, TC, TC::Lg, true, TC::Lg, L>(
                    nullptr, sf, sx, s_w, part, TC::kXStride, kWStride, warp,
                    lane, grow, rows, TC::kHiddenTileRows, H);
            } else {
                run_mma_gemv<Mxfp8, TC, TC::Lg, false, kLd, L>(
                    w_global, sf, sx, nullptr, part, TC::kXStride, 0, warp,
                    lane, grow, rows, TC::kHiddenTileRows, H);
            }
        } else {
            const float* sf = p.tail_fc2_scale;
            if constexpr (TC::kStage != 0) {
                run_mma_gemv<Fp8Block128, TC, TC::Lg, true, TC::Lg, L>(
                    nullptr, sf, sx, s_w, part, TC::kXStride, kWStride, warp,
                    lane, grow, rows, TC::kHiddenTileRows, H);
            } else {
                run_mma_gemv<Fp8Block128, TC, TC::Lg, false, kLd, L>(
                    w_global, sf, sx, nullptr, part, TC::kXStride, 0, warp,
                    lane, grow, rows, TC::kHiddenTileRows, H);
            }
        }
    }

    __device__ static __forceinline__ void round_b(const Ctx& c) {
        const uint16_t* sx = reinterpret_cast<const uint16_t*>(s_x(c));
        float* const part_base = s_part(c);
        const int num_tiles = c.num_tiles;
#pragma unroll 1
        for (int tile = 0; tile < num_tiles; ++tile) {
            const int buf = tile & 1;
            if constexpr (kStaged) {
                mbar_wait_parity(s_wbar(c) + buf,
                                 static_cast<uint32_t>(tile >> 1) & 1u);
            }
            gemv_output_tile(c, sx, part_base, tile, buf);
            if (tile + TC::kMaxStageBufs < num_tiles) {
                if constexpr (TC::kStage != 0) {
                    if (c.tid == 0u)
                        arm_block_w(c, tile + TC::kMaxStageBufs, buf);
                    WarpRole::sync_calc_threads();
                    load_block_w(c, tile + TC::kMaxStageBufs, buf);
                }
            }
        }
        WarpRole::sync_calc_threads();
        float* const col_base = s_col(c);
        constexpr int kTileElements = TC::kTpg * TC::kHiddenTileRows;
        const int n = TC::kTpg * c.padded_rows;
#pragma unroll 1
        for (int i = static_cast<int>(c.tid); i < n;
             i += static_cast<int>(TC::kThreads)) {
            const int part_index =
                (i / kTileElements) * (TC::kKSplitCount * kTileElements) +
                i % kTileElements;
            float a = 0.f;
#pragma unroll
            for (int ks = 0; ks < TC::kKSplitCount; ++ks) {
                a += part_base[part_index + ks * kTileElements];
            }
            col_base[i] = a;
        }
        WarpRole::sync_calc_threads();
    }

    // Round C: distributed combine (shard result + shared partial) + AllReduce.
    __device__ static __forceinline__ void round_c(const Ctx& c,
                                                   const Vec16& vpre) {
        const P& p = c.p;
        const uint32_t H = p.problem_size.hidden_size;
        const RoundCPlan plan = make_round_c_plan(c);
        const float* const col_base = s_col(c);
        const uint32_t total = static_cast<uint32_t>(TC::kTpg) * plan.per;
#pragma unroll 1
        for (uint32_t i = c.tid; i < total;
             i += static_cast<uint32_t>(TC::kThreads)) {
            uint32_t tt;
            uint32_t j;
            decode_round_c_idx(i, plan.per, tt, j);
            const uint32_t t = c.t0 + tt;
            if (t >= c.m) continue;
            const bool owned = j < plan.own_hv;
            const uint32_t hv = round_c_vec(c, plan, j);
            Vec16 v;
            if (plan.prefetch_c) {
                v = vpre;
            } else {
                ld_global_16B(v, c.shared + static_cast<int64_t>(t) * H, hv);
            }
            if (owned) {
                const uint32_t row =
                    j * static_cast<uint32_t>(kElementsPerVector);
                const float* col = col_base +
                                   (row / TC::kHiddenTileRows * TC::kTpg + tt) *
                                       TC::kHiddenTileRows +
                                   row % TC::kHiddenTileRows;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const auto a = cast<float2>(v[e]);
                    v[e] = cast<__nv_bfloat162>(
                        float2{a.x + col[2 * e], a.y + col[2 * e + 1]});
                }
            }
            v = push_reduce<WORLD, L, MAXM>(p, v, /*round=*/1, c.launchParity,
                                            t, static_cast<int>(H), hv);
            st_global_16B(v, p.tail_out + static_cast<int64_t>(t) * H, hv);
        }
    }

    __device__ static __forceinline__ void zero_x_padding(const Ctx& c) {
        if constexpr (kLGV > kLV) {
#pragma unroll
            for (int r = 0; r < TC::kTpg; ++r) {
                for (int v = kLV + static_cast<int>(c.tid); v < kLGV;
                     v += static_cast<int>(TC::kThreads)) {
                    *reinterpret_cast<uint4*>(
                        reinterpret_cast<uint8_t*>(&s_x(c)[r * TC::kXStride]) +
                        v * kVectorBytes) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
    }

    __device__ static __forceinline__ void run(
        const P& p, const DataType::ElementOut* shared, uint32_t cta,
        uint32_t tid, uint8_t* scratch, uint32_t launch_parity) {
        const Ctx c = make_ctx(p, shared, cta, tid, scratch, launch_parity);
        const bool active = c.t0 < c.m;
        if (active && c.num_tiles > 0) stage_weights(c);
        clear_xbuf(c);
        if (!active) return;

        zero_x_padding(c);
        if (c.grank < TC::kTpg) round_a_produce(c);
        round_a_gather(c);
        WarpRole::sync_calc_threads();
        const Vec16 vpre = prefetch_round_c(c);
        if (c.num_tiles > 0) round_b(c);
        round_c(c, vpre);
    }
};

template <int WORLD, int L, int MAXM, class TC, class P>
__device__ __forceinline__ void eb5_tail_group_body(
    const P& p, const DataType::ElementOut* shared, uint32_t cta, uint32_t tid,
    uint8_t* scratch, uint32_t launch_parity) {
    TailGroup<WORLD, L, MAXM, TC, P>::run(p, shared, cta, tid, scratch,
                                          launch_parity);
}

}  // namespace tail
}  // namespace halops::moe
