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
template <int Rows, int LeadingDim, int Padding>
constexpr int stage_smem_bytes() {
    return Rows * (LeadingDim + Padding);
}

template <class Geometry>
struct Fp8Block128 {
    using Scale = float;
    static constexpr int kTigStride = Geometry::kKSuperBlockSize / 4;
    struct alignas(kTigStride) Frag {
        uint32_t words[kTigStride / sizeof(uint32_t)];
    };
    static constexpr int kScaleBlock = Geometry::kScaleBlock;
    static constexpr int kStepsPerScale =
        kScaleBlock / Geometry::kKSuperBlockSize;
    static constexpr int kElementsPerKSplit =
        Geometry::kKTileCols / Geometry::kKSplitCount;
    static constexpr int kScaleGroupsPerKSplit =
        kElementsPerKSplit / kScaleBlock;
    static_assert(kScaleBlock == 128 && (Geometry::kKSuperBlockSize == 32 ||
                                         Geometry::kKSuperBlockSize == 64),
                  "a blockwise scale covers four 32-K or two 64-K steps");
    static_assert(kElementsPerKSplit % kScaleBlock == 0 &&
                      (kElementsPerKSplit / Geometry::kKSuperBlockSize) %
                              Geometry::kSuperBlocksPerKChunk ==
                          0,
                  "K blocks must tile into batches");

    struct State {
        const float* scale_row;
        int scale_columns;
        int first_group;
        float4 g0;
        float4 g1;
    };

    __device__ static State init(const float* scale, int row, int ks,
                                 uint32_t /*tig*/, int grow, int hidden_size,
                                 int scale_columns) {
        State s;
        const int r =
            (grow + row < hidden_size) ? (grow + row) : (hidden_size - 1);
        s.scale_row = scale + (r / kScaleBlock) * scale_columns;
        s.scale_columns = scale_columns;
        s.first_group = ks * kScaleGroupsPerKSplit;
        s.g0 = make_float4(0.f, 0.f, 0.f, 0.f);
        s.g1 = make_float4(0.f, 0.f, 0.f, 0.f);
        return s;
    }

    __device__ static int x_row(uint32_t grp, uint32_t /*tig*/) {
        return grp < static_cast<uint32_t>(Geometry::kTokensPerGroup)
                   ? static_cast<int>(grp)
                   : -1;
    }

    __device__ static void finish(float4& /*total*/) {}

    template <bool Staged>
    __device__ static Frag load_w(const uint8_t* p, int sb) {
        const auto* src = p + sb * Geometry::kKSuperBlockSize;
        if constexpr (Staged || sizeof(Frag) < kVectorBytes) {
            return *reinterpret_cast<const Frag*>(src);
        } else {
            Frag f;
            ld_global_16B(f, src, 0);
            return f;
        }
    }

    __device__ static void load_x(const uint16_t* xs, int sb, bool has_x,
                                  uint32_t (&xb)[8]) {
        uint4 xlo = make_uint4(0u, 0u, 0u, 0u);
        uint4 xhi = make_uint4(0u, 0u, 0u, 0u);
        if (has_x) {
            const auto* src = xs + sb * Geometry::kKSuperBlockSize;
            xlo = *reinterpret_cast<const uint4*>(src);
            if constexpr (Geometry::kKSuperBlockSize == 64) {
                xhi = *reinterpret_cast<const uint4*>(src + 8);
            }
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
#pragma unroll
        for (int mm = 0; mm < kTigStride / int(sizeof(uint32_t)); ++mm) {
            uint32_t a0;
            uint32_t a1;
            uint32_t a2;
            uint32_t a3;
            e4m3x4_to_f16x2x2(A.words[mm], a0, a2);
            e4m3x4_to_f16x2x2(B.words[mm], a1, a3);
            mma_f16_m16n8k16((mm & 1) ? s.g1 : s.g0, a0, a1, a2, a3, xb[2 * mm],
                             xb[2 * mm + 1]);
        }
        if ((sb + 1) % kStepsPerScale == 0) {
            const int group = s.first_group + sb / kStepsPerScale;
            const float sc =
                group < s.scale_columns ? __ldg(s.scale_row + group) : 0.f;
            total.x += sc * (s.g0.x + s.g1.x);
            total.y += sc * (s.g0.y + s.g1.y);
            total.z += sc * (s.g0.z + s.g1.z);
            total.w += sc * (s.g0.w + s.g1.w);
            s.g0 = make_float4(0.f, 0.f, 0.f, 0.f);
            s.g1 = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
};

template <class Geometry>
struct Mxfp8 {
    using Scale = uint8_t;
    static constexpr int kTigStride = Geometry::kKSuperBlockSize / 4;
    static constexpr int kGroupsPerStep = Geometry::kKSuperBlockSize / 32;
    struct alignas(kTigStride) Frag {
        uint32_t words[kTigStride / sizeof(uint32_t)];
    };
    static constexpr int kElementsPerKSplit =
        Geometry::kKTileCols / Geometry::kKSplitCount;
    static constexpr int kScaleGroupsPerKSplit = kElementsPerKSplit / 32;
    static_assert(Geometry::kTokensPerGroup * kGroupsPerStep <= 8,
                  "token and scale groups must fit the 8 mma columns");
    static_assert(kElementsPerKSplit % Geometry::kKSuperBlockSize == 0 &&
                      (kElementsPerKSplit / Geometry::kKSuperBlockSize) %
                              Geometry::kSuperBlocksPerKChunk ==
                          0,
                  "K blocks must tile into batches");

    struct State {
        const uint8_t* sfa;
        const uint8_t* sfb;
    };

    __device__ static uint32_t parity(uint32_t tig) {
        if constexpr (kGroupsPerStep == 1) return 0u;
        return (2u * tig / static_cast<uint32_t>(Geometry::kTokensPerGroup)) &
               1u;
    }

    __device__ static State init(const uint8_t* sf, int row, int ks,
                                 uint32_t tig, int /*grow*/,
                                 int /*hidden_size*/, int /*scale_columns*/) {
        const uint8_t* const a = sf + row * (Geometry::kKTileCols / 32) +
                                 ks * kScaleGroupsPerKSplit + parity(tig);
        return State{a, a + 8 * (Geometry::kKTileCols / 32)};
    }

    __device__ static int x_row(uint32_t grp, uint32_t tig) {
        if constexpr (kGroupsPerStep == 1) {
            return grp < static_cast<uint32_t>(Geometry::kTokensPerGroup)
                       ? static_cast<int>(grp)
                       : -1;
        } else {
            constexpr uint32_t kTokensPerGroup = Geometry::kTokensPerGroup;
            return grp < 2u * kTokensPerGroup &&
                           grp / kTokensPerGroup == tig / 2u
                       ? static_cast<int>(grp % kTokensPerGroup)
                       : -1;
        }
    }

    template <bool Staged>
    __device__ static Frag load_w(const uint8_t* ptr, int sb) {
        const auto* src = ptr + sb * Geometry::kKSuperBlockSize;
        if constexpr (Staged || sizeof(Frag) < kVectorBytes) {
            return *reinterpret_cast<const Frag*>(src);
        } else {
            Frag frag;
            ld_global_16B(frag, src, 0);
            return frag;
        }
    }

    __device__ static void load_x(const uint16_t* xs, int sb, bool has_x,
                                  uint32_t (&xb)[8]) {
        uint4 xlo = make_uint4(0u, 0u, 0u, 0u);
        uint4 xhi = make_uint4(0u, 0u, 0u, 0u);
        if (has_x) {
            const auto* src = xs + sb * Geometry::kKSuperBlockSize;
            xlo = *reinterpret_cast<const uint4*>(src);
            if constexpr (kGroupsPerStep == 2) {
                xhi = *reinterpret_cast<const uint4*>(src + 8);
            }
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
        return __uint_as_float(static_cast<uint32_t>(sf[kGroupsPerStep * sb])
                               << 23);
    }

    __device__ static void step(State& s, float4& total, int sb, const Frag& A,
                                const Frag& B, const uint32_t (&xb)[8]) {
        float4 g = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int mm = 0; mm < kTigStride / int(sizeof(uint32_t)); ++mm) {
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
            constexpr int kLaneXorMask = Geometry::kTokensPerGroup / 2;
            total.x += __shfl_xor_sync(0xffffffffu, total.x, kLaneXorMask);
            total.y += __shfl_xor_sync(0xffffffffu, total.y, kLaneXorMask);
            total.z += __shfl_xor_sync(0xffffffffu, total.z, kLaneXorMask);
            total.w += __shfl_xor_sync(0xffffffffu, total.w, kLaneXorMask);
        }
    }
};

template <template <class> class Recipe, class Geometry, bool Staged>
__device__ __forceinline__ void run_mma_gemv(
    const uint8_t* __restrict__ w,
    const typename Recipe<Geometry>::Scale* __restrict__ sf,
    const uint16_t* s_x, const uint8_t* s_w, float* s_part, int x_stride,
    int w_stride, uint32_t warp, uint32_t lane, int grow, int rows_in_tile,
    int part_row_stride, int hidden_size, int latent_size, int scale_columns) {
    constexpr int kElementsPerKSplit =
        Geometry::kKTileCols / Geometry::kKSplitCount;
    constexpr int kSuperBlocksPerKSplit =
        kElementsPerKSplit / Geometry::kKSuperBlockSize;
    constexpr int kChunksPerKSplit =
        kSuperBlocksPerKSplit / Geometry::kSuperBlocksPerKChunk;
    constexpr bool kMask = !Staged;
    constexpr bool kExactMmaWork =
        Geometry::kTotalMmaWorkItems % Geometry::kWarps == 0;
    static_assert(
        Geometry::kTokensPerGroup >= 1 && Geometry::kTokensPerGroup <= 8,
        "mma N <= 8");

    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3;
    const int x_row = Recipe<Geometry>::x_row(grp, tig);
    const bool has_x = x_row >= 0;
#pragma unroll
    for (int i = 0; i < Geometry::kMmaWorkItemsPerWarp; ++i) {
        const int item =
            static_cast<int>(warp) + i * static_cast<int>(Geometry::kWarps);
        if constexpr (!kExactMmaWork) {
            if (item >= Geometry::kTotalMmaWorkItems) continue;
        }
        const int tile = item % Geometry::kHiddenMmaTiles;
        const int ks = item / Geometry::kHiddenMmaTiles;
        const int row = tile * 16 + static_cast<int>(grp);
        if constexpr (!Staged) {
            if (row >= rows_in_tile) continue;
        }
        const int row_stride = Staged ? w_stride : latent_size;
        const uint8_t* wa =
            (Staged ? s_w : w) + static_cast<int64_t>(row) * row_stride +
            ks * kElementsPerKSplit + tig * Recipe<Geometry>::kTigStride;
        const uint8_t* wb = wa + static_cast<int64_t>(8) * row_stride;
        const uint16_t* xs = s_x + (has_x ? x_row : 0) * x_stride +
                             ks * kElementsPerKSplit +
                             tig * Recipe<Geometry>::kTigStride;
        float4 total = make_float4(0.f, 0.f, 0.f, 0.f);
        auto load_chunk = [&](int c,
                              typename Recipe<Geometry>::Frag(
                                  &da)[Geometry::kSuperBlocksPerKChunk],
                              typename Recipe<Geometry>::Frag(
                                  &db)[Geometry::kSuperBlocksPerKChunk]) {
#pragma unroll
            for (int k = 0; k < Geometry::kSuperBlocksPerKChunk; ++k) {
                const int sb = c * Geometry::kSuperBlocksPerKChunk + k;
                const int col =
                    ks * kElementsPerKSplit +
                    static_cast<int>(tig) * Recipe<Geometry>::kTigStride +
                    sb * Geometry::kKSuperBlockSize;
                if (kMask && col >= latent_size) {
                    da[k] = {};
                    db[k] = {};
                } else {
                    da[k] = Recipe<Geometry>::template load_w<Staged>(wa, sb);
                    db[k] = Recipe<Geometry>::template load_w<Staged>(wb, sb);
                }
            }
        };
        typename Recipe<Geometry>::Frag ca[Geometry::kSuperBlocksPerKChunk];
        typename Recipe<Geometry>::Frag cb[Geometry::kSuperBlocksPerKChunk];
        load_chunk(0, ca, cb);
        typename Recipe<Geometry>::State state = Recipe<Geometry>::init(
            sf, row, ks, tig, grow, hidden_size, scale_columns);
#pragma unroll 2
        for (int c = 0; c < kChunksPerKSplit; ++c) {
            typename Recipe<Geometry>::Frag na[Geometry::kSuperBlocksPerKChunk];
            typename Recipe<Geometry>::Frag nb[Geometry::kSuperBlocksPerKChunk];
            if (c + 1 < kChunksPerKSplit) load_chunk(c + 1, na, nb);
#pragma unroll
            for (int k = 0; k < Geometry::kSuperBlocksPerKChunk; ++k) {
                const int sb = c * Geometry::kSuperBlocksPerKChunk + k;
                uint32_t xb[8];
                Recipe<Geometry>::load_x(xs, sb, has_x, xb);
                Recipe<Geometry>::step(state, total, sb, ca[k], cb[k], xb);
            }
            if (c + 1 < kChunksPerKSplit) {
#pragma unroll
                for (int k = 0; k < Geometry::kSuperBlocksPerKChunk; ++k) {
                    ca[k] = na[k];
                    cb[k] = nb[k];
                }
            }
        }
        Recipe<Geometry>::finish(total);
        float* dst =
            s_part + ks * (Geometry::kTokensPerGroup * part_row_stride);
        const int r = tile * 16 + static_cast<int>(grp);
        if (2 * static_cast<int>(tig) < Geometry::kTokensPerGroup) {
            dst[(2 * tig) * part_row_stride + r] = total.x;
            dst[(2 * tig) * part_row_stride + r + 8] = total.z;
        }
        if (2 * static_cast<int>(tig) + 1 < Geometry::kTokensPerGroup) {
            dst[(2 * tig + 1) * part_row_stride + r] = total.y;
            dst[(2 * tig + 1) * part_row_stride + r + 8] = total.w;
        }
    }
}

template <class Geometry>
struct LatentInput {
    static constexpr int kNumVectors =
        Geometry::kKTileCols / kElementsPerVector;
    static constexpr int kVectorsPerThread =
        (kNumVectors + Geometry::kThreads - 1) / Geometry::kThreads;
    std::uint32_t token;
    Vec16 latent[kVectorsPerThread];
    Vec16 norm_weight[kVectorsPerThread];

    __device__ __forceinline__ void load_norm_weights(
        const DataType::ElementA* weights, std::uint32_t tid,
        std::uint32_t latent_vector_count) {
#pragma unroll
        for (int i = 0; i < kVectorsPerThread; ++i) {
            const std::uint32_t vec =
                tid + static_cast<std::uint32_t>(i * Geometry::kThreads);
            if (vec < latent_vector_count)
                ld_global_16B(norm_weight[i], weights, vec);
        }
    }
};

template <int TpSize, int MaxTokens, class Geometry, class P>
struct TailGroup {
    // Latent input and x-buffer geometry.
    static constexpr int kXBufferBytes = MaxTokens * Geometry::kKTileCols * 2;
    static constexpr int kXBufferVectors = kXBufferBytes / kVectorBytes;
    static constexpr int kXBufferVectorsPerCta =
        (kXBufferVectors + static_cast<int>(Geometry::kNumCtas) - 1) /
        static_cast<int>(Geometry::kNumCtas);
    static constexpr int kLatentVectorsPerThread =
        Geometry::kInputVectorsPerThread;

    // Weight staging and scale-factor geometry.
    static constexpr bool kStageSf = Geometry::kMxfp8;
    static constexpr bool kStaged = Geometry::kStage != 0 || kStageSf;
    static constexpr int kSfStride = Geometry::kKTileCols / 32;

    static_assert(TpSize == Geometry::kTpSize &&
                      Geometry::kXStride ==
                          Geometry::kKTileCols + Geometry::kXPad,
                  "tail geometry must match TpSize and the fixed K tile");
    static_assert(kElementsPerVector * sizeof(__nv_bfloat16) == sizeof(Vec16),
                  "kElementsPerVector bf16 fill exactly one 16B vector");
    static_assert(MaxTokens % Geometry::kTokensPerGroup == 0, "group tiling");
    static_assert(Geometry::kTokensPerGroup <= Geometry::kCtasPerGroup &&
                      Geometry::kTokensPerGroup <= 8,
                  "latent input needs one CTA per token; mma N = 8");
    static_assert(Geometry::kStage == 0 ||
                      (Geometry::kStage == 1 &&
                       Geometry::kSmemWStageBytes <=
                           static_cast<uint32_t>(Geometry::kMaxStageSmemBytes)),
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
        uint32_t hidden_rows;
        uint32_t padded_rows;
        uint32_t num_tiles;
        int launch_parity;
    };

    __device__ static __forceinline__ uint32_t latent_columns(const Ctx& c) {
        return c.p.problem_size.latent_size;
    }

    __device__ static __forceinline__ uint32_t hidden_columns(const Ctx& c) {
        return c.p.problem_size.hidden_size;
    }

    __device__ static __forceinline__ uint32_t
    latent_up_scale_columns(const Ctx& c) {
        return c.p.tail_runtime.latent_up_scale_columns;
    }

    __device__ static __forceinline__ uint32_t
    latent_up_sf_atom_bytes(const Ctx& c) {
        return c.p.tail_runtime.latent_up_sf_atom_bytes;
    }

    __device__ static __forceinline__ uint32_t xbuf_row_bytes(const Ctx& c) {
        return c.p.tail_runtime.xbuf_row_bytes;
    }

    __device__ static __forceinline__ uint32_t xbuf_parity_bytes(const Ctx& c) {
        return c.p.tail_runtime.xbuf_parity_bytes;
    }

    __device__ static __forceinline__ uint32_t
    xbuf_total_vectors(const Ctx& c) {
        return c.p.tail_runtime.xbuf_vector_count;
    }

    __device__ static __forceinline__ uint32_t
    xbuf_slice_vectors(const Ctx& c) {
        return c.p.tail_runtime.xbuf_vectors_per_cta;
    }

    __device__ static __forceinline__ float inverse_latent_size(const Ctx& c) {
        return c.p.tail_runtime.inverse_latent_size;
    }

    __device__ static __forceinline__ uint8_t* s_wstage(const Ctx& c) {
        return c.scratch + Geometry::kSmemWStage;
    }
    __device__ static __forceinline__ uint64_t* s_wbar(const Ctx& c) {
        return reinterpret_cast<uint64_t*>(c.scratch + Geometry::kSmemWBar);
    }
    __device__ static __forceinline__ __nv_bfloat16* s_x(const Ctx& c) {
        return reinterpret_cast<__nv_bfloat16*>(c.scratch + Geometry::kSmemX);
    }
    __device__ static __forceinline__ float* s_warp(const Ctx& c) {
        return reinterpret_cast<float*>(c.scratch + Geometry::kSmemWarp);
    }
    __device__ static __forceinline__ uint8_t* s_sf(const Ctx& c) {
        return c.scratch + Geometry::kSmemSf;
    }
    __device__ static __forceinline__ float* s_part(const Ctx& c) {
        return reinterpret_cast<float*>(c.scratch +
                                        Geometry::part_offset(c.padded_rows));
    }
    __device__ static __forceinline__ float* s_col(const Ctx& c) {
        return reinterpret_cast<float*>(c.scratch +
                                        Geometry::col_offset(c.padded_rows));
    }

    __device__ static __forceinline__ Ctx
    make_ctx(const P& p, const DataType::ElementOut* shared, uint32_t cta,
             uint32_t tid, uint8_t* scratch, uint32_t launch_parity) {
        const uint32_t grank = cta % Geometry::kCtasPerGroup;
        const uint32_t chunk = p.tail_rank * Geometry::kCtasPerGroup + grank;
        const uint32_t own_beg = p.tail_runtime.chunk_start_vector(chunk);
        const uint32_t hidden_rows = p.tail_runtime.chunk_row_count(chunk);
        const uint32_t num_tiles =
            (hidden_rows + Geometry::kHiddenTileRows - 1u) /
            Geometry::kHiddenTileRows;
        const uint32_t padded_rows = num_tiles * Geometry::kHiddenTileRows;
        return Ctx{p,
                   shared,
                   scratch,
                   p.problem_size.num_tokens,
                   cta,
                   tid,
                   grank,
                   (cta / Geometry::kCtasPerGroup) * Geometry::kTokensPerGroup,
                   own_beg,
                   hidden_rows,
                   padded_rows,
                   num_tiles,
                   static_cast<int>(launch_parity & 1u)};
    }

    __device__ static __forceinline__ int64_t row0(const Ctx& c) {
        return static_cast<int64_t>(kElementsPerVector) * c.own_beg;
    }

    __device__ static __forceinline__ uint32_t tile_rows(const Ctx& c,
                                                         uint32_t tile) {
        const uint32_t rem = c.hidden_rows - tile * Geometry::kHiddenTileRows;
        return rem < Geometry::kHiddenTileRows ? rem
                                               : Geometry::kHiddenTileRows;
    }

    __device__ static __forceinline__ bool gathers_sf(const Ctx& c) {
        return kStageSf &&
               (c.p.tail_runtime.stage_padding_vectors != 0u ||
                c.p.layouts.latent_up_scale == ScaleLayout::kSfAtom);
    }

    __device__ static __forceinline__ void arm_block_w(const Ctx& c, int tile,
                                                       int buf) {
        const int rows = tile_rows(c, tile);
        mbar_expect_tx(s_wbar(c) + buf,
                       Geometry::kStage != 0
                           ? static_cast<uint32_t>(rows) * latent_columns(c)
                           : 0u);
    }

    __device__ static __forceinline__ void arm_block(const Ctx& c, int tile,
                                                     int buf) {
        const int rows = tile_rows(c, tile);
        const bool gather_sf = tile == 0 && gathers_sf(c);
        mbar_expect_tx(s_wbar(c) + buf,
                       (Geometry::kStage != 0
                            ? static_cast<uint32_t>(rows) * latent_columns(c)
                            : 0u) +
                           (kStageSf && tile == 0 && !gather_sf
                                ? static_cast<uint32_t>(c.hidden_rows) *
                                      latent_up_scale_columns(c)
                                : 0u));
    }

    __device__ static __forceinline__ void load_block_w(const Ctx& c, int tile,
                                                        int buf) {
        if constexpr (Geometry::kStage != 0) {
            const uint32_t latent_size = latent_columns(c);
            const int rows = tile_rows(c, tile);
            const int r = static_cast<int>(c.tid & 31u) *
                              static_cast<int>(Geometry::kWarps) +
                          static_cast<int>(c.tid >> 5);
            if (r < rows) {
                const uint32_t output_row =
                    static_cast<uint32_t>(row0(c)) +
                    static_cast<uint32_t>(tile) * Geometry::kHiddenTileRows +
                    static_cast<uint32_t>(r);
                bulk_g2s(
                    s_wstage(c) + buf * Geometry::kStageBufferBytes +
                        r * (Geometry::kStageLd + Geometry::kWStagePad),
                    reinterpret_cast<const uint8_t*>(c.p.latent_up_weight) +
                        static_cast<uint64_t>(output_row) * latent_size,
                    latent_size, s_wbar(c) + buf);
            }
        }
    }

    __device__ static __forceinline__ void load_sf(const Ctx& c) {
        if constexpr (!kStageSf) return;
        uint8_t* const sf_dst = s_sf(c);
        if (gathers_sf(c)) {
            const uint32_t scale_columns = latent_up_scale_columns(c);
            const uint32_t atom_bytes = latent_up_sf_atom_bytes(c);
            const auto* sf =
                reinterpret_cast<const uint8_t*>(c.p.latent_up_weight_scale);
            const bool atom =
                c.p.layouts.latent_up_scale == ScaleLayout::kSfAtom;
#pragma unroll 1
            for (uint32_t i = c.tid; i < c.hidden_rows * kSfStride;
                 i += Geometry::kThreads) {
                const uint32_t r = i / kSfStride;
                const uint32_t row =
                    static_cast<uint32_t>(row0(c)) + static_cast<uint32_t>(r);
                const uint32_t g = i % kSfStride;
                std::uint8_t s = 0;
                if (g < scale_columns) {
                    s = atom
                            ? sf[static_cast<uint64_t>(row / 128) * atom_bytes +
                                 sf_atom_offset(
                                     static_cast<uint32_t>(row % 128),
                                     static_cast<uint32_t>(g))]
                            : sf[static_cast<uint64_t>(row) * scale_columns +
                                 g];
                }
                sf_dst[i] = s;
            }
        } else if (c.tid == 0u) {
            bulk_g2s(sf_dst,
                     c.p.latent_up_weight_scale +
                         row0(c) * latent_up_scale_columns(c),
                     static_cast<uint32_t>(c.hidden_rows) *
                         latent_up_scale_columns(c),
                     s_wbar(c));
        }
    }

    __device__ static __forceinline__ void zero_stage_padding(const Ctx& c) {
        if constexpr (Geometry::kStage != 0) {
            const uint32_t padding_vectors =
                c.p.tail_runtime.stage_padding_vectors;
            if (padding_vectors == 0u) return;
            constexpr int kRowStride =
                Geometry::kStageLd + Geometry::kWStagePad;
            const int stage_buffers = c.num_tiles < Geometry::kMaxStageBuffers
                                          ? c.num_tiles
                                          : Geometry::kMaxStageBuffers;
            const uint32_t lane_index = c.tid & 31u;
            const uint32_t warp_index = c.tid >> 5;
            for (int buf = 0; buf < stage_buffers; ++buf) {
#pragma unroll
                for (uint32_t row = lane_index; row < Geometry::kHiddenTileRows;
                     row += WarpRole::kThreadsPerWarp) {
                    for (uint32_t vector_index = warp_index;
                         vector_index < padding_vectors;
                         vector_index += Geometry::kWarps) {
                        *reinterpret_cast<uint4*>(
                            s_wstage(c) + buf * Geometry::kStageBufferBytes +
                            row * kRowStride + c.p.problem_size.latent_size +
                            vector_index * kVectorBytes) =
                            make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
        }
    }

    __device__ static __forceinline__ void stage_weights(const Ctx& c) {
        if constexpr (kStaged) {
            const uint32_t stage_buffers =
                c.num_tiles < Geometry::kMaxStageBuffers
                    ? static_cast<uint32_t>(c.num_tiles)
                    : static_cast<uint32_t>(Geometry::kMaxStageBuffers);
            if (c.tid < stage_buffers) {
                mbar_init_1(s_wbar(c) + c.tid);
                arm_block(c, static_cast<int>(c.tid), static_cast<int>(c.tid));
            }
            zero_stage_padding(c);
            WarpRole::sync_calc_threads();
            load_block_w(c, 0, 0);
            load_sf(c);
#pragma unroll
            for (uint32_t buf = 1; buf < Geometry::kMaxStageBuffers; ++buf) {
                if (buf < stage_buffers) load_block_w(c, buf, buf);
            }
            if (kStageSf && gathers_sf(c)) WarpRole::sync_calc_threads();
        }
    }

    __device__ static __forceinline__ void clear_xbuf(const Ctx& c) {
        Vec16 z;
        z.fill(__nv_bfloat162{get_pos_zero<__nv_bfloat16>(),
                              get_pos_zero<__nv_bfloat16>()});
#pragma unroll
        for (int i = 0; i < (kXBufferVectorsPerCta +
                             static_cast<int>(Geometry::kThreads) - 1) /
                                static_cast<int>(Geometry::kThreads);
             ++i) {
            const uint32_t vector_index =
                c.tid + static_cast<uint32_t>(i) * Geometry::kThreads;
            const uint32_t idx = c.cta * kXBufferVectorsPerCta + vector_index;
            if (vector_index < kXBufferVectorsPerCta &&
                idx < xbuf_total_vectors(c))
                st_global_16B(z,
                              c.p.tail_runtime.xbuf +
                                  static_cast<uint32_t>(c.launch_parity ^ 1) *
                                      xbuf_parity_bytes(c),
                              idx);
        }
    }

    template <class Input>
    __device__ static __forceinline__ void normalize_and_publish(
        const P& p, const Input& input, uint32_t tid, uint8_t* scratch,
        uint32_t launch_parity) {
        float sq = 0.f;
#pragma unroll
        for (int i = 0; i < Input::kVectorsPerThread; ++i) {
            const uint32_t vec =
                tid + static_cast<uint32_t>(i * Geometry::kThreads);
            if (vec >= p.tail_runtime.latent_vector_count) continue;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const auto value = cast<float2>(input.latent[i][j]);
                sq += value.x * value.x + value.y * value.y;
            }
        }
        sq = warp_reduce_sum(sq);
        auto* const warp_sums =
            reinterpret_cast<float*>(scratch + Geometry::kSmemWarp);
        if ((tid & 31u) == 0u) warp_sums[tid >> 5] = sq;
        WarpRole::sync_calc_threads();

        float total = 0.f;
#pragma unroll
        for (int warp = 0; warp < Geometry::kWarps; ++warp)
            total += warp_sums[warp];
        const float inv =
            rsqrtf(total * p.tail_runtime.inverse_latent_size + p.tail_eps);

        uint8_t* const xbuf = p.tail_runtime.xbuf +
                              static_cast<uint64_t>(launch_parity & 1u) *
                                  p.tail_runtime.xbuf_parity_bytes +
                              input.token * p.tail_runtime.xbuf_row_bytes;
#pragma unroll
        for (int i = 0; i < Input::kVectorsPerThread; ++i) {
            const uint32_t vec =
                tid + static_cast<uint32_t>(i * Geometry::kThreads);
            if (vec >= p.tail_runtime.latent_vector_count) continue;
            Vec16 normed;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const auto value = cast<float2>(input.latent[i][j]);
                const auto weight = cast<float2>(input.norm_weight[i][j]);
                normed[j] = cast<__nv_bfloat162>(
                    float2{value.x * inv * weight.x, value.y * inv * weight.y});
            }
            uint4 half_values;
            uint32_t* words = reinterpret_cast<uint32_t*>(&half_values);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const auto value = cast<float2>(normed[j]);
                const __half2 half = __floats2half2_rn(value.x, value.y);
                words[j] = *reinterpret_cast<const uint32_t*>(&half);
            }
            Vec16 published = *reinterpret_cast<const Vec16*>(&half_values);
            sanitize(published);
            st_relaxed_gpu_16B(published, xbuf, vec);
        }
    }

    __device__ static __forceinline__ void gather_latent_group(const Ctx& c) {
        static_assert(Geometry::kWarps % Geometry::kTokensPerGroup == 0);
        constexpr uint32_t kThreadsPerRow =
            Geometry::kThreads / Geometry::kTokensPerGroup;
        constexpr uint32_t kVectors =
            kLatentVectorsPerThread * Geometry::kTokensPerGroup;
        const uint32_t row = c.tid / kThreadsPerRow;
        const uint32_t token = c.t0 + row;
        const uint32_t first = c.tid % kThreadsPerRow;
        uint4 values[kVectors]{};
        if (token < c.m) {
            const uint8_t* const xbuf = c.p.tail_runtime.xbuf +
                                        c.launch_parity * xbuf_parity_bytes(c) +
                                        token * xbuf_row_bytes(c);
            bool waiting;
            do {
                waiting = false;
#pragma unroll
                for (uint32_t index = 0; index < kVectors; ++index) {
                    const uint32_t vector = first + index * kThreadsPerRow;
                    if (vector < c.p.tail_runtime.latent_vector_count)
                        ld_relaxed_gpu_16B(values[index], xbuf, vector);
                }
#pragma unroll
                for (uint32_t index = 0; index < kVectors; ++index) {
                    const uint32_t vector = first + index * kThreadsPerRow;
                    const uint4 data = values[index];
                    if (vector < c.p.tail_runtime.latent_vector_count)
                        waiting |= (data.x == 0) | (data.y == 0) |
                                   (data.z == 0) | (data.w == 0);
                }
            } while (waiting);
        }
        auto* dst = reinterpret_cast<uint4*>(s_x(c) + row * Geometry::kXStride);
#pragma unroll
        for (uint32_t index = 0; index < kVectors; ++index) {
            dst[first + index * kThreadsPerRow] = values[index];
        }
    }

    struct OutputPlan {
        uint32_t own_hv;
        uint32_t non_beg;
        uint32_t per;
        bool prefetch_shared;
    };

    __device__ static __forceinline__ OutputPlan
    make_output_plan(const Ctx& c) {
        const uint32_t own_hv =
            static_cast<uint32_t>(c.hidden_rows / kElementsPerVector);
        const uint32_t non_beg =
            c.p.tail_runtime.non_owned_start_vector(c.grank);
        const uint32_t non_own_hv =
            c.p.tail_runtime.non_owned_vector_count(c.grank);
        const uint32_t per = own_hv + non_own_hv;
        return OutputPlan{
            own_hv, non_beg, per,
            static_cast<uint32_t>(Geometry::kTokensPerGroup) * per <=
                static_cast<uint32_t>(Geometry::kThreads)};
    }

    __device__ static __forceinline__ uint32_t
    output_vec(const Ctx& c, const OutputPlan& plan, uint32_t j) {
        if (j < plan.own_hv) return c.own_beg + j;
        const uint32_t q = plan.non_beg + (j - plan.own_hv);
        const uint32_t shard_vectors = c.p.tail_runtime.rank_shard_vector_count;
        const uint32_t shard_start = c.p.tail_runtime.rank_shard_start_vector;
        return q < shard_start ? q : q + shard_vectors;
    }

    __device__ static __forceinline__ void decode_output_idx(uint32_t i,
                                                             uint32_t per,
                                                             uint32_t& tt,
                                                             uint32_t& j) {
        tt = i / per;
        j = i - tt * per;
    }

    // Prefetch the shared output.
    __device__ static __forceinline__ Vec16 prefetch_shared(const Ctx& c) {
        Vec16 vpre;
        const OutputPlan plan = make_output_plan(c);
        if (plan.prefetch_shared &&
            c.tid <
                static_cast<uint32_t>(Geometry::kTokensPerGroup) * plan.per) {
            uint32_t tt;
            uint32_t j;
            decode_output_idx(c.tid, plan.per, tt, j);
            if (c.t0 + tt < c.m) {
                ld_global_16B(vpre,
                              c.shared + static_cast<int64_t>(c.t0 + tt) *
                                             hidden_columns(c),
                              output_vec(c, plan, j));
            }
        }
        return vpre;
    }

    __device__ static __forceinline__ void gemv_output_tile(const Ctx& c,
                                                            const uint16_t* sx,
                                                            float* part_base,
                                                            int tile, int buf) {
        const P& p = c.p;
        const int latent_size = static_cast<int>(latent_columns(c));
        const int scale_columns = static_cast<int>(latent_up_scale_columns(c));
        constexpr int kWStride = Geometry::kStageLd + Geometry::kWStagePad;
        const uint8_t* w_global =
            reinterpret_cast<const uint8_t*>(p.latent_up_weight) +
            (row0(c) + static_cast<int64_t>(tile) * Geometry::kHiddenTileRows) *
                latent_size;
        const uint8_t* s_w = s_wstage(c) + buf * Geometry::kStageBufferBytes;
        const int grow =
            static_cast<int>(row0(c)) + tile * Geometry::kHiddenTileRows;
        const int rows = tile_rows(c, tile);
        const int H = static_cast<int>(hidden_columns(c));
        float* const part = part_base + tile * (Geometry::kKSplitCount *
                                                Geometry::kTokensPerGroup *
                                                Geometry::kHiddenTileRows);
        const uint32_t warp = c.tid >> 5;
        const uint32_t lane = c.tid & 31;
        if constexpr (Geometry::kMxfp8) {
            const uint8_t* sf =
                s_sf(c) + tile * Geometry::kHiddenTileRows * kSfStride;
            if constexpr (Geometry::kStage != 0) {
                run_mma_gemv<Mxfp8, Geometry, true>(
                    nullptr, sf, sx, s_w, part, Geometry::kXStride, kWStride,
                    warp, lane, grow, rows, Geometry::kHiddenTileRows, H,
                    latent_size, scale_columns);
            } else {
                run_mma_gemv<Mxfp8, Geometry, false>(
                    w_global, sf, sx, nullptr, part, Geometry::kXStride, 0,
                    warp, lane, grow, rows, Geometry::kHiddenTileRows, H,
                    latent_size, scale_columns);
            }
        } else {
            const float* sf = p.latent_up_weight_scale;
            if constexpr (Geometry::kStage != 0) {
                run_mma_gemv<Fp8Block128, Geometry, true>(
                    nullptr, sf, sx, s_w, part, Geometry::kXStride, kWStride,
                    warp, lane, grow, rows, Geometry::kHiddenTileRows, H,
                    latent_size, scale_columns);
            } else {
                run_mma_gemv<Fp8Block128, Geometry, false>(
                    w_global, sf, sx, nullptr, part, Geometry::kXStride, 0,
                    warp, lane, grow, rows, Geometry::kHiddenTileRows, H,
                    latent_size, scale_columns);
            }
        }
    }

    __device__ static __forceinline__ void latent_up_gemv(const Ctx& c) {
        const uint16_t* sx = reinterpret_cast<const uint16_t*>(s_x(c));
        float* const part_base = s_part(c);
        const uint32_t num_tiles = c.num_tiles;
#pragma unroll 1
        for (uint32_t tile = 0; tile < num_tiles; ++tile) {
            const uint32_t buf = tile % Geometry::kMaxStageBuffers;
            if constexpr (kStaged) {
                mbar_wait_parity(s_wbar(c) + buf,
                                 (tile / Geometry::kMaxStageBuffers) & 1u);
            }
            gemv_output_tile(c, sx, part_base, tile, buf);
            if (tile + Geometry::kMaxStageBuffers < num_tiles) {
                if constexpr (Geometry::kStage != 0) {
                    if (c.tid == 0u)
                        arm_block_w(c, tile + Geometry::kMaxStageBuffers, buf);
                    WarpRole::sync_calc_threads();
                    load_block_w(c, tile + Geometry::kMaxStageBuffers, buf);
                }
            }
        }
        WarpRole::sync_calc_threads();
    }

    __device__ static __forceinline__ void reduce_columns(const Ctx& c) {
        const auto* part_base = s_part(c);
        float* const col_base = s_col(c);
        constexpr uint32_t kTileElements =
            Geometry::kTokensPerGroup * Geometry::kHiddenTileRows;
        const uint32_t n = Geometry::kTokensPerGroup * c.padded_rows;
#pragma unroll 1
        for (uint32_t i = c.tid; i < n; i += Geometry::kThreads) {
            const uint32_t part_index =
                (i / kTileElements) * (Geometry::kKSplitCount * kTileElements) +
                i % kTileElements;
            float a = 0.f;
#pragma unroll
            for (int ks = 0; ks < Geometry::kKSplitCount; ++ks) {
                a += part_base[part_index + ks * kTileElements];
            }
            col_base[i] = a;
        }
        WarpRole::sync_calc_threads();
    }

    // TP1 reduces K splits directly into BF16 output pairs.
    struct LocalOutput {
        static constexpr uint32_t kRowPairs = Geometry::kHiddenTileRows / 2;
        static constexpr uint32_t kTilePairs =
            Geometry::kTokensPerGroup * kRowPairs;

        __device__ static __forceinline__ bool address(const Ctx& c, uint32_t i,
                                                       uint32_t& offset) {
            static_assert(Geometry::kHiddenTileRows ==
                          Geometry::Chunks::kChunkRowGran);
            const uint32_t token =
                c.t0 + i / kRowPairs % Geometry::kTokensPerGroup;
            const uint32_t tile = i / kTilePairs;
            offset = token * (hidden_columns(c) / 2u) + row0(c) / 2u +
                     tile * kRowPairs + i % kRowPairs;
            return token < c.m && tile < c.num_tiles;
        }

        __device__ static __forceinline__ __nv_bfloat162
        prefetch(const Ctx& c) {
            uint32_t offset;
            if (!address(c, c.tid, offset)) return {};
            return reinterpret_cast<const __nv_bfloat162*>(c.shared)[offset];
        }

        __device__ static __forceinline__ void combine(const Ctx& c,
                                                       __nv_bfloat162 vpre) {
            const auto* partial = reinterpret_cast<const float2*>(s_part(c));
            const auto* shared =
                reinterpret_cast<const __nv_bfloat162*>(c.shared);
            auto* out = reinterpret_cast<__nv_bfloat162*>(c.p.tail_out);
#pragma unroll 1
            for (uint32_t i = c.tid; i < c.num_tiles * kTilePairs;
                 i += Geometry::kThreads) {
                uint32_t offset;
                if (!address(c, i, offset)) continue;
                auto v = vpre;
                if (i != c.tid) v = shared[offset];
                const uint32_t base =
                    i / kTilePairs * (Geometry::kKSplitCount * kTilePairs) +
                    i % kTilePairs;
                float2 sum{};
#pragma unroll
                for (int ks = 0; ks < Geometry::kKSplitCount; ++ks) {
                    const auto z = partial[base + ks * kTilePairs];
                    sum.x += z.x;
                    sum.y += z.y;
                }
                const auto x = cast<float2>(v);
                const auto combined =
                    cast<__nv_bfloat162>(float2{x.x + sum.x, x.y + sum.y});
                // Keep the all-reduce identity's +0.0 behavior without
                // publishing and polling the single-rank mailbox.
                const auto y = cast<float2>(combined);
                out[offset] =
                    cast<__nv_bfloat162>(float2{0.f + y.x, 0.f + y.y});
            }
        }
    };

    // Combine latent_up results with shared output and AllReduce.
    __device__ static __forceinline__ void combine_allreduce(
        const Ctx& c, const Vec16& vpre) {
        const P& p = c.p;
        const uint32_t H = hidden_columns(c);
        const OutputPlan plan = make_output_plan(c);
        const float* const col_base = s_col(c);
        const uint32_t total =
            static_cast<uint32_t>(Geometry::kTokensPerGroup) * plan.per;
#pragma unroll 1
        for (uint32_t i = c.tid; i < total;
             i += static_cast<uint32_t>(Geometry::kThreads)) {
            uint32_t tt;
            uint32_t j;
            decode_output_idx(i, plan.per, tt, j);
            const uint32_t t = c.t0 + tt;
            if (t >= c.m) continue;
            const bool owned = j < plan.own_hv;
            const uint32_t hv = output_vec(c, plan, j);
            Vec16 v;
            if (plan.prefetch_shared) {
                v = vpre;
            } else {
                ld_global_16B(v, c.shared + static_cast<int64_t>(t) * H, hv);
            }
            if (owned) {
                const uint32_t row =
                    j * static_cast<uint32_t>(kElementsPerVector);
                const float* col = col_base +
                                   (row / Geometry::kHiddenTileRows *
                                        Geometry::kTokensPerGroup +
                                    tt) *
                                       Geometry::kHiddenTileRows +
                                   row % Geometry::kHiddenTileRows;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const auto a = cast<float2>(v[e]);
                    v[e] = cast<__nv_bfloat162>(
                        float2{a.x + col[2 * e], a.y + col[2 * e + 1]});
                }
            }
            v = OneShotAllReduce<Geometry>::push_reduce(
                p, v, Reduction::kOutput, c.launch_parity, t, H, hv);
            st_global_16B(v, p.tail_out + static_cast<int64_t>(t) * H, hv);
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

        const auto vpre = [&]() {
            if constexpr (TpSize == 1) {
                return LocalOutput::prefetch(c);
            } else {
                return prefetch_shared(c);
            }
        }();
        gather_latent_group(c);
        WarpRole::sync_calc_threads();
        if (c.num_tiles > 0) latent_up_gemv(c);
        if constexpr (TpSize == 1) {
            LocalOutput::combine(c, vpre);
        } else {
            if (c.num_tiles > 0) reduce_columns(c);
            combine_allreduce(c, vpre);
        }
    }
};

}  // namespace halops::moe
