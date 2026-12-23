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

template <class Geometry>
__device__ __forceinline__ void load_x(const uint16_t* xs, int sb, bool has_x,
                                       uint32_t (&xb)[8]) {
    uint4 xlo{};
    uint4 xhi{};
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

template <class Geometry, int PaddedLatentSize>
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
        PaddedLatentSize / Geometry::kKSplitCount;
    static constexpr int kScaleGroupsPerKSplit =
        kElementsPerKSplit / kScaleBlock;
    static_assert(kScaleBlock == 128 && (Geometry::kKSuperBlockSize == 32 ||
                                         Geometry::kKSuperBlockSize == 64),
                  "a 128-K scale group uses four 32-K or two 64-K steps");
    static_assert(kElementsPerKSplit % kScaleBlock == 0 &&
                      (kElementsPerKSplit / Geometry::kKSuperBlockSize) %
                              Geometry::kSuperBlocksPerKChunk ==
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
        s.scale_row =
            scale + ((grow + row) / kScaleBlock) * Geometry::kScaleCols;
        s.first_group = ks * kScaleGroupsPerKSplit;
        s.g0 = make_float4(0.f, 0.f, 0.f, 0.f);
        s.g1 = make_float4(0.f, 0.f, 0.f, 0.f);
        return s;
    }

    __device__ static int x_row(uint32_t grp, uint32_t /*tig*/) {
        return grp < uint32_t(Geometry::kTokensPerGroup) ? int(grp) : -1;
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
            const float sc = (PaddedLatentSize == Geometry::kLatentSize ||
                              group < Geometry::kScaleCols)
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

template <class Geometry, int PaddedLatentSize>
struct Mxfp8 {
    using Scale = uint8_t;
    static constexpr int kTigStride = Geometry::kKSuperBlockSize / 4;
    static constexpr int kGroupsPerStep = Geometry::kKSuperBlockSize / 32;
    struct alignas(kTigStride) Frag {
        uint32_t words[kTigStride / sizeof(uint32_t)];
    };
    static constexpr int kElementsPerKSplit =
        PaddedLatentSize / Geometry::kKSplitCount;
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
        if constexpr (kGroupsPerStep == 1) return 0;
        return (2u * tig / uint32_t(Geometry::kTokensPerGroup)) & 1u;
    }

    __device__ static State init(const uint8_t* sf, int row, int ks,
                                 uint32_t tig, int /*grow*/) {
        const uint8_t* const a = sf + row * (PaddedLatentSize / 32) +
                                 ks * kScaleGroupsPerKSplit + parity(tig);
        return State{a, a + 8 * (PaddedLatentSize / 32)};
    }

    __device__ static int x_row(uint32_t grp, uint32_t tig) {
        constexpr uint32_t kTokensPerGroup = Geometry::kTokensPerGroup;
        if constexpr (kGroupsPerStep == 1)
            return grp < kTokensPerGroup ? int(grp) : -1;
        return grp < 2u * kTokensPerGroup && grp / kTokensPerGroup == tig / 2u
                   ? int(grp % kTokensPerGroup)
                   : -1;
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

    __device__ static float scale_of(const uint8_t* sf, int sb) {
        return __uint_as_float(uint32_t(sf[kGroupsPerStep * sb]) << 23);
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

template <class Geometry, int PaddedLatentSize>
struct Bf16 {
    using Scale = void;
    struct Frag {
        uint4 lo;
        uint4 hi;
    };
    static constexpr int kTigStride = 16;
    static_assert(Geometry::kKSuperBlockSize == 4 * kTigStride);

    struct State {};

    __device__ static State init(const void*, int, int, uint32_t, int) {
        return {};
    }

    __device__ static int x_row(uint32_t grp, uint32_t /*tig*/) {
        return grp < uint32_t(Geometry::kTokensPerGroup) ? int(grp) : -1;
    }

    template <bool Staged>
    __device__ static Frag load_w(const uint8_t* ptr, int sb) {
        const uint8_t* src =
            ptr + sb * Geometry::kKSuperBlockSize * Geometry::kElementBytes;
        if constexpr (Staged) {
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

template <template <class, int> class Recipe, class Geometry,
          int PaddedLatentSize, bool Staged = false,
          int WeightLd = PaddedLatentSize, int LatentSize = PaddedLatentSize>
__device__ __forceinline__ void run_mma_gemv(
    const uint8_t* __restrict__ w,
    const typename Recipe<Geometry, PaddedLatentSize>::Scale* __restrict__ sf,
    const uint16_t* s_x, const uint8_t* s_w, float* s_part, int x_stride,
    int w_stride, uint32_t warp, uint32_t lane, int grow) {
    constexpr int kElementsPerKSplit =
        PaddedLatentSize / Geometry::kKSplitCount;
    constexpr int kSuperBlocksPerKSplit =
        kElementsPerKSplit / Geometry::kKSuperBlockSize;
    constexpr int kChunksPerKSplit =
        kSuperBlocksPerKSplit / Geometry::kSuperBlocksPerKChunk;
    constexpr int kMmaTokens = 8;
    constexpr int kTokenTiles =
        (Geometry::kTokensPerGroup + kMmaTokens - 1) / kMmaTokens;
    static_assert(kTokenTiles == 1 || Geometry::kNoQuant,
                  "only BF16 can reuse weights across token tiles");
    constexpr bool kMask = !Staged && LatentSize < PaddedLatentSize;
    constexpr bool kExactMmaWork =
        Geometry::kTotalMmaWorkItems % Geometry::kWarps == 0;

    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3;
    const int x_row = Recipe<Geometry, PaddedLatentSize>::x_row(grp, tig);
    const bool has_x = x_row >= 0;
#pragma unroll
    for (int i = 0; i < Geometry::kMmaWorkItemsPerWarp; ++i) {
        const int item = int(warp) + i * int(Geometry::kWarps);
        if constexpr (!kExactMmaWork) {
            if (item >= Geometry::kTotalMmaWorkItems) continue;
        }
        const int tile = item % Geometry::kHiddenMmaTiles;
        const int ks = item / Geometry::kHiddenMmaTiles;
        const int row = tile * 16 + int(grp);
        const int row_stride = Staged ? w_stride : WeightLd;
        const int col0 =
            ks * kElementsPerKSplit +
            int(tig) * Recipe<Geometry, PaddedLatentSize>::kTigStride;
        const uint8_t* wa =
            (Staged ? s_w : w) +
            (int64_t(row) * row_stride + col0) * Geometry::kElementBytes;
        const uint8_t* wb =
            wa + int64_t(8) * row_stride * Geometry::kElementBytes;
        const uint16_t* xs = s_x + (has_x ? x_row : 0) * x_stride + col0;
        float4 totals[kTokenTiles] = {};
        auto load_chunk = [&](int c,
                              typename Recipe<Geometry, PaddedLatentSize>::Frag(
                                  &da)[Geometry::kSuperBlocksPerKChunk],
                              typename Recipe<Geometry, PaddedLatentSize>::Frag(
                                  &db)[Geometry::kSuperBlocksPerKChunk]) {
#pragma unroll
            for (int k = 0; k < Geometry::kSuperBlocksPerKChunk; ++k) {
                const int sb = c * Geometry::kSuperBlocksPerKChunk + k;
                const int col = col0 + sb * Geometry::kKSuperBlockSize;
                if (kMask && col >= LatentSize) {
                    da[k] = {};
                    db[k] = {};
                } else {
                    da[k] =
                        Recipe<Geometry,
                               PaddedLatentSize>::template load_w<Staged>(wa,
                                                                          sb);
                    db[k] =
                        Recipe<Geometry,
                               PaddedLatentSize>::template load_w<Staged>(wb,
                                                                          sb);
                }
            }
        };
        typename Recipe<Geometry, PaddedLatentSize>::Frag
            ca[Geometry::kSuperBlocksPerKChunk];
        typename Recipe<Geometry, PaddedLatentSize>::Frag
            cb[Geometry::kSuperBlocksPerKChunk];
        load_chunk(0, ca, cb);
        typename Recipe<Geometry, PaddedLatentSize>::State state =
            Recipe<Geometry, PaddedLatentSize>::init(sf, row, ks, tig, grow);
#pragma unroll 2
        for (int c = 0; c < kChunksPerKSplit; ++c) {
            typename Recipe<Geometry, PaddedLatentSize>::Frag
                na[Geometry::kSuperBlocksPerKChunk];
            typename Recipe<Geometry, PaddedLatentSize>::Frag
                nb[Geometry::kSuperBlocksPerKChunk];
            if (c + 1 < kChunksPerKSplit) load_chunk(c + 1, na, nb);
#pragma unroll
            for (int k = 0; k < Geometry::kSuperBlocksPerKChunk; ++k) {
                const int sb = c * Geometry::kSuperBlocksPerKChunk + k;
                // Both BF16 token tiles use the same weight registers.
#pragma unroll
                for (int t = 0; t < kTokenTiles; ++t) {
                    uint32_t xb[8];
                    load_x<Geometry>(xs + t * kMmaTokens * x_stride, sb, has_x,
                                     xb);
                    Recipe<Geometry, PaddedLatentSize>::step(
                        state, totals[t], sb, ca[k], cb[k], xb);
                }
            }
            if (c + 1 < kChunksPerKSplit) {
#pragma unroll
                for (int k = 0; k < Geometry::kSuperBlocksPerKChunk; ++k) {
                    ca[k] = na[k];
                    cb[k] = nb[k];
                }
            }
        }
        float* dst =
            s_part + ks * (Geometry::kTokensPerGroup * Geometry::kHiddenRows);
        const int r = tile * 16 + int(grp);
#pragma unroll
        for (int t = 0; t < kTokenTiles; ++t) {
            auto& total = totals[t];
            Recipe<Geometry, PaddedLatentSize>::finish(total);
            const int token = t * kMmaTokens + 2 * int(tig);
            if (token < Geometry::kTokensPerGroup) {
                dst[token * Geometry::kHiddenRows + r] = total.x;
                dst[token * Geometry::kHiddenRows + r + 8] = total.z;
            }
            if (token + 1 < Geometry::kTokensPerGroup) {
                dst[(token + 1) * Geometry::kHiddenRows + r] = total.y;
                dst[(token + 1) * Geometry::kHiddenRows + r + 8] = total.w;
            }
        }
    }
}

// Per-thread RMSNorm inputs, from either local combine or latent AllReduce.
template <class Geometry>
struct LatentInput {
    static constexpr int kNumVectors =
        Geometry::kLatentSize / kElementsPerVector;
    static constexpr int kVectorsPerThread =
        (kNumVectors + Geometry::kThreads - 1) / Geometry::kThreads;
    uint32_t token;
    Vec16 latent[kVectorsPerThread];
    Vec16 norm_weight[kVectorsPerThread];

    __device__ __forceinline__ void load_norm_weights(
        const DataType::ElementA* weights, uint32_t tid) {
#pragma unroll
        for (int i = 0; i < kVectorsPerThread; ++i) {
            const int v = int(tid) + i * Geometry::kThreads;
            if (v < kNumVectors) ld_global_16B(norm_weight[i], weights, v);
        }
    }
};

template <int TpSize, int LatentSize, int HiddenSize, int MaxTokens,
          class Geometry, class P>
struct TailGroup {
    // Round-A latent input and x-buffer geometry.
    using Input = LatentInput<Geometry>;
    static constexpr int kPaddedLatentVectors =
        Geometry::kPaddedLatentSize / int(kElementsPerVector);
    static constexpr int kXBufferBytes = MaxTokens * LatentSize * 2;
    static constexpr int kXBufferVectors = kXBufferBytes / kVectorBytes;
    static constexpr int kXBufferVectorsPerCta =
        (kXBufferVectors + int(Geometry::kNumCtas) - 1) /
        int(Geometry::kNumCtas);
    static constexpr int kLatentVectors = Input::kNumVectors;
    static constexpr int kLatentVectorsPerThread = Input::kVectorsPerThread;

    // Round-B weight staging and scale-factor geometry.
    static constexpr bool kStageSf = Geometry::kMxfp8;
    static constexpr bool kStaged = Geometry::kStage != 0 || kStageSf;
    static constexpr int kSfStride = Geometry::kPaddedLatentSize / 32;

    // Round-C output prefetch geometry.
    static constexpr int kOutputVectorsPerToken =
        Geometry::kOwnedOutputVectors + Geometry::kNonOwnedOutputVectors;
    static constexpr bool kPrefetchShared =
        Geometry::kTokensPerGroup * kOutputVectorsPerToken <=
        int(Geometry::kThreads);

    static_assert(
        TpSize == Geometry::kTpSize && LatentSize == Geometry::kLatentSize &&
            HiddenSize == Geometry::kHiddenSize &&
            Geometry::kXStride == Geometry::kPaddedLatentSize + Geometry::kXPad,
        "geometry must match the TP size, latent size, and hidden size");
    static_assert(kElementsPerVector * sizeof(__nv_bfloat16) == sizeof(Vec16),
                  "kElementsPerVector bf16 fill exactly one 16B vector");
    static_assert(MaxTokens % Geometry::kTokensPerGroup == 0, "group tiling");
    static_assert(Geometry::kTokensPerGroup <= Geometry::kCtasPerGroup,
                  "latent normalization needs one CTA per token");
    static_assert(Geometry::kTokensPerGroup <= 8 ||
                      (Geometry::kNoQuant && Geometry::kTokensPerGroup == 16),
                  "only BF16 supports two 8-token MMA passes");
    static_assert(Geometry::kStage == 0 ||
                      (Geometry::kStage == 1 &&
                       Geometry::kSmemWStageBytes <=
                           uint32_t(Geometry::kMaxStageSmemBytes)),
                  "weight staging: the buffers must fit in shared memory");

    struct Ctx {
        const P& p;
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
        int launch_parity;
    };

    __device__ static __forceinline__ Ctx make_ctx(const P& p, uint32_t cta,
                                                   uint32_t tid,
                                                   uint8_t* scratch,
                                                   uint32_t launch_parity) {
        const int rank = int(p.tail_rank);
        const int grank = int(cta % Geometry::kCtasPerGroup);
        const int chunk = rank * Geometry::kCtasPerGroup + grank;
        return Ctx{p,
                   p.shared_out,
                   p.tail_uc_base[p.tail_rank] + Geometry::kSlotRegionBytes,
                   scratch + Geometry::kSmemWStage,
                   reinterpret_cast<uint64_t*>(scratch + Geometry::kSmemWBar),
                   scratch + Geometry::kSmemSf,
                   reinterpret_cast<__nv_bfloat16*>(scratch + Geometry::kSmemX),
                   reinterpret_cast<float*>(scratch + Geometry::kSmemWarp),
                   reinterpret_cast<float*>(scratch + Geometry::kSmemPart),
                   reinterpret_cast<float*>(scratch + Geometry::kSmemCol),
                   p.num_tokens,
                   cta,
                   tid,
                   uint32_t(grank),
                   (cta / Geometry::kCtasPerGroup) * Geometry::kTokensPerGroup,
                   uint32_t(Geometry::Chunks::chunk_start(chunk)),
                   uint32_t(grank * Geometry::kNonOwnedOutputVectors),
                   uint32_t(Geometry::Chunks::shard_start(rank)),
                   int(launch_parity & 1u)};
    }

    __device__ static __forceinline__ int64_t row0(const Ctx& c) {
        return int64_t(kElementsPerVector) * c.own_beg;
    }

    __device__ static __forceinline__ bool gathers_sf(const Ctx& c) {
        return kStageSf && (!Geometry::kSfBulk || c.p.layouts.latent_up_scale ==
                                                      ScaleLayout::kSfAtom);
    }

    __device__ static __forceinline__ void arm_block(const Ctx& c, int tile,
                                                     int buf) {
        const bool gather_sf = tile == 0 && gathers_sf(c);
        mbar_expect_tx(
            c.s_wbar + buf,
            (Geometry::kStage != 0
                 ? uint32_t(Geometry::kHiddenTileRows) * Geometry::kWRowBytes
                 : 0u) +
                (kStageSf && tile == 0 && !gather_sf ? Geometry::kSmemSfBytes
                                                     : 0u));
    }

    __device__ static __forceinline__ void load_block(const Ctx& c, int tile,
                                                      int buf) {
        uint64_t* const bar = c.s_wbar + buf;
        if constexpr (Geometry::kStage != 0) {
            const int r =
                int(c.tid & 31u) * int(Geometry::kWarps) + int(c.tid >> 5);
            if (r < Geometry::kHiddenTileRows)
                bulk_g2s(
                    c.s_wstage + buf * Geometry::kStageBufferBytes +
                        r * Geometry::kWStrideBytes,
                    reinterpret_cast<const uint8_t*>(c.p.latent_up_weight) +
                        (row0(c) + int64_t(tile) * Geometry::kHiddenTileRows +
                         r) *
                            Geometry::kWRowBytes,
                    Geometry::kWRowBytes, bar);
        }
        if constexpr (kStageSf) {
            if (tile != 0) return;
            if (gathers_sf(c)) {
                constexpr int kGroups = Geometry::kScaleCols;
                constexpr int kAtomBytes = (Geometry::kSfAtomGroups / 4) * 512;
                const auto* sf = reinterpret_cast<const uint8_t*>(
                    c.p.latent_up_weight_scale);
                const bool atom =
                    c.p.layouts.latent_up_scale == ScaleLayout::kSfAtom;
#pragma unroll 1
                for (int i = int(c.tid); i < Geometry::kHiddenRows * kSfStride;
                     i += int(Geometry::kThreads)) {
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
                bulk_g2s(
                    c.s_sf,
                    c.p.latent_up_weight_scale + row0(c) * (LatentSize / 32),
                    Geometry::kSmemSfBytes, bar);
            }
        }
    }

    __device__ static __forceinline__ void zero_stage_padding(const Ctx& c) {
        if constexpr (Geometry::kStage != 0 &&
                      Geometry::kStageLd > Geometry::kLatentUpLd) {
            constexpr int kPaddingVectors =
                (Geometry::kStageLd - Geometry::kLatentUpLd) *
                Geometry::kElementBytes / kVectorBytes;
            for (int i = int(c.tid);
                 i < Geometry::kNumStageBuffers * Geometry::kHiddenTileRows *
                         kPaddingVectors;
                 i += int(Geometry::kThreads)) {
                const int row = i / kPaddingVectors;
                const int j = i % kPaddingVectors;
                const int buf = row / Geometry::kHiddenTileRows;
                const int r = row % Geometry::kHiddenTileRows;
                *reinterpret_cast<uint4*>(
                    c.s_wstage + buf * Geometry::kStageBufferBytes +
                    r * Geometry::kWStrideBytes + Geometry::kWRowBytes +
                    j * kVectorBytes) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }

    __device__ static __forceinline__ void stage_weights(const Ctx& c) {
        if constexpr (kStaged) {
            if (c.tid < uint32_t(Geometry::kNumStageBuffers)) {
                mbar_init_1(c.s_wbar + c.tid);
                arm_block(c, int(c.tid), int(c.tid));
            }
            zero_stage_padding(c);
            WarpRole::sync_calc_threads();
#pragma unroll
            for (int b = 0; b < Geometry::kNumStageBuffers; ++b)
                load_block(c, b, b);
            if (kStageSf && gathers_sf(c)) WarpRole::sync_calc_threads();
        }
    }

    __device__ static __forceinline__ void clear_xbuf(const Ctx& c) {
        Vec16 z;
        z.fill(__nv_bfloat162{get_pos_zero<__nv_bfloat16>(),
                              get_pos_zero<__nv_bfloat16>()});
#pragma unroll
        for (int i = 0;
             i < (kXBufferVectorsPerCta + int(Geometry::kThreads) - 1) /
                     int(Geometry::kThreads);
             ++i) {
            const int v = int(c.tid) + i * int(Geometry::kThreads);
            const int idx = int(c.cta) * kXBufferVectorsPerCta + v;
            if (v < kXBufferVectorsPerCta && idx < kXBufferVectors)
                st_global_16B(
                    z, c.xbuf + int64_t(c.launch_parity ^ 1) * kXBufferBytes,
                    idx);
        }
    }

    __device__ static __forceinline__ void allreduce_latent(const Ctx& c,
                                                            Input& input) {
#pragma unroll
        for (int i = 0; i < kLatentVectorsPerThread; ++i) {
            const int v = int(c.tid) + i * int(Geometry::kThreads);
            if (v >= kLatentVectors) continue;
            input.latent[i] = OneShotAllReduce<Geometry>::poll_reduce(
                c.p, Reduction::kLatent, c.launch_parity, input.token, v);
        }
    }

    __device__ static __forceinline__ void normalize_and_publish(
        const Ctx& c, const Input& input) {
        const P& p = c.p;
        const uint32_t tid = c.tid;
        float sq = 0.f;
#pragma unroll
        for (int i = 0; i < kLatentVectorsPerThread; ++i) {
            const int v = int(tid) + i * int(Geometry::kThreads);
            if (v >= kLatentVectors) continue;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const auto f = cast<float2>(input.latent[i][j]);
                const float a = float(__nv_bfloat16(f.x));
                const float b = float(__nv_bfloat16(f.y));
                sq += a * a + b * b;
            }
        }
        sq = warp_reduce_sum(sq);
        if ((tid & 31) == 0) c.s_warp[tid >> 5] = sq;
        WarpRole::sync_calc_threads();
        float total = 0.f;
#pragma unroll
        for (int w = 0; w < Geometry::kWarps; ++w) total += c.s_warp[w];
        const float inv = rsqrtf(total / float(LatentSize) + p.tail_eps);
#pragma unroll
        for (int i = 0; i < kLatentVectorsPerThread; ++i) {
            const int v = int(tid) + i * int(Geometry::kThreads);
            if (v >= kLatentVectors) continue;
            Vec16 normed;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const auto x = cast<float2>(input.latent[i][j]);
                const auto g = cast<float2>(input.norm_weight[i][j]);
                normed[j] = cast<__nv_bfloat162>(
                    float2{x.x * inv * g.x, x.y * inv * g.y});
            }
            uint4 h;
            if constexpr (Geometry::kNoQuant) {
                h = *reinterpret_cast<const uint4*>(&normed);
            } else {
                uint32_t* hw = reinterpret_cast<uint32_t*>(&h);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const auto f = cast<float2>(normed[j]);
                    const __half2 h2 = __floats2half2_rn(f.x, f.y);
                    hw[j] = *reinterpret_cast<const uint32_t*>(&h2);
                }
            }
            if constexpr (TpSize > 1) {
                *reinterpret_cast<uint4*>(c.s_x + c.grank * Geometry::kXStride +
                                          v * kElementsPerVector) = h;
            }
            Vec16 pv = *reinterpret_cast<const Vec16*>(&h);
            sanitize(pv);
            st_global_16B(
                pv,
                c.xbuf + (int64_t(c.launch_parity) * MaxTokens + input.token) *
                             (LatentSize * 2),
                v);
        }
    }

    __device__ static __forceinline__ void gather_latent_group(const Ctx& c) {
        const auto* xbuf =
            c.xbuf +
            (int64_t(c.launch_parity) * MaxTokens + c.t0) * (LatentSize * 2);
#pragma unroll
        for (int iter = 0; iter < kLatentVectorsPerThread; ++iter) {
            const int vec_idx = int(c.tid) + iter * int(Geometry::kThreads);
            if (vec_idx >= kLatentVectors) continue;
            uint4 rows[Geometry::kTokensPerGroup]{};
            bool ready;
            do {
#pragma unroll
                for (int row = 0; row < Geometry::kTokensPerGroup; ++row) {
                    if (c.t0 + row < c.m) {
                        ld_relaxed_16B(rows[row], xbuf + row * (LatentSize * 2),
                                       vec_idx);
                    }
                }
                ready = true;
#pragma unroll
                for (int row = 0; row < Geometry::kTokensPerGroup; ++row) {
                    const auto& value = rows[row];
                    ready &=
                        (c.t0 + row >= c.m) | ((value.x != 0) & (value.y != 0) &
                                               (value.z != 0) & (value.w != 0));
                }
            } while (!ready);
#pragma unroll
            for (int row = 0; row < Geometry::kTokensPerGroup; ++row) {
                *reinterpret_cast<uint4*>(c.s_x + row * Geometry::kXStride +
                                          vec_idx * kElementsPerVector) =
                    rows[row];
            }
        }
    }

    __device__ static __forceinline__ void gather_latents(const Ctx& c) {
        // Poll all peer rows in each pass, so their loads overlap instead of
        // each row waiting behind the previous one.
#pragma unroll
        for (int iter = 0; iter < kLatentVectorsPerThread; ++iter) {
            const int vec_idx = int(c.tid) + iter * int(Geometry::kThreads);
            if (vec_idx >= kLatentVectors) continue;
            Vec16 pv[Geometry::kTokensPerGroup];
            bool pending[Geometry::kTokensPerGroup];
#pragma unroll
            for (int peer = 0; peer < Geometry::kTokensPerGroup; ++peer) {
                pending[peer] = c.grank != uint32_t(peer) && c.t0 + peer < c.m;
            }
            bool any_pending;
            do {
#pragma unroll
                for (int peer = 0; peer < Geometry::kTokensPerGroup; ++peer) {
                    if (pending[peer]) {
                        ld_relaxed_16B(
                            pv[peer],
                            c.xbuf + (int64_t(c.launch_parity) * MaxTokens +
                                      c.t0 + peer) *
                                         (LatentSize * 2),
                            vec_idx);
                    }
                }
                any_pending = false;
#pragma unroll
                for (int peer = 0; peer < Geometry::kTokensPerGroup; ++peer) {
                    if (pending[peer]) {
                        const auto bits =
                            *reinterpret_cast<const uint4*>(&pv[peer]);
                        pending[peer] = !((bits.x != 0) & (bits.y != 0) &
                                          (bits.z != 0) & (bits.w != 0));
                        any_pending |= pending[peer];
                    }
                }
            } while (any_pending);
#pragma unroll
            for (int peer = 0; peer < Geometry::kTokensPerGroup; ++peer) {
                const bool valid = c.t0 + peer < c.m;
                if (valid && c.grank == uint32_t(peer)) continue;
                const uint4 row =
                    valid ? *reinterpret_cast<const uint4*>(&pv[peer])
                          : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(
                    reinterpret_cast<uint8_t*>(
                        &c.s_x[peer * Geometry::kXStride]) +
                    vec_idx * kVectorBytes) = row;
            }
        }
    }

    __device__ static __forceinline__ uint32_t combine_vec(const Ctx& c,
                                                           uint32_t j) {
        if (j < Geometry::kOwnedOutputVectors) return c.own_beg + j;
        const uint32_t q = c.non_beg + (j - Geometry::kOwnedOutputVectors);
        return q < c.shard_beg ? q : q + Geometry::Chunks::kVectorsPerShard;
    }

    // Load this CTA's slice of the partial shared expert output so the load
    // overlaps the latent_up GEMV.
    __device__ static __forceinline__ Vec16 prefetch_shared(const Ctx& c) {
        Vec16 vpre{};
        if constexpr (kPrefetchShared) {
            if (c.tid < Geometry::kTokensPerGroup * kOutputVectorsPerToken) {
                const uint32_t tt = c.tid / kOutputVectorsPerToken;
                const uint32_t j = c.tid % kOutputVectorsPerToken;
                if (c.t0 + tt < c.m)
                    ld_global_16B(vpre,
                                  c.shared + int64_t(c.t0 + tt) * HiddenSize,
                                  combine_vec(c, j));
            }
        }
        return vpre;
    }

    __device__ static __forceinline__ void gemv_output_tile(const Ctx& c,
                                                            const uint16_t* s_x,
                                                            int tile, int buf) {
        const P& p = c.p;
        constexpr int kWeightLd = Geometry::kLatentUpLd;
        constexpr int kWStride = Geometry::kWStride;
        const uint8_t* w_global =
            reinterpret_cast<const uint8_t*>(p.latent_up_weight) +
            (row0(c) + int64_t(tile) * Geometry::kHiddenTileRows) *
                Geometry::kWRowBytes;
        const uint8_t* s_w = c.s_wstage + buf * Geometry::kStageBufferBytes;
        const int grow = int(row0(c)) + tile * Geometry::kHiddenTileRows;
        float* const part = c.s_part + tile * Geometry::kHiddenTileRows;
        const uint32_t warp = c.tid >> 5;
        const uint32_t lane = c.tid & 31;
        if constexpr (Geometry::kNoQuant) {
            run_mma_gemv<Bf16, Geometry, Geometry::kPaddedLatentSize,
                         Geometry::kStage != 0, kWeightLd, LatentSize>(
                w_global, nullptr, s_x, s_w, part, Geometry::kXStride, kWStride,
                warp, lane, grow);
        } else if constexpr (Geometry::kMxfp8) {
            const uint8_t* sf =
                c.s_sf + tile * Geometry::kHiddenTileRows * kSfStride;
            if constexpr (Geometry::kStage != 0) {
                run_mma_gemv<Mxfp8, Geometry, Geometry::kPaddedLatentSize, true,
                             Geometry::kPaddedLatentSize, LatentSize>(
                    nullptr, sf, s_x, s_w, part, Geometry::kXStride, kWStride,
                    warp, lane, grow);
            } else {
                run_mma_gemv<Mxfp8, Geometry, Geometry::kPaddedLatentSize,
                             false, kWeightLd, LatentSize>(
                    w_global, sf, s_x, nullptr, part, Geometry::kXStride, 0,
                    warp, lane, grow);
            }
        } else {
            const float* sf = p.latent_up_weight_scale;
            if constexpr (Geometry::kStage != 0) {
                run_mma_gemv<Fp8Block128, Geometry, Geometry::kPaddedLatentSize,
                             true, Geometry::kPaddedLatentSize, LatentSize>(
                    nullptr, sf, s_x, s_w, part, Geometry::kXStride, kWStride,
                    warp, lane, grow);
            } else {
                run_mma_gemv<Fp8Block128, Geometry, Geometry::kPaddedLatentSize,
                             false, kWeightLd, LatentSize>(
                    w_global, sf, s_x, nullptr, part, Geometry::kXStride, 0,
                    warp, lane, grow);
            }
        }
    }

    __device__ static __forceinline__ void latent_up_gemv(const Ctx& c) {
        const uint16_t* s_x = reinterpret_cast<const uint16_t*>(c.s_x);
#pragma unroll 1
        for (int tile = 0; tile < Geometry::kNumHiddenTiles; ++tile) {
            const int buf = tile % Geometry::kNumStageBuffers;
            if constexpr (kStaged) {
                mbar_wait_parity(
                    c.s_wbar + buf,
                    uint32_t(tile / Geometry::kNumStageBuffers) & 1u);
            }
            gemv_output_tile(c, s_x, tile, buf);
            if (tile + Geometry::kNumStageBuffers < Geometry::kNumHiddenTiles) {
                // Refill `buf` once every warp is done with it. Arming ahead
                // of the sync is safe: only the copies after it complete the
                // phase.
                if (c.tid == 0u)
                    arm_block(c, tile + Geometry::kNumStageBuffers, buf);
                WarpRole::sync_calc_threads();
                load_block(c, tile + Geometry::kNumStageBuffers, buf);
            }
        }
        WarpRole::sync_calc_threads();
        for (int i = c.tid;
             i < Geometry::kTokensPerGroup * Geometry::kHiddenRows;
             i += Geometry::kThreads) {
            float a = 0.f;
#pragma unroll
            for (int ks = 0; ks < Geometry::kKSplitCount; ++ks) {
                a += c.s_part[ks * (Geometry::kTokensPerGroup *
                                    Geometry::kHiddenRows) +
                              i];
            }
            c.s_col[i] = a;
        }
        WarpRole::sync_calc_threads();
    }

    // Add this CTA's latent_up results to the rank's partial shared expert
    // output, AllReduce the sums over the ranks and store the output.
    __device__ static __forceinline__ void combine_allreduce(
        const Ctx& c, const Vec16& vpre) {
        const P& p = c.p;
        for (uint32_t i = c.tid;
             i < Geometry::kTokensPerGroup * kOutputVectorsPerToken;
             i += Geometry::kThreads) {
            const uint32_t tt = i / kOutputVectorsPerToken;
            const uint32_t j = i % kOutputVectorsPerToken;
            const uint32_t t = c.t0 + tt;
            if (t >= c.m) continue;
            const bool owned = j < Geometry::kOwnedOutputVectors;
            const uint32_t hv = combine_vec(c, j);
            Vec16 v{};
            if constexpr (kPrefetchShared) {
                v = vpre;
            } else {
                ld_global_16B(v, c.shared + int64_t(t) * HiddenSize, hv);
            }
            if (owned) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const auto a = cast<float2>(v[e]);
                    v[e] = cast<__nv_bfloat162>(float2{
                        a.x + c.s_col[tt * Geometry::kHiddenRows +
                                      j * kElementsPerVector + 2 * e],
                        a.y + c.s_col[tt * Geometry::kHiddenRows +
                                      j * kElementsPerVector + 2 * e + 1]});
                }
            }
            if constexpr (TpSize == 1) {
                // One rank: the AllReduce is the identity. Its fp32 sum turns
                // -0.0 into +0.0, so do the same to keep the output bits.
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const auto a = cast<float2>(v[e]);
                    v[e] = cast<__nv_bfloat162>(float2{0.f + a.x, 0.f + a.y});
                }
            } else {
                v = OneShotAllReduce<Geometry>::push_reduce(
                    p, v, Reduction::kOutput, c.launch_parity, t, hv);
            }
            st_global_16B(v, p.tail_out + int64_t(t) * HiddenSize, hv);
        }
    }

    __device__ static __forceinline__ void zero_x_padding(const Ctx& c) {
        if constexpr (kPaddedLatentVectors > kLatentVectors) {
#pragma unroll
            for (int r = 0; r < Geometry::kTokensPerGroup; ++r) {
                for (int v = kLatentVectors + int(c.tid);
                     v < kPaddedLatentVectors; v += int(Geometry::kThreads)) {
                    *reinterpret_cast<uint4*>(
                        reinterpret_cast<uint8_t*>(
                            &c.s_x[r * Geometry::kXStride]) +
                        v * kVectorBytes) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
    }

    __device__ static __forceinline__ void run_latent_up(const Ctx& c) {
        zero_x_padding(c);
        if constexpr (TpSize == 1) {
            gather_latent_group(c);
        } else {
            gather_latents(c);
        }
        WarpRole::sync_calc_threads();
        const Vec16 vpre = prefetch_shared(c);
        latent_up_gemv(c);
        combine_allreduce(c, vpre);
    }
};

}  // namespace halops::moe
