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
    static constexpr int KR = L / TC::kKSplit;
    static constexpr int kNG = KR / SCALE_BLOCK;
    static_assert(SCALE_BLOCK == 128, "scale group = two 64-wide super-blocks");
    static_assert(TC::kRows <= SCALE_BLOCK,
                  "CTA rows must fit in one scale block");
    static_assert(KR % SCALE_BLOCK == 0 && (KR / 64) % TC::kBlkB == 0 &&
                      TC::kBlkB % 2 == 0,
                  "K blocks must tile into batches");

    struct State {
        const float* sc;
        float4 g0, g1;
    };

    __device__ static State init(const float* scale, int /*row*/, int ks,
                                 uint32_t /*tig*/) {
        State s;
        s.sc = scale + ks * kNG;
        s.g0 = s.g1 = make_float4(0.f, 0.f, 0.f, 0.f);
        return s;
    }

    // mma column grp is token grp.
    __device__ static int x_row(uint32_t grp, uint32_t /*tig*/) {
        return grp < uint32_t(TC::kTpg) ? int(grp) : -1;
    }

    __device__ static void finish(float4& /*total*/) {}

    template <bool STAGED>
    __device__ static Frag load_w(const uint8_t* p, int sb) {
        Frag f;
        if constexpr (STAGED) {
            f = *reinterpret_cast<const uint4*>(p + sb * 64);
        } else {
            ld_global_16B(f, p + sb * 64, 0);
        }
        return f;
    }

    __device__ static void load_x(const uint16_t* xs, int sb, bool has_x,
                                  uint32_t (&xb)[8]) {
        uint4 xlo = make_uint4(0u, 0u, 0u, 0u), xhi = xlo;
        if (has_x) {
            xlo = *reinterpret_cast<const uint4*>(xs + sb * 64);
            xhi = *reinterpret_cast<const uint4*>(xs + sb * 64 + 8);
        }
        xb[0] = xlo.x, xb[1] = xlo.y, xb[2] = xlo.z, xb[3] = xlo.w;
        xb[4] = xhi.x, xb[5] = xhi.y, xb[6] = xhi.z, xb[7] = xhi.w;
    }

    __device__ static void step(State& s, float4& total, int sb, const Frag& A,
                                const Frag& B, const uint32_t (&xb)[8]) {
        const uint32_t aw[4] = {A.x, A.y, A.z, A.w},
                       bw[4] = {B.x, B.y, B.z, B.w};
#pragma unroll
        for (int mm = 0; mm < 4; ++mm) {
            uint32_t a0, a1, a2, a3;
            e4m3x4_to_f16x2x2(aw[mm], a0, a2);
            e4m3x4_to_f16x2x2(bw[mm], a1, a3);
            mma_f16_m16n8k16((mm & 1) ? s.g1 : s.g0, a0, a1, a2, a3, xb[2 * mm],
                             xb[2 * mm + 1]);
        }
        if (sb & 1) {
            const float sc = __ldg(s.sc + (sb >> 1));
            total.x += sc * (s.g0.x + s.g1.x);
            total.y += sc * (s.g0.y + s.g1.y);
            total.z += sc * (s.g0.z + s.g1.z);
            total.w += sc * (s.g0.w + s.g1.w);
            s.g0 = s.g1 = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
};

template <class TC, int L>
struct Mxfp8 {
    using Scale = uint8_t;
    using Frag = uint4;
    static constexpr int kTigStride = 16;
    static constexpr int KR = L / TC::kKSplit;
    static constexpr int kNG = KR / 32;
    static_assert(TC::kTpg == 2 || TC::kTpg == 4,
                  "both group parities must fit the 8 mma columns");
    static_assert(KR % 64 == 0 && (KR / 64) % TC::kBlkB == 0,
                  "K blocks must tile into batches");

    // The lane's scale rows in SMEM, at its first group of its parity.
    struct State {
        const uint8_t* sfa;
        const uint8_t* sfb;
    };

    // The group parity of the lane's accumulator columns 2 * tig, 2 * tig + 1.
    __device__ static uint32_t parity(uint32_t tig) {
        return (2u * tig / uint32_t(TC::kTpg)) & 1u;
    }

    __device__ static State init(const uint8_t* sf, int row, int ks,
                                 uint32_t tig) {
        const uint8_t* const a = sf + row * (L / 32) + ks * kNG + parity(tig);
        return State{a, a + 8 * (L / 32)};
    }

    // B column grp is zero unless its parity matches the lane's A groups.
    __device__ static int x_row(uint32_t grp, uint32_t tig) {
        constexpr uint32_t TPG = TC::kTpg;
        return grp < 2u * TPG && grp / TPG == tig / 2u ? int(grp % TPG) : -1;
    }

    template <bool STAGED>
    __device__ static Frag load_w(const uint8_t* p, int sb) {
        Frag f;
        if constexpr (STAGED) {
            f = *reinterpret_cast<const uint4*>(p + sb * 64);
        } else {
            ld_global_16B(f, p + sb * 64, 0);
        }
        return f;
    }

    __device__ static void load_x(const uint16_t* xs, int sb, bool has_x,
                                  uint32_t (&xb)[8]) {
        uint4 xlo = make_uint4(0u, 0u, 0u, 0u), xhi = xlo;
        if (has_x) {
            xlo = *reinterpret_cast<const uint4*>(xs + sb * 64);
            xhi = *reinterpret_cast<const uint4*>(xs + sb * 64 + 8);
        }
        xb[0] = xlo.x, xb[1] = xlo.y, xb[2] = xlo.z, xb[3] = xlo.w;
        xb[4] = xhi.x, xb[5] = xhi.y, xb[6] = xhi.z, xb[7] = xhi.w;
    }

    // Super-block sb's scale group 2 * sb + parity, as a float.
    __device__ static float scale_of(const uint8_t* sf, int sb) {
        return __uint_as_float(uint32_t(sf[2 * sb]) << 23);
    }

    __device__ static void step(State& s, float4& total, int sb, const Frag& A,
                                const Frag& B, const uint32_t (&xb)[8]) {
        const uint32_t aw[4] = {A.x, A.y, A.z, A.w},
                       bw[4] = {B.x, B.y, B.z, B.w};
        float4 g = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int mm = 0; mm < 4; ++mm) {
            uint32_t a0, a1, a2, a3;
            e4m3x4_to_f16x2x2(aw[mm], a0, a2);
            e4m3x4_to_f16x2x2(bw[mm], a1, a3);
            mma_f16_m16n8k16(g, a0, a1, a2, a3, xb[2 * mm], xb[2 * mm + 1]);
        }
        const float sA = scale_of(s.sfa, sb), sB = scale_of(s.sfb, sb);
        total.x += sA * g.x;
        total.y += sA * g.y;
        total.z += sB * g.z;
        total.w += sB * g.w;
    }

    // Lanes tig and tig ^ (TPG / 2) hold the same tokens' two parities.
    __device__ static void finish(float4& total) {
        constexpr int kOther = TC::kTpg / 2;
        total.x += __shfl_xor_sync(0xffffffffu, total.x, kOther);
        total.y += __shfl_xor_sync(0xffffffffu, total.y, kOther);
        total.z += __shfl_xor_sync(0xffffffffu, total.z, kOther);
        total.w += __shfl_xor_sync(0xffffffffu, total.w, kOther);
    }
};

// A warm-up pass (see TailGroup::Ctx) leaves s_part alone.
template <template <class, int> class Recipe, class TC, int L,
          bool STAGED = false>
__device__ __forceinline__ void shared_weight_mma_gemv(
    const uint8_t* __restrict__ w,
    const typename Recipe<TC, L>::Scale* __restrict__ sf, const uint16_t* s_x,
    int x_stride, float* s_part, uint32_t warp, uint32_t lane, bool warm_up,
    const uint8_t* s_w = nullptr, int w_stride = 0) {
    using R = Recipe<TC, L>;
    constexpr int TPG = TC::kTpg, ROWS = TC::kRows, BLKB = TC::kBlkB;
    constexpr int KR = L / TC::kKSplit;
    constexpr int kNSB = KR / 64;
    constexpr int kNC = kNSB / BLKB;
    static_assert(TPG >= 1 && TPG <= 8, "mma N is 8");
    const uint32_t grp = lane >> 2, tig = lane & 3;
    const int x_row = R::x_row(grp, tig);
    const bool has_x = x_row >= 0;
#pragma unroll
    for (int i = 0; i < TC::kItemsPerWarp; ++i) {
        const int item = int(warp) + i * int(TC::kWarps);
        const int tile = item % TC::kTiles, ks = item / TC::kTiles;
        const int row = tile * 16 + int(grp);
        const uint8_t* wa = (STAGED ? s_w + row * w_stride + ks * KR
                                    : w + int64_t(row) * L + ks * KR) +
                            tig * R::kTigStride;
        const uint8_t* wb =
            wa + (STAGED ? int64_t(8) * w_stride : int64_t(8) * L);
        const uint16_t* xs = s_x + (has_x ? x_row : 0) * x_stride + ks * KR +
                             tig * R::kTigStride;
        float4 total = make_float4(0.f, 0.f, 0.f, 0.f);
        auto load_chunk = [&](int c, typename R::Frag(&da)[BLKB],
                              typename R::Frag(&db)[BLKB]) {
#pragma unroll
            for (int k = 0; k < BLKB; ++k) {
                da[k] = R::template load_w<STAGED>(wa, c * BLKB + k);
                db[k] = R::template load_w<STAGED>(wb, c * BLKB + k);
            }
        };
        typename R::Frag ca[BLKB], cb[BLKB];
        load_chunk(0, ca, cb);
        typename R::State state = R::init(sf, row, ks, tig);
#pragma unroll 2
        for (int c = 0; c < kNC; ++c) {
            typename R::Frag na[BLKB], nb[BLKB];
            if (c + 1 < kNC) load_chunk(c + 1, na, nb);
#pragma unroll
            for (int k = 0; k < BLKB; ++k) {
                const int sb = c * BLKB + k;
                uint32_t xb[8];
                R::load_x(xs, sb, has_x, xb);
                R::step(state, total, sb, ca[k], cb[k], xb);
            }
            if (c + 1 < kNC) {
#pragma unroll
                for (int k = 0; k < BLKB; ++k) {
                    ca[k] = na[k];
                    cb[k] = nb[k];
                }
            }
        }
        R::finish(total);
        if (warm_up) continue;
        float* dst = s_part + ks * (TPG * ROWS);
        const int r = tile * 16 + int(grp);
        if (2 * int(tig) < TPG) {
            dst[(2 * tig) * ROWS + r] = total.x;
            dst[(2 * tig) * ROWS + r + 8] = total.z;
        }
        if (2 * int(tig) + 1 < TPG) {
            dst[(2 * tig + 1) * ROWS + r] = total.y;
            dst[(2 * tig + 1) * ROWS + r + 8] = total.w;
        }
    }
}

template <int WORLD, int L, int H, int MAXM, class TC, class P, class Sync>
struct TailGroup {
    static constexpr int TPG = TC::kTpg, GSIZE = TC::kGsize, STAGE = TC::kStage,
                         SCALE_BLOCK = TC::kScaleBlock;
    static constexpr uint32_t kVec = 8;
    static constexpr uint32_t kThreads = TC::kThreads;
    static constexpr uint32_t kWarps = TC::kWarps;

    static constexpr int kShard = TC::kShard;
    static constexpr int kRows = TC::kRows;
    static constexpr int kXStride = TC::kXStride;
    static constexpr uint32_t kNumCtas = TC::kNumCtas;
    static constexpr int kXBufBytes = MAXM * L * 2;
    static constexpr int kSliceVec = kXBufBytes / 16 / int(kNumCtas);
    static constexpr int kHV = H / kVec;
    static constexpr int kShardHV = kShard / kVec;
    static constexpr int kOwnHV = kRows / kVec;
    static constexpr int kNonOwnHV = (kHV - kShardHV) / GSIZE;
    static constexpr int kPer = kOwnHV + kNonOwnHV;
    static constexpr bool kPrefetchShared = TPG * kPer <= int(kThreads);

    static_assert(kShard == H / WORLD && kXStride == L + TC::kXPad,
                  "TC geometry must match the WORLD/L/H template arguments");
    static_assert(kVec * sizeof(__nv_bfloat16) == sizeof(Vec16),
                  "kVec bf16 fill exactly one 16B vector");
    static_assert(L % (kThreads * kVec) == 0 && L / (kThreads * kVec) == 1,
                  "one CTA covers one L-row");
    static_assert(kShard % GSIZE == 0 && MAXM % TPG == 0, "group tiling");
    static_assert(TPG <= GSIZE && TPG <= 8,
                  "one CTA per token reduces its latent row; mma N = 8");
    static_assert(TC::kMxfp8 ||
                      (kShard % SCALE_BLOCK == 0 && kRows <= SCALE_BLOCK),
                  "FP8 weights: rows must sit inside one scale block");
    static_assert(STAGE == 0 ||
                      (STAGE == 1 && TC::kSmemWStageBytes <=
                                         uint32_t(TC::kMaxStageSmemBytes)),
                  "weight staging: the buffers must fit in shared memory");
    static_assert(kXBufBytes / 16 % int(kNumCtas) == 0 &&
                      kSliceVec <= int(kThreads),
                  "xbuf clear slice");
    static_assert(kRows % kVec == 0 && (kHV - kShardHV) % GSIZE == 0,
                  "the combine must split the hidden vectors evenly");

    // Pointers (inputs, then global and shared-memory scratch) first, then the
    // scalars. make_ctx aggregate-initializes it in this order.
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
        int latent_parity;
        int out_parity;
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
                                                   bool warm_up) {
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
                   cta % GSIZE,
                   (cta / GSIZE) * TPG,
                   0,
                   0,
                   warm_up};
    }

    __device__ static __forceinline__ bool group_active(const Ctx& c) {
        bool active = false;
#pragma unroll
        for (int r = 0; r < TPG; ++r) active |= c.t0 + r < c.m;
        return active;
    }

    static constexpr bool kStageSf = TC::kMxfp8;
    static constexpr bool kStaged = STAGE != 0 || kStageSf;
    static constexpr int kBlockRows = TC::kBlockRows;
    static constexpr int kNumBlocks = TC::kNumBlocks;
    static constexpr int kStageBufs = TC::kStageBufs;

    __device__ static __forceinline__ int64_t row0(const Ctx& c) {
        return int64_t(c.p.tail_rank) * kShard + int64_t(c.grank) * kRows;
    }

    // One thread: expect pass `blk`'s bytes on `buf`'s barrier.
    __device__ static __forceinline__ void arm_block(const Ctx& c, int blk,
                                                     int buf) {
        const bool gather_sf =
            kStageSf && blk == 0 &&
            c.p.layouts.tail_fc2_scale == ScaleLayout::kSfAtom;
        mbar_expect_tx(
            c.s_wbar + buf,
            (STAGE != 0 ? uint32_t(kBlockRows) * L : 0u) +
                (kStageSf && blk == 0 && !gather_sf ? TC::kSmemSfBytes : 0u));
    }

    // All calc threads, once the pass is armed: bulk-load pass `blk` into
    // `buf`, the row copies spread over the warps.
    __device__ static __forceinline__ void load_block(const Ctx& c, int blk,
                                                      int buf) {
        uint64_t* const bar = c.s_wbar + buf;
        const bool with_sf = kStageSf && blk == 0;
        if constexpr (STAGE != 0) {
            const int r = int(c.tid & 31u) * int(kWarps) + int(c.tid >> 5);
            if (r < kBlockRows)
                bulk_g2s(c.s_wstage + buf * TC::kStageBufBytes +
                             r * (L + TC::kWStagePad),
                         reinterpret_cast<const uint8_t*>(c.p.tail_fc2_w8) +
                             (row0(c) + int64_t(blk) * kBlockRows + r) * L,
                         L, bar);
        }
        if (!with_sf) return;
        if (c.p.layouts.tail_fc2_scale == ScaleLayout::kSfAtom) {
            // The caller's table packs the rows an atom at a time; gather this
            // CTA's rows into the plain block the GEMV reads.
            constexpr int kGroups = L / 32;
            constexpr int kAtomBytes = (kGroups / 4) * 512;
            const auto* sf =
                reinterpret_cast<const uint8_t*>(c.p.tail_fc2_scale);
#pragma unroll 1
            for (int i = int(c.tid); i < kRows * kGroups; i += int(kThreads)) {
                const int64_t row = row0(c) + i / kGroups;
                c.s_sf[i] = sf[(row / 128) * kAtomBytes +
                               sf_atom_offset(uint32_t(row % 128),
                                              uint32_t(i % kGroups))];
            }
        } else if (c.tid == 0u) {
            bulk_g2s(c.s_sf, c.p.tail_fc2_scale + row0(c) * (L / 32),
                     TC::kSmemSfBytes, bar);
        }
    }

    __device__ static __forceinline__ void stage_weights(const Ctx& c) {
        if constexpr (kStaged) {
            const auto span = KERNEL_TIMER_BEGIN(c.timer, "tail_stage_weights");
            if (c.tid < uint32_t(kStageBufs)) {
                mbar_init_1(c.s_wbar + c.tid);
                arm_block(c, int(c.tid), int(c.tid));
            }
            c.sync();
#pragma unroll
            for (int b = 0; b < kStageBufs; ++b) load_block(c, b, b);
            if (kStageSf &&
                c.p.layouts.tail_fc2_scale == ScaleLayout::kSfAtom) {
                c.sync();
            }
            KERNEL_TIMER_END(c.timer, span);
        }
    }

    __device__ static __forceinline__ void clear_xbuf(const Ctx& c) {
        const auto span = KERNEL_TIMER_BEGIN(c.timer, "tail_clear_xbuf");
        if (int(c.tid) < kSliceVec && !c.warm_up) {
            Vec16 z;
            z.fill(__nv_bfloat162{get_pos_zero<__nv_bfloat16>(),
                                  get_pos_zero<__nv_bfloat16>()});
            st_global_16B(z, c.xbuf + int64_t(c.latent_parity ^ 1) * kXBufBytes,
                          c.cta * kSliceVec + c.tid);
        }
        KERNEL_TIMER_END(c.timer, span);
    }

    __device__ static __forceinline__ void zero_inactive_group(const Ctx& c) {
        const auto span = KERNEL_TIMER_BEGIN(c.timer, "tail_zero_inactive");
        constexpr int kGroupVecs = TPG * (H / int(kVec));
        for (int v = int(c.grank * kThreads + c.tid); v < kGroupVecs;
             v += GSIZE * int(kThreads)) {
            const uint32_t t = c.t0 + uint32_t(v / (H / int(kVec)));
            if (t >= c.m) break;
            Vec16 z;
            z.fill(__nv_bfloat162{get_pos_zero<__nv_bfloat16>(),
                                  get_pos_zero<__nv_bfloat16>()});
            st_global_16B(z, c.p.tail_out + int64_t(t) * H,
                          uint32_t(v % (H / int(kVec))));
        }
        KERNEL_TIMER_END(c.timer, span);
    }

    __device__ static __forceinline__ void latent_allreduce_norm(const Ctx& c) {
        const auto span =
            KERNEL_TIMER_BEGIN(c.timer, "tail_latent_allreduce_norm");
        const P& p = c.p;
        const uint32_t tid = c.tid;
        uint4 xrow = make_uint4(0u, 0u, 0u, 0u);
        const uint32_t t = c.t0 + c.grank;
        if (t < c.m) {
            // The norm weight does not depend on the reduction: load it before
            // polling so its latency overlaps the wait.
            Vec16 nw;
            ld_global_16B(nw, p.tail_norm_weight, tid);
            const auto poll_span =
                KERNEL_TIMER_BEGIN(c.timer, "tail_latent_allreduce_wait");
            Vec16 lat = poll_reduce<WORLD, L, H, MAXM>(
                p, Reduction::kLatent, c.latent_parity, t, L, tid, c.warm_up);
            KERNEL_TIMER_END(c.timer, poll_span);
            const auto norm_span = KERNEL_TIMER_BEGIN(c.timer, "tail_rmsnorm");
            float sq = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const auto f = cast<float2>(lat[j]);
                const float a = float(__nv_bfloat16(f.x)),
                            b = float(__nv_bfloat16(f.y));
                sq += a * a + b * b;
            }
            sq = warp_reduce_sum(sq);
            if ((tid & 31) == 0 && !c.warm_up) c.s_warp[tid >> 5] = sq;
            c.sync();
            float total = 0.f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) total += c.s_warp[w];
            const float inv = rsqrtf(total / float(L) + p.tail_eps);
            Vec16 normed;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const auto x = cast<float2>(lat[j]);
                const auto g = cast<float2>(nw[j]);
                normed[j] = cast<__nv_bfloat162>(
                    float2{x.x * inv * g.x, x.y * inv * g.y});
            }
            {
                uint4 h;
                uint32_t* hw = reinterpret_cast<uint32_t*>(&h);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const auto f = cast<float2>(normed[j]);
                    const __half2 h2 = __floats2half2_rn(f.x, f.y);
                    hw[j] = *reinterpret_cast<const uint32_t*>(&h2);
                }
                xrow = h;
            }
            KERNEL_TIMER_END(c.timer, norm_span);
        }
        if (!c.warm_up) {
            *reinterpret_cast<uint4*>(
                reinterpret_cast<uint8_t*>(&c.s_x[c.grank * kXStride]) +
                tid * 16) = xrow;
        }
        Vec16 pv = *reinterpret_cast<const Vec16*>(&xrow);
        sanitize(pv);
        if (t < c.m && !c.warm_up)
            st_global_16B(
                pv, c.xbuf + (int64_t(c.latent_parity) * MAXM + t) * (L * 2),
                tid);
        KERNEL_TIMER_END(c.timer, span);
    }

    __device__ static __forceinline__ void gather_latents(const Ctx& c) {
        const auto span = KERNEL_TIMER_BEGIN(c.timer, "tail_gather_latents");
        // Poll all peer rows in each pass, so their loads overlap instead of
        // each row waiting behind the previous one.
        Vec16 pv[TPG];
        bool pending[TPG];
#pragma unroll
        for (int r = 0; r < TPG; ++r) {
            pending[r] = c.grank != uint32_t(r) && c.t0 + r < c.m;
        }
        bool any_pending;
        do {
#pragma unroll
            for (int r = 0; r < TPG; ++r) {
                if (pending[r]) {
                    ld_relaxed_16B(
                        pv[r],
                        c.xbuf + (int64_t(c.latent_parity) * MAXM + c.t0 + r) *
                                     (L * 2),
                        c.tid);
                }
            }
            any_pending = false;
#pragma unroll
            for (int r = 0; r < TPG; ++r) {
                if (pending[r]) {
                    const auto b = *reinterpret_cast<const uint4*>(&pv[r]);
                    pending[r] =
                        !((b.x != 0) & (b.y != 0) & (b.z != 0) & (b.w != 0));
                    any_pending |= pending[r];
                }
            }
        } while (any_pending && !c.warm_up);
#pragma unroll
        for (int r = 0; r < TPG; ++r) {
            if (c.grank == uint32_t(r)) continue;
            // A padding token gets a zero latent.
            const uint4 row = c.t0 + r < c.m
                                  ? *reinterpret_cast<const uint4*>(&pv[r])
                                  : make_uint4(0u, 0u, 0u, 0u);
            if (c.warm_up) continue;
            *reinterpret_cast<uint4*>(
                reinterpret_cast<uint8_t*>(&c.s_x[r * kXStride]) + c.tid * 16) =
                row;
        }
        KERNEL_TIMER_END(c.timer, span);
    }

    __device__ static __forceinline__ uint32_t combine_vec(const Ctx& c,
                                                           int j) {
        if (j < kOwnHV) return c.p.tail_rank * kShardHV + c.grank * kOwnHV + j;
        const uint32_t q = c.grank * kNonOwnHV + (j - kOwnHV);
        return q < c.p.tail_rank * kShardHV ? q : q + kShardHV;
    }

    // Load this CTA's slice of the partial shared expert output, so the load
    // overlaps the fc2 GEMV. A warm-up pass may run before the shared expert
    // is done, so it must not pull the slice into L1.
    __device__ static __forceinline__ Vec16 prefetch_shared(const Ctx& c) {
        Vec16 vpre;
        if constexpr (kPrefetchShared) {
            const auto span =
                KERNEL_TIMER_BEGIN(c.timer, "tail_prefetch_shared");
            const int tt = int(c.tid) / kPer, j = int(c.tid) % kPer;
            if (int(c.tid) < TPG * kPer && c.t0 + tt < c.m && !c.warm_up) {
                ld_global_16B(vpre, c.shared + int64_t(c.t0 + tt) * H,
                              combine_vec(c, j));
            }
            KERNEL_TIMER_END(c.timer, span);
        }
        return vpre;
    }

    // The fc2 GEMV of pass `blk`, read from buffer `buf` when STAGE is set.
    __device__ static __forceinline__ void gemv_block(const Ctx& c,
                                                      const uint16_t* s_x,
                                                      int blk, int buf) {
        const P& p = c.p;
        const uint8_t* w_global =
            reinterpret_cast<const uint8_t*>(p.tail_fc2_w8) +
            (row0(c) + int64_t(blk) * kBlockRows) * L;
        const uint8_t* s_w = c.s_wstage + buf * TC::kStageBufBytes;
        float* const part = c.s_part + blk * kBlockRows;
        const uint32_t warp = c.tid >> 5, lane = c.tid & 31;
        // The fc2 weight format is a compile-time property of the schedule.
        if constexpr (TC::kMxfp8) {
            const uint8_t* sf = c.s_sf + blk * kBlockRows * (L / 32);
            if constexpr (STAGE != 0) {
                shared_weight_mma_gemv<Mxfp8, TC, L, true>(
                    nullptr, sf, s_x, kXStride, part, warp, lane, c.warm_up,
                    s_w, L + TC::kWStagePad);
            } else {
                shared_weight_mma_gemv<Mxfp8, TC, L>(
                    w_global, sf, s_x, kXStride, part, warp, lane, c.warm_up);
            }
        } else {
            const float* sf =
                p.tail_fc2_scale + (row0(c) / SCALE_BLOCK) * (L / SCALE_BLOCK);
            if constexpr (STAGE != 0) {
                shared_weight_mma_gemv<Fp8Block128, TC, L, true>(
                    nullptr, sf, s_x, kXStride, part, warp, lane, c.warm_up,
                    s_w, L + TC::kWStagePad);
            } else {
                shared_weight_mma_gemv<Fp8Block128, TC, L>(
                    w_global, sf, s_x, kXStride, part, warp, lane, c.warm_up);
            }
        }
    }

    __device__ static __forceinline__ void fc2_gemv(const Ctx& c) {
        const auto span = KERNEL_TIMER_BEGIN(c.timer, "tail_fc2");
        const auto gemv_span = KERNEL_TIMER_BEGIN(c.timer, "tail_fc2_gemv");
        const uint16_t* s_x = reinterpret_cast<const uint16_t*>(c.s_x);
#pragma unroll 1
        for (int blk = 0; blk < kNumBlocks; ++blk) {
            const int buf = blk % kStageBufs;
            if constexpr (kStaged) {
                const auto wait_span =
                    KERNEL_TIMER_BEGIN(c.timer, "tail_fc2_wait_weights", blk);
                if (!c.warm_up) {
                    mbar_wait_parity(c.s_wbar + buf,
                                     uint32_t(blk / kStageBufs) & 1u);
                }
                KERNEL_TIMER_END(c.timer, wait_span);
            }
            gemv_block(c, s_x, blk, buf);
            // One pass runs the loop's code; a warm-up refills nothing.
            if (c.warm_up) break;
            if (blk + kStageBufs < kNumBlocks) {
                // Refill `buf` once every warp is done with it. Arming ahead
                // of the sync is safe: only the copies after it complete the
                // phase.
                if (c.tid == 0u) arm_block(c, blk + kStageBufs, buf);
                c.sync();
                KERNEL_TIMER_MARK(c.timer, "tail_fc2_refill_weights",
                                  blk + kStageBufs);
                load_block(c, blk + kStageBufs, buf);
            }
        }
        KERNEL_TIMER_END(c.timer, gemv_span);
        const auto reduce_span = KERNEL_TIMER_BEGIN(c.timer, "tail_fc2_reduce");
        c.sync();
        for (int i = c.tid; i < TPG * kRows; i += kThreads) {
            float a = 0.f;
#pragma unroll
            for (int ks = 0; ks < TC::kKSplit; ++ks)
                a += c.s_part[ks * (TPG * kRows) + i];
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
        for (int i = int(c.tid); i < TPG * kPer; i += int(kThreads)) {
            const int tt = i / kPer, j = i % kPer;
            const uint32_t t = c.t0 + tt;
            if (t >= c.m) continue;
            const bool owned = j < kOwnHV;
            const uint32_t hv = combine_vec(c, j);
            Vec16 v;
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
                        a.x + c.s_col[tt * kRows + j * kVec + 2 * e],
                        a.y + c.s_col[tt * kRows + j * kVec + 2 * e + 1]});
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
                                                   c.out_parity, t, H, hv,
                                                   c.warm_up);
            }
            if (!c.warm_up) st_global_16B(v, p.tail_out + int64_t(t) * H, hv);
        }
        KERNEL_TIMER_END(c.timer, span);
    }

    __device__ static __forceinline__ void run(const P& p, uint32_t cta,
                                               uint32_t tid, uint8_t* scratch,
                                               Sync sync,
                                               uint32_t launch_parity,
                                               bool warm_up) {
        Ctx c = make_ctx(p, cta, tid, scratch, sync, warm_up);
        const bool active = group_active(c);
        if (active && !warm_up) stage_weights(c);
        c.latent_parity = c.out_parity = int(launch_parity & 1u);
        clear_xbuf(c);
        if (!active) {
            if (!warm_up) zero_inactive_group(c);
            return;
        }

        if (c.grank < TPG) latent_allreduce_norm(c);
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
