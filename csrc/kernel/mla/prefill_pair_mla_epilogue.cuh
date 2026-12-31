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

#include <math_constants.h>

#include <cute/arch/copy_sm75.hpp>
#include <cute/arch/mma_sm80.hpp>

#include "common/mx_quant.cuh"
#include "kernel/mla/prefill_pair_mla_mainloop.cuh"

namespace halops::mla::prefill_pair {

// Box col of Q row row: token * 64 (contiguous q), or the token (kQnr 3D map).
// Q is streamed once per token: use evict-first L2 hint to avoid evicting c128.
template <class C>
CUTE_DEVICE void load_q_box(const PairMlaMaps& maps, uint64_t* bar, void* dst,
                            int col, int row) {
    if constexpr (C::kQnr) {
        cute::SM90_TMA_LOAD_3D::copy(&maps.q, bar, C::kKvL2Hint, dst, col, 0,
                                     row);
    } else {
        cute::SM90_TMA_LOAD_2D::copy(&maps.q, bar, C::kKvL2Hint, dst, col, row);
    }
}

// A lane's row in a 128-byte swizzled box; chunk Q is at row_x ^ 16Q.
template <class C>
CUTE_DEVICE uint32_t swizzled_row(const void* box, int row) {
    return (cute::cast_smem_ptr_to_uint(box) + row * C::kRowPitch) |
           (row % C::kAtomRows) * C::kChunk;
}

// Orders the group's shared loads before a later TMA write to the source.
CUTE_DEVICE uint32_t xor_words(const uint4* v, int n) {
    uint32_t x = 0;
    for (int i = 0; i < n; ++i) x ^= v[i].x ^ v[i].w;
    return x;
}

template <class C>
CUTE_DEVICE void qo_sync_after(uint32_t x) {
    named_bar_red_or<C::kQoBar, C::kWarpGroup>(x);
}

// A unit's Q by TMA, one box per dims half.
template <class C>
CUTE_DEVICE void fetch_q(const PairMlaMaps& maps, typename C::Smem& sm, int row,
                         int t, uint4 (&v)[C::kQVecs]) {
    CUTLASS_PRAGMA_UNROLL
    for (int r = 0; r < C::kQoRounds; ++r) {
        if (t == 0) {
            cutlass::arch::ClusterTransactionBarrier::arrive_and_expect_tx(
                &sm.qs_full, 2 * C::kQBoxBytes);
            CUTLASS_PRAGMA_UNROLL
            for (int h = 0; h < 2; ++h) {
                load_q_box<C>(maps, &sm.qs_full, sm.qo_stage[h],
                              (h * C::kQoRounds + r) * C::kQBoxDims, row);
            }
        }
        cutlass::arch::ClusterBarrier::wait(&sm.qs_full, r & 1);
        const uint32_t srow =
            swizzled_row<C>(sm.qo_stage[t / C::kHeads], t % C::kHeads);
        cute::for_each(
            cute::make_int_sequence<C::kChunksPerBox>{}, [&](auto q) {
                v[r * C::kChunksPerBox + q] =
                    lds_128b_xor<decltype(q)::value * C::kChunk>(srow);
            });
        qo_sync_after<C>(xor_words(v + r * C::kChunksPerBox, C::kChunksPerBox));
    }
}

// kQst: round r of a token's Q (two 64-dim boxes) into Q buffer r % 2.
template <class C>
CUTE_DEVICE void issue_q(const PairMlaMaps& maps, typename C::Smem& sm, int row,
                         int r) {
    uint64_t* const bar = &sm.qb_full[r % 2];
    cutlass::arch::ClusterTransactionBarrier::arrive_and_expect_tx(
        bar, 2 * C::kQBoxBytes);
    CUTLASS_PRAGMA_UNROLL
    for (int h = 0; h < 2; ++h) {
        load_q_box<C>(maps, bar, sm.qb.q_stage[r % 2][h],
                      (h * C::kQoRounds + r) * C::kQBoxDims, row);
    }
}

// fetch_q from the Q buffers: round r waits parity (r / 2) & 1.
template <class C>
CUTE_DEVICE void fetch_q2(const PairMlaMaps& maps, typename C::Smem& sm,
                          int row, int t, uint4 (&v)[C::kQVecs]) {
    CUTLASS_PRAGMA_UNROLL
    for (int r = 0; r < C::kQoRounds; ++r) {
        cutlass::arch::ClusterBarrier::wait(&sm.qb_full[r % 2], (r / 2) & 1);
        const uint32_t srow =
            swizzled_row<C>(sm.qb.q_stage[r % 2][t / C::kHeads], t % C::kHeads);
        cute::for_each(
            cute::make_int_sequence<C::kChunksPerBox>{}, [&](auto q) {
                v[r * C::kChunksPerBox + q] =
                    lds_128b_xor<decltype(q)::value * C::kChunk>(srow);
            });
        qo_sync_after<C>(xor_words(v + r * C::kChunksPerBox, C::kChunksPerBox));
        if (r + 2 < C::kQoRounds && t == 0) issue_q<C>(maps, sm, row, r + 2);
    }
}

// kQst && kPostmix: pre-issue rounds 0..2 into sm.qb.q_stage[0..2] (qb_full[0])
// and round 3 into sm.pm.stage2 (qb_full[1], once Batch 2 UMMA finishes).
template <class C>
CUTE_DEVICE void issue_q012(const PairMlaMaps& maps, typename C::Smem& sm,
                            int row) {
    uint64_t* const bar = &sm.qb_full[0];
    cutlass::arch::ClusterTransactionBarrier::arrive_and_expect_tx(
        bar, 6 * C::kQBoxBytes);
    CUTLASS_PRAGMA_UNROLL
    for (int r = 0; r < 3; ++r) {
        CUTLASS_PRAGMA_UNROLL
        for (int h = 0; h < 2; ++h) {
            load_q_box<C>(maps, bar, sm.qb.q_stage[r][h],
                          (h * C::kQoRounds + r) * C::kQBoxDims, row);
        }
    }
}

template <class C>
CUTE_DEVICE void issue_q_r3(const PairMlaMaps& maps, typename C::Smem& sm,
                            int row) {
    uint64_t* const bar = &sm.qb_full[1];
    cutlass::arch::ClusterTransactionBarrier::arrive_and_expect_tx(
        bar, 2 * C::kQBoxBytes);
    CUTLASS_PRAGMA_UNROLL
    for (int h = 0; h < 2; ++h) {
        load_q_box<C>(maps, bar, sm.pm.stage2[h],
                      (h * C::kQoRounds + 3) * C::kQBoxDims, row);
    }
}

// Reads all 4 pre-issued Q rounds (0..2 from sm.qb.q_stage, 3 from
// sm.pm.stage2) with only 2 mbarrier waits and zero intra-fetch barriers.
template <class C>
CUTE_DEVICE void fetch_q4(typename C::Smem& sm, int unit, int t,
                          uint4 (&v)[C::kQVecs]) {
    const int phase = unit & 1;
    cutlass::arch::ClusterBarrier::wait(&sm.qb_full[0], phase);
    CUTLASS_PRAGMA_UNROLL
    for (int r = 0; r < 3; ++r) {
        const uint32_t srow =
            swizzled_row<C>(sm.qb.q_stage[r][t / C::kHeads], t % C::kHeads);
        cute::for_each(
            cute::make_int_sequence<C::kChunksPerBox>{}, [&](auto q) {
                v[r * C::kChunksPerBox + q] =
                    lds_128b_xor<decltype(q)::value * C::kChunk>(srow);
            });
    }
    cutlass::arch::ClusterBarrier::wait(&sm.qb_full[1], phase);
    const uint32_t srow3 =
        swizzled_row<C>(sm.pm.stage2[t / C::kHeads], t % C::kHeads);
    cute::for_each(cute::make_int_sequence<C::kChunksPerBox>{}, [&](auto q) {
        v[3 * C::kChunksPerBox + q] =
            lds_128b_xor<decltype(q)::value * C::kChunk>(srow3);
    });
}

// kPostmix: double-buffered Q load using sm.qo_stage (r%2==0) and
// sm.pm.stage2 (r%2==1) within fetch_q_db (no pre-issue contention with STG).
template <class C>
CUTE_DEVICE void issue_q_pm(const PairMlaMaps& maps, typename C::Smem& sm,
                            int row, int r) {
    uint64_t* const bar = &sm.qb_full[r % 2];
    cutlass::arch::ClusterTransactionBarrier::arrive_and_expect_tx(
        bar, 2 * C::kQBoxBytes);
    CUTLASS_PRAGMA_UNROLL
    for (int h = 0; h < 2; ++h) {
        void* const dst = (r % 2 == 0) ? static_cast<void*>(sm.qo_stage[h])
                                       : static_cast<void*>(sm.pm.stage2[h]);
        load_q_box<C>(maps, bar, dst, (h * C::kQoRounds + r) * C::kQBoxDims,
                      row);
    }
}

template <class C>
CUTE_DEVICE void fetch_q_db_read(const PairMlaMaps& maps, typename C::Smem& sm,
                                 int row, int t, uint4 (&v)[C::kQVecs]) {
    CUTLASS_PRAGMA_UNROLL
    for (int r = 0; r < C::kQoRounds; ++r) {
        cutlass::arch::ClusterBarrier::wait(&sm.qb_full[r % 2], (r / 2) & 1);
        const void* const box =
            (r % 2 == 0)
                ? static_cast<const void*>(sm.qo_stage[t / C::kHeads])
                : static_cast<const void*>(sm.pm.stage2[t / C::kHeads]);
        const uint32_t srow = swizzled_row<C>(box, t % C::kHeads);
        cute::for_each(
            cute::make_int_sequence<C::kChunksPerBox>{}, [&](auto q) {
                v[r * C::kChunksPerBox + q] =
                    lds_128b_xor<decltype(q)::value * C::kChunk>(srow);
            });
        if (r + 1 < C::kQoRounds) {
            qo_sync_after<C>(
                xor_words(v + r * C::kChunksPerBox, C::kChunksPerBox));
        }
        if (r + 2 < C::kQoRounds && t == 0) issue_q_pm<C>(maps, sm, row, r + 2);
    }
}

template <class C>
CUTE_DEVICE bool freq_lane(int t) {
    return t >= C::kFreqT0 && t < C::kFreqT0 + C::kFreqLanes;
}

CUTE_DEVICE int load_pos(const PairMlaParams& p, int token) {
    return p.pos64 ? int(static_cast<const int64_t*>(p.q_pos)[token])
                   : static_cast<const int*>(p.q_pos)[token];
}

CUTE_DEVICE int load_postmix_pos(const PairMlaParams& p, int token) {
    return p.postmix_pos64
               ? int(static_cast<const int64_t*>(p.postmix_pos)[token])
               : static_cast<const int*>(p.postmix_pos)[token];
}

template <class C>
CUTE_DEVICE void load_freqs_from(const float* freqs, float* qfreq, int pos,
                                 int t) {
    const int i = (t - C::kFreqT0) * 4;
    cute::SM80_CP_ASYNC_CACHEGLOBAL<uint4>::copy(
        *reinterpret_cast<const uint4*>(freqs + int64_t(pos) * C::kQRopeDims +
                                        i),
        *reinterpret_cast<uint4*>(qfreq + i));
    cute::cp_async_fence();
}

template <class C>
CUTE_DEVICE void load_freqs(const PairMlaParams& p, float* qfreq, int pos,
                            int t) {
    load_freqs_from<C>(p.q_freqs, qfreq, pos, t);
}

template <class C>
CUTE_DEVICE void load_postmix_freqs(const PairMlaParams& p, float* qfreq,
                                    int pos, int t) {
    load_freqs_from<C>(p.postmix_freqs, qfreq, pos, t);
}

// Inverse RoPE on one 64-dim bf16 round (32 packed bf16x2 words), matching
// vha_postmix_quant.cu.
template <class C>
CUTE_DEVICE void inverse_rope_round(uint32_t* w, const float* qfreq) {
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < C::kQRopeDims / C::kElemsPerChunk; ++j) {
        const float4 f0 = reinterpret_cast<const float4*>(qfreq)[2 * j];
        const float4 f1 = reinterpret_cast<const float4*>(qfreq)[2 * j + 1];
        const float cs[C::kElemsPerChunk] = {f0.x, f0.y, f0.z, f0.w,
                                             f1.x, f1.y, f1.z, f1.w};
        auto* e = reinterpret_cast<__nv_bfloat162*>(w + 4 * j);
        CUTLASS_PRAGMA_UNROLL
        for (int k = 0; k < C::kElemsPerChunk / 2; ++k) {
            const float2 x = __bfloat1622float2(e[k]);
            const float c = cs[2 * k], s = cs[2 * k + 1];
            e[k] = __floats2bfloat162_rn(
                __fadd_rn(__fmul_rn(x.x, c), __fmul_rn(x.y, s)),
                __fsub_rn(__fmul_rn(x.y, c), __fmul_rn(x.x, s)));
        }
    }
}

template <class C>
CUTE_DEVICE void preload_mix(const __nv_bfloat16* mix, int t,
                             uint32_t (&a)[4][4]) {
    const int warp = t / C::kWarp;
    const int lane = t % C::kWarp;
    const int r = warp * 16 + lane / kQuad;
    const int c = 2 * (lane % kQuad);
    const auto at = [&](int rr, int cc) {
        return __ldg(
            reinterpret_cast<const uint32_t*>(mix + rr * C::kHeads + cc));
    };
    CUTLASS_PRAGMA_UNROLL
    for (int s = 0; s < 4; ++s) {
        const int k0 = s * 16 + c;
        a[s][0] = at(r, k0);
        a[s][1] = at(r + kMatRows, k0);
        a[s][2] = at(r, k0 + kMatRows);
        a[s][3] = at(r + kMatRows, k0 + kMatRows);
    }
}

template <class C>
CUTE_DEVICE void stage_round_smem(typename C::Smem& sm, int t,
                                  const uint32_t* w) {
    const uint32_t srow =
        swizzled_row<C>(sm.qo_stage[t / C::kHeads], t % C::kHeads);
    cute::for_each(cute::make_int_sequence<C::kChunksPerBox>{}, [&](auto q) {
        constexpr int Q = decltype(q)::value;
        sts_128b_xor<Q * C::kChunk>(srow, w[4 * Q], w[4 * Q + 1], w[4 * Q + 2],
                                    w[4 * Q + 3]);
    });
}

template <class C>
CUTE_DEVICE void ensure_postmix_freqs(const PairMlaParams& p,
                                      typename C::Smem& sm, int token, int t,
                                      int b) {
    if constexpr (C::kQnr) {
        if (!p.postmix_same_rope) {
            if (freq_lane<C>(t)) {
                const int pos = load_postmix_pos(p, token);
                load_postmix_freqs<C>(p, sm.qfreq[b], pos, t);
                asm volatile("cp.async.wait_all;" ::: "memory");
            }
            cutlass::arch::NamedBarrier::sync(C::kWarpGroup, C::kQoBar);
        }
    }
}

// Consumes sm.qo_stage[0..1] (already staged by stage_round_smem), runs
// [64,64] postmix via SM80_16x8x16_F32BF16BF16F32_TN across all 8 n-tiles
// (64 cols) at once for 8-way accumulator ILP, and emits MXFP8 codes and
// SfAtom scale words (written on sub == 1).
template <class C>
CUTE_DEVICE void postmix_quant_smem(const PairMlaParams& p,
                                    typename C::Smem& sm, int token, int t,
                                    int mh, int sub, const uint32_t (&a)[4][4],
                                    uint32_t& sf00, uint32_t& sf01,
                                    uint32_t& sf10, uint32_t& sf11) {
    using VhaMma = cute::SM80_16x8x16_F32BF16BF16F32_TN;
    cutlass::arch::NamedBarrier::sync(C::kWarpGroup, C::kQoBar);

    const int warp = t / C::kWarp;
    const int lane = t % C::kWarp;
    const int quad = lane % kQuad;
    const int hpg_shift = p.hpg_shift;
    const int hpg_mask = (1 << hpg_shift) - 1;
    const int d = C::kDim << hpg_shift;
    const int kb_dim = (C::kDim / mxfp8::kGroup) << hpg_shift;

    int row_idx[2];
    int head_col[2];
    int64_t out_base[2];
    CUTLASS_PRAGMA_UNROLL
    for (int half = 0; half < 2; ++half) {
        const int h = warp * 16 + lane / kQuad + half * kMatRows;
        const int hg = h >> hpg_shift;
        row_idx[half] =
            p.group_major ? hg * p.tokens + token : token * p.groups + hg;
        head_col[half] = (h & hpg_mask) * C::kDim;
        out_base[half] = int64_t(row_idx[half]) * d + head_col[half] + quad * 8;
    }

    const int ldsm_row =
        (lane % kMatRows + kMatRows * (lane / kMatRows % 2)) * C::kRowPitch;
    int ldsm_chunk[4];
    CUTLASS_PRAGMA_UNROLL
    for (int pp = 0; pp < 4; ++pp) {
        ldsm_chunk[pp] =
            ((2 * pp + lane / (2 * kMatRows)) ^ (lane % kMatRows)) *
            int(sizeof(uint4));
    }

#pragma unroll 1
    for (int bh = 0; bh < 2; ++bh) {
        const uint8_t* const box_bytes = sm.qo_stage[bh];
        const int quarter = bh * 2 + mh;
        uint32_t sfw0 = sub == 0 ? 0u : (bh == 0 ? sf00 : sf10);
        uint32_t sfw1 = sub == 0 ? 0u : (bh == 0 ? sf01 : sf11);

        float acc[8][4] = {};
        CUTLASS_PRAGMA_UNROLL
        for (int s = 0; s < 4; ++s) {
            const uint8_t* const k_ptr =
                box_bytes + s * 16 * C::kRowPitch + ldsm_row;
            uint32_t b0[2][4];
            CUTLASS_PRAGMA_UNROLL
            for (int pp = 0; pp < 2; ++pp) {
                cute::SM75_U16x8_LDSM_T::copy(
                    *reinterpret_cast<const cute::uint128_t*>(k_ptr +
                                                              ldsm_chunk[pp]),
                    b0[pp][0], b0[pp][1], b0[pp][2], b0[pp][3]);
            }
            uint32_t b1[2][4];
            CUTLASS_PRAGMA_UNROLL
            for (int pp = 0; pp < 2; ++pp) {
                cute::SM75_U16x8_LDSM_T::copy(
                    *reinterpret_cast<const cute::uint128_t*>(
                        k_ptr + ldsm_chunk[2 + pp]),
                    b1[pp][0], b1[pp][1], b1[pp][2], b1[pp][3]);
            }
            CUTLASS_PRAGMA_UNROLL
            for (int n = 0; n < 4; ++n) {
                float* r = acc[n];
                VhaMma::fma(r[0], r[1], r[2], r[3], a[s][0], a[s][1], a[s][2],
                            a[s][3], b0[n / 2][2 * (n % 2)],
                            b0[n / 2][2 * (n % 2) + 1], r[0], r[1], r[2], r[3]);
            }
            CUTLASS_PRAGMA_UNROLL
            for (int n = 0; n < 4; ++n) {
                float* r = acc[4 + n];
                VhaMma::fma(r[0], r[1], r[2], r[3], a[s][0], a[s][1], a[s][2],
                            a[s][3], b1[n / 2][2 * (n % 2)],
                            b1[n / 2][2 * (n % 2) + 1], r[0], r[1], r[2], r[3]);
            }
        }

        CUTLASS_PRAGMA_UNROLL
        for (int nh = 0; nh < 2; ++nh) {
            const int gq = sub * 2 + nh;
            uint32_t codes[2][2];
            CUTLASS_PRAGMA_UNROLL
            for (int half = 0; half < 2; ++half) {
                __nv_bfloat162 v[4];
                CUTLASS_PRAGMA_UNROLL
                for (int x = 0; x < 4; ++x) {
                    const float* r = acc[nh * 4 + x] + 2 * half;
                    v[x] = __floats2bfloat162_rn(r[0], r[1]);
                }
                const __nv_bfloat162 m = mxfp8::abs_max<4>(v);
                constexpr uint32_t kCarry = mxfp8::kE4m3MaxMantCarry + 1;
                const uint32_t mu = reinterpret_cast<const uint32_t&>(m);
                const uint32_t ep =
                    ((mu + kCarry * 0x10001u) >> mxfp8::kBf16MantBits) &
                    0x00ff00ffu;
                uint32_t y = ::max(ep & 0xffu, ep >> 16);
                CUTLASS_PRAGMA_UNROLL
                for (int sh = 1; sh < kQuad; sh *= 2) {
                    y = ::max(y, __shfl_xor_sync(~0u, y, sh));
                }
                const uint32_t e = mxfp8::scale_of_exp8(y);
                if (half == 0)
                    sfw0 |= e << (8 * gq);
                else
                    sfw1 |= e << (8 * gq);
                const uint32_t sc_lo = mxfp8::multiplier_bits(e);
                const uint32_t sc_pair = sc_lo | (sc_lo << 16);
                const __nv_bfloat162 sc =
                    reinterpret_cast<const __nv_bfloat162&>(sc_pair);
                CUTLASS_PRAGMA_UNROLL
                for (int x = 0; x < 4; x += 2) {
                    codes[half][x / 2] = mxfp8::e4m3x4(v[x], v[x + 1], sc);
                }
            }
            const uint4 w4 =
                make_uint4(__byte_perm(codes[0][0], codes[1][0], 0x5410),
                           __byte_perm(codes[0][0], codes[1][0], 0x7632),
                           __byte_perm(codes[0][1], codes[1][1], 0x5410),
                           __byte_perm(codes[0][1], codes[1][1], 0x7632));
            uint32_t tw[kQuad];
            quad_transpose_4x4(w4, lane, tw);
            const int col_off = quarter * 128 + gq * mxfp8::kGroup;
            *reinterpret_cast<uint2*>(p.out_q + out_base[0] + col_off) =
                make_uint2(__byte_perm(tw[0], tw[1], 0x5410),
                           __byte_perm(tw[2], tw[3], 0x5410));
            *reinterpret_cast<uint2*>(p.out_q + out_base[1] + col_off) =
                make_uint2(__byte_perm(tw[0], tw[1], 0x7632),
                           __byte_perm(tw[2], tw[3], 0x7632));
        }
        if (sub == 0) {
            if (bh == 0) {
                sf00 = sfw0;
                sf01 = sfw1;
            } else {
                sf10 = sfw0;
                sf11 = sfw1;
            }
        } else if (quad == 0) {
            const int col0 = head_col[0] + quarter * 128;
            const int col1 = head_col[1] + quarter * 128;
            *reinterpret_cast<uint32_t*>(
                p.out_sf + mxfp8::sf_atom_offset(
                               row_idx[0], col0 / mxfp8::kGroup, kb_dim)) =
                sfw0;
            *reinterpret_cast<uint32_t*>(
                p.out_sf + mxfp8::sf_atom_offset(
                               row_idx[1], col1 / mxfp8::kGroup, kb_dim)) =
                sfw1;
        }
    }
    cutlass::arch::NamedBarrier::sync(C::kWarpGroup, C::kQoBar);
}

template <class C>
CUTE_DEVICE void postmix_quant_round(const PairMlaParams& p,
                                     typename C::Smem& sm, int token, int t,
                                     int mh, int sub, const uint32_t* w,
                                     const uint32_t (&a)[4][4], uint32_t& sf00,
                                     uint32_t& sf01, uint32_t& sf10,
                                     uint32_t& sf11) {
    stage_round_smem<C>(sm, t, w);
    postmix_quant_smem<C>(p, sm, token, t, mh, sub, a, sf00, sf01, sf10, sf11);
}

// sglang fused_q_norm_rope with 1 / rms folded into the score scale (sm.rs):
// Q gets only RoPE; the squares are summed in the reference order.
template <class C>
CUTE_DEVICE void qo_norm_rope(const PairMlaParams& p, typename C::Smem& sm,
                              int t, int b, uint4 (&v)[C::kQVecs]) {
    const int head = t % C::kHeads;
    auto* const part =
        reinterpret_cast<float4(*)[C::kHeads]>(sm.qo_stage);  // [8][64]
    static_assert(C::kQVecs / 4 * C::kHeads * sizeof(float4) <=
                  sizeof(sm.qo_stage));
    if (t < C::kHeads) {
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < C::kQVecs / 4; ++i) {
            part[i][head] = make_float4(square_chain(v[4 * i], 0.f),
                                        square_chain(v[4 * i + 1], 0.f),
                                        square_chain(v[4 * i + 2], 0.f),
                                        square_chain(v[4 * i + 3], 0.f));
        }
    }
    if (freq_lane<C>(t)) asm volatile("cp.async.wait_all;" ::: "memory");
    cutlass::arch::NamedBarrier::sync(C::kWarpGroup, C::kQoBar);
    if (t >= C::kHeads) {
        float c[C::kQVecs];
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < C::kQVecs / 4; ++i) {
            const float4 a = part[i][head];
            c[4 * i] = square_chain(v[4 * i], a.x);
            c[4 * i + 1] = square_chain(v[4 * i + 1], a.y);
            c[4 * i + 2] = square_chain(v[4 * i + 2], a.z);
            c[4 * i + 3] = square_chain(v[4 * i + 3], a.w);
        }
        CUTLASS_PRAGMA_UNROLL
        for (int d = C::kQVecs / 2; d >= 1; d /= 2) {
            CUTLASS_PRAGMA_UNROLL
            for (int l = 0; l < d; ++l) c[l] = add_rn_f32(c[l], c[l + d]);
        }
        const float n = rsqrt_approx(fma_rn_f32(c[0], 1.f / C::kDim, p.q_eps));
        sm.rs[b][head] = n * p.scale_log2;
        __syncwarp();
        if (t % C::kWarp == 0)
            cutlass::arch::ClusterBarrier::arrive(&sm.rs_full[b]);
        constexpr int kRope0 = C::kQVecs - C::kQRopeDims / C::kElemsPerChunk;
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < C::kQRopeDims / C::kElemsPerChunk; ++j) {
            const float4 f0 =
                reinterpret_cast<const float4*>(sm.qfreq[b])[2 * j];
            const float4 f1 =
                reinterpret_cast<const float4*>(sm.qfreq[b])[2 * j + 1];
            uint4& w = v[kRope0 + j];
            rope_pair(w.x, f0.x, f0.y);
            rope_pair(w.y, f0.z, f0.w);
            rope_pair(w.z, f1.x, f1.y);
            rope_pair(w.w, f1.z, f1.w);
        }
    }
    // qo_stage and qfreq are read before the next writes into them land.
    cutlass::arch::fence_view_async_shared();
    qo_sync_after<C>(xor_words(v + C::kQVecs - 1, 1));
}

template <class C>
CUTE_DEVICE void store_q(typename C::Smem& sm, uint32_t lane_base, int t,
                         const uint4 (&v)[C::kQVecs]) {
    static_assert(C::kQVecs % 8 == 0);
    CUTLASS_PRAGMA_UNROLL
    for (int q = 0; q < C::kQVecs; q += 8) {
        tmem_st_32dp32bNx<32>(lane_base + C::kTmemQ + 4 * q, &v[q]);
    }
    cutlass::arch::fence_view_async_tmem_store();
    tcgen05_before_thread_sync();
    __syncwarp();
    if (t % C::kWarp == 0)
        cutlass::arch::ClusterBarrier::arrive(&sm.q_full, 0, 1);
}

// Long Q/O waits: one warp polls, the others sleep on a named barrier.
template <class C>
CUTE_DEVICE void qo_wait(uint64_t* bar, int phase, int t) {
    if (t < C::kWarp) cutlass::arch::ClusterBarrier::wait(bar, phase);
    cutlass::arch::NamedBarrier::sync(C::kWarpGroup, C::kQoBar);
}

template <class C>
CUTE_DEVICE int64_t part_row(int slot, int cta, int head) {
    return (int64_t(slot) * 2 + cta) * C::kHeads + head;
}

// Cluster of stream tile pos: last c with c * total < (pos + 1) * clusters.
CUTE_DEVICE int cluster_of(int clusters, int total, int pos) {
    return int((uint64_t(pos + 1) * clusters - 1) / uint64_t(total));
}

// The same over the main kernel's bounds: the last c with bound[c] <= pos.
CUTE_DEVICE int cluster_of(const int* bound, int clusters, int pos) {
    int lo = 0, hi = clusters - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) / 2;
        if (bound[mid] <= pos)
            lo = mid;
        else
            hi = mid - 1;
    }
    return lo;
}

// Reads this lane's O columns [m * 128, +128), freeing them for the next PV.
template <class C>
CUTE_DEVICE void read_o_half(typename C::Smem& sm, uint32_t lane_base, int t,
                             int m, float (&o)[C::kOHalf]) {
    CUTLASS_PRAGMA_UNROLL
    for (int c = 0; c < C::kOHalf; c += C::kTmemLd) {
        tmem_ld_32dp32bNx<C::kTmemLd>(lane_base + C::kTmemO + m * C::kOHalf + c,
                                      o + c);
    }
    cutlass::arch::fence_view_async_tmem_load();
    tcgen05_before_thread_sync();
    __syncwarp();
    if (t % C::kWarp == 0)
        cutlass::arch::ClusterBarrier::arrive(&sm.o_empty[m], 0, 1);
}

template <int N>
CUTE_DEVICE void store_out(__nv_bfloat16* dst, const float* v) {
    CUTLASS_PRAGMA_UNROLL
    for (int q = 0; q < N; q += 16) {
        uint32_t w[8];
        CUTLASS_PRAGMA_UNROLL
        for (int e = 0; e < 8; ++e) {
            const nv_bfloat162 b2 =
                __floats2bfloat162_rn(v[q + 2 * e], v[q + 2 * e + 1]);
            w[e] = reinterpret_cast<const uint32_t&>(b2);
        }
        st_global_v8_na(dst + q, w);
    }
}

// O leaves through qo_stage by TMA: round r writes dims [64r, 64r + 64).

template <class C>
CUTE_DEVICE void store_round(const PairMlaMaps& maps, typename C::Smem& sm,
                             int token, int t, int r, const uint32_t* w) {
    if (r > 0) {
        if (t == 0) cute::tma_store_wait<0>();
        cutlass::arch::NamedBarrier::sync(C::kWarpGroup, C::kQoBar);
    }
    const uint32_t row =
        swizzled_row<C>(sm.qo_stage[t / C::kHeads], t % C::kHeads);
    cute::for_each(cute::make_int_sequence<C::kChunksPerBox>{}, [&](auto q) {
        constexpr int Q = decltype(q)::value;
        sts_128b_xor<Q * C::kChunk>(row, w[4 * Q], w[4 * Q + 1], w[4 * Q + 2],
                                    w[4 * Q + 3]);
    });
    cutlass::arch::fence_view_async_shared();
    cutlass::arch::NamedBarrier::sync(C::kWarpGroup, C::kQoBar);
    if (t == 0) {
        CUTLASS_PRAGMA_UNROLL
        for (int h = 0; h < 2; ++h) {
            cute::SM90_TMA_STORE_2D::copy(&maps.out, sm.qo_stage[h],
                                          (h * C::kQoRounds + r) * C::kQBoxDims,
                                          token * C::kHeads);
        }
        cute::tma_store_arrive();
    }
}

// Reads half mh of this lane's O as scaled bf16 pairs and frees it.
// Uses 2x32-col overlapped TMEM loads for kQst (low reg pressure) and 1x32-col
// for streaming (avoiding spills with split-pair merge), both with f32x2 scale.
template <class C>
CUTE_DEVICE void read_o_bf16(typename C::Smem& sm, uint32_t lane_base, int t,
                             int mh, float scale,
                             uint32_t (&w)[C::kOHalf / 2]) {
    const float2 s2 = make_float2(scale, scale);
    if constexpr (C::kQst) {
        CUTLASS_PRAGMA_UNROLL
        for (int b = 0; b < 2; ++b) {
            float o0[C::kTmemLd], o1[C::kTmemLd];
            const uint32_t base =
                lane_base + C::kTmemO + mh * C::kOHalf + b * C::kQBoxDims;
            tmem_ld_32dp32bNx<C::kTmemLd>(base, o0);
            tmem_ld_32dp32bNx<C::kTmemLd>(base + C::kTmemLd, o1);
            cutlass::arch::fence_view_async_tmem_load();
            const float2* const p0 = reinterpret_cast<const float2*>(o0);
            const float2* const p1 = reinterpret_cast<const float2*>(o1);
            CUTLASS_PRAGMA_UNROLL
            for (int e = 0; e < C::kTmemLd / 2; ++e) {
                const float2 v = __fmul2_rn(p0[e], s2);
                const nv_bfloat162 b2 = __floats2bfloat162_rn(v.x, v.y);
                w[b * C::kRoundWords + e] =
                    reinterpret_cast<const uint32_t&>(b2);
            }
            CUTLASS_PRAGMA_UNROLL
            for (int e = 0; e < C::kTmemLd / 2; ++e) {
                const float2 v = __fmul2_rn(p1[e], s2);
                const nv_bfloat162 b2 = __floats2bfloat162_rn(v.x, v.y);
                w[b * C::kRoundWords + C::kTmemLd / 2 + e] =
                    reinterpret_cast<const uint32_t&>(b2);
            }
        }
    } else {
        CUTLASS_PRAGMA_UNROLL
        for (int c = 0; c < C::kOHalf; c += C::kTmemLd) {
            float o[C::kTmemLd];
            tmem_ld_32dp32bNx_wait<C::kTmemLd>(
                lane_base + C::kTmemO + mh * C::kOHalf + c, o);
            const float2* const p0 = reinterpret_cast<const float2*>(o);
            CUTLASS_PRAGMA_UNROLL
            for (int e = 0; e < C::kTmemLd / 2; ++e) {
                const float2 v = __fmul2_rn(p0[e], s2);
                const nv_bfloat162 b2 = __floats2bfloat162_rn(v.x, v.y);
                w[c / 2 + e] = reinterpret_cast<const uint32_t&>(b2);
            }
        }
    }
    tcgen05_before_thread_sync();
    __syncwarp();
    if (t % C::kWarp == 0)
        cutlass::arch::ClusterBarrier::arrive(&sm.o_empty[mh], 0, 1);
}

// Loads [64, 64] VHA mix once per CTA into sm.pm.mix in SW128 layout.
template <class C>
CUTE_DEVICE void load_mix_smem(const __nv_bfloat16* mix, uint8_t* dst, int t) {
    const int head = t % C::kHeads;
    const int half = t / C::kHeads;
    constexpr int kHalfChunks = C::kChunksPerBox / 2;
    CUTLASS_PRAGMA_UNROLL
    for (int q = 0; q < kHalfChunks; ++q) {
        const int c = half * kHalfChunks + q;
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(
            mix + head * C::kHeads + c * C::kElemsPerChunk));
        *reinterpret_cast<uint4*>(dst + sw128_offset<C>(head, c)) = v;
    }
    if constexpr (!C::kQst) {
        cutlass::arch::fence_view_async_shared();
        cutlass::arch::NamedBarrier::sync(C::kWarpGroup, C::kQoBar);
    }
}

// Reads half mh of this lane's O as scaled bf16 pairs without freeing TMEM.
// Uses 2x32-col TMEM loads per 64-col block + f32x2 scaling so o0 conversion
// overlaps o1 load.
template <class C>
CUTE_DEVICE void read_o_bf16_keep(uint32_t lane_base, int mh, float scale,
                                  uint32_t (&w)[C::kOHalf / 2]) {
    const float2 s2 = make_float2(scale, scale);
    CUTLASS_PRAGMA_UNROLL
    for (int b = 0; b < 2; ++b) {
        float o0[C::kTmemLd], o1[C::kTmemLd];
        const uint32_t base =
            lane_base + C::kTmemO + mh * C::kOHalf + b * C::kQBoxDims;
        tmem_ld_32dp32bNx<C::kTmemLd>(base, o0);
        tmem_ld_32dp32bNx<C::kTmemLd>(base + C::kTmemLd, o1);
        cutlass::arch::fence_view_async_tmem_load();
        const float2* const p0 = reinterpret_cast<const float2*>(o0);
        const float2* const p1 = reinterpret_cast<const float2*>(o1);
        CUTLASS_PRAGMA_UNROLL
        for (int e = 0; e < C::kTmemLd / 2; ++e) {
            const float2 v = __fmul2_rn(p0[e], s2);
            const nv_bfloat162 b2 = __floats2bfloat162_rn(v.x, v.y);
            w[b * C::kRoundWords + e] = reinterpret_cast<const uint32_t&>(b2);
        }
        CUTLASS_PRAGMA_UNROLL
        for (int e = 0; e < C::kTmemLd / 2; ++e) {
            const float2 v = __fmul2_rn(p1[e], s2);
            const nv_bfloat162 b2 = __floats2bfloat162_rn(v.x, v.y);
            w[b * C::kRoundWords + C::kTmemLd / 2 + e] =
                reinterpret_cast<const uint32_t&>(b2);
        }
    }
}

// Stages two 128-dim quarters in parallel across all 128 threads:
// half 0 (t < 64) -> sm.qo_stage[0..1], half 1 (t >= 64) -> sm.pm.stage2[0..1].
template <class C>
CUTE_DEVICE void stage_two_quarters(typename C::Smem& sm, int t,
                                    const uint32_t* w) {
    const int head = t % C::kHeads;
    const int half = t / C::kHeads;
    void* const box0 = half == 0 ? static_cast<void*>(sm.qo_stage[0])
                                 : static_cast<void*>(sm.pm.stage2[0]);
    void* const box1 = half == 0 ? static_cast<void*>(sm.qo_stage[1])
                                 : static_cast<void*>(sm.pm.stage2[1]);
    const uint32_t row0 = swizzled_row<C>(box0, head);
    const uint32_t row1 = swizzled_row<C>(box1, head);
    cute::for_each(cute::make_int_sequence<C::kChunksPerBox>{}, [&](auto q) {
        constexpr int Q = decltype(q)::value;
        sts_128b_xor<Q * C::kChunk>(row0, w[4 * Q], w[4 * Q + 1], w[4 * Q + 2],
                                    w[4 * Q + 3]);
        sts_128b_xor<Q * C::kChunk>(
            row1, w[C::kRoundWords + 4 * Q], w[C::kRoundWords + 4 * Q + 1],
            w[C::kRoundWords + 4 * Q + 2], w[C::kRoundWords + 4 * Q + 3]);
    });
    cutlass::arch::fence_view_async_shared();
    tcgen05_before_thread_sync();
    __syncwarp();
    if (t % C::kWarp == 0)
        cutlass::arch::ClusterBarrier::arrive(&sm.pm_stage_ready, 0, 1);
}

// Reads half 0 of O from TMEM directly into sm.qo_stage[0..1] (Q0, t<64) and
// sm.pm.stage2[0..1] (Q2, t>=64) without holding a 64-register w0[] array.
template <class C>
CUTE_DEVICE void read_o0_to_smem(typename C::Smem& sm, uint32_t lane_base,
                                 int t, float scale) {
    const int head = t % C::kHeads;
    const int half = t / C::kHeads;
    void* const box0 = half == 0 ? static_cast<void*>(sm.qo_stage[0])
                                 : static_cast<void*>(sm.pm.stage2[0]);
    void* const box1 = half == 0 ? static_cast<void*>(sm.qo_stage[1])
                                 : static_cast<void*>(sm.pm.stage2[1]);
    const uint32_t row0 = swizzled_row<C>(box0, head);
    const uint32_t row1 = swizzled_row<C>(box1, head);
    const float2 s2 = make_float2(scale, scale);
    cute::for_each(cute::make_int_sequence<2>{}, [&](auto b_tag) {
        constexpr int B = decltype(b_tag)::value;
        const uint32_t row = B == 0 ? row0 : row1;
        if constexpr (C::kQst) {
            float o0[C::kTmemLd], o1[C::kTmemLd];
            const uint32_t base = lane_base + C::kTmemO + B * C::kQBoxDims;
            tmem_ld_32dp32bNx<C::kTmemLd>(base, o0);
            tmem_ld_32dp32bNx<C::kTmemLd>(base + C::kTmemLd, o1);
            cutlass::arch::fence_view_async_tmem_load();
            const float2* const p0 = reinterpret_cast<const float2*>(o0);
            const float2* const p1 = reinterpret_cast<const float2*>(o1);
            uint32_t w[C::kRoundWords];
            CUTLASS_PRAGMA_UNROLL
            for (int e = 0; e < C::kTmemLd / 2; ++e) {
                const float2 v = __fmul2_rn(p0[e], s2);
                const nv_bfloat162 b2 = __floats2bfloat162_rn(v.x, v.y);
                w[e] = reinterpret_cast<const uint32_t&>(b2);
            }
            CUTLASS_PRAGMA_UNROLL
            for (int e = 0; e < C::kTmemLd / 2; ++e) {
                const float2 v = __fmul2_rn(p1[e], s2);
                const nv_bfloat162 b2 = __floats2bfloat162_rn(v.x, v.y);
                w[C::kTmemLd / 2 + e] = reinterpret_cast<const uint32_t&>(b2);
            }
            cute::for_each(
                cute::make_int_sequence<C::kChunksPerBox>{}, [&](auto q_tag) {
                    constexpr int Q = decltype(q_tag)::value;
                    sts_128b_xor<Q * C::kChunk>(row, w[4 * Q], w[4 * Q + 1],
                                                w[4 * Q + 2], w[4 * Q + 3]);
                });
        } else {
            cute::for_each(cute::make_int_sequence<2>{}, [&](auto s_tag) {
                constexpr int S = decltype(s_tag)::value;
                float o[C::kTmemLd];
                tmem_ld_32dp32bNx_wait<C::kTmemLd>(
                    lane_base + C::kTmemO + B * C::kQBoxDims + S * C::kTmemLd,
                    o);
                const float2* const p0 = reinterpret_cast<const float2*>(o);
                uint32_t w[C::kTmemLd / 2];
                CUTLASS_PRAGMA_UNROLL
                for (int e = 0; e < C::kTmemLd / 2; ++e) {
                    const float2 v = __fmul2_rn(p0[e], s2);
                    const nv_bfloat162 b2 = __floats2bfloat162_rn(v.x, v.y);
                    w[e] = reinterpret_cast<const uint32_t&>(b2);
                }
                constexpr int kHalfChunks = C::kChunksPerBox / 2;
                cute::for_each(cute::make_int_sequence<kHalfChunks>{},
                               [&](auto q_tag) {
                                   constexpr int Q =
                                       S * kHalfChunks + decltype(q_tag)::value;
                                   constexpr int W = decltype(q_tag)::value * 4;
                                   sts_128b_xor<Q * C::kChunk>(
                                       row, w[W], w[W + 1], w[W + 2], w[W + 3]);
                               });
            });
        }
    });
}

// Drains 128 fp32 cols from TMEM O[dst_buf * 128 .. +128) into 64 packed bf16x2
// registers (2x32-col TMEM loads per 64-col block so x0 conversion overlaps
// x1).
template <class C>
CUTE_DEVICE void drain_tmem_quarter_bf16(uint32_t lane_base, int dst_buf,
                                         uint32_t (&qbuf)[C::kOHalf / 2]) {
    const uint32_t col_base = lane_base + C::kTmemO + dst_buf * C::kOHalf;
    CUTLASS_PRAGMA_UNROLL
    for (int b = 0; b < 2; ++b) {
        float x0[C::kTmemLd], x1[C::kTmemLd];
        const uint32_t base = col_base + b * C::kQBoxDims;
        tmem_ld_32dp32bNx<C::kTmemLd>(base, x0);
        tmem_ld_32dp32bNx<C::kTmemLd>(base + C::kTmemLd, x1);
        cutlass::arch::fence_view_async_tmem_load();
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < C::kTmemLd / 2; ++i) {
            const __nv_bfloat162 b2 =
                __floats2bfloat162_rn(x0[2 * i], x0[2 * i + 1]);
            qbuf[b * C::kRoundWords + i] =
                reinterpret_cast<const uint32_t&>(b2);
        }
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < C::kTmemLd / 2; ++i) {
            const __nv_bfloat162 b2 =
                __floats2bfloat162_rn(x1[2 * i], x1[2 * i + 1]);
            qbuf[b * C::kRoundWords + C::kTmemLd / 2 + i] =
                reinterpret_cast<const uint32_t&>(b2);
        }
    }
}

// Bit-exact integer UE8M0 scale matching ue8m0_scale(fmaxf(amax, 1e-10f) /
// 448.0f) under nvcc FMUL by 1/448.0f (0x3b124925 > 1/448, so bf16 mantissa >=
// 96 carries).
CUTE_DEVICE uint32_t exact_ue8m0_scale_bf162(__nv_bfloat162 m,
                                             __nv_bfloat162& sc_out) {
    constexpr uint32_t kCarry =
        mxfp8::kE4m3MaxMantCarry + 1;  // 32 (mant >= 96)
    const uint32_t u = reinterpret_cast<const uint32_t&>(m);
    const uint32_t ep =
        ((u + kCarry * 0x10001u) >> mxfp8::kBf16MantBits) & 0x00ff00ffu;
    const uint32_t y = ::max(ep & 0xffu, ep >> 16);
    const uint32_t e = mxfp8::scale_of_exp8(y);
    const uint32_t sc_lo = mxfp8::multiplier_bits(e);
    const uint32_t sc_pair = sc_lo | (sc_lo << 16);
    sc_out = reinterpret_cast<const __nv_bfloat162&>(sc_pair);
    return e;
}

// Quantizes one 128-dim quarter from 64 packed bf16x2 regs into 32 packed FP8
// uint32_t regs + 1 SfAtom uint32_t word (no global stores yet).
template <class C>
CUTE_DEVICE void quantize_bf16_to_regs(const uint32_t (&qbuf)[C::kOHalf / 2],
                                       uint32_t (&fp8)[C::kOHalf / 4],
                                       uint32_t& sf_word) {
    sf_word = 0;
    CUTLASS_PRAGMA_UNROLL
    for (int g = 0; g < 4; ++g) {
        const auto* v = reinterpret_cast<const __nv_bfloat162*>(
            qbuf + g * (mxfp8::kGroup / 2));
        const __nv_bfloat162 m = mxfp8::abs_max<mxfp8::kGroup / 2>(v);
        __nv_bfloat162 sc;
        const uint32_t e = exact_ue8m0_scale_bf162(m, sc);
        sf_word |= e << (8 * g);
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < mxfp8::kGroup / 4; ++i) {
            fp8[g * (mxfp8::kGroup / 4) + i] =
                mxfp8::e4m3x4(v[2 * i], v[2 * i + 1], sc);
        }
    }
}

CUTE_DEVICE void st_global_v8_na_ef(void* ptr, const uint32_t (&words)[8]) {
    constexpr uint64_t kEvictFirst =
        uint64_t(cute::TMA::CacheHintSm90::EVICT_FIRST);
    asm volatile(
        "st.global.L1::no_allocate.L2::cache_hint.v8.b32 [%0], "
        "{%1,%2,%3,%4,%5,%6,%7,%8}, %9;\n" ::"l"(ptr),
        "r"(words[0]), "r"(words[1]), "r"(words[2]), "r"(words[3]),
        "r"(words[4]), "r"(words[5]), "r"(words[6]), "r"(words[7]),
        "l"(kEvictFirst)
        : "memory");
}

CUTE_DEVICE void st_global_u32_na_ef(void* ptr, uint32_t v) {
    constexpr uint64_t kEvictFirst =
        uint64_t(cute::TMA::CacheHintSm90::EVICT_FIRST);
    asm volatile(
        "st.global.L1::no_allocate.L2::cache_hint.b32 [%0], %1, %2;\n" ::"l"(
            ptr),
        "r"(v), "l"(kEvictFirst)
        : "memory");
}

// Packs quarter q0 (already quantized in fp8_q0[32]) into Buffer A
// (sm.qo_stage) and quantizes quarter q0+1 (from qbuf[64]) into Buffer B
// (sm.pm.stage2), then reshuffles via SMEM so every 4 consecutive lanes emit
// coalesced 128B full cache-line st.global.L1::no_allocate.v8.b32 writes
// (256B contiguous per head across q0 and q0+1, 0 SMEM bank conflicts).
template <class C>
CUTE_DEVICE void store_two_quarters_coalesced(
    const PairMlaParams& p, typename C::Smem& sm,
    const uint32_t (&fp8_q0)[C::kOHalf / 4], uint32_t sf_q0,
    const uint32_t (&qbuf)[C::kOHalf / 2], int q0, int tok_a, bool has_b,
    int t) {
    const uint32_t srow_a = swizzled_row<C>(sm.qo_stage[0], t);
    cute::for_each(cute::make_int_sequence<C::kChunksPerBox>{}, [&](auto q) {
        constexpr int Q = decltype(q)::value;
        sts_128b_xor<Q * C::kChunk>(srow_a, fp8_q0[4 * Q], fp8_q0[4 * Q + 1],
                                    fp8_q0[4 * Q + 2], fp8_q0[4 * Q + 3]);
    });

    const uint32_t srow_b = swizzled_row<C>(sm.pm.stage2[0], t);
    uint32_t sf_q1 = 0;
    cute::for_each(cute::make_int_sequence<4>{}, [&](auto g_tag) {
        constexpr int G = decltype(g_tag)::value;
        const auto* v = reinterpret_cast<const __nv_bfloat162*>(
            qbuf + G * (mxfp8::kGroup / 2));
        const __nv_bfloat162 m = mxfp8::abs_max<mxfp8::kGroup / 2>(v);
        __nv_bfloat162 sc;
        const uint32_t e = exact_ue8m0_scale_bf162(m, sc);
        sf_q1 |= e << (8 * G);
        uint32_t c[8];
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < 8; ++i) {
            c[i] = mxfp8::e4m3x4(v[2 * i], v[2 * i + 1], sc);
        }
        sts_128b_xor<(2 * G) * C::kChunk>(srow_b, c[0], c[1], c[2], c[3]);
        sts_128b_xor<(2 * G + 1) * C::kChunk>(srow_b, c[4], c[5], c[6], c[7]);
    });

    const int hpg_shift = p.hpg_shift;
    const int hpg_mask = (1 << hpg_shift) - 1;
    const int kb_dim = (C::kDim / mxfp8::kGroup) << hpg_shift;
    {
        const int tok_idx = t / C::kHeads;
        if (tok_idx == 0 || has_b) {
            const int head = t % C::kHeads;
            const int token = tok_a + tok_idx;
            const int hg = head >> hpg_shift;
            const int row =
                p.group_major ? hg * p.tokens + token : token * p.groups + hg;
            const int kb0 =
                ((head & hpg_mask) * C::kDim + q0 * 128) / mxfp8::kGroup;
            const int64_t sf_off = mxfp8::sf_atom_offset(row, kb0, kb_dim);
            st_global_u32_na_ef(p.out_sf + sf_off, sf_q0);
            st_global_u32_na_ef(
                p.out_sf + sf_off + cute::cosize_v<mxfp8::SfAtom>, sf_q1);
        }
    }

    cutlass::arch::NamedBarrier::sync(C::kWarpGroup, C::kQoBar);

    // Every 4 consecutive lanes (lane_c = 0..3) write 4 x 32 B = 128 B
    // (one full cache line) via st_global_v8_na_ef; 32 heads per iteration.
    const int lane_c = t & 3;
    const int row_base = t >> 2;  // 0..31
    const int d = C::kDim << hpg_shift;
    const int64_t tok_stride = int64_t(p.group_major ? 1 : p.groups) * d;
    const int col0 = ((row_base & 7) ^ (2 * lane_c)) * C::kChunk;
    const int col1 = ((row_base & 7) ^ (2 * lane_c + 1)) * C::kChunk;
    const uint8_t* const a0 = sm.qo_stage[0] + row_base * C::kRowPitch + col0;
    const uint8_t* const a1 = sm.qo_stage[0] + row_base * C::kRowPitch + col1;
    const uint8_t* const b0 = sm.pm.stage2[0] + row_base * C::kRowPitch + col0;
    const uint8_t* const b1 = sm.pm.stage2[0] + row_base * C::kRowPitch + col1;
    const int q_byte = q0 * 128 + lane_c * 32;

    const auto load_v8 = [&](const uint8_t* p0, const uint8_t* p1, int row_off,
                             uint32_t(&w)[8]) {
        const uint4 lo = *reinterpret_cast<const uint4*>(p0 + row_off);
        const uint4 hi = *reinterpret_cast<const uint4*>(p1 + row_off);
        w[0] = lo.x;
        w[1] = lo.y;
        w[2] = lo.z;
        w[3] = lo.w;
        w[4] = hi.x;
        w[5] = hi.y;
        w[6] = hi.z;
        w[7] = hi.w;
    };

    CUTLASS_PRAGMA_UNROLL
    for (int it = 0; it < 2; ++it) {
        const int head = it * 32 + row_base;
        const int hg = head >> hpg_shift;
        const int h_in_g = head & hpg_mask;
        const int row0 =
            p.group_major ? hg * p.tokens + tok_a : tok_a * p.groups + hg;
        uint8_t* const dst0 =
            p.out_q + int64_t(row0) * d + h_in_g * C::kDim + q_byte;
        const int off0 = it * 32 * C::kRowPitch;
        uint32_t wa0[8], wb0[8];
        load_v8(a0, a1, off0, wa0);
        load_v8(b0, b1, off0, wb0);
        st_global_v8_na_ef(dst0, wa0);
        st_global_v8_na_ef(dst0 + 128, wb0);
        if (has_b) {
            const int off1 = (C::kHeads + it * 32) * C::kRowPitch;
            uint32_t wa1[8], wb1[8];
            load_v8(a0, a1, off1, wa1);
            load_v8(b0, b1, off1, wb1);
            st_global_v8_na_ef(dst0 + tok_stride, wa1);
            st_global_v8_na_ef(dst0 + tok_stride + 128, wb1);
        }
    }
    cutlass::arch::fence_view_async_shared();
    cutlass::arch::NamedBarrier::sync(C::kWarpGroup, C::kQoBar);
}

// Single-buffer coalesced FP8 quantize+store using only sm.qo_stage (16 KB) one
// quarter at a time, leaving sm.pm.stage2 free for next unit's round-3 Q TMA.
template <class C>
CUTE_DEVICE void store_two_quarters_single_buf(
    const PairMlaParams& p, typename C::Smem& sm,
    const uint32_t (&fp8_q0)[C::kOHalf / 4], uint32_t sf_q0,
    const uint32_t (&qbuf)[C::kOHalf / 2], int q0, int tok_a, bool has_b,
    int t) {
    const uint32_t srow_a = swizzled_row<C>(sm.qo_stage[0], t);
    cute::for_each(cute::make_int_sequence<C::kChunksPerBox>{}, [&](auto q) {
        constexpr int Q = decltype(q)::value;
        sts_128b_xor<Q * C::kChunk>(srow_a, fp8_q0[4 * Q], fp8_q0[4 * Q + 1],
                                    fp8_q0[4 * Q + 2], fp8_q0[4 * Q + 3]);
    });

    const int hpg_shift = p.hpg_shift;
    const int hpg_mask = (1 << hpg_shift) - 1;
    const int kb_dim = (C::kDim / mxfp8::kGroup) << hpg_shift;
    const int tok_idx = t / C::kHeads;
    const bool write_sf = tok_idx == 0 || has_b;
    int64_t sf_off = 0;
    if (write_sf) {
        const int head = t % C::kHeads;
        const int token = tok_a + tok_idx;
        const int hg = head >> hpg_shift;
        const int row =
            p.group_major ? hg * p.tokens + token : token * p.groups + hg;
        const int kb0 =
            ((head & hpg_mask) * C::kDim + q0 * 128) / mxfp8::kGroup;
        sf_off = mxfp8::sf_atom_offset(row, kb0, kb_dim);
        st_global_u32_na_ef(p.out_sf + sf_off, sf_q0);
    }

    cutlass::arch::NamedBarrier::sync(C::kWarpGroup, C::kQoBar);

    const int lane_c = t & 3;
    const int row_base = t >> 2;  // 0..31
    const int d = C::kDim << hpg_shift;
    const int64_t tok_stride = int64_t(p.group_major ? 1 : p.groups) * d;
    const int col0 = ((row_base & 7) ^ (2 * lane_c)) * C::kChunk;
    const int col1 = ((row_base & 7) ^ (2 * lane_c + 1)) * C::kChunk;
    const uint8_t* const a0 = sm.qo_stage[0] + row_base * C::kRowPitch + col0;
    const uint8_t* const a1 = sm.qo_stage[0] + row_base * C::kRowPitch + col1;
    const int q_byte = q0 * 128 + lane_c * 32;

    uint8_t* dst0_base[2];
    CUTLASS_PRAGMA_UNROLL
    for (int it = 0; it < 2; ++it) {
        const int head = it * 32 + row_base;
        const int hg = head >> hpg_shift;
        const int h_in_g = head & hpg_mask;
        const int row0 =
            p.group_major ? hg * p.tokens + tok_a : tok_a * p.groups + hg;
        dst0_base[it] = p.out_q + int64_t(row0) * d + h_in_g * C::kDim + q_byte;
    }

    const auto emit_quarter = [&](int byte_off) {
        CUTLASS_PRAGMA_UNROLL
        for (int it = 0; it < 2; ++it) {
            uint8_t* const dst0 = dst0_base[it] + byte_off;
            const int off0 = it * 32 * C::kRowPitch;
            const uint4 lo0 = *reinterpret_cast<const uint4*>(a0 + off0);
            const uint4 hi0 = *reinterpret_cast<const uint4*>(a1 + off0);
            const uint32_t w0[8] = {lo0.x, lo0.y, lo0.z, lo0.w,
                                    hi0.x, hi0.y, hi0.z, hi0.w};
            st_global_v8_na_ef(dst0, w0);
            if (has_b) {
                const int off1 = (C::kHeads + it * 32) * C::kRowPitch;
                const uint4 lo1 = *reinterpret_cast<const uint4*>(a0 + off1);
                const uint4 hi1 = *reinterpret_cast<const uint4*>(a1 + off1);
                const uint32_t w1[8] = {lo1.x, lo1.y, lo1.z, lo1.w,
                                        hi1.x, hi1.y, hi1.z, hi1.w};
                st_global_v8_na_ef(dst0 + tok_stride, w1);
            }
        }
    };

    emit_quarter(0);
    cutlass::arch::NamedBarrier::sync(C::kWarpGroup, C::kQoBar);

    uint32_t sf_q1 = 0;
    cute::for_each(cute::make_int_sequence<4>{}, [&](auto g_tag) {
        constexpr int G = decltype(g_tag)::value;
        const auto* v = reinterpret_cast<const __nv_bfloat162*>(
            qbuf + G * (mxfp8::kGroup / 2));
        const __nv_bfloat162 m = mxfp8::abs_max<mxfp8::kGroup / 2>(v);
        __nv_bfloat162 sc;
        const uint32_t e = exact_ue8m0_scale_bf162(m, sc);
        sf_q1 |= e << (8 * G);
        uint32_t c[8];
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < 8; ++i) {
            c[i] = mxfp8::e4m3x4(v[2 * i], v[2 * i + 1], sc);
        }
        sts_128b_xor<(2 * G) * C::kChunk>(srow_a, c[0], c[1], c[2], c[3]);
        sts_128b_xor<(2 * G + 1) * C::kChunk>(srow_a, c[4], c[5], c[6], c[7]);
    });
    if (write_sf) {
        st_global_u32_na_ef(p.out_sf + sf_off + cute::cosize_v<mxfp8::SfAtom>,
                            sf_q1);
    }

    cutlass::arch::NamedBarrier::sync(C::kWarpGroup, C::kQoBar);
    emit_quarter(128);
    cutlass::arch::NamedBarrier::sync(C::kWarpGroup, C::kQoBar);
}

// bf16 (or fused MXFP8 via 2-CTA UMMA + 128B coalesced st_global_v8_na)
// output of an unsplit unit.
template <class C>
CUTE_DEVICE void store_out_rows(const PairMlaParams& p, const PairMlaMaps& maps,
                                typename C::Smem& sm, int tok_a, bool has_b,
                                int cta, uint32_t lane_base, int t, int b,
                                float scale, bool write, bool has_next = false,
                                int next_row = 0) {
    if constexpr (C::kPostmix) {
        // Stream O half 0 directly into sm.qo_stage (Q0) and sm.pm.stage2 (Q2),
        // then drain O half 1 into w1[64] so Batch 1 can reuse all of
        // O[0..255].
        read_o0_to_smem<C>(sm, lane_base, t, scale);
        uint32_t w1[C::kOHalf / 2];
        read_o_bf16_keep<C>(lane_base, 1, scale, w1);
        cutlass::arch::fence_view_async_shared();
        tcgen05_before_thread_sync();
        __syncwarp();
        if (t % C::kWarp == 0)
            cutlass::arch::ClusterBarrier::arrive(&sm.pm_stage_ready, 0, 1);

        // Batch 1: pv_warp issues Q0 (O[0..127]) and Q2 (O[128..255]) UMMAs.
        // Overlap inverse RoPE of w1 (dims 448..511) with Batch 1 UMMAs.
        if (write) {
            ensure_postmix_freqs<C>(p, sm, tok_a + cta, t, b);
            if (t >= C::kHeads) {
                inverse_rope_round<C>(w1 + C::kRoundWords, sm.qfreq[b]);
            }
        }
        uint32_t qbuf[C::kOHalf / 2];
        if (cta == 0) {
            cutlass::arch::ClusterBarrier::wait(&sm.pm_done[0], 0);
            tcgen05_after_thread_sync();
            drain_tmem_quarter_bf16<C>(lane_base, 0, qbuf);
            if (t >= C::kHeads) {
                cutlass::arch::ClusterBarrier::wait(&sm.pm_done[1], 0);
            }
        } else {
            cutlass::arch::ClusterBarrier::wait(&sm.pm_done[1], 0);
            tcgen05_after_thread_sync();
            drain_tmem_quarter_bf16<C>(lane_base, 1, qbuf);
        }

        // Batch 2: stage w1 (w1 dies here), pv_warp issues Q1+Q3 UMMAs.
        stage_two_quarters<C>(sm, t, w1);
        uint32_t fp8_q0[C::kOHalf / 4];
        uint32_t sf_q0;
        quantize_bf16_to_regs<C>(qbuf, fp8_q0, sf_q0);
        if constexpr (C::kQst) {
            if (cta == 0) {
                cutlass::arch::ClusterBarrier::wait(&sm.pm_done[0], 1);
                tcgen05_after_thread_sync();
                drain_tmem_quarter_bf16<C>(lane_base, 0, qbuf);
                tcgen05_before_thread_sync();
                __syncwarp();
                if (t % C::kWarp == 0)
                    cutlass::arch::ClusterBarrier::arrive(&sm.o_empty[0], 0, 1);
                cutlass::arch::ClusterBarrier::wait(&sm.pm_done[1], 1);
                tcgen05_before_thread_sync();
                __syncwarp();
                if (t % C::kWarp == 0)
                    cutlass::arch::ClusterBarrier::arrive(&sm.o_empty[1], 0, 1);
                if (has_next && t == 0) issue_q_r3<C>(maps, sm, next_row);
            } else {
                cutlass::arch::ClusterBarrier::wait(&sm.pm_done[0], 1);
                tcgen05_before_thread_sync();
                __syncwarp();
                if (t % C::kWarp == 0)
                    cutlass::arch::ClusterBarrier::arrive(&sm.o_empty[0], 0, 1);
                cutlass::arch::ClusterBarrier::wait(&sm.pm_done[1], 1);
                if (has_next && t == 0) issue_q_r3<C>(maps, sm, next_row);
                tcgen05_after_thread_sync();
                drain_tmem_quarter_bf16<C>(lane_base, 1, qbuf);
                tcgen05_before_thread_sync();
                __syncwarp();
                if (t % C::kWarp == 0)
                    cutlass::arch::ClusterBarrier::arrive(&sm.o_empty[1], 0, 1);
            }
            store_two_quarters_single_buf<C>(p, sm, fp8_q0, sf_q0, qbuf,
                                             cta * 2, tok_a, has_b, t);
        } else {
            if (cta == 0) {
                cutlass::arch::ClusterBarrier::wait(&sm.pm_done[0], 1);
                tcgen05_after_thread_sync();
                drain_tmem_quarter_bf16<C>(lane_base, 0, qbuf);
                tcgen05_before_thread_sync();
                __syncwarp();
                if (t % C::kWarp == 0)
                    cutlass::arch::ClusterBarrier::arrive(&sm.o_empty[0], 0, 1);
                cutlass::arch::ClusterBarrier::wait(&sm.pm_done[1], 1);
                tcgen05_before_thread_sync();
                __syncwarp();
                if (t % C::kWarp == 0)
                    cutlass::arch::ClusterBarrier::arrive(&sm.o_empty[1], 0, 1);
            } else {
                cutlass::arch::ClusterBarrier::wait(&sm.pm_done[0], 1);
                tcgen05_before_thread_sync();
                __syncwarp();
                if (t % C::kWarp == 0)
                    cutlass::arch::ClusterBarrier::arrive(&sm.o_empty[0], 0, 1);
                cutlass::arch::ClusterBarrier::wait(&sm.pm_done[1], 1);
                tcgen05_after_thread_sync();
                drain_tmem_quarter_bf16<C>(lane_base, 1, qbuf);
                tcgen05_before_thread_sync();
                __syncwarp();
                if (t % C::kWarp == 0)
                    cutlass::arch::ClusterBarrier::arrive(&sm.o_empty[1], 0, 1);
            }
            store_two_quarters_coalesced<C>(p, sm, fp8_q0, sf_q0, qbuf, cta * 2,
                                            tok_a, has_b, t);
        }
    } else {
        const int token = tok_a + cta;
        CUTLASS_PRAGMA_UNROLL
        for (int mh = 0; mh < 2; ++mh) {
            uint32_t w[C::kOHalf / 2];
            read_o_bf16<C>(sm, lane_base, t, mh, scale, w);
            if (write) {
                store_round<C>(maps, sm, token, t, 2 * mh, w);
                store_round<C>(maps, sm, token, t, 2 * mh + 1,
                               w + C::kRoundWords);
            }
        }
        if (write && t == 0) cute::tma_store_wait<0>();
    }
}

// f(c) for each part of a split pair in cluster order, skipping empty ranges.
template <class F>
CUTE_DEVICE void for_parts(int clusters, const Unit& u, int first,
                           const int* bound, F&& f) {
    const int end = u.w0 + u.wn;
    for (int c = first; c < clusters && bound[c] < end; ++c) {
        if (bound[c + 1] > bound[c]) f(c);
    }
}

template <class C>
CUTE_DEVICE const float* part_box(const PairMlaParams& p, int slot, int cta,
                                  int bx) {
    return p.o_part +
           (int64_t(slot * 2 + cta) * C::kPlanes + bx * C::kPartBoxPlanes) *
               (C::kPlaneBytes / sizeof(float));
}

// O of a finished unit to bf16 (sink in the denominator). A split pair is
// merged by its first tile's cluster, or by the last part to arrive.
template <class C>
CUTE_DEVICE void store_o(const PairMlaParams& p, const PairMlaMaps& maps,
                         typename C::Smem& sm, const Unit& u, int unit, int cta,
                         int cluster, uint32_t lane_base, int t,
                         float sink_log2) {
    const int head = t % C::kHeads, half = t / C::kHeads;
    const int b = unit % 2;
    const int sched = sm.sched;
    const int first = u.split ? cluster_of(sm.bound, sched, u.w0) : cluster;
    const int last =
        u.split ? cluster_of(sm.bound, sched, u.w0 + u.wn - 1) : cluster;
    const bool dense = sm.dense;
    const auto part_cluster = [&](int j) {
        if (dense) return first + j;
        int c_j = first, n = 0;
        for_parts(sched, u, first, sm.bound, [&](int c) {
            if (n++ == j) c_j = c;
        });
        return c_j;
    };
    int n_parts = last - first + 1;
    if (u.split && !dense) {
        n_parts = 0;
        for_parts(sched, u, first, sm.bound, [&](int) { ++n_parts; });
    }
    const int others = n_parts - 1;
    if (u.split && first == cluster && t < C::kPartBoxes && !p.combine) {
        for (int k = 1; k <= others; ++k) {
            prefetch_l2_bulk(part_box<C>(p, part_cluster(k), cta, t),
                             C::kPartBoxPlanes * C::kPlaneBytes);
        }
    }
    qo_wait<C>(&sm.ml_full[b], (unit / 2) & 1, t);
    const float2 own = sm.ml[b][t], other = sm.ml[b][t ^ C::kHeads];
    __syncwarp();
    if (t % C::kWarp == 0)
        cutlass::arch::ClusterBarrier::arrive(&sm.ml_empty[b]);
    const float m = own.x, sum = own.y + other.y;
    // A lone token's CTA 1 writes no output and skips the merge.
    const bool lone = cta == 1 && !u.g.has_b;
    if (!u.split) {
        const float scale =
            sum > 0.0f ? 1.0f / (sum + exp2f(sink_log2 - m)) : 0.0f;
        qo_wait<C>(&sm.o_full, unit & 1, t);
        tcgen05_after_thread_sync();
        store_out_rows<C>(p, maps, sm, u.g.a, u.g.has_b, cta, lane_base, t, b,
                          scale, !lone);
        return;
    }
    int* const ctr = p.counter + first * 2 + cta;  // parts published
    __nv_bfloat16* const out =
        p.out + (int64_t(u.g.a + cta) * C::kHeads + head) * C::kDim +
        half * C::kHalfDims;
    const float own_scale = sum > 0.0f ? 1.0f / sum : 0.0f;
    const float own_lse = sum > 0.0f ? m + log2f(sum) : -CUDART_INF_F;
    qo_wait<C>(&sm.o_full, unit & 1, t);
    tcgen05_after_thread_sync();
    if (lone) {
        // A follower part drains O; CTA 1 writes no partial.
        if (first != cluster) {
            float o[C::kOHalf];
            read_o_half<C>(sm, lane_base, t, 0, o);
            read_o_half<C>(sm, lane_base, t, 1, o);
            cutlass::arch::NamedBarrier::sync(C::kWarpGroup, C::kQoBar);
        }
        return;
    }
    const auto write_part = [&](int sid) {
        if (half == 0) p.lse_part[part_row<C>(sid, cta, head)] = own_lse;
        float* const dst =
            p.o_part +
            (int64_t(sid * 2 + cta) * C::kPlanes * C::kWarpGroup + t) *
                C::kPlaneCols;
        CUTLASS_PRAGMA_UNROLL
        for (int mh = 0; mh < 2; ++mh) {
            float o[C::kOHalf];
            read_o_half<C>(sm, lane_base, t, mh, o);
            CUTLASS_PRAGMA_UNROLL
            for (int q = 0; q < C::kOHalf / C::kPlaneCols; ++q) {
                const int pl = mh * C::kOHalf / C::kPlaneCols + q;
                *reinterpret_cast<float4*>(dst +
                                           pl * C::kWarpGroup * C::kPlaneCols) =
                    make_float4(o[4 * q] * own_scale, o[4 * q + 1] * own_scale,
                                o[4 * q + 2] * own_scale,
                                o[4 * q + 3] * own_scale);
            }
        }
        // Thread 0's release covers the group's stores, ordered by the barrier.
        cutlass::arch::NamedBarrier::sync(C::kWarpGroup, C::kQoBar);
    };
    __shared__ int merge_mode;
    const auto broadcast = [&](int v) {
        if (t == 0) merge_mode = v;
        cutlass::arch::NamedBarrier::sync(C::kWarpGroup, C::kQoBar);
        return merge_mode;
    };
    // Slot cluster may hold another pair's part.
    const int merger_slot = p.clusters + first;
    // 0: nothing more to do, 1: merge here in TMEM, 2: merge from global.
    int mode;
    if (first != cluster || p.combine) {
        // combine: the owner part in slot 1, continuations in slot 0.
        const int sid = p.combine ? cluster * 2 + (first == cluster) : cluster;
        write_part(sid);
        // combine: CTA 0 records the job of the pair split from here.
        if (p.combine) {
            if (first == cluster && cta == 0 && t == 0)
                p.jobs[cluster] = MergeJob{u.g.a, u.g.has_b, u.w0, u.wn};
            return;
        }
        int v = 0;
        if (t == 0)
            v = gmem_atom_add_acq_rel(ctr, 1) == C::kDeferred + others - 1 ? 2
                                                                           : 0;
        mode = broadcast(v);
    } else {
        int v = 0;
        if (t == 0) v = gmem_ld_acquire(ctr) == others ? 1 : 0;
        mode = broadcast(v);
        if (mode == 0) {
            // Its TMEM keeps O: this is the cluster's last unit.
            write_part(merger_slot);
            if (t == 0)
                v = gmem_atom_add_acq_rel(ctr, C::kDeferred) == others ? 1 : 0;
            mode = broadcast(v);
        }
    }
    if (mode == 0) return;
    if (t == 0) {
        *ctr = 0;
        // The parts, written by generic stores, are read by bulk copies.
        if (mode == 1) fence_proxy_async_global();
    }
    cutlass::arch::NamedBarrier::sync(C::kWarpGroup, C::kQoBar);
    const float lse0 =
        mode == 1 ? own_lse
                  : __ldcg(p.lse_part + part_row<C>(merger_slot, cta, head));
    // log2 sums of the first kLseRegs parts stay in registers.
    constexpr int kLseRegs = 8;
    float lse_r[kLseRegs];
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < kLseRegs; ++j) {
        lse_r[j] =
            j >= n_parts ? -CUDART_INF_F
            : j == 0
                ? lse0
                : __ldcg(p.lse_part + part_row<C>(part_cluster(j), cta, head));
    }
    const auto lse_at = [&](int j) {
        if (j >= kLseRegs)
            return __ldcg(p.lse_part + part_row<C>(part_cluster(j), cta, head));
        float v = 0.0f;
        CUTLASS_PRAGMA_UNROLL
        for (int k = 0; k < kLseRegs; ++k) {
            if (k == j) v = lse_r[k];
        }
        return v;
    };
    float mx = sink_log2;
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < kLseRegs; ++j) mx = fmaxf(mx, lse_r[j]);
    for (int j = kLseRegs; j < n_parts; ++j) mx = fmaxf(mx, lse_at(j));
    float den = sink_log2 > -CUDART_INF_F ? exp2f(sink_log2 - mx) : 0.0f;
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < kLseRegs; ++j) {
        if (lse_r[j] > -CUDART_INF_F) den += exp2f(lse_r[j] - mx);
    }
    for (int j = kLseRegs; j < n_parts; ++j) {
        const float lse = lse_at(j);
        if (lse > -CUDART_INF_F) den += exp2f(lse - mx);
    }
    const float inv = den > 0.0f ? 1.0f / den : 0.0f;
    const float w_own = lse0 > -CUDART_INF_F ? exp2f(lse0 - mx) * inv : 0.0f;
    const uint32_t cols = lane_base + C::kTmemO;
    if (mode == 2) {
        // Parts from global memory, same order and ops as the TMEM merge.
        constexpr int kCols = 16;
        const auto plane = [&](int j, int pl) {
            const int slot = j == 0 ? merger_slot : part_cluster(j);
            return __ldcg(reinterpret_cast<const float4*>(
                p.o_part +
                ((int64_t(slot * 2 + cta) * C::kPlanes + pl) * C::kWarpGroup +
                 t) *
                    C::kPlaneCols));
        };
        if constexpr (C::kPostmix) {
            uint32_t a[4][4];
            preload_mix<C>(p.mix, t, a);
#pragma unroll 1
            for (int mh = 0; mh < 2; ++mh) {
                uint32_t sf00 = 0, sf01 = 0, sf10 = 0, sf11 = 0;
#pragma unroll 1
                for (int sub = 0; sub < 2; ++sub) {
                    const int db0 = (2 * mh + sub) * (C::kQBoxDims / kCols);
                    uint32_t pw[C::kRoundWords];
                    for (int d = 0; d < C::kQBoxDims / kCols; ++d) {
                        const int db = db0 + d;
                        float x[kCols];
                        for (int j = 0; j < n_parts; ++j) {
                            const float lse = j == 0 ? lse0 : lse_at(j);
                            const float w = lse > -CUDART_INF_F
                                                ? exp2f(lse - mx) * inv
                                                : 0.0f;
                            float4 v[kCols / C::kPlaneCols];
                            CUTLASS_PRAGMA_UNROLL
                            for (int q = 0; q < kCols / C::kPlaneCols; ++q)
                                v[q] =
                                    plane(j, db * (kCols / C::kPlaneCols) + q);
                            CUTLASS_PRAGMA_UNROLL
                            for (int q = 0; q < kCols / C::kPlaneCols; ++q) {
                                if (j == 0) {
                                    x[4 * q] = v[q].x * w;
                                    x[4 * q + 1] = v[q].y * w;
                                    x[4 * q + 2] = v[q].z * w;
                                    x[4 * q + 3] = v[q].w * w;
                                } else {
                                    x[4 * q] += v[q].x * w;
                                    x[4 * q + 1] += v[q].y * w;
                                    x[4 * q + 2] += v[q].z * w;
                                    x[4 * q + 3] += v[q].w * w;
                                }
                            }
                        }
                        CUTLASS_PRAGMA_UNROLL
                        for (int e = 0; e < kCols / 2; ++e) {
                            const nv_bfloat162 b2 =
                                __floats2bfloat162_rn(x[2 * e], x[2 * e + 1]);
                            pw[d * (kCols / 2) + e] =
                                reinterpret_cast<const uint32_t&>(b2);
                        }
                    }
                    if (mh == 1 && sub == 1) {
                        ensure_postmix_freqs<C>(p, sm, u.g.a + cta, t, b);
                        if (half == 1) inverse_rope_round<C>(pw, sm.qfreq[b]);
                    }
                    postmix_quant_round<C>(p, sm, u.g.a + cta, t, mh, sub, pw,
                                           a, sf00, sf01, sf10, sf11);
                }
            }
        } else {
            for (int db = 0; db < C::kHalfDims / kCols; ++db) {
                float x[kCols];
                for (int j = 0; j < n_parts; ++j) {
                    const float lse = j == 0 ? lse0 : lse_at(j);
                    const float w =
                        lse > -CUDART_INF_F ? exp2f(lse - mx) * inv : 0.0f;
                    float4 v[kCols / C::kPlaneCols];
                    CUTLASS_PRAGMA_UNROLL
                    for (int q = 0; q < kCols / C::kPlaneCols; ++q)
                        v[q] = plane(j, db * (kCols / C::kPlaneCols) + q);
                    CUTLASS_PRAGMA_UNROLL
                    for (int q = 0; q < kCols / C::kPlaneCols; ++q) {
                        if (j == 0) {
                            x[4 * q] = v[q].x * w;
                            x[4 * q + 1] = v[q].y * w;
                            x[4 * q + 2] = v[q].z * w;
                            x[4 * q + 3] = v[q].w * w;
                        } else {
                            x[4 * q] += v[q].x * w;
                            x[4 * q + 1] += v[q].y * w;
                            x[4 * q + 2] += v[q].z * w;
                            x[4 * q + 3] += v[q].w * w;
                        }
                    }
                }
                store_out<kCols>(out + db * kCols, x);
            }
        }
    } else {
        // TMEM merge: other parts stream through the idle KV stages.
        CUTLASS_PRAGMA_UNROLL
        for (int db = 0; db < C::kHalfDims / C::kMergeCols; ++db) {
            float x[C::kMergeCols];
            tmem_ld_32dp32bNx<C::kMergeCols>(cols + db * C::kMergeCols, x);
            cutlass::arch::fence_view_async_tmem_load();
            CUTLASS_PRAGMA_UNROLL
            // (O * own_scale) * w_own, as the published part is O * own_scale.
            for (int q = 0; q < C::kMergeCols; ++q)
                x[q] = x[q] * own_scale * w_own;
            tmem_st_32dp32bNx<C::kMergeCols>(cols + db * C::kMergeCols, x);
        }
        cutlass::arch::fence_view_async_tmem_store();
        cutlass::arch::NamedBarrier::sync(C::kWarpGroup, C::kQoBar);
        constexpr int kSubPerBox =
            C::kPartBoxPlanes / (C::kMergeCols / C::kPlaneCols);
        constexpr int kMergeBoxBytes = C::kPartBoxPlanes * C::kPlaneBytes;
        static_assert(C::kMergeBuf * kMergeBoxBytes <=
                      C::kKvStages * C::kStageBytes);
        const auto merge_buf = [&](int buf) {
            return sm.kv[0] + buf * kMergeBoxBytes;
        };
        const auto load_box = [&](int k, int bx, int buf) {
            if (t == 0) {
                cutlass::arch::ClusterTransactionBarrier::arrive_and_expect_tx(
                    &sm.merge_full[buf], C::kPartBoxPlanes * C::kPlaneBytes);
                cute::SM90_BULK_COPY_G2S::copy(
                    part_box<C>(p, part_cluster(k), cta, bx),
                    &sm.merge_full[buf], merge_buf(buf),
                    C::kPartBoxPlanes * C::kPlaneBytes);
            }
        };
        const int nbox = others * C::kPartBoxes;
        for (int g = 0; g < C::kMergeBuf && g < nbox; ++g)
            load_box(1 + g / C::kPartBoxes, g % C::kPartBoxes, g);
        float w = 0.0f;
        uint32_t sf00 = 0, sf01 = 0, sf10 = 0, sf11 = 0;
        for (int g = 0; g < nbox; ++g) {
            const int k = 1 + g / C::kPartBoxes, bx = g % C::kPartBoxes;
            const int buf = g % C::kMergeBuf;
            if (bx == 0) {
                const float lse = lse_at(k);
                w = lse > -CUDART_INF_F ? exp2f(lse - mx) * inv : 0.0f;
            }
            cutlass::arch::ClusterBarrier::wait(&sm.merge_full[buf],
                                                (g / C::kMergeBuf) & 1);
            if constexpr (C::kPostmix) {
                if (k == others) {
                    uint32_t pw[C::kRoundWords];
                    CUTLASS_PRAGMA_UNROLL
                    for (int sub = 0; sub < kSubPerBox; ++sub) {
                        const int db = bx * kSubPerBox + sub;
                        float x[C::kMergeCols];
                        tmem_ld_32dp32bNx<C::kMergeCols>(
                            cols + db * C::kMergeCols, x);
                        cutlass::arch::fence_view_async_tmem_load();
                        const uint8_t* const planes =
                            merge_buf(buf) +
                            sub * (C::kMergeCols / C::kPlaneCols) *
                                C::kPlaneBytes +
                            t * C::kPlaneCols * sizeof(float);
                        CUTLASS_PRAGMA_UNROLL
                        for (int q = 0; q < C::kMergeCols / C::kPlaneCols;
                             ++q) {
                            const float4 v = *reinterpret_cast<const float4*>(
                                planes + q * C::kPlaneBytes);
                            x[4 * q] += v.x * w;
                            x[4 * q + 1] += v.y * w;
                            x[4 * q + 2] += v.z * w;
                            x[4 * q + 3] += v.w * w;
                        }
                        CUTLASS_PRAGMA_UNROLL
                        for (int e = 0; e < C::kMergeCols / 2; ++e) {
                            const nv_bfloat162 b2 =
                                __floats2bfloat162_rn(x[2 * e], x[2 * e + 1]);
                            pw[sub * (C::kMergeCols / 2) + e] =
                                reinterpret_cast<const uint32_t&>(b2);
                        }
                    }
                    if (bx == 3) {
                        ensure_postmix_freqs<C>(p, sm, u.g.a + cta, t, b);
                        if (half == 1) inverse_rope_round<C>(pw, sm.qfreq[b]);
                    }
                    uint32_t a[4][4];
                    preload_mix<C>(p.mix, t, a);
                    postmix_quant_round<C>(p, sm, u.g.a + cta, t, bx / 2,
                                           bx % 2, pw, a, sf00, sf01, sf10,
                                           sf11);
                } else {
                    CUTLASS_PRAGMA_UNROLL
                    for (int sub = 0; sub < kSubPerBox; ++sub) {
                        const int db = bx * kSubPerBox + sub;
                        float x[C::kMergeCols];
                        tmem_ld_32dp32bNx<C::kMergeCols>(
                            cols + db * C::kMergeCols, x);
                        cutlass::arch::fence_view_async_tmem_load();
                        const uint8_t* const planes =
                            merge_buf(buf) +
                            sub * (C::kMergeCols / C::kPlaneCols) *
                                C::kPlaneBytes +
                            t * C::kPlaneCols * sizeof(float);
                        CUTLASS_PRAGMA_UNROLL
                        for (int q = 0; q < C::kMergeCols / C::kPlaneCols;
                             ++q) {
                            const float4 v = *reinterpret_cast<const float4*>(
                                planes + q * C::kPlaneBytes);
                            x[4 * q] += v.x * w;
                            x[4 * q + 1] += v.y * w;
                            x[4 * q + 2] += v.z * w;
                            x[4 * q + 3] += v.w * w;
                        }
                        tmem_st_32dp32bNx<C::kMergeCols>(
                            cols + db * C::kMergeCols, x);
                    }
                    cutlass::arch::fence_view_async_tmem_store();
                    cutlass::arch::NamedBarrier::sync(C::kWarpGroup, C::kQoBar);
                }
            } else {
                CUTLASS_PRAGMA_UNROLL
                for (int sub = 0; sub < kSubPerBox; ++sub) {
                    const int db = bx * kSubPerBox + sub;
                    float x[C::kMergeCols];
                    tmem_ld_32dp32bNx<C::kMergeCols>(cols + db * C::kMergeCols,
                                                     x);
                    cutlass::arch::fence_view_async_tmem_load();
                    const uint8_t* const planes =
                        merge_buf(buf) +
                        sub * (C::kMergeCols / C::kPlaneCols) * C::kPlaneBytes +
                        t * C::kPlaneCols * sizeof(float);
                    CUTLASS_PRAGMA_UNROLL
                    for (int q = 0; q < C::kMergeCols / C::kPlaneCols; ++q) {
                        const float4 v = *reinterpret_cast<const float4*>(
                            planes + q * C::kPlaneBytes);
                        x[4 * q] += v.x * w;
                        x[4 * q + 1] += v.y * w;
                        x[4 * q + 2] += v.z * w;
                        x[4 * q + 3] += v.w * w;
                    }
                    if (k == others) {
                        store_out<C::kMergeCols>(out + db * C::kMergeCols, x);
                    } else {
                        tmem_st_32dp32bNx<C::kMergeCols>(
                            cols + db * C::kMergeCols, x);
                    }
                }
                cutlass::arch::fence_view_async_tmem_store();
                cutlass::arch::NamedBarrier::sync(C::kWarpGroup, C::kQoBar);
            }
            const int g2 = g + C::kMergeBuf;
            if (g2 < nbox)
                load_box(1 + g2 / C::kPartBoxes, g2 % C::kPartBoxes,
                         g2 % C::kMergeBuf);
        }
    }
}

template <class C>
CUTE_DEVICE void qo_wg(const PairMlaParams& p, const PairMlaMaps& maps,
                       typename C::Smem& sm, uint32_t tmem, float sink_log2,
                       int cta, int t, int cluster) {
    const uint32_t lane_base = tmem + ((t / C::kWarp * C::kWarp) << 16);
    if constexpr (C::kPostmix) {
        load_mix_smem<C>(p.mix, sm.pm.mix, t);
    }
    const auto q_tok_map = [&](const PairMap& m) {
        return m.a + (cta == 1 && !m.has_b ? 0 : cta);
    };
    if constexpr (C::kQst && C::kPostmix) {
        int pair = sm.start[0];
        const int end_pair = sm.end_pair;
        PairMap pm = {0, false}, prev_pm = {0, false};
        int qpos = 0;
        if (pair < end_pair) {
            pm = pair_map<C>(p, pair);
            const int tok = q_tok_map(pm);
            if (freq_lane<C>(t)) {
                qpos = C::kQnr ? load_pos(p, tok) : load_postmix_pos(p, tok);
            }
            if (t == 0) {
                const int row = C::kQnr ? tok : tok * C::kHeads;
                issue_q012<C>(maps, sm, row);
                issue_q_r3<C>(maps, sm, row);
            }
        }
        for (int unit = 0; pair < end_pair || unit > 0; ++unit) {
            const bool cur_more = pair < end_pair;
            PairMap nxt_pm = {0, false};
            int next_row = 0;
            bool has_next = false;
            if (cur_more) {
                uint4 qv[C::kQVecs];
                if constexpr (C::kQnr) {
                    if (freq_lane<C>(t))
                        load_freqs<C>(p, sm.qfreq[unit % 2], qpos, t);
                } else {
                    if (freq_lane<C>(t))
                        load_postmix_freqs<C>(p, sm.qfreq[unit % 2], qpos, t);
                }
                fetch_q4<C>(sm, unit, t, qv);
                if constexpr (C::kQnr) {
                    qo_norm_rope<C>(p, sm, t, unit % 2, qv);
                } else {
                    if (freq_lane<C>(t))
                        asm volatile("cp.async.wait_all;" ::: "memory");
                    qo_sync_after<C>(xor_words(qv, C::kQVecs));
                }
                if (unit > 0) {
                    qo_wait<C>(&sm.q_empty, (unit - 1) & 1, t);
                    tcgen05_after_thread_sync();
                }
                store_q<C>(sm, lane_base, t, qv);
                ++pair;
                has_next = pair < end_pair;
                if (has_next) {
                    nxt_pm = pair_map<C>(p, pair);
                    const int ntok = q_tok_map(nxt_pm);
                    if (t == 0) {
                        next_row = C::kQnr ? ntok : ntok * C::kHeads;
                        issue_q012<C>(maps, sm, next_row);
                        if (unit == 0) issue_q_r3<C>(maps, sm, next_row);
                    }
                    if (freq_lane<C>(t)) {
                        qpos = C::kQnr ? load_pos(p, ntok)
                                       : load_postmix_pos(p, ntok);
                    }
                }
            }
            if (unit > 0) {
                const int b = (unit - 1) % 2;
                cutlass::arch::ClusterBarrier::wait(&sm.ml_full[b],
                                                    ((unit - 1) / 2) & 1);
                const float2 own = sm.ml[b][t], other = sm.ml[b][t ^ C::kHeads];
                __syncwarp();
                if (t % C::kWarp == 0)
                    cutlass::arch::ClusterBarrier::arrive(&sm.ml_empty[b]);
                const float m = own.x, sum = own.y + other.y;
                const bool lone = cta == 1 && !prev_pm.has_b;
                const float scale =
                    sum > 0.0f ? 1.0f / (sum + exp2f(sink_log2 - m)) : 0.0f;
                cutlass::arch::ClusterBarrier::wait(&sm.o_full, (unit - 1) & 1);
                tcgen05_after_thread_sync();
                store_out_rows<C>(p, maps, sm, prev_pm.a, prev_pm.has_b, cta,
                                  lane_base, t, b, scale, !lone, has_next,
                                  next_row);
            }
            if (!cur_more) break;
            prev_pm = pm;
            pm = nxt_pm;
        }
    } else {
        UnitCursor cur = start_cursor<C>(p, sm);
        Unit u, prev;
        bool more = false;
        int unit = 0;
        constexpr bool kQst = C::kQst;
        const auto q_tok = [&](const Unit& v) {
            return v.g.a + (cta == 1 && !v.g.has_b ? 0 : cta);
        };
        // The TMA row of a unit's Q (kQnr: the token, for the 3D map).
        const auto q_row = [&](const Unit& v) {
            return C::kQnr ? q_tok(v) : q_tok(v) * C::kHeads;
        };
        int qpos = 0;
        const auto next_pos = [&](bool known, const Unit& v) {
            if constexpr (C::kQnr || C::kPostmix) {
                if (known && freq_lane<C>(t)) {
                    qpos = C::kQnr ? load_pos(p, q_tok(v))
                                   : load_postmix_pos(p, q_tok(v));
                }
            }
        };
        if constexpr (C::kPostmix) {
            more = cur.left > 0;
            if (more && freq_lane<C>(t)) {
                const int tok = q_tok_map(pair_map<C>(p, cur.pair));
                qpos = C::kQnr ? load_pos(p, tok) : load_postmix_pos(p, tok);
            }
        } else {
            more = cur.next<C>(p, sm.unit_lens, u);
            next_pos(more, u);
        }
        if constexpr (kQst) {
            if (more && t == 0) {
                const int row = q_row(u);
                issue_q<C>(maps, sm, row, 0);
                issue_q<C>(maps, sm, row, 1);
            }
        }
        for (; more || unit > 0; ++unit) {
            Unit nxt;
            bool more_n = false;
            const bool cur_more = more;
            if (cur_more) {
                // Unit u's Q loads while the previous unit runs.
                uint4 qv[C::kQVecs];
                if constexpr (C::kQnr) {
                    if (freq_lane<C>(t))
                        load_freqs<C>(p, sm.qfreq[unit % 2], qpos, t);
                } else if constexpr (C::kPostmix) {
                    if (freq_lane<C>(t))
                        load_postmix_freqs<C>(p, sm.qfreq[unit % 2], qpos, t);
                }
                // A lone token's CTA 1 loads the valid token to balance Q
                // barriers.
                if constexpr (kQst) {
                    fetch_q2<C>(maps, sm, t == 0 ? q_row(u) : 0, t, qv);
                    more_n = cur.next<C>(p, sm.unit_lens, nxt);
                    if (more_n && t == 0) {
                        const int nrow = q_row(nxt);
                        issue_q<C>(maps, sm, nrow, 0);
                        issue_q<C>(maps, sm, nrow, 1);
                    }
                    next_pos(more_n, nxt);
                } else if constexpr (C::kPostmix) {
                    int pm_row = 0;
                    if (t == 0) {
                        const int tok = q_tok_map(pair_map<C>(p, cur.pair));
                        pm_row = C::kQnr ? tok : tok * C::kHeads;
                        issue_q_pm<C>(maps, sm, pm_row, 0);
                        issue_q_pm<C>(maps, sm, pm_row, 1);
                    }
                    fetch_q_db_read<C>(maps, sm, pm_row, t, qv);
                } else {
                    fetch_q<C>(maps, sm, t == 0 ? q_row(u) : 0, t, qv);
                }
                if constexpr (C::kQnr) {
                    qo_norm_rope<C>(p, sm, t, unit % 2, qv);
                } else if constexpr (C::kPostmix) {
                    if (freq_lane<C>(t))
                        asm volatile("cp.async.wait_all;" ::: "memory");
                    cutlass::arch::fence_view_async_shared();
                    qo_sync_after<C>(
                        xor_words(qv + (C::kQoRounds - 1) * C::kChunksPerBox,
                                  C::kChunksPerBox));
                }
                if (unit > 0) {
                    qo_wait<C>(&sm.q_empty, (unit - 1) & 1, t);
                    tcgen05_after_thread_sync();
                }
                store_q<C>(sm, lane_base, t, qv);
                if constexpr (C::kPostmix) {
                    // Resolve current unit & next qpos after store_q (qv dead,
                    // qk_warp running, before store_o STGs).
                    cur.next<C>(p, sm.unit_lens, u);
                    if (cur.left > 0 && freq_lane<C>(t)) {
                        const int ntok = q_tok_map(pair_map<C>(p, cur.pair));
                        qpos = C::kQnr ? load_pos(p, ntok)
                                       : load_postmix_pos(p, ntok);
                    }
                }
            }
            if (unit > 0) {
                store_o<C>(p, maps, sm, prev, unit - 1, cta, cluster, lane_base,
                           t, sink_log2);
            }
            if (!cur_more) break;
            prev = u;
            if constexpr (kQst) {
                more = more_n;
                if (more) u = nxt;
            } else if constexpr (C::kPostmix) {
                more = cur.left > 0;
            } else {
                more = cur.next<C>(p, sm.unit_lens, u);
                next_pos(more, u);
            }
        }
    }
    if constexpr (C::kPostmix) {
        const int rows = p.groups * p.tokens;
        const int aligned_rows =
            (rows + mxfp8::kAtomRows - 1) / mxfp8::kAtomRows * mxfp8::kAtomRows;
        const int kb_dim = (C::kHeads / p.groups) * C::kDim / mxfp8::kGroup;
        const int words_per_row = kb_dim / mxfp8::kAtomCols;
        const int pad_words = (aligned_rows - rows) * words_per_row;
        for (int i = int(blockIdx.x) * C::kWarpGroup + t; i < pad_words;
             i += int(gridDim.x) * C::kWarpGroup) {
            *reinterpret_cast<uint32_t*>(
                p.out_sf + mxfp8::sf_atom_offset(
                               rows + i / words_per_row,
                               i % words_per_row * mxfp8::kAtomCols, kb_dim)) =
                0;
        }
    }
    if (t == 0) bulk_wait_all();
}

}  // namespace halops::mla::prefill_pair
