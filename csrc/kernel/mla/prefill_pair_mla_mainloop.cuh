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

#include <cuda_fp8.h>
#include <cutlass/arch/barrier.h>

#include <cute/arch/copy_sm80.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <cute/arch/mma_sm100_desc.hpp>

#include "kernel/mla/mla_intrinsics.cuh"
#include "kernel/mla/prefill_pair_mla_scheduler.cuh"

namespace halops::mla::prefill_pair {

// SW128 bf16 UMMA descriptor: K-major (QK^T) or MN-major (PV) operand.
template <class C, cute::UMMA::Major kMajor>
CUTE_DEVICE uint64_t sw128_desc(const void* p) {
    using namespace cute;
    using E = cutlass::bfloat16_t;
    constexpr int kRowElems = C::kRowPitch / sizeof(E);
    const auto ptr = make_smem_ptr(static_cast<const E*>(p));
    if constexpr (kMajor == UMMA::Major::K) {
        return UMMA::make_umma_desc<UMMA::Major::K>(make_tensor(
            ptr, tile_to_shape(UMMA::Layout_K_SW128_Atom<E>{},
                               Shape<Int<C::kTile>, Int<kRowElems>>{})));
    } else {
        return UMMA::make_umma_desc<UMMA::Major::MN>(make_tensor(
            ptr, tile_to_shape(UMMA::Layout_MN_SW128_Atom<E>{},
                               Shape<Int<C::kPvN / 2>, Int<C::kTile>>{},
                               Step<_2, _1>{})));
    }
}

template <class C, int N, cute::UMMA::Major BMajor>
CUTE_DEVICE uint64_t instr_desc() {
    return cute::UMMA::make_runtime_instr_desc<
        cutlass::bfloat16_t, cutlass::bfloat16_t, float, 2 * C::kHeads, N,
        cute::UMMA::Major::K, BMajor>();
}

// 2-CTA bf16 UMMA (M = 2 x 64 heads), A from TMEM (QK^T) or smem (PV).
template <class C, int N, cute::UMMA::Major BMajor>
using UmmaTs =
    cute::SM100_MMA_F16BF16_2x1SM_TS<cutlass::bfloat16_t, cutlass::bfloat16_t,
                                     float, 2 * C::kHeads, N,
                                     cute::UMMA::Major::K, BMajor>;
template <class C, int N, cute::UMMA::Major BMajor>
using UmmaSs =
    cute::SM100_MMA_F16BF16_2x1SM_SS<cutlass::bfloat16_t, cutlass::bfloat16_t,
                                     float, 2 * C::kHeads, N,
                                     cute::UMMA::Major::K, BMajor>;

// Row r and its swizzled 16-byte chunk c in a SW128 tile of 8-row atoms.
template <class C>
CUTE_DEVICE int row_offset(int r) {
    return (r / C::kAtomRows) * C::kAtomBytes +
           (r % C::kAtomRows) * C::kRowPitch;
}
template <class C>
CUTE_DEVICE int sw128_offset(int r, int c) {
    return row_offset<C>(r) + (c ^ (r % C::kAtomRows)) * C::kChunk;
}

template <class C>
CUTE_DEVICE uint4 dequant8(uint32_t lo, uint32_t hi, uint8_t e8) {
    const uint32_t raw[2] = {lo, hi};
    const auto* f8 = reinterpret_cast<const __nv_fp8x2_e4m3*>(raw);
    const nv_bfloat16 scale =
        __ushort_as_bfloat16(uint16_t(e8) << C::kBf16Mant);
    uint4 out;
    auto* o = reinterpret_cast<nv_bfloat162*>(&out);
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < C::kElemsPerChunk / 2; ++i) {
        o[i] = fp8x2_to_bf16x2_with_scale(f8[i], scale);
    }
    return out;
}

// One e4m3 scale byte as a bf16 pair.  Exact: e4m3 has a 3-bit mantissa.
CUTE_DEVICE nv_bfloat162 e4m3_to_bf16x2(uint8_t sb) {
    uint32_t bf;
    const uint16_t h = uint16_t(sb) | (uint16_t(sb) << 8);
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(bf) : "h"(h));
    return *reinterpret_cast<const nv_bfloat162*>(&bf);
}

// 8x e2m1 (packed in 32 bits, low nibble = even dim) -> 8x bf16, times one
// e4m3 scale.  `.B0-.B3` selects the source byte inside F2FP, so no PRMTs.
// Exact in bf16: e2m1 has a 1-bit and e4m3 a 3-bit mantissa.
CUTE_DEVICE uint4 dequant_fp4_8(uint32_t packed, uint8_t sb) {
    uint32_t o0, o1, o2, o3;
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.bf16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.bf16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.bf16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.bf16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(o0), "=r"(o1), "=r"(o2), "=r"(o3)
        : "r"(packed));
    const nv_bfloat162 s = e4m3_to_bf16x2(sb);
    uint4 out;
    auto* v = reinterpret_cast<nv_bfloat162*>(&out);
    v[0] = __hmul2(*reinterpret_cast<const nv_bfloat162*>(&o0), s);
    v[1] = __hmul2(*reinterpret_cast<const nv_bfloat162*>(&o1), s);
    v[2] = __hmul2(*reinterpret_cast<const nv_bfloat162*>(&o2), s);
    v[3] = __hmul2(*reinterpret_cast<const nv_bfloat162*>(&o3), s);
    return out;
}

// Index warp w resolves keys [32w, 32w + 32) of each tile; its keys load from
// the workspace by TMA.  A token's rows in a segment are contiguous from its
// first one, so no per-key index is read.
struct KeyRaw {
    bool in_a, in_b;  // the key is in a's / b's list
    int seg;
    int bf;  // the tile's first bf16 row
};

template <class C>
CUTE_DEVICE void index_warp(const PairMlaParams& p, const PairMlaMaps& maps,
                            typename C::Smem& sm, int cta, int w, int lane) {
    const int j = w * C::kWarp + lane;
    UnitCursor ahead = start_cursor<C>(p, sm);
    Unit au;
    int a_left = 0, a_tile = 0;
    int bf_row[2] = {-1, -1};  // [seg] the unit's first bf16 row
    const auto fetch = [&](KeyRaw& r, int slot) {
        if (a_left == 0 && ahead.next<C>(p, sm.unit_lens, au)) {
            a_left = au.n;
            a_tile = au.off;
            // A non-empty segment's rows start at its first list entry, b's
            // when a's list is empty (an odd token at position 0).
            const int n[2] = {au.g.n_c4, au.g.n_s};
            CUTLASS_PRAGMA_UNROLL
            for (int seg = 0; seg < 2; ++seg) {
                const int t = au.g.a + (au.g.len[seg][0] == 0);
                if (n[seg] > 0) bf_row[seg] = __ldg(p.row0[seg] + t);
            }
        }
        r = {false, false, 1, -1};
        if (a_left > 0) {
            const int pos = a_tile * C::kTile + j;
            const int seg = pos < au.g.n_c4 ? 0 : 1;
            const int u = pos - seg * au.g.n_c4;  // position in its segment
            // c128: a's list is a prefix of b's.  SWA (oldest first): a's
            // window leads and b's covers u in [la + shift - lb, la + shift).
            const int la = au.g.len[seg][0], lb = au.g.len[seg][1];
            const int first_b = max(la + p.swa_shift - lb, 0);
            r = {u < la,
                 seg == 0 || la == 0 ? u < lb
                                     : u >= first_b && u < la + p.swa_shift,
                 seg, bf_row[seg] + u - j};  // u - j: the tile's start
            ++a_tile;
            --a_left;
        }
    };
    const int n = sm.start[2];
    KeyRaw ring[C::kIndexDepth];
    CUTLASS_PRAGMA_UNROLL
    for (int k = 0; k < C::kIndexDepth; ++k) fetch(ring[k], k);
    const auto step = [&](int i, KeyRaw& r, int slot) {
        const uint32_t valid = __ballot_sync(~0u, cta == 0 ? r.in_a : r.in_b);
        const uint32_t has = __ballot_sync(~0u, r.in_a || r.in_b);
        const int is = i % C::kIdxStages;
        cutlass::arch::ClusterBarrier::wait(&sm.idx_empty[is],
                                            ((i / C::kIdxStages) & 1) ^ 1);
        if (lane == 0) {
            sm.valid[is][w] = valid;
            sm.any[is][w] = has;
            cutlass::arch::ClusterBarrier::arrive(&sm.idx_full[is]);
        }
        // The tile's stage is free once PV(i - kKvStages) is done.
        const int s = i % C::kKvStages;
        cutlass::arch::ClusterBarrier::wait(&sm.kv_empty[s],
                                            ((i / C::kKvStages) & 1) ^ 1);
        if (lane == 0) {
            const uint64_t l2_hint =
                r.seg == 0 ? C::kC128L2Hint : C::kSwaL2Hint;
            cutlass::arch::ClusterTransactionBarrier::arrive_and_expect_tx(
                &sm.raw_full[s],
                C::kWarp * C::kHalfDims * int(sizeof(__nv_bfloat16)));
            CUTLASS_PRAGMA_UNROLL
            for (int b = 0; b < C::kLocalBlocks; ++b) {
                cute::SM90_TMA_LOAD_2D::copy(
                    &maps.bf16, &sm.raw_full[s], l2_hint,
                    sm.kv[s] + b * C::kBlockBytes + row_offset<C>(w * C::kWarp),
                    cta * C::kHalfDims + b * C::kBlockDims,
                    r.bf + w * C::kWarp);
            }
        }
        __syncwarp();
        fetch(r, slot);
    };
#pragma unroll 1
    for (int i = 0; i < n; ++i) {
        step(i, ring[0], i % C::kIndexDepth);
        const KeyRaw r = ring[0];
        CUTLASS_PRAGMA_UNROLL
        for (int k = 0; k + 1 < C::kIndexDepth; ++k) ring[k] = ring[k + 1];
        ring[C::kIndexDepth - 1] = r;
    }
}

// s + x * x for the low (H = 0) or high bf16 of w, as one exact FFMA.
template <int H>
CUTE_DEVICE float square_add(uint32_t w, float s) {
    float d;
    if constexpr (H == 0) {
        asm("{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, %1;\n\t"
            "fma.rn.f32.bf16 %0, l, l, %2;\n\t}"
            : "=f"(d)
            : "r"(w), "f"(s));
    } else {
        asm("{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, %1;\n\t"
            "fma.rn.f32.bf16 %0, h, h, %2;\n\t}"
            : "=f"(d)
            : "r"(w), "f"(s));
    }
    return d;
}

CUTE_DEVICE float square_chain(const uint4& c, float s) {
    const uint32_t w[4] = {c.x, c.y, c.z, c.w};
    CUTLASS_PRAGMA_UNROLL
    for (int k = 0; k < 4; ++k) s = square_add<1>(w[k], square_add<0>(w[k], s));
    return s;
}

// (xr, xi) * (fr, fi), rounded as the reference.
CUTE_DEVICE void rope_pair(uint32_t& w, float fr, float fi) {
    const float xr = bf16_lo(w), xi = bf16_hi(w);
    float re;
    asm("{\n\t.reg .f32 m;\n\tmul.rn.f32 m, %1, %2;\n\tneg.f32 m, m;\n\t"
        "fma.rn.f32 %0, %3, %4, m;\n\t}"
        : "=f"(re)
        : "f"(xi), "f"(fi), "f"(xr), "f"(fr));
    w = pack_bf16_rn(re, fma_rn_f32(xr, fi, mul_rn_f32(xi, fr)));
}

// A masked-out NaN still contaminates PV: clear unused workspace rows.
template <class C>
CUTE_DEVICE void zero_invalid_rows(typename C::Smem& sm, int s,
                                   const uint32_t (&any)[2], int t) {
    if ((any[0] & any[1]) != ~0u) {
        constexpr int kRowChunks = C::kRowPitch / C::kChunk;
        constexpr int kBlockChunks = C::kTile * kRowChunks;
        CUTLASS_PRAGMA_UNROLL
        for (int e = t; e < C::kLocalBlocks * kBlockChunks;
             e += C::kWarpGroup) {
            const int row = e % kBlockChunks / kRowChunks;
            if ((any[row / C::kWarp] >> (row % C::kWarp)) & 1) continue;
            *reinterpret_cast<uint4*>(
                sm.kv[s] + e / kBlockChunks * C::kBlockBytes +
                row_offset<C>(row) + e % kRowChunks * C::kChunk) =
                make_uint4(0, 0, 0, 0);
        }
        cutlass::arch::fence_view_async_shared();
    }
}

// Relays the KV stage barriers: the workspace tiles land in their final
// swizzled layout by TMA.
template <class C>
CUTE_DEVICE void relay_wg(typename C::Smem& sm, int n, int t) {
    for (int i = 0; i < n; ++i) {
        const int s = i % C::kKvStages, is = i % C::kIdxStages;
        cutlass::arch::ClusterBarrier::wait(&sm.idx_full[is],
                                            (i / C::kIdxStages) & 1);
        const uint32_t any[2] = {sm.any[is][0], sm.any[is][1]};
        cutlass::arch::ClusterBarrier::wait(&sm.raw_full[s],
                                            (i / C::kKvStages) & 1);
        zero_invalid_rows<C>(sm, s, any, t);
        __syncwarp();
        if (t % C::kWarp == 0) {
            cutlass::arch::ClusterBarrier::arrive(&sm.idx_empty[is]);
            cutlass::arch::ClusterBarrier::arrive(&sm.kv_full[s], 0, 1);
        }
    }
}

// QK^T(i) into S buffer i & 1 once stage i has landed and S(i - 2) was read.
template <class C>
CUTE_DEVICE void qk_warp(const PairMlaParams& p, typename C::Smem& sm,
                         uint32_t tmem) {
    using Mma = UmmaTs<C, 2 * C::kTile, cute::UMMA::Major::K>;
    const uint64_t idesc = instr_desc<C, 2 * C::kTile, cute::UMMA::Major::K>();
    UnitCursor cur = start_cursor<C>(p, sm);
    Unit u;
    for (int i = 0, unit = 0; cur.next<C>(p, sm.unit_lens, u); ++unit) {
        cutlass::arch::ClusterBarrier::wait(&sm.q_full, unit & 1);
        for (int k = 0; k < u.n; ++k, ++i) {
            const int s = i % C::kKvStages, sb = i % 2;
            cutlass::arch::ClusterBarrier::wait(&sm.kv_full[s],
                                                (i / C::kKvStages) & 1);
            cutlass::arch::ClusterBarrier::wait(&sm.s_empty[sb],
                                                ((i / 2) & 1) ^ 1);
            tcgen05_after_thread_sync();
            CUTLASS_PRAGMA_UNROLL
            for (int ks = 0; ks < C::kQkSteps; ++ks) {
                Mma::fma(
                    tmem + C::kTmemQ + ks * C::kUmmaK / 2,
                    sw128_desc<C, cute::UMMA::Major::K>(
                        sm.kv[s] + ks / C::kKStepsPerBlock * C::kBlockBytes +
                        ks % C::kKStepsPerBlock * C::kKStepBytes),
                    tmem + C::kTmemS + sb * C::kTmemSCols, ks > 0, idesc);
            }
            cutlass::arch::umma_arrive_multicast_2x1SM(&sm.s_full[sb],
                                                       C::kBothCtas);
            if (k == u.n - 1) {
                cutlass::arch::umma_arrive_multicast_2x1SM(&sm.q_empty,
                                                           C::kBothCtas);
            }
        }
    }
}

// PV(i) once P(i) is written; it frees the KV stage and the P buffer.
template <class C>
CUTE_DEVICE void pv_warp(const PairMlaParams& p, typename C::Smem& sm,
                         uint32_t tmem) {
    using Mma = UmmaSs<C, C::kPvN, cute::UMMA::Major::MN>;
    const uint64_t idesc = instr_desc<C, C::kPvN, cute::UMMA::Major::MN>();
    UnitCursor cur = start_cursor<C>(p, sm);
    Unit u;
    for (int i = 0, unit = 0; cur.next<C>(p, sm.unit_lens, u); ++unit) {
        for (int k = 0; k < u.n; ++k, ++i) {
            const int s = i % C::kKvStages, pb = i % 2;
            cutlass::arch::ClusterBarrier::wait(&sm.p_full[pb], (i / 2) & 1);
            CUTLASS_PRAGMA_UNROLL
            for (int m = 0; m < C::kPvMmas; ++m) {
                if (k == 0 && unit > 0)
                    cutlass::arch::ClusterBarrier::wait(&sm.o_empty[m],
                                                        (unit - 1) & 1);
                tcgen05_after_thread_sync();
                CUTLASS_PRAGMA_UNROLL
                for (int ks = 0; ks < C::kPvSteps; ++ks) {
                    Mma::fma(
                        sw128_desc<C, cute::UMMA::Major::K>(
                            sm.p[pb] + ks * C::kKStepBytes),
                        sw128_desc<C, cute::UMMA::Major::MN>(
                            sm.kv[s] + m * C::kPvBlocksPerMma * C::kBlockBytes +
                            ks * C::kUmmaK * C::kRowPitch),
                        tmem + C::kTmemO + m * C::kPvN / 2, k > 0 || ks > 0,
                        idesc);
                }
                __syncwarp();
            }
            cutlass::arch::umma_arrive_multicast_2x1SM(&sm.pv_done[pb],
                                                       C::kBothCtas);
            cutlass::arch::umma_arrive_multicast_2x1SM(&sm.kv_empty[s],
                                                       C::kBothCtas);
            if (k == u.n - 1) {
                cutlass::arch::umma_arrive_multicast_2x1SM(&sm.o_full,
                                                           C::kBothCtas);
                if constexpr (C::kPostmix) {
                    if (C::kQst || !u.split) {
                        CUTLASS_PRAGMA_UNROLL
                        for (int batch = 0; batch < 2; ++batch) {
                            cutlass::arch::ClusterBarrier::wait(
                                &sm.pm_stage_ready, batch);
                            tcgen05_after_thread_sync();
                            CUTLASS_PRAGMA_UNROLL
                            for (int ks = 0; ks < C::kPvSteps; ++ks) {
                                Mma::fma(sw128_desc<C, cute::UMMA::Major::K>(
                                             sm.pm.mix + ks * C::kKStepBytes),
                                         sw128_desc<C, cute::UMMA::Major::MN>(
                                             sm.qo_stage[0] +
                                             ks * C::kUmmaK * C::kRowPitch),
                                         tmem + C::kTmemO, ks > 0, idesc);
                            }
                            __syncwarp();
                            cutlass::arch::umma_arrive_multicast_2x1SM(
                                &sm.pm_done[0], C::kBothCtas);
                            CUTLASS_PRAGMA_UNROLL
                            for (int ks = 0; ks < C::kPvSteps; ++ks) {
                                Mma::fma(sw128_desc<C, cute::UMMA::Major::K>(
                                             sm.pm.mix + ks * C::kKStepBytes),
                                         sw128_desc<C, cute::UMMA::Major::MN>(
                                             sm.pm.stage2[0] +
                                             ks * C::kUmmaK * C::kRowPitch),
                                         tmem + C::kTmemO + C::kOHalf, ks > 0,
                                         idesc);
                            }
                            __syncwarp();
                            cutlass::arch::umma_arrive_multicast_2x1SM(
                                &sm.pm_done[1], C::kBothCtas);
                        }
                    }
                }
            }
        }
    }
}

// Softmax thread t owns TMEM lane t (head t % 64, dims half t / 64).
template <class C>
CUTE_DEVICE void pair_sync(int t) {
    cutlass::arch::NamedBarrier::sync(2 * C::kWarp,
                                      C::kPairBar + t / C::kWarp % 2);
}

template <class C>
CUTE_DEVICE void wait_pv(typename C::Smem& sm, int j) {
    cutlass::arch::ClusterBarrier::wait(&sm.pv_done[j % 2], (j / 2) & 1);
}

// Online softmax of tile i, adding the partner lane's partial S.
template <class C>
CUTE_DEVICE void softmax_tile(const PairMlaParams& p, typename C::Smem& sm,
                              int i, int k, uint32_t lane_base, int t, int b,
                              float& m, float& l) {
    const int head = t % C::kHeads, half = t / C::kHeads;
    // kQnr: scores also scale by the head's 1 / rms.
    const float scale_log2 = C::kQnr ? sm.rs[b][head] : p.scale_log2;
    const int is = i % C::kIdxStages, sb = i % 2;
    constexpr int kQuads = C::kHalf / 4;
    const uint32_t ph_idx = (i / C::kIdxStages) & 1, ph_s = (i / 2) & 1;
    const bool idx_ok =
        cutlass::arch::ClusterBarrier::test_wait(&sm.idx_full[is], ph_idx, 1);
    const bool s_ok =
        cutlass::arch::ClusterBarrier::test_wait(&sm.s_full[sb], ph_s, 1);
    const bool pv_ok = cutlass::arch::ClusterBarrier::test_wait(
        &sm.pv_done[sb], ph_s ^ 1, i > 1);
    if (!idx_ok) cutlass::arch::ClusterBarrier::wait(&sm.idx_full[is], ph_idx);
    // Valid word `half` holds this thread's keys [half * kHalf, +kHalf).
    static_assert(C::kHalf == C::kWarp, "one valid word per half");
    const uint32_t valid = sm.valid[is][half];
    if (!s_ok) cutlass::arch::ClusterBarrier::wait(&sm.s_full[sb], ph_s);
    tcgen05_after_thread_sync();
    // xchg rows are swizzled by chunk to spread accesses over the banks.
    float4* const peer = reinterpret_cast<float4*>(sm.xchg[t ^ C::kHeads]);
    float own[C::kHalf], other[C::kHalf];
    tmem_ld_32dp32bNx<C::kHalf>(
        lane_base + C::kTmemS + sb * C::kTmemSCols + (half ^ 1) * C::kHalf,
        other);
    tmem_ld_32dp32bNx<C::kHalf>(
        lane_base + C::kTmemS + sb * C::kTmemSCols + half * C::kHalf, own);
    cutlass::arch::fence_view_async_tmem_load();
    CUTLASS_PRAGMA_UNROLL
    for (int q = 0; q < kQuads; ++q) {
        peer[q ^ (t % kQuads)] = make_float4(
            other[4 * q], other[4 * q + 1], other[4 * q + 2], other[4 * q + 3]);
    }
    tcgen05_before_thread_sync();
    __syncwarp();
    if (t % C::kWarp == 0) {
        cutlass::arch::ClusterBarrier::arrive(&sm.s_empty[sb], 0, 1);
        cutlass::arch::ClusterBarrier::arrive(&sm.idx_empty[is]);
    }
    pair_sync<C>(t);
    const float4* const got = reinterpret_cast<const float4*>(sm.xchg[t]);
    float2* const own2 = reinterpret_cast<float2*>(own);
    CUTLASS_PRAGMA_UNROLL
    for (int q = 0; q < kQuads; ++q) {
        const float4 v = got[q ^ ((t ^ C::kHeads) % kQuads)];
        own2[2 * q] = __fadd2_rn(own2[2 * q], make_float2(v.x, v.y));
        own2[2 * q + 1] = __fadd2_rn(own2[2 * q + 1], make_float2(v.z, v.w));
    }
    if (valid != ~0u) {
        CUTLASS_PRAGMA_UNROLL
        for (int c = 0; c < C::kHalf; ++c) {
            if (!((valid >> c) & 1)) own[c] = -CUDART_INF_F;
        }
    }
    float mx[C::kHalf / 2];
    CUTLASS_PRAGMA_UNROLL
    for (int c = 0; c < C::kHalf / 2; ++c)
        mx[c] = fmaxf(own[2 * c], own[2 * c + 1]);
    CUTLASS_PRAGMA_UNROLL
    for (int w = C::kHalf / 4; w >= 1; w /= 2) {
        CUTLASS_PRAGMA_UNROLL
        for (int c = 0; c < w; ++c) mx[c] = fmaxf(mx[c], mx[c + w]);
    }
    const float local = mx[0] * scale_log2;
    sm.red[t] = local;
    pair_sync<C>(t);
    const float cur = fmaxf(local, sm.red[t ^ C::kHeads]);
    float factor = 1.0f;
    if (k == 0) {
        m = fmaxf(m, cur);
    } else if (__any_sync(~0u, cur - m > C::kRescaleLog2)) {
        const float m_new = fmaxf(m, cur);
        factor = exp2f(m - m_new);
        m = m_new;
    }
    float2 sum = make_float2(0.0f, 0.0f);
    uint32_t pk[C::kHalf / 2];
    const float2 scale2 = make_float2(scale_log2, scale_log2),
                 neg_m = make_float2(-m, -m);
    CUTLASS_PRAGMA_UNROLL
    for (int c = 0; c < C::kHalf; c += 2) {
        const float2 x = __ffma2_rn(own2[c / 2], scale2, neg_m);
        const float2 e = make_float2(exp2f(x.x), exp2f(x.y));
        sum = __fadd2_rn(sum, e);
        const nv_bfloat162 b2 = __floats2bfloat162_rn(e.x, e.y);
        pk[c / 2] = reinterpret_cast<const uint32_t&>(b2);
    }
    l = l * factor + (sum.x + sum.y);
    // P buffer i % 2 is free once PV(i - 2) is done; stage P before O-rescale
    // so SMEM writes overlap PV(i - 1) and pk[] registers die early.
    if (i > 1 && !pv_ok) wait_pv<C>(sm, i - 2);
    CUTLASS_PRAGMA_UNROLL
    for (int q = 0; q < C::kHalf / C::kElemsPerChunk; ++q) {
        *reinterpret_cast<uint4*>(
            sm.p[sb] +
            sw128_offset<C>(head, half * C::kHalf / C::kElemsPerChunk + q)) =
            reinterpret_cast<const uint4*>(pk)[q];
    }
    cutlass::arch::fence_view_async_shared();
    // O may be rescaled only after PV(i - 1).
    if (k > 0 && __any_sync(~0u, factor != 1.0f)) {
        wait_pv<C>(sm, i - 1);
        tcgen05_after_thread_sync();
        const float2 f2 = make_float2(factor, factor);
        CUTLASS_PRAGMA_UNROLL
        for (int c0 = 0; c0 < C::kHalfDims; c0 += C::kTmemLd) {
            float o[C::kTmemLd];
            tmem_ld_32dp32bNx_wait<C::kTmemLd>(lane_base + C::kTmemO + c0, o);
            float2* const o2 = reinterpret_cast<float2*>(o);
            CUTLASS_PRAGMA_UNROLL
            for (int c = 0; c < C::kTmemLd / 2; ++c)
                o2[c] = __fmul2_rn(o2[c], f2);
            tmem_st_32dp32bNx<C::kTmemLd>(lane_base + C::kTmemO + c0, o);
        }
        cutlass::arch::fence_view_async_tmem_store();
    }
    tcgen05_before_thread_sync();
    __syncwarp();
    if (t % C::kWarp == 0)
        cutlass::arch::ClusterBarrier::arrive(&sm.p_full[sb], 0, 1);
}

// Per unit: online softmax over its tiles, row max and sum to the Q/O WG.
template <class C>
CUTE_DEVICE void softmax_wg(const PairMlaParams& p, typename C::Smem& sm,
                            uint32_t tmem, int t) {
    const uint32_t lane_base = tmem + ((t / C::kWarp * C::kWarp) << 16);
    UnitCursor cur = start_cursor<C>(p, sm);
    Unit u;
    for (int i = 0, unit = 0; cur.next<C>(p, sm.unit_lens, u); ++unit) {
        const int b = unit % 2;
        if constexpr (C::kQnr)
            cutlass::arch::ClusterBarrier::wait(&sm.rs_full[b], (unit / 2) & 1);
        float m = C::kMaxInit, l = 0.0f;
        for (int k = 0; k < u.n; ++k, ++i) {
            softmax_tile<C>(p, sm, i, k, lane_base, t, b, m, l);
        }
        cutlass::arch::ClusterBarrier::wait(&sm.ml_empty[b],
                                            ((unit / 2) & 1) ^ 1);
        sm.ml[b][t] = make_float2(m, l);
        __syncwarp();
        if (t % C::kWarp == 0)
            cutlass::arch::ClusterBarrier::arrive(&sm.ml_full[b]);
    }
}

}  // namespace halops::mla::prefill_pair
