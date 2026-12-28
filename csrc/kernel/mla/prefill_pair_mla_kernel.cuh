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

#include <cutlass/arch/reg_reconfig.h>

#include <cstdio>
#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/tmem_allocator_sm100.hpp>

#include "common/pdl.cuh"
#include "kernel/mla/prefill_pair_mla_epilogue.cuh"

namespace halops::mla::prefill_pair {

template <class C>
CUTE_DEVICE void init_barriers(typename C::Smem& sm) {
    constexpr int kPairWarps =
        2 * C::kWarpsPerGroup;  // a warp group of both CTAs
    cutlass::arch::ClusterBarrier::init(&sm.q_full, kPairWarps);
    cutlass::arch::ClusterBarrier::init(&sm.q_empty, 1);
    cutlass::arch::ClusterBarrier::init(&sm.o_full, 1);
    for (int i = 0; i < C::kMergeBuf; ++i)
        cutlass::arch::ClusterBarrier::init(&sm.merge_full[i], 1);
    cutlass::arch::ClusterBarrier::init(&sm.qs_full, 1);
    if constexpr (C::kQst || C::kPostmix) {
        for (int b = 0; b < 2; ++b)
            cutlass::arch::ClusterBarrier::init(&sm.qb_full[b], 1);
    }
    if constexpr (C::kPostmix) {
        cutlass::arch::ClusterBarrier::init(&sm.pm_stage_ready, kPairWarps);
        for (int b = 0; b < 2; ++b)
            cutlass::arch::ClusterBarrier::init(&sm.pm_done[b], 1);
    }
    for (int b = 0; b < 2; ++b) {
        cutlass::arch::ClusterBarrier::init(&sm.o_empty[b], kPairWarps);
        cutlass::arch::ClusterBarrier::init(&sm.ml_full[b], C::kWarpsPerGroup);
        cutlass::arch::ClusterBarrier::init(&sm.ml_empty[b], C::kWarpsPerGroup);
        cutlass::arch::ClusterBarrier::init(&sm.rs_full[b],
                                            C::kWarpsPerGroup / 2);
        cutlass::arch::ClusterBarrier::init(&sm.s_full[b], 1);
        cutlass::arch::ClusterBarrier::init(&sm.s_empty[b], kPairWarps);
        cutlass::arch::ClusterBarrier::init(&sm.p_full[b], kPairWarps);
    }
    for (int b = 0; b < 4; ++b) {
        cutlass::arch::ClusterBarrier::init(&sm.pv_done[b], 1);
    }
    for (int s = 0; s < C::kIdxStages; ++s) {
        cutlass::arch::ClusterBarrier::init(&sm.idx_full[s], C::kIndexWarps);
        cutlass::arch::ClusterBarrier::init(
            &sm.idx_empty[s],
            C::kFp8Mma ? C::kWarpsPerGroup
                       : 2 * C::kWarpsPerGroup);  // softmax (+ KV relay in bf16)
    }
    for (int s = 0; s < C::kKvStages; ++s) {
        // Each index warp arrives with the TMA expect-tx of its 32 rows.
        cutlass::arch::ClusterBarrier::init(&sm.raw_full[s], C::kIndexWarps);
        cutlass::arch::ClusterBarrier::init(
            &sm.kv_full[s], C::kFp8Mma ? C::kIndexWarps : kPairWarps);
        cutlass::arch::ClusterBarrier::init(&sm.kv_empty[s], 1);
    }
    if constexpr (C::kFp8Mma) {
        for (int b = 0; b < 2; ++b) {
            cutlass::arch::ClusterBarrier::init(&sm.pp.m_ready[b],
                                                C::kWarpsPerGroup);
            cutlass::arch::ClusterBarrier::init(&sm.pp.m_free[b],
                                                C::kWarpsPerGroup);
            cutlass::arch::ClusterBarrier::init(&sm.pp.l_ready[b],
                                                C::kWarpsPerGroup);
            cutlass::arch::ClusterBarrier::init(&sm.pp.l_free[b],
                                                C::kWarpsPerGroup);
        }
    }
    cutlass::arch::fence_barrier_init();
}

// Warp groups: 0 softmax, 1 Q/O, 2 KV relay, 3 QK^T/PV/index.
template <class C>
CUTE_DEVICE void run_attention(const PairMlaParams& p,
                               const PairMlaMaps& maps) {
    extern __shared__ uint8_t smem_raw[];
    typename C::Smem& sm = *reinterpret_cast<typename C::Smem*>(
        smem_raw + (C::kAtomBytes -
                    cute::cast_smem_ptr_to_uint(smem_raw) % C::kAtomBytes) %
                       C::kAtomBytes);
    const int cta = cute::block_rank_in_cluster();
    const int cluster = blockIdx.x / 2;
    const int warp = __shfl_sync(~0u, threadIdx.x / C::kWarp, 0);
    const int lane = threadIdx.x % C::kWarp;
    const int wg = warp / C::kWarpsPerGroup;
    const int t = threadIdx.x % C::kWarpGroup;

    if (warp == C::kAllocWarp) {
        cute::TMEM::Allocator2Sm().allocate(C::kTmemCols, &sm.tmem_base);
        cute::TMEM::Allocator2Sm().release_allocation_lock();
    } else if (threadIdx.x == 0) {
        init_barriers<C>(sm);
    }
    // The sink is a weight: read before pdl_wait.
    const float sink_log2 =
        p.sink ? __ldg(p.sink + t % C::kHeads) * CUDART_L2E_F : -CUDART_INF_F;
    tcgen05_before_thread_sync();
    cute::cluster_sync();
    tcgen05_after_thread_sync();
    const uint32_t tmem = sm.tmem_base;

    pdl_wait();
    find_range<C>(p, sm, cluster);
    const int n = sm.start[2];
    if (wg == 0) {
        if constexpr (C::kFp8Mma) {
            if constexpr (C::kSoftmaxRegs < 128) {
                cutlass::arch::warpgroup_reg_dealloc<C::kSoftmaxRegs>();
            } else {
                cutlass::arch::warpgroup_reg_alloc<C::kSoftmaxRegs>();
            }
            softmax_wg_pp<C, 0>(p, sm, tmem, t);
        } else {
            cutlass::arch::warpgroup_reg_alloc<C::kSoftmaxRegs>();
            softmax_wg<C>(p, sm, tmem, t);
        }
    } else if (wg == 1) {
        cutlass::arch::warpgroup_reg_alloc<C::kQoRegs>();
        qo_wg<C>(p, maps, sm, tmem, sink_log2, cta, t, cluster);
    } else if (wg == 2) {
        if constexpr (C::kFp8Mma) {
            if constexpr (C::kSoftmaxRegs < 128) {
                cutlass::arch::warpgroup_reg_dealloc<C::kSoftmaxRegs>();
            } else {
                cutlass::arch::warpgroup_reg_alloc<C::kSoftmaxRegs>();
            }
            softmax_wg_pp<C, 1>(p, sm, tmem, t);
        } else {
            cutlass::arch::warpgroup_reg_dealloc<C::kRelayRegs>();
            relay_wg<C>(sm, n, t);
        }
    } else {
        cutlass::arch::warpgroup_reg_dealloc<C::kAuxRegs>();
        if (warp == C::kQkWarp) {
            if (cta == 0) qk_warp<C>(p, sm, tmem);
        } else if (warp == C::kPvWarp) {
            if (cta == 0) pv_warp<C>(p, sm, tmem);
        } else {
            static_assert(C::kIndexWarp + C::kIndexWarps ==
                          C::kThreads / C::kWarp);
            index_warp<C>(p, maps, sm, cta, warp - C::kIndexWarp, lane);
        }
    }
    pdl_trigger();
    tcgen05_before_thread_sync();
    cute::cluster_sync();
    if (warp == C::kAllocWarp) {
        tcgen05_after_thread_sync();
        cute::TMEM::Allocator2Sm().free(tmem, C::kTmemCols);
    }
}

// A 2-CTA cluster attends a token pair over the union of their KV lists;
// CTA c holds token c's Q and dims [256c, +256) of every key. A pair's keys
// stream as its c128 then SWA rows in 64-key tiles; a pair split over
// clusters is merged in store_o or by pair_mla_combine_kernel.
template <bool kQst, bool kQnr, bool kPostmix = false, class Dims = ModelDims,
          bool kFp8Mma = false>
static __global__ void __launch_bounds__(
    PairMlaTraits<Dims, KvFmtFp8, kFp8Mma>::kThreads, 1)
    pair_mla_kernel(const __grid_constant__ PairMlaParams p,
                    const __grid_constant__ PairMlaMaps maps) {
    run_attention<Cfg<kQst, kQnr, kPostmix, Dims, kFp8Mma>>(p, maps);
}

// Combine kernel: block (plane, cta, c) merges the parts of the pair split
// from cluster c.
template <class C>
static __global__ void pair_mla_combine_kernel(
    const __grid_constant__ PairMlaParams p) {
    __shared__ float red[C::kCombSplit][C::kWarpGroup][C::kPlaneCols];
    __shared__ float redmd[C::kCombSplit][C::kWarpGroup]
                          [2];  // (running max, denom)
    pdl_wait();
    const MergeJob j = p.jobs[blockIdx.z];
    const int cta = blockIdx.y;
    if (j.wn == 0 || (cta == 1 && !j.has_b)) return;
    const int pl = blockIdx.x;                    // plane [0, kPlanes)
    const int grp = threadIdx.x / C::kWarpGroup;  // part-group [0, kCombSplit)
    const int tsi = threadIdx.x % C::kWarpGroup;  // storage thread index
    const int head = tsi % C::kHeads, half = tsi / C::kHeads;
    const int total = *p.total_g;
    const int sched = *p.sched_g;
    const int first = cluster_of(sched, total, j.w0);
    const int last = cluster_of(sched, total, j.w0 + j.wn - 1);
    const float sink_log2 =
        p.sink ? __ldg(p.sink + head) * CUDART_L2E_F : -CUDART_INF_F;
    // A cluster with a non-empty range has a part in slot c * 2 + (c == first).
    const auto empty = [&](int c) {
        return range_lo(c + 1, total, sched) <= range_lo(c, total, sched);
    };
    const auto sid = [&](int c) { return c * 2 + (c == first); };
    // One online-softmax pass over this group's parts.
    float m = -CUDART_INF_F, den = 0.0f;
    float acc[C::kPlaneCols] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int c = first + grp; c <= last; c += C::kCombSplit) {
        if (empty(c)) continue;
        const float lse = __ldg(p.lse_part + part_row<C>(sid(c), cta, head));
        if (!(lse > -CUDART_INF_F)) continue;
        const float nm = fmaxf(m, lse);
        const float sc = exp2f(m - nm), e = exp2f(lse - nm);
        den = den * sc + e;
        const float4 v = *reinterpret_cast<const float4*>(
            p.o_part +
            (int64_t((sid(c) * 2 + cta) * C::kPlanes + pl) * C::kWarpGroup +
             tsi) *
                C::kPlaneCols);
        acc[0] = acc[0] * sc + e * v.x;
        acc[1] = acc[1] * sc + e * v.y;
        acc[2] = acc[2] * sc + e * v.z;
        acc[3] = acc[3] * sc + e * v.w;
        m = nm;
    }
    CUTLASS_PRAGMA_UNROLL
    for (int e = 0; e < C::kPlaneCols; ++e) red[grp][tsi][e] = acc[e];
    redmd[grp][tsi][0] = m;
    redmd[grp][tsi][1] = den;
    __syncthreads();
    if (grp != 0) return;
    // Merge the group partials with the sink (denominator only), normalize.
    float mx = sink_log2;
    CUTLASS_PRAGMA_UNROLL
    for (int g = 0; g < C::kCombSplit; ++g) mx = fmaxf(mx, redmd[g][tsi][0]);
    float dtot = sink_log2 > -CUDART_INF_F ? exp2f(sink_log2 - mx) : 0.0f;
    CUTLASS_PRAGMA_UNROLL
    for (int e = 0; e < C::kPlaneCols; ++e) acc[e] = 0.0f;
    CUTLASS_PRAGMA_UNROLL
    for (int g = 0; g < C::kCombSplit; ++g) {
        const float mg = redmd[g][tsi][0];
        const float sc = mg > -CUDART_INF_F ? exp2f(mg - mx) : 0.0f;
        dtot += redmd[g][tsi][1] * sc;
        CUTLASS_PRAGMA_UNROLL
        for (int e = 0; e < C::kPlaneCols; ++e) acc[e] += red[g][tsi][e] * sc;
    }
    const float inv = dtot > 0.0f ? 1.0f / dtot : 0.0f;
    CUTLASS_PRAGMA_UNROLL
    for (int e = 0; e < C::kPlaneCols; ++e) acc[e] *= inv;
    const int mh = pl / (C::kOHalf / C::kPlaneCols);
    const int q = pl % (C::kOHalf / C::kPlaneCols);
    const int dim = half * C::kHalfDims + mh * C::kOHalf + q * C::kPlaneCols;
    __nv_bfloat16* const out =
        p.out + (int64_t(j.a + cta) * C::kHeads + head) * C::kDim + dim;
    reinterpret_cast<nv_bfloat162*>(out)[0] =
        __floats2bfloat162_rn(acc[0], acc[1]);
    reinterpret_cast<nv_bfloat162*>(out)[1] =
        __floats2bfloat162_rn(acc[2], acc[3]);
    pdl_trigger();
}

// Native predq: per-token bases, c128 reference rows and the compact
// oldest-first SWA spans.

CUTE_DEVICE int c128_len(const PredqParams& p, int t) {
    return max(min(__ldg(p.len[0] + t), p.ld[0]), 0);
}

CUTE_DEVICE int2 request_tokens(const PredqParams& p, int r) {
    return {__ldg(p.cu_seqlens + r), __ldg(p.cu_seqlens + r + 1)};
}

CUTE_DEVICE int request_of(const PredqParams& p, int t) {
    int lo = 0, hi = p.n_req;  // last request r with cu_seqlens[r] <= t
    while (hi - lo > 1) {
        const int mid = (lo + hi) / 2;
        if (__ldg(p.cu_seqlens + mid) <= t)
            lo = mid;
        else
            hi = mid;
    }
    return lo;
}

CUTE_DEVICE int2 c128_span(const PredqParams& p, int r) {
    if (p.c128_cu_rows) {
        return {__ldg(p.c128_cu_rows + r), __ldg(p.c128_cu_rows + r + 1)};
    }
    const int base = r * p.c128_rows;
    return {base, base + p.c128_rows};
}

template <class C>
static __global__ void __launch_bounds__(PredqTraits::kThreads)
    predq_kernel(const __grid_constant__ PredqParams p) {
    pdl_wait();
    const int warp = threadIdx.x / C::kWarp, lane = threadIdx.x % C::kWarp;
    const int check_blocks =
        (p.tokens + PredqTraits::kWarps - 1) / PredqTraits::kWarps;
    if (int(blockIdx.x) < check_blocks) {
        bool warp_bad = false;
        const auto check = [&]() {
            const int t = blockIdx.x * PredqTraits::kWarps + warp;
            if (t >= p.tokens) return;
            const int r = request_of(p, t);
            const int2 tok = request_tokens(p, r);
            const int ref = tok.y - 1;
            const int len = c128_len(p, t);
            const int ref_len = c128_len(p, ref);
            const int2 cspan = c128_span(p, r);
            const int c_cap = cspan.y - cspan.x;
            const int raw0 = __ldg(p.len[0] + t), raw1 = __ldg(p.len[1] + t);
            const int sl = max(min(raw1, p.ld[1]), 0);
            if (lane == 0) {
                p.c128_base[t] = cspan.x;
                p.swa_base[t] = p.c128_total_rows + t * p.swa_shift +
                                r * (p.ld[1] - p.swa_shift) + p.ld[1] - sl;
            }
            // Raw lengths drive the c128 row reads: they must nest, fit the
            // index width, and fit the segment's tile-aligned workspace span.
            // Bad key ids need no check -- predq zeroes the row.
            const int ref_aligned =
                (ref_len + C::kTile - 1) / C::kTile * C::kTile;
            bool bad = len > ref_len || raw0 > p.ld[0] || raw1 > p.ld[1] ||
                       cspan.x < 0 || cspan.y > p.c128_total_rows ||
                       (cspan.x % C::kTile) != 0 || (c_cap % C::kTile) != 0 ||
                       ref_aligned > c_cap;
            if (t == 0 && p.c128_cu_rows &&
                (__ldg(p.c128_cu_rows) != 0 ||
                 __ldg(p.c128_cu_rows + p.n_req) != p.c128_total_rows)) {
                bad = true;
            }
            // Tail anchor: two loads catch a resized or shifted list.
            if (!bad && len > 0 && t != ref && lane == 0) {
                const int mine =
                    __ldg(p.idx[0] + int64_t(t) * p.ld[0] + len - 1);
                const int peer =
                    __ldg(p.idx[0] + int64_t(ref) * p.ld[0] + len - 1);
                bad = mine >= 0 && peer >= 0 && mine != peer;
            }
            warp_bad = __any_sync(~0u, bad);
        };
        check();
        // Not recoverable downstream: trap, and the error surfaces at sync.
        if (__syncthreads_or(warp_bad)) {
            if (threadIdx.x == 0) {
                printf(
                    "prefill_pair_mla: invalid KV metadata for tokens [%d, "
                    "%d): "
                    "a request's c128 lists must share one prefix and lengths "
                    "must fit the index width\n",
                    int(blockIdx.x) * PredqTraits::kWarps,
                    min(int(blockIdx.x + 1) * PredqTraits::kWarps, p.tokens));
            }
            __trap();
        }
        return;
    }
    const int64_t g =
        int64_t(blockIdx.x - check_blocks) * PredqTraits::kWarps + warp;
    const int64_t c_rows = p.c128_total_rows;
    if constexpr (C::kFp8Mma) {
        if (g >= c_rows + p.swa_rows + C::kTile) return;
        if (g >= c_rows + p.swa_rows) {
            uint4* const pad = reinterpret_cast<uint4*>(
                static_cast<uint8_t*>(p.c128_bf) + g * C::kDim * C::kElemBytes);
            pad[lane] = uint4{0, 0, 0, 0};
            return;
        }
    } else {
        if (g >= c_rows + p.swa_rows) return;
    }
    const int seg = g < c_rows ? 0 : 1;
    int key = -1;
    uint4* dst;
    if (seg == 0) {
        int r = 0, j = 0;
        if (p.c128_cu_rows) {
            if (lane == 0) {
                int lo = 0, hi = p.n_req;
                while (hi - lo > 1) {
                    const int mid = (lo + hi) / 2;
                    if (__ldg(p.c128_cu_rows + mid) <= int(g))
                        lo = mid;
                    else
                        hi = mid;
                }
                r = lo;
                j = int(g) - __ldg(p.c128_cu_rows + lo);
            }
            r = __shfl_sync(~0u, r, 0);
            j = __shfl_sync(~0u, j, 0);
        } else {
            r = int(g / p.c128_rows);
            j = int(g % p.c128_rows);
        }
        const int2 tok = request_tokens(p, r);
        dst = reinterpret_cast<uint4*>(static_cast<uint8_t*>(p.c128_bf) +
                                       g * C::kDim * C::kElemBytes);
        if (tok.y <= tok.x || j >= c128_len(p, tok.y - 1)) {
            if constexpr (C::kFp8Mma) dst[lane] = uint4{0, 0, 0, 0};
            return;
        }
        key = __ldg(p.idx[0] + int64_t(tok.y - 1) * p.ld[0] + j);
    } else {
        const int sw = int(g - c_rows);
        int lo = 0, hi = p.n_req;
        while (hi - lo > 1) {
            const int mid = (lo + hi) / 2;
            if (__ldg(p.cu_seqlens + mid) * p.swa_shift +
                    mid * (p.ld[1] - p.swa_shift) <=
                sw)
                lo = mid;
            else
                hi = mid;
        }
        const int2 tok = request_tokens(p, lo);
        const int s = p.swa_shift;
        const int j = sw - tok.x * s - lo * (p.ld[1] - s);
        // A request needs n_query * s + W - s shared rows, not n_query * W.
        // Recover a row from the earliest nonempty query containing it. This
        // also handles short initial windows and an empty first query.
        int t = tok.x + max((j - (p.ld[1] - 1) + s - 1) / s, 0);
        int slot = (t - tok.x) * s + p.ld[1] - 1 - j;
        for (; t < tok.y && slot < p.ld[1]; ++t, slot += s) {
            const int len = max(min(__ldg(p.len[1] + t), p.ld[1]), 0);
            if (slot < len) {
                const int candidate =
                    __ldg(p.idx[1] + int64_t(t) * p.ld[1] + slot);
                // A hole in one query must not erase another query's valid
                // use of the same chronological row.
                if (candidate >= 0 && candidate < p.pool_tokens[1]) {
                    key = candidate;
                    break;
                }
            }
        }
        dst = reinterpret_cast<uint4*>(static_cast<uint8_t*>(p.swa_bf) +
                                       int64_t(sw) * C::kDim * C::kElemBytes);
    }
    if (key < 0 || key >= p.pool_tokens[seg]) {
        dst[lane] = uint4{0, 0, 0, 0};
        if constexpr (!C::kFp8Mma) dst[lane + C::kWarp] = uint4{0, 0, 0, 0};
        return;
    }
    const int64_t page = key >> p.page_shift[seg];
    const int row = key & ((1 << p.page_shift[seg]) - 1);
    const uint8_t* const base = p.pool[seg] + page * p.pool_stride[seg];
    const uint8_t* const src = base + int64_t(row) * C::kRowBytes;
    if constexpr (C::kFp4) {
        // 32 lanes x (8 B codes + 1 e4m3 scale): one lane is 16 dims.
        // All 512 dims are quantized, rope included.
        static_assert(C::kDim / C::kQuantTile == C::kWarp);
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(src) + lane);
        const uint8_t sb =
            __ldg(base + (int64_t(1) << p.page_shift[seg]) * C::kRowBytes +
                  row * C::kSfBytes + lane);
        if constexpr (C::kFp8Mma) {
            const nv_bfloat162 kvs2 = __float2bfloat162_rn(C::kKvScale);
            dst[lane] = bf16_16_to_e4m3_16(
                scale_bf16_u4(dequant_fp4_8(raw.x, sb), kvs2),
                scale_bf16_u4(dequant_fp4_8(raw.y, sb), kvs2));
        } else {
            dst[2 * lane] = dequant_fp4_8(raw.x, sb);
            dst[2 * lane + 1] = dequant_fp4_8(raw.y, sb);
        }
    } else {
        constexpr int kFp8Lanes = C::kNope / C::kChunk;
        if (lane < kFp8Lanes) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(src) + lane);
            const uint8_t e8 =
                __ldg(base + (int64_t(1) << p.page_shift[seg]) * C::kRowBytes +
                      row * C::kSfBytes + lane * C::kChunk / C::kQuantTile);
            if constexpr (C::kFp8Mma) {
                const uint8_t e8_s =
                    e8 == 0 ? 0 : uint8_t(min(int(e8) + C::kKvScaleShift, 254));
                dst[lane] = dequant16_fp8<C>(raw, e8_s);
            } else {
                dst[2 * lane] = dequant8<C>(raw.x, raw.y, e8);
                dst[2 * lane + 1] = dequant8<C>(raw.z, raw.w, e8);
            }
        } else {
            const uint4* const rope =
                reinterpret_cast<const uint4*>(src + C::kNope);
            const int c = 2 * (lane - kFp8Lanes);
            if constexpr (C::kFp8Mma) {
                const nv_bfloat162 kvs2 = __float2bfloat162_rn(C::kKvScale);
                dst[lane] = bf16_16_to_e4m3_16(
                    scale_bf16_u4(__ldg(rope + c), kvs2),
                    scale_bf16_u4(__ldg(rope + c + 1), kvs2));
            } else {
                dst[2 * kFp8Lanes + c] = __ldg(rope + c);
                dst[2 * kFp8Lanes + c + 1] = __ldg(rope + c + 1);
            }
        }
    }
}

}  // namespace halops::mla::prefill_pair
