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

#include <cutlass/arch/barrier.h>
#include <math_constants.h>

#include <cute/config.hpp>

#include "common/pdl.cuh"
#include "common/ptx.cuh"
#include "kernel/mla/decode_pair_mla/intrinsics.cuh"
#include "kernel/mla/decode_pair_mla/kernel_schedule.cuh"
#include "kernel/mla/decode_pair_mla/params.cuh"
#include "kernel/mla/decode_pair_mla/traits.cuh"

namespace halops::mla::detail {

// Streams a token's Q boxes into registers via TMA and SW128 shared staging.
template <class C>
CUTE_DEVICE void fetch_q(const HcaMaps& maps, typename C::Smem& sm, int token,
                         int t, uint4 (&v)[C::kQVecs]) {
    CUTLASS_PRAGMA_UNROLL
    for (int r = 0; r < C::kQoRounds; ++r) {
        if (t == 0) {
            cutlass::arch::ClusterTransactionBarrier::arrive_and_expect_tx(
                &sm.qs_full, 2 * C::kQBoxBytes);
            CUTLASS_PRAGMA_UNROLL
            for (int h = 0; h < 2; ++h) {
                tma_load_2d_no_hint(&maps.q, &sm.qs_full, sm.qo_stage[h],
                                    (h * C::kQoRounds + r) * C::kQBoxDims,
                                    token * C::kHeads);
            }
        }
        Bar::wait(&sm.qs_full, r & 1);
        const uint32_t row =
            swizzled_row<C>(sm.qo_stage[t / C::kHeads], t % C::kHeads);
        cute::for_each(
            cute::make_int_sequence<C::kChunksPerBox>{}, [&](auto q) {
                constexpr uint32_t kXor = decltype(q)::value * C::kChunk;
                v[r * C::kChunksPerBox + q] = lds_128b_xor<kXor>(row);
            });
        named_bar_red_or<C::kQoBar, C::kWarpGroup>(
            xor_words(v + r * C::kChunksPerBox, C::kChunksPerBox));
    }
}

// Writes a unit's Q slice to TMEM (and DSA rope-Q to SMEM) and signals q_full.
template <class C>
CUTE_DEVICE void store_q(const HcaParams& p, typename C::Smem& sm,
                         uint32_t lane_base, int token, int t,
                         const uint4 (&v)[C::kQVecs]) {
    CUTLASS_PRAGMA_UNROLL
    for (int q = 0; q < C::kQVecs; ++q) {
        tmem_st_32dp32bNx<C::kQVecWords>(
            lane_base + C::kTmemQ + C::kQVecWords * q, &v[q]);
    }
    if constexpr (C::kDsa) {
        const int head = t % C::kHeads;
        const int g = t / C::kHeads;
        if (g == 0) {
            const __nv_bfloat16* src =
                p.q + (int64_t(token) * C::kHeads + head) * C::kDsaQk +
                C::kDsaNope;
            CUTLASS_PRAGMA_UNROLL
            for (int c = 0; c < C::kDsaRope / C::kElemsPerChunk; ++c) {
                *reinterpret_cast<uint4*>(sm.q_rope +
                                          sw128_offset<C>(head, c)) =
                    *reinterpret_cast<const uint4*>(src +
                                                    c * C::kElemsPerChunk);
            }
        }
        cutlass::arch::fence_view_async_shared();
    }
    cutlass::arch::fence_view_async_tmem_store();
    tcgen05_before_thread_sync();
    __syncwarp();
    if (t % C::kWarp == 0) Bar::arrive(&sm.q_full, 0, 1);
}

// Reads half m of this lane's TMEM O accumulator and releases o_empty[m].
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
    if (t % C::kWarp == 0) Bar::arrive(&sm.o_empty[m], 0, 1);
}

// Converts and stores N float outputs to global bf16 using 256-bit stores.
template <class C, int N>
CUTE_DEVICE void store_out(__nv_bfloat16* dst, const float* v, float scale) {
    CUTLASS_PRAGMA_UNROLL
    for (int q = 0; q < N; q += C::kOutVecElems) {
        uint32_t w[C::kOutVecWords];
        CUTLASS_PRAGMA_UNROLL
        for (int e = 0; e < C::kOutVecWords; ++e) {
            const nv_bfloat162 b2 = __floats2bfloat162_rn(
                v[q + 2 * e] * scale, v[q + 2 * e + 1] * scale);
            w[e] = reinterpret_cast<const uint32_t&>(b2);
        }
        st_global_v8_na(dst + q, w);
    }
}

// Stages one 64-dim output box in SW128 SMEM and issues TMA 2D stores.
template <class C>
CUTE_DEVICE void store_round(const HcaMaps& maps, typename C::Smem& sm,
                             int token, int t, int r, const uint32_t* w) {
    if (r > 0) {
        if (t == 0) bulk_wait_read();
        NamedBar::sync(C::kWarpGroup, C::kQoBar);
    }
    const uint32_t row =
        swizzled_row<C>(sm.qo_stage[t / C::kHeads], t % C::kHeads);
    cute::for_each(cute::make_int_sequence<C::kChunksPerBox>{}, [&](auto q) {
        constexpr int Q = decltype(q)::value;
        constexpr uint32_t kXor = Q * C::kChunk;
        sts_128b_xor<kXor>(row, w[C::kChunkWords * Q],
                           w[C::kChunkWords * Q + 1], w[C::kChunkWords * Q + 2],
                           w[C::kChunkWords * Q + C::kChunkWords - 1]);
    });
    cutlass::arch::fence_view_async_shared();
    NamedBar::sync(C::kWarpGroup, C::kQoBar);
    if (t == 0) {
        CUTLASS_PRAGMA_UNROLL
        for (int h = 0; h < 2; ++h) {
            tma_store_2d(&maps.out, sm.qo_stage[h],
                         (h * C::kQoRounds + r) * C::kQBoxDims,
                         token * C::kHeads);
        }
        bulk_commit();
    }
}

// Reads half mh of TMEM O, scales to bf16 pairs, and releases o_empty[mh].
template <class C>
CUTE_DEVICE void read_o_bf16(typename C::Smem& sm, uint32_t lane_base, int t,
                             int mh, float scale,
                             uint32_t (&w)[C::kOHalf / 2]) {
    CUTLASS_PRAGMA_UNROLL
    for (int c = 0; c < C::kOHalf; c += C::kTmemLd) {
        float o[C::kTmemLd];
        tmem_ld_32dp32bNx_wait<C::kTmemLd>(
            lane_base + C::kTmemO + mh * C::kOHalf + c, o);
        CUTLASS_PRAGMA_UNROLL
        for (int e = 0; e < C::kTmemLd / 2; ++e) {
            const nv_bfloat162 b2 =
                __floats2bfloat162_rn(o[2 * e] * scale, o[2 * e + 1] * scale);
            w[c / 2 + e] = reinterpret_cast<const uint32_t&>(b2);
        }
    }
    tcgen05_before_thread_sync();
    __syncwarp();
    if (t % C::kWarp == 0) Bar::arrive(&sm.o_empty[mh], 0, 1);
}

// Drains TMEM O for an unsplit unit and writes bf16 rows via TMA if write.
template <class C>
CUTE_DEVICE void store_out_rows(const HcaMaps& maps, typename C::Smem& sm,
                                int token, uint32_t lane_base, int t,
                                float scale, bool write, bool last) {
    static_assert(2 * C::kQoRounds * C::kQBoxBytes <= sizeof(sm.kv));
    if (last && write) {
        const auto box = [&](int h, int r) {
            return sm.kv[0] + (h * C::kQoRounds + r) * C::kQBoxBytes;
        };
        CUTLASS_PRAGMA_UNROLL
        for (int mh = 0; mh < 2; ++mh) {
            uint32_t w[C::kOHalf / 2];
            read_o_bf16<C>(sm, lane_base, t, mh, scale, w);
            CUTLASS_PRAGMA_UNROLL
            for (int k = 0; k < 2; ++k) {
                const uint32_t row = swizzled_row<C>(
                    box(t / C::kHeads, 2 * mh + k), t % C::kHeads);
                const uint32_t* wr = w + k * C::kRoundWords;
                cute::for_each(
                    cute::make_int_sequence<C::kChunksPerBox>{}, [&](auto q) {
                        constexpr int Q = decltype(q)::value;
                        constexpr uint32_t kXor = Q * C::kChunk;
                        sts_128b_xor<kXor>(
                            row, wr[C::kChunkWords * Q],
                            wr[C::kChunkWords * Q + 1],
                            wr[C::kChunkWords * Q + 2],
                            wr[C::kChunkWords * Q + C::kChunkWords - 1]);
                    });
            }
            cutlass::arch::fence_view_async_shared();
            NamedBar::sync(C::kWarpGroup, C::kQoBar);
            if (t == 0) {
                CUTLASS_PRAGMA_UNROLL
                for (int k = 0; k < 2; ++k) {
                    CUTLASS_PRAGMA_UNROLL
                    for (int h = 0; h < 2; ++h) {
                        const int r = 2 * mh + k;
                        tma_store_2d(&maps.out, box(h, r),
                                     (h * C::kQoRounds + r) * C::kQBoxDims,
                                     token * C::kHeads);
                    }
                }
                bulk_commit();
            }
        }
        if (t == 0) bulk_wait_read();
        return;
    }
    CUTLASS_PRAGMA_UNROLL
    for (int mh = 0; mh < 2; ++mh) {
        uint32_t w[C::kOHalf / 2];
        read_o_bf16<C>(sm, lane_base, t, mh, scale, w);
        if (write) {
            store_round<C>(maps, sm, token, t, 2 * mh, w);
            store_round<C>(maps, sm, token, t, 2 * mh + 1, w + C::kRoundWords);
        }
    }
    if (write && t == 0) bulk_wait_read();
}

CUTE_DEVICE float partial_lse(float m, float sum) {
    return sum > 0.0f ? m + log2f(sum) : -CUDART_INF_F;
}

// Publish the same plane-major FP32 layout for both inline and combine slots.
// An inline follower publishes only its leading split, so its cluster slot is
// unique. In raw mode the lower metadata bank holds m instead of LSE; sum
// uses the upper bank, disjoint from every other inline slot.
template <class C, bool kRaw>
CUTE_DEVICE void store_partial(const HcaParams& p, typename C::Smem& sm,
                               uint32_t lane_base, int t, int slot, int cta,
                               float m, float sum) {
    if (t < C::kHeads) {
        p.lse_part[part_row<C>(slot, cta, t)] = kRaw ? m : partial_lse(m, sum);
        if constexpr (kRaw) {
            p.lse_part[part_row<C>(p.clusters + slot, cta, t)] = sum;
        }
    }
    float4* const dst = reinterpret_cast<float4*>(p.o_part) +
                        int64_t(slot * 2 + cta) * C::kPlanes * C::kWarpGroup +
                        t;
    static_assert(C::kPlaneCols == 4);
    const float scale = sum > 0.0f ? 1.0f / sum : 0.0f;
    CUTLASS_PRAGMA_UNROLL
    for (int mh = 0; mh < 2; ++mh) {
        float o[C::kOHalf];
        read_o_half<C>(sm, lane_base, t, mh, o);
        CUTLASS_PRAGMA_UNROLL
        for (int q = 0; q < C::kOHalf; q += C::kPlaneCols) {
            if constexpr (!kRaw) {
                CUTLASS_PRAGMA_UNROLL
                for (int e = 0; e < C::kPlaneCols; ++e) o[q + e] *= scale;
            }
            const int pl = (mh * C::kOHalf + q) / C::kPlaneCols;
            dst[pl * C::kWarpGroup] =
                make_float4(o[q], o[q + 1], o[q + 2], o[q + 3]);
        }
    }
}

CUTE_DEVICE void load_partial(void* dst, const float* src, int bytes,
                              uint64_t* full) {
    cutlass::arch::ClusterTransactionBarrier::arrive_and_expect_tx(full, bytes);
    bulk_load(dst, src, bytes, full);
}

// Inline leader only: the split crosses the end of its range. After o_full,
// final PV has consumed KV, there are no future KV stages or o_empty waiters,
// and this is the only use of merge_full in this CTA (initial phase zero).
template <class C>
CUTE_DEVICE void merge_raw_pair(const HcaParams& p, typename C::Smem& sm,
                                int peer, int cta, int t, uint32_t cols,
                                float m, float sum, float sink_log2,
                                __nv_bfloat16* out) {
    constexpr int kBytes = C::kPlanes * C::kPlaneBytes;
    static_assert(kBytes <= sizeof(sm.kv));
    if (t == 0) {
        load_partial(sm.kv, part_box<C>(p, peer, cta, 0), kBytes,
                     &sm.merge_full[0]);
    }
    const int head = t % C::kHeads;
    const float peer_m = __ldcg(p.lse_part + part_row<C>(peer, cta, head));
    const float peer_sum =
        __ldcg(p.lse_part + part_row<C>(p.clusters + peer, cta, head));
    // Empty parts have no max. Mask them before taking differences so even an
    // all-empty row without a sink produces zero, not exp2(-inf - -inf).
    const float mx =
        fmaxf(sink_log2, fmaxf(sum > 0.0f ? m : -CUDART_INF_F,
                               peer_sum > 0.0f ? peer_m : -CUDART_INF_F));
    const float a = sum > 0.0f ? exp2f(m - mx) : 0.0f;
    const float b = peer_sum > 0.0f ? exp2f(peer_m - mx) : 0.0f;
    const float sink = sink_log2 > -CUDART_INF_F ? exp2f(sink_log2 - mx) : 0.0f;
    const float den = sink + sum * a + peer_sum * b;
    const float inv = den > 0.0f ? 1.0f / den : 0.0f;
    const float2 wa = make_float2(a * inv, a * inv);
    const float2 wb = make_float2(b * inv, b * inv);
    const float4* const planes = reinterpret_cast<const float4*>(sm.kv) + t;
    CUTLASS_PRAGMA_UNROLL
    for (int col = 0; col < C::kHalfDims; col += C::kMergeCols) {
        float x[C::kMergeCols];
        tmem_ld_32dp32bNx_wait<C::kMergeCols>(cols + col, x);
        if (col == 0) Bar::wait(&sm.merge_full[0], 0);
        CUTLASS_PRAGMA_UNROLL
        for (int q = 0; q < C::kMergeCols; q += C::kPlaneCols) {
            const float4 v = planes[(col + q) / C::kPlaneCols * C::kWarpGroup];
            const auto merge2 = [&](int i, float2 y) {
                const float2 z = fma_rn_f32x2(
                    y, wb, mul_rn_f32x2(make_float2(x[i], x[i + 1]), wa));
                x[i] = z.x;
                x[i + 1] = z.y;
            };
            merge2(q, make_float2(v.x, v.y));
            merge2(q + 2, make_float2(v.z, v.w));
        }
        store_out<C, C::kMergeCols>(out + col, x, 1.0f);
    }
}

// Finalizes a unit's output via direct store, partial publish, or merge.
template <class C>
CUTE_DEVICE void store_o(const HcaParams& p, const HcaMaps& maps,
                         typename C::Smem& sm, const Unit& u, int unit, int cta,
                         int cluster, uint32_t lane_base, int t,
                         float sink_log2, bool final_unit) {
    const int head = t % C::kHeads;
    const int half = t / C::kHeads;
    const int b = unit % 2;
    const int total = sm.total;
    const int sched = sm.sched;
    const int first =
        cluster_of(sched, total, u.w0 + ceil_div_f(u.wn, u.g.n_tiles) - 1);
    const int last = cluster_of(sched, total, u.w0 + u.wn - 1);
    bool dense = total >= sched && u.wn <= u.g.n_tiles;
    int n_parts = last - first + 1;
    if (u.split && !dense) {
        n_parts = 0;
        for_parts(sched, u, first, total, [&](int) { ++n_parts; });
        dense = n_parts == last - first + 1;
    }
    const auto part_cluster = [&](int j) {
        if (dense) return first + j;
        int c_j = first;
        int n = 0;
        for_parts(sched, u, first, total, [&](int c) {
            if (n++ == j) c_j = c;
        });
        return c_j;
    };
    const int others = n_parts - 1;
    if (u.split && first == cluster && t < C::kPartBoxes && !sm.comb) {
        for (int k = 1; k <= others; ++k) {
            prefetch_l2_bulk(part_box<C>(p, part_cluster(k), cta, t),
                             C::kPartBoxPlanes * C::kPlaneBytes);
        }
    }
    qo_wait<C>(&sm.ml_full[b], (unit / 2) & 1, t);
    const float2 own = sm.ml[b][t];
    const float2 other = sm.ml[b][t ^ C::kHeads];
    __syncwarp();
    if (t % C::kWarp == 0) Bar::arrive(&sm.ml_empty[b]);
    const float m = own.x;
    const float sum = own.y + other.y;
    const bool lone = cta == 1 && !u.g.has_b;
    if (!u.split) {
        if (sm.comb && !p.fuse && cta == 0 && t == 0) p.jobs[u.pair].wn = 0;
        const float scale =
            sum > 0.0f ? 1.0f / (sum + exp2f(sink_log2 - m)) : 0.0f;
        qo_wait<C>(&sm.o_full, unit & 1, t);
        tcgen05_after_thread_sync();
        store_out_rows<C>(maps, sm, u.g.a + cta, lane_base, t, scale, !lone,
                          final_unit);
        return;
    }
    int* const ctr = p.counter + first * 2 + cta;
    qo_wait<C>(&sm.o_full, unit & 1, t);
    tcgen05_after_thread_sync();
    if (lone) {
        if (first != cluster) {
            float o[C::kOHalf];
            read_o_half<C>(sm, lane_base, t, 0, o);
            read_o_half<C>(sm, lane_base, t, 1, o);
            NamedBar::sync(C::kWarpGroup, C::kQoBar);
        }
        return;
    }
    // Select from geometry shared by both participants, never from final_unit:
    // the follower can have more work after publishing its leading split.
    const bool raw_pair = !sm.comb && n_parts == 2;
    if (first != cluster || sm.comb) {
        const int sid = sm.comb ? cluster * 2 + (first == cluster) : cluster;
        if (raw_pair) {
            store_partial<C, true>(p, sm, lane_base, t, sid, cta, m, sum);
        } else {
            store_partial<C, false>(p, sm, lane_base, t, sid, cta, m, sum);
        }
        NamedBar::sync(C::kWarpGroup, C::kQoBar);
        if (C::kFuse && sm.comb && p.fuse) {
            if (t == 0) {
                const bool shared = first == cluster && sm.n_mj > 0;
                red_release_add(ctr, 1 + (shared ? C::kMergeShared : 0));
                sm.mj[sm.n_mj++] =
                    make_int4(first, last, u.g.a, u.pair * 2 + u.g.has_b);
            }
        } else if (sm.comb) {
            if (first == cluster && cta == 0 && t == 0) {
                p.jobs[u.pair] = HcaMergeJob{u.g.a, u.g.has_b, u.w0, u.wn};
            }
        } else if (t == 0) {
            red_release_add(ctr, 1);
        }
        return;
    }
    if (t == 0) {
        while (gmem_ld_acquire(ctr) != others) {
        }
        *ctr = 0;
        fence_proxy_async_global();
    }
    NamedBar::sync(C::kWarpGroup, C::kQoBar);
    __nv_bfloat16* const out =
        p.out + (int64_t(u.g.a + cta) * C::kHeads + head) * C::kDim +
        half * C::kHalfDims;
    const uint32_t cols = lane_base + C::kTmemO;
    if (raw_pair) {
        merge_raw_pair<C>(p, sm, part_cluster(1), cta, t, cols, m, sum,
                          sink_log2, out);
        return;
    }
    const float own_lse = partial_lse(m, sum);
    const float own_scale = sum > 0.0f ? 1.0f / sum : 0.0f;
    float lse_r[C::kLseRegs];
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < C::kLseRegs; ++j) {
        lse_r[j] =
            j >= n_parts ? -CUDART_INF_F
            : j == 0
                ? own_lse
                : __ldcg(p.lse_part + part_row<C>(part_cluster(j), cta, head));
    }
    const auto lse_at = [&](int j) {
        if (j >= C::kLseRegs) {
            return __ldcg(p.lse_part + part_row<C>(part_cluster(j), cta, head));
        }
        float v = 0.0f;
        CUTLASS_PRAGMA_UNROLL
        for (int k = 0; k < C::kLseRegs; ++k) {
            if (k == j) v = lse_r[k];
        }
        return v;
    };
    float mx = sink_log2;
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < C::kLseRegs; ++j) mx = fmaxf(mx, lse_r[j]);
    for (int j = C::kLseRegs; j < n_parts; ++j) mx = fmaxf(mx, lse_at(j));
    float den = sink_log2 > -CUDART_INF_F ? exp2f(sink_log2 - mx) : 0.0f;
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < C::kLseRegs; ++j) {
        if (lse_r[j] > -CUDART_INF_F) den += exp2f(lse_r[j] - mx);
    }
    for (int j = C::kLseRegs; j < n_parts; ++j) {
        const float lse = lse_at(j);
        if (lse > -CUDART_INF_F) den += exp2f(lse - mx);
    }
    const float inv = den > 0.0f ? 1.0f / den : 0.0f;
    const float w_own =
        own_lse > -CUDART_INF_F ? exp2f(own_lse - mx) * inv : 0.0f;
    static_assert(C::kPlanes * C::kPlaneBytes <= C::kStages * C::kStageBytes);
    CUTLASS_PRAGMA_UNROLL
    for (int db = 0; db < C::kHalfDims / C::kMergeCols; ++db) {
        float x[C::kMergeCols];
        tmem_ld_32dp32bNx_wait<C::kMergeCols>(cols + db * C::kMergeCols, x);
        CUTLASS_PRAGMA_UNROLL
        for (int q = 0; q < C::kMergeCols; ++q) x[q] *= own_scale * w_own;
        tmem_st_32dp32bNx<C::kMergeCols>(cols + db * C::kMergeCols, x);
    }
    cutlass::arch::fence_view_async_tmem_store();
    NamedBar::sync(C::kWarpGroup, C::kQoBar);
    constexpr int kSubPerBox =
        C::kPartBoxPlanes / (C::kMergeCols / C::kPlaneCols);
    constexpr int kMergeBoxBytes = C::kPartBoxPlanes * C::kPlaneBytes;
    static_assert(C::kMergeBuf * kMergeBoxBytes <= C::kStages * C::kStageBytes);
    const auto merge_buf = [&](int buf) {
        return sm.kv[0] + buf * kMergeBoxBytes;
    };
    const auto load_box = [&](int k, int bx, int buf) {
        if (t == 0) {
            load_partial(merge_buf(buf),
                         part_box<C>(p, part_cluster(k), cta, bx),
                         kMergeBoxBytes, &sm.merge_full[buf]);
        }
    };
    const int nbox = others * C::kPartBoxes;
    for (int g = 0; g < C::kMergeBuf && g < nbox; ++g) {
        load_box(1 + g / C::kPartBoxes, g % C::kPartBoxes, g);
    }
    float w = 0.0f;
    for (int g = 0; g < nbox; ++g) {
        const int k = 1 + g / C::kPartBoxes;
        const int bx = g % C::kPartBoxes;
        const int buf = g % C::kMergeBuf;
        if (bx == 0) {
            const float lse = lse_at(k);
            w = lse > -CUDART_INF_F ? exp2f(lse - mx) * inv : 0.0f;
        }
        Bar::wait(&sm.merge_full[buf], (g / C::kMergeBuf) & 1);
        CUTLASS_PRAGMA_UNROLL
        for (int sub = 0; sub < kSubPerBox; ++sub) {
            const int db = bx * kSubPerBox + sub;
            float x[C::kMergeCols];
            tmem_ld_32dp32bNx_wait<C::kMergeCols>(cols + db * C::kMergeCols, x);
            const uint8_t* const planes =
                merge_buf(buf) +
                sub * (C::kMergeCols / C::kPlaneCols) * C::kPlaneBytes +
                t * C::kPlaneCols * sizeof(float);
            CUTLASS_PRAGMA_UNROLL
            for (int q = 0; q < C::kMergeCols / C::kPlaneCols; ++q) {
                const float4 v = *reinterpret_cast<const float4*>(
                    planes + q * C::kPlaneBytes);
                x[C::kPlaneCols * q] += v.x * w;
                x[C::kPlaneCols * q + 1] += v.y * w;
                x[C::kPlaneCols * q + 2] += v.z * w;
                x[C::kPlaneCols * q + C::kPlaneCols - 1] += v.w * w;
            }
            if (k == others) {
                store_out<C, C::kMergeCols>(out + db * C::kMergeCols, x, 1.0f);
            } else {
                tmem_st_32dp32bNx<C::kMergeCols>(cols + db * C::kMergeCols, x);
            }
        }
        cutlass::arch::fence_view_async_tmem_store();
        NamedBar::sync(C::kWarpGroup, C::kQoBar);
        const int g2 = g + C::kMergeBuf;
        if (g2 < nbox) {
            load_box(1 + g2 / C::kPartBoxes, g2 % C::kPartBoxes,
                     g2 % C::kMergeBuf);
        }
    }
}

// Pipelines Q loads into TMEM and O drains across all units of a cluster.
template <class C>
CUTE_DEVICE void qo_wg(const HcaParams& p, const HcaMaps& maps,
                       typename C::Smem& sm, uint32_t tmem, float sink_log2,
                       int cta, int t, int cluster) {
    const uint32_t lane_base =
        tmem + ((t / C::kWarp * C::kWarp) << C::kTmemRowShift);
    UnitCursor cur = start_cursor<C>(sm);
    Unit u, prev;
    bool more = cursor_next<C>(cur, p, sm.unit_lens, u);
    int unit = 0;
    for (; more; ++unit) {
        uint4 qv[C::kQVecs];
        const int q_token = u.g.a + (cta == 1 && !u.g.has_b ? 0 : cta);
        fetch_q<C>(maps, sm, q_token, t, qv);
        if (unit > 0) {
            qo_wait<C>(&sm.q_empty, (unit - 1) & 1, t);
            tcgen05_after_thread_sync();
        }
        store_q<C>(p, sm, lane_base, q_token, t, qv);
        if (unit > 0) {
            store_o<C>(p, maps, sm, prev, unit - 1, cta, cluster, lane_base, t,
                       sink_log2, false);
        }
        prev = u;
        more = cursor_next<C>(cur, p, sm.unit_lens, u);
    }
    if (unit > 0) {
        store_o<C>(p, maps, sm, prev, unit - 1, cta, cluster, lane_base, t,
                   sink_log2, true);
    }
    if (t == 0) bulk_store_wait_all();
}

// Accumulates a (UP planes x UK parts) tile of weighted partials into acc.
template <class C, int UP, int UK>
CUTE_DEVICE void merge_block(const HcaParams& p, const float* w, int first,
                             int cta, int tsi, int head, int pl0, int pstep,
                             int phi, int k0, int k1, float4* acc) {
    for (int kb = k0; kb < k1; kb += UK) {
        float wk[UK];
        float4 v[UK][UP];
        CUTLASS_PRAGMA_UNROLL
        for (int b = 0; b < UK; ++b) {
            const int k = kb + b;
            wk[b] = k < k1 ? w[k * C::kHeads + head] : 0.0f;
            const int sid = (first + k) * 2 + (k == 0);
            const float4* const src = reinterpret_cast<const float4*>(
                p.o_part +
                (int64_t(sid * 2 + cta) * C::kPlanes * C::kWarpGroup + tsi) *
                    C::kPlaneCols);
            CUTLASS_PRAGMA_UNROLL
            for (int u = 0; u < UP; ++u) {
                const int pl = pl0 + u * pstep;
                v[b][u] = k < k1 && pl < phi
                              ? __ldcg(src + pl * C::kWarpGroup)
                              : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        CUTLASS_PRAGMA_UNROLL
        for (int b = 0; b < UK; ++b) {
            if (wk[b] == 0.0f) continue;
            CUTLASS_PRAGMA_UNROLL
            for (int u = 0; u < UP; ++u) {
                acc[u].x += wk[b] * v[b][u].x;
                acc[u].y += wk[b] * v[b][u].y;
                acc[u].z += wk[b] * v[b][u].z;
                acc[u].w += wk[b] * v[b][u].w;
            }
        }
    }
}

// Reduces planes [plo, phi) of a split pair across n parts to bf16 output.
template <class C, int UP, int UK>
CUTE_DEVICE void merge_slice(const HcaParams& p, const float* w, float4* red,
                             uint2* stage, int first, int n, int cta, int plo,
                             int phi, int token) {
    const int wg = threadIdx.x / C::kWarpGroup;
    const int tsi = threadIdx.x % C::kWarpGroup;
    const int head = tsi % C::kHeads;
    const bool ksplit = phi - plo < C::kMergeWgs;
    const int pstep = ksplit ? 1 : C::kMergeWgs;
    const int k0 = ksplit ? n * wg / C::kMergeWgs : 0;
    const int k1 = ksplit ? n * (wg + 1) / C::kMergeWgs : n;
    const int ns = phi - plo;
    const int pitch = ns | 1;
    for (int pb = plo + (ksplit ? 0 : wg); pb < phi; pb += UP * pstep) {
        float4 acc[UP];
        CUTLASS_PRAGMA_UNROLL
        for (int u = 0; u < UP; ++u) {
            acc[u] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        merge_block<C, UP, UK>(p, w, first, cta, tsi, head, pb, pstep, phi, k0,
                               k1, acc);
        if (ksplit) {
            if (wg == 1) red[tsi] = acc[0];
            merge_sync<C>();
            if (wg == 1) continue;
            const float4 o = red[tsi];
            acc[0].x += o.x;
            acc[0].y += o.y;
            acc[0].z += o.z;
            acc[0].w += o.w;
        }
        CUTLASS_PRAGMA_UNROLL
        for (int u = 0; u < UP; ++u) {
            const int pl = pb + u * pstep;
            if (pl >= phi) break;
            const nv_bfloat162 lo = __floats2bfloat162_rn(acc[u].x, acc[u].y);
            const nv_bfloat162 hi = __floats2bfloat162_rn(acc[u].z, acc[u].w);
            stage[tsi * pitch + pl - plo] =
                make_uint2(*reinterpret_cast<const uint32_t*>(&lo),
                           *reinterpret_cast<const uint32_t*>(&hi));
        }
    }
    merge_sync<C>();
    static_assert(C::kHalfDims == C::kPlanes * C::kPlaneCols);
    for (int e = threadIdx.x; e < C::kWarpGroup * ns; e += C::kMergeThreads) {
        const int row = e / ns;
        const int c = e - row * ns;
        const int dim =
            (row / C::kHeads) * C::kHalfDims + (plo + c) * C::kPlaneCols;
        *reinterpret_cast<uint2*>(
            p.out +
            (int64_t(token + cta) * C::kHeads + row % C::kHeads) * C::kDim +
            dim) = stage[row * pitch + c];
    }
}

// Runs cooperative fused split-pair merging across part and helper clusters.
template <class C>
CUTE_DEVICE void fused_merge(const HcaParams& p, typename C::Smem& sm, int cta,
                             int cluster) {
    constexpr int kMaxParts = sizeof(sm.kv[0]) / (C::kHeads * sizeof(float));
    static_assert(kMaxParts >= C::kMinMaxParts &&
                  sizeof(sm.kv[1]) >= C::kWarpGroup * sizeof(float4));
    float* const w = reinterpret_cast<float*>(sm.kv[0]);
    float4* const red = reinterpret_cast<float4*>(sm.kv[1]);
    uint2* const stage = reinterpret_cast<uint2*>(sm.kv[2]);
    static_assert(sizeof(sm.kv) - 2 * sizeof(sm.kv[0]) >=
                  C::kWarpGroup * (C::kPlanes + 1) * sizeof(uint2));
    merge_sync<C>();
    const int pairs =
        (p.tokens / p.tokens_per_req) * ((p.tokens_per_req + 1) / 2);
    const int n_help = p.clusters - sm.sched;
    for (int i = 0; i < sm.n_mj; ++i) {
        const int4 j = sm.mj[i];
        const int first = j.x;
        const int n = j.y - j.x + 1;
        const int q = j.w >> 1;
        int* const ctr = p.counter + first * 2 + cta;
        const int r = cluster - first;
        const bool helper = cluster >= sm.sched;
        const int hq = min(q < n_help ? (n_help - 1 - q) / pairs + 1 : 0,
                           max(C::kPlanes - n, 0));
        const int hi = (cluster - sm.sched) / max(pairs, 1);
        if (helper && hi >= hq) continue;
        if (r == 0 && i > 0) continue;
        __shared__ int shared_first;
        if (threadIdx.x == 0) {
            int c;
            while (((c = gmem_ld_acquire(ctr)) & (C::kMergeShared - 1)) < n) {
            }
            shared_first = c >= C::kMergeShared;
        }
        merge_sync<C>();
        const int sh = shared_first;
        const int nn = n - sh;
        const int nm = nn + hq;
        const int rr = helper ? nn + hi : r - sh;
        const int plo = C::kPlanes * rr / nm;
        const int phi = C::kPlanes * (rr + 1) / nm;
        if (phi > plo && n <= kMaxParts) {
            constexpr int kS = C::kMergeThreads / C::kHeads;
            float2* const md = reinterpret_cast<float2*>(red);
            const int h = threadIdx.x % C::kHeads;
            const int s = threadIdx.x / C::kHeads;
            float m = -CUDART_INF_F;
            float den = 0.0f;
            for (int k = s; k < n; k += kS) {
                const float l =
                    __ldcg(p.lse_part +
                           part_row<C>((first + k) * 2 + (k == 0), cta, h));
                w[k * C::kHeads + h] = l;
                if (l > -CUDART_INF_F) {
                    const float nm_v = fmaxf(m, l);
                    den = den * exp2f(m - nm_v) + exp2f(l - nm_v);
                    m = nm_v;
                }
            }
            md[s * C::kHeads + h] = make_float2(m, den);
            merge_sync<C>();
            const float sink =
                p.sink ? __ldg(p.sink + h) * CUDART_L2E_F : -CUDART_INF_F;
            float mx = sink;
            CUTLASS_PRAGMA_UNROLL
            for (int g = 0; g < kS; ++g) {
                mx = fmaxf(mx, md[g * C::kHeads + h].x);
            }
            float d = sink > -CUDART_INF_F ? exp2f(sink - mx) : 0.0f;
            CUTLASS_PRAGMA_UNROLL
            for (int g = 0; g < kS; ++g) {
                const float2 v = md[g * C::kHeads + h];
                if (v.y > 0.0f) d += v.y * exp2f(v.x - mx);
            }
            const float inv = d > 0.0f ? 1.0f / d : 0.0f;
            for (int k = s; k < n; k += kS) {
                const float l = w[k * C::kHeads + h];
                w[k * C::kHeads + h] =
                    l > -CUDART_INF_F ? exp2f(l - mx) * inv : 0.0f;
            }
            merge_sync<C>();
            if (n <= C::kMergeTier1) {
                merge_slice<C, C::kMergeTier3, C::kMergeTier1>(
                    p, w, red, stage, first, n, cta, plo, phi, j.z);
            } else if (n <= C::kMergeTier2) {
                merge_slice<C, C::kMergeTier2, C::kMergeTier2>(
                    p, w, red, stage, first, n, cta, plo, phi, j.z);
            } else if (n <= C::kMergeTier3) {
                merge_slice<C, C::kMergeTier1, C::kMergeTier3>(
                    p, w, red, stage, first, n, cta, plo, phi, j.z);
            } else {
                merge_slice<C, 1, C::kMergeTier4>(p, w, red, stage, first, n,
                                                  cta, plo, phi, j.z);
            }
            merge_sync<C>();
        }
        if (threadIdx.x == 0 &&
            (atomicAdd(ctr, 1) & (C::kMergeShared - 1)) == n + nm - 1) {
            *ctr = 0;
        }
    }
}

// Runs the fused merge tail inside softmax and Q/O warpgroup reg budgets.
template <class C>
CUTE_DEVICE void merge_tail(const HcaParams& p, typename C::Smem& sm, int cta,
                            int cluster) {
    if constexpr (C::kFuse) {
        if (sm.comb && p.fuse) {
            pdl_trigger();
            fused_merge<C>(p, sm, cta, cluster);
        }
    }
}

}  // namespace halops::mla::detail
