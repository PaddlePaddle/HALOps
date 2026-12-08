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
#include <cutlass/arch/reg_reconfig.h>
#include <math_constants.h>

#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/tmem_allocator_sm100.hpp>
#include <cute/config.hpp>

#include "common/pdl.cuh"
#include "kernel/mla/decode_pair_mla/intrinsics.cuh"
#include "kernel/mla/decode_pair_mla/kernel_epilogue.cuh"
#include "kernel/mla/decode_pair_mla/kernel_mainloop.cuh"
#include "kernel/mla/decode_pair_mla/kernel_schedule.cuh"
#include "kernel/mla/decode_pair_mla/params.cuh"
#include "kernel/mla/decode_pair_mla/traits.cuh"

namespace halops::mla::detail {

// Initializes all cluster and CTA mbarriers in shared memory.
template <class C>
CUTE_DEVICE void init_barriers(typename C::Smem& sm) {
    constexpr int kPairWarps = 2 * C::kWarpsPerGroup;
    Bar::init(&sm.q_full, kPairWarps);
    Bar::init(&sm.q_empty, 1);
    Bar::init(&sm.o_full, 1);
    for (int i = 0; i < C::kMergeBuf; ++i) Bar::init(&sm.merge_full[i], 1);
    Bar::init(&sm.qs_full, 1);
    for (int b = 0; b < 2; ++b) {
        Bar::init(&sm.o_empty[b], kPairWarps);
        Bar::init(&sm.ml_full[b], C::kWarpsPerGroup);
        Bar::init(&sm.ml_empty[b], C::kWarpsPerGroup);
        Bar::init(&sm.s_full[b], 1);
        Bar::init(&sm.s_empty[b], kPairWarps);
        Bar::init(&sm.p_full[b], kPairWarps);
        Bar::init(&sm.pv_done[b], 1);
    }
    for (int s = 0; s < C::kIdxStages; ++s) {
        Bar::init(&sm.idx_full[s], C::kIndexWarps);
        Bar::init(&sm.idx_empty[s], 2 * C::kWarpsPerGroup);
    }
    for (int s = 0; s < C::kStages; ++s) {
        Bar::init(&sm.raw_full[s], C::kIndexWarps * (1 + C::kWarp));
        Bar::init(&sm.kv_full[s], kPairWarps);
        Bar::init(&sm.kv_empty[s], 1);
    }
    cutlass::arch::fence_barrier_init();
}

// Persistent 2-CTA decode body dispatching warpgroup roles.
template <class C>
CUTE_DEVICE void run_decode(const HcaParams& p, const HcaMaps& maps) {
    extern __shared__ uint8_t smem_raw[];
    typename C::Smem& sm = *reinterpret_cast<typename C::Smem*>(
        smem_raw +
        (C::kAtomBytes - smem_u32(smem_raw) % C::kAtomBytes) % C::kAtomBytes);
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
    const float sink_log2 =
        p.sink ? __ldg(p.sink + t % C::kHeads) * CUDART_L2E_F : -CUDART_INF_F;
    tcgen05_before_thread_sync();
    cute::cluster_sync();
    tcgen05_after_thread_sync();
    const uint32_t tmem = sm.tmem_base;

    pdl_wait();
    find_range<C>(p, sm, cluster);
    const int n = sm.start[2];
    if (C::kFuse && wg < 2) {
        if (wg == 0) {
            cutlass::arch::warpgroup_reg_alloc<C::kSoftmaxRegs>();
            softmax_wg<C>(p, sm, tmem, t, cluster);
        } else {
            cutlass::arch::warpgroup_reg_alloc<C::kQoRegs>();
            qo_wg<C>(p, maps, sm, tmem, sink_log2, cta, t, cluster);
        }
        merge_tail<C>(p, sm, cta, cluster);
    } else if (wg == 0) {
        cutlass::arch::warpgroup_reg_alloc<C::kSoftmaxRegs>();
        softmax_wg<C>(p, sm, tmem, t, cluster);
    } else if (wg == 1) {
        cutlass::arch::warpgroup_reg_alloc<C::kQoRegs>();
        qo_wg<C>(p, maps, sm, tmem, sink_log2, cta, t, cluster);
    } else if (wg == 2) {
        cutlass::arch::warpgroup_reg_dealloc<C::kDequantRegs>();
        if (cta == 0) {
            dequant_wg<0, C>(sm, n, t);
        } else {
            dequant_wg<1, C>(sm, n, t);
        }
    } else {
        cutlass::arch::warpgroup_reg_dealloc<C::kAuxRegs>();
        if (warp == C::kQkWarp) {
            if (cta == 0) qk_warp<C>(p, sm, tmem, cluster);
        } else if (warp == C::kPvWarp) {
            if (cta == 0) pv_warp<C>(p, sm, tmem, cluster);
        } else if (warp - C::kIndexWarp < C::kIndexWarps) {
            index_warp<C>(p, maps, sm, cta, warp - C::kIndexWarp, lane,
                          cluster);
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

// Main HCA/DSA persistent decode attention kernel for configuration C.
template <class C>
__global__ void __launch_bounds__(C::kThreads, 1)
    decode_pair_mla_kernel(const __grid_constant__ HcaParams p,
                           const __grid_constant__ HcaMaps maps) {
    run_decode<C>(p, maps);
}

// Standalone split-pair combine kernel reducing partial O and LSE slots.
template <class C>
__global__ void decode_pair_mla_combine_kernel(
    const __grid_constant__ HcaParams p) {
    __shared__ float red[C::kCombSplit][C::kWarpGroup][C::kPlaneCols];
    __shared__ float redmd[C::kCombSplit][C::kWarpGroup][2];
    pdl_trigger();
    pdl_wait();
    const int sched = *p.eff_g;
    if (sched == 0) return;
    const int cta = blockIdx.y;
    const int pl = blockIdx.x;
    const int grp = threadIdx.x / C::kWarpGroup;
    const int tsi = threadIdx.x % C::kWarpGroup;
    const int head = tsi % C::kHeads;
    const int half = tsi / C::kHeads;
    const int total = *p.total_g;
    const float sink_log2 =
        p.sink ? __ldg(p.sink + head) * CUDART_L2E_F : -CUDART_INF_F;
    const int pairs =
        (p.tokens / p.tokens_per_req) * ((p.tokens_per_req + 1) / 2);
    for (int z = blockIdx.z; z < pairs; z += gridDim.z) {
        const HcaMergeJob j = p.jobs[z];
        if (j.wn == 0 || (cta == 1 && !j.has_b)) continue;
        const int first = cluster_of(sched, total, j.w0);
        const int last = cluster_of(sched, total, j.w0 + j.wn - 1);
        const auto empty = [&](int c) {
            return range_lo(c + 1, total, sched) <= range_lo(c, total, sched);
        };
        const auto sid = [&](int c) { return c * 2 + (c == first); };
        float m = -CUDART_INF_F;
        float den = 0.0f;
        float acc[C::kPlaneCols];
        CUTLASS_PRAGMA_UNROLL
        for (int e = 0; e < C::kPlaneCols; ++e) acc[e] = 0.0f;
        for (int c = first + grp; c <= last; c += C::kCombSplit) {
            if (empty(c)) continue;
            const float lse =
                __ldg(p.lse_part + part_row<C>(sid(c), cta, head));
            if (!(lse > -CUDART_INF_F)) continue;
            const float nm = fmaxf(m, lse);
            const float sc = exp2f(m - nm);
            const float ew = exp2f(lse - nm);
            den = den * sc + ew;
            const float4 v = *reinterpret_cast<const float4*>(
                p.o_part +
                (int64_t((sid(c) * 2 + cta) * C::kPlanes + pl) * C::kWarpGroup +
                 tsi) *
                    C::kPlaneCols);
            const float vals[C::kPlaneCols] = {v.x, v.y, v.z, v.w};
            CUTLASS_PRAGMA_UNROLL
            for (int e = 0; e < C::kPlaneCols; ++e) {
                acc[e] = acc[e] * sc + ew * vals[e];
            }
            m = nm;
        }
        CUTLASS_PRAGMA_UNROLL
        for (int e = 0; e < C::kPlaneCols; ++e) red[grp][tsi][e] = acc[e];
        redmd[grp][tsi][0] = m;
        redmd[grp][tsi][1] = den;
        __syncthreads();
        if (grp == 0) {
            float mx = sink_log2;
            CUTLASS_PRAGMA_UNROLL
            for (int g = 0; g < C::kCombSplit; ++g) {
                mx = fmaxf(mx, redmd[g][tsi][0]);
            }
            float dtot =
                sink_log2 > -CUDART_INF_F ? exp2f(sink_log2 - mx) : 0.0f;
            CUTLASS_PRAGMA_UNROLL
            for (int e = 0; e < C::kPlaneCols; ++e) acc[e] = 0.0f;
            CUTLASS_PRAGMA_UNROLL
            for (int g = 0; g < C::kCombSplit; ++g) {
                const float sc = exp2f(redmd[g][tsi][0] - mx);
                dtot += redmd[g][tsi][1] * sc;
                CUTLASS_PRAGMA_UNROLL
                for (int e = 0; e < C::kPlaneCols; ++e) {
                    acc[e] += red[g][tsi][e] * sc;
                }
            }
            const float inv = dtot > 0.0f ? 1.0f / dtot : 0.0f;
            CUTLASS_PRAGMA_UNROLL
            for (int e = 0; e < C::kPlaneCols; ++e) acc[e] *= inv;
            const int mh = pl / (C::kOHalf / C::kPlaneCols);
            const int q = pl % (C::kOHalf / C::kPlaneCols);
            const int dim =
                half * C::kHalfDims + mh * C::kOHalf + q * C::kPlaneCols;
            __nv_bfloat16* const out =
                p.out + (int64_t(j.a + cta) * C::kHeads + head) * C::kDim + dim;
            reinterpret_cast<nv_bfloat162*>(out)[0] =
                __floats2bfloat162_rn(acc[0], acc[1]);
            reinterpret_cast<nv_bfloat162*>(out)[1] =
                __floats2bfloat162_rn(acc[2], acc[C::kPlaneCols - 1]);
        }
        __syncthreads();
    }
}

}  // namespace halops::mla::detail
