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

#include <cuda_bf16.h>
#include <cutlass/arch/barrier.h>
#include <math_constants.h>

#include <cstdint>
#include <cute/arch/tmem_allocator_sm100.hpp>
#include <cute/tensor.hpp>

#include "common/pdl.cuh"
#include "kernel/mla/mla_intrinsics.cuh"
#include "kernel/mla/mla_utils.cuh"
#include "kernel/mla/wide_sparse_mla/config.cuh"
#include "kernel/mla/wide_sparse_mla/params.cuh"
#include "kernel/mla/wide_sparse_mla/schedule.cuh"
#include "kernel/mla/wide_sparse_mla/traits.cuh"

namespace halops::mla::wide_sparse {

CUTE_DEVICE void retrieve_mask_and_reduce_p16(
    uint32_t p_tmem_col_start, uint16_t vmask16, int warp_idx, int lane_idx,
    TransacBar& bar_p_free, float p_exchange_buf[4][32 * 16], float p[16]) {
    float p_peer[16];
    if (warp_idx < 2) {
        tmem_ld_32dp32bNx<16>(p_tmem_col_start, p);
        tmem_ld_32dp32bNx<16>(p_tmem_col_start + 16, p_peer);
    } else {
        tmem_ld_32dp32bNx<16>(p_tmem_col_start, p_peer);
        tmem_ld_32dp32bNx<16>(p_tmem_col_start + 16, p);
    }
    cutlass::arch::fence_view_async_tmem_load();
    tcgen05_before_thread_sync();
    bar_p_free.arrive();

    CUTE_UNROLL
    for (int i = 0; i < 16; ++i) {
        if (!((vmask16 >> i) & 1u)) p[i] = -CUDART_INF_F;
    }

    CUTE_UNROLL
    for (int i = 0; i < 4; ++i) {
        smem_st_128b(cute::cast_smem_ptr_to_uint(
                         &p_exchange_buf[warp_idx ^ 2][i * 128 + lane_idx * 4]),
                     *reinterpret_cast<const __int128_t*>(p_peer + i * 4));
    }
    NamedBar::arrive_and_wait(64, NamedBarIds::kWg0Warp02 + (warp_idx & 1));
    CUTE_UNROLL
    for (int i = 0; i < 4; ++i) {
        float2 t[2];
        *reinterpret_cast<float4*>(t) = *reinterpret_cast<const float4*>(
            &p_exchange_buf[warp_idx][i * 128 + lane_idx * 4]);
        float2* cur = reinterpret_cast<float2*>(p + i * 4);
        cur[0] = add_rn_f32x2(cur[0], t[0]);
        cur[1] = add_rn_f32x2(cur[1], t[1]);
    }
}

CUTE_DEVICE void rescale_o_all(float scale_factor) {
    const float2 sf = {scale_factor, scale_factor};
    float2 o[32];
    CUTE_UNROLL
    for (int ch = 0; ch < 5; ++ch) {
        tmem_ld_32dp32bNx<64>(ch * 64, o);
        cutlass::arch::fence_view_async_tmem_load();
        CUTE_UNROLL
        for (int i = 0; i < 32; ++i) {
            o[i] = mul_rn_f32x2(o[i], sf);
        }
        tmem_st_32dp32bNx<64>(ch * 64, o);
        cutlass::arch::fence_view_async_tmem_store();
    }
}

// WG0 (Warps 0..3): Softmax + O Rescale + TMA Epilogue shared by P and D.
template <int kNumBufs, bool kUseSwizzle, int kNumIndexBufs = kNumBufs,
          bool kDirectStageMask = false, class Params, class Smem>
CUTE_DEVICE void run_softmax_epilogue_wg(const Params& params, Smem& smem,
                                         int cta_id, int g_start, int g_end,
                                         int local_tid = threadIdx.x & 127,
                                         int lane_idx = threadIdx.x & 31) {
    const int l_warp = cutlass::canonical_warp_idx_sync();
    const uint32_t pair_bar = NamedBarIds::kWg0Warp02 + (l_warp & 1);
    const float scale_log2 = params.sm_scale * CUDART_L2E_F;
    const float2 vscale = {scale_log2, scale_log2};
    const float attn_sink =
        (params.sink_ptr == nullptr)
            ? -CUDART_INF_F
            : (__ldg(params.sink_ptr + (local_tid & 63)) * CUDART_L2E_F);

    bf16* sS_base0 = &smem.sS[0][0] + lane_idx * 8 + (l_warp & 1) * 32 * 8 +
                     (l_warp >> 1) * 64 * 16;

    RingState<kNumBufs> r;
    RingState<kNumIndexBufs> r_idx;
    RingState<2> r_s;
    int tok_iter = 0;

    for_each_tok<kUseSwizzle, WideMlaDims::kBlockTopk, kDirectStageMask>(
        params, cta_id, g_start, g_end, [&](const TokJob& job) {
            const int num_b = job.end_b - job.start_b;
            if constexpr (kDirectStageMask) {
                if (num_b <= 0) {
                    if (!job.is_no_split) {
                        if (local_tid < WideMlaDims::kHeads) {
                            params.lse_accum_ptr[static_cast<int64_t>(
                                                     job.accum_slot) *
                                                     WideMlaDims::kHeads +
                                                 local_tid] = -CUDART_INF_F;
                        }
                    } else {
                        const int head = local_tid & 63;
                        const int half = local_tid >> 6;
                        bf16* row_dst = params.out_ptr +
                                        (static_cast<int64_t>(job.tok) *
                                             WideMlaDims::kHeads +
                                         head) *
                                            WideMlaDims::kDimV +
                                        half * (WideMlaDims::kDimV / 2);
                        const uint4 zero4{0, 0, 0, 0};
                        CUTE_UNROLL
                        for (int i = 0; i < 40; ++i) {
                            reinterpret_cast<uint4*>(row_dst)[i] = zero4;
                        }
                    }
                    if (job.is_last_tok) {
                        halops::pdl_trigger();
                    }
                    return;
                }
            }
            if (tok_iter > 0) {
                // Only wait for SMEM o_buf read completion before reusing it.
                cute::tma_store_wait<0>();
            }
            ++tok_iter;
            smem.bar_last_store_done.arrive();

            float mi = WideMlaDims::kMaxInitVal;
            float li = 0.0f;
            float real_mi = -CUDART_INF_F;

            CUTE_NO_UNROLL
            for (int b = 0; b < num_b; ++b) {
                const int st = r.idx();
                const bool bp = r.phase();

                uint32_t vmask32 = 0;
                if constexpr (kDirectStageMask) {
                    smem.bar_qk_done[st].wait(bp);
                    vmask32 = smem.stage_vmask[st];
                } else {
                    const int ist = r_idx.idx();
                    const bool ibp = r_idx.phase();
                    smem.bar_coord_ready[ist].wait(ibp);
                    vmask32 = smem.valid_mask[ist];
                    smem.bar_coord_free[ist].arrive();
                    r_idx.step();
                    smem.bar_qk_done[st].wait(bp);
                }
                const uint16_t vmask16 =
                    (l_warp >= 2) ? static_cast<uint16_t>(vmask32 >> 16)
                                  : static_cast<uint16_t>(vmask32 & 0xffffu);
                tcgen05_after_thread_sync();

                float p[16];
                retrieve_mask_and_reduce_p16(TmemCols::kP, vmask16, l_warp,
                                             lane_idx, smem.bar_p_free,
                                             smem.p_exchange_buf, p);

                float max0 = -CUDART_INF_F;
                float max1 = -CUDART_INF_F;
                CUTE_UNROLL
                for (int i = 0; i < 8; ++i) {
                    max0 = fmaxf(max0, p[i]);
                    max1 = fmaxf(max1, p[i + 8]);
                }
                float cur_max = fmaxf(max0, max1) * scale_log2;

                smem.rowwise_max_buf[local_tid] = cur_max;
                NamedBar::arrive_and_wait(64, pair_bar);
                cur_max = fmaxf(cur_max, smem.rowwise_max_buf[local_tid ^ 64]);
                real_mi = fmaxf(real_mi, cur_max);

                const bool should_scale_o = __any_sync(
                    0xffffffffu, cur_max - mi > WideMlaDims::kRescaleThreshold);
                float new_max = mi;
                float alpha = 1.0f;
                if (should_scale_o) {
                    new_max = fmaxf(cur_max, mi);
                    alpha = exp2f(mi - new_max);
                }
                mi = new_max;

                const float2 neg_m = {-new_max, -new_max};
                float2 sum2 = {0.0f, 0.0f};
                __nv_bfloat162 s_bf16[8];
                CUTE_UNROLL
                for (int i = 0; i < 8; ++i) {
                    float2 d = fma_rn_f32x2(float2{p[i * 2], p[i * 2 + 1]},
                                            vscale, neg_m);
                    d.x = exp2f(d.x);
                    d.y = exp2f(d.y);
                    sum2 = add_rn_f32x2(sum2, d);
                    s_bf16[i] = __float22bfloat162_rn(d);
                }
                li = fmaf(li, alpha, sum2.x + sum2.y);

                const int sst = r_s.idx();
                const bool sbp = r_s.phase();
                if (r_s.count >= 2) {
                    smem.bar_s_free[sst].wait(!sbp);
                }

                bf16* sS_cur = sS_base0 + sst * (WideMlaDims::kHeads *
                                                 WideMlaDims::kBlockTopk);
                *reinterpret_cast<__int128_t*>(sS_cur + 0) =
                    *reinterpret_cast<const __int128_t*>(s_bf16 + 0);
                *reinterpret_cast<__int128_t*>(sS_cur + 64 * 8) =
                    *reinterpret_cast<const __int128_t*>(s_bf16 + 4);

                if (b > 0 && should_scale_o) {
                    smem.bar_sv_done[r.prev_idx()].wait(r.prev_phase());
                    tcgen05_after_thread_sync();
                    rescale_o_all(alpha);
                    tcgen05_before_thread_sync();
                }

                cutlass::arch::fence_view_async_shared();
                smem.bar_so_ready[sst].arrive();

                r.step();
                r_s.step();
            }

            if (real_mi == -CUDART_INF_F) {
                li = 0.0f;
                mi = -CUDART_INF_F;
            }
            smem.rowwise_li_buf[local_tid] = li;
            if constexpr (kDirectStageMask) {
                NamedBar::arrive_and_wait(64, pair_bar);
            } else {
                NamedBar::arrive_and_wait(KernelBase::ThreadsPerWarpGroup,
                                          NamedBarIds::kWg0Sync);
            }
            li += smem.rowwise_li_buf[local_tid ^ 64];

            if (!job.is_no_split && local_tid < WideMlaDims::kHeads) {
                const float lse =
                    (li > 0.0f) ? (mi + log2f(li)) : -CUDART_INF_F;
                params.lse_accum_ptr[static_cast<int64_t>(job.accum_slot) *
                                         WideMlaDims::kHeads +
                                     local_tid] = lse;
            }

            smem.bar_sv_done[r.prev_idx()].wait(r.prev_phase());
            tcgen05_after_thread_sync();

            if (job.is_last_tok) {
                halops::pdl_trigger();
            }

            float o_scale = 0.0f;
            if (li > 0.0f) {
                if (job.is_no_split && attn_sink > -CUDART_INF_F) {
                    const float ms = fmaxf(mi, attn_sink);
                    const float d = li * exp2f(mi - ms) + exp2f(attn_sink - ms);
                    o_scale = exp2f(mi - ms) / d;
                } else {
                    o_scale = __fdividef(1.0f, li);
                }
            }
            const float2 sf = {o_scale, o_scale};
            float2 o[32];

            const CUtensorMap* tmap_dst =
                job.is_no_split ? &params.tmap_o : &params.tmap_o_accum;
            const int dst_tok_idx = job.is_no_split ? job.tok : job.accum_slot;

            auto sO = cute::make_tensor(cute::make_smem_ptr(smem.u.o_epi.o_buf),
                                        SmemLayoutOBuf{});
            uint32_t sO_c_addr[8];
            uint32_t sO_z_addr[8];
            CUTE_UNROLL
            for (int j = 0; j < 8; ++j) {
                sO_c_addr[j] = cute::cast_smem_ptr_to_uint(
                    &sO(local_tid & 63, (local_tid >> 6) * 128 + j * 8));
                sO_z_addr[j] = cute::cast_smem_ptr_to_uint(
                    &sO(local_tid & 63, 512 + (local_tid >> 6) * 64 + j * 8));
            }

            CUTE_NO_UNROLL
            for (int ch = 0; ch < 5; ++ch) {
                tmem_ld_32dp32bNx<64>(ch * 64, o);
                cutlass::arch::fence_view_async_tmem_load();
                if (ch == 4) {
                    tcgen05_before_thread_sync();
                }
                if (ch < 4) {
                    const uint32_t col_byte_off = static_cast<uint32_t>(
                        ((ch >= 2 ? 256 : 0) + (ch & 1) * 64) *
                        WideMlaDims::kHeads * sizeof(bf16));
                    CUTE_UNROLL
                    for (int j = 0; j < 8; ++j) {
                        __nv_bfloat162 ob4[4];
                        CUTE_UNROLL
                        for (int k = 0; k < 4; ++k) {
                            ob4[k] = __float22bfloat162_rn(
                                mul_rn_f32x2(o[j * 4 + k], sf));
                        }
                        smem_st_128b(sO_c_addr[j] + col_byte_off,
                                     *reinterpret_cast<const __int128_t*>(ob4));
                    }
                } else {
                    CUTE_UNROLL
                    for (int j = 0; j < 8; ++j) {
                        __nv_bfloat162 ob4[4];
                        CUTE_UNROLL
                        for (int k = 0; k < 4; ++k) {
                            ob4[k] = __float22bfloat162_rn(
                                mul_rn_f32x2(o[j * 4 + k], sf));
                        }
                        smem_st_128b(sO_z_addr[j],
                                     *reinterpret_cast<const __int128_t*>(ob4));
                    }
                }
                cutlass::arch::fence_view_async_shared();
                NamedBar::arrive_and_wait(KernelBase::ThreadsPerWarpGroup,
                                          NamedBarIds::kWg0Sync);
                if (l_warp < 2 && cute::elect_one_sync()) {
                    const int tile_col = (ch < 4)
                                             ? ((ch >= 2 ? 256 : 0) +
                                                (ch & 1) * 64 + l_warp * 128)
                                             : (512 + l_warp * 64);
                    cute::SM90_TMA_STORE_3D::copy(
                        tmap_dst,
                        smem.u.o_epi.o_buf + tile_col * WideMlaDims::kHeads,
                        tile_col, 0, dst_tok_idx);
                }
            }
            cute::tma_store_arrive();
        });

    if (tok_iter > 0) {
        // Drain all global-memory TMA stores to completion before CTA exit.
        bulk_wait_all();
    }
    NamedBar::arrive_and_wait(KernelBase::ThreadsPerWarpGroup,
                              NamedBarIds::kWg0Sync);
    if (l_warp == 0) {
        cute::TMEM::Allocator1Sm().free(smem.tmem_start_addr, TmemCols::kTotal);
    }
}

// Unified split-K BF16 combine kernel shared by decode and prefill.
template <int kHeadsPerBlock, bool kExactSplit>
__global__ void __launch_bounds__(kHeadsPerBlock* KernelBase::WarpSize)
    wide_sparse_mla_combine_kernel(const bf16* __restrict__ o_accum,
                                   const float* __restrict__ lse_accum,
                                   const float* __restrict__ sink_ptr,
                                   bf16* __restrict__ out, int T,
                                   int blocks_per_tok, int num_ctas,
                                   int total_blocks, int swizzle_P) {
    int ltok = 0;
    int p_first = 0;
    int p_last = 0;
    if constexpr (kExactSplit) {
        ltok = blockIdx.x;
        const int sp = num_ctas / T;
        p_first = ltok * sp;
        p_last = p_first + sp - 1;
    } else {
        p_last = blockIdx.x;
        const int g_start = cta_g_start(p_last, total_blocks, num_ctas);
        const int g_end = cta_g_end(p_last, total_blocks, num_ctas);
        if (g_start >= g_end) return;
        ltok = g_start / blocks_per_tok;
        const int tok_g0 = ltok * blocks_per_tok;
        p_first = cta_of_gblock(tok_g0, total_blocks, num_ctas);
        const int p_last_check =
            cta_of_gblock(tok_g0 + blocks_per_tok - 1, total_blocks, num_ctas);
        if (p_first == p_last_check || p_last != p_last_check) return;
    }

    const int phys_tok = map_logical_to_phys_tok(ltok, T, swizzle_P);
    const int num_splits = p_last - p_first + 1;
    if (num_splits <= 0 || num_splits > WideMlaDims::kMaxSplits) return;
    const int warp_idx = threadIdx.x >> 5;
    const int lane_idx = threadIdx.x & 31;
    const int h = blockIdx.y * kHeadsPerBlock + warp_idx;

    halops::pdl_wait();

    __shared__ float smem_w[kHeadsPerBlock][WideMlaDims::kMaxSplits];
    __shared__ int smem_slot[WideMlaDims::kMaxSplits];

    if (warp_idx == 0) {
        for (int s = lane_idx; s < num_splits; s += KernelBase::WarpSize) {
            const int q = p_first + s;
            if constexpr (kExactSplit) {
                smem_slot[s] = 2 * q;
            } else {
                const int q_first_ltok =
                    cta_g_start(q, total_blocks, num_ctas) / blocks_per_tok;
                smem_slot[s] = 2 * q + (ltok == q_first_ltok ? 0 : 1);
            }
        }
    }
    if constexpr (kHeadsPerBlock > 1) {
        __syncthreads();
    } else {
        __syncwarp();
    }

    float max_lse = -CUDART_INF_F;
    float lse_0 = -CUDART_INF_F;
    float lse_1 = -CUDART_INF_F;
    if (lane_idx < num_splits) {
        lse_0 = lse_accum[static_cast<int64_t>(smem_slot[lane_idx]) *
                              WideMlaDims::kHeads +
                          h];
        max_lse = fmaxf(max_lse, lse_0);
    }
    if (lane_idx + 32 < num_splits) {
        lse_1 = lse_accum[static_cast<int64_t>(smem_slot[lane_idx + 32]) *
                              WideMlaDims::kHeads +
                          h];
        max_lse = fmaxf(max_lse, lse_1);
    }
    max_lse = lane_group_max<KernelBase::WarpSize>(max_lse);

    const float m_safe = (max_lse == -CUDART_INF_F) ? 0.0f : max_lse;
    const float w0 = (lane_idx < num_splits && lse_0 > -CUDART_INF_F)
                         ? exp2f(lse_0 - m_safe)
                         : 0.0f;
    const float w1 = (lane_idx + 32 < num_splits && lse_1 > -CUDART_INF_F)
                         ? exp2f(lse_1 - m_safe)
                         : 0.0f;
    const float sum_w = warp_sum(w0 + w1);

    float norm = 0.0f;
    if (max_lse > -CUDART_INF_F && sum_w > 0.0f) {
        if (sink_ptr != nullptr) {
            const float sink_l2 = __ldg(sink_ptr + h) * CUDART_L2E_F;
            const float m_tot = fmaxf(m_safe, sink_l2);
            const float s_scale = exp2f(m_safe - m_tot);
            const float denom = sum_w * s_scale + exp2f(sink_l2 - m_tot);
            norm = (denom > 0.0f) ? (s_scale / denom) : 0.0f;
        } else {
            norm = 1.0f / sum_w;
        }
    }
    if (lane_idx < num_splits) smem_w[warp_idx][lane_idx] = w0 * norm;
    if (lane_idx + 32 < num_splits) smem_w[warp_idx][lane_idx + 32] = w1 * norm;
    __syncwarp();

    float4 acc[5] = {
        {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
    auto accum_vec4 = [&](const uint32_t* p32, float ws, float4& a0,
                          float4& a1) {
        const float2 f0 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(&p32[0]));
        const float2 f1 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(&p32[1]));
        const float2 f2 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(&p32[2]));
        const float2 f3 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(&p32[3]));
        a0.x = fmaf(ws, f0.x, a0.x);
        a0.y = fmaf(ws, f0.y, a0.y);
        a0.z = fmaf(ws, f1.x, a0.z);
        a0.w = fmaf(ws, f1.y, a0.w);
        a1.x = fmaf(ws, f2.x, a1.x);
        a1.y = fmaf(ws, f2.y, a1.y);
        a1.z = fmaf(ws, f3.x, a1.z);
        a1.w = fmaf(ws, f3.y, a1.w);
    };

    CUTE_NO_UNROLL
    for (int s = 0; s < num_splits; ++s) {
        const float ws = smem_w[warp_idx][s];
        if (ws != 0.0f) {
            const bf16* row_src =
                o_accum +
                (static_cast<int64_t>(smem_slot[s]) * WideMlaDims::kHeads + h) *
                    WideMlaDims::kDimV;
            const uint4 v0 =
                *reinterpret_cast<const uint4*>(row_src + lane_idx * 8);
            const uint4 v1 =
                *reinterpret_cast<const uint4*>(row_src + 256 + lane_idx * 8);
            const uint64_t v2 = *reinterpret_cast<const uint64_t*>(
                row_src + 512 + lane_idx * 4);
            accum_vec4(reinterpret_cast<const uint32_t*>(&v0), ws, acc[0],
                       acc[1]);
            accum_vec4(reinterpret_cast<const uint32_t*>(&v1), ws, acc[2],
                       acc[3]);
            const uint32_t lo = static_cast<uint32_t>(v2);
            const uint32_t hi = static_cast<uint32_t>(v2 >> 32);
            const float2 f0 = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162*>(&lo));
            const float2 f1 = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162*>(&hi));
            acc[4].x = fmaf(ws, f0.x, acc[4].x);
            acc[4].y = fmaf(ws, f0.y, acc[4].y);
            acc[4].z = fmaf(ws, f1.x, acc[4].z);
            acc[4].w = fmaf(ws, f1.y, acc[4].w);
        }
    }

    bf16* row_dst =
        out + (static_cast<int64_t>(phys_tok) * WideMlaDims::kHeads + h) *
                  WideMlaDims::kDimV;
    auto store_vec4 = [&](bf16* dst, const float4& a0, const float4& a1) {
        uint4 outv;
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(a0.x, a0.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(a0.z, a0.w);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(a1.x, a1.y);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(a1.z, a1.w);
        outv.x = *reinterpret_cast<const uint32_t*>(&b0);
        outv.y = *reinterpret_cast<const uint32_t*>(&b1);
        outv.z = *reinterpret_cast<const uint32_t*>(&b2);
        outv.w = *reinterpret_cast<const uint32_t*>(&b3);
        *reinterpret_cast<uint4*>(dst) = outv;
    };
    store_vec4(row_dst + lane_idx * 8, acc[0], acc[1]);
    store_vec4(row_dst + 256 + lane_idx * 8, acc[2], acc[3]);
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(acc[4].x, acc[4].y);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(acc[4].z, acc[4].w);
    *reinterpret_cast<uint64_t*>(row_dst + 512 + lane_idx * 4) =
        static_cast<uint64_t>(*reinterpret_cast<const uint32_t*>(&b0)) |
        (static_cast<uint64_t>(*reinterpret_cast<const uint32_t*>(&b1)) << 32);
}

}  // namespace halops::mla::wide_sparse
