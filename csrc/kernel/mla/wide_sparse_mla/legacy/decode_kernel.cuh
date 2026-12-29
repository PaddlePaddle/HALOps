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
#include <cuda_fp8.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>

#include <cstdint>
#include <cute/arch/tmem_allocator_sm100.hpp>
#include <cute/tensor.hpp>

#include "kernel/mla/mla_intrinsics.cuh"
#include "kernel/mla/wide_sparse_mla/legacy/config.cuh"
#include "kernel/mla/wide_sparse_mla/legacy/epilogue.cuh"
#include "kernel/mla/wide_sparse_mla/legacy/mainloop_common.cuh"
#include "kernel/mla/wide_sparse_mla/legacy/params.cuh"
#include "kernel/mla/wide_sparse_mla/legacy/schedule.cuh"
#include "kernel/mla/wide_sparse_mla/legacy/traits.cuh"

namespace halops::mla::wide_sparse_legacy {

template <bool kEvictFirstKv, bool kFp8Z>
__global__ void __launch_bounds__(DecodeConfig::kNumThreads, 1, 1)
    decode_wide_sparse_mla_kernel(__grid_constant__ const DecodeParams params) {
    constexpr int kNumBufs = DecodeConfig::kNumBufs;
    constexpr int kBlockTopk = WideMlaDims::kBlockTopk;
    constexpr int kDimC = WideMlaDims::kDimC;
    constexpr int kDimR = WideMlaDims::kDimLowrank;
    constexpr int kDimRope = WideMlaDims::kDimRope;
    constexpr int kHeads = WideMlaDims::kHeads;
    constexpr int64_t kKvHint =
        kEvictFirstKv
            ? static_cast<int64_t>(cute::TMA::CacheHintSm90::EVICT_FIRST)
            : static_cast<int64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL);

    const int tid = threadIdx.x;
    const int wg_idx = cutlass::canonical_warp_group_idx();
    const int local_tid = tid & 127;
    const int warp_idx = cutlass::canonical_warp_idx_sync();
    const int lane_idx = tid & 31;
    const int cta_id = blockIdx.x;

    const int g_start =
        cta_g_start(cta_id, params.total_blocks, params.num_ctas);
    const int g_end = cta_g_end(cta_id, params.total_blocks, params.num_ctas);
    if (g_start >= g_end) return;

    extern __shared__ char smem_raw[];
    DecodeSharedStorage& smem =
        *reinterpret_cast<DecodeSharedStorage*>(smem_raw);

    zero_k_rope_pad<kNumBufs>(smem.k_rope_pad, tid);

    if (warp_idx == 0) {
        if (cute::elect_one_sync()) {
            cute::prefetch_tma_descriptor(&params.tmap_k_raw);
            cute::prefetch_tma_descriptor(&params.tmap_k_rope);
            if constexpr (!kFp8Z) {
                cute::prefetch_tma_descriptor(&params.tmap_z);
            }
            cute::prefetch_tma_descriptor(&params.tmap_o);
            if (params.o_accum_ptr != nullptr) {
                cute::prefetch_tma_descriptor(&params.tmap_o_accum);
            }
            cute::prefetch_tma_descriptor(&params.tmap_q_cz);
            cute::prefetch_tma_descriptor(&params.tmap_q_rope);

            smem.bar_last_store_done.init(KernelBase::ThreadsPerWarpGroup);
            smem.bar_q_tma.init(1);
            smem.bar_q_utccp.init(1);
            for (int s = 0; s < kNumBufs; ++s) {
                smem.bar_coord_ready[s].init(KernelBase::WarpSize);
                smem.bar_coord_free[s].init(1 + 1 +
                                            KernelBase::ThreadsPerWarpGroup);
                smem.bar_scale_ready[s].init(KernelBase::WarpSize);
                smem.bar_scale_free[s].init(KernelBase::ThreadsPerWarpGroup);
                smem.bar_raw_ready[s].init(1);
                smem.bar_raw_free[s].init(KernelBase::ThreadsPerWarpGroup);
                smem.bar_deq_ready[s].init(KernelBase::ThreadsPerWarpGroup);
                smem.bar_zr_ready[s].init(kFp8Z ? KernelBase::WarpSize : 1);
                smem.bar_rope_free[s].init(1);
                smem.bar_qk_done[s].init(1);
                smem.bar_sv_done[s].init(1);
            }
            smem.bar_p_free.init(KernelBase::ThreadsPerWarpGroup);
            smem.bar_so_ready.init(KernelBase::ThreadsPerWarpGroup);
            cutlass::arch::fence_barrier_init();
        }
        cute::TMEM::Allocator1Sm().allocate(TmemCols::kTotal,
                                            &smem.tmem_start_addr);
        cute::TMEM::Allocator1Sm().release_allocation_lock();
    }
    halops::pdl_wait();
    __syncthreads();

    if (wg_idx == 0) {
        cutlass::arch::warpgroup_reg_alloc<DecodeConfig::kSoftmaxRegs>();
        run_softmax_epilogue_wg<kNumBufs, true>(params, smem, cta_id, g_start,
                                                g_end, local_tid, lane_idx);
    } else if (wg_idx == 1) {
        cutlass::arch::warpgroup_reg_dealloc<DecodeConfig::kAuxRegs>();
        const int w = cutlass::canonical_warp_idx_sync();

        if (w == 4 && cute::elect_one_sync()) {
            TiledMMA_QK_CZ mma_qk_cz;
            TiledMMA_QK_Rope mma_qk_rope;
            TiledMMA_PV_C mma_pv_c;
            TiledMMA_PV_Z mma_pv_z;

            auto tP = cute::partition_fragment_C(
                mma_qk_cz,
                cute::Shape<cute::Int<kHeads>, cute::Int<kBlockTopk * 2>>{});
            auto tO_c = cute::partition_fragment_C(
                mma_pv_c, cute::Shape<cute::Int<kHeads>, cute::Int<kDimC>>{});
            auto tO_z = cute::partition_fragment_C(
                mma_pv_z, cute::Shape<cute::Int<kHeads>, cute::Int<kDimR>>{});
            tP.data().get() = TmemCols::kP;
            tO_c.data().get() = TmemCols::kOC;
            tO_z.data().get() = TmemCols::kOZ;

            auto tQ_c =
                mma_qk_cz.get_slice(cute::_0{})
                    .make_fragment_A(cute::partition_shape_A(
                        mma_qk_cz, cute::Shape<cute::Int<kHeads>,
                                               cute::Int<kDimC / 2>>{}));
            auto tQ_z =
                mma_qk_cz.get_slice(cute::_0{})
                    .make_fragment_A(cute::partition_shape_A(
                        mma_qk_cz, cute::Shape<cute::Int<kHeads>,
                                               cute::Int<kDimR / 2>>{}));
            tQ_c.data().get() = TmemCols::kQC;
            tQ_z.data().get() = TmemCols::kQZ;

            auto sQ_rope = cute::make_tensor(cute::make_smem_ptr(smem.sQ_rope),
                                             SmemLayoutQRope{});
            auto sS_t =
                cute::make_tensor(cute::make_smem_ptr(smem.sS), SmemLayoutS{});

            cute::UMMA::SmemDescriptor sQ_cz_desc = cute::UMMA::make_umma_desc<
                cute::UMMA::Major::K>(cute::make_tensor(
                cute::make_smem_ptr(smem.u.q_init.q_cz),
                cute::tile_to_shape(
                    cute::UMMA::Layout_K_SW128_Atom<bf16>{},
                    cute::Shape<cute::Int<kHeads * 2>, cute::Int<64>>{})));

            RingState<kNumBufs> r_qk;
            RingState<kNumBufs> r_pv;
            int so_step = 0;

            auto issue_qk = [&]() {
                const int st = r_qk.idx();
                const bool bp = r_qk.phase();
                if (r_qk.count >= 1) {
                    smem.bar_p_free.wait((r_qk.count - 1) & 1);
                }
                issue_qk_rope_and_z(smem, st, bp, mma_qk_rope, mma_qk_cz,
                                    sQ_rope, tQ_z, tP);

                smem.bar_deq_ready[st].wait(bp);
                tcgen05_after_thread_sync();
                auto sK_c =
                    cute::make_tensor(cute::make_smem_ptr(smem.u.kv.v[st].k_c),
                                      SmemLayoutKTilesDualGemm<4>{});
                umma_ts(mma_qk_cz, tQ_c, sK_c, tP, false);
                umma_arrive_noelect(smem.bar_qk_done[st]);
                r_qk.step();
            };

            for_each_tok<true>(
                params, cta_id, g_start, g_end, [&](const TokJob& job) {
                    load_q_to_tmem(params, smem, sQ_cz_desc, job);

                    const int num_b = job.end_b - job.start_b;
                    issue_qk();

                    CUTE_NO_UNROLL
                    for (int b = 0; b < num_b; ++b) {
                        if (b + 1 < num_b) {
                            issue_qk();
                        }

                        smem.bar_so_ready.wait(so_step & 1);
                        tcgen05_after_thread_sync();
                        ++so_step;

                        issue_pv_stage(smem, r_pv.idx(), b == 0, mma_pv_c,
                                       mma_pv_z, sS_t, tO_c, tO_z);
                        r_pv.step();
                    }
                });

        } else if (w == 5 && cute::elect_one_sync()) {
            // Dedicated TMA Warp 5: FP8 k_raw rows into sRaw[st].
            RingState<kNumBufs> r;
            for_each_tok<
                true>(params, cta_id, g_start, g_end, [&](const TokJob& job) {
                const int num_b = job.end_b - job.start_b;
                CUTE_NO_UNROLL
                for (int b = 0; b < num_b; ++b) {
                    const int st = r.idx();
                    const bool bp = r.phase();
                    smem.bar_coord_ready[st].wait(bp);
                    if (r.count >= kNumBufs) {
                        smem.bar_raw_free[st].wait(!bp);
                    }
                    uint8_t* raw_dst = smem.sRaw[st];
                    int4 cur_r4 =
                        *reinterpret_cast<const int4*>(&smem.tma_coord[st][0]);
                    int4 nxt_r4{};
                    CUTE_UNROLL
                    for (int row = 0; row < kBlockTopk;
                         row += Sm100::Gather4Rows) {
                        if (row + Sm100::Gather4Rows < kBlockTopk) {
                            nxt_r4 = *reinterpret_cast<const int4*>(
                                &smem.tma_coord[st][row + Sm100::Gather4Rows]);
                        }
                        tma_gather4(&params.tmap_k_raw, smem.bar_raw_ready[st],
                                    raw_dst + row * kDimC, 0, cur_r4, kKvHint);
                        cur_r4 = nxt_r4;
                    }
                    smem.bar_raw_ready[st].arrive_and_expect_tx(kBlockTopk *
                                                                kDimC);
                    smem.bar_coord_free[st].arrive();
                    r.step();
                }
            });

        } else if (w == 6) {
            if constexpr (!kFp8Z) {
                if (cute::elect_one_sync()) {
                    // TMA Warp 6 (BF16 lowrank): k_z (8 KB) + k_rope (4 KB).
                    RingState<kNumBufs> r;
                    for_each_tok<true>(
                        params, cta_id, g_start, g_end, [&](const TokJob& job) {
                            smem.bar_q_utccp.wait(job.tok_phase);
                            const int num_b = job.end_b - job.start_b;
                            CUTE_NO_UNROLL
                            for (int b = 0; b < num_b; ++b) {
                                const int st = r.idx();
                                const bool bp = r.phase();
                                smem.bar_coord_ready[st].wait(bp);
                                if (r.count >= kNumBufs) {
                                    smem.bar_sv_done[st].wait(!bp);
                                    smem.bar_rope_free[st].wait(!bp);
                                }
                                bf16* kz_dst = smem.u.kv.v[st].k_z;
                                bf16* kr_dst = smem.k_rope_pad[st];
                                int4 cur_r4 = *reinterpret_cast<const int4*>(
                                    &smem.tma_coord[st][0]);
                                int4 nxt_r4{};
                                CUTE_UNROLL
                                for (int row = 0; row < kBlockTopk;
                                     row += Sm100::Gather4Rows) {
                                    if (row + Sm100::Gather4Rows < kBlockTopk) {
                                        nxt_r4 = *reinterpret_cast<const int4*>(
                                            &smem.tma_coord
                                                 [st]
                                                 [row + Sm100::Gather4Rows]);
                                    }
                                    tma_gather4(
                                        &params.tmap_z, smem.bar_zr_ready[st],
                                        kz_dst + 0 * kBlockTopk * 64 + row * 64,
                                        0, cur_r4, kKvHint);
                                    tma_gather4(
                                        &params.tmap_z, smem.bar_zr_ready[st],
                                        kz_dst + 1 * kBlockTopk * 64 + row * 64,
                                        64, cur_r4, kKvHint);
                                    tma_gather4(&params.tmap_k_rope,
                                                smem.bar_zr_ready[st],
                                                kr_dst + row * 64, 0, cur_r4,
                                                kKvHint);
                                    cur_r4 = nxt_r4;
                                }
                                smem.bar_zr_ready[st].arrive_and_expect_tx(
                                    kBlockTopk * (kDimR + kDimRope) *
                                    sizeof(bf16));
                                smem.bar_coord_free[st].arrive();
                                r.step();
                            }
                        });
                }
            } else {
                // Warp 6 (FP8 lowrank): Lane 0 TMA Gather4 k_rope (4 KB) +
                // all 32 lanes coalesced FP8 z -> SW128 SMEM.
                const int tile = lane_idx >> 4;
                const int idx_in_tile = (lane_idx >> 1) & 7;
                const int sub8 = (lane_idx & 1) * 8;
                const uint32_t lane_tile_off = tile * (kBlockTopk * 128) + sub8;
                const uint8_t* z_base = params.z_fp8_ptr;
                const int64_t z_stride = params.z_stride_bytes;

                RingState<kNumBufs> r;
                for_each_tok<true>(
                    params, cta_id, g_start, g_end, [&](const TokJob& job) {
                        smem.bar_q_utccp.wait(job.tok_phase);
                        const int num_b = job.end_b - job.start_b;
                        CUTE_NO_UNROLL
                        for (int b = 0; b < num_b; ++b) {
                            const int st = r.idx();
                            const bool bp = r.phase();
                            smem.bar_coord_ready[st].wait(bp);
                            const int my_c = smem.tma_coord[st][lane_idx];
                            const float my_sc =
                                (my_c >= 0)
                                    ? __ldg(reinterpret_cast<const float*>(
                                          z_base +
                                          static_cast<int64_t>(my_c) *
                                              z_stride +
                                          kDimR))
                                    : 0.0f;
                            const __nv_bfloat16 my_sc_bf =
                                __float2bfloat16_rn(my_sc);
                            const uint16_t my_sc_u16 =
                                *reinterpret_cast<const uint16_t*>(&my_sc_bf);

                            if (r.count >= kNumBufs) {
                                smem.bar_sv_done[st].wait(!bp);
                                smem.bar_rope_free[st].wait(!bp);
                            }
                            if (cute::elect_one_sync()) {
                                bf16* kr_dst = smem.k_rope_pad[st];
                                int4 cur_r4 = *reinterpret_cast<const int4*>(
                                    &smem.tma_coord[st][0]);
                                int4 nxt_r4{};
                                CUTE_UNROLL
                                for (int row = 0; row < kBlockTopk;
                                     row += Sm100::Gather4Rows) {
                                    if (row + Sm100::Gather4Rows < kBlockTopk) {
                                        nxt_r4 = *reinterpret_cast<const int4*>(
                                            &smem.tma_coord
                                                 [st]
                                                 [row + Sm100::Gather4Rows]);
                                    }
                                    tma_gather4(&params.tmap_k_rope,
                                                smem.bar_zr_ready[st],
                                                kr_dst + row * 64, 0, cur_r4,
                                                kKvHint);
                                    cur_r4 = nxt_r4;
                                }
                            }
                            __syncwarp();
                            if (cute::elect_one_sync()) {
                                smem.bar_coord_free[st].arrive();
                            }

                            const uint32_t kz_base =
                                cute::cast_smem_ptr_to_uint(
                                    smem.u.kv.v[st].k_z) +
                                lane_tile_off;
                            CUTE_UNROLL
                            for (int r0 = 0; r0 < kBlockTopk; r0 += 4) {
                                const int c0 =
                                    __shfl_sync(0xffffffffu, my_c, r0 + 0);
                                const int c1 =
                                    __shfl_sync(0xffffffffu, my_c, r0 + 1);
                                const int c2 =
                                    __shfl_sync(0xffffffffu, my_c, r0 + 2);
                                const int c3 =
                                    __shfl_sync(0xffffffffu, my_c, r0 + 3);
                                const uint32_t raw0 =
                                    (c0 >= 0)
                                        ? __ldg(
                                              reinterpret_cast<const uint32_t*>(
                                                  z_base +
                                                  static_cast<int64_t>(c0) *
                                                      z_stride) +
                                              lane_idx)
                                        : 0u;
                                const uint32_t raw1 =
                                    (c1 >= 0)
                                        ? __ldg(
                                              reinterpret_cast<const uint32_t*>(
                                                  z_base +
                                                  static_cast<int64_t>(c1) *
                                                      z_stride) +
                                              lane_idx)
                                        : 0u;
                                const uint32_t raw2 =
                                    (c2 >= 0)
                                        ? __ldg(
                                              reinterpret_cast<const uint32_t*>(
                                                  z_base +
                                                  static_cast<int64_t>(c2) *
                                                      z_stride) +
                                              lane_idx)
                                        : 0u;
                                const uint32_t raw3 =
                                    (c3 >= 0)
                                        ? __ldg(
                                              reinterpret_cast<const uint32_t*>(
                                                  z_base +
                                                  static_cast<int64_t>(c3) *
                                                      z_stride) +
                                              lane_idx)
                                        : 0u;

                                const uint16_t s0 =
                                    __shfl_sync(0xffffffffu, my_sc_u16, r0 + 0);
                                const uint16_t s1 =
                                    __shfl_sync(0xffffffffu, my_sc_u16, r0 + 1);
                                const uint16_t s2 =
                                    __shfl_sync(0xffffffffu, my_sc_u16, r0 + 2);
                                const uint16_t s3 =
                                    __shfl_sync(0xffffffffu, my_sc_u16, r0 + 3);

                                auto deq_store = [&](int rr, uint32_t raw4,
                                                     uint16_t sc_u16) {
                                    const nv_bfloat16 sc_bf =
                                        *reinterpret_cast<const nv_bfloat16*>(
                                            &sc_u16);
                                    const auto* f8 = reinterpret_cast<
                                        const __nv_fp8x2_e4m3*>(&raw4);
                                    nv_bfloat162 out2[2];
                                    out2[0] = fp8x2_to_bf16x2_with_scale(f8[0],
                                                                         sc_bf);
                                    out2[1] = fp8x2_to_bf16x2_with_scale(f8[1],
                                                                         sc_bf);
                                    const uint32_t dst_addr =
                                        kz_base + rr * 128 +
                                        ((idx_in_tile ^ (rr & 7)) * 16);
                                    asm volatile(
                                        "st.weak.shared::cta.b64 [%0], %1;\n"
                                        :
                                        : "r"(dst_addr),
                                          "l"(*reinterpret_cast<
                                              const uint64_t*>(out2)));
                                };
                                deq_store(r0 + 0, raw0, s0);
                                deq_store(r0 + 1, raw1, s1);
                                deq_store(r0 + 2, raw2, s2);
                                deq_store(r0 + 3, raw3, s3);
                            }
                            cutlass::arch::fence_view_async_shared();
                            if (lane_idx == 0) {
                                smem.bar_zr_ready[st].arrive_and_expect_tx(
                                    kBlockTopk * kDimRope * sizeof(bf16));
                            } else {
                                smem.bar_zr_ready[st].arrive();
                            }
                            r.step();
                        }
                    });
            }

        } else if (w == 7) {
            RingState<kNumBufs> r;
            const uint8_t* kv_base = params.kv_fp8_ptr;
            for_each_tok<true>(
                params, cta_id, g_start, g_end, [&](const TokJob& job) {
                    const int* g_idx_row =
                        params.indices_ptr +
                        static_cast<int64_t>(job.tok) * params.K;
                    const int num_b = job.end_b - job.start_b;

                    auto load_idx1 = [&](int blk) -> int {
                        const int col = blk * kBlockTopk + lane_idx;
                        return (col < params.K) ? __ldg(g_idx_row + col) : -1;
                    };

                    int cur_idx = load_idx1(job.start_b);
                    CUTE_NO_UNROLL
                    for (int b = 0; b < num_b; ++b) {
                        const int blk = job.start_b + b;
                        const int st = r.idx();
                        const bool bp = r.phase();

                        const int next_idx =
                            (b + 1 < num_b) ? load_idx1(blk + 1) : -1;

                        const int abs_pos = blk * kBlockTopk + lane_idx;
                        const bool ok = (abs_pos < job.topk_len) &&
                                        (cur_idx >= 0) &&
                                        (cur_idx < params.num_kv_rows);
                        const int c0 = ok ? cur_idx : -1;
                        const uint32_t vmask = __ballot_sync(0xffffffffu, ok);

                        if (r.count >= kNumBufs) {
                            smem.bar_coord_free[st].wait(!bp);
                        }
                        smem.tma_coord[st][lane_idx] = c0;
                        if (lane_idx == 0) smem.valid_mask[st] = vmask;
                        smem.bar_coord_ready[st].arrive();

                        const float4 s0 =
                            ok ? __ldg(reinterpret_cast<const float4*>(
                                     kv_base +
                                     static_cast<int64_t>(c0) *
                                         WideMlaDims::kFp8RowBytes +
                                     kDimC))
                               : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        const __nv_bfloat162 sc_a =
                            __floats2bfloat162_rn(s0.x, s0.y);
                        const __nv_bfloat162 sc_b =
                            __floats2bfloat162_rn(s0.z, s0.w);
                        const uint64_t sc_packed =
                            static_cast<uint64_t>(
                                *reinterpret_cast<const uint32_t*>(&sc_a)) |
                            (static_cast<uint64_t>(
                                 *reinterpret_cast<const uint32_t*>(&sc_b))
                             << 32);

                        if (r.count >= kNumBufs) {
                            smem.bar_scale_free[st].wait(!bp);
                        }
                        *reinterpret_cast<uint64_t*>(
                            &smem.scales[st][lane_idx][0]) = sc_packed;
                        smem.bar_scale_ready[st].arrive();

                        cur_idx = next_idx;
                        r.step();
                    }
                });
        }

    } else {
        // WG2 (Warps 8..11): Zero-barrier FP8 -> BF16 dequantizer.
        cutlass::arch::warpgroup_reg_dealloc<DecodeConfig::kDequantRegs>();

        const int l_warp = local_tid >> 5;
        const int w_row_base = l_warp * 8;
        const int t_in_half = lane_idx >> 3;
        const int idx_in_tile = lane_idx & 7;
        const int sc_grp_lo = t_in_half >> 1;
        const int sc_grp_hi = 2 + (t_in_half >> 1);

        RingState<kNumBufs> r;
        for_each_tok<true>(
            params, cta_id, g_start, g_end, [&](const TokJob& job) {
                smem.bar_q_utccp.wait(job.tok_phase);
                const int num_b = job.end_b - job.start_b;
                CUTE_NO_UNROLL
                for (int b = 0; b < num_b; ++b) {
                    const int st = r.idx();
                    const bool bp = r.phase();

                    smem.bar_scale_ready[st].wait(bp);
                    nv_bfloat16 sc_lo[8];
                    nv_bfloat16 sc_hi[8];
                    CUTE_UNROLL
                    for (int lr = 0; lr < 8; ++lr) {
                        sc_lo[lr] = smem.scales[st][w_row_base + lr][sc_grp_lo];
                        sc_hi[lr] = smem.scales[st][w_row_base + lr][sc_grp_hi];
                    }
                    smem.bar_scale_free[st].arrive();

                    smem.bar_raw_ready[st].wait(bp);

                    const uint8_t* raw_base = smem.sRaw[st];
                    const uint32_t kc_base =
                        cute::cast_smem_ptr_to_uint(smem.u.kv.v[st].k_c);
                    const uint32_t dst_lo_tile =
                        kc_base + t_in_half * (kBlockTopk * 128);
                    const uint32_t dst_hi_tile =
                        kc_base + (4 + t_in_half) * (kBlockTopk * 128);

                    CUTE_UNROLL
                    for (int lr = 0; lr < 8; ++lr) {
                        const int r_idx = w_row_base + lr;
                        const uint32_t row_swiz_off =
                            r_idx * 128 + ((idx_in_tile ^ lr) * 16);

                        const uint64_t w_lo =
                            *reinterpret_cast<const uint64_t*>(
                                raw_base + r_idx * kDimC + lane_idx * 8);
                        const uint64_t w_hi =
                            *reinterpret_cast<const uint64_t*>(
                                raw_base + r_idx * kDimC + 256 + lane_idx * 8);

                        const auto* f8_lo =
                            reinterpret_cast<const __nv_fp8x2_e4m3*>(&w_lo);
                        const auto* f8_hi =
                            reinterpret_cast<const __nv_fp8x2_e4m3*>(&w_hi);

                        nv_bfloat162 out_lo[4];
                        nv_bfloat162 out_hi[4];
                        CUTE_UNROLL
                        for (int i = 0; i < 4; ++i) {
                            out_lo[i] =
                                fp8x2_to_bf16x2_with_scale(f8_lo[i], sc_lo[lr]);
                            out_hi[i] =
                                fp8x2_to_bf16x2_with_scale(f8_hi[i], sc_hi[lr]);
                        }

                        if (lr == 0 && r.count >= kNumBufs) {
                            smem.bar_sv_done[st].wait(!bp);
                        }

                        smem_st_128b(
                            dst_lo_tile + row_swiz_off,
                            *reinterpret_cast<const __int128_t*>(out_lo));
                        smem_st_128b(
                            dst_hi_tile + row_swiz_off,
                            *reinterpret_cast<const __int128_t*>(out_hi));
                    }

                    cutlass::arch::fence_view_async_shared();
                    smem.bar_raw_free[st].arrive();
                    smem.bar_deq_ready[st].arrive();
                    r.step();
                }
            });
    }
}

}  // namespace halops::mla::wide_sparse_legacy
