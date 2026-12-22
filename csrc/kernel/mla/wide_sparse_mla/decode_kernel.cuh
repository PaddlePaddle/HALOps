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
#include "kernel/mla/wide_sparse_mla/config.cuh"
#include "kernel/mla/wide_sparse_mla/epilogue.cuh"
#include "kernel/mla/wide_sparse_mla/mainloop_common.cuh"
#include "kernel/mla/wide_sparse_mla/params.cuh"
#include "kernel/mla/wide_sparse_mla/schedule.cuh"
#include "kernel/mla/wide_sparse_mla/traits.cuh"

namespace halops::mla::wide_sparse {

CUTE_DEVICE uint4 smem_ld_128b(uint32_t smem_addr) {
    uint4 data;
    asm volatile("ld.shared::cta.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(data.x), "=r"(data.y), "=r"(data.z), "=r"(data.w)
                 : "r"(smem_addr));
    return data;
}

CUTE_DEVICE nv_bfloat162 fp8x2_to_bf16x2_mul(__nv_fp8x2_e4m3 data,
                                             nv_bfloat162 scale2) {
    uint32_t bf;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;"
        : "=r"(bf)
        : "h"(*reinterpret_cast<const unsigned short*>(&data)));
    return __hmul2(*reinterpret_cast<const nv_bfloat162*>(&bf), scale2);
}

template <bool kEvictFirstKv, LowrankMode kMode>
__global__ void __launch_bounds__(DecodeConfig::kNumThreads, 1, 1)
    decode_wide_sparse_mla_kernel(__grid_constant__ const DecodeParams params) {
    constexpr int kNumBufs = DecodeConfig::kNumBufs;
    constexpr int kNumIndexBufs = DecodeConfig::kNumIndexBufs;
    constexpr int kBlockTopk = WideMlaDims::kBlockTopk;
    constexpr int kDimC = WideMlaDims::kDimC;
    constexpr int kDimR = WideMlaDims::kDimLowrank;
    constexpr int kDimRope = WideMlaDims::kDimRope;
    constexpr int kRawCSmemStride = WideMlaDims::kRawCSmemStride;
    constexpr int kRawZSmemStride = WideMlaDims::kRawZSmemStride;
    constexpr int kHeads = WideMlaDims::kHeads;
    constexpr bool kIsTmaFp8Z = (kMode == LowrankMode::kFp8InlineTma);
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
            if constexpr (kMode != LowrankMode::kFp8InlineLegacy) {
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
            for (int s = 0; s < kNumIndexBufs; ++s) {
                smem.bar_coord_ready[s].init(KernelBase::WarpSize);
                smem.bar_coord_free[s].init(1 + 1 +
                                            KernelBase::ThreadsPerWarpGroup);
                smem.bar_scale_ready[s].init(KernelBase::WarpSize);
                smem.bar_scale_free[s].init(KernelBase::ThreadsPerWarpGroup);
            }
            for (int s = 0; s < kNumBufs; ++s) {
                smem.bar_raw_ready[s].init(kIsTmaFp8Z ? 2 : 1);
                smem.bar_deq_ready[s].init(KernelBase::ThreadsPerWarpGroup);
                smem.bar_zr_ready[s].init(
                    (kMode == LowrankMode::kFp8InlineLegacy)
                        ? KernelBase::WarpSize
                        : 1);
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
        run_softmax_epilogue_wg<kNumBufs, true, kNumIndexBufs>(
            params, smem, cta_id, g_start, g_end, local_tid, lane_idx);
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
                if constexpr (kIsTmaFp8Z) {
                    smem.bar_zr_ready[st].wait(bp);
                    tcgen05_after_thread_sync();
                    auto sK_rp = cute::make_tensor(
                        cute::make_smem_ptr(smem.k_rope_pad[st]),
                        SmemLayoutKRopePad{});
                    umma_ss(mma_qk_rope, sQ_rope, sK_rp, tP, true);
                    umma_arrive_noelect(smem.bar_rope_free[st]);

                    smem.bar_deq_ready[st].wait(bp);
                    tcgen05_after_thread_sync();
                    auto sK_z = cute::make_tensor(
                        cute::make_smem_ptr(smem.u.kv.v[st].k_z),
                        SmemLayoutKTilesDualGemm<1>{});
                    umma_ts(mma_qk_cz, tQ_z, sK_z, tP, false);
                    auto sK_c = cute::make_tensor(
                        cute::make_smem_ptr(smem.u.kv.v[st].k_c),
                        SmemLayoutKTilesDualGemm<4>{});
                    umma_ts(mma_qk_cz, tQ_c, sK_c, tP, false);
                } else {
                    issue_qk_rope_and_z(smem, st, bp, mma_qk_rope, mma_qk_cz,
                                        sQ_rope, tQ_z, tP);

                    smem.bar_deq_ready[st].wait(bp);
                    tcgen05_after_thread_sync();
                    auto sK_c = cute::make_tensor(
                        cute::make_smem_ptr(smem.u.kv.v[st].k_c),
                        SmemLayoutKTilesDualGemm<4>{});
                    umma_ts(mma_qk_cz, tQ_c, sK_c, tP, false);
                }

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
            RingState<kNumBufs> r;
            RingState<kNumIndexBufs> r_idx;
            for_each_tok<
                true>(params, cta_id, g_start, g_end, [&](const TokJob& job) {
                smem.bar_q_utccp.wait(job.tok_phase);
                const int num_b = job.end_b - job.start_b;
                CUTE_NO_UNROLL
                for (int b = 0; b < num_b; ++b) {
                    const int st = r.idx();
                    const bool bp = r.phase();
                    const int ist = r_idx.idx();
                    const bool ibp = r_idx.phase();
                    smem.bar_coord_ready[ist].wait(ibp);
                    if (r.count >= kNumBufs) {
                        smem.bar_sv_done[st].wait(!bp);
                    }
                    uint8_t* raw_dst =
                        reinterpret_cast<uint8_t*>(smem.u.kv.v[st].k_c);
                    int4 cur_r4 =
                        *reinterpret_cast<const int4*>(&smem.tma_coord[ist][0]);
                    int4 nxt_r4{};
                    CUTE_UNROLL
                    for (int row = 0; row < kBlockTopk;
                         row += Sm100::Gather4Rows) {
                        if (row + Sm100::Gather4Rows < kBlockTopk) {
                            nxt_r4 = *reinterpret_cast<const int4*>(
                                &smem.tma_coord[ist][row + Sm100::Gather4Rows]);
                        }
                        tma_gather4(&params.tmap_k_raw, smem.bar_raw_ready[st],
                                    raw_dst + row * kRawCSmemStride, 0, cur_r4,
                                    kKvHint);
                        cur_r4 = nxt_r4;
                    }
                    smem.bar_raw_ready[st].arrive_and_expect_tx(
                        kBlockTopk * kRawCSmemStride);
                    smem.bar_coord_free[ist].arrive();
                    r.step();
                    r_idx.step();
                }
            });

        } else if (w == 6) {
            if constexpr (kMode == LowrankMode::kBf16) {
                if (cute::elect_one_sync()) {
                    // TMA Warp 6 (BF16 lowrank): k_z (8 KB) + k_rope (4 KB).
                    RingState<kNumBufs> r;
                    RingState<kNumIndexBufs> r_idx;
                    for_each_tok<true>(
                        params, cta_id, g_start, g_end, [&](const TokJob& job) {
                            smem.bar_q_utccp.wait(job.tok_phase);
                            const int num_b = job.end_b - job.start_b;
                            CUTE_NO_UNROLL
                            for (int b = 0; b < num_b; ++b) {
                                const int st = r.idx();
                                const bool bp = r.phase();
                                const int ist = r_idx.idx();
                                const bool ibp = r_idx.phase();
                                smem.bar_coord_ready[ist].wait(ibp);
                                if (r.count >= kNumBufs) {
                                    smem.bar_sv_done[st].wait(!bp);
                                    smem.bar_rope_free[st].wait(!bp);
                                }
                                bf16* kz_dst = smem.u.kv.v[st].k_z;
                                bf16* kr_dst = smem.k_rope_pad[st];
                                int4 cur_r4 = *reinterpret_cast<const int4*>(
                                    &smem.tma_coord[ist][0]);
                                int4 nxt_r4{};
                                CUTE_UNROLL
                                for (int row = 0; row < kBlockTopk;
                                     row += Sm100::Gather4Rows) {
                                    if (row + Sm100::Gather4Rows < kBlockTopk) {
                                        nxt_r4 = *reinterpret_cast<const int4*>(
                                            &smem.tma_coord
                                                 [ist]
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
                                smem.bar_coord_free[ist].arrive();
                                r.step();
                                r_idx.step();
                            }
                        });
                }
            } else if constexpr (kIsTmaFp8Z) {
                if (cute::elect_one_sync()) {
                    RingState<kNumBufs> r;
                    RingState<kNumIndexBufs> r_idx;
                    for_each_tok<true>(
                        params, cta_id, g_start, g_end, [&](const TokJob& job) {
                            const int num_b = job.end_b - job.start_b;
                            CUTE_NO_UNROLL
                            for (int b = 0; b < num_b; ++b) {
                                const int st = r.idx();
                                const bool bp = r.phase();
                                const int ist = r_idx.idx();
                                const bool ibp = r_idx.phase();
                                smem.bar_coord_ready[ist].wait(ibp);
                                int4 coords[kBlockTopk / Sm100::Gather4Rows];
                                CUTE_UNROLL
                                for (int g = 0;
                                     g < kBlockTopk / Sm100::Gather4Rows; ++g) {
                                    coords[g] = *reinterpret_cast<const int4*>(
                                        &smem.tma_coord[ist]
                                                       [g *
                                                        Sm100::Gather4Rows]);
                                }
                                smem.bar_coord_free[ist].arrive();

                                if (r.count >= kNumBufs) {
                                    smem.bar_rope_free[st].wait(!bp);
                                }
                                bf16* kr_dst = smem.k_rope_pad[st];
                                CUTE_UNROLL
                                for (int g = 0;
                                     g < kBlockTopk / Sm100::Gather4Rows; ++g) {
                                    tma_gather4(
                                        &params.tmap_k_rope,
                                        smem.bar_zr_ready[st],
                                        kr_dst +
                                            g * Sm100::Gather4Rows * kDimRope,
                                        0, coords[g], kKvHint);
                                }
                                smem.bar_zr_ready[st].arrive_and_expect_tx(
                                    kBlockTopk * kDimRope * sizeof(bf16));

                                if (b == 0) {
                                    smem.bar_q_utccp.wait(job.tok_phase);
                                }
                                if (r.count >= kNumBufs) {
                                    smem.bar_sv_done[st].wait(!bp);
                                }
                                uint8_t* zr_dst = reinterpret_cast<uint8_t*>(
                                    smem.u.kv.v[st].k_z);
                                CUTE_UNROLL
                                for (int g = 0;
                                     g < kBlockTopk / Sm100::Gather4Rows; ++g) {
                                    tma_gather4(
                                        &params.tmap_z, smem.bar_raw_ready[st],
                                        zr_dst + g * Sm100::Gather4Rows *
                                                     kRawZSmemStride,
                                        0, coords[g], kKvHint);
                                }
                                smem.bar_raw_ready[st].arrive_and_expect_tx(
                                    kBlockTopk * kRawZSmemStride);

                                r.step();
                                r_idx.step();
                            }
                        });
                }
            } else {
                // Warp 6 (Legacy 132B FP8 lowrank): Lane 0 TMA Gather4 k_rope +
                // all 32 lanes coalesced FP8 z -> SW128 SMEM.
                const int tile = lane_idx >> 4;
                const int idx_in_tile = (lane_idx >> 1) & 7;
                const int sub8 = (lane_idx & 1) * 8;
                const uint32_t lane_tile_off = tile * (kBlockTopk * 128) + sub8;
                const uint8_t* z_base = params.z_fp8_ptr;
                const int64_t z_stride = params.z_stride_bytes;

                RingState<kNumBufs> r;
                RingState<kNumIndexBufs> r_idx;
                for_each_tok<true>(
                    params, cta_id, g_start, g_end, [&](const TokJob& job) {
                        smem.bar_q_utccp.wait(job.tok_phase);
                        const int num_b = job.end_b - job.start_b;
                        CUTE_NO_UNROLL
                        for (int b = 0; b < num_b; ++b) {
                            const int st = r.idx();
                            const bool bp = r.phase();
                            const int ist = r_idx.idx();
                            const bool ibp = r_idx.phase();
                            smem.bar_coord_ready[ist].wait(ibp);
                            const int my_c = smem.tma_coord[ist][lane_idx];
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
                                    &smem.tma_coord[ist][0]);
                                int4 nxt_r4{};
                                CUTE_UNROLL
                                for (int row = 0; row < kBlockTopk;
                                     row += Sm100::Gather4Rows) {
                                    if (row + Sm100::Gather4Rows < kBlockTopk) {
                                        nxt_r4 = *reinterpret_cast<const int4*>(
                                            &smem.tma_coord
                                                 [ist]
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
                                smem.bar_coord_free[ist].arrive();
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
                            r_idx.step();
                        }
                    });
            }

        } else if (w == 7) {
            RingState<kNumIndexBufs> r_idx;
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
                        const int ist = r_idx.idx();
                        const bool ibp = r_idx.phase();

                        const int next_idx =
                            (b + 1 < num_b) ? load_idx1(blk + 1) : -1;

                        const int abs_pos = blk * kBlockTopk + lane_idx;
                        const bool ok = (abs_pos < job.topk_len) &&
                                        (cur_idx >= 0) &&
                                        (cur_idx < params.num_kv_rows);
                        const int c0 = ok ? cur_idx : -1;
                        const uint32_t vmask = __ballot_sync(0xffffffffu, ok);

                        if (r_idx.count >= kNumIndexBufs) {
                            smem.bar_coord_free[ist].wait(!ibp);
                        }
                        smem.tma_coord[ist][lane_idx] = c0;
                        if (lane_idx == 0) smem.valid_mask[ist] = vmask;
                        smem.bar_coord_ready[ist].arrive();

                        const float4 s0 =
                            ok ? __ldg(reinterpret_cast<const float4*>(
                                     kv_base +
                                     static_cast<int64_t>(c0) *
                                         WideMlaDims::kFp8RowBytes +
                                     kDimC))
                               : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        __nv_bfloat16 z_sc_bf{};
                        if constexpr (kIsTmaFp8Z) {
                            const float z_sc_f32 =
                                ok ? __ldg(reinterpret_cast<const float*>(
                                         params.z_fp8_ptr +
                                         static_cast<int64_t>(c0) *
                                             params.z_stride_bytes +
                                         kDimR))
                                   : 0.0f;
                            z_sc_bf = __float2bfloat16_rn(z_sc_f32);
                        }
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

                        if (r_idx.count >= kNumIndexBufs) {
                            smem.bar_scale_free[ist].wait(!ibp);
                        }
                        *reinterpret_cast<uint64_t*>(
                            &smem.scales[ist][lane_idx][0]) = sc_packed;
                        if constexpr (kIsTmaFp8Z) {
                            smem.z_scales[ist][lane_idx] = z_sc_bf;
                        }
                        smem.bar_scale_ready[ist].arrive();

                        cur_idx = next_idx;
                        r_idx.step();
                    }
                });
        }

    } else {
        cutlass::arch::warpgroup_reg_alloc<DecodeConfig::kDequantRegs>();

        const int l_warp = local_tid >> 5;
        const int group_idx = lane_idx >> 2;
        const int idx_in_group = lane_idx & 3;
        const int r_idx = l_warp * 8 + group_idx;

        const uint32_t raw_c_row_off =
            static_cast<uint32_t>(r_idx * kRawCSmemStride + idx_in_group * 16);
        const uint32_t raw_z_row_off =
            static_cast<uint32_t>(r_idx * kRawZSmemStride + idx_in_group * 16);
        const uint32_t sts_off_0 = static_cast<uint32_t>(
            r_idx * 128 + (((idx_in_group * 2 + 0) ^ group_idx) * 16));
        const uint32_t sts_off_1 = static_cast<uint32_t>(
            r_idx * 128 + (((idx_in_group * 2 + 1) ^ group_idx) * 16));

        RingState<kNumBufs> r;
        RingState<kNumIndexBufs> r_idx_ring;
        for_each_tok<true>(
            params, cta_id, g_start, g_end, [&](const TokJob& job) {
                const int num_b = job.end_b - job.start_b;
                CUTE_NO_UNROLL
                for (int b = 0; b < num_b; ++b) {
                    const int st = r.idx();
                    const bool bp = r.phase();
                    const int ist = r_idx_ring.idx();
                    const bool ibp = r_idx_ring.phase();

                    smem.bar_scale_ready[ist].wait(ibp);
                    const uint64_t sc_c_raw =
                        *reinterpret_cast<const uint64_t*>(
                            &smem.scales[ist][r_idx][0]);
                    nv_bfloat162 sc_z2{};
                    if constexpr (kIsTmaFp8Z) {
                        sc_z2 = __bfloat162bfloat162(smem.z_scales[ist][r_idx]);
                    }
                    smem.bar_scale_free[ist].arrive();

                    const __nv_bfloat16* sc_c =
                        reinterpret_cast<const __nv_bfloat16*>(&sc_c_raw);
                    nv_bfloat162 sc_c2[4];
                    CUTE_UNROLL
                    for (int g = 0; g < 4; ++g) {
                        sc_c2[g] = __bfloat162bfloat162(sc_c[g]);
                    }

                    smem.bar_raw_ready[st].wait(bp);

                    const uint32_t kc_base =
                        cute::cast_smem_ptr_to_uint(smem.u.kv.v[st].k_c);
                    const uint32_t kz_base =
                        cute::cast_smem_ptr_to_uint(smem.u.kv.v[st].k_z);

                    uint4 raw_c[8];
                    CUTE_UNROLL
                    for (int col = 0; col < 8; ++col) {
                        raw_c[col] =
                            smem_ld_128b(kc_base + raw_c_row_off + col * 64);
                    }
                    uint4 raw_z[2];
                    if constexpr (kIsTmaFp8Z) {
                        CUTE_UNROLL
                        for (int col = 0; col < 2; ++col) {
                            raw_z[col] = smem_ld_128b(kz_base + raw_z_row_off +
                                                      col * 64);
                        }
                    }

                    NamedBar::arrive_and_wait(KernelBase::ThreadsPerWarpGroup,
                                              NamedBarIds::kWg2Sync);

                    const uint32_t kc_dst0 = kc_base + sts_off_0;
                    const uint32_t kc_dst1 = kc_base + sts_off_1;
                    CUTE_UNROLL
                    for (int col = 0; col < 8; ++col) {
                        const auto* f8 =
                            reinterpret_cast<const __nv_fp8x2_e4m3*>(
                                &raw_c[col]);
                        const nv_bfloat162 sc2 = sc_c2[col >> 1];
                        nv_bfloat162 out_lo[4];
                        nv_bfloat162 out_hi[4];
                        CUTE_UNROLL
                        for (int i = 0; i < 4; ++i) {
                            out_lo[i] = fp8x2_to_bf16x2_mul(f8[i], sc2);
                            out_hi[i] = fp8x2_to_bf16x2_mul(f8[i + 4], sc2);
                        }
                        smem_st_128b(
                            kc_dst0 + col * (kBlockTopk * 128),
                            *reinterpret_cast<const __int128_t*>(out_lo));
                        smem_st_128b(
                            kc_dst1 + col * (kBlockTopk * 128),
                            *reinterpret_cast<const __int128_t*>(out_hi));
                    }

                    if constexpr (kIsTmaFp8Z) {
                        const uint32_t kz_dst0 = kz_base + sts_off_0;
                        const uint32_t kz_dst1 = kz_base + sts_off_1;
                        CUTE_UNROLL
                        for (int col = 0; col < 2; ++col) {
                            const auto* f8 =
                                reinterpret_cast<const __nv_fp8x2_e4m3*>(
                                    &raw_z[col]);
                            nv_bfloat162 out_lo[4];
                            nv_bfloat162 out_hi[4];
                            CUTE_UNROLL
                            for (int i = 0; i < 4; ++i) {
                                out_lo[i] = fp8x2_to_bf16x2_mul(f8[i], sc_z2);
                                out_hi[i] =
                                    fp8x2_to_bf16x2_mul(f8[i + 4], sc_z2);
                            }
                            smem_st_128b(
                                kz_dst0 + col * (kBlockTopk * 128),
                                *reinterpret_cast<const __int128_t*>(out_lo));
                            smem_st_128b(
                                kz_dst1 + col * (kBlockTopk * 128),
                                *reinterpret_cast<const __int128_t*>(out_hi));
                        }
                    }

                    cutlass::arch::fence_view_async_shared();
                    smem.bar_deq_ready[st].arrive();
                    r.step();
                    r_idx_ring.step();
                }
            });
    }
}

}  // namespace halops::mla::wide_sparse
