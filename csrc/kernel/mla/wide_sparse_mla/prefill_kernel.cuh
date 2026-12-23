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

template <int kHalf>
CUTE_DEVICE void run_prefill_kc_tma_warp(const PrefillParams& params,
                                         PrefillSharedStorage& smem, int cta_id,
                                         int g_start, int g_end) {
    constexpr int kNumBufs = PrefillConfig::kNumBufs;
    constexpr int kNumIndexBufs = PrefillSharedStorage::kNumIndexBufs;
    constexpr int kBlockTopk = WideMlaDims::kBlockTopk;
    constexpr int kColTileBase = kHalf * 4;
    constexpr int kDstElemOff = kHalf * kBlockTopk * 256;
    constexpr int64_t kNormalHint =
        static_cast<int64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL);

    auto& bar_kc_ready = (kHalf == 0) ? smem.bar_kc0_ready : smem.bar_kc1_ready;
    RingState<kNumBufs> r;
    RingState<kNumIndexBufs> r_idx;
    for_each_tok<true, kBlockTopk, true>(
        params, cta_id, g_start, g_end, [&](const TokJob& job) {
            const int num_b = job.end_b - job.start_b;
            if (num_b <= 0) return;
            bool waited_q = false;
            CUTE_NO_UNROLL
            for (int b = 0; b < num_b; ++b) {
                const int st = r.idx();
                const bool bp = r.phase();
                const int ist = r_idx.idx();
                const bool ibp = r_idx.phase();
                if (st >= 2 && !waited_q) {
                    smem.bar_q_utccp.wait(job.tok_phase);
                    waited_q = true;
                }
                smem.bar_coord_ready[ist].wait(ibp);
                if (r.count >= kNumBufs) {
                    smem.bar_sv_done[st].wait(!bp);
                }
                if constexpr (kHalf == 0) {
                    smem.stage_vmask[st] = smem.valid_mask[ist];
                }
                bf16* dst = smem.u.kv.v[st].k_c + kDstElemOff;
                int4 cur_r4 =
                    *reinterpret_cast<const int4*>(&smem.tma_coord[ist][0]);
                int4 nxt_r4{};
                CUTE_UNROLL
                for (int row = 0; row < kBlockTopk; row += Sm100::Gather4Rows) {
                    if (row + Sm100::Gather4Rows < kBlockTopk) {
                        nxt_r4 = *reinterpret_cast<const int4*>(
                            &smem.tma_coord[ist][row + Sm100::Gather4Rows]);
                    }
                    CUTE_UNROLL
                    for (int t = 0; t < 4; ++t) {
                        tma_gather4(&params.tmap_k_c, bar_kc_ready[st],
                                    dst + t * kBlockTopk * 64 + row * 64,
                                    (kColTileBase + t) * 64, cur_r4,
                                    kNormalHint);
                    }
                    cur_r4 = nxt_r4;
                }
                bar_kc_ready[st].arrive_and_expect_tx(kBlockTopk * 256 *
                                                      sizeof(bf16));
                smem.bar_coord_free[ist].arrive();
                r.step();
                r_idx.step();
            }
            if (!waited_q) {
                smem.bar_q_utccp.wait(job.tok_phase);
            }
        });
}

__global__ void __launch_bounds__(PrefillConfig::kNumThreads, 1, 1)
    prefill_wide_sparse_mla_kernel(
        __grid_constant__ const PrefillParams params) {
    constexpr int kNumBufs = PrefillConfig::kNumBufs;
    constexpr int kNumIndexBufs = PrefillSharedStorage::kNumIndexBufs;
    constexpr int kBlockTopk = WideMlaDims::kBlockTopk;
    constexpr int kDimC = WideMlaDims::kDimC;
    constexpr int kDimR = WideMlaDims::kDimLowrank;
    constexpr int kDimRope = WideMlaDims::kDimRope;
    constexpr int kHeads = WideMlaDims::kHeads;
    constexpr int64_t kNormalHint =
        static_cast<int64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL);

    const int tid = threadIdx.x;
    const int wg_idx = cutlass::canonical_warp_group_idx();
    const int cta_id = blockIdx.x;
    const int g_start =
        cta_g_start(cta_id, params.total_blocks, params.num_ctas);
    const int g_end = cta_g_end(cta_id, params.total_blocks, params.num_ctas);
    if (g_start >= g_end) return;

    extern __shared__ char smem_raw[];
    PrefillSharedStorage& smem =
        *reinterpret_cast<PrefillSharedStorage*>(smem_raw);

    zero_k_rope_pad<kNumBufs>(smem.k_rope_pad, tid);

    if ((tid >> 5) == 0) {
        if (cute::elect_one_sync()) {
            cute::prefetch_tma_descriptor(&params.tmap_k_c);
            cute::prefetch_tma_descriptor(&params.tmap_k_z);
            cute::prefetch_tma_descriptor(&params.tmap_k_rope);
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
                smem.bar_coord_free[s].init(2);
            }
            for (int s = 0; s < kNumBufs; ++s) {
                smem.bar_kc0_ready[s].init(1);
                smem.bar_kc1_ready[s].init(1);
                smem.bar_zr_ready[s].init(1);
                smem.bar_rope_free[s].init(1);
                smem.bar_qk_done[s].init(1);
                smem.bar_sv_z_done[s].init(1);
                smem.bar_sv_done[s].init(1);
            }
            smem.bar_p_free.init(KernelBase::ThreadsPerWarpGroup);
            for (int s = 0; s < 2; ++s) {
                smem.bar_so_ready[s].init(KernelBase::ThreadsPerWarpGroup);
                smem.bar_s_free[s].init(1);
            }
            cutlass::arch::fence_barrier_init();
        }
        cute::TMEM::Allocator1Sm().allocate(TmemCols::kTotal,
                                            &smem.tmem_start_addr);
        cute::TMEM::Allocator1Sm().release_allocation_lock();
    }
    halops::pdl_wait();
    __syncthreads();

    if (wg_idx == 0) {
        cutlass::arch::warpgroup_reg_alloc<PrefillConfig::kSoftmaxRegs>();
        run_softmax_epilogue_wg<kNumBufs, true, kNumIndexBufs, true>(
            params, smem, cta_id, g_start, g_end);
    } else {
        cutlass::arch::warpgroup_reg_dealloc<PrefillConfig::kAuxRegs>();
        const int lane_idx = tid & 31;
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

            auto tQ_c0 =
                mma_qk_cz.get_slice(cute::_0{})
                    .make_fragment_A(cute::partition_shape_A(
                        mma_qk_cz,
                        cute::Shape<cute::Int<kHeads>, cute::Int<128>>{}));
            auto tQ_c1 =
                mma_qk_cz.get_slice(cute::_0{})
                    .make_fragment_A(cute::partition_shape_A(
                        mma_qk_cz,
                        cute::Shape<cute::Int<kHeads>, cute::Int<128>>{}));
            auto tQ_z =
                mma_qk_cz.get_slice(cute::_0{})
                    .make_fragment_A(cute::partition_shape_A(
                        mma_qk_cz,
                        cute::Shape<cute::Int<kHeads>, cute::Int<64>>{}));
            tQ_c0.data().get() = TmemCols::kQC0;
            tQ_c1.data().get() = TmemCols::kQC1;
            tQ_z.data().get() = TmemCols::kQZ;

            auto sQ_rope = cute::make_tensor(cute::make_smem_ptr(smem.sQ_rope),
                                             SmemLayoutQRope{});

            cute::UMMA::SmemDescriptor sQ_cz_desc = cute::UMMA::make_umma_desc<
                cute::UMMA::Major::K>(cute::make_tensor(
                cute::make_smem_ptr(smem.u.q_init.q_cz),
                cute::tile_to_shape(
                    cute::UMMA::Layout_K_SW128_Atom<bf16>{},
                    cute::Shape<cute::Int<kHeads * 2>, cute::Int<64>>{})));

            RingState<kNumBufs> r_qk;
            RingState<kNumBufs> r_pv;
            RingState<2> r_s;

            auto issue_qk = [&]() {
                const int st = r_qk.idx();
                const bool bp = r_qk.phase();
                if (r_qk.count >= 1) {
                    smem.bar_p_free.wait((r_qk.count - 1) & 1);
                }
                issue_qk_rope_and_z(smem, st, bp, mma_qk_rope, mma_qk_cz,
                                    sQ_rope, tQ_z, tP);

                smem.bar_kc0_ready[st].wait(bp);
                tcgen05_after_thread_sync();
                auto sK_c0 =
                    cute::make_tensor(cute::make_smem_ptr(smem.u.kv.v[st].k_c),
                                      SmemLayoutKTilesDualGemm<2>{});
                umma_ts(mma_qk_cz, tQ_c0, sK_c0, tP, false);

                smem.bar_kc1_ready[st].wait(bp);
                tcgen05_after_thread_sync();
                auto sK_c1 = cute::make_tensor(
                    cute::make_smem_ptr(smem.u.kv.v[st].k_c + kBlockTopk * 256),
                    SmemLayoutKTilesDualGemm<2>{});
                umma_ts(mma_qk_cz, tQ_c1, sK_c1, tP, false);

                umma_arrive_noelect(smem.bar_qk_done[st]);
                r_qk.step();
            };

            for_each_tok<true, kBlockTopk, true>(
                params, cta_id, g_start, g_end, [&](const TokJob& job) {
                    const int num_b = job.end_b - job.start_b;
                    if (num_b <= 0) return;
                    load_q_to_tmem(params, smem, sQ_cz_desc, job);
                    issue_qk();

                    CUTE_NO_UNROLL
                    for (int b = 0; b < num_b; ++b) {
                        if (b + 1 < num_b) {
                            issue_qk();
                        }

                        const int sst = r_s.idx();
                        smem.bar_so_ready[sst].wait(r_s.phase());
                        tcgen05_after_thread_sync();
                        auto sS_t = cute::make_tensor(
                            cute::make_smem_ptr(smem.sS[sst]), SmemLayoutS{});

                        issue_pv_stage<true>(smem, r_pv.idx(), b == 0, mma_pv_c,
                                             mma_pv_z, sS_t, tO_c, tO_z,
                                             smem.bar_s_free[sst]);
                        r_pv.step();
                        r_s.step();
                    }
                });

        } else if (w == 5 && cute::elect_one_sync()) {
            run_prefill_kc_tma_warp<0>(params, smem, cta_id, g_start, g_end);
        } else if (w == 6 && cute::elect_one_sync()) {
            run_prefill_kc_tma_warp<1>(params, smem, cta_id, g_start, g_end);
        } else if (w == 7) {
            // Warp 7: Indices/ValidMask (32 lanes) + TMA Gather4 k_z + k_rope.
            RingState<kNumBufs> r;
            RingState<kNumIndexBufs> r_idx;
            for_each_tok<true, kBlockTopk, true>(
                params, cta_id, g_start, g_end, [&](const TokJob& job) {
                    const int num_b = job.end_b - job.start_b;
                    if (num_b <= 0) return;
                    bool waited_q = false;
                    const int* g_idx_row =
                        params.indices_ptr +
                        static_cast<int64_t>(job.tok) * params.K;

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
                        __syncwarp();
                        smem.bar_coord_ready[ist].arrive();

                        if (st >= 2 && !waited_q) {
                            smem.bar_q_utccp.wait(job.tok_phase);
                            waited_q = true;
                        }
                        if (cute::elect_one_sync()) {
                            if (r.count >= kNumBufs) {
                                smem.bar_sv_z_done[st].wait(!bp);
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
                                        &smem.tma_coord[ist]
                                                       [row +
                                                        Sm100::Gather4Rows]);
                                }
                                tma_gather4(
                                    &params.tmap_k_z, smem.bar_zr_ready[st],
                                    kz_dst + 0 * kBlockTopk * 64 + row * 64, 0,
                                    cur_r4, kNormalHint);
                                tma_gather4(
                                    &params.tmap_k_z, smem.bar_zr_ready[st],
                                    kz_dst + 1 * kBlockTopk * 64 + row * 64, 64,
                                    cur_r4, kNormalHint);
                                tma_gather4(
                                    &params.tmap_k_rope, smem.bar_zr_ready[st],
                                    kr_dst + row * 64, 0, cur_r4, kNormalHint);
                                cur_r4 = nxt_r4;
                            }
                            smem.bar_zr_ready[st].arrive_and_expect_tx(
                                kBlockTopk * (kDimR + kDimRope) * sizeof(bf16));
                        }
                        __syncwarp();
                        cur_idx = next_idx;
                        r.step();
                        r_idx.step();
                    }
                    if (!waited_q) {
                        smem.bar_q_utccp.wait(job.tok_phase);
                    }
                });
        }
    }
}

CUTE_DEVICE void unpack_fp8x4_to_bf16x2x2_mul_u32(uint32_t packed,
                                                  nv_bfloat162 scale2,
                                                  uint32_t& out0,
                                                  uint32_t& out1) {
    uint32_t b0, b1;
    asm("{\n\t"
        ".reg .b16 h0, h1;\n\t"
        "mov.b32 {h0, h1}, %2;\n\t"
        "cvt.rn.bf16x2.e4m3x2 %0, h0;\n\t"
        "cvt.rn.bf16x2.e4m3x2 %1, h1;\n\t"
        "}\n"
        : "=r"(b0), "=r"(b1)
        : "r"(packed));
    const nv_bfloat162 p0 =
        __hmul2(*reinterpret_cast<const nv_bfloat162*>(&b0), scale2);
    const nv_bfloat162 p1 =
        __hmul2(*reinterpret_cast<const nv_bfloat162*>(&b1), scale2);
    out0 = *reinterpret_cast<const uint32_t*>(&p0);
    out1 = *reinterpret_cast<const uint32_t*>(&p1);
}

template <bool kFp8Src, bool kVec16 = false>
__global__ void __launch_bounds__(256)
    gather_unpack_lowrank_kernel(const uint8_t* __restrict__ src_buf,
                                 const int* __restrict__ row_map,
                                 bf16* __restrict__ out_bf16, int n,
                                 int64_t src_stride_bytes, int num_src_rows) {
    if constexpr (kVec16 && kFp8Src) {
        const int sub = threadIdx.x & 7;
        const int row = blockIdx.x * 32 + (threadIdx.x >> 3);
        if (row >= n) return;
        const int slot = (row_map != nullptr) ? __ldg(row_map + row) : row;
        uint4* dst128 = reinterpret_cast<uint4*>(
            out_bf16 + static_cast<int64_t>(row) * WideMlaDims::kDimLowrank);
        if (slot < 0 || slot >= num_src_rows) {
            const uint4 z4{0, 0, 0, 0};
            dst128[sub * 2 + 0] = z4;
            dst128[sub * 2 + 1] = z4;
            return;
        }
        const uint8_t* srow =
            src_buf + static_cast<int64_t>(slot) * src_stride_bytes;
        const uint4 raw16 = __ldg(reinterpret_cast<const uint4*>(srow) + sub);
        const float sc = __ldg(
            reinterpret_cast<const float*>(srow + WideMlaDims::kDimLowrank));
        const nv_bfloat16 sc_bf = __float2bfloat16_rn(sc);
        const nv_bfloat162 sc2 = __bfloat162bfloat162(sc_bf);
        uint4 out_lo, out_hi;
        unpack_fp8x4_to_bf16x2x2_mul_u32(raw16.x, sc2, out_lo.x, out_lo.y);
        unpack_fp8x4_to_bf16x2x2_mul_u32(raw16.y, sc2, out_lo.z, out_lo.w);
        unpack_fp8x4_to_bf16x2x2_mul_u32(raw16.z, sc2, out_hi.x, out_hi.y);
        unpack_fp8x4_to_bf16x2x2_mul_u32(raw16.w, sc2, out_hi.z, out_hi.w);
        dst128[sub * 2 + 0] = out_lo;
        dst128[sub * 2 + 1] = out_hi;
    } else if constexpr (kVec16 && !kFp8Src) {
        const int sub = threadIdx.x & 15;
        const int row = blockIdx.x * 16 + (threadIdx.x >> 4);
        if (row >= n) return;
        const int slot = (row_map != nullptr) ? __ldg(row_map + row) : row;
        uint4* dst128 = reinterpret_cast<uint4*>(
            out_bf16 + static_cast<int64_t>(row) * WideMlaDims::kDimLowrank);
        if (slot < 0 || slot >= num_src_rows) {
            dst128[sub] = uint4{0, 0, 0, 0};
            return;
        }
        const uint4* s128 = reinterpret_cast<const uint4*>(
            src_buf + static_cast<int64_t>(slot) * src_stride_bytes);
        dst128[sub] = __ldg(s128 + sub);
    } else {
        const int warp_in_blk = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int row = blockIdx.x * 8 + warp_in_blk;
        if (row >= n) return;
        const int slot = (row_map != nullptr) ? __ldg(row_map + row) : row;
        uint64_t* dst64 = reinterpret_cast<uint64_t*>(
            out_bf16 + static_cast<int64_t>(row) * WideMlaDims::kDimLowrank);
        if (slot < 0 || slot >= num_src_rows) {
            dst64[lane] = 0ull;
            return;
        }
        if constexpr (kFp8Src) {
            const uint8_t* srow =
                src_buf + static_cast<int64_t>(slot) * src_stride_bytes;
            const uint32_t raw4 =
                __ldg(reinterpret_cast<const uint32_t*>(srow) + lane);
            const float sc = __ldg(reinterpret_cast<const float*>(
                srow + WideMlaDims::kDimLowrank));
            const nv_bfloat16 sc_bf = __float2bfloat16_rn(sc);
            const auto* f8 = reinterpret_cast<const __nv_fp8x2_e4m3*>(&raw4);
            nv_bfloat162 o[2];
            o[0] = fp8x2_to_bf16x2_with_scale(f8[0], sc_bf);
            o[1] = fp8x2_to_bf16x2_with_scale(f8[1], sc_bf);
            dst64[lane] = *reinterpret_cast<const uint64_t*>(o);
        } else {
            const uint64_t* s64 = reinterpret_cast<const uint64_t*>(
                src_buf + static_cast<int64_t>(slot) * src_stride_bytes);
            dst64[lane] = __ldg(s64 + lane);
        }
    }
}

}  // namespace halops::mla::wide_sparse
