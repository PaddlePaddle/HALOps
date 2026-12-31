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
#include <cutlass/arch/reg_reconfig.h>
#include <math_constants.h>

#include <cstdint>
#include <cute/arch/tmem_allocator_sm100.hpp>
#include <cute/tensor.hpp>

#include "common/pdl.cuh"
#include "kernel/mla/mla_intrinsics.cuh"
#include "kernel/mla/wide_sparse_mla/config.cuh"
#include "kernel/mla/wide_sparse_mla/params.cuh"
#include "kernel/mla/wide_sparse_mla/schedule.cuh"
#include "kernel/mla/wide_sparse_mla/traits.cuh"

namespace halops::mla::wide_sparse {

struct PrefillBn64Config {
    static constexpr int kBlockTopk = 64;
    static constexpr int kNumBufs = 2;
    static constexpr int kNumThreads = 3 * KernelBase::ThreadsPerWarpGroup;
    // Exact 504-register pool across 3 warpgroups (112 + 224 + 168 = 504).
    static constexpr int kLoadKvRegs = 112;
    static constexpr int kSoftmaxRegs = 224;
    static constexpr int kMmaRegs = 168;
    static constexpr float kRescaleThreshold = 8.0f;
    static constexpr uint32_t kSoftmaxBarId = NamedBarIds::kWg0Sync;
    static constexpr int kPrefetchBytes = WideMlaDims::kDimC * sizeof(bf16);

    // TMEM column layout (512 / 512 exact):
    static constexpr uint32_t kTmemOC0 = 0;      // 128 cols: O[:, 0:256]
    static constexpr uint32_t kTmemOC1 = 128;    // 128 cols: O[:, 256:512]
    static constexpr uint32_t kTmemOZ = 256;     //  64 cols: O[:, 512:640]
    static constexpr uint32_t kTmemQPerm = 320;  //  96 cols: Q c1[0:384]
    static constexpr uint32_t kTmemSMain =
        416;  //  64 cols: dual-GEMM 64x128 TS
    static constexpr uint32_t kTmemSTail = 480;  //  32 cols: 64x64 SS
};

template <int kNumTiles>
using SmemLayoutBn64KTiles = decltype(cute::coalesce(
    cute::tile_to_shape(cute::UMMA::Layout_K_SW128_Atom<bf16>{},
                        cute::Shape<cute::Int<PrefillBn64Config::kBlockTopk>,
                                    cute::Int<kNumTiles * 64>>{},
                        cute::Step<cute::_1, cute::_2>{}),
    cute::Shape<cute::_1, cute::_1>{}));

template <int kNumTiles>
using SmemLayoutBn64DualKTiles = decltype(cute::coalesce(
    cute::tile_to_shape(
        cute::UMMA::Layout_K_SW128_Atom<bf16>{},
        cute::Shape<cute::Int<PrefillBn64Config::kBlockTopk * 2>,
                    cute::Int<kNumTiles * 64>>{},
        cute::Step<cute::_1, cute::_2>{}),
    cute::Shape<cute::_1, cute::_1>{}));

template <int kNumTiles>
using SmemLayoutBn64VTiles = decltype(cute::coalesce(
    cute::composition(
        SmemLayoutBn64KTiles<kNumTiles>{},
        cute::Layout<cute::Shape<cute::Int<kNumTiles * 64>,
                                 cute::Int<PrefillBn64Config::kBlockTopk>>,
                     cute::Stride<cute::Int<PrefillBn64Config::kBlockTopk>,
                                  cute::_1>>{}),
    cute::Shape<cute::_1, cute::_1>{}));

using SmemLayoutBn64P = decltype(cute::tile_to_shape(
    cute::UMMA::Layout_K_SW128_Atom<bf16>{},
    cute::Shape<cute::Int<WideMlaDims::kHeads>,
                cute::Int<PrefillBn64Config::kBlockTopk>>{},
    cute::Step<cute::_1, cute::_2>{}));

using TiledMMA_Bn64_QK128 = decltype(cute::make_tiled_mma(
    SM100_MMA_F16BF16_WS_TS_NOELECT<bf16, bf16, float, WideMlaDims::kHeads,
                                    PrefillBn64Config::kBlockTopk * 2,
                                    cute::UMMA::Major::K,
                                    cute::UMMA::Major::K>{}));

using TiledMMA_Bn64_QK64 = decltype(cute::make_tiled_mma(
    SM100_MMA_F16BF16_WS_SS_NOELECT<
        bf16, bf16, float, WideMlaDims::kHeads, PrefillBn64Config::kBlockTopk,
        cute::UMMA::Major::K, cute::UMMA::Major::K>{}));

struct alignas(1024) PrefillBn64SharedStorage {
    static constexpr int kNumBufs = PrefillBn64Config::kNumBufs;
    static constexpr int kBlockTopk = PrefillBn64Config::kBlockTopk;

    // sK_main[0][0..48KB] doubles as Q_perm[0:384] during token prologue;
    // sK_main[0][48..80KB] doubles as 2x16KB ping-pong TMA epilogue buffer.
    alignas(1024) bf16 sK_main[kNumBufs][kBlockTopk * WideMlaDims::kDimV];
    // Q tail resident in SMEM: c1[384:512] (16KB) | z[0:128] (16KB) | pe (8KB).
    alignas(1024) bf16 sQ_tail[WideMlaDims::kHeads * 320];
    // sK_pe[st] (8KB) doubles as 2-pass S-exchange scratchpad after QK_pe.
    alignas(1024) bf16 sK_pe[kNumBufs][kBlockTopk * WideMlaDims::kDimRope];
    // Softmax probability matrix P (64x64 BF16, SW128, 8KB).
    alignas(1024) bf16 sP[WideMlaDims::kHeads * kBlockTopk];

    alignas(16) float reduce_buf[2][WideMlaDims::kHeads];
    alignas(16) int idx_buf[4][16];
    alignas(16) uint16_t valid_mask[4][4];
    volatile int prog_k;
    uint32_t tmem_start_addr;

    TransacBar bar_kv_full_pe[kNumBufs];
    TransacBar bar_kv_empty_pe[kNumBufs];
    TransacBar bar_kv_full_0[kNumBufs];
    TransacBar bar_kv_empty_0[kNumBufs];
    TransacBar bar_kv_full_1[kNumBufs];
    TransacBar bar_kv_empty_1[kNumBufs];
    TransacBar bar_kv_full_2[kNumBufs];
    TransacBar bar_kv_empty_2[kNumBufs];

    TransacBar bar_s_full;
    TransacBar bar_s_empty;
    TransacBar bar_p_full;
    TransacBar bar_pv_done;
    TransacBar bar_q_tma;
    TransacBar bar_q_utccp;
    TransacBar bar_tok_mma_done;
    TransacBar bar_epi_tmem_done;
    TransacBar bar_epi_smem_done;
};

static_assert(sizeof(PrefillBn64SharedStorage) <= Sm100::SmemPerCtaMax,
              "PrefillBn64SharedStorage exceeds SM100 per-CTA capacity");

CUTE_DEVICE void tma_gather4_no_hint(const void* desc_ptr, TransacBar& mbar_ptr,
                                     void* smem_ptr, int col_idx,
                                     int4 row_idxs) {
    const uint32_t smem_addr = cute::cast_smem_ptr_to_uint(smem_ptr);
    const uint32_t mbar_addr = cute::cast_smem_ptr_to_uint(&mbar_ptr);
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::"
        "complete_tx::bytes.cta_group::1 [%0], [%1, {%2, %3, %4, %5, %6}], "
        "[%7];\n"
        :
        : "r"(smem_addr), "l"(desc_ptr), "r"(col_idx), "r"(row_idxs.x),
          "r"(row_idxs.y), "r"(row_idxs.z), "r"(row_idxs.w), "r"(mbar_addr)
        : "memory");
}

CUTE_DEVICE void tma_store_3d_evict_first(const CUtensorMap* desc_ptr,
                                          const void* smem_ptr, int crd0,
                                          int crd1, int crd2) {
    const uint32_t smem_addr = cute::cast_smem_ptr_to_uint(smem_ptr);
    constexpr uint64_t kEvictFirst =
        static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_FIRST);
    asm volatile(
        "cp.async.bulk.tensor.3d.global.shared::cta.bulk_group.L2::cache_hint "
        "[%0, {%1, %2, %3}], [%4], %5;\n"
        :
        : "l"(desc_ptr), "r"(crd0), "r"(crd1), "r"(crd2), "r"(smem_addr),
          "l"(kEvictFirst)
        : "memory");
}

__global__ void __launch_bounds__(PrefillBn64Config::kNumThreads, 1, 1)
    prefill_bn64_wide_sparse_mla_kernel(
        __grid_constant__ const PrefillParams params) {
    constexpr int kBlockTopk = PrefillBn64Config::kBlockTopk;
    constexpr int kNumBufs = PrefillBn64Config::kNumBufs;
    constexpr int kHeads = WideMlaDims::kHeads;
    constexpr int kDimR = WideMlaDims::kDimLowrank;
    constexpr int kDimV = WideMlaDims::kDimV;
    constexpr int kDimRope = WideMlaDims::kDimRope;
    constexpr uint64_t kEvictFirstHint =
        static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_FIRST);

    const int tid = threadIdx.x;
    const int wg_idx = cutlass::canonical_warp_group_idx();
    const int warp_idx = cutlass::canonical_warp_idx_sync();
    const int lane_idx = tid & 31;
    const int cta_id = blockIdx.x;
    const int g_start =
        cta_g_start(cta_id, params.total_blocks, params.num_ctas);
    const int g_end = cta_g_end(cta_id, params.total_blocks, params.num_ctas);
    if (g_start >= g_end) return;

    extern __shared__ char smem_raw[];
    PrefillBn64SharedStorage& smem =
        *reinterpret_cast<PrefillBn64SharedStorage*>(smem_raw);

    if (warp_idx == 0) {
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

            for (int s = 0; s < kNumBufs; ++s) {
                smem.bar_kv_full_pe[s].init(4);
                smem.bar_kv_empty_pe[s].init(KernelBase::ThreadsPerWarpGroup);
                smem.bar_kv_full_0[s].init(4);
                smem.bar_kv_empty_0[s].init(1);
                smem.bar_kv_full_1[s].init(4);
                smem.bar_kv_empty_1[s].init(1);
                smem.bar_kv_full_2[s].init(4);
                smem.bar_kv_empty_2[s].init(1);
            }
            smem.bar_s_full.init(1);
            smem.bar_s_empty.init(KernelBase::ThreadsPerWarpGroup);
            smem.bar_p_full.init(KernelBase::ThreadsPerWarpGroup);
            smem.bar_pv_done.init(1);
            smem.bar_q_tma.init(1);
            smem.bar_q_utccp.init(1);
            smem.bar_tok_mma_done.init(1);
            smem.bar_epi_tmem_done.init(KernelBase::ThreadsPerWarpGroup);
            smem.bar_epi_smem_done.init(1);
            smem.prog_k = 0;
            cutlass::arch::fence_barrier_init();
        }
        cute::TMEM::Allocator1Sm().allocate(TmemCols::kTotal,
                                            &smem.tmem_start_addr);
        cute::TMEM::Allocator1Sm().release_allocation_lock();
    }
    halops::pdl_wait();
    __syncthreads();

    if (wg_idx == 0) {
        // WG0 (Warps 0..3): 4 parallel KV TMA Gather4 warps (16 rows/warp).
        cutlass::arch::warpgroup_reg_dealloc<PrefillBn64Config::kLoadKvRegs>();
        const int w = warp_idx;
        const int row_base = w * 16;

        int g_k = 0;
        int cnt0 = 0;
        int cnt1 = 0;
        int nz_tok = 0;

        for_each_tok<true, kBlockTopk, true>(
            params, cta_id, g_start, g_end, [&](const TokJob& job) {
                const int num_b = job.end_b - job.start_b;
                if (num_b <= 0) return;
                const int eff_topk = job.topk_len;

                const int* g_idx_row = params.indices_ptr +
                                       static_cast<int64_t>(job.tok) * params.K;

                int idx_next = -1;
                if (lane_idx < 16) {
                    const int col0 =
                        job.start_b * kBlockTopk + row_base + lane_idx;
                    if (col0 < eff_topk) {
                        idx_next = __ldg(g_idx_row + col0);
                    }
                }

                CUTE_NO_UNROLL
                for (int k = 0; k < num_b; ++k) {
                    const int blk = job.start_b + k;
                    if (tid == 0) {
                        smem.prog_k = g_k;
                    }

                    const int st = (k + 1) & 1;
                    const int cnt_st = (st == 0) ? cnt0 : cnt1;
                    const bool prev_ph = ((cnt_st - 1) & 1) != 0;

                    const int idx_local = idx_next;
                    const int col_cur = blk * kBlockTopk + row_base + lane_idx;
                    const bool ok = (lane_idx < 16) && (col_cur < eff_topk) &&
                                    (idx_local >= 0) &&
                                    (idx_local < params.num_kv_rows);
                    const uint32_t mask16 =
                        __ballot_sync(0xffffffffu, ok) & 0xffffu;

                    // Software-pipeline k+1 index load before TMA wait/issue.
                    const int next_k = k + 1;
                    if (next_k < num_b && lane_idx < 16) {
                        const int col_nxt =
                            (blk + 1) * kBlockTopk + row_base + lane_idx;
                        idx_next = (col_nxt < eff_topk)
                                       ? __ldg(g_idx_row + col_nxt)
                                       : -1;
                    }

                    if (lane_idx < 16) {
                        smem.idx_buf[w][lane_idx] = ok ? idx_local : -1;
                    }
                    __syncwarp();

                    // Warp-uniform load of all 16 row indices so elect_one_sync
                    // emits direct uniform UTMALDG.2D.GATHER4 without peel
                    // loops.
                    const int4 r0 =
                        *reinterpret_cast<const int4*>(&smem.idx_buf[w][0]);
                    const int4 r1 =
                        *reinterpret_cast<const int4*>(&smem.idx_buf[w][4]);
                    const int4 r2 =
                        *reinterpret_cast<const int4*>(&smem.idx_buf[w][8]);
                    const int4 r3 =
                        *reinterpret_cast<const int4*>(&smem.idx_buf[w][12]);

                    // 1) k_rope (16 x 64 bf16 = 2 KB per warp)
                    if (cnt_st > 0) {
                        smem.bar_kv_empty_pe[st].wait(prev_ph);
                    }
                    if (cute::elect_one_sync()) {
                        smem.valid_mask[g_k & 3][w] =
                            static_cast<uint16_t>(mask16);
                        smem.bar_kv_full_pe[st].arrive_and_expect_tx(2048);
                        bf16* pe_dst = smem.sK_pe[st] + row_base * kDimRope;
                        tma_gather4_no_hint(&params.tmap_k_rope,
                                            smem.bar_kv_full_pe[st],
                                            pe_dst + 0 * 64, 0, r0);
                        tma_gather4_no_hint(&params.tmap_k_rope,
                                            smem.bar_kv_full_pe[st],
                                            pe_dst + 4 * 64, 0, r1);
                        tma_gather4_no_hint(&params.tmap_k_rope,
                                            smem.bar_kv_full_pe[st],
                                            pe_dst + 8 * 64, 0, r2);
                        tma_gather4_no_hint(&params.tmap_k_rope,
                                            smem.bar_kv_full_pe[st],
                                            pe_dst + 12 * 64, 0, r3);
                    }

                    // 2) k_z (16 x 128 bf16 = 4 KB per warp -> tiles 8..9)
                    if (k == 1 && nz_tok > 0) {
                        smem.bar_epi_smem_done.wait(((nz_tok - 1) & 1) != 0);
                    }
                    if (cnt_st > 0) {
                        smem.bar_kv_empty_2[st].wait(prev_ph);
                    }
                    if (cute::elect_one_sync()) {
                        smem.bar_kv_full_2[st].arrive_and_expect_tx(4096);
                        bf16* z_dst = smem.sK_main[st] + 8 * kBlockTopk * 64 +
                                      row_base * 64;
                        const int4 rows[4] = {r0, r1, r2, r3};
                        CUTE_UNROLL
                        for (int g = 0; g < 4; ++g) {
                            bf16* dg = z_dst + g * 4 * 64;
                            tma_gather4_no_hint(&params.tmap_k_z,
                                                smem.bar_kv_full_2[st], dg, 0,
                                                rows[g]);
                            tma_gather4_no_hint(
                                &params.tmap_k_z, smem.bar_kv_full_2[st],
                                dg + kBlockTopk * 64, 64, rows[g]);
                        }
                    }

                    // 3) k_c[0:256] (16 x 256 bf16 = 8 KB per warp -> tiles
                    // 0..3)
                    if (k == 1) {
                        smem.bar_q_utccp.wait((nz_tok & 1) != 0);
                    }
                    if (cnt_st > 0) {
                        smem.bar_kv_empty_0[st].wait(prev_ph);
                    }
                    if (cute::elect_one_sync()) {
                        smem.bar_kv_full_0[st].arrive_and_expect_tx(8192);
                        bf16* c0_dst = smem.sK_main[st] + row_base * 64;
                        const int4 rows[4] = {r0, r1, r2, r3};
                        CUTE_UNROLL
                        for (int g = 0; g < 4; ++g) {
                            bf16* dg = c0_dst + g * 4 * 64;
                            CUTE_UNROLL
                            for (int t = 0; t < 4; ++t) {
                                tma_gather4_no_hint(
                                    &params.tmap_k_c, smem.bar_kv_full_0[st],
                                    dg + t * kBlockTopk * 64, t * 64, rows[g]);
                            }
                        }
                    }

                    // 4) k_c[256:512] (16 x 256 bf16 = 8 KB per warp ->
                    // tiles 4..7)
                    if (num_b == 1) {
                        if (nz_tok > 0) {
                            smem.bar_epi_smem_done.wait(((nz_tok - 1) & 1) !=
                                                        0);
                        }
                        smem.bar_q_utccp.wait((nz_tok & 1) != 0);
                    }
                    if (cnt_st > 0) {
                        smem.bar_kv_empty_1[st].wait(prev_ph);
                    }
                    if (cute::elect_one_sync()) {
                        smem.bar_kv_full_1[st].arrive_and_expect_tx(8192);
                        bf16* c1_dst = smem.sK_main[st] + 4 * kBlockTopk * 64 +
                                       row_base * 64;
                        const int4 rows[4] = {r0, r1, r2, r3};
                        CUTE_UNROLL
                        for (int g = 0; g < 4; ++g) {
                            bf16* dg = c1_dst + g * 4 * 64;
                            CUTE_UNROLL
                            for (int t = 0; t < 4; ++t) {
                                tma_gather4_no_hint(&params.tmap_k_c,
                                                    smem.bar_kv_full_1[st],
                                                    dg + t * kBlockTopk * 64,
                                                    (4 + t) * 64, rows[g]);
                            }
                        }
                    }

                    if (st == 0) {
                        ++cnt0;
                    } else {
                        ++cnt1;
                    }
                    ++g_k;
                }
                ++nz_tok;
            });
        if (tid == 0) {
            smem.prog_k = 0x3fffffff;
        }

    } else if (wg_idx == 1) {
        // WG1 (Warps 4..7): Softmax + Deferred O-Rescale + Overlapped Epilogue.
        cutlass::arch::warpgroup_reg_alloc<PrefillBn64Config::kSoftmaxRegs>();
        const int local_tid = tid - KernelBase::ThreadsPerWarpGroup;
        const int head = local_tid & 63;
        const int half = local_tid >> 6;
        const int other_half = half ^ 1;
        const uint32_t pair_bar = NamedBarIds::kWg0Warp02 + (warp_idx & 1);
        const int row_swz = head & 7;
        const int c_base_p = half << 2;

        const float scale_log2 = params.sm_scale * CUDART_L2E_F;
        const float2 vscale = {scale_log2, scale_log2};
        const float attn_sink =
            (params.sink_ptr == nullptr)
                ? -CUDART_INF_F
                : (__ldg(params.sink_ptr + head) * CUDART_L2E_F);

        const uint32_t sP_base = cute::cast_smem_ptr_to_uint(smem.sP);
        const uint32_t sK_pe_base = cute::cast_smem_ptr_to_uint(smem.sK_pe[0]);
        const uint32_t epi_base =
            cute::cast_smem_ptr_to_uint(smem.sK_main[0]) + 49152u;
        const uint32_t exch_w_off =
            static_cast<uint32_t>(half * 4096 + (head << 4));
        const uint32_t exch_r_off =
            static_cast<uint32_t>(other_half * 4096 + (head << 4));
        const uint32_t tmem_s_keep =
            PrefillBn64Config::kTmemSMain + static_cast<uint32_t>(half * 32);
        const uint32_t tmem_s_send = PrefillBn64Config::kTmemSMain +
                                     static_cast<uint32_t>(other_half * 32);
        const uint32_t tmem_s_tail = PrefillBn64Config::kTmemSTail;

        int g_k = 0;

        for_each_tok<true, kBlockTopk, true>(
            params, cta_id, g_start, g_end, [&](const TokJob& job) {
                const int tok = job.tok;
                const int num_b = job.end_b - job.start_b;

                if (num_b <= 0) {
                    if (!job.is_no_split) {
                        if (half == 0) {
                            params.lse_accum_ptr[static_cast<int64_t>(
                                                     job.accum_slot) *
                                                     kHeads +
                                                 head] = -CUDART_INF_F;
                        }
                    } else {
                        bf16* row_dst =
                            params.out_ptr +
                            (static_cast<int64_t>(tok) * kHeads + head) *
                                kDimV +
                            half * 320;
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

                float mi = -CUDART_INF_F;
                float real_mi = -CUDART_INF_F;
                float li_half = 0.0f;

                CUTE_NO_UNROLL
                for (int k = 0; k < num_b; ++k) {
                    const int kv_st = (k + 1) & 1;
                    const uint32_t exch_base =
                        sK_pe_base + static_cast<uint32_t>(kv_st * 8192);
                    const uint32_t exch_w = exch_base + exch_w_off;
                    const uint32_t exch_r = exch_base + exch_r_off;

                    smem.bar_s_full.wait((g_k & 1) != 0);
                    tcgen05_after_thread_sync();

                    float s_keep[32];
                    float s_send[32];
                    float s_tail[32];
                    tmem_ld_32dp32bNx<32>(tmem_s_keep, s_keep);
                    tmem_ld_32dp32bNx<32>(tmem_s_send, s_send);
                    tmem_ld_32dp32bNx<32>(tmem_s_tail, s_tail);
                    cutlass::arch::fence_view_async_tmem_load();
                    tcgen05_before_thread_sync();
                    smem.bar_s_empty.arrive();

                    const uint32_t mask32 =
                        static_cast<uint32_t>(
                            smem.valid_mask[g_k & 3][half * 2]) |
                        (static_cast<uint32_t>(
                             smem.valid_mask[g_k & 3][half * 2 + 1])
                         << 16);

                    float local_max = -CUDART_INF_F;

                    // Pass 0 (keys 0..15) reusing dead sK_pe[kv_st] (8 KB).
                    CUTE_UNROLL
                    for (int v = 0; v < 4; ++v) {
                        smem_st_128b(exch_w + static_cast<uint32_t>(v * 1024),
                                     *reinterpret_cast<const __int128_t*>(
                                         s_send + v * 4));
                    }
                    NamedBar::arrive_and_wait(64, pair_bar);
                    CUTE_UNROLL
                    for (int v = 0; v < 4; ++v) {
                        const uint32_t r_addr =
                            exch_r + static_cast<uint32_t>(v * 1024);
                        float r4[4];
                        asm volatile(
                            "ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                            : "=f"(r4[0]), "=f"(r4[1]), "=f"(r4[2]), "=f"(r4[3])
                            : "r"(r_addr));
                        CUTE_UNROLL
                        for (int u = 0; u < 4; ++u) {
                            const int jj = v * 4 + u;
                            const float val =
                                ((mask32 >> jj) & 1u)
                                    ? (s_keep[jj] + r4[u] + s_tail[jj])
                                    : -CUDART_INF_F;
                            s_keep[jj] = val;
                            local_max = fmaxf(local_max, val);
                        }
                    }
                    NamedBar::arrive_and_wait(64, pair_bar);

                    // Pass 1 (keys 16..31).
                    CUTE_UNROLL
                    for (int v = 0; v < 4; ++v) {
                        smem_st_128b(exch_w + static_cast<uint32_t>(v * 1024),
                                     *reinterpret_cast<const __int128_t*>(
                                         s_send + 16 + v * 4));
                    }
                    NamedBar::arrive_and_wait(64, pair_bar);
                    CUTE_UNROLL
                    for (int v = 0; v < 4; ++v) {
                        const uint32_t r_addr =
                            exch_r + static_cast<uint32_t>(v * 1024);
                        float r4[4];
                        asm volatile(
                            "ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                            : "=f"(r4[0]), "=f"(r4[1]), "=f"(r4[2]), "=f"(r4[3])
                            : "r"(r_addr));
                        CUTE_UNROLL
                        for (int u = 0; u < 4; ++u) {
                            const int jj = 16 + v * 4 + u;
                            const float val =
                                ((mask32 >> jj) & 1u)
                                    ? (s_keep[jj] + r4[u] + s_tail[jj])
                                    : -CUDART_INF_F;
                            s_keep[jj] = val;
                            local_max = fmaxf(local_max, val);
                        }
                    }

                    smem.bar_kv_empty_pe[kv_st].arrive();

                    smem.reduce_buf[half][head] = local_max;
                    NamedBar::arrive_and_wait(64, pair_bar);
                    const float cur_max =
                        fmaxf(local_max, smem.reduce_buf[other_half][head]) *
                        scale_log2;
                    real_mi = fmaxf(real_mi, cur_max);

                    const bool need_scale =
                        (cur_max > -CUDART_INF_F) &&
                        (cur_max - mi > PrefillBn64Config::kRescaleThreshold);
                    const bool should_scale_o =
                        __any_sync(0xffffffffu, need_scale);
                    float new_max = mi;
                    float scale_old = 1.0f;
                    if (should_scale_o) {
                        new_max = fmaxf(cur_max, mi);
                        scale_old =
                            (mi > -CUDART_INF_F) ? exp2f(mi - new_max) : 0.0f;
                    }
                    mi = new_max;

                    const float2 neg_mi = {-mi, -mi};
                    const bool has_valid = (mi > -CUDART_INF_F);
                    float2 sum2 = {0.0f, 0.0f};
                    __nv_bfloat162 p_bf16[16];
                    CUTE_UNROLL
                    for (int j = 0; j < 16; ++j) {
                        float2 d = fma_rn_f32x2(
                            float2{s_keep[j * 2], s_keep[j * 2 + 1]}, vscale,
                            neg_mi);
                        d.x = has_valid ? exp2f(d.x) : 0.0f;
                        d.y = has_valid ? exp2f(d.y) : 0.0f;
                        sum2 = add_rn_f32x2(sum2, d);
                        p_bf16[j] = __float22bfloat162_rn(d);
                    }
                    li_half = fmaf(li_half, scale_old, sum2.x + sum2.y);

                    if (k > 0) {
                        smem.bar_pv_done.wait(((g_k - 1) & 1) != 0);
                        if (should_scale_o) {
                            tcgen05_after_thread_sync();
                            const float2 sf = {scale_old, scale_old};
                            float2 o_reg[32];
                            CUTE_UNROLL
                            for (int ch = 0; ch < 5; ++ch) {
                                tmem_ld_32dp32bNx<64>(ch * 64, o_reg);
                                cutlass::arch::fence_view_async_tmem_load();
                                CUTE_UNROLL
                                for (int i = 0; i < 32; ++i) {
                                    o_reg[i] = mul_rn_f32x2(o_reg[i], sf);
                                }
                                tmem_st_32dp32bNx<64>(ch * 64, o_reg);
                                cutlass::arch::fence_view_async_tmem_store();
                            }
                            tcgen05_before_thread_sync();
                        }
                    }

                    const uint32_t row_byte =
                        sP_base + static_cast<uint32_t>(head << 7);
                    CUTE_UNROLL
                    for (int v = 0; v < 4; ++v) {
                        const uint32_t dst_u32 =
                            row_byte + static_cast<uint32_t>(
                                           ((c_base_p + v) ^ row_swz) << 4);
                        smem_st_128b(dst_u32,
                                     *reinterpret_cast<const __int128_t*>(
                                         p_bf16 + v * 4));
                    }
                    cutlass::arch::fence_view_async_shared();
                    smem.bar_p_full.arrive();
                    ++g_k;
                }

                // Overlapped double-buffered TMA Store Epilogue in
                // sK_main[0][48..80KB].
                smem.bar_pv_done.wait(((g_k - 1) & 1) != 0);
                if (job.is_last_tok) {
                    halops::pdl_trigger();
                }

                smem.reduce_buf[half][head] = li_half;
                NamedBar::arrive_and_wait(64, pair_bar);
                const float li_total =
                    li_half + smem.reduce_buf[other_half][head];

                if (!job.is_no_split && half == 0) {
                    const float lse =
                        (real_mi > -CUDART_INF_F && li_total > 0.0f)
                            ? (mi + log2f(li_total))
                            : -CUDART_INF_F;
                    params.lse_accum_ptr[static_cast<int64_t>(job.accum_slot) *
                                             kHeads +
                                         head] = lse;
                }

                float out_scale = 0.0f;
                if (real_mi > -CUDART_INF_F && li_total > 0.0f) {
                    if (job.is_no_split && attn_sink > -CUDART_INF_F) {
                        const float ms = fmaxf(mi, attn_sink);
                        const float d =
                            li_total * exp2f(mi - ms) + exp2f(attn_sink - ms);
                        out_scale = exp2f(mi - ms) / d;
                    } else {
                        out_scale = __fdividef(1.0f, li_total);
                    }
                }
                const CUtensorMap* tmap_dst =
                    job.is_no_split ? &params.tmap_o : &params.tmap_o_accum;
                const int dst_tok_idx = job.is_no_split ? tok : job.accum_slot;
                const float2 sf = {out_scale, out_scale};
                const bool have_valid =
                    __any_sync(0xffffffffu, out_scale > 0.0f);
                tcgen05_after_thread_sync();

                CUTE_UNROLL
                for (int pair_idx = 0; pair_idx < 5; ++pair_idx) {
                    const int buf_slot = pair_idx & 1;
                    if (pair_idx >= 2) {
                        if (local_tid == 0) {
                            cute::tma_store_wait<1>();
                        }
                        NamedBar::arrive_and_wait(
                            KernelBase::ThreadsPerWarpGroup,
                            PrefillBn64Config::kSoftmaxBarId);
                    }

                    const uint32_t tile_row_base =
                        epi_base + static_cast<uint32_t>(buf_slot * 16384) +
                        static_cast<uint32_t>(half * 8192) +
                        static_cast<uint32_t>(head << 7);

                    if (have_valid) {
                        float2 o_reg[32];
                        tmem_ld_32dp32bNx<64>(pair_idx * 64, o_reg);
                        cutlass::arch::fence_view_async_tmem_load();
                        if (pair_idx == 4) {
                            tcgen05_before_thread_sync();
                            smem.bar_epi_tmem_done.arrive();
                        }
                        CUTE_UNROLL
                        for (int v = 0; v < 8; ++v) {
                            __nv_bfloat162 ob4[4];
                            CUTE_UNROLL
                            for (int u = 0; u < 4; ++u) {
                                ob4[u] = __float22bfloat162_rn(
                                    mul_rn_f32x2(o_reg[v * 4 + u], sf));
                            }
                            const uint32_t dst_u32 =
                                tile_row_base +
                                static_cast<uint32_t>((v ^ row_swz) << 4);
                            smem_st_128b(
                                dst_u32,
                                *reinterpret_cast<const __int128_t*>(ob4));
                        }
                    } else {
                        if (pair_idx == 4) {
                            tcgen05_before_thread_sync();
                            smem.bar_epi_tmem_done.arrive();
                        }
                        const __int128_t z128 = 0;
                        CUTE_UNROLL
                        for (int v = 0; v < 8; ++v) {
                            const uint32_t dst_u32 =
                                tile_row_base +
                                static_cast<uint32_t>((v ^ row_swz) << 4);
                            smem_st_128b(dst_u32, z128);
                        }
                    }

                    cutlass::arch::fence_view_async_shared();
                    NamedBar::arrive_and_wait(KernelBase::ThreadsPerWarpGroup,
                                              PrefillBn64Config::kSoftmaxBarId);

                    if (local_tid == 0) {
                        const int out_c0 =
                            (pair_idx < 4)
                                ? ((pair_idx / 2) * 4 + (pair_idx & 1))
                                : 8;
                        const int out_c1 = (pair_idx < 4) ? (out_c0 + 2) : 9;
                        const bf16* buf0 =
                            smem.sK_main[0] + 24576 + (buf_slot * 2 + 0) * 4096;
                        const bf16* buf1 =
                            smem.sK_main[0] + 24576 + (buf_slot * 2 + 1) * 4096;
                        tma_store_3d_evict_first(tmap_dst, buf0, out_c0 * 64, 0,
                                                 dst_tok_idx);
                        tma_store_3d_evict_first(tmap_dst, buf1, out_c1 * 64, 0,
                                                 dst_tok_idx);
                        cute::tma_store_arrive();
                    }
                }

                if (local_tid == 0) {
                    cute::tma_store_wait<0>();
                    smem.bar_epi_smem_done.arrive();
                }
            });

        if (local_tid == 0) {
            bulk_wait_all();
        }
        NamedBar::arrive_and_wait(KernelBase::ThreadsPerWarpGroup,
                                  PrefillBn64Config::kSoftmaxBarId);
        if (local_tid < KernelBase::WarpSize) {
            cute::TMEM::Allocator1Sm().free(smem.tmem_start_addr,
                                            TmemCols::kTotal);
        }

    } else {
        // WG2 (Warps 8..11): Warp 8 MMA/UTCCP, Warp 9 Q TMA, Warps 10..11 L2
        // PF.
        cutlass::arch::warpgroup_reg_dealloc<PrefillBn64Config::kMmaRegs>();

        if (warp_idx == 8 && cute::elect_one_sync()) {
            TiledMMA_Bn64_QK128 mma_qk128;
            TiledMMA_Bn64_QK64 mma_qk64;
            TiledMMA_PV_C mma_pv_c;
            TiledMMA_PV_Z mma_pv_z;

            auto tSMain = cute::partition_fragment_C(
                mma_qk128,
                cute::Shape<cute::Int<kHeads>, cute::Int<kBlockTopk * 2>>{});
            auto tSTail = cute::partition_fragment_C(
                mma_qk64,
                cute::Shape<cute::Int<kHeads>, cute::Int<kBlockTopk>>{});
            auto tO_c0 = cute::partition_fragment_C(
                mma_pv_c, cute::Shape<cute::Int<kHeads>, cute::Int<256>>{});
            auto tO_c1 = cute::partition_fragment_C(
                mma_pv_c, cute::Shape<cute::Int<kHeads>, cute::Int<256>>{});
            auto tO_z = cute::partition_fragment_C(
                mma_pv_z, cute::Shape<cute::Int<kHeads>, cute::Int<kDimR>>{});
            tSMain.data().get() = PrefillBn64Config::kTmemSMain;
            tSTail.data().get() = PrefillBn64Config::kTmemSTail;
            tO_c0.data().get() = PrefillBn64Config::kTmemOC0;
            tO_c1.data().get() = PrefillBn64Config::kTmemOC1;
            tO_z.data().get() = PrefillBn64Config::kTmemOZ;

            auto tQ_p01 =
                mma_qk128.get_slice(cute::_0{})
                    .make_fragment_A(cute::partition_shape_A(
                        mma_qk128,
                        cute::Shape<cute::Int<kHeads>, cute::Int<128>>{}));
            auto tQ_p2 =
                mma_qk128.get_slice(cute::_0{})
                    .make_fragment_A(cute::partition_shape_A(
                        mma_qk128,
                        cute::Shape<cute::Int<kHeads>, cute::Int<64>>{}));
            tQ_p01.data().get() = PrefillBn64Config::kTmemQPerm;
            tQ_p2.data().get() = PrefillBn64Config::kTmemQPerm + 64;

            auto sQ_c3 = cute::make_tensor(cute::make_smem_ptr(smem.sQ_tail),
                                           SmemLayoutQTiles<2>{});
            auto sQ_z = cute::make_tensor(
                cute::make_smem_ptr(smem.sQ_tail + 2 * kHeads * 64),
                SmemLayoutQTiles<2>{});
            auto sQ_pe = cute::make_tensor(
                cute::make_smem_ptr(smem.sQ_tail + 4 * kHeads * 64),
                SmemLayoutQTiles<1>{});
            auto sP_t = cute::make_tensor(cute::make_smem_ptr(smem.sP),
                                          SmemLayoutBn64P{});

            cute::UMMA::SmemDescriptor sQ_perm_desc =
                cute::UMMA::make_umma_desc<
                    cute::UMMA::Major::K>(cute::make_tensor(
                    cute::make_smem_ptr(smem.sK_main[0]),
                    cute::tile_to_shape(
                        cute::UMMA::Layout_K_SW128_Atom<bf16>{},
                        cute::Shape<cute::Int<kHeads * 2>, cute::Int<64>>{})));

            int g_k = 0;
            int cnt0 = 0;
            int cnt1 = 0;
            int nz_tok = 0;

            auto issue_qk = [&](int st, bool kv_ph) {
                // 1) PE -> S_tail (clear)
                smem.bar_kv_full_pe[st].wait(kv_ph);
                tcgen05_after_thread_sync();
                auto sK_pe =
                    cute::make_tensor(cute::make_smem_ptr(smem.sK_pe[st]),
                                      SmemLayoutBn64KTiles<1>{});
                umma_ss(mma_qk64, sQ_pe, sK_pe, tSTail, true);

                // 2) z[0:128] -> S_tail (accumulate)
                smem.bar_kv_full_2[st].wait(kv_ph);
                tcgen05_after_thread_sync();
                auto sK_z = cute::make_tensor(
                    cute::make_smem_ptr(smem.sK_main[st] + 8 * kBlockTopk * 64),
                    SmemLayoutBn64KTiles<2>{});
                umma_ss(mma_qk64, sQ_z, sK_z, tSTail, false);

                // 3) c1[0:256] -> S_main (clear, dual-GEMM TS)
                smem.bar_kv_full_0[st].wait(kv_ph);
                tcgen05_after_thread_sync();
                auto sK_01 =
                    cute::make_tensor(cute::make_smem_ptr(smem.sK_main[st]),
                                      SmemLayoutBn64DualKTiles<2>{});
                umma_ts(mma_qk128, tQ_p01, sK_01, tSMain, true);

                // 4) c1[256:384] -> S_main (acc) + c1[384:512] -> S_tail (acc)
                smem.bar_kv_full_1[st].wait(kv_ph);
                tcgen05_after_thread_sync();
                auto sK_2 = cute::make_tensor(
                    cute::make_smem_ptr(smem.sK_main[st] + 4 * kBlockTopk * 64),
                    SmemLayoutBn64DualKTiles<1>{});
                umma_ts(mma_qk128, tQ_p2, sK_2, tSMain, false);
                auto sK_3 = cute::make_tensor(
                    cute::make_smem_ptr(smem.sK_main[st] + 6 * kBlockTopk * 64),
                    SmemLayoutBn64KTiles<2>{});
                umma_ss(mma_qk64, sQ_c3, sK_3, tSTail, false);

                umma_arrive_noelect(smem.bar_s_full);
            };

            auto issue_pv = [&](int kv_st, bool clear_acc, bool is_last_blk) {
                auto sV_z =
                    cute::make_tensor(cute::make_smem_ptr(smem.sK_main[kv_st] +
                                                          8 * kBlockTopk * 64),
                                      SmemLayoutBn64VTiles<2>{});
                umma_ss(mma_pv_z, sP_t, sV_z, tO_z, clear_acc);
                umma_arrive_noelect(smem.bar_kv_empty_2[kv_st]);

                auto sV_c0 =
                    cute::make_tensor(cute::make_smem_ptr(smem.sK_main[kv_st]),
                                      SmemLayoutBn64VTiles<4>{});
                umma_ss(mma_pv_c, sP_t, sV_c0, tO_c0, clear_acc);
                umma_arrive_noelect(smem.bar_kv_empty_0[kv_st]);

                auto sV_c1 =
                    cute::make_tensor(cute::make_smem_ptr(smem.sK_main[kv_st] +
                                                          4 * kBlockTopk * 64),
                                      SmemLayoutBn64VTiles<4>{});
                umma_ss(mma_pv_c, sP_t, sV_c1, tO_c1, clear_acc);
                umma_arrive_noelect(smem.bar_kv_empty_1[kv_st]);
                umma_arrive_noelect(smem.bar_pv_done);
                if (is_last_blk) {
                    umma_arrive_noelect(smem.bar_tok_mma_done);
                }
            };

            for_each_tok<true, kBlockTopk, true>(
                params, cta_id, g_start, g_end, [&](const TokJob& job) {
                    const int num_b = job.end_b - job.start_b;
                    if (num_b <= 0) return;

                    // 1) Wait Q load -> 12 UTCCP (c1[0:384]) -> TMEM[320..415]
                    smem.bar_q_tma.wait((nz_tok & 1) != 0);
                    tcgen05_after_thread_sync();
                    CUTE_UNROLL
                    for (int pair = 0; pair < 3; ++pair) {
                        CUTE_UNROLL
                        for (int sub = 0; sub < 4; ++sub) {
                            cute::SM100_UTCCP_128dp256bit_1cta::copy(
                                sQ_perm_desc +
                                    (pair * (kHeads * 128) + sub * 16) * 2 / 16,
                                PrefillBn64Config::kTmemQPerm + pair * 32 +
                                    sub * 8);
                        }
                    }
                    umma_arrive_noelect(smem.bar_q_utccp);

                    // 2) QK(0) on stage 1 (overlapped with previous token
                    // epilogue)
                    if (g_k > 0) {
                        smem.bar_s_empty.wait(((g_k - 1) & 1) != 0);
                    }
                    issue_qk(1, (cnt1 & 1) != 0);
                    ++cnt1;
                    ++g_k;

                    // 3) Interleaved mainloop
                    CUTE_NO_UNROLL
                    for (int k = 1; k < num_b; ++k) {
                        const int cur_st = (k + 1) & 1;
                        const bool cur_ph =
                            (((cur_st == 0) ? cnt0 : cnt1) & 1) != 0;
                        const int prev_st = k & 1;
                        const int prev_gk = g_k - 1;

                        smem.bar_s_empty.wait((prev_gk & 1) != 0);
                        issue_qk(cur_st, cur_ph);
                        if (cur_st == 0) {
                            ++cnt0;
                        } else {
                            ++cnt1;
                        }
                        ++g_k;

                        if (k == 1 && nz_tok > 0) {
                            smem.bar_epi_tmem_done.wait(((nz_tok - 1) & 1) !=
                                                        0);
                        }
                        smem.bar_p_full.wait((prev_gk & 1) != 0);
                        tcgen05_after_thread_sync();
                        issue_pv(prev_st, k == 1, false);
                    }

                    // 4) Final PV(num_b - 1)
                    const int last_gk = g_k - 1;
                    const int last_st = num_b & 1;
                    if (num_b == 1 && nz_tok > 0) {
                        smem.bar_epi_tmem_done.wait(((nz_tok - 1) & 1) != 0);
                    }
                    smem.bar_p_full.wait((last_gk & 1) != 0);
                    tcgen05_after_thread_sync();
                    issue_pv(last_st, num_b == 1, true);

                    ++nz_tok;
                });

        } else if (warp_idx == 9 && cute::elect_one_sync()) {
            // Warp 9: Persistent Q TMA loader (EVICT_FIRST to keep L2 for KV).
            int nz_tok = 0;
            for_each_tok<true, kBlockTopk, true>(
                params, cta_id, g_start, g_end, [&](const TokJob& job) {
                    const int tok = job.tok;
                    const int num_b = job.end_b - job.start_b;
                    if (num_b <= 0) return;

                    if (nz_tok > 0) {
                        smem.bar_tok_mma_done.wait(((nz_tok - 1) & 1) != 0);
                    }

                    smem.bar_q_tma.arrive_and_expect_tx(
                        kHeads * WideMlaDims::kDimQk * sizeof(bf16));
                    CUTE_UNROLL
                    for (int c = 0; c < 6; ++c) {
                        cute::SM90_TMA_LOAD_3D::copy(
                            &params.tmap_q_cz,
                            reinterpret_cast<uint64_t*>(&smem.bar_q_tma),
                            kEvictFirstHint, smem.sK_main[0] + c * kHeads * 64,
                            c * 64, 0, tok);
                    }
                    CUTE_UNROLL
                    for (int c = 0; c < 4; ++c) {
                        cute::SM90_TMA_LOAD_3D::copy(
                            &params.tmap_q_cz,
                            reinterpret_cast<uint64_t*>(&smem.bar_q_tma),
                            kEvictFirstHint, smem.sQ_tail + c * kHeads * 64,
                            (6 + c) * 64, 0, tok);
                    }
                    cute::SM90_TMA_LOAD_3D::copy(
                        &params.tmap_q_rope,
                        reinterpret_cast<uint64_t*>(&smem.bar_q_tma),
                        kEvictFirstHint, smem.sQ_tail + 4 * kHeads * 64, 0, 0,
                        tok);

                    ++nz_tok;
                });

        } else if (warp_idx >= 10) {
            // Warps 10..11: Adaptive 1-block-ahead L2 bulk prefetch of k_c.
            const int row_in_blk = tid - 320;
            const uint8_t* kc_bytes =
                reinterpret_cast<const uint8_t*>(params.k_c_ptr);
            const int64_t kc_stride = params.k_c_row_stride_bytes;
            int g_k_base = 0;
            int tok_idx = 0;

            for_each_tok<true, kBlockTopk, true>(
                params, cta_id, g_start, g_end, [&](const TokJob& job) {
                    const int tok = job.tok;
                    const int eff_topk = job.topk_len;
                    const int num_b = job.end_b - job.start_b;
                    if (num_b <= 0) return;

                    const int* g_idx_row = params.indices_ptr +
                                           static_cast<int64_t>(tok) * params.K;

                    int k_pf = (tok_idx == 0) ? 1 : 0;
                    ++tok_idx;
                    int r_next = -1;
                    if (k_pf < num_b) {
                        const int col0 =
                            (job.start_b + k_pf) * kBlockTopk + row_in_blk;
                        if (col0 < eff_topk) r_next = __ldg(g_idx_row + col0);
                    }

                    CUTE_NO_UNROLL
                    while (k_pf < num_b) {
                        const int target_gk = g_k_base + k_pf;
                        auto read_prog_k_uniform = [&]() -> int {
                            int v = (lane_idx == 0) ? smem.prog_k : 0;
                            return __shfl_sync(0xffffffffu, v, 0);
                        };
                        int cur_gk = read_prog_k_uniform();
                        while (target_gk > cur_gk + 1 && cur_gk < 0x3fffffff) {
                            __nanosleep(256);
                            cur_gk = read_prog_k_uniform();
                        }
                        if (target_gk <= cur_gk) {
                            k_pf = (cur_gk - g_k_base) + 1;
                            if (k_pf >= num_b) break;
                            const int col_s =
                                (job.start_b + k_pf) * kBlockTopk + row_in_blk;
                            r_next = (col_s < eff_topk)
                                         ? __ldg(g_idx_row + col_s)
                                         : -1;
                        }
                        const int r_raw = r_next;
                        const int nxt = k_pf + 1;
                        if (nxt < num_b) {
                            const int col_n =
                                (job.start_b + nxt) * kBlockTopk + row_in_blk;
                            r_next = (col_n < eff_topk)
                                         ? __ldg(g_idx_row + col_n)
                                         : -1;
                        }
                        const int r = (r_raw >= 0 && r_raw < params.num_kv_rows)
                                          ? r_raw
                                          : -1;
                        const bool is_valid = (r >= 0);
                        const int r_prev = __shfl_up_sync(0xffffffffu, r, 1);
                        const int diff = r - r_prev;
                        const bool is_near = (lane_idx > 0) && is_valid &&
                                             (diff >= -2) && (diff <= 2);
                        const int scattered = __popc(
                            __ballot_sync(0xffffffffu, is_valid && !is_near));
                        if (scattered > 4 && is_valid) {
                            prefetch_l2_bulk(
                                kc_bytes + static_cast<int64_t>(r) * kc_stride,
                                PrefillBn64Config::kPrefetchBytes);
                        }
                        k_pf = nxt;
                    }
                    g_k_base += num_b;
                });
        }
    }
}

}  // namespace halops::mla::wide_sparse
