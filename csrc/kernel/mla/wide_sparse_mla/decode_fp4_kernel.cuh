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
#include <cutlass/cutlass.h>

#include <cstdint>
#include <cute/arch/tmem_allocator_sm100.hpp>
#include <cute/tensor.hpp>

#include "common/pdl.cuh"
#include "kernel/mla/mla_intrinsics.cuh"
#include "kernel/mla/wide_sparse_mla/config.cuh"
#include "kernel/mla/wide_sparse_mla/epilogue.cuh"
#include "kernel/mla/wide_sparse_mla/mainloop_common.cuh"
#include "kernel/mla/wide_sparse_mla/params.cuh"
#include "kernel/mla/wide_sparse_mla/schedule.cuh"
#include "kernel/mla/wide_sparse_mla/traits.cuh"

namespace halops::mla::wide_sparse {

CUTE_DEVICE uint4 fp4_smem_ld_128b(uint32_t smem_addr) {
    uint4 data;
    asm volatile("ld.shared::cta.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(data.x), "=r"(data.y), "=r"(data.z), "=r"(data.w)
                 : "r"(smem_addr));
    return data;
}

CUTE_DEVICE uint2 fp4_smem_ld_64b(uint32_t smem_addr) {
    uint2 data;
    asm volatile("ld.shared::cta.v2.u32 {%0, %1}, [%2];\n"
                 : "=r"(data.x), "=r"(data.y)
                 : "r"(smem_addr));
    return data;
}

CUTE_DEVICE float fp4_smem_ld_f32(uint32_t smem_addr) {
    float v;
    asm volatile("ld.shared::cta.f32 %0, [%1];\n" : "=f"(v) : "r"(smem_addr));
    return v;
}

CUTE_DEVICE void fp4_smem_st_v4_u32(uint32_t smem_addr, uint32_t w0,
                                    uint32_t w1, uint32_t w2, uint32_t w3) {
    asm volatile("st.weak.shared::cta.v4.b32 [%0], {%1, %2, %3, %4};\n"
                 :
                 : "r"(smem_addr), "r"(w0), "r"(w1), "r"(w2), "r"(w3));
}

CUTE_DEVICE void fp4_smem_st_v2_u32(uint32_t smem_addr, uint32_t w0,
                                    uint32_t w1) {
    asm volatile("st.weak.shared::cta.v2.b32 [%0], {%1, %2};\n"
                 :
                 : "r"(smem_addr), "r"(w0), "r"(w1));
}

// Symmetric normalized Walsh-Hadamard transform of length 64 across one warp
// (two adjacent channels per lane). Exact inverse of itself (H64^2 = I).
CUTE_DEVICE float2 fp4_hadamard64(float2 x, int lane) {
    float2 y = {x.x + x.y, x.x - x.y};
    CUTE_UNROLL
    for (int bit = 1; bit < 32; bit <<= 1) {
        const float lo = __shfl_xor_sync(0xffffffffu, y.x, bit);
        const float hi = __shfl_xor_sync(0xffffffffu, y.y, bit);
        y.x = (lane & bit) ? (lo - y.x) : (y.x + lo);
        y.y = (lane & bit) ? (hi - y.y) : (y.y + hi);
    }
    return float2{y.x * 0.125f, y.y * 0.125f};
}

// In-place H64 rotation on SW128-swizzled sQ_rope [64 heads, 64 bf16].
// Executed by WG2 (4 warps x 16 heads/warp) overlapped with UTCCP(q_cz).
CUTE_DEVICE void rotate_q_rope_h64_wg2(bf16* sQ_rope, int l_warp,
                                       int lane_idx) {
    auto* base = reinterpret_cast<uint8_t*>(sQ_rope);
    const int chunk = lane_idx >> 2;  // 0..7 (8-bf16 / 16B chunk)
    const int sub = lane_idx & 3;     // 0..3 (bf16x2 pair inside chunk)
    const int h_base = l_warp * 16;

    CUTE_NO_UNROLL
    for (int i = 0; i < 16; ++i) {
        const int h = h_base + i;
        const uint32_t byte_off =
            static_cast<uint32_t>(h * 128 + ((chunk ^ (h & 7)) * 16) + sub * 4);
        auto* ptr = reinterpret_cast<nv_bfloat162*>(base + byte_off);
        const float2 x = __bfloat1622float2(*ptr);
        const float2 y = fp4_hadamard64(x, lane_idx);
        *ptr = __float22bfloat162_rn(y);
    }
}

// 8x e2m1 packed in 32 bits (low nibble = even dim) -> 4x bf16x2, times scale2.
CUTE_DEVICE void dequant_fp4_8_to_u32x4(uint32_t packed, uint32_t scale2_u32,
                                        uint32_t& o0, uint32_t& o1,
                                        uint32_t& o2, uint32_t& o3) {
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %3, b3;\n\t"
        "mul.rn.bf16x2 %0, %0, %5;\n\t"
        "mul.rn.bf16x2 %1, %1, %5;\n\t"
        "mul.rn.bf16x2 %2, %2, %5;\n\t"
        "mul.rn.bf16x2 %3, %3, %5;\n\t"
        "}\n"
        : "=r"(o0), "=r"(o1), "=r"(o2), "=r"(o3)
        : "r"(packed), "r"(scale2_u32));
}

CUTE_DEVICE void dequant_and_store_16_fp4(uint2 raw, uint32_t scale2_u32,
                                          uint32_t dst_lo, uint32_t dst_hi) {
    uint32_t l0, l1, l2, l3;
    dequant_fp4_8_to_u32x4(raw.x, scale2_u32, l0, l1, l2, l3);
    fp4_smem_st_v4_u32(dst_lo, l0, l1, l2, l3);

    uint32_t h0, h1, h2, h3;
    dequant_fp4_8_to_u32x4(raw.y, scale2_u32, h0, h1, h2, h3);
    fp4_smem_st_v4_u32(dst_hi, h0, h1, h2, h3);
}

CUTE_DEVICE void fp4_dequant_and_store_16_fp8(const uint4& raw,
                                              nv_bfloat162 scale2,
                                              uint32_t dst_lo,
                                              uint32_t dst_hi) {
    uint32_t l0, l1, l2, l3;
    fp8x4_to_bf16x2x2_mul_u32(raw.x, scale2, l0, l1);
    fp8x4_to_bf16x2x2_mul_u32(raw.y, scale2, l2, l3);
    fp4_smem_st_v4_u32(dst_lo, l0, l1, l2, l3);

    uint32_t h0, h1, h2, h3;
    fp8x4_to_bf16x2x2_mul_u32(raw.z, scale2, h0, h1);
    fp8x4_to_bf16x2x2_mul_u32(raw.w, scale2, h2, h3);
    fp4_smem_st_v4_u32(dst_hi, h0, h1, h2, h3);
}

CUTE_DEVICE uint32_t fp4_e4m3_byte_to_bf16x2_u32(uint8_t sb) {
    uint32_t bf;
    const uint16_t h =
        static_cast<uint16_t>(sb) | (static_cast<uint16_t>(sb) << 8);
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(bf) : "h"(h));
    return bf;
}

// Converts 4 packed e4m3 scales in raw4 to 2 packed bf16x2 effective scales
// via vector BF16 multiply (e4m3 * bf16(ts), matching C8A16 scale precision).
CUTE_DEVICE void fp4_s16x4_to_eff_bf16x2(uint32_t raw4, uint32_t ts_bf2_u32,
                                         uint32_t& out_lo, uint32_t& out_hi) {
    asm("{\n\t"
        ".reg .b16 h0, h1;\n\t"
        "mov.b32 {h0, h1}, %2;\n\t"
        "cvt.rn.bf16x2.e4m3x2 %0, h0;\n\t"
        "cvt.rn.bf16x2.e4m3x2 %1, h1;\n\t"
        "mul.rn.bf16x2 %0, %0, %3;\n\t"
        "mul.rn.bf16x2 %1, %1, %3;\n\t"
        "}\n"
        : "=r"(out_lo), "=r"(out_hi)
        : "r"(raw4), "r"(ts_bf2_u32));
}

// Wide sparse MLA FP4 decode kernel (h_q=64, d_qk=704, d_v=640).
// Directly consumes C4A8 Full4 FP4 planes (328 B/tok) + BF16/FP8 lowrank (128
// BF16, 16B-aligned >=132B FP8 TMA, or 4B-aligned 132B FP8 LDG), keeping
// k_rope in H64 basis and rotating sQ_rope on-chip.
//
// Balanced TMA + LDG dual-engine overlap pipeline (kNumBufs=4, kNumIndexBufs=6,
// sS[2], kDequantRegs=192, 0 spills):
//
//   TMA engine (16 gather4/block total, 33% fewer than C8A16's 24):
//   - Warp 5 (KV+Z TMA): Async tma_gather4 of ONLY the two large payloads:
//                        z_raw (4.6 KB, kFp8Tma) and k_codes (8.2 KB).
//
//   LDG engine (runs in parallel with TMA, 1-block software-pipelined):
//   - Warp 7 (Idx+RoPE): Produces 6-deep tma_coord/valid_mask, then overlaps
//                        block (b+1)'s coalesced 32B kv_rope LDG (1 KB) with
//                        block b's FP4 -> SW128 k_rope_pad dequant.
//   - WG2    (C Deq):    On-chip sQ_rope H64 rotation + overlaps block (b+1)'s
//                        coalesced 32B kv_s16 (1 KB) & 4B kv_ts LDGs with
//                        block b's in-place k_codes -> SW128 k_c dequant.
//
//   Dedicated Lowrank / MMA / Softmax:
//   - Warp 6 (Lowrank):  Dedicated solely to k_z (BF16 TMA, FP8 TMA in-place
//                        dequant matching decode_kernel.cuh, or FP8 LDG).
//   - Warp 4 (UMMA):     Q UTCCP + QK_rope/QK_z/QK_c + PV_c/PV_z UMMA.
//   - WG0    (Softmax):  Shared online softmax + rescale + TMA epilogue.
//
// Offloading the two tiny 1 KB planes (kv_s16 and kv_rope) from TMA to
// software-pipelined coalesced LDGs eliminates 16 gather4 ops/block from the
// SM TMA unit while keeping both engines cleanly overlapped.
template <bool kEvictFirst = false,
          Fp4LowrankMode kMode = Fp4LowrankMode::kBf16>
__global__ void __launch_bounds__(DecodeConfig::kNumThreads, 1, 1)
    decode_wide_sparse_mla_fp4_kernel(
        const __grid_constant__ DecodeFp4Params params) {
    static constexpr int kNumBufs = DecodeConfig::kNumBufs;
    static constexpr int kNumIndexBufs = DecodeConfig::kNumIndexBufs;
    static constexpr int kHeads = WideMlaDims::kHeads;
    static constexpr int kDimC = WideMlaDims::kDimC;
    static constexpr int kDimR = WideMlaDims::kDimLowrank;
    static constexpr int kBlockTopk = WideMlaDims::kBlockTopk;
    static constexpr int kFp4ScaleGroups = WideMlaDims::kFp4ScaleGroups;
    static constexpr int kRawFp4CSmemStride = WideMlaDims::kRawFp4CSmemStride;
    static constexpr int kRawZRowBytes = WideMlaDims::kRawZRowBytes;
    static constexpr int kRawZGroupSmemStride =
        WideMlaDims::kRawZGroupSmemStride;
    static constexpr bool kIsFp8Tma = (kMode == Fp4LowrankMode::kFp8Tma);
    static constexpr bool kIsBf16 = (kMode == Fp4LowrankMode::kBf16);
    static constexpr int64_t kKvHint =
        kEvictFirst
            ? static_cast<int64_t>(cute::TMA::CacheHintSm90::EVICT_FIRST)
            : static_cast<int64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL);

    const int tid = threadIdx.x;
    const int wg_idx = cutlass::canonical_warp_group_idx();
    const int warp_idx = cutlass::canonical_warp_idx_sync();
    const int cta_id = blockIdx.x;

    const int g_start =
        cta_g_start(cta_id, params.total_blocks, params.num_ctas);
    const int g_end = cta_g_end(cta_id, params.total_blocks, params.num_ctas);
    if (g_start >= g_end) return;

    extern __shared__ char smem_raw[];
    DecodeFp4SharedStorage& smem =
        *reinterpret_cast<DecodeFp4SharedStorage*>(smem_raw);

    zero_k_rope_pad<kNumBufs>(smem.k_rope_pad, tid);

    if (warp_idx == 0) {
        if (cute::elect_one_sync()) {
            cute::prefetch_tma_descriptor(&params.tmap_k_codes);
            if constexpr (kIsBf16 || kIsFp8Tma) {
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
            smem.bar_q_rope_rot.init(KernelBase::ThreadsPerWarpGroup);
            for (int s = 0; s < kNumIndexBufs; ++s) {
                smem.bar_coord_ready[s].init(KernelBase::WarpSize);
                // Consumers: Warp 5 (1) + [Warp 6 (1) if !kFp8Tma]
                //            + WG0 (128) + WG2 (128).
                smem.bar_coord_free[s].init(
                    (kIsFp8Tma ? 1 : 2) +
                    2 * KernelBase::ThreadsPerWarpGroup);
            }
            for (int s = 0; s < kNumBufs; ++s) {
                smem.bar_raw_ready[s].init(1);
                if constexpr (kIsFp8Tma) {
                    smem.bar_z_raw_ready[s].init(1);
                }
                smem.bar_deq_ready[s].init(KernelBase::ThreadsPerWarpGroup);
                smem.bar_zr_ready[s].init(kIsBf16 ? (KernelBase::WarpSize + 1)
                                                  : (2 * KernelBase::WarpSize));
                smem.bar_rope_free[s].init(1);
                smem.bar_qk_done[s].init(1);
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
        cutlass::arch::warpgroup_reg_alloc<DecodeConfig::kSoftmaxRegs>();
        run_softmax_epilogue_wg<kNumBufs, true, kNumIndexBufs>(
            params, smem, cta_id, g_start, g_end, threadIdx.x & 127,
            threadIdx.x & 31);
    } else if (wg_idx == 1) {
        cutlass::arch::warpgroup_reg_dealloc<DecodeConfig::kAuxRegs>();
        const int w = cutlass::canonical_warp_idx_sync();
        const int lane_idx = threadIdx.x & 31;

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
                    smem.bar_q_rope_rot.wait(job.tok_phase);
                    tcgen05_after_thread_sync();

                    const int num_b = job.end_b - job.start_b;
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

                        issue_pv_stage(smem, r_pv.idx(), b == 0, mma_pv_c,
                                       mma_pv_z, sS_t, tO_c, tO_z,
                                       smem.bar_s_free[sst]);
                        r_pv.step();
                        r_s.step();
                    }
                });

        } else if (w == 5 && cute::elect_one_sync()) {
            // Warp 5: issues ONLY z_raw (kFp8Tma) + k_codes TMA gather4
            // (16 ops/block total, 33% below C8A16's 24 ops/block).
            RingState<kNumBufs> r;
            RingState<kNumIndexBufs> r_idx;
            for_each_tok<
                true>(params, cta_id, g_start, g_end, [&](const TokJob& job) {
                bool waited_q = false;
                const int num_b = job.end_b - job.start_b;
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
                    if constexpr (kIsFp8Tma) {
                        uint8_t* zr_dst =
                            reinterpret_cast<uint8_t*>(smem.u.kv.v[st].k_z);
                        int4 z_cur = *reinterpret_cast<const int4*>(
                            &smem.tma_coord[ist][0]);
                        int4 z_nxt{};
                        CUTE_UNROLL
                        for (int row = 0; row < kBlockTopk;
                             row += Sm100::Gather4Rows) {
                            if (row + Sm100::Gather4Rows < kBlockTopk) {
                                z_nxt = *reinterpret_cast<const int4*>(
                                    &smem.tma_coord[ist]
                                                   [row + Sm100::Gather4Rows]);
                            }
                            tma_gather4(&params.tmap_z,
                                        smem.bar_z_raw_ready[st],
                                        zr_dst + (row / Sm100::Gather4Rows) *
                                                     kRawZGroupSmemStride,
                                        0, z_cur, kKvHint);
                            z_cur = z_nxt;
                        }
                        smem.bar_z_raw_ready[st].arrive_and_expect_tx(
                            kBlockTopk * kRawZRowBytes);
                    }
                    uint8_t* codes_dst =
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
                        tma_gather4(&params.tmap_k_codes,
                                    smem.bar_raw_ready[st],
                                    codes_dst + row * kRawFp4CSmemStride, 0,
                                    cur_r4, kKvHint);
                        cur_r4 = nxt_r4;
                    }
                    smem.bar_raw_ready[st].arrive_and_expect_tx(
                        kBlockTopk * kRawFp4CSmemStride);
                    smem.bar_coord_free[ist].arrive();
                    r.step();
                    r_idx.step();
                }
                if (!waited_q) {
                    smem.bar_q_utccp.wait(job.tok_phase);
                }
            });

        } else if (w == 6) {
            // Warp 6: dedicated solely to low-rank cache k_z.
            if constexpr (kIsBf16) {
                if (cute::elect_one_sync()) {
                    RingState<kNumBufs> r;
                    RingState<kNumIndexBufs> r_idx;
                    for_each_tok<true>(
                        params, cta_id, g_start, g_end, [&](const TokJob& job) {
                            bool waited_q = false;
                            const int num_b = job.end_b - job.start_b;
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
                                bf16* kz_dst = smem.u.kv.v[st].k_z;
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
                                    cur_r4 = nxt_r4;
                                }
                                smem.bar_zr_ready[st].arrive_and_expect_tx(
                                    kBlockTopk * kDimR * sizeof(bf16));
                                smem.bar_coord_free[ist].arrive();
                                r.step();
                                r_idx.step();
                            }
                            if (!waited_q) {
                                smem.bar_q_utccp.wait(job.tok_phase);
                            }
                        });
                }
            } else if constexpr (kIsFp8Tma) {
                // 16B-aligned FP8 lowrank: in-place SMEM dequantization
                // (matches decode_kernel.cuh).
                const int group_idx = lane_idx >> 2;
                const int idx_in_group = lane_idx & 3;
                const uint32_t raw_off0 = static_cast<uint32_t>(
                    (group_idx >> 2) * kRawZGroupSmemStride +
                    (group_idx & 3) * kRawZRowBytes + idx_in_group * 16);
                const uint32_t raw_off1 = raw_off0 + 64;
                const uint32_t sts0 = static_cast<uint32_t>(
                    group_idx * 128 +
                    (((idx_in_group * 2 + 0) ^ group_idx) * 16));
                const uint32_t sts1 = static_cast<uint32_t>(
                    group_idx * 128 +
                    (((idx_in_group * 2 + 1) ^ group_idx) * 16));
                const uint32_t my_sc_off = static_cast<uint32_t>(
                    (lane_idx >> 2) * kRawZGroupSmemStride +
                    (lane_idx & 3) * kRawZRowBytes + kDimR);

                RingState<kNumBufs> r;
                for_each_tok<true>(
                    params, cta_id, g_start, g_end, [&](const TokJob& job) {
                        const int num_b = job.end_b - job.start_b;
                        CUTE_NO_UNROLL
                        for (int b = 0; b < num_b; ++b) {
                            const int st = r.idx();
                            const bool bp = r.phase();

                            smem.bar_z_raw_ready[st].wait(bp);
                            const uint32_t kz_base =
                                cute::cast_smem_ptr_to_uint(
                                    smem.u.kv.v[st].k_z);

                            const float my_sc_f32 =
                                fp4_smem_ld_f32(kz_base + my_sc_off);
                            uint4 raw0[4];
                            uint4 raw1[4];
                            CUTE_UNROLL
                            for (int p = 0; p < 4; ++p) {
                                const uint32_t base_p =
                                    kz_base + p * (2 * kRawZGroupSmemStride);
                                raw0[p] = fp4_smem_ld_128b(base_p + raw_off0);
                                raw1[p] = fp4_smem_ld_128b(base_p + raw_off1);
                            }
                            __syncwarp();

                            const nv_bfloat16 my_sc_bf =
                                __float2bfloat16_rn(my_sc_f32);
                            const nv_bfloat162 my_sc2 =
                                __bfloat162bfloat162(my_sc_bf);
                            const uint32_t my_sc2_u32 =
                                *reinterpret_cast<const uint32_t*>(&my_sc2);

                            CUTE_UNROLL
                            for (int p = 0; p < 4; ++p) {
                                const uint32_t sc_u32 = __shfl_sync(
                                    0xffffffffu, my_sc2_u32, p * 8 + group_idx);
                                const nv_bfloat162 sc2 =
                                    *reinterpret_cast<const nv_bfloat162*>(
                                        &sc_u32);
                                const uint32_t dst_p = kz_base + p * (8 * 128);
                                fp4_dequant_and_store_16_fp8(
                                    raw0[p], sc2, dst_p + sts0, dst_p + sts1);
                                fp4_dequant_and_store_16_fp8(
                                    raw1[p], sc2,
                                    dst_p + (kBlockTopk * 128) + sts0,
                                    dst_p + (kBlockTopk * 128) + sts1);
                            }

                            cutlass::arch::fence_view_async_shared();
                            smem.bar_zr_ready[st].arrive();
                            r.step();
                        }
                    });
            } else {
                // 4B-aligned FP8 lowrank (e.g. 132 B/row): 1-block lookahead
                // z_scale prefetch + double-buffered 4-row coalesced LDG,
                // running fully in parallel with Warp 7's k_rope dequant.
                const int tile = lane_idx >> 4;
                const int idx_in_tile = (lane_idx >> 1) & 7;
                const int sub8 = (lane_idx & 1) * 8;
                const uint32_t lane_tile_off = tile * (kBlockTopk * 128) + sub8;
                const uint8_t* z_base = params.z_fp8_ptr;
                const int64_t z_stride = params.z_stride_bytes;

                RingState<kNumBufs> r;
                RingState<kNumIndexBufs> r_idx;
                auto prefetch_z_meta = [&](int& out_c, float& out_z_sc) {
                    const int ist = r_idx.idx();
                    smem.bar_coord_ready[ist].wait(r_idx.phase());
                    out_c = smem.tma_coord[ist][lane_idx];
                    out_z_sc =
                        (out_c >= 0)
                            ? __ldg(reinterpret_cast<const float*>(
                                  z_base +
                                  static_cast<int64_t>(out_c) * z_stride +
                                  kDimR))
                            : 0.0f;
                    __syncwarp();
                    if (cute::elect_one_sync()) {
                        smem.bar_coord_free[ist].arrive();
                    }
                    r_idx.step();
                };
                auto load_z_row = [&](int c) -> uint32_t {
                    return (c >= 0)
                               ? __ldg(reinterpret_cast<const uint32_t*>(
                                           z_base + static_cast<int64_t>(c) *
                                                        z_stride) +
                                       lane_idx)
                               : 0u;
                };

                for_each_tok<true>(
                    params, cta_id, g_start, g_end, [&](const TokJob& job) {
                        bool waited_q = false;
                        const int num_b = job.end_b - job.start_b;
                        int cur_c = -1;
                        float cur_z_sc = 0.0f;
                        prefetch_z_meta(cur_c, cur_z_sc);

                        CUTE_NO_UNROLL
                        for (int b = 0; b < num_b; ++b) {
                            const int st = r.idx();
                            const bool bp = r.phase();

                            int next_c = -1;
                            float next_z_sc = 0.0f;
                            if (b + 1 < num_b) {
                                prefetch_z_meta(next_c, next_z_sc);
                            }

                            const int c0 = __shfl_sync(0xffffffffu, cur_c, 0);
                            const int c1 = __shfl_sync(0xffffffffu, cur_c, 1);
                            const int c2 = __shfl_sync(0xffffffffu, cur_c, 2);
                            const int c3 = __shfl_sync(0xffffffffu, cur_c, 3);
                            uint32_t w0 = load_z_row(c0);
                            uint32_t w1 = load_z_row(c1);
                            uint32_t w2 = load_z_row(c2);
                            uint32_t w3 = load_z_row(c3);

                            const nv_bfloat16 my_sc_bf =
                                __float2bfloat16_rn(cur_z_sc);
                            const nv_bfloat162 my_sc2 =
                                __bfloat162bfloat162(my_sc_bf);
                            const uint32_t my_sc2_u32 =
                                *reinterpret_cast<const uint32_t*>(&my_sc2);

                            if (st >= 2 && !waited_q) {
                                smem.bar_q_utccp.wait(job.tok_phase);
                                waited_q = true;
                            }
                            if (r.count >= kNumBufs) {
                                smem.bar_sv_done[st].wait(!bp);
                            }

                            const uint32_t kz_base =
                                cute::cast_smem_ptr_to_uint(
                                    smem.u.kv.v[st].k_z) +
                                lane_tile_off;
                            auto deq_store = [&](int rr, uint32_t raw4,
                                                 uint32_t sc_u32) {
                                const nv_bfloat162 sc2 =
                                    *reinterpret_cast<const nv_bfloat162*>(
                                        &sc_u32);
                                uint32_t o0, o1;
                                fp8x4_to_bf16x2x2_mul_u32(raw4, sc2, o0, o1);
                                const uint32_t dst_addr =
                                    kz_base + rr * 128 +
                                    ((idx_in_tile ^ (rr & 7)) * 16);
                                fp4_smem_st_v2_u32(dst_addr, o0, o1);
                            };

                            CUTE_UNROLL
                            for (int r0 = 0; r0 < kBlockTopk; r0 += 4) {
                                uint32_t n0 = 0u, n1 = 0u, n2 = 0u, n3 = 0u;
                                if (r0 + 4 < kBlockTopk) {
                                    const int nc0 =
                                        __shfl_sync(0xffffffffu, cur_c, r0 + 4);
                                    const int nc1 =
                                        __shfl_sync(0xffffffffu, cur_c, r0 + 5);
                                    const int nc2 =
                                        __shfl_sync(0xffffffffu, cur_c, r0 + 6);
                                    const int nc3 =
                                        __shfl_sync(0xffffffffu, cur_c, r0 + 7);
                                    n0 = load_z_row(nc0);
                                    n1 = load_z_row(nc1);
                                    n2 = load_z_row(nc2);
                                    n3 = load_z_row(nc3);
                                }

                                const uint32_t s0 = __shfl_sync(
                                    0xffffffffu, my_sc2_u32, r0 + 0);
                                const uint32_t s1 = __shfl_sync(
                                    0xffffffffu, my_sc2_u32, r0 + 1);
                                const uint32_t s2 = __shfl_sync(
                                    0xffffffffu, my_sc2_u32, r0 + 2);
                                const uint32_t s3 = __shfl_sync(
                                    0xffffffffu, my_sc2_u32, r0 + 3);

                                deq_store(r0 + 0, w0, s0);
                                deq_store(r0 + 1, w1, s1);
                                deq_store(r0 + 2, w2, s2);
                                deq_store(r0 + 3, w3, s3);

                                w0 = n0;
                                w1 = n1;
                                w2 = n2;
                                w3 = n3;
                            }

                            cutlass::arch::fence_view_async_shared();
                            smem.bar_zr_ready[st].arrive();
                            cur_c = next_c;
                            cur_z_sc = next_z_sc;
                            r.step();
                        }
                        if (!waited_q) {
                            smem.bar_q_utccp.wait(job.tok_phase);
                        }
                    });
            }

        } else if (w == 7) {
            // Warp 7: 6-deep index producer + 1-block software-pipelined H64
            // FP4 RoPE LDG -> SW128 k_rope_pad (0 TMA ops; never waits on
            // bar_sv_done).
            RingState<kNumIndexBufs> r_idx;
            RingState<kNumBufs> r_rope;
            const uint8_t* rope_codes = params.kv_rope_codes_ptr;
            const uint8_t* rope_scales = params.kv_rope_scales_ptr;
            const int r_lane = lane_idx >> 3;  // 0..3 (4 rows/iter)
            const int sub = lane_idx & 7;      // 0..7 (8x4B = 32B coalesced)
            const int r_grp = sub >> 1;        // 0..3 (16-dim scale group)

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

                    // Publish tma_coord/valid_mask for `blk` and immediately
                    // issue non-blocking coalesced RoPE LDGs for `blk`.
                    auto publish_and_issue_rope = [&](int blk, int raw_idx,
                                                      uint32_t& out_sc4,
                                                      uint32_t (&out_rp)[8]) {
                        const int ist = r_idx.idx();
                        const bool ibp = r_idx.phase();
                        const int abs_pos = blk * kBlockTopk + lane_idx;
                        const bool ok = (abs_pos < job.topk_len) &&
                                        (raw_idx >= 0) &&
                                        (raw_idx < params.num_kv_rows);
                        const int c0 = ok ? raw_idx : -1;
                        const uint32_t vmask = __ballot_sync(0xffffffffu, ok);

                        if (r_idx.count >= kNumIndexBufs) {
                            smem.bar_coord_free[ist].wait(!ibp);
                        }
                        smem.tma_coord[ist][lane_idx] = c0;
                        if (lane_idx == 0) smem.valid_mask[ist] = vmask;
                        __syncwarp();
                        smem.bar_coord_ready[ist].arrive();
                        r_idx.step();

                        out_sc4 = ok ? __ldg(reinterpret_cast<const uint32_t*>(
                                           rope_scales +
                                           static_cast<int64_t>(c0) *
                                               WideMlaDims::kFp4RopeScaleBytes))
                                     : 0u;
                        CUTE_UNROLL
                        for (int i = 0; i < 8; ++i) {
                            const int rc =
                                __shfl_sync(0xffffffffu, c0, i * 4 + r_lane);
                            out_rp[i] =
                                (rc >= 0)
                                    ? __ldg(reinterpret_cast<const uint32_t*>(
                                          rope_codes +
                                          static_cast<int64_t>(rc) *
                                              WideMlaDims::kFp4RopeCodeBytes +
                                          sub * 4))
                                    : 0u;
                        }
                    };

                    // Prologue: publish block 0 coords & issue block 0 RoPE.
                    int cur_idx = load_idx1(job.start_b);
                    int next_idx =
                        (num_b > 1) ? load_idx1(job.start_b + 1) : -1;
                    uint32_t cur_sc4 = 0u;
                    uint32_t cur_rp[8];
                    publish_and_issue_rope(job.start_b, cur_idx, cur_sc4,
                                           cur_rp);

                    CUTE_NO_UNROLL
                    for (int b = 0; b < num_b; ++b) {
                        const int blk = job.start_b + b;
                        const int rst = r_rope.idx();
                        const bool rbp = r_rope.phase();

                        // Lookahead: publish block (b+1) coords & issue block
                        // (b+1) RoPE LDGs BEFORE dequantizing block b.
                        const int prefetch_idx =
                            (b + 2 < num_b) ? load_idx1(blk + 2) : -1;
                        uint32_t nxt_sc4 = 0u;
                        uint32_t nxt_rp[8];
                        if (b + 1 < num_b) {
                            publish_and_issue_rope(blk + 1, next_idx, nxt_sc4,
                                                   nxt_rp);
                        }

                        if (r_rope.count >= kNumBufs) {
                            smem.bar_rope_free[rst].wait(!rbp);
                        }
                        const uint32_t kr_base =
                            cute::cast_smem_ptr_to_uint(smem.k_rope_pad[rst]);
                        CUTE_UNROLL
                        for (int i = 0; i < 8; ++i) {
                            const int r_rp = i * 4 + r_lane;
                            const uint32_t sc4 =
                                __shfl_sync(0xffffffffu, cur_sc4, r_rp);
                            const uint8_t sb = static_cast<uint8_t>(
                                (sc4 >> (8 * r_grp)) & 0xFFu);
                            uint32_t o0, o1, o2, o3;
                            dequant_fp4_8_to_u32x4(
                                cur_rp[i], fp4_e4m3_byte_to_bf16x2_u32(sb), o0,
                                o1, o2, o3);
                            const uint32_t rp_dst =
                                kr_base + r_rp * 128 +
                                ((sub ^ (r_rp & 7)) * 16);
                            fp4_smem_st_v4_u32(rp_dst, o0, o1, o2, o3);
                        }
                        cutlass::arch::fence_view_async_shared();
                        smem.bar_zr_ready[rst].arrive();

                        cur_sc4 = nxt_sc4;
                        CUTE_UNROLL
                        for (int i = 0; i < 8; ++i) cur_rp[i] = nxt_rp[i];
                        next_idx = prefetch_idx;
                        r_rope.step();
                    }
                });
        }

    } else {
        // WG2 (Warps 8..11): On-chip sQ_rope H64 rotation + 1-block lookahead
        // coalesced kv_s16 (32B/row) & kv_ts (4B) LDGs + in-place FP4 -> BF16
        // SW128 dequantizer (0 TMA ops for scales).
        cutlass::arch::warpgroup_reg_alloc<DecodeConfig::kDequantRegs>();

        const int local_tid = threadIdx.x & 127;
        const int lane_idx = threadIdx.x & 31;
        const int l_warp = local_tid >> 5;
        const int group_idx = lane_idx >> 2;
        const int idx_in_group = lane_idx & 3;
        const int r_idx = l_warp * 8 + group_idx;
        const uint32_t sel_mask = (idx_in_group & 1) ? 0x3232u : 0x1010u;
        const uint8_t* s16_base = params.kv_s16_ptr;
        const float* ts_base = params.kv_ts_ptr;

        const uint32_t raw_fp4_row_off = static_cast<uint32_t>(
            r_idx * kRawFp4CSmemStride + idx_in_group * 8);
        const uint32_t sts_off_0 = static_cast<uint32_t>(
            r_idx * 128 + (((idx_in_group * 2 + 0) ^ group_idx) * 16));
        const uint32_t sts_off_1 = static_cast<uint32_t>(
            r_idx * 128 + (((idx_in_group * 2 + 1) ^ group_idx) * 16));

        RingState<kNumBufs> r;
        RingState<kNumIndexBufs> r_idx_ring;
        auto prefetch_scales = [&](uint2& out_s16, float& out_ts) {
            const int ist = r_idx_ring.idx();
            smem.bar_coord_ready[ist].wait(r_idx_ring.phase());
            const int c = smem.tma_coord[ist][r_idx];
            out_s16 =
                (c >= 0) ? __ldg(reinterpret_cast<const uint2*>(
                               s16_base +
                               static_cast<int64_t>(c) * kFp4ScaleGroups +
                               idx_in_group * 8))
                         : uint2{0u, 0u};
            out_ts = (idx_in_group == 0 && c >= 0)
                         ? __ldg(ts_base + static_cast<int64_t>(c))
                         : 0.0f;
            smem.bar_coord_free[ist].arrive();
            r_idx_ring.step();
        };

        for_each_tok<true>(
            params, cta_id, g_start, g_end, [&](const TokJob& job) {
                // Overlap block 0 kv_s16 + kv_ts LDGs with Q TMA + H64 rot.
                uint2 cur_s16{0u, 0u};
                float cur_ts = 0.0f;
                prefetch_scales(cur_s16, cur_ts);

                smem.bar_q_tma.wait(job.tok_phase);
                rotate_q_rope_h64_wg2(smem.sQ_rope, l_warp, lane_idx);
                cutlass::arch::fence_view_async_shared();
                smem.bar_q_rope_rot.arrive();

                const int num_b = job.end_b - job.start_b;
                CUTE_NO_UNROLL
                for (int b = 0; b < num_b; ++b) {
                    const int st = r.idx();
                    const bool bp = r.phase();

                    // Lookahead: issue block (b+1) kv_s16 + kv_ts LDGs now so
                    // they fly in parallel with block b's FP4 dequantization.
                    uint2 next_s16{0u, 0u};
                    float next_ts = 0.0f;
                    if (b + 1 < num_b) {
                        prefetch_scales(next_s16, next_ts);
                    }

                    smem.bar_raw_ready[st].wait(bp);

                    const uint32_t kc_base =
                        cute::cast_smem_ptr_to_uint(smem.u.kv.v[st].k_c);

                    uint2 raw_c[8];
                    CUTE_UNROLL
                    for (int col = 0; col < 8; ++col) {
                        raw_c[col] = fp4_smem_ld_64b(kc_base + raw_fp4_row_off +
                                                     col * 32);
                    }

                    const float ts_val = __shfl_sync(0xffffffffu, cur_ts, 0, 4);
                    const nv_bfloat162 ts_bf2 =
                        __bfloat162bfloat162(__float2bfloat16_rn(ts_val));
                    const uint32_t ts_bf2_u32 =
                        *reinterpret_cast<const uint32_t*>(&ts_bf2);

                    uint32_t eff01, eff23, eff45, eff67;
                    fp4_s16x4_to_eff_bf16x2(cur_s16.x, ts_bf2_u32, eff01,
                                            eff23);
                    fp4_s16x4_to_eff_bf16x2(cur_s16.y, ts_bf2_u32, eff45,
                                            eff67);

                    uint32_t sc2[8];
                    CUTE_UNROLL
                    for (int src = 0; src < 4; ++src) {
                        const uint32_t e01 =
                            __shfl_sync(0xffffffffu, eff01, src, 4);
                        const uint32_t e23 =
                            __shfl_sync(0xffffffffu, eff23, src, 4);
                        const uint32_t e45 =
                            __shfl_sync(0xffffffffu, eff45, src, 4);
                        const uint32_t e67 =
                            __shfl_sync(0xffffffffu, eff67, src, 4);
                        const uint32_t p0 = (idx_in_group < 2) ? e01 : e23;
                        const uint32_t p1 = (idx_in_group < 2) ? e45 : e67;
                        sc2[src * 2 + 0] = __byte_perm(p0, p0, sel_mask);
                        sc2[src * 2 + 1] = __byte_perm(p1, p1, sel_mask);
                    }

                    const uint32_t kc_dst0 = kc_base + sts_off_0;
                    const uint32_t kc_dst1 = kc_base + sts_off_1;

                    if constexpr (kIsFp8Tma) {
                        // Keep SMEM write banks free for Warp 6's in-place k_z
                        // dequant before kWg2Sync; pre-convert cols 0..3.
                        uint32_t pre_lo[4][4];
                        uint32_t pre_hi[4][4];
                        CUTE_UNROLL
                        for (int col = 0; col < 4; ++col) {
                            dequant_fp4_8_to_u32x4(
                                raw_c[col].x, sc2[col], pre_lo[col][0],
                                pre_lo[col][1], pre_lo[col][2], pre_lo[col][3]);
                            dequant_fp4_8_to_u32x4(
                                raw_c[col].y, sc2[col], pre_hi[col][0],
                                pre_hi[col][1], pre_hi[col][2], pre_hi[col][3]);
                        }

                        NamedBar::arrive_and_wait(
                            KernelBase::ThreadsPerWarpGroup,
                            NamedBarIds::kWg2Sync);

                        CUTE_UNROLL
                        for (int col = 0; col < 4; ++col) {
                            fp4_smem_st_v4_u32(
                                kc_dst0 + col * (kBlockTopk * 128),
                                pre_lo[col][0], pre_lo[col][1], pre_lo[col][2],
                                pre_lo[col][3]);
                            fp4_smem_st_v4_u32(
                                kc_dst1 + col * (kBlockTopk * 128),
                                pre_hi[col][0], pre_hi[col][1], pre_hi[col][2],
                                pre_hi[col][3]);
                        }
                        CUTE_UNROLL
                        for (int col = 4; col < 8; ++col) {
                            dequant_and_store_16_fp4(
                                raw_c[col], sc2[col],
                                kc_dst0 + col * (kBlockTopk * 128),
                                kc_dst1 + col * (kBlockTopk * 128));
                        }
                    } else {
                        // Columns 4..7 occupy [16384, 32768), disjoint from
                        // raw_c [0, 9216); stream before sync.
                        CUTE_UNROLL
                        for (int col = 4; col < 8; ++col) {
                            dequant_and_store_16_fp4(
                                raw_c[col], sc2[col],
                                kc_dst0 + col * (kBlockTopk * 128),
                                kc_dst1 + col * (kBlockTopk * 128));
                        }

                        NamedBar::arrive_and_wait(
                            KernelBase::ThreadsPerWarpGroup,
                            NamedBarIds::kWg2Sync);

                        CUTE_UNROLL
                        for (int col = 0; col < 4; ++col) {
                            dequant_and_store_16_fp4(
                                raw_c[col], sc2[col],
                                kc_dst0 + col * (kBlockTopk * 128),
                                kc_dst1 + col * (kBlockTopk * 128));
                        }
                    }

                    cutlass::arch::fence_view_async_shared();
                    smem.bar_deq_ready[st].arrive();
                    cur_s16 = next_s16;
                    cur_ts = next_ts;
                    r.step();
                }
            });
    }
}

}  // namespace halops::mla::wide_sparse
