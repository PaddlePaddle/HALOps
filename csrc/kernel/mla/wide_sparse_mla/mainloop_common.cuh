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

#include <cstdint>
#include <cute/tensor.hpp>

#include "kernel/mla/mla_intrinsics.cuh"
#include "kernel/mla/wide_sparse_mla/config.cuh"
#include "kernel/mla/wide_sparse_mla/params.cuh"
#include "kernel/mla/wide_sparse_mla/traits.cuh"

namespace halops::mla::wide_sparse {

CUTE_DEVICE void fp8x4_to_bf16x2x2_mul_u32(uint32_t packed, nv_bfloat162 scale2,
                                           uint32_t& out0, uint32_t& out1) {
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

// Zeroes the permanent upper 32 rows of each k_rope_pad stage once per CTA.
template <int kNumBufs>
CUTE_DEVICE void zero_k_rope_pad(
    bf16 k_rope_pad[kNumBufs]
                   [WideMlaDims::kBlockTopk * 2 * WideMlaDims::kDimRope],
    int tid) {
    if (tid < 256) {
        const uint4 zero4{0, 0, 0, 0};
        CUTE_UNROLL
        for (int s = 0; s < kNumBufs; ++s) {
            reinterpret_cast<uint4*>(k_rope_pad[s] +
                                     WideMlaDims::kBlockTopk *
                                         WideMlaDims::kDimRope)[tid] = zero4;
        }
    }
    cutlass::arch::fence_view_async_shared();
}

// Loads Q_cz (64x640) and Q_rope (64x64) via 3D TMA and copies Q_cz into TMEM.
template <class Smem, class Params>
CUTE_DEVICE void load_q_to_tmem(const Params& params, Smem& smem,
                                cute::UMMA::SmemDescriptor sQ_cz_desc,
                                const TokJob& job) {
    smem.bar_last_store_done.wait(job.tok_phase);

    smem.bar_q_tma.arrive_and_expect_tx(WideMlaDims::kHeads *
                                        WideMlaDims::kDimQk * sizeof(bf16));
    CUTE_UNROLL
    for (int t = 0; t < 10; ++t) {
        cute::SM90_TMA_LOAD_3D::copy(
            &params.tmap_q_cz, reinterpret_cast<uint64_t*>(&smem.bar_q_tma),
            static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_FIRST),
            smem.u.q_init.q_cz + t * WideMlaDims::kHeads * 64, t * 64, 0,
            job.tok);
    }
    cute::SM90_TMA_LOAD_3D::copy(
        &params.tmap_q_rope, reinterpret_cast<uint64_t*>(&smem.bar_q_tma),
        static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_FIRST),
        smem.sQ_rope, 0, 0, job.tok);

    smem.bar_q_tma.wait(job.tok_phase);
    tcgen05_after_thread_sync();

    CUTE_UNROLL
    for (int tile_idx = 0; tile_idx < 5; ++tile_idx) {
        CUTE_UNROLL
        for (int sub = 0; sub < 4; ++sub) {
            cute::SM100_UTCCP_128dp256bit_1cta::copy(
                sQ_cz_desc +
                    (tile_idx * (WideMlaDims::kHeads * 128) + sub * 16) * 2 /
                        16,
                TmemCols::kQC + tile_idx * 32 + sub * 8);
        }
    }
    umma_arrive_noelect(smem.bar_q_utccp);
    smem.bar_q_utccp.wait(job.tok_phase);
    tcgen05_after_thread_sync();
}

// Issues QK_rope (SS, overwrite P) + QK_z (TS, accumulate into P).
template <class Smem, class TensorQRope, class TensorQZ, class TensorP>
CUTE_DEVICE void issue_qk_rope_and_z(Smem& smem, int st, bool bp,
                                     TiledMMA_QK_Rope& mma_qk_rope,
                                     TiledMMA_QK_CZ& mma_qk_cz,
                                     TensorQRope& sQ_rope, TensorQZ& tQ_z,
                                     TensorP& tP) {
    smem.bar_zr_ready[st].wait(bp);
    tcgen05_after_thread_sync();
    auto sK_rp = cute::make_tensor(cute::make_smem_ptr(smem.k_rope_pad[st]),
                                   SmemLayoutKRopePad{});
    auto sK_z = cute::make_tensor(cute::make_smem_ptr(smem.u.kv.v[st].k_z),
                                  SmemLayoutKTilesDualGemm<1>{});
    umma_ss(mma_qk_rope, sQ_rope, sK_rp, tP, true);
    umma_arrive_noelect(smem.bar_rope_free[st]);
    umma_ts(mma_qk_cz, tQ_z, sK_z, tP, false);
}

// Issues PV_c (64x512) and PV_z (64x128) UMMAs for stage st.
template <bool kZFirst = false, class Smem, class TensorS, class TensorOC,
          class TensorOZ>
CUTE_DEVICE void issue_pv_stage(Smem& smem, int st, bool init_acc,
                                TiledMMA_PV_C& mma_pv_c,
                                TiledMMA_PV_Z& mma_pv_z, TensorS& sS_t,
                                TensorOC& tO_c, TensorOZ& tO_z,
                                TransacBar& bar_s_free) {
    auto sV_c = cute::make_tensor(cute::make_smem_ptr(smem.u.kv.v[st].k_c),
                                  SmemLayoutVTiles<8>{});
    auto sV_z = cute::make_tensor(cute::make_smem_ptr(smem.u.kv.v[st].k_z),
                                  SmemLayoutVTiles<2>{});
    if constexpr (kZFirst) {
        umma_ss(mma_pv_z, sS_t, sV_z, tO_z, init_acc);
        umma_arrive_noelect(smem.bar_sv_z_done[st]);
        umma_ss(mma_pv_c, sS_t, sV_c, tO_c, init_acc);
    } else {
        umma_ss(mma_pv_c, sS_t, sV_c, tO_c, init_acc);
        umma_ss(mma_pv_z, sS_t, sV_z, tO_z, init_acc);
    }
    umma_arrive_noelect(smem.bar_sv_done[st]);
    umma_arrive_noelect(bar_s_free);
}

}  // namespace halops::mla::wide_sparse
