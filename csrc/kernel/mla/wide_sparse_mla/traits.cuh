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

#include <cstdint>
#include <cute/tensor.hpp>

#include "kernel/mla/mla_intrinsics.cuh"
#include "kernel/mla/wide_sparse_mla/config.cuh"

namespace halops::mla::wide_sparse {

template <int kNumTiles>
using SmemLayoutQTiles = decltype(cute::coalesce(
    cute::tile_to_shape(cute::UMMA::Layout_K_SW128_Atom<bf16>{},
                        cute::Shape<cute::Int<WideMlaDims::kHeads>,
                                    cute::Int<kNumTiles * 64>>{},
                        cute::Step<cute::_1, cute::_2>{}),
    cute::Shape<cute::_1, cute::_1>{}));

using SmemLayoutQRope = SmemLayoutQTiles<1>;

template <int kNumTiles>
using SmemLayoutKTiles = decltype(cute::coalesce(
    cute::tile_to_shape(cute::UMMA::Layout_K_SW128_Atom<bf16>{},
                        cute::Shape<cute::Int<WideMlaDims::kBlockTopk>,
                                    cute::Int<kNumTiles * 64>>{},
                        cute::Step<cute::_1, cute::_2>{}),
    cute::Shape<cute::_1, cute::_1>{}));

using SmemLayoutKRopePad = decltype(cute::coalesce(
    cute::tile_to_shape(
        cute::UMMA::Layout_K_SW128_Atom<bf16>{},
        cute::Shape<cute::Int<WideMlaDims::kBlockTopk * 2>, cute::Int<64>>{},
        cute::Step<cute::_1, cute::_2>{}),
    cute::Shape<cute::_1, cute::_1>{}));

template <int kNumTiles>
using SmemLayoutKTilesDualGemm = decltype(cute::coalesce(
    cute::tile_to_shape(cute::UMMA::Layout_K_SW128_Atom<bf16>{},
                        cute::Shape<cute::Int<WideMlaDims::kBlockTopk * 2>,
                                    cute::Int<kNumTiles * 64>>{},
                        cute::Step<cute::_1, cute::_2>{}),
    cute::Shape<cute::_1, cute::_1>{}));

template <int kNumTiles>
using SmemLayoutVTiles = decltype(cute::coalesce(
    cute::composition(
        SmemLayoutKTiles<kNumTiles>{},
        cute::Layout<
            cute::Shape<cute::Int<kNumTiles * 64>,
                        cute::Int<WideMlaDims::kBlockTopk>>,
            cute::Stride<cute::Int<WideMlaDims::kBlockTopk>, cute::_1>>{}),
    cute::Shape<cute::_1, cute::_1>{}));

using SmemLayoutS = decltype(cute::tile_to_shape(
    cute::UMMA::Layout_K_INTER_Atom<bf16>{},
    cute::Shape<cute::Int<WideMlaDims::kHeads>,
                cute::Int<WideMlaDims::kBlockTopk>>{},
    cute::Step<cute::_1, cute::_2>{}));

using SmemLayoutOBuf =
    decltype(cute::tile_to_shape(cute::UMMA::Layout_K_SW128_Atom<bf16>{},
                                 cute::Shape<cute::Int<WideMlaDims::kHeads>,
                                             cute::Int<WideMlaDims::kDimV>>{}));

using TiledMMA_QK_CZ = decltype(cute::make_tiled_mma(
    SM100_MMA_F16BF16_WS_TS_NOELECT<
        bf16, bf16, float, WideMlaDims::kHeads, WideMlaDims::kBlockTopk * 2,
        cute::UMMA::Major::K, cute::UMMA::Major::K>{}));

using TiledMMA_QK_Rope = decltype(cute::make_tiled_mma(
    SM100_MMA_F16BF16_WS_SS_NOELECT<
        bf16, bf16, float, WideMlaDims::kHeads, WideMlaDims::kBlockTopk * 2,
        cute::UMMA::Major::K, cute::UMMA::Major::K>{}));

using TiledMMA_PV_C = decltype(cute::make_tiled_mma(
    SM100_MMA_F16BF16_WS_SS_NOELECT<bf16, bf16, float, WideMlaDims::kHeads, 256,
                                    cute::UMMA::Major::K,
                                    cute::UMMA::Major::MN>{}));

using TiledMMA_PV_Z = decltype(cute::make_tiled_mma(
    SM100_MMA_F16BF16_WS_SS_NOELECT<bf16, bf16, float, WideMlaDims::kHeads, 128,
                                    cute::UMMA::Major::K,
                                    cute::UMMA::Major::MN>{}));

struct alignas(1024) WideKvStage {
    alignas(1024) bf16 k_c[WideMlaDims::kBlockTopk * WideMlaDims::kDimC];
    alignas(1024) bf16 k_z[WideMlaDims::kBlockTopk * WideMlaDims::kDimLowrank];
};

// Q/O occupy stages [2..3] so stages [0..1] overlap KV gather/dequant with Q/O.
template <int kNumBufs>
union WideQoKvUnion {
    static_assert(kNumBufs == 4, "WideQoKvUnion requires 4 KV stages");
    struct {
        alignas(1024) WideKvStage pad[2];
        alignas(1024) bf16 q_cz[WideMlaDims::kHeads * WideMlaDims::kDimV];
    } q_init;
    struct {
        alignas(1024) WideKvStage pad[2];
        alignas(1024) bf16 o_buf[WideMlaDims::kHeads * WideMlaDims::kDimV];
    } o_epi;
    struct {
        WideKvStage v[kNumBufs];
    } kv;
};

struct alignas(1024) DecodeSharedStorage {
    static constexpr int kNumBufs = DecodeConfig::kNumBufs;
    static constexpr int kNumIndexBufs = DecodeConfig::kNumIndexBufs;

    WideQoKvUnion<kNumBufs> u;

    alignas(1024) bf16 k_rope_pad[kNumBufs][WideMlaDims::kBlockTopk * 2 *
                                            WideMlaDims::kDimRope];

    alignas(1024) bf16 sQ_rope[WideMlaDims::kHeads * WideMlaDims::kDimRope];
    alignas(128) float p_exchange_buf[4][32 * (WideMlaDims::kBlockTopk / 2)];
    alignas(128) bf16 sS[2][WideMlaDims::kHeads * WideMlaDims::kBlockTopk];

    alignas(16) float rowwise_max_buf[KernelBase::ThreadsPerWarpGroup];
    alignas(16) float rowwise_li_buf[KernelBase::ThreadsPerWarpGroup];
    alignas(16) int tma_coord[kNumIndexBufs][WideMlaDims::kBlockTopk];
    alignas(16) uint32_t valid_mask[kNumIndexBufs];
    uint32_t tmem_start_addr;

    TransacBar bar_last_store_done;
    TransacBar bar_q_tma;
    TransacBar bar_q_utccp;

    TransacBar bar_coord_ready[kNumIndexBufs];
    TransacBar bar_coord_free[kNumIndexBufs];

    TransacBar bar_raw_ready[kNumBufs];
    TransacBar bar_z_raw_ready[kNumBufs];
    TransacBar bar_deq_ready[kNumBufs];
    TransacBar bar_zr_ready[kNumBufs];
    TransacBar bar_rope_free[kNumBufs];

    TransacBar bar_qk_done[kNumBufs];
    TransacBar bar_p_free;
    TransacBar bar_so_ready[2];
    TransacBar bar_s_free[2];
    TransacBar bar_sv_done[kNumBufs];
};

static_assert(sizeof(DecodeSharedStorage) <= Sm100::SmemPerCtaMax,
              "DecodeSharedStorage exceeds SM100 per-CTA capacity");

struct alignas(1024) DecodeFp4SharedStorage {
    static constexpr int kNumBufs = DecodeConfig::kNumBufs;
    static constexpr int kNumIndexBufs = DecodeConfig::kNumIndexBufs;

    WideQoKvUnion<kNumBufs> u;

    alignas(1024) bf16 k_rope_pad[kNumBufs][WideMlaDims::kBlockTopk * 2 *
                                            WideMlaDims::kDimRope];

    alignas(1024) bf16 sQ_rope[WideMlaDims::kHeads * WideMlaDims::kDimRope];
    alignas(128) float p_exchange_buf[4][32 * (WideMlaDims::kBlockTopk / 2)];
    alignas(128) bf16 sS[2][WideMlaDims::kHeads * WideMlaDims::kBlockTopk];

    alignas(16) float rowwise_max_buf[KernelBase::ThreadsPerWarpGroup];
    alignas(16) float rowwise_li_buf[KernelBase::ThreadsPerWarpGroup];
    alignas(16) int tma_coord[kNumIndexBufs][WideMlaDims::kBlockTopk];
    alignas(16) uint32_t valid_mask[kNumIndexBufs];
    uint32_t tmem_start_addr;

    TransacBar bar_last_store_done;
    TransacBar bar_q_tma;
    TransacBar bar_q_utccp;
    TransacBar bar_q_rope_rot;

    TransacBar bar_coord_ready[kNumIndexBufs];
    TransacBar bar_coord_free[kNumIndexBufs];

    TransacBar bar_raw_ready[kNumBufs];
    TransacBar bar_z_raw_ready[kNumBufs];
    TransacBar bar_deq_ready[kNumBufs];
    TransacBar bar_zr_ready[kNumBufs];
    TransacBar bar_rope_free[kNumBufs];

    TransacBar bar_qk_done[kNumBufs];
    TransacBar bar_p_free;
    TransacBar bar_so_ready[2];
    TransacBar bar_s_free[2];
    TransacBar bar_sv_done[kNumBufs];
};

static_assert(sizeof(DecodeFp4SharedStorage) <= Sm100::SmemPerCtaMax,
              "DecodeFp4SharedStorage exceeds SM100 per-CTA capacity");

struct alignas(1024) PrefillSharedStorage {
    static constexpr int kNumBufs = PrefillConfig::kNumBufs;
    static constexpr int kNumIndexBufs = PrefillConfig::kNumIndexBufs;

    WideQoKvUnion<kNumBufs> u;

    alignas(1024) bf16 k_rope_pad[kNumBufs][WideMlaDims::kBlockTopk * 2 *
                                            WideMlaDims::kDimRope];
    alignas(1024) bf16 sQ_rope[WideMlaDims::kHeads * WideMlaDims::kDimRope];
    alignas(128) float p_exchange_buf[4][32 * (WideMlaDims::kBlockTopk / 2)];
    alignas(128) bf16 sS[2][WideMlaDims::kHeads * WideMlaDims::kBlockTopk];

    alignas(16) float rowwise_max_buf[KernelBase::ThreadsPerWarpGroup];
    alignas(16) float rowwise_li_buf[KernelBase::ThreadsPerWarpGroup];
    alignas(16) int tma_coord[kNumIndexBufs][WideMlaDims::kBlockTopk];
    alignas(16) uint32_t valid_mask[kNumIndexBufs];
    alignas(16) uint32_t stage_vmask[kNumBufs];
    uint32_t tmem_start_addr;

    TransacBar bar_last_store_done;
    TransacBar bar_q_tma;
    TransacBar bar_q_utccp;

    TransacBar bar_coord_ready[kNumIndexBufs];
    TransacBar bar_coord_free[kNumIndexBufs];
    TransacBar bar_kc0_ready[kNumBufs];
    TransacBar bar_kc1_ready[kNumBufs];
    TransacBar bar_zr_ready[kNumBufs];
    TransacBar bar_rope_free[kNumBufs];

    TransacBar bar_qk_done[kNumBufs];
    TransacBar bar_p_free;
    TransacBar bar_so_ready[2];
    TransacBar bar_s_free[2];
    TransacBar bar_sv_z_done[kNumBufs];
    TransacBar bar_sv_done[kNumBufs];
};

static_assert(sizeof(PrefillSharedStorage) <= Sm100::SmemPerCtaMax,
              "PrefillSharedStorage exceeds SM100 per-CTA capacity");

}  // namespace halops::mla::wide_sparse
