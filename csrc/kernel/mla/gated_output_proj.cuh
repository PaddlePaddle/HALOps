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
#include <cuda_runtime.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/numeric_types.h>

#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm100_tma.hpp>
#include <cute/arch/copy_sm90.hpp>
#include <cute/arch/tmem_allocator_sm100.hpp>
#include <cute/tensor.hpp>

#include "common/activation.cuh"
#include "common/mx_quant.cuh"
#include "common/pdl.cuh"
#include "common/ptx.cuh"
#include "kernel/gemm/gemm_utils.h"
#include "kernel/gemm/kernel_traits.cuh"
#include "kernel/gemm/mainloop_fwd.cuh"
#include "kernel/mla/mla_intrinsics.cuh"

namespace halops::gated_proj {

inline constexpr int kMaxTokens = 512;
inline constexpr int kMaxFlags = 64;
inline constexpr int kEpiWgBarBase = 2;
inline constexpr int kEpiAllBar = 4;

CUTE_DEVICE void st_global_u32_na(void* ptr, uint32_t v) {
    asm volatile("st.global.L1::no_allocate.u32 [%0], %1;" ::"l"(ptr), "r"(v)
                 : "memory");
}

CUTE_DEVICE void st_global_u16_na(void* ptr, uint16_t v) {
    asm volatile("st.global.L1::no_allocate.u16 [%0], %1;" ::"l"(ptr), "h"(v)
                 : "memory");
}

template <class T>
CUTE_DEVICE void st_sf_na(void* ptr, T v) {
    if constexpr (sizeof(T) == 4) {
        st_global_u32_na(ptr, static_cast<uint32_t>(v));
    } else {
        st_global_u16_na(ptr, static_cast<uint16_t>(v));
    }
}

CUTE_DEVICE void poll_backoff() {
    asm volatile("nanosleep.u32 16;" ::: "memory");
}

CUTE_DEVICE void gmem_st_one_release(int* ptr) {
    asm volatile("st.release.gpu.global.s32 [%0], 1;" ::"l"(ptr) : "memory");
}

CUTE_DEVICE void gmem_red_or_release(int* ptr, uint32_t mask) {
    asm volatile("red.release.gpu.global.or.b32 [%0], %1;" ::"l"(ptr), "r"(mask)
                 : "memory");
}

CUTE_DEVICE uint32_t gate_sigmoid_bf16x2(uint32_t g) {
    const float2 f =
        __bfloat1622float2(reinterpret_cast<const __nv_bfloat162&>(g));
    const __nv_bfloat162 s =
        __floats2bfloat162_rn(halops::sigmoid(f.x), halops::sigmoid(f.y));
    return reinterpret_cast<const uint32_t&>(s);
}

// GemmKernelTraits wrapper with configurable cluster shape and stage count.
template <int BM_, int BN_, int BK_, int ClusterM_, int ClusterN_, bool SwapAB_,
          int Stages_ = 1>
struct StageGemmCfg : GemmKernelConfig {
    static constexpr int KBlockM = BM_;
    static constexpr int KBlockN = BN_;
    static constexpr int KBlockK = BK_;
    static constexpr bool IsPairUmma = (ClusterM_ == 2);
    static constexpr int KClusterM = ClusterM_;
    static constexpr int KClusterN = ClusterN_;
    static constexpr int KPrologueStages = Stages_;
    static constexpr int KEpilogueStages = 1;
    static constexpr int KBiasStages = 1;
    static constexpr int KTmemOverlapCols = 0;
    static constexpr bool UseTileSwizzle = false;
    static constexpr KernelMode KernelType = KernelMode::Dense;
    static constexpr bool AddBias = false;
    static constexpr bool SwapAB = SwapAB_;
    static constexpr bool KIsFP4 = false;
    static constexpr bool KIsBF16 = false;
    static constexpr bool HasAlpha = false;
    static constexpr int KSfVecSize = 16;
    static constexpr bool KSwapSfbRun = false;
};

template <int BM, int BN, int BK, int ClusterM, int ClusterN, bool SwapAB,
          int Stages = 1>
using StageTraits = GemmKernelTraits<
    cutlass::float_e4m3_t, cutlass::float_e4m3_t, cutlass::bfloat16_t,
    cutlass::bfloat16_t, cutlass::float_ue8m0_t, float,
    StageGemmCfg<BM, BN, BK, ClusterM, ClusterN, SwapAB, Stages>>;

template <int ClusterM>
CUTE_DEVICE void umma_arrive_mask(uint64_t* bar, uint16_t mask) {
    if constexpr (ClusterM == 2) {
        cutlass::arch::umma_arrive_multicast_2x1SM(bar, mask);
    } else {
        cutlass::arch::umma_arrive(bar);
    }
}

template <class UtccpOp, class SmemSf, class TmemSf>
CUTE_DEVICE auto make_sf_copy(const SmemSf& smem_sf, const TmemSf& tmem_sf) {
    auto src =
        cute::make_tensor(smem_sf.data(), cute::filter_zeros(smem_sf.layout()));
    auto dst =
        cute::make_tensor(tmem_sf.data(), cute::filter_zeros(tmem_sf.layout()));
    auto copy = cute::make_utccp_copy(UtccpOp{}, dst);
    auto thr = copy.get_slice(0);
    return cute::make_tuple(
        copy, cute::get_utccp_smem_desc_tensor<UtccpOp>(thr.partition_S(src)),
        thr.partition_D(dst));
}

template <class SfCopy>
CUTE_DEVICE void copy_sf_stage(const SfCopy& sf, int stage) {
    cute::copy(cute::get<0>(sf),
               cute::get<1>(sf)(cute::_, cute::_, cute::_, cute::_, stage),
               cute::get<2>(sf)(cute::_, cute::_, cute::_, cute::_));
}

template <class UtccpOp, class SmemSfLayout, class TmemSf>
CUTE_DEVICE void copy_sf_stage_to_tmem(uint8_t* smem_stage_ptr,
                                       const TmemSf& tmem_sf) {
    auto smem_sf = cute::make_tensor(
        cute::make_smem_ptr(
            reinterpret_cast<cutlass::float_ue8m0_t*>(smem_stage_ptr)),
        SmemSfLayout{});
    auto src =
        cute::make_tensor(smem_sf.data(), cute::filter_zeros(smem_sf.layout()));
    auto dst =
        cute::make_tensor(tmem_sf.data(), cute::filter_zeros(tmem_sf.layout()));
    auto copy = cute::make_utccp_copy(UtccpOp{}, dst);
    auto thr = copy.get_slice(0);
    auto s_desc =
        cute::get_utccp_smem_desc_tensor<UtccpOp>(thr.partition_S(src));
    auto d_part = thr.partition_D(dst);
    cute::copy(copy, s_desc(cute::_, cute::_, cute::_, cute::_, cute::_0{}),
               d_part(cute::_, cute::_, cute::_, cute::_));
}

// =====================================================================
// Non-SwapAB persistent kernel with decoupled A/B rings, optional 2xN
// cluster activation multicast, and optional NarrowA 2D TMA loads:
// - Regime C (257..512): 256x256 -> 256x128, 2x2 cluster, 7A/6Ba/12Bb
// - Regime B (129..256): 256x128 -> 256x64,  2x2 cluster, 9A/8Ba/16Bb
// - Regime A (1..128):   128x64  -> 128x64,  1x1 cluster, 9A/9Ba/9Bb, NarrowA
// =====================================================================

template <int BM_, int BN_a_, int BN_b_, int BK_, int ClusterM_, int ClusterN_,
          int StagesA_, int StagesB_a_, int StagesB_b_, int EpiWgs_,
          bool HalfM_ = false>
struct NonSwapSpec {
    static constexpr int BM = BM_;
    static constexpr int BN_a = BN_a_;
    static constexpr int BN_b = BN_b_;
    static constexpr int BK = BK_;
    static constexpr int ClusterM = ClusterM_;
    static constexpr int ClusterN = ClusterN_;
    static constexpr int kClusterSize = ClusterM_ * ClusterN_;
    static constexpr int StagesA = StagesA_;
    static constexpr int StagesB_a = StagesB_a_;
    static constexpr int StagesB_b = StagesB_b_;
    static constexpr int kBStageRatio = StagesB_b_ / StagesB_a_;
    static constexpr int EpiWgs = EpiWgs_;
    static constexpr bool kHalfM = HalfM_;
    static constexpr int kNumThreads = (EpiWgs * 4 + 4) * 32;
    static constexpr int kMmaWarp = EpiWgs * 4;
    static constexpr int kTmaActWarp = kMmaWarp + 1;
    static constexpr int kTmaWeightWarp = kMmaWarp + 2;
    static constexpr int kEpiColsA = BN_a / EpiWgs;
    static constexpr int kEpiColsB = BN_b / EpiWgs;
    static constexpr int kQuantGroupsA = kEpiColsA / mxfp8::kGroup;
    static constexpr int kOutUnitsB = kEpiColsB / 32;
    static constexpr int kSubKTilesPerFlag = (BN_a >= BK) ? (BN_a / BK) : 1;
    static constexpr int kTilesAPerFlag = (BK > BN_a) ? (BK / BN_a) : 1;
    static constexpr uint16_t kAllClusterMask =
        static_cast<uint16_t>((1u << kClusterSize) - 1u);

    static_assert(BM / ClusterM == 128, "each CTA owns 128 token rows");
    static_assert(StagesB_b == kBStageRatio * StagesB_a &&
                      (kBStageRatio == 1 || kBStageRatio == 2),
                  "B ring handoff ratio must be 1 or 2");
    static_assert(!kHalfM || (ClusterM == 2 && ClusterN == 1),
                  "HalfM narrow-A runs on 2x1 pair clusters");
    static_assert(kEpiColsA == 128 || kEpiColsA == 64,
                  "epilogue WG must own 64 or 128 wo_a columns");
    static_assert(kEpiColsB == 64 || kEpiColsB == 32,
                  "epilogue WG must own 32 or 64 wo_b columns");

    using TrA_A = StageTraits<BM, BN_a, BK, ClusterM, ClusterN, false, StagesA>;
    using TrA_B =
        StageTraits<BM, BN_a, BK, ClusterM, ClusterN, false, StagesB_a>;
    using TrA_SFB_2x =
        StageTraits<BM, BN_a, BK, ClusterM, ClusterN, false, StagesB_b>;
    using TrB_A = StageTraits<BM, BN_b, BK, ClusterM, ClusterN, false, StagesA>;
    using TrB_B =
        StageTraits<BM, BN_b, BK, ClusterM, ClusterN, false, StagesB_b>;
    using MLA = CollectiveMainloop<TrA_B>;
    using MLB = CollectiveMainloop<TrB_B>;
    using CacheHint =
        cute::conditional_t<ClusterM_ == 2, cute::TMA::CacheHintSm100,
                            cute::TMA::CacheHintSm90>;

    static constexpr int kStageBytesA =
        int(cute::cosize_v<typename StageTraits<
                BM, BN_a, BK, ClusterM, ClusterN, false, 1>::SmemLayoutA>) *
        int(sizeof(cutlass::float_e4m3_t));
    static constexpr int kStageBytesB_a =
        int(cute::cosize_v<typename StageTraits<
                BM, BN_a, BK, ClusterM, ClusterN, false, 1>::SmemLayoutB>) *
        int(sizeof(cutlass::float_e4m3_t));
    static constexpr int kStageBytesB_b =
        int(cute::cosize_v<typename StageTraits<
                BM, BN_b, BK, ClusterM, ClusterN, false, 1>::SmemLayoutB>) *
        int(sizeof(cutlass::float_e4m3_t));
    static constexpr int kStageBytesSFA =
        int(cute::cosize_v<typename StageTraits<
                BM, BN_a, BK, ClusterM, ClusterN, false, 1>::SmemLayoutSFA>) *
        int(sizeof(cutlass::float_ue8m0_t));
    static constexpr int kStageBytesSFB_a =
        int(cute::cosize_v<typename StageTraits<
                BM, BN_a, BK, ClusterM, ClusterN, false, 1>::SmemLayoutSFB>) *
        int(sizeof(cutlass::float_ue8m0_t));
    static constexpr int kStageBytesSFB_b =
        int(cute::cosize_v<typename StageTraits<
                BM, BN_b, BK, ClusterM, ClusterN, false, 1>::SmemLayoutSFB>) *
        int(sizeof(cutlass::float_ue8m0_t));

    static_assert(StagesB_a * kStageBytesB_a == StagesB_b * kStageBytesB_b,
                  "wo_a and wo_b B rings must share identical capacity");
    static constexpr bool kSfbAStride2 =
        (kBStageRatio == 2 && kStageBytesSFB_a == kStageBytesSFB_b);

    using SmemLayoutSFB_A =
        cute::conditional_t<kSfbAStride2, typename TrA_SFB_2x::SmemLayoutSFB,
                            typename TrA_B::SmemLayoutSFB>;

    static constexpr uint32_t kTxActA =
        MLA::TmaTransactionBytesA + MLA::TmaTransactionBytesSFA;
    static constexpr uint32_t kTxActB =
        MLB::TmaTransactionBytesA + MLB::TmaTransactionBytesSFA;
    static constexpr uint32_t kTxWeightA =
        MLA::TmaTransactionBytesB + MLA::TmaTransactionBytesSFB;
    static constexpr uint32_t kTxWeightB =
        MLB::TmaTransactionBytesB + MLB::TmaTransactionBytesSFB;

    static constexpr int kRawTmemCols = BN_a + BN_b + 32;
    static constexpr int kTmemCols =
        (kRawTmemCols <= 128) ? 128 : ((kRawTmemCols <= 256) ? 256 : 512);

    struct Smem {
        alignas(1024) uint8_t A[StagesA * kStageBytesA];
        alignas(1024) uint8_t B[StagesB_b * kStageBytesB_b];
        alignas(128) uint8_t SFA[StagesA * kStageBytesSFA];
        alignas(128) uint8_t SFB[StagesB_b * kStageBytesSFB_b];
        alignas(8) uint64_t tma_a[StagesA];
        alignas(8) uint64_t free_a[StagesA];
        alignas(8) uint64_t tma_b_a[StagesB_a];
        alignas(8) uint64_t free_b_a[StagesB_a];
        alignas(8) uint64_t tma_b_b[StagesB_b];
        alignas(8) uint64_t free_b_b[StagesB_b];
        alignas(8) uint64_t acc_a_full;
        alignas(8) uint64_t acc_b_full;
        uint32_t tmem;
    };
    static_assert(sizeof(Smem) <= cutlass::arch::sm100_smem_capacity_bytes,
                  "NonSwap Smem exceeds target device capacity");

    struct Params {
        typename MLA::Params wo_a;
        typename MLB::Params wo_b;
        cute::TmaDescriptor a_a_run_desc;
        cute::TmaDescriptor a_b_run_desc;
        cute::TmaDescriptor sfa_a_run_desc;
        cute::TmaDescriptor sfa_b_run_desc;
        uint32_t tx_act_a;
        uint32_t tx_act_b;
        const __nv_bfloat16* gate;
        int64_t gate_ld;
        uint8_t* olora_fp8;
        uint8_t* olora_sf;
        __nv_bfloat16* out;
        const uint8_t* wo_b_raw;
        int* flags;
        int num_tokens;
        int t_sf;
        int m_tiles;
        int groups;
        int rank_r;
        int olora;
        int hidden;
        int k_a;
        int k_b;
        int tiles_a_per_group;
        int tiles_a_per_m;
        int flags_per_m;
        int tiles_b_per_m;
        int num_tiles_a;
        int num_tiles_b;
        bool use_pdl;
        bool olora_v8_aligned;
        bool out_v8_aligned;
    };
};

template <class Tr, class SmemLayoutA, class SmemLayoutSFA, class MP>
CUTE_DEVICE auto nonswap_act_parts(const MP& mp, uint8_t* smem_a,
                                   uint8_t* smem_sfa, int cta_rank, int cta_v) {
    auto cluster_layout_vmnk =
        cute::tiled_divide(cute::make_layout(typename Tr::ClusterShape_MNK{}),
                           cute::make_tile(typename Tr::TiledMma::AtomThrID{}));
    auto cta_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank);
    const uint16_t mask_a =
        cute::create_tma_multicast_mask<2>(cluster_layout_vmnk, cta_coord_vmnk);

    auto mA = mp.tma_load_A.get_tma_tensor(mp.layout_A.shape());
    auto gA = cute::local_tile(mA, typename Tr::TileShape{},
                               cute::make_coord(cute::_, cute::_, cute::_),
                               cute::Step<cute::_1, cute::X, cute::_1>{});
    auto cta_sA = cute::make_tensor(
        cute::make_smem_ptr(reinterpret_cast<cutlass::float_e4m3_t*>(smem_a)),
        SmemLayoutA{});
    auto cta_mma = typename Tr::TiledMma{}.get_slice(cta_v);
    auto [tma_gA, tma_sA] = cute::tma_partition(
        mp.tma_load_A, cute::get<2>(cta_coord_vmnk),
        cute::make_layout(cute::size<2>(cluster_layout_vmnk)),
        cute::group_modes<0, 3>(cta_sA),
        cute::group_modes<0, 3>(cta_mma.partition_A(gA)));

    auto mSFA = mp.tma_load_SFA.get_tma_tensor(mp.layout_SFA.shape());
    auto gSFA = cute::local_tile(mSFA, typename Tr::SFTileShape{},
                                 cute::make_coord(cute::_, cute::_, cute::_),
                                 cute::Step<cute::_1, cute::X, cute::_1>{});
    auto cta_sSFA = cute::make_tensor(
        cute::make_smem_ptr(
            reinterpret_cast<cutlass::float_ue8m0_t*>(smem_sfa)),
        SmemLayoutSFA{});
    auto cta_mma_sfa = typename Tr::TiledMmaForSF{}.get_slice(cta_v);
    auto [tma_gSFA, tma_sSFA] = cute::tma_partition(
        mp.tma_load_SFA, cute::get<2>(cta_coord_vmnk),
        cute::make_layout(cute::size<2>(cluster_layout_vmnk)),
        cute::group_modes<0, 3>(cta_sSFA),
        cute::group_modes<0, 3>(cta_mma_sfa.partition_A(gSFA)));

    return cute::make_tuple(tma_gA, tma_sA, tma_gSFA, tma_sSFA, mask_a);
}

template <class Tr, class ML, class SmemLayoutB, class SmemLayoutSFB, class MP>
CUTE_DEVICE auto nonswap_weight_parts(const MP& mp, uint8_t* smem_b,
                                      uint8_t* smem_sfb, int cta_rank,
                                      int cta_v) {
    auto cluster_layout_vmnk =
        cute::tiled_divide(cute::make_layout(typename Tr::ClusterShape_MNK{}),
                           cute::make_tile(typename Tr::TiledMma::AtomThrID{}));
    auto cta_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank);
    auto cluster_layout_sfb_vmnk = cute::tiled_divide(
        cute::make_layout(typename ML::ClusterShapeSfb{}),
        cute::make_tile(typename Tr::TiledMma_SF::AtomThrID{}));
    auto cta_coord_sfb_vmnk = cluster_layout_sfb_vmnk.get_flat_coord(cta_rank);
    const uint16_t mask_b =
        cute::create_tma_multicast_mask<1>(cluster_layout_vmnk, cta_coord_vmnk);
    const uint16_t mask_sfb = cute::create_tma_multicast_mask<1>(
        cluster_layout_sfb_vmnk, cta_coord_sfb_vmnk);

    auto mB = mp.tma_load_B.get_tma_tensor(mp.layout_B.shape());
    auto gB = cute::local_tile(mB, typename Tr::TileShape{},
                               cute::make_coord(cute::_, cute::_, cute::_),
                               cute::Step<cute::X, cute::_1, cute::_1>{});
    auto cta_sB = cute::make_tensor(
        cute::make_smem_ptr(reinterpret_cast<cutlass::float_e4m3_t*>(smem_b)),
        SmemLayoutB{});
    auto cta_mma = typename Tr::TiledMma{}.get_slice(cta_v);
    auto [tma_gB, tma_sB] = cute::tma_partition(
        mp.tma_load_B, cute::get<1>(cta_coord_vmnk),
        cute::make_layout(cute::size<1>(cluster_layout_vmnk)),
        cute::group_modes<0, 3>(cta_sB),
        cute::group_modes<0, 3>(cta_mma.partition_B(gB)));

    auto mSFB = [&]() {
        if constexpr (Tr::IsCtaN64) {
            auto mSFB_tmp =
                mp.tma_load_SFB.get_tma_tensor(mp.layout_SFB.shape());
            auto new_shape = cute::make_shape(
                cute::make_shape(cute::shape<0, 0>(mSFB_tmp),
                                 cute::make_shape(cute::Int<ML::VSPerCtaN>{},
                                                  cute::shape<0, 1>(mSFB_tmp))),
                cute::shape<1>(mSFB_tmp), cute::shape<2>(mSFB_tmp));
            auto new_stride = cute::make_stride(
                cute::make_stride(
                    cute::stride<0, 0>(mSFB_tmp),
                    cute::make_stride(cute::_0{},
                                      cute::stride<0, 1>(mSFB_tmp))),
                cute::stride<1>(mSFB_tmp), cute::stride<2>(mSFB_tmp));
            return cute::make_tensor(mSFB_tmp.data(),
                                     cute::make_layout(new_shape, new_stride));
        } else {
            return mp.tma_load_SFB.get_tma_tensor(mp.layout_SFB.shape());
        }
    }();
    auto gSFB = cute::local_tile(mSFB, typename Tr::TileShape_SF{},
                                 cute::make_coord(cute::_, cute::_, cute::_),
                                 cute::Step<cute::X, cute::_1, cute::_1>{});
    auto cta_sSFB = cute::make_tensor(
        cute::make_smem_ptr(
            reinterpret_cast<cutlass::float_ue8m0_t*>(smem_sfb)),
        SmemLayoutSFB{});
    auto cta_mma_sfb = typename Tr::TiledMma_SF{}.get_slice(
        cta_rank % cute::size(typename Tr::TiledMma_SF::AtomThrID{}));
    auto [tma_gSFB, tma_sSFB] = cute::tma_partition(
        mp.tma_load_SFB, cute::get<1>(cta_coord_sfb_vmnk),
        cute::make_layout(cute::size<1>(cluster_layout_sfb_vmnk)),
        cute::group_modes<0, 3>(cta_sSFB),
        cute::group_modes<0, 3>(cta_mma_sfb.partition_B(gSFB)));
    return cute::make_tuple(tma_gB, tma_sB, tma_gSFB, tma_sSFB, mask_b,
                            mask_sfb);
}

template <class Spec>
__global__ void __launch_bounds__(Spec::kNumThreads, 1)
    persistent_nonswap_kernel(
        __grid_constant__ const typename Spec::Params params) {
    using TrA_A = typename Spec::TrA_A;
    using TrA_B = typename Spec::TrA_B;
    using TrB_A = typename Spec::TrB_A;
    using TrB_B = typename Spec::TrB_B;
    using MLA = typename Spec::MLA;
    using MLB = typename Spec::MLB;
    using Smem = typename Spec::Smem;
    using Hint = typename Spec::CacheHint;
    using TmemAlloc =
        cute::conditional_t<Spec::ClusterM == 2, cute::TMEM::Allocator2Sm,
                            cute::TMEM::Allocator1Sm>;

    extern __shared__ __align__(1024) char smem_raw[];
    auto& smem = *reinterpret_cast<Smem*>(smem_raw);

    const int warp = cutlass::canonical_warp_idx_sync();
    const int lane = cutlass::canonical_lane_idx();
    const bool elected = cute::elect_one_sync();
    const int cta_rank = (Spec::kClusterSize > 1)
                             ? static_cast<int>(cute::block_rank_in_cluster())
                             : 0;
    const int cta_v = cta_rank % Spec::ClusterM;
    const int cta_n = cta_rank / Spec::ClusterM;
    const bool is_leader = (cta_v == 0);
    const uint16_t pair_mask =
        (Spec::ClusterM == 2)
            ? static_cast<uint16_t>(0x3u << (cta_n * Spec::ClusterM))
            : uint16_t{1u};

    const int cluster_id = (Spec::kClusterSize > 1)
                               ? static_cast<int>(cute::cluster_id_in_grid().y)
                               : static_cast<int>(blockIdx.x);

    // M-fast across clusters (adjacent clusters share weights in L2), N across
    // cta_n within each cluster (all ClusterN pairs share activations via TMA
    // multicast).
    const int m_idx_a = cluster_id % params.m_tiles;
    const int tile_a = (cluster_id / params.m_tiles) * Spec::ClusterN + cta_n;
    const int group_a = tile_a / params.tiles_a_per_group;
    const int n_local_a = tile_a % params.tiles_a_per_group;

    const int m_idx_b = cluster_id % params.m_tiles;
    const int n_idx_b = (cluster_id / params.m_tiles) * Spec::ClusterN + cta_n;

    const bool has_a = tile_a < params.tiles_a_per_m;
    const bool has_b = n_idx_b < params.tiles_b_per_m;

    if (warp == 0) {
        if (elected) {
            CUTLASS_PRAGMA_UNROLL
            for (int s = 0; s < Spec::StagesA; ++s) {
                cutlass::arch::ClusterTransactionBarrier::init(&smem.tma_a[s],
                                                               1);
                cutlass::arch::ClusterBarrier::init(&smem.free_a[s],
                                                    Spec::ClusterN);
            }
            CUTLASS_PRAGMA_UNROLL
            for (int s = 0; s < Spec::StagesB_a; ++s) {
                cutlass::arch::ClusterTransactionBarrier::init(&smem.tma_b_a[s],
                                                               1);
                cutlass::arch::ClusterBarrier::init(&smem.free_b_a[s], 1);
            }
            CUTLASS_PRAGMA_UNROLL
            for (int s = 0; s < Spec::StagesB_b; ++s) {
                cutlass::arch::ClusterTransactionBarrier::init(&smem.tma_b_b[s],
                                                               1);
                cutlass::arch::ClusterBarrier::init(&smem.free_b_b[s], 1);
            }
            cutlass::arch::ClusterBarrier::init(&smem.acc_a_full, 1);
            cutlass::arch::ClusterBarrier::init(&smem.acc_b_full, 1);
            cutlass::arch::fence_barrier_init();
        }
        __syncwarp();
        TmemAlloc().allocate(Spec::kTmemCols, &smem.tmem);
    }

    if (warp == Spec::kTmaWeightWarp && elected) {
        cute::prefetch_tma_descriptor(
            params.wo_a.tma_load_B.get_tma_descriptor());
        cute::prefetch_tma_descriptor(
            params.wo_a.tma_load_SFB.get_tma_descriptor());
        cute::prefetch_tma_descriptor(
            params.wo_b.tma_load_B.get_tma_descriptor());
        cute::prefetch_tma_descriptor(
            params.wo_b.tma_load_SFB.get_tma_descriptor());
    }
    if (warp == Spec::kTmaActWarp && elected) {
        if constexpr (Spec::kHalfM) {
            if (is_leader) {
                cute::prefetch_tma_descriptor(&params.a_a_run_desc);
                cute::prefetch_tma_descriptor(&params.a_b_run_desc);
                cute::prefetch_tma_descriptor(&params.sfa_a_run_desc);
                cute::prefetch_tma_descriptor(&params.sfa_b_run_desc);
            }
        } else {
            cute::prefetch_tma_descriptor(
                params.wo_a.tma_load_A.get_tma_descriptor());
            cute::prefetch_tma_descriptor(
                params.wo_b.tma_load_A.get_tma_descriptor());
            cute::prefetch_tma_descriptor(
                params.wo_a.tma_load_SFA.get_tma_descriptor());
            cute::prefetch_tma_descriptor(
                params.wo_b.tma_load_SFA.get_tma_descriptor());
        }
    }

    if constexpr (Spec::kClusterSize > 1) {
        cute::cluster_sync();
    } else {
        __syncthreads();
    }

    if (warp == Spec::kTmaWeightWarp) {
        if constexpr (Spec::EpiWgs == 2) {
            cutlass::arch::warpgroup_reg_dealloc<88>();
        }
        // Only RegimeC (BN_a==256, T>256) streams 69 MB weights with
        // EVICT_FIRST to protect L2-hot xq/olora/gate; RegimeA/B reuse weights
        // from L2.
        const auto w_hint =
            (Spec::BN_a == 256) ? Hint::EVICT_FIRST : Hint::EVICT_NORMAL;
        int s_ba = 0;
        uint32_t p_ba = 0u;
        bool wrap_ba = false;

        if (has_a) {
            auto parts_a =
                nonswap_weight_parts<TrA_B, MLA, typename TrA_B::SmemLayoutB,
                                     typename Spec::SmemLayoutSFB_A>(
                    params.wo_a, smem.B, smem.SFB, cta_rank, cta_v);
            const uint16_t mask_b = cute::get<4>(parts_a);
            const uint16_t mask_sfb = cute::get<5>(parts_a);
#pragma unroll 1
            for (int k = 0; k < params.k_a; ++k) {
                if (wrap_ba) {
                    cutlass::arch::ClusterBarrier::wait(&smem.free_b_a[s_ba],
                                                        p_ba ^ 1u);
                }
                if (elected) {
                    if (is_leader) {
                        cutlass::arch::ClusterTransactionBarrier::
                            arrive_and_expect_tx(&smem.tma_b_a[s_ba],
                                                 Spec::kTxWeightA);
                    }
                    cute::copy(
                        params.wo_a.tma_load_B.with(smem.tma_b_a[s_ba], mask_b,
                                                    w_hint),
                        cute::get<0>(parts_a)(cute::_, n_local_a, k, group_a),
                        cute::get<1>(parts_a)(cute::_, (cute::_0{}, s_ba)));
                    const int sfb_slot = Spec::kSfbAStride2 ? (2 * s_ba) : s_ba;
                    cute::copy(
                        params.wo_a.tma_load_SFB.with(smem.tma_b_a[s_ba],
                                                      mask_sfb, w_hint),
                        cute::get<2>(parts_a)(cute::_, n_local_a, k, group_a),
                        cute::get<3>(parts_a)(cute::_, (cute::_0{}, sfb_slot)));
                }
                if (++s_ba == Spec::StagesB_a) {
                    s_ba = 0;
                    p_ba ^= 1u;
                    wrap_ba = true;
                }
            }
        }
        if (params.use_pdl) {
            pdl_trigger();
        }
        if (has_b) {
            auto parts_b =
                nonswap_weight_parts<TrB_B, MLB, typename TrB_B::SmemLayoutB,
                                     typename TrB_B::SmemLayoutSFB>(
                    params.wo_b, smem.B, smem.SFB, cta_rank, cta_v);
            const uint16_t mask_b = cute::get<4>(parts_b);
            const uint16_t mask_sfb = cute::get<5>(parts_b);
            const int phys_off = has_a ? (Spec::kBStageRatio * s_ba) : 0;
            int s_bb = 0;
            int phys_bb = phys_off;
            uint32_t p_bb = 0u;
#pragma unroll 1
            for (int k = 0; k < params.k_b; ++k) {
                if (k < Spec::StagesB_b) {
                    if (has_a && ((s_bb % Spec::kBStageRatio) == 0)) {
                        if (wrap_ba) {
                            cutlass::arch::ClusterBarrier::wait(
                                &smem.free_b_a[s_ba], p_ba ^ 1u);
                        }
                        if (++s_ba == Spec::StagesB_a) {
                            s_ba = 0;
                            p_ba ^= 1u;
                            wrap_ba = true;
                        }
                    }
                } else {
                    cutlass::arch::ClusterBarrier::wait(&smem.free_b_b[s_bb],
                                                        p_bb ^ 1u);
                }
                if (elected) {
                    if (is_leader) {
                        cutlass::arch::ClusterTransactionBarrier::
                            arrive_and_expect_tx(&smem.tma_b_b[s_bb],
                                                 Spec::kTxWeightB);
                    }
                    cute::copy(
                        params.wo_b.tma_load_B.with(smem.tma_b_b[s_bb], mask_b,
                                                    w_hint),
                        cute::get<0>(parts_b)(cute::_, n_idx_b, k, 0),
                        cute::get<1>(parts_b)(cute::_, (cute::_0{}, phys_bb)));
                    cute::copy(
                        params.wo_b.tma_load_SFB.with(smem.tma_b_b[s_bb],
                                                      mask_sfb, w_hint),
                        cute::get<2>(parts_b)(cute::_, n_idx_b, k, 0),
                        cute::get<3>(parts_b)(cute::_, (cute::_0{}, phys_bb)));
                }
                if (++s_bb == Spec::StagesB_b) {
                    s_bb = 0;
                    p_bb ^= 1u;
                }
                if (++phys_bb == Spec::StagesB_b) {
                    phys_bb = 0;
                }
            }
        }
    } else if (warp == Spec::kTmaActWarp && (!Spec::kHalfM || is_leader)) {
        if constexpr (Spec::EpiWgs == 2) {
            cutlass::arch::warpgroup_reg_dealloc<88>();
        }
        auto parts_a = nonswap_act_parts<TrA_A, typename TrA_A::SmemLayoutA,
                                         typename TrA_A::SmemLayoutSFA>(
            params.wo_a, smem.A, smem.SFA, cta_rank, cta_v);
        auto parts_b = nonswap_act_parts<TrB_A, typename TrB_A::SmemLayoutA,
                                         typename TrB_A::SmemLayoutSFA>(
            params.wo_b, smem.A, smem.SFA, cta_rank, cta_v);
        const uint16_t mask_a_a = cute::get<4>(parts_a);
        const uint16_t mask_a_b = cute::get<4>(parts_b);

        if (params.use_pdl) {
            pdl_wait();
        }
        int s_a = 0;
        uint32_t p_a = 0u;
        bool wrap_a = false;

        if (has_a) {
#pragma unroll 1
            for (int k = 0; k < params.k_a; ++k) {
                if (wrap_a) {
                    cutlass::arch::ClusterBarrier::wait(&smem.free_a[s_a],
                                                        p_a ^ 1u);
                }
                if (elected) {
                    if (is_leader) {
                        cutlass::arch::ClusterTransactionBarrier::
                            arrive_and_expect_tx(&smem.tma_a[s_a],
                                                 params.tx_act_a);
                    }
                    if constexpr (Spec::kHalfM) {
                        cute::SM90_TMA_LOAD_2D::copy(
                            &params.a_a_run_desc, &smem.tma_a[s_a],
                            static_cast<uint64_t>(
                                cute::TMA::CacheHintSm90::EVICT_LAST),
                            smem.A + s_a * Spec::kStageBytesA, k * Spec::BK,
                            group_a * params.t_sf);
                        cute::SM90_TMA_LOAD_3D::copy(
                            &params.sfa_a_run_desc, &smem.tma_a[s_a],
                            static_cast<uint64_t>(
                                cute::TMA::CacheHintSm90::EVICT_LAST),
                            smem.SFA + s_a * Spec::kStageBytesSFA, 0, k,
                            group_a);
                    } else {
                        cute::copy(
                            params.wo_a.tma_load_A.with(
                                smem.tma_a[s_a], mask_a_a, Hint::EVICT_LAST),
                            cute::get<0>(parts_a)(cute::_, m_idx_a, k, group_a),
                            cute::get<1>(parts_a)(cute::_, (cute::_0{}, s_a)));
                        cute::copy(
                            params.wo_a.tma_load_SFA.with(
                                smem.tma_a[s_a], mask_a_a, Hint::EVICT_LAST),
                            cute::get<2>(parts_a)(cute::_, m_idx_a, k, group_a),
                            cute::get<3>(parts_a)(cute::_, (cute::_0{}, s_a)));
                    }
                }
                if (++s_a == Spec::StagesA) {
                    s_a = 0;
                    p_a ^= 1u;
                    wrap_a = true;
                }
            }
        }
        if (has_b) {
            if (has_a) {
                // Avoid L2 flag-poll storm while wo_a MMA is still running.
                cutlass::arch::ClusterBarrier::wait(&smem.acc_a_full, 0u);
            }
            const int* my_flags = params.flags + m_idx_b * params.flags_per_m;
            uint32_t ready0 = 0u;
            uint32_t ready1 = 0u;
#pragma unroll 1
            for (int k = 0; k < params.k_b; ++k) {
                if constexpr (Spec::kSubKTilesPerFlag == 2) {
                    const int f_idx = k >> 1;
                    const int sub = k & 1;
                    const uint32_t bit0 = 1u << cta_v;
                    const uint32_t bit1 = 1u << (Spec::ClusterM + cta_v);
                    if (!((((sub == 0) ? ready0 : ready1) >> f_idx) & 1u)) {
                        while (true) {
                            const uint32_t v =
                                (lane < params.flags_per_m)
                                    ? static_cast<uint32_t>(
                                          mla::gmem_ld_acquire(my_flags + lane))
                                    : 0u;
                            ready0 =
                                __ballot_sync(0xffffffffu, (v & bit0) != 0);
                            ready1 =
                                __ballot_sync(0xffffffffu, (v & bit1) != 0);
                            if ((((sub == 0) ? ready0 : ready1) >> f_idx) &
                                1u) {
                                break;
                            }
                            poll_backoff();
                        }
                        __syncwarp();
                        mla::fence_proxy_async_global();
                    }
                } else {
                    const uint32_t need_mask =
                        (Spec::kTilesAPerFlag == 2) ? 3u : (1u << cta_v);
                    if (k < 32) {
                        if (!((ready0 >> k) & 1u)) {
                            while (true) {
                                const bool ok = lane < params.flags_per_m &&
                                                ((static_cast<uint32_t>(
                                                      mla::gmem_ld_acquire(
                                                          my_flags + lane)) &
                                                  need_mask) == need_mask);
                                ready0 = __ballot_sync(0xffffffffu, ok);
                                if ((ready0 >> k) & 1u) {
                                    break;
                                }
                                poll_backoff();
                            }
                            __syncwarp();
                            mla::fence_proxy_async_global();
                        }
                    } else {
                        const int bit = k - 32;
                        if (!((ready1 >> bit) & 1u)) {
                            while (true) {
                                const int idx = 32 + lane;
                                const bool ok = idx < params.flags_per_m &&
                                                ((static_cast<uint32_t>(
                                                      mla::gmem_ld_acquire(
                                                          my_flags + idx)) &
                                                  need_mask) == need_mask);
                                ready1 = __ballot_sync(0xffffffffu, ok);
                                if ((ready1 >> bit) & 1u) {
                                    break;
                                }
                                poll_backoff();
                            }
                            __syncwarp();
                            mla::fence_proxy_async_global();
                        }
                    }
                }
                if (wrap_a) {
                    cutlass::arch::ClusterBarrier::wait(&smem.free_a[s_a],
                                                        p_a ^ 1u);
                }
                if (elected) {
                    if (is_leader) {
                        cutlass::arch::ClusterTransactionBarrier::
                            arrive_and_expect_tx(&smem.tma_a[s_a],
                                                 params.tx_act_b);
                    }
                    if constexpr (Spec::kHalfM) {
                        cute::SM90_TMA_LOAD_2D::copy(
                            &params.a_b_run_desc, &smem.tma_a[s_a],
                            static_cast<uint64_t>(
                                cute::TMA::CacheHintSm90::EVICT_LAST),
                            smem.A + s_a * Spec::kStageBytesA, k * Spec::BK, 0);
                        cute::SM90_TMA_LOAD_3D::copy(
                            &params.sfa_b_run_desc, &smem.tma_a[s_a],
                            static_cast<uint64_t>(
                                cute::TMA::CacheHintSm90::EVICT_LAST),
                            smem.SFA + s_a * Spec::kStageBytesSFA, 0, k, 0);
                    } else {
                        cute::copy(
                            params.wo_b.tma_load_A.with(
                                smem.tma_a[s_a], mask_a_b, Hint::EVICT_LAST),
                            cute::get<0>(parts_b)(cute::_, m_idx_b, k, 0),
                            cute::get<1>(parts_b)(cute::_, (cute::_0{}, s_a)));
                        cute::copy(
                            params.wo_b.tma_load_SFA.with(
                                smem.tma_a[s_a], mask_a_b, Hint::EVICT_LAST),
                            cute::get<2>(parts_b)(cute::_, m_idx_b, k, 0),
                            cute::get<3>(parts_b)(cute::_, (cute::_0{}, s_a)));
                    }
                }
                if (++s_a == Spec::StagesA) {
                    s_a = 0;
                    p_a ^= 1u;
                    wrap_a = true;
                }
            }
        }
    } else if (warp == Spec::kMmaWarp && is_leader) {
        if constexpr (Spec::EpiWgs == 2) {
            cutlass::arch::warpgroup_reg_dealloc<88>();
        }
        auto tmem_a = MLA::init_tmem_tensors();
        auto tmem_b = MLB::init_tmem_tensors();
        tmem_a.tmem_accumulators.data() = smem.tmem;
        tmem_b.tmem_accumulators.data() = smem.tmem + Spec::BN_a;
        const uint32_t sf_base = smem.tmem + Spec::BN_a + Spec::BN_b;
        tmem_a.tmem_SFA.data() = sf_base;
        tmem_a.tmem_SFB.data() =
            sf_base +
            cutlass::detail::find_tmem_tensor_col_offset(tmem_a.tmem_SFA);
        const uint32_t sf_b_base =
            tmem_a.tmem_SFB.data().get() +
            cutlass::detail::find_tmem_tensor_col_offset(tmem_a.tmem_SFB);
        tmem_b.tmem_SFA.data() = sf_b_base;
        tmem_b.tmem_SFB.data() =
            sf_b_base +
            cutlass::detail::find_tmem_tensor_col_offset(tmem_b.tmem_SFA);

        int cs_a = 0;
        uint32_t cp_a = 0u;
        int cs_ba = 0;
        uint32_t cp_ba = 0u;

        if (has_a) {
            typename TrA_B::TiledMma tiled_mma_a{};
            auto cta_mma_a = tiled_mma_a.get_slice(0);
            auto sA_a = cute::make_tensor(
                cute::make_smem_ptr(
                    reinterpret_cast<cutlass::float_e4m3_t*>(smem.A)),
                typename TrA_A::SmemLayoutA{});
            auto sB_a = cute::make_tensor(
                cute::make_smem_ptr(
                    reinterpret_cast<cutlass::float_e4m3_t*>(smem.B)),
                typename TrA_B::SmemLayoutB{});
            auto sSFA_a = cute::make_tensor(
                cute::make_smem_ptr(
                    reinterpret_cast<cutlass::float_ue8m0_t*>(smem.SFA)),
                typename TrA_A::SmemLayoutSFA{});
            auto sSFB_a = cute::make_tensor(
                cute::make_smem_ptr(
                    reinterpret_cast<cutlass::float_ue8m0_t*>(smem.SFB)),
                typename Spec::SmemLayoutSFB_A{});
            auto rA_a = cta_mma_a.make_fragment_A(sA_a);
            auto rB_a = cta_mma_a.make_fragment_B(sB_a);
            auto sfa_copy_a =
                make_sf_copy<typename MLA::UtccpOp>(sSFA_a, tmem_a.tmem_SFA);
            auto sfb_copy_a =
                make_sf_copy<typename MLA::UtccpOp>(sSFB_a, tmem_a.tmem_SFB);
            auto tmem_sfb_a_mma = tmem_a.tmem_SFB;
            if constexpr (TrA_B::IsCtaN64) {
                tmem_sfb_a_mma.data() = tmem_a.tmem_SFB.data().get() +
                                        (n_local_a % MLA::VSPerCtaN) * 2;
            }
            tiled_mma_a.accumulate_ = cute::UMMA::ScaleOut::Zero;
#pragma unroll 1
            for (int k = 0; k < params.k_a; ++k) {
                cutlass::arch::ClusterBarrier::wait(&smem.tma_a[cs_a], cp_a);
                cutlass::arch::ClusterBarrier::wait(&smem.tma_b_a[cs_ba],
                                                    cp_ba);
                mla::tcgen05_after_thread_sync();
                if (elected) {
                    copy_sf_stage(sfa_copy_a, cs_a);
                    copy_sf_stage(sfb_copy_a,
                                  Spec::kSfbAStride2 ? (2 * cs_ba) : cs_ba);
                }
                CUTLASS_PRAGMA_UNROLL
                for (int kb = 0; kb < TrA_B::kItersK; ++kb) {
                    cute::gemm(
                        tiled_mma_a.with(tiled_mma_a.accumulate_,
                                         tmem_a.tmem_SFA(cute::_, cute::_, kb),
                                         tmem_sfb_a_mma(cute::_, cute::_, kb)),
                        rA_a(cute::_, cute::_, kb, cs_a),
                        rB_a(cute::_, cute::_, kb, cs_ba),
                        tmem_a.tmem_accumulators(cute::_, cute::_, cute::_,
                                                 cute::_0{}));
                    tiled_mma_a.accumulate_ = cute::UMMA::ScaleOut::One;
                }
                umma_arrive_mask<Spec::ClusterM>(&smem.free_a[cs_a],
                                                 Spec::kAllClusterMask);
                umma_arrive_mask<Spec::ClusterM>(&smem.free_b_a[cs_ba],
                                                 pair_mask);
                if (++cs_a == Spec::StagesA) {
                    cs_a = 0;
                    cp_a ^= 1u;
                }
                if (++cs_ba == Spec::StagesB_a) {
                    cs_ba = 0;
                    cp_ba ^= 1u;
                }
            }
            umma_arrive_mask<Spec::ClusterM>(&smem.acc_a_full, pair_mask);
        }
        if (has_b) {
            typename TrB_B::TiledMma tiled_mma_b{};
            auto cta_mma_b = tiled_mma_b.get_slice(0);
            auto sA_b = cute::make_tensor(
                cute::make_smem_ptr(
                    reinterpret_cast<cutlass::float_e4m3_t*>(smem.A)),
                typename TrB_A::SmemLayoutA{});
            auto sB_b = cute::make_tensor(
                cute::make_smem_ptr(
                    reinterpret_cast<cutlass::float_e4m3_t*>(smem.B)),
                typename TrB_B::SmemLayoutB{});
            auto sSFA_b = cute::make_tensor(
                cute::make_smem_ptr(
                    reinterpret_cast<cutlass::float_ue8m0_t*>(smem.SFA)),
                typename TrB_A::SmemLayoutSFA{});
            auto sSFB_b = cute::make_tensor(
                cute::make_smem_ptr(
                    reinterpret_cast<cutlass::float_ue8m0_t*>(smem.SFB)),
                typename TrB_B::SmemLayoutSFB{});
            auto rA_b = cta_mma_b.make_fragment_A(sA_b);
            auto rB_b = cta_mma_b.make_fragment_B(sB_b);
            auto sfa_copy_b =
                make_sf_copy<typename MLB::UtccpOp>(sSFA_b, tmem_b.tmem_SFA);
            auto sfb_copy_b =
                make_sf_copy<typename MLB::UtccpOp>(sSFB_b, tmem_b.tmem_SFB);
            auto tmem_sfb_b_mma = tmem_b.tmem_SFB;
            if constexpr (TrB_B::IsCtaN64) {
                tmem_sfb_b_mma.data() = tmem_b.tmem_SFB.data().get() +
                                        (n_idx_b % MLB::VSPerCtaN) * 2;
            }
            int cs_bb = 0;
            int phys_bb = has_a ? (Spec::kBStageRatio * cs_ba) : 0;
            uint32_t cp_bb = 0u;
            tiled_mma_b.accumulate_ = cute::UMMA::ScaleOut::Zero;
#pragma unroll 1
            for (int k = 0; k < params.k_b; ++k) {
                cutlass::arch::ClusterBarrier::wait(&smem.tma_a[cs_a], cp_a);
                cutlass::arch::ClusterBarrier::wait(&smem.tma_b_b[cs_bb],
                                                    cp_bb);
                mla::tcgen05_after_thread_sync();
                if (elected) {
                    copy_sf_stage(sfa_copy_b, cs_a);
                    copy_sf_stage(sfb_copy_b, phys_bb);
                }
                CUTLASS_PRAGMA_UNROLL
                for (int kb = 0; kb < TrB_B::kItersK; ++kb) {
                    cute::gemm(
                        tiled_mma_b.with(tiled_mma_b.accumulate_,
                                         tmem_b.tmem_SFA(cute::_, cute::_, kb),
                                         tmem_sfb_b_mma(cute::_, cute::_, kb)),
                        rA_b(cute::_, cute::_, kb, cs_a),
                        rB_b(cute::_, cute::_, kb, phys_bb),
                        tmem_b.tmem_accumulators(cute::_, cute::_, cute::_,
                                                 cute::_0{}));
                    tiled_mma_b.accumulate_ = cute::UMMA::ScaleOut::One;
                }
                umma_arrive_mask<Spec::ClusterM>(&smem.free_a[cs_a],
                                                 Spec::kAllClusterMask);
                umma_arrive_mask<Spec::ClusterM>(&smem.free_b_b[cs_bb],
                                                 pair_mask);
                if (++cs_a == Spec::StagesA) {
                    cs_a = 0;
                    cp_a ^= 1u;
                }
                if (++cs_bb == Spec::StagesB_b) {
                    cs_bb = 0;
                    cp_bb ^= 1u;
                }
                if (++phys_bb == Spec::StagesB_b) {
                    phys_bb = 0;
                }
            }
            umma_arrive_mask<Spec::ClusterM>(&smem.acc_b_full, pair_mask);
        }
    } else if (warp < Spec::EpiWgs * 4 && (!Spec::kHalfM || is_leader)) {
        if constexpr (Spec::EpiWgs == 2) {
            cutlass::arch::warpgroup_reg_alloc<208>();
        }
        const int wg = warp / 4;
        const int w = warp % 4;
        const int tx = w * 32 + lane;

        if (params.use_pdl) {
            pdl_wait();
        }

        if (has_a) {
            const int row = m_idx_a * Spec::BM + cta_v * 128 + tx;
            const int col0 = tile_a * Spec::BN_a + wg * Spec::kEpiColsA;
            const int olora_kb = params.olora / mxfp8::kGroup;

            // Preload and apply sigmoid to gate while wo_a MMA executes.
            __nv_bfloat162 g_sig[Spec::kEpiColsA / 2];
            if (row < params.num_tokens) {
                auto* g_words = reinterpret_cast<uint32_t*>(g_sig);
                const __nv_bfloat16* gate_ptr =
                    params.gate + int64_t(row) * params.gate_ld + col0;
                CUTLASS_PRAGMA_UNROLL
                for (int i = 0; i < Spec::kEpiColsA / 16; ++i) {
                    copy_to_regs<cute::SM100_LOAD_256bit_CACHE_NOALLOCATION>(
                        *reinterpret_cast<const cute::uint256_t*>(gate_ptr +
                                                                  i * 16),
                        reinterpret_cast<uint32_t(&)[8]>(g_words[8 * i]));
                }
                CUTLASS_PRAGMA_UNROLL
                for (int i = 0; i < Spec::kEpiColsA / 2; ++i) {
                    g_words[i] = gate_sigmoid_bf16x2(g_words[i]);
                }
            }

            cutlass::arch::ClusterBarrier::wait(&smem.acc_a_full, 0u);
            mla::tcgen05_after_thread_sync();

            using SfStoreT = cute::conditional_t<Spec::kQuantGroupsA == 4,
                                                 uint32_t, uint16_t>;
            const int warp_row0 = m_idx_a * Spec::BM + cta_v * 128 + w * 32;
            if (warp_row0 < params.num_tokens) {
                const uint32_t acc_base =
                    smem.tmem + (static_cast<uint32_t>(w * 32) << 16) +
                    wg * Spec::kEpiColsA;
                uint32_t sf_word = 0u;
                const auto quant_store_32 = [&](int u, const uint32_t* ru) {
                    if (row < params.num_tokens) {
                        __nv_bfloat162 v[16];
                        CUTLASS_PRAGMA_UNROLL
                        for (int j = 0; j < 16; ++j) {
                            const __nv_bfloat162 x = __floats2bfloat162_rn(
                                __uint_as_float(ru[2 * j]),
                                __uint_as_float(ru[2 * j + 1]));
                            v[j] = __hmul2(x, g_sig[u * 16 + j]);
                        }
                        const uint32_t m =
                            mxfp8::exp8_pair(mxfp8::abs_max<16>(v));
                        const uint32_t e =
                            mxfp8::scale_of_exp8(::max(m & 0xffffu, m >> 16));
                        sf_word |= (e << (8 * u));
                        const uint32_t sc_bits =
                            mxfp8::multiplier_bits(e) * 0x10001u;
                        const __nv_bfloat162 sc =
                            reinterpret_cast<const __nv_bfloat162&>(sc_bits);
                        uint32_t q[8];
                        CUTLASS_PRAGMA_UNROLL
                        for (int i = 0; i < 8; ++i) {
                            q[i] = mxfp8::e4m3x4(v[2 * i], v[2 * i + 1], sc);
                        }
                        uint8_t* dst = params.olora_fp8 +
                                       int64_t(row) * params.olora + col0 +
                                       u * 32;
                        if (params.olora_v8_aligned) {
                            mla::st_global_v8_na(dst, q);
                        } else {
                            auto* dst4 = reinterpret_cast<uint4*>(dst);
                            dst4[0] = make_uint4(q[0], q[1], q[2], q[3]);
                            dst4[1] = make_uint4(q[4], q[5], q[6], q[7]);
                        }
                    }
                };
                if constexpr (Spec::kQuantGroupsA == 4) {
                    CUTLASS_PRAGMA_UNROLL
                    for (int h2 = 0; h2 < 2; ++h2) {
                        uint32_t r64[64];
                        copy_to_regs<cute::SM100_TMEM_LOAD_32dp32b64x>(
                            acc_base + h2 * 64, r64);
                        cutlass::arch::fence_view_async_tmem_load();
                        quant_store_32(h2 * 2, r64);
                        quant_store_32(h2 * 2 + 1, r64 + 32);
                    }
                } else {
                    CUTLASS_PRAGMA_UNROLL
                    for (int u = 0; u < Spec::kQuantGroupsA; ++u) {
                        uint32_t r[32];
                        // tcgen05.ld.sync.aligned requires all 32 warp lanes.
                        copy_to_regs<cute::SM100_TMEM_LOAD_32dp32b32x>(
                            acc_base + u * 32, r);
                        cutlass::arch::fence_view_async_tmem_load();
                        quant_store_32(u, r);
                    }
                }
                if (row < params.num_tokens) {
                    st_sf_na(params.olora_sf +
                                 mxfp8::sf_atom_offset(
                                     row, col0 / mxfp8::kGroup, olora_kb),
                             static_cast<SfStoreT>(sf_word));
                } else if (row < params.t_sf) {
                    st_sf_na(params.olora_sf +
                                 mxfp8::sf_atom_offset(
                                     row, col0 / mxfp8::kGroup, olora_kb),
                             SfStoreT{0});
                }
            } else if (row < params.t_sf) {
                st_sf_na(
                    params.olora_sf + mxfp8::sf_atom_offset(
                                          row, col0 / mxfp8::kGroup, olora_kb),
                    SfStoreT{0});
            }

            mla::fence_proxy_async_global();
            cutlass::arch::NamedBarrier::sync(128, kEpiWgBarBase + wg);

            if (tx == 0) {
                const int flag_idx = m_idx_a * params.flags_per_m +
                                     (tile_a / Spec::kTilesAPerFlag);
                const uint32_t flag_bit =
                    (Spec::kTilesAPerFlag == 2)
                        ? (1u << (tile_a & 1))
                        : (1u << (wg * Spec::ClusterM + cta_v));
                gmem_red_or_release(params.flags + flag_idx, flag_bit);
            }
        }

        if (has_b) {
            const int row = m_idx_b * Spec::BM + cta_v * 128 + tx;
            const int col0 = n_idx_b * Spec::BN_b + wg * Spec::kEpiColsB;

            cutlass::arch::ClusterBarrier::wait(&smem.acc_b_full, 0u);
            mla::tcgen05_after_thread_sync();

            const int warp_row0_b = m_idx_b * Spec::BM + cta_v * 128 + w * 32;
            if (warp_row0_b < params.num_tokens) {
                const uint32_t acc_base =
                    smem.tmem + Spec::BN_a +
                    (static_cast<uint32_t>(w * 32) << 16) +
                    wg * Spec::kEpiColsB;
                if constexpr (Spec::kOutUnitsB == 2) {
                    uint32_t r[64];
                    copy_to_regs<cute::SM100_TMEM_LOAD_32dp32b64x>(acc_base, r);
                    cutlass::arch::fence_view_async_tmem_load();
                    if (row < params.num_tokens) {
                        __nv_bfloat16* dst0 =
                            params.out + int64_t(row) * params.hidden + col0;
                        CUTLASS_PRAGMA_UNROLL
                        for (int u = 0; u < 2; ++u) {
                            uint32_t w_lo[8];
                            uint32_t w_hi[8];
                            CUTLASS_PRAGMA_UNROLL
                            for (int j = 0; j < 8; ++j) {
                                const __nv_bfloat162 p0 = __floats2bfloat162_rn(
                                    __uint_as_float(r[u * 32 + 2 * j]),
                                    __uint_as_float(r[u * 32 + 2 * j + 1]));
                                w_lo[j] = reinterpret_cast<const uint32_t&>(p0);
                                const __nv_bfloat162 p1 = __floats2bfloat162_rn(
                                    __uint_as_float(r[u * 32 + 16 + 2 * j]),
                                    __uint_as_float(
                                        r[u * 32 + 16 + 2 * j + 1]));
                                w_hi[j] = reinterpret_cast<const uint32_t&>(p1);
                            }
                            __nv_bfloat16* dst = dst0 + u * 32;
                            if (params.out_v8_aligned) {
                                mla::st_global_v8_na(dst, w_lo);
                                mla::st_global_v8_na(dst + 16, w_hi);
                            } else {
                                auto* dst4 = reinterpret_cast<uint4*>(dst);
                                dst4[0] = make_uint4(w_lo[0], w_lo[1], w_lo[2],
                                                     w_lo[3]);
                                dst4[1] = make_uint4(w_lo[4], w_lo[5], w_lo[6],
                                                     w_lo[7]);
                                dst4[2] = make_uint4(w_hi[0], w_hi[1], w_hi[2],
                                                     w_hi[3]);
                                dst4[3] = make_uint4(w_hi[4], w_hi[5], w_hi[6],
                                                     w_hi[7]);
                            }
                        }
                    }
                } else {
                    CUTLASS_PRAGMA_UNROLL
                    for (int u = 0; u < Spec::kOutUnitsB; ++u) {
                        uint32_t r[32];
                        copy_to_regs<cute::SM100_TMEM_LOAD_32dp32b32x>(
                            acc_base + u * 32, r);
                        cutlass::arch::fence_view_async_tmem_load();
                        if (row < params.num_tokens) {
                            uint32_t w_lo[8];
                            uint32_t w_hi[8];
                            CUTLASS_PRAGMA_UNROLL
                            for (int j = 0; j < 8; ++j) {
                                const __nv_bfloat162 p0 = __floats2bfloat162_rn(
                                    __uint_as_float(r[2 * j]),
                                    __uint_as_float(r[2 * j + 1]));
                                w_lo[j] = reinterpret_cast<const uint32_t&>(p0);
                                const __nv_bfloat162 p1 = __floats2bfloat162_rn(
                                    __uint_as_float(r[16 + 2 * j]),
                                    __uint_as_float(r[16 + 2 * j + 1]));
                                w_hi[j] = reinterpret_cast<const uint32_t&>(p1);
                            }
                            __nv_bfloat16* dst = params.out +
                                                 int64_t(row) * params.hidden +
                                                 col0 + u * 32;
                            if (params.out_v8_aligned) {
                                mla::st_global_v8_na(dst, w_lo);
                                mla::st_global_v8_na(dst + 16, w_hi);
                            } else {
                                auto* dst4 = reinterpret_cast<uint4*>(dst);
                                dst4[0] = make_uint4(w_lo[0], w_lo[1], w_lo[2],
                                                     w_lo[3]);
                                dst4[1] = make_uint4(w_lo[4], w_lo[5], w_lo[6],
                                                     w_lo[7]);
                                dst4[2] = make_uint4(w_hi[0], w_hi[1], w_hi[2],
                                                     w_hi[3]);
                                dst4[3] = make_uint4(w_hi[4], w_hi[5], w_hi[6],
                                                     w_hi[7]);
                            }
                        }
                    }
                }
            }
        }
    } else {
        if constexpr (Spec::EpiWgs == 2) {
            cutlass::arch::warpgroup_reg_dealloc<88>();
        }
    }

    if constexpr (Spec::kClusterSize > 1) {
        cute::cluster_arrive_relaxed();
        cute::cluster_wait();
    } else {
        __syncthreads();
    }
    if (warp == 0) {
        TmemAlloc().release_allocation_lock();
        TmemAlloc().free(smem.tmem, Spec::kTmemCols);
    }
}

// =====================================================================
// 1-CTA SwapAB persistent kernel: Regime A1 (small T, TT in {16,32,64}).
// Weight is UMMA operand A (BM=128), activation is operand B (BN=TT), BK=256.
// =====================================================================

template <int TT_, int Stages_>
struct SwapABSpec {
    static constexpr int BM = 128;
    static constexpr int BN = TT_;
    static constexpr int BK = 256;
    static constexpr int ClusterM = 1;
    static constexpr int Stages = Stages_;
    static constexpr int EpiWgs = 2;
    static constexpr int kNumThreads = 384;
    static constexpr int kMmaWarp = 8;
    static constexpr int kTmaActWarp = 9;
    static constexpr int kTmaWeightWarp = 10;
    static constexpr int kFlagsPerKBlock = BK / BM;  // 2
    static constexpr int kChunk = (TT_ >= 32) ? 16 : 8;
    static constexpr int kMyChunks = TT_ / kChunk / EpiWgs;
    static constexpr int kLoads = kChunk / kMatRows;
    static constexpr int kEpiBufCount = (kMyChunks > 1) ? 2 : 1;
    static constexpr int kEpiRowBytesA = BM * int(sizeof(uint8_t));
    static constexpr int kEpiRowBytesB = BM * int(sizeof(__nv_bfloat16));
    static constexpr int kEpiBufBytes = kChunk * kEpiRowBytesB;
    static constexpr int kTmemCols = 256;

    using Tr = StageTraits<BM, BN, BK, 1, 1, true, Stages>;
    using ML = CollectiveMainloop<Tr>;

    static constexpr int kStageBytesA =
        int(cute::cosize_v<
            typename StageTraits<BM, BN, BK, 1, 1, true, 1>::SmemLayoutA>) *
        int(sizeof(cutlass::float_e4m3_t));
    static constexpr int kStageBytesB =
        int(cute::cosize_v<
            typename StageTraits<BM, BN, BK, 1, 1, true, 1>::SmemLayoutB>) *
        int(sizeof(cutlass::float_e4m3_t));
    static constexpr int kStageBytesSFA =
        int(cute::cosize_v<
            typename StageTraits<BM, BN, BK, 1, 1, true, 1>::SmemLayoutSFA>) *
        int(sizeof(cutlass::float_ue8m0_t));
    static constexpr int kStageBytesSFB =
        int(cute::cosize_v<
            typename StageTraits<BM, BN, BK, 1, 1, true, 1>::SmemLayoutSFB>) *
        int(sizeof(cutlass::float_ue8m0_t));

    static constexpr uint32_t kTxWeight =
        ML::TmaTransactionBytesA + ML::TmaTransactionBytesSFA;
    static constexpr uint32_t kTxAct =
        ML::TmaTransactionBytesB + ML::TmaTransactionBytesSFB;

    struct Smem {
        alignas(1024) uint8_t A[Stages * kStageBytesA];
        alignas(1024) uint8_t B[Stages * kStageBytesB];
        alignas(128) uint8_t SFA[Stages * kStageBytesSFA];
        alignas(128) uint8_t SFB[Stages * kStageBytesSFB];
        alignas(1024) uint8_t epi_buf[EpiWgs][kEpiBufCount][kEpiBufBytes];
        alignas(8) uint64_t tma_a[Stages];
        alignas(8) uint64_t tma_b[Stages];
        alignas(8) uint64_t smem_free[Stages];
        alignas(8) uint64_t acc_a_full;
        alignas(8) uint64_t acc_b_full;
        uint32_t tmem;
    };
    static_assert(sizeof(Smem) <= cutlass::arch::sm100_smem_capacity_bytes,
                  "SwapAB Smem exceeds target device capacity");

    struct Params {
        typename ML::Params wo_a;
        typename ML::Params wo_b;
        const __nv_bfloat16* gate;
        int64_t gate_ld;
        uint8_t* olora_fp8;
        uint8_t* olora_sf;
        __nv_bfloat16* out;
        const uint8_t* wo_b_raw;
        int* flags;
        int num_tokens;
        int t_sf;
        int olora;
        int hidden;
        int k_a;
        int k_b;
        int tiles_a_per_group;
        int num_tiles_a;
        int num_tiles_b;
        bool use_pdl;
    };
};

template <class Tr, class MP>
CUTE_DEVICE auto swapab_weight_parts(const MP& mp, uint8_t* smem_a,
                                     uint8_t* smem_sfa) {
    auto cluster_layout_vmnk =
        cute::tiled_divide(cute::make_layout(typename Tr::ClusterShape_MNK{}),
                           cute::make_tile(typename Tr::TiledMma::AtomThrID{}));
    auto cta_coord_vmnk = cluster_layout_vmnk.get_flat_coord(0);
    auto mA = mp.tma_load_A.get_tma_tensor(mp.layout_A.shape());
    auto gA = cute::local_tile(mA, typename Tr::TileShape{},
                               cute::make_coord(cute::_, cute::_, cute::_),
                               cute::Step<cute::_1, cute::X, cute::_1>{});
    auto cta_sA = cute::make_tensor(
        cute::make_smem_ptr(reinterpret_cast<cutlass::float_e4m3_t*>(smem_a)),
        typename Tr::SmemLayoutA{});
    auto cta_mma = typename Tr::TiledMma{}.get_slice(0);
    auto [tma_gA, tma_sA] = cute::tma_partition(
        mp.tma_load_A, cute::get<2>(cta_coord_vmnk),
        cute::make_layout(cute::size<2>(cluster_layout_vmnk)),
        cute::group_modes<0, 3>(cta_sA),
        cute::group_modes<0, 3>(cta_mma.partition_A(gA)));

    auto mSFA = mp.tma_load_SFA.get_tma_tensor(mp.layout_SFA.shape());
    auto gSFA = cute::local_tile(mSFA, typename Tr::SFTileShape{},
                                 cute::make_coord(cute::_, cute::_, cute::_),
                                 cute::Step<cute::_1, cute::X, cute::_1>{});
    auto cta_sSFA = cute::make_tensor(
        cute::make_smem_ptr(
            reinterpret_cast<cutlass::float_ue8m0_t*>(smem_sfa)),
        typename Tr::SmemLayoutSFA{});
    auto cta_mma_sfa = typename Tr::TiledMmaForSF{}.get_slice(0);
    auto [tma_gSFA, tma_sSFA] = cute::tma_partition(
        mp.tma_load_SFA, cute::get<2>(cta_coord_vmnk),
        cute::make_layout(cute::size<2>(cluster_layout_vmnk)),
        cute::group_modes<0, 3>(cta_sSFA),
        cute::group_modes<0, 3>(cta_mma_sfa.partition_A(gSFA)));

    return cute::make_tuple(tma_gA, tma_sA, tma_gSFA, tma_sSFA);
}

template <class Tr, class ML, class MP>
CUTE_DEVICE auto swapab_act_parts(const MP& mp, uint8_t* smem_b,
                                  uint8_t* smem_sfb) {
    auto cluster_layout_vmnk =
        cute::tiled_divide(cute::make_layout(typename Tr::ClusterShape_MNK{}),
                           cute::make_tile(typename Tr::TiledMma::AtomThrID{}));
    auto cta_coord_vmnk = cluster_layout_vmnk.get_flat_coord(0);
    auto cluster_layout_sfb_vmnk = cute::tiled_divide(
        cute::make_layout(typename ML::ClusterShapeSfb{}),
        cute::make_tile(typename Tr::TiledMma_SF::AtomThrID{}));
    auto cta_coord_sfb_vmnk = cluster_layout_sfb_vmnk.get_flat_coord(0);

    auto mB = mp.tma_load_B.get_tma_tensor(mp.layout_B.shape());
    auto gB = cute::local_tile(mB, typename Tr::TileShape{},
                               cute::make_coord(cute::_, cute::_, cute::_),
                               cute::Step<cute::X, cute::_1, cute::_1>{});
    auto cta_sB = cute::make_tensor(
        cute::make_smem_ptr(reinterpret_cast<cutlass::float_e4m3_t*>(smem_b)),
        typename Tr::SmemLayoutB{});
    auto cta_mma = typename Tr::TiledMma{}.get_slice(0);
    auto [tma_gB, tma_sB] = cute::tma_partition(
        mp.tma_load_B, cute::get<1>(cta_coord_vmnk),
        cute::make_layout(cute::size<1>(cluster_layout_vmnk)),
        cute::group_modes<0, 3>(cta_sB),
        cute::group_modes<0, 3>(cta_mma.partition_B(gB)));

    auto mSFB = mp.tma_load_SFB.get_tma_tensor(mp.layout_SFB.shape());
    auto gSFB = cute::local_tile(mSFB, typename Tr::TileShape_SF{},
                                 cute::make_coord(cute::_, cute::_, cute::_),
                                 cute::Step<cute::X, cute::_1, cute::_1>{});
    auto cta_sSFB = cute::make_tensor(
        cute::make_smem_ptr(
            reinterpret_cast<cutlass::float_ue8m0_t*>(smem_sfb)),
        typename Tr::SmemLayoutSFB{});
    auto cta_mma_sfb = typename Tr::TiledMma_SF{}.get_slice(0);
    auto [tma_gSFB, tma_sSFB] = cute::tma_partition(
        mp.tma_load_SFB, cute::get<1>(cta_coord_sfb_vmnk),
        cute::make_layout(cute::size<1>(cluster_layout_sfb_vmnk)),
        cute::group_modes<0, 3>(cta_sSFB),
        cute::group_modes<0, 3>(cta_mma_sfb.partition_B(gSFB)));

    return cute::make_tuple(tma_gB, tma_sB, tma_gSFB, tma_sSFB);
}

template <class Spec>
__global__ void __launch_bounds__(Spec::kNumThreads, 1)
    persistent_swapab_kernel(
        __grid_constant__ const typename Spec::Params params) {
    using Tr = typename Spec::Tr;
    using ML = typename Spec::ML;
    using Smem = typename Spec::Smem;

    extern __shared__ __align__(1024) char smem_raw[];
    auto& smem = *reinterpret_cast<Smem*>(smem_raw);

    const int warp = cutlass::canonical_warp_idx_sync();
    const int lane = cutlass::canonical_lane_idx();
    const bool elected = cute::elect_one_sync();
    const int cta_id = static_cast<int>(blockIdx.x);

    const bool has_a = cta_id < params.num_tiles_a;
    const bool has_b = cta_id < params.num_tiles_b;
    const int group_a = cta_id / params.tiles_a_per_group;
    const int m_local_a = cta_id % params.tiles_a_per_group;

    if (warp == 0) {
        if (elected) {
            CUTLASS_PRAGMA_UNROLL
            for (int s = 0; s < Spec::Stages; ++s) {
                cutlass::arch::ClusterTransactionBarrier::init(&smem.tma_a[s],
                                                               1);
                cutlass::arch::ClusterTransactionBarrier::init(&smem.tma_b[s],
                                                               1);
                cutlass::arch::ClusterBarrier::init(&smem.smem_free[s], 1);
            }
            cutlass::arch::ClusterBarrier::init(&smem.acc_a_full, 1);
            cutlass::arch::ClusterBarrier::init(&smem.acc_b_full, 1);
            cutlass::arch::fence_barrier_init();
        }
        __syncwarp();
        cute::TMEM::Allocator1Sm().allocate(Spec::kTmemCols, &smem.tmem);
    }

    if (warp == Spec::kTmaWeightWarp && elected) {
        cute::prefetch_tma_descriptor(
            params.wo_a.tma_load_A.get_tma_descriptor());
        cute::prefetch_tma_descriptor(
            params.wo_a.tma_load_SFA.get_tma_descriptor());
        cute::prefetch_tma_descriptor(
            params.wo_b.tma_load_A.get_tma_descriptor());
        cute::prefetch_tma_descriptor(
            params.wo_b.tma_load_SFA.get_tma_descriptor());
    }
    if (warp == Spec::kTmaActWarp && elected) {
        cute::prefetch_tma_descriptor(
            params.wo_a.tma_load_B.get_tma_descriptor());
        cute::prefetch_tma_descriptor(
            params.wo_a.tma_load_SFB.get_tma_descriptor());
        cute::prefetch_tma_descriptor(
            params.wo_b.tma_load_B.get_tma_descriptor());
        cute::prefetch_tma_descriptor(
            params.wo_b.tma_load_SFB.get_tma_descriptor());
    }
    __syncthreads();

    if (warp == Spec::kTmaWeightWarp) {
        cutlass::arch::warpgroup_reg_dealloc<88>();
        auto parts_a = swapab_weight_parts<Tr>(params.wo_a, smem.A, smem.SFA);
        auto parts_b = swapab_weight_parts<Tr>(params.wo_b, smem.A, smem.SFA);
        int st = 0;
        uint32_t ph = 0u;
        bool wrap = false;
        if (has_a) {
#pragma unroll 1
            for (int k = 0; k < params.k_a; ++k) {
                if (wrap) {
                    cutlass::arch::ClusterBarrier::wait(&smem.smem_free[st],
                                                        ph ^ 1u);
                }
                if (elected) {
                    cutlass::arch::ClusterTransactionBarrier::
                        arrive_and_expect_tx(&smem.tma_a[st], Spec::kTxWeight);
                    cute::copy(
                        params.wo_a.tma_load_A.with(smem.tma_a[st],
                                                    uint16_t{0}),
                        cute::get<0>(parts_a)(cute::_, m_local_a, k, group_a),
                        cute::get<1>(parts_a)(cute::_, (cute::_0{}, st)));
                    cute::copy(
                        params.wo_a.tma_load_SFA.with(smem.tma_a[st],
                                                      uint16_t{0}),
                        cute::get<2>(parts_a)(cute::_, m_local_a, k, group_a),
                        cute::get<3>(parts_a)(cute::_, (cute::_0{}, st)));
                }
                if (++st == Spec::Stages) {
                    st = 0;
                    ph ^= 1u;
                    wrap = true;
                }
            }
        }
        if (params.use_pdl) {
            pdl_trigger();
        }
        if (has_b) {
#pragma unroll 1
            for (int k = 0; k < params.k_b; ++k) {
                if (wrap) {
                    cutlass::arch::ClusterBarrier::wait(&smem.smem_free[st],
                                                        ph ^ 1u);
                }
                if (elected) {
                    cutlass::arch::ClusterTransactionBarrier::
                        arrive_and_expect_tx(&smem.tma_a[st], Spec::kTxWeight);
                    cute::copy(
                        params.wo_b.tma_load_A.with(smem.tma_a[st],
                                                    uint16_t{0}),
                        cute::get<0>(parts_b)(cute::_, cta_id, k, 0),
                        cute::get<1>(parts_b)(cute::_, (cute::_0{}, st)));
                    cute::copy(
                        params.wo_b.tma_load_SFA.with(smem.tma_a[st],
                                                      uint16_t{0}),
                        cute::get<2>(parts_b)(cute::_, cta_id, k, 0),
                        cute::get<3>(parts_b)(cute::_, (cute::_0{}, st)));
                }
                if (++st == Spec::Stages) {
                    st = 0;
                    ph ^= 1u;
                    wrap = true;
                }
            }
        } else if (cta_id < 2 * params.num_tiles_b) {
            const int target_tile = cta_id - params.num_tiles_b;
            const int half_k = params.olora / 2;
            if (half_k > 0) {
                const int row_base = target_tile * Spec::BM;
                CUTLASS_PRAGMA_UNROLL
                for (int r = 0; r < 4; ++r) {
                    const uint8_t* ptr =
                        params.wo_b_raw +
                        int64_t(row_base + r * 32 + lane) * params.olora +
                        half_k;
                    mla::prefetch_l2_bulk(ptr, static_cast<uint32_t>(half_k));
                }
            }
        }
    } else if (warp == Spec::kTmaActWarp) {
        cutlass::arch::warpgroup_reg_dealloc<88>();
        auto parts_a = swapab_act_parts<Tr, ML>(params.wo_a, smem.B, smem.SFB);
        auto parts_b = swapab_act_parts<Tr, ML>(params.wo_b, smem.B, smem.SFB);
        if (params.use_pdl) {
            pdl_wait();
        }
        int st = 0;
        uint32_t ph = 0u;
        bool wrap = false;
        if (has_a) {
#pragma unroll 1
            for (int k = 0; k < params.k_a; ++k) {
                if (wrap) {
                    cutlass::arch::ClusterBarrier::wait(&smem.smem_free[st],
                                                        ph ^ 1u);
                }
                if (elected) {
                    cutlass::arch::ClusterTransactionBarrier::
                        arrive_and_expect_tx(&smem.tma_b[st], Spec::kTxAct);
                    cute::copy(
                        params.wo_a.tma_load_B.with(
                            smem.tma_b[st], uint16_t{0},
                            cute::TMA::CacheHintSm90::EVICT_LAST),
                        cute::get<0>(parts_a)(cute::_, 0, k, group_a),
                        cute::get<1>(parts_a)(cute::_, (cute::_0{}, st)));
                    cute::copy(
                        params.wo_a.tma_load_SFB.with(
                            smem.tma_b[st], uint16_t{0},
                            cute::TMA::CacheHintSm90::EVICT_LAST),
                        cute::get<2>(parts_a)(cute::_, 0, k, group_a),
                        cute::get<3>(parts_a)(cute::_, (cute::_0{}, st)));
                }
                if (++st == Spec::Stages) {
                    st = 0;
                    ph ^= 1u;
                    wrap = true;
                }
            }
        }
        if (has_b) {
            if (has_a) {
                cutlass::arch::ClusterBarrier::wait(&smem.acc_a_full, 0u);
            }
            uint32_t ready = 0u;
#pragma unroll 1
            for (int k = 0; k < params.k_b; ++k) {
                if (!((ready >> k) & 1u)) {
                    while (true) {
                        const bool ok =
                            lane < params.k_b &&
                            mla::gmem_ld_acquire(params.flags + 2 * lane) >=
                                1 &&
                            mla::gmem_ld_acquire(params.flags + 2 * lane + 1) >=
                                1;
                        ready = __ballot_sync(0xffffffffu, ok);
                        if ((ready >> k) & 1u) {
                            break;
                        }
                        poll_backoff();
                    }
                    __syncwarp();
                    mla::fence_proxy_async_global();
                }
                if (wrap) {
                    cutlass::arch::ClusterBarrier::wait(&smem.smem_free[st],
                                                        ph ^ 1u);
                }
                if (elected) {
                    cutlass::arch::ClusterTransactionBarrier::
                        arrive_and_expect_tx(&smem.tma_b[st], Spec::kTxAct);
                    cute::copy(
                        params.wo_b.tma_load_B.with(
                            smem.tma_b[st], uint16_t{0},
                            cute::TMA::CacheHintSm90::EVICT_LAST),
                        cute::get<0>(parts_b)(cute::_, 0, k, 0),
                        cute::get<1>(parts_b)(cute::_, (cute::_0{}, st)));
                    cute::copy(
                        params.wo_b.tma_load_SFB.with(
                            smem.tma_b[st], uint16_t{0},
                            cute::TMA::CacheHintSm90::EVICT_LAST),
                        cute::get<2>(parts_b)(cute::_, 0, k, 0),
                        cute::get<3>(parts_b)(cute::_, (cute::_0{}, st)));
                }
                if (++st == Spec::Stages) {
                    st = 0;
                    ph ^= 1u;
                    wrap = true;
                }
            }
        }
    } else if (warp == Spec::kMmaWarp) {
        cutlass::arch::warpgroup_reg_dealloc<88>();
        auto tmem_a = ML::init_tmem_tensors();
        auto tmem_b = ML::init_tmem_tensors();
        tmem_a.tmem_accumulators.data() = smem.tmem;
        tmem_b.tmem_accumulators.data() = smem.tmem + Spec::BN;
        const uint32_t sf_base = smem.tmem + 2 * Spec::BN;
        tmem_a.tmem_SFA.data() = sf_base;
        tmem_a.tmem_SFB.data() =
            sf_base +
            cutlass::detail::find_tmem_tensor_col_offset(tmem_a.tmem_SFA);
        const uint32_t sf_b_base =
            tmem_a.tmem_SFB.data().get() +
            cutlass::detail::find_tmem_tensor_col_offset(tmem_a.tmem_SFB);
        tmem_b.tmem_SFA.data() = sf_b_base;
        tmem_b.tmem_SFB.data() =
            sf_b_base +
            cutlass::detail::find_tmem_tensor_col_offset(tmem_b.tmem_SFA);

        typename Tr::TiledMma tiled_mma{};
        auto cta_mma = tiled_mma.get_slice(0);
        auto sA = cute::make_tensor(
            cute::make_smem_ptr(
                reinterpret_cast<cutlass::float_e4m3_t*>(smem.A)),
            typename Tr::SmemLayoutA{});
        auto sB = cute::make_tensor(
            cute::make_smem_ptr(
                reinterpret_cast<cutlass::float_e4m3_t*>(smem.B)),
            typename Tr::SmemLayoutB{});
        auto sSFA = cute::make_tensor(
            cute::make_smem_ptr(
                reinterpret_cast<cutlass::float_ue8m0_t*>(smem.SFA)),
            typename Tr::SmemLayoutSFA{});
        auto sSFB = cute::make_tensor(
            cute::make_smem_ptr(
                reinterpret_cast<cutlass::float_ue8m0_t*>(smem.SFB)),
            typename Tr::SmemLayoutSFB{});
        auto rA = cta_mma.make_fragment_A(sA);
        auto rB = cta_mma.make_fragment_B(sB);
        auto sfa_a = make_sf_copy<typename ML::UtccpOp>(sSFA, tmem_a.tmem_SFA);
        auto sfb_a = make_sf_copy<typename ML::UtccpOp>(sSFB, tmem_a.tmem_SFB);
        auto sfa_b = make_sf_copy<typename ML::UtccpOp>(sSFA, tmem_b.tmem_SFA);
        auto sfb_b = make_sf_copy<typename ML::UtccpOp>(sSFB, tmem_b.tmem_SFB);

        int st = 0;
        uint32_t ph = 0u;
        if (has_a) {
            tiled_mma.accumulate_ = cute::UMMA::ScaleOut::Zero;
#pragma unroll 1
            for (int k = 0; k < params.k_a; ++k) {
                cutlass::arch::ClusterBarrier::wait(&smem.tma_a[st], ph);
                cutlass::arch::ClusterBarrier::wait(&smem.tma_b[st], ph);
                mla::tcgen05_after_thread_sync();
                if (elected) {
                    copy_sf_stage(sfa_a, st);
                    copy_sf_stage(sfb_a, st);
                }
                CUTLASS_PRAGMA_UNROLL
                for (int kb = 0; kb < Tr::kItersK; ++kb) {
                    cute::gemm(
                        tiled_mma.with(tiled_mma.accumulate_,
                                       tmem_a.tmem_SFA(cute::_, cute::_, kb),
                                       tmem_a.tmem_SFB(cute::_, cute::_, kb)),
                        rA(cute::_, cute::_, kb, st),
                        rB(cute::_, cute::_, kb, st),
                        tmem_a.tmem_accumulators(cute::_, cute::_, cute::_,
                                                 cute::_0{}));
                    tiled_mma.accumulate_ = cute::UMMA::ScaleOut::One;
                }
                cutlass::arch::umma_arrive(&smem.smem_free[st]);
                if (++st == Spec::Stages) {
                    st = 0;
                    ph ^= 1u;
                }
            }
            cutlass::arch::umma_arrive(&smem.acc_a_full);
        }
        if (has_b) {
            tiled_mma.accumulate_ = cute::UMMA::ScaleOut::Zero;
#pragma unroll 1
            for (int k = 0; k < params.k_b; ++k) {
                cutlass::arch::ClusterBarrier::wait(&smem.tma_a[st], ph);
                cutlass::arch::ClusterBarrier::wait(&smem.tma_b[st], ph);
                mla::tcgen05_after_thread_sync();
                if (elected) {
                    copy_sf_stage(sfa_b, st);
                    copy_sf_stage(sfb_b, st);
                }
                CUTLASS_PRAGMA_UNROLL
                for (int kb = 0; kb < Tr::kItersK; ++kb) {
                    cute::gemm(
                        tiled_mma.with(tiled_mma.accumulate_,
                                       tmem_b.tmem_SFA(cute::_, cute::_, kb),
                                       tmem_b.tmem_SFB(cute::_, cute::_, kb)),
                        rA(cute::_, cute::_, kb, st),
                        rB(cute::_, cute::_, kb, st),
                        tmem_b.tmem_accumulators(cute::_, cute::_, cute::_,
                                                 cute::_0{}));
                    tiled_mma.accumulate_ = cute::UMMA::ScaleOut::One;
                }
                cutlass::arch::umma_arrive(&smem.smem_free[st]);
                if (++st == Spec::Stages) {
                    st = 0;
                    ph ^= 1u;
                }
            }
            cutlass::arch::umma_arrive(&smem.acc_b_full);
        }
    } else if (warp < Spec::EpiWgs * 4) {
        cutlass::arch::warpgroup_reg_alloc<208>();
        const int wg = warp / 4;
        const int w = warp % 4;
        const int tid = w * 32 + lane;
        constexpr uint32_t kHalfLanes = 16u << 16;
        constexpr int kVec = int(sizeof(uint4));

        if (params.use_pdl) {
            pdl_wait();
        }

        if (has_a) {
            constexpr int kRow = Spec::kEpiRowBytesA;  // 128 bytes
            constexpr int kRowVecs = kRow / kVec;      // 8
            constexpr int kWarpVecs = kRowVecs / 4;    // 2
            constexpr int kStores = (Spec::kChunk * kRowVecs < 128)
                                        ? (Spec::kChunk * kRowVecs)
                                        : 128;
            const auto vec_off_a = [](int r, int v) {
                return r * kRow + (v ^ (r % kMatRows)) * kVec;
            };
            const int st_off_a = vec_off_a(
                lane % kMatRows, w * kWarpVecs + (lane / kMatRows) % kWarpVecs);
            const int ld_row_a = tid / kRowVecs;
            const int ld_vec_a = tid % kRowVecs;
            const bool storer_a = tid < kStores;
            const int col0 = cta_id * Spec::BM;
            const int olora_kb = params.olora / mxfp8::kGroup;

            uint32_t g[Spec::kMyChunks][Spec::kLoads][kQuad];
            {
                const __nv_bfloat16* base =
                    params.gate + col0 + w * 32 + kMatRows * (lane % kQuad);
                CUTLASS_PRAGMA_UNROLL
                for (int i = 0; i < Spec::kMyChunks; ++i) {
                    const int row0 = (wg + i * Spec::EpiWgs) * Spec::kChunk;
                    CUTLASS_PRAGMA_UNROLL
                    for (int l = 0; l < Spec::kLoads; ++l) {
                        const int r = row0 + l * kMatRows + lane / kQuad;
                        const uint4 x =
                            (r < params.num_tokens)
                                ? __ldg(reinterpret_cast<const uint4*>(
                                      base + int64_t(r) * params.gate_ld))
                                : make_uint4(0u, 0u, 0u, 0u);
                        quad_transpose_4x4(x, lane, g[i][l]);
                        CUTLASS_PRAGMA_UNROLL
                        for (int q = 0; q < kQuad; ++q) {
                            g[i][l][q] = gate_sigmoid_bf16x2(g[i][l][q]);
                        }
                    }
                }
            }

            cutlass::arch::ClusterBarrier::wait(&smem.acc_a_full, 0u);
            mla::tcgen05_after_thread_sync();

            const uint32_t acc_a =
                smem.tmem + (static_cast<uint32_t>(w * 32) << 16);
            int buf_i = 0;
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < Spec::kMyChunks; ++i) {
                const int row0 = (wg + i * Spec::EpiWgs) * Spec::kChunk;
                uint32_t raw[Spec::kLoads][2][4];
                CUTLASS_PRAGMA_UNROLL
                for (int l = 0; l < Spec::kLoads; ++l) {
                    const uint32_t a = acc_a + row0 + l * kMatRows;
                    cute::SM100_TMEM_LOAD_16dp256b1x::copy(
                        a, raw[l][0][0], raw[l][0][1], raw[l][0][2],
                        raw[l][0][3]);
                    cute::SM100_TMEM_LOAD_16dp256b1x::copy(
                        a + kHalfLanes, raw[l][1][0], raw[l][1][1],
                        raw[l][1][2], raw[l][1][3]);
                }
                cutlass::arch::fence_view_async_tmem_load();

                __nv_bfloat162 v[Spec::kLoads][4];
                uint32_t m[Spec::kLoads];
                CUTLASS_PRAGMA_UNROLL
                for (int l = 0; l < Spec::kLoads; ++l) {
                    CUTLASS_PRAGMA_UNROLL
                    for (int j = 0; j < 4; ++j) {
                        const __nv_bfloat162 x = __floats2bfloat162_rn(
                            __uint_as_float(raw[l][j / 2][2 * (j % 2)]),
                            __uint_as_float(raw[l][j / 2][2 * (j % 2) + 1]));
                        uint32_t t;
                        cute::SM75_U32x1_MOVM_T::copy(g[i][l][j], t);
                        v[l][j] = __hmul2(
                            x, reinterpret_cast<const __nv_bfloat162&>(t));
                    }
                    m[l] = mxfp8::exp8_pair(mxfp8::abs_max<4>(v[l]));
                }
                CUTLASS_PRAGMA_UNROLL
                for (int x = kQuad; x < 32; x <<= 1) {
                    CUTLASS_PRAGMA_UNROLL
                    for (int l = 0; l < Spec::kLoads; ++l) {
                        m[l] = __vmaxu2(m[l], __shfl_xor_sync(~0u, m[l], x));
                    }
                }

                uint8_t* const buf = smem.epi_buf[wg][buf_i];
                uint8_t* const sf_buf = buf + Spec::kChunk * kRow;
                CUTLASS_PRAGMA_UNROLL
                for (int l = 0; l < Spec::kLoads; ++l) {
                    auto& dst = *reinterpret_cast<cute::uint128_t*>(
                        buf + st_off_a + l * kMatRows * kRow);
                    const uint32_t e_lo = mxfp8::scale_of_exp8(m[l] & 0xffffu);
                    const uint32_t e_hi = mxfp8::scale_of_exp8(m[l] >> 16);
                    const uint32_t sc_bits =
                        mxfp8::multiplier_bits(e_lo) |
                        (mxfp8::multiplier_bits(e_hi) << 16);
                    const __nv_bfloat162 sc =
                        reinterpret_cast<const __nv_bfloat162&>(sc_bits);
                    cute::SM100_U8x8_STSM_T::copy(
                        mxfp8::e4m3x4(v[l][0], v[l][1], sc),
                        mxfp8::e4m3x4(v[l][2], v[l][3], sc), dst);
                    if (lane < kMatRows) {
                        sf_buf[(l * kMatRows + 2 * (lane % kQuad) +
                                lane / kQuad) *
                                   4 +
                               w] =
                            static_cast<uint8_t>(lane < kQuad ? e_lo : e_hi);
                    }
                }
                cutlass::arch::NamedBarrier::sync(128, kEpiWgBarBase + wg);

                if (storer_a && row0 + ld_row_a < params.num_tokens) {
                    const uint4 out_vec = *reinterpret_cast<const uint4*>(
                        buf + vec_off_a(ld_row_a, ld_vec_a));
                    *reinterpret_cast<uint4*>(params.olora_fp8 +
                                              int64_t(row0 + ld_row_a) *
                                                  params.olora +
                                              col0 + ld_vec_a * kVec) = out_vec;
                }
                if (tid < Spec::kChunk && row0 + tid < params.num_tokens) {
                    const uint32_t sf_w =
                        *reinterpret_cast<const uint32_t*>(sf_buf + tid * 4);
                    *reinterpret_cast<uint32_t*>(
                        params.olora_sf +
                        mxfp8::sf_atom_offset(row0 + tid, col0 / mxfp8::kGroup,
                                              olora_kb)) = sf_w;
                }
                if constexpr (Spec::kEpiBufCount > 1) {
                    buf_i ^= 1;
                }
            }

            if (wg == 0 && tid >= params.num_tokens && tid < params.t_sf) {
                *reinterpret_cast<uint32_t*>(
                    params.olora_sf +
                    mxfp8::sf_atom_offset(tid, col0 / mxfp8::kGroup,
                                          olora_kb)) = 0u;
            }

            mla::fence_proxy_async_global();
            cutlass::arch::NamedBarrier::sync(256, kEpiAllBar);
            if (wg == 0 && tid == 0) {
                gmem_st_one_release(params.flags + cta_id);
            }
        }

        if (has_b) {
            constexpr int kRow = Spec::kEpiRowBytesB;  // 256 bytes
            constexpr int kRowVecs = kRow / kVec;      // 16
            constexpr int kWarpVecs = kRowVecs / 4;    // 4
            constexpr int kVecs = Spec::kChunk * kRowVecs / 128;
            const auto vec_off_b = [](int r, int v) {
                return r * kRow + (v ^ (r % kMatRows)) * kVec;
            };
            const int st_off_b = vec_off_b(
                lane % kMatRows, w * kWarpVecs + (lane / kMatRows) % kWarpVecs);
            const int ld_row_b = tid / kRowVecs;
            const int ld_vec_b = tid % kRowVecs;
            const int col0 = cta_id * Spec::BM;

            cutlass::arch::ClusterBarrier::wait(&smem.acc_b_full, 0u);
            mla::tcgen05_after_thread_sync();

            const uint32_t acc_b =
                smem.tmem + Spec::BN + (static_cast<uint32_t>(w * 32) << 16);
            int buf_i = 0;
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < Spec::kMyChunks; ++i) {
                const int row0 = (wg + i * Spec::EpiWgs) * Spec::kChunk;
                uint32_t raw[Spec::kLoads][2][4];
                CUTLASS_PRAGMA_UNROLL
                for (int l = 0; l < Spec::kLoads; ++l) {
                    const uint32_t a = acc_b + row0 + l * kMatRows;
                    cute::SM100_TMEM_LOAD_16dp256b1x::copy(
                        a, raw[l][0][0], raw[l][0][1], raw[l][0][2],
                        raw[l][0][3]);
                    cute::SM100_TMEM_LOAD_16dp256b1x::copy(
                        a + kHalfLanes, raw[l][1][0], raw[l][1][1],
                        raw[l][1][2], raw[l][1][3]);
                }
                cutlass::arch::fence_view_async_tmem_load();

                uint8_t* const buf = smem.epi_buf[wg][buf_i];
                CUTLASS_PRAGMA_UNROLL
                for (int l = 0; l < Spec::kLoads; ++l) {
                    uint32_t u[4];
                    CUTLASS_PRAGMA_UNROLL
                    for (int j = 0; j < 4; ++j) {
                        const __nv_bfloat162 x = __floats2bfloat162_rn(
                            __uint_as_float(raw[l][j / 2][2 * (j % 2)]),
                            __uint_as_float(raw[l][j / 2][2 * (j % 2) + 1]));
                        u[j] = reinterpret_cast<const uint32_t&>(x);
                    }
                    auto& dst = *reinterpret_cast<cute::uint128_t*>(
                        buf + st_off_b + l * kMatRows * kRow);
                    cute::SM90_U16x8_STSM_T::copy(u[0], u[1], u[2], u[3], dst);
                }
                cutlass::arch::NamedBarrier::sync(128, kEpiWgBarBase + wg);

                CUTLASS_PRAGMA_UNROLL
                for (int j = 0; j < kVecs; ++j) {
                    const int r = ld_row_b + j * (128 / kRowVecs);
                    if (row0 + r < params.num_tokens) {
                        const uint4 out_vec = *reinterpret_cast<const uint4*>(
                            buf + vec_off_b(r, ld_vec_b));
                        *reinterpret_cast<uint4*>(
                            params.out + int64_t(row0 + r) * params.hidden +
                            col0 + ld_vec_b * 8) = out_vec;
                    }
                }
                if constexpr (Spec::kEpiBufCount > 1) {
                    buf_i ^= 1;
                }
            }
        }
    } else {
        cutlass::arch::warpgroup_reg_dealloc<88>();
    }

    __syncthreads();
    if (warp == 0) {
        cute::TMEM::Allocator1Sm().release_allocation_lock();
        cute::TMEM::Allocator1Sm().free(smem.tmem, Spec::kTmemCols);
    }
}

}  // namespace halops::gated_proj
