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

#include <numeric>

#include "common/mx_quant.cuh"
#include "kernel/gemm/gemm_tile.cuh"
#include "kernel/gemm/utils.cuh"

namespace halops {

struct GemmParams {
    void *__restrict__ ptr_a = nullptr;
    void *__restrict__ ptr_b = nullptr;
    void *__restrict__ ptr_c = nullptr;
    void *__restrict__ ptr_d = nullptr;
    void *__restrict__ ptr_sfa = nullptr;
    void *__restrict__ ptr_sfb = nullptr;
    float const *ptr_alpha = nullptr;
    int m = 0;
    int n = 0;
    int k = 0;
    int num_experts = 1;
    int max_m_per_expert = 0;
    int *__restrict__ masked_m = nullptr;
    int *__restrict__ expert_ids = nullptr;
    bool use_pdl = false;
    // Batch D layout: false = [M, B * N] (default), true = [B, M, N].
    bool batch_out_bmn = false;
    void *__restrict__ ptr_sfd = nullptr;
    void const *__restrict__ ptr_gate = nullptr;
    int64_t gate_ld = 0;
    SituCoef situ;
};

template <class AccTensor, class SfaTensor, class SfbTensor>
struct TmemStorage {
    AccTensor tmem_accumulators;
    SfaTensor tmem_SFA;
    SfbTensor tmem_SFB;
};

template <typename TypeA_ = cutlass::float_e4m3_t,
          typename TypeB_ = cutlass::float_e4m3_t,
          typename TypeC_ = cutlass::bfloat16_t,
          typename TypeD_ = cutlass::bfloat16_t,
          typename TypeSF_ = cutlass::float_ue4m3_t,
          typename TypeAccumulate_ = float,
          typename KernelConfig_ = GemmKernelConfig, bool NarrowA_ = false,
          bool UsePdl_ = false>
struct GemmKernelTraits {
    using TypeA = TypeA_;
    using TypeB = TypeB_;
    using TypeC = TypeC_;
    using TypeD = TypeD_;
    using TypeSF = TypeSF_;
    using TypeAccumulate = TypeAccumulate_;

    static constexpr KernelMode KernelType = KernelConfig_::KernelType;
    static constexpr int KPrologueStages = KernelConfig_::KPrologueStages;
    static constexpr int KEpilogueStages = KernelConfig_::KEpilogueStages;
    static constexpr int KTmemOverlapCols = KernelConfig_::KTmemOverlapCols;
    static constexpr bool UseTileSwizzle = KernelConfig_::UseTileSwizzle;
    static constexpr int KBlockM = KernelConfig_::KBlockM;
    static constexpr int KBlockN = KernelConfig_::KBlockN;
    static constexpr int KBlockK = KernelConfig_::KBlockK;
    static constexpr bool AddBias = KernelConfig_::AddBias;
    static constexpr bool SwapAB = KernelConfig_::SwapAB;
    static constexpr bool HasAlpha = KernelConfig_::HasAlpha;
    static constexpr bool KDenseW8A8MXFP8 =
        KernelType == KernelMode::Dense && !AddBias && !KernelConfig_::KIsFP4;
    static constexpr bool KIsDense =
        KernelType == KernelMode::Dense && !AddBias;
    static constexpr int KMaxAlphaExperts = 256;
    static constexpr bool IsPairUmma = KernelConfig_::IsPairUmma;
    static constexpr int KNumCTA = IsPairUmma ? 2 : 1;
    static constexpr int KClusterM = KernelConfig_::KClusterM;
    static constexpr int KClusterN = KernelConfig_::KClusterN;
    // KNumCTA 1: cta_group::1 UMMA; 2: pair-UMMA (2x1SM, cta_group::2).
    // MMA K step: 64 for FP4, 32 for FP8, 16 for BF16.
    static constexpr bool KIsFP4 = KernelConfig_::KIsFP4;
    static constexpr bool KIsBF16 = KernelConfig_::KIsBF16;
    static constexpr bool KDualM = KernelConfig_::KDualM;
    static constexpr int KGroupM = KernelConfig_::KGroupM;
    static constexpr bool KBF16TmaStore = KernelConfig_::KBF16TmaStore;
    static constexpr bool KEvictDFirst = KernelConfig_::KEvictDFirst;
    static_assert(!KEvictDFirst || KBF16TmaStore);
    static constexpr bool KShortK224 = KernelConfig_::KShortK224;
    static constexpr unsigned KStoreTransitions =
        KernelConfig_::KStoreTransitions;
    static constexpr bool KStaggerStores = KStoreTransitions != 0;
    static constexpr int KMixedRows = KernelConfig_::KMixedRows;
    static constexpr bool KMixedN = KMixedRows != 0;
    static_assert(!KMixedN || KMixedRows == 8 ||
                  (KMixedRows == 16 && KStoreTransitions == 7));
    static_assert(!KMixedN ||
                  ((KStoreTransitions == 3 || KStoreTransitions == 7) &&
                   KPrologueStages == 7 && KEpilogueStages == 2 &&
                   KBlockN == 224));
    static constexpr int KLastWaveN =
        KMixedN ? (KStoreTransitions == 7 ? 160 : 192) : KBlockN;
    static_assert(!KStaggerStores || (KShortK224 && KBlockK == 64));
    static constexpr bool KDirectGrid = KernelConfig_::KDirectGrid;
    static constexpr bool KDirect112 = KDirectGrid && KBlockN == 112;
    static constexpr bool KSmallDirect =
        KDirectGrid && KNumCTA == 1 &&
        ((KBlockM == 64 && ((KBlockN == 32 && KPrologueStages == 18) ||
                            (KBlockN == 64 && (KPrologueStages == 12 ||
                                               KPrologueStages == 13)))) ||
         (KBlockM == 128 && ((KBlockN == 64 && KPrologueStages == 9) ||
                             (KBlockN == 128 && KPrologueStages == 6))));
    static constexpr int KRowTma96N = KernelConfig_::KRowTma96N;
    static constexpr bool KRowTma96 = KRowTma96N != 0;
    static_assert(!KRowTma96 ||
                  (KDirectGrid && KNumCTA == 2 && KBlockM == 128 &&
                   KBlockN == 96 && KBlockK == 64 && KPrologueStages == 16 &&
                   KernelConfig_::KForceEpiNPredicate &&
                   KernelConfig_::KEvictBFirst));
    // The original direct 128x96 pair also needs the cluster barrier
    // before the two-CTA TMEM allocation. Keep its TMA descriptors.
    static constexpr bool KOverlapTmemAlloc =
        KSmallDirect || KDirect112 || KRowTma96 ||
        (KDirectGrid && KBlockM == 128 && KBlockN == 96 &&
         !KernelConfig_::KEvictBFirst);
    static_assert(!KSmallDirect || (KNumCTA == 1 && KBlockK == 64));
    // The 13-stage tile has room for 15 B panels. Direct 256x112 loads
    // B one step ahead of A. Both allocate one barrier per B stage.
    static constexpr int KBStages = KSmallDirect && KPrologueStages == 13
                                        ? 15
                                        : KPrologueStages + int(KDirect112);
    static_assert(!KDirect112 ||
                  (KBlockM == 256 && KBlockK == 64 && KNumCTA == 2 &&
                   KPrologueStages == 9 && KernelConfig_::KForceEpiNPredicate &&
                   KernelConfig_::KEpilogueWarpGroupsOverride == 1));
    static constexpr bool KEvictBFirst = KernelConfig_::KEvictBFirst;
    static constexpr bool KEvictAFirst = KernelConfig_::KEvictAFirst;
    static_assert(!KEvictAFirst ||
                  (KIsDense && KIsBF16 && SwapAB && KNumCTA == 1));
    static_assert(!KEvictBFirst ||
                  ((KDirectGrid || KStaggerStores) && IsPairUmma));
    static constexpr bool KLongK224 = KernelConfig_::KLongK224;
    static_assert(!KLongK224 ||
                  (KDirectGrid && KEvictBFirst && KBlockM == 256 &&
                   KBlockN == 224 && KBlockK == 128 && KPrologueStages == 3));
    static_assert(!KDirectGrid ||
                  (KIsDense && KIsBF16 && !SwapAB && !HasAlpha && !KDualM &&
                   KGroupM == 1 && !KBF16TmaStore && KClusterM == KNumCTA &&
                   KClusterN == 1 && !UseTileSwizzle && KTmemOverlapCols == 0 &&
                   KEpilogueStages == 1 &&
                   KernelConfig_::KEpiOp == EpilogueOp::Identity));
    static_assert(!KBF16TmaStore ||
                  (KIsDense && KIsBF16 && !SwapAB && !HasAlpha && !KDualM &&
                   (KGroupM == 1 || KGroupM == 16) && IsPairUmma &&
                   KClusterM == 2 && KClusterN == 1 && KBlockM == 256 &&
                   KBlockN == 256 && !KernelConfig_::KForceEpiNPredicate &&
                   KernelConfig_::KEpiOp == EpilogueOp::Identity));
    static_assert(KGroupM == 1 ||
                  (KGroupM > 1 && KIsDense && KIsBF16 && !SwapAB &&
                   !UseTileSwizzle && !KDualM && IsPairUmma && KClusterM == 2 &&
                   KClusterN == 1));
    static constexpr int KMTiles = KDualM ? 2 : 1;
    static constexpr int KScheduledM = KMTiles * KBlockM;
    static_assert(!KDualM ||
                  (KIsBF16 && KIsDense && !SwapAB && IsPairUmma &&
                   KClusterM == 2 && KClusterN == 1 && KBlockM == 256 &&
                   (KBlockN == 256 || KBlockN == 224) && KBlockK == 64 &&
                   KEpilogueStages == 2 && KTmemOverlapCols == 0 &&
                   !UseTileSwizzle &&
                   KernelConfig_::KEpiOp == EpilogueOp::Identity));
    // Narrow the A TMA box to the real M below KBlockM (the UMMA still reads
    // KBlockM rows; the epilogue drops D past M).
    static constexpr bool KNarrowA =
        NarrowA_ &&
        (KDenseW8A8MXFP8 || (KernelType == KernelMode::Batch && !AddBias)) &&
        !KIsBF16 && !SwapAB && !IsPairUmma && !KernelConfig_::KIsFP4 &&
        KBlockK == 128;
    static constexpr bool KUsePdl = UsePdl_;
    static constexpr int KMmaK = KIsFP4 ? 64 : (KIsBF16 ? 16 : 32);
    // Stream-K partials require non-SwapAB traversal and unpredicated N.
    static constexpr bool KSupportsStreamK =
        KernelType == KernelMode::Dense && KIsBF16 && !AddBias && !HasAlpha &&
        !SwapAB && !KDirectGrid && !KDualM && KGroupM == 1 && !KBF16TmaStore &&
        (KBlockN % 128 == 0 || KBlockN == 32 || KBlockN == 64) &&
        !KernelConfig_::KForceEpiNPredicate;
    static constexpr int kItersK = KBlockK / KMmaK;
    static constexpr bool KBFp4Unpack =
        !KIsFP4 && cute::sizeof_bits_v<TypeB> == 4;
    using TypeB_Mma =
        cute::conditional_t<KBFp4Unpack,
                            cutlass::detail::float_e2m1_unpacksmem_t, TypeB>;
    using TypeB_Smem = cute::conditional_t<KBFp4Unpack, uint8_t, TypeB>;
    static constexpr bool KAFp4Unpack =
        !KIsFP4 && cute::sizeof_bits_v<TypeA> == 4;
    using TypeA_Mma =
        cute::conditional_t<KAFp4Unpack,
                            cutlass::detail::float_e2m1_unpacksmem_t, TypeA>;
    using TypeA_Smem = cute::conditional_t<KAFp4Unpack, uint8_t, TypeA>;
    static constexpr EpilogueOp KEpiOp = KernelConfig_::KEpiOp;
    static constexpr bool KQuantD = IsQuantOp(KEpiOp);
    static constexpr bool KGateSigmoid =
        KEpiOp == EpilogueOp::SigmoidGateMulQuant;
    static constexpr bool KGateMul =
        KEpiOp == EpilogueOp::GateMulQuant || KGateSigmoid;
    static constexpr bool KGlu = KEpiOp == EpilogueOp::SituQuant;
    static constexpr int KAccColsPerOut = KGlu ? 2 : 1;
    static constexpr int KQuantAccCols = KAccColsPerOut * mxfp8::kGroup;
    // Epilogue warp groups split N: 1 for bf16 SwapAB (small N) and for a
    // quantized tile narrower than two quant groups, 2 otherwise.
    static constexpr int KEpilogueWarpGroupCount =
        KernelConfig_::KEpilogueWarpGroupsOverride != 0
            ? KernelConfig_::KEpilogueWarpGroupsOverride
            : (((SwapAB && !KQuantD) ||
                (KQuantD && !SwapAB && KBlockN < 2 * KQuantAccCols))
                   ? 1
                   : 2);
    static constexpr int KEpilogueWarpStartId = 0;
    static constexpr int KEpilogueWarpEndId = KEpilogueWarpGroupCount * 4 - 1;
    static constexpr int KLoadABWarpId = KEpilogueWarpEndId + 1;
    static constexpr int KMmaWarpId = KLoadABWarpId + 1;
    static constexpr int KLoadCWarpId = KMmaWarpId + 1;
    static constexpr int KNumWarp = get_num_warps(KLoadCWarpId, AddBias);
    static constexpr int KThreads = 32 * KNumWarp;
    static constexpr int KNumRegsEpilogue = KernelConfig_::KNumRegsEpilogue;
    static constexpr bool SkipTmemFence = KernelConfig_::SkipTmemFence;
    static constexpr int KNumRegsOther = 88;
    // Redistribute BF16 registers to avoid a flat per-warp epilogue budget.
    static constexpr bool KRedistributeRegs =
        KIsBF16 ? (!KDirectGrid && KNumWarp >= 8 &&
                   (!SwapAB || KernelType == KernelMode::Dense))
                : KEpilogueWarpGroupCount != 1;

    using TileShape =
        cute::Shape<cute::Int<KBlockM>, cute::Int<KBlockN>, cute::Int<KBlockK>>;
    using ClusterShape_MNK =
        cute::Shape<cute::Int<KClusterM>, cute::Int<KClusterN>, cute::Int<1>>;
    // Per-CTA output tile: each CTA of a pair-UMMA owns KBlockM / 2 rows.
    using EpilogueTile =
        cute::Shape<cute::Int<KBlockM / KNumCTA>, cute::Int<KBlockN>>;
    static constexpr int KEpiComputeN = KBlockN / KEpilogueWarpGroupCount;
    static_assert(!KShortK224 ||
                  (KIsBF16 && KIsDense && !SwapAB && !HasAlpha && !KDualM &&
                   !KDirectGrid && !KBF16TmaStore && !KSupportsStreamK &&
                   !UseTileSwizzle && KTmemOverlapCols == 0 && KGroupM == 1 &&
                   KNumCTA == 2 && KClusterM == 2 && KClusterN == 1 &&
                   KBlockM == 256 && KBlockN == 224 && KEpiComputeN == 112 &&
                   KernelConfig_::KEpiOp == EpilogueOp::Identity));
    using EpiComputeTile =
        cute::Shape<cute::Int<KBlockM / KNumCTA>, cute::Int<KEpiComputeN>>;
    // Overlap widths need 16-column alignment;
    // fallback sub-tiles must fill a 256-bit store.
    static constexpr bool KEpiNIsSingleAtom =
        (KEpiComputeN == 16 || KEpiComputeN == 32 || KEpiComputeN == 64 ||
         KEpiComputeN == 128);
    static constexpr bool KEpiComputeNHasAtom =
        KEpiNIsSingleAtom || KEpiComputeN == 8;
    // Keep both N halves of the 128-row pair's 2x2 layout together.
    // The 256-row pairs also use a single partition to avoid repeated
    // 16-column epilogue iterations. Both paths mask the last vector stores.
    static constexpr bool KPairNGuard =
        KIsBF16 && KIsDense && !SwapAB && KNumCTA == 2 &&
        KernelConfig_::KForceEpiNPredicate &&
        ((KBlockM == 128 && (KBlockN == 96 || KBlockN == 128 ||
                             KBlockN == 192 || KBlockN == 224)) ||
         (KBlockM == 256 && (KBlockN == 112 || KBlockN == 176)));
    static_assert(!KPairNGuard || (KEpiComputeN == KBlockN && !AddBias &&
                                   KTmemOverlapCols == 0 && !KDualM));
    static constexpr int KSubTileN =
        KIsBF16 ? (KTmemOverlapCols != 0
                       ? 16
                       : (KEpiNIsSingleAtom || KPairNGuard
                              ? KEpiComputeN
                              : (KEpiComputeN % 32 == 0 ? 32 : 16)))
                : ((KTmemOverlapCols == 0 && KEpiComputeNHasAtom) ? KEpiComputeN
                                                                  : 16);
    static_assert(!KIsBF16 || KEpiNIsSingleAtom || KPairNGuard ||
                      !(KNumCTA == 2 && KBlockM == 128),
                  "2x2 TMEM stores must preserve the (N/2, 2) partition");
    using OverlapComputeTile = cute::conditional_t<
        KSubTileN == KEpiComputeN, EpiComputeTile,
        cute::Shape<cute::Int<KBlockM / KNumCTA>, cute::Int<KSubTileN>>>;
    // Overlap region fits one TMEM load (widths with a hardware op), so MMA can
    // resume right after T2R; other widths (e.g. 48) interleave per sub-tile.
    static constexpr bool KOverlapSingleLoad =
        (KTmemOverlapCols > 0) &&
        (KTmemOverlapCols == 16 || KTmemOverlapCols == 32 ||
         KTmemOverlapCols == 64 || KTmemOverlapCols == 128);

    // tcgen05.alloc requires power-of-two columns in [32, 512].
    // Keep the full allocation for SF storage or overlapping accumulator
    // stages.
    static constexpr int KAccTmemColumns = KEpilogueStages * KBlockN;
    static constexpr int round_up_tmem_columns(int v) {
        int r = 32;
        while (r < v) {
            r *= 2;
        }
        return r > 512 ? 512 : r;
    }
    static constexpr int KTmemColumns =
        (KIsBF16 && KTmemOverlapCols == 0)
            ? round_up_tmem_columns(KAccTmemColumns)
            : 512;

    static constexpr int KEpiCtaM = KBlockM / KNumCTA;
    static_assert(KEpiCtaM == 64 || KEpiCtaM == 128,
                  "UMMA accumulators support 64 or 128 rows per CTA only "
                  "(mma_traits_sm100.hpp:502).");
    static_assert(KEpiCtaM == 128 || KEpiComputeN >= 32,
                  "CtaM==64 needs a 16dp TMEM load atom, whose N repeat count "
                  "is half the 32dp one; KEpiComputeN < 32 would land on "
                  "16dp32b8x, which cannot fill SM100_STORE_256bit.");

    // 1CTA M=64: 16dp; 2CTA M=128: 2x2, N/2 columns.
    // 2CTA M=256: 4x1, N columns.
    static constexpr bool KIs2SmHalfM = (KNumCTA == 2) && (KEpiCtaM == 64);
    static constexpr int KEpiTmemDp =
        (KNumCTA == 1 && KEpiCtaM == 64) ? 16 : 32;
    static_assert(!KIs2SmHalfM || KEpiComputeN == KBlockN,
                  "2SM accumulators with KBlockM=128 use the 2x2 TMEM layout, "
                  "whose second N half sits on datapaths 64-127; the epilogue "
                  "tile must cover the full KBlockN (set "
                  "KEpilogueWarpGroupsOverride = 1) or warps 2/3 address "
                  "outside the tile and the output is silently wrong.");

    using CopyOpT2R = cute::conditional_t<
        KEpiTmemDp == 16,
        cute::conditional_t<
            KEpiComputeN == 128, cute::SM100_TMEM_LOAD_16dp32b64x,
            cute::conditional_t<KEpiComputeN == 64,
                                cute::SM100_TMEM_LOAD_16dp32b32x,
                                cute::SM100_TMEM_LOAD_16dp32b16x>>,
        cute::conditional_t<
            KIs2SmHalfM,
            cute::conditional_t<
                KEpiComputeN == 128, cute::SM100_TMEM_LOAD_32dp32b64x,
                cute::conditional_t<KEpiComputeN == 64,
                                    cute::SM100_TMEM_LOAD_32dp32b32x,
                                    cute::SM100_TMEM_LOAD_32dp32b16x>>,
            cute::conditional_t<
                KEpiComputeN == 128, cute::SM100_TMEM_LOAD_32dp32b128x,
                cute::conditional_t<
                    KEpiComputeN == 64, cute::SM100_TMEM_LOAD_32dp32b64x,
                    cute::conditional_t<
                        KEpiComputeN == 32, cute::SM100_TMEM_LOAD_32dp32b32x,
                        cute::conditional_t<
                            KEpiComputeN == 8, cute::SM100_TMEM_LOAD_32dp32b8x,
                            cute::SM100_TMEM_LOAD_32dp32b16x>>>>>>;
    // 16dp and 2x2 use N/2 TMEM columns per sub-tile.
    static constexpr int KSubTileTmemCols =
        (KEpiTmemDp == 16 || KIs2SmHalfM) ? KSubTileN / 2 : KSubTileN;
    using CopyOpT2R_SubWide = cute::conditional_t<
        KEpiTmemDp == 16,
        cute::conditional_t<
            KSubTileTmemCols == 64, cute::SM100_TMEM_LOAD_16dp32b64x,
            cute::conditional_t<
                KSubTileTmemCols == 32, cute::SM100_TMEM_LOAD_16dp32b32x,
                cute::conditional_t<KSubTileTmemCols == 16,
                                    cute::SM100_TMEM_LOAD_16dp32b16x,
                                    cute::SM100_TMEM_LOAD_16dp32b8x>>>,
        cute::conditional_t<
            KSubTileTmemCols == 128, cute::SM100_TMEM_LOAD_32dp32b128x,
            cute::conditional_t<
                KSubTileTmemCols == 64, cute::SM100_TMEM_LOAD_32dp32b64x,
                cute::conditional_t<
                    KSubTileTmemCols == 32, cute::SM100_TMEM_LOAD_32dp32b32x,
                    cute::conditional_t<KSubTileTmemCols == 16,
                                        cute::SM100_TMEM_LOAD_32dp32b16x,
                                        cute::SM100_TMEM_LOAD_32dp32b8x>>>>>;
    using CopyOpT2R_Sub = cute::conditional_t<
        !KIsBF16,
        cute::conditional_t<KSubTileN == KEpiComputeN, CopyOpT2R,
                            cute::SM100_TMEM_LOAD_32dp32b16x>,
        cute::conditional_t<
            KTmemOverlapCols == 0,
            cute::conditional_t<KEpiNIsSingleAtom || KPairNGuard, CopyOpT2R,
                                CopyOpT2R_SubWide>,
            cute::conditional_t<KEpiTmemDp == 16,
                                cute::SM100_TMEM_LOAD_16dp32b8x,
                                cute::SM100_TMEM_LOAD_32dp32b16x>>>;

    static_assert(!KIsBF16 || KEpiComputeN % KSubTileN == 0,
                  "the epilogue sub-tile loop must cover KEpiComputeN exactly");
    static_assert(!KIsBF16 || KEpiNIsSingleAtom || KTmemOverlapCols != 0 ||
                      KSubTileTmemCols % 16 == 0,
                  "KEpiComputeN outside {16,32,64,128} falls through to the "
                  "16-column atom; make_tmem_copy can only replicate that over "
                  "the tile when the tile's TMEM column count is a multiple of "
                  "16. Widen the table before using such a width.");

    // The guarded pair masks individual 256-bit stores within the last tile.
    static constexpr int KPredicatedNAlignment = KPairNGuard ? 64 : KSubTileN;
    static constexpr bool KEpiNeedsNPredicate =
        KIsBF16 && (((KBlockN & (KBlockN - 1)) != 0) ||
                    KernelConfig_::KForceEpiNPredicate);

    // Scale-factor vector size: 16 = NVFP4, 32 = MXFP4.
    static constexpr int KSFVecSize = KernelConfig_::KSfVecSize;

    using MMA_T = cute::conditional_t<
        KIsBF16,
        cute::conditional_t<
            KNumCTA == 1,
            cute::SM100_MMA_F16BF16_SS<
                TypeA_Mma, TypeB_Mma, TypeAccumulate_,
                cute::get<0>(TileShape{}), cute::get<1>(TileShape{}),
                cute::UMMA::Major::K, cute::UMMA::Major::K>,
            cute::SM100_MMA_F16BF16_2x1SM_SS<
                TypeA_Mma, TypeB_Mma, TypeAccumulate_,
                cute::get<0>(TileShape{}), cute::get<1>(TileShape{}),
                cute::UMMA::Major::K, cute::UMMA::Major::K>>,
        cute::conditional_t<
            KIsFP4,
            cute::conditional_t<
                KNumCTA == 1,
                cute::SM100_MMA_MXF4_SS<
                    TypeA_Mma, TypeB_Mma, TypeAccumulate_, TypeSF,
                    cute::get<0>(TileShape{}), cute::get<1>(TileShape{}),
                    KSFVecSize, cute::UMMA::Major::K, cute::UMMA::Major::K>,
                cute::SM100_MMA_MXF4_2x1SM_SS<
                    TypeA_Mma, TypeB_Mma, TypeAccumulate_, TypeSF,
                    cute::get<0>(TileShape{}), cute::get<1>(TileShape{}),
                    KSFVecSize, cute::UMMA::Major::K, cute::UMMA::Major::K>>,
            cute::conditional_t<
                KNumCTA == 1,
                cute::SM100_MMA_MXF8F6F4_SS<
                    TypeA_Mma, TypeB_Mma, TypeAccumulate_, TypeSF,
                    cute::get<0>(TileShape{}), cute::get<1>(TileShape{}),
                    cute::UMMA::Major::K, cute::UMMA::Major::K>,
                cute::SM100_MMA_MXF8F6F4_2x1SM_SS<
                    TypeA_Mma, TypeB_Mma, TypeAccumulate_, TypeSF,
                    cute::get<0>(TileShape{}), cute::get<1>(TileShape{}),
                    cute::UMMA::Major::K, cute::UMMA::Major::K>>>>;
    using TiledMma = decltype(cute::make_tiled_mma(MMA_T{}));

    CUTE_STATIC_ASSERT_V(cute::evenly_divides(TileShape{},
                                              cute::tile_shape(TiledMma{})),
                         "Static cluster shape used: TileShape should be "
                         "evenly divided by TiledMma");

    // BF16 uses a type-only MXF4 SF atom: 64/16 matches the 4-in-K layout.
    // A fixed dummy tile keeps block-scaled constraints out of BF16 tiles.
    static constexpr int KSFDummyM = KNumCTA == 1 ? 128 : 256;
    using SFTileShape = cute::conditional_t<
        KIsBF16,
        cute::Shape<cute::Int<KSFDummyM>, cute::Int<128>, cute::Int<64>>,
        TileShape>;
    using DummySFMma_T = cute::conditional_t<
        KNumCTA == 1,
        cute::SM100_MMA_MXF4_SS<cutlass::float_e2m1_t, cutlass::float_e2m1_t,
                                TypeAccumulate_, cutlass::float_ue4m3_t,
                                cute::get<0>(SFTileShape{}),
                                cute::get<1>(SFTileShape{}), 16,
                                cute::UMMA::Major::K, cute::UMMA::Major::K>,
        cute::SM100_MMA_MXF4_2x1SM_SS<
            cutlass::float_e2m1_t, cutlass::float_e2m1_t, TypeAccumulate_,
            cutlass::float_ue4m3_t, cute::get<0>(SFTileShape{}),
            cute::get<1>(SFTileShape{}), 16, cute::UMMA::Major::K,
            cute::UMMA::Major::K>>;
    using TiledMmaForSF =
        cute::conditional_t<KIsBF16, decltype(make_tiled_mma(DummySFMma_T{})),
                            TiledMma>;

    // Unaligned-N SFB uses 128-row atoms, independent of the GEMM tile width.
    using MMA_SF_T = cute::conditional_t<
        KIsBF16 || SwapAB || KBlockN % 128 == 0,
        typename TiledMmaForSF::MMA_ScaleFactor,
        cute::conditional_t<
            KIsFP4,
            cute::SM100_MMA_MXF4_SS<TypeA_Mma, TypeB_Mma, TypeAccumulate_,
                                    TypeSF, KBlockM / KNumCTA, 128, KSFVecSize,
                                    cute::UMMA::Major::K, cute::UMMA::Major::K>,
            cute::SM100_MMA_MXF8F6F4_SS<TypeA_Mma, TypeB_Mma, TypeAccumulate_,
                                        TypeSF, KBlockM / KNumCTA, 128,
                                        cute::UMMA::Major::K,
                                        cute::UMMA::Major::K>>>;
    using TiledMma_SF = cute::TiledMMA<
        cute::MMA_Atom<MMA_SF_T>,
        cute::Layout<cute::Shape<cute::_1, cute::_1, cute::_1>>,
        cute::Tile<cute::Underscore, cute::Underscore, cute::Underscore>>;

    using FrgTypeSFA = typename TiledMmaForSF::FrgTypeSFA;
    using FrgTypeSFB = typename TiledMmaForSF::FrgTypeSFB;

    using AtomThrShapeMNK =
        cute::Shape<decltype(cute::shape<0>(
                        typename TiledMma::ThrLayoutVMNK{})),
                    cute::_1, cute::_1>;
    using CtaShape_MNK =
        decltype(cute::shape_div(TileShape{}, AtomThrShapeMNK{}));
    using SFCtaShape_MNK =
        decltype(cute::shape_div(SFTileShape{}, AtomThrShapeMNK{}));

    static constexpr uint32_t SFVectorSize = TiledMmaForSF::SFVecSize;
    using Sm1xxBlkScaledConfig =
        cutlass::detail::Sm1xxBlockScaledConfig<SFVectorSize>;
    using Blk_MN = typename Sm1xxBlkScaledConfig::Blk_MN;
    static constexpr bool IsCtaNSmall =
        cute::size<1>(CtaShape_MNK{}) < Blk_MN{};
    static constexpr int IsCtaN64 = cute::size<1>(CtaShape_MNK{}) == 64;
    // Unaligned SFB uses a whole-atom load window and an offset MMA address.
    // One TMEM column covers 32 SF rows.
    static constexpr bool IsSfbUnaligned =
        !KIsBF16 && !KIsFP4 && (!SwapAB || KernelConfig_::KSwapSfbRun) &&
        KBlockN > 128 && KBlockN % 128 != 0;
    static_assert(!IsSfbUnaligned || KBlockN % 32 == 0,
                  "unaligned SFB tiles need KBlockN % 32 == 0");
    // Used when BLOCK_N=224.
    static constexpr bool IsSfbRowShift =
        IsSfbUnaligned && KBlockN % kSfbRowShiftAlign != 0;
    static constexpr int KSfbTransposeWarpId = KLoadCWarpId;
    static constexpr int KSfbTransposeWarps = KNumWarp - KSfbTransposeWarpId;
    static_assert(!IsSfbRowShift || (!AddBias && KSfbTransposeWarps >= 1),
                  "the 224-column SFB rewrite needs the idle bias-loader warp");
    static constexpr int KSfbMaxOffset =
        !IsSfbUnaligned ? 0 : (KBlockN % 64 == 0 ? 64 : 96);
    static constexpr int KSfbLoadN =
        (KBlockN + KSfbMaxOffset + 127) / 128 * 128;
    static constexpr int KSfbAtoms = KSfbLoadN / 128;
    static_assert(!IsSfbRowShift || KSfbLoadN >= KBlockN + 32,
                  "the 224-column window must have room for the 32-row shift");
    static int constexpr CTA_N_SF =
        IsSfbUnaligned
            ? KSfbLoadN
            : int(cutlass::ceil_div(cute::size<1>(SFCtaShape_MNK{}), Blk_MN{}) *
                  Blk_MN{});

    using TileShape_SF = decltype(cute::make_shape(
        cute::get<0>(SFCtaShape_MNK{}),
        cute::Int<CTA_N_SF>{} *
            cute::shape<2>(typename TiledMmaForSF::ThrLayoutVMNK()),
        cute::get<2>(SFTileShape{})));
    using MmaShapeA_MK = decltype(cute::partition_shape_A(
        TiledMma{}, cute::make_shape(cute::size<0>(TileShape{}),
                                     cute::size<2>(TileShape{}))));
    using MmaShapeB_NK = decltype(cute::partition_shape_B(
        TiledMma{}, cute::make_shape(cute::size<1>(TileShape{}),
                                     cute::size<2>(TileShape{}))));
    using BlockTileA_M = decltype(cute::size<0, 0>(MmaShapeA_MK{}) *
                                  cute::size<1>(MmaShapeA_MK{}));
    using BlockTileA_K = decltype(cute::size<0, 1>(MmaShapeA_MK{}) *
                                  cute::size<2>(MmaShapeA_MK{}));
    using BlockTileB_N = decltype(cute::size<0, 0>(MmaShapeB_NK{}) *
                                  cute::size<1>(MmaShapeB_NK{}));
    using BlockTileB_K = decltype(cute::size<0, 1>(MmaShapeB_NK{}) *
                                  cute::size<2>(MmaShapeB_NK{}));

    using SmemLayoutAtomA =
        decltype(cutlass::gemm::collective::detail::sm100_smem_selector<
                 cute::UMMA::Major::K, TypeA_Smem, BlockTileA_M,
                 BlockTileA_K>());
    using SmemLayoutAtomB =
        decltype(cutlass::gemm::collective::detail::sm100_smem_selector<
                 cute::UMMA::Major::K, TypeB_Smem, BlockTileB_N,
                 BlockTileB_K>());

    using SmemLayoutA = decltype(cute::UMMA::tile_to_mma_shape(
        SmemLayoutAtomA{},
        cute::append(MmaShapeA_MK{}, cute::Int<KPrologueStages * KMTiles>{}),
        cute::Step<cute::_1, cute::_2, cute::_3>{}));
    using PackedLayoutB = decltype(cute::UMMA::tile_to_mma_shape(
        SmemLayoutAtomB{},
        cute::append(MmaShapeB_NK{},
                     cute::Int<KSmallDirect ? KBStages : KPrologueStages>{}),
        cute::Step<cute::_1, cute::_2, cute::_3>{}));

    // Each CTA loads 56 or 88 rows. Pad the stage stride to 64 or 96
    // rows to align the swizzle without enlarging the TMA box.
    static constexpr auto make_smem_layout_b() {
        if constexpr (KPairNGuard && KBlockM == 256) {
            static_assert(KBlockK == 64 &&
                          ((KBlockN == 112 && KPrologueStages == 9) ||
                           (KBlockN == 176 && KPrologueStages == 8)));
            constexpr int rows = cute::round_up(KBlockN / KNumCTA, 32);
            constexpr PackedLayoutB layout{};
            return cute::composition(
                layout.layout_a(), layout.offset(),
                cute::replace<3>(
                    layout.layout_b(),
                    cute::make_layout(cute::Int<KBStages>{},
                                      cute::Int<rows * KBlockK>{})));
        } else {
            return PackedLayoutB{};
        }
    }
    using SmemLayoutB = decltype(make_smem_layout_b());

    using LayoutSFA = decltype(Sm1xxBlkScaledConfig::deduce_layoutSFA());
    using LayoutSFB = decltype(Sm1xxBlkScaledConfig::deduce_layoutSFB());

    using SmemLayoutAtomSFA =
        decltype(Sm1xxBlkScaledConfig::deduce_smem_layoutSFA(TiledMmaForSF{},
                                                             SFTileShape{}));
    using SmemLayoutAtomSFB = cute::conditional_t<
        IsSfbUnaligned,
        decltype(Sm1xxBlkScaledConfig::deduce_smem_layoutSFB(
            TiledMmaForSF{},
            cute::Shape<cute::Int<KBlockM>, cute::Int<CTA_N_SF>,
                        cute::Int<KBlockK>>{})),
        decltype(Sm1xxBlkScaledConfig::deduce_smem_layoutSFB(TiledMmaForSF{},
                                                             SFTileShape{}))>;

    using SmemLayoutSFA = decltype(cute::make_layout(
        cute::append(cute::shape(SmemLayoutAtomSFA{}),
                     cute::Int<KPrologueStages>{}),
        cute::append(cute::stride(SmemLayoutAtomSFA{}),
                     cute::size(cute::filter_zeros(SmemLayoutAtomSFA{})))));

    using SmemLayoutSFB = decltype(cute::make_layout(
        cute::append(cute::shape(SmemLayoutAtomSFB{}),
                     cute::Int<KPrologueStages>{}),
        cute::append(cute::stride(SmemLayoutAtomSFB{}),
                     cute::size(cute::filter_zeros(SmemLayoutAtomSFB{})))));
    using StrideC = cute::Shape<int32_t, cute::_1, int32_t>;

    using EpilogueTile_M = decltype(cute::size<0>(EpilogueTile{}));
    using EpilogueTile_N = decltype(cute::size<1>(EpilogueTile{}));
    using SmemLayoutAtomC =
        decltype(sm100_get_epilogue_smem_swizzle_layout_atom<StrideC, TypeC,
                                                             EpilogueTile>());

    using SmemLayoutStageC = decltype(cute::tile_to_shape(
        SmemLayoutAtomC{}, cute::product_each(cute::shape(EpilogueTile{})),
        cute::Step<cute::_1, cute::_2>{}));
    constexpr static int StrideStageC = cute::cosize_v<SmemLayoutStageC>;
    using SmemLayoutC = decltype(cute::append<3>(
        SmemLayoutStageC{},
        cute::Layout<cute::Int<KEpilogueStages>, cute::Int<StrideStageC>>{}));

    using MainloopPipeline =
        cutlass::PipelineTmaUmmaAsync<KBStages, ClusterShape_MNK,
                                      AtomThrShapeMNK>;
    using MainloopPipelineState = typename MainloopPipeline::PipelineState;
    using AccumulatorPipeline =
        cutlass::PipelineUmmaAsync<KEpilogueStages, AtomThrShapeMNK>;
    using AccumulatorPipelineState =
        typename AccumulatorPipeline::PipelineState;

    // Multi-stage bias buffer so load_c overlaps the epilogue.
    static constexpr int KBiasStages = KernelConfig_::KBiasStages;
    using SmemLayoutBiasC = decltype(cute::append<3>(
        SmemLayoutStageC{},
        cute::Layout<cute::Int<KBiasStages>, cute::Int<StrideStageC>>{}));

    using BiasPipeline = cutlass::PipelineTransactionAsync<KBiasStages>;
    using BiasPipelineState = typename BiasPipeline::PipelineState;

    struct SharedStorage {
        alignas(
            128) cute::ArrayEngine<TypeA_Smem, cute::cosize_v<SmemLayoutA>> A;
        alignas(
            128) cute::ArrayEngine<TypeB_Smem, cute::cosize_v<SmemLayoutB>> B;
        alignas(128) cute::ArrayEngine<
            TypeSF, KIsBF16 ? 0 : cute::cosize_v<SmemLayoutSFA>> SFA;
        alignas(128) cute::ArrayEngine<
            TypeSF, KIsBF16 ? 0 : cute::cosize_v<SmemLayoutSFB>> SFB;
        // Zero-sized unless AddBias.
        alignas(128) cute::ArrayEngine<
            TypeC, AddBias ? cute::cosize_v<SmemLayoutBiasC> : 0> C;

        // Per-expert alpha, prefetched at kernel start; zero-sized unless
        // HasAlpha.
        alignas(16) float alpha[HasAlpha ? KMaxAlphaExperts : 0];

        alignas(16) cute::uint32_t tmem_base_ptr;

        CUTE_DEVICE constexpr auto tensor_sA() {
            return cute::make_tensor(cute::make_smem_ptr(A.begin()),
                                     SmemLayoutA{});
        }
        CUTE_DEVICE constexpr auto tensor_sB() {
            return cute::make_tensor(cute::make_smem_ptr(B.begin()),
                                     SmemLayoutB{});
        }
        CUTE_DEVICE constexpr auto tensor_sSFA() {
            return cute::make_tensor(cute::make_smem_ptr(SFA.begin()),
                                     SmemLayoutSFA{});
        }
        CUTE_DEVICE constexpr auto tensor_sSFB() {
            return cute::make_tensor(cute::make_smem_ptr(SFB.begin()),
                                     SmemLayoutSFB{});
        }
        CUTE_DEVICE constexpr auto tensor_sC() {
            return cute::make_tensor(cute::make_smem_ptr(C.begin()),
                                     SmemLayoutBiasC{});
        }

        typename BiasPipeline::SharedStorage bias_pipeline;

        using MainloopPipelineStorage =
            typename MainloopPipeline::SharedStorage;
        alignas(16) MainloopPipelineStorage mainloop;
        using AccumulatorPipelineStorage =
            typename AccumulatorPipeline::SharedStorage;
        alignas(16) AccumulatorPipelineStorage accumulator;

        // The peer overlap WG must finish T2R before the next UMMA;
        // the leader's NamedBarrier cannot synchronize it.
        alignas(8) typename cutlass::arch::ClusterBarrier::ValueType
            overlap_cluster_bar;

        static constexpr int KSfFullStages =
            IsSfbRowShift ? KPrologueStages : 1;
        alignas(8) typename cutlass::arch::ClusterTransactionBarrier::ValueType
            sf_full[KSfFullStages];

        // One local barrier for each transition in a four-wave grid.
        alignas(8) typename cutlass::arch::ClusterBarrier::ValueType
            store_ready[KStoreTransitions];
    };

    static constexpr bool KActRowTma = KernelType == KernelMode::Batch &&
                                       SwapAB && IsPairUmma && !KIsFP4 &&
                                       !KIsBF16;
    static constexpr int KActRowAlign = std::gcd(KBlockN, mxfp8::kAtomRows);

    static constexpr int KCtaRows = KBlockM / KNumCTA;
    static constexpr int KEpiChunk = !SwapAB ? KCtaRows
                                     : KBlockN % (2 * kSwapEpiChunk) == 0
                                         ? kSwapEpiChunk
                                         : kMatRows;
    static constexpr int KBF16StoreCols = 32;
    static constexpr int KEpiRowBytes =
        SwapAB
            ? KCtaRows * sizeof(TypeD) / KAccColsPerOut
            : (KBF16TmaStore ? KBF16StoreCols : mxfp8::kGroup) * sizeof(TypeD);
    static constexpr int KSwapSfRowBytes = KCtaRows / mxfp8::kGroup;
    static constexpr int KSwapAmaxBytes = cutlass::NumWarpsPerWarpGroup *
                                          (KEpiChunk / kMatRows) * kQuad *
                                          sizeof(uint32_t);
    static constexpr int KEpiBufBytes =
        KEpiChunk * KEpiRowBytes +
        (SwapAB && KQuantD ? KEpiChunk * KSwapSfRowBytes : 0) +
        (SwapAB && KGlu ? KSwapAmaxBytes : 0);
    static constexpr int KSmemSwizzleAlign = 1024;
    static constexpr int KEpiStageOffset =
        cute::round_up((int)sizeof(SharedStorage), KSmemSwizzleAlign);
    static constexpr int KEpiStageBytes =
        KEpilogueWarpGroupCount * 2 * KEpiBufBytes;
    static constexpr bool KEpiStageFits =
        KEpiStageOffset + KEpiStageBytes <=
        cutlass::arch::sm100_smem_capacity_bytes;
    static constexpr bool KSwapStaged = SwapAB && !KIsBF16 && KEpiStageFits;
    static constexpr int KSmemBytes = KSwapStaged || KQuantD || KBF16TmaStore
                                          ? KEpiStageOffset + KEpiStageBytes
                                          : (int)sizeof(SharedStorage);

    static void print_args() {}
};

}  // namespace halops
