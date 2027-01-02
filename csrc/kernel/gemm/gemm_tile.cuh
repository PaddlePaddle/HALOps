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

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

#include "common/mx_quant.cuh"
#include "kernel/gemm/utils.cuh"

namespace halops {

inline constexpr int kSwapEpiChunk = 2 * kMatRows;
inline constexpr int kSfbRowShiftAlign = 64;

// SwapAB: BM tiles weights, BN activations.
// SFVS: 16 = NVFP4, 32 = MXFP4.
template <int BM, int BN, int BK, int PST, int EST, int CM = 1, int CN = 1,
          int OVLP = 0, int REG = 208, bool SWZ = false, bool FENCE = false,
          bool SWAP = false, bool FP4 = false, int SFVS = 16,
          bool ALPHA = false, bool BIAS = false,
          KernelMode MODE = KernelMode::Dense,
          EpilogueOp OP = EpilogueOp::Identity, int EWGO = 0,
          bool NTAIL = false, bool BF16 = false, int ATOM = 0>
struct GemmTile : GemmKernelConfig {
    static constexpr int KBlockM = BM;
    static constexpr int KBlockN = BN;
    static constexpr int KBlockK = BK;
    static constexpr int KPrologueStages = PST;
    static constexpr int KEpilogueStages = EST;
    static constexpr int KClusterM = CM;
    static constexpr int KClusterN = CN;
    static constexpr int KTmemOverlapCols = OVLP;
    static constexpr int KNumRegsEpilogue = REG;
    static constexpr bool SkipTmemFence = FENCE;
    static constexpr bool UseTileSwizzle = SWZ;
    static constexpr bool SwapAB = SWAP;
    static constexpr bool KIsFP4 = FP4;
    static constexpr int KSfVecSize = SFVS;
    static constexpr bool HasAlpha = ALPHA;
    static constexpr bool AddBias = BIAS;
    static constexpr KernelMode KernelType = MODE;
    // ATOM=0 selects 2 CTAs for a multi-CTA cluster, otherwise 1.
    static constexpr int KAtomCtas = ATOM == 0 ? ((CM * CN) > 1 ? 2 : 1) : ATOM;
    static constexpr bool IsPairUmma = KAtomCtas == 2;
    static constexpr int KEpilogueWarpGroupsOverride = EWGO;
    static constexpr bool KForceEpiNPredicate = NTAIL;
    static constexpr bool KIsBF16 = BF16;
    static constexpr EpilogueOp KEpiOp = OP;
    static constexpr bool KSwapSfbRun = SWAP;
};

struct TileSpec {
    int block_m = 0;          // KBlockM
    int block_n = 0;          // KBlockN
    int block_k = 0;          // KBlockK
    int main_stages = 2;      // KPrologueStages
    int epi_stages = 2;       // KEpilogueStages
    int cluster_m = 1;        // KClusterM
    int cluster_n = 1;        // KClusterN
    int tmem_overlap = 0;     // KTmemOverlapCols
    int epi_regs = 208;       // KNumRegsEpilogue; 160 trades regs for occ.
    bool swap_ab = false;     // SwapAB: the activation moves to the MMA's N
    bool skip_fence = false;  // SkipTmemFence
    bool swizzle = false;     // UseTileSwizzle
    bool bias = false;        // AddBias

    // Dispatch policy, not kernel parameters.
    bool dense_only = false;  // only tuned/allowed for the dense launcher
    bool batch = false;       // a dense_only tile also tuned for batch
    bool searchable = true;   // may the cost model pick it?
    int quant_stages = 0;
    int epi_warp_groups = 0;   // 0 = auto
    bool force_ntail = false;  // Predicate stores even for power-of-2 N tiles.
    bool dual_m = false;       // Two MMA tiles along M share one B tile.
    int group_m = 1;           // Consecutive M tiles per N position.
    bool bf16_tma_store = false;
    bool evict_d_first = false;  // Lower L2 retention priority on TMA stores.
    bool short_k_224 =
        false;  // Persistent 224-wide pairs with power-of-two M tiles.
    int stagger_waves = 0;    // One store barrier per transition between waves.
    int mixed_rows = 0;       // Number of M tiles for a mixed-width final wave.
    bool long_k_224 = false;  // Two M rows per group, B issued before A.
    bool direct_grid = false;    // One output tile per cluster.
    bool evict_b_first = false;  // Lower L2 retention priority on B loads.
    bool evict_a_first = false;  // SwapAB loads the weights as A.
    int row_tma_96_n = 0;  // Exact output width for paired 128x96 row loads.

    constexpr bool pair() const { return cluster_m * cluster_n > 1; }
    // Activation-tile rows/cols; SwapAB swaps the two MMA dimensions.
    constexpr int act_m() const {
        return swap_ab ? block_n : block_m * (dual_m ? 2 : 1);
    }
    constexpr int act_n() const { return swap_ab ? block_m : block_n; }
    constexpr int m_divisor() const { return act_m() * group_m; }
    constexpr bool quantizes() const {
        return !bias &&
               (swap_ab
                    ? block_n % kSwapEpiChunk == 0
                    : block_n % (2 * mxfp8::kGroup) == 0 &&
                          std::has_single_bit(static_cast<unsigned>(block_n)));
    }
    constexpr int stages_for(EpilogueOp op) const {
        return IsQuantOp(op) && quant_stages ? quant_stages : main_stages;
    }

    friend constexpr bool operator==(const TileSpec&,
                                     const TileSpec&) = default;
};

enum class MmaKind : int32_t {
    BF16 = 0,
    MXFP8 = 1,
    MXFP4 = 2,
    NVFP4 = 3,
    MXFP8FP4 = 4,
};

template <MmaKind Kind>
struct MmaTraits;

template <>
struct MmaTraits<MmaKind::MXFP8> {
    using Operand = cutlass::float_e4m3_t;
    using OperandA = Operand;
    using OperandB = Operand;
    using Output = cutlass::bfloat16_t;
    using Scale = cutlass::float_ue8m0_t;
    static constexpr bool kFp4 = false;
    static constexpr int kSfVecSize = 16;
    static constexpr bool kHasAlpha = false;
    static constexpr const char* kName = "w8a8-mxfp8";
};

template <>
struct MmaTraits<MmaKind::NVFP4> {
    using Operand = cutlass::float_e2m1_t;
    using OperandA = Operand;
    using OperandB = Operand;
    using Output = cutlass::bfloat16_t;
    using Scale = cutlass::float_ue4m3_t;
    static constexpr bool kFp4 = true;
    static constexpr int kSfVecSize = 16;
    static constexpr bool kHasAlpha = true;
    static constexpr const char* kName = "w4a4-nvfp4";
};

template <>
struct MmaTraits<MmaKind::MXFP4> {
    using Operand = cutlass::float_e2m1_t;
    using OperandA = Operand;
    using OperandB = Operand;
    using Output = cutlass::bfloat16_t;
    using Scale = cutlass::float_ue8m0_t;
    static constexpr bool kFp4 = true;
    static constexpr int kSfVecSize = 32;
    static constexpr bool kHasAlpha = false;
    static constexpr const char* kName = "w4a4-mxfp4";
};

template <>
struct MmaTraits<MmaKind::MXFP8FP4> {
    using Operand = cutlass::float_e2m1_t;  // packed-weight default; see below
    using OperandA = cutlass::float_e4m3_t;
    using OperandB = cutlass::float_e2m1_t;
    using Output = cutlass::bfloat16_t;
    using Scale = cutlass::float_ue8m0_t;
    static constexpr bool kFp4 = false;
    static constexpr int kSfVecSize = 32;
    static constexpr bool kHasAlpha = false;
    static constexpr const char* kName = "w4a8-mxfp4";
};

template <>
struct MmaTraits<MmaKind::BF16> {
    using Operand = cutlass::bfloat16_t;
    using OperandA = Operand;
    using OperandB = Operand;
    using Output = cutlass::bfloat16_t;
    // Unused placeholder: BF16 has no scale factors.
    using Scale = cutlass::float_ue8m0_t;
    static constexpr bool kFp4 = false;
    static constexpr int kSfVecSize = 16;
    static constexpr bool kHasAlpha = false;
    static constexpr const char* kName = "bf16";
};

template <MmaKind Kind, KernelMode Mode, TileSpec S,
          EpilogueOp Op = EpilogueOp::Identity>
using BaseTile =
    GemmTile<S.block_m, S.block_n, S.block_k, S.stages_for(Op), S.epi_stages,
             S.cluster_m, S.cluster_n, S.tmem_overlap, S.epi_regs, S.swizzle,
             S.skip_fence, S.swap_ab, MmaTraits<Kind>::kFp4,
             MmaTraits<Kind>::kSfVecSize, MmaTraits<Kind>::kHasAlpha, S.bias,
             Mode, Op, S.epi_warp_groups, S.force_ntail, Kind == MmaKind::BF16>;

template <class Tile>
struct DualMTile : Tile {
    static constexpr bool KDualM = true;
};

template <class Tile, int GroupM>
struct GroupedMTile : Tile {
    static constexpr int KGroupM = GroupM;
};

template <class Tile>
struct DirectGridTile : Tile {
    static constexpr bool KDirectGrid = true;
};

template <class Tile>
struct EvictBFirstTile : DirectGridTile<Tile> {
    static constexpr bool KEvictBFirst = true;
};

template <class Tile>
struct EvictAFirstTile : Tile {
    static constexpr bool KEvictAFirst = true;
};

template <class Tile>
struct RowTma96Tile : EvictBFirstTile<Tile> {
    static constexpr int KRowTma96N = 1536;
};

template <class Tile>
struct RowTma96TailTile : RowTma96Tile<Tile> {
    static constexpr int KRowTma96N = 1600;
};

template <class Tile>
struct LongK224Tile : EvictBFirstTile<Tile> {
    static constexpr bool KLongK224 = true;
};

template <class Tile>
struct BF16TmaStoreTile : Tile {
    static constexpr bool KBF16TmaStore = true;
};

template <class Tile>
struct EvictDFirstTile : BF16TmaStoreTile<Tile> {
    static constexpr bool KEvictDFirst = true;
};

template <class Tile>
struct ShortK224Tile : Tile {
    static constexpr bool KShortK224 = true;
};

template <class Tile>
struct StaggeredShortK224Tile : ShortK224Tile<Tile> {
    static constexpr unsigned KStoreTransitions = 3;
    static constexpr bool KEvictBFirst = true;
};

template <class Tile>
struct MixedShortKTile : StaggeredShortK224Tile<Tile> {
    static constexpr int KMixedRows = 8;
};

template <class Tile>
struct EightWaveShortK224Tile : ShortK224Tile<Tile> {
    static constexpr unsigned KStoreTransitions = 7;
};

template <class Tile>
struct MixedEightWaveTile : EightWaveShortK224Tile<Tile> {
    static constexpr int KMixedRows = 8;
};

template <class Tile>
struct MixedEightWave16RowTile : MixedEightWaveTile<Tile> {
    static constexpr int KMixedRows = 16;
};

// The scheduler uses a compile-time row count and a stride of 76 CTA pairs.
// Use the same exact shape check for selection and forced launches.
constexpr bool FitsMixedN(int m, int n, int k, int sm_count, int waves,
                          int rows) {
    if (k != 1024 || sm_count != 152 || m != 256 * rows) return false;
    return (rows == 8 &&
            ((waves == 4 && n == 8192) || (waves == 8 && n == 16384))) ||
           (rows == 16 && waves == 8 && n == 8192);
}

template <MmaKind Kind, KernelMode Mode, TileSpec S,
          EpilogueOp Op = EpilogueOp::Identity>
using GroupTile = cute::conditional_t<
    (S.group_m > 1), GroupedMTile<BaseTile<Kind, Mode, S, Op>, S.group_m>,
    cute::conditional_t<S.dual_m, DualMTile<BaseTile<Kind, Mode, S, Op>>,
                        BaseTile<Kind, Mode, S, Op>>>;

template <MmaKind Kind, KernelMode Mode, TileSpec S,
          EpilogueOp Op = EpilogueOp::Identity>
using ScheduledTile = cute::conditional_t<
    S.stagger_waves == 8,
    cute::conditional_t<
        S.mixed_rows == 16,
        MixedEightWave16RowTile<BaseTile<Kind, Mode, S, Op>>,
        cute::conditional_t<
            S.mixed_rows == 8, MixedEightWaveTile<BaseTile<Kind, Mode, S, Op>>,
            EightWaveShortK224Tile<BaseTile<Kind, Mode, S, Op>>>>,
    cute::conditional_t<
        S.mixed_rows == 8, MixedShortKTile<BaseTile<Kind, Mode, S, Op>>,
        cute::conditional_t<
            S.stagger_waves == 4,
            StaggeredShortK224Tile<BaseTile<Kind, Mode, S, Op>>,
            cute::conditional_t<S.short_k_224,
                                ShortK224Tile<BaseTile<Kind, Mode, S, Op>>,
                                GroupTile<Kind, Mode, S, Op>>>>>;

template <MmaKind Kind, KernelMode Mode, TileSpec S,
          EpilogueOp Op = EpilogueOp::Identity>
using MakeTile = cute::conditional_t<
    S.direct_grid,
    cute::conditional_t<
        S.long_k_224, LongK224Tile<ScheduledTile<Kind, Mode, S, Op>>,
        cute::conditional_t<
            S.row_tma_96_n != 0,
            cute::conditional_t<
                S.row_tma_96_n == 1600,
                RowTma96TailTile<ScheduledTile<Kind, Mode, S, Op>>,
                RowTma96Tile<ScheduledTile<Kind, Mode, S, Op>>>,
            cute::conditional_t<
                S.evict_b_first,
                EvictBFirstTile<ScheduledTile<Kind, Mode, S, Op>>,
                DirectGridTile<ScheduledTile<Kind, Mode, S, Op>>>>>,
    cute::conditional_t<
        S.bf16_tma_store,
        cute::conditional_t<S.evict_d_first,
                            EvictDFirstTile<ScheduledTile<Kind, Mode, S, Op>>,
                            BF16TmaStoreTile<ScheduledTile<Kind, Mode, S, Op>>>,
        cute::conditional_t<S.evict_a_first,
                            EvictAFirstTile<ScheduledTile<Kind, Mode, S, Op>>,
                            ScheduledTile<Kind, Mode, S, Op>>>>;

// Fp8
constexpr TileSpec kFp8_128x256 = {.block_m = 128,
                                   .block_n = 256,
                                   .block_k = 128,
                                   .main_stages = 4,
                                   .tmem_overlap = 16};
constexpr TileSpec kFp8_256x256_pair = {.block_m = 256,
                                        .block_n = 256,
                                        .block_k = 128,
                                        .main_stages = 6,
                                        .cluster_m = 2,
                                        .tmem_overlap = 16};
constexpr TileSpec kFp8_256x128_pair = {.block_m = 256,
                                        .block_n = 128,
                                        .block_k = 128,
                                        .main_stages = 8,
                                        .cluster_m = 2,
                                        .dense_only = true,
                                        .batch = true};
constexpr TileSpec kFp8_128x128 = {.block_m = 128,
                                   .block_n = 128,
                                   .block_k = 128,
                                   .main_stages = 6,
                                   .dense_only = true,
                                   .batch = true};
constexpr TileSpec kFp8_256x192_pair_reg160 = {.block_m = 256,
                                               .block_n = 192,
                                               .block_k = 128,
                                               .main_stages = 7,
                                               .cluster_m = 2,
                                               .epi_regs = 160,
                                               .skip_fence = true,
                                               .dense_only = true};
constexpr TileSpec kFp8_128x64x256_swap = {.block_m = 128,
                                           .block_n = 64,
                                           .block_k = 256,
                                           .main_stages = 4,
                                           .epi_stages = 7,
                                           .swap_ab = true};
constexpr TileSpec kFp8_128x16x256_swap = {.block_m = 128,
                                           .block_n = 16,
                                           .block_k = 256,
                                           .main_stages = 5,
                                           .epi_stages = 7,
                                           .swap_ab = true,
                                           .dense_only = true,
                                           .batch = true};
constexpr TileSpec kFp8_128x64 = {.block_m = 128,
                                  .block_n = 64,
                                  .block_k = 128,
                                  .main_stages = 9,
                                  .dense_only = true,
                                  .batch = true,
                                  .quant_stages = 8};
constexpr TileSpec kFp8_256x64_pair = {.block_m = 256,
                                       .block_n = 64,
                                       .block_k = 128,
                                       .main_stages = 8,
                                       .cluster_m = 2,
                                       .dense_only = true};
constexpr TileSpec kFp8_128x224 = {.block_m = 128,
                                   .block_n = 224,
                                   .block_k = 128,
                                   .main_stages = 4,
                                   .epi_regs = 160};
constexpr TileSpec kFp8_256x224_pair_reg160 = {.block_m = 256,
                                               .block_n = 224,
                                               .block_k = 128,
                                               .main_stages = 7,
                                               .cluster_m = 2,
                                               .epi_regs = 160,
                                               .skip_fence = true};
constexpr TileSpec kFp8_256x224_pair_reg160_swizzle = {.block_m = 256,
                                                       .block_n = 224,
                                                       .block_k = 128,
                                                       .main_stages = 7,
                                                       .cluster_m = 2,
                                                       .epi_regs = 160,
                                                       .skip_fence = true,
                                                       .swizzle = true,
                                                       .dense_only = true};
constexpr TileSpec kFp8_256x160_pair_swap = {.block_m = 256,
                                             .block_n = 160,
                                             .block_k = 128,
                                             .main_stages = 7,
                                             .cluster_m = 2,
                                             .swap_ab = true,
                                             .dense_only = true,
                                             .batch = true};
constexpr TileSpec kFp8_256x192_pair_swap = {.block_m = 256,
                                             .block_n = 192,
                                             .block_k = 128,
                                             .main_stages = 6,
                                             .cluster_m = 2,
                                             .swap_ab = true,
                                             .dense_only = true,
                                             .batch = true};
constexpr TileSpec kFp8_256x224_pair_swap = {.block_m = 256,
                                             .block_n = 224,
                                             .block_k = 128,
                                             .main_stages = 6,
                                             .cluster_m = 2,
                                             .swap_ab = true,
                                             .dense_only = true,
                                             .batch = true};
constexpr TileSpec kFp8_256x128_bias = {.block_m = 256,
                                        .block_n = 128,
                                        .block_k = 128,
                                        .main_stages = 6,
                                        .epi_stages = 3,
                                        .cluster_m = 2,
                                        .bias = true,
                                        .searchable = false};

// Fp4 (shared by NVFP4 and MXFP4)
constexpr TileSpec kFp4_128x256 = {.block_m = 128,
                                   .block_n = 256,
                                   .block_k = 256,
                                   .main_stages = 4,
                                   .tmem_overlap = 48};
constexpr TileSpec kFp4_128x256_reg160 = {.block_m = 128,
                                          .block_n = 256,
                                          .block_k = 256,
                                          .main_stages = 4,
                                          .tmem_overlap = 48,
                                          .epi_regs = 160,
                                          .skip_fence = true,
                                          .dense_only = true};
constexpr TileSpec kFp4_128x64x512_swap = {.block_m = 128,
                                           .block_n = 64,
                                           .block_k = 512,
                                           .main_stages = 4,
                                           .epi_stages = 7,
                                           .swap_ab = true};
constexpr TileSpec kFp4_128x64x512_swap_reg160 = {.block_m = 128,
                                                  .block_n = 64,
                                                  .block_k = 512,
                                                  .main_stages = 4,
                                                  .epi_stages = 7,
                                                  .epi_regs = 160,
                                                  .swap_ab = true,
                                                  .skip_fence = true,
                                                  .dense_only = true};
constexpr TileSpec kFp4_128x32x256_swap = {.block_m = 128,
                                           .block_n = 32,
                                           .block_k = 256,
                                           .main_stages = 9,
                                           .epi_stages = 7,
                                           .swap_ab = true,
                                           .dense_only = true};
constexpr TileSpec kFp4_128x16x256_swap_reg160 = {.block_m = 128,
                                                  .block_n = 16,
                                                  .block_k = 256,
                                                  .main_stages = 10,
                                                  .epi_stages = 7,
                                                  .epi_regs = 160,
                                                  .swap_ab = true,
                                                  .skip_fence = true,
                                                  .dense_only = true};
constexpr TileSpec kFp4_128x128x256_swap = {.block_m = 128,
                                            .block_n = 128,
                                            .block_k = 256,
                                            .main_stages = 6,
                                            .epi_stages = 3,
                                            .swap_ab = true,
                                            .dense_only = true};
constexpr TileSpec kFp4_256x128_pair = {.block_m = 256,
                                        .block_n = 128,
                                        .block_k = 256,
                                        .main_stages = 8,
                                        .epi_stages = 3,
                                        .cluster_m = 2,
                                        .dense_only = true};
constexpr TileSpec kFp4_256x256_pair = {.block_m = 256,
                                        .block_n = 256,
                                        .block_k = 256,
                                        .main_stages = 5,
                                        .cluster_m = 2,
                                        .tmem_overlap = 48};
constexpr TileSpec kFp4_256x256_pair_reg160 = {.block_m = 256,
                                               .block_n = 256,
                                               .block_k = 256,
                                               .main_stages = 5,
                                               .cluster_m = 2,
                                               .tmem_overlap = 48,
                                               .epi_regs = 160,
                                               .skip_fence = true,
                                               .dense_only = true};

constexpr TileSpec kW4a8_256x256x256_pair = {.block_m = 256,
                                             .block_n = 256,
                                             .block_k = 256,
                                             .main_stages = 2,
                                             .epi_stages = 2,
                                             .cluster_m = 2,
                                             .tmem_overlap = 48};
constexpr TileSpec kW4a8_128x256x256 = {.block_m = 128,
                                        .block_n = 256,
                                        .block_k = 256,
                                        .main_stages = 2,
                                        .epi_stages = 2,
                                        .tmem_overlap = 48};
constexpr TileSpec kW4a8_128x64x256_swap = {.block_m = 128,
                                            .block_n = 64,
                                            .block_k = 256,
                                            .main_stages = 4,
                                            .epi_stages = 7,
                                            .swap_ab = true};

// Candidate tiles per MmaKind.
inline constexpr std::array<TileSpec, 16> kFp8Tiles = {
    kFp8_128x256,
    kFp8_256x256_pair,
    kFp8_256x128_pair,
    kFp8_128x128,
    kFp8_256x192_pair_reg160,
    kFp8_128x64x256_swap,
    kFp8_128x16x256_swap,
    kFp8_128x64,
    kFp8_256x64_pair,
    kFp8_128x224,
    kFp8_256x224_pair_reg160,
    kFp8_256x224_pair_reg160_swizzle,
    kFp8_256x128_bias,
    kFp8_256x160_pair_swap,
    kFp8_256x192_pair_swap,
    kFp8_256x224_pair_swap,
};

inline constexpr std::array<TileSpec, 10> kFp4Tiles = {
    kFp4_128x256,          kFp4_128x256_reg160,
    kFp4_128x64x512_swap,  kFp4_128x64x512_swap_reg160,
    kFp4_128x32x256_swap,  kFp4_128x16x256_swap_reg160,
    kFp4_128x128x256_swap, kFp4_256x128_pair,
    kFp4_256x256_pair,     kFp4_256x256_pair_reg160,
};

inline constexpr std::array<TileSpec, 3> kW4a8Tiles = {
    kW4a8_256x256x256_pair,
    kW4a8_128x256x256,
    kW4a8_128x64x256_swap,
};

template <MmaKind Kind>
struct CandidateTiles;
template <>
struct CandidateTiles<MmaKind::MXFP8> {
    static constexpr const auto& tiles = kFp8Tiles;
};
template <>
struct CandidateTiles<MmaKind::NVFP4> {
    static constexpr const auto& tiles = kFp4Tiles;
};
template <>
struct CandidateTiles<MmaKind::MXFP4> {
    static constexpr const auto& tiles = kFp4Tiles;
};
template <>
struct CandidateTiles<MmaKind::MXFP8FP4> {
    static constexpr const auto& tiles = kW4a8Tiles;
};

// BF16 KBlockK=64 matches FP8 KBlockK=128 A/B SMEM per stage.
constexpr TileSpec kBF16_256x256_pair = {.block_m = 256,
                                         .block_n = 256,
                                         .block_k = 64,
                                         .main_stages = 6,
                                         .cluster_m = 2};
constexpr TileSpec kBF16_256x256_pair_p7 = {.block_m = 256,
                                            .block_n = 256,
                                            .block_k = 64,
                                            .main_stages = 7,
                                            .cluster_m = 2};
constexpr TileSpec kBF16_256x128_pair = {.block_m = 256,
                                         .block_n = 128,
                                         .block_k = 64,
                                         .main_stages = 8,
                                         .cluster_m = 2};
constexpr TileSpec kBF16_256x128_pair_ntail = {.block_m = 256,
                                               .block_n = 128,
                                               .block_k = 64,
                                               .main_stages = 8,
                                               .cluster_m = 2,
                                               .force_ntail = true};
constexpr TileSpec kBF16_256x128_pair_p9 = {.block_m = 256,
                                            .block_n = 128,
                                            .block_k = 64,
                                            .main_stages = 9,
                                            .cluster_m = 2};
constexpr TileSpec kBF16_256x128_pair_p9_ntail = {.block_m = 256,
                                                  .block_n = 128,
                                                  .block_k = 64,
                                                  .main_stages = 9,
                                                  .cluster_m = 2,
                                                  .force_ntail = true};
constexpr TileSpec kBF16_256x192_pair = {.block_m = 256,
                                         .block_n = 192,
                                         .block_k = 64,
                                         .main_stages = 8,
                                         .cluster_m = 2};
constexpr TileSpec kBF16_256x64_pair = {.block_m = 256,
                                        .block_n = 64,
                                        .block_k = 64,
                                        .main_stages = 10,
                                        .cluster_m = 2};
constexpr TileSpec kBF16_128x256 = {
    .block_m = 128, .block_n = 256, .block_k = 64, .main_stages = 4};
constexpr TileSpec kBF16_128x128 = {
    .block_m = 128, .block_n = 128, .block_k = 64, .main_stages = 4};
constexpr TileSpec kBF16_128x64 = {
    .block_m = 128, .block_n = 64, .block_k = 64, .main_stages = 8};
constexpr TileSpec kBF16_128x32 = {
    .block_m = 128, .block_n = 32, .block_k = 64, .main_stages = 10};
constexpr TileSpec kBF16_128x64_pair_p18 = {.block_m = 128,
                                            .block_n = 64,
                                            .block_k = 64,
                                            .main_stages = 18,
                                            .cluster_m = 2,
                                            .epi_warp_groups = 1};
constexpr TileSpec kBF16_64x128 = {
    .block_m = 64, .block_n = 128, .block_k = 64, .main_stages = 8};
constexpr TileSpec kBF16_64x96_p11 = {.block_m = 64,
                                      .block_n = 96,
                                      .block_k = 64,
                                      .main_stages = 11,
                                      .epi_warp_groups = 1};
constexpr TileSpec kBF16_64x224 = {.block_m = 64,
                                   .block_n = 224,
                                   .block_k = 64,
                                   .main_stages = 6,
                                   .epi_warp_groups = 1};
constexpr TileSpec kBF16_64x64 = {
    .block_m = 64, .block_n = 64, .block_k = 64, .main_stages = 10};
constexpr TileSpec kBF16_64x64_1wg = {.block_m = 64,
                                      .block_n = 64,
                                      .block_k = 64,
                                      .main_stages = 10,
                                      .epi_warp_groups = 1};
constexpr TileSpec kBF16_64x64_1wg_p14 = {.block_m = 64,
                                          .block_n = 64,
                                          .block_k = 64,
                                          .main_stages = 14,
                                          .epi_warp_groups = 1};
constexpr TileSpec kBF16_64x32_1wg = {.block_m = 64,
                                      .block_n = 32,
                                      .block_k = 64,
                                      .main_stages = 10,
                                      .epi_warp_groups = 1};
constexpr TileSpec kBF16_64x32_1wg_p18 = {.block_m = 64,
                                          .block_n = 32,
                                          .block_k = 64,
                                          .main_stages = 18,
                                          .epi_warp_groups = 1};
constexpr TileSpec kBF16_128x64_swap = {.block_m = 128,
                                        .block_n = 64,
                                        .block_k = 64,
                                        .main_stages = 8,
                                        .swap_ab = true};
constexpr auto kBF16_128x64_swap_evict_a = [] {
    auto t = kBF16_128x64_swap;
    t.dense_only = true;
    t.searchable = false;
    t.evict_a_first = true;
    return t;
}();
constexpr TileSpec kBF16_128x32_swap = {.block_m = 128,
                                        .block_n = 32,
                                        .block_k = 64,
                                        .main_stages = 8,
                                        .swap_ab = true};
constexpr TileSpec kBF16_256x64_swap_pair = {.block_m = 256,
                                             .block_n = 64,
                                             .block_k = 64,
                                             .main_stages = 9,
                                             .cluster_m = 2,
                                             .swap_ab = true};
constexpr TileSpec kBF16_128x64x128_swap = {.block_m = 128,
                                            .block_n = 64,
                                            .block_k = 128,
                                            .main_stages = 4,
                                            .swap_ab = true};

constexpr TileSpec kBF16_128x256_ovlp16 = {.block_m = 128,
                                           .block_n = 256,
                                           .block_k = 64,
                                           .main_stages = 4,
                                           .tmem_overlap = 16};
constexpr TileSpec kBF16_128x128_p6 = {
    .block_m = 128, .block_n = 128, .block_k = 64, .main_stages = 6};
constexpr TileSpec kBF16_128x64_ovlp16 = {.block_m = 128,
                                          .block_n = 64,
                                          .block_k = 64,
                                          .main_stages = 8,
                                          .tmem_overlap = 16};

// One scheduled 512x256 output uses both 256-column TMEM accumulators.
constexpr TileSpec kBF16_256x256_pair_dual_m = {.block_m = 256,
                                                .block_n = 256,
                                                .block_k = 64,
                                                .main_stages = 4,
                                                .cluster_m = 2,
                                                .dense_only = true,
                                                .searchable = false,
                                                .dual_m = true};

constexpr TileSpec kBF16_256x224_pair = {.block_m = 256,
                                         .block_n = 224,
                                         .block_k = 64,
                                         .main_stages = 7,
                                         .cluster_m = 2,
                                         .dense_only = true,
                                         .searchable = false,
                                         .epi_warp_groups = 2};

constexpr TileSpec kBF16_256x256_pair_group16 = {.block_m = 256,
                                                 .block_n = 256,
                                                 .block_k = 64,
                                                 .main_stages = 7,
                                                 .cluster_m = 2,
                                                 .dense_only = true,
                                                 .searchable = false,
                                                 .group_m = 16};

constexpr TileSpec kBF16_256x256_pair_tma_store = {.block_m = 256,
                                                   .block_n = 256,
                                                   .block_k = 64,
                                                   .main_stages = 6,
                                                   .cluster_m = 2,
                                                   .dense_only = true,
                                                   .searchable = false,
                                                   .bf16_tma_store = true};

constexpr TileSpec kBF16_256x224_pair_dual_m = {.block_m = 256,
                                                .block_n = 224,
                                                .block_k = 64,
                                                .main_stages = 4,
                                                .cluster_m = 2,
                                                .dense_only = true,
                                                .searchable = false,
                                                .epi_warp_groups = 1,
                                                .dual_m = true};

constexpr TileSpec kBF16_256x96_pair = {.block_m = 256,
                                        .block_n = 96,
                                        .block_k = 64,
                                        .main_stages = 10,
                                        .cluster_m = 2,
                                        .dense_only = true,
                                        .searchable = false,
                                        .epi_warp_groups = 1};

constexpr TileSpec kBF16_128x128_pair_p14 = {.block_m = 128,
                                             .block_n = 128,
                                             .block_k = 64,
                                             .main_stages = 14,
                                             .cluster_m = 2,
                                             .dense_only = true,
                                             .searchable = false,
                                             .epi_warp_groups = 1,
                                             .force_ntail = true};
constexpr TileSpec kBF16_128x96_pair_p16 = {.block_m = 128,
                                            .block_n = 96,
                                            .block_k = 64,
                                            .main_stages = 16,
                                            .cluster_m = 2,
                                            .dense_only = true,
                                            .searchable = false,
                                            .epi_warp_groups = 1,
                                            .force_ntail = true};

constexpr TileSpec kBF16_128x224_pair_p10 = {.block_m = 128,
                                             .block_n = 224,
                                             .block_k = 64,
                                             .main_stages = 10,
                                             .cluster_m = 2,
                                             .dense_only = true,
                                             .searchable = false,
                                             .epi_warp_groups = 1,
                                             .force_ntail = true};
constexpr TileSpec kBF16_256x112_pair_p9 = {.block_m = 256,
                                            .block_n = 112,
                                            .block_k = 64,
                                            .main_stages = 9,
                                            .cluster_m = 2,
                                            .dense_only = true,
                                            .searchable = false,
                                            .epi_warp_groups = 1,
                                            .force_ntail = true};

constexpr TileSpec kBF16_256x176_pair = {.block_m = 256,
                                         .block_n = 176,
                                         .block_k = 64,
                                         .main_stages = 8,
                                         .cluster_m = 2,
                                         .dense_only = true,
                                         .searchable = false,
                                         .epi_warp_groups = 1,
                                         .force_ntail = true};

// Single-wave variants keep the same MMA and predication as their
// persistent counterparts. No second accumulator is needed.
consteval TileSpec DirectBF16Tile(TileSpec t, bool evict_b_first = false) {
    t.epi_stages = 1;
    t.dense_only = true;
    t.searchable = false;
    t.direct_grid = true;
    t.evict_b_first = evict_b_first;
    return t;
}

constexpr auto kDirect64x32 = DirectBF16Tile(kBF16_64x32_1wg_p18);
constexpr auto kDirect64x64 = DirectBF16Tile(kBF16_64x64_1wg_p14);
consteval TileSpec Direct64x64Tile(int stages) {
    auto t = kDirect64x64;
    t.main_stages = stages;
    return t;
}
constexpr auto kDirect64x64P12 = Direct64x64Tile(12);
constexpr auto kDirect64x64P13 = Direct64x64Tile(13);
constexpr auto kDirect128x64P9 = DirectBF16Tile(
    {.block_m = 128, .block_n = 64, .block_k = 64, .main_stages = 9});
constexpr auto kDirect128x128P6 = DirectBF16Tile(kBF16_128x128_p6);
constexpr auto kDirect128x64 = DirectBF16Tile(kBF16_128x64_pair_p18);
constexpr auto kDirect128x96 = DirectBF16Tile(kBF16_128x96_pair_p16);
constexpr auto kDirect128x128 = DirectBF16Tile(kBF16_128x128_pair_p14);
constexpr auto kDirect128x224 = DirectBF16Tile(kBF16_128x224_pair_p10);
constexpr auto kDirect256x112 = DirectBF16Tile(kBF16_256x112_pair_p9);

constexpr auto kDirect128x128EvictB =
    DirectBF16Tile(kBF16_128x128_pair_p14, true);
constexpr auto kDirect256x224EvictB = DirectBF16Tile(kBF16_256x224_pair, true);

constexpr auto kDirect128x192EvictB = DirectBF16Tile({.block_m = 128,
                                                      .block_n = 192,
                                                      .block_k = 64,
                                                      .main_stages = 11,
                                                      .cluster_m = 2,
                                                      .epi_warp_groups = 1,
                                                      .force_ntail = true},
                                                     true);
constexpr auto kDirect128x224EvictB =
    DirectBF16Tile(kBF16_128x224_pair_p10, true);
constexpr auto kDirect256x192EvictB = DirectBF16Tile(kBF16_256x192_pair, true);
constexpr auto kDirect128x96EvictB =
    DirectBF16Tile(kBF16_128x96_pair_p16, true);
constexpr auto kDirect128x96Row = [] {
    auto t = kDirect128x96EvictB;
    t.row_tma_96_n = 1536;
    return t;
}();
constexpr auto kDirect128x96RowTail = [] {
    auto t = kDirect128x96Row;
    t.row_tma_96_n = 1600;
    return t;
}();
constexpr auto kDirect128x64EvictB =
    DirectBF16Tile(kBF16_128x64_pair_p18, true);
constexpr auto kDirect256x176 = DirectBF16Tile(kBF16_256x176_pair);

constexpr auto kBF16ShortK224 = [] {
    auto t = kBF16_256x224_pair;
    t.short_k_224 = true;
    return t;
}();

constexpr auto kBF16Staggered224 = [] {
    auto t = kBF16ShortK224;
    t.stagger_waves = 4;
    return t;
}();

constexpr auto kBF16EightWave224 = [] {
    auto t = kBF16ShortK224;
    t.stagger_waves = 8;
    return t;
}();

constexpr auto kDirectLongK224 = [] {
    auto t = kDirect256x224EvictB;
    t.block_k = 128;
    t.main_stages = 3;
    t.long_k_224 = true;
    return t;
}();

constexpr auto kBF16TmaEvictD = [] {
    auto t = kBF16_256x256_pair_tma_store;
    t.evict_d_first = true;
    return t;
}();

constexpr auto kBF16GroupedTmaEvictD = [] {
    auto t = kBF16TmaEvictD;
    t.group_m = 16;
    return t;
}();

constexpr auto kBF16MixedN = [] {
    auto t = kBF16Staggered224;
    t.mixed_rows = 8;
    return t;
}();

constexpr auto kBF16MixedEightWave = [] {
    auto t = kBF16EightWave224;
    t.mixed_rows = 8;
    return t;
}();

constexpr auto kBF16MixedEightWave16Row = [] {
    auto t = kBF16EightWave224;
    t.mixed_rows = 16;
    return t;
}();

inline constexpr std::array<TileSpec, 70> kBF16Tiles = {
    kBF16_256x256_pair,
    kBF16_256x256_pair_p7,
    kBF16_256x128_pair,
    kBF16_256x128_pair_ntail,
    kBF16_256x128_pair_p9,
    kBF16_256x128_pair_p9_ntail,
    kBF16_256x192_pair,
    kBF16_256x64_pair,
    kBF16_128x256,
    kBF16_128x128,
    kBF16_128x64,
    kBF16_128x32,
    kBF16_128x64_pair_p18,
    kBF16_64x128,
    kBF16_64x96_p11,
    kBF16_64x224,
    kBF16_64x64,
    kBF16_64x64_1wg,
    kBF16_64x64_1wg_p14,
    kBF16_64x32_1wg,
    kBF16_64x32_1wg_p18,
    kBF16_128x64_swap,
    kBF16_128x32_swap,
    kBF16_256x64_swap_pair,
    kBF16_128x64x128_swap,
    kBF16_128x256_ovlp16,
    kBF16_128x128_p6,
    kBF16_128x64_ovlp16,
    kBF16_256x256_pair_dual_m,
    kBF16_256x224_pair,
    kBF16_256x256_pair_group16,
    kBF16_256x256_pair_tma_store,
    kBF16_256x224_pair_dual_m,
    kBF16_256x96_pair,
    kBF16_128x128_pair_p14,
    kBF16_128x96_pair_p16,
    kBF16_128x224_pair_p10,
    kBF16_256x112_pair_p9,
    kDirect64x64,
    kDirect128x64,
    kDirect128x96,
    kDirect128x128,
    kDirect128x224,
    kDirect128x128EvictB,
    kDirect256x224EvictB,
    kDirect128x192EvictB,
    kDirect128x224EvictB,
    kDirect256x192EvictB,
    kDirect128x96EvictB,
    kDirect128x64EvictB,
    kDirect256x176,
    kBF16_256x176_pair,
    kBF16ShortK224,
    kBF16Staggered224,
    kBF16EightWave224,
    kDirectLongK224,
    kBF16TmaEvictD,
    kBF16GroupedTmaEvictD,
    kBF16MixedN,
    kBF16MixedEightWave,
    kBF16MixedEightWave16Row,
    kDirect256x112,
    kDirect64x64P12,
    kDirect64x64P13,
    kDirect64x32,
    kBF16_128x64_swap_evict_a,
    kDirect128x64P9,
    kDirect128x128P6,
    kDirect128x96Row,
    kDirect128x96RowTail,
};

consteval int Bf16TileId(const TileSpec& t) {
    for (std::size_t i = 0; i < kBF16Tiles.size(); ++i) {
        if (kBF16Tiles[i] == t) {
            return static_cast<int>(i);
        }
    }
    throw "BF16 tile missing from kBF16Tiles";
}

template <>
struct CandidateTiles<MmaKind::BF16> {
    static constexpr const auto& tiles = kBF16Tiles;
};
template <MmaKind Kind, KernelMode Mode, TileSpec S, int BM, int BN, int BK,
          int ST, int CM = 1, int CN = 1, int OVLP = 0, int EWGO = 0,
          bool SWAP = false, bool NTAIL = false>
constexpr bool BF16TileLocks() {
    using C = MakeTile<Kind, Mode, S>;
    return C::KBlockM == BM && C::KBlockN == BN && C::KBlockK == BK &&
           C::KPrologueStages == ST && C::KClusterM == CM &&
           C::KClusterN == CN && C::KTmemOverlapCols == OVLP &&
           C::KNumRegsEpilogue == 208 &&
           C::KEpilogueWarpGroupsOverride == EWGO && C::SwapAB == SWAP &&
           C::KForceEpiNPredicate == NTAIL && C::KIsBF16 && !C::KIsFP4 &&
           !C::HasAlpha && !C::AddBias && !C::UseTileSwizzle &&
           !C::SkipTmemFence;
}

static_assert(BF16TileLocks<MmaKind::BF16, KernelMode::Dense,
                            kBF16_256x256_pair, 256, 256, 64, 6, 2>());
static_assert(BF16TileLocks<MmaKind::BF16, KernelMode::Dense,
                            kBF16_256x256_pair_p7, 256, 256, 64, 7, 2>());
static_assert(BF16TileLocks<MmaKind::BF16, KernelMode::Dense,
                            kBF16_256x256_pair_dual_m, 256, 256, 64, 4, 2>());
static_assert(BF16TileLocks<MmaKind::BF16, KernelMode::Dense,
                            kBF16_256x224_pair, 256, 224, 64, 7, 2, 1, 0, 2>());
static_assert(BF16TileLocks<MmaKind::BF16, KernelMode::Dense,
                            kBF16_256x256_pair_group16, 256, 256, 64, 7, 2>());
static_assert(
    BF16TileLocks<MmaKind::BF16, KernelMode::Dense,
                  kBF16_256x256_pair_tma_store, 256, 256, 64, 6, 2>());
static_assert(kBF16_256x224_pair_dual_m.act_m() == 512);
static_assert(
    BF16TileLocks<MmaKind::BF16, KernelMode::Dense, kBF16_256x224_pair_dual_m,
                  256, 224, 64, 4, 2, 1, 0, 1>());
static_assert(BF16TileLocks<MmaKind::BF16, KernelMode::Dense, kBF16_256x96_pair,
                            256, 96, 64, 10, 2, 1, 0, 1>());
static_assert(BF16TileLocks<MmaKind::BF16, KernelMode::Dense,
                            kBF16_256x128_pair, 256, 128, 64, 8, 2>());
static_assert(
    BF16TileLocks<MmaKind::BF16, KernelMode::Dense, kBF16_256x128_pair_ntail,
                  256, 128, 64, 8, 2, 1, 0, 0, false, true>());
static_assert(BF16TileLocks<MmaKind::BF16, KernelMode::Dense,
                            kBF16_256x128_pair_p9, 256, 128, 64, 9, 2>());
static_assert(
    BF16TileLocks<MmaKind::BF16, KernelMode::Dense, kBF16_256x128_pair_p9_ntail,
                  256, 128, 64, 9, 2, 1, 0, 0, false, true>());
static_assert(BF16TileLocks<MmaKind::BF16, KernelMode::Dense,
                            kBF16_256x192_pair, 256, 192, 64, 8, 2>());
static_assert(BF16TileLocks<MmaKind::BF16, KernelMode::Dense, kBF16_256x64_pair,
                            256, 64, 64, 10, 2>());
static_assert(BF16TileLocks<MmaKind::BF16, KernelMode::Dense, kBF16_128x256,
                            128, 256, 64, 4>());
static_assert(BF16TileLocks<MmaKind::BF16, KernelMode::Dense, kBF16_128x128,
                            128, 128, 64, 4>());
static_assert(BF16TileLocks<MmaKind::BF16, KernelMode::Dense, kBF16_128x64, 128,
                            64, 64, 8>());
static_assert(BF16TileLocks<MmaKind::BF16, KernelMode::Dense, kBF16_128x32, 128,
                            32, 64, 10>());
static_assert(
    BF16TileLocks<MmaKind::BF16, KernelMode::Dense, kBF16_128x64_pair_p18, 128,
                  64, 64, 18, 2, 1, 0, 1>());
static_assert(
    BF16TileLocks<MmaKind::BF16, KernelMode::Dense, kBF16_128x128_pair_p14, 128,
                  128, 64, 14, 2, 1, 0, 1, false, true>());
static_assert(
    BF16TileLocks<MmaKind::BF16, KernelMode::Dense, kBF16_128x96_pair_p16, 128,
                  96, 64, 16, 2, 1, 0, 1, false, true>());
static_assert(
    BF16TileLocks<MmaKind::BF16, KernelMode::Dense, kBF16_128x224_pair_p10, 128,
                  224, 64, 10, 2, 1, 0, 1, false, true>());
static_assert(
    BF16TileLocks<MmaKind::BF16, KernelMode::Dense, kBF16_256x112_pair_p9, 256,
                  112, 64, 9, 2, 1, 0, 1, false, true>());
static_assert(
    BF16TileLocks<MmaKind::BF16, KernelMode::Dense, kBF16_256x176_pair, 256,
                  176, 64, 8, 2, 1, 0, 1, false, true>());
static_assert(BF16TileLocks<MmaKind::BF16, KernelMode::Dense, kBF16_64x128, 64,
                            128, 64, 8>());
static_assert(BF16TileLocks<MmaKind::BF16, KernelMode::Dense, kBF16_64x96_p11,
                            64, 96, 64, 11, 1, 1, 0, 1>());
static_assert(BF16TileLocks<MmaKind::BF16, KernelMode::Dense, kBF16_64x224, 64,
                            224, 64, 6, 1, 1, 0, 1>());
static_assert(BF16TileLocks<MmaKind::BF16, KernelMode::Dense, kBF16_64x64, 64,
                            64, 64, 10>());
static_assert(BF16TileLocks<MmaKind::BF16, KernelMode::Dense, kBF16_64x64_1wg,
                            64, 64, 64, 10, 1, 1, 0, 1>());
static_assert(BF16TileLocks<MmaKind::BF16, KernelMode::Dense,
                            kBF16_64x64_1wg_p14, 64, 64, 64, 14, 1, 1, 0, 1>());
static_assert(BF16TileLocks<MmaKind::BF16, KernelMode::Dense, kBF16_64x32_1wg,
                            64, 32, 64, 10, 1, 1, 0, 1>());
static_assert(BF16TileLocks<MmaKind::BF16, KernelMode::Dense,
                            kBF16_64x32_1wg_p18, 64, 32, 64, 18, 1, 1, 0, 1>());
static_assert(BF16TileLocks<MmaKind::BF16, KernelMode::Dense, kBF16_128x64_swap,
                            128, 64, 64, 8, 1, 1, 0, 0, true>());
static_assert(BF16TileLocks<MmaKind::BF16, KernelMode::Dense, kBF16_128x32_swap,
                            128, 32, 64, 8, 1, 1, 0, 0, true>());
static_assert(
    BF16TileLocks<MmaKind::BF16, KernelMode::Dense, kBF16_256x64_swap_pair, 256,
                  64, 64, 9, 2, 1, 0, 0, true>());
static_assert(
    BF16TileLocks<MmaKind::BF16, KernelMode::Dense, kBF16_128x64x128_swap, 128,
                  64, 128, 4, 1, 1, 0, 0, true>());
static_assert(BF16TileLocks<MmaKind::BF16, KernelMode::Contiguous,
                            kBF16_128x256_ovlp16, 128, 256, 64, 4, 1, 1, 16>());
static_assert(BF16TileLocks<MmaKind::BF16, KernelMode::Contiguous,
                            kBF16_128x128_p6, 128, 128, 64, 6>());
static_assert(BF16TileLocks<MmaKind::BF16, KernelMode::Masked,
                            kBF16_128x64_ovlp16, 128, 64, 64, 8, 1, 1, 16>());
static_assert(BF16TileLocks<MmaKind::BF16, KernelMode::Masked,
                            kBF16_256x128_pair_p9, 256, 128, 64, 9, 2>());
static_assert(BF16TileLocks<MmaKind::BF16, KernelMode::Batch,
                            kBF16_256x256_pair, 256, 256, 64, 6, 2>());
static_assert(BF16TileLocks<MmaKind::BF16, KernelMode::Batch, kBF16_128x64_swap,
                            128, 64, 64, 8, 1, 1, 0, 0, true>());

}  // namespace halops
