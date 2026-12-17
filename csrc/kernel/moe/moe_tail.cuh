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
#include <cstdint>

#include "moe_configs.cuh"
#include "moe_tail_fused.cuh"

namespace halops::moe {

// Partition output H into whole 16B vectors.
template <int H, int TpSize, int GroupSize>
struct OutputChunkLayout {
    static_assert(H > 0 && H % tail::kElementsPerVector == 0,
                  "H must contain whole 16B vectors");
    static_assert(TpSize > 0 && GroupSize > 0, "chunk counts must be positive");
    static constexpr int kChunks = TpSize * GroupSize;
    static constexpr int kChunkRows = H / kChunks;
    static constexpr int kVectorsPerChunk =
        kChunkRows / tail::kElementsPerVector;
    static constexpr int kVectorsPerShard = GroupSize * kVectorsPerChunk;
    static_assert(H % kChunks == 0 && kChunkRows % 16 == 0,
                  "each Hidden chunk must be a multiple of 16 rows");

    __host__ __device__ static constexpr int chunk_start(int c) {
        return c * kVectorsPerChunk;
    }
    __host__ __device__ static constexpr int shard_start(int rank) {
        return rank * kVectorsPerShard;
    }
};

template <typename Dims>
struct TailGeometryT {
    using Config = typename Dims::KernelConfig;
    using WeightQuant =
        QuantSpec<Dims::kQuantConfig.kTailQuant, Dims::kQuantConfig.kBlockSize>;
    static constexpr bool kNoQuant =
        Dims::kQuantConfig.kTailQuant == QuantMethod::kNone;
    static constexpr bool kMxfp8 =
        Dims::kQuantConfig.kTailQuant == QuantMethod::kMXFP8;
    using ElementWeight = typename WeightQuant::ElementType;
    using ElementScale = typename WeightQuant::ScaleType;
    static constexpr int kElementBytes = sizeof(ElementWeight);
    static constexpr int kTpSize = Config::kTpSize;
    static constexpr int kMaxM = static_cast<int>(Dims::kNumTokens);
    static constexpr int kTpg = Config::kTailTpg;
    static constexpr int kGroupSize = Config::kTailGsize;
    static constexpr int kThreads = Config::kTailThreads;
    static constexpr std::uint32_t kWarps = kThreads / 32;
    static constexpr int L = static_cast<int>(Dims::kLatentSize);
    static constexpr int H = static_cast<int>(Dims::kHiddenSize);

    static constexpr std::uint32_t kNumCtas = (kMaxM / kTpg) * kGroupSize;
    static constexpr std::int64_t kSlotRegionBytes =
        std::int64_t(2) * 2 * kTpSize * kMaxM * H * 2;
    static constexpr std::int64_t kXbufRegionBytes =
        std::int64_t(2) * kMaxM * L * 2;

    // Output chunk layout and Round-A geometry.
    using Chunks = OutputChunkLayout<H, kTpSize, kGroupSize>;
    static constexpr int kOwnMaxHV = Chunks::kVectorsPerChunk;
    static constexpr int kNonOwnMaxHV =
        (kTpSize - 1) * Chunks::kVectorsPerChunk;
    static constexpr int kHiddenRows = Chunks::kChunkRows;

    // Round-B Hidden/M decomposition.
    static constexpr int kStage = Config::kTailStage;
    static constexpr int kTailFc2Ld = L;
    static constexpr int kHiddenTileRows =
        kStage != 0 ? (kHiddenRows % Config::kTailHiddenTileRows == 0
                           ? Config::kTailHiddenTileRows
                           : 16)
                    : kHiddenRows;
    static constexpr int kNumHiddenTiles = kHiddenRows / kHiddenTileRows;
    static constexpr int kStageBufs =
        Config::kSingleMxTail || kNumHiddenTiles < 2 ? kNumHiddenTiles : 2;
    static constexpr int kHiddenMmaTiles = kHiddenTileRows / 16;
    static constexpr int kKSplitCount =
        kHiddenMmaTiles >= static_cast<int>(kWarps)
            ? 1
            : static_cast<int>(kWarps) / kHiddenMmaTiles;
    static constexpr int kTotalMmaWorkItems = kHiddenMmaTiles * kKSplitCount;
    static constexpr int kMmaWorkItemsPerWarp =
        (kTotalMmaWorkItems + static_cast<int>(kWarps) - 1) /
        static_cast<int>(kWarps);

    // Round-B K/scale decomposition.
    static constexpr int kSuperBlocksPerKChunk =
        Config::kTailSuperBlocksPerKChunk;
    static constexpr int kKSuperBlockSize = Config::kSingleMxTail ? 32 : 64;
    static constexpr int kScaleBlock =
        kNoQuant ? 32 : static_cast<int>(WeightQuant::kBlockSize);
    static constexpr int kXPad = Config::kTailXPad;
    static constexpr int kKGran =
        kKSplitCount * kSuperBlocksPerKChunk * kKSuperBlockSize;
    static constexpr int Lg = (L + kKGran - 1) / kKGran * kKGran;
    static constexpr int kXStride = Lg + kXPad;
    static constexpr int kScaleCols = kNoQuant ? 0 : L / kScaleBlock;
    static constexpr int kSfAtomGroups = (kScaleCols + 3) / 4 * 4;
    static constexpr int kStageLd = Lg;
    static constexpr int kWStride = kStageLd + Config::kTailWStagePad;
    static constexpr int kWStrideBytes = kWStride * kElementBytes;
    static constexpr int kWRowBytes = kTailFc2Ld * kElementBytes;
    static constexpr bool kSfBulk = Lg == L;

    // Shared-memory layout.
    static constexpr int kMaxStageSmemBytes = Config::kTailMaxStageSmemBytes;
    static constexpr std::uint32_t kPrefetchChunk = Config::kTailPrefetchChunk;
    static constexpr std::uint32_t align_up(std::uint32_t v, std::uint32_t a) {
        return (v + a - 1) / a * a;
    }
    static constexpr std::uint32_t kSmemWStage = 0;
    static constexpr std::uint32_t kStageBufBytes =
        kHiddenTileRows * kWStrideBytes;
    static constexpr std::uint32_t kSmemWStageBytes =
        kStage == 0 ? 0u : kStageBufs * kStageBufBytes;
    static constexpr std::uint32_t kSmemWBar =
        align_up(kSmemWStage + kSmemWStageBytes, 16);
    static constexpr std::uint32_t kSmemSf =
        align_up(kSmemWBar + 8u * kStageBufs, 16);
    static constexpr std::uint32_t kSmemSfBytes =
        kMxfp8 ? static_cast<std::uint32_t>(kHiddenRows) * (Lg / 32) : 0u;
    static constexpr std::uint32_t kSmemX =
        align_up(kSmemSf + kSmemSfBytes, 16);
    static constexpr std::uint32_t kSmemWarp =
        align_up(kSmemX + std::uint32_t(kTpg * kXStride) * 2, 16);
    static constexpr std::uint32_t kSmemPart =
        align_up(kSmemWarp + kWarps * 4, 16);
    static constexpr std::uint32_t kSmemCol = align_up(
        kSmemPart + std::uint32_t(kKSplitCount * kTpg * kHiddenRows) * 4, 16);
    static constexpr std::uint32_t kSmemBytes =
        align_up(kSmemCol + std::uint32_t(kTpg * kHiddenRows) * 4, 128);

    static_assert(
        H % tail::kElementsPerVector == 0 &&
            (kNoQuant || kMxfp8 || H % kScaleBlock == 0),
        "H must be 16B-vector aligned and, for block-wise FP8, a multiple "
        "of the scale block");
    static_assert(L <= H && (kNoQuant || L % kScaleBlock == 0),
                  "L must fit in H-wide mailbox slots and be a multiple of the "
                  "fc2 scale block (block-wise FP8: 128, MXFP8: 32)");
    static_assert(
        kNoQuant ? L % kKSuperBlockSize == 0
        : kMxfp8
            ? (kScaleBlock == 32 && kKSuperBlockSize % kScaleBlock == 0)
            : (kScaleBlock == 128 &&
               kSuperBlocksPerKChunk % (kScaleBlock / kKSuperBlockSize) == 0),
        "K splits must satisfy the Tail K-block alignment");
    static_assert(kHiddenRows % kHiddenTileRows == 0 &&
                      kHiddenTileRows % 16 == 0,
                  "passes must tile the CTA's rows in mma M tiles");
    static_assert(kMaxM % kTpg == 0, "tail groups tile the token capacity");
    static_assert(kThreads == static_cast<int>(WarpRole::kCalcWarpCount *
                                               WarpRole::kThreadsPerWarp),
                  "the tail runs on exactly the calc warps");
};

template <typename Dims>
constexpr std::int64_t tail_region_bytes() {
    return TailGeometryT<Dims>::kSlotRegionBytes +
           TailGeometryT<Dims>::kXbufRegionBytes;
}

struct CalcWarpSync {
    __device__ __forceinline__ void operator()() const {
        WarpRole::sync_calc_threads();
    }
};

}  // namespace halops::moe
