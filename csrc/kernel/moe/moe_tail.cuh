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

// Partition the hidden dimension into whole 16B vectors.
template <int HiddenSize, int TpSize, int CtasPerGroup>
struct OutputChunkLayout {
    static_assert(HiddenSize % kElementsPerVector == 0,
                  "hidden size must contain whole 16B vectors");
    static constexpr int kChunks = TpSize * CtasPerGroup;
    static constexpr int kChunkRows = HiddenSize / kChunks;
    static constexpr int kVectorsPerChunk = kChunkRows / kElementsPerVector;
    static constexpr int kVectorsPerShard = CtasPerGroup * kVectorsPerChunk;
    static_assert(HiddenSize % kChunks == 0 && kChunkRows % 16 == 0,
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
    using WeightQuant = QuantSpec<Dims::kQuantConfig.kLatentQuant,
                                  Dims::kQuantConfig.kBlockSize>;
    static constexpr bool kNoQuant = Config::kLatentUseBfloat16;
    static constexpr bool kMxfp8 =
        Dims::kQuantConfig.kLatentQuant == QuantMethod::kMXFP8;
    using ElementWeight = typename WeightQuant::ElementType;
    using ElementScale = typename WeightQuant::ScaleType;
    static constexpr int kElementBytes = sizeof(ElementWeight);
    static constexpr int kTpSize = Config::kTpSize;
    static constexpr int kMaxTokens = static_cast<int>(Dims::kNumTokens);
    static constexpr int kTokensPerGroup = Config::kTailTokensPerGroup;
    static constexpr int kCtasPerGroup = Config::kTailCtasPerGroup;
    static constexpr int kThreads = Config::kTailThreads;
    static constexpr std::uint32_t kWarps = kThreads / 32;
    static constexpr int kLatentSize = static_cast<int>(Dims::kLatentSize);
    static constexpr int kHiddenSize = static_cast<int>(Dims::kHiddenSize);

    static constexpr std::uint32_t kNumCtas =
        (kMaxTokens / kTokensPerGroup) * kCtasPerGroup;
    static constexpr std::int64_t kSlotRegionBytes =
        std::int64_t(2) * 2 * kTpSize * kMaxTokens * kHiddenSize * 2;
    static constexpr std::int64_t kXbufRegionBytes =
        std::int64_t(2) * kMaxTokens * kLatentSize * 2;

    // Output chunk layout and Round-A geometry.
    using Chunks = OutputChunkLayout<kHiddenSize, kTpSize, kCtasPerGroup>;
    static constexpr int kOwnedOutputVectors = Chunks::kVectorsPerChunk;
    static constexpr int kNonOwnedOutputVectors =
        (kTpSize - 1) * Chunks::kVectorsPerChunk;
    static constexpr int kHiddenRows = Chunks::kChunkRows;

    // Round-B Hidden/M decomposition.
    static constexpr int kStage = Config::kTailStage;
    static constexpr int kLatentUpLd = kLatentSize;
    static constexpr int kWStagePad = Config::kTailWStagePad;
    static constexpr int kHiddenTileRows =
        kStage != 0 ? (kHiddenRows % Config::kTailHiddenTileRows == 0
                           ? Config::kTailHiddenTileRows
                           : 16)
                    : kHiddenRows;
    static constexpr int kNumHiddenTiles = kHiddenRows / kHiddenTileRows;
    static constexpr int kNumStageBuffers =
        (kTpSize == 1 && !kNoQuant) || kNumHiddenTiles < 2 ? kNumHiddenTiles
                                                           : 2;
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
    static constexpr int kKSuperBlockSize = kTpSize == 1 && !kNoQuant ? 32 : 64;
    static constexpr int kScaleBlock =
        kNoQuant ? 32 : static_cast<int>(WeightQuant::kBlockSize);
    static constexpr int kXPad = Config::kTailXPad;
    static constexpr int kKAlignment =
        kKSplitCount * kSuperBlocksPerKChunk * kKSuperBlockSize;
    static constexpr int kPaddedLatentSize =
        (kLatentSize + kKAlignment - 1) / kKAlignment * kKAlignment;
    static constexpr int kXStride = kPaddedLatentSize + kXPad;
    static constexpr int kScaleCols = kNoQuant ? 0 : kLatentSize / kScaleBlock;
    static constexpr int kSfAtomGroups = (kScaleCols + 3) / 4 * 4;
    static constexpr int kStageLd = kPaddedLatentSize;
    static constexpr int kWStride = kStageLd + kWStagePad;
    static constexpr int kWStrideBytes = kWStride * kElementBytes;
    static constexpr int kWRowBytes = kLatentUpLd * kElementBytes;
    static constexpr bool kSfBulk = kPaddedLatentSize == kLatentSize;

    // Shared-memory layout.
    static constexpr int kMaxStageSmemBytes = Config::kTailMaxStageSmemBytes;
    static constexpr std::uint32_t kPrefetchChunk = Config::kTailPrefetchChunk;
    static constexpr std::uint32_t align_up(std::uint32_t v, std::uint32_t a) {
        return (v + a - 1) / a * a;
    }
    static constexpr std::uint32_t kSmemWStage = 0;
    static constexpr std::uint32_t kStageBufferBytes =
        static_cast<std::uint32_t>(
            stage_smem_bytes<kHiddenTileRows, kStageLd, kWStagePad,
                             kElementBytes>());
    static constexpr std::uint32_t kSmemWStageBytes =
        kStage == 0 ? 0u : kNumStageBuffers * kStageBufferBytes;
    static constexpr std::uint32_t kSmemWBar =
        align_up(kSmemWStage + kSmemWStageBytes, 16);
    static constexpr std::uint32_t kSmemSf =
        align_up(kSmemWBar + 8u * kNumStageBuffers, 16);
    static constexpr std::uint32_t kSmemSfBytes =
        kMxfp8
            ? static_cast<std::uint32_t>(kHiddenRows) * (kPaddedLatentSize / 32)
            : 0u;
    static constexpr std::uint32_t kSmemX =
        align_up(kSmemSf + kSmemSfBytes, 16);
    static constexpr std::uint32_t kSmemWarp =
        align_up(kSmemX + std::uint32_t(kTokensPerGroup * kXStride) * 2, 16);
    static constexpr std::uint32_t kSmemPart =
        align_up(kSmemWarp + kWarps * 4, 16);
    static constexpr std::uint32_t kSmemCol = align_up(
        kSmemPart +
            std::uint32_t(kKSplitCount * kTokensPerGroup * kHiddenRows) * 4,
        16);
    static constexpr std::uint32_t kSmemBytes = align_up(
        kSmemCol + std::uint32_t(kTokensPerGroup * kHiddenRows) * 4, 128);

    static_assert(kHiddenSize % kElementsPerVector == 0 &&
                      (kNoQuant || kMxfp8 || kHiddenSize % kScaleBlock == 0),
                  "hidden size must be 16B-vector aligned and, for block-wise "
                  "FP8, a multiple "
                  "of the scale block");
    static_assert(kLatentSize <= kHiddenSize &&
                      kLatentSize %
                              (kNoQuant ? kKSuperBlockSize : kScaleBlock) ==
                          0,
                  "latent size must fit in hidden-size mailbox slots and be a "
                  "multiple of its latent_up K block");
    static_assert(kNoQuant || kMxfp8 ||
                      (kScaleBlock == 128 &&
                       kSuperBlocksPerKChunk * kKSuperBlockSize % kScaleBlock ==
                           0),
                  "K splits must satisfy the quantization scale alignment");
    static_assert(!kMxfp8 || (kScaleBlock == 32 &&
                              kKSuperBlockSize % kScaleBlock == 0),
                  "MXFP8 steps must contain whole 32-element scale groups");
    static_assert(kHiddenRows % kHiddenTileRows == 0 &&
                      kHiddenTileRows % 16 == 0,
                  "passes must tile the CTA's rows in mma M tiles");
    static_assert(kMaxTokens % kTokensPerGroup == 0,
                  "tail groups tile the token capacity");
    static_assert(kThreads == static_cast<int>(WarpRole::kCalcWarpCount *
                                               WarpRole::kThreadsPerWarp),
                  "the tail runs on exactly the calc warps");
};

template <typename Dims>
constexpr std::int64_t tail_region_bytes() {
    return TailGeometryT<Dims>::kSlotRegionBytes +
           TailGeometryT<Dims>::kXbufRegionBytes;
}

}  // namespace halops::moe
