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

// Partition hidden rows into whole 16-row MMA chunks.
template <int TpSize, int CtasPerGroup>
struct OutputChunkLayout {
    static_assert(TpSize > 0 && CtasPerGroup > 0,
                  "chunk counts must be positive");
    static constexpr int kChunks = TpSize * CtasPerGroup;
    static constexpr int kChunkRowGran = 16;
    static constexpr int kVecsPerGran = kChunkRowGran / kElementsPerVector;
    static_assert(kChunkRowGran % kElementsPerVector == 0,
                  "each 16-row MMA granule must contain whole 16B vectors");

    __host__ __device__ static constexpr int total_grans(int H) {
        return H / kChunkRowGran;
    }

    __host__ __device__ static constexpr int chunk_start(int H, int c) {
        const int g = total_grans(H);
        const int base = g / kChunks;
        const int rem = g % kChunks;
        return (c * base + (c < rem ? c : rem)) * kVecsPerGran;
    }

    __host__ __device__ static constexpr int chunk_vecs(int H, int c) {
        const int g = total_grans(H);
        const int base = g / kChunks;
        const int rem = g % kChunks;
        return (base + (c < rem ? 1 : 0)) * kVecsPerGran;
    }

    __host__ __device__ static constexpr int chunk_rows(int H, int c) {
        return chunk_vecs(H, c) * kElementsPerVector;
    }

    __host__ __device__ static constexpr int shard_start(int H, int rank) {
        return chunk_start(H, rank * CtasPerGroup);
    }

    __host__ __device__ static constexpr int shard_vecs(int H, int rank) {
        return chunk_start(H, (rank + 1) * CtasPerGroup) -
               chunk_start(H, rank * CtasPerGroup);
    }

    __host__ __device__ static constexpr int non_own_start(int H, int rank,
                                                           int grank) {
        const int total_non = H / kElementsPerVector - shard_vecs(H, rank);
        const int base = total_non / CtasPerGroup;
        const int rem = total_non % CtasPerGroup;
        return grank * base + (grank < rem ? grank : rem);
    }

    __host__ __device__ static constexpr int non_own_vecs(int H, int rank,
                                                          int grank) {
        const int total_non = H / kElementsPerVector - shard_vecs(H, rank);
        const int base = total_non / CtasPerGroup;
        const int rem = total_non % CtasPerGroup;
        return base + (grank < rem ? 1 : 0);
    }

    __host__ __device__ static constexpr int max_chunk_rows(int H) {
        const int g = total_grans(H);
        return ((g + kChunks - 1) / kChunks) * kChunkRowGran;
    }
};

template <typename Geometry>
struct TailRuntime {
    using ChunkLayout = typename Geometry::Chunks;

    std::uint8_t* xbuf = nullptr;
    std::uint8_t* local_mailbox = nullptr;
    std::int64_t mailbox_rank_stride_bytes = 0;
    std::int64_t mailbox_slot_stride_bytes = 0;
    std::uint32_t base_chunk_granules = 0;
    std::uint32_t chunks_with_extra_granule = 0;
    std::uint32_t rank_shard_start_vector = 0;
    std::uint32_t rank_shard_vector_count = 0;
    std::uint32_t base_non_owned_vectors_per_group = 0;
    std::uint32_t groups_with_extra_non_owned_vector = 0;
    std::uint32_t latent_vector_count = 0;
    std::uint32_t xbuf_row_bytes = 0;
    std::uint32_t xbuf_parity_bytes = 0;
    std::uint32_t xbuf_vector_count = 0;
    std::uint32_t xbuf_vectors_per_cta = 0;
    std::uint32_t latent_up_scale_columns = 0;
    std::uint32_t latent_up_sf_atom_bytes = 0;
    std::uint32_t stage_padding_vectors = 0;
    float inverse_latent_size = 0.f;

    constexpr TailRuntime() = default;

    __host__ constexpr TailRuntime(std::uint32_t hidden_size,
                                   std::uint32_t latent_size,
                                   std::uint32_t tensor_parallel_rank,
                                   std::uint8_t* local_mailbox_base) {
        const int hidden_rows = static_cast<int>(hidden_size);
        const int rank_index = static_cast<int>(tensor_parallel_rank);
        const int total_hidden_granules = ChunkLayout::total_grans(hidden_rows);
        const int shard_vector_count =
            ChunkLayout::shard_vecs(hidden_rows, rank_index);
        const int non_owned_vectors =
            hidden_rows / kElementsPerVector - shard_vector_count;

        xbuf = local_mailbox_base + Geometry::slot_region_bytes(hidden_rows);
        local_mailbox = local_mailbox_base;
        mailbox_rank_stride_bytes =
            static_cast<std::int64_t>(Geometry::kMaxTokens) * hidden_rows *
            sizeof(DataType::ElementOut);
        mailbox_slot_stride_bytes =
            Geometry::kTpSize * mailbox_rank_stride_bytes;
        base_chunk_granules = static_cast<std::uint32_t>(total_hidden_granules /
                                                         ChunkLayout::kChunks);
        chunks_with_extra_granule = static_cast<std::uint32_t>(
            total_hidden_granules % ChunkLayout::kChunks);
        rank_shard_start_vector = static_cast<std::uint32_t>(
            ChunkLayout::shard_start(hidden_rows, rank_index));
        rank_shard_vector_count =
            static_cast<std::uint32_t>(shard_vector_count);
        base_non_owned_vectors_per_group = static_cast<std::uint32_t>(
            non_owned_vectors / Geometry::kCtasPerGroup);
        groups_with_extra_non_owned_vector = static_cast<std::uint32_t>(
            non_owned_vectors % Geometry::kCtasPerGroup);
        latent_vector_count = latent_size / kElementsPerVector;
        xbuf_row_bytes = latent_size * 2u;
        xbuf_parity_bytes = Geometry::kMaxTokens * xbuf_row_bytes;
        xbuf_vector_count = Geometry::kMaxTokens * latent_vector_count;
        xbuf_vectors_per_cta =
            (xbuf_vector_count + Geometry::kNumCtas - 1u) / Geometry::kNumCtas;
        if constexpr (Geometry::WeightQuant::kMethod != QuantMethod::kNone) {
            latent_up_scale_columns = latent_size / Geometry::kScaleBlock;
            latent_up_sf_atom_bytes =
                ((latent_up_scale_columns + 3u) / 4u) * 512u;
        }
        stage_padding_vectors =
            (static_cast<std::uint32_t>(Geometry::kStageLd) - latent_size) *
            Geometry::kElementBytes / kVectorBytes;
        inverse_latent_size =
            latent_size == 0u ? 0.f : 1.f / static_cast<float>(latent_size);
    }

    __device__ __forceinline__ std::uint32_t chunk_start_vector(
        std::uint32_t chunk_index) const {
        const std::uint32_t extra_granules =
            chunk_index < chunks_with_extra_granule ? chunk_index
                                                    : chunks_with_extra_granule;
        return (chunk_index * base_chunk_granules + extra_granules) *
               ChunkLayout::kVecsPerGran;
    }

    __device__ __forceinline__ std::uint32_t chunk_vector_count(
        std::uint32_t chunk_index) const {
        return (base_chunk_granules +
                (chunk_index < chunks_with_extra_granule ? 1u : 0u)) *
               ChunkLayout::kVecsPerGran;
    }

    __device__ __forceinline__ std::uint32_t chunk_row_count(
        std::uint32_t chunk_index) const {
        return chunk_vector_count(chunk_index) * kElementsPerVector;
    }

    __device__ __forceinline__ std::uint32_t non_owned_start_vector(
        std::uint32_t group_rank) const {
        const std::uint32_t extra_vectors =
            group_rank < groups_with_extra_non_owned_vector
                ? group_rank
                : groups_with_extra_non_owned_vector;
        return group_rank * base_non_owned_vectors_per_group + extra_vectors;
    }

    __device__ __forceinline__ std::uint32_t non_owned_vector_count(
        std::uint32_t group_rank) const {
        return base_non_owned_vectors_per_group +
               (group_rank < groups_with_extra_non_owned_vector ? 1u : 0u);
    }
};

template <typename Dims>
struct TailGeometryT {
    using Config = typename Dims::KernelConfig;
    using WeightQuant = QuantSpec<Dims::kQuantConfig.kLatentQuant,
                                  Dims::kQuantConfig.kBlockSize>;
    static constexpr bool kMxfp8 = WeightQuant::kMethod == QuantMethod::kMXFP8;
    using ElementWeight = typename WeightQuant::ElementType;
    using ElementScale = typename WeightQuant::ScaleType;
    static constexpr int kElementBytes = sizeof(ElementWeight);
    static constexpr int kTpSize = Config::kTpSize;
    static constexpr int kMaxTokens = static_cast<int>(Dims::kNumTokens);
    static constexpr int kTokensPerGroup = Config::kTailTokensPerGroup;
    static constexpr int kCtasPerGroup = Config::kTailCtasPerGroup;
    static constexpr std::uint32_t kWarps = WarpRole::kCalcWarpCount;
    static constexpr int kThreads =
        static_cast<int>(kWarps * WarpRole::kThreadsPerWarp);
    static constexpr int kInputVectorsPerThread = 1;
    static constexpr int kKTileCols =
        kThreads * kInputVectorsPerThread * kElementsPerVector;

    static constexpr std::uint32_t kNumCtas =
        (kMaxTokens / kTokensPerGroup) * kCtasPerGroup;
    __host__ __device__ static constexpr std::int64_t xbuf_region_bytes(
        std::uint32_t latent_size) {
        return static_cast<std::int64_t>(2) * kMaxTokens * latent_size * 2;
    }

    __host__ __device__ static constexpr std::int64_t slot_region_bytes(int H) {
        // Two parity buffers each for the latent and output AllReduces.
        return static_cast<std::int64_t>(4) * kTpSize * kMaxTokens * H *
               sizeof(DataType::ElementOut);
    }

    // Output chunk layout.
    using Chunks = OutputChunkLayout<kTpSize, kCtasPerGroup>;

    // Hidden/M decomposition (fixed tile height, runtime tile count).
    static constexpr int kStage = Config::kTailStage;
    static constexpr int kWStagePad = Config::kTailWStagePad;
    static constexpr int kHiddenTileRows = Config::kTailHiddenTileRows;
    // BF16 doubles the weight footprint. With 32-row tiles or groups
    // of 16 tokens the phase has room for a single weight buffer.
    static constexpr int kMaxStageBuffers =
        Config::kLatentUseBfloat16
            ? (kHiddenTileRows == 32 || kTokensPerGroup == 16 ? 1 : 2)
            : (kTpSize == 1 && kMaxTokens == 16 ? 4 : 2);
    static constexpr int kHiddenMmaTiles = kHiddenTileRows / 16;
    static constexpr int kKSplitCount =
        kHiddenMmaTiles >= static_cast<int>(kWarps)
            ? 1
            : static_cast<int>(kWarps) / kHiddenMmaTiles;
    static constexpr int kTotalMmaWorkItems = kHiddenMmaTiles * kKSplitCount;
    static constexpr int kMmaWorkItemsPerWarp =
        (kTotalMmaWorkItems + static_cast<int>(kWarps) - 1) /
        static_cast<int>(kWarps);

    // K/scale decomposition.
    static constexpr int kSuperBlocksPerKChunk =
        Config::kTailSuperBlocksPerKChunk;
    static constexpr int kKSuperBlockSize =
        kTpSize == 1 && !Config::kLatentUseBfloat16 ? 32 : 64;
    static constexpr int kScaleBlock =
        Config::kLatentUseBfloat16 ? 32
                                   : static_cast<int>(WeightQuant::kBlockSize);
    static constexpr int kXPad = Config::kTailXPad;
    static constexpr int kKAlignment =
        kKSplitCount * kSuperBlocksPerKChunk * kKSuperBlockSize;
    static constexpr int kXStride = kKTileCols + kXPad;
    static constexpr int kStageLd = kKTileCols;
    static constexpr int kWStride = kStageLd + kWStagePad;
    static constexpr int kWStrideBytes = kWStride * kElementBytes;

    // Shared-memory layout (fixed buffers + runtime-sized sf/part/col).
    static constexpr int kMaxStageSmemBytes = Config::kTailMaxStageSmemBytes;
    static constexpr std::uint32_t kPrefetchChunk = Config::kTailPrefetchChunk;
    __host__ __device__ static constexpr std::uint32_t align_up(
        std::uint32_t v, std::uint32_t a) {
        return (v + a - 1) / a * a;
    }
    static constexpr std::uint32_t kSmemWStage = 0;
    static constexpr std::uint32_t kStageBufferBytes =
        static_cast<std::uint32_t>(
            stage_smem_bytes<kHiddenTileRows, kStageLd, kWStagePad,
                             kElementBytes>());
    static constexpr std::uint32_t kSmemWStageBytes =
        kStage == 0 ? 0u : kMaxStageBuffers * kStageBufferBytes;
    static constexpr std::uint32_t kSmemWBar =
        align_up(kSmemWStage + kSmemWStageBytes, 16);
    static constexpr std::uint32_t kSmemX =
        align_up(kSmemWBar + 8u * kMaxStageBuffers, 16);
    static constexpr std::uint32_t kSmemWarp = align_up(
        kSmemX + static_cast<std::uint32_t>(kTokensPerGroup * kXStride) * 2,
        16);
    static constexpr std::uint32_t kSmemSf =
        align_up(kSmemWarp + kWarps * 4, 16);

    __host__ __device__ static constexpr std::uint32_t sf_bytes(
        std::uint32_t padded_rows) {
        return kMxfp8
                   ? static_cast<std::uint32_t>(padded_rows) * (kKTileCols / 32)
                   : 0u;
    }
    __host__ __device__ static constexpr std::uint32_t part_offset(
        std::uint32_t padded_rows) {
        return kSmemSf + sf_bytes(padded_rows);
    }
    __host__ __device__ static constexpr std::uint32_t col_offset(
        std::uint32_t padded_rows) {
        return part_offset(padded_rows) +
               static_cast<std::uint32_t>(kKSplitCount * kTokensPerGroup *
                                          padded_rows) *
                   4u;
    }
    __host__ __device__ static constexpr std::uint32_t smem_bytes(int H) {
        const int max_rows = Chunks::max_chunk_rows(H);
        const int padded_rows =
            ((max_rows + kHiddenTileRows - 1) / kHiddenTileRows) *
            kHiddenTileRows;
        return align_up(
            col_offset(padded_rows) +
                static_cast<std::uint32_t>(kTokensPerGroup * padded_rows) * 4u,
            128u);
    }

    static_assert(kKTileCols % kKAlignment == 0 &&
                      kKTileCols % kScaleBlock == 0,
                  "the tail K tile must satisfy the MMA and scale alignment");
    static_assert(
        Config::kLatentUseBfloat16 ||
            (kMxfp8 ? (kScaleBlock == 32 && kKSuperBlockSize % kScaleBlock == 0)
                    : (kScaleBlock == 128 &&
                       kSuperBlocksPerKChunk * kKSuperBlockSize % kScaleBlock ==
                           0)),
        "K splits must satisfy the quantization scale alignment");
    static_assert(kHiddenTileRows % 16 == 0 &&
                      kHiddenTileRows % kElementsPerVector == 0,
                  "passes must tile rows in 16-row mma M tiles");
    static_assert(kMaxTokens % kTokensPerGroup == 0,
                  "tail groups tile the token capacity");
};

template <typename Dims>
constexpr std::int64_t tail_region_bytes(std::uint32_t hidden_size,
                                         std::uint32_t latent_size) {
    return TailGeometryT<Dims>::slot_region_bytes(
               static_cast<int>(hidden_size)) +
           TailGeometryT<Dims>::xbuf_region_bytes(latent_size);
}

}  // namespace halops::moe
