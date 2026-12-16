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

// Partition runtime output H into whole 16-row (two 16B-vector) MMA chunks.
template <int TpSize, int GroupSize>
struct OutputChunkLayout {
    static_assert(TpSize > 0 && GroupSize > 0, "chunk counts must be positive");
    static constexpr int kChunks = TpSize * GroupSize;
    static constexpr int kChunkRowGran = 16;
    static constexpr int kVecsPerGran =
        kChunkRowGran / tail::kElementsPerVector;
    static_assert(kChunkRowGran % tail::kElementsPerVector == 0,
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
        return chunk_vecs(H, c) * tail::kElementsPerVector;
    }

    __host__ __device__ static constexpr int shard_start(int H, int rank) {
        return chunk_start(H, rank * GroupSize);
    }

    __host__ __device__ static constexpr int shard_vecs(int H, int rank) {
        return chunk_start(H, (rank + 1) * GroupSize) -
               chunk_start(H, rank * GroupSize);
    }

    __host__ __device__ static constexpr int non_own_start(int H, int rank,
                                                           int grank) {
        const int total_non =
            H / tail::kElementsPerVector - shard_vecs(H, rank);
        const int base = total_non / GroupSize;
        const int rem = total_non % GroupSize;
        return grank * base + (grank < rem ? grank : rem);
    }

    __host__ __device__ static constexpr int non_own_vecs(int H, int rank,
                                                          int grank) {
        const int total_non =
            H / tail::kElementsPerVector - shard_vecs(H, rank);
        const int base = total_non / GroupSize;
        const int rem = total_non % GroupSize;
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
    std::uint32_t fc2_scale_columns = 0;
    std::uint32_t fc2_sf_atom_bytes = 0;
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
            hidden_rows / tail::kElementsPerVector - shard_vector_count;

        xbuf = local_mailbox_base + Geometry::slot_region_bytes(hidden_rows);
        local_mailbox = local_mailbox_base;
        mailbox_rank_stride_bytes =
            static_cast<std::int64_t>(Geometry::kMaxM) * hidden_rows * 2;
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
            non_owned_vectors / Geometry::kGroupSize);
        groups_with_extra_non_owned_vector = static_cast<std::uint32_t>(
            non_owned_vectors % Geometry::kGroupSize);
        latent_vector_count = latent_size / tail::kElementsPerVector;
        xbuf_row_bytes = latent_size * 2u;
        xbuf_parity_bytes = Geometry::kMaxM * xbuf_row_bytes;
        xbuf_vector_count = Geometry::kMaxM * latent_vector_count;
        xbuf_vectors_per_cta =
            (xbuf_vector_count + Geometry::kNumCtas - 1u) / Geometry::kNumCtas;
        fc2_scale_columns = latent_size / Geometry::kScaleBlock;
        fc2_sf_atom_bytes = ((fc2_scale_columns + 3u) / 4u) * 512u;
        stage_padding_vectors =
            (static_cast<std::uint32_t>(Geometry::kStageLd) - latent_size) /
            tail::kVectorBytes;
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
        return chunk_vector_count(chunk_index) * tail::kElementsPerVector;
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
    using WeightQuant =
        QuantSpec<Dims::kQuantConfig.kTailQuant, Dims::kQuantConfig.kBlockSize>;
    static constexpr bool kMxfp8 =
        Dims::kQuantConfig.kTailQuant == QuantMethod::kMXFP8;
    using ElementWeight = typename WeightQuant::ElementType;
    using ElementScale = typename WeightQuant::ScaleType;
    static constexpr int kTpSize = Config::kTpSize;
    static constexpr int kMaxM = static_cast<int>(Dims::kNumTokens);
    static constexpr int kTpg = Config::kTailTpg;
    static constexpr int kGroupSize = Config::kTailGsize;
    static constexpr std::uint32_t kWarps = WarpRole::kCalcWarpCount;
    static constexpr int kThreads =
        static_cast<int>(kWarps * WarpRole::kThreadsPerWarp);
    static constexpr int kInputVectorsPerThread = 1;
    static constexpr int kKTileCols =
        kThreads * kInputVectorsPerThread * tail::kElementsPerVector;

    static constexpr std::uint32_t kNumCtas = (kMaxM / kTpg) * kGroupSize;
    __host__ __device__ static constexpr std::int64_t xbuf_region_bytes(
        std::uint32_t latent_size) {
        return static_cast<std::int64_t>(2) * kMaxM * latent_size * 2;
    }

    __host__ __device__ static constexpr std::int64_t slot_region_bytes(int H) {
        return static_cast<std::int64_t>(2) * 2 * kTpSize * kMaxM * H * 2;
    }

    // Output chunk layout and Round-A geometry.
    using Chunks = OutputChunkLayout<kTpSize, kGroupSize>;

    // Round-B Hidden/M decomposition (fixed tile height, runtime tile count).
    static constexpr int kStage = Config::kTailStage;
    static constexpr int kWStagePad = Config::kTailWStagePad;
    static constexpr int kHiddenTileRows = Config::kTailHiddenTileRows;
    static constexpr int kMaxStageBufs = 2;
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
    static constexpr int kKSuperBlockSize = 64;
    static constexpr int kScaleBlock =
        static_cast<int>(WeightQuant::kBlockSize);
    static constexpr int kXPad = Config::kTailXPad;
    static constexpr int kKGran =
        kKSplitCount * kSuperBlocksPerKChunk * kKSuperBlockSize;
    static constexpr int kXStride = kKTileCols + kXPad;
    static constexpr int kStageLd = kKTileCols;

    // Shared-memory layout (fixed buffers + runtime-sized sf/part/col).
    static constexpr int kMaxStageSmemBytes = Config::kTailMaxStageSmemBytes;
    static constexpr std::uint32_t kPrefetchChunk = Config::kTailPrefetchChunk;
    __host__ __device__ static constexpr std::uint32_t align_up(
        std::uint32_t v, std::uint32_t a) {
        return (v + a - 1) / a * a;
    }
    static constexpr std::uint32_t kSmemWStage = 0;
    static constexpr std::uint32_t kStageBufBytes = static_cast<std::uint32_t>(
        tail::stage_smem_bytes<kHiddenTileRows, kStageLd, kWStagePad>());
    static constexpr std::uint32_t kSmemWStageBytes =
        kStage == 0 ? 0u : kMaxStageBufs * kStageBufBytes;
    static constexpr std::uint32_t kSmemWBar =
        align_up(kSmemWStage + kSmemWStageBytes, 16);
    static constexpr std::uint32_t kSmemX =
        align_up(kSmemWBar + 8u * kMaxStageBufs, 16);
    static constexpr std::uint32_t kSmemWarp =
        align_up(kSmemX + static_cast<std::uint32_t>(kTpg * kXStride) * 2, 16);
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
               static_cast<std::uint32_t>(kKSplitCount * kTpg * padded_rows) *
                   4u;
    }
    __host__ __device__ static constexpr std::uint32_t smem_bytes(int H) {
        const int max_rows = Chunks::max_chunk_rows(H);
        const int padded_rows =
            ((max_rows + kHiddenTileRows - 1) / kHiddenTileRows) *
            kHiddenTileRows;
        return align_up(col_offset(padded_rows) +
                            static_cast<std::uint32_t>(kTpg * padded_rows) * 4u,
                        128u);
    }

    static_assert(kKTileCols % kKGran == 0 && kKTileCols % kScaleBlock == 0,
                  "the tail K tile must satisfy the MMA and scale alignment");
    static_assert(
        kMxfp8
            ? (kScaleBlock == 32 && kKSuperBlockSize % kScaleBlock == 0)
            : (kScaleBlock == 128 &&
               kSuperBlocksPerKChunk % (kScaleBlock / kKSuperBlockSize) == 0),
        "K splits must satisfy the quantization scale alignment");
    static_assert(kHiddenTileRows % 16 == 0 &&
                      kHiddenTileRows % tail::kElementsPerVector == 0,
                  "passes must tile rows in 16-row mma M tiles");
    static_assert(kMaxM % kTpg == 0, "tail groups tile the token capacity");
};

template <typename Dims>
constexpr std::int64_t tail_region_bytes(std::uint32_t hidden_size,
                                         std::uint32_t latent_size) {
    return TailGeometryT<Dims>::slot_region_bytes(
               static_cast<int>(hidden_size)) +
           TailGeometryT<Dims>::xbuf_region_bytes(latent_size);
}

}  // namespace halops::moe
