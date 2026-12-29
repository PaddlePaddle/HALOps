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

#include <cutlass/arch/barrier.h>

#include <cstdint>
#include <cute/arch/copy_sm90_desc.hpp>
#include <cute/atom/mma_traits_sm100.hpp>
#include <cute/tensor.hpp>
#include <type_traits>

#include "kernel/moe/mma_core.cuh"
#include "kernel/moe/moe_configs.cuh"
#include "kernel/moe/moe_tail.cuh"
#include "kernel/moe/ptx_utils.cuh"

namespace halops::moe {

// Latent projection: N = tokens, M = latent width and K = hidden width.
template <typename Dims>
struct LatentDownGemmTraits {
    static constexpr std::uint32_t kGemmN = Dims::kNumTokens;

    using WeightQuant = QuantSpec<Dims::kQuantConfig.kLatentQuant>;
    using InputQuant = QuantSpec<Dims::kQuantConfig.kLatentQuant>;
    using OutputQuant = QuantSpec<Dims::kQuantConfig.kExpertsActQuant,
                                  Dims::kQuantConfig.kBlockSize>;

    // The output's scale image: a blockscaled recipe stages SfAtom slabs.
    static constexpr bool kOutputUseBlockscaled =
        OutputQuant::kMethod != QuantMethod::kBlockwiseFP8;

    using MmaElement = typename WeightQuant::ElementType;
    using ElementScale = typename WeightQuant::ScaleType;

    static constexpr std::uint32_t kTileShapeN = kGemmN;
    // Keep the weight tile at 32 KiB for both BF16 and FP8.
    static constexpr std::uint32_t kTileShapeM = 128u / sizeof(MmaElement);
    static constexpr std::uint32_t kTileShapeK = 256u;
    using TileShape =
        cute::Shape<cute::Int<kTileShapeM>, cute::Int<kTileShapeN>,
                    cute::Int<kTileShapeK>>;

    using MmaCore = moe::UmmaCore<WeightQuant, InputQuant, float, TileShape>;

    static constexpr auto kWeightScaleShape =
        WeightQuant::template ScaleShape<kTileShapeM, kTileShapeK>();
};

// Router projection with BF16 inputs and FP32 accumulation.
template <typename Dims>
struct RouterGemmTraits {
    static constexpr std::uint32_t kGemmM = Dims::kNumExperts;
    static constexpr std::uint32_t kGemmN = Dims::kNumTokens;

    static constexpr bool kUseUmma =
        Dims::KernelConfig::kRouterMma == MmaKind::kUmma;
    static constexpr std::uint32_t kNumCtasForRouter =
        Dims::KernelConfig::kNumCtasForRouter;

    // A 32x16 tile halves the number of CTAs reading each weight row
    // compared with 64x8, keeping the same number of logits per CTA.
    static constexpr bool kWideHmma =
        !kUseUmma && kGemmN == 32u && Dims::KernelConfig::kTpSize == 1 &&
        Dims::kQuantConfig.kExpertsQuant == QuantMethod::kMXFP4;
    static constexpr std::uint32_t kTileShapeN = kWideHmma ? 16u : 8u;
    static constexpr std::uint32_t kNumTilesN = kGemmN / kTileShapeN;

    static constexpr std::uint32_t kNumTilesM = kNumCtasForRouter / kNumTilesN;
    static constexpr std::uint32_t kTileShapeM = kGemmM / kNumTilesM;

    static constexpr std::uint32_t kTileShapeK = 256u;
    using TileShape =
        cute::Shape<cute::Int<kTileShapeM>, cute::Int<kTileShapeN>,
                    cute::Int<kTileShapeK>>;

    using WeightQuant = QuantSpec<QuantMethod::kNone>;
    using InputQuant = QuantSpec<QuantMethod::kNone>;
    using MmaElement = typename WeightQuant::ElementType;

    using MmaCore = cute::conditional_t<
        kUseUmma, moe::UmmaCore<WeightQuant, InputQuant, float, TileShape>,
        moe::HmmaCore<TileShape>>;

    static constexpr bool kStoreScores =
        Dims::KernelConfig::kMaxRouterGates > 1u;
    using LogitType = std::conditional_t<kStoreScores, float, __nv_bfloat16>;
};

template <typename Dims>
struct RoutedUpGemmTraits {
    static constexpr std::uint32_t kGemmN = Dims::kNumTokens;

    static constexpr std::uint32_t kTileShapeM = 128u;
    static constexpr std::uint32_t kTileShapeN = kGemmN;
    static constexpr std::uint32_t kTileShapeK = 256u;

    using WeightQuant = QuantSpec<Dims::kQuantConfig.kExpertsQuant>;
    using InputQuant = QuantSpec<Dims::kQuantConfig.kExpertsActQuant,
                                 Dims::kQuantConfig.kBlockSize>;
    using OutputQuant =
        QuantSpec<Dims::kQuantConfig.kExpertsActQuant, kTileShapeM / 2u>;
    static constexpr std::uint32_t kOutputQuantBlock = OutputQuant::kBlockSize;

    using MmaElement = typename WeightQuant::ElementType;
    using ElementScale = typename WeightQuant::ScaleType;
    using TileShape =
        cute::Shape<cute::Int<kTileShapeM>, cute::Int<kTileShapeN>,
                    cute::Int<kTileShapeK>>;
    using MmaCore = moe::UmmaCore<WeightQuant, InputQuant, float, TileShape>;
    using TiledMma = typename MmaCore::TiledMma;
    using ScaleTraits = typename MmaCore::ScaleTraits;

    using WeightSmemElement = typename MmaCore::SmemElementA;
    using ActElement = typename InputQuant::ElementType;

    static constexpr auto kWeightScaleShape =
        WeightQuant::template ScaleShape<kTileShapeM, kTileShapeK>();
};

template <typename Dims>
struct RoutedDownGemmTraits {
    static constexpr std::uint32_t kGemmN = Dims::kNumTokens;

    static constexpr std::uint32_t kTileShapeM = 128u;
    static constexpr std::uint32_t kTileShapeN = kGemmN;
    static constexpr std::uint32_t kTileShapeK = 128;

    using WeightQuant = QuantSpec<Dims::kQuantConfig.kExpertsQuant>;
    using InputQuant = RoutedUpGemmTraits<Dims>::OutputQuant;

    static constexpr bool kTp1Bs32MxFp4 =
        Dims::KernelConfig::kTpSize == 1 && kTileShapeN == 32u &&
        WeightQuant::kMethod == QuantMethod::kMXFP4;

    using MmaElement = typename WeightQuant::ElementType;
    using ElementScale = typename WeightQuant::ScaleType;
    using TileShape =
        cute::Shape<cute::Int<kTileShapeM>, cute::Int<kTileShapeN>,
                    cute::Int<kTileShapeK>>;
    using MmaCore = moe::UmmaCore<WeightQuant, InputQuant, float, TileShape>;
    using TiledMma = typename MmaCore::TiledMma;
    using ScaleTraits = typename MmaCore::ScaleTraits;
    using WeightSmemElement = typename MmaCore::SmemElementA;
    using ActElement = typename InputQuant::ElementType;

    // Adjacent down tiles fit in the weight storage released by one up tile.
    static constexpr auto kWeightTilesPerStage =
        RoutedUpGemmTraits<Dims>::MmaCore::kWeightTileBytes /
        MmaCore::kWeightTileBytes;

    __host__ __device__ static constexpr unsigned tiles_per_load(
        unsigned num_tiles_m) {
        return num_tiles_m % kWeightTilesPerStage == 0u ? kWeightTilesPerStage
                                                        : 1u;
    }

    static constexpr auto kWeightScaleShape =
        WeightQuant::template ScaleShape<kTileShapeM, kTileShapeK>();
};

// Shared-expert up projection over all tokens.
template <typename Dims>
struct SharedUpGemmTraits {
    static constexpr std::uint32_t kGemmN = Dims::kNumTokens;

    static constexpr std::uint32_t kTileShapeM = 128u;
    static constexpr std::uint32_t kTileShapeN = kGemmN;
    static constexpr std::uint32_t kTileShapeK = 256u;

    using WeightQuant = QuantSpec<Dims::kQuantConfig.kSharedQuant>;
    using InputQuant = QuantSpec<Dims::kQuantConfig.kSharedQuant,
                                 Dims::kQuantConfig.kBlockSize>;
    using OutputQuant =
        QuantSpec<Dims::kQuantConfig.kSharedQuant, kTileShapeM / 2u>;
    static constexpr std::uint32_t kOutputQuantBlock = OutputQuant::kBlockSize;

    using MmaElement = typename WeightQuant::ElementType;
    using ElementScale = typename WeightQuant::ScaleType;
    using TileShape =
        cute::Shape<cute::Int<kTileShapeM>, cute::Int<kTileShapeN>,
                    cute::Int<kTileShapeK>>;
    using MmaCore = moe::UmmaCore<WeightQuant, InputQuant, float, TileShape>;
    using TiledMma = typename MmaCore::TiledMma;
    using ScaleTraits = typename MmaCore::ScaleTraits;

    static constexpr auto kWeightScaleShape =
        WeightQuant::template ScaleShape<kTileShapeM, kTileShapeK>();
};

// The shared expert's down-projection: M hidden, N tokens, K intermediate.
template <typename Dims>
struct SharedDownGemmTraits {
    static constexpr std::uint32_t kGemmN = Dims::kNumTokens;

    static constexpr std::uint32_t kTileShapeM = 128u;
    static constexpr std::uint32_t kTileShapeN = kGemmN;
    static constexpr std::uint32_t kTileShapeK = 128u;

    using WeightQuant = QuantSpec<Dims::kQuantConfig.kSharedQuant>;
    using InputQuant = SharedUpGemmTraits<Dims>::OutputQuant;

    using MmaElement = typename WeightQuant::ElementType;
    using ElementScale = typename WeightQuant::ScaleType;
    using TileShape =
        cute::Shape<cute::Int<kTileShapeM>, cute::Int<kTileShapeN>,
                    cute::Int<kTileShapeK>>;
    using MmaCore = moe::UmmaCore<WeightQuant, InputQuant, float, TileShape>;
    using TiledMma = typename MmaCore::TiledMma;
    using ScaleTraits = typename MmaCore::ScaleTraits;

    static constexpr auto kWeightScaleShape =
        WeightQuant::template ScaleShape<kTileShapeM, kTileShapeK>();
};

template <typename Dims>
struct MoEKernelTraits {
    using MoEDims = Dims;
    using RoutedUpGemm = RoutedUpGemmTraits<Dims>;
    using RoutedDownGemm = RoutedDownGemmTraits<Dims>;
    using RouterGemm = RouterGemmTraits<Dims>;
    using LatentDownGemm = LatentDownGemmTraits<Dims>;
    using SharedUpGemm = SharedUpGemmTraits<Dims>;
    using SharedDownGemm = SharedDownGemmTraits<Dims>;
    using TailGeometry = moe::TailGeometryT<Dims>;

    // Latent output and routed-up input must use the same quantization recipe.
    static_assert(std::is_same_v<typename LatentDownGemm::OutputQuant,
                                 typename RoutedUpGemm::InputQuant>,
                  "the latent output recipe must be the up's input recipe");

    static constexpr std::uint32_t kThreads = Dims::KernelConfig::kBlockSize;

    static constexpr std::uint32_t kMaxGridSize =
        Dims::KernelConfig::kMaxGridSize;

    // Gate/up rows are interleaved in groups of kInterleaveGranularity.
    static constexpr std::uint32_t kInterleaveGranularity = 8u;
    static_assert(RoutedUpGemm::kTileShapeM % (2u * kInterleaveGranularity) ==
                      0u,
                  "The interleave period must divide the A tile's row "
                  "count.");
};

}  // namespace halops::moe
