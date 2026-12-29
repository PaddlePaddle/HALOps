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
#include <cstring>
#include <cute/tensor.hpp>
#include <type_traits>

#include "kernel/moe/mma_core.cuh"
#include "kernel/moe/moe_cluster.cuh"
#include "kernel/moe/moe_configs.cuh"
#include "kernel/moe/moe_shared_storage.cuh"
#include "kernel/moe/moe_tma.cuh"
#include "kernel/moe/moe_traits.cuh"
#include "kernel/moe/moe_workspace.cuh"
#include "kernel/moe/ptx_utils.cuh"
#include "kernel/moe/quant_utils.cuh"

namespace halops::moe {

// Latent down-projection computation shared by quantization variants.
template <typename KernelTraits>
struct LatentDownProjectionBase {
    using Traits = KernelTraits;
    using Dims = typename Traits::MoEDims;
    using LatentDownGemm = typename Traits::LatentDownGemm;
    using OutputQuant = typename LatentDownGemm::OutputQuant;
    using OutputScale = QuantScale<OutputQuant>;
    using SharedStorage = MoESharedStorage<Dims>;
    using Workspace = MoEWorkspace<Dims>;
    using MmaCore = typename LatentDownGemm::MmaCore;
    using ScaleTraits = typename MmaCore::ScaleTraits;

    static constexpr std::uint32_t kTileShapeM = LatentDownGemm::kTileShapeM;
    static constexpr std::uint32_t kTileShapeN = LatentDownGemm::kTileShapeN;
    using OutputQuantizer = RegisterQuantizer<OutputQuant, kTileShapeM>;
    using OutputValues = typename OutputQuantizer::Values;
    using QuantizedValues = typename OutputQuantizer::QuantizedValues;

    // TMA byte count for the staged BF16 input tile.
    static constexpr std::uint32_t kInputTileTxBytes =
        kTileShapeN * LatentDownGemm::kTileShapeK *
        static_cast<std::uint32_t>(sizeof(DataType::ElementA));
    static_assert(kTileShapeM <= 128u,
                  "a CTA's rows must sit inside one 128-row weight block");

    // The weight and input rings share one depth.
    static constexpr std::uint32_t kNumSlots =
        GemmSlots<Dims, LatentDownGemm>::kNumSlots;

    static constexpr std::uint32_t kNumFirstWeightTiles =
        kNumSlots < 3u ? kNumSlots : 3u;

    static constexpr std::uint32_t kOutChunkK =
        LatentDownSmem<Dims, LatentDownGemm>::kOutLboChunkK;
    static constexpr std::uint32_t kOutChunks = kTileShapeM / kOutChunkK;

    // 8-token columns per `16x256b` read.
    static constexpr std::uint32_t kTokenWindows = kTileShapeN / 8u;
    // B uses a padded token row in each contiguous K chunk.
    static constexpr std::uint64_t kBLbo =
        static_cast<std::uint64_t>(kTileShapeN + 1u) *
        LboChunkK<typename LatentDownGemm::InputQuant::ElementType>::value;
    using SBLayout = decltype(cute::make_layout(
        cute::make_shape(
            cute::make_shape(cute::Int<kTileShapeN>{},
                             cute::make_shape(cute::_16{}, cute::_2{})),
            cute::_1{}, cute::Int<MmaCore::kNumAtomKs>{}),
        cute::make_stride(
            cute::make_stride(
                cute::_16{}, cute::make_stride(cute::_1{}, cute::Int<kBLbo>{})),
            cute::_0{}, cute::Int<2u * static_cast<std::uint32_t>(kBLbo)>{})));

    // Original BF16 input in TMA's SW128 layout.
    using RawSBLayout = decltype(cute::UMMA::tile_to_mma_shape(
        cute::UMMA::Layout_K_SW128_Atom<
            typename LatentDownGemm::InputQuant::ElementType>{},
        cute::partition_shape_B(
            typename MmaCore::TiledMma{},
            cute::make_shape(cute::Int<kTileShapeN>{},
                             cute::Int<LatentDownGemm::kTileShapeK>{}))));

    // A 128-row atom interleaves 16-row groups across warp sub-partitions.
    static constexpr bool kNarrowAtom = MmaCore::kAtomShapeM == 64u;

    __device__ static std::uint32_t cta_idx(MoERuntime const& runtime) {
        return blockIdx.x - runtime.num_router_ctas * runtime.num_router_gates;
    }

    __device__ static std::uint32_t k_tiles_per_split(
        MoEProblemSize const& problem_size, MoERuntime const& runtime) {
        return runtime.latent_splits_divmod.div(static_cast<int>(
            problem_size.hidden_size / LatentDownGemm::kTileShapeK));
    }

    // The per-task constants every K tile reuses: the runtime split count
    // makes its divisions and modulos too costly to repeat per tile.
    struct SplitView {
        std::uint32_t split;
        std::uint32_t k_tile_base;
        std::uint32_t row_base;
        std::uint32_t scale_tile_base;
    };

    __device__ static SplitView make_view(MoERuntime const& runtime,
                                          std::uint32_t num_k_tiles) {
        const std::uint32_t cta = cta_idx(runtime);
        int quotient = 0;
        int remainder = 0;
        runtime.latent_splits_divmod.fast_divmod(quotient, remainder,
                                                 static_cast<int>(cta));
        const std::uint32_t split = static_cast<std::uint32_t>(remainder);
        const std::uint32_t row_base =
            static_cast<std::uint32_t>(quotient) * kTileShapeM;
        const auto scale_tile_base =
            (row_base / 128u * runtime.num_latent_splits + split) * num_k_tiles;
        return SplitView{split, split * num_k_tiles, row_base, scale_tile_base};
    }

    __device__ static auto* input_slot(SharedStorage* smem,
                                       std::uint32_t k_iter_id) {
        const auto slot = k_iter_id % kNumSlots;
        if constexpr (Dims::KernelConfig::kLatentUseBfloat16) {
            // CuTe's BF16 fragment requires its own storage-compatible type.
            return reinterpret_cast<typename MmaCore::TiledMma::ValTypeB*>(
                &smem->latent_down.input.data[slot][0][0][0]);
        } else {
            return &smem->latent_down.quantized_input.data[slot][0][0][0];
        }
    }

    __device__ static void run_load_input_k_loop(
        CUtensorMap const& tma_input_desc, SharedStorage* __restrict__ smem,
        std::uint32_t num_k_tiles, SplitView const& view) {
#pragma unroll 1
        for (std::uint32_t k_iter_id = 0; k_iter_id < num_k_tiles;
             ++k_iter_id) {
            const std::uint32_t slot = k_iter_id % kNumSlots;
            smem->barriers.latent_down.wait_input_empty(k_iter_id);

            smem->barriers.latent_down.input_ready.arrive(k_iter_id,
                                                          kInputTileTxBytes);
            load_input_tile_chunks<kTileShapeN>(
                tma_input_desc, view.k_tile_base + k_iter_id,
                /*token_start=*/0u, smem->latent_down.input.data[slot],
                smem->barriers.latent_down.input_ready.raw(slot));
        }
    }

    // Packed MX scales and weights share one transaction barrier, including
    // the tiles issued in the prologue.
    __device__ static void load_weight_tile(
        CUtensorMap const& tma_latent_down_weight_desc,
        const typename LatentDownGemm::ElementScale* __restrict__ scale,
        SharedStorage* __restrict__ smem, std::uint32_t k_iter_id,
        ScaleLayout scale_layout, SplitView const& view,
        std::uint64_t cache_hint) {
        const std::uint32_t slot = k_iter_id % kNumSlots;
        auto& ready = smem->barriers.latent_down.weight_ready;
        const bool packed =
            MmaCore::kUseBlockscaled && scale_layout == ScaleLayout::kSfAtom;
        ready.arrive(k_iter_id, MmaCore::kWeightTileBytes +
                                    (packed ? ScaleTraits::kSfaSmemBytes : 0u));
        const auto k_tile = view.k_tile_base + k_iter_id;
        tma_load_3d(tma_latent_down_weight_desc, /*coord0=*/0u,
                    /*coord1=*/view.row_base,
                    /*coord2=*/k_tile * MmaCore::kNumSwizzleBoxKs,
                    &smem->latent_down.w_latent_down[slot][0][0][0],
                    ready.raw(slot), cache_hint);
        if constexpr (MmaCore::kUseBlockscaled) {
            if (packed) {
                const auto tile = view.scale_tile_base + k_iter_id;
                tma_load_1d(scale + tile * ScaleTraits::kSfaSmemBytes,
                            ScaleTraits::kSfaSmemBytes,
                            smem->latent_down.w_scale[k_iter_id],
                            ready.raw(slot));
            }
        }
    }

    __device__ static void prefetch_first_weight_tiles(
        CUtensorMap const& tma_latent_down_weight_desc,
        SharedStorage* __restrict__ smem, MoEProblemSize const& problem_size,
        MoERuntime const& runtime,
        const typename LatentDownGemm::ElementScale* __restrict__ scale,
        ScaleLayout scale_layout) {
        const auto num_k_tiles = k_tiles_per_split(problem_size, runtime);
        const auto view = make_view(runtime, num_k_tiles);
#pragma unroll
        for (std::uint32_t tile = 0; tile < kNumFirstWeightTiles; ++tile) {
            if (tile < num_k_tiles) {
                load_weight_tile(tma_latent_down_weight_desc, scale, smem, tile,
                                 scale_layout, view, get_tma_cache_hint(true));
            }
        }
    }

    __device__ static void run_load_weight_k_loop(
        CUtensorMap const& tma_latent_down_weight_desc,
        const typename LatentDownGemm::ElementScale* __restrict__ scale,
        SharedStorage* __restrict__ smem, std::uint32_t num_k_tiles,
        ScaleLayout scale_layout, SplitView const& view) {
#pragma unroll 1
        for (std::uint32_t i = kNumFirstWeightTiles; i < num_k_tiles; ++i) {
            smem->barriers.latent_down.wait_weight_empty(i);
            load_weight_tile(tma_latent_down_weight_desc, scale, smem, i,
                             scale_layout, view,
                             get_tma_cache_hint(!MmaCore::kUseBlockscaled));
        }
    }

    template <typename CtaMma>
    __device__ static auto make_accumulator_fragment(CtaMma& cta_mma) {
        // Shape-only proxy: make_fragment_C only reads the shape.
        return cta_mma.make_fragment_C(
            cta_mma.partition_C(cute::make_identity_tensor(cute::make_shape(
                cute::Int<kTileShapeM>{}, cute::Int<kTileShapeN>{}))));
    }

    __device__ static std::uint32_t group_idx(std::uint32_t warp_idx) {
        return kNarrowAtom ? warp_idx : 2u * (warp_idx & 3u) + (warp_idx >> 2);
    }

    __device__ static std::uint32_t lane_base(std::uint32_t warp_idx) {
        return kNarrowAtom ? 32u * warp_idx : 16u * group_idx(warp_idx);
    }

    // Quantize a staged BF16 tile and publish its FP8 operand to the MMA.
    __device__ static void quantize_input_tile(SharedStorage* __restrict__ smem,
                                               std::uint32_t batch_size,
                                               std::uint32_t k_iter_id) {
        using InputQuant = typename LatentDownGemm::InputQuant;
        constexpr bool kMxfp8 = InputQuant::kMethod == QuantMethod::kMXFP8;
        using Quantizer = SmemTileQuantizer<InputQuant, kTileShapeN,
                                            LatentDownGemm::kTileShapeK>;
        static_assert(kTileShapeN == LatentDownGemm::kGemmN,
                      "the staged tile must span the scale table's token axis");
        auto& barriers = smem->barriers.latent_down;
        if constexpr (kMxfp8) {
            // Input and weight slots share the previous MMA's completion.
            barriers.wait_weight_empty(k_iter_id);
        } else if constexpr (kNumSlots == 2u) {
            // With one tile staged ahead, the next slot still holds scales
            // that other warps may be reading during dequantization.
            barriers.wait_accumulator_empty(k_iter_id);
        }
        barriers.input_ready.wait(k_iter_id);

        const auto slot = k_iter_id % kNumSlots;
        const auto warp_idx = WarpRole::get_calc_warp_idx();
        const Quantizer quantizer(slot, /*row_start=*/0u, batch_size);
        auto& output = smem->latent_down.quantized_input;
        quantizer.quantize(warp_idx, WarpRole::kCalcWarpCount,
                           &smem->latent_down.input.data[slot][0][0][0],
                           output.data, output.scale_ptr());
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        WarpRole::sync_calc_threads();
        if (warp_idx == 0u && WarpRole::get_lane_idx() == 0u) {
            barriers.input_empty.arrive(k_iter_id);
        }
    }

    // Each lane owns the same features when loading BF16 and storing FP8.
    __device__ static OutputValues load_output_values(
        SharedStorage* __restrict__ smem, std::uint32_t tok,
        std::uint32_t lane_idx) {
        OutputValues values;
#pragma unroll
        for (std::uint32_t i = 0; i < OutputQuantizer::kValuesPerThread; ++i) {
            const auto feature = i * WarpRole::kThreadsPerWarp + lane_idx;
            const float value = __bfloat162float(
                smem->latent_down
                    .act_out[feature / kOutChunkK][tok][feature % kOutChunkK]);
            values[i] = value == value ? value : 0.0f;
        }
        return values;
    }

    __device__ static void store_output_values(
        Workspace const* __restrict__ workspace, std::uint32_t token,
        std::uint32_t lane_idx, const QuantizedValues& quantized,
        SplitView const& view) {
#pragma unroll
        for (std::uint32_t i = 0; i < OutputQuantizer::kValuesPerThread; ++i) {
            const auto feature = i * WarpRole::kThreadsPerWarp + lane_idx;
            workspace->latent_down_out.value(token, view.row_base + feature) =
                quantized[i];
        }
    }

    // One lane writes the scales shared by a warp or a group of CTAs.
    __device__ static void store_output_scales(
        Workspace const* __restrict__ workspace, std::uint32_t token,
        const typename OutputQuantizer::ScaleArray& scales,
        SplitView const& view) {
        auto& output = workspace->latent_down_out;
        constexpr auto kGroups = OutputQuantizer::kNumGroups;
        const auto first_group = view.row_base / OutputQuant::kBlockSize;
        if constexpr (OutputQuant::kMethod == QuantMethod::kMXFP8) {
            // Each tile covers one aligned 2- or 4-byte slice of an SfAtom.
            static_assert(sizeof(scales) == kGroups &&
                          (kGroups == 2u || kGroups == 4u));
            auto* dest = &output.scale(token, first_group);
            memcpy(__builtin_assume_aligned(dest, kGroups), scales,
                   sizeof(scales));
        } else {
            static_assert(kGroups == 1u);
            output.scale(token, first_group) = scales[0];
        }
    }

    // A calc warp owns one token and all complete scale groups in its M tile.
    __device__ static void quantize_local_output(
        Workspace const* __restrict__ workspace,
        SharedStorage* __restrict__ smem, std::uint32_t batch_size,
        SplitView const& view) {
        using Quantizer = OutputQuantizer;
        const auto warp_idx = WarpRole::get_warp_idx();
        if (!WarpRole::is_calc_warp(warp_idx)) return;

        const auto lane_idx = WarpRole::get_lane_idx();
        for (auto tok = warp_idx; tok < kTileShapeN;
             tok += WarpRole::kCalcWarpCount) {
            QuantizedValues quantized = {};
            typename Quantizer::ScaleArray scales;
            if (tok < batch_size) {
                const auto values = load_output_values(smem, tok, lane_idx);
                Quantizer::quantize(values, quantized, scales);
            } else {
#pragma unroll
                for (std::uint32_t g = 0; g < Quantizer::kNumGroups; ++g) {
                    scales[g] = OutputScale::kPadding;
                }
            }
            store_output_values(workspace, tok, lane_idx, quantized, view);
            if (lane_idx == 0u) {
                store_output_scales(workspace, tok, scales, view);
            }
        }
    }

    // A 128-feature scale spans two 64-row BF16 tiles. Keep each lane's
    // values in registers while the CTAs exchange their token maxima.
    __device__ static void quantize_cluster_output(
        Workspace const* __restrict__ workspace,
        SharedStorage* __restrict__ smem, std::uint32_t batch_size,
        SplitView const& view, MoERuntime const& runtime) {
        constexpr auto kGroupSize = OutputQuant::kBlockSize / kTileShapeM;
        static_assert(OutputQuant::kMethod == QuantMethod::kBlockwiseFP8 &&
                      kGroupSize * kTileShapeM == OutputQuant::kBlockSize);
        static_assert(kTileShapeN % WarpRole::kCalcWarpCount == 0u);
        constexpr auto kTokensPerWarp = kTileShapeN / WarpRole::kCalcWarpCount;
        const auto warp_idx = WarpRole::get_warp_idx();
        const auto lane_idx = WarpRole::get_lane_idx();
        const auto rank = (view.row_base / kTileShapeM) % kGroupSize;
        // Only split leaders exchange values. All splits join the barriers.
        const bool is_calc =
            view.split == 0u && WarpRole::is_calc_warp(warp_idx);
        OutputValues values[kTokensPerWarp];
        float amax[kTokensPerWarp] = {};
        if (is_calc) {
#pragma unroll
            for (std::uint32_t t = 0; t < kTokensPerWarp; ++t) {
                const auto tok = warp_idx + t * WarpRole::kCalcWarpCount;
                if (tok >= batch_size) continue;
                values[t] = load_output_values(smem, tok, lane_idx);
                const float local_max =
                    OutputQuantizer::get_lane_abs_max(values[t], 0u);
                // Use the warp intrinsic to keep all lanes in the reduction
                // even though only lane 0 consumes the result.
                amax[t] = __uint_as_float(
                    __reduce_max_sync(0xffffffffu, __float_as_uint(local_max)));
                if (lane_idx == 0u) {
                    smem->latent_down.token_amax[tok] = amax[t];
                }
            }
        }
        cluster_arrive_and_wait();

        if (is_calc && lane_idx == 0u) {
#pragma unroll
            for (std::uint32_t t = 0; t < kTokensPerWarp; ++t) {
                const auto tok = warp_idx + t * WarpRole::kCalcWarpCount;
                if (tok >= batch_size) continue;
                auto* local = &smem->latent_down.token_amax[tok];
#pragma unroll
                for (std::uint32_t r = 0; r < kGroupSize; ++r) {
                    if (r == rank) continue;
                    const auto base = cute::block_rank_in_cluster() -
                                      rank * runtime.num_latent_splits;
                    const auto peer = cluster_map_shared_rank(
                        local, base + r * runtime.num_latent_splits);
                    amax[t] = fmaxf(amax[t], cluster_load_f32(peer));
                }
            }
        }
        // Finish all peer reads before any CTA reuses its shared memory.
        cluster_arrive_and_wait();

        if (!is_calc) return;
#pragma unroll
        for (std::uint32_t t = 0; t < kTokensPerWarp; ++t) {
            const auto tok = warp_idx + t * WarpRole::kCalcWarpCount;
            QuantizedValues quantized = {};
            typename OutputQuantizer::ScaleArray scales = {
                OutputScale::kPadding};
            if (tok < batch_size) {
                const float group_max = __shfl_sync(0xffffffffu, amax[t], 0);
                scales[0] = OutputQuantizer::quantize_from_amax(
                    values[t], 0u, group_max, quantized);
            }
            store_output_values(workspace, tok, lane_idx, quantized, view);
            if (rank == 0u && lane_idx == 0u) {
                store_output_scales(workspace, tok, scales, view);
            }
        }
    }

    __device__ static void epilogue(Workspace const* __restrict__ workspace,
                                    SharedStorage* __restrict__ smem,
                                    std::uint32_t batch_size,
                                    float const (&acc)[kTokenWindows][4],
                                    SplitView const& view,
                                    MoERuntime const& runtime) {
        if (WarpRole::is_calc_warp(WarpRole::get_warp_idx())) {
            if (runtime.num_latent_splits > 1u) {
                store_splited_mma_out(smem, acc);
            } else {
                writeback(workspace, smem, acc, view);
                WarpRole::sync_calc_threads();
            }
        }
        if (runtime.num_latent_splits > 1u) {
            join_split_k(workspace, smem, view, runtime);
        }
        constexpr bool kClusterOutput = OutputQuant::kBlockSize > kTileShapeM;
        if constexpr (kClusterOutput) {
            // The first cluster barrier also releases the split-K readers.
            quantize_cluster_output(workspace, smem, batch_size, view, runtime);
        } else {
            // Release peer reads now and wait after output quantization.
            if (runtime.num_latent_splits > 1u) ClusterSplitK<Dims>::arrive();
            if (view.split == 0u) {
                quantize_local_output(workspace, smem, batch_size, view);
            }
        }
        // Routed up counts one task per M tile, regardless of split count.
        if (view.split == 0u) {
            if (threadIdx.x < kOutChunks) {
                workspace->latent_down_out.clear_pad_row(
                    view.row_base / kOutChunkK + threadIdx.x);
            }
            __syncthreads();
            if (threadIdx.x == 0u) {
                workspace->cta_comm->publish_latent_tasks(smem->launch_parity,
                                                          1u);
            }
        }
        if constexpr (!kClusterOutput) {
            if (runtime.num_latent_splits > 1u) ClusterSplitK<Dims>::wait();
        }
    }

    __device__ static void writeback(Workspace const* __restrict__ workspace,
                                     SharedStorage* __restrict__ smem,
                                     float const (&acc)[kTokenWindows][4],
                                     SplitView const& view) {
        const std::uint32_t warp_idx = WarpRole::get_warp_idx();
        const std::uint32_t lane_idx = WarpRole::get_lane_idx();
        constexpr std::uint32_t kWriterWarps = kTileShapeM / 16u;
        if (warp_idx >= kWriterWarps) return;
        const std::uint32_t base = view.row_base;
        const std::uint32_t row =
            base + 16u * group_idx(warp_idx) + lane_idx / 4u;
#pragma unroll
        for (std::uint32_t g = 0; g < kTokenWindows; ++g) {
            const std::uint32_t tok_local = 8u * g + 2u * (lane_idx & 3u);
#pragma unroll
            for (std::uint32_t i = 0; i < 4u; ++i) {
                const std::uint32_t row_local = row + 8u * (i / 2u) - base;
                smem->latent_down
                    .act_out[row_local / kOutChunkK][tok_local + i % 2u]
                            [row_local % kOutChunkK] =
                    __float2bfloat16_rn(acc[g][i]);
            }
        }
    }

    // Half of a split-K sum: the calc warps' partials, staged for the peer
    // reduction.
    __device__ static void store_splited_mma_out(
        SharedStorage* __restrict__ smem,
        float const (&acc)[kTokenWindows][4]) {
        const std::uint32_t warp_idx = WarpRole::get_warp_idx();
        const std::uint32_t lane_idx = WarpRole::get_lane_idx();
        if (warp_idx >= kTileShapeM / 16u) return;
        const std::uint32_t row = 16u * group_idx(warp_idx) + lane_idx / 4u;
        const std::uint32_t t0 = lane_idx & 3u;
#pragma unroll
        for (std::uint32_t g = 0; g < kTokenWindows; ++g) {
#pragma unroll
            for (std::uint32_t i = 0; i < 4u; ++i) {
                smem->latent_down.splited_mma_out[row + 8u * (i / 2u)]
                                                 [8u * g + 2u * t0 + i % 2u] =
                    acc[g][i];
            }
        }
    }

    // Split 0 reduces peer outputs and quantizes output.
    __device__ static void join_split_k(Workspace const* __restrict__ workspace,
                                        SharedStorage* __restrict__ smem,
                                        SplitView const& view,
                                        MoERuntime const& runtime) {
        // Every thread joins: the cluster barrier is block-collective.
        __syncthreads();
        ClusterSplitK<Dims>::sync();
        if (view.split == 0u) {
            const std::uint32_t warp_idx = WarpRole::get_warp_idx();
            if (WarpRole::is_calc_warp(warp_idx)) {
                if (warp_idx < kTileShapeM / 16u) {
                    const std::uint32_t lane_idx = WarpRole::get_lane_idx();
                    const std::uint32_t row =
                        16u * group_idx(warp_idx) + lane_idx / 4u;
                    const std::uint32_t t0 = lane_idx & 3u;
                    ClusterSplitK<Dims> cluster(runtime.num_latent_splits);
                    cluster.map_from_leader(
                        &smem->latent_down.splited_mma_out[0][0]);
                    float acc[kTokenWindows][4] = {};
#pragma unroll
                    for (std::uint32_t g = 0; g < kTokenWindows; ++g) {
#pragma unroll
                        for (std::uint32_t i = 0; i < 4u; ++i) {
                            const std::uint32_t at =
                                (row + 8u * (i / 2u)) * kTileShapeN +
                                (8u * g + 2u * t0 + i % 2u);
                            acc[g][i] = cluster.split_sum(at);
                        }
                    }
                    writeback(workspace, smem, acc, view);
                }
                WarpRole::sync_calc_threads();
            }
        }
    }

    // Read the completed TMEM sum once for this split.
    __device__ static void load_accumulators(SharedStorage* __restrict__ smem,
                                             float (&acc)[kTokenWindows][4]) {
        const std::uint32_t warp_idx = WarpRole::get_warp_idx();
        // Each warp reads its 16-row TMEM fragment.
        constexpr std::uint32_t kReaderWarps = kTileShapeM / 16u;
        smem->barriers.latent_down.accumulator_ready.wait(0u);
        tcgen05_fence_after_thread_sync();
        if (warp_idx >= kReaderWarps) return;
#pragma unroll
        for (std::uint32_t g = 0; g < kTokenWindows; ++g) {
            tmem_ld_16x256b1x(
                tmem_addr(smem->tmem_ptr, lane_base(warp_idx), g * 8u), acc[g]);
            cutlass::arch::fence_view_async_tmem_load();
        }
    }
};

template <typename KernelTraits,
          bool UseBlockscaled =
              KernelTraits::LatentDownGemm::MmaCore::kUseBlockscaled>
struct LatentDownProjection;

// MXFP8 uses blockscaled UMMA and one UE8M0 output scale per 32 rows.
template <typename KernelTraits>
struct LatentDownProjection<KernelTraits, true>
    : LatentDownProjectionBase<KernelTraits> {
    using Base = LatentDownProjectionBase<KernelTraits>;
    using typename Base::Dims;
    using typename Base::LatentDownGemm;
    using typename Base::MmaCore;
    using typename Base::SBLayout;
    using typename Base::ScaleTraits;
    using typename Base::SharedStorage;
    using typename Base::Traits;
    using typename Base::Workspace;

    static_assert(MmaCore::kUseBlockscaled,
                  "LatentDownProjection<true> requires a blockscaled MMA core");

    static constexpr std::uint32_t kAccColumns = Base::kTileShapeN;
    static constexpr std::uint32_t kSfaTmemOffset = kAccColumns;
    static constexpr std::uint32_t kSfbTmemOffset =
        kSfaTmemOffset + ScaleTraits::kSfaTmemColumns;

    // Clear SFB padding during TMA loads.
    __device__ static void zero_sf_slots(SharedStorage* __restrict__ smem) {
        constexpr std::uint32_t kSfWords =
            Base::kNumSlots * (128u * (LatentDownGemm::kTileShapeK / 32u)) / 4u;
        auto* const sf = reinterpret_cast<std::uint32_t*>(
            &smem->latent_down.quantized_input.scale[0][0]);
        for (std::uint32_t i = threadIdx.x; i < kSfWords;
             i += WarpRole::kCalcWarpCount * WarpRole::kThreadsPerWarp) {
            sf[i] = 0u;
        }
        WarpRole::sync_calc_threads();
    }

    // 128 rows x 4 K groups, the K-tile granularity of the weight's SfAtom.
    static constexpr std::uint32_t kSfAtomBytes = 512u;
    static_assert(ScaleTraits::kSfaSmemBytes == 2u * kSfAtomBytes,
                  "a K tile stages two 4-group SfAtoms");

    // Each lane packs four rows. Adjacent lanes read consecutive K tiles.
    __device__ static void build_plain_scales(
        const std::uint8_t* __restrict__ natural,
        SharedStorage* __restrict__ smem, std::uint32_t num_k_tiles,
        std::uint32_t blocks_k, Base::SplitView const& view) {
        constexpr auto kTilesPerRow = WarpRole::kCalcWarpCount;
        const auto row_in_band = threadIdx.x / kTilesPerRow;
        const std::uint8_t* const src =
            natural + static_cast<std::size_t>(view.row_base) * blocks_k;
#pragma unroll 1
        for (std::uint32_t i = threadIdx.x % kTilesPerRow; i < num_k_tiles;
             i += kTilesPerRow) {
            const auto k_tile = view.k_tile_base + i;
            auto* dst = smem->latent_down.w_scale[i] + row_in_band * 16u;
#pragma unroll
            for (std::uint32_t q = 0; q < 2u; ++q) {
                std::uint32_t words[4];
#pragma unroll
                for (std::uint32_t band = 0; band < 4u; ++band) {
                    const std::uint32_t row = 32u * band + row_in_band;
                    words[band] = *reinterpret_cast<const std::uint32_t*>(
                        src + static_cast<std::size_t>(row) * blocks_k +
                        k_tile * 8u + 4u * q);
                }
                *reinterpret_cast<uint4*>(dst + q * kSfAtomBytes) =
                    make_uint4(words[0], words[1], words[2], words[3]);
            }
        }
        // quantize_input_tile fences these stores before the first MMA.
    }

    __device__ static void run(
        CUtensorMap const& tma_latent_down_weight_desc,
        CUtensorMap const& tma_input_desc,
        const typename LatentDownGemm::
            ElementScale* __restrict__ latent_down_weight_scale,
        Workspace const* __restrict__ workspace,
        SharedStorage* __restrict__ smem, ScaleLayout latent_scale_layout,
        MoEProblemSize const& problem_size, MoERuntime const& runtime) {
        if (!runtime.is_latent_cta()) return;

        const std::uint32_t batch_size = problem_size.num_tokens;
        const std::uint32_t num_k_tiles =
            Base::k_tiles_per_split(problem_size, runtime);
        const auto view = Base::make_view(runtime, num_k_tiles);
        const std::uint32_t warp_idx = WarpRole::get_warp_idx();
        float acc[Base::kTokenWindows][4] = {};
        if (WarpRole::is_other_loader_thread()) {
            Base::run_load_input_k_loop(tma_input_desc, smem, num_k_tiles,
                                        view);
        } else if (WarpRole::is_weight_loader_thread()) {
            Base::run_load_weight_k_loop(
                tma_latent_down_weight_desc, latent_down_weight_scale, smem,
                num_k_tiles, latent_scale_layout, view);
        } else if (WarpRole::is_mma_issuer_warp(warp_idx)) {
            run_mma_k_loop(smem, smem->tmem_ptr, num_k_tiles);
        } else if (WarpRole::is_calc_warp(warp_idx)) {
            zero_sf_slots(smem);
            if (latent_scale_layout == ScaleLayout::kPlain) {
                build_plain_scales(latent_down_weight_scale, smem, num_k_tiles,
                                   problem_size.hidden_size / 32u, view);
            }
#pragma unroll 1
            for (std::uint32_t k_iter_id = 0; k_iter_id < num_k_tiles;
                 ++k_iter_id) {
                Base::quantize_input_tile(smem, batch_size, k_iter_id);
            }
            Base::load_accumulators(smem, acc);
        }
        Base::epilogue(workspace, smem, batch_size, acc, view, runtime);
    }

    __device__ static void run_mma_k_loop(SharedStorage* __restrict__ smem,
                                          std::uint32_t tmem_base,
                                          std::uint32_t num_k_tiles) {
        typename MmaCore::TiledMma tiled_mma{};
        auto cta_mma = tiled_mma.get_slice(cute::_0{});
        cute::Tensor tCt = Base::make_accumulator_fragment(cta_mma);
#pragma unroll 1
        for (std::uint32_t k_iter_id = 0; k_iter_id < num_k_tiles;
             ++k_iter_id) {
            const std::uint32_t w_slot = k_iter_id % Base::kNumSlots;
            smem->barriers.latent_down.template wait_mma_ready<true, false>(
                k_iter_id);
            auto tCsB = cute::make_tensor(
                cute::make_smem_ptr(Base::input_slot(smem, k_iter_id)),
                SBLayout{});
            cute::Tensor tCrB = cta_mma.make_fragment_B(tCsB);
            // SFA spans the full split, SFB follows the activation ring.
            std::uint8_t* const sfa = &smem->latent_down.w_scale[k_iter_id][0];
            std::uint8_t* const sfb =
                &smem->latent_down.quantized_input
                     .scale[k_iter_id % Base::kNumSlots][0];
            if (cute::elect_one_sync()) {
                ScaleTraits::copy_sfa_to_tmem(sfa, tmem_base + kSfaTmemOffset);
                ScaleTraits::copy_sfb_to_tmem(sfb, tmem_base + kSfbTmemOffset);
                MmaCore::run(tiled_mma, cta_mma,
                             &smem->latent_down.w_latent_down[w_slot][0][0][0],
                             tCrB, tCt, tmem_addr(tmem_base, 0u, 0u),
                             tmem_base + kSfaTmemOffset,
                             tmem_base + kSfbTmemOffset,
                             /*accumulate=*/k_iter_id != 0u);
            }

            cutlass::arch::umma_arrive(
                smem->barriers.latent_down.weight_empty.raw(k_iter_id));
        }
        // Publish the completed split once, after all K tiles.
        cutlass::arch::umma_arrive(
            smem->barriers.latent_down.accumulator_ready.raw(0u));
    }
};

// Non-blockscaled MMA uses BF16 or blockwise FP8 operands.
template <typename KernelTraits>
struct LatentDownProjection<KernelTraits, false>
    : LatentDownProjectionBase<KernelTraits> {
    using Base = LatentDownProjectionBase<KernelTraits>;
    using typename Base::Dims;
    using typename Base::LatentDownGemm;
    using typename Base::MmaCore;
    using typename Base::SharedStorage;
    using typename Base::Traits;
    using typename Base::Workspace;

    static_assert(
        !MmaCore::kUseBlockscaled,
        "LatentDownProjection<false> requires a non-blockscaled MMA core");

    static constexpr std::uint32_t kTmemAccSlots =
        GemmSlots<Dims, LatentDownGemm>::kTmemAccSlots;
    static constexpr std::uint32_t kAccColumns =
        get_gemm_acc_columns<LatentDownGemm>();
    static constexpr bool kUseBfloat16 = Dims::KernelConfig::kLatentUseBfloat16;
    static_assert(!kUseBfloat16 || kTmemAccSlots == 1u,
                  "BF16 accumulates all K tiles in one TMEM slot");

    __device__ static void run(
        CUtensorMap const& tma_latent_down_weight_desc,
        CUtensorMap const& tma_input_desc,
        const typename LatentDownGemm::
            ElementScale* __restrict__ latent_down_weight_scale,
        Workspace const* __restrict__ workspace,
        SharedStorage* __restrict__ smem, ScaleLayout latent_scale_layout,
        MoEProblemSize const& problem_size, MoERuntime const& runtime) {
        if (!runtime.is_latent_cta()) return;

        const std::uint32_t batch_size = problem_size.num_tokens;
        const std::uint32_t num_k_tiles =
            Base::k_tiles_per_split(problem_size, runtime);
        const auto view = Base::make_view(runtime, num_k_tiles);
        const std::uint32_t warp_idx = WarpRole::get_warp_idx();
        float acc[Base::kTokenWindows][4] = {};
        if (WarpRole::is_other_loader_thread()) {
            Base::run_load_input_k_loop(tma_input_desc, smem, num_k_tiles,
                                        view);
        } else if (WarpRole::is_weight_loader_thread()) {
            Base::run_load_weight_k_loop(
                tma_latent_down_weight_desc, latent_down_weight_scale, smem,
                num_k_tiles, latent_scale_layout, view);
        } else if (WarpRole::is_mma_issuer_warp(warp_idx)) {
            run_mma_k_loop(smem, smem->tmem_ptr, num_k_tiles);
        } else if (WarpRole::is_calc_warp(warp_idx)) {
            if constexpr (kUseBfloat16) {
                Base::load_accumulators(smem, acc);
            } else {
                run_quantize_and_dequant_k_loop(smem, latent_down_weight_scale,
                                                batch_size, num_k_tiles, acc,
                                                view);
            }
        }
        Base::epilogue(workspace, smem, batch_size, acc, view, runtime);
    }

    __device__ static void run_mma_k_loop(SharedStorage* __restrict__ smem,
                                          std::uint32_t tmem_base,
                                          std::uint32_t num_k_tiles) {
        using BLayout =
            std::conditional_t<kUseBfloat16, typename Base::RawSBLayout,
                               typename Base::SBLayout>;
        auto& barriers = smem->barriers.latent_down;
        typename MmaCore::TiledMma tiled_mma{};
        auto cta_mma = tiled_mma.get_slice(cute::_0{});
        cute::Tensor tCt = Base::make_accumulator_fragment(cta_mma);
#pragma unroll 1
        for (std::uint32_t k_iter_id = 0; k_iter_id < num_k_tiles;
             ++k_iter_id) {
            const std::uint32_t acc_slot = k_iter_id % kTmemAccSlots;
            const std::uint32_t w_slot = k_iter_id % Base::kNumSlots;
            // FP8 waits for input quantization and a free accumulator slot.
            barriers.template wait_mma_ready<!kUseBfloat16, !kUseBfloat16>(
                k_iter_id);
            auto tCsB = cute::make_tensor(
                cute::make_smem_ptr(Base::input_slot(smem, k_iter_id)),
                BLayout{});
            cute::Tensor tCrB = cta_mma.make_fragment_B(tCsB);
            MmaCore::template run<MmaCore::kNumQuantBlocksB>(
                tiled_mma, cta_mma,
                &smem->latent_down.w_latent_down[w_slot][0][0][0], tCrB, tCt,
                tmem_addr(tmem_base, 0u, acc_slot * kAccColumns),
                /*accumulate=*/kUseBfloat16 && k_iter_id != 0u);

            cutlass::arch::umma_arrive(barriers.weight_empty.raw(k_iter_id));
            if constexpr (kUseBfloat16) {
                cutlass::arch::umma_arrive(barriers.input_empty.raw(k_iter_id));
            } else {
                // Each FP8 tile needs its own scales before accumulation.
                cutlass::arch::umma_arrive(
                    barriers.accumulator_ready.raw(acc_slot));
            }
        }
        if constexpr (kUseBfloat16) {
            cutlass::arch::umma_arrive(barriers.accumulator_ready.raw(0u));
        }
    }

    __device__ static void run_quantize_and_dequant_k_loop(
        SharedStorage* __restrict__ smem,
        const typename LatentDownGemm::ElementScale* __restrict__ w_scale,
        std::uint32_t batch_size, std::uint32_t num_k_tiles,
        float (&acc)[Base::kTokenWindows][4], Base::SplitView const& view) {
        constexpr std::uint32_t kStageAhead = 1u;
        Base::quantize_input_tile(smem, batch_size, 0u);
        const auto scale_base =
            view.scale_tile_base * MmaCore::kNumQuantBlocksB;

#pragma unroll 1
        for (std::uint32_t k_iter_id = 0; k_iter_id < num_k_tiles;
             ++k_iter_id) {
            if (k_iter_id + kStageAhead < num_k_tiles) {
                Base::quantize_input_tile(smem, batch_size,
                                          k_iter_id + kStageAhead);
            }
            dequant(smem, w_scale, acc, k_iter_id, scale_base);
        }
    }

    __device__ static void dequant(
        SharedStorage* __restrict__ smem,
        const typename LatentDownGemm::ElementScale* __restrict__ w_scale,
        float (&acc)[Base::kTokenWindows][4], std::uint32_t k_iter_id,
        std::uint32_t scale_base) {
        const std::uint32_t warp_idx = WarpRole::get_warp_idx();
        const std::uint32_t lane_idx = WarpRole::get_lane_idx();
        // Each warp reads its 16-row TMEM fragment.
        constexpr std::uint32_t kReaderWarps = Base::kTileShapeM / 16u;
        const std::uint32_t t0 = lane_idx & 3u;
        smem->barriers.latent_down.accumulator_ready.wait(k_iter_id);
        tcgen05_fence_after_thread_sync();
#pragma unroll
        for (std::uint32_t sub = 0; sub < MmaCore::kNumSwizzleBoxKs; ++sub) {
            const std::uint32_t ws_block =
                k_iter_id * MmaCore::kNumSwizzleBoxKs + sub;
            const float ws = w_scale[scale_base + ws_block];
            float as[2] = {1.0f, 1.0f};
#pragma unroll
            for (std::uint32_t g = 0; g < Base::kTokenWindows; ++g) {
                float v[4];
                // TMEM reads are warp-collective: a warp past the rows skips.
                if (warp_idx < kReaderWarps) {
                    tmem_ld_16x256b1x(
                        tmem_addr(smem->tmem_ptr, Base::lane_base(warp_idx),
                                  (k_iter_id % kTmemAccSlots) * kAccColumns +
                                      sub * MmaCore::kAtomShapeN + g * 8u),
                        v);
                    cutlass::arch::fence_view_async_tmem_load();
                }
                // Value i is (row t1 + 8*(i/2), token 8*g + 2*t0 + i%2).
                const std::uint32_t act_slot = k_iter_id % Base::kNumSlots;
                const std::uint32_t row =
                    sub * Base::kTileShapeN + 8u * g + 2u * t0;
                as[0] = smem->latent_down.quantized_input.scale[act_slot][row];
                as[1] =
                    smem->latent_down.quantized_input.scale[act_slot][row + 1u];
#pragma unroll
                for (std::uint32_t i = 0; i < 4u; ++i) {
                    acc[g][i] += v[i] * ws * as[i % 2u];
                }
            }
        }
        if (lane_idx == 0u) {
            smem->barriers.latent_down.accumulator_empty.arrive(k_iter_id);
        }
    }
};

}  // namespace halops::moe
