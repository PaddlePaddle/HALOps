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

#include <cuda.h>
#include <cuda_fp8.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/array.h>

#include <cute/algorithm/gemm.hpp>
#include <cute/atom/mma_traits_sm100.hpp>
#include <cute/tensor.hpp>

#include "kernel/moe/mma_core.cuh"
#include "kernel/moe/moe_configs.cuh"
#include "kernel/moe/moe_cta_comm.cuh"
#include "kernel/moe/moe_mainloop_expert_base.cuh"
#include "kernel/moe/moe_scheduler.cuh"
#include "kernel/moe/moe_shared_storage.cuh"
#include "kernel/moe/moe_tma.cuh"
#include "kernel/moe/moe_traits.cuh"
#include "kernel/moe/moe_workspace.cuh"
#include "kernel/moe/ptx_utils.cuh"
#include "kernel/moe/quant_utils.cuh"

namespace halops::moe {

template <typename KernelTraits>
struct RoutedUpProjectionBase
    : UpProjectionBase<KernelTraits, typename KernelTraits::RoutedUpGemm> {
    using Base =
        UpProjectionBase<KernelTraits, typename KernelTraits::RoutedUpGemm>;
    using Base::kAccColsPerThread;
    using Base::kNumSlots;
    using Base::kQuantGroups;
    using typename Base::Accumulator;
    using typename Base::Dims;
    using typename Base::SharedStorage;
    using typename Base::Traits;
    using typename Base::UpGemm;
    using typename Base::Workspace;

    // Give each activation slot its own TMA issuer for the 32-token MX path.
    static constexpr std::uint32_t kInputLoaders =
        UpGemm::kTileShapeN == 32u && UpGemm::MmaCore::kUseBlockscaled
            ? Base::kNumSlots
            : 1u;
    static_assert(kInputLoaders <= WarpRole::kThreadsPerWarp);

    static constexpr bool kUseTokenWindow =
        Dims::KernelConfig::kTpSize == 1 && UpGemm::kTileShapeN == 32u &&
        UpGemm::WeightQuant::kMethod == QuantMethod::kMXFP4;

    // Up still uses the original token positions. Cover the first through
    // last routed token with whole eight-column MMA groups, including gaps.
    struct TokenWindow {
        std::uint32_t first = 0u;
        std::uint32_t groups = UpGemm::kTileShapeN / 8u;
    };

    __device__ static TokenWindow token_window(SharedStorage* smem,
                                               std::uint32_t e) {
        if constexpr (kUseTokenWindow) {
            // The scheduler enumerates only active experts.
            const auto mask = smem->routing.token_mask(e);
            const auto first = (__ffs(mask) - 1u) & ~7u;
            const auto end = 32u - __clz(mask);
            return {first, (end - first + 7u) / 8u};
        }
        return {};
    }

    __device__ static bool is_input_loader() {
        if constexpr (kInputLoaders > 1u) {
            return WarpRole::is_other_loader_warp(WarpRole::get_warp_idx());
        }
        return WarpRole::is_other_loader_thread();
    }

    static_assert(UpGemm::kTileShapeN % WarpRole::kCalcWarpCount == 0u,
                  "every calc warp must publish the same number of tokens");
    static_assert(UpGemm::kTileShapeM / 2u * UpGemm::kTileShapeN ==
                      WarpRole::kCalcWarpCount * 32u * kAccColsPerThread,
                  "the calc warps must cover every routed gate/up pair");

    // The slab row this token's (expert, rank) pair writes, if it has one.
    __device__ static __forceinline__ bool output_row(
        SharedStorage* __restrict__ smem, std::uint32_t e, std::uint32_t tok,
        std::uint32_t gemm_n, std::uint32_t& dest_row) {
        if (tok >= gemm_n) return false;
        // `rank_of` returns 0xFF when the token misses this expert.
        const std::uint8_t rank = smem->routing.rank_of(e, tok);
        if (rank == 0xFFu) return false;
        dest_row = smem->routing.slab_begin(e) + rank;
        return true;
    }

    // One K tile of the quantized input with its scale rows: a blockscaled
    // recipe stages one SfAtom slab, blockwise one row per K block.
    __device__ static void load_input_tile(
        Workspace const* __restrict__ workspace,
        SharedStorage* __restrict__ smem, std::uint32_t slot,
        std::uint32_t k_iter, TokenWindow window = {}) {
        using Quantized = decltype(smem->routed_experts.quantized_input);
        constexpr std::uint32_t kTileBytes =
            static_cast<std::uint32_t>(sizeof(Quantized::data[0]));
        // One slot holds exactly one K tile's scales.
        constexpr std::uint32_t kScaleBytes =
            static_cast<std::uint32_t>(sizeof(Quantized::scale[0]));
        std::uint32_t scale_offset = 0u;
        std::uint32_t scale_bytes = kScaleBytes;
        if constexpr (kUseTokenWindow) {
            // Both 128-K scale atoms shift by the same row offset. Preserve
            // their 512-byte spacing and stop at the last needed row.
            static_assert(kScaleBytes == 2u * 512u);
            constexpr auto row_bytes = sf_atom_offset(1u, 0u);
            scale_offset = window.first * row_bytes;
            scale_bytes = 512u + window.groups * 8u * row_bytes;
        }
        const auto* const src = reinterpret_cast<const char*>(
                                    workspace->latent_down_out.values.data) +
                                k_iter * kTileBytes;
        auto* const dst = reinterpret_cast<char*>(
            &smem->routed_experts.quantized_input.data[slot][0][0][0]);
        auto& ready = smem->barriers.routed.up_weight_ready;
        ready.arrive(slot, kTileBytes + scale_bytes);
        tma_load_1d(src, kTileBytes, dst, ready.raw(slot));
        tma_load_1d(reinterpret_cast<const char*>(
                        workspace->latent_down_out.scales.data) +
                        k_iter * kScaleBytes + scale_offset,
                    scale_bytes,
                    reinterpret_cast<char*>(
                        smem->routed_experts.quantized_input.scale_ptr()) +
                        slot * kScaleBytes,
                    ready.raw(slot));
    }

    // Apply the gated activation, then quantize and publish each token.
    __device__ static void epilogue(
        Workspace const* __restrict__ workspace,
        SharedStorage* __restrict__ smem, std::uint32_t e, std::uint32_t gemm_n,
        std::uint32_t m_block_idx, Activation activation, float situ_beta,
        float situ_linear_beta, Accumulator& acc_gate, Accumulator& acc_up) {
        [[maybe_unused]] const std::uint32_t expert_id =
            smem->routing.active_experts[e];

        const std::uint32_t base_feature =
            m_block_idx * UpGemm::kTileShapeM / 2u;
        const auto& routing = smem->routing;
        const std::uint32_t token_mask =
            routing.token_mask(e) &
            (gemm_n == 32u ? UINT32_MAX : (1u << gemm_n) - 1u);
        const float* const expert_weights =
            routing.expert_row_weight + routing.slab_begin(e);
        Accumulator weights{};
#pragma unroll
        for (std::uint32_t i = 0; i < kAccColsPerThread; ++i) {
            const std::uint32_t token =
                (i / 2u) * 8u + 2u * (WarpRole::get_lane_idx() & 3u) + i % 2u;
            if (((token_mask >> token) & 1u) != 0u) {
                weights[i] =
                    expert_weights[__popc(token_mask & ((1u << token) - 1u))];
            }
        }
        Base::combine_gated_activation(nullptr, smem->routed_experts.act_up_out,
                                       acc_gate, acc_up, activation, situ_beta,
                                       situ_linear_beta, /*num_splits=*/1u,
                                       &weights, token_mask);
        WarpRole::sync_calc_threads();

        constexpr std::uint32_t kTokensPerWarp =
            UpGemm::kTileShapeN / WarpRole::kCalcWarpCount;
#pragma unroll 1
        for (std::uint32_t g = 0; g < kTokensPerWarp; ++g) {
            quantize_row(
                workspace, smem, e, gemm_n, base_feature,
                WarpRole::get_warp_idx() + g * WarpRole::kCalcWarpCount);
        }
        WarpRole::sync_calc_threads();
        if (threadIdx.x == 0u) {
            workspace->cta_comm->publish_up_out(
                smem->launch_parity, routing.slab_begin(e), m_block_idx);
        }
    }

    // Quantize one routed output row.
    __device__ static void quantize_row(Workspace const* __restrict__ workspace,
                                        SharedStorage* __restrict__ smem,
                                        std::uint32_t e, std::uint32_t gemm_n,
                                        std::uint32_t base_feature,
                                        std::uint32_t tok) {
        using Quant = typename Base::OutputQuantizer::Quant;
        const std::uint32_t lane_idx = WarpRole::get_lane_idx();
        std::uint32_t dest_row = 0u;
        if (!output_row(smem, e, tok, gemm_n, dest_row)) {
            return;
        }

        typename Quant::ElementType quantized[kQuantGroups];
        typename Base::OutputQuantizer::ScaleArray scales;
        typename Base::OutputQuantizer::Values values;
#pragma unroll
        for (std::uint32_t i = 0; i < kQuantGroups; ++i) {
            values[i] =
                smem->routed_experts.act_up_out[lane_idx + i * 32u][tok];
        }
        Base::OutputQuantizer::quantize(values, quantized, scales);
        auto* const out =
            &workspace->routed_up_out.values(dest_row, base_feature);
        auto* const scale = &workspace->routed_up_out.scales(
            dest_row, base_feature / Quant::kBlockSize);
#pragma unroll
        for (std::uint32_t i = 0; i < kQuantGroups; ++i) {
            out[i * 32u + lane_idx] = quantized[i];
        }
        if (lane_idx == 0u) {
#pragma unroll
            for (std::uint32_t i = 0; i < Base::OutputQuantizer::kNumGroups;
                 ++i) {
                scale[i] = scales[i];
            }
        }
    }
};

template <typename KernelTraits,
          bool UseBlockscaled =
              KernelTraits::RoutedUpGemm::MmaCore::kUseBlockscaled>
struct RoutedUpProjection;

// MXFP8/MXFP4: scales are applied by the blockscaled MMA.
template <typename KernelTraits>
struct RoutedUpProjection<KernelTraits, true>
    : RoutedUpProjectionBase<KernelTraits> {
    using Base = RoutedUpProjectionBase<KernelTraits>;
    using typename Base::Accumulator;
    using typename Base::Dims;
    using typename Base::SharedStorage;
    using typename Base::Traits;
    using typename Base::UpGemm;
    using typename Base::Workspace;

    static_assert(UpGemm::MmaCore::kUseBlockscaled,
                  "RoutedUpProjection<true> requires a blockscaled MMA core");

    using Base::kTmemAccSlots;
    using typename Base::TokenWindow;

    // Run up-projection over this block's expert sequence.
    __device__ static void run(
        const typename UpGemm::ElementScale* __restrict__ expert_scales_up,
        Activation activation, float situ_beta, float situ_linear_beta,
        Workspace const* __restrict__ workspace,
        SharedStorage* __restrict__ smem,
        CUtensorMap const& tma_up_weights_desc, TaskScheduler<Traits>& sched,
        MoEProblemSize const& problem_size, std::uint64_t weight_cache_hint) {
        const unsigned warp_idx = WarpRole::get_warp_idx();
        const std::uint32_t gemm_m = 2u * problem_size.intermediate_size;
        const std::uint32_t gemm_n = problem_size.num_tokens;
        const std::uint32_t gemm_k = problem_size.input_size();
        const std::uint32_t num_k_tiles = gemm_k / UpGemm::kTileShapeK;

        const std::uint32_t m_block_idx = sched.cta_group().cta_idx_in_group;
        const std::uint32_t tmem_base = smem->tmem_ptr;

        if (WarpRole::is_weight_loader_thread()) {
            sched.claim_first_down_task();
        }

        TaskInfo task;
        while (sched.get_next_task(task)) {
            const std::uint32_t expert_id =
                smem->routing.active_experts[task.local_expert_idx];
            const std::uint32_t task_id = task.task_id;
            const auto window = Base::token_window(smem, task.local_expert_idx);
            if (WarpRole::is_weight_loader_thread()) {
                run_load_weight_k_loop(
                    smem, tma_up_weights_desc, expert_scales_up, m_block_idx,
                    task_id, expert_id, num_k_tiles, gemm_m, weight_cache_hint);
            } else if (Base::is_input_loader()) {
                run_load_input_k_loop(workspace, smem, task_id, num_k_tiles,
                                      window);
            } else if (WarpRole::is_mma_issuer_warp(warp_idx)) {
                run_mma_k_loop(smem, tmem_base, task_id, num_k_tiles, window);
            } else if (WarpRole::is_calc_warp(warp_idx)) {
                Accumulator acc_gate_out;
                Accumulator acc_up_out;
                load_accumulators(smem, acc_gate_out, acc_up_out, tmem_base,
                                  task_id, expert_id);
                Base::epilogue(workspace, smem, task.local_expert_idx, gemm_n,
                               m_block_idx, activation, situ_beta,
                               situ_linear_beta, acc_gate_out, acc_up_out);
            }
        }
    }

    // Read the final sum, then release this task's accumulator slot.
    __device__ static void load_accumulators(SharedStorage* __restrict__ smem,
                                             Accumulator& acc_gate_out,
                                             Accumulator& acc_up_out,
                                             std::uint32_t tmem_base,
                                             std::uint32_t task_id,
                                             std::uint32_t expert_id) {
        smem->barriers.routed.accumulator_ready.wait(task_id);

        Base::load_accumulators(tmem_base, acc_gate_out, acc_up_out,
                                task_id % kTmemAccSlots);
        cutlass::arch::fence_view_async_tmem_load();
        __syncwarp();
        if (WarpRole::get_lane_idx() == 0u) {
            smem->barriers.routed.accumulator_empty.arrive(task_id);
        }
    }

    // Accumulate one task's K tiles in its slot; release each consumed weight.
    __device__ static void run_mma_k_loop(SharedStorage* __restrict__ smem,
                                          std::uint32_t tmem_base,
                                          std::uint32_t task_id,
                                          std::uint32_t num_k_tiles,
                                          TokenWindow window) {
        typename UpGemm::TiledMma tiled_mma{};
        if constexpr (Base::kUseTokenWindow)
            tiled_mma.idesc_.n_dim_ = window.groups;
        auto cta_mma = tiled_mma.get_slice(cute::_0{});
        auto tCt = Base::make_accumulator_fragment(cta_mma);
        const std::uint32_t acc_slot = task_id % kTmemAccSlots;

        if (task_id >= kTmemAccSlots) {
            smem->barriers.routed.accumulator_empty.wait(task_id -
                                                         kTmemAccSlots);
        }

#pragma unroll 1
        for (std::uint32_t k_iter_id = 0; k_iter_id < num_k_tiles;
             ++k_iter_id) {
            const std::uint32_t ring_iter_id =
                task_id * num_k_tiles + k_iter_id;
            const std::uint32_t weight_slot = ring_iter_id % Base::kNumSlots;
            smem->barriers.routed.wait_up_mma_ready(ring_iter_id);
            Base::mma(
                tiled_mma, cta_mma, tCt,
                reinterpret_cast<typename Base::WeightElement*>(
                    &smem->routed_experts.w_up[weight_slot][0]),
                &smem->routed_experts.quantized_input
                     .data[weight_slot][0][window.first][0],
                tmem_base, acc_slot,
                smem->routed_experts.w_up_scale[weight_slot],
                &smem->routed_experts.quantized_input.scale[weight_slot][0],
                /*accumulate=*/k_iter_id != 0u, window.first);
            // The commit covers every async tcgen05 op issued before it.
            cutlass::arch::umma_arrive(
                smem->barriers.routed.up_weight_empty.raw(weight_slot));
        }
        cutlass::arch::umma_arrive(
            smem->barriers.routed.accumulator_ready.raw(acc_slot));
    }

    __device__ static void run_load_input_k_loop(
        Workspace const* __restrict__ workspace,
        SharedStorage* __restrict__ smem, std::uint32_t task_id,
        std::uint32_t num_k_tiles, TokenWindow window) {
        const auto first =
            Base::kInputLoaders == 1u ? 0u : WarpRole::get_lane_idx();
        if (first >= Base::kInputLoaders) return;
#pragma unroll 1
        for (std::uint32_t k_iter_id = first; k_iter_id < num_k_tiles;
             k_iter_id += Base::kInputLoaders) {
            const std::uint32_t ring_iter_id =
                task_id * num_k_tiles + k_iter_id;
            wait_weight_empty(smem, ring_iter_id);
            Base::load_input_tile(workspace, smem,
                                  ring_iter_id % Base::kNumSlots, k_iter_id,
                                  window);
        }
    }

    // A weight slot is reusable when its previous K tile's MMA completes.
    __device__ static void wait_weight_empty(SharedStorage* __restrict__ smem,
                                             std::uint32_t arm_id) {
        if (arm_id < Base::kNumSlots) {
            return;
        }
        smem->barriers.routed.up_weight_empty.wait(arm_id - Base::kNumSlots);
    }

    // Stream weight tiles and their scale atoms through the ring.
    __device__ static void run_load_weight_k_loop(
        SharedStorage* __restrict__ smem,
        const CUtensorMap& tma_up_weights_desc,
        const typename UpGemm::ElementScale* __restrict__ up_scale,
        std::uint32_t m_block_idx, std::uint32_t task_id,
        std::uint32_t expert_id, std::uint32_t num_k_tiles,
        std::uint32_t gemm_m, std::uint64_t weight_cache_hint) {
        const std::uint32_t weight_row_base = m_block_idx * UpGemm::kTileShapeM;

#pragma unroll 1
        for (std::uint32_t k_iter_id = 0; k_iter_id < num_k_tiles;
             ++k_iter_id) {
            const std::uint32_t ring_iter_id =
                task_id * num_k_tiles + k_iter_id;
            wait_weight_empty(smem, ring_iter_id);
            const std::uint32_t slot = ring_iter_id % Base::kNumSlots;
            smem->barriers.routed.up_weight_ready.arrive(
                slot, Base::kUpWeightTxBytes);
            Base::load_weight_tile(
                tma_up_weights_desc,
                reinterpret_cast<typename Base::WeightElement*>(
                    &smem->routed_experts.w_up[slot][0]),
                smem->barriers.routed.up_weight_ready.raw(slot),
                expert_id * gemm_m + weight_row_base, k_iter_id,
                weight_cache_hint);
            load_up_weight_scale(smem, up_scale, ring_iter_id, k_iter_id,
                                 expert_id, weight_row_base, num_k_tiles,
                                 gemm_m);
        }
    }

    // Load this K tile's SFA into the weight slot's already-armed barrier.
    __device__ static void load_up_weight_scale(
        SharedStorage* __restrict__ smem,
        const typename UpGemm::ElementScale* __restrict__ up_scale,
        std::uint32_t ring_iter_id, std::uint32_t k_tile,
        std::uint32_t expert_id, std::uint32_t weight_row_base,
        std::uint32_t num_k_tiles, std::uint32_t gemm_m) {
        const std::uint32_t slot = ring_iter_id % Base::kNumSlots;
        const std::uint32_t row_atom =
            expert_id * (gemm_m / 128u) + weight_row_base / 128u;
        Base::load_weight_scale_tile(
            up_scale, row_atom, k_tile, smem->routed_experts.w_up_scale[slot],
            smem->barriers.routed.up_weight_ready.raw(slot),
            num_k_tiles * (UpGemm::kTileShapeK / 128u));
    }
};

// Blockwise FP8: the calc warps apply FP32 weight and activation scales.
template <typename KernelTraits>
struct RoutedUpProjection<KernelTraits, false>
    : RoutedUpProjectionBase<KernelTraits> {
    using Base = RoutedUpProjectionBase<KernelTraits>;
    using typename Base::Accumulator;
    using typename Base::Dims;
    using typename Base::SharedStorage;
    using typename Base::Traits;
    using typename Base::UpGemm;
    using typename Base::Workspace;

    static_assert(
        !UpGemm::MmaCore::kUseBlockscaled,
        "RoutedUpProjection<false> requires a non-blockscaled MMA core");
    using Base::kTmemAccSlots;
    static_assert(
        Base::kNumSlots <= kTmemAccSlots,
        "The weight ring must not outrun the accumulator ring, or the "
        "re-arm's wait_accumulator_ready(arm_id - kNumSlots) "
        "can read a phase the ring has already wrapped past.");

    // Run up-projection over this block's expert sequence.
    __device__ static void run(
        const typename UpGemm::ElementScale* __restrict__ expert_scales_up,
        Activation activation, float situ_beta, float situ_linear_beta,
        Workspace const* __restrict__ workspace,
        SharedStorage* __restrict__ smem,
        CUtensorMap const& tma_up_weights_desc, TaskScheduler<Traits>& sched,
        MoEProblemSize const& problem_size, std::uint64_t weight_cache_hint) {
        const unsigned warp_idx = WarpRole::get_warp_idx();
        const std::uint32_t gemm_m = 2u * problem_size.intermediate_size;
        const std::uint32_t gemm_n = problem_size.num_tokens;
        const std::uint32_t gemm_k = problem_size.input_size();

        const std::uint32_t m_block = sched.cta_group().cta_idx_in_group;
        const std::uint32_t base_feature = m_block * UpGemm::kTileShapeM / 2u;
        // Row base in the interleaved [E, 2N, K] tensor, one tile per K-step.
        const std::uint32_t weight_row_base = m_block * UpGemm::kTileShapeM;
        const std::uint32_t tmem_base = smem->tmem_ptr;

        const std::uint32_t num_k_tiles = gemm_k / UpGemm::kTileShapeK;

        TaskInfo task;
        while (sched.get_next_task(task)) {
            const std::uint32_t expert_id =
                smem->routing.active_experts[task.local_expert_idx];
            const std::uint32_t task_id = task.task_id;

            if (WarpRole::is_weight_loader_thread()) {
                run_load_weight_k_loop(smem, tma_up_weights_desc,
                                       weight_row_base, task_id, expert_id,
                                       num_k_tiles, gemm_m, weight_cache_hint);
            } else if (WarpRole::is_mma_issuer_warp(warp_idx)) {
                run_mma_k_loop(smem, tmem_base, task_id, num_k_tiles);
            } else if (WarpRole::is_calc_warp(warp_idx)) {
                Accumulator acc_gate_out{};
                Accumulator acc_up_out{};
                run_dequant_k_loop(smem, acc_gate_out, acc_up_out, tmem_base,
                                   task_id, num_k_tiles, expert_scales_up,
                                   expert_id, base_feature, gemm_m);
                Base::epilogue(workspace, smem, task.local_expert_idx, gemm_n,
                               m_block, activation, situ_beta, situ_linear_beta,
                               acc_gate_out, acc_up_out);
            } else if (WarpRole::is_other_loader_warp(warp_idx)) {
                if (WarpRole::get_lane_idx() == 0u) {
                    run_load_input_k_loop(workspace, smem, task_id,
                                          num_k_tiles);
                }
            }
        }
    }

    // Stream the quantized latent output through the input ring, one K tile per
    // weight slot; the dequant that read a tile's scale rows frees its slot.
    __device__ static void run_load_input_k_loop(
        Workspace const* __restrict__ workspace,
        SharedStorage* __restrict__ smem, std::uint32_t task_id,
        std::uint32_t num_k_tiles) {
#pragma unroll 1
        for (std::uint32_t k_iter = 0; k_iter < num_k_tiles; ++k_iter) {
            const std::uint32_t ring_iter = task_id * num_k_tiles + k_iter;
            wait_weight_empty(smem, ring_iter);
            if (ring_iter >= Base::kNumSlots) {
                smem->barriers.routed.input_scale_empty.wait(ring_iter -
                                                             Base::kNumSlots);
            }
            Base::load_input_tile(workspace, smem, ring_iter % Base::kNumSlots,
                                  k_iter);
        }
    }

    // The previous tile's accumulator readiness also releases its weights.
    __device__ static void wait_weight_empty(SharedStorage* __restrict__ smem,
                                             std::uint32_t arm_id) {
        if (arm_id < Base::kNumSlots) {
            return;
        }
        smem->barriers.routed.accumulator_ready.wait(arm_id - Base::kNumSlots);
    }

    // Stream weight tiles through the ring without scale atoms.
    __device__ static void run_load_weight_k_loop(
        SharedStorage* __restrict__ smem,
        const CUtensorMap& tma_up_weights_desc, std::uint32_t weight_row_base,
        std::uint32_t task_id, std::uint32_t expert_id,
        std::uint32_t num_k_tiles, std::uint32_t gemm_m,
        std::uint64_t weight_cache_hint) {
#pragma unroll 1
        for (std::uint32_t k_iter_id = 0; k_iter_id < num_k_tiles;
             ++k_iter_id) {
            const std::uint32_t ring_iter_id =
                task_id * num_k_tiles + k_iter_id;
            wait_weight_empty(smem, ring_iter_id);
            const std::uint32_t slot = ring_iter_id % Base::kNumSlots;
            smem->barriers.routed.up_weight_ready.arrive(
                slot, UpGemm::MmaCore::kWeightTileTxBytes);
            Base::load_weight_tile(
                tma_up_weights_desc,
                reinterpret_cast<typename Base::WeightElement*>(
                    &smem->routed_experts.w_up[slot][0]),
                smem->barriers.routed.up_weight_ready.raw(slot),
                expert_id * gemm_m + weight_row_base, k_iter_id,
                weight_cache_hint);
        }
    }

    // Read each completed accumulator slot and drain the last K tile.
    __device__ static void run_dequant_k_loop(
        SharedStorage* __restrict__ smem, Accumulator& acc_gate_out,
        Accumulator& acc_up_out, std::uint32_t tmem_base, std::uint32_t task_id,
        std::uint32_t num_k_tiles,
        const typename UpGemm::ElementScale* __restrict__ expert_scales_up,
        std::uint32_t expert_id, std::uint32_t base_row_up,
        std::uint32_t gemm_m) {
#pragma unroll 1
        for (std::uint32_t k_iter_id = 1; k_iter_id <= num_k_tiles;
             ++k_iter_id) {
            dequant(smem, acc_gate_out, acc_up_out,
                    task_id * num_k_tiles + k_iter_id, k_iter_id - 1u,
                    tmem_base, expert_scales_up, expert_id, base_row_up, gemm_m,
                    num_k_tiles);
        }
    }

    // Wait for each input and weight tile, issue MMA, then commit the slot.
    __device__ static void run_mma_k_loop(SharedStorage* __restrict__ smem,
                                          std::uint32_t tmem_base,
                                          std::uint32_t task_id,
                                          std::uint32_t num_k_tiles) {
        typename UpGemm::TiledMma tiled_mma{};
        auto cta_mma = tiled_mma.get_slice(cute::_0{});
        auto tCt = Base::make_accumulator_fragment(cta_mma);

#pragma unroll 1
        for (std::uint32_t k_iter_id = 0; k_iter_id < num_k_tiles;
             ++k_iter_id) {
            const std::uint32_t ring_iter_id =
                task_id * num_k_tiles + k_iter_id;
            const std::uint32_t acc_slot = ring_iter_id % kTmemAccSlots;
            const std::uint32_t weight_slot = ring_iter_id % Base::kNumSlots;
            smem->barriers.routed.wait_up_mma_ready(ring_iter_id);
            Base::mma(tiled_mma, cta_mma, tCt,
                      reinterpret_cast<typename Base::WeightElement*>(
                          &smem->routed_experts.w_up[weight_slot][0]),
                      &smem->routed_experts.quantized_input
                           .data[ring_iter_id % Base::kNumSlots][0][0][0],
                      tmem_base, acc_slot);
            // The commit covers every async tcgen05 op issued before it.
            cutlass::arch::umma_arrive(
                smem->barriers.routed.accumulator_ready.raw(acc_slot));
        }
    }

    // Release accumulator iteration ring_iter_id - 1 after TMEM reads.
    __device__ static __forceinline__ void release_accumulator_slot(
        SharedStorage* __restrict__ smem, std::uint32_t ring_iter_id) {
        cutlass::arch::fence_view_async_tmem_load();
        __syncwarp();
        if (WarpRole::get_lane_idx() == 0u) {
            smem->barriers.routed.accumulator_empty.arrive(ring_iter_id - 1u);
            // This tile's activation scale rows are read out too.
            smem->barriers.routed.input_scale_empty.arrive(ring_iter_id - 1u);
        }
    }

    __device__ static void dequant(
        SharedStorage* __restrict__ smem, Accumulator& acc_gate,
        Accumulator& acc_up, std::uint32_t ring_iter_id, std::uint32_t k_tile,
        std::uint32_t tmem_base,
        const typename UpGemm::ElementScale* __restrict__ expert_scales_up,
        std::uint32_t expert_id, std::uint32_t base_row_up,
        std::uint32_t gemm_m, std::uint32_t num_k_tiles) {
        smem->barriers.routed.accumulator_ready.wait(ring_iter_id - 1u);

        const std::uint32_t prev_slot = (ring_iter_id - 1u) % kTmemAccSlots;

        constexpr std::uint32_t kBlocksPerTile =
            UpGemm::kTileShapeK / UpGemm::WeightQuant::kBlockSize;
        const std::uint32_t blocks_m = gemm_m / UpGemm::WeightQuant::kBlockSize;
        const std::uint32_t scale_blocks_k = num_k_tiles * kBlocksPerTile;
        const std::uint32_t rb_gate =
            base_row_up / UpGemm::WeightQuant::kBlockSize;
        const std::uint32_t rb_up =
            (base_row_up + gemm_m / 2u) / UpGemm::WeightQuant::kBlockSize;
        const std::uint32_t kb_base = k_tile * kBlocksPerTile;
#pragma unroll
        for (std::uint32_t sub = 0; sub < UpGemm::MmaCore::kNumQuantBlocksB;
             ++sub) {
            const std::uint32_t kblk = kb_base + sub;
            const std::uint32_t acc_col =
                prev_slot * Base::kAccColumns + sub * UpGemm::kTileShapeN;
            const float ws_gate =
                expert_scales_up[(expert_id * blocks_m + rb_gate) *
                                     scale_blocks_k +
                                 kblk];
            const float ws_up =
                expert_scales_up[(expert_id * blocks_m + rb_up) *
                                     scale_blocks_k +
                                 kblk];
            Base::dequant(tmem_base, acc_col,
                          &smem->routed_experts.quantized_input
                               .scale[(ring_iter_id - 1u) % Base::kNumSlots]
                                     [sub * UpGemm::kTileShapeN],
                          ws_gate, ws_up, acc_gate, acc_up);
        }
        release_accumulator_slot(smem, ring_iter_id);
    }
};

}  // namespace halops::moe
