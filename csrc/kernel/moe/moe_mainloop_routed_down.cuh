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

namespace halops::moe {

template <typename KernelTraits>
struct RoutedDownProjectionBase
    : DownProjectionBase<KernelTraits, typename KernelTraits::RoutedDownGemm> {
    using Base =
        DownProjectionBase<KernelTraits, typename KernelTraits::RoutedDownGemm>;
    using typename Base::Accumulator;
    using typename Base::Dims;
    using typename Base::DownGemm;
    using typename Base::SharedStorage;
    using typename Base::Traits;
    using typename Base::Workspace;
    using Slots = GemmSlots<Dims, DownGemm>;

    static constexpr auto kWeightTilesPerStage = DownGemm::kWeightTilesPerStage;

    __device__ static std::uint32_t up_ready_mask(std::uint32_t down_k_tiles) {
        constexpr auto up_width = Traits::RoutedUpGemm::kTileShapeM / 2u;
        const auto bits = down_k_tiles * (DownGemm::kTileShapeK / up_width);
        return bits >= 32u ? UINT32_MAX : (1u << bits) - 1u;
    }

    __device__ static constexpr std::uint32_t down_act_tx_bytes(
        std::uint32_t gemm_n) {
        return DownGemm::kTileShapeK * gemm_n *
               static_cast<std::uint32_t>(
                   sizeof(typename DownGemm::InputQuant::ElementType));
    }

    static constexpr std::uint64_t kBLbo = 16ULL;
    static constexpr std::uint64_t kBSbo = 128ULL;

    static constexpr std::uint32_t kNumUpSlots =
        GemmSlots<Dims, typename Traits::RoutedUpGemm>::kNumSlots;
    static_assert(kNumUpSlots == Slots::kNumSlots);

    // B uses SW128 slabs of tile-N rows per N substep.
    using SBLayout = decltype(cute::UMMA::tile_to_mma_shape(
        cute::UMMA::Layout_K_SW128_Atom<typename DownGemm::ActElement>{},
        cute::partition_shape_B(
            typename DownGemm::TiledMma{},
            cute::make_shape(cute::Int<DownGemm::kTileShapeN>{},
                             cute::Int<DownGemm::kTileShapeK>{}))));
    static_assert(
        cute::stride<0, 0>(cute::get_nonswizzle_portion(SBLayout{})) == kBSbo,
        "B: row/8-row-group stride must match kBSbo.");
    static_assert(cute::stride<0, 1>(cute::get_nonswizzle_portion(SBLayout{})) *
                          16 ==
                      kBLbo,
                  "B: K must be contiguous; 16 B = one LBO chunk.");
    static_assert(cute::stride<2>(cute::get_nonswizzle_portion(SBLayout{})) ==
                      32,
                  "B: K=32 step must be 32 B.");

    // Store one M tile in the routed rows' combine slots.
    __device__ static void epilogue(Workspace const* __restrict__ workspace,
                                    SharedStorage* __restrict__ smem,
                                    const Accumulator& acc_out,
                                    std::uint32_t base_m,
                                    std::uint32_t expert_start,
                                    std::uint32_t routed_count,
                                    unsigned lane_base) {
        const unsigned lane_idx = WarpRole::get_lane_idx();
        const std::uint32_t out_col = base_m + lane_base + lane_idx;
#pragma unroll
        for (std::uint32_t j = 0; j < DownGemm::kTileShapeN; ++j) {
            const auto token = j;
            if (token >= routed_count) break;
            const std::uint32_t slot =
                smem->routing.expert_row_slot[expert_start + token];
            *workspace->routed_down_ptr(slot, out_col) =
                static_cast<DataType::ElementOut>(acc_out[j]);
        }
    }

    // The tensor map covers all adjacent weight tiles in this transfer.
    __device__ static void load_weight_tile(
        SharedStorage* __restrict__ smem,
        const CUtensorMap& tma_down_weights_desc, std::uint32_t expert_id,
        std::uint32_t base_m, std::uint32_t slot, std::uint32_t k_iter_id,
        std::uint32_t gemm_m, std::uint64_t weight_cache_hint) {
        tma_load_2d(tma_down_weights_desc, k_iter_id * DownGemm::kTileShapeK,
                    expert_id * gemm_m + base_m,
                    reinterpret_cast<typename Base::WeightElement*>(
                        &smem->routed_experts
                             .w_down[slot * kWeightTilesPerStage][0][0]),
                    smem->barriers.routed.down_input_and_weight_ready.raw(slot),
                    weight_cache_hint);
    }

    // Arm and load one activation tile; an empty expert arms nothing.
    template <bool DeferArrival = false>
    __device__ static void load_input_tile(
        SharedStorage* __restrict__ smem,
        const CUtensorMap& tma_down_activations_desc,
        std::uint32_t expert_start, std::uint32_t routed_count,
        std::uint32_t gemm_n, std::uint32_t step_local,
        std::uint32_t k_iter_id) {
        if (routed_count == 0u) return;
        const std::uint32_t slot = step_local % Slots::kNumSlots;
        auto& ready = smem->barriers.routed.down_input_and_weight_ready;
        if constexpr (DeferArrival) {
            cutlass::arch::ClusterTransactionBarrier::expect_transaction(
                ready.raw(slot), down_act_tx_bytes(gemm_n));
        } else {
            ready.arrive(slot, down_act_tx_bytes(gemm_n));
        }
        tma_load_2d(tma_down_activations_desc, /*coord0=*/k_iter_id * 128u,
                    /*coord1=*/expert_start,
                    &smem->routed_experts.act_down_input[slot][0],
                    ready.raw(slot));
    }

    // A transfer can fill consecutive physical weight tiles in one ring stage.
    struct TileGroup {
        std::uint32_t first_step;
        std::uint32_t row;
        std::uint32_t num_k_tiles;
        std::uint32_t tiles_per_load;
    };

    // Publisher lane 0 fences each task's stores and increments its completion
    // count.
    __device__ static void publish_down_tasks(
        MoEWorkspace<Dims> const* __restrict__ workspace,
        MoESharedStorage<Dims>* __restrict__ smem,
        TaskScheduler<Traits>& sched) {
        TaskInfo task;
        while (sched.get_next_task(task)) {
            const auto token_mask =
                smem->routing.token_mask(task.local_expert_idx);
            while (shared_load_acquire_u32(&smem->down_task_stores) <
                   WarpRole::kCalcWarpCount * (task.task_id + 1u)) {
            }
            workspace->cta_comm->publish_down_task(
                smem->launch_parity, task.m_block_idx, token_mask);
        }
    }

    // All calc warps report once, after the last M tile in their task.
    __device__ static void notify_stores_complete(SharedStorage* smem) {
        __syncwarp();
        if (WarpRole::get_lane_idx() == 0u) {
            shared_red_add_release_u32(&smem->down_task_stores, 1u);
        }
    }
};

template <typename KernelTraits,
          bool UseBlockscaled =
              KernelTraits::RoutedDownGemm::MmaCore::kUseBlockscaled>
struct RoutedDownProjection;

// MXFP8/MXFP4 apply scales in the MMA.
template <typename KernelTraits>
struct RoutedDownProjection<KernelTraits, true>
    : RoutedDownProjectionBase<KernelTraits> {
    using Base = RoutedDownProjectionBase<KernelTraits>;
    using Base::kNumUpSlots;
    using Base::kWeightTilesPerStage;
    using typename Base::Accumulator;
    using typename Base::DownGemm;
    using typename Base::SharedStorage;
    using typename Base::Slots;
    using typename Base::TileGroup;
    using typename Base::Traits;
    using typename Base::Workspace;

    __device__ static __forceinline__ void run(
        const typename DownGemm::ElementScale* __restrict__ scales,
        Workspace const* __restrict__ workspace,
        SharedStorage* __restrict__ smem, ScaleLayout layout,
        const CUtensorMap& weights_desc, const CUtensorMap& scale_desc,
        const CUtensorMap& input_desc, TaskScheduler<Traits>& sched,
        MoEProblemSize const& problem, std::uint32_t m_tiles_per_task,
        auto num_k_tiles, std::uint64_t cache_hint) {
        constexpr bool kFullRing =
            cute::is_constant<Slots::kNumSlots, decltype(num_k_tiles)>::value;
        const auto warp = WarpRole::get_warp_idx();
        const auto lane = WarpRole::get_lane_idx();
        if (WarpRole::is_publish_warp(warp)) {
            if (lane == 0u) Base::publish_down_tasks(workspace, smem, sched);
            return;
        }
        if (WarpRole::is_weight_loader_warp(warp) && lane != 0u) return;

        const auto up_tasks = sched.up_task_count();
        const auto gemm_m = problem.input_size();
        const auto up_steps =
            up_tasks * (gemm_m / Traits::RoutedUpGemm::kTileShapeK);
        const auto tiles_per_load = DownGemm::tiles_per_load(m_tiles_per_task);
        std::uint32_t first_step = 0u;
        std::uint32_t acc_task = up_tasks;
        TaskInfo task;
        while (true) {
            if (WarpRole::is_weight_loader_thread()) {
                sched.claim_next_task();
            }
            if (!sched.get_next_task(task)) break;
            // A later task must not contribute to the previous task's count.
            if (task.task_id && WarpRole::is_calc_warp(warp)) {
                WarpRole::sync_calc_threads();
            }
            const auto e = task.local_expert_idx;
            const auto expert = smem->routing.active_experts[e];
            const auto start = smem->routing.slab_begin(e);
            const auto count = smem->routing.slab_count(e);
            const auto base_m =
                task.m_block_idx * m_tiles_per_task * DownGemm::kTileShapeM;
            std::uint32_t m = 0u;
            do {
                const TileGroup tile{first_step,
                                     base_m + m * DownGemm::kTileShapeM,
                                     num_k_tiles, tiles_per_load};
                if (WarpRole::is_weight_loader_thread()) {
                    run_load_weight_k_loop(smem, weights_desc, scale_desc,
                                           scales, layout, tile, expert, gemm_m,
                                           up_steps, cache_hint);
                } else if (WarpRole::is_other_loader_warp(warp)) {
                    run_load_input_k_loop<kFullRing>(smem, workspace,
                                                     input_desc, tile, start,
                                                     count, problem.num_tokens);
                } else if (WarpRole::is_mma_issuer_warp(warp)) {
                    run_mma_k_loop(smem, tile, scales, layout, expert, gemm_m,
                                   acc_task, e);
                } else if (WarpRole::is_calc_warp(warp)) {
                    load_accumulators(smem, workspace, tile, start, count,
                                      acc_task);
                }
                first_step += num_k_tiles;
                ++acc_task;
                m += tiles_per_load;
            } while (m < m_tiles_per_task);
            if (WarpRole::is_calc_warp(warp))
                Base::notify_stores_complete(smem);
        }
    }

    __device__ static void run_load_weight_k_loop(
        SharedStorage* smem, const CUtensorMap& weights_desc,
        const CUtensorMap& scale_desc,
        const typename DownGemm::ElementScale* scales, ScaleLayout layout,
        TileGroup tile, std::uint32_t expert, std::uint32_t gemm_m,
        std::uint32_t up_steps, std::uint64_t cache_hint) {
        auto& barriers = smem->barriers.routed;
        for (std::uint32_t k = 0; k < tile.num_k_tiles; ++k) {
            const auto step = tile.first_step + k;
            const auto slot = step % Slots::kNumSlots;
            if (step >= Slots::kNumSlots) {
                barriers.down_weight_empty.wait(step - Slots::kNumSlots);
            } else if (slot < up_steps) {
                const auto previous =
                    up_steps - 1u - (up_steps - 1u - slot) % kNumUpSlots;
                barriers.up_weight_empty.wait(previous);
                asm volatile("fence.proxy.async;" ::: "memory");
            }
            barriers.down_input_and_weight_ready.arrive(
                slot, tile.tiles_per_load * Base::down_weight_tx_bytes(layout));
            Base::load_weight_tile(smem, weights_desc, expert, tile.row, slot,
                                   k, gemm_m, cache_hint);
            const auto atom_row =
                (expert * gemm_m + tile.row) / DownGemm::kTileShapeM;
            Base::load_weight_scale_tile(
                scales, atom_row, k,
                smem->routed_experts.w_down_scale[slot * kWeightTilesPerStage],
                barriers.down_input_and_weight_ready.raw(slot), layout,
                tile.num_k_tiles, &scale_desc);
        }
    }

    // Issue all four activation loads while the scale words are in flight.
    __device__ static void load_input_ring(SharedStorage* smem,
                                           Workspace const* workspace,
                                           const CUtensorMap& desc,
                                           TileGroup tile, std::uint32_t start,
                                           std::uint32_t count,
                                           std::uint32_t gemm_n) {
        const auto lane = WarpRole::get_lane_idx();
        auto& barriers = smem->barriers.routed;
        static_assert(DownGemm::kTileShapeK / DownGemm::InputQuant::kBlockSize *
                          sizeof(typename DownGemm::InputQuant::ScaleType) ==
                      sizeof(std::uint32_t));
        uint4 scales{};
        if (lane < count) {
            scales = *reinterpret_cast<const uint4*>(
                &workspace->routed_up_out.scales(start + lane, 0u));
        }
        if (lane < Slots::kNumSlots) {
            fence_proxy_async_global();
            const auto step = tile.first_step + lane;
            if (tile.first_step != 0u) {
                barriers.down_weight_empty.wait(step - Slots::kNumSlots);
            }
            Base::template load_input_tile<true>(smem, desc, start, count,
                                                 gemm_n, step, lane);
        }
        __syncwarp();
        if (lane < DownGemm::kTileShapeN) {
            const auto at = sf_atom_offset(lane, 0u);
            auto& dst = smem->routed_experts.act_down_scale;
            *reinterpret_cast<std::uint32_t*>(dst[0] + at) = scales.x;
            *reinterpret_cast<std::uint32_t*>(dst[1] + at) = scales.y;
            *reinterpret_cast<std::uint32_t*>(dst[2] + at) = scales.z;
            *reinterpret_cast<std::uint32_t*>(dst[3] + at) = scales.w;
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
        // Complete each input arrival only after all scale stores are visible.
        __syncwarp();
        if (lane < Slots::kNumSlots) {
            cute::arrive_barrier(
                barriers.down_input_and_weight_ready.data[lane]);
        }
    }

    template <bool FullRing>
    __device__ static void run_load_input_k_loop(
        SharedStorage* smem, Workspace const* workspace,
        const CUtensorMap& desc, TileGroup tile, std::uint32_t start,
        std::uint32_t count, std::uint32_t gemm_n) {
        const auto lane = WarpRole::get_lane_idx();
        // All lanes need the same Up slab. Share lane 0's acquire before
        // any lane reads its scales or issues an activation TMA.
        if (!DownGemm::kTp1Bs32MxFp4 || lane == 0u) {
            workspace->cta_comm->wait_up_out(
                smem->launch_parity, start,
                Base::up_ready_mask(tile.num_k_tiles));
        }
        if constexpr (DownGemm::kTp1Bs32MxFp4) __syncwarp();
        if constexpr (FullRing && Slots::kNumSlots == 4u) {
            load_input_ring(smem, workspace, desc, tile, start, count, gemm_n);
            return;
        }
        if (lane == 0u) fence_proxy_async_global();
        for (std::uint32_t k = 0; k < tile.num_k_tiles; ++k) {
            const auto step = tile.first_step + k;
            if (step >= Slots::kNumSlots) {
                smem->barriers.routed.down_weight_empty.wait(step -
                                                             Slots::kNumSlots);
            }
            load_input_scale_tile(smem, workspace, start, count, step, k);
            if (lane == 0u)
                Base::load_input_tile(smem, desc, start, count, gemm_n, step,
                                      k);
        }
    }

    __device__ static void run_mma_k_loop(
        SharedStorage* smem, TileGroup tile,
        const typename DownGemm::ElementScale* scales, ScaleLayout layout,
        std::uint32_t expert, std::uint32_t gemm_m, std::uint32_t acc_task,
        std::uint32_t local_expert_idx) {
        auto& barriers = smem->barriers.routed;
        auto& storage = smem->routed_experts;
        const auto tmem = smem->tmem_ptr;
        typename DownGemm::TiledMma mma{};
        if constexpr (DownGemm::kTp1Bs32MxFp4) {
            // Up packs each active expert's rows at the start of B. Encode N
            // in groups of eight while keeping the full TMEM slot stride.
            const auto count =
                __popc(smem->routing.token_mask(local_expert_idx));
            mma.idesc_.n_dim_ = (count + 7u) >> 3;
        }
        auto cta_mma = mma.get_slice(cute::_0{});
        typename Base::SBLayout input_layout{};
        auto acc = Base::make_accumulator_fragment(cta_mma);
        // The first down task follows the last up task in this barrier ring.
        if (acc_task) barriers.accumulator_empty.wait(acc_task - 1u);
#pragma unroll 1
        for (std::uint32_t k = 0; k < tile.num_k_tiles; ++k) {
            const auto step = tile.first_step + k;
            const auto slot = step % Slots::kNumSlots;
            barriers.down_input_and_weight_ready.wait(step);
            const auto w = slot * kWeightTilesPerStage;
            auto* input = &storage.act_down_input[slot][0];
            if (layout == ScaleLayout::kPlain) {
#pragma unroll
                for (std::uint32_t m = 0; m < kWeightTilesPerStage; ++m) {
                    if (m >= tile.tiles_per_load) break;
                    Base::build_plain_scale(
                        storage.w_down_scale[w + m], scales,
                        expert * gemm_m + tile.row + m * DownGemm::kTileShapeM,
                        k, tile.num_k_tiles * (DownGemm::kTileShapeK / 32u));
                }
            }
            if (cute::elect_one_sync()) {
                constexpr auto sfa_base =
                    kWeightTilesPerStage * Base::kAccColumns;
                constexpr auto sfb_base =
                    sfa_base + kWeightTilesPerStage * Slots::kTmemScaleSlots *
                                   DownGemm::ScaleTraits::kSfaTmemColumns;
                const auto sfb = tmem_addr(
                    tmem, 0u,
                    sfb_base + slot * DownGemm::ScaleTraits::kSfbTmemColumns);
                const auto first_sfa = tmem_addr(
                    tmem, 0u,
                    sfa_base + w * DownGemm::ScaleTraits::kSfaTmemColumns);
#pragma unroll
                for (std::uint32_t m = 0; m < kWeightTilesPerStage; ++m) {
                    if (m >= tile.tiles_per_load) break;
                    DownGemm::ScaleTraits::copy_sfa_to_tmem(
                        storage.w_down_scale[w + m],
                        first_sfa + m * DownGemm::ScaleTraits::kSfaTmemColumns);
                }
                DownGemm::ScaleTraits::copy_sfb_to_tmem(
                    storage.act_down_scale[slot], sfb);
                auto b = cta_mma.make_fragment_B(cute::make_tensor(
                    cute::make_smem_ptr(input), input_layout));
#pragma unroll
                for (std::uint32_t m = 0; m < kWeightTilesPerStage; ++m) {
                    if (m >= tile.tiles_per_load) break;
                    auto* weight =
                        reinterpret_cast<typename Base::WeightElement*>(
                            &storage.w_down[w + m][0][0]);
                    DownGemm::MmaCore::run(
                        mma, cta_mma, weight, b, acc,
                        tmem_addr(tmem, 0u, m * Base::kAccColumns),
                        first_sfa + m * DownGemm::ScaleTraits::kSfaTmemColumns,
                        sfb, k != 0u);
                }
            }
            cutlass::arch::umma_arrive(barriers.down_weight_empty.raw(slot));
        }
        cutlass::arch::umma_arrive(barriers.accumulator_ready.raw(acc_task));
    }

    __device__ static void load_accumulators(
        SharedStorage* smem, Workspace const* workspace, TileGroup tile,
        std::uint32_t start, std::uint32_t count, std::uint32_t acc_task) {
        auto& barriers = smem->barriers.routed;
        const auto lane_base = (WarpRole::get_warp_idx() & 3u) * 32u;
        const auto lane = WarpRole::get_lane_idx();
        const auto tmem = smem->tmem_ptr;
        const auto m = WarpRole::get_warp_idx() /
                       (DownGemm::kTileShapeM / WarpRole::kThreadsPerWarp);
        const auto row_m = tile.row + m * DownGemm::kTileShapeM;
        const bool owns_tile = m < tile.tiles_per_load;
        Accumulator output{};
        barriers.accumulator_ready.wait(acc_task);
        if (owns_tile) {
            float values[1][DownGemm::kTileShapeN];
            Base::load_accumulator_fragment(tmem, m * Base::kAccColumns,
                                            lane_base, values);
#pragma unroll
            for (std::uint32_t j = 0; j < DownGemm::kTileShapeN; ++j)
                output[j] = values[0][j];
        }
        __syncwarp();
        if (lane == 0u) barriers.accumulator_empty.arrive(acc_task);
        if (owns_tile)
            Base::epilogue(workspace, smem, output, row_m, start, count,
                           lane_base);
    }

    // One lane per token loads its scale word and writes it in SfAtom layout.
    __device__ static void load_input_scale_tile(
        SharedStorage* __restrict__ smem,
        Workspace const* __restrict__ workspace, std::uint32_t expert_start,
        std::uint32_t routed_count, std::uint32_t step_local,
        std::uint32_t k_iter_id) {
        if (routed_count == 0u) return;
        constexpr std::uint32_t kGroups = DownGemm::kTileShapeK / 32u;
        static_assert(
            kGroups == 4u && DownGemm::kTileShapeN <= WarpRole::kThreadsPerWarp,
            "one lane loads a token's K-tile scales as one word");
        const std::uint32_t row = WarpRole::get_lane_idx();
        if (row < DownGemm::kTileShapeN) {
            const std::uint32_t word =
                row < routed_count
                    ? *reinterpret_cast<const std::uint32_t*>(
                          &workspace->routed_up_out.scales(expert_start + row,
                                                           k_iter_id * kGroups))
                    : 0u;
            const std::uint32_t slot = step_local % Slots::kNumSlots;
            std::uint8_t* const sf = smem->routed_experts.act_down_scale[slot];
            *reinterpret_cast<std::uint32_t*>(sf + sf_atom_offset(row, 0u)) =
                word;
            // Each writer publishes its SMEM stores to the async proxy.
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
        // Lane 0 arms the input TMA only after every scale writer finishes.
        __syncwarp();
    }
};

// Blockwise FP8 applies scales to each K tile in the calc warps.
template <typename KernelTraits>
struct RoutedDownProjection<KernelTraits, false>
    : RoutedDownProjectionBase<KernelTraits> {
    using Base = RoutedDownProjectionBase<KernelTraits>;
    using Base::kNumUpSlots;
    using Base::kWeightTilesPerStage;
    using typename Base::Accumulator;
    using typename Base::DownGemm;
    using typename Base::SharedStorage;
    using typename Base::Slots;
    using typename Base::TileGroup;
    using typename Base::Traits;
    using typename Base::Workspace;

    __device__ static __forceinline__ void run(
        const typename DownGemm::ElementScale* __restrict__ scales,
        Workspace const* __restrict__ workspace,
        SharedStorage* __restrict__ smem, ScaleLayout,
        const CUtensorMap& weights_desc, const CUtensorMap&,
        const CUtensorMap& input_desc, TaskScheduler<Traits>& sched,
        MoEProblemSize const& problem, std::uint32_t m_tiles_per_task,
        std::uint32_t num_k_tiles, std::uint64_t cache_hint) {
        const auto warp = WarpRole::get_warp_idx();
        const auto lane = WarpRole::get_lane_idx();
        if (WarpRole::is_publish_warp(warp)) {
            if (lane == 0u) Base::publish_down_tasks(workspace, smem, sched);
            return;
        }
        if (WarpRole::is_weight_loader_warp(warp) && lane != 0u) return;

        const auto up_tasks = sched.up_task_count();
        const auto gemm_m = problem.input_size();
        const auto up_steps =
            up_tasks * (gemm_m / Traits::RoutedUpGemm::kTileShapeK);
        const auto tiles_per_load = DownGemm::tiles_per_load(m_tiles_per_task);
        // Up and down use different TMEM strides. All up accumulator reads
        // must finish before the first down MMA can reuse those columns.
        if (up_steps && WarpRole::is_mma_issuer_warp(warp))
            smem->barriers.routed.accumulator_empty.wait(up_steps - 1u);
        std::uint32_t first_step = 0u;
        TaskInfo task;
        while (true) {
            if (WarpRole::is_weight_loader_thread()) {
                // Keep dynamic claims paced by consumption of the previous
                // task.
                if (first_step >= Slots::kNumSlots)
                    smem->barriers.routed.accumulator_ready.wait(
                        up_steps + first_step - Slots::kNumSlots);
                sched.claim_next_task();
            }
            if (!sched.get_next_task(task)) break;
            // A later task must not contribute to the previous task's count.
            if (task.task_id && WarpRole::is_calc_warp(warp)) {
                WarpRole::sync_calc_threads();
            }
            const auto e = task.local_expert_idx;
            const auto expert = smem->routing.active_experts[e];
            const auto start = smem->routing.slab_begin(e);
            const auto count = smem->routing.slab_count(e);
            const auto base_m =
                task.m_block_idx * m_tiles_per_task * DownGemm::kTileShapeM;
            std::uint32_t m = 0u;
            do {
                const TileGroup tile{first_step,
                                     base_m + m * DownGemm::kTileShapeM,
                                     num_k_tiles, tiles_per_load};
                if (WarpRole::is_weight_loader_thread()) {
                    run_load_weight_k_loop(smem, weights_desc, tile, expert,
                                           gemm_m, up_steps, cache_hint);
                } else if (WarpRole::is_other_loader_warp(warp)) {
                    run_load_input_k_loop(smem, workspace, input_desc, tile,
                                          start, count, problem.num_tokens,
                                          up_steps);
                } else if (WarpRole::is_mma_issuer_warp(warp)) {
                    run_mma_k_loop(smem, tile, up_steps);
                } else if (WarpRole::is_calc_warp(warp)) {
                    run_dequant_k_loop(smem, workspace, tile, scales, expert,
                                       gemm_m, start, count, up_steps);
                }
                first_step += num_k_tiles;
                m += tiles_per_load;
            } while (m < m_tiles_per_task);
            if (WarpRole::is_calc_warp(warp))
                Base::notify_stores_complete(smem);
        }
    }

    __device__ static void run_load_weight_k_loop(
        SharedStorage* smem, const CUtensorMap& weights_desc, TileGroup tile,
        std::uint32_t expert, std::uint32_t gemm_m, std::uint32_t up_steps,
        std::uint64_t cache_hint) {
        auto& barriers = smem->barriers.routed;
        for (std::uint32_t k = 0; k < tile.num_k_tiles; ++k) {
            const auto step = tile.first_step + k;
            const auto slot = step % Slots::kNumSlots;
            if (step >= Slots::kNumSlots) {
                barriers.accumulator_ready.wait(up_steps + step -
                                                Slots::kNumSlots);
            } else if (slot < up_steps) {
                const auto previous =
                    up_steps - 1u - (up_steps - 1u - slot) % kNumUpSlots;
                barriers.accumulator_ready.wait(previous);
                asm volatile("fence.proxy.async;" ::: "memory");
            }
            barriers.down_input_and_weight_ready.arrive(
                slot,
                tile.tiles_per_load * DownGemm::MmaCore::kWeightTileTxBytes);
            Base::load_weight_tile(smem, weights_desc, expert, tile.row, slot,
                                   k, gemm_m, cache_hint);
        }
    }

    __device__ static void run_load_input_k_loop(
        SharedStorage* smem, Workspace const* workspace,
        const CUtensorMap& desc, TileGroup tile, std::uint32_t start,
        std::uint32_t count, std::uint32_t gemm_n, std::uint32_t up_steps) {
        const auto lane = WarpRole::get_lane_idx();
        workspace->cta_comm->wait_up_out(smem->launch_parity, start,
                                         Base::up_ready_mask(tile.num_k_tiles));
        if (lane == 0u) fence_proxy_async_global();
        for (std::uint32_t k = 0; k < tile.num_k_tiles; ++k) {
            const auto step = tile.first_step + k;
            if (step >= Slots::kNumSlots) {
                // The first Down inputs can overlap the last Up MMAs. Before
                // wrapping, drain Up via its private scale barrier. Otherwise
                // a stale accumulator parity can look like a completed Down
                // step and this loader can arrive twice on the same slot.
                if (step == Slots::kNumSlots && up_steps != 0u)
                    smem->barriers.routed.input_scale_empty.wait(up_steps - 1u);
                smem->barriers.routed.accumulator_ready.wait(up_steps + step -
                                                             Slots::kNumSlots);
                smem->barriers.routed.accumulator_empty.wait(up_steps + step -
                                                             Slots::kNumSlots);
            }
            load_down_input_scale(smem, workspace, start, count, step, k);
            if (lane == 0u)
                Base::load_input_tile(smem, desc, start, count, gemm_n, step,
                                      k);
        }
    }

    __device__ static void run_mma_k_loop(SharedStorage* smem, TileGroup tile,
                                          std::uint32_t up_steps) {
        auto& barriers = smem->barriers.routed;
        auto& storage = smem->routed_experts;
        const auto tmem = smem->tmem_ptr;
        typename DownGemm::TiledMma mma{};
        auto cta_mma = mma.get_slice(cute::_0{});
        typename Base::SBLayout input_layout{};
        auto acc = Base::make_accumulator_fragment(cta_mma);
        for (std::uint32_t k = 0; k < tile.num_k_tiles; ++k) {
            const auto step = tile.first_step + k;
            const auto slot = step % Slots::kNumSlots;
            const auto iter = up_steps + step;
            if (iter >= Slots::kTmemAccSlots)
                barriers.accumulator_empty.wait(iter - Slots::kTmemAccSlots);
            barriers.down_input_and_weight_ready.wait(step);
            const auto w = slot * kWeightTilesPerStage;
            auto* input = &storage.act_down_input[slot][0];
#pragma unroll
            for (std::uint32_t m = 0; m < kWeightTilesPerStage; ++m) {
                if (m >= tile.tiles_per_load) break;
                auto* weight = reinterpret_cast<typename Base::WeightElement*>(
                    &storage.w_down[w + m][0][0]);
                const auto col =
                    ((iter % Slots::kTmemAccSlots) * kWeightTilesPerStage + m) *
                    Base::kAccColumns;
                Base::mma(mma, cta_mma, input_layout, acc, weight, input,
                          tmem_addr(tmem, 0u, col));
            }
            cutlass::arch::umma_arrive(barriers.accumulator_ready.raw(iter));
        }
    }

    __device__ static void run_dequant_k_loop(
        SharedStorage* smem, Workspace const* workspace, TileGroup tile,
        const typename DownGemm::ElementScale* scales, std::uint32_t expert,
        std::uint32_t gemm_m, std::uint32_t start, std::uint32_t count,
        std::uint32_t up_steps) {
        auto& barriers = smem->barriers.routed;
        const auto lane_base = (WarpRole::get_warp_idx() & 3u) * 32u;
        const auto lane = WarpRole::get_lane_idx();
        const auto tmem = smem->tmem_ptr;
        const auto m = WarpRole::get_warp_idx() /
                       (DownGemm::kTileShapeM / WarpRole::kThreadsPerWarp);
        const auto row_m = tile.row + m * DownGemm::kTileShapeM;
        const bool owns_tile = m < tile.tiles_per_load;
        Accumulator output{};
        constexpr auto blocks = DownGemm::MmaCore::kNumQuantBlocksB;
        const auto row =
            (expert * gemm_m + row_m) / DownGemm::WeightQuant::kBlockSize;
        for (std::uint32_t k = 0; k < tile.num_k_tiles; ++k) {
            const auto step = tile.first_step + k;
            const auto iter = up_steps + step;
            barriers.accumulator_ready.wait(iter);
            if (owns_tile) {
                float values[blocks][DownGemm::kTileShapeN];
                const auto col =
                    ((iter % Slots::kTmemAccSlots) * kWeightTilesPerStage + m) *
                    Base::kAccColumns;
                Base::load_accumulator_fragment(tmem, col, lane_base, values);
                Base::dequant(values,
                              &smem->routed_experts
                                   .act_down_scale[step % Slots::kNumSlots][0],
                              scales[row * tile.num_k_tiles + k], output);
            }
            __syncwarp();
            if (lane == 0u) barriers.accumulator_empty.arrive(iter);
        }
        if (owns_tile)
            Base::epilogue(workspace, smem, output, row_m, start, count,
                           lane_base);
    }

    // A warp stages the tile's activation scales in one or two passes.
    __device__ static void load_down_input_scale(
        SharedStorage* __restrict__ smem,
        Workspace const* __restrict__ workspace, std::uint32_t expert_start,
        std::uint32_t routed_count, std::uint32_t step_local,
        std::uint32_t nb) {
        if (routed_count == 0u) return;
        const std::uint32_t lane = WarpRole::get_lane_idx();
        constexpr auto kBlocksPerTile = DownGemm::MmaCore::kNumQuantBlocksB;
#pragma unroll
        for (auto i = lane; i < kBlocksPerTile * DownGemm::kTileShapeN;
             i += WarpRole::kThreadsPerWarp) {
            const auto row = i % DownGemm::kTileShapeN;
            const auto sub = i / DownGemm::kTileShapeN;
            const std::uint32_t slot = step_local % Slots::kNumSlots;
            const std::uint32_t block = nb * kBlocksPerTile + sub;
            float scale = 0.f;
            if (row < routed_count) {
                scale =
                    workspace->routed_up_out.scales(expert_start + row, block);
            }
            smem->routed_experts.act_down_scale[slot][sub][row] = scale;
        }
        // Lane 0 arms the input TMA only after every scale writer finishes.
        __syncwarp();
    }
};

}  // namespace halops::moe
