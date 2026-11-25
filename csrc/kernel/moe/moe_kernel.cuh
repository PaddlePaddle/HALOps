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

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cutlass/cluster_launch.hpp>

#include "common/pdl.cuh"
#include "kernel/moe/moe_configs.cuh"
#include "kernel/moe/moe_mainloop.cuh"
#include "kernel/moe/moe_mainloop_router.cuh"
#include "kernel/moe/moe_routing.cuh"
#include "kernel/moe/moe_routing_topk.cuh"
#include "kernel/moe/moe_scheduler.cuh"
#include "kernel/moe/moe_shared_storage.cuh"
#include "kernel/moe/moe_tma.cuh"
#include "kernel/moe/moe_traits.cuh"
#include "kernel/moe/moe_workspace.cuh"

namespace halops::moe {

template <typename KernelTraits, typename CollectiveMainloop>
__global__ __launch_bounds__(KernelTraits::kThreads, 1) void fused_moe_kernel(
    __grid_constant__
    typename CollectiveMainloop::Params const mainloop_params) {
    using Dims = typename KernelTraits::MoEDims;
    using Traits = KernelTraits;

    static_assert(sizeof(MoESharedStorage<Dims>) <= 228 * 1024,
                  "MoESharedStorage<Dims> exceeds the 228 KB per-block SHM "
                  "budget.");
    static_assert(Dims::kNumTokens <= 16,
                  "fused_moe_kernel only supports kNumTokens<=16.");

    assert(blockDim.x == Dims::KernelConfig::kBlockSize);
    assert(blockDim.y == 1 && blockDim.z == 1);

    assert(gridDim.x >= mainloop_params.runtime.get_min_grid());
    assert(gridDim.x <= Traits::kMaxGridSize);
    assert(gridDim.y == 1 && gridDim.z == 1);

    assert(mainloop_params.problem_size.num_tokens <= Dims::kNumTokens);
    assert(mainloop_params.top_k >= 1 &&
           mainloop_params.top_k <= Dims::kMaxTopk);

    extern __shared__ char smem_buffer[];
    MoESharedStorage<Dims>* __restrict__ smem =
        reinterpret_cast<MoESharedStorage<Dims>*>(smem_buffer);

    using Traits = MoEKernelTraits<Dims>;

    CollectiveMainloop collective_mainloop;

    const std::uint32_t warp_idx = WarpRole::get_warp_idx();

    using Workspace = MoEWorkspace<Dims>;
    Workspace const* __restrict__ workspace = &mainloop_params.workspace;

    // Initialize the launcher-thread states and publish to all warps.
    collective_mainloop.initialize(mainloop_params, smem);
    if (threadIdx.x == 0) {
        smem->tail_parity = __ldcg(mainloop_params.tail_epochs) & 1u;
    }
    // Run routing, latent projection and the shared expert on separate CTAs.
    collective_mainloop.run_latent_down(mainloop_params, smem);
    collective_mainloop.run_shared(mainloop_params, smem);
    collective_mainloop.run_router(mainloop_params, smem);
    // Publish routing tables and order SMEM reads before reusing storage.
    __syncthreads();
    if (WarpRole::is_weight_loader_thread()) {
        CollectiveMainloop::Router::release_weight_smem();
    }

    // Each thread follows the same projection task sequence.
    TaskScheduler<Traits> sched(smem, workspace, mainloop_params.runtime);

    // Run up-projection tasks assigned to this expert group and feature block.
    sched.begin_phase(BlockPhase::kUp, smem->routing.active_expert_count);
    if (sched.is_active()) {
        collective_mainloop.run_up(mainloop_params, smem, sched);
    }

    // Run down-projection tasks and publish their completion counts.
    sched.begin_phase(BlockPhase::kDown, smem->routing.active_expert_count);
    constexpr auto tiles_per_stage =
        Traits::RoutedDownGemm::kWeightTilesPerStage;
    const auto m_tiles_per_task = mainloop_params.runtime.down_m_tiles_per_task;
    if (m_tiles_per_task == tiles_per_stage) {
        collective_mainloop.run_down_and_combine(mainloop_params, smem, sched,
                                                 cute::Int<tiles_per_stage>{});
    } else {
        collective_mainloop.run_down_and_combine(mainloop_params, smem, sched,
                                                 m_tiles_per_task);
    }

    // Phase 5: the latent moe tail.
    collective_mainloop.run_tail(mainloop_params, smem, sched.cta_group());

    pdl_trigger();
    __syncthreads();
    if (WarpRole::is_tmem_warp(warp_idx)) {
        tmem_free(smem->tmem_ptr, MoETmemPlan<Dims>::kTmemColumns);
    }
}

template <typename MoEDims>
cudaError_t LaunchMoEKernel(
    typename CollectiveMainloopMoE<MoEKernelTraits<MoEDims>>::Arguments& args,
    std::uint32_t grid_size, std::uint32_t cluster_size, cudaStream_t stream,
    bool use_pdl) {
    using Dims = MoEDims;
    using Traits = MoEKernelTraits<Dims>;
    using Mainloop = CollectiveMainloopMoE<Traits>;

    constexpr size_t smem_size = get_moe_smem_size<Dims>();
    const typename Mainloop::Params params =
        Mainloop::to_underlying_arguments(args);

    auto* kernel_ptr = &moe::fused_moe_kernel<Traits, Mainloop>;
    if (smem_size >= 48 * 1024) {
        const cudaError_t attribute = cudaFuncSetAttribute(
            kernel_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem_size));
        if (attribute != cudaSuccess) return attribute;
    }
    const cudaError_t launch_status = LaunchKernelWithPdl(
        kernel_ptr, dim3(grid_size, 1, 1), dim3(Traits::kThreads, 1, 1),
        dim3(cluster_size, 1, 1), smem_size, stream, use_pdl, params);
    if (launch_status != cudaSuccess) return launch_status;
    return cudaGetLastError();
}

}  // namespace halops::moe
