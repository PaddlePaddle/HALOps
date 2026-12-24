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
#include "moe_shared_storage.cuh"
#include "moe_tail.cuh"
#include "moe_traits.cuh"
#include "moe_workspace.cuh"

namespace halops::moe {
template <typename KernelTraits>
struct TailPhase {
    using Traits = KernelTraits;
    using Dims = typename Traits::MoEDims;
    using SharedStorage = MoESharedStorage<Dims>;
    using Workspace = MoEWorkspace<Dims>;
    using Geometry = TailGeometryT<Dims>;
    using LatentInput = moe::LatentInput<Geometry>;

    template <class P>
    __device__ static void prefetch_weights(P const& params) {
        if (blockIdx.x >= Geometry::kCtasPerGroup) return;
        if (threadIdx.x != WarpRole::kPublishWarpId * WarpRole::kThreadsPerWarp)
            return;
        constexpr std::uint32_t ctas_per_group = Geometry::kCtasPerGroup;
        const std::uint32_t latent_size = params.problem_size.latent_size;
        const std::uint32_t scale_columns =
            params.tail_runtime.latent_up_scale_columns;
        [[maybe_unused]] constexpr std::uint32_t kScaleBlock =
            Geometry::kScaleBlock;
        const std::uint32_t chunk =
            params.tail_rank * ctas_per_group + blockIdx.x;
        const std::uint32_t row0 =
            static_cast<std::uint32_t>(kElementsPerVector) *
            params.tail_runtime.chunk_start_vector(chunk);
        const std::uint32_t rows = params.tail_runtime.chunk_row_count(chunk);
        if (rows == 0u) return;
        const std::uint32_t bytes = rows * latent_size;
        const std::uint8_t* w =
            reinterpret_cast<const std::uint8_t*>(params.latent_up_weight) +
            static_cast<std::uint64_t>(row0) * latent_size;
        prefetch_l2_bulk(w, bytes);
        const std::uint8_t* sf_begin;
        std::uint64_t sf_bytes;
        if constexpr (Geometry::kMxfp8) {
            sf_begin = params.latent_up_weight_scale +
                       static_cast<std::uint64_t>(row0) * scale_columns;
            sf_bytes = static_cast<std::uint64_t>(rows) * scale_columns;
            prefetch_l2_bulk(sf_begin, static_cast<std::uint32_t>(sf_bytes));
        } else {
            const std::uint64_t first = row0 / kScaleBlock;
            const std::uint64_t last = (row0 + rows - 1) / kScaleBlock;
            sf_begin = reinterpret_cast<const std::uint8_t*>(
                params.latent_up_weight_scale + first * scale_columns);
            sf_bytes = (last - first + 1) * scale_columns * sizeof(float);
#pragma unroll 1
            for (std::uint64_t off = 0; off < sf_bytes; off += 128) {
                prefetch_l2_line(sf_begin + off);
            }
        }
    }

    __device__ static __forceinline__ void wait_shared(
        Workspace const* workspace, SharedStorage* smem,
        std::uint32_t shared_ctas) {
        if (shared_ctas != 0u) {
            if (threadIdx.x == 0) {
                workspace->cta_comm->wait_shared_down_tasks(smem->launch_parity,
                                                            shared_ctas);
            }
            // Thread 0 acquired the shared-down stores. The barrier makes
            // them visible to the other readers in the calc warps.
            WarpRole::sync_calc_threads();
        }
    }

    // AllReduce + RMSNorm + latent_up + shared-combine
    template <class P>
    __device__ static void run(P const& params,
                               SharedStorage* __restrict__ smem,
                               std::uint32_t tid, const LatentInput& input) {
        // Finish routed down scale reads before reusing the union for the tail.
        WarpRole::sync_calc_threads();

        using Group =
            TailGroup<Geometry::kTpSize, Geometry::kMaxTokens, Geometry, P>;
        // Only peer mailboxes need a separate epoch. Local xbuf follows
        // the same double-buffering as the other per-launch workspace.
        const auto parity =
            Geometry::kTpSize == 1 ? smem->launch_parity : smem->tail_parity;
        auto* const scratch =
            reinterpret_cast<std::uint8_t*>(&smem->routed_experts);
        if (input.token < params.problem_size.num_tokens) {
            Group::normalize_and_publish(params, input, tid, scratch, parity);
        }

        if (blockIdx.x >= Geometry::kNumCtas) return;
        Workspace const* const workspace = &params.workspace;
        const std::uint32_t shared_ctas = params.tail_shared_ctas;
        if (!WarpRole::is_calc_warp(WarpRole::get_warp_idx())) return;
        static_assert(Geometry::kSmemSf < SharedStorage::kPhaseSmemBytes,
                      "the fixed tail scratch must fit the phase SMEM union");
        wait_shared(workspace, smem, shared_ctas);
        Group::run(params, workspace->shared_down_out.data, blockIdx.x, tid,
                   scratch, parity);
        if constexpr (Geometry::kTpSize > 1) {
            WarpRole::sync_calc_threads();
            if (blockIdx.x == 0 && threadIdx.x == 0) {
                __threadfence();
                atomicAdd(params.tail_epochs, 1u);
            }
        }
    }
};

}  // namespace halops::moe
