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
#include "moe_scheduler.cuh"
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
    using Group = CtaGroup;

    template <class P>
    __device__ static void prefetch_weights(P const& params) {
        if (blockIdx.x >= Geometry::kGroupSize) return;
        if (threadIdx.x != WarpRole::kPublishWarpId * WarpRole::kThreadsPerWarp)
            return;
        constexpr std::uint32_t group_size = Geometry::kGroupSize;
        const std::uint32_t latent_size = params.problem_size.latent_size;
        const std::uint32_t scale_columns =
            params.tail_runtime.fc2_scale_columns;
        [[maybe_unused]] constexpr std::uint32_t kScale = Geometry::kScaleBlock;
        const std::uint32_t chunk = params.tail_rank * group_size + blockIdx.x;
        const std::uint32_t row0 =
            static_cast<std::uint32_t>(tail::kElementsPerVector) *
            params.tail_runtime.chunk_start_vector(chunk);
        const std::uint32_t rows = params.tail_runtime.chunk_row_count(chunk);
        if (rows == 0u) return;
        const std::uint32_t bytes = rows * latent_size;
        const std::uint8_t* w =
            reinterpret_cast<const std::uint8_t*>(params.tail_fc2_w8) +
            static_cast<std::uint64_t>(row0) * latent_size;
        prefetch_l2_bulk(w, bytes);
        const std::uint8_t* sf_begin;
        std::uint64_t sf_bytes;
        if constexpr (Geometry::kMxfp8) {
            sf_begin = params.tail_fc2_scale +
                       static_cast<std::uint64_t>(row0) * scale_columns;
            sf_bytes = static_cast<std::uint64_t>(rows) * scale_columns;
            prefetch_l2_bulk(sf_begin, static_cast<std::uint32_t>(sf_bytes));
        } else {
            const std::uint64_t first = row0 / kScale;
            const std::uint64_t last = (row0 + rows - 1) / kScale;
            sf_begin = reinterpret_cast<const std::uint8_t*>(
                params.tail_fc2_scale + first * scale_columns);
            sf_bytes = (last - first + 1) * scale_columns * sizeof(float);
#pragma unroll 1
            for (std::uint64_t off = 0; off < sf_bytes; off += 128) {
                prefetch_l2_line(sf_begin + off);
            }
        }
    }

    template <class P>
    __device__ static __forceinline__ void push_cell(
        P const& params, std::uint32_t tok, std::uint32_t col,
        DataType::ElementOut b, std::uint32_t tail_parity) {
        const std::uint32_t lane = threadIdx.x & 31u;
        constexpr std::uint32_t kVectorLaneMask = tail::kElementsPerVector - 1;
        const std::uint32_t grp = lane & ~kVectorLaneMask;
        const std::uint32_t raw = *reinterpret_cast<const std::uint16_t*>(&b);
        std::uint32_t w[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const std::uint32_t lo = __shfl_sync(0xffffffffu, raw, grp + 2 * j);
            const std::uint32_t hi =
                __shfl_sync(0xffffffffu, raw, grp + 2 * j + 1);
            w[j] = lo | (hi << 16);
        }
        if ((lane & kVectorLaneMask) == 0u) {
            const uint4 u = make_uint4(w[0], w[1], w[2], w[3]);
            ::halops::moe::tail::push_only<Geometry::kTpSize, Geometry::kMaxM>(
                params,
                *reinterpret_cast<const ::halops::moe::tail::Vec16*>(&u), 0,
                static_cast<int>(tail_parity & 1u), static_cast<int>(tok),
                params.problem_size.latent_size,
                col / tail::kElementsPerVector);
        }
    }

    // AllReduce + RMSNorm + fc2 + shared-combine
    template <class P>
    __device__ static void run(P const& params,
                               Workspace const* __restrict__ workspace,
                               SharedStorage* __restrict__ smem,
                               Group const& cta_group) {
        const std::uint32_t shared_ctas = params.tail_shared_ctas;
        if (blockIdx.x >= Geometry::kNumCtas) return;
        if (!WarpRole::is_calc_warp(WarpRole::get_warp_idx())) return;
        static_assert(Geometry::kSmemSf < SharedStorage::kPhaseSmemBytes,
                      "the fixed tail scratch must fit the phase SMEM union");
        if (shared_ctas != 0u) {
            if (threadIdx.x == 0) {
                workspace->cta_comm->wait_shared_down_tasks(smem->launch_parity,
                                                            shared_ctas);
            }
            WarpRole::sync_calc_threads();
        }
        ::halops::moe::tail::eb5_tail_group_body<Geometry::kTpSize,
                                                 Geometry::kMaxM, Geometry>(
            params, workspace->shared_down_out.data, blockIdx.x, threadIdx.x,
            reinterpret_cast<std::uint8_t*>(&smem->routed_experts),
            smem->tail_parity);
        WarpRole::sync_calc_threads();
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            __threadfence();
            atomicAdd(params.tail_epochs, 1u);
        }
    }
};

}  // namespace halops::moe
