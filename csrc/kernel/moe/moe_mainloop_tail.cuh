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
    using WeightQuant = typename Geometry::WeightQuant;
    using LatentInput = moe::LatentInput<Geometry>;

    template <class P>
    using Body =
        TailGroup<Geometry::kTpSize, Dims::kLatentSize, Dims::kHiddenSize,
                  Geometry::kMaxTokens, Geometry, P>;

    template <class P>
    __device__ static void prefetch_weights(P const& params) {
        constexpr std::uint32_t kCtasPerGroup = Geometry::kCtasPerGroup;
        constexpr std::uint32_t kWeightLd = Geometry::kLatentUpLd;
        constexpr std::uint32_t kScaleCols = Geometry::kScaleCols;
        constexpr std::uint32_t kPrefetchChunk = Geometry::kPrefetchChunk;
        [[maybe_unused]] constexpr std::uint32_t kScaleBlock =
            Geometry::kScaleBlock;
        if (blockIdx.x >= kCtasPerGroup) return;
        if (threadIdx.x != WarpRole::kPublishWarpId * WarpRole::kThreadsPerWarp)
            return;
        const int chunk =
            static_cast<int>(params.tail_rank * kCtasPerGroup + blockIdx.x);
        const std::uint64_t row0 =
            static_cast<std::uint64_t>(kElementsPerVector) *
            Geometry::Chunks::chunk_start(chunk);
        constexpr std::uint32_t kChunkRows = Geometry::Chunks::kChunkRows;
        constexpr std::uint32_t kWeightBytes =
            kChunkRows * kWeightLd * Geometry::kElementBytes;
        const std::uint8_t* w =
            reinterpret_cast<const std::uint8_t*>(params.latent_up_weight) +
            row0 * kWeightLd * Geometry::kElementBytes;
        for (std::uint32_t off = 0; off < kWeightBytes; off += kPrefetchChunk) {
            prefetch_l2_bulk(w + off, (kWeightBytes - off) < kPrefetchChunk
                                          ? (kWeightBytes - off)
                                          : kPrefetchChunk);
        }
        if constexpr (WeightQuant::kMethod != QuantMethod::kNone) {
            const std::uint8_t* sf_begin;
            std::uint64_t sf_bytes;
            if constexpr (WeightQuant::kMethod == QuantMethod::kMXFP8) {
                sf_begin = params.latent_up_weight_scale + row0 * kScaleCols;
                sf_bytes = static_cast<std::uint64_t>(kChunkRows) * kScaleCols;
            } else {
                const std::uint64_t first = row0 / kScaleBlock;
                const std::uint64_t last =
                    (row0 + kChunkRows - 1) / kScaleBlock;
                sf_begin = reinterpret_cast<const std::uint8_t*>(
                    params.latent_up_weight_scale + first * kScaleCols);
                sf_bytes = (last - first + 1) * kScaleCols * sizeof(float);
            }
            for (std::uint64_t off = 0; off < sf_bytes; off += 128) {
                prefetch_l2_line(sf_begin + off);
            }
        }
    }

    __device__ static __forceinline__ void wait_shared(
        Workspace* workspace, SharedStorage* smem, std::uint32_t shared_ctas) {
        if (shared_ctas != 0u) {
            if (threadIdx.x == 0) {
                workspace->cta_comm.wait_shared_down_done(smem->launch_parity,
                                                          shared_ctas);
            }
            WarpRole::sync_calc_threads();
            __threadfence();
        }
    }

    template <class P>
    __device__ static void run(P const& params,
                               SharedStorage* __restrict__ smem,
                               std::uint32_t tid, const LatentInput& input) {
        // Finish routed down scale reads before reusing the union for the tail.
        WarpRole::sync_calc_threads();

        using Group = Body<P>;
        const auto c = Group::make_ctx(params, blockIdx.x, tid, smem->tail,
                                       smem->tail_parity);

        // A token CTA must publish even if it has no latent_up work.
        if (input.token < c.m) {
            Group::normalize_and_publish(c, input);
        }

        if (c.cta >= Geometry::kNumCtas) {
            return;
        }
        wait_shared(reinterpret_cast<Workspace*>(params.scratchpad), smem,
                    params.tail_shared_ctas);
        if (c.t0 < c.m) {
            Group::stage_weights(c);
            Group::clear_xbuf(c);
        } else {
            Group::clear_xbuf(c);
            return;
        }

        Group::run_latent_up(c);
        WarpRole::sync_calc_threads();
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            __threadfence();
            atomicAdd(params.tail_epochs, 1u);
        }
    }
};

}  // namespace halops::moe
