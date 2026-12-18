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

#include "common/pdl.cuh"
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
    using Group = CtaGroup<Traits::kCtasPerExpert>;

    template <class P>
    __device__ static void prefetch_weights(P const& params) {
        constexpr std::uint32_t group_size = Geometry::kGroupSize;
        constexpr std::uint32_t kLd = Geometry::kTailFc2Ld;
        constexpr std::uint32_t kCols = Geometry::kScaleCols;
        constexpr std::uint32_t kChunk = Geometry::kPrefetchChunk;
        [[maybe_unused]] constexpr std::uint32_t kScale = Geometry::kScaleBlock;
        if (blockIdx.x >= group_size) return;
        if (threadIdx.x != WarpRole::kPublishWarpId * WarpRole::kThreadsPerWarp)
            return;
        if (blockIdx.x == 0u) {
            // The RMSNorm after the latent AllReduce reads the norm weight.
            prefetch_l2_bulk(params.tail_norm_weight,
                             Dims::kLatentSize * sizeof(DataType::ElementA));
        }
        const int chunk =
            static_cast<int>(params.tail_rank * group_size + blockIdx.x);
        const std::uint64_t row0 = std::uint64_t(tail::kElementsPerVector) *
                                   Geometry::Chunks::chunk_start(chunk);
        constexpr std::uint32_t rows = Geometry::Chunks::kChunkRows;
        const std::uint32_t bytes = rows * kLd;
        const std::uint8_t* w =
            reinterpret_cast<const std::uint8_t*>(params.tail_fc2_w8) +
            row0 * kLd;
        for (std::uint32_t off = 0; off < bytes; off += kChunk) {
            prefetch_l2_bulk(w + off,
                             (bytes - off) < kChunk ? (bytes - off) : kChunk);
        }
        const std::uint8_t* sf_begin;
        std::uint64_t sf_bytes;
        if constexpr (Geometry::kMxfp8) {
            sf_begin = params.tail_fc2_scale + row0 * kCols;
            sf_bytes = std::uint64_t(rows) * kCols;
        } else {
            const std::uint64_t first = row0 / kScale;
            const std::uint64_t last = (row0 + rows - 1) / kScale;
            sf_begin = reinterpret_cast<const std::uint8_t*>(
                params.tail_fc2_scale + first * kCols);
            sf_bytes = (last - first + 1) * kCols * sizeof(float);
        }
        for (std::uint64_t off = 0; off < sf_bytes; off += 128) {
            prefetch_l2_line(sf_begin + off);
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
            ::halops::moe::tail::push_only<Geometry::kTpSize, Dims::kLatentSize,
                                           Dims::kHiddenSize, Geometry::kMaxM>(
                params,
                *reinterpret_cast<const ::halops::moe::tail::Vec16*>(&u),
                tail::Reduction::kLatent, static_cast<int>(tail_parity & 1u),
                static_cast<int>(tok), Dims::kLatentSize,
                col / tail::kElementsPerVector);
        }
    }

    // AllReduce + RMSNorm + fc2 + shared-combine
    template <class P>
    __device__ static void run(P const& params,
                               Workspace* __restrict__ workspace,
                               SharedStorage* __restrict__ smem,
                               Group const& cta_group) {
        const std::uint32_t shared_ctas = params.tail_shared_ctas;
        if (blockIdx.x >= Geometry::kNumCtas) return;
        static_assert(Geometry::kSmemBytes <=
                          sizeof(decltype(SharedStorage::routed_experts)),
                      "the tail scratch must fit the weight-ring union");
        // With more than one rank the other warps are idle in the tail while
        // it waits on the AllReduces; they run its warm-up pass. With one
        // rank the tail has no such waits to hide the pass behind.
        const bool calc = WarpRole::is_calc_warp(WarpRole::get_warp_idx());
        if (Geometry::kTpSize == 1 && !calc) return;
        const bool warm_up = Geometry::kTpSize > 1 && !calc;
        if (!warm_up) {
            const auto wait_shared_span =
                KERNEL_TIMER_BEGIN(smem->timer.get(), "tail_wait_shared");
            if (shared_ctas != 0u) {
                if (threadIdx.x == 0) {
                    workspace->cta_comm.wait_shared_down_done(
                        smem->launch_parity, shared_ctas);
                }
                WarpRole::sync_calc_threads();
                __threadfence();
            }
            KERNEL_TIMER_END(smem->timer.get(), wait_shared_span);
        }
        std::uint32_t warm_up_span = 0u;
        if (warm_up) {
            // A CTA's first launch_dependents is the one that counts, and
            // these warps get to the kernel's trigger first. Trigger now, so
            // the warm-up does not delay the dependent launch.
            pdl_trigger();
            warm_up_span =
                KERNEL_TIMER_BEGIN(smem->timer.get(), "tail_warm_up");
        }
        // One call site for both passes, so they run the same instructions.
        ::halops::moe::tail::eb5_tail_group_body<
            Geometry::kTpSize, Dims::kLatentSize, Dims::kHiddenSize,
            Geometry::kMaxM, Geometry>(
            params, blockIdx.x,
            warm_up
                ? threadIdx.x - static_cast<std::uint32_t>(Geometry::kThreads)
                : threadIdx.x,
            reinterpret_cast<std::uint8_t*>(&smem->routed_experts),
            CalcWarpSync{warm_up}, smem->tail_parity, warm_up);
        if (warm_up) {
            KERNEL_TIMER_END(smem->timer.get(), warm_up_span);
            return;
        }
        WarpRole::sync_calc_threads();
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            __threadfence();
            atomicAdd(params.tail_epochs, 1u);
        }
    }
};

}  // namespace halops::moe
