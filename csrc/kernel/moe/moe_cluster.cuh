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

#include "kernel/moe/moe_configs.cuh"
#include "kernel/moe/ptx_utils.cuh"

namespace halops::moe {

// Split-K groups inside a launch cluster.
template <typename Dims>
struct ClusterSplitK {
    __device__ explicit ClusterSplitK(std::uint32_t num_splits)
        : num_splits_(num_splits) {}

    __device__ static void sync() { cluster_arrive_and_wait(); }
    __device__ static void arrive() { cluster_arrive(); }
    __device__ static void wait() { cluster_wait(); }

    // Split zero reads the consecutive CTA ranks in its group.
    __device__ void map_from_leader(const void* local) {
        const std::uint32_t base = cute::block_rank_in_cluster();

        // Unrolled to keep `peers_` stays in registers.
#pragma unroll
        for (std::uint32_t r = 0; r < Dims::KernelConfig::kMaxClusterSize;
             ++r) {
            if (r < num_splits_) {
                peers_[r] = cluster_map_shared_rank(local, base + r);
            }
        }
    }

    // The f32 at `index` summed over every split of the group.
    __device__ float split_sum(std::uint32_t index) const {
        float v = 0.0f;
#pragma unroll
        for (std::uint32_t r = 0; r < Dims::KernelConfig::kMaxClusterSize;
             ++r) {
            if (r < num_splits_) {
                v += cluster_load_f32(peers_[r] + 4u * index);
            }
        }
        return v;
    }

  private:
    std::uint32_t num_splits_;
    std::uint32_t peers_[Dims::KernelConfig::kMaxClusterSize];
};

}  // namespace halops::moe
