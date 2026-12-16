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

/// Cooperative memory access for a thread, warp or CTA.

#pragma once
#include <cstdint>
#include <sgl_kernel/utils.cuh>

namespace sglang {

namespace device::tile {

/// Assign a strided sequence of elements to each thread in a tile.
template <typename T>
struct Memory {
  public:
    SGL_DEVICE constexpr Memory(uint32_t tid, uint32_t tsize)
        : tid(tid), tsize(tsize) {}
    /// \brief Create a Memory accessor for a single thread (no cooperation).
    SGL_DEVICE static constexpr Memory thread() { return Memory{0, 1}; }
    /// \brief Create a Memory accessor distributed across warp threads.
    SGL_DEVICE static Memory warp(int warp_threads = kWarpThreads) {
        return Memory{static_cast<uint32_t>(threadIdx.x % warp_threads),
                      static_cast<uint32_t>(warp_threads)};
    }
    /// \brief Create a Memory accessor distributed across all CTA threads.
    SGL_DEVICE static Memory cta(int cta_threads = blockDim.x) {
        return Memory{static_cast<uint32_t>(threadIdx.x),
                      static_cast<uint32_t>(cta_threads)};
    }
    /// Load this thread's element at the given tile offset.
    SGL_DEVICE T load(const void* ptr, int64_t offset = 0) const {
        return static_cast<const T*>(ptr)[tid + offset * tsize];
    }
    /// \brief Store one element to `ptr` at the position assigned to this
    /// thread.
    SGL_DEVICE void store(void* ptr, T val, int64_t offset = 0) const {
        static_cast<T*>(ptr)[tid + offset * tsize] = val;
    }
    /// \brief Check whether this thread's element index is within bounds.
    SGL_DEVICE bool in_bound(int64_t element_count, int64_t offset = 0) const {
        return tid + offset * tsize < element_count;
    }

  private:
    uint32_t tid;
    uint32_t tsize;
};

}  // namespace device::tile

}  // namespace sglang
