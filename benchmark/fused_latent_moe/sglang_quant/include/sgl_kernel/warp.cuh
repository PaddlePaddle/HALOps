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

/// \file warp.cuh
/// \brief Warp-level reduction and cooperative-copy primitives.

#pragma once
#include <cstdint>
#include <sgl_kernel/math.cuh>
#include <sgl_kernel/tile.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <type_traits>

namespace sglang {

namespace device::warp {

/// \brief Full warp active mask.
#ifndef USE_ROCM
static constexpr uint32_t kFullMask = 0xffffffffu;
using mask_t = uint32_t;
#else
static constexpr uint64_t kFullMask = 0xffffffffffffffffULL;
using mask_t = uint64_t;
#endif

/// Reduce values within a warp or subgroup. Supported full-warp operations use
/// a native reduction.
template <ReductionOp OP, uint32_t kNumThreads = kWarpThreads,
          bool kInner = true, typename T>
SGL_DEVICE T reduce(T value, mask_t active_mask = kFullMask) {
    static_assert(kNumThreads >= 1 && kNumThreads <= kWarpThreads);
    static_assert(std::has_single_bit(kNumThreads), "must be pow of 2");
    using Trait = ReductionTrait<OP, T>;

#ifdef SGL_CUDA_ARCH
    // CUDA target only
    constexpr bool kFullReduction = (kNumThreads == kWarpThreads && kInner) ||
                                    (kNumThreads == 1 && !kInner);
    if constexpr (kFullReduction) {
#    if SGL_CUDA_ARCH >= 800
        // 32 bit integer reduction
        if constexpr (std::is_integral_v<T> && sizeof(T) <= 4) {
            if constexpr (OP == ReductionOp::SUM) {
                return __reduce_add_sync(active_mask, value);
            } else if constexpr (OP == ReductionOp::MAX) {
                return __reduce_max_sync(active_mask, value);
            } else if constexpr (OP == ReductionOp::MIN) {
                return __reduce_min_sync(active_mask, value);
            }
        }
#    endif
#    if SGL_CUDA_ARCH >= 1000 && SGL_CUDA_ARCH < 1100
        // 32-bit float reduction
        if constexpr (std::is_same_v<T, float>) {
            if constexpr (OP == ReductionOp::MAX) {
                float result;
                asm("redux.sync.max.f32 %0, %1, %2;"
                    : "=f"(result)
                    : "f"(value), "r"(active_mask));
                return result;
            } else if constexpr (OP == ReductionOp::MIN) {
                float result;
                asm("redux.sync.min.f32 %0, %1, %2;"
                    : "=f"(result)
                    : "f"(value), "r"(active_mask));
                return result;
            }
        }
#    endif
    }
#endif  // redux.sync for CUDA only

    if constexpr (kInner) {
#pragma unroll
        for (uint32_t mask = kNumThreads / 2; mask >= 1; mask >>= 1) {
#ifndef USE_ROCM
            value = Trait::reduce(
                value, __shfl_xor_sync(active_mask, value, mask, 32));
#else
            value = Trait::reduce(value, __shfl_xor(value, mask, kNumThreads));
#endif
        }
    } else {
#pragma unroll
        for (uint32_t mask = kNumThreads; mask <= kWarpThreads / 2;
             mask <<= 1) {
#ifndef USE_ROCM
            value = Trait::reduce(
                value, __shfl_xor_sync(active_mask, value, mask, 32));
#else
            // Inter-group shuffle crosses kNumThreads-sized sub-groups, so the
            // shuffle width must span the whole warp.
            value = Trait::reduce(value, __shfl_xor(value, mask, kWarpThreads));
#endif
        }
    }
    return value;
}

/** \brief Warp-level sum reduction. */
template <uint32_t kNumThreads = kWarpThreads, bool kInner = true, typename T>
SGL_DEVICE T reduce_sum(T value, mask_t active_mask = kFullMask) {
    return reduce<ReductionOp::SUM, kNumThreads, kInner>(value, active_mask);
}

/** \brief Warp-level max reduction. */
template <uint32_t kNumThreads = kWarpThreads, bool kInner = true, typename T>
SGL_DEVICE T reduce_max(T value, mask_t active_mask = kFullMask) {
    return reduce<ReductionOp::MAX, kNumThreads, kInner>(value, active_mask);
}

/** \brief Warp-level min reduction. */
template <uint32_t kNumThreads = kWarpThreads, bool kInner = true, typename T>
SGL_DEVICE T reduce_min(T value, mask_t active_mask = kFullMask) {
    return reduce<ReductionOp::MIN, kNumThreads, kInner>(value, active_mask);
}

/// Copy kBytes cooperatively using the widest vector that divides each lane's
/// share. Both pointers must satisfy that vector's alignment.
template <int64_t kBytes>
SGL_DEVICE void copy_bytes(const void* __restrict__ src,
                           void* __restrict__ dst) {
    constexpr int64_t kAlignment = (kBytes % (16 * kWarpThreads) == 0)  ? 16
                                   : (kBytes % (8 * kWarpThreads) == 0) ? 8
                                   : (kBytes % (4 * kWarpThreads) == 0) ? 4
                                   : (kBytes % 4 == 0)                  ? 4
                                                                        : 0;
    static_assert(kAlignment > 0, "kBytes must be a multiple of 4");

    using vec_t = AlignedStorage<uint32_t, kAlignment / 4>;
    constexpr auto kLoopBytes = sizeof(vec_t) * kWarpThreads;
    constexpr auto kLoopCount = kBytes / kLoopBytes;
    constexpr int64_t kTailVecs =
        (kBytes - kLoopCount * kLoopBytes) / sizeof(vec_t);

    const auto gmem = tile::Memory<vec_t>::warp();

#pragma unroll
    for (int64_t i = 0; i < kLoopCount; ++i) {
        const auto v = gmem.load(src, i);
        gmem.store(dst, v, i);
    }
    if constexpr (kTailVecs > 0) {
        if (gmem.in_bound(kLoopCount * kWarpThreads + kTailVecs, kLoopCount)) {
            const auto v = gmem.load(src, kLoopCount);
            gmem.store(dst, v, kLoopCount);
        }
    }
}

/// Compute an inclusive prefix sum in lane order.
SGL_DEVICE uint32_t inclusive_sum(uint32_t lane_id, uint32_t val) {
    static_assert(kWarpThreads == 32);
#pragma unroll
    for (uint32_t offset = 1; offset < 32; offset *= 2) {
#ifndef USE_ROCM
        uint32_t n = __shfl_up_sync(0xFFFFFFFF, val, offset);
#else
        uint32_t n = __shfl_up_sync(kFullMask, val, offset, kWarpThreads);
#endif
        if (lane_id >= offset) val += n;
    }
    return val;
}

// Elect one issuing lane with PTX to avoid a dependency on CuTe headers.
SGL_DEVICE bool elect_one_lane() {
    uint32_t pred;
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  .reg .b32  r;\n"
        "  elect.sync r|p, 0xFFFFFFFF;\n"
        "  selp.b32 %0, 1, 0, p;\n"
        "}\n"
        : "=r"(pred));
    return pred != 0;
}

}  // namespace device::warp

}  // namespace sglang
