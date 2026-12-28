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
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

#include "moe_configs.cuh"
#include "ptx_utils.cuh"

namespace halops::moe {

inline constexpr int kVectorBytes = 16;
inline constexpr int kElementsPerVector =
    kVectorBytes / sizeof(DataType::ElementOut);

template <int N>
struct alignas(sizeof(__nv_bfloat162) * N) Vec {
    __nv_bfloat162 d[N];
    __device__ __forceinline__ __nv_bfloat162& operator[](int i) {
        return d[i];
    }
    __device__ __forceinline__ const __nv_bfloat162& operator[](int i) const {
        return d[i];
    }
    __device__ __forceinline__ void fill(const __nv_bfloat162& v) {
#pragma unroll
        for (int i = 0; i < N; ++i) d[i] = v;
    }
};

using Vec16 = Vec<4>;
static_assert(sizeof(Vec16) == kVectorBytes,
              "tail vectors must match the 16B memory operations");

template <typename To, typename From>
__device__ __forceinline__ To cast(const From&);
template <>
__device__ __forceinline__ float2
cast<float2, __nv_bfloat162>(const __nv_bfloat162& v) {
    return __bfloat1622float2(v);
}
template <>
__device__ __forceinline__ __nv_bfloat162
cast<__nv_bfloat162, float2>(const float2& v) {
    return __float22bfloat162_rn(v);
}

// +0.0 of the element type: the "empty slot" value of the Lamport protocol
template <typename T>
__device__ __forceinline__ T get_pos_zero();
template <>
__device__ __forceinline__ __nv_bfloat16 get_pos_zero<__nv_bfloat16>() {
    constexpr uint16_t kZeroBits = 0x0000u;
    return *reinterpret_cast<const __nv_bfloat16*>(&kZeroBits);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ void sanitize(Vec16& v) {
    // {-0.0,+0.0}: sum-neutral, non-zero
    constexpr uint32_t kNegZeroPair = 0x8000u;

    auto& b = *reinterpret_cast<uint4*>(&v);
    if (b.x == 0) b.x = kNegZeroPair;
    if (b.y == 0) b.y = kNegZeroPair;
    if (b.z == 0) b.z = kNegZeroPair;
    if (b.w == 0) b.w = kNegZeroPair;
}

enum class Reduction : uint32_t {
    kLatent = 0,  // the routed experts' summed latent rows
    kOutput = 1,  // the output rows: latent_up plus the shared expert
};

// One-shot push AllReduce.
template <class Geometry>
struct OneShotAllReduce {
  private:
    static constexpr int kTpSize = Geometry::kTpSize;

    // Both regions reserve hidden-width slots, but latent rows are packed.
    __device__ static __forceinline__ int64_t
    row_offset_bytes(Reduction reduction, int parity, int src, int token) {
        const int64_t slot =
            (static_cast<int>(reduction) * 2 + parity) * kTpSize + src;
        const int width = reduction == Reduction::kLatent
                              ? Geometry::kLatentSize
                              : Geometry::kHiddenSize;
        return (slot * Geometry::kMaxTokens * Geometry::kHiddenSize +
                static_cast<int64_t>(token) * width) *
               sizeof(DataType::ElementOut);
    }

  public:
    template <class P>
    __device__ static __forceinline__ void push_only(const P& p, Vec16 v,
                                                     Reduction reduction,
                                                     int parity, int token,
                                                     uint32_t vid) {
        sanitize(v);
        auto* dst = p.tail_mc_base +
                    row_offset_bytes(reduction, parity, p.tail_rank, token);
        st_multimem_16B(v, dst, vid);
    }

    template <class P>
    __device__ static __forceinline__ Vec16 poll_reduce(const P& p,
                                                        Reduction reduction,
                                                        int parity, int token,
                                                        uint32_t vid) {
        Vec16 acc[kTpSize];
        uint8_t* local = p.tail_uc_base[p.tail_rank];
        do {
            bool has_zero = false;
#pragma unroll
            for (int s = 0; s < kTpSize; ++s) {
                const auto offset =
                    row_offset_bytes(reduction, parity, s, token);
                ld_relaxed_16B(acc[s], local + offset, vid);
                const auto b = *reinterpret_cast<const uint4*>(&acc[s]);
                has_zero |= (b.x == 0) | (b.y == 0) | (b.z == 0) | (b.w == 0);
            }
            if (!has_zero) break;
        } while (true);
        Vec16 zero;
        zero.fill(__nv_bfloat162{get_pos_zero<__nv_bfloat16>(),
                                 get_pos_zero<__nv_bfloat16>()});
#pragma unroll
        for (int s = 0; s < kTpSize; ++s) {
            const auto offset = row_offset_bytes(reduction, parity, s, token);
            st_global_16B(zero, local + offset, vid);
        }
        Vec16 r;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 a{0.f, 0.f};
#pragma unroll
            for (int s = 0; s < kTpSize; ++s) {
                const auto f = cast<float2>(acc[s][j]);
                a.x += f.x;
                a.y += f.y;
            }
            r[j] = cast<__nv_bfloat162>(a);
        }
        return r;
    }

    template <class P>
    __device__ static __forceinline__ Vec16 push_reduce(const P& p,
                                                        const Vec16& mine,
                                                        Reduction reduction,
                                                        int parity, int token,
                                                        uint32_t vid) {
        push_only(p, mine, reduction, parity, token, vid);
        return poll_reduce(p, reduction, parity, token, vid);
    }
};

}  // namespace halops::moe
