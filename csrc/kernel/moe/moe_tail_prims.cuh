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
namespace tail {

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
    const uint16_t z = 0x0000u;
    return *reinterpret_cast<const __nv_bfloat16*>(&z);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// The tail's two AllReduces; each has its own slot region.
enum class Reduction : uint32_t {
    kLatent = 0,  // the routed experts' summed latent rows
    kOutput = 1,  // the output rows: fc2 plus the shared expert
};

template <int WORLD, int H, int MAXM>
__device__ __forceinline__ int64_t slot_elems(Reduction reduction, int parity,
                                              int src) {
    return (int64_t((static_cast<int>(reduction) * 2 + parity) * WORLD + src)) *
           MAXM * H;
}

constexpr uint32_t kNegZeroPair =
    0x8000u;  // {-0.0,+0.0}: sum-neutral, non-zero

__device__ __forceinline__ void sanitize(Vec16& v) {
    auto& b = *reinterpret_cast<uint4*>(&v);
    if (b.x == 0) b.x = kNegZeroPair;
    if (b.y == 0) b.y = kNegZeroPair;
    if (b.z == 0) b.z = kNegZeroPair;
    if (b.w == 0) b.w = kNegZeroPair;
}

template <int WORLD, int L, int H, int MAXM, class P>
__device__ __forceinline__ void push_only(const P& p, const Vec16& mine,
                                          Reduction reduction, int parity,
                                          int t, int row_elems, uint32_t vid) {
    const int64_t tok = int64_t(t) * row_elems;
    Vec16 v = mine;
    sanitize(v);
    const int64_t base =
        slot_elems<WORLD, H, MAXM>(reduction, parity, p.tail_rank) + tok;
    if constexpr (WORLD == 1) {
        st_global_16B(v, p.tail_mc_base + base * 2, vid);
    } else {
        st_multimem_16B(v, p.tail_mc_base + base * 2, vid);
    }
}

// A warm-up pass (see TailGroup) reads the slots once and leaves them as
// they are.
template <int WORLD, int L, int H, int MAXM, class P>
__device__ __forceinline__ Vec16 poll_reduce(const P& p, Reduction reduction,
                                             int parity, int t, int row_elems,
                                             uint32_t vid, bool warm_up) {
    const int64_t tok = int64_t(t) * row_elems;
    Vec16 acc[WORLD];
    uint8_t* local = p.tail_uc_base[p.tail_rank];
    do {
        bool has_zero = false;
#pragma unroll
        for (int s = 0; s < WORLD; ++s) {
            const int64_t base =
                slot_elems<WORLD, H, MAXM>(reduction, parity, s) + tok;
            ld_relaxed_16B(acc[s], local + base * 2, vid);
            const auto b = *reinterpret_cast<const uint4*>(&acc[s]);
            has_zero |= (b.x == 0) | (b.y == 0) | (b.z == 0) | (b.w == 0);
        }
        if (!has_zero || warm_up) break;
    } while (true);
    Vec16 zero;
    zero.fill(__nv_bfloat162{get_pos_zero<__nv_bfloat16>(),
                             get_pos_zero<__nv_bfloat16>()});
#pragma unroll
    for (int s = 0; s < WORLD; ++s) {
        const int64_t base =
            slot_elems<WORLD, H, MAXM>(reduction, parity, s) + tok;
        if (!warm_up) st_global_16B(zero, local + base * 2, vid);
    }
    Vec16 r;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 a{0.f, 0.f};
#pragma unroll
        for (int s = 0; s < WORLD; ++s) {
            const auto f = cast<float2>(acc[s][j]);
            a.x += f.x;
            a.y += f.y;
        }
        r[j] = cast<__nv_bfloat162>(a);
    }
    return r;
}

// One-shot push AllReduce; a warm-up pass pushes nothing.
template <int WORLD, int L, int H, int MAXM, class P>
__device__ __forceinline__ Vec16 push_reduce(const P& p, const Vec16& mine,
                                             Reduction reduction, int parity,
                                             int t, int row_elems, uint32_t vid,
                                             bool warm_up) {
    if (!warm_up) {
        push_only<WORLD, L, H, MAXM>(p, mine, reduction, parity, t, row_elems,
                                     vid);
    }
    return poll_reduce<WORLD, L, H, MAXM>(p, reduction, parity, t, row_elems,
                                          vid, warm_up);
}

}  // namespace tail
}  // namespace halops::moe
