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
#include <cutlass/cutlass.h>

#include <cute/config.hpp>
#include <utility>

namespace halops {

inline constexpr int kMatRows = 8;
inline constexpr int kQuad = 4;
inline constexpr int kBankBytes = 32 * sizeof(uint32_t);

CUTE_DEVICE uint32_t bf16x2_max_abs_xorsign(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("max.xorsign.abs.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

CUTE_DEVICE void quad_transpose_4x4(const uint4& in, int lane,
                                    uint32_t (&out)[4]) {
    const bool hi = lane & 2;
    const uint32_t a0 = __shfl_xor_sync(~0u, hi ? in.x : in.z, 2);
    const uint32_t a1 = __shfl_xor_sync(~0u, hi ? in.y : in.w, 2);
    const uint32_t x0 = hi ? a0 : in.x, x1 = hi ? a1 : in.y;
    const uint32_t x2 = hi ? in.z : a0, x3 = hi ? in.w : a1;
    const bool odd = lane & 1;
    const uint32_t b0 = __shfl_xor_sync(~0u, odd ? x0 : x1, 1);
    const uint32_t b1 = __shfl_xor_sync(~0u, odd ? x2 : x3, 1);
    out[0] = odd ? b0 : x0;
    out[1] = odd ? x1 : b0;
    out[2] = odd ? b1 : x2;
    out[3] = odd ? x3 : b1;
}

CUTE_DEVICE float tanh_approx(float x) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x));
    return t;
}

CUTE_DEVICE float2 tanh_approx(float2 x) {
    return make_float2(tanh_approx(x.x), tanh_approx(x.y));
}

CUTE_DEVICE float rcp_approx(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// Without .ftz, unlike rsqrtf under --use_fast_math.
CUTE_DEVICE float rsqrt_approx(float x) {
    float r;
    asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

CUTE_DEVICE float bf16_lo(uint32_t u) { return __uint_as_float(u << 16); }

CUTE_DEVICE float bf16_hi(uint32_t u) {
    return __uint_as_float(u & 0xffff0000u);
}

CUTE_DEVICE uint32_t pack_bf16_rn(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return reinterpret_cast<const uint32_t&>(v);
}

// bf16x2 to (lo, hi) floats in asm, so the compiler cannot share the unpack
// with other conversions of the same word and keeps the packed value live.
CUTE_DEVICE float2 bf16x2_to_float2_opaque(uint32_t u) {
    uint32_t lo, hi;
    asm("shl.b32 %0, %2, 16;\n\tand.b32 %1, %2, 0xffff0000;"
        : "=r"(lo), "=r"(hi)
        : "r"(u));
    return make_float2(__uint_as_float(lo), __uint_as_float(hi));
}

CUTE_DEVICE void bulk_store_wait_all() {
    asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
}

template <class V>
CUTE_DEVICE void st_relaxed_16B(const V& x, void* addr, int64_t vec_offset) {
    static_assert(sizeof(V) == sizeof(uint4));
    const uint4 v = reinterpret_cast<const uint4&>(x);
    addr = static_cast<uint8_t*>(addr) + vec_offset * sizeof(uint4);
    asm volatile("st.relaxed.sys.global.v4.b32 [%4], {%0, %1, %2, %3};"
                 :
                 : "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(addr));
}

template <class V>
CUTE_DEVICE void ld_relaxed_16B(V& x, const void* addr, int64_t vec_offset) {
    static_assert(sizeof(V) == sizeof(uint4));
    addr = static_cast<const uint8_t*>(addr) + vec_offset * sizeof(uint4);
    uint4 v;
    asm volatile("ld.relaxed.sys.global.v4.b32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(addr));
    x = reinterpret_cast<const V&>(v);
}

template <class V>
CUTE_DEVICE void st_relaxed_gpu_16B(const V& x, void* addr,
                                    int64_t vec_offset) {
    static_assert(sizeof(V) == sizeof(uint4));
    const uint4 v = reinterpret_cast<const uint4&>(x);
    addr = static_cast<uint8_t*>(addr) + vec_offset * sizeof(uint4);
    asm volatile("st.relaxed.gpu.global.v4.b32 [%4], {%0, %1, %2, %3};"
                 :
                 : "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(addr)
                 : "memory");
}

template <class V>
CUTE_DEVICE void ld_relaxed_gpu_16B(V& x, const void* addr,
                                    int64_t vec_offset) {
    static_assert(sizeof(V) == sizeof(uint4));
    addr = static_cast<const uint8_t*>(addr) + vec_offset * sizeof(uint4);
    uint4 v;
    asm volatile("ld.relaxed.gpu.global.v4.b32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(addr)
                 : "memory");
    x = reinterpret_cast<const V&>(v);
}

template <class V>
CUTE_DEVICE void ld_global_16B(V& x, const void* addr, int64_t vec_offset) {
    static_assert(sizeof(V) == sizeof(uint4));
    addr = static_cast<const uint8_t*>(addr) + vec_offset * sizeof(uint4);
    uint4 v;
    asm volatile("ld.global.v4.b32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(addr));
    x = reinterpret_cast<const V&>(v);
}

template <class V>
CUTE_DEVICE void st_global_16B(const V& x, void* addr, int64_t vec_offset) {
    static_assert(sizeof(V) == sizeof(uint4));
    const uint4 v = reinterpret_cast<const uint4&>(x);
    addr = static_cast<uint8_t*>(addr) + vec_offset * sizeof(uint4);
    asm volatile("st.global.v4.b32 [%4], {%0, %1, %2, %3};"
                 :
                 : "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(addr));
}

CUTE_DEVICE void st_async_v4(uint32_t dst, const float4& v, uint32_t bar) {
    asm volatile(
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 "
        "[%0], {%1, %2, %3, %4}, [%5];" ::"r"(dst),
        "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar)
        : "memory");
}

CUTE_DEVICE void mbar_wait_cluster(uint32_t bar, uint32_t phase) {
    asm volatile(
        "{\n.reg .pred p;\nWAIT_CL:\n"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], "
        "%1;\n"
        "@!p bra WAIT_CL;\n}\n" ::"r"(bar),
        "r"(phase)
        : "memory");
}

namespace detail {
template <class Op, class Src, int N, size_t... I>
CUTE_DEVICE void copy_to_regs(const Src& src, uint32_t (&r)[N],
                              std::index_sequence<I...>) {
    Op::copy(src, r[I]...);
}
}  // namespace detail

template <class Op, class Src, int N>
CUTE_DEVICE void copy_to_regs(const Src& src, uint32_t (&r)[N]) {
    detail::copy_to_regs<Op>(src, r, std::make_index_sequence<N>{});
}

}  // namespace halops
