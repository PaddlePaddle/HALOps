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

/// Device math wrappers for scalar and packed CUDA types.

#pragma once
#include <sgl_kernel/type.cuh>

namespace sglang {

namespace device::math {

/// \brief Constant: log2(e)
inline constexpr float log2e = 1.44269504088896340736f;
/// \brief Constant: ln(2)
inline constexpr float loge2 = 0.693147180559945309417f;
/// Use the platform's E4M3 bound for scale divisors and clamps.
inline constexpr float FP8_E4M3_MAX = kFP8E4M3Max;
static_assert(log2e * loge2 == 1.0f, "log2e * loge2 must be 1");

/// \brief Returns the larger of `a` and `b`.
template <typename T>
SGL_DEVICE T max(T a, T b) {
    return DTypeTrait<T>::max(a, b);
}

/// \brief Returns the smaller of `a` and `b`.
template <typename T>
SGL_DEVICE T min(T a, T b) {
    return DTypeTrait<T>::min(a, b);
}

/// \brief Returns the absolute value of `a`.
template <typename T>
SGL_DEVICE T abs(T a) {
    return DTypeTrait<T>::abs(a);
}

/// \brief Returns the square root of `a`.
template <typename T>
SGL_DEVICE T sqrt(T a) {
    return DTypeTrait<T>::sqrt(a);
}

/// \brief Returns the reciprocal square root of `a` (i.e. 1 / sqrt(a)).
template <typename T>
SGL_DEVICE T rsqrt(T a) {
    return DTypeTrait<T>::rsqrt(a);
}

/// \brief Returns e^a.
template <typename T>
SGL_DEVICE T exp(T a) {
    return DTypeTrait<T>::exp(a);
}

/// \brief Fast approximate sigmoid for FP32 device code.
SGL_DEVICE float sigmoid_fast(float x) { return 1.0f / (1.0f + __expf(-x)); }

/// \brief Fast approximate SiLU for FP32 device code.
SGL_DEVICE float silu_fast(float x) { return x * sigmoid_fast(x); }

/// Use the linear asymptote above 20 to skip the exponential and avoid
/// overflow.
SGL_DEVICE float softplus_fast(float x) {
    return x > 20.0f ? x : log1pf(__expf(x));
}

/// \brief Returns sin(a).
template <typename T>
SGL_DEVICE T sin(T a) {
    return DTypeTrait<T>::sin(a);
}

/// \brief Returns cos(a).
template <typename T>
SGL_DEVICE T cos(T a) {
    return DTypeTrait<T>::cos(a);
}

// BF16 inputs convert exactly to FP32, so both FMA paths round once.
SGL_DEVICE float fma_f32_bf16(bf16_t a, bf16_t b, float acc) {
#if SGL_ARCH_BLACKWELL_OR_GREATER
    const uint16_t a_bits = __bfloat16_as_ushort(a);
    const uint16_t b_bits = __bfloat16_as_ushort(b);
    float result;
    asm("fma.rn.f32.bf16 %0, %1, %2, %3;"
        : "=f"(result)
        : "h"(a_bits), "h"(b_bits), "f"(acc));
    return result;
#else
    return fmaf(cast<fp32_t>(a), cast<fp32_t>(b), acc);
#endif
}

// bf16 x fp32 -> fp32 fused multiply-add: same one-rounding contract as the
// overload above (the bf16 -> f32 convert is exact).
SGL_DEVICE float fma_f32_bf16(bf16_t a, float b, float acc) {
    return fmaf(cast<fp32_t>(a), b, acc);
}

}  // namespace device::math

}  // namespace sglang
