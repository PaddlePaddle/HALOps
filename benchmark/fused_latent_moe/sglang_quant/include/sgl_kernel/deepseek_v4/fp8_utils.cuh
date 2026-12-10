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
#include <sgl_kernel/math.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#ifndef USE_ROCM
#    include <cuda_fp8.h>
#elif defined(__gfx950__) || defined(__gfx1200__) || defined(__gfx1201__)
// Include HIP's FP8 types only on hardware-conversion targets to preserve
// gfx942's software format selection.
#    include <hip/hip_fp8.h>
#    define SGL_ROCM_FP8_HW_CVT 1
#endif

// FP8 and UE8M0 conversions shared by the DeepSeek-V4 kernels.

namespace sglang {

namespace deepseek_v4::fp8 {

// Round a positive scale up to a power of two and return its biased UE8M0
// exponent.
SGL_DEVICE int32_t cast_to_ue8m0(float x) {
    uint32_t u = __float_as_uint(x);
    int32_t exp = int32_t((u >> 23) & 0xFF);
    uint32_t mant = u & 0x7FFFFF;
    return exp + (mant != 0);
}

// 1 / 2^(exp - 127) as fp32. Equivalent to `1.0f / __uint_as_float(exp << 23)`.
SGL_DEVICE float inv_scale_ue8m0(int32_t exp) {
    return __uint_as_float((127 + 127 - exp) << 23);
}

// Clamp to [-FP8_E4M3_MAX, FP8_E4M3_MAX].
// Uses platform-specific max from type.cuh (448 for E4M3FN, 224 for E4M3FNUZ).
SGL_DEVICE float fp8_e4m3_clip(float val) {
    return fmaxf(fminf(val, kFP8E4M3Max), -kFP8E4M3Max);
}

#ifndef USE_ROCM
// Pack two fp32 values into a single fp8x2_e4m3 with clamping.
SGL_DEVICE fp8x2_e4m3_t pack_fp8(float x, float y) {
    return fp8x2_e4m3_t{fp32x2_t{fp8_e4m3_clip(x), fp8_e4m3_clip(y)}};
}
#else
#    ifdef SGL_ROCM_FP8_HW_CVT
// Clamp before the packed OCP conversion on gfx950 and gfx12xx. ROCm 7.2's fast
// path consumes the original operands.
SGL_DEVICE fp8x2_e4m3_t pack_fp8(float x, float y) {
    const fp32x2_t v{fp8_e4m3_clip(x), fp8_e4m3_clip(y)};
    return __hip_cvt_float2_to_fp8x2(v, __HIP_NOSAT, __HIP_E4M3);
}
#    else
// Software float -> FP8 E4M3 conversion for the archs the branch above skips:
// gfx942, plus any target with no native fp8 convert.
SGL_DEVICE uint8_t cvt_float_to_fp8_e4m3(float val) {
    val = fp8_e4m3_clip(val);
    if (val == 0.0f) return 0;

    uint32_t f32 = __float_as_uint(val);
    uint8_t sign = static_cast<uint8_t>((f32 >> 31) << 7);
    int32_t exp32 = static_cast<int32_t>((f32 >> 23) & 0xFF) - 127;
    uint32_t mant23 = f32 & 0x7FFFFF;

#        if HIP_FP8_TYPE_FNUZ
    // E4M3FNUZ: bias=8, max=240, no negative zero, NaN=0x80
    constexpr int32_t kBias = 8;
    constexpr int32_t kMaxExp = 15;
    constexpr int32_t kMinSubnormExp = -10;  // min subnormal exponent
    constexpr int32_t kMinNormExp = -7;      // min normal exponent
    constexpr uint8_t kSaturate = 0x7Fu;     // max normal = 0_1111_111 = 240.0
#        else
    // E4M3FN: bias=7, max=448, NaN=0x7F
    constexpr int32_t kBias = 7;
    constexpr int32_t kMaxExp = 15;
    constexpr int32_t kMinSubnormExp = -9;
    constexpr int32_t kMinNormExp = -6;
    constexpr uint8_t kSaturate = 0x7Eu;  // max normal = 0_1111_110 = 448.0
#        endif

    int32_t exp8;
    uint8_t mant3;

    if (exp32 < kMinSubnormExp) {
#        if HIP_FP8_TYPE_FNUZ
        // Flush underflow to positive zero because E4M3FNUZ reserves 0x80 for
        // NaN.
        return 0;
#        else
        // E4M3FN (gfx950): 0x80 == -0.0, harmless.
        return sign;
#        endif
    } else if (exp32 < kMinNormExp) {
        // Subnormal range
        int32_t shift = -(kBias - 1) - exp32;  // 1..3
        uint32_t subnorm_mant = (0x800000 | mant23) >> (shift + 20);
        uint32_t round_bit = ((0x800000 | mant23) >> (shift + 19)) & 1;
        subnorm_mant += round_bit;
        mant3 = static_cast<uint8_t>(subnorm_mant & 0x07);
        exp8 = 0;
        if (subnorm_mant > 7) {
            exp8 = 1;
            mant3 = 0;
        }
    } else {
        exp8 = exp32 + kBias;
        mant3 = static_cast<uint8_t>(mant23 >> 20);
        uint32_t round_bit = (mant23 >> 19) & 1;
        mant3 += round_bit;
        if (mant3 > 7) {
            mant3 = 0;
            exp8++;
        }
        if (exp8 >= kMaxExp) return sign | kSaturate;
    }
    return sign | (static_cast<uint8_t>(exp8) << 3) | mant3;
}

// Pack two fp32 values into a single fp8x2_e4m3 (uint16_t on HIP).
SGL_DEVICE fp8x2_e4m3_t pack_fp8(float x, float y) {
    uint8_t x8 = cvt_float_to_fp8_e4m3(x);
    uint8_t y8 = cvt_float_to_fp8_e4m3(y);
    return static_cast<uint16_t>(x8) | (static_cast<uint16_t>(y8) << 8);
}
#    endif  // HIP_FP8_TYPE_OCP && !HIP_FP8_TYPE_FNUZ
#endif

}  // namespace deepseek_v4::fp8

}  // namespace sglang
