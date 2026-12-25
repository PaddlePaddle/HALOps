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
#include <cutlass/array.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "kernel/moe/moe_configs.cuh"
#include "kernel/moe/moe_shared_storage.cuh"
#include "kernel/moe/moe_traits.cuh"

namespace halops::moe {

template <typename Quant>
struct QuantScale;

template <std::uint32_t BlockSize>
struct QuantScale<QuantSpec<QuantMethod::kMXFP8, BlockSize>> {
    using Quant = QuantSpec<QuantMethod::kMXFP8, BlockSize>;
    using ScaleType = typename Quant::ScaleType;
    // The scale a padding token carries.
    static constexpr ScaleType kPadding = 127u;

    // ceil(log2(amax / 448)) + 127, clamped to the UE8M0 exponent range.
    __device__ static __forceinline__ ScaleType encode(float amax) {
        constexpr float kFp8MaxInv = 1.0f / 448.0f;
        // A max near FLT_MIN would invert to +inf and NaN the group.
        const std::uint32_t scaled_bits =
            __float_as_uint(fmaxf(amax, 1e-10f) * kFp8MaxInv);
        const std::uint32_t exp_field = (scaled_bits >> 23) & 0xFFu;
        const std::uint32_t round_up = (scaled_bits & 0x7FFFFFu) != 0u;
        const std::uint32_t biased = exp_field + round_up;
        return static_cast<ScaleType>(biased < 254u ? biased : 254u);
    }

    // The inverse scale that exponent applies to the data.
    __device__ static __forceinline__ float decode(ScaleType scale) {
        return __uint_as_float((254u - static_cast<std::uint32_t>(scale))
                               << 23);
    }
};

template <std::uint32_t BlockSize>
struct QuantScale<QuantSpec<QuantMethod::kBlockwiseFP8, BlockSize>> {
    using Quant = QuantSpec<QuantMethod::kBlockwiseFP8, BlockSize>;
    using ScaleType = typename Quant::ScaleType;
    // The scale a padding token carries.
    static constexpr ScaleType kPadding = 1.0f;

    // The block scale one group's amax maps to.
    __device__ static __forceinline__ ScaleType encode(float amax) {
        constexpr float kFp8Max = 448.0f;
        // A max near FLT_MIN would overflow the inverse scale.
        amax = fmaxf(amax, 1e-10f);
        return amax * (1.0f / kFp8Max);
    }

    // The inverse scale that block scale applies to the data.
    __device__ static __forceinline__ float decode(ScaleType scale) {
        return 1.0f / scale;
    }
};

// Warp-wide max reduction; the result is returned on all lanes.
__device__ static inline float warp_reduce_max_float(float value) {
#if defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM100_ALL) ||     \
                               (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && \
                                __CUDA_ARCH_FAMILY_SPECIFIC__ == 1000))
    float result;
    asm("redux.sync.max.f32 %0, %1, 0xffffffff;" : "=f"(result) : "f"(value));
    return result;
#else
    for (int i = 16; i >= 1; i /= 2) {
        value = fmaxf(__shfl_xor_sync(0xffffffff, value, i, 32), value);
    }
    return value;
#endif
}

// Each lane owns column i * 32 + lane in values[i]. A partial group needs
// an amax from all participating CTAs before it can be quantized.
template <typename Quant, std::uint32_t N>
struct RegisterQuantizer {
    using ElementType = typename Quant::ElementType;
    using ScaleType = typename Quant::ScaleType;
    using Scale = QuantScale<Quant>;

    static_assert(Quant::kMethod == QuantMethod::kBlockwiseFP8 ||
                  Quant::kMethod == QuantMethod::kMXFP8);
    static_assert(Quant::kBlockSize % 32u == 0u,
                  "each scale group must contain whole warps of values");
    static_assert((N % 32u == 0u) &&
                      (N <= Quant::kBlockSize || N % Quant::kBlockSize == 0u),
                  "a partial group must fit within one scale block");

    static constexpr std::uint32_t kValuesPerThread = N / 32u;
    static constexpr std::uint32_t kNumGroups =
        N < Quant::kBlockSize ? 1u : N / Quant::kBlockSize;
    static constexpr std::uint32_t kGroupValuesPerThread =
        kValuesPerThread / kNumGroups;

    using Values = cutlass::Array<float, kValuesPerThread>;
    using QuantizedValues = ElementType[kValuesPerThread];
    using ScaleArray = ScaleType[kNumGroups];

    __device__ static __forceinline__ float get_lane_abs_max(
        const Values& values, std::uint32_t group) {
        const auto begin = group * kGroupValuesPerThread;
        if constexpr (Quant::kMethod == QuantMethod::kMXFP8) {
            static_assert(kGroupValuesPerThread == 1u);
            return fabsf(values[begin]);
        }
        float amax = 0.0f;
#pragma unroll
        for (std::uint32_t i = 0; i < kGroupValuesPerThread; ++i) {
            amax = fmaxf(amax, fabsf(values[begin + i]));
        }
        return amax;
    }

    // All lanes must supply the same amax for the complete group.
    __device__ static __forceinline__ ScaleType
    quantize_from_amax(const Values& values, std::uint32_t group, float amax,
                       QuantizedValues& quantized) {
        const auto scale = Scale::encode(amax);
        const float inv_scale = Scale::decode(scale);
        const auto begin = group * kGroupValuesPerThread;
#pragma unroll
        for (std::uint32_t i = 0; i < kGroupValuesPerThread; ++i) {
            quantized[begin + i] =
                static_cast<ElementType>(values[begin + i] * inv_scale);
        }
        return scale;
    }

    __device__ static __forceinline__ void quantize(const Values& values,
                                                    QuantizedValues& quantized,
                                                    ScaleArray& scales) {
        static_assert(N % Quant::kBlockSize == 0u,
                      "computing a scale requires complete groups");
#pragma unroll
        for (std::uint32_t g = 0; g < kNumGroups; ++g) {
            const float amax =
                warp_reduce_max_float(get_lane_abs_max(values, g));
            scales[g] = quantize_from_amax(values, g, amax, quantized);
        }
    }
};

// Quantize a staged BF16 activation tile into FP8 values and scales.
template <typename Quant, std::size_t TileShapeN, std::size_t TileShapeK>
struct SmemTileQuantizer {
    using Element = DataType::ElementA;
    using ElementQA = DataType::ElementQA;
    using ScaleType = typename Quant::ScaleType;

    // Use eight values per lane only when the warp stays within one row.
    static constexpr std::uint32_t kValuesPerLane =
        Quant::kMethod == QuantMethod::kMXFP8 &&
                TileShapeK % (WarpRole::kThreadsPerWarp * 8u) == 0u
            ? 8u
            : 4u;
    static constexpr std::size_t kValuesPerWarp =
        WarpRole::kThreadsPerWarp * kValuesPerLane;
    static_assert(TileShapeK % kValuesPerWarp == 0u,
                  "a warp must process complete groups within one row");
    static_assert(Quant::kMethod == QuantMethod::kMXFP8 ||
                      Quant::kBlockSize == kValuesPerWarp,
                  "blockwise FP8 requires one scale per warp");
    static constexpr std::uint32_t kGroupLanes =
        Quant::kBlockSize / kValuesPerLane;
    static constexpr std::size_t kSwizzleBoxK = SwizzleBoxK<Element>::value;
    static constexpr std::uint32_t kSfAtomBytes =
        128u * (TileShapeK / Quant::kBlockSize);

    // The staged fp8 tile: [slot][16-B chunk][row][16 bytes].
    using QuantizedTile = ElementQA (*)[TileShapeK / 16u][TileShapeN + 1u][16u];

    std::uint32_t slot;
    std::uint32_t k_tile;
    std::uint32_t row_start;
    std::uint32_t actual_num_rows;

    __host__ __device__ SmemTileQuantizer(std::uint32_t slot_in,
                                          std::uint32_t k_tile_in,
                                          std::uint32_t row_start_in,
                                          std::uint32_t actual_num_rows_in)
        : slot(slot_in),
          k_tile(k_tile_in),
          row_start(row_start_in),
          actual_num_rows(actual_num_rows_in) {}

    __device__ void quantize(std::uint32_t warp_idx, std::uint32_t num_warps,
                             const Element* __restrict__ data,
                             QuantizedTile quantized_data,
                             ScaleType* __restrict__ quantized_scale) const {
        constexpr std::size_t kTasksPerRow = TileShapeK / kValuesPerWarp;
        constexpr std::uint32_t kNumTasks = TileShapeN * kTasksPerRow;
        const auto lane_idx = WarpRole::get_lane_idx();
#pragma unroll 1
        for (std::uint32_t task = warp_idx; task < kNumTasks;
             task += num_warps) {
            const auto row = task / kTasksPerRow;
            const auto k_offset = (task % kTasksPerRow) * kValuesPerWarp;
            const auto k = k_offset + lane_idx * kValuesPerLane;
            if constexpr (kValuesPerLane == 8u) {
                quantize_x8(row, k, data, quantized_data, quantized_scale);
            } else {
                quantize_x4(row, k, data, quantized_data, quantized_scale);
            }
        }
    }

  private:
    // The first lane in each scale group writes the scale.
    __device__ static bool is_leader_thread(std::uint32_t lane) {
        return lane % kGroupLanes == 0u;
    }

    // Reduce four values per lane across eight lanes for MXFP8 or the
    // full warp for blockwise FP8.
    __device__ static float group_amax(float4 v) {
        float amax =
            fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        if constexpr (Quant::kMethod == QuantMethod::kMXFP8) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4, 8));
        } else {
            amax = warp_reduce_max_float(amax);
        }
        return amax;
    }

    __device__ void quantize_x4(std::uint32_t row, std::uint32_t k,
                                const Element* __restrict__ data,
                                QuantizedTile quantized_data,
                                ScaleType* __restrict__ quantized_scale) const {
        static_assert(
            Quant::kMethod == QuantMethod::kMXFP8 || TileShapeN <= 32u,
            "FP8 quantize supports BS<=32");
        const std::uint32_t lane_idx = WarpRole::get_lane_idx();
        const std::uint32_t global_row = row_start + row;
        // Padding rows read the first valid row and are zeroed on store.
        const std::uint32_t src_row = global_row < actual_num_rows ? row : 0u;
        // The box's 16-B chunk index is XOR-ed with the row.
        const std::uint32_t chunk = (k % kSwizzleBoxK) / 8u;
        const Element* const bf16_4 =
            data + (k / kSwizzleBoxK) * (TileShapeN * kSwizzleBoxK) +
            src_row * kSwizzleBoxK + (chunk ^ (src_row % 8u)) * 8u + k % 8u;

        // The fp8 bytes this lane owns, and the scale entry it may record.
        ElementQA* const dest = &quantized_data[slot][k / 16u][row][k % 16u];
        ScaleType* scale;
        if constexpr (Quant::kMethod == QuantMethod::kMXFP8) {
            scale = quantized_scale + slot * kSfAtomBytes +
                    sf_atom_offset(row, k / Quant::kBlockSize);
        } else {
            // Blockwise dequantization indexes scales by global K.
            const auto group = (k_tile * TileShapeK + k) / Quant::kBlockSize;
            scale = quantized_scale + group * TileShapeN + global_row;
        }
        if (global_row >= actual_num_rows) {
            // Zero padded rows before UMMA reads them.
            *reinterpret_cast<std::uint32_t*>(dest) = 0u;
            if (is_leader_thread(lane_idx)) {
                *scale = QuantScale<Quant>::kPadding;
            }
            return;
        }

        const float4 v = load_quantize_pair(bf16_4);
        const ScaleType group_scale = QuantScale<Quant>::encode(group_amax(v));
        const float inv_scale = QuantScale<Quant>::decode(group_scale);

        const float4 q = make_float4(v.x * inv_scale, v.y * inv_scale,
                                     v.z * inv_scale, v.w * inv_scale);
        const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
            make_float2(q.x, q.y), __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
            make_float2(q.z, q.w), __NV_SATFINITE, __NV_E4M3);
        *reinterpret_cast<std::uint32_t*>(dest) =
            static_cast<std::uint32_t>(lo) |
            (static_cast<std::uint32_t>(hi) << 16);
        if (is_leader_thread(lane_idx)) {
            *scale = group_scale;
        }
    }

    __device__ void quantize_x8(std::uint32_t row, std::uint32_t k,
                                const Element* __restrict__ data,
                                QuantizedTile quantized_data,
                                ScaleType* __restrict__ quantized_scale) const {
        static_assert(Quant::kMethod == QuantMethod::kMXFP8);

        const std::uint32_t lane_idx = WarpRole::get_lane_idx();
        const std::uint32_t global_row = row_start + row;
        const std::uint32_t src_row = global_row < actual_num_rows ? row : 0u;
        const std::uint32_t chunk = (k % kSwizzleBoxK) / 8u;
        const Element* const bf16_8 =
            data + (k / kSwizzleBoxK) * (TileShapeN * kSwizzleBoxK) +
            src_row * kSwizzleBoxK + (chunk ^ (src_row % 8u)) * 8u + k % 8u;

        ElementQA* const dest = &quantized_data[slot][k / 16u][row][k % 16u];
        ScaleType* const scale = quantized_scale + slot * kSfAtomBytes +
                                 sf_atom_offset(row, k / Quant::kBlockSize);
        const bool leader = is_leader_thread(lane_idx);
        if (global_row >= actual_num_rows) {
            struct alignas(8) Packed {
                std::uint32_t words[2];
            };
            *reinterpret_cast<Packed*>(dest) = {};
            if (leader) {
                *scale = QuantScale<Quant>::kPadding;
            }
            return;
        }

        float4 fragments[kValuesPerLane / 4u];
        float local_max = 0.0f;
#pragma unroll
        for (std::uint32_t idx = 0; idx < kValuesPerLane / 4u; ++idx) {
            const float4 frag = load_quantize_pair(bf16_8 + 4u * idx);
            fragments[idx] = frag;
            local_max =
                fmaxf(local_max, fmaxf(fmaxf(fabsf(frag.x), fabsf(frag.y)),
                                       fmaxf(fabsf(frag.z), fabsf(frag.w))));
        }
#pragma unroll
        for (std::uint32_t offset = 1u; offset < kGroupLanes; offset *= 2u) {
            local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max,
                                                         offset, kGroupLanes));
        }
        const ScaleType group_scale = QuantScale<Quant>::encode(local_max);
        const float inv_scale = QuantScale<Quant>::decode(group_scale);

        struct alignas(8) Packed {
            std::uint32_t words[kValuesPerLane / 4u];
        };
        Packed packed;
#pragma unroll
        for (std::uint32_t idx = 0; idx < kValuesPerLane / 4u; ++idx) {
            const auto& frag = fragments[idx];
            const auto lo = __nv_cvt_float2_to_fp8x2(
                make_float2(frag.x * inv_scale, frag.y * inv_scale),
                __NV_SATFINITE, __NV_E4M3);
            const auto hi = __nv_cvt_float2_to_fp8x2(
                make_float2(frag.z * inv_scale, frag.w * inv_scale),
                __NV_SATFINITE, __NV_E4M3);
            packed.words[idx] = static_cast<std::uint32_t>(lo) |
                                (static_cast<std::uint32_t>(hi) << 16u);
        }
        *reinterpret_cast<Packed*>(dest) = packed;
        if (leader) {
            *scale = group_scale;
        }
    }

    // Map all NaN bit patterns to zero.
    __device__ static __forceinline__ __nv_bfloat162
    mask_nans_to_zero(__nv_bfloat162 xs) {
        return cutlass::platform::bit_cast<__nv_bfloat162>(
            cutlass::platform::bit_cast<uint32_t>(xs) & __heq2_mask(xs, xs));
    }

    // Load four BF16 values as FP32 and map NaNs to zero.
    __device__ static __forceinline__ float4
    load_quantize_pair(const Element* __restrict__ bf16_4) {
        const __nv_bfloat162 bf_01 =
            mask_nans_to_zero(*reinterpret_cast<const __nv_bfloat162*>(bf16_4));
        const __nv_bfloat162 bf_23 = mask_nans_to_zero(
            *reinterpret_cast<const __nv_bfloat162*>(bf16_4 + 2));
        const float2 f01 = __bfloat1622float2(bf_01);
        const float2 f23 = __bfloat1622float2(bf_23);
        return make_float4(f01.x, f01.y, f23.x, f23.y);
    }
};

}  // namespace halops::moe
