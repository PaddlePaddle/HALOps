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

/// SGLang's flat per-token group quantizer with a raw-pointer host wrapper for
/// PyTorch.
#pragma once

#include <cuda_fp8.h>

#include <algorithm>
#include <cstdint>
#include <sgl_kernel/deepseek_v4/fp8_utils.cuh>
#include <sgl_kernel/math.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

namespace sglang {

namespace detail {

SGL_DEVICE float silu(const float val) {
    // silu(x) = x * sigmoid(x)
#if SGL_ARCH_BLACKWELL_OR_GREATER
    const float half = 0.5f * val;
    return half * (1.0f + __tanhf(half));
#else
    return val * __frcp_rn(1.0f + __expf(-val));
#endif
}

SGL_DEVICE float2 mul2(const float2 a, const float2 b) {
    // Packed fp32x2 multiply: one FMUL2 on SM100+ (nvcc does not auto-vectorize
    // the scalar form). Same round-to-nearest results as two scalar FMULs.
#if SGL_ARCH_BLACKWELL_OR_GREATER
    return __fmul2_rn(a, b);
#else
    return float2{a.x * b.x, a.y * b.y};
#endif
}

template <typename T>
struct WeightTrait {};

template <>
struct WeightTrait<fp8_e4m3_t> {
    using packed2_t = fp8x2_e4m3_t;
    static constexpr float kMaxValue = DTypeTrait<fp8_e4m3_t>::kFloatMax;
    // Clamp NaN and positive infinity to +448 before conversion. SATFINITE maps
    // negative infinity to -448, keeping FP8 NaNs out of downstream GEMMs.
    SGL_DEVICE static packed2_t quant(const float2 v) {
        return packed2_t{float2{fminf(v.x, kMaxValue), fminf(v.y, kMaxValue)}};
    }
};

template <>
struct WeightTrait<int8_t> {
    using packed2_t = char2;
    static constexpr float kMaxValue = 127.0f;
    static constexpr float kMinValue = -128.0f;
    // clamp + float -> int8 cast (truncation), matching the v2 kernel exactly.
    SGL_DEVICE static packed2_t quant(const float2 v) {
        return packed2_t{
            static_cast<int8_t>(fminf(fmaxf(v.x, kMinValue), kMaxValue)),
            static_cast<int8_t>(fminf(fmaxf(v.y, kMinValue), kMaxValue))};
    }
};

template <bool kUe8m0>
using scale_t = std::conditional_t<kUe8m0, uint8_t, float>;

// FP32 strides count elements and UE8M0 strides count bytes. Tail subwarps can
// repeat stores, so duplicate writes must agree.
struct ScaleStoreArgs {
  public:
    void* __restrict__ base;
    uint32_t expert_stride;  // for masked only
    uint32_t token_stride;   // row-major layouts: elements/bytes per token row
    uint32_t group_stride;   // col-major layouts: stride of the group axis
    uint32_t num_groups;

    void check_overflow(uint32_t num_experts, uint32_t num_tokens) const {
        // host_verfication: the scale index will never be out of bound
        const uint64_t expert_bytes =
            static_cast<uint64_t>(expert_stride) * num_experts;
        const uint64_t token_bytes =
            static_cast<uint64_t>(token_stride) * num_tokens;
        const uint64_t group_bytes =
            static_cast<uint64_t>(group_stride) * num_groups;
        const uint64_t total_bytes = expert_bytes + token_bytes + group_bytes;
        CHECK_HOST(std::max({expert_bytes, token_bytes, group_bytes,
                             total_bytes}) <= UINT32_MAX)
            << "Internal Error: ScaleStoreArgs overflow. Something wild must "
               "happened.\n"
            << "More debug info: "               //
            << " expert_bytes=" << expert_bytes  //
            << " token_bytes=" << token_bytes    //
            << " group_bytes=" << group_bytes;
    }

    template <bool kUe8m0, bool kRowMajor, bool kAligned>
    SGL_DEVICE void store(
        const uint32_t expert_idx,  // for non-masked, should be 0
        const uint32_t token_idx, const uint32_t group_idx,
        const scale_t<kUe8m0> scale_inv) const {
        static_assert(kAligned || kUe8m0,
                      "Only ue8m0 scales can be unaligned (pad to 4 bytes)");
        using T = scale_t<kUe8m0>;
        if constexpr (kRowMajor || !kUe8m0) {
            // Row-major scales and column-major FP32 scales use linear
            // indexing.
            const auto token_stride = kRowMajor ? this->token_stride : 1;
            const auto group_stride = kRowMajor ? 1 : this->group_stride;
            const uint64_t offset = expert_idx * expert_stride   // expert
                                    + token_idx * token_stride   // token
                                    + group_idx * group_stride;  // group
            static_cast<T*>(this->base)[offset] = scale_inv;
            if constexpr (!kAligned) this->fill_unaligned(group_idx, offset);
        } else {
            // Column-major UE8M0 stores four groups per int32. The host has
            // already converted word strides to bytes.
            const auto packed_group = group_idx / 4;
            const uint64_t offset = expert_idx * expert_stride  // expert
                                    +
                                    packed_group * group_stride  // packed group
                                    + token_idx * 4 + group_idx % 4;  // token
            static_cast<T*>(this->base)[offset] = scale_inv;
            if constexpr (!kAligned) this->fill_unaligned(group_idx, offset);
        }
    }

  private:
    SGL_DEVICE void fill_unaligned(const uint32_t group_idx,
                                   const uint64_t offset) const {
        // Zero unused bytes in the final scale word so GEMM sees defined
        // padding.
        const auto rem = this->num_groups % 4;
        if (group_idx == this->num_groups - 1) {
            const uint64_t int32_base = offset - (rem - 1);
#pragma unroll
            for (uint32_t b = rem; b < 4; ++b) {
                static_cast<uint8_t*>(this->base)[int32_base + b] = 0;
            }
        }
    }
};

template <typename T2>
struct Vec32B {
  public:
    static_assert(sizeof(T2) == 4, "must be packed fp16/bf16");
    static constexpr uint32_t kVecSize = device::kMaxVecBytes / sizeof(T2);
    static constexpr uint32_t kNumVecs = 32 / device::kMaxVecBytes;
    SGL_DEVICE void load(const void* ptr, const uint32_t lane_id) {
#pragma unroll
        for (uint32_t v = 0; v < kNumVecs; ++v) {
            m_vecs[v].load(ptr, lane_id * kNumVecs + v);
        }
    }
    SGL_DEVICE auto operator[](const uint32_t i) -> T2& {
        return m_vecs[i / kVecSize][i % kVecSize];
    }
    SGL_DEVICE auto operator[](const uint32_t i) const -> T2 {
        return m_vecs[i / kVecSize][i % kVecSize];
    }

  private:
    device::AlignedVector<T2, kVecSize> m_vecs[kNumVecs];
};

// Quantized-tensor accessor: strides fit uint32 (host-verified) so the row
// base costs one widening multiply.
struct TensorArgs {
    void* __restrict__ ptr;
    int64_t expert_stride;  // for masked only
    int64_t token_stride;
    template <typename T>
    SGL_DEVICE T* get(const uint32_t expert_idx,
                      const uint32_t token_idx) const {
        const uint64_t offset = expert_idx * this->expert_stride   // expert
                                + token_idx * this->token_stride;  // token
        return static_cast<T*>(ptr) + offset;
    }
};

}  // namespace detail

struct QuantKernelParams {
    detail::TensorArgs input;
    detail::TensorArgs output;
    detail::ScaleStoreArgs scale;
    uint32_t num_tokens;   // tokens_pad for the masked kernel
    uint32_t hidden_size;  // = num_groups * kGroupSize
};

// PDL is a launch-scheduling knob, not a quant property, so it is a separate
// template parameter of the kernels/launchers rather than part of QuantTrait.
template <typename InputType_, typename QuantType_, uint32_t kGroupSize_,
          bool kUe8m0_, bool kRowMajor_, bool kAligned_, bool kFuseSiluAndMul_>
struct QuantTrait {
    // rename
    using InputType = InputType_;
    using QuantType = QuantType_;
    static constexpr uint32_t kGroupSize = kGroupSize_;
    static constexpr bool kUe8m0 = kUe8m0_;
    static constexpr bool kRowMajor = kRowMajor_;
    static constexpr bool kAligned = kAligned_;
    static constexpr bool kFuseSiluAndMul = kFuseSiluAndMul_;
    static constexpr uint32_t kBlockSize = 256;
    static constexpr uint32_t kVecSize = 32u / 2;
    static constexpr uint32_t kNumLanes = kGroupSize / kVecSize;
    static_assert(sizeof(InputType) == 2 || sizeof(InputType) == 4,
                  "inputs must be 16-bit (bf16/fp16) or fp32");
    static_assert(sizeof(InputType) == 2 || !kFuseSiluAndMul,
                  "fp32 inputs do not implement the fused silu");
    static_assert(16 <= kGroupSize && kGroupSize <= 256,
                  "supported group sizes are 16..256");
    static_assert(kGroupSize % kVecSize == 0 && 1 <= kNumLanes &&
                  kNumLanes <= device::kWarpThreads);
    static_assert(!kUe8m0 || std::is_same_v<QuantType, fp8_e4m3_t>,
                  "ue8m0 scales imply fp8 output");

    SGL_DEVICE static void run(const QuantKernelParams& params,
                               const uint32_t expert_idx,
                               const uint32_t token_idx,
                               const uint32_t group_idx,
                               const uint32_t lane_id) {
        if constexpr (sizeof(InputType) == 4) {
            run_fp32(params, expert_idx, token_idx, group_idx, lane_id);
        } else {
            run_packed16(params, expert_idx, token_idx, group_idx, lane_id);
        }
    }

    SGL_DEVICE static void run_packed16(const QuantKernelParams& params,
                                        const uint32_t expert_idx,
                                        const uint32_t token_idx,
                                        const uint32_t group_idx,
                                        const uint32_t lane_id) {
        using deepseek_v4::fp8::cast_to_ue8m0;
        using deepseek_v4::fp8::inv_scale_ue8m0;
        using namespace device;
        using T = InputType;
        using T2 = packed_t<T>;
        using Q = QuantType;
        using WTrait = detail::WeightTrait<Q>;
        using Q2 = typename WTrait::packed2_t;
        using in_vec_t = detail::Vec32B<T2>;
        using out_vec_t = AlignedVector<Q2, kVecSize / 2>;
        constexpr float kMaxValue = WTrait::kMaxValue;
        constexpr float kMaxValueInv = 1.f / kMaxValue;

        const T* token_in = params.input.get<const T>(expert_idx, token_idx);
        const uint32_t group_offset = group_idx * kGroupSize;

        // PDL wait/trigger is owned by the launching kernel (once around all
        // work), not here -- the masked kernel calls run() in a loop.
        in_vec_t in;
        in.load(token_in + group_offset, lane_id);
        if constexpr (kFuseSiluAndMul) {
            in_vec_t up;
            up.load(token_in + group_offset + params.hidden_size, lane_id);
#pragma unroll
            for (uint32_t i = 0; i < kVecSize / 2; ++i) {
                const auto gate = cast<float2>(in[i]);
                const auto act = cast<T2>(
                    float2{detail::silu(gate.x), detail::silu(gate.y)});
                in[i] = __hmul2(act, up[i]);
            }
        }

        // absmax in the packed 16-bit domain (abs/max of T values are exact in
        // T)
        T2 local_amax2 = math::abs(in[0]);
#pragma unroll
        for (uint32_t i = 1; i < kVecSize / 2; ++i) {
            local_amax2 = math::max(local_amax2, math::abs(in[i]));
        }
        const auto amax2 =
            cast<float2>(warp::reduce_max<kNumLanes>(local_amax2));
        const auto amax = math::max(math::max(amax2.x, amax2.y), 1e-10f);
        const float raw_scale =
            amax * kMaxValueInv;  // the dequant scale the GEMM consumes

        out_vec_t out;
        detail::scale_t<kUe8m0> scale_inv;
        if constexpr (kUe8m0) {
            // ue8m0 scale: pow-2 quant multiplier is exact in float16/bfloat16
            // type
            static_assert(std::is_same_v<Q, fp8_e4m3_t>,
                          "ue8m0 scales imply fp8 quantization");
            const auto exp = cast_to_ue8m0(raw_scale);
            scale_inv = static_cast<uint8_t>(exp);
            const float quant_scale = inv_scale_ue8m0(exp);
            const auto scale2 = cast<T2>(float2{quant_scale, quant_scale});
            // Clamp NaN and positive infinity before the FP8 cast. Finite
            // scaled values already fit in E4M3.
            const auto max_clip = cast<T>(kMaxValue);
            const auto max_clip2 = T2{max_clip, max_clip};
#pragma unroll
            for (uint32_t i = 0; i < kVecSize / 2; ++i) {
                out[i] =
                    static_cast<Q2>(__hmin2(__hmul2(in[i], scale2), max_clip2));
            }
        } else {
            // fp32 scale: multiply in fp32 (hmul2 brings too much precision
            // loss)
            scale_inv = raw_scale;
            const float quant_scale = kMaxValue / amax;
            const float2 quant_scale2 = {quant_scale, quant_scale};
#pragma unroll
            for (uint32_t i = 0; i < kVecSize / 2; ++i) {
                out[i] = WTrait::quant(
                    detail::mul2(cast<float2>(in[i]), quant_scale2));
            }
        }

        out.store(params.output.get<Q>(expert_idx, token_idx) + group_offset,
                  lane_id);
        params.scale.store<kUe8m0, kRowMajor, kAligned>(expert_idx, token_idx,
                                                        group_idx, scale_inv);
    }

    SGL_DEVICE static void run_fp32(const QuantKernelParams& params,
                                    const uint32_t expert_idx,
                                    const uint32_t token_idx,
                                    const uint32_t group_idx,
                                    const uint32_t lane_id) {
        using deepseek_v4::fp8::cast_to_ue8m0;
        using deepseek_v4::fp8::inv_scale_ue8m0;
        using namespace device;
        using Q = QuantType;
        using WTrait = detail::WeightTrait<Q>;
        using Q2 = typename WTrait::packed2_t;
        constexpr uint32_t kSubVec = kMaxVecBytes / sizeof(fp32_t);
        constexpr uint32_t kNumSubVecs = kVecSize / kSubVec;
        using in_vec_t = AlignedVector<fp32_t, kSubVec>;
        using out_vec_t = AlignedVector<Q2, kVecSize / 2>;
        constexpr float kMaxValue = WTrait::kMaxValue;
        constexpr float kMaxValueInv = 1.f / kMaxValue;

        const fp32_t* token_in =
            params.input.get<const fp32_t>(expert_idx, token_idx);
        const uint32_t group_offset = group_idx * kGroupSize;

        in_vec_t in_vecs[kNumSubVecs];
#pragma unroll
        for (uint32_t v = 0; v < kNumSubVecs; ++v) {
            in_vecs[v].load(token_in + group_offset, lane_id * kNumSubVecs + v);
        }
        const auto in = [&](const uint32_t i) {
            return in_vecs[i / kSubVec][i % kSubVec];
        };

        float local_amax = fabsf(in(0));
#pragma unroll
        for (uint32_t i = 1; i < kVecSize; ++i) {
            local_amax = math::max(local_amax, fabsf(in(i)));
        }
        const auto amax =
            math::max(warp::reduce_max<kNumLanes>(local_amax), 1e-10f);
        const float raw_scale = amax * kMaxValueInv;

        out_vec_t out;
        detail::scale_t<kUe8m0> scale_inv;
        float quant_scale;
        if constexpr (kUe8m0) {
            static_assert(std::is_same_v<Q, fp8_e4m3_t>,
                          "ue8m0 scales imply fp8 quantization");
            const auto exp = cast_to_ue8m0(raw_scale);
            scale_inv = static_cast<uint8_t>(exp);
            quant_scale = inv_scale_ue8m0(exp);
        } else {
            scale_inv = raw_scale;
            quant_scale = kMaxValue / amax;
        }
        const float2 quant_scale2 = {quant_scale, quant_scale};
#pragma unroll
        for (uint32_t i = 0; i < kVecSize / 2; ++i) {
            out[i] = WTrait::quant(
                detail::mul2(float2{in(2 * i), in(2 * i + 1)}, quant_scale2));
        }

        out.store(params.output.get<Q>(expert_idx, token_idx) + group_offset,
                  lane_id);
        params.scale.store<kUe8m0, kRowMajor, kAligned>(expert_idx, token_idx,
                                                        group_idx, scale_inv);
    }
};

// Assign one subwarp to each group in the flat grid.
template <typename Trait, bool kUsePDL>
__global__
__launch_bounds__(Trait::kBlockSize) void per_token_group_quant_flat_kernel(
    const __grid_constant__ QuantKernelParams params) {
    using namespace device;
    constexpr uint32_t kNumLanes = Trait::kNumLanes;
    constexpr uint32_t kWorkPerWarp = kWarpThreads / kNumLanes;
    const auto num_groups = params.scale.num_groups;
    const auto global_tid = blockIdx.x * Trait::kBlockSize + threadIdx.x;
    // only exit when the whole warp is invalid
    const auto global_warp_id = global_tid / kWarpThreads;
    const auto total_work = params.num_tokens * num_groups;
    if (global_warp_id * kWorkPerWarp >= total_work) return;
    // the last partial warp duplicates the tail work (identical-byte stores)
    const auto work_id = min(global_tid / kNumLanes, total_work - 1);
    const auto lane_id = threadIdx.x % kNumLanes;
    const auto token_idx = work_id / num_groups;
    const auto group_idx = work_id % num_groups;
    PDLWaitPrimary<kUsePDL>();
    Trait::run(params, 0, token_idx, group_idx, lane_id);
    PDLTriggerSecondary<kUsePDL>();
}

// Accept row-contiguous input and scale strides in units of the caller's buffer
// dtype.
template <typename Trait>
void run_flat(void* input_ptr, void* output_q_ptr, void* output_s_ptr,
              uint32_t num_tokens, uint32_t hidden_size,
              int64_t input_token_stride, int64_t output_token_stride,
              int64_t scale_token_stride, int64_t scale_group_stride,
              cudaStream_t stream, bool use_pdl) {
    using namespace host;
    using T = typename Trait::InputType;
    using Q = typename Trait::QuantType;
    constexpr int64_t kSiluFactor = Trait::kFuseSiluAndMul ? 2 : 1;
    (void)kSiluFactor;  // the caller has already checked the input width

    CHECK_HOST(hidden_size % Trait::kGroupSize == 0);
    const uint32_t num_groups = hidden_size / Trait::kGroupSize;
    // Vector loads require 32-byte alignment for both the first row and the
    // input row stride.
    CHECK_HOST(reinterpret_cast<uintptr_t>(input_ptr) % 32 == 0)
        << "input base pointer must be 32B-aligned for the vectorized loads";
    CHECK_HOST((input_token_stride * static_cast<int64_t>(sizeof(T))) % 32 == 0)
        << "input token stride must keep rows 32B-aligned for the vectorized "
           "loads";
    // Match the packed UE8M0 tail to the group count so padding writes stay
    // inside the row.
    if constexpr (Trait::kUe8m0) {
        CHECK_HOST(Trait::kAligned == (num_groups % 4 == 0));
    }

    auto scale_args = detail::ScaleStoreArgs{
        .base = output_s_ptr,
        .expert_stride = 0,  // flat: no expert axis
        .token_stride = static_cast<uint32_t>(scale_token_stride),
        .group_stride = static_cast<uint32_t>(scale_group_stride),
        .num_groups = num_groups,
    };
    if constexpr (Trait::kRowMajor) {
        CHECK_HOST(scale_args.group_stride == 1);
        if constexpr (Trait::kUe8m0) {
            scale_args.expert_stride *= 4;  // i32 -> u8
            scale_args.token_stride *= 4;   // i32 -> u8
        }
    } else {  // col major
        CHECK_HOST(scale_args.token_stride == 1);
        if constexpr (Trait::kUe8m0) {
            scale_args.expert_stride *= 4;  // i32 -> u8
            scale_args.group_stride *= 4;   // i32 -> u8
            // Match the four-byte token stride used by the device store.
            scale_args.token_stride = 4;
        }
    }
    // The scale store indexes with uint32 strides; guard against overflow.
    scale_args.check_overflow(/*num_experts=*/1, num_tokens);

    const auto params = QuantKernelParams{
        .input =
            {
                .ptr = input_ptr,
                .expert_stride = 0,
                .token_stride = input_token_stride,
            },
        .output =
            {
                .ptr = output_q_ptr,
                .expert_stride = 0,
                .token_stride = output_token_stride,
            },
        .scale = scale_args,
        .num_tokens = num_tokens,
        .hidden_size = hidden_size,
    };
    const int64_t total_threads =
        int64_t{num_tokens} * num_groups * Trait::kNumLanes;
    if (total_threads == 0) return;
    const uint32_t num_blocks = static_cast<uint32_t>(
        host::div_ceil(total_threads, int64_t{Trait::kBlockSize}));
    if (use_pdl) {
        LaunchKernel(num_blocks, Trait::kBlockSize, stream)
            .enable_pdl(true)(per_token_group_quant_flat_kernel<Trait, true>,
                              params);
    } else {
        LaunchKernel(num_blocks, Trait::kBlockSize, stream)(
            per_token_group_quant_flat_kernel<Trait, false>, params);
    }
}

}  // namespace sglang
