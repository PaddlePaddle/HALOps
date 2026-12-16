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

/// PyTorch binding for SGLang's flat per-token group quantizer.
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include "per_token_group_quant.cuh"

namespace {

struct LaunchArgs {
    void* input;
    void* output_q;
    void* output_s;
    uint32_t num_tokens;
    uint32_t hidden_size;
    int64_t input_token_stride;
    int64_t output_token_stride;
    int64_t scale_token_stride;
    int64_t scale_group_stride;
    cudaStream_t stream;
    bool use_pdl;
};

template <typename InputType, uint32_t kGroupSize, bool kUe8m0, bool kRowMajor,
          bool kAligned, bool kUsePDL>
void run_typed(const LaunchArgs& args) {
    using Trait =
        sglang::QuantTrait<InputType, sglang::fp8_e4m3_t, kGroupSize, kUe8m0,
                           kRowMajor, kAligned, /*kFuseSiluAndMul=*/false>;
    sglang::run_flat<Trait>(args.input, args.output_q, args.output_s,
                            args.num_tokens, args.hidden_size,
                            args.input_token_stride, args.output_token_stride,
                            args.scale_token_stride, args.scale_group_stride,
                            args.stream, args.use_pdl);
}

template <typename InputType, uint32_t kGroupSize, bool kUe8m0, bool kRowMajor,
          bool kUsePDL>
void run_aligned(const LaunchArgs& args, bool aligned) {
    // kAligned only matters for the 4-per-int32 ue8m0 layouts; fp32 scales are
    // always aligned (ScaleStoreArgs::store static_asserts it).
    if constexpr (!kUe8m0) {
        run_typed<InputType, kGroupSize, kUe8m0, kRowMajor, true, kUsePDL>(
            args);
    } else if (aligned) {
        run_typed<InputType, kGroupSize, kUe8m0, kRowMajor, true, kUsePDL>(
            args);
    } else {
        run_typed<InputType, kGroupSize, kUe8m0, kRowMajor, false, kUsePDL>(
            args);
    }
}

template <typename InputType, uint32_t kGroupSize, bool kUe8m0, bool kRowMajor>
void run_pdl(const LaunchArgs& args, bool aligned) {
    if (args.use_pdl) {
        run_aligned<InputType, kGroupSize, kUe8m0, kRowMajor, true>(args,
                                                                    aligned);
    } else {
        run_aligned<InputType, kGroupSize, kUe8m0, kRowMajor, false>(args,
                                                                     aligned);
    }
}

template <typename InputType, uint32_t kGroupSize, bool kUe8m0>
void run_layout(const LaunchArgs& args, bool row_major, bool aligned) {
    if (row_major) {
        run_pdl<InputType, kGroupSize, kUe8m0, true>(args, aligned);
    } else {
        run_pdl<InputType, kGroupSize, kUe8m0, false>(args, aligned);
    }
}

#define FUSED_LATENT_MOE_QUANT_DISPATCH_GROUP_SIZE(InputType, kUe8m0,     \
                                                   row_major, aligned)    \
    switch (group_size) {                                                 \
        case 16:                                                          \
            run_layout<InputType, 16, kUe8m0>(args, row_major, aligned);  \
            break;                                                        \
        case 32:                                                          \
            run_layout<InputType, 32, kUe8m0>(args, row_major, aligned);  \
            break;                                                        \
        case 64:                                                          \
            run_layout<InputType, 64, kUe8m0>(args, row_major, aligned);  \
            break;                                                        \
        case 128:                                                         \
            run_layout<InputType, 128, kUe8m0>(args, row_major, aligned); \
            break;                                                        \
        case 256:                                                         \
            run_layout<InputType, 256, kUe8m0>(args, row_major, aligned); \
            break;                                                        \
        default:                                                          \
            TORCH_CHECK(false, "Unsupported group_size ", group_size);    \
    }

#define FUSED_LATENT_MOE_QUANT_DISPATCH_UE8M0(InputType, row_major, aligned)   \
    if (scale_ue8m0) {                                                         \
        FUSED_LATENT_MOE_QUANT_DISPATCH_GROUP_SIZE(InputType, true, row_major, \
                                                   aligned)                    \
    } else {                                                                   \
        FUSED_LATENT_MOE_QUANT_DISPATCH_GROUP_SIZE(InputType, false,           \
                                                   row_major, aligned)         \
    }

void per_token_group_quant(torch::Tensor input, torch::Tensor output_q,
                           torch::Tensor output_s, int64_t group_size,
                           bool scale_ue8m0, bool use_pdl) {
    TORCH_CHECK(input.is_cuda() && output_q.is_cuda() && output_s.is_cuda(),
                "all tensors must be CUDA");
    TORCH_CHECK(input.dim() >= 2 && input.stride(-1) == 1,
                "input must be row-contiguous");
    TORCH_CHECK(output_q.dim() == input.dim() && output_q.stride(-1) == 1,
                "output_q must be row-contiguous");
    TORCH_CHECK(output_s.dim() == input.dim(),
                "output_s must have one dim per input dim");
    TORCH_CHECK(input.sizes().slice(0, input.dim() - 1) ==
                        output_q.sizes().slice(0, input.dim() - 1) &&
                    output_s.sizes().slice(0, input.dim() - 1) ==
                        input.sizes().slice(0, input.dim() - 1),
                "input / output_q / output_s must agree on the token dims");
    TORCH_CHECK(group_size > 0 && (output_q.size(-1) % group_size) == 0,
                "hidden size must be a multiple of group_size");
    TORCH_CHECK(output_q.size(-1) == input.size(-1),
                "fused silu_and_mul is not migrated (hidden dims must match)");

    const int64_t num_tokens =
        input.numel() / std::max<int64_t>(input.size(-1), 1);
    const uint32_t hidden_size = static_cast<uint32_t>(output_q.size(-1));
    const uint32_t num_groups = hidden_size / static_cast<uint32_t>(group_size);
    const int64_t num_scale_groups = output_s.size(-1);
    TORCH_CHECK(num_scale_groups ==
                    (scale_ue8m0 ? (num_groups + 3) / 4 : int64_t{num_groups}),
                "output_s has ", num_scale_groups, " scale groups, expected ",
                scale_ue8m0 ? (num_groups + 3) / 4 : int64_t{num_groups});
    TORCH_CHECK(output_s.scalar_type() ==
                    (scale_ue8m0 ? torch::kInt32 : torch::kFloat32),
                "ue8m0 scales need an int32-packed output_s, fp32 scales need "
                "a float output_s");
    TORCH_CHECK(num_tokens <= UINT32_MAX && hidden_size <= UINT32_MAX,
                "sizes must fit uint32");

    // Same inference as SGLang's _infer_scale_layout: a transposed scale buffer
    // has token stride 1 and a larger group stride.
    const bool row_major = output_s.stride(-2) >= output_s.stride(-1);
    const bool aligned = num_groups % 4 == 0;

    const LaunchArgs args = {
        .input = input.data_ptr(),
        .output_q = output_q.data_ptr(),
        .output_s = output_s.data_ptr(),
        .num_tokens = static_cast<uint32_t>(num_tokens),
        .hidden_size = hidden_size,
        .input_token_stride = input.stride(-2),
        .output_token_stride = output_q.stride(-2),
        .scale_token_stride = output_s.stride(-2),
        .scale_group_stride = output_s.stride(-1),
        .stream = at::cuda::getCurrentCUDAStream(),
        .use_pdl = use_pdl,
    };

    const auto input_dtype = input.scalar_type();
    const auto output_dtype = output_q.scalar_type();
    TORCH_CHECK(output_dtype == torch::kFloat8_e4m3fn,
                "only fp8_e4m3 output is migrated");

    if (input_dtype == torch::kBFloat16) {
        FUSED_LATENT_MOE_QUANT_DISPATCH_UE8M0(sglang::bf16_t, row_major,
                                              aligned)
    } else if (input_dtype == torch::kFloat16) {
        FUSED_LATENT_MOE_QUANT_DISPATCH_UE8M0(sglang::fp16_t, row_major,
                                              aligned)
    } else if (input_dtype == torch::kFloat32) {
        FUSED_LATENT_MOE_QUANT_DISPATCH_UE8M0(sglang::fp32_t, row_major,
                                              aligned)
    } else {
        TORCH_CHECK(false, "unsupported input dtype ", input_dtype);
    }
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("per_token_group_quant", &per_token_group_quant,
          "Per-token-group quantization (SGLang per_token_group_quant.cuh)",
          pybind11::arg("input"), pybind11::arg("output_q"),
          pybind11::arg("output_s"), pybind11::arg("group_size"),
          pybind11::arg("scale_ue8m0"), pybind11::arg("use_pdl"));
}
