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

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>
#include <optional>

#include "common/cuda_utils.h"
#include "kernel/mla/mla_host_utils.h"
#include "kernel/mla/wide_sparse_mla/decode_kernel.cuh"
#include "kernel/mla/wide_sparse_mla/host_utils.cuh"

namespace halops {

torch::Tensor DecodeWideSparseMla(
    const torch::Tensor& q, const torch::Tensor& kv_cache,
    const torch::Tensor& lowrank_cache, const torch::Tensor& indices,
    const double softmax_scale,
    const std::optional<torch::Tensor>& topk_lengths,
    const std::optional<torch::Tensor>& attn_sink,
    const std::optional<torch::Tensor>& q_rope,
    const std::optional<torch::Tensor>& out_opt, const bool use_pdl,
    const std::optional<bool>& evict_first_opt, const bool l2_swizzle,
    const int64_t max_ctas) {
    using namespace halops::mla::wide_sparse;

    torch::Tensor out =
        validate_common_args(q, indices, softmax_scale, topk_lengths, attn_sink,
                             q_rope, out_opt, max_ctas);

    TORCH_CHECK(kv_cache.is_cuda() && kv_cache.device() == q.device() &&
                    kv_cache.scalar_type() == torch::kByte &&
                    kv_cache.is_contiguous() && kv_cache.dim() >= 2 &&
                    kv_cache.size(-1) == WideMlaDims::kFp8RowBytes,
                "kv_cache must be contiguous uint8 with last dim 656");
    const int64_t num_pool = kv_cache.numel() / WideMlaDims::kFp8RowBytes;
    TORCH_CHECK(num_pool > 0, "kv_cache must have at least 1 row");

    const bool fp8_z = (lowrank_cache.scalar_type() == torch::kByte ||
                        lowrank_cache.scalar_type() == torch::kFloat8_e4m3fn);
    TORCH_CHECK(lowrank_cache.is_cuda() &&
                    lowrank_cache.device() == q.device() &&
                    lowrank_cache.dim() >= 2 && lowrank_cache.stride(-1) == 1,
                "lowrank_cache must be on the same CUDA device with contiguous "
                "last dim");
    const int64_t z_row_elems = lowrank_cache.size(-1);
    const int64_t z_rows =
        lowrank_cache.numel() / std::max<int64_t>(1, z_row_elems);
    TORCH_CHECK(z_rows == num_pool,
                "lowrank_cache row count must match kv_cache row count");
    const torch::Tensor z_2d = lowrank_cache.reshape({num_pool, z_row_elems});
    if (fp8_z) {
        TORCH_CHECK(z_row_elems >= WideMlaDims::kFp8LowrankBytes,
                    "FP8 lowrank_cache must have >= 132 bytes per row");
    } else {
        TORCH_CHECK(lowrank_cache.scalar_type() == torch::kBFloat16 &&
                        z_row_elems == WideMlaDims::kDimLowrank &&
                        (z_2d.stride(0) * 2) % 16 == 0,
                    "BF16 lowrank_cache must be bfloat16 with last dim 128 and "
                    "16-byte aligned row stride");
    }

    const int64_t T = q.size(0);
    const int64_t K = indices.size(1);
    if (T == 0) return out;
    if (K == 0) {
        out.zero_();
        return out;
    }

    CudaDeviceGuard device_guard(q.device());
    const int dev = q.get_device();
    const int num_sms = halops::mla::grid_x();

    const int blocks_per_tok =
        std::max(1, static_cast<int>((K + WideMlaDims::kBlockTopk - 1) /
                                     WideMlaDims::kBlockTopk));
    const int total_blocks = static_cast<int>(T) * blocks_per_tok;

    int num_ctas = 0;
    if (max_ctas > 0) {
        num_ctas = std::min(static_cast<int>(max_ctas), total_blocks);
    } else if (T <= num_sms / 2) {
        const int max_sp = (T <= 4) ? 17 : ((T <= 8) ? 14 : 16);
        const int sp = std::max(1, std::min(num_sms / static_cast<int>(T),
                                            std::min(blocks_per_tok, max_sp)));
        num_ctas = static_cast<int>(T) * sp;
    } else {
        const int waves = (static_cast<int>(T) + num_sms - 1) / num_sms;
        const float wave_eff =
            static_cast<float>(T) / static_cast<float>(waves * num_sms);
        if ((T <= num_sms && T >= 112) || (T >= 1024 && wave_eff >= 0.90f)) {
            num_ctas = static_cast<int>(T);
        } else {
            num_ctas = std::min(num_sms, total_blocks);
        }
    }
    num_ctas = std::max(1, num_ctas);
    if (num_ctas > static_cast<int>(T) * WideMlaDims::kMaxSplits) {
        num_ctas = std::min(static_cast<int>(T) * WideMlaDims::kMaxSplits,
                            total_blocks);
    }

    const bool exact_split =
        (num_ctas > T) && (num_ctas % static_cast<int>(T) == 0);
    const bool has_split = (num_ctas > T) || (total_blocks % num_ctas != 0) ||
                           (static_cast<int>(T) % num_ctas != 0);
    const int swizzle_P =
        (l2_swizzle && T > num_ctas && num_ctas <= num_sms) ? num_ctas : 0;
    const bool evict_first = evict_first_opt.value_or(T <= 128);

    const int64_t ws_slots =
        std::max<int64_t>(2 * std::max(num_sms, num_ctas), 2);
    WideSplitWorkspace& ws = get_split_workspace(q, ws_slots);

    DecodeParams params{};
    populate_common_params_and_qo_tma(
        params, q, q_rope, indices, topk_lengths, attn_sink, out, ws, num_pool,
        blocks_per_tok, num_ctas, total_blocks, swizzle_P, softmax_scale,
        "decode_wide_sparse_mla.o", "decode_wide_sparse_mla.o_accum",
        "decode_wide_sparse_mla.q_cz", "decode_wide_sparse_mla.q_rope");

    params.kv_fp8_ptr = kv_cache.data_ptr<uint8_t>();
    params.z_buf_ptr =
        fp8_z ? nullptr : reinterpret_cast<const bf16*>(z_2d.data_ptr());
    params.z_fp8_ptr =
        fp8_z ? reinterpret_cast<const uint8_t*>(z_2d.data_ptr()) : nullptr;
    params.z_stride_bytes =
        fp8_z ? static_cast<int>(z_2d.stride(0) * z_2d.element_size()) : 0;

    params.tmap_k_raw = CreateTmaDesc<2, uint32_t>(
        "decode_wide_sparse_mla.k_raw",
        reinterpret_cast<const uint32_t*>(params.kv_fp8_ptr),
        {static_cast<uint64_t>(WideMlaDims::kDimC / 4),
         static_cast<uint64_t>(num_pool)},
        {static_cast<uint64_t>(WideMlaDims::kFp8RowBytes)},
        {static_cast<uint32_t>(WideMlaDims::kDimC / 4), 1u},
        /*use_swizzle=*/false, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);

    params.tmap_k_rope = CreateTmaDesc<2, __nv_bfloat16>(
        "decode_wide_sparse_mla.k_rope",
        reinterpret_cast<const __nv_bfloat16*>(params.kv_fp8_ptr +
                                               WideMlaDims::kFp8RopeOffset),
        {static_cast<uint64_t>(WideMlaDims::kDimRope),
         static_cast<uint64_t>(num_pool)},
        {static_cast<uint64_t>(WideMlaDims::kFp8RowBytes)}, {64u, 1u},
        /*use_swizzle=*/true, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);

    if (!fp8_z) {
        params.tmap_z = CreateTmaDesc<2, __nv_bfloat16>(
            "decode_wide_sparse_mla.z",
            reinterpret_cast<const __nv_bfloat16*>(params.z_buf_ptr),
            {static_cast<uint64_t>(WideMlaDims::kDimLowrank),
             static_cast<uint64_t>(num_pool)},
            {static_cast<uint64_t>(z_2d.stride(0) * sizeof(bf16))}, {64u, 1u},
            /*use_swizzle=*/true, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
    }

    cudaStream_t stream = GetCurrentCUDAStream(q);
    constexpr size_t kSmemBytes = sizeof(DecodeSharedStorage);
    if (fp8_z) {
        if (evict_first) {
            launch_wide_main_kernel<decode_wide_sparse_mla_kernel<true, true>,
                                    kSmemBytes, DecodeConfig::kNumThreads>(
                params, num_ctas, dev, stream, use_pdl);
        } else {
            launch_wide_main_kernel<decode_wide_sparse_mla_kernel<false, true>,
                                    kSmemBytes, DecodeConfig::kNumThreads>(
                params, num_ctas, dev, stream, use_pdl);
        }
    } else {
        if (evict_first) {
            launch_wide_main_kernel<decode_wide_sparse_mla_kernel<true, false>,
                                    kSmemBytes, DecodeConfig::kNumThreads>(
                params, num_ctas, dev, stream, use_pdl);
        } else {
            launch_wide_main_kernel<decode_wide_sparse_mla_kernel<false, false>,
                                    kSmemBytes, DecodeConfig::kNumThreads>(
                params, num_ctas, dev, stream, use_pdl);
        }
    }

    if (has_split) {
        launch_wide_combine_kernel(params, exact_split, stream, use_pdl);
    }
    return out;
}

}  // namespace halops
