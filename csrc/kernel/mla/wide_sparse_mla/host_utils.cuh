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

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <optional>

#include "common/cuda_utils.h"
#include "common/pdl.cuh"
#include "kernel/mla/mla_host_utils.h"
#include "kernel/mla/wide_sparse_mla/config.cuh"
#include "kernel/mla/wide_sparse_mla/epilogue.cuh"
#include "kernel/mla/wide_sparse_mla/params.cuh"

namespace halops::mla::wide_sparse {

struct WideSplitWorkspace {
    torch::Tensor holder;
    bf16* o_accum_ptr = nullptr;
    float* lse_accum_ptr = nullptr;
    int64_t slots = 0;
};

inline WideSplitWorkspace allocate_split_workspace(const torch::Tensor& q,
                                                   int64_t slots,
                                                   cudaStream_t stream) {
    WideSplitWorkspace ws{};
    if (slots <= 0) return ws;

    constexpr int64_t kOBytesPerSlot =
        WideMlaDims::kHeads * WideMlaDims::kDimV * sizeof(bf16);
    constexpr int64_t kLseBytesPerSlot = WideMlaDims::kHeads * sizeof(float);
    constexpr int64_t kBytesPerSlot = kOBytesPerSlot + kLseBytesPerSlot;

    const int dev = q.get_device();
    if (stream == nullptr && dev >= 0 && dev < 16) {
        struct DefaultBuf {
            void* ptr = nullptr;
            int64_t cap_slots = 0;
        };
        static std::mutex mu;
        static DefaultBuf cache[16];
        const std::lock_guard<std::mutex> lock(mu);
        if (cache[dev].cap_slots < slots) {
            const int64_t new_cap = std::max<int64_t>(slots, 512);
            if (cache[dev].ptr != nullptr) {
                HALOPS_CUDA_CHECK(cudaStreamSynchronize(nullptr));
                HALOPS_CUDA_CHECK(cudaFree(cache[dev].ptr));
                cache[dev].ptr = nullptr;
                cache[dev].cap_slots = 0;
            }
            HALOPS_CUDA_CHECK(
                cudaMalloc(&cache[dev].ptr, new_cap * kBytesPerSlot));
            cache[dev].cap_slots = new_cap;
        }
        uint8_t* base = static_cast<uint8_t*>(cache[dev].ptr);
        ws.o_accum_ptr = reinterpret_cast<bf16*>(base);
        ws.lse_accum_ptr =
            reinterpret_cast<float*>(base + slots * kOBytesPerSlot);
        ws.slots = slots;
        return ws;
    }

    ws.holder =
        torch::empty({slots * kBytesPerSlot}, q.options().dtype(torch::kByte));
    uint8_t* base = ws.holder.data_ptr<uint8_t>();
    ws.o_accum_ptr = reinterpret_cast<bf16*>(base);
    ws.lse_accum_ptr = reinterpret_cast<float*>(base + slots * kOBytesPerSlot);
    ws.slots = slots;
    return ws;
}

inline int clamp_split_ctas(int64_t num_ctas, int64_t T, int64_t total_blocks) {
    num_ctas = std::clamp<int64_t>(num_ctas, 1, total_blocks);
    if (num_ctas > T) {
        const int64_t max_splits = (num_ctas % T == 0)
                                       ? WideMlaDims::kMaxSplits
                                       : (WideMlaDims::kMaxSplits - 1);
        const int64_t limit = T * max_splits;
        if (num_ctas > limit) {
            num_ctas = std::min<int64_t>(limit, total_blocks);
        }
    }
    return static_cast<int>(num_ctas);
}

inline torch::Tensor validate_common_args(
    const torch::Tensor& q, const torch::Tensor& indices,
    const double softmax_scale,
    const std::optional<torch::Tensor>& topk_lengths,
    const std::optional<torch::Tensor>& attn_sink,
    const std::optional<torch::Tensor>& q_rope,
    const std::optional<torch::Tensor>& out_opt, const int64_t max_ctas) {
    TORCH_CHECK(q.is_cuda(), "q must be a CUDA tensor");
    TORCH_CHECK(q.scalar_type() == torch::kBFloat16, "q must be bfloat16");
    TORCH_CHECK(q.dim() == 3 && q.size(1) == WideMlaDims::kHeads,
                "q must have shape [T, 64, 704] (or [T, 64, 640] with q_rope)");
    if (q_rope.has_value()) {
        TORCH_CHECK(q.size(2) >= WideMlaDims::kDimV,
                    "q last dim must be >= 640 when q_rope is provided");
        TORCH_CHECK(
            q_rope->is_cuda() && q_rope->device() == q.device() &&
                q_rope->scalar_type() == torch::kBFloat16 &&
                q_rope->dim() == 3 && q_rope->size(0) == q.size(0) &&
                q_rope->size(1) == WideMlaDims::kHeads &&
                q_rope->size(2) == WideMlaDims::kDimRope &&
                q_rope->stride(2) == 1 &&
                (reinterpret_cast<uintptr_t>(q_rope->data_ptr()) % 16 == 0) &&
                (q_rope->stride(1) * 2) % 16 == 0 &&
                (q_rope->stride(0) * 2) % 16 == 0,
            "q_rope must be bfloat16 [T, 64, 64] on the same device "
            "with contiguous last dim and 16-byte alignment");
    } else {
        TORCH_CHECK(q.size(2) == WideMlaDims::kDimQk,
                    "q must have shape [T, 64, 704] when q_rope is omitted");
    }
    TORCH_CHECK(q.stride(2) == 1 &&
                    (reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0) &&
                    (q.stride(1) * 2) % 16 == 0 && (q.stride(0) * 2) % 16 == 0,
                "q must have contiguous last dim and 16-byte alignment");
    TORCH_CHECK(std::isfinite(softmax_scale) && softmax_scale > 0.0,
                "softmax_scale must be finite and positive");
    TORCH_CHECK(max_ctas >= 0, "max_ctas must be >= 0");

    const int64_t T = q.size(0);
    TORCH_CHECK(T <= std::numeric_limits<int>::max(), "T exceeds int32 range");
    TORCH_CHECK(indices.is_cuda() && indices.device() == q.device() &&
                    indices.scalar_type() == torch::kInt32 &&
                    indices.is_contiguous() && indices.dim() == 2 &&
                    indices.size(0) == T &&
                    indices.size(1) <= std::numeric_limits<int>::max(),
                "indices must be contiguous int32 [T, K] on the same device");

    if (topk_lengths.has_value()) {
        TORCH_CHECK(topk_lengths->is_cuda() &&
                        topk_lengths->device() == q.device() &&
                        topk_lengths->scalar_type() == torch::kInt32 &&
                        topk_lengths->is_contiguous() &&
                        topk_lengths->dim() == 1 && topk_lengths->size(0) == T,
                    "topk_lengths must be contiguous int32 [T]");
    }
    if (attn_sink.has_value()) {
        TORCH_CHECK(attn_sink->is_cuda() && attn_sink->device() == q.device() &&
                        attn_sink->scalar_type() == torch::kFloat32 &&
                        attn_sink->is_contiguous() && attn_sink->dim() == 1 &&
                        attn_sink->size(0) == WideMlaDims::kHeads,
                    "attn_sink must be contiguous float32 [64]");
    }

    if (out_opt.has_value()) {
        const torch::Tensor& out = *out_opt;
        TORCH_CHECK(out.is_cuda() && out.device() == q.device() &&
                        out.scalar_type() == torch::kBFloat16 &&
                        out.is_contiguous() && out.dim() == 3 &&
                        out.size(0) == T &&
                        out.size(1) == WideMlaDims::kHeads &&
                        out.size(2) == WideMlaDims::kDimV &&
                        (reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0),
                    "out must be contiguous 16-byte aligned bfloat16 [T, 64, "
                    "640]");
        return out;
    }
    return torch::empty({T, WideMlaDims::kHeads, WideMlaDims::kDimV},
                        q.options().dtype(torch::kBFloat16));
}

inline void populate_common_params_and_qo_tma(
    WideMlaBaseParams& params, const torch::Tensor& q,
    const std::optional<torch::Tensor>& q_rope, const torch::Tensor& indices,
    const std::optional<torch::Tensor>& topk_lengths,
    const std::optional<torch::Tensor>& attn_sink, const torch::Tensor& out,
    const WideSplitWorkspace& ws, int64_t num_kv_rows, int blocks_per_tok,
    int num_ctas, int total_blocks, int swizzle_P, double softmax_scale,
    const char* tag_o, const char* tag_o_accum, const char* tag_q_cz,
    const char* tag_q_rope) {
    const int64_t T = q.size(0);
    const int64_t K = indices.size(1);

    params.indices_ptr = indices.data_ptr<int>();
    params.topk_len_ptr =
        topk_lengths.has_value() ? topk_lengths->data_ptr<int>() : nullptr;
    params.sink_ptr =
        attn_sink.has_value() ? attn_sink->data_ptr<float>() : nullptr;
    params.out_ptr = reinterpret_cast<bf16*>(out.data_ptr());
    params.o_accum_ptr = ws.slots > 0 ? ws.o_accum_ptr : nullptr;
    params.lse_accum_ptr = ws.slots > 0 ? ws.lse_accum_ptr : nullptr;
    params.T = static_cast<int>(T);
    params.K = static_cast<int>(K);
    params.num_kv_rows = static_cast<int>(num_kv_rows);
    params.blocks_per_tok = blocks_per_tok;
    params.num_ctas = num_ctas;
    params.total_blocks = total_blocks;
    params.swizzle_P = swizzle_P;
    params.sm_scale = static_cast<float>(softmax_scale);

    params.tmap_o = CreateTmaDesc<3, __nv_bfloat16>(
        tag_o, reinterpret_cast<const __nv_bfloat16*>(params.out_ptr),
        {static_cast<uint64_t>(WideMlaDims::kDimV),
         static_cast<uint64_t>(WideMlaDims::kHeads), static_cast<uint64_t>(T)},
        {static_cast<uint64_t>(WideMlaDims::kDimV * sizeof(bf16)),
         static_cast<uint64_t>(WideMlaDims::kHeads * WideMlaDims::kDimV *
                               sizeof(bf16))},
        {64u, static_cast<uint32_t>(WideMlaDims::kHeads), 1u},
        /*use_swizzle=*/true, CU_TENSOR_MAP_L2_PROMOTION_NONE);

    if (ws.slots > 0) {
        params.tmap_o_accum = CreateTmaDesc<3, __nv_bfloat16>(
            tag_o_accum,
            reinterpret_cast<const __nv_bfloat16*>(params.o_accum_ptr),
            {static_cast<uint64_t>(WideMlaDims::kDimV),
             static_cast<uint64_t>(WideMlaDims::kHeads),
             static_cast<uint64_t>(ws.slots)},
            {static_cast<uint64_t>(WideMlaDims::kDimV * sizeof(bf16)),
             static_cast<uint64_t>(WideMlaDims::kHeads * WideMlaDims::kDimV *
                                   sizeof(bf16))},
            {64u, static_cast<uint32_t>(WideMlaDims::kHeads), 1u},
            /*use_swizzle=*/true, CU_TENSOR_MAP_L2_PROMOTION_NONE);
    }

    const uint64_t q_row_bytes =
        static_cast<uint64_t>(q.stride(1)) * sizeof(bf16);
    const uint64_t q_tok_bytes =
        static_cast<uint64_t>(q.stride(0)) * sizeof(bf16);

    params.tmap_q_cz = CreateTmaDesc<3, __nv_bfloat16>(
        tag_q_cz, reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
        {static_cast<uint64_t>(WideMlaDims::kDimV),
         static_cast<uint64_t>(WideMlaDims::kHeads), static_cast<uint64_t>(T)},
        {q_row_bytes, q_tok_bytes},
        {64u, static_cast<uint32_t>(WideMlaDims::kHeads), 1u},
        /*use_swizzle=*/true, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);

    if (q_rope.has_value()) {
        params.tmap_q_rope = CreateTmaDesc<3, __nv_bfloat16>(
            tag_q_rope,
            reinterpret_cast<const __nv_bfloat16*>(q_rope->data_ptr()),
            {static_cast<uint64_t>(WideMlaDims::kDimRope),
             static_cast<uint64_t>(WideMlaDims::kHeads),
             static_cast<uint64_t>(T)},
            {static_cast<uint64_t>(q_rope->stride(1)) * sizeof(bf16),
             static_cast<uint64_t>(q_rope->stride(0)) * sizeof(bf16)},
            {64u, static_cast<uint32_t>(WideMlaDims::kHeads), 1u},
            /*use_swizzle=*/true, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
    } else {
        params.tmap_q_rope = CreateTmaDesc<3, __nv_bfloat16>(
            tag_q_rope,
            reinterpret_cast<const __nv_bfloat16*>(
                reinterpret_cast<const bf16*>(q.data_ptr()) +
                WideMlaDims::kDimV),
            {static_cast<uint64_t>(WideMlaDims::kDimRope),
             static_cast<uint64_t>(WideMlaDims::kHeads),
             static_cast<uint64_t>(T)},
            {q_row_bytes, q_tok_bytes},
            {64u, static_cast<uint32_t>(WideMlaDims::kHeads), 1u},
            /*use_swizzle=*/true, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
    }
}

// Configures opt-in dynamic SMEM once per (kernel, device) and launches.
template <auto kKernelFn, size_t kSmemBytes, int kNumThreads, class Params>
inline void launch_wide_main_kernel(const Params& params, int num_ctas,
                                    int device, cudaStream_t stream,
                                    bool use_pdl) {
    static std::atomic<uint64_t> mask{0};
    const uint64_t bit =
        (device >= 0 && device < 64) ? (uint64_t{1} << device) : 0;
    if (bit == 0 || (mask.load(std::memory_order_acquire) & bit) == 0) {
        HALOPS_CUDA_CHECK(cudaFuncSetAttribute(
            kKernelFn, cudaFuncAttributeMaxDynamicSharedMemorySize,
            kSmemBytes));
        if (bit != 0) mask.fetch_or(bit, std::memory_order_release);
    }
    HALOPS_CUDA_CHECK(LaunchKernelWithPdl(kKernelFn, dim3(num_ctas, 1, 1),
                                          dim3(kNumThreads, 1, 1), kNoCluster,
                                          kSmemBytes, stream, use_pdl, params));
}

inline void launch_wide_combine_kernel(const WideMlaBaseParams& params,
                                       bool exact_split, cudaStream_t stream,
                                       bool use_pdl) {
    if (exact_split) {
        if (params.T <= 4) {
            HALOPS_CUDA_CHECK(LaunchKernelWithPdl(
                wide_sparse_mla_combine_kernel<1, true>,
                dim3(params.T, WideMlaDims::kHeads, 1), dim3(32, 1, 1),
                kNoCluster, 0, stream, use_pdl, params.o_accum_ptr,
                params.lse_accum_ptr, params.sink_ptr, params.out_ptr, params.T,
                params.blocks_per_tok, params.num_ctas, params.total_blocks,
                params.swizzle_P));
        } else if (params.T <= 24) {
            HALOPS_CUDA_CHECK(LaunchKernelWithPdl(
                wide_sparse_mla_combine_kernel<4, true>,
                dim3(params.T, WideMlaDims::kHeads / 4, 1), dim3(128, 1, 1),
                kNoCluster, 0, stream, use_pdl, params.o_accum_ptr,
                params.lse_accum_ptr, params.sink_ptr, params.out_ptr, params.T,
                params.blocks_per_tok, params.num_ctas, params.total_blocks,
                params.swizzle_P));
        } else {
            HALOPS_CUDA_CHECK(LaunchKernelWithPdl(
                wide_sparse_mla_combine_kernel<8, true>,
                dim3(params.T, WideMlaDims::kHeads / 8, 1), dim3(256, 1, 1),
                kNoCluster, 0, stream, use_pdl, params.o_accum_ptr,
                params.lse_accum_ptr, params.sink_ptr, params.out_ptr, params.T,
                params.blocks_per_tok, params.num_ctas, params.total_blocks,
                params.swizzle_P));
        }
    } else {
        HALOPS_CUDA_CHECK(LaunchKernelWithPdl(
            wide_sparse_mla_combine_kernel<8, false>,
            dim3(params.num_ctas, WideMlaDims::kHeads / 8, 1), dim3(256, 1, 1),
            kNoCluster, 0, stream, use_pdl, params.o_accum_ptr,
            params.lse_accum_ptr, params.sink_ptr, params.out_ptr, params.T,
            params.blocks_per_tok, params.num_ctas, params.total_blocks,
            params.swizzle_P));
    }
}

}  // namespace halops::mla::wide_sparse
