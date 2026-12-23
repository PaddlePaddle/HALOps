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
#include <limits>
#include <optional>

#include "common/cuda_utils.h"
#include "kernel/mla/mla_host_utils.h"
#include "kernel/mla/wide_sparse_mla/host_utils.cuh"
#include "kernel/mla/wide_sparse_mla/prefill_bn64_kernel.cuh"
#include "kernel/mla/wide_sparse_mla/prefill_kernel.cuh"

namespace halops {

torch::Tensor GatherUnpackLowrank128(
    const torch::Tensor& lowrank_buf,
    const std::optional<torch::Tensor>& row_map) {
    using namespace halops::mla::wide_sparse;

    TORCH_CHECK(lowrank_buf.is_cuda(), "lowrank_buf must be a CUDA tensor");
    TORCH_CHECK(lowrank_buf.dim() >= 2 && lowrank_buf.stride(-1) == 1,
                "lowrank_buf must be >= 2D with contiguous last dim");
    const bool fp8_src = (lowrank_buf.scalar_type() == torch::kByte ||
                          lowrank_buf.scalar_type() == torch::kFloat8_e4m3fn);
    const int64_t row_elems = lowrank_buf.size(-1);
    if (fp8_src) {
        TORCH_CHECK(row_elems >= WideMlaDims::kFp8LowrankBytes,
                    "FP8 lowrank_buf must have >= 132 bytes per row");
    } else {
        TORCH_CHECK(lowrank_buf.scalar_type() == torch::kBFloat16 &&
                        row_elems == WideMlaDims::kDimLowrank,
                    "BF16 lowrank_buf must be bfloat16 with last dim 128");
    }

    const int64_t num_src = lowrank_buf.numel() / row_elems;
    TORCH_CHECK(num_src <= std::numeric_limits<int>::max(),
                "lowrank_buf row count exceeds int32 range");
    const torch::Tensor src_2d = lowrank_buf.reshape({num_src, row_elems});
    const int64_t src_stride_bytes = src_2d.stride(0) * src_2d.element_size();
    const uintptr_t src_ptr_addr =
        reinterpret_cast<uintptr_t>(src_2d.data_ptr());
    const size_t req_align = fp8_src ? 4 : 8;
    TORCH_CHECK(src_ptr_addr % req_align == 0 &&
                    src_stride_bytes % static_cast<int64_t>(req_align) == 0,
                "lowrank_buf base pointer and row stride must be ", req_align,
                "-byte aligned");
    int64_t n = num_src;
    if (row_map.has_value()) {
        TORCH_CHECK(row_map->is_cuda() &&
                        row_map->device() == lowrank_buf.device() &&
                        row_map->scalar_type() == torch::kInt32 &&
                        row_map->is_contiguous(),
                    "row_map must be contiguous int32 on the same device");
        n = row_map->numel();
    }
    TORCH_CHECK(n <= std::numeric_limits<int>::max(),
                "gather_unpack_lowrank_128 output rows exceed int32 range");

    torch::Tensor out =
        torch::empty({n, WideMlaDims::kDimLowrank},
                     lowrank_buf.options().dtype(torch::kBFloat16));
    if (n == 0) return out;

    CudaDeviceGuard device_guard(lowrank_buf.device());
    const int* map_ptr =
        row_map.has_value() ? row_map->data_ptr<int>() : nullptr;
    const uint8_t* src_ptr =
        reinterpret_cast<const uint8_t*>(src_2d.data_ptr());
    const bool vec16 = (src_ptr_addr % 16 == 0) && (src_stride_bytes % 16 == 0);
    cudaStream_t stream = GetCurrentCUDAStream(lowrank_buf);
    if (fp8_src) {
        if (vec16) {
            const int grid = static_cast<int>((n + 31) / 32);
            gather_unpack_lowrank_kernel<true, true><<<grid, 256, 0, stream>>>(
                src_ptr, map_ptr, reinterpret_cast<bf16*>(out.data_ptr()),
                static_cast<int>(n), src_stride_bytes,
                static_cast<int>(num_src));
        } else {
            const int grid = static_cast<int>((n + 7) / 8);
            gather_unpack_lowrank_kernel<true, false><<<grid, 256, 0, stream>>>(
                src_ptr, map_ptr, reinterpret_cast<bf16*>(out.data_ptr()),
                static_cast<int>(n), src_stride_bytes,
                static_cast<int>(num_src));
        }
    } else {
        if (vec16) {
            const int grid = static_cast<int>((n + 15) / 16);
            gather_unpack_lowrank_kernel<false, true><<<grid, 256, 0, stream>>>(
                src_ptr, map_ptr, reinterpret_cast<bf16*>(out.data_ptr()),
                static_cast<int>(n), src_stride_bytes,
                static_cast<int>(num_src));
        } else {
            const int grid = static_cast<int>((n + 7) / 8);
            gather_unpack_lowrank_kernel<false, false>
                <<<grid, 256, 0, stream>>>(
                    src_ptr, map_ptr, reinterpret_cast<bf16*>(out.data_ptr()),
                    static_cast<int>(n), src_stride_bytes,
                    static_cast<int>(num_src));
        }
    }
    HALOPS_CUDA_CHECK(cudaGetLastError());
    return out;
}

torch::Tensor PrefillWideSparseMla(
    const torch::Tensor& q, const torch::Tensor& k_c,
    const torch::Tensor& k_lowrank, const torch::Tensor& k_rope,
    const torch::Tensor& indices, const double softmax_scale,
    const std::optional<torch::Tensor>& topk_lengths,
    const std::optional<torch::Tensor>& attn_sink,
    const std::optional<torch::Tensor>& q_rope,
    const std::optional<torch::Tensor>& out_opt, const bool use_pdl,
    const int64_t max_ctas) {
    using namespace halops::mla::wide_sparse;

    torch::Tensor out =
        validate_common_args(q, indices, softmax_scale, topk_lengths, attn_sink,
                             q_rope, out_opt, max_ctas);

    auto check_kv_mat = [&](const torch::Tensor& t, int64_t cols,
                            const char* name) {
        TORCH_CHECK(t.is_cuda() && t.device() == q.device() &&
                        t.scalar_type() == torch::kBFloat16 && t.dim() == 2 &&
                        t.size(1) == cols && t.stride(1) == 1 &&
                        (reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0) &&
                        (t.stride(0) * 2) % 16 == 0,
                    name, " must be bfloat16 [N_kv, ", cols,
                    "] with contiguous last dim and 16-byte alignment");
    };
    check_kv_mat(k_c, WideMlaDims::kDimC, "k_c");
    check_kv_mat(k_lowrank, WideMlaDims::kDimLowrank, "k_lowrank");
    check_kv_mat(k_rope, WideMlaDims::kDimRope, "k_rope");
    const int64_t num_kv = k_c.size(0);
    TORCH_CHECK(num_kv > 0 && num_kv <= std::numeric_limits<int>::max() &&
                    k_lowrank.size(0) == num_kv && k_rope.size(0) == num_kv,
                "k_c, k_lowrank, and k_rope must have matching N_kv in [1, "
                "INT32_MAX]");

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

    const bool use_bn64 =
        (K >= PrefillBn64Config::kBlockTopk) && (num_kv <= 32768);
    const int block_topk =
        use_bn64 ? PrefillBn64Config::kBlockTopk : WideMlaDims::kBlockTopk;

    const int64_t blocks_per_tok_64 =
        std::max<int64_t>(1, (K + block_topk - 1) / block_topk);
    TORCH_CHECK(T <= std::numeric_limits<int>::max() / blocks_per_tok_64,
                "T * blocks_per_tok exceeds int32 range");
    const int blocks_per_tok = static_cast<int>(blocks_per_tok_64);
    const int total_blocks = static_cast<int>(T * blocks_per_tok_64);

    int64_t num_ctas_64 = 0;
    if (max_ctas > 0) {
        num_ctas_64 = std::min<int64_t>(max_ctas, total_blocks);
    } else if (T <= num_sms / 2) {
        const int max_sp = (T == 1) ? 17 : ((T <= 4) ? 34 : 18);
        const int sp = std::max(1, std::min(num_sms / static_cast<int>(T),
                                            std::min(blocks_per_tok, max_sp)));
        const int64_t exact_ctas = T * sp;
        const int max_blk_exact = (blocks_per_tok + sp - 1) / sp;
        const int full_ctas =
            static_cast<int>(std::min<int64_t>(num_sms, total_blocks));
        const int max_blk_full = (total_blocks + full_ctas - 1) / full_ctas;
        num_ctas_64 =
            ((topk_lengths.has_value() && T >= 8) ||
             (max_blk_exact > max_blk_full &&
              (max_blk_exact - max_blk_full >= 2 || max_blk_exact <= 20)))
                ? full_ctas
                : exact_ctas;
    } else if (T < num_sms) {
        const int full_ctas =
            static_cast<int>(std::min<int64_t>(num_sms, total_blocks));
        const int max_blk_full = (total_blocks + full_ctas - 1) / full_ctas;
        num_ctas_64 =
            (topk_lengths.has_value() || blocks_per_tok - max_blk_full >= 2)
                ? full_ctas
                : T;
    } else {
        num_ctas_64 = std::min<int64_t>(num_sms, total_blocks);
    }
    const int num_ctas = clamp_split_ctas(num_ctas_64, T, total_blocks);

    const bool exact_split =
        (num_ctas > T) && (num_ctas % static_cast<int>(T) == 0);
    const bool has_split = (num_ctas > T) || (total_blocks % num_ctas != 0) ||
                           (static_cast<int>(T) % num_ctas != 0);
    const int swizzle_P = (T > num_ctas && num_ctas <= num_sms) ? num_ctas : 0;

    cudaStream_t stream = GetCurrentCUDAStream(q);
    const int64_t ws_slots = has_split ? static_cast<int64_t>(2) * num_ctas : 0;
    WideSplitWorkspace ws = allocate_split_workspace(q, ws_slots);

    PrefillParams params{};
    populate_common_params_and_qo_tma(
        params, q, q_rope, indices, topk_lengths, attn_sink, out, ws, num_kv,
        blocks_per_tok, num_ctas, total_blocks, swizzle_P, softmax_scale,
        "prefill_wide_sparse_mla.o", "prefill_wide_sparse_mla.o_accum",
        "prefill_wide_sparse_mla.q_cz", "prefill_wide_sparse_mla.q_rope");
    params.k_c_ptr = reinterpret_cast<const bf16*>(k_c.data_ptr());
    params.k_c_row_stride_bytes = k_c.stride(0) * sizeof(bf16);

    struct CachedPrefillKvTmaps {
        int dev = -1;
        const void* kc_ptr = nullptr;
        const void* kz_ptr = nullptr;
        const void* kr_ptr = nullptr;
        int64_t num_kv = 0;
        int64_t kc_s0 = 0;
        int64_t kz_s0 = 0;
        int64_t kr_s0 = 0;
        CUtensorMap k_c{};
        CUtensorMap k_z{};
        CUtensorMap k_rope{};
    };
    static thread_local CachedPrefillKvTmaps pf_ring[4];
    static thread_local int pf_next = 0;
    CachedPrefillKvTmaps* pf_hit = nullptr;
    for (int i = 0; i < 4; ++i) {
        auto& e = pf_ring[i];
        if (e.dev == dev && e.kc_ptr == k_c.data_ptr() &&
            e.kz_ptr == k_lowrank.data_ptr() && e.kr_ptr == k_rope.data_ptr() &&
            e.num_kv == num_kv && e.kc_s0 == k_c.stride(0) &&
            e.kz_s0 == k_lowrank.stride(0) && e.kr_s0 == k_rope.stride(0)) {
            pf_hit = &e;
            break;
        }
    }
    if (pf_hit == nullptr) {
        CachedPrefillKvTmaps tmp{};
        tmp.dev = dev;
        tmp.kc_ptr = k_c.data_ptr();
        tmp.kz_ptr = k_lowrank.data_ptr();
        tmp.kr_ptr = k_rope.data_ptr();
        tmp.num_kv = num_kv;
        tmp.kc_s0 = k_c.stride(0);
        tmp.kz_s0 = k_lowrank.stride(0);
        tmp.kr_s0 = k_rope.stride(0);
        const CUtensorMapL2promotion kv_l2_promo =
            (num_kv <= 32768) ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B
                              : CU_TENSOR_MAP_L2_PROMOTION_L2_128B;
        tmp.k_c = CreateTmaDesc<2, __nv_bfloat16>(
            "prefill_wide_sparse_mla.k_c",
            reinterpret_cast<const __nv_bfloat16*>(k_c.data_ptr()),
            {static_cast<uint64_t>(WideMlaDims::kDimC),
             static_cast<uint64_t>(num_kv)},
            {static_cast<uint64_t>(k_c.stride(0)) * sizeof(bf16)}, {64u, 1u},
            /*use_swizzle=*/true, kv_l2_promo);
        tmp.k_z = CreateTmaDesc<2, __nv_bfloat16>(
            "prefill_wide_sparse_mla.k_lowrank",
            reinterpret_cast<const __nv_bfloat16*>(k_lowrank.data_ptr()),
            {static_cast<uint64_t>(WideMlaDims::kDimLowrank),
             static_cast<uint64_t>(num_kv)},
            {static_cast<uint64_t>(k_lowrank.stride(0)) * sizeof(bf16)},
            {64u, 1u},
            /*use_swizzle=*/true, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
        tmp.k_rope = CreateTmaDesc<2, __nv_bfloat16>(
            "prefill_wide_sparse_mla.k_rope",
            reinterpret_cast<const __nv_bfloat16*>(k_rope.data_ptr()),
            {static_cast<uint64_t>(WideMlaDims::kDimRope),
             static_cast<uint64_t>(num_kv)},
            {static_cast<uint64_t>(k_rope.stride(0)) * sizeof(bf16)}, {64u, 1u},
            /*use_swizzle=*/true, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
        auto& e = pf_ring[pf_next];
        e = tmp;
        pf_next = (pf_next + 1) & 3;
        pf_hit = &e;
    }
    params.tmap_k_c = pf_hit->k_c;
    params.tmap_k_z = pf_hit->k_z;
    params.tmap_k_rope = pf_hit->k_rope;

    if (use_bn64) {
        launch_wide_main_kernel<prefill_bn64_wide_sparse_mla_kernel,
                                sizeof(PrefillBn64SharedStorage),
                                PrefillBn64Config::kNumThreads>(
            params, num_ctas, dev, stream, use_pdl);
    } else {
        launch_wide_main_kernel<prefill_wide_sparse_mla_kernel,
                                sizeof(PrefillSharedStorage),
                                PrefillConfig::kNumThreads>(
            params, num_ctas, dev, stream, use_pdl);
    }

    if (has_split) {
        launch_wide_combine_kernel(params, exact_split, stream, use_pdl);
    }
    return out;
}

}  // namespace halops
