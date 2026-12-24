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
#include "kernel/mla/wide_sparse_mla/decode_fp4_f8mma_kernel.cuh"
#include "kernel/mla/wide_sparse_mla/decode_fp4_kernel.cuh"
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

    TORCH_CHECK(
        kv_cache.is_cuda() && kv_cache.device() == q.device() &&
            kv_cache.scalar_type() == torch::kByte &&
            kv_cache.is_contiguous() && kv_cache.dim() >= 2 &&
            kv_cache.size(-1) == WideMlaDims::kFp8RowBytes &&
            (reinterpret_cast<uintptr_t>(kv_cache.data_ptr()) % 16 == 0),
        "kv_cache must be contiguous uint8 with last dim 656 and "
        "16-byte aligned");
    const int64_t num_pool = kv_cache.numel() / WideMlaDims::kFp8RowBytes;
    TORCH_CHECK(num_pool > 0 && num_pool <= std::numeric_limits<int>::max(),
                "kv_cache row count must be in [1, INT32_MAX]");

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
    const int64_t z_stride_bytes = z_2d.stride(0) * z_2d.element_size();
    const uintptr_t z_ptr_addr = reinterpret_cast<uintptr_t>(z_2d.data_ptr());

    LowrankMode lowrank_mode = LowrankMode::kBf16;
    if (fp8_z) {
        TORCH_CHECK(z_row_elems >= WideMlaDims::kFp8LowrankBytes &&
                        z_ptr_addr % 16 == 0 && z_stride_bytes % 16 == 0,
                    "FP8 lowrank_cache must have >= 132 bytes per row with "
                    "16-byte aligned base pointer and row stride "
                    "(e.g. pad to 144 bytes/row)");
        lowrank_mode = LowrankMode::kFp8;
    } else {
        TORCH_CHECK(lowrank_cache.scalar_type() == torch::kBFloat16 &&
                        z_row_elems == WideMlaDims::kDimLowrank &&
                        z_ptr_addr % 16 == 0 && z_stride_bytes % 16 == 0,
                    "BF16 lowrank_cache must be bfloat16 with last dim 128 and "
                    "16-byte aligned base pointer and row stride");
        lowrank_mode = LowrankMode::kBf16;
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

    const int64_t blocks_per_tok_64 = std::max<int64_t>(
        1, (K + WideMlaDims::kBlockTopk - 1) / WideMlaDims::kBlockTopk);
    TORCH_CHECK(T <= std::numeric_limits<int>::max() / blocks_per_tok_64,
                "T * blocks_per_tok exceeds int32 range");
    const int blocks_per_tok = static_cast<int>(blocks_per_tok_64);
    const int total_blocks = static_cast<int>(T * blocks_per_tok_64);

    int64_t num_ctas_64 = 0;
    if (max_ctas > 0) {
        num_ctas_64 = std::min<int64_t>(max_ctas, total_blocks);
    } else if (T <= num_sms / 2) {
        const int max_sp = (T <= 4) ? 17 : ((T <= 8) ? 14 : 16);
        const int sp = std::max(1, std::min(num_sms / static_cast<int>(T),
                                            std::min(blocks_per_tok, max_sp)));
        const int64_t exact_ctas = T * sp;
        const int max_blk_exact = (blocks_per_tok + sp - 1) / sp;
        const int full_ctas =
            static_cast<int>(std::min<int64_t>(num_sms, total_blocks));
        const int max_blk_full = (total_blocks + full_ctas - 1) / full_ctas;
        if (sp >= 2 && sp <= 3 && max_blk_exact - max_blk_full >= 8) {
            num_ctas_64 = full_ctas;
        } else {
            num_ctas_64 = exact_ctas;
        }
    } else if (T >= 112 && T <= num_sms) {
        const int full_ctas =
            static_cast<int>(std::min<int64_t>(num_sms, total_blocks));
        const int max_blk_full = (total_blocks + full_ctas - 1) / full_ctas;
        if (T < num_sms && blocks_per_tok - max_blk_full >= 16) {
            num_ctas_64 = full_ctas;
        } else {
            num_ctas_64 = T;
        }
    } else {
        const int64_t waves = (T + num_sms - 1) / num_sms;
        const float wave_eff =
            static_cast<float>(T) / static_cast<float>(waves * num_sms);
        if (T >= 1024 && wave_eff >= 0.90f) {
            num_ctas_64 = T;
        } else {
            num_ctas_64 = std::min<int64_t>(num_sms, total_blocks);
        }
    }
    const int num_ctas = clamp_split_ctas(num_ctas_64, T, total_blocks);

    const bool exact_split =
        (num_ctas > T) && (num_ctas % static_cast<int>(T) == 0);
    const bool has_split = (num_ctas > T) || (total_blocks % num_ctas != 0) ||
                           (static_cast<int>(T) % num_ctas != 0);
    const int swizzle_P =
        (l2_swizzle && T > num_ctas && num_ctas <= num_sms) ? num_ctas : 0;
    const bool evict_first = evict_first_opt.value_or(false);

    cudaStream_t stream = GetCurrentCUDAStream(q);
    const int64_t ws_slots = has_split ? static_cast<int64_t>(2) * num_ctas : 0;
    WideSplitWorkspace ws = allocate_split_workspace(q, ws_slots);

    DecodeParams params{};
    populate_common_params_and_qo_tma(
        params, q, q_rope, indices, topk_lengths, attn_sink, out, ws, num_pool,
        blocks_per_tok, num_ctas, total_blocks, swizzle_P, softmax_scale,
        "decode_wide_sparse_mla.o", "decode_wide_sparse_mla.o_accum",
        "decode_wide_sparse_mla.q_cz", "decode_wide_sparse_mla.q_rope");

    params.kv_fp8_ptr = kv_cache.data_ptr<uint8_t>();

    params.tmap_k_raw = CreateTmaDesc<2, uint32_t>(
        "decode_wide_sparse_mla.k_raw",
        reinterpret_cast<const uint32_t*>(params.kv_fp8_ptr),
        {static_cast<uint64_t>(WideMlaDims::kFp8RopeOffset / 4),
         static_cast<uint64_t>(num_pool)},
        {static_cast<uint64_t>(WideMlaDims::kFp8RowBytes)},
        {static_cast<uint32_t>(WideMlaDims::kRawCSmemStride / 4), 1u},
        /*use_swizzle=*/false, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);

    params.tmap_k_rope = CreateTmaDesc<2, __nv_bfloat16>(
        "decode_wide_sparse_mla.k_rope",
        reinterpret_cast<const __nv_bfloat16*>(params.kv_fp8_ptr +
                                               WideMlaDims::kFp8RopeOffset),
        {static_cast<uint64_t>(WideMlaDims::kDimRope),
         static_cast<uint64_t>(num_pool)},
        {static_cast<uint64_t>(WideMlaDims::kFp8RowBytes)}, {64u, 1u},
        /*use_swizzle=*/true, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);

    if (lowrank_mode == LowrankMode::kBf16) {
        params.tmap_z = CreateTmaDesc<2, __nv_bfloat16>(
            "decode_wide_sparse_mla.z",
            reinterpret_cast<const __nv_bfloat16*>(z_2d.data_ptr()),
            {static_cast<uint64_t>(WideMlaDims::kDimLowrank),
             static_cast<uint64_t>(num_pool)},
            {static_cast<uint64_t>(z_2d.stride(0) * sizeof(bf16))}, {64u, 1u},
            /*use_swizzle=*/true, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
    } else {
        params.tmap_z = CreateTmaDesc<2, uint32_t>(
            "decode_wide_sparse_mla.z_raw",
            reinterpret_cast<const uint32_t*>(z_2d.data_ptr()),
            {static_cast<uint64_t>(WideMlaDims::kFp8LowrankBytes / 4),
             static_cast<uint64_t>(num_pool)},
            {static_cast<uint64_t>(z_stride_bytes)},
            {static_cast<uint32_t>(WideMlaDims::kRawZSmemStride / 4), 1u},
            /*use_swizzle=*/false, CU_TENSOR_MAP_L2_PROMOTION_NONE);
    }

    auto dispatch_mode = [&]<LowrankMode kMode>() {
        constexpr size_t kSmemBytes = sizeof(DecodeSharedStorage);
        if (evict_first) {
            launch_wide_main_kernel<decode_wide_sparse_mla_kernel<true, kMode>,
                                    kSmemBytes, DecodeConfig::kNumThreads>(
                params, num_ctas, dev, stream, use_pdl);
        } else {
            launch_wide_main_kernel<decode_wide_sparse_mla_kernel<false, kMode>,
                                    kSmemBytes, DecodeConfig::kNumThreads>(
                params, num_ctas, dev, stream, use_pdl);
        }
    };
    if (lowrank_mode == LowrankMode::kBf16) {
        dispatch_mode.template operator()<LowrankMode::kBf16>();
    } else {
        dispatch_mode.template operator()<LowrankMode::kFp8>();
    }

    if (has_split) {
        launch_wide_combine_kernel(params, exact_split, stream, use_pdl);
    }
    return out;
}

torch::Tensor DecodeWideSparseMlaFp4(
    const torch::Tensor& q, const torch::Tensor& kv_codes,
    const torch::Tensor& kv_s16, const torch::Tensor& kv_ts,
    const torch::Tensor& kv_rope, const torch::Tensor& lowrank_cache,
    const torch::Tensor& indices, const double softmax_scale,
    const std::optional<torch::Tensor>& topk_lengths,
    const std::optional<torch::Tensor>& attn_sink,
    const std::optional<torch::Tensor>& q_rope,
    const std::optional<torch::Tensor>& out_opt, const bool use_pdl,
    const std::optional<bool>& evict_first_opt, const bool l2_swizzle,
    const int64_t max_ctas, const bool fp8_mma) {
    using namespace halops::mla::wide_sparse;

    torch::Tensor out =
        validate_common_args(q, indices, softmax_scale, topk_lengths, attn_sink,
                             q_rope, out_opt, max_ctas);

    TORCH_CHECK(
        kv_codes.is_cuda() && kv_codes.device() == q.device() &&
            kv_codes.scalar_type() == torch::kByte &&
            kv_codes.is_contiguous() && kv_codes.dim() == 2 &&
            kv_codes.size(1) == WideMlaDims::kFp4CodeBytes &&
            (reinterpret_cast<uintptr_t>(kv_codes.data_ptr()) % 16 == 0),
        "kv_codes must be contiguous 16-byte aligned uint8 [N, 256]");
    const int64_t num_pool = kv_codes.size(0);
    TORCH_CHECK(num_pool > 0 && num_pool <= std::numeric_limits<int>::max(),
                "kv_codes row count must be in [1, INT32_MAX]");

    TORCH_CHECK(
        kv_s16.is_cuda() && kv_s16.device() == q.device() &&
            kv_s16.scalar_type() == torch::kByte && kv_s16.is_contiguous() &&
            kv_s16.dim() == 2 && kv_s16.size(0) == num_pool &&
            kv_s16.size(1) == WideMlaDims::kFp4ScaleGroups &&
            (reinterpret_cast<uintptr_t>(kv_s16.data_ptr()) % 16 == 0),
        "kv_s16 must be contiguous 16-byte aligned uint8 [N, 32]");

    TORCH_CHECK(kv_ts.is_cuda() && kv_ts.device() == q.device() &&
                    kv_ts.scalar_type() == torch::kFloat32 &&
                    kv_ts.is_contiguous() && kv_ts.dim() == 1 &&
                    kv_ts.size(0) == num_pool,
                "kv_ts must be contiguous float32 [N]");

    TORCH_CHECK(
        kv_rope.is_cuda() && kv_rope.device() == q.device() &&
            kv_rope.scalar_type() == torch::kByte && kv_rope.is_contiguous() &&
            kv_rope.dim() == 1 &&
            kv_rope.size(0) == num_pool * WideMlaDims::kFp4RopeBytes &&
            (reinterpret_cast<uintptr_t>(kv_rope.data_ptr()) % 16 == 0),
        "kv_rope must be contiguous 16-byte aligned uint8 [36 * N]");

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
                "lowrank_cache row count must match kv_codes row count");
    const torch::Tensor z_2d = lowrank_cache.reshape({num_pool, z_row_elems});
    const int64_t z_stride_bytes = z_2d.stride(0) * z_2d.element_size();
    const uintptr_t z_ptr_addr = reinterpret_cast<uintptr_t>(z_2d.data_ptr());

    Fp4LowrankMode lowrank_mode = Fp4LowrankMode::kBf16;
    if (fp8_z) {
        TORCH_CHECK(z_row_elems >= WideMlaDims::kFp8LowrankBytes &&
                        z_ptr_addr % 4 == 0 && z_stride_bytes % 4 == 0,
                    "FP8 lowrank_cache must have >= 132 bytes per row with "
                    "4-byte aligned base pointer and row stride");
        lowrank_mode =
            (z_ptr_addr % 16 == 0 && z_stride_bytes % 16 == 0 &&
             z_stride_bytes >= WideMlaDims::kRawZRowBytes)
                ? Fp4LowrankMode::kFp8Tma
                : Fp4LowrankMode::kFp8Ldg;
    } else {
        TORCH_CHECK(lowrank_cache.scalar_type() == torch::kBFloat16 &&
                        z_row_elems == WideMlaDims::kDimLowrank &&
                        z_ptr_addr % 16 == 0 && z_stride_bytes % 16 == 0,
                    "BF16 lowrank_cache must be bfloat16 with last dim 128 and "
                    "16-byte aligned base pointer and row stride");
        lowrank_mode = Fp4LowrankMode::kBf16;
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

    const int tile_topk =
        fp8_mma ? WideF8Config::kBlockTopk : WideMlaDims::kBlockTopk;
    const int64_t blocks_per_tok_64 =
        std::max<int64_t>(1, (K + tile_topk - 1) / tile_topk);
    TORCH_CHECK(T <= std::numeric_limits<int>::max() / blocks_per_tok_64,
                "T * blocks_per_tok exceeds int32 range");
    const int blocks_per_tok = static_cast<int>(blocks_per_tok_64);
    const int total_blocks = static_cast<int>(T * blocks_per_tok_64);

    int64_t num_ctas_64 = 0;
    if (max_ctas > 0) {
        num_ctas_64 = std::min<int64_t>(max_ctas, total_blocks);
    } else if (T <= num_sms / 2) {
        const int max_sp = (T <= 4) ? 17 : ((T <= 8) ? 14 : 16);
        const int sp = std::max(1, std::min(num_sms / static_cast<int>(T),
                                            std::min(blocks_per_tok, max_sp)));
        const int64_t exact_ctas = T * sp;
        const int max_blk_exact = (blocks_per_tok + sp - 1) / sp;
        const int full_ctas =
            static_cast<int>(std::min<int64_t>(num_sms, total_blocks));
        const int max_blk_full = (total_blocks + full_ctas - 1) / full_ctas;
        if (sp >= 2 && sp <= 3 && max_blk_exact - max_blk_full >= 8) {
            num_ctas_64 = full_ctas;
        } else {
            num_ctas_64 = exact_ctas;
        }
    } else if (T >= 112 && T <= num_sms) {
        const int full_ctas =
            static_cast<int>(std::min<int64_t>(num_sms, total_blocks));
        const int max_blk_full = (total_blocks + full_ctas - 1) / full_ctas;
        if (T < num_sms && blocks_per_tok - max_blk_full >= 16) {
            num_ctas_64 = full_ctas;
        } else {
            num_ctas_64 = T;
        }
    } else {
        const int64_t waves = (T + num_sms - 1) / num_sms;
        const float wave_eff =
            static_cast<float>(T) / static_cast<float>(waves * num_sms);
        if (T >= 1024 && wave_eff >= 0.90f) {
            num_ctas_64 = T;
        } else {
            num_ctas_64 = std::min<int64_t>(num_sms, total_blocks);
        }
    }
    const int num_ctas = clamp_split_ctas(num_ctas_64, T, total_blocks);

    const bool exact_split =
        (num_ctas > T) && (num_ctas % static_cast<int>(T) == 0);
    const bool has_split = (num_ctas > T) || (total_blocks % num_ctas != 0) ||
                           (static_cast<int>(T) % num_ctas != 0);
    const int swizzle_P =
        (l2_swizzle && T > num_ctas && num_ctas <= num_sms) ? num_ctas : 0;
    const bool evict_first = evict_first_opt.value_or(false);

    cudaStream_t stream = GetCurrentCUDAStream(q);
    const int64_t ws_slots = has_split ? static_cast<int64_t>(2) * num_ctas : 0;
    WideSplitWorkspace ws = allocate_split_workspace(q, ws_slots);

    if (fp8_mma) {
        const int64_t q_rows = T * WideF8Config::kHeads;
        const int64_t q8_bytes = q_rows * WideF8Config::kQ8RowBytes;
        const int64_t q8_aligned = ((q8_bytes + 15) / 16) * 16;
        const int64_t qs_bytes = q_rows * static_cast<int64_t>(sizeof(float));
        torch::Tensor q_ws =
            torch::empty({q8_aligned + qs_bytes},
                         q.options().dtype(torch::kByte));
        uint8_t* q8_ptr = q_ws.data_ptr<uint8_t>();
        float* q_scale_ptr = reinterpret_cast<float*>(q8_ptr + q8_aligned);

        WideQPrequantParams qp{};
        qp.q_ptr = reinterpret_cast<const bf16*>(q.data_ptr());
        qp.q_rope_ptr =
            q_rope.has_value()
                ? reinterpret_cast<const bf16*>(q_rope->data_ptr())
                : nullptr;
        qp.q8_ptr = q8_ptr;
        qp.q_scale_ptr = q_scale_ptr;
        qp.q_stride_t = q.stride(0);
        qp.q_stride_h = q.stride(1);
        qp.qr_stride_t = q_rope.has_value() ? q_rope->stride(0) : 0;
        qp.qr_stride_h = q_rope.has_value() ? q_rope->stride(1) : 0;
        qp.sm_scale_log2 =
            static_cast<float>(softmax_scale) * 1.4426950408889634f;
        qp.T = static_cast<int>(T);

        HALOPS_CUDA_CHECK(LaunchKernelWithPdl(
            wide_q_prequant_kernel,
            dim3(static_cast<uint32_t>(T), WideF8Config::kHeads / 8, 1),
            dim3(256, 1, 1), kNoCluster, 0, stream, use_pdl, qp));

        DecodeFp4F8Params f8_params{};
        f8_params.indices_ptr = indices.data_ptr<int>();
        f8_params.topk_len_ptr =
            topk_lengths.has_value() ? topk_lengths->data_ptr<int>() : nullptr;
        f8_params.sink_ptr =
            attn_sink.has_value() ? attn_sink->data_ptr<float>() : nullptr;
        f8_params.out_ptr = reinterpret_cast<bf16*>(out.data_ptr());
        f8_params.o_accum_ptr = ws.slots > 0 ? ws.o_accum_ptr : nullptr;
        f8_params.lse_accum_ptr = ws.slots > 0 ? ws.lse_accum_ptr : nullptr;
        f8_params.T = static_cast<int>(T);
        f8_params.K = static_cast<int>(K);
        f8_params.num_kv_rows = static_cast<int>(num_pool);
        f8_params.blocks_per_tok = blocks_per_tok;
        f8_params.num_ctas = num_ctas;
        f8_params.total_blocks = total_blocks;
        f8_params.swizzle_P = swizzle_P;
        f8_params.sm_scale = static_cast<float>(softmax_scale);

        f8_params.tmap_o = CreateTmaDesc<3, __nv_bfloat16>(
            "decode_wide_sparse_mla_fp4_f8.o",
            reinterpret_cast<const __nv_bfloat16*>(f8_params.out_ptr),
            {static_cast<uint64_t>(WideMlaDims::kDimV),
             static_cast<uint64_t>(WideMlaDims::kHeads),
             static_cast<uint64_t>(T)},
            {static_cast<uint64_t>(WideMlaDims::kDimV * sizeof(bf16)),
             static_cast<uint64_t>(WideMlaDims::kHeads * WideMlaDims::kDimV *
                                   sizeof(bf16))},
            {64u, static_cast<uint32_t>(WideMlaDims::kHeads), 1u},
            /*use_swizzle=*/true, CU_TENSOR_MAP_L2_PROMOTION_NONE);

        if (ws.slots > 0) {
            f8_params.tmap_o_accum = CreateTmaDesc<3, __nv_bfloat16>(
                "decode_wide_sparse_mla_fp4_f8.o_accum",
                reinterpret_cast<const __nv_bfloat16*>(f8_params.o_accum_ptr),
                {static_cast<uint64_t>(WideMlaDims::kDimV),
                 static_cast<uint64_t>(WideMlaDims::kHeads),
                 static_cast<uint64_t>(ws.slots)},
                {static_cast<uint64_t>(WideMlaDims::kDimV * sizeof(bf16)),
                 static_cast<uint64_t>(WideMlaDims::kHeads *
                                       WideMlaDims::kDimV * sizeof(bf16))},
                {64u, static_cast<uint32_t>(WideMlaDims::kHeads), 1u},
                /*use_swizzle=*/true, CU_TENSOR_MAP_L2_PROMOTION_NONE);
        }

        f8_params.tmap_q_cz = halops::mla::make_tensor_map(
            {static_cast<uint64_t>(WideF8Config::kQ8RowBytes),
             static_cast<uint64_t>(q_rows)},
            {static_cast<uint64_t>(WideF8Config::kQ8RowBytes)},
            {static_cast<uint32_t>(WideF8Config::kTileW),
             static_cast<uint32_t>(WideF8Config::kHeads)},
            q8_ptr, CU_TENSOR_MAP_DATA_TYPE_UINT8, CU_TENSOR_MAP_SWIZZLE_128B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_256B);

        f8_params.tmap_q_rope = halops::mla::make_tensor_map(
            {static_cast<uint64_t>(WideF8Config::kQ8RowBytes),
             static_cast<uint64_t>(q_rows)},
            {static_cast<uint64_t>(WideF8Config::kQ8RowBytes)},
            {static_cast<uint32_t>(WideF8Config::kDimRope),
             static_cast<uint32_t>(WideF8Config::kHeads)},
            q8_ptr, CU_TENSOR_MAP_DATA_TYPE_UINT8, CU_TENSOR_MAP_SWIZZLE_64B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B);

        f8_params.kv_s16_ptr = kv_s16.data_ptr<uint8_t>();
        f8_params.kv_ts_ptr = kv_ts.data_ptr<float>();
        f8_params.kv_rope_codes_ptr = kv_rope.data_ptr<uint8_t>();
        f8_params.kv_rope_scales_ptr =
            f8_params.kv_rope_codes_ptr +
            num_pool * WideMlaDims::kFp4RopeCodeBytes;
        f8_params.z_fp8_ptr =
            (lowrank_mode == Fp4LowrankMode::kFp8Ldg)
                ? reinterpret_cast<const uint8_t*>(z_2d.data_ptr())
                : nullptr;
        f8_params.z_stride_bytes =
            (lowrank_mode == Fp4LowrankMode::kFp8Ldg) ? z_stride_bytes : 0;
        f8_params.q_scale_ptr = q_scale_ptr;

        f8_params.tmap_k_codes = CreateTmaDesc<2, uint32_t>(
            "decode_wide_sparse_mla_fp4_f8.k_codes",
            reinterpret_cast<const uint32_t*>(kv_codes.data_ptr<uint8_t>()),
            {static_cast<uint64_t>(WideMlaDims::kFp4CodeBytes / 4),
             static_cast<uint64_t>(num_pool)},
            {static_cast<uint64_t>(WideMlaDims::kFp4CodeBytes)},
            {static_cast<uint32_t>(WideF8Config::kRawCodeStride / 4), 1u},
            /*use_swizzle=*/false, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);

        f8_params.tmap_k_rope_codes = CreateTmaDesc<2, uint32_t>(
            "decode_wide_sparse_mla_fp4_f8.k_rope_codes",
            reinterpret_cast<const uint32_t*>(f8_params.kv_rope_codes_ptr),
            {static_cast<uint64_t>(WideF8Config::kRopeCodeBytes / 4),
             static_cast<uint64_t>(num_pool)},
            {static_cast<uint64_t>(WideF8Config::kRopeCodeBytes)},
            {static_cast<uint32_t>(WideF8Config::kRopeCodeBytes / 4), 1u},
            /*use_swizzle=*/false, CU_TENSOR_MAP_L2_PROMOTION_NONE);

        if (lowrank_mode == Fp4LowrankMode::kBf16) {
            f8_params.tmap_z = CreateTmaDesc<2, uint32_t>(
                "decode_wide_sparse_mla_fp4_f8.z_bf16",
                reinterpret_cast<const uint32_t*>(z_2d.data_ptr()),
                {static_cast<uint64_t>((WideMlaDims::kDimLowrank * 2) / 4),
                 static_cast<uint64_t>(num_pool)},
                {static_cast<uint64_t>(z_2d.stride(0) * sizeof(bf16))},
                {static_cast<uint32_t>((WideMlaDims::kDimLowrank * 2) / 4), 1u},
                /*use_swizzle=*/false, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
        } else if (lowrank_mode == Fp4LowrankMode::kFp8Tma) {
            f8_params.tmap_z = CreateTmaDesc<2, uint32_t>(
                "decode_wide_sparse_mla_fp4_f8.z_raw",
                reinterpret_cast<const uint32_t*>(z_2d.data_ptr()),
                {static_cast<uint64_t>(WideMlaDims::kFp8LowrankBytes / 4),
                 static_cast<uint64_t>(num_pool)},
                {static_cast<uint64_t>(z_stride_bytes)},
                {static_cast<uint32_t>(WideMlaDims::kRawZRowBytes / 4), 1u},
                /*use_swizzle=*/false, CU_TENSOR_MAP_L2_PROMOTION_NONE);
        }

        auto dispatch_f8 = [&]<Fp4LowrankMode kMode>() {
            constexpr size_t kSmemBytes =
                sizeof(DecodeFp4F8SharedStorage<kMode>);
            if (evict_first) {
                launch_wide_main_kernel<
                    decode_wide_sparse_mla_fp4_f8mma_kernel<true, kMode>,
                    kSmemBytes, WideF8Config::kNumThreads>(
                    f8_params, num_ctas, dev, stream, use_pdl);
            } else {
                launch_wide_main_kernel<
                    decode_wide_sparse_mla_fp4_f8mma_kernel<false, kMode>,
                    kSmemBytes, WideF8Config::kNumThreads>(
                    f8_params, num_ctas, dev, stream, use_pdl);
            }
        };
        if (lowrank_mode == Fp4LowrankMode::kBf16) {
            dispatch_f8.template operator()<Fp4LowrankMode::kBf16>();
        } else if (lowrank_mode == Fp4LowrankMode::kFp8Tma) {
            dispatch_f8.template operator()<Fp4LowrankMode::kFp8Tma>();
        } else {
            dispatch_f8.template operator()<Fp4LowrankMode::kFp8Ldg>();
        }

        if (has_split) {
            launch_wide_combine_kernel(f8_params, exact_split, stream, use_pdl);
        }
        return out;
    }

    DecodeFp4Params params{};
    populate_common_params_and_qo_tma(
        params, q, q_rope, indices, topk_lengths, attn_sink, out, ws, num_pool,
        blocks_per_tok, num_ctas, total_blocks, swizzle_P, softmax_scale,
        "decode_wide_sparse_mla_fp4.o", "decode_wide_sparse_mla_fp4.o_accum",
        "decode_wide_sparse_mla_fp4.q_cz", "decode_wide_sparse_mla_fp4.q_rope");

    params.kv_s16_ptr = kv_s16.data_ptr<uint8_t>();
    params.kv_ts_ptr = kv_ts.data_ptr<float>();
    params.kv_rope_codes_ptr = kv_rope.data_ptr<uint8_t>();
    params.kv_rope_scales_ptr =
        params.kv_rope_codes_ptr + num_pool * WideMlaDims::kFp4RopeCodeBytes;
    params.z_fp8_ptr = (lowrank_mode == Fp4LowrankMode::kFp8Ldg)
                           ? reinterpret_cast<const uint8_t*>(z_2d.data_ptr())
                           : nullptr;
    params.z_stride_bytes =
        (lowrank_mode == Fp4LowrankMode::kFp8Ldg) ? z_stride_bytes : 0;

    params.tmap_k_codes = CreateTmaDesc<2, uint32_t>(
        "decode_wide_sparse_mla_fp4.k_codes",
        reinterpret_cast<const uint32_t*>(kv_codes.data_ptr<uint8_t>()),
        {static_cast<uint64_t>(WideMlaDims::kFp4CodeBytes / 4),
         static_cast<uint64_t>(num_pool)},
        {static_cast<uint64_t>(WideMlaDims::kFp4CodeBytes)},
        {static_cast<uint32_t>(WideMlaDims::kRawFp4CSmemStride / 4), 1u},
        /*use_swizzle=*/false, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);

    if (lowrank_mode == Fp4LowrankMode::kBf16) {
        params.tmap_z = CreateTmaDesc<2, __nv_bfloat16>(
            "decode_wide_sparse_mla_fp4.z",
            reinterpret_cast<const __nv_bfloat16*>(z_2d.data_ptr()),
            {static_cast<uint64_t>(WideMlaDims::kDimLowrank),
             static_cast<uint64_t>(num_pool)},
            {static_cast<uint64_t>(z_2d.stride(0) * sizeof(bf16))}, {64u, 1u},
            /*use_swizzle=*/true, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
    } else if (lowrank_mode == Fp4LowrankMode::kFp8Tma) {
        params.tmap_z = CreateTmaDesc<2, uint32_t>(
            "decode_wide_sparse_mla_fp4.z_raw",
            reinterpret_cast<const uint32_t*>(z_2d.data_ptr()),
            {static_cast<uint64_t>(WideMlaDims::kFp8LowrankBytes / 4),
             static_cast<uint64_t>(num_pool)},
            {static_cast<uint64_t>(z_stride_bytes)},
            {static_cast<uint32_t>(WideMlaDims::kRawZRowBytes / 4), 1u},
            /*use_swizzle=*/false, CU_TENSOR_MAP_L2_PROMOTION_NONE);
    }

    auto dispatch_mode = [&]<Fp4LowrankMode kMode>() {
        constexpr size_t kSmemBytes = sizeof(DecodeFp4SharedStorage);
        if (evict_first) {
            launch_wide_main_kernel<
                decode_wide_sparse_mla_fp4_kernel<true, kMode>, kSmemBytes,
                DecodeConfig::kNumThreads>(params, num_ctas, dev, stream,
                                           use_pdl);
        } else {
            launch_wide_main_kernel<
                decode_wide_sparse_mla_fp4_kernel<false, kMode>, kSmemBytes,
                DecodeConfig::kNumThreads>(params, num_ctas, dev, stream,
                                           use_pdl);
        }
    };
    if (lowrank_mode == Fp4LowrankMode::kBf16) {
        dispatch_mode.template operator()<Fp4LowrankMode::kBf16>();
    } else if (lowrank_mode == Fp4LowrankMode::kFp8Tma) {
        dispatch_mode.template operator()<Fp4LowrankMode::kFp8Tma>();
    } else {
        dispatch_mode.template operator()<Fp4LowrankMode::kFp8Ldg>();
    }

    if (has_split) {
        launch_wide_combine_kernel(params, exact_split, stream, use_pdl);
    }
    return out;
}

}  // namespace halops
