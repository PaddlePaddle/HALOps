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

#include <ATen/MemoryOverlap.h>
#include <torch/extension.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <limits>
#include <vector>

#include "common/cuda_utils.h"
#include "common/pdl.cuh"
#include "kernel/gemm/gemm_utils.h"
#include "kernel/mla/gated_output_proj.cuh"

namespace halops {

namespace {

using namespace gated_proj;

using RegimeC = NonSwapSpec<256, 256, 128, 128, 2, 1, 7, 6, 12, 2, false>;
using RegimeB = NonSwapSpec<256, 128, 64, 128, 2, 1, 9, 8, 16, 1, false>;
using RegimeA_Pair = NonSwapSpec<256, 128, 64, 128, 2, 1, 9, 8, 16, 1, true>;
using RegimeA1_16 = SwapABSpec<16, 5>;
using RegimeA1_32 = SwapABSpec<32, 5>;

void CheckComputeCapability(int device_index) {
    static std::atomic<uint64_t> verified_mask{0};
    const uint64_t bit = device_index >= 0 && device_index < 64
                             ? (uint64_t{1} << device_index)
                             : 0;
    if (bit != 0 &&
        (verified_mask.load(std::memory_order_acquire) & bit) != 0) {
        return;
    }
    int major = 0;
    HALOPS_CUDA_CHECK(cudaDeviceGetAttribute(
        &major, cudaDevAttrComputeCapabilityMajor, device_index));
    TORCH_CHECK(major >= 10,
                "gated_output_proj requires compute capability >= 10.0, got ",
                major, ".x");
    if (bit != 0) verified_mask.fetch_or(bit, std::memory_order_release);
}

void CheckPtr16BAligned(const torch::Tensor& t, const char* name) {
    constexpr uintptr_t kAlign = 16;
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % kAlign == 0,
                "gated_output_proj: ", name,
                " data pointer must be 16-byte aligned");
}

template <class Spec>
void LaunchNonSwap(const torch::Tensor& xq, const torch::Tensor& xsf,
                   const torch::Tensor& wo_a_weight,
                   const torch::Tensor& wo_a_sf, const torch::Tensor& gate,
                   const torch::Tensor& wo_b_weight,
                   const torch::Tensor& wo_b_sf, torch::Tensor& out,
                   const torch::Tensor& olora_fp8,
                   const torch::Tensor& olora_sf, const torch::Tensor& flags,
                   int t, int t_sf, int g, int r, int d, int olora, int h,
                   bool use_pdl, cudaStream_t stream) {
    using TrA = typename Spec::TrA_B;
    using TrB = typename Spec::TrB_B;
    using MLA = typename Spec::MLA;
    using MLB = typename Spec::MLB;

    TORCH_CHECK(d % Spec::BK == 0 && olora % Spec::BK == 0,
                "gated_output_proj: D=", d, " and G*R=", olora,
                " must be multiples of BK=", Spec::BK);
    TORCH_CHECK(r % Spec::BN_a == 0, "gated_output_proj: R=", r,
                " must be a multiple of BN_a=", Spec::BN_a);
    TORCH_CHECK(h % Spec::BN_b == 0, "gated_output_proj: H=", h,
                " must be a multiple of BN_b=", Spec::BN_b);

    const int m_tiles = (t + Spec::BM - 1) / Spec::BM;
    const int tiles_a_per_group = r / Spec::BN_a;
    const int tiles_a_per_m = g * tiles_a_per_group;
    const int flags_per_m =
        (tiles_a_per_m + Spec::kTilesAPerFlag - 1) / Spec::kTilesAPerFlag;
    const int tiles_b_per_m = h / Spec::BN_b;
    const int num_tiles_a = m_tiles * tiles_a_per_m;
    const int num_tiles_b = m_tiles * tiles_b_per_m;
    const int num_flags = m_tiles * flags_per_m;
    TORCH_CHECK(tiles_a_per_group % Spec::ClusterN == 0 &&
                    tiles_b_per_m % Spec::ClusterN == 0,
                "gated_output_proj: tiles per group/row must divide ClusterN");
    TORCH_CHECK(num_flags <= kMaxFlags && num_flags <= flags.numel(),
                "gated_output_proj: required flags ", num_flags,
                " exceeds flags capacity ", flags.numel());

    constexpr int kTileSfN_a = cute::size<1>(typename TrA::TileShape_SF{});
    const int r_sfb = TrA::IsCtaN64
                          ? cutlass::ceil_div(r, kTileSfN_a) * kTileSfN_a
                          : cutlass::ceil_div(r, Spec::BN_a) * kTileSfN_a;
    auto layout_a_a =
        cute::make_layout(cute::make_shape(t, d, g),
                          cute::make_stride(d, cute::Int<1>{}, t_sf * d));
    auto layout_b_a = cute::make_layout(
        cute::make_shape(r, d, g), cute::make_stride(d, cute::Int<1>{}, r * d));
    auto layout_sfa_a = TrA::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(
        cute::make_shape(t_sf, r_sfb, d, g));
    auto layout_sfb_a = TrA::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(
        cute::make_shape(t_sf, r_sfb, d, g));
    auto wo_a_params = MLA::to_underlying_arguments(
        {static_cast<const cutlass::float_e4m3_t*>(xq.data_ptr()),
         static_cast<const cutlass::float_e4m3_t*>(wo_a_weight.data_ptr()),
         static_cast<const cutlass::float_ue8m0_t*>(xsf.data_ptr()),
         static_cast<const cutlass::float_ue8m0_t*>(wo_a_sf.data_ptr()),
         layout_a_a, layout_b_a, layout_sfa_a, layout_sfb_a, d, t, g});

    constexpr int kTileSfN_b = cute::size<1>(typename TrB::TileShape_SF{});
    const int h_sfb = TrB::IsCtaN64
                          ? cutlass::ceil_div(h, kTileSfN_b) * kTileSfN_b
                          : cutlass::ceil_div(h, Spec::BN_b) * kTileSfN_b;
    auto layout_a_b =
        cute::make_layout(cute::make_shape(t, olora, 1),
                          cute::make_stride(olora, cute::Int<1>{}, 0));
    auto layout_b_b =
        cute::make_layout(cute::make_shape(h, olora, 1),
                          cute::make_stride(olora, cute::Int<1>{}, 0));
    auto layout_sfa_b = TrB::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(
        cute::make_shape(t_sf, h_sfb, olora, 1));
    auto layout_sfb_b = TrB::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(
        cute::make_shape(t_sf, h_sfb, olora, 1));
    auto wo_b_params = MLB::to_underlying_arguments(
        {static_cast<const cutlass::float_e4m3_t*>(olora_fp8.data_ptr()),
         static_cast<const cutlass::float_e4m3_t*>(wo_b_weight.data_ptr()),
         static_cast<const cutlass::float_ue8m0_t*>(olora_sf.data_ptr()),
         static_cast<const cutlass::float_ue8m0_t*>(wo_b_sf.data_ptr()),
         layout_a_b, layout_b_b, layout_sfa_b, layout_sfb_b, olora, t, 1});

    cute::TmaDescriptor a_a_run_desc{};
    cute::TmaDescriptor a_b_run_desc{};
    cute::TmaDescriptor sfa_a_run_desc{};
    cute::TmaDescriptor sfa_b_run_desc{};
    uint32_t tx_act_a = Spec::kTxActA;
    uint32_t tx_act_b = Spec::kTxActB;
    if constexpr (Spec::kHalfM) {
        constexpr uint64_t kAtomBytes = 512;
        const uint32_t box_rows = static_cast<uint32_t>(std::min(t, 128));
        EncodeTmaDesc<2>(
            &a_a_run_desc, CU_TENSOR_MAP_DATA_TYPE_UINT8, xq.data_ptr(),
            {static_cast<cuuint64_t>(d), static_cast<cuuint64_t>(g * t_sf)},
            {static_cast<cuuint64_t>(d)},
            {static_cast<cuuint32_t>(Spec::BK), box_rows},
            CU_TENSOR_MAP_SWIZZLE_128B, "wo_a half-M A");
        EncodeTmaDesc<2>(
            &a_b_run_desc, CU_TENSOR_MAP_DATA_TYPE_UINT8, olora_fp8.data_ptr(),
            {static_cast<cuuint64_t>(olora), static_cast<cuuint64_t>(t_sf)},
            {static_cast<cuuint64_t>(olora)},
            {static_cast<cuuint32_t>(Spec::BK), box_rows},
            CU_TENSOR_MAP_SWIZZLE_128B, "wo_b half-M A");
        const uint64_t k_blks_a = static_cast<uint64_t>(d / 128);
        EncodeTmaDesc<3>(&sfa_a_run_desc, CU_TENSOR_MAP_DATA_TYPE_UINT16,
                         xsf.data_ptr(),
                         {kAtomBytes / 2, k_blks_a, static_cast<uint64_t>(g)},
                         {kAtomBytes, k_blks_a * kAtomBytes},
                         {static_cast<cuuint32_t>(kAtomBytes / 2), 1, 1},
                         CU_TENSOR_MAP_SWIZZLE_NONE, "wo_a half-M SFA");
        const uint64_t k_blks_b = static_cast<uint64_t>(olora / 128);
        EncodeTmaDesc<3>(&sfa_b_run_desc, CU_TENSOR_MAP_DATA_TYPE_UINT16,
                         olora_sf.data_ptr(), {kAtomBytes / 2, k_blks_b, 1},
                         {kAtomBytes, k_blks_b * kAtomBytes},
                         {static_cast<cuuint32_t>(kAtomBytes / 2), 1, 1},
                         CU_TENSOR_MAP_SWIZZLE_NONE, "wo_b half-M SFA");
        tx_act_a = box_rows * Spec::BK + static_cast<uint32_t>(kAtomBytes);
        tx_act_b = box_rows * Spec::BK + static_cast<uint32_t>(kAtomBytes);
    }

    typename Spec::Params params{
        .wo_a = wo_a_params,
        .wo_b = wo_b_params,
        .a_a_run_desc = a_a_run_desc,
        .a_b_run_desc = a_b_run_desc,
        .sfa_a_run_desc = sfa_a_run_desc,
        .sfa_b_run_desc = sfa_b_run_desc,
        .tx_act_a = tx_act_a,
        .tx_act_b = tx_act_b,
        .gate = reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()),
        .gate_ld = gate.stride(0),
        .olora_fp8 = reinterpret_cast<uint8_t*>(olora_fp8.data_ptr()),
        .olora_sf = olora_sf.data_ptr<uint8_t>(),
        .out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        .wo_b_raw = reinterpret_cast<const uint8_t*>(wo_b_weight.data_ptr()),
        .flags = flags.data_ptr<int>(),
        .num_tokens = t,
        .t_sf = t_sf,
        .m_tiles = m_tiles,
        .groups = g,
        .rank_r = r,
        .olora = olora,
        .hidden = h,
        .k_a = d / Spec::BK,
        .k_b = olora / Spec::BK,
        .tiles_a_per_group = tiles_a_per_group,
        .tiles_a_per_m = tiles_a_per_m,
        .flags_per_m = flags_per_m,
        .tiles_b_per_m = tiles_b_per_m,
        .num_tiles_a = num_tiles_a,
        .num_tiles_b = num_tiles_b,
        .use_pdl = use_pdl,
        .olora_v8_aligned =
            (reinterpret_cast<uintptr_t>(olora_fp8.data_ptr()) % 32 == 0) &&
            (olora % 32 == 0),
        .out_v8_aligned =
            (reinterpret_cast<uintptr_t>(out.data_ptr()) % 32 == 0) &&
            (h % 16 == 0),
    };

    const int num_pairs = std::max(num_tiles_a, num_tiles_b);
    const dim3 cluster_dim(Spec::ClusterM, Spec::ClusterN, 1);
    const dim3 grid_dim = (Spec::kClusterSize > 1)
                              ? dim3(Spec::ClusterM, num_pairs, 1)
                              : dim3(num_pairs, 1, 1);
    const dim3 block_dim(Spec::kNumThreads, 1, 1);
    constexpr size_t kSmemBytes = sizeof(typename Spec::Smem);
    auto kernel = persistent_nonswap_kernel<Spec>;
    HALOPS_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kSmemBytes)));
    HALOPS_CUDA_CHECK(LaunchKernelWithPdl(kernel, grid_dim, block_dim,
                                          cluster_dim, kSmemBytes, stream,
                                          use_pdl, params));
}

template <class Spec>
void LaunchSwapAB(const torch::Tensor& xq, const torch::Tensor& xsf,
                  const torch::Tensor& wo_a_weight,
                  const torch::Tensor& wo_a_sf, const torch::Tensor& gate,
                  const torch::Tensor& wo_b_weight,
                  const torch::Tensor& wo_b_sf, torch::Tensor& out,
                  const torch::Tensor& olora_fp8, const torch::Tensor& olora_sf,
                  const torch::Tensor& flags, int t, int t_sf, int g, int r,
                  int d, int olora, int h, bool use_pdl, cudaStream_t stream) {
    using Tr = typename Spec::Tr;
    using ML = typename Spec::ML;

    TORCH_CHECK(d % Spec::BK == 0 && olora % Spec::BK == 0,
                "gated_output_proj: D=", d, " and G*R=", olora,
                " must be multiples of BK=", Spec::BK);
    TORCH_CHECK(r % Spec::BM == 0, "gated_output_proj: R=", r,
                " must be a multiple of BM=", Spec::BM);
    TORCH_CHECK(h % Spec::BM == 0, "gated_output_proj: H=", h,
                " must be a multiple of BM=", Spec::BM);

    const int tiles_a_per_group = r / Spec::BM;
    const int num_tiles_a = g * tiles_a_per_group;
    const int num_tiles_b = h / Spec::BM;
    TORCH_CHECK(num_tiles_a <= kMaxFlags && num_tiles_a <= flags.numel(),
                "gated_output_proj: wo_a tile count ", num_tiles_a,
                " exceeds flags capacity ", flags.numel());
    TORCH_CHECK(olora / Spec::BK <= 32,
                "gated_output_proj: SwapAB supports up to 32 wo_b K-tiles");

    auto layout_a_a = cute::make_layout(
        cute::make_shape(r, d, g), cute::make_stride(d, cute::Int<1>{}, r * d));
    auto layout_b_a =
        cute::make_layout(cute::make_shape(t, d, g),
                          cute::make_stride(d, cute::Int<1>{}, t_sf * d));
    auto layout_sfa_a = Tr::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(
        cute::make_shape(r, t_sf, d, g));
    auto layout_sfb_a = Tr::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(
        cute::make_shape(r, t_sf, d, g));
    auto wo_a_params = ML::to_underlying_arguments(
        {static_cast<const cutlass::float_e4m3_t*>(wo_a_weight.data_ptr()),
         static_cast<const cutlass::float_e4m3_t*>(xq.data_ptr()),
         static_cast<const cutlass::float_ue8m0_t*>(wo_a_sf.data_ptr()),
         static_cast<const cutlass::float_ue8m0_t*>(xsf.data_ptr()), layout_a_a,
         layout_b_a, layout_sfa_a, layout_sfb_a, d, t, g});

    auto layout_a_b =
        cute::make_layout(cute::make_shape(h, olora, 1),
                          cute::make_stride(olora, cute::Int<1>{}, 0));
    auto layout_b_b =
        cute::make_layout(cute::make_shape(t, olora, 1),
                          cute::make_stride(olora, cute::Int<1>{}, 0));
    auto layout_sfa_b = Tr::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(
        cute::make_shape(h, t_sf, olora, 1));
    auto layout_sfb_b = Tr::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(
        cute::make_shape(h, t_sf, olora, 1));
    auto wo_b_params = ML::to_underlying_arguments(
        {static_cast<const cutlass::float_e4m3_t*>(wo_b_weight.data_ptr()),
         static_cast<const cutlass::float_e4m3_t*>(olora_fp8.data_ptr()),
         static_cast<const cutlass::float_ue8m0_t*>(wo_b_sf.data_ptr()),
         static_cast<const cutlass::float_ue8m0_t*>(olora_sf.data_ptr()),
         layout_a_b, layout_b_b, layout_sfa_b, layout_sfb_b, olora, t, 1});

    typename Spec::Params params{
        .wo_a = wo_a_params,
        .wo_b = wo_b_params,
        .gate = reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()),
        .gate_ld = gate.stride(0),
        .olora_fp8 = reinterpret_cast<uint8_t*>(olora_fp8.data_ptr()),
        .olora_sf = olora_sf.data_ptr<uint8_t>(),
        .out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        .wo_b_raw = reinterpret_cast<const uint8_t*>(wo_b_weight.data_ptr()),
        .flags = flags.data_ptr<int>(),
        .num_tokens = t,
        .t_sf = t_sf,
        .olora = olora,
        .hidden = h,
        .k_a = d / Spec::BK,
        .k_b = olora / Spec::BK,
        .tiles_a_per_group = tiles_a_per_group,
        .num_tiles_a = num_tiles_a,
        .num_tiles_b = num_tiles_b,
        .use_pdl = use_pdl,
    };

    const int num_ctas = std::max(num_tiles_a, num_tiles_b);
    const dim3 grid_dim(num_ctas, 1, 1);
    const dim3 block_dim(Spec::kNumThreads, 1, 1);
    constexpr size_t kSmemBytes = sizeof(typename Spec::Smem);
    auto kernel = persistent_swapab_kernel<Spec>;
    HALOPS_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kSmemBytes)));
    HALOPS_CUDA_CHECK(LaunchKernelWithPdl(kernel, grid_dim, block_dim,
                                          kNoCluster, kSmemBytes, stream,
                                          use_pdl, params));
}

}  // namespace

torch::Tensor GatedOutputProj(
    const torch::Tensor& xq, const torch::Tensor& xsf,
    const torch::Tensor& wo_a_weight, const torch::Tensor& wo_a_sf,
    const torch::Tensor& gate, const torch::Tensor& wo_b_weight,
    const torch::Tensor& wo_b_sf, torch::Tensor& out,
    const torch::Tensor& olora_fp8, const torch::Tensor& olora_sf,
    const torch::Tensor& flags, const bool use_pdl, const bool clear_flags) {
    TORCH_CHECK(xq.is_cuda(), "gated_output_proj: xq must be a CUDA tensor");
    const CudaDeviceGuard device_guard(xq.device());
    CheckComputeCapability(xq.get_device());
    const auto dev = xq.device();
    TORCH_CHECK(
        xsf.device() == dev && wo_a_weight.device() == dev &&
            wo_a_sf.device() == dev && gate.device() == dev &&
            wo_b_weight.device() == dev && wo_b_sf.device() == dev &&
            out.device() == dev && olora_fp8.device() == dev &&
            olora_sf.device() == dev && flags.device() == dev,
        "gated_output_proj: all tensors must be on the same CUDA device");

    TORCH_CHECK(xq.dim() == 3 && xq.is_contiguous() &&
                    xq.scalar_type() == torch::kFloat8_e4m3fn,
                "gated_output_proj: xq must be contiguous float8_e4m3fn "
                "[G, AlignSfM(T), D]");
    TORCH_CHECK(wo_a_weight.dim() == 3 && wo_a_weight.is_contiguous() &&
                    wo_a_weight.scalar_type() == torch::kFloat8_e4m3fn,
                "gated_output_proj: wo_a_weight must be contiguous "
                "float8_e4m3fn [G, R, D]");
    TORCH_CHECK(wo_b_weight.dim() == 2 && wo_b_weight.is_contiguous() &&
                    wo_b_weight.scalar_type() == torch::kFloat8_e4m3fn,
                "gated_output_proj: wo_b_weight must be contiguous "
                "float8_e4m3fn [H, G*R]");
    TORCH_CHECK(out.dim() == 2 && out.is_contiguous() &&
                    out.scalar_type() == torch::kBFloat16,
                "gated_output_proj: out must be contiguous bfloat16 [T, H]");

    const int64_t g64 = xq.size(0);
    const int64_t xq_stride_m64 = xq.size(1);
    const int64_t d64 = xq.size(2);
    const int64_t r64 = wo_a_weight.size(1);
    const int64_t t64 = out.size(0);
    const int64_t h64 = out.size(1);

    constexpr int64_t kIntMax = std::numeric_limits<int>::max();
    TORCH_CHECK(t64 >= 1 && t64 <= kMaxTokens,
                "gated_output_proj: T must be in [1, ", kMaxTokens, "], got ",
                t64);
    TORCH_CHECK(g64 >= 1 && g64 <= kIntMax && r64 >= 1 && r64 <= kIntMax &&
                    d64 >= 1 && d64 <= kIntMax && h64 >= 1 && h64 <= kIntMax,
                "gated_output_proj: tensor dimensions must be positive and "
                "fit int32");
    const int t = static_cast<int>(t64);
    const int t_sf = AlignSfM(t);
    TORCH_CHECK(g64 <= kIntMax / r64 && g64 <= kIntMax / t_sf &&
                    d64 <= kIntMax / t_sf && r64 <= kIntMax / d64,
                "gated_output_proj: tensor size/stride products exceed int32 "
                "bound");
    const int g = static_cast<int>(g64);
    const int d = static_cast<int>(d64);
    const int r = static_cast<int>(r64);
    const int olora = static_cast<int>(g64 * r64);
    const int h = static_cast<int>(h64);
    TORCH_CHECK(xq_stride_m64 == t_sf,
                "gated_output_proj: xq.size(1) must equal AlignSfM(T)=", t_sf,
                ", got ", xq_stride_m64);
    TORCH_CHECK(wo_a_weight.size(0) == g && wo_a_weight.size(2) == d,
                "gated_output_proj: wo_a_weight shape mismatch, expected [", g,
                ", R, ", d, "]");
    TORCH_CHECK(wo_b_weight.size(0) == h && wo_b_weight.size(1) == olora,
                "gated_output_proj: wo_b_weight shape must be [", h, ", ",
                olora, "]");

    TORCH_CHECK(d % mxfp8::kGroup == 0 && olora % mxfp8::kGroup == 0,
                "gated_output_proj: D and G*R must be multiples of 32");
    TORCH_CHECK(xsf.is_contiguous() && xsf.scalar_type() == torch::kByte &&
                    xsf.numel() == int64_t(g) * t_sf * (d / mxfp8::kGroup),
                "gated_output_proj: xsf must be contiguous uint8 of ",
                int64_t(g) * t_sf * (d / mxfp8::kGroup), " elements");
    TORCH_CHECK(wo_a_sf.is_contiguous() &&
                    wo_a_sf.scalar_type() == torch::kByte &&
                    wo_a_sf.numel() == int64_t(g) * r * (d / mxfp8::kGroup),
                "gated_output_proj: wo_a_sf must be contiguous uint8 of ",
                int64_t(g) * r * (d / mxfp8::kGroup), " elements");
    TORCH_CHECK(wo_b_sf.is_contiguous() &&
                    wo_b_sf.scalar_type() == torch::kByte &&
                    wo_b_sf.numel() == int64_t(h) * (olora / mxfp8::kGroup),
                "gated_output_proj: wo_b_sf must be contiguous uint8 of ",
                int64_t(h) * (olora / mxfp8::kGroup), " elements");

    constexpr int kGateAlign = 32;
    TORCH_CHECK(gate.dim() == 2 && gate.size(0) == t && gate.size(1) == olora &&
                    gate.scalar_type() == torch::kBFloat16,
                "gated_output_proj: gate must be bfloat16 [", t, ", ", olora,
                "]");
    TORCH_CHECK(
        gate.stride(1) == 1 &&
            (gate.stride(0) * gate.element_size()) % kGateAlign == 0 &&
            reinterpret_cast<uintptr_t>(gate.data_ptr()) % kGateAlign == 0,
        "gated_output_proj: gate rows must be contiguous and 32-byte aligned");

    const int64_t need_olora_fp8 = int64_t(t_sf) * olora;
    const int64_t need_olora_sf = int64_t(t_sf) * (olora / mxfp8::kGroup);
    TORCH_CHECK(olora_fp8.is_contiguous() &&
                    olora_fp8.scalar_type() == torch::kFloat8_e4m3fn &&
                    olora_fp8.numel() >= need_olora_fp8,
                "gated_output_proj: olora_fp8 must be contiguous float8_e4m3fn "
                "with at least ",
                need_olora_fp8, " elements");
    TORCH_CHECK(olora_sf.is_contiguous() &&
                    olora_sf.scalar_type() == torch::kByte &&
                    olora_sf.numel() >= need_olora_sf,
                "gated_output_proj: olora_sf must be contiguous uint8 with at "
                "least ",
                need_olora_sf, " elements");
    TORCH_CHECK(flags.is_contiguous() && flags.scalar_type() == torch::kInt &&
                    flags.numel() >= kMaxFlags,
                "gated_output_proj: flags must be contiguous int32 with at "
                "least ",
                kMaxFlags, " elements");

    CheckPtr16BAligned(out, "out");
    CheckPtr16BAligned(olora_fp8, "olora_fp8");
    CheckPtr16BAligned(olora_sf, "olora_sf");
    CheckPtr16BAligned(xq, "xq");
    CheckPtr16BAligned(xsf, "xsf");
    CheckPtr16BAligned(wo_a_weight, "wo_a_weight");
    CheckPtr16BAligned(wo_a_sf, "wo_a_sf");
    CheckPtr16BAligned(wo_b_weight, "wo_b_weight");
    CheckPtr16BAligned(wo_b_sf, "wo_b_sf");

    const std::array<const torch::Tensor*, 4> outputs = {&out, &olora_fp8,
                                                         &olora_sf, &flags};
    const std::array<const torch::Tensor*, 7> inputs = {
        &xq, &xsf, &gate, &wo_a_weight, &wo_a_sf, &wo_b_weight, &wo_b_sf};
    for (const auto* dst : outputs) {
        for (const auto* src : inputs) {
            at::assert_no_overlap(*dst, *src);
        }
    }
    for (size_t i = 0; i < outputs.size(); ++i) {
        for (size_t j = i + 1; j < outputs.size(); ++j) {
            at::assert_no_overlap(*outputs[i], *outputs[j]);
        }
    }

    const cudaStream_t stream = GetCurrentCUDAStream(xq);
    if (clear_flags) {
        HALOPS_CUDA_CHECK(cudaMemsetAsync(
            flags.data_ptr(), 0,
            static_cast<size_t>(flags.numel()) * sizeof(int32_t), stream));
    }

    if (t > 256) {
        LaunchNonSwap<RegimeC>(xq, xsf, wo_a_weight, wo_a_sf, gate, wo_b_weight,
                               wo_b_sf, out, olora_fp8, olora_sf, flags, t,
                               t_sf, g, r, d, olora, h, use_pdl, stream);
    } else if (t > 128) {
        LaunchNonSwap<RegimeB>(xq, xsf, wo_a_weight, wo_a_sf, gate, wo_b_weight,
                               wo_b_sf, out, olora_fp8, olora_sf, flags, t,
                               t_sf, g, r, d, olora, h, use_pdl, stream);
    } else if (t > 32) {
        LaunchNonSwap<RegimeA_Pair>(xq, xsf, wo_a_weight, wo_a_sf, gate,
                                    wo_b_weight, wo_b_sf, out, olora_fp8,
                                    olora_sf, flags, t, t_sf, g, r, d, olora, h,
                                    use_pdl, stream);
    } else if (t > 16) {
        LaunchSwapAB<RegimeA1_32>(xq, xsf, wo_a_weight, wo_a_sf, gate,
                                  wo_b_weight, wo_b_sf, out, olora_fp8,
                                  olora_sf, flags, t, t_sf, g, r, d, olora, h,
                                  use_pdl, stream);
    } else {
        LaunchSwapAB<RegimeA1_16>(xq, xsf, wo_a_weight, wo_a_sf, gate,
                                  wo_b_weight, wo_b_sf, out, olora_fp8,
                                  olora_sf, flags, t, t_sf, g, r, d, olora, h,
                                  use_pdl, stream);
    }
    return out;
}

}  // namespace halops
