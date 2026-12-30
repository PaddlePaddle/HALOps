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

#include <torch/extension.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <mutex>
#include <optional>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/cuda_utils.h"
#include "common/mx_quant.cuh"
#include "common/pdl.cuh"
#include "kernel/gemm/gemm_utils.h"
#include "kernel/mhc/megallmhc.cuh"

namespace halops {

namespace mhc {

using Traits = MhcKernelTraits<4096>;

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
                "megallmhc requires compute capability >= 10.0, got ", major,
                ".x");
    if (bit != 0) verified_mask.fetch_or(bit, std::memory_order_release);
}

void CheckAlign(const torch::Tensor& t, const char* name, size_t align_bytes) {
    if (t.numel() == 0) return;
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % align_bytes == 0,
                name, " pointer must be ", align_bytes, "-byte aligned");
}

void CheckInput(const torch::Tensor& t, const char* name,
                torch::ScalarType dtype, int64_t numel,
                const torch::Device& device, size_t align_bytes) {
    TORCH_CHECK(t.device() == device && t.scalar_type() == dtype &&
                    t.is_contiguous() && t.numel() == numel,
                name, " must be a contiguous ", dtype, " tensor of ", numel,
                " elements on ", device, ", got ", t.scalar_type(), " ",
                t.sizes(), " on ", t.device());
    CheckAlign(t, name, align_bytes);
}

bool RangesOverlap(uintptr_t a0, size_t alen, uintptr_t b0, size_t blen) {
    if (alen == 0 || blen == 0) return false;
    return a0 < b0 ? (b0 - a0) < alen : (a0 - b0) < blen;
}

void CheckContigNoOverlap(const torch::Tensor& dst, const char* dst_name,
                          const torch::Tensor& src, const char* src_name) {
    const size_t dlen = static_cast<size_t>(dst.numel()) * dst.element_size();
    const size_t slen = static_cast<size_t>(src.numel()) * src.element_size();
    TORCH_CHECK(
        !RangesOverlap(reinterpret_cast<uintptr_t>(dst.data_ptr()), dlen,
                       reinterpret_cast<uintptr_t>(src.data_ptr()), slen),
        dst_name, " must not overlap ", src_name);
}

void CheckSharedSfNoOverlap(const torch::Tensor& sf, int64_t rows_avail,
                            int64_t pitch, const torch::Tensor& other,
                            const char* other_name) {
    const size_t olen =
        static_cast<size_t>(other.numel()) * other.element_size();
    if (rows_avail == 0 || olen == 0) return;
    const uintptr_t sbase = reinterpret_cast<uintptr_t>(sf.data_ptr());
    const uintptr_t obase = reinterpret_cast<uintptr_t>(other.data_ptr());
    const size_t rbytes = static_cast<size_t>(rows_avail) * sizeof(uint32_t);
    const size_t pbytes = static_cast<size_t>(pitch) * sizeof(uint32_t);
    const size_t span = (Traits::kSfWords - 1) * pbytes + rbytes;
    if (!RangesOverlap(sbase, span, obase, olen)) return;
    for (int w = 0; w < Traits::kSfWords; ++w) {
        TORCH_CHECK(!RangesOverlap(sbase + w * pbytes, rbytes, obase, olen),
                    "shared_sf must not overlap ", other_name);
    }
}

std::pair<int64_t, int64_t> CheckSharedSf(
    const torch::Tensor& sf, const std::optional<int64_t>& pitch_arg, int64_t t,
    const torch::Device& device) {
    TORCH_CHECK(sf.device() == device && sf.scalar_type() == torch::kInt32 &&
                    sf.dim() == 2,
                "shared_sf must be a 2D Int tensor on ", device, ", got ",
                sf.scalar_type(), " ", sf.sizes(), " on ", sf.device());
    const bool row_major = sf.size(0) == Traits::kSfWords &&
                           sf.stride(1) == 1 && sf.stride(0) >= sf.size(1);
    const bool col_major = sf.size(1) == Traits::kSfWords &&
                           sf.stride(0) == 1 && sf.stride(1) >= sf.size(0);
    TORCH_CHECK(row_major || col_major, "shared_sf must have shape [",
                Traits::kSfWords, ", pitch] (stride [pitch, 1]) or [pitch, ",
                Traits::kSfWords,
                "] (stride [1, pitch]), got sizes=", sf.sizes(),
                " strides=", sf.strides());
    const int64_t rows_avail = row_major ? sf.size(1) : sf.size(0);
    const int64_t raw_pitch = row_major ? sf.stride(0) : sf.stride(1);
    const int64_t pitch =
        rows_avail == 0
            ? ((raw_pitch > 0 && raw_pitch % mxfp8::kAtomRows == 0) ? raw_pitch
                                                                    : 0)
            : raw_pitch;
    const int64_t padded_rows = cute::round_up(t, int64_t{mxfp8::kAtomRows});
    TORCH_CHECK(rows_avail >= padded_rows && pitch % mxfp8::kAtomRows == 0 &&
                    (t == 0 || pitch > 0),
                "shared_sf pitch (", pitch, ") and rows (", rows_avail,
                ") invalid for padded_rows (", padded_rows, ")");
    if (pitch_arg.has_value()) {
        const bool ok =
            *pitch_arg == pitch || (rows_avail == 0 && *pitch_arg == 0);
        TORCH_CHECK(ok, "shared_sf_pitch (", *pitch_arg,
                    ") must match shared_sf pitch (", pitch, ")");
    }
    CheckAlign(sf, "shared_sf", sizeof(uint32_t));
    return {rows_avail, pitch};
}

struct PartStreamKey {
    int dev;
    uintptr_t stream;
    bool operator==(const PartStreamKey& o) const = default;
};

struct PartStreamHash {
    size_t operator()(const PartStreamKey& k) const {
        return std::hash<uintptr_t>{}(k.stream) ^
               (static_cast<size_t>(k.dev) * 2654435761u);
    }
};

torch::Tensor GetPartWorkspace(int64_t t, const torch::TensorOptions& opts,
                               cudaStream_t stream) {
    const auto f32 = opts.dtype(torch::kFloat32);
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    HALOPS_CUDA_CHECK(cudaStreamIsCapturing(stream, &cap_status));
    if (t > Traits::kStaticPartMaxTokens ||
        cap_status != cudaStreamCaptureStatusNone) {
        return torch::empty({t, Traits::kChunks, Traits::kPartW}, f32);
    }
    const PartStreamKey key{opts.device().index(),
                            reinterpret_cast<uintptr_t>(stream)};
    static std::mutex mu;
    static auto& cache =
        *new std::unordered_map<PartStreamKey, torch::Tensor, PartStreamHash>();
    const std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    if (cache.size() >= Traits::kMaxCachedPartStreams) {
        return torch::empty({t, Traits::kChunks, Traits::kPartW}, f32);
    }
    auto ws = torch::empty(
        {Traits::kStaticPartMaxTokens, Traits::kChunks, Traits::kPartW}, f32);
    cache.emplace(key, ws);
    return ws;
}

template <bool kHasShared>
void ConfigurePartialSmem(int device_index) {
    constexpr size_t kPartSmem =
        Traits::template PartLayout<kHasShared>::kPartSmem;
    static std::atomic<uint64_t> configured_mask{0};
    const uint64_t bit = device_index >= 0 && device_index < 64
                             ? (uint64_t{1} << device_index)
                             : 0;
    if (bit != 0 &&
        (configured_mask.load(std::memory_order_acquire) & bit) != 0) {
        return;
    }
    HALOPS_CUDA_CHECK(
        cudaFuncSetAttribute(megallmhc_partial_kernel<Traits, kHasShared>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(kPartSmem)));
    if (bit != 0) configured_mask.fetch_or(bit, std::memory_order_release);
}

void LaunchMegaLlMhc(const Params& p, float* part, bool has_shared,
                     bool align_fleet, bool use_pdl, int64_t token_tiles,
                     int device_index, cudaStream_t stream) {
    const uint64_t t = p.num_tokens, h = Traits::kHidden, hc = Traits::kHc;
    const uint64_t row = h * sizeof(__nv_bfloat16);
    const uint32_t cols = Traits::kCtaCols, rows = Traits::kMTile;
    TmaMaps maps;
    maps.x = CreateTmaDesc<2>("x", p.x, {h, t}, {row}, {cols, rows});
    maps.shared = has_shared ? CreateTmaDesc<2>("shared", p.shared, {h, t},
                                                {row}, {cols, rows})
                             : maps.x;
    maps.res = CreateTmaDesc<3>("residual", p.residual, {h, hc, t},
                                {row, row * hc}, {cols, 1, rows});
    maps.out = CreateTmaDesc<3>("residual_out", p.residual_out, {h, hc, t},
                                {row, row * hc}, {cols, 1, rows});

    const int m_tiles = (p.num_tokens + Traits::kMTile - 1) / Traits::kMTile;
    const int max_subs_bound =
        std::numeric_limits<int>::max() / Traits::kChunks;
    const int wave_subs =
        std::max(1, (GetSmCount() * Traits::kPartMinBlocks) / Traits::kChunks);
    int subs = 1;
    if (token_tiles == 4) {
        const int cap = std::min(m_tiles, wave_subs);
        const int tiles_per_cta = (m_tiles + cap - 1) / cap;
        subs = (m_tiles + tiles_per_cta - 1) / tiles_per_cta;
    } else {
        subs = static_cast<int>(
            std::min<int64_t>({token_tiles, static_cast<int64_t>(m_tiles),
                               static_cast<int64_t>(max_subs_bound)}));
    }
    const int total_blocks = Traits::kChunks * std::max(subs, 1);
    const size_t part_smem = has_shared ? Traits::PartLayout<true>::kPartSmem
                                        : Traits::PartLayout<false>::kPartSmem;
    if (has_shared) {
        ConfigurePartialSmem<true>(device_index);
    } else {
        ConfigurePartialSmem<false>(device_index);
    }
    const auto partial = has_shared ? megallmhc_partial_kernel<Traits, true>
                                    : megallmhc_partial_kernel<Traits, false>;
    HALOPS_CUDA_CHECK(LaunchKernelWithPdl(
        partial, dim3(total_blocks, 1), Traits::kPartThreads, kNoCluster,
        part_smem, stream, use_pdl, p, part, m_tiles, maps));
    const auto finish = align_fleet ? megallmhc_finish_kernel<Traits, true>
                                    : megallmhc_finish_kernel<Traits, false>;
    HALOPS_CUDA_CHECK(LaunchKernelWithPdl(
        finish, p.num_tokens, Traits::kFinThreads, kNoCluster, 0, stream,
        use_pdl, p, static_cast<const float*>(part)));
}

}  // namespace mhc

std::vector<torch::Tensor> MegaLlMhc(
    const torch::Tensor& x, const torch::Tensor& residual,
    const torch::Tensor& post, const torch::Tensor& comb,
    const torch::Tensor& fn, const torch::Tensor& hc_scale,
    const torch::Tensor& hc_base, const torch::Tensor& norm_weight,
    double rms_eps, double hc_pre_eps, double hc_sinkhorn_eps,
    double hc_post_mult_value, int64_t sinkhorn_repeat, double norm_eps,
    bool mhc_align_fleet, const std::optional<torch::Tensor>& shared,
    bool use_pdl, bool use_swizzle, int64_t token_tiles,
    const std::optional<torch::Tensor>& shared_sf,
    const std::optional<int64_t>& shared_sf_pitch,
    const std::optional<torch::Tensor>& moe_out,
    const std::optional<torch::Tensor>& valid_count) {
    using mhc::CheckAlign;
    using mhc::CheckInput;
    using mhc::CheckSharedSf;
    using Traits = mhc::Traits;
    constexpr int64_t kHidden = Traits::kHidden, kHc = Traits::kHc;
    TORCH_CHECK(x.is_cuda() && x.dim() == 2,
                "x must be a [T, hidden] CUDA tensor, got ", x.sizes(), " on ",
                x.device());
    TORCH_CHECK(x.size(1) == kHidden, "megallmhc: unsupported hidden size ",
                x.size(1));
    TORCH_CHECK(token_tiles >= 1, "token_tiles must be >= 1, got ",
                token_tiles);
    const CudaDeviceGuard device_guard(x.device());
    mhc::CheckComputeCapability(x.get_device());
    const int64_t t = x.size(0);
    constexpr int64_t kMaxTokens = std::numeric_limits<int>::max() / kHc;
    TORCH_CHECK(t <= kMaxTokens, "megallmhc: num_tokens (", t,
                ") exceeds maximum supported int32 bound (", kMaxTokens, ")");
    TORCH_CHECK(sinkhorn_repeat >= 1 &&
                    sinkhorn_repeat <= std::numeric_limits<int>::max(),
                "megallmhc: sinkhorn_repeat must be in [1, ",
                std::numeric_limits<int>::max(), "], got ", sinkhorn_repeat);
    const auto dev = x.device();
    const auto kBf16 = torch::kBFloat16, kF32 = torch::kFloat32;
    CheckInput(x, "x", kBf16, t * kHidden, dev, Traits::kVecAlignBytes);
    if (shared) {
        CheckInput(*shared, "shared", kBf16, t * kHidden, dev,
                   Traits::kVecAlignBytes);
    }
    CheckInput(residual, "residual", kBf16, t * kHc * kHidden, dev,
               Traits::kVecAlignBytes);
    CheckInput(post, "post", kF32, t * kHc, dev, Traits::kVecAlignBytes);
    CheckInput(comb, "comb", kF32, t * kHc * kHc, dev, Traits::kVecAlignBytes);
    CheckInput(fn, "fn", kF32, Traits::kMixDim * kHc * kHidden, dev,
               Traits::kFnAlignBytes);
    CheckInput(hc_scale, "hc_scale", kF32, Traits::kScaleGroups, dev,
               sizeof(float));
    CheckInput(hc_base, "hc_base", kF32, Traits::kMixDim, dev, sizeof(float));
    CheckInput(norm_weight, "norm_weight", kBf16, kHidden, dev,
               Traits::kVecAlignBytes);

    int64_t sf_rows_avail = 0;
    int64_t resolved_sf_pitch = 0;
    if (shared_sf.has_value()) {
        std::tie(sf_rows_avail, resolved_sf_pitch) =
            CheckSharedSf(*shared_sf, shared_sf_pitch, t, dev);
    } else {
        TORCH_CHECK(!shared_sf_pitch.has_value(),
                    "megallmhc: shared_sf_pitch requires shared_sf");
    }
    TORCH_CHECK(moe_out.has_value() == valid_count.has_value(),
                "megallmhc: moe_out and valid_count must both be provided or "
                "both be None");
    if (moe_out.has_value()) {
        TORCH_CHECK(moe_out->dim() == 2 && moe_out->size(0) == t &&
                        moe_out->size(1) == kHidden,
                    "moe_out must have shape [", t, ", ", kHidden, "], got ",
                    moe_out->sizes());
        CheckInput(*moe_out, "moe_out", kBf16, t * kHidden, dev,
                   Traits::kMoeAlignBytes);
        TORCH_CHECK(valid_count->device() == dev &&
                        valid_count->scalar_type() == torch::kInt32 &&
                        valid_count->is_contiguous() &&
                        valid_count->dim() <= 1 && valid_count->numel() == 1,
                    "valid_count must be a contiguous 1-element Int tensor on ",
                    dev, ", got ", valid_count->scalar_type(), " ",
                    valid_count->sizes(), " on ", valid_count->device());
        CheckAlign(*valid_count, "valid_count", sizeof(int32_t));
    }
    const std::pair<const torch::Tensor*, const char*> inputs[] = {
        {&x, "x"},
        {&residual, "residual"},
        {&post, "post"},
        {&comb, "comb"},
        {&fn, "fn"},
        {&hc_scale, "hc_scale"},
        {&hc_base, "hc_base"},
        {&norm_weight, "norm_weight"},
        {shared ? &(*shared) : nullptr, "shared"},
        {valid_count ? &(*valid_count) : nullptr, "valid_count"}};
    for (const auto& [inp, inp_name] : inputs) {
        if (!inp) continue;
        if (shared_sf) {
            mhc::CheckSharedSfNoOverlap(*shared_sf, sf_rows_avail,
                                        resolved_sf_pitch, *inp, inp_name);
        }
        if (moe_out)
            mhc::CheckContigNoOverlap(*moe_out, "moe_out", *inp, inp_name);
    }
    if (shared_sf && moe_out) {
        mhc::CheckSharedSfNoOverlap(*shared_sf, sf_rows_avail,
                                    resolved_sf_pitch, *moe_out, "moe_out");
    }

    const auto opts = x.options();
    auto residual_out = torch::empty({t, kHc, kHidden}, opts);
    auto layer_out = torch::empty({t, kHidden}, opts);
    auto post_out = torch::empty({t, kHc}, opts.dtype(kF32));
    auto comb_out = torch::empty({t, kHc, kHc}, opts.dtype(kF32));
    auto q_out = torch::empty({t, kHidden}, opts.dtype(torch::kFloat8_e4m3fn));
    const int64_t sf_rows =
        use_swizzle ? cute::round_up(t, int64_t{mxfp8::kAtomRows}) : t;
    auto sf_out =
        torch::empty({sf_rows, Traits::kSfCols}, opts.dtype(torch::kByte));
    std::vector<torch::Tensor> outs = {residual_out, layer_out, post_out,
                                       comb_out,     q_out,     sf_out};
    if (t == 0) return outs;

    const auto bf = [](const torch::Tensor& v) {
        return reinterpret_cast<__nv_bfloat16*>(v.data_ptr());
    };
    mhc::Params p{};
    p.x = bf(x);
    p.shared = shared ? bf(*shared) : nullptr;
    p.residual = bf(residual);
    p.post = post.data_ptr<float>();
    p.comb = comb.data_ptr<float>();
    p.fn = fn.data_ptr<float>();
    p.hc_scale = hc_scale.data_ptr<float>();
    p.hc_base = hc_base.data_ptr<float>();
    p.norm_weight = bf(norm_weight);
    p.residual_out = bf(residual_out);
    p.layer_out = bf(layer_out);
    p.post_out = post_out.data_ptr<float>();
    p.comb_out = comb_out.data_ptr<float>();
    p.q_out = reinterpret_cast<uint8_t*>(q_out.data_ptr());
    p.sf_out = sf_out.data_ptr<uint8_t>();
    p.shared_sf = shared_sf ? reinterpret_cast<uint32_t*>(shared_sf->data_ptr())
                            : nullptr;
    p.shared_sf_pitch = resolved_sf_pitch;
    p.moe_out = moe_out ? bf(*moe_out) : nullptr;
    p.valid_count = valid_count ? valid_count->data_ptr<int32_t>() : nullptr;
    p.num_tokens = static_cast<int>(t);
    p.sf_swizzle = use_swizzle;
    p.sinkhorn_repeat = static_cast<int>(sinkhorn_repeat);
    p.rms_eps = static_cast<float>(rms_eps);
    p.hc_pre_eps = static_cast<float>(hc_pre_eps);
    p.hc_sinkhorn_eps = static_cast<float>(hc_sinkhorn_eps);
    p.hc_post_mult = static_cast<float>(hc_post_mult_value);
    p.norm_eps = static_cast<float>(norm_eps);

    const cudaStream_t stream = GetCurrentCUDAStream(x);
    auto part = mhc::GetPartWorkspace(t, opts, stream);
    mhc::LaunchMegaLlMhc(p, static_cast<float*>(part.data_ptr()),
                         shared.has_value(), mhc_align_fleet, use_pdl,
                         token_tiles, x.get_device(), stream);
    return outs;
}

}  // namespace halops
