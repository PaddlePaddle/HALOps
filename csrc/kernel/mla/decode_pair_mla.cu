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
#include <math_constants.h>
#include <torch/extension.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <optional>
#include <unordered_map>

#include "common/cuda_utils.h"
#include "common/pdl.cuh"
#include "kernel/gemm/gemm_utils.h"
#include "kernel/mla/decode_pair_mla/kernel.cuh"

namespace halops::mla::detail {

using OptTensor = std::optional<torch::Tensor>;

struct PoolArg {
    const torch::Tensor &k, &idx, &len;
};

// Persistent per-device split-KV workspace shared across HCA and DSA.
struct DecodePairMlaWorkspace {
    torch::Tensor o_part, lse_part, counter, jobs, total_g, eff_g;
};

template <class Fmt>
DecodePairMlaWorkspace& decode_workspace(const torch::Tensor& q, int clusters) {
    using B = HcaCfgBase<Fmt, false, true>;
    static std::mutex mu;
    static std::unordered_map<int, DecodePairMlaWorkspace> cache;
    const std::lock_guard<std::mutex> lock(mu);
    DecodePairMlaWorkspace& ws = cache[q.get_device()];
    if (!ws.counter.defined() || ws.counter.size(0) != clusters) {
        const auto f32 = q.options().dtype(torch::kFloat);
        const auto i32 = q.options().dtype(torch::kInt);
        ws.o_part = torch::empty(
            {2 * clusters, 2, B::kPlanes, B::kWarpGroup, B::kPlaneCols}, f32);
        ws.lse_part = torch::empty({2 * clusters, 2, B::kHeads}, f32);
        ws.counter = torch::zeros({clusters, 2}, i32);
        ws.jobs = torch::empty({clusters, B::kMergeJobInts}, i32);
        ws.total_g = torch::empty({1}, i32);
        ws.eff_g = torch::empty({1}, i32);
    }
    return ws;
}

// Configures opt-in dynamic SMEM once per (kernel, device) and launches.
template <class C>
void launch_main_kernel(const HcaParams& p, const HcaMaps& maps, int device,
                        cudaStream_t stream, bool use_pdl) {
    static std::atomic<uint64_t> mask{0};
    const uint64_t bit = device >= 0 && device < 64 ? uint64_t(1) << device : 0;
    if (bit == 0 || (mask.load(std::memory_order_acquire) & bit) == 0) {
        HALOPS_CUDA_CHECK(cudaFuncSetAttribute(
            decode_pair_mla_kernel<C>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, C::kSmemBytes));
        if (bit != 0) mask.fetch_or(bit, std::memory_order_release);
    }
    HALOPS_CUDA_CHECK(LaunchKernelWithPdl(
        decode_pair_mla_kernel<C>, dim3(2 * p.clusters), dim3(C::kThreads),
        dim3(2, 1, 1), C::kSmemBytes, stream, use_pdl, p, maps));
}

// Validates and binds one KV cache pool and its TMA descriptors.
template <class C, bool kDsa>
void set_pool(HcaParams& p, HcaMaps& maps, int seg, const PoolArg& arg,
              int64_t tokens) {
    constexpr int kRow = kDsa ? C::kDsaRowBytes : C::kRowBytes;
    constexpr int kTot = kDsa ? C::kDsaRowBytes : (C::kRowBytes + C::kSfBytes);
    const torch::Tensor& pool = arg.k;
    const int64_t page = pool.dim() == 4 ? pool.size(1) : 0;
    TORCH_CHECK(pool.dim() == 4 && pool.scalar_type() == torch::kByte &&
                    pool.size(0) > 0 && pool.size(2) == 1 &&
                    pool.size(3) == kTot && pool.stride(0) % kRow == 0 &&
                    pool.stride(0) >= page * kTot,
                "k cache must be uint8 [pages, page_size, 1, ", kTot,
                "] with pages > 0 and page stride divisible by ", kRow,
                " and >= page_size * ", kTot);
    TORCH_CHECK(page > 0 && (page & (page - 1)) == 0,
                "k cache page sizes must be positive powers of two, got ",
                page);
    TORCH_CHECK(arg.idx.scalar_type() == torch::kInt &&
                    arg.idx.is_contiguous() && arg.idx.dim() >= 2 &&
                    arg.idx.numel() == tokens * arg.idx.size(-1),
                "indices must be contiguous int32 [T, W] or [T, 1, W]");
    TORCH_CHECK(arg.len.scalar_type() == torch::kInt &&
                    arg.len.is_contiguous() && arg.len.numel() == tokens,
                "lengths must be contiguous int32 [T]");
    const int shift = __builtin_ctzll(static_cast<unsigned long long>(page));
    for (int s = seg; s <= (kDsa ? 1 : seg); ++s) {
        p.idx[s] = arg.idx.data_ptr<int>();
        p.len[s] = arg.len.data_ptr<int>();
        p.ld[s] = (kDsa && s == 1) ? 0 : arg.idx.size(-1);
        p.pool[s] = pool.data_ptr<uint8_t>();
        p.pool_stride[s] = pool.stride(0);
        p.page_shift[s] = shift;
        p.page_rows[s] = pool.stride(0) / kRow;
        p.pool_tokens[s] = pool.size(0) * page;
    }
    for (int c = 0; c < 2; ++c) {
        const uint32_t box = kDsa ? uint32_t(C::kDsaNopeHalf / 2)
                                  : uint32_t(C::raw_pitch(c) / 2);
        EncodeTmaDesc<2>(
            &maps.raw[c][seg], CU_TENSOR_MAP_DATA_TYPE_UINT16, p.pool[seg],
            {uint64_t(kRow / 2), uint64_t(pool.size(0) * p.page_rows[seg])},
            {uint64_t(kRow)}, {box, 1}, CU_TENSOR_MAP_SWIZZLE_NONE,
            "decode_pair_mla");
        if constexpr (kDsa) maps.raw[c][1] = maps.raw[c][0];
    }
}

// Validates dtypes, layouts, devices, and request grouping for decode MLA.
template <class C, bool kDsa>
torch::Tensor check_inputs(const torch::Tensor& q, const PoolArg& primary,
                           const PoolArg* c128, const OptTensor& sink,
                           int64_t tpr, const OptTensor& out_opt) {
    constexpr int kQDim = kDsa ? C::kDsaQk : C::kDim;
    constexpr int kMinTpr = kDsa ? 1 : 2;
    const int64_t tokens = q.dim() >= 3 ? q.size(0) : 0;
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == torch::kBFloat16 &&
                    q.is_contiguous() && q.dim() >= 3 &&
                    q.size(-2) == C::kHeads && q.size(-1) == kQDim &&
                    q.numel() == tokens * C::kHeads * kQDim,
                "q must be a contiguous bfloat16 [T, 64, ", kQDim, "] tensor");
    TORCH_CHECK(tpr >= kMinTpr && tokens % tpr == 0,
                "tokens_per_req must be >= ", kMinTpr, " and divide T");
    torch::Tensor out =
        out_opt
            ? *out_opt
            : (kDsa ? torch::empty({tokens, C::kHeads, C::kDim}, q.options())
                    : torch::empty_like(q));
    TORCH_CHECK(
        out.device() == q.device() && out.scalar_type() == torch::kBFloat16 &&
            out.is_contiguous() && out.numel() == tokens * C::kHeads * C::kDim,
        "out must be a contiguous bfloat16 [T, 64, 512] tensor");
    const PoolArg& c = c128 ? *c128 : primary;
    for (const auto* x :
         {&primary.k, &primary.idx, &primary.len, &c.k, &c.idx, &c.len}) {
        TORCH_CHECK(x->device() == q.device(),
                    "all tensors must be on q's device");
    }
    TORCH_CHECK(!sink || (sink->device() == q.device() &&
                          sink->scalar_type() == torch::kFloat &&
                          sink->is_contiguous() && sink->numel() == C::kHeads),
                "attn_sink must be a contiguous float32 [64] tensor");
    return out;
}

// Schedules clusters, binds workspace, and launches decode/combine kernels.
template <class Fmt, bool kDsa>
void launch_decode(HcaParams& p, const HcaMaps& maps, const torch::Tensor& q,
                   bool use_pdl) {
    using MainCfg = HcaCfg<Fmt, kDsa, !kDsa>;
    using PlainCfg = HcaCfg<Fmt, false, false>;
    using M = HcaSchedModel;
    const int mc = GetSmCount() / 2;
    const int64_t pairs =
        int64_t(p.tokens) / p.tokens_per_req * ((p.tokens_per_req + 1) / 2);
    const int mul = kDsa ? M::kEffMulDsa : M::kEffMulHca;
    p.eff =
        mul * pairs <= mc ? (kDsa ? M::kEffWide : M::kEffAuto) : M::kEffLegacy;
    if (!kDsa && p.eff == M::kEffLegacy && pairs <= mc) p.eff = M::kEffSpread;
    p.tpc = M::kDefaultTpc;
    p.clusters = p.eff             ? mc
                 : 2 * pairs <= mc ? int(2 * pairs)
                 : pairs <= mc     ? int(pairs)
                                   : mc;
    p.smax = p.eff == M::kEffWide ? 0 : M::kDefaultSmax;
    p.cap = M::kNoCap;
    p.combine =
        (p.eff == M::kEffWide || p.eff == M::kEffAuto) && pairs <= mc ? 1 : 0;
    p.fuse = kDsa ? 0 : 1;
    p.ks_kmax = p.eff == M::kEffAuto && p.combine && p.fuse && pairs > 0
                    ? p.clusters / int(pairs)
                    : 0;
    p.ks_b = M::kKsBase + M::kKsSlope * float(pairs);
    p.ks_a = M::kKsTileCost / p.ks_b;
    p.ks_rp = pairs > 0 ? 1.f / float(pairs) : 0.f;

    DecodePairMlaWorkspace& ws = decode_workspace<Fmt>(q, mc);
    p.o_part = ws.o_part.data_ptr<float>();
    p.lse_part = ws.lse_part.data_ptr<float>();
    p.counter = ws.counter.data_ptr<int>();
    p.jobs = reinterpret_cast<HcaMergeJob*>(ws.jobs.data_ptr<int>());
    p.total_g = ws.total_g.data_ptr<int>();
    p.eff_g = ws.eff_g.data_ptr<int>();

    const int dev = q.get_device();
    const cudaStream_t stream = GetCurrentCUDAStream(q);
    if constexpr (!kDsa) {
        (p.combine && p.fuse
             ? launch_main_kernel<MainCfg>
             : launch_main_kernel<PlainCfg>)(p, maps, dev, stream, use_pdl);
    } else {
        launch_main_kernel<MainCfg>(p, maps, dev, stream, use_pdl);
        if (p.combine && !p.fuse) {
            HALOPS_CUDA_CHECK(LaunchKernelWithPdl(
                decode_pair_mla_combine_kernel<MainCfg>,
                dim3(MainCfg::kPlanes, 2,
                     int(std::min<int64_t>(pairs, MainCfg::kCombJobs))),
                dim3(MainCfg::kCombSplit * MainCfg::kWarpGroup), kNoCluster, 0,
                stream, use_pdl, p));
        }
    }
}

template <class Fmt, bool kDsa>
torch::Tensor run_decode_pair_mla(const torch::Tensor& q, const PoolArg& prim,
                                  const PoolArg* c128, const OptTensor& sink,
                                  double scale, int64_t tpr,
                                  const OptTensor& out_opt, bool use_pdl) {
    using C = HcaCfg<Fmt, kDsa, !kDsa>;
    const CudaDeviceGuard guard(q.device());
    torch::Tensor out =
        check_inputs<C, kDsa>(q, prim, c128, sink, tpr, out_opt);
    const int64_t tokens = q.size(0);
    if (tokens == 0) return out;
    HcaParams p{};
    HcaMaps maps{};
    if constexpr (!kDsa) {
        set_pool<C, false>(p, maps, 0, *c128, tokens);
        set_pool<C, false>(p, maps, 1, prim, tokens);
    } else {
        set_pool<C, true>(p, maps, 0, prim, tokens);
    }
    p.q = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr());
    p.sink = sink ? sink->data_ptr<float>() : nullptr;
    p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    p.tokens = tokens;
    p.tokens_per_req = int(tpr);
    p.scale_log2 = float(scale) * CUDART_L2E_F;
    const auto enc = [&](CUtensorMap* dst, const void* ptr, int d,
                         const char* tag) {
        EncodeTmaDesc<2>(dst, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, ptr,
                         {uint64_t(d), uint64_t(tokens * C::kHeads)},
                         {uint64_t(d) * sizeof(__nv_bfloat16)},
                         {uint32_t(C::kQBoxDims), uint32_t(C::kHeads)},
                         CU_TENSOR_MAP_SWIZZLE_128B, tag);
    };
    enc(&maps.q, p.q, kDsa ? C::kDsaQk : C::kDim, "decode_pair_mla q");
    enc(&maps.out, p.out, C::kDim, "decode_pair_mla out");
    launch_decode<Fmt, kDsa>(p, maps, q, use_pdl);
    return out;
}

}  // namespace halops::mla::detail

namespace halops {

// Public C++ entry point for unified HCA/DSA sparse decode pair MLA.
torch::Tensor DecodePairMla(
    const torch::Tensor& q, const torch::Tensor& k_cache,
    const torch::Tensor& indices, const torch::Tensor& lengths,
    const std::optional<torch::Tensor>& attn_sink, const double softmax_scale,
    const int64_t tokens_per_req,
    const std::optional<torch::Tensor>& c128_k_cache,
    const std::optional<torch::Tensor>& c128_indices,
    const std::optional<torch::Tensor>& c128_lengths,
    const std::optional<torch::Tensor>& out, const bool use_pdl) {
    using Fmt = mla::detail::DefaultHcaFormat;
    using mla::detail::PoolArg;
    const int n_c128 = c128_k_cache.has_value() + c128_indices.has_value() +
                       c128_lengths.has_value();
    TORCH_CHECK(n_c128 == 0 || n_c128 == 3,
                "c128_k_cache, c128_indices, and c128_lengths must all be "
                "provided (HCA) or all be None (DSA)");
    const PoolArg prim{k_cache, indices, lengths};
    if (n_c128 == 3) {
        const PoolArg c128{*c128_k_cache, *c128_indices, *c128_lengths};
        return mla::detail::run_decode_pair_mla<Fmt, false>(
            q, prim, &c128, attn_sink, softmax_scale, tokens_per_req, out,
            use_pdl);
    }
    return mla::detail::run_decode_pair_mla<Fmt, true>(
        q, prim, nullptr, attn_sink, softmax_scale, tokens_per_req, out,
        use_pdl);
}

}  // namespace halops
