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
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <torch/extension.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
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
template <class C>
void set_pool(HcaParams& p, HcaMaps& maps, int seg, const PoolArg& arg,
              int64_t tokens, int64_t index_rows) {
    constexpr bool kDsa = C::kDsa;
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
    TORCH_CHECK(
        page > 0 && (page & (page - 1)) == 0 && page <= (int64_t{1} << 30),
        "k cache page size must be a power of two no larger than 2^30, got ",
        page);
    TORCH_CHECK(pool.stride(3) == 1 && (page == 1 || pool.stride(1) == kTot),
                "expected a packed byte view within each KV page");
    const int64_t page_rows = pool.stride(0) / kRow;
    TORCH_CHECK(
        page_rows <= std::numeric_limits<int>::max() &&
            pool.size(0) <= std::numeric_limits<int>::max() / page_rows &&
            pool.size(0) <= std::numeric_limits<int64_t>::max() / page &&
            pool.size(0) * page <= std::numeric_limits<int>::max(),
        "k cache page count exceeds the kernel index range");
    TORCH_CHECK(
        arg.idx.scalar_type() == torch::kInt && arg.idx.is_contiguous() &&
            (arg.idx.dim() == 2 ||
             (arg.idx.dim() == 3 && arg.idx.size(1) == 1)) &&
            arg.idx.size(0) == index_rows &&
            arg.idx.size(-1) <= std::numeric_limits<int>::max(),
        "expected contiguous int32 indices [rows, W] or [rows, 1, W] with ",
        index_rows, " rows and a representable width");
    TORCH_CHECK(arg.len.scalar_type() == torch::kInt &&
                    arg.len.is_contiguous() && arg.len.dim() == 1 &&
                    arg.len.size(0) == tokens,
                "lengths must be contiguous int32 [T]");
    if (tokens == 0) return;
    const int shift = __builtin_ctzll(static_cast<unsigned long long>(page));
    p.idx[seg] = arg.idx.data_ptr<int>();
    p.len[seg] = arg.len.data_ptr<int>();
    p.ld[seg] = arg.idx.size(-1);
    p.pool[seg] = pool.data_ptr<uint8_t>();
    p.pool_stride[seg] = pool.stride(0);
    p.page_shift[seg] = shift;
    p.page_rows[seg] = static_cast<int>(page_rows);
    p.pool_tokens[seg] = pool.size(0) * page;
    for (int c = 0; c < 2; ++c) {
        const uint32_t box = kDsa ? uint32_t(C::kDsaNopeHalf / 2)
                                  : uint32_t(C::raw_pitch(c) / 2);
        EncodeTmaDesc<2>(
            &maps.raw[c][seg], CU_TENSOR_MAP_DATA_TYPE_UINT16, p.pool[seg],
            {uint64_t(kRow / 2), uint64_t(pool.size(0) * p.page_rows[seg])},
            {uint64_t(kRow)}, {box, 1}, CU_TENSOR_MAP_SWIZZLE_NONE,
            "decode_pair_mla");
    }
    if constexpr (kDsa) {
        // The RoPE suffix has the same row coordinate and physical stride as
        // the latent vector, but its destination is already in MMA layout.
        EncodeTmaDesc<2>(
            &maps.dsa_rope[seg], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
            p.pool[seg] + C::kDsaRopeOff,
            {uint64_t(C::kDsaRope), uint64_t(pool.size(0) * p.page_rows[seg])},
            {uint64_t(kRow)}, {uint32_t(C::kDsaRope), 1},
            CU_TENSOR_MAP_SWIZZLE_128B, "decode_pair_mla DSA RoPE");
    }
}

// Validates dtypes, layouts, devices, and request grouping for decode MLA.
template <class C>
torch::Tensor check_inputs(const torch::Tensor& q, const PoolArg& primary,
                           const PoolArg* extra, const OptTensor& sink,
                           int64_t tpr, const OptTensor& out_opt) {
    constexpr bool kDsa = C::kDsa;
    constexpr int kQDim = kDsa ? C::kDsaQk : C::kDim;
    constexpr int kMinTpr = kDsa || C::kSharedTopk ? 1 : 2;
    const int64_t tokens = q.dim() >= 3 ? q.size(0) : 0;
    TORCH_CHECK(
        q.is_cuda() && q.scalar_type() == torch::kBFloat16 &&
            q.is_contiguous() &&
            (q.dim() == 3 || (q.dim() == 4 && q.size(1) == 1)) &&
            q.size(-2) == C::kHeads && q.size(-1) == kQDim,
        "expected contiguous bfloat16 q [T, H, D] or [T, 1, H, D] with H=",
        C::kHeads, ", D=", kQDim);
    TORCH_CHECK(tokens <= std::numeric_limits<int>::max() &&
                    tpr <= std::numeric_limits<int>::max(),
                "T and tokens_per_req must fit the kernel index range");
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
    if (out_opt && tokens) {
        TORCH_CHECK(reinterpret_cast<uintptr_t>(out.data_ptr()) %
                            (C::kOutVecElems * sizeof(__nv_bfloat16)) ==
                        0,
                    "out must have a 32-byte aligned data pointer");
        at::assert_no_overlap(out, q);
        for (const auto* x : {&primary.k, &primary.idx, &primary.len})
            at::assert_no_overlap(out, *x);
        if (extra) {
            for (const auto* x : {&extra->k, &extra->idx, &extra->len})
                at::assert_no_overlap(out, *x);
        }
        if (sink) at::assert_no_overlap(out, *sink);
    }
    for (const auto* x : {&primary.k, &primary.idx, &primary.len}) {
        TORCH_CHECK(x->device() == q.device(),
                    "all tensors must be on q's device");
    }
    if (extra) {
        for (const auto* x : {&extra->k, &extra->idx, &extra->len}) {
            TORCH_CHECK(x->device() == q.device(),
                        "all tensors must be on q's device");
        }
    }
    TORCH_CHECK(!sink || (sink->device() == q.device() &&
                          sink->scalar_type() == torch::kFloat &&
                          sink->is_contiguous() && sink->dim() == 1 &&
                          sink->numel() == C::kHeads),
                "attn_sink must be a contiguous float32 [64] tensor");
    return out;
}

// Select a launch budget without reading device lengths. Widths bound the
// amount of work; grouped ranges are enabled only after a device-side proof.
template <class C>
void schedule_shared_dsa(HcaParams& p, int pairs, int mc) {
    using M = HcaSchedModel;
    const int64_t top =
        (int64_t(p.ld[0]) + C::kGather - 1) / C::kGather * C::kGather;
    const int window_rows = C::kSharedSwa || p.tokens_per_req == 1 ? 1 : 2;
    const int64_t rows = top + int64_t(p.ld[1]) * window_rows;
    const int64_t tiles = (rows + C::kTile - 1) / C::kTile;
    if (p.eff == M::kEffWide) {
        // Keep split boundaries aligned for equal-length pairs. For short
        // rows compare the extra inline tile depth against the waves of
        // plane CTAs that would be needed for a separate reduction.
        p.clusters = mc / pairs * pairs;
        const int64_t wide_depth =
            std::max<int64_t>(M::kDefaultTpc, (tiles + p.clusters / pairs - 1) /
                                                  (p.clusters / pairs));
        const int combine_waves = pairs * C::kPlanes / mc;
        if ((tiles + 1) / 2 - wide_depth < combine_waves &&
            combine_waves > M::kInlineCombineWaveThreshold) {
            p.eff = M::kEffLegacy;
            p.combine = 0;
            p.clusters = 2 * pairs;
            p.smax = M::kDefaultSmax;
        }
    } else if (pairs < mc && 2 * pairs > mc) {
        // A group of g pairs fits in g+1 clusters. Its boundaries coincide
        // with pair boundaries again at the end of every group, limiting
        // the number of partials and avoiding very short straddling units.
        const int spare = mc - pairs;
        for (int g = (pairs + spare - 1) / spare; g <= pairs; ++g) {
            if (pairs % g) continue;
            if (tiles / (g + 1) >= std::max(g + 1, M::kDefaultTpc)) {
                p.eff = M::kEffGrouped;
                p.clusters = pairs + pairs / g;
            }
            break;
        }
    }
}

// Schedules clusters, binds workspace, and launches decode/combine kernels.
template <class MainCfg>
void launch_decode(HcaParams& p, const HcaMaps& maps, const torch::Tensor& q,
                   bool use_pdl) {
    using Fmt = typename MainCfg::Format;
    constexpr bool kDsa = MainCfg::kDsa;
    using PlainCfg =
        HcaCfg<Fmt, false, false, WindowLayout::None, MainCfg::kSharedTopk>;
    using M = HcaSchedModel;
    const int mc = CurrentDeviceSmCount() / 2;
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
    p.combine =
        (p.eff == M::kEffWide || p.eff == M::kEffAuto) && pairs <= mc ? 1 : 0;
    if constexpr (kDsa && MainCfg::kSharedTopk) {
        if (pairs <= mc) schedule_shared_dsa<MainCfg>(p, int(pairs), mc);
    }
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

template <class C>
torch::Tensor run_decode_pair_mla(const torch::Tensor& q, const PoolArg& prim,
                                  const PoolArg* extra, const OptTensor& sink,
                                  double scale, int64_t tpr,
                                  const OptTensor& out_opt, bool use_pdl) {
    const float scale_log2 = float(scale) * CUDART_L2E_F;
    TORCH_CHECK(std::isfinite(scale_log2) && scale_log2 > 0,
                "softmax_scale must be finite and positive in log2 units");
    const CudaDeviceGuard guard(q.device());
    torch::Tensor out = check_inputs<C>(q, prim, extra, sink, tpr, out_opt);
    const int64_t tokens = q.size(0);
    HcaParams p{};
    HcaMaps maps{};
    if constexpr (!C::kDsa && !C::kSharedTopk) {
        set_pool<C>(p, maps, 0, *extra, tokens, tokens);
        set_pool<C>(p, maps, 1, prim, tokens, tokens);
    } else {
        set_pool<C>(p, maps, 0, prim, tokens,
                    C::kSharedTopk ? tokens / tpr : tokens);
        if constexpr (C::kDsaSwa) {
            set_pool<C>(p, maps, 1, *extra, tokens,
                        C::kSharedSwa ? tokens / tpr : tokens);
        } else {
            // Shared scheduler reads both length pointers. ld[1] stays zero.
            p.len[1] = p.len[0];
        }
    }
    if (tokens == 0) return out;
    p.q = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr());
    p.sink = sink ? sink->data_ptr<float>() : nullptr;
    p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    p.tokens = tokens;
    // Per-query DSA top-k + SWA lists have no alignment contract.
    p.tokens_per_req = C::kDsaSwa && !C::kSharedTopk ? 1 : int(tpr);
    p.scale_log2 = scale_log2;
    const auto enc = [&](CUtensorMap* dst, const void* ptr, int d,
                         const char* tag) {
        EncodeTmaDesc<2>(dst, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, ptr,
                         {uint64_t(d), uint64_t(tokens * C::kHeads)},
                         {uint64_t(d) * sizeof(__nv_bfloat16)},
                         {uint32_t(C::kQBoxDims), uint32_t(C::kHeads)},
                         CU_TENSOR_MAP_SWIZZLE_128B, tag);
    };
    enc(&maps.q, p.q, C::kDsa ? C::kDsaQk : C::kDim, "decode_pair_mla q");
    enc(&maps.out, p.out, C::kDim, "decode_pair_mla out");
    launch_decode<C>(p, maps, q, use_pdl);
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
    const std::optional<torch::Tensor>& out, const bool use_pdl,
    const std::optional<torch::Tensor>& swa_k_cache,
    const std::optional<torch::Tensor>& swa_indices,
    const std::optional<torch::Tensor>& swa_lengths, const bool shared_topk,
    const bool shared_swa) {
    using namespace mla::detail;
    const int n_c128 = c128_k_cache.has_value() + c128_indices.has_value() +
                       c128_lengths.has_value();
    TORCH_CHECK(n_c128 == 0 || n_c128 == 3,
                "c128_k_cache, c128_indices, and c128_lengths must all be "
                "provided (HCA) or all be None");
    const int n_swa = swa_k_cache.has_value() + swa_indices.has_value() +
                      swa_lengths.has_value();
    TORCH_CHECK(n_swa == 0 || n_swa == 3,
                "swa_k_cache, swa_indices, and swa_lengths must all be "
                "provided or all be None");
    TORCH_CHECK(!n_c128 || !n_swa,
                "swa_* arguments are DSA-only; cannot combine with c128_*");
    TORCH_CHECK(!n_c128 || !shared_topk,
                "shared_topk cannot be combined with c128_*");
    TORCH_CHECK(!shared_swa || (shared_topk && n_swa),
                "shared_swa requires shared_topk and all swa_* arguments");
    const PoolArg prim{k_cache, indices, lengths};
    if (shared_topk && k_cache.dim() == 4 &&
        k_cache.size(-1) == DecodeFormat::kRowBytes + DecodeFormat::kSfBytes) {
        TORCH_CHECK(!n_swa, "single-segment planar KV cannot take swa_*");
        return run_decode_pair_mla<SharedPlanar>(q, prim, nullptr, attn_sink,
                                                 softmax_scale, tokens_per_req,
                                                 out, use_pdl);
    }
    if (n_swa == 3) {
        const PoolArg swa{*swa_k_cache, *swa_indices, *swa_lengths};
        auto run = run_decode_pair_mla<InlineWindow>;
        if (shared_topk) {
            run = shared_swa ? run_decode_pair_mla<SharedInlineBoth>
                             : run_decode_pair_mla<SharedInlineWindow>;
        }
        return run(q, prim, &swa, attn_sink, softmax_scale, tokens_per_req, out,
                   use_pdl);
    }
    if (n_c128 == 3) {
        const PoolArg c128{*c128_k_cache, *c128_indices, *c128_lengths};
        return run_decode_pair_mla<PairedPlanar>(q, prim, &c128, attn_sink,
                                                 softmax_scale, tokens_per_req,
                                                 out, use_pdl);
    }
    const auto run = shared_topk ? run_decode_pair_mla<SharedInline>
                                 : run_decode_pair_mla<PairedInline>;
    return run(q, prim, nullptr, attn_sink, softmax_scale, tokens_per_req, out,
               use_pdl);
}

}  // namespace halops
