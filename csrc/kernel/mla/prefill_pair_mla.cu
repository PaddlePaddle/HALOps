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
#include <math_constants.h>

#include <algorithm>
#include <initializer_list>
#include <mutex>
#include <optional>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/pdl.cuh"
#include "kernel/gemm/gemm_utils.h"
#include "kernel/mla/mla_host_utils.h"
#include "kernel/mla/prefill_pair_mla_kernel.cuh"

namespace halops {

std::vector<torch::Tensor> VhaPostmixQuant(
    const torch::Tensor& o, const torch::Tensor& mix,
    const torch::Tensor& freqs, const torch::Tensor& positions,
    const int64_t groups, const bool group_major, const bool use_pdl,
    const std::optional<torch::Tensor>& output_quant,
    const std::optional<torch::Tensor>& output_sf, const bool pad_group_rows,
    const std::optional<torch::Tensor>& clear_flags);

}  // namespace halops

namespace halops::mla::prefill_pair {

constexpr int64_t kFp8PoolRow = kPoolRowBytes<KvFmtFp8>;
constexpr int64_t kFp4PoolRow = kPoolRowBytes<KvFmtFp4>;

// Checks one KV pool and returns its row bytes (kFp8PoolRow or kFp4PoolRow).
inline int64_t check_pool_layout(const torch::Tensor& pool) {
    TORCH_CHECK(pool.dim() == 4 && pool.scalar_type() == torch::kByte &&
                    pool.size(2) == 1,
                "k caches must be uint8 [pages, page_size, 1, row_bytes]");
    const int64_t row = pool.size(3);
    const int64_t page = pool.size(1);
    TORCH_CHECK(row == kFp8PoolRow || row == kFp4PoolRow,
                "k caches must be uint8 rows of ", kFp8PoolRow, " B (fp8) or ",
                kFp4PoolRow, " B (fp4), got ", row);
    // Page bases stay 16 B aligned for the decode's vector loads.
    TORCH_CHECK((page & (page - 1)) == 0 &&
                    pool.stride(0) % int64_t(sizeof(uint4)) == 0 &&
                    pool.stride(0) >= page * row,
                "k caches must be uint8 with a power-of-two page_size, a 16 B "
                "aligned page stride and at least page_size * ",
                row, " bytes");
    return row;
}

// The layouts the kernels and their TMA maps rely on.  Returns the row bytes
// of both pools; the two must share one format.
template <class T>
int64_t check_inputs(const torch::Tensor& q, const torch::Tensor& swa_k_cache,
                     const torch::Tensor& swa_indices,
                     const torch::Tensor& swa_lengths,
                     const torch::Tensor& c128_k_cache,
                     const torch::Tensor& c128_indices,
                     const torch::Tensor& c128_lengths,
                     const std::optional<torch::Tensor>& attn_sink,
                     const torch::Tensor& cu_seqlens,
                     const torch::Tensor& cu_pairs, const int64_t swa_shift,
                     const std::optional<torch::Tensor>& q_positions,
                     const std::optional<torch::Tensor>& q_freqs,
                     const std::optional<torch::Tensor>& c128_cu_rows,
                     const int64_t c128_total_rows) {
    const int64_t tokens = q.size(0);
    TORCH_CHECK(swa_shift >= 1 && swa_shift <= 128,
                "swa_shift must be in [1, 128]");
    TORCH_CHECK(q_positions.has_value() == q_freqs.has_value(),
                "q_positions and q_freqs go together");
    if (q_positions.has_value()) {
        // Fused q_norm_rope: q is the raw projection, heads contiguous.
        TORCH_CHECK(
            q.scalar_type() == torch::kBFloat16 &&
                (q.dim() == 3 || (q.dim() == 4 && q.size(1) == 1)) &&
                q.stride(-1) == 1 && q.stride(-2) == T::kDim &&
                q.stride(0) % T::kQElemsPerChunk == 0 &&
                reinterpret_cast<uintptr_t>(q.data_ptr()) % T::kChunk == 0,
            "q must be a bfloat16 [T, 64, 512] view with contiguous heads");
        const torch::Tensor& pos = *q_positions;
        const torch::Tensor& freqs = *q_freqs;
        const bool cplx = freqs.scalar_type() == torch::kComplexFloat;
        TORCH_CHECK((pos.scalar_type() == torch::kLong ||
                     pos.scalar_type() == torch::kInt) &&
                        pos.is_contiguous() && pos.numel() == tokens &&
                        (cplx || freqs.scalar_type() == torch::kFloat) &&
                        freqs.is_contiguous() && freqs.dim() == 2 &&
                        freqs.size(1) * (cplx ? 2 : 1) == T::kQRopeDims,
                    "q_positions must be contiguous int64 / int32 [T], q_freqs "
                    "contiguous complex64 [P, 32] or float32 [P, 64]");
    } else {
        TORCH_CHECK(q.scalar_type() == torch::kBFloat16 && q.is_contiguous() &&
                        q.numel() == tokens * T::kHeads * T::kDim,
                    "q must be a contiguous bfloat16 [T, 64, 512] tensor");
    }
    for (const torch::Tensor* x : {&cu_seqlens, &cu_pairs}) {
        TORCH_CHECK(x->scalar_type() == torch::kInt && x->is_contiguous() &&
                        x->dim() == 1 && x->numel() == cu_seqlens.numel() &&
                        x->numel() >= 2,
                    "cu_seqlens / cu_pairs must be contiguous int32 [R + 1]");
    }
    TORCH_CHECK(
        !attn_sink.has_value() ||
            (attn_sink->scalar_type() == torch::kFloat &&
             attn_sink->is_contiguous() && attn_sink->numel() == T::kHeads),
        "attn_sink must be a contiguous float32 [64] tensor");
    const int64_t row_bytes = check_pool_layout(c128_k_cache);
    TORCH_CHECK(check_pool_layout(swa_k_cache) == row_bytes,
                "c128 and SWA pools must share one row format");
    for (const auto& [pool, idx, len] :
         {std::tie(c128_k_cache, c128_indices, c128_lengths),
          std::tie(swa_k_cache, swa_indices, swa_lengths)}) {
        TORCH_CHECK(
            idx.scalar_type() == torch::kInt && idx.is_contiguous() &&
                idx.dim() >= 2 && idx.numel() == tokens * idx.size(-1) &&
                len.scalar_type() == torch::kInt && len.is_contiguous() &&
                len.numel() == tokens,
            "indices must be contiguous int32 [T, W] or [T, 1, W], lengths "
            "contiguous int32 [T]");
    }
    // Bounds p.ld arithmetic and int32 workspace row addressing.
    TORCH_CHECK(c128_indices.size(-1) <= (int64_t(1) << 29),
                "c128 index width must not exceed 2^29");
    TORCH_CHECK(
        c128_indices.size(-1) > 0 && swa_indices.size(-1) > 0 &&
            swa_indices.size(-1) <= 128,
        "native predq requires nonempty index widths and SWA width<=128");
    TORCH_CHECK(c128_cu_rows.has_value() == (c128_total_rows >= 0),
                "c128_cu_rows and non-negative c128_total_rows go together");
    if (c128_cu_rows.has_value()) {
        TORCH_CHECK(c128_cu_rows->scalar_type() == torch::kInt &&
                        c128_cu_rows->is_contiguous() &&
                        c128_cu_rows->dim() == 1 &&
                        c128_cu_rows->numel() == cu_seqlens.numel(),
                    "c128_cu_rows must be contiguous int32 [R + 1]");
        TORCH_CHECK(c128_total_rows % T::kTile == 0 &&
                        c128_total_rows < (int64_t(1) << 31),
                    "c128_total_rows must be a non-negative multiple of ",
                    T::kTile, " fitting in int32");
    }
    return row_bytes;
}

template <class T>
void set_pool(PredqParams& p, int seg, const torch::Tensor& pool,
              const torch::Tensor& idx, const torch::Tensor& len) {
    p.idx[seg] = idx.data_ptr<int>();
    p.len[seg] = len.data_ptr<int>();
    p.ld[seg] = int(idx.size(-1));
    p.pool[seg] = pool.data_ptr<uint8_t>();
    p.pool_stride[seg] = pool.stride(0);
    p.page_shift[seg] = __builtin_ctz(pool.size(1));
    p.pool_tokens[seg] = pool.size(0) * pool.size(1);
}

namespace {

// Per-device fixed-size split-pair scratch; private to this extension so
// separately loaded A/B libraries do not share a GNU-unique cache.
struct Workspace {
    torch::Tensor o_part, lse_part, counter, jobs, total_g, sched_g;
};

// Per-call predq workspace allocated dynamically through PyTorch's caching
// allocator with coarse-grained bucketing (released back to the stream/graph
// pool once the call returns).
struct PredqScratch {
    torch::Tensor kv_rows, bases;
    int64_t token_stride = 0;
};

int64_t bucket_kv_rows(int64_t rows) {
    // Align dynamic kv_rows allocations up to 64 MiB steps (65536 rows at
    // 1 KiB/row for dim=512 bf16) to avoid caching-allocator fragmentation
    // under continuously varying batch shapes.
    constexpr int64_t kStepRows = 65536;  // 64 MiB
    constexpr int64_t kMaxRows = (int64_t(1) << 31) - 1;
    if (rows <= kStepRows) return kStepRows;
    if (rows > kMaxRows - kStepRows) return kMaxRows;
    return ((rows + kStepRows - 1) / kStepRows) * kStepRows;
}

int64_t bucket_tokens(int64_t tokens) {
    // Start at 64K tokens (512 KiB for {2, cap} int32 bases) and double.
    constexpr int64_t kMinTokens = 65536;
    int64_t cap = kMinTokens;
    while (cap < tokens && cap < (int64_t(1) << 30)) cap <<= 1;
    return std::max(cap, tokens);
}

template <class T>
Workspace& workspace(const torch::Tensor& q, int clusters) {
    static std::mutex mu;
    static std::unordered_map<int, Workspace> cache;
    const std::lock_guard<std::mutex> lock(mu);
    Workspace& ws = cache[q.get_device()];
    if (!ws.counter.defined() || ws.counter.size(0) != clusters) {
        const auto i32 = q.options().dtype(torch::kInt);
        const auto f32 = q.options().dtype(torch::kFloat);
        // Two slots per cluster: a continuation (0) and an owner (1).
        ws.o_part = torch::empty(
            {2 * clusters, 2, T::kPlanes, T::kWarpGroup, T::kPlaneCols}, f32);
        ws.lse_part = torch::empty({2 * clusters, 2, T::kHeads}, f32);
        ws.counter = torch::zeros({clusters, 2}, i32);
        ws.jobs = torch::empty({clusters, 4}, i32);  // MergeJob[clusters]
        ws.total_g = torch::zeros({1}, i32);
        ws.sched_g = torch::zeros({1}, i32);
    }
    return ws;
}

template <class T>
PredqScratch allocate_predq_scratch(const torch::Tensor& q, int64_t c128_rows,
                                    int64_t swa_rows, int64_t tokens) {
    const int64_t rows = c128_rows + swa_rows + T::kTile;
    TORCH_CHECK(rows < (int64_t(1) << 31),
                "native workspace rows exceed int32");
    const int64_t alloc_rows = bucket_kv_rows(rows);
    const int64_t tok_cap = bucket_tokens(tokens);
    const auto kv_opts =
        T::kFp8Mma ? q.options().dtype(torch::kByte) : q.options();
    const auto i32 = q.options().dtype(torch::kInt);
    // Unused tail/guard rows are zeroed in smem by relay_wg::zero_invalid_rows
    // (bf16) or in predq_kernel (fp8_mma), so uninitialized empty storage
    // avoids a per-call HBM memset.  Combine c128_base and swa_base into one
    // bucketed buffer to halve allocator calls.
    return {torch::empty({alloc_rows, T::kDim}, kv_opts),
            torch::empty({2, tok_cap}, i32), tok_cap};
}

}  // namespace

// Reserve c128 workspace rows: ragged caller-provided total, or one
// tile-aligned reference copy per request.
template <class T>
int64_t predq_rows(const PredqParams& p,
                   const std::optional<torch::Tensor>& c128_cu_rows,
                   int64_t c128_total_rows) {
    if (c128_cu_rows.has_value()) return c128_total_rows;
    const int64_t per_req =
        (int64_t(p.ld[0]) + T::kTile - 1) / T::kTile * T::kTile;
    constexpr int64_t kMaxRows = (int64_t(1) << 31) - 1;
    TORCH_CHECK(p.n_req == 0 || per_req <= kMaxRows / p.n_req,
                "native c128 predq workspace exceeds int32 row addressing");
    return int64_t(p.n_req) * per_req;
}

template <class T>
void predequant_kv(PredqParams& p, PairMlaMaps& maps,
                   const PredqScratch& scratch,
                   const std::optional<torch::Tensor>& c128_cu_rows,
                   int64_t rows, int64_t swa_rows, cudaStream_t stream,
                   bool use_pdl) {
    p.c128_bf = scratch.kv_rows.data_ptr();
    p.c128_base = scratch.bases.data_ptr<int>();
    p.c128_cu_rows =
        c128_cu_rows.has_value() ? c128_cu_rows->data_ptr<int>() : nullptr;
    p.c128_total_rows = int(rows);
    p.c128_rows = (p.ld[0] + T::kTile - 1) / T::kTile * T::kTile;
    p.swa_bf =
        static_cast<uint8_t*>(p.c128_bf) + rows * T::kDim * T::kElemBytes;
    p.swa_base = p.c128_base + scratch.token_stride;
    p.swa_rows = int(swa_rows);
    const CUtensorMapDataType tma_dtype =
        T::kFp8Mma ? CU_TENSOR_MAP_DATA_TYPE_UINT8
                   : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
    EncodeTmaDesc<2>(&maps.bf16, tma_dtype, p.c128_bf,
                     {uint64_t(T::kDim), uint64_t(rows + swa_rows + T::kTile)},
                     {uint64_t(T::kDim) * T::kElemBytes},
                     {uint32_t(T::kBlockDims), uint32_t(T::kWarp)},
                     CU_TENSOR_MAP_SWIZZLE_128B, "prefill_pair_mla c128 kv");
    cudaLaunchAttribute attr = PdlLaunchAttribute();
    cudaLaunchConfig_t cfg{};
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = use_pdl ? 1 : 0;
    cfg.blockDim = dim3(PredqTraits::kThreads);
    const int64_t total_kv_rows =
        rows + swa_rows + (T::kFp8Mma ? int64_t(T::kTile) : int64_t(0));
    cfg.gridDim =
        dim3((p.tokens + PredqTraits::kWarps - 1) / PredqTraits::kWarps +
             (total_kv_rows + PredqTraits::kWarps - 1) / PredqTraits::kWarps);
    HALOPS_CUDA_CHECK(cudaLaunchKernelEx(&cfg, predq_kernel<T>, p));
}

// Main kernel, then the combine kernel for few pairs (p.combine).
template <class T, class Dims>
void launch_attention(PairMlaParams& p, const PairMlaMaps& maps,
                      const Workspace& ws, int max_clusters,
                      cudaStream_t stream,
                      void (*kernel)(PairMlaParams, PairMlaMaps),
                      int smem_bytes, bool use_pdl) {
    // (T + R) / 2 bounds the pair count.
    const int64_t pairs = (int64_t(p.tokens) + p.n_req) / 2;
    p.combine = 2 * pairs <= max_clusters ? 1 : 0;
    p.clusters =
        p.combine ? max_clusters : int(std::min<int64_t>(pairs, max_clusters));
    p.o_part = ws.o_part.data_ptr<float>();
    p.lse_part = ws.lse_part.data_ptr<float>();
    p.counter = ws.counter.data_ptr<int>();
    p.jobs = reinterpret_cast<MergeJob*>(ws.jobs.data_ptr<int>());
    p.total_g = ws.total_g.data_ptr<int>();
    p.sched_g = ws.sched_g.data_ptr<int>();
    cudaLaunchAttribute attrs[2];
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim = {2, 1, 1};
    attrs[1] = PdlLaunchAttribute();
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(2 * p.clusters);
    cfg.blockDim = dim3(T::kThreads);
    cfg.dynamicSmemBytes = smem_bytes;
    cfg.stream = stream;
    cfg.attrs = attrs;
    cfg.numAttrs = use_pdl ? 2 : 1;
    setup_kernel_once(reinterpret_cast<const void*>(kernel),
                      {0, T::kThreads, size_t(smem_bytes)}, cfg);
    HALOPS_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, p, maps));
    if (p.combine) {
        // A PDL dependent of the main kernel on the same stream.
        cudaLaunchAttribute cattr = PdlLaunchAttribute();
        cudaLaunchConfig_t ccfg{};
        ccfg.gridDim = dim3(T::kPlanes, 2, p.clusters);
        ccfg.blockDim = dim3(T::kCombSplit * T::kWarpGroup);
        ccfg.dynamicSmemBytes = 0;
        ccfg.stream = stream;
        ccfg.attrs = &cattr;
        ccfg.numAttrs = use_pdl ? 1 : 0;
        HALOPS_CUDA_CHECK(
            cudaLaunchKernelEx(&ccfg, pair_mla_combine_kernel<T>, p));
    }
}

template <class Dims, bool kFp8Mma = false>
torch::Tensor prefill_pair_mla(
    const torch::Tensor& q, const torch::Tensor& swa_k_cache,
    const torch::Tensor& swa_indices, const torch::Tensor& swa_lengths,
    const torch::Tensor& c128_k_cache, const torch::Tensor& c128_indices,
    const torch::Tensor& c128_lengths,
    const std::optional<torch::Tensor>& attn_sink, const double softmax_scale,
    const torch::Tensor& cu_seqlens, const torch::Tensor& cu_pairs,
    const bool use_pdl, const int64_t swa_shift,
    const std::optional<torch::Tensor>& q_positions,
    const std::optional<torch::Tensor>& q_freqs, const double q_norm_eps,
    const std::optional<torch::Tensor>& c128_cu_rows,
    const int64_t c128_total_rows) {
    using T = PairMlaTraits<Dims, KvFmtFp8, kFp8Mma>;
    const CudaDeviceGuard device_guard(q.device());
    const int64_t row_bytes = check_inputs<T>(
        q, swa_k_cache, swa_indices, swa_lengths, c128_k_cache, c128_indices,
        c128_lengths, attn_sink, cu_seqlens, cu_pairs, swa_shift, q_positions,
        q_freqs, c128_cu_rows, c128_total_rows);
    torch::Tensor out = torch::empty(q.sizes(), q.options());
    const int64_t tokens = q.size(0);
    if (tokens == 0) return out;
    const bool qnr = q_positions.has_value();

    PredqParams dq{};
    PairMlaParams p{};
    PairMlaMaps maps{};
    set_pool<T>(dq, 0, c128_k_cache, c128_indices, c128_lengths);
    set_pool<T>(dq, 1, swa_k_cache, swa_indices, swa_lengths);
    p.len[0] = dq.len[0];
    p.len[1] = dq.len[1];
    p.q = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr());
    p.sink = attn_sink.has_value() ? attn_sink->data_ptr<float>() : nullptr;
    p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    p.tokens = tokens;
    p.swa_shift = int(swa_shift);
    p.cu_seqlens = cu_seqlens.data_ptr<int>();
    p.cu_pairs = cu_pairs.data_ptr<int>();
    p.n_req = int(cu_seqlens.numel() - 1);
    p.scale_log2 = float(softmax_scale) * CUDART_L2E_F;
    dq.tokens = p.tokens;
    dq.swa_shift = p.swa_shift;
    dq.cu_seqlens = p.cu_seqlens;
    dq.n_req = p.n_req;
    if (qnr) {
        p.q_stride = q.stride(0);
        p.q_pos = q_positions->data_ptr();
        p.pos64 = q_positions->scalar_type() == torch::kLong;
        // complex64 [P, 32] is float32 [P, 64], (re, im) interleaved.
        p.q_freqs = reinterpret_cast<const float*>(q_freqs->data_ptr());
        p.q_eps = float(q_norm_eps);
        // Same boxes as below, one token's 64 heads apart by q_stride.
        EncodeTmaDesc<3>(
            &maps.q, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, p.q,
            {uint64_t(T::kDim), uint64_t(T::kHeads), uint64_t(tokens)},
            {uint64_t(T::kDim) * sizeof(__nv_bfloat16),
             uint64_t(p.q_stride) * sizeof(__nv_bfloat16)},
            {uint32_t(T::kQBoxDims), uint32_t(T::kHeads), 1u},
            CU_TENSOR_MAP_SWIZZLE_128B, "prefill_pair_mla raw q");
    } else {
        EncodeTmaDesc<2>(&maps.q, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, p.q,
                         {uint64_t(T::kDim), uint64_t(tokens * T::kHeads)},
                         {uint64_t(T::kDim) * sizeof(__nv_bfloat16)},
                         {uint32_t(T::kQBoxDims), uint32_t(T::kHeads)},
                         CU_TENSOR_MAP_SWIZZLE_128B, "prefill_pair_mla q");
    }
    EncodeTmaDesc<2>(&maps.out, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, p.out,
                     {uint64_t(T::kDim), uint64_t(tokens * T::kHeads)},
                     {uint64_t(T::kDim) * sizeof(__nv_bfloat16)},
                     {uint32_t(T::kQBoxDims), uint32_t(T::kHeads)},
                     CU_TENSOR_MAP_SWIZZLE_128B, "prefill_pair_mla out");
    const int max_clusters = GetSmCount() / 2;
    TORCH_CHECK(max_clusters <= PairSchedTraits::kMaxClusters,
                "more SMs than the pair kernel schedules");
    const int64_t rows = predq_rows<T>(dq, c128_cu_rows, c128_total_rows);
    // One compact chronological span per request: n_query * shift + W - shift.
    const int64_t swa_rows =
        tokens * swa_shift + int64_t(p.n_req) * (dq.ld[1] - swa_shift);
    TORCH_CHECK(swa_rows + T::kTile < (int64_t(1) << 31),
                "native SWA predq workspace exceeds int32 row addressing");
    const Workspace& ws = workspace<T>(q, max_clusters);
    const PredqScratch scratch =
        allocate_predq_scratch<T>(q, rows, swa_rows, tokens);
    const cudaStream_t stream = GetCurrentCUDAStream(q);
    // Both pools share one row format; the decode is the only format-aware
    // kernel, and its row layout is fixed at compile time.
    if (row_bytes == kFp4PoolRow) {
        predequant_kv<PairMlaTraits<Dims, KvFmtFp4, kFp8Mma>>(
            dq, maps, scratch, c128_cu_rows, rows, swa_rows, stream, use_pdl);
    } else {
        predequant_kv<T>(dq, maps, scratch, c128_cu_rows, rows, swa_rows,
                         stream, use_pdl);
    }
    p.row0[0] = dq.c128_base;
    p.row0[1] = dq.swa_base;
    // kQst for short pairs: an estimate is enough, it picks a Q staging
    // strategy rather than a bound.
    const bool qst = (dq.ld[0] + dq.ld[1] + T::kTile - 1) / T::kTile <=
                     PairSchedTraits::kQstMaxTiles;
    using Kernel = void (*)(PairMlaParams, PairMlaMaps);
    constexpr Kernel kKernels[2][2] = {
        {pair_mla_kernel<false, false, false, Dims, kFp8Mma>,
         pair_mla_kernel<false, true, false, Dims, kFp8Mma>},
        {pair_mla_kernel<true, false, false, Dims, kFp8Mma>,
         pair_mla_kernel<true, true, false, Dims, kFp8Mma>}};
    const Kernel kernel = kKernels[qst][qnr];
    const int smem_bytes =
        qst ? Cfg<true, false, false, Dims, kFp8Mma>::kSmemBytes
            : Cfg<false, false, false, Dims, kFp8Mma>::kSmemBytes;
    launch_attention<T, Dims>(p, maps, ws, max_clusters, stream, kernel,
                              smem_bytes, use_pdl);
    return out;
}

template <class T>
void check_postmix_inputs(const torch::Tensor& mix,
                          const torch::Tensor& postmix_freqs,
                          const torch::Tensor& postmix_positions,
                          int64_t tokens, int64_t groups) {
    TORCH_CHECK(mix.sizes() == torch::IntArrayRef({T::kHeads, T::kHeads}) &&
                    mix.scalar_type() == torch::kBFloat16 &&
                    mix.is_contiguous(),
                "mix must be a contiguous bfloat16 [64, 64] tensor");
    const bool cplx = postmix_freqs.scalar_type() == torch::kComplexFloat;
    TORCH_CHECK((cplx || postmix_freqs.scalar_type() == torch::kFloat) &&
                    postmix_freqs.is_contiguous() && postmix_freqs.dim() == 2 &&
                    postmix_freqs.size(1) * (cplx ? 2 : 1) == T::kQRopeDims,
                "postmix_freqs must be contiguous complex64 [P, 32] or "
                "float32 [P, 64]");
    TORCH_CHECK((postmix_positions.scalar_type() == torch::kLong ||
                 postmix_positions.scalar_type() == torch::kInt) &&
                    postmix_positions.is_contiguous() &&
                    postmix_positions.numel() == tokens,
                "postmix_positions must be contiguous int64 / int32 [T]");
    TORCH_CHECK(groups > 0 && T::kHeads % groups == 0, "groups must divide ",
                T::kHeads, ", got ", groups);
}

template <class Dims, bool kFp8Mma = false>
std::vector<torch::Tensor> prefill_pair_mla_postmix_quant(
    const torch::Tensor& q, const torch::Tensor& swa_k_cache,
    const torch::Tensor& swa_indices, const torch::Tensor& swa_lengths,
    const torch::Tensor& c128_k_cache, const torch::Tensor& c128_indices,
    const torch::Tensor& c128_lengths,
    const std::optional<torch::Tensor>& attn_sink, const double softmax_scale,
    const torch::Tensor& cu_seqlens, const torch::Tensor& cu_pairs,
    const torch::Tensor& mix, const torch::Tensor& postmix_freqs,
    const torch::Tensor& postmix_positions, const int64_t groups,
    const bool group_major, const bool use_pdl, const int64_t swa_shift,
    const std::optional<torch::Tensor>& q_positions,
    const std::optional<torch::Tensor>& q_freqs, const double q_norm_eps,
    const std::optional<torch::Tensor>& c128_cu_rows,
    const int64_t c128_total_rows) {
    using T = PairMlaTraits<Dims, KvFmtFp8, kFp8Mma>;
    const CudaDeviceGuard device_guard(q.device());
    const int64_t row_bytes = check_inputs<T>(
        q, swa_k_cache, swa_indices, swa_lengths, c128_k_cache, c128_indices,
        c128_lengths, attn_sink, cu_seqlens, cu_pairs, swa_shift, q_positions,
        q_freqs, c128_cu_rows, c128_total_rows);
    const int64_t tokens = q.size(0);
    check_postmix_inputs<T>(mix, postmix_freqs, postmix_positions, tokens,
                            groups);
    const int64_t d = (T::kHeads / groups) * T::kDim;
    const int64_t total_rows = groups * tokens;
    const int64_t m_sf = AlignSfM(int(total_rows));
    const std::vector<int64_t> q_shape =
        group_major ? std::vector<int64_t>{groups, tokens, d}
                    : std::vector<int64_t>{tokens, groups, d};
    torch::Tensor xq =
        torch::empty(q_shape, q.options().dtype(torch::kFloat8_e4m3fn));
    torch::Tensor xsf = torch::empty({m_sf, d / mxfp8::kGroup},
                                     q.options().dtype(torch::kByte));
    if (tokens == 0) return {xq, xsf};

    const bool qnr = q_positions.has_value();
    const int max_clusters = GetSmCount() / 2;
    TORCH_CHECK(max_clusters <= PairSchedTraits::kMaxClusters,
                "more SMs than the pair kernel schedules");
    const int n_req = int(cu_seqlens.numel() - 1);
    const int64_t pairs = (tokens + n_req) / 2;
    const bool combine = 2 * pairs <= max_clusters;

    PredqParams dq{};
    PairMlaParams p{};
    PairMlaMaps maps{};
    set_pool<T>(dq, 0, c128_k_cache, c128_indices, c128_lengths);
    set_pool<T>(dq, 1, swa_k_cache, swa_indices, swa_lengths);
    p.len[0] = dq.len[0];
    p.len[1] = dq.len[1];
    p.q = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr());
    p.sink = attn_sink.has_value() ? attn_sink->data_ptr<float>() : nullptr;
    p.tokens = int(tokens);
    p.swa_shift = int(swa_shift);
    p.cu_seqlens = cu_seqlens.data_ptr<int>();
    p.cu_pairs = cu_pairs.data_ptr<int>();
    p.n_req = n_req;
    p.scale_log2 = float(softmax_scale) * CUDART_L2E_F;
    dq.tokens = p.tokens;
    dq.swa_shift = p.swa_shift;
    dq.cu_seqlens = p.cu_seqlens;
    dq.n_req = p.n_req;
    if (qnr) {
        p.q_stride = q.stride(0);
        p.q_pos = q_positions->data_ptr();
        p.pos64 = q_positions->scalar_type() == torch::kLong;
        p.q_freqs = reinterpret_cast<const float*>(q_freqs->data_ptr());
        p.q_eps = float(q_norm_eps);
        EncodeTmaDesc<3>(
            &maps.q, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, p.q,
            {uint64_t(T::kDim), uint64_t(T::kHeads), uint64_t(tokens)},
            {uint64_t(T::kDim) * sizeof(__nv_bfloat16),
             uint64_t(p.q_stride) * sizeof(__nv_bfloat16)},
            {uint32_t(T::kQBoxDims), uint32_t(T::kHeads), 1u},
            CU_TENSOR_MAP_SWIZZLE_128B, "prefill_pair_mla raw q");
    } else {
        EncodeTmaDesc<2>(&maps.q, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, p.q,
                         {uint64_t(T::kDim), uint64_t(tokens * T::kHeads)},
                         {uint64_t(T::kDim) * sizeof(__nv_bfloat16)},
                         {uint32_t(T::kQBoxDims), uint32_t(T::kHeads)},
                         CU_TENSOR_MAP_SWIZZLE_128B, "prefill_pair_mla q");
    }

    const int64_t rows = predq_rows<T>(dq, c128_cu_rows, c128_total_rows);
    const int64_t swa_rows =
        tokens * swa_shift + int64_t(p.n_req) * (dq.ld[1] - swa_shift);
    TORCH_CHECK(swa_rows + T::kTile < (int64_t(1) << 31),
                "native SWA predq workspace exceeds int32 row addressing");
    const Workspace& ws = workspace<T>(q, max_clusters);
    const PredqScratch scratch =
        allocate_predq_scratch<T>(q, rows, swa_rows, tokens);
    const cudaStream_t stream = GetCurrentCUDAStream(q);
    if (row_bytes == kFp4PoolRow) {
        predequant_kv<PairMlaTraits<Dims, KvFmtFp4, kFp8Mma>>(
            dq, maps, scratch, c128_cu_rows, rows, swa_rows, stream, use_pdl);
    } else {
        predequant_kv<T>(dq, maps, scratch, c128_cu_rows, rows, swa_rows,
                         stream, use_pdl);
    }
    p.row0[0] = dq.c128_base;
    p.row0[1] = dq.swa_base;
    const bool qst = (dq.ld[0] + dq.ld[1] + T::kTile - 1) / T::kTile <=
                     PairSchedTraits::kQstMaxTiles;
    using Kernel = void (*)(PairMlaParams, PairMlaMaps);

    if (combine) {
        const int bf16_smem =
            qst ? Cfg<true, false, false, Dims, kFp8Mma>::kSmemBytes
                : Cfg<false, false, false, Dims, kFp8Mma>::kSmemBytes;
        torch::Tensor o_tmp =
            torch::empty({tokens, T::kHeads, T::kDim}, q.options());
        p.out = reinterpret_cast<__nv_bfloat16*>(o_tmp.data_ptr());
        EncodeTmaDesc<2>(&maps.out, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, p.out,
                         {uint64_t(T::kDim), uint64_t(tokens * T::kHeads)},
                         {uint64_t(T::kDim) * sizeof(__nv_bfloat16)},
                         {uint32_t(T::kQBoxDims), uint32_t(T::kHeads)},
                         CU_TENSOR_MAP_SWIZZLE_128B, "prefill_pair_mla out");
        constexpr Kernel kUnfusedKernels[2][2] = {
            {pair_mla_kernel<false, false, false, Dims, kFp8Mma>,
             pair_mla_kernel<false, true, false, Dims, kFp8Mma>},
            {pair_mla_kernel<true, false, false, Dims, kFp8Mma>,
             pair_mla_kernel<true, true, false, Dims, kFp8Mma>}};
        launch_attention<T, Dims>(p, maps, ws, max_clusters, stream,
                                  kUnfusedKernels[qst][qnr], bf16_smem,
                                  use_pdl);
        const torch::Tensor freqs_f32 =
            postmix_freqs.scalar_type() == torch::kComplexFloat
                ? torch::view_as_real(postmix_freqs)
                      .reshape({postmix_freqs.size(0), T::kQRopeDims})
                : postmix_freqs;
        return halops::VhaPostmixQuant(o_tmp, mix, freqs_f32, postmix_positions,
                                       groups, group_major, use_pdl, xq, xsf,
                                       /*pad_group_rows=*/false, std::nullopt);
    }

    p.mix = reinterpret_cast<const __nv_bfloat16*>(mix.data_ptr());
    p.postmix_pos = postmix_positions.data_ptr();
    p.postmix_pos64 = postmix_positions.scalar_type() == torch::kLong;
    p.postmix_freqs = reinterpret_cast<const float*>(postmix_freqs.data_ptr());
    p.postmix_same_rope =
        (qnr && p.q_pos == p.postmix_pos && p.pos64 == p.postmix_pos64 &&
         p.q_freqs == p.postmix_freqs)
            ? 1
            : 0;
    p.groups = int(groups);
    p.hpg_shift = __builtin_ctz(int(T::kHeads / groups));
    p.group_major = group_major ? 1 : 0;
    p.out_q = reinterpret_cast<uint8_t*>(xq.data_ptr());
    p.out_sf = xsf.data_ptr<uint8_t>();

    const int fused_smem = Cfg<false, false, true, Dims, kFp8Mma>::kSmemBytes;
    constexpr Kernel kFusedKernels[2] = {
        pair_mla_kernel<false, false, true, Dims, kFp8Mma>,
        pair_mla_kernel<false, true, true, Dims, kFp8Mma>};
    launch_attention<T, Dims>(p, maps, ws, max_clusters, stream,
                              kFusedKernels[qnr], fused_smem, use_pdl);
    return {xq, xsf};
}

}  // namespace halops::mla::prefill_pair

namespace halops {

namespace {
bool parse_pair_mla_fp8_mma(const std::string& mma_dtype, const char* op_name) {
    if (mma_dtype == "bf16") return false;
    if (mma_dtype == "fp8_e4m3") return true;
    TORCH_CHECK(false, op_name, ": unsupported mma_dtype '", mma_dtype,
                "', expected 'bf16' or 'fp8_e4m3'");
}
}  // namespace

torch::Tensor PrefillPairMla(
    const torch::Tensor& q, const torch::Tensor& swa_k_cache,
    const torch::Tensor& swa_indices, const torch::Tensor& swa_lengths,
    const torch::Tensor& c128_k_cache, const torch::Tensor& c128_indices,
    const torch::Tensor& c128_lengths,
    const std::optional<torch::Tensor>& attn_sink, const double softmax_scale,
    const torch::Tensor& cu_seqlens, const torch::Tensor& cu_pairs,
    const bool use_pdl, const int64_t swa_shift,
    const std::optional<torch::Tensor>& q_positions,
    const std::optional<torch::Tensor>& q_freqs, const double q_norm_eps,
    const std::optional<torch::Tensor>& c128_cu_rows,
    const int64_t c128_total_rows, const std::string& mma_dtype) {
    // Model dims from q; only [64, 512] is instantiated.
    const int64_t heads = q.dim() >= 3 ? q.size(-2) : 0;
    const int64_t dim = q.dim() >= 3 ? q.size(-1) : 0;
    TORCH_CHECK(heads == mla::ModelDims::Heads && dim == mla::ModelDims::DimQ,
                "prefill_pair_mla: unsupported q dims [heads, dim] = [", heads,
                ", ", dim, "], supported: [64, 512]");
    if (parse_pair_mla_fp8_mma(mma_dtype, "prefill_pair_mla")) {
        return mla::prefill_pair::prefill_pair_mla<mla::ModelDims, true>(
            q, swa_k_cache, swa_indices, swa_lengths, c128_k_cache,
            c128_indices, c128_lengths, attn_sink, softmax_scale, cu_seqlens,
            cu_pairs, use_pdl, swa_shift, q_positions, q_freqs, q_norm_eps,
            c128_cu_rows, c128_total_rows);
    }
    return mla::prefill_pair::prefill_pair_mla<mla::ModelDims, false>(
        q, swa_k_cache, swa_indices, swa_lengths, c128_k_cache, c128_indices,
        c128_lengths, attn_sink, softmax_scale, cu_seqlens, cu_pairs, use_pdl,
        swa_shift, q_positions, q_freqs, q_norm_eps, c128_cu_rows,
        c128_total_rows);
}

std::vector<torch::Tensor> PrefillPairMlaPostmixQuant(
    const torch::Tensor& q, const torch::Tensor& swa_k_cache,
    const torch::Tensor& swa_indices, const torch::Tensor& swa_lengths,
    const torch::Tensor& c128_k_cache, const torch::Tensor& c128_indices,
    const torch::Tensor& c128_lengths,
    const std::optional<torch::Tensor>& attn_sink, const double softmax_scale,
    const torch::Tensor& cu_seqlens, const torch::Tensor& cu_pairs,
    const torch::Tensor& mix, const torch::Tensor& postmix_freqs,
    const torch::Tensor& postmix_positions, const int64_t groups,
    const bool group_major, const bool use_pdl, const int64_t swa_shift,
    const std::optional<torch::Tensor>& q_positions,
    const std::optional<torch::Tensor>& q_freqs, const double q_norm_eps,
    const std::optional<torch::Tensor>& c128_cu_rows,
    const int64_t c128_total_rows, const std::string& mma_dtype) {
    const int64_t heads = q.dim() >= 3 ? q.size(-2) : 0;
    const int64_t dim = q.dim() >= 3 ? q.size(-1) : 0;
    TORCH_CHECK(heads == mla::ModelDims::Heads && dim == mla::ModelDims::DimQ,
                "prefill_pair_mla_postmix_quant: unsupported q dims "
                "[heads, dim] = [",
                heads, ", ", dim, "], supported: [64, 512]");
    if (parse_pair_mla_fp8_mma(mma_dtype, "prefill_pair_mla_postmix_quant")) {
        return mla::prefill_pair::prefill_pair_mla_postmix_quant<
            mla::ModelDims, true>(
            q, swa_k_cache, swa_indices, swa_lengths, c128_k_cache,
            c128_indices, c128_lengths, attn_sink, softmax_scale, cu_seqlens,
            cu_pairs, mix, postmix_freqs, postmix_positions, groups,
            group_major, use_pdl, swa_shift, q_positions, q_freqs, q_norm_eps,
            c128_cu_rows, c128_total_rows);
    }
    return mla::prefill_pair::prefill_pair_mla_postmix_quant<
        mla::ModelDims, false>(
        q, swa_k_cache, swa_indices, swa_lengths, c128_k_cache, c128_indices,
        c128_lengths, attn_sink, softmax_scale, cu_seqlens, cu_pairs, mix,
        postmix_freqs, postmix_positions, groups, group_major, use_pdl,
        swa_shift, q_positions, q_freqs, q_norm_eps, c128_cu_rows,
        c128_total_rows);
}

}  // namespace halops
