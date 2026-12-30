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

#include <cstdint>

#include "kernel/mla/prefill_pair_mla_traits.cuh"

namespace halops::mla::prefill_pair {

// kQst: Q staging buffers (2 rounds for bf16 out, 3 rounds for fused postmix
// where round 3 lands in sm.pm.stage2 during FP8 output writes).
template <class T, bool kQst, int kQStages = 2>
struct QBufs {};
template <class T, int kQStages>
struct QBufs<T, true, kQStages> {
    alignas(T::kAtomBytes)
        uint8_t q_stage[kQStages][2][T::kQBoxBytes];  // [stage][dims half]
};

// kPostmix: [64, 64] VHA mix matrix + second 16 KB quarter buffer for 2-CTA
// UMMA.
template <class T, bool kPostmix>
struct MixBuf {};
template <class T>
struct MixBuf<T, true> {
    alignas(T::kAtomBytes) uint8_t mix[T::kHeads * T::kRowPitch];
    alignas(T::kAtomBytes) uint8_t stage2[2][T::kQBoxBytes];
};

template <class T, bool kQst, bool kPostmix = false>
struct PairMlaSmemT {
    alignas(T::kAtomBytes) uint8_t kv[T::kKvStages][T::kStageBytes];
    alignas(T::kAtomBytes) uint8_t p[2][T::kHeads * T::kRowPitch];
    alignas(T::kAtomBytes) uint8_t qo_stage[2][T::kQBoxBytes];  // [dims half]
    MixBuf<T, kPostmix> pm;
    QBufs<T, kQst, (kQst && kPostmix) ? 3 : 2> qb;
    alignas(T::kChunk) float xchg[T::kWarpGroup][T::kHalf];
    alignas(T::kChunk) float qfreq[2][T::kQRopeDims];  // kQnr/kPostmix: per
                                                       // unit parity RoPE
    float rs[2][T::kHeads];  // kQnr: scale_log2 / rms per head and unit parity
    // bit j of word w: key 32w + j is valid for this CTA's token / has a row
    uint32_t valid[T::kIdxStages][T::kIndexWarps];
    uint32_t any[T::kIdxStages][T::kIndexWarps];
    float red[T::kWarpGroup];
    float2 ml[2][T::kWarpGroup];  // per unit parity: row max, partial row sum
    int start[3];                 // first pair, its first tile, tile count
    int end_pair;                 // exclusive end pair (kQst && kPostmix)
    // lengths of the range's pairs from start[0]
    int4 unit_lens[PairSchedTraits::kTableUnits];
    int wstart;  // stream position of the range's first pair's first tile
    int sched;   // clusters actually scheduled this launch (<= p.clusters)
    int dense;   // every scheduled cluster's range is non-empty
    // cluster c: tiles [bound[c], bound[c + 1])
    int bound[PairSchedTraits::kMaxClusters + 1];
    uint64_t q_full, q_empty, o_full, o_empty[2], merge_full[T::kMergeBuf];
    uint64_t qs_full;  // a Q round landed in qo_stage (not used by kQst)
    uint64_t qb_full[2];
    uint64_t pm_stage_ready, pm_done[2];
    uint64_t ml_full[2], ml_empty[2];
    uint64_t rs_full[2];  // kQnr: rs[b] written
    uint64_t idx_full[T::kIdxStages], idx_empty[T::kIdxStages];
    uint64_t raw_full[T::kKvStages], kv_full[T::kKvStages],
        kv_empty[T::kKvStages];
    uint64_t s_full[2], s_empty[2], p_full[2], pv_done[2];
    uint32_t tmem_base;
};

// kQst: Q buffers for short pairs; kQnr: fused q_norm_rope;
// kPostmix: fused inverse_rope + VHA postmix + MXFP8 quant.
template <bool kQstV, bool kQnrV, bool kPostmixV = false,
          class Dims = ModelDims>
struct Cfg : PairMlaTraits<Dims, KvFmtFp8, (kQstV && kPostmixV) ? 3 : 4> {
    using Traits = PairMlaTraits<Dims, KvFmtFp8, (kQstV && kPostmixV) ? 3 : 4>;
    static constexpr bool kQst = kQstV;
    static constexpr bool kQnr = kQnrV;
    static constexpr bool kPostmix = kPostmixV;
    using Smem = PairMlaSmemT<Traits, kQstV, kPostmixV>;
    static constexpr int kSmemBytes = sizeof(Smem) + Traits::kAtomBytes;
    static_assert(kSmemBytes <= Sm100::SmemPerCtaMax);
};

struct PairMlaMaps {
    CUtensorMap bf16;  // the bf16 workspace rows
    CUtensorMap q;    // q rows (token x head), 64-dim swizzled boxes of 64 rows
    CUtensorMap out;  // out rows, boxes as for q
};

// A split pair for the combine kernel: first token, has b, stream tiles (wn
// 0: none).
struct MergeJob {
    int a, has_b, w0, wn;
};

// The attention ABI: only the validated bf16 workspace rows are read.
struct PairMlaParams {
    // [T] per token: its first workspace row of the segment.
    const int* row0[2];  // [0] c128, [1] SWA (oldest first)
    const int* len[2];   // [T] its key count
    const __nv_bfloat16* q;
    const float* sink;
    __nv_bfloat16* out;
    float* o_part;    // [2 * clusters][2][kPlanes][128][4] normalized partial O
    float* lse_part;  // [2 * clusters][2][64] their log2 sums
    int* counter;     // [clusters][2] parts published of a cluster's split pair
    int tokens;
    // [R + 1] token and pair offsets of the requests; tokens are paired
    // within a request, not globally.
    const int* cu_seqlens;
    const int* cu_pairs;
    int n_req;
    // Position gap of a pair's tokens: a's SWA list is b's shifted by it.
    int swa_shift;
    int clusters;  // clusters launched
    // Few pairs: every part writes its partial, the combine kernel merges.
    int combine;
    MergeJob* jobs;  // [clusters] by first cluster when combine
    int* total_g;    // the stream's tile total, for cluster_of in combine
    int* sched_g;    // clusters scheduled (sched), for the combine kernel
    float scale_log2;
    // kQnr: raw q projection, token stride q_stride.
    int64_t q_stride;
    const void* q_pos;  // [T] int64 (pos64) or int32
    int pos64;
    const float* q_freqs;  // [max_pos, 64] fp32, (re, im) interleaved
    float q_eps;
    // kPostmix: fused inverse_rope + [64, 64] postmix + MXFP8 quant.
    const __nv_bfloat16* mix;
    const void* postmix_pos;
    int postmix_pos64;
    const float* postmix_freqs;
    int postmix_same_rope;
    int groups;
    int hpg_shift;
    int group_major;
    uint8_t* out_q;
    uint8_t* out_sf;
};

// Native predq: both quantized KV pools (FP8/FP4) and the workspace it fills.
struct PredqParams {
    const int* idx[2];  // [0] c128, [1] SWA: [T, ld] token indices
    const int* len[2];
    int ld[2];
    const uint8_t* pool[2];
    int64_t pool_stride[2];
    int page_shift[2];  // log2 of the tokens per page
    int64_t pool_tokens[2];
    // c128_base[t] is token t's first row in c128_bf.  When c128_cu_rows is
    // set, request r owns [c128_cu_rows[r], c128_cu_rows[r + 1]) (tile-aligned
    // ragged packing); otherwise each request owns c128_rows uniform rows.
    const int* c128_cu_rows;
    int c128_total_rows;
    int c128_rows;  // rows per request when c128_cu_rows == nullptr
    __nv_bfloat16* c128_bf;
    int* c128_base;     // [T]
    int* c128_eff_len;  // [T] effective c128 key count (empty history -> 0)
    int swa_rows;  // T * shift + R * (SWA width - shift), not T * SWA width
    __nv_bfloat16* swa_bf;
    int* swa_base;  // [T] oldest-first starts in the unified workspace
    int tokens;
    const int* cu_seqlens;
    int n_req;
    int swa_shift;
};

}  // namespace halops::mla::prefill_pair
