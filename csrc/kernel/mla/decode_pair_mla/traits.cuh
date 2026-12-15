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

#include <cstdint>

#include "kernel/mla/decode_pair_mla/config.cuh"

namespace halops::mla::detail {

// DSA-only rope shared-memory staging buffers (empty for HCA).
template <class T, bool kDsa>
struct HcaSmemRope {};

template <class T>
struct HcaSmemRope<T, true> {
    alignas(T::kAtomBytes) uint8_t rope_kv[T::kStages][T::kDsaRopeStageBytes];
    alignas(T::kAtomBytes) uint8_t q_rope[T::kDsaQRopeBytes];
};

// Variant-specific scale staging buffers (UE8M0 for HCA, fp32 for DSA).
template <class T, bool kDsa>
struct HcaSmemScales {
    alignas(T::kChunk) uint8_t sf[T::kStages][T::kTile][T::kSfBytes];
};

template <class T>
struct HcaSmemScales<T, true> {
    alignas(T::kChunk) float dsa_sc[T::kStages][T::kTile][T::kDsaScales / 2];
};

// Shared-memory layout shared by HCA and DSA decode kernels.
template <class T>
struct HcaSmem : HcaSmemRope<T, T::kDsa> {
    alignas(T::kAtomBytes) uint8_t kv[T::kStages][T::kStageBytes];
    alignas(T::kAtomBytes) uint8_t p[2][T::kHeads * T::kRowPitch];
    alignas(T::kAtomBytes) uint8_t qo_stage[2][T::kQBoxBytes];
    alignas(T::kChunk) float xchg[T::kWarpGroup][T::kHalf];
    HcaSmemScales<T, T::kDsa> scales;
    uint32_t valid[T::kStages][T::kIndexWarps];
    float red[T::kWarpGroup];
    float2 ml[2][T::kWarpGroup];
    int start[3];
    int4 unit_lens[HcaSchedModel::kTableUnits];
    int total;
    int wstart;
    int cap;
    int overhead;
    int sched;
    int comb;
    int n_mj;
    int4 mj[2];
    uint64_t q_full, q_empty, o_full, o_empty[2], merge_full[T::kMergeBuf];
    uint64_t qs_full;
    uint64_t ml_full[2], ml_empty[2];
    uint64_t raw_full[T::kStages], kv_full[T::kStages], kv_empty[T::kStages];
    uint64_t s_full[2], s_empty[2], p_full[2], pv_done[2];
    uint32_t tmem_base;
};

enum class WindowLayout { None, PerQuery, PerRequest };

// Complete decode kernel configuration binding format, tuning, and SMEM layout.
template <class Fmt, bool kDsaV, bool kFuseV = !kDsaV,
          WindowLayout kWindow = WindowLayout::None, bool kSharedTopkV = false>
struct HcaCfg : HcaCfgBase<Fmt, kDsaV, kFuseV> {
    static constexpr bool kDsaSwa = kWindow != WindowLayout::None;
    static constexpr bool kSharedSwa = kWindow == WindowLayout::PerRequest;
    static_assert(!kDsaSwa || kDsaV);
    static_assert(!kSharedSwa || kSharedTopkV);
    static constexpr bool kSharedTopk = kSharedTopkV;
    using Base = HcaCfgBase<Fmt, kDsaV, kFuseV>;
    using Smem = HcaSmem<Base>;
    static constexpr int kSmemBytes = sizeof(Smem) + Base::kAtomBytes;
    static_assert(kSmemBytes <= Sm100::SmemPerCtaMax,
                  "HCA/DSA SMEM exceeds SM100 per-CTA capacity");
};

using PairedPlanar = HcaCfg<DecodeFormat, false>;
using SharedPlanar =
    HcaCfg<DecodeFormat, false, true, WindowLayout::None, true>;
using PairedInline = HcaCfg<DecodeFormat, true>;
using SharedInline =
    HcaCfg<DecodeFormat, true, false, WindowLayout::None, true>;
using InlineWindow = HcaCfg<DecodeFormat, true, false, WindowLayout::PerQuery>;
using SharedInlineWindow =
    HcaCfg<DecodeFormat, true, false, WindowLayout::PerQuery, true>;
using SharedInlineBoth =
    HcaCfg<DecodeFormat, true, false, WindowLayout::PerRequest, true>;

// Per-CTA FP8/RoPE chunk counts for HCA in-place dequantization.
template <class C, int kCta>
struct HcaDequantPlan {
    static constexpr int kFp8Chunks =
        (kCta == 0 ? C::kHalfDims : C::kNopeBytes1) / C::kChunk;
    static constexpr int kFp8Loads = C::kTile * kFp8Chunks / C::kWarpGroup;
    static constexpr int kRopeChunks =
        kCta == 0 ? 0 : (C::kRowBytes - C::kNope) / C::kChunk;
    static constexpr int kRopeLoads = C::kTile * kRopeChunks / C::kWarpGroup;
};

}  // namespace halops::mla::detail
