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

#include <cutlass/arch/barrier.h>
#include <cutlass/numeric_types.h>

#include <cstdint>

#include "kernel/mla/mla_traits.cuh"

namespace halops::mla::wide_sparse {

using bf16 = cutlass::bfloat16_t;
using TransacBar = cutlass::arch::ClusterTransactionBarrier;
using NamedBar = cutlass::arch::NamedBarrier;

// Wide sparse MLA geometry (h_q=64, d_c=512, d_lowrank=128, d_rope=64).
struct WideMlaDims {
    static constexpr int kHeads = ModelDims::Heads;  // 64
    static constexpr int kDimC = 512;
    static constexpr int kDimLowrank = 128;
    static constexpr int kDimRope = ModelDims::DimRope;  // 64
    static constexpr int kDimV = kDimC + kDimLowrank;    // 640
    static constexpr int kDimQk = kDimV + kDimRope;      // 704

    // Inline FP8 KV cache row: 512 e4m3 + 4 fp32 scales (16 B) + 64 bf16 rope.
    static constexpr int kFp8ScaleGroups = 4;
    static constexpr int kFp8ScaleBytes = kFp8ScaleGroups * sizeof(float);
    static constexpr int kFp8RopeOffset = kDimC + kFp8ScaleBytes;  // 528
    static constexpr int kFp8RowBytes =
        kFp8RopeOffset + kDimRope * sizeof(bf16);  // 656

    static constexpr int kFp8LowrankBytes = kDimLowrank + sizeof(float);  // 132

    // C4A8 Full4 FP4 KV planes (328 B/token):
    //   codes: [N, 256] uint8 (512 e2m1, channel 2j in low nibble)
    //   s16:   [N, 32]  uint8 (32 e4m3 per-16-channel scales)
    //   ts:    [N]      float32 (per-token scale; eff_scale = e4m3(s16) * ts)
    //   rope:  [36 * N] uint8 ([N, 32] e2m1 codes + [N, 4] e4m3 scales in H64)
    static constexpr int kFp4CodeBytes = kDimC / 2;            // 256
    static constexpr int kFp4ScaleGroups = kDimC / 16;         // 32
    static constexpr int kFp4RopeCodeBytes = kDimRope / 2;     // 32
    static constexpr int kFp4RopeScaleBytes = kDimRope / 16;   // 4
    static constexpr int kFp4RopeBytes =
        kFp4RopeCodeBytes + kFp4RopeScaleBytes;                // 36

    static constexpr int kRawCSmemStride = kDimC + 64;             // 576 B
    static constexpr int kRawZSmemStride = kDimLowrank + 64;       // 192 B
    static constexpr int kRawZRowBytes =
        ((kFp8LowrankBytes + 15) / 16) * 16;  // 144 B (matches 16B-aligned row)
    static constexpr int kRawZGroupSmemStride =
        ((Sm100::Gather4Rows * kRawZRowBytes + 127) / 128) * 128;  // 640 B
    static constexpr int kRawFp4CSmemStride = kFp4CodeBytes + 32;  // 288 B

    static constexpr int kBlockTopk = 32;
    static constexpr int kMaxSplits = 64;
    static constexpr float kMaxInitVal = -1e30f;
    static constexpr float kRescaleThreshold = 6.0f;

    static_assert(kHeads == 64, "wide sparse MLA requires 64 query heads");
    static_assert(kDimRope == 64, "wide sparse MLA requires 64 RoPE dims");
    static_assert(kFp8RowBytes == 656, "unexpected inline FP8 KV row size");
    static_assert(kRawCSmemStride % 128 == 64 &&
                      (4 * kRawCSmemStride) % 128 == 0 &&
                      kBlockTopk * kRawCSmemStride <=
                          kBlockTopk * kDimC * static_cast<int>(sizeof(bf16)),
                  "kRawCSmemStride must be bank-conflict-free and fit in k_c");
    static_assert(kRawZSmemStride % 128 == 64 &&
                      (4 * kRawZSmemStride) % 128 == 0 &&
                      kBlockTopk * kRawZSmemStride <=
                          kBlockTopk * kDimLowrank *
                              static_cast<int>(sizeof(bf16)),
                  "kRawZSmemStride must be bank-conflict-free and fit in k_z");
    static_assert(
        kRawZRowBytes >= kFp8LowrankBytes && kRawZRowBytes % 16 == 0 &&
            kRawZGroupSmemStride % 128 == 0 &&
            kRawZGroupSmemStride >= Sm100::Gather4Rows * kRawZRowBytes &&
            (kBlockTopk / Sm100::Gather4Rows) * kRawZGroupSmemStride <=
                kBlockTopk * kDimLowrank * static_cast<int>(sizeof(bf16)),
        "kRawZRowBytes/kRawZGroupSmemStride must preserve 128B "
        "gather4 SMEM alignment and fit in k_z");
    static_assert(
        kRawFp4CSmemStride % 16 == 0 && (4 * kRawFp4CSmemStride) % 128 == 0 &&
            kBlockTopk * kRawFp4CSmemStride <=
                (kBlockTopk * kDimC * static_cast<int>(sizeof(bf16))) / 2,
        "FP4 raw codes must fit in the lower half of k_c");
};

enum class LowrankMode : int {
    kBf16 = 0,
    kFp8 = 1,
};

enum class Fp4LowrankMode : int {
    kBf16 = 0,
    kFp8Tma = 1,
    kFp8Ldg = 2,
};

// Shared TMEM column map across decode and prefill (total 512 columns).
struct TmemCols {
    static constexpr uint32_t kOC = 0;     // 256 cols: O[:, 0:512]
    static constexpr uint32_t kOZ = 256;   //  64 cols: O[:, 512:640]
    static constexpr uint32_t kQC = 320;   // 128 cols: Q[:, 0:512]
    static constexpr uint32_t kQC0 = 320;  //  64 cols: Q[:, 0:256]
    static constexpr uint32_t kQC1 = 384;  //  64 cols: Q[:, 256:512]
    static constexpr uint32_t kQZ = 448;   //  32 cols: Q[:, 512:640]
    static constexpr uint32_t kP = 480;    //  32 cols: P (QK logits)
    static constexpr uint32_t kTotal = Sm100::TmemColumns;
};

struct NamedBarIds {
    static constexpr uint32_t kWg0Sync = 1;
    static constexpr uint32_t kWg0Warp02 = 2;
    static constexpr uint32_t kWg0Warp13 = 3;
    static constexpr uint32_t kWg2Sync = 4;
};

struct DecodeConfig {
    static constexpr int kNumBufs = 4;
    static constexpr int kNumIndexBufs = 6;
    static constexpr int kNumThreads = 3 * KernelBase::ThreadsPerWarpGroup;
    static constexpr int kSoftmaxRegs = 232;
    static constexpr int kAuxRegs = 80;
    static constexpr int kDequantRegs = 192;
};

struct PrefillConfig {
    static constexpr int kNumBufs = 4;
    static constexpr int kNumIndexBufs = 6;
    static constexpr int kNumThreads = 2 * KernelBase::ThreadsPerWarpGroup;
    static constexpr int kSoftmaxRegs = 232;
    static constexpr int kAuxRegs = 184;
};

}  // namespace halops::mla::wide_sparse
