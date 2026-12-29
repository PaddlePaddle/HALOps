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

#include <cuda_bf16.h>

#include <cstdint>
#include <cute/arch/copy_sm90_desc.hpp>

#include "kernel/mla/mla_traits.cuh"

namespace halops::mla::prefill_pair {

// KV cache row formats.  Per page: page_size code rows of kRowBytes, then
// their kSfBytes scale rows.
// FP8: 448 e4m3 nope + 64 bf16 rope, one UE8M0 scale per 64 nope dims.
struct KvFmtFp8 {
    static constexpr bool kFp4 = false;
    static constexpr int kRowBytes = ModelDims::KvRowBytes;
    static constexpr int kSfBytes = KvCacheLayout::ScaleSlotBytes;
    static constexpr int kQuantTile = KvCacheLayout::NopeQuantBlock;
};

// FP4: all 512 dims packed e2m1, one e4m3 scale per 16 dims.
struct KvFmtFp4 {
    static constexpr bool kFp4 = true;
    static constexpr int kQuantTile = 16;
    static constexpr int kRowBytes = ModelDims::DimQ / 2;
    static constexpr int kSfBytes = ModelDims::DimQ / kQuantTile;
};

template <class KvFmt>
inline constexpr int kPoolRowBytes = KvFmt::kRowBytes + KvFmt::kSfBytes;

// Kernel constants for model dims Dims (only 64 heads x 512 dims).
template <class Dims_ = ModelDims, class KvFmt_ = KvFmtFp8,
          bool kFp8Mma_ = false>
struct PairMlaTraits {
    using Dims = Dims_;
    using KvFmt = KvFmt_;
    static constexpr bool kFp8Mma = kFp8Mma_;
    static constexpr int kElemBytes =
        kFp8Mma ? 1 : int(sizeof(__nv_bfloat16));

    static constexpr int kHeads = Dims::Heads;
    static constexpr int kDim = Dims::DimQ;
    static constexpr int kNope = Dims::DimNope;
    static constexpr int kRowBytes = KvFmt::kRowBytes;
    static constexpr int kSfBytes = KvFmt::kSfBytes;
    static constexpr int kQuantTile = KvFmt::kQuantTile;
    static constexpr bool kFp4 = KvFmt::kFp4;
    // Workspace TMA box width: one SW128 row, not the cache quant tile.
    static constexpr int kBlockDims = Sm100::Sw128Bytes / kElemBytes;
    static constexpr int kBf16Mant = 7;
    static constexpr int kQRopeDims = kDim - kNope;
    // CTA c holds dims [kHalfDims * c, +kHalfDims) of every key.
    static constexpr int kHalfDims = kDim / 2;

    static constexpr int kTile = 64;
    static constexpr int kHalf = kTile / 2;
    static constexpr int kLocalBlocks = kHalfDims / kBlockDims;
    static constexpr int kRowPitch = Sm100::Sw128Bytes;
    static constexpr int kPRowPitch = kFp8Mma ? 64 : Sm100::Sw128Bytes;
    static constexpr int kAtomBytes = Sm100::Sw128AtomBytes;
    static constexpr int kAtomRows = kAtomBytes / kRowPitch;
    static constexpr int kChunk = 16;
    static constexpr int kQElemsPerChunk = kChunk / int(sizeof(__nv_bfloat16));
    static constexpr int kElemsPerChunk = kChunk / kElemBytes;
    static constexpr int kBlockBytes = kTile * kRowPitch;
    static constexpr int kStageBytes = kLocalBlocks * kBlockBytes;

    static constexpr int kUmmaK = kFp8Mma ? 32 : 16;
    static constexpr int kKStepBytes = kUmmaK * kElemBytes;
    static constexpr int kTmemQStep = kUmmaK * kElemBytes / 4;
    static constexpr int kKStepsPerBlock = kBlockDims / kUmmaK;
    static constexpr int kQkSteps = kHalfDims / kUmmaK;
    static constexpr int kPvSteps = kTile / kUmmaK;
    static constexpr int kPvN = Sm100::UmmaMaxN;
    static constexpr int kPvMmas = kDim / kPvN;
    static constexpr int kPvBlocksPerMma = kLocalBlocks / kPvMmas;

    static constexpr int kKvStages = kFp8Mma ? 8 : 4;
    static constexpr int kPBufs = kFp8Mma ? 4 : 2;
    // Merge ring: KV-stage boxes a split pair's parts stream through.
    static constexpr int kMergeBuf = 4;
    static constexpr int kIdxStages = 8;
    static constexpr int kIndexDepth = 4;

    static constexpr int kWarp = KernelBase::WarpSize;
    static constexpr int kWarpGroup = KernelBase::ThreadsPerWarpGroup;
    static constexpr int kWarpsPerGroup = KernelBase::WarpsPerWarpGroup;
    static constexpr int kIndexWarps = kTile / kWarp;
    static constexpr int kThreads = 4 * kWarpGroup;
    static constexpr int kQkWarp = 12, kPvWarp = 13, kIndexWarp = 14,
                         kAllocWarp = 15;
    static constexpr int kSoftmaxRegs = kFp8Mma ? 184 : 152,
                         kQoRegs = kFp8Mma ? 240 : 200,
                         kRelayRegs = kFp8Mma ? 24 : 104,
                         kAuxRegs = kFp8Mma ? 64 : 56;

    static constexpr int kTmemCols = Sm100::TmemColumns;
    static constexpr int kTmemO = 0;
    static constexpr int kTmemQ = kHalfDims;
    static constexpr int kTmemQCols = kHalfDims * kElemBytes / 4;
    static constexpr int kQBufs = kFp8Mma ? 2 : 1;
    static constexpr int kTmemS = kTmemQ + kQBufs * kTmemQCols;
    static constexpr int kTmemSCols = kTile;
    static constexpr int kTmemLd = 32;

    static constexpr uint16_t kBothCtas = 0b11;
    // Named barriers: softmax partner warps (1..2) and Q/O (4).
    static constexpr uint32_t kPairBar = 1, kQoBar = 4;

    static constexpr float kMaxInit = -1e30f;
    // Lazy rescale: O is rescaled when a row max grows by more than 2^kRescaleLog2.
    static constexpr float kRescaleLog2 = kFp8Mma ? 4.0f : 6.0f;
    // FP8 P exponent offset: kRescaleLog2 + kPExpOffset = 8 <= log2(448).
    static constexpr float kPExpOffset = kFp8Mma ? 4.0f : 0.0f;
    // Power-of-2 KV prescale in predq (pulls RoPE subnormals into normal e4m3).
    static constexpr float kKvScale = kFp8Mma ? 4.0f : 1.0f;
    static constexpr int kKvScaleShift = kFp8Mma ? 2 : 0;

    // Q and O boxes: 64 dims x the 64 heads of a token, 128-byte swizzled.
    static constexpr int kQBoxDims = 64;
    static constexpr int kQBoxBytes =
        kHeads * kQBoxDims * sizeof(__nv_bfloat16);
    static constexpr int kChunksPerBox =
        kQBoxDims * sizeof(__nv_bfloat16) / kChunk;
    static constexpr int kQoRounds = kHalfDims / kQBoxDims;
    static_assert(kQoRounds == 4, "fetch_q2: two Q buffers, rounds 0..3");
    // A Q/O thread's Q slice (one TMEM lane), in 16-byte vectors.
    static constexpr int kQVecs =
        kHalfDims * sizeof(__nv_bfloat16) / sizeof(uint4);
    // O leaves through qo_stage by TMA, a round of 64 dims per box.
    static constexpr int kRoundWords = kQBoxDims / 2;
    // kQnr: lanes 0..15 of warp 1 copy a unit's 64 RoPE floats into sm.qfreq.
    static constexpr int kFreqLanes = kQRopeDims * sizeof(float) / kChunk;
    static constexpr int kFreqT0 = kWarp;

    // o_part plane p holds columns [4p, 4p + 4) of every lane.
    static constexpr int kPlaneCols = 4;
    static constexpr int kPlanes = kHalfDims / kPlaneCols;
    static constexpr int kPlaneBytes = kWarpGroup * kPlaneCols * sizeof(float);
    static constexpr int kPartBoxPlanes = 16;  // planes per 32 KB bulk copy
    static constexpr int kPartBoxes = kPlanes / kPartBoxPlanes;
    // TMEM columns of O released to the next unit's first PV at a time.
    static constexpr int kOHalf = kPvN / 2;
    static constexpr int kMergeCols = 32;  // TMEM columns per step of the merge
    // Added by a merger that finds a part missing; the last part merges.
    static constexpr int kDeferred = 1 << 16;
    // Combine kernel: warp groups per block.
    static constexpr int kCombSplit = 4;

    static constexpr uint64_t kKvL2Hint =
        uint64_t(cute::TMA::CacheHintSm90::EVICT_FIRST);
    // The bf16 c128 rows are read by every pair of a request: evict-normal.
    static constexpr uint64_t kBf16L2Hint =
        uint64_t(cute::TMA::CacheHintSm90::EVICT_NORMAL);

    static_assert(kHeads == 64 && 2 * kHeads == kWarpGroup,
                  "a warp group's TMEM lanes hold 64 heads x 2 dims halves");
    static_assert(Dims::DimV == kDim && kDim == 512,
                  "TMEM holds O (256 columns), Q (128 or 2 x 64) and S (2 x 64)");
    static_assert(kTmemS + 2 * kTmemSCols <= kTmemCols);
    static_assert(kQRopeDims == 64 && kNope > kHalfDims,
                  "CTA 1 holds the rope dims in its last block");
    static_assert(kFp4
                      ? kRowBytes * 2 == kDim && kDim / kQuantTile == kSfBytes
                      : kRowBytes == kNope + kQRopeDims * sizeof(__nv_bfloat16),
                  "cache row layout");
    static_assert(kMergeBuf <= kKvStages);
    static_assert(kPBufs <= 4 && (kPBufs & (kPBufs - 1)) == 0 &&
                  kPBufs <= kKvStages);
    static_assert(kSoftmaxRegs + kQoRegs + kRelayRegs + kAuxRegs ==
                  4 * kWarpGroup);
};

// Persistent schedule: tile stream split over the clusters.
struct PairSchedTraits {
    // Pair lengths of a range kept in shared memory.
    static constexpr int kTableUnits = 32;
    static constexpr int kMaxClusters = 128;  // scheduled clusters (SMs / 2)
    static constexpr int kDefaultTpc = 3;     // tiles per cluster when combine
    // Pairs of at most this many tiles run the kQst kernels.
    static constexpr int kQstMaxTiles = 5;
    // Schedule cost of an n-tile pair in quarter tiles: 4 n plus a fixed cost.
    static constexpr int kPairFixQst = 24;
    static constexpr int kPairFix = 24;
    static constexpr int kPairFixFp8 = 48;
    static constexpr int kTileCost = 4;
};

// Pre-dequant (predq_kernel) launch shape.
struct PredqTraits {
    static constexpr int kThreads = 256;
    static constexpr int kWarps = kThreads / KernelBase::WarpSize;
};

}  // namespace halops::mla::prefill_pair
