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
#include <cute/config.hpp>

#include "kernel/mla/mla_traits.cuh"

namespace halops::mla::detail {

// Model and KV-cache layout dimensions for HCA and DSA decode attention.
template <int kHeads_, int kDim_, int kNope_, int kRowBytes_, int kSfBytes_,
          int kDsaNope_, int kDsaRope_, int kDsaScaleGroup_>
struct HcaFormat {
    static constexpr int kHeads = kHeads_;
    static constexpr int kDim = kDim_;
    static constexpr int kNope = kNope_;
    static constexpr int kRowBytes = kRowBytes_;
    static constexpr int kSfBytes = kSfBytes_;
    static constexpr int kHalfDims = kDim / 2;
    static constexpr int kNopeBytes1 = kNope - kHalfDims;

    static constexpr int kDsaNope = kDsaNope_;
    static constexpr int kDsaRope = kDsaRope_;
    static constexpr int kDsaQk = kDsaNope + kDsaRope;
    static constexpr int kDsaScaleGroup = kDsaScaleGroup_;
    static constexpr int kDsaScales = kDsaNope / kDsaScaleGroup;
    static constexpr int kDsaScaleBytes = kDsaScales * sizeof(float);
    static constexpr int kDsaRopeBytes = kDsaRope * sizeof(__nv_bfloat16);
    static constexpr int kDsaRowBytes =
        kDsaNope + kDsaScaleBytes + kDsaRopeBytes;
    static constexpr int kDsaNopeHalf = kDsaNope / 2;
    static constexpr int kDsaScaleOff = kDsaNope;
    static constexpr int kDsaRopeOff = kDsaNope + kDsaScaleBytes;
    static constexpr int kDsaQRopeBytes =
        kHeads * kDsaRope * sizeof(__nv_bfloat16);

    static_assert(kDim % 2 == 0, "head dim must split evenly across 2 CTAs");
    static_assert(kDsaNope == kDim, "DSA latent dim must match output dim");
    static_assert(kDsaNope % kDsaScaleGroup == 0,
                  "DSA latent dim must be divisible by scale group");

    CUTE_HOST_DEVICE static constexpr int raw_pitch(int cta) {
        return cta == 0 ? kHalfDims : kRowBytes - kHalfDims;
    }
};

using DefaultHcaFormat = HcaFormat<64, 512, 448, 576, 8, 512, 64, 128>;

// Host/device scheduling and split-KV cost-model parameters.
struct HcaSchedModel {
    static constexpr int kNoCap = 0x7fffffff;
    static constexpr int kDefaultSmax = 6;
    static constexpr int kCapFloor = 8;
    static constexpr int kDefaultTpc = 3;
    static constexpr int kTableUnits = 32;
    static constexpr int kKeep = 2;

    static constexpr int kEffLegacy = 0;
    static constexpr int kEffWide = 1;
    static constexpr int kEffAuto = 2;
    static constexpr int kEffSpread = 3;
    static constexpr int kEffMulHca = 2;
    static constexpr int kEffMulDsa = 8;
    static constexpr int kSpreadMinGain = 6;

    static constexpr int kCuBase = 1005;
    static constexpr int kCuTile = 114;
    static constexpr int kCuPair = 3;
    static constexpr int kC0Base = 1410;
    static constexpr int kC0Tile = 116;
    static constexpr int kC0Pair = 11;
    static constexpr int kC1Base = 1540;
    static constexpr int kC1Tile = 124;
    static constexpr int kC1Pair = 15;

    static constexpr int kD0Base = 1362;
    static constexpr int kD0Tile = 115;
    static constexpr int kD0Pair = 14;
    static constexpr int kD1Base = 1813;
    static constexpr int kD1Tile = 116;
    static constexpr int kD1Pair = 14;
    static constexpr int kD3Base = 1417;
    static constexpr int kD3Tile = 119;
    static constexpr int kD3Pair = 8;
    static constexpr float kD3FanIn = 164.5f;

    static constexpr int kKsMinParts = 3;
    static constexpr float kKsMinPartsF = 3.0f;
    static constexpr float kKsBase = 0.077f;
    static constexpr float kKsSlope = 0.062f;
    static constexpr float kKsTileCost = 1.17f;
    static constexpr float kKsIntPenalty = 1.8f;
    static constexpr float kKsIntTol = 1e-3f;
    static constexpr float kKsMargin = 0.3f;
    static constexpr float kKsCeilEps = 0.01f;

    static constexpr int kUnfusedScale = 4;
    static constexpr int kUnfusedPair = 3;
    static constexpr int kUnfusedBias = 8;
};

// Kernel tuning, warp-role, TMEM, barrier, and merge configuration.
template <class Fmt, bool kDsaV, bool kFuseV = !kDsaV>
struct HcaCfgBase : Fmt {
    using Format = Fmt;
    static constexpr bool kDsa = kDsaV;
    static constexpr bool kFuse = kFuseV;

    static constexpr int kBf16Mant = 7;
    static constexpr int kBlockDims = KvCacheLayout::NopeQuantBlock;
    static constexpr int kHcaTile = 64;
    static constexpr int kDsaTile = 64;
    static constexpr int kTile = kDsaV ? kDsaTile : kHcaTile;
    static constexpr int kHalf = kTile / 2;
    static constexpr int kLocalBlocks = Fmt::kHalfDims / kBlockDims;

    static constexpr int kAtomRows = 8;
    static constexpr int kAtomBytes = Sm100::Sw128AtomBytes;
    static constexpr int kRowPitch = kAtomBytes / kAtomRows;
    static constexpr int kChunk = 16;
    static constexpr int kChunkWords = kChunk / sizeof(uint32_t);
    static constexpr int kElemsPerChunk = kChunk / sizeof(__nv_bfloat16);
    static constexpr int kChunksPerBlock = kBlockDims / kChunk;
    static constexpr int kBlockBytes = kTile * kRowPitch;
    static constexpr int kStageBytes = kLocalBlocks * kBlockBytes;

    static constexpr int kUmmaK = 16;
    static constexpr int kUmmaAddrShift = 4;
    static constexpr int kInstrDescShift = 32;
    static constexpr int kKStepBytes = kUmmaK * sizeof(__nv_bfloat16);
    static constexpr int kKStepsPerBlock = kBlockDims / kUmmaK;
    static constexpr int kQkSteps = Fmt::kHalfDims / kUmmaK;
    static constexpr int kPvSteps = kTile / kUmmaK;
    static constexpr int kPvN = Sm100::UmmaMaxN;
    static constexpr int kPvMmas = Fmt::kDim / kPvN;
    static constexpr int kPvBlocksPerMma = kLocalBlocks / kPvMmas;
    static constexpr int kDsaRopeSteps = Fmt::kDsaRope / kUmmaK;
    static constexpr int kDsaRopeStageBytes =
        kTile * Fmt::kDsaRope * sizeof(__nv_bfloat16);

    static constexpr int kHcaKvStages = 5;
    static constexpr int kDsaKvStages = 4;
    static constexpr int kStages = kDsaV ? kDsaKvStages : kHcaKvStages;
    static constexpr int kMergeBuf = 4;
    static constexpr int kMergeShared = 1 << 16;
    static_assert(kMergeBuf <= kStages, "merge ring exceeds KV stages");

    static constexpr int kIdxStages = 8;
    static constexpr int kIndexDepth = 4;
    static constexpr int kGather = Sm100::Gather4Rows;
    static constexpr int kWarp = KernelBase::WarpSize;
    static constexpr int kWarpGroup = KernelBase::ThreadsPerWarpGroup;
    static constexpr int kWarpsPerGroup = KernelBase::WarpsPerWarpGroup;
    static constexpr int kIndexWarps = kTile / kWarp;
    static constexpr int kGroupsPerWarp = kWarp / kGather;
    static constexpr int kThreads = 4 * kWarpGroup;
    static constexpr int kQkWarp = 12;
    static constexpr int kPvWarp = 13;
    static constexpr int kIndexWarp = 14;
    static constexpr int kAllocWarp = 15;
    static constexpr int kSoftmaxRegs = 152;
    static constexpr int kQoRegs = 200;
    static constexpr int kDequantRegs = 104;
    static constexpr int kAuxRegs = 56;
    static_assert(kSoftmaxRegs + kQoRegs + kDequantRegs + kAuxRegs == 4 * 128,
                  "warpgroup register budgets must sum to 512");

    static constexpr int kTmemCols = Sm100::TmemColumns;
    static constexpr int kTmemO = 0;
    static constexpr int kTmemQ = Fmt::kHalfDims;
    static constexpr int kTmemS = kTmemQ + Fmt::kHalfDims / 2;
    static constexpr int kTmemSCols = kTile;
    static constexpr int kTmemLd = 32;
    static constexpr int kTmemRowShift = 16;
    static constexpr uint16_t kBothCtas = 0b11;

    static constexpr uint32_t kPairBar = 1;
    static constexpr uint32_t kDequantBar = 3;
    static constexpr uint32_t kQoBar = 4;
    static constexpr uint32_t kMergeBar = 5;
    static constexpr float kMaxInit = -1e30f;
    static constexpr float kRescaleLog2 = 6.0f;

    static constexpr int kQBoxDims = 64;
    static constexpr int kQBoxBytes =
        Fmt::kHeads * kQBoxDims * sizeof(__nv_bfloat16);
    static constexpr int kChunksPerBox =
        kQBoxDims * sizeof(__nv_bfloat16) / kChunk;
    static constexpr int kQoRounds = Fmt::kHalfDims / kQBoxDims;
    static constexpr int kQVecs =
        Fmt::kHalfDims * sizeof(__nv_bfloat16) / sizeof(uint4);
    static constexpr int kQVecWords = sizeof(uint4) / sizeof(uint32_t);
    static constexpr int kRoundWords = kQBoxDims / 2;

    static constexpr int kPlaneCols = 4;
    static constexpr int kPlanes = Fmt::kHalfDims / kPlaneCols;
    static constexpr int kPlaneBytes = kWarpGroup * kPlaneCols * sizeof(float);
    static constexpr int kPartBoxPlanes = 16;
    static constexpr int kPartBoxes = kPlanes / kPartBoxPlanes;
    static constexpr int kOHalf = kPvN / 2;
    static constexpr int kMergeCols = 32;
    static constexpr int kLseRegs = 8;
    static constexpr int kOutVecElems = 16;
    static constexpr int kOutVecWords = 8;

    static constexpr int kMergeWgs = 2;
    static constexpr int kMergeThreads = kMergeWgs * kWarpGroup;
    static constexpr int kMergeTier1 = 2;
    static constexpr int kMergeTier2 = 4;
    static constexpr int kMergeTier3 = 8;
    static constexpr int kMergeTier4 = 16;
    static constexpr int kMinMaxParts = 128;

    static constexpr int kCombSplit = 4;
    static constexpr int kCombJobs = 8;
    static constexpr int kMergeJobInts = 4;
};

}  // namespace halops::mla::detail
