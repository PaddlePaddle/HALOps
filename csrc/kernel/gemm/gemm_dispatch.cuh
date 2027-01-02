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

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <span>
#include <utility>

#include "kernel/gemm/gemm_kernel.cuh"
#include "kernel/gemm/gemm_tile.cuh"
#include "kernel/gemm/gemm_tuned_dense_fp8.cuh"
#include "kernel/gemm/gemm_utils.h"

namespace halops {

// Shape of one launch: m is the rows one expert contributes (what a tile's M
// has to divide), m_grid the rows the grid covers.
struct GemmShape {
    int m;
    int n;
    int k;
    int m_grid;
    int sm_count;
    bool has_bias;
    EpilogueOp op = EpilogueOp::Identity;
};

constexpr int CeilDiv(int a, int b) { return (a + b - 1) / b; }

constexpr const char* ModeName(KernelMode mode) {
    switch (mode) {
        case KernelMode::Dense:
            return "dense";
        case KernelMode::Masked:
            return "masked";
        case KernelMode::Contiguous:
            return "contiguous";
        case KernelMode::Batch:
            return "batch";
    }
    return "unknown";
}

constexpr bool TileAllowedFor(const TileSpec& t, KernelMode mode) {
    return !t.dense_only || mode == KernelMode::Dense ||
           (t.batch && mode == KernelMode::Batch);
}

constexpr int TileNDivisor(const TileSpec& t) {
    return t.force_ntail
               ? 64
               : (((t.block_n & (t.block_n - 1)) != 0) ? 32 : t.block_n);
}

constexpr bool FitsShortK224(int m, int n, int k) {
    return k == 1024 && m >= 256 && m <= 2048 &&
           std::has_single_bit(static_cast<unsigned>(m)) && n >= 8192 &&
           n <= 32768 && n % 256 == 0;
}

constexpr bool FitsStaggered224(int m, int n, int k) {
    return k == 1024 && ((m == 1024 && n == 16384) || (m == 2048 && n == 8192));
}

constexpr bool FitsEightWave224(int m, int n, int k) {
    return m == 2048 && n == 16384 && k == 1024;
}

// The row-load prologue fills all 16 slots unconditionally. Keep forced
// launches and automatic selection on the same 64-step K range.
constexpr bool FitsRowTma96(const TileSpec& t, int m, int n, int k) {
    return m == 512 && n == t.row_tma_96_n && k == 4096;
}

constexpr bool FitsLongK224(int m, int n, int k) {
    return m == 1024 && n == 4096 && k == 16384;
}

constexpr bool FitsTmaEvictD(int m, int n, int k) {
    return m == 16384 && n == 32768 && k == 1024;
}

constexpr bool FitsGroupedTmaEvictD(int m, int n, int k) {
    return (m == 8192 || m == 16384) && n == 7168 && k == 4096;
}

constexpr bool TileFitsShape(const TileSpec& t, const GemmShape& s,
                             KernelMode mode, MmaKind kind = MmaKind::MXFP8) {
    if (kind == MmaKind::BF16) {
        const int n_div = t.swap_ab ? t.block_m : TileNDivisor(t);
        if (t.mixed_rows) {
            return mode == KernelMode::Dense && s.op == EpilogueOp::Identity &&
                   FitsMixedN(s.m, s.n, s.k, s.sm_count, t.stagger_waves,
                              t.mixed_rows);
        }
        return (!t.evict_d_first ||
                (t.group_m == 16 ? FitsGroupedTmaEvictD(s.m, s.n, s.k)
                                 : FitsTmaEvictD(s.m, s.n, s.k))) &&
               (!t.row_tma_96_n || FitsRowTma96(t, s.m, s.n, s.k)) &&
               (!t.long_k_224 || FitsLongK224(s.m, s.n, s.k)) &&
               (!t.short_k_224 || FitsShortK224(s.m, s.n, s.k)) &&
               (t.stagger_waves == 0 ||
                (t.stagger_waves == 4 && FitsStaggered224(s.m, s.n, s.k)) ||
                (t.stagger_waves == 8 && FitsEightWave224(s.m, s.n, s.k))) &&
               s.op == EpilogueOp::Identity && s.m % t.m_divisor() == 0 &&
               s.n % n_div == 0 && s.k % t.block_k == 0;
    }
    // A small tile only pays off when the grid would otherwise be too small.
    if (IsQuantOp(s.op) && !t.quantizes()) {
        return false;
    }
    if (t.swap_ab && !t.pair()) {
        if (s.m > 2 * t.act_m()) {
            return false;
        }
    } else if (t.act_n() <= 64 && !t.pair() && s.m > 4 * t.act_m()) {
        return false;
    }
    if (t.swap_ab && t.act_m() == 16 && s.m_grid > 16) {
        return false;
    }
    // An activation N that is not 128-aligned overhangs N through the scale
    // run, so N only has to be aligned to the atomic 128 columns.
    const bool n_ok = (t.act_n() > 128 && t.act_n() % 128 != 0)
                          ? (s.n % 128 == 0 && s.n >= 384)
                          : s.n % (t.act_n() * t.cluster_n) == 0;
    if (!n_ok || s.k % t.block_k != 0) {
        return false;
    }
    // Dense may pad a short activation; Batch runs a tile straddling two
    // batches once per batch and drops the rows past the grid; the other
    // modes want whole tiles.
    if (s.m % t.act_m() == 0 || mode == KernelMode::Batch) {
        return true;
    }
    if (mode == KernelMode::Dense && t.swap_ab && t.pair() &&
        !IsQuantOp(s.op)) {
        return true;
    }
    return !t.pair() && mode == KernelMode::Dense && s.m <= t.act_m();
}

// Cost model
namespace cost {
struct Params {
    double weight;  // per weight byte read from L2
    double pair_stage;
    double act_n224;  // 224-wide reads 3 atoms/2
    double a_reread;  // per A byte re-read for each N-tile (BF16 only)
    double short_k;   // pair prologue that K-tiles cannot fill (BF16 only)
};
inline constexpr Params kDefault = {.weight = 40.0,
                                    .pair_stage = 0.0,
                                    .act_n224 = 1.01,
                                    .a_reread = 0.0,
                                    .short_k = 0.0};
inline constexpr Params kDenseFp8 = {.weight = 750.0,
                                     .pair_stage = 3.25e6,
                                     .act_n224 = 1.08,
                                     .a_reread = 0.0,
                                     .short_k = 0.0};
// BF16: A rereads and short-K prologue fill dominate, weight traffic does not.
inline constexpr Params kDenseBf16 = {.weight = 40.0,
                                      .pair_stage = 0.0,
                                      .act_n224 = 1.0,
                                      .a_reread = 0.0,
                                      .short_k = 0.0};
inline constexpr double kStage = 5.0e5;     // per K stage of pipeline fill
inline constexpr double kPairFill = 5.5e6;  // a pair MMA's extra fill
inline constexpr double kOverlap = 1.05;    // TMEM overlap costs a little
inline constexpr double kSwapPair = 1.03;   // SwapAB pair epilogue + SF run
inline constexpr double kTieBand = 3e-3;
inline constexpr double kQuantTail = 0.3;  // quant epilogue tail per tile MAC
inline constexpr double kQuantRowShift = 1.01;  // 224 SwapAB quant SFB shift
// Dense Fp8 prices an M below one legacy 128-row tile as 128 rows.
inline constexpr int kMFloorFp8 = 128;
}  // namespace cost

// When the shape matches, skip the cost model and use this
// tile.
struct TileOverride {
    bool (*matches)(const GemmShape&);
    TileSpec tile;
};

constexpr double WaveFill(const TileSpec& t, const GemmShape& s) {
    const int units = s.sm_count / (t.pair() ? 2 : 1);
    const int grid_tiles =
        CeilDiv(s.m_grid, t.act_m()) * CeilDiv(s.n, t.act_n());
    return units > 0 ? static_cast<double>(grid_tiles) /
                           (CeilDiv(grid_tiles, units) * units)
                     : 0.0;
}

inline constexpr TileOverride kDenseFp8Overrides[] = {
    {[](const GemmShape& s) {
         return s.m == 1024 && s.n == 4096 && s.k >= 1024 && s.k <= 2048 &&
                WaveFill(kFp8_128x224, s) == 1.0;
     },
     kFp8_128x224},
    {[](const GemmShape& s) {
         return s.m == 8192 && s.n == 4096 && s.k == 1536 &&
                WaveFill(kFp8_256x224_pair_reg160, s) == 1.0;
     },
     kFp8_256x224_pair_reg160},
    {[](const GemmShape& s) { return s.m <= 16 && s.n >= 8192 && s.k >= 4096; },
     kFp8_128x16x256_swap},
};

// A 16-row swap tile reads one SfAtom column, so it serves a grid of at most
// 16 rows.
inline constexpr TileOverride kBatchFp8Overrides[] = {
    {[](const GemmShape& s) { return s.m_grid <= 16; }, kFp8_128x16x256_swap},
};

inline constexpr TileOverride kDenseFp4Overrides[] = {
    {[](const GemmShape& s) { return s.m == 128 && s.n >= 16384; },
     kFp4_128x256},
    // Very large M on a narrow N with a short grid: halve N.
    {[](const GemmShape& s) {
         if (s.m < 4096 || s.n > 4096) {
             return false;
         }
         const int units = s.sm_count / 2;
         const int grid_tiles = CeilDiv(s.m_grid, 256) * CeilDiv(s.n, 128);
         return units > 0 && CeilDiv(grid_tiles, units) <= 8;
     },
     kFp4_256x128_pair},
    // Small M: SwapAB (the activation becomes the MMA's N).
    {[](const GemmShape& s) { return s.m <= 16; }, kFp4_128x16x256_swap_reg160},
    {[](const GemmShape& s) { return s.m > 16 && s.m <= 32; },
     kFp4_128x32x256_swap},
    {[](const GemmShape& s) { return s.m > 32 && s.m <= 64; },
     kFp4_128x64x512_swap_reg160},
    // 64 < m <= 128.
    {[](const GemmShape& s) { return s.m > 64 && s.m <= 128 && s.m % 64 != 0; },
     kFp4_128x128x256_swap},
    {[](const GemmShape& s) { return s.m > 64 && s.m <= 128 && s.n >= 8192; },
     kFp4_128x64x512_swap_reg160},
    {[](const GemmShape& s) { return s.m > 64 && s.m <= 128; },
     kFp4_128x64x512_swap},
    // 128 < m <= 2048.
    {[](const GemmShape& s) {
         return s.m > 128 && s.m <= 2048 && s.n >= 1536 && s.n <= 4096;
     },
     kFp4_256x128_pair},
    {[](const GemmShape& s) { return s.m > 128 && s.m <= 2048 && s.n <= 8192; },
     kFp4_128x256_reg160},
    {[](const GemmShape& s) { return s.m > 128 && s.m <= 2048; },
     kFp4_256x256_pair_reg160},
    // m > 2048.
    {[](const GemmShape& s) { return s.m > 2048; }, kFp4_256x256_pair_reg160},
};

inline std::span<const TileOverride> Overrides(MmaKind kind, KernelMode mode) {
    if (mode == KernelMode::Batch && kind == MmaKind::MXFP8) {
        return kBatchFp8Overrides;
    }
    if (mode != KernelMode::Dense) {
        return {};
    }
    switch (kind) {
        case MmaKind::MXFP8:
            return kDenseFp8Overrides;
        case MmaKind::NVFP4:
        case MmaKind::MXFP4:
            return kDenseFp4Overrides;
        case MmaKind::BF16:
            break;
    }
    return {};
}

// Activation tiles a launch runs: Batch runs a tile straddling two batches
// once per batch.
inline int ActTiles(const GemmShape& s, const TileSpec& t, KernelMode mode) {
    const int act_m = t.act_m();
    if (mode != KernelMode::Batch || s.m % act_m == 0) {
        return CeilDiv(s.m_grid, act_m);
    }
    if (t.swap_ab && t.pair()) {
        const int align = std::gcd(act_m, kSfAtomM);
        return s.m_grid / s.m *
               CeilDiv(s.m + align - std::gcd(s.m, align), act_m);
    }
    int tiles = 0;
    for (int b = 0; b < s.m_grid / s.m; ++b) {
        tiles += ((b + 1) * s.m - 1) / act_m - b * s.m / act_m + 1;
    }
    return tiles;
}

// PickByCostModel: the heuristic.
inline int PickByCostModel(const TileSpec* tiles, int count, MmaKind kind,
                           const GemmShape& s, KernelMode mode) {
    // Dense Fp8 prices an M below one legacy 128-row tile as 128 rows.
    const bool dense_fp8 = mode == KernelMode::Dense && kind == MmaKind::MXFP8;
    const bool bf16 = kind == MmaKind::BF16;
    cost::Params p = bf16 ? cost::kDenseBf16
                          : (dense_fp8 ? cost::kDenseFp8 : cost::kDefault);
    if (bf16) {
        // Calibration knobs; zero keeps the BF16 terms off.
        if (const char* e = std::getenv("HALOPS_BF16_A_REREAD")) {
            p.a_reread = std::atof(e);
        }
        if (const char* e = std::getenv("HALOPS_BF16_SHORTK")) {
            p.short_k = std::atof(e);
        }
    }
    GemmShape floored = s;
    if (dense_fp8) {
        floored.m = std::max(floored.m, cost::kMFloorFp8);
        floored.m_grid = floored.m;
    }
    int best = -1;
    double best_cost = 0.0;
    double best_area = 0.0;
    int best_ctas = 0;
    for (int i = 0; i < count; ++i) {
        const TileSpec& t = tiles[i];
        const GemmShape& c = t.swap_ab && !t.pair() ? s : floored;
        if (t.bias || !t.searchable || !TileAllowedFor(t, mode) ||
            !TileFitsShape(t, c, mode, kind)) {
            continue;
        }
        const int ctas = t.pair() ? 2 : 1;
        const int units = c.sm_count / ctas;
        if (units <= 0) {
            continue;
        }
        const int grid_tiles = ActTiles(c, t, mode) * CeilDiv(c.n, t.act_n());
        const int waves = CeilDiv(grid_tiles, units);
        const double area = static_cast<double>(t.act_m() / ctas) * t.act_n();
        // A pair tile multicasts its weight, so only half comes from L2.
        const double weight_bytes = static_cast<double>(t.act_n()) * c.k / ctas;
        const double stages = static_cast<double>(c.k / t.block_k);
        const double tile_cost =
            area * c.k + weight_bytes * p.weight + stages * cost::kStage +
            (ctas == 2 ? cost::kPairFill + stages * p.pair_stage : 0.0);
        const double pair_eff = (ctas == 2 && waves > 1) ? 0.95 : 1.0;
        double total = waves * tile_cost * pair_eff *
                       (t.tmem_overlap ? cost::kOverlap : 1.0) *
                       (t.act_n() == 224 ? p.act_n224 : 1.0) *
                       (t.swap_ab && t.pair() ? cost::kSwapPair : 1.0);
        if (IsQuantOp(s.op)) {
            total += cost::kQuantTail * area * c.k;
            if (t.swap_ab && t.pair() && t.act_m() % kSfbRowShiftAlign != 0) {
                total *= cost::kQuantRowShift;
            }
        }
        if (bf16) {
            // A is re-read once per N-tile; a pair tile multicasts it.
            total += p.a_reread * CeilDiv(c.n, t.act_n()) * c.m * c.k / ctas;
            // A pair arm needs 3x its prologue depth in K-tiles to amortize.
            const double need = 3.0 * t.main_stages;
            if (ctas == 2 && stages < need) {
                total *= 1.0 + p.short_k * (need - stages) / need;
            }
        }
        const bool better =
            best < 0 || total < best_cost * (1.0 - cost::kTieBand) ||
            (total <= best_cost * (1.0 + cost::kTieBand) &&
             (area > best_area || (area == best_area && ctas > best_ctas)));
        if (better) {
            best = i;
            best_cost = total;
            best_area = area;
            best_ctas = ctas;
        }
    }
    return best;
}

inline int TileIndex(const TileSpec* tiles, int count, const TileSpec& t) {
    for (int i = 0; i < count; ++i) {
        if (tiles[i] == t) {
            return i;
        }
    }
    return -1;
}

inline const TileSpec* TunedTile(MmaKind kind, KernelMode mode,
                                 const GemmShape& s) {
    if (mode != KernelMode::Dense || kind != MmaKind::MXFP8 ||
        IsQuantOp(s.op)) {
        return nullptr;
    }
    for (const TunedShape& e : kDenseFp8Tuned) {
        if (e.n != s.n || e.k != s.k) {
            continue;
        }
        for (const TunedRow& r : e.rows) {
            if (r.m == s.m) {
                return WaveFill(r.alt, s) > WaveFill(r.tile, s) ? &r.alt
                                                                : &r.tile;
            }
        }
    }
    return nullptr;
}

inline int PickTile(const TileSpec* tiles, int count, MmaKind kind,
                    const GemmShape& s, KernelMode mode) {
    if (s.has_bias) {
        for (int i = 0; i < count; ++i) {
            if (tiles[i].bias) {
                const bool ok = TileAllowedFor(tiles[i], mode) &&
                                TileFitsShape(tiles[i], s, mode);
                return ok ? i : -1;
            }
        }
        return -1;
    }
    // A matching override decides the tile: no heuristic search.
    for (const TileOverride& r : Overrides(kind, mode)) {
        if (!r.matches(s) || !TileAllowedFor(r.tile, mode) ||
            !TileFitsShape(r.tile, s, mode)) {
            continue;
        }

        return TileIndex(tiles, count, r.tile);
    }
    if (const TileSpec* t = TunedTile(kind, mode, s);
        t && TileAllowedFor(*t, mode) && TileFitsShape(*t, s, mode)) {
        return TileIndex(tiles, count, *t);
    }
    return PickByCostModel(tiles, count, kind, s, mode);
}

// Dispatch
using TileLauncher = void (*)(GemmParams&, const GemmShape&, cudaStream_t);

// Predicated N tails require 64/32 alignment.
// SwapAB exchanges the output M/N divisibility rules.
inline void CheckBF16TileShape(const char* what, const TileSpec& t, int m,
                               int n, int k) {
    const int m_div = t.m_divisor();
    const int n_div = t.swap_ab ? t.block_m : TileNDivisor(t);
    TORCH_CHECK(m % m_div == 0, what, " requires M to be divisible by ", m_div,
                ", got ", m);
    TORCH_CHECK(n % n_div == 0, what, " requires N to be divisible by ", n_div,
                ", got ", n);
    TORCH_CHECK(k % t.block_k == 0, what, " requires K to be divisible by ",
                t.block_k, ", got ", k);
}

template <MmaKind Kind, KernelMode Mode, class Candidates, std::size_t I,
          EpilogueOp Op>
void LaunchTile(GemmParams& params, const GemmShape& shape,
                cudaStream_t stream) {
    constexpr TileSpec S = Candidates::tiles[I];
    if constexpr (TileAllowedFor(S, Mode) &&
                  (!IsQuantOp(Op) ||
                   (Kind == MmaKind::MXFP8 && S.quantizes()))) {
        if constexpr (Kind == MmaKind::BF16) {
            CheckBF16TileShape("BF16 GEMM", S, shape.m, shape.n, shape.k);
        }
        using T = MmaTraits<Kind>;
        using TypeD = cute::conditional_t<IsQuantOp(Op), cutlass::float_e4m3_t,
                                          typename T::Output>;

        using OpA = cute::conditional_t<S.swap_ab, typename T::OperandB,
                                        typename T::OperandA>;
        using OpB = cute::conditional_t<S.swap_ab, typename T::OperandA,
                                        typename T::OperandB>;
        gemm_impl<OpA, OpB, typename T::Output, TypeD, typename T::Scale, float,
                  MakeTile<Kind, Mode, S, Op>>(params, shape.sm_count, stream);
    }
}

template <MmaKind Kind, KernelMode Mode, EpilogueOp Op, class Candidates,
          std::size_t... I>
constexpr std::array<TileLauncher, sizeof...(I)> MakeTileLaunchers(
    std::index_sequence<I...>) {
    return {&LaunchTile<Kind, Mode, Candidates, I, Op>...};
}

template <MmaKind Kind, KernelMode Mode, EpilogueOp Op,
          class Candidates = CandidateTiles<Kind>>
inline constexpr auto kTileLaunchers =
    MakeTileLaunchers<Kind, Mode, Op, Candidates>(
        std::make_index_sequence<Candidates::tiles.size()>{});

inline bool GemmTraceEnabled() {
    static const bool on = std::getenv("IR_GEMM_TRACE") != nullptr;
    return on;
}

// HALOPS_BF16_COSTMODEL=1 selects the BF16 dense tile with the cost model
// instead of the tuned ladder; used to compare the two selectors.
inline bool Bf16CostModelEnabled() {
    static const bool on = std::getenv("HALOPS_BF16_COSTMODEL") != nullptr;
    return on;
}

namespace bf16 {
int PickBf16Tile(KernelMode mode, const GemmShape& shape);
}  // namespace bf16

template <KernelMode Mode, MmaKind Kind, EpilogueOp Op = EpilogueOp::Identity>
void LaunchCfg(GemmParams& params, GemmShape shape, cudaStream_t stream) {
    shape.op = Op;
    constexpr auto& candidates = CandidateTiles<Kind>::tiles;
    int pick = -1;
    if (Kind == MmaKind::BF16) {
        pick = Bf16CostModelEnabled()
                   ? PickByCostModel(candidates.data(),
                                     static_cast<int>(candidates.size()), Kind,
                                     shape, Mode)
                   : -1;
        if constexpr (Mode == KernelMode::Dense) {
            if (const char* e = std::getenv("HALOPS_BF16_ORACLE_CFG")) {
                pick = std::atoi(e);
                TORCH_CHECK(
                    pick >= 0 && pick < static_cast<int>(candidates.size()),
                    "BF16 oracle tile index out of range");
                TORCH_CHECK(TileFitsShape(candidates[pick], shape, Mode, Kind),
                            "BF16 oracle tile does not fit shape");
            }
        }
        if (pick < 0) {
            pick = bf16::PickBf16Tile(Mode, shape);
        }
    } else {
        pick = PickTile(candidates.data(), static_cast<int>(candidates.size()),
                        Kind, shape, Mode);
    }
    TORCH_CHECK(pick >= 0, "No ", ModeName(Mode), " ", MmaTraits<Kind>::kName,
                " tile for M=", shape.m, " (grid M=", shape.m_grid,
                "), N=", shape.n, ", K=", shape.k,
                shape.has_bias ? ", with bias" : "");
    if (GemmTraceEnabled()) {
        const TileSpec& t = candidates[pick];
        std::fprintf(stderr,
                     "[gemm] mode=%s kind=%s m=%d n=%d k=%d grid=%d sm=%d "
                     "bias=%d op=%d -> %dx%d/%d pair=%d swap=%d regs=%d "
                     "cfg=%d\n",
                     ModeName(Mode), MmaTraits<Kind>::kName, shape.m, shape.n,
                     shape.k, shape.m_grid, shape.sm_count,
                     shape.has_bias ? 1 : 0, static_cast<int>(Op), t.block_m,
                     t.block_n, t.block_k, t.pair() ? 1 : 0, t.swap_ab ? 1 : 0,
                     t.epi_regs, pick);
    }
    kTileLaunchers<Kind, Mode, Op>[pick](params, shape, stream);
}

// BF16 dispatch uses empirically tuned shape and wave-fill thresholds.
namespace bf16 {

// K quantum used by the ladder's depth gates.
inline constexpr int kBlockK = 64;

// Tuned K-tile minimum for deep pipelines.
inline constexpr int kDeepPipelineMinKTiles = 32;

// The 64x96 / 128x64-pair deep tiles need at least this many K-tiles.
inline constexpr int kMidMDeepMinKTiles = 54;

// Tuned K-tile cap for 256x128 A rereads.
inline constexpr int kNarrowPairMaxKTiles = 64;

// Tuned A-reread cap: k_tiles * n_tiles for 64-row tiles.
inline constexpr int kRereadsCap = 2048;

inline bool UseDeepPipeline(int k) {
    static const int min_k_tiles = [] {
        if (const char* e = std::getenv("HALOPS_BF16_DEEP_MIN_KTILES")) {
            const int value = std::atoi(e);
            if (value > 0) {
                return value;
            }
        }
        return kDeepPipelineMinKTiles;
    }();
    return k / kBlockK >= min_k_tiles;
}

// CTAs the 128x64 pair-tile family yields (2 CTAs per cluster tile).
inline int64_t Count128x64PairCtas(int m, int n) {
    return 2 * int64_t(CeilDiv(m, 128)) * CeilDiv(n, 64);
}

// Avoid SwapAB when its finest grid underfills.
inline bool SkipSwapForThinM(int m, int n, int k, int sm_count) {
    if (m % 64 != 0 || k % 64 != 0) {
        return false;
    }
    const int target = sm_count > 0 ? sm_count : GetSmCount();
    const int mt = CeilDiv(m, 64);
    const bool narrow_ok = (n % 32 == 0) && (CeilDiv(n, 32) * mt <= target);
    const bool square_ok = (n % 64 == 0);
    if (!narrow_ok && !square_ok) {
        return false;
    }
    return CeilDiv(n, 128) * CeilDiv(m, 32) < target;
}

// True if the fine grid keeps a larger fraction of SMs busy (ctas / waves).
inline bool FillsLastWaveBetter(int64_t coarse_ctas, int64_t fine_ctas,
                                int64_t target) {
    const int64_t coarse_waves = (coarse_ctas + target - 1) / target;
    const int64_t fine_waves = (fine_ctas + target - 1) / target;
    return fine_ctas * coarse_waves > coarse_ctas * fine_waves;
}

// Tuned grid cap for the narrow pair tile: four waves.
inline bool UseNarrowPairTile(int n, int k, int64_t coarse_ctas,
                              int64_t fine_ctas, int64_t target) {
    return (n % 128 == 0) && (k / kBlockK <= kNarrowPairMaxKTiles) &&
           (coarse_ctas <= 4 * target) &&
           FillsLastWaveBetter(coarse_ctas, fine_ctas, target);
}

inline constexpr int kSmallNMaxN = 128;
inline constexpr int kSmallNAlignN = 64;

enum class SmallNTile { kNone, kPairM256N128, kM64N128, kPairM256N64, kM64N64 };

struct SmallNRung {
    SmallNTile tile;
    int block_m;
    int block_n;
    int ctas_per_cluster;
};

inline bool FillsOneWave(int64_t ctas, int64_t target) {
    return ctas <= target && 2 * ctas > target;
}

// Tuned one-wave band: 0.5 < CTAs / target <= 1.
inline SmallNTile PickSmallNTile(int m, int n, int64_t target) {
    if (n > kSmallNMaxN || n % kSmallNAlignN != 0) {
        return SmallNTile::kNone;
    }
    static constexpr SmallNRung kRungs[] = {
        {SmallNTile::kPairM256N128, 256, 128, 2},
        {SmallNTile::kM64N128, 64, 128, 1},
        {SmallNTile::kPairM256N64, 256, 64, 2},
        {SmallNTile::kM64N64, 64, 64, 1},
    };
    for (const SmallNRung& r : kRungs) {
        const int64_t ctas = int64_t(r.ctas_per_cluster) *
                             CeilDiv(m, r.block_m) * CeilDiv(n, r.block_n);
        if (FillsOneWave(ctas, target)) {
            return r.tile;
        }
    }
    return SmallNTile::kNone;
}

enum DenseTile : int {
    kPair256x256 = Bf16TileId(kBF16_256x256_pair),
    kPair256x256P7 = Bf16TileId(kBF16_256x256_pair_p7),
    kPair256x256DualM = Bf16TileId(kBF16_256x256_pair_dual_m),
    kPair256x224 = Bf16TileId(kBF16_256x224_pair),
    kPair256x256Group16 = Bf16TileId(kBF16_256x256_pair_group16),
    kPair256x256TmaStore = Bf16TileId(kBF16_256x256_pair_tma_store),
    kTmaEvictD = Bf16TileId(kBF16TmaEvictD),
    kGroupedTmaEvictD = Bf16TileId(kBF16GroupedTmaEvictD),
    kPair256x224DualM = Bf16TileId(kBF16_256x224_pair_dual_m),
    kPair256x96 = Bf16TileId(kBF16_256x96_pair),
    kPair256x128 = Bf16TileId(kBF16_256x128_pair),
    kPair256x128Ntail = Bf16TileId(kBF16_256x128_pair_ntail),
    kPair256x128P9 = Bf16TileId(kBF16_256x128_pair_p9),
    kPair256x128P9Ntail = Bf16TileId(kBF16_256x128_pair_p9_ntail),
    kPair256x192 = Bf16TileId(kBF16_256x192_pair),
    kPair256x64 = Bf16TileId(kBF16_256x64_pair),
    kM128x256 = Bf16TileId(kBF16_128x256),
    kM128x128 = Bf16TileId(kBF16_128x128),
    kM128x128P6 = Bf16TileId(kBF16_128x128_p6),
    kM128x64 = Bf16TileId(kBF16_128x64),
    kM128x32 = Bf16TileId(kBF16_128x32),
    kPair128x64P18 = Bf16TileId(kBF16_128x64_pair_p18),
    kPair128x128P14 = Bf16TileId(kBF16_128x128_pair_p14),
    kPair128x96P16 = Bf16TileId(kBF16_128x96_pair_p16),
    kPair128x224P10 = Bf16TileId(kBF16_128x224_pair_p10),
    kPair256x112P9 = Bf16TileId(kBF16_256x112_pair_p9),
    kGrid128x64P9 = Bf16TileId(kDirect128x64P9),
    kGrid128x128P6 = Bf16TileId(kDirect128x128P6),
    kGrid64x32 = Bf16TileId(kDirect64x32),
    kGrid64x64 = Bf16TileId(kDirect64x64),
    kGrid64x64P12 = Bf16TileId(kDirect64x64P12),
    kGrid64x64P13 = Bf16TileId(kDirect64x64P13),
    kGrid128x64 = Bf16TileId(kDirect128x64),
    kGrid128x96 = Bf16TileId(kDirect128x96),
    kGrid128x96Row = Bf16TileId(kDirect128x96Row),
    kGrid128x96RowTail = Bf16TileId(kDirect128x96RowTail),
    kGrid128x128 = Bf16TileId(kDirect128x128),
    kGrid128x224 = Bf16TileId(kDirect128x224),
    kGrid256x112 = Bf16TileId(kDirect256x112),
    kGrid128x128EvictB = Bf16TileId(kDirect128x128EvictB),
    kGrid256x224EvictB = Bf16TileId(kDirect256x224EvictB),
    kGrid128x192EvictB = Bf16TileId(kDirect128x192EvictB),
    kGrid128x224EvictB = Bf16TileId(kDirect128x224EvictB),
    kGrid256x192EvictB = Bf16TileId(kDirect256x192EvictB),
    kGrid128x96EvictB = Bf16TileId(kDirect128x96EvictB),
    kGrid128x64EvictB = Bf16TileId(kDirect128x64EvictB),
    kGrid256x176 = Bf16TileId(kDirect256x176),
    kPair256x176 = Bf16TileId(kBF16_256x176_pair),
    kShortK224 = Bf16TileId(kBF16ShortK224),
    kStaggered224 = Bf16TileId(kBF16Staggered224),
    kMixedN = Bf16TileId(kBF16MixedN),
    kEightWave224 = Bf16TileId(kBF16EightWave224),
    kMixedEightWave = Bf16TileId(kBF16MixedEightWave),
    kMixedEightWave16Row = Bf16TileId(kBF16MixedEightWave16Row),
    kLongK224 = Bf16TileId(kDirectLongK224),
    kM64x128 = Bf16TileId(kBF16_64x128),
    kM64x96P11 = Bf16TileId(kBF16_64x96_p11),
    kM64x224 = Bf16TileId(kBF16_64x224),
    kM64x64 = Bf16TileId(kBF16_64x64),
    kM64x64_1wg = Bf16TileId(kBF16_64x64_1wg),
    kM64x64_1wgP14 = Bf16TileId(kBF16_64x64_1wg_p14),
    kM64x32_1wg = Bf16TileId(kBF16_64x32_1wg),
    kM64x32_1wgP18 = Bf16TileId(kBF16_64x32_1wg_p18),
    kSwap128x64 = Bf16TileId(kBF16_128x64_swap),
    kSwap128x64EvictA = Bf16TileId(kBF16_128x64_swap_evict_a),
    kSwap128x32 = Bf16TileId(kBF16_128x32_swap),
    kSwap256x64Pair = Bf16TileId(kBF16_256x64_swap_pair),
    kSwap128x64K128 = Bf16TileId(kBF16_128x64x128_swap),
};
static_assert(kSwap128x64K128 >= 0 &&
                  kSwap128x64K128 < static_cast<int>(kBF16Tiles.size()),
              "BF16 dense tile id outside kBF16Tiles");

// m >= 4096: pair tiles, with a small-N ladder for narrow N.
inline int SelectLargeMTile(int m, int n, int k, int target) {
    switch (PickSmallNTile(m, n, target)) {
        case SmallNTile::kM64N128:
            return kM64x128;
        case SmallNTile::kM64N64:
            return UseDeepPipeline(k) ? kM64x64_1wgP14 : kM64x64;
        case SmallNTile::kPairM256N64:
            return kPair256x64;
        case SmallNTile::kPairM256N128:
        case SmallNTile::kNone:
            break;
    }
    const int64_t tiles_256 = int64_t(CeilDiv(m, 256)) * CeilDiv(n, 256);
    if (UseNarrowPairTile(n, k, 2 * tiles_256,
                          2 * int64_t(CeilDiv(m, 256)) * CeilDiv(n, 128),
                          target)) {
        return kPair256x128P9;
    }
    if (n % 256 == 0) {
        return kPair256x256P7;
    }
    if (n % 128 == 0) {
        return kPair256x128;
    }
    if (n % 64 == 0) {
        return kPair256x128Ntail;
    }
    return kPair256x64;
}

inline int Pick128xNWidth(int m, int n, int target) {
    auto tiles = [&](int tm, int tn) {
        return CeilDiv(m, tm) * CeilDiv(n, tn);
    };
    int pick = (n % 256 == 0) ? 0 : (n % 128 == 0) ? 1 : (n % 64 == 0) ? 2 : 3;
    // Keep 128x256 when 128x128 would spill into a second wave.
    const bool overshoots_128 =
        m > 128 && tiles(128, 128) > target && 2 * tiles(128, 256) > target;
    if (pick == 0 && tiles(128, 256) < target && (n % 128 == 0) &&
        !overshoots_128) {
        pick = 1;
    }
    if (pick == 1 && tiles(128, 128) < target && (n % 64 == 0)) {
        pick = 2;
    }
    if (pick == 2 && tiles(128, 64) < target && (n % 32 == 0)) {
        pick = 3;
    }
    return pick == 0 ? 256 : (pick == 1 ? 128 : (pick == 2 ? 64 : 32));
}

inline int SelectPair256xNTile(int m, int n, int k, int target) {
    if (n % 64 != 0) {
        return -1;
    }
    auto pair_ctas = [&](int tn) {
        return int64_t(m / 256) * CeilDiv(n, tn) * 2;
    };
    // Do not cross one wave from a grid above half a wave.
    auto step_ok = [&](int coarse, int fine) {
        return pair_ctas(coarse) < target &&
               !(pair_ctas(fine) > target && 2 * pair_ctas(coarse) > target);
    };
    int pair_tn = (n % 256 == 0) ? 256 : ((n % 128 == 0) ? 128 : 64);
    // Predicated 128-wide tails require at least half a wave.
    bool pair_n_tail = false;
    if (pair_tn == 64 && (n % 128 != 0) && 2 * pair_ctas(128) >= target) {
        pair_tn = 128;
        pair_n_tail = true;
    }
    if (pair_tn == 256 && (n % 128 == 0) &&
        (step_ok(256, 128) ||
         UseNarrowPairTile(n, k, pair_ctas(256), pair_ctas(128), target))) {
        pair_tn = 128;
    }
    if (pair_tn != 64 && (n % 32 == 0) && pair_ctas(192) <= target &&
        FillsLastWaveBetter(pair_ctas(256), pair_ctas(192), target) &&
        FillsLastWaveBetter(pair_ctas(128), pair_ctas(192), target)) {
        pair_tn = 192;
        pair_n_tail = false;
    }
    if (!pair_n_tail && pair_tn == 128 && (n % 64 == 0) && step_ok(128, 64)) {
        pair_tn = 64;
    }
    const int64_t cta_count = pair_ctas(pair_tn);
    const int k_tiles = k / kBlockK;
    // Tuned gate: 3*stages or a full wave.
    const int stages =
        pair_tn == 256 ? 6 : (pair_tn == 192 ? 8 : (pair_tn == 128 ? 8 : 10));
    const bool short_k_near_full =
        pair_tn == 128 && !pair_n_tail && k_tiles >= 2 * stages &&
        5 * cta_count >= 4 * target && cta_count <= target;
    const bool amortizes =
        k_tiles >= 3 * stages || cta_count >= target || short_k_near_full;
    // The 64-wide arm needs at least 0.8 of a wave.
    const bool narrow_arm_fills = pair_tn != 64 || 5 * cta_count >= 4 * target;
    // Defer oversubscribed 256x64 to the 64-row fill tiles.
    const int ctas96 = CeilDiv(m, 64) * CeilDiv(n, 96);
    const int ctas224 = CeilDiv(m, 64) * CeilDiv(n, 224);
    const bool narrow_arm_overshoots =
        pair_tn == 64 && cta_count > target && (m % 64 == 0) && (n % 32 == 0) &&
        (!(k_tiles >= kMidMDeepMinKTiles) ||
         FillsLastWaveBetter(ctas224, ctas96, target));
    if (!amortizes || !narrow_arm_fills || narrow_arm_overshoots) {
        return -1;
    }
    switch (pair_tn) {
        case 256:
            return kPair256x256;
        case 192:
            return kPair256x192;
        case 128:
            return pair_n_tail ? kPair256x128P9Ntail : kPair256x128P9;
        default:
            // Tuned: prefer 1-CTA 128x64 for <=32 K-tiles.
            return k_tiles <= 32 ? kM128x64 : kPair256x64;
    }
}

// 128 <= m < 4096.
inline int SelectMidMTile(int m, int n, int k, int target) {
    if (m % 128 != 0 || n % 32 != 0 || k % 64 != 0) {
        return -1;
    }

    if (m % 64 == 0 && n % 64 == 0) {
        const int tiles64 = CeilDiv(m, 64) * CeilDiv(n, 64);
        const int64_t rereads = int64_t(k / kBlockK) * CeilDiv(n, 64);
        if (tiles64 <= target && rereads <= kRereadsCap) {
            // 64x32 requires one epilogue warp group.
            if (2 * tiles64 <= target && n % 32 == 0) {
                return UseDeepPipeline(k) ? kM64x32_1wgP18 : kM64x32_1wg;
            }
            return UseDeepPipeline(k) ? kM64x64_1wgP14 : kM64x64_1wg;
        }
    }

    if (m % 256 == 0) {
        const int pair = SelectPair256xNTile(m, n, k, target);
        if (pair >= 0) {
            return pair;
        }
    }

    const int pick_tn = Pick128xNWidth(m, n, target);
    auto tiles = [&](int tm, int tn) {
        return CeilDiv(m, tm) * CeilDiv(n, tn);
    };

    const int ctas96 = CeilDiv(m, 64) * CeilDiv(n, 96);
    const int ctas224 = CeilDiv(m, 64) * CeilDiv(n, 224);
    // Baseline CTA count includes the 64x128 fallback below.
    const int incumbent_ctas = (n % 128 == 0 && tiles(128, pick_tn) > target &&
                                tiles(64, 128) <= target)
                                   ? tiles(64, 128)
                                   : tiles(128, pick_tn);
    auto fills_better = [&](int64_t c) {
        return c <= target && 2 * c > target &&
               (incumbent_ctas > target || c > incumbent_ctas);
    };
    // A deferred pair arm may use 64x96 beyond one wave.
    const bool pair_deferred_to_96 =
        (m % 256 == 0) && (n % 64 == 0) && (n % 128 != 0) &&
        (int64_t(m / 256) * CeilDiv(n, 64) * 2 > target);
    if ((m % 64 == 0) && (n % 32 == 0) &&
        (fills_better(ctas96) || pair_deferred_to_96) &&
        (k / kBlockK) >= kMidMDeepMinKTiles) {
        return kM64x96P11;
    }
    if ((m % 64 == 0) && (n % 32 == 0) && fills_better(ctas224)) {
        return kM64x224;
    }

    if ((m % 64 == 0) && (n % 128 == 0) && tiles(128, pick_tn) > target &&
        tiles(64, 128) <= target) {
        return kM64x128;
    }

    if ((m % 128 == 0) && (n % 128 == 0)) {
        const int64_t pair_ctas = Count128x64PairCtas(m, n);
        const int k_tiles = k / kBlockK;
        const bool one_wave = pair_ctas <= target && 2 * pair_ctas > target;
        const bool deep_enough = k_tiles >= kMidMDeepMinKTiles;
        const bool shallow_incumbent = (pick_tn == 128);
        if ((one_wave && deep_enough) || shallow_incumbent) {
            // Tuned: prefer deep 64x64 1WG for <=64 K-tiles.
            if (one_wave && deep_enough && k_tiles <= 64 && (m % 64 == 0) &&
                (n % 64 == 0)) {
                return kM64x64_1wgP14;
            }
            return kPair128x64P18;
        }
    }

    return pick_tn == 256
               ? kM128x256
               : (pick_tn == 128 ? kM128x128
                                 : (pick_tn == 64 ? kM128x64 : kM128x32));
}

inline int SelectThinMTile(int m, int n, int k, int target) {
    const int nt32 = CeilDiv(n, 32);
    const int mt = CeilDiv(m, 64);
    if (n % 32 == 0 && nt32 * mt <= target) {
        return UseDeepPipeline(k) ? kM64x32_1wgP18 : kM64x32_1wg;
    }
    return UseDeepPipeline(k) ? kM64x64_1wgP14 : kM64x64_1wg;
}

constexpr int SelectSwapABTile(int m, int n, int k, int target) {
    if (n % 128 != 0 || m % 64 != 0 || k % 64 != 0) {
        return -1;
    }
    // The single row reuses activations across all column tiles, while
    // each weight panel (operand A after the swap) is read only once.
    if (target == 152 && m == 64 && k == 1024 && (n == 16384 || n == 32768)) {
        return kSwap128x64EvictA;
    }
    // KBlockK=128 from k >= 8192.
    if (k % 128 == 0 && k >= 8192) {
        return kSwap128x64K128;
    }
    // 256-wide pair tile when the 128-wide grid exceeds 2 waves.
    const int tiles128 = CeilDiv(n, 128) * CeilDiv(m, 64);
    if ((n % 256 == 0) && tiles128 > 2 * target) {
        return kSwap256x64Pair;
    }
    if (CeilDiv(n, 128) * CeilDiv(m, 32) <= target) {
        return kSwap128x32;
    }
    return kSwap128x64;
}

static_assert(SelectSwapABTile(64, 16384, 1024, 152) == kSwap128x64EvictA);
static_assert(SelectSwapABTile(64, 32768, 1024, 152) == kSwap128x64EvictA);

// Compare the N work on the busiest SM (waves * tile width). A 192-wide
// tile saves A loads vs 128, but costs extra loads vs 256. Only narrow a
// 256-wide tile when it saves at least 10% of that work.
inline bool PreferPair192(int cfg, int m, int n, int k, int target) {
    const bool from128 = cfg == kPair256x128 || cfg == kPair256x128Ntail ||
                         cfg == kPair256x128P9 || cfg == kPair256x128P9Ntail;
    const bool from256 = cfg == kPair256x256P7 && m >= n;
    if ((!from128 && !from256) || m % 256 != 0 || n <= kSmallNMaxN ||
        n % 64 != 0 || k % kBlockK != 0 || k / kBlockK < 32 ||
        k / kBlockK > kNarrowPairMaxKTiles) {
        return false;
    }

    // A pair consumes two SMs. The launcher drops an odd trailing SM.
    const int pairs = target / 2;
    if (pairs <= 0) {
        return false;
    }
    auto tiles = [&](int width) {
        return int64_t(m / 256) * CeilDiv(n, width);
    };
    auto waves = [&](int64_t count) { return (count + pairs - 1) / pairs; };
    const int64_t count = tiles(192);
    const int64_t w = waves(count);
    if (from128) {
        // Limit ties to four waves. With a longer grid, require less work
        // to offset tail handling on the non-power-of-two tile.
        const int64_t old_work = 2 * waves(tiles(128));
        return 5 * count >= 4 * w * pairs &&
               (3 * w < old_work || (3 * w == old_work && w <= 4));
    }
    return 10 * count >= 9 * w * pairs && 5 * w <= 6 * waves(tiles(256));
}

// A 224-column tile can fill the idle pairs in a 256-column grid.
// It cannot split K, so require >=95% fill over one or two waves and
// limit the extra work in the last N tile to 5% of the original N.
constexpr bool PreferPair224(int m, int n, int k, int target) {
    constexpr auto t = kBF16_256x224_pair;
    if (target != 152 || m < 1024 || m >= 4096 || m % t.block_m || n <= 0 ||
        n % kBF16_256x256_pair.block_n || k < 2048 || k > 16384 ||
        k % t.block_k) {
        return false;
    }
    const int pairs = target / 2;
    const int64_t nt = CeilDiv(n, t.block_n);
    const int64_t tiles = (m / t.block_m) * nt;
    const int64_t waves = (tiles + pairs - 1) / pairs;
    return waves <= 2 && 20 * tiles >= 19 * waves * pairs &&
           20 * nt * t.block_n <= 21LL * n;
}

// Calibrated on 152 SMs. Each pair computes two M tiles per iteration.
// An odd wave count adds half a wave of work, and at >=5% idle time
// the original tile can use Stream-K to split the tail.
constexpr bool UseDualM(int m, int n, int k, int target) {
    constexpr auto t = kBF16_256x256_pair_dual_m;
    if (target != 152 || m < 4096 || m < n || n <= 0 || k < 8192 ||
        m % t.act_m() || n % t.act_n() || k % t.block_k) {
        return false;
    }
    const int pairs = target / 2;
    const int64_t tiles = int64_t(m / t.block_m) * (n / t.block_n);
    const int64_t waves = (tiles + pairs - 1) / pairs;
    return waves % 2 == 0 && 20 * tiles > 19 * pairs * waves;
}

// Grouping M improves B reuse in the measured 52-88 MiB range. Leave
// grids with >=5% idle time to the linear scheduler and its Stream-K tail.
constexpr bool UseGroup16(int m, int n, int k, int target) {
    constexpr auto t = kBF16_256x256_pair_group16;
    if (target != 152 || m < 8192 || m > 16384 || m % t.m_divisor() ||
        n < 6144 || n > 9216 || n > m || n % t.block_n || k < 3584 ||
        k > 6144 || k % t.block_k) {
        return false;
    }
    constexpr int mib = 1024 * 1024;
    const int bytes_b = n * k * sizeof(cutlass::bfloat16_t);
    const int pairs = target / 2;
    const int tiles = (m / t.block_m) * (n / t.block_n);
    return bytes_b >= 52 * mib && bytes_b <= 88 * mib &&
           20 * tiles > 19 * pairs * CeilDiv(tiles, pairs);
}

// Use one fewer input stage to double-buffer BF16 output. Keep grids
// with at least 5% idle time on the existing Stream-K path.
constexpr bool UseBF16TmaStore(int m, int n, int k, int target) {
    constexpr auto t = kBF16_256x256_pair_tma_store;
    if (target != 152 || k != 1024 || m < 8192 || m > 16384 || n < 8192 ||
        n > 32768 || m % t.block_m || n % t.block_n) {
        return false;
    }
    const int pairs = target / 2;
    // In M-fast order, direct stores were faster when each wave covers
    // exactly two full columns of tiles. Keep TMA for N-fast traversal.
    if (m < n && 2 * (m / t.block_m) == pairs) {
        return false;
    }
    const int tiles = (m / t.block_m) * (n / t.block_n);
    return 20 * tiles > 19 * pairs * CeilDiv(tiles, pairs);
}

static_assert(UseGroup16(8192, 7168, 4096, 152));
static_assert(UseGroup16(16384, 7168, 4096, 152));
static_assert(UseBF16TmaStore(16384, 32768, 1024, 152));
static_assert(!UseBF16TmaStore(9728, 11776, 1024, 152));
static_assert(UseBF16TmaStore(11776, 9728, 1024, 152));

// Near-full single waves at intermediate K. Wide grids reuse A across
// many columns. On the taller grids, balance work across 8 rows of pairs
// before optimizing the column tail.
constexpr int SelectBF16ReuseGrid(int m, int n, int k, int target) {
    if (target != 152 || k < 3584 || k > 4096 || k % 64 || n % 64) {
        return -1;
    }
    if (n >= 6912 && n <= 7296) {
        // All three grids fill 72 to 76 pairs.
        if (m == 128) return kGrid128x96EvictB;
        if (m == 256) return kGrid128x192EvictB;
        if (m == 512) return kGrid256x192EvictB;
    }
    if (m == 128 && n >= 4096 && n <= 4608) {
        return kGrid128x64EvictB;
    }
    if (m == 512 && n >= 3840 && n <= 4224) {
        // Two rows of 37 pairs reuse each B panel across 256 M rows.
        if (n == 4096 && (k == 3584 || k == 4096)) return kGrid256x112;
        return kGrid128x224EvictB;
    }
    if (m == 1024 && n >= 1536 && n <= 1600) {
        return kGrid128x192EvictB;
    }
    // At N=1600 a tenth column would require a second wave.
    if (m == 2048 && n >= 1472 && n <= 1536) {
        return kGrid256x176;
    }
    return -1;
}

static_assert(SelectBF16ReuseGrid(256, 7296, 4096, 152) == kGrid128x192EvictB);
static_assert(SelectBF16ReuseGrid(256, 7360, 4096, 152) == -1);
static_assert(SelectBF16ReuseGrid(512, 4096, 3520, 152) == -1);
static_assert(SelectBF16ReuseGrid(512, 4096, 3584, 152) == kGrid256x112);
static_assert(SelectBF16ReuseGrid(512, 4096, 4096, 152) == kGrid256x112);
static_assert(SelectBF16ReuseGrid(512, 4096, 4160, 152) == -1);
static_assert(SelectBF16ReuseGrid(2048, 1600, 4096, 152) == -1);
static_assert(SelectBF16ReuseGrid(128, 7168, 4096, 148) == -1);

// Thin M on 152 SMs. Count partial N tiles as full work: even one
// extra cluster beyond 76 can put a second K loop on the critical path.
constexpr int SelectThinSingleWave(int m, int n, int k, int target) {
    if (target != 152) return -1;
    // Both short-K grids use 128 single CTAs. Keep all 128 activation
    // rows together and issue one weight panel per K step.
    if (m == 128 && k == 1024) {
        if (n == 8192) return kGrid128x64P9;
        if (n == 16384) return kGrid128x128P6;
    }
    // A single row of 128 CTAs shares the activation. The narrower
    // weight panels leave room for 18 stages in the long K loop.
    if (m == 64 && n == 4096 &&
        (k == 2048 || k == 3584 || k == 4096 || k == 8192 || k == 16384)) {
        return kGrid64x32;
    }
    if (m == 64 && n == 8192 && k == 1024) {
        return kGrid64x64P12;
    }
    // With 64 columns per CTA, issue B two steps ahead of A.
    if ((m == 64 && n == 7168 && k == 4096) ||
        (m == 128 && n == 4096 && k == 2048)) {
        return kGrid64x64P13;
    }
    if (m < 128 || m % 128 || n % 64 || k % 64) {
        return -1;
    }
    const int pairs = target / 2;
    // A single CTA per 64x64 tile is cheaper at short K. At longer
    // K the 128x64 pair shares more input work over the same grid.
    if (n == 128 && m >= 3456 && m <= 4864 && k >= 2048 && k <= 4096) {
        return k <= 2560 ? kGrid64x64 : kGrid128x64;
    }
    if (m > 512 || n < 1280 || n > 17152) {
        return -1;
    }
    if (m == 128 && k == 1024 && n % 128 == 0 && n >= 14336) {
        // One row of single CTAs fits without a second wave.
        return kM128x128P6;
    }
    if (m == 256 && n == 4096 && k == 2048) return kGrid128x128EvictB;
    if (m <= 256 && k >= 2048 && k <= 4096 && m * n >= 40 * 128 * 64 &&
        (m / 128) * (n / 64) <= pairs) {
        return k <= 2560 && m == 128 ? kGrid64x64 : kGrid128x64;
    }
    if (m % 256 || m * n < 72 * 256 * 96 || k < 1024 || k > 8192) {
        return -1;
    }
    const int rows = m / 256;
    if (rows * CeilDiv(n, kBF16_256x96_pair.block_n) <= pairs) {
        return kPair256x96;
    }
    // Both grids fit 74 pairs in a single wave (1 x 74 or 2 x 37).
    if ((m == 256 && n == 8192 && k == 1024) ||
        (m == 512 && n == 4096 && k == 2048)) {
        return kGrid256x112;
    }
    // Same output area per cluster, different input reuse. Short K
    // favors the wider tile. Longer K at M=512 favors fewer M tiles.
    if (k <= 2048 &&
        2 * rows * CeilDiv(n, kBF16_128x224_pair_p10.block_n) <= pairs) {
        return kGrid128x224;
    }
    if (m == 512 && k >= 3584 && k <= 4096 &&
        rows * CeilDiv(n, kBF16_256x112_pair_p9.block_n) <= pairs) {
        return kPair256x112P9;
    }
    return -1;
}

static_assert(SelectThinSingleWave(128, 8192, 1024, 152) == kGrid128x64P9);
static_assert(SelectThinSingleWave(128, 16384, 1024, 152) == kGrid128x128P6);
static_assert(SelectThinSingleWave(64, 4096, 2048, 152) == kGrid64x32);
static_assert(SelectThinSingleWave(64, 4096, 16384, 152) == kGrid64x32);
static_assert(SelectThinSingleWave(64, 7168, 4096, 152) == kGrid64x64P13);
static_assert(SelectThinSingleWave(64, 8192, 1024, 152) == kGrid64x64P12);
static_assert(SelectThinSingleWave(128, 4096, 2048, 152) == kGrid64x64P13);
static_assert(SelectThinSingleWave(4096, 128, 4096, 152) == kGrid128x64);
static_assert(SelectThinSingleWave(4992, 128, 4096, 152) == -1);
static_assert(SelectThinSingleWave(256, 4096, 2048, 152) == kGrid128x128EvictB);
static_assert(SelectThinSingleWave(256, 8192, 1024, 152) == kGrid256x112);
static_assert(SelectThinSingleWave(256, 8576, 1024, 152) == -1);
static_assert(SelectThinSingleWave(512, 4096, 2048, 152) == kGrid256x112);
static_assert(SelectThinSingleWave(512, 4096, 4096, 152) == kPair256x112P9);
static_assert(SelectThinSingleWave(512, 4288, 4096, 152) == -1);
static_assert(SelectThinSingleWave(512, 4096, 4096, 148) == -1);

// A single wave of 128-row pairs can share the input loads between CTAs.
// Require enough real output to amortize the deeper pipeline. Prefer the
// narrower tile when it still fits, counting the final partial tile.
constexpr int SelectSingleWavePair(int m, int n, int k, int target) {
    constexpr auto wide = kBF16_128x128_pair_p14;
    constexpr auto narrow = kBF16_128x96_pair_p16;
    if (target != 152 || m < 128 || m > 9728 || m % wide.block_m || n < 128 ||
        n > 9728 || n % TileNDivisor(wide) || k < 1024 || k > 16384 ||
        k % wide.block_k || (m > 2048 && (n != 128 || m % 256)) ||
        m * n < 40 * wide.block_m * wide.block_n) {
        return -1;
    }
    // Four rows by 19 columns fill all 76 pairs in one wave.
    if (FitsLongK224(m, n, k)) return kLongK224;
    const int pairs = target / 2;
    const int rows = m / wide.block_m;
    const bool direct = k <= 4096 && (m <= 512 || n == 128);
    if (n >= 640 && k <= 8192 && rows * CeilDiv(n, narrow.block_n) <= pairs) {
        // Keep the 4x16 grid independent of the extra, partial N tile.
        if (FitsRowTma96(kDirect128x96Row, m, n, k)) return kGrid128x96Row;
        if (FitsRowTma96(kDirect128x96RowTail, m, n, k)) {
            return kGrid128x96RowTail;
        }
        return direct ? kGrid128x96 : kPair128x96P16;
    }
    // A direct grid can use the last pairs even at short K.
    const int count = rows * CeilDiv(n, wide.block_n);
    if (direct && count <= pairs) {
        // Two rows share B, while each A tile feeds 29 to 38 columns.
        if (rows == 2 && k >= 3584) {
            return kGrid128x128EvictB;
        }
        return kGrid128x128;
    }
    return count <= (k < 2048 ? 64 : pairs) ? kPair128x128P14 : -1;
}

static_assert(SelectSingleWavePair(1024, 4096, 16384, 152) == kLongK224);
static_assert(SelectSingleWavePair(512, 1536, 4096, 152) == kGrid128x96Row);
static_assert(SelectSingleWavePair(512, 1536, 4096, 148) == -1);
static_assert(SelectSingleWavePair(512, 1536, 4032, 152) == kGrid128x96);
static_assert(SelectSingleWavePair(512, 1600, 4096, 152) == kGrid128x96RowTail);
static_assert(SelectSingleWavePair(512, 1600, 4032, 152) == kGrid128x96);
static_assert(SelectSingleWavePair(256, 4096, 1024, 152) == kGrid128x128);
static_assert(SelectSingleWavePair(256, 4096, 3520, 152) == kGrid128x128);
static_assert(SelectSingleWavePair(256, 4096, 3584, 152) == kGrid128x128EvictB);
static_assert(SelectSingleWavePair(256, 4864, 4096, 152) == kGrid128x128EvictB);
static_assert(SelectSingleWavePair(256, 4928, 4096, 152) == -1);
static_assert(SelectSingleWavePair(512, 1600, 4096, 148) == -1);

// For 152 SMs, balance work across 76 pairs before selecting a tile
// that would split the last wave. All ranges below use whole M tiles.
constexpr int SelectBalancedPair(int m, int n, int k, int target) {
    if (target != 152 || m % 256 || k % 64) {
        return -1;
    }
    // 16 M rows: seven 224-column waves and a 160-column tail.
    if (FitsMixedN(m, n, k, target, 8, 16)) return kMixedEightWave16Row;
    const int pairs = target / 2;
    if (k == 1024 && m >= 256 && m <= 2048 && n >= 8192 && n <= 32768 &&
        n % 256 == 0) {
        // Short K: prefer near-full 224 grids. For longer grids of
        // 192-column tiles, require every pair to have equal work.
        const int tiles = (m / 256) * CeilDiv(n, kBF16_256x224_pair.block_n);
        const int waves = CeilDiv(tiles, pairs);
        // Use all 76 pairs on the final wave at N=192 or N=160.
        if (FitsMixedN(m, n, k, target, waves, 8)) {
            return waves == 8 ? kMixedEightWave : kMixedN;
        }
        if (waves <= 4 && 100 * tiles >= 96 * waves * pairs) {
            if (!FitsShortK224(m, n, k)) return kPair256x224;
            // Four nearly full waves. Keep the shorter schedules unchanged.
            if (waves == 4 && FitsStaggered224(m, n, k)) {
                return kStaggered224;
            }
            return kShortK224;
        }
        if (m >= 1024 && n >= 16384) {
            const int count =
                (m / 256) * CeilDiv(n, kBF16_256x192_pair.block_n);
            // Eight rows by 171 columns fill 18 waves exactly. Other
            // long grids did not consistently beat 256-column tiles.
            if ((count <= 9 * pairs && count % pairs == 0) ||
                (m == 2048 && count == 18 * pairs)) {
                return kPair256x192;
            }
        }
    }
    // Two waves of 16 x 9 tiles use 144 of 152 slots. A tenth column
    // would require a third wave, so keep the wider tile above 1536.
    if (m == 16 * kBF16_256x176_pair.block_m && n >= 1472 && n <= 1536 &&
        n % 64 == 0 && k >= 3584 && k <= 4096) {
        return kPair256x176;
    }
    // A narrower tile reduces per-pair work while still fitting one wave.
    if (m >= 768 && m <= 2048 && n >= 768 && n <= 2304 && n % 64 == 0 &&
        k >= 2048 && k <= 8192) {
        constexpr auto t = kBF16_256x96_pair;
        const int cols = CeilDiv(n, t.block_n);
        const int tiles = (m / t.act_m()) * cols;
        if (tiles >= 64 && tiles <= pairs && 20 * cols * t.block_n <= 21 * n) {
            return kPair256x96;
        }
    }
    // Reuse B across two M tiles. At 4096 x 4096 this gives 8 x 19
    // tiles, exactly two waves. Limit N padding to 5% and idle pairs
    // to 3%. Only the two-wave case amortizes the extra work at low K.
    constexpr auto t = kBF16_256x224_pair_dual_m;
    if (m >= 2048 && m <= 8192 && m % t.act_m() == 0 && n >= 4096 &&
        n <= 8192 && n % 256 == 0 && k >= 3584 && k <= 16384) {
        const int cols = CeilDiv(n, t.block_n);
        const int tiles = (m / t.act_m()) * cols;
        const int waves = CeilDiv(tiles, pairs);
        if (waves <= 4 && (k >= 8192 || waves == 2) &&
            100 * tiles >= 97 * waves * pairs &&
            20 * cols * t.block_n <= 21 * n) {
            return kPair256x224DualM;
        }
    }
    return -1;
}

static_assert(SelectBalancedPair(4096, 1536, 4096, 152) == kPair256x176);
static_assert(SelectBalancedPair(4096, 1600, 4096, 152) == -1);
static_assert(SelectBalancedPair(4096, 1536, 4096, 148) == -1);
static_assert(SelectBalancedPair(2048, 32768, 1024, 152) == kPair256x192);
static_assert(SelectBalancedPair(2048, 32512, 1024, 152) == -1);
static_assert(SelectBalancedPair(2048, 16384, 1024, 152) == kMixedEightWave);
static_assert(SelectBalancedPair(4096, 8192, 1024, 152) ==
              kMixedEightWave16Row);
static_assert(SelectBalancedPair(2048, 8192, 1024, 152) == kMixedN);
static_assert(SelectBalancedPair(1024, 16384, 1024, 152) == kStaggered224);
static_assert(SelectBalancedPair(2048, 8192, 1024, 148) == -1);
static_assert(SelectBalancedPair(768, 16384, 1024, 152) == kPair256x224);

// The dense ladder; -1 when no tile supports the shape.
inline int SelectBF16Cfg(int m, int n, int k, int sm_count) {
    const int target = sm_count > 0 ? sm_count : GetSmCount();
    const int grid = SelectBF16ReuseGrid(m, n, k, target);
    if (grid >= 0) return grid;
    const int thin = SelectThinSingleWave(m, n, k, target);
    if (thin >= 0) return thin;
    if (m >= 128) {
        const int single_wave = SelectSingleWavePair(m, n, k, target);
        if (single_wave >= 0) {
            return single_wave;
        }
        const int balanced = SelectBalancedPair(m, n, k, target);
        if (balanced == kShortK224 || balanced == kStaggered224 ||
            balanced == kMixedEightWave || balanced == kMixedN ||
            balanced == kMixedEightWave16Row) {
            // Preserve the diagnostic N-fast override on the original tile.
            static const bool m_fast = [] {
                const char* e = std::getenv("HALOPS_TRAVERSE_MFAST");
                return e == nullptr || e[0] != '0';
            }();
            if (!m_fast) {
                if (balanced == kMixedEightWave16Row) return kPair256x256P7;
                return balanced == kMixedEightWave ? kPair256x256
                                                   : kPair256x224;
            }
        }
        if (balanced >= 0) {
            return balanced;
        }
        const int cfg = m >= 4096 ? SelectLargeMTile(m, n, k, target)
                                  : SelectMidMTile(m, n, k, target);
        if (cfg == kPair256x256 && PreferPair224(m, n, k, target)) {
            // Four rows fit in one wave of 76 pairs. Keep the persistent
            // schedule when the next row or column needs a second wave.
            if (m == 4 * kDirect256x224EvictB.block_m &&
                4 * CeilDiv(n, kDirect256x224EvictB.block_n) <= target / 2) {
                return kGrid256x224EvictB;
            }
            return kPair256x224;
        }
        if (cfg == kPair256x256P7 && UseDualM(m, n, k, target)) {
            return kPair256x256DualM;
        }
        if (PreferPair192(cfg, m, n, k, target)) {
            return kPair256x192;
        }
        if (cfg == kPair256x256P7 && UseBF16TmaStore(m, n, k, target)) {
            return FitsTmaEvictD(m, n, k) ? kTmaEvictD : kPair256x256TmaStore;
        }
        if (cfg == kPair256x256P7 && UseGroup16(m, n, k, target)) {
            return FitsGroupedTmaEvictD(m, n, k) ? kGroupedTmaEvictD
                                                 : kPair256x256Group16;
        }
        return cfg;
    }
    if (SkipSwapForThinM(m, n, k, sm_count)) {
        return SelectThinMTile(m, n, k, target);
    }
    return SelectSwapABTile(m, n, k, target);
}

enum ContiguousTile : int {
    kContPair256x256 = Bf16TileId(kBF16_256x256_pair_p7),
    kContPair256x128 = Bf16TileId(kBF16_256x128_pair_p9),
    kContM128x256 = Bf16TileId(kBF16_128x256_ovlp16),
    kContM128x128 = Bf16TileId(kBF16_128x128_p6),
    kContM128x64 = Bf16TileId(kBF16_128x64_ovlp16),
    kContSwap128x64 = Bf16TileId(kBF16_128x64_swap),
};
static_assert(kContSwap128x64 >= 0 &&
                  kContSwap128x64 < static_cast<int>(kBF16Tiles.size()),
              "BF16 contiguous tile id outside kBF16Tiles");

// m is the total token count.
inline int SelectBF16ContiguousCfg(int m, int n, int k, int sm_count) {
    if (m >= 4096) {
        return kContPair256x256;
    }
    if (m >= 128) {
        // The 1-CTA MMA keeps M=128; refine N only.
        const int target = sm_count > 0 ? sm_count : GetSmCount();
        auto tiles = [&](int tm, int tn) {
            return CeilDiv(m, tm) * CeilDiv(n, tn);
        };
        // Pair-UMMA weight multicast spans two SMs per cluster.
        const int clusters = CeilDiv(m, 256) * CeilDiv(n, 256);
        if (m % 256 == 0 && n % 256 == 0 && k % 64 == 0 &&
            clusters * 2 >= target) {
            // Tuned 256x128 cluster-count cap: 2 * target.
            const bool square_like = (n % 128 == 0) && (clusters <= 2 * target);
            return square_like ? kContPair256x128 : kContPair256x256;
        }
        // Halving N doubles A-panel reloads; keep 128x64 within one wave.
        if (tiles(128, 256) < target && (n % 128 == 0)) {
            if (tiles(128, 64) <= target && (n % 64 == 0)) {
                return kContM128x64;
            }
            return kContM128x128;
        }
        return kContM128x256;
    }
    return kContSwap128x64;
}

enum MaskedTile : int {
    kMaskM128x256 = Bf16TileId(kBF16_128x256_ovlp16),
    kMaskSwap128x64 = Bf16TileId(kBF16_128x64_swap),
    kMaskM128x128 = Bf16TileId(kBF16_128x128_p6),
    kMaskM128x64 = Bf16TileId(kBF16_128x64_ovlp16),
    kMaskPair256x256 = Bf16TileId(kBF16_256x256_pair_p7),
    kMaskPair256x128 = Bf16TileId(kBF16_256x128_pair_p9),
};
static_assert(kMaskPair256x128 >= 0 &&
                  kMaskPair256x128 < static_cast<int>(kBF16Tiles.size()),
              "BF16 masked tile id outside kBF16Tiles");

// mm is padded rows per expert.
inline int SelectBF16MaskedCfg(int num_experts, int mm, int n, int k,
                               int sm_count) {
    if (mm >= 4096) {
        return kMaskPair256x256;
    }
    if (mm >= 128) {
        const int target = sm_count > 0 ? sm_count : GetSmCount();
        auto tiles = [&](int tm, int tn) {
            return num_experts * CeilDiv(mm, tm) * CeilDiv(n, tn);
        };
        const int clusters = num_experts * CeilDiv(mm, 256) * CeilDiv(n, 256);
        if (mm % 256 == 0 && n % 256 == 0 && k % 64 == 0 &&
            clusters * 2 >= target) {
            const bool square_like = (n % 128 == 0) && (clusters <= 2 * target);
            return square_like ? kMaskPair256x128 : kMaskPair256x256;
        }
        // Keep wide N for reuse unless the grid underfills.
        if (tiles(128, 256) < target && (n % 128 == 0)) {
            if (tiles(128, 64) <= target && (n % 64 == 0)) {
                return kMaskM128x64;
            }
            return kMaskM128x128;
        }
        return kMaskM128x256;
    }
    return kMaskSwap128x64;
}

enum BatchTile : int {
    kBatchPair256x256 = Bf16TileId(kBF16_256x256_pair),
    kBatchM128x256 = Bf16TileId(kBF16_128x256_ovlp16),
    kBatchSwap128x64 = Bf16TileId(kBF16_128x64_swap),
};
static_assert(kBatchSwap128x64 >= 0 &&
                  kBatchSwap128x64 < static_cast<int>(kBF16Tiles.size()),
              "BF16 batch tile id outside kBF16Tiles");

// m is one batch item's row count.
inline int SelectBF16BatchCfg(int m, int n, int k) {
    if (m % 256 == 0 && n % 256 == 0) {
        return kBatchPair256x256;
    }
    if (m % 128 == 0 && n % 256 == 0) {
        return kBatchM128x256;
    }
    if (m % 64 == 0 && n % 128 == 0) {
        return kBatchSwap128x64;
    }
    return -1;
}

inline int PickBf16Tile(KernelMode mode, const GemmShape& shape) {
    switch (mode) {
        case KernelMode::Dense:
            return SelectBF16Cfg(shape.m, shape.n, shape.k, shape.sm_count);
        case KernelMode::Contiguous:
            return SelectBF16ContiguousCfg(shape.m, shape.n, shape.k,
                                           shape.sm_count);
        case KernelMode::Masked:
            return SelectBF16MaskedCfg(shape.m_grid / shape.m, shape.m, shape.n,
                                       shape.k, shape.sm_count);
        case KernelMode::Batch:
            return SelectBF16BatchCfg(shape.m, shape.n, shape.k);
    }
    return -1;
}

}  // namespace bf16
}  // namespace halops
