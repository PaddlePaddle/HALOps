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

#include <algorithm>
#include <cstdint>
#include <limits>

#include "common/cuda_utils.h"
#include "common/pdl.cuh"
#include "kernel/gemm/nf12_utils.cuh"

namespace halops {
namespace nf12 {

struct Nf12Config {
    static constexpr uint32_t kBlockN = 128;
    static constexpr uint32_t kBlockK = 64;
    static constexpr uint32_t kUmmaK = 16;
    static constexpr uint32_t kStoreM = 16;
    static constexpr uint32_t kNumEpilogueWarps = 4;
    static constexpr uint32_t kNumDecodeWGs = 4;
    static constexpr uint32_t kNumThreads = 256 + 128 * kNumDecodeWGs;
    static constexpr uint32_t kTileEscapes = 8;
    // Tile layout: metadata [2,128,4] u32, lows [4,128,2] u64, then inline
    // escapes.
    static constexpr uint32_t kMetaBytes = kBlockN * kBlockK / 2;
    static constexpr uint32_t kDenseTileBytes = kBlockN * kBlockK * 3 / 2;
    static constexpr uint32_t kTileBytes = kDenseTileBytes + kTileEscapes * 16;
    static constexpr uint32_t kTmemCols = 512;
    static constexpr uint32_t kAStageCols = kBlockK / 2;
    static constexpr uint32_t kSmemCapacity = 232448;
    static constexpr uint32_t kMaxCompStages = 24;
};

__device__ __forceinline__ uint4 nf12_decode8(uint32_t meta, uint32_t l0,
                                              uint32_t l1, uint32_t mask) {
    const uint32_t ha = (meta & mask) | 0x38383838u;
    const uint32_t hb = (__funnelshift_l(meta, meta, 4) & mask) | 0x38383838u;
    return make_uint4(__byte_perm(l0, ha, 0x5140), __byte_perm(l0, ha, 0x7362),
                      __byte_perm(l1, hb, 0x5140), __byte_perm(l1, hb, 0x7362));
}

template <uint32_t kStages>
struct Ring {
    uint32_t idx = 0, phase = 0;
    __device__ __forceinline__ void advance() {
        idx = idx + 1 == kStages ? 0 : idx + 1;
        phase ^= idx == 0;
    }
    __device__ __forceinline__ void advance_by(uint32_t step) {
        idx += step;
        if (idx >= kStages) idx -= kStages, phase ^= 1;
    }
};

template <uint32_t BLOCK_M, uint32_t kAStages>
constexpr uint32_t nf12_cd_stages() {
    using C = Nf12Config;
    if (2 * BLOCK_M + kAStages * C::kAStageCols <= C::kTmemCols) return 2;
    const uint32_t shared =
        (2 * BLOCK_M + kAStages * C::kAStageCols - C::kTmemCols) / C::kStoreM;
    const uint32_t rest = BLOCK_M / C::kStoreM - shared;
    return shared > rest ? shared : rest;
}

template <uint32_t BLOCK_M>
constexpr uint32_t nf12_num_ctas() {
    return BLOCK_M >= 32 ? 2 : 1;
}

template <uint32_t BLOCK_M>
constexpr uint32_t nf12_num_pairs() {
    return nf12_num_ctas<BLOCK_M>() == 2 && BLOCK_M >= 64 && BLOCK_M <= 128 ? 2
                                                                            : 1;
}

template <uint32_t BLOCK_M, uint32_t kCompStages, uint32_t kXStages,
          uint32_t kAStages>
struct alignas(1024) Nf12SharedStorage {
    using C = Nf12Config;
    __nv_bfloat16 x[kXStages][BLOCK_M / nf12_num_ctas<BLOCK_M>() * C::kBlockK];
    __nv_bfloat16 cd[C::kNumEpilogueWarps][nf12_cd_stages<BLOCK_M, kAStages>()]
                    [C::kStoreM * 32];
    uint4 comp[kCompStages][C::kTileBytes / 16];
    Barrier comp_full[kCompStages];
    Barrier comp_empty[kCompStages];
    Barrier x_full[kXStages];
    Barrier x_empty[kXStages];
    Barrier a_full[kAStages];
    Barrier a_empty[kAStages];
    Barrier tmem_full[2];
    Barrier tmem_empty[2];
    uint32_t tmem_ptr;
};

template <uint32_t BLOCK_M>
constexpr uint32_t nf12_x_stages() {
    return BLOCK_M < 128 ? 6 : BLOCK_M == 128 ? 8 : 4;
}

template <uint32_t BLOCK_M>
constexpr uint32_t nf12_a_stages() {
    return BLOCK_M > 128 ? 4
                         : (Nf12Config::kTmemCols - 2 * BLOCK_M) /
                               Nf12Config::kAStageCols;
}

template <uint32_t BLOCK_M>
constexpr uint32_t nf12_comp_stages() {
    using C = Nf12Config;
    constexpr uint32_t kFixed =
        nf12_x_stages<BLOCK_M>() * (BLOCK_M / nf12_num_ctas<BLOCK_M>()) *
            C::kBlockK * 2 +
        C::kNumEpilogueWarps *
            nf12_cd_stages<BLOCK_M, nf12_a_stages<BLOCK_M>()>() * C::kStoreM *
            32 * 2 +
        2048;
    uint32_t n = (C::kSmemCapacity - kFixed) / C::kTileBytes;
    n = n < C::kMaxCompStages ? n : C::kMaxCompStages;
    return n / C::kNumDecodeWGs * C::kNumDecodeWGs;
}

template <uint32_t BLOCK_M, uint32_t kCompStages, uint32_t kXStages,
          uint32_t kAStages>
__global__ void __launch_bounds__(Nf12Config::kNumThreads, 1)
    nf12_gemm_kernel(const __grid_constant__ CUtensorMap tmap_x,
                     const __grid_constant__ CUtensorMap tmap_d,
                     const uint8_t *__restrict__ tiles,
                     const uint4 *__restrict__ escapes,
                     const uint32_t last_escape, const uint32_t m,
                     const uint32_t n, const uint32_t num_k_blocks,
                     const float alpha) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && (__CUDA_ARCH__ < 1200)
    using C = Nf12Config;
    using Storage = Nf12SharedStorage<BLOCK_M, kCompStages, kXStages, kAStages>;
    static_assert(BLOCK_M % 16 == 0 && BLOCK_M >= 16 && BLOCK_M <= 256);
    static_assert(sizeof(Storage) <= C::kSmemCapacity);
    static_assert(offsetof(Storage, cd) % 512 == 0);
    constexpr uint32_t kNumCtas = nf12_num_ctas<BLOCK_M>();
    constexpr uint32_t kCDStages = nf12_cd_stages<BLOCK_M, kAStages>();
    constexpr uint32_t kXBytes = BLOCK_M / kNumCtas * C::kBlockK * 2;
    constexpr uint32_t kNumPairs = nf12_num_pairs<BLOCK_M>();
    constexpr uint32_t kClusterSize = kNumCtas * kNumPairs;
    constexpr uint32_t kXRows = BLOCK_M / kClusterSize;
    // Sliding accumulators must release the overlapping columns first.
    constexpr uint32_t kAColBase = C::kTmemCols - kAStages * C::kAStageCols;
    constexpr uint32_t kAccOdd =
        kAColBase - BLOCK_M < BLOCK_M ? kAColBase - BLOCK_M : BLOCK_M;
    constexpr uint32_t kNumChunks = BLOCK_M / C::kStoreM;
    constexpr uint32_t kOverlapChunks = (BLOCK_M - kAccOdd) / C::kStoreM;
    constexpr bool kSliding = kOverlapChunks > 0;
    constexpr uint32_t kNumAccBarriers = kSliding ? 1 : 2;
    static_assert(kAColBase >= BLOCK_M && kOverlapChunks < kNumChunks);
    constexpr uint32_t kEpiBatch = 2;
    static_assert(!kSliding ||
                  (kOverlapChunks % kEpiBatch == 0 &&
                   (kNumChunks - kOverlapChunks) % kEpiBatch == 0));
    // A parity wait must never alias a previous generation of the same slot.
    static_assert(kAStages >= C::kNumDecodeWGs &&
                  (kCompStages % C::kNumDecodeWGs == 0 ||
                   kCompStages >= kAStages + C::kNumDecodeWGs));

    extern __shared__ __align__(1024) uint8_t smem_raw[];
    auto &s = *reinterpret_cast<Storage *>(smem_raw);
    const uint32_t warp = threadIdx.x / 32;
    const uint32_t lane = threadIdx.x % 32;
    using Allocator =
        cute::conditional_t<kNumCtas == 1, cute::TMEM::Allocator1Sm,
                            cute::TMEM::Allocator2Sm>;
    const uint32_t cluster_rank =
        kClusterSize == 1 ? 0 : cute::block_rank_in_cluster();
    const uint32_t cta_rank = cluster_rank % kNumCtas;
    const uint32_t pair = cluster_rank / kNumCtas;
    const bool is_leader = cta_rank == 0;
    const uint32_t leader_rank = pair * kNumCtas;
    const uint16_t pair_mask = static_cast<uint16_t>(0b11u << leader_rank);
    auto leader_arrive = [&](Barrier &bar) {
        if constexpr (kNumCtas == 1)
            bar.arrive();
        else
            bar.arrive(leader_rank);
    };
    auto commit = [&](const Barrier &bar) {
        if constexpr (kNumCtas == 1)
            umma_commit(bar);
        else
            umma_commit_2sm(bar, pair_mask);
    };

    const uint32_t num_m_blocks = ceil_div(m, BLOCK_M);
    const uint32_t num_n_blocks = ceil_div(n, C::kBlockN);
    const uint32_t num_jobs =
        num_m_blocks * ceil_div(num_n_blocks, kClusterSize);
    const uint32_t first_job = blockIdx.x / kClusterSize;
    const uint32_t num_units = gridDim.x / kClusterSize;
    const uint32_t num_my_tiles =
        first_job < num_jobs ? (num_jobs - first_job - 1) / num_units + 1 : 0;
    // Extra CTAs decode the last valid block and rely on clipped TMA stores.
    auto tile_coords = [&](uint32_t t, uint32_t &m_block, uint32_t &n_block) {
        const uint32_t job = first_job + t * num_units;
        m_block = job % num_m_blocks;
        n_block = job / num_m_blocks * kClusterSize + cluster_rank;
    };

    if constexpr (kNumCtas > 1)
        cute::cluster_arrive_relaxed(), cute::cluster_wait();
    if (warp == 0 && cute::elect_one_sync()) {
        cute::prefetch_tma_descriptor(&tmap_x);
        cute::prefetch_tma_descriptor(&tmap_d);
    } else if (warp == 1 && cute::elect_one_sync()) {
        for (uint32_t i = 0; i < kCompStages; ++i) {
            s.comp_full[i].init(1);
            s.comp_empty[i].init(4);
        }
        for (uint32_t i = 0; i < kXStages; ++i) {
            s.x_full[i].init(kNumCtas);
            s.x_empty[i].init(kNumPairs);
        }
        for (uint32_t i = 0; i < kAStages; ++i) {
            s.a_full[i].init(4 * kNumCtas);
            s.a_empty[i].init(1);
        }
        for (uint32_t i = 0; i < 2; ++i) {
            s.tmem_full[i].init(1);
            s.tmem_empty[i].init(C::kNumEpilogueWarps * kNumCtas);
        }
        cutlass::arch::fence_barrier_init();
    } else if (warp == 2) {
        Allocator allocator;
        allocator.allocate(C::kTmemCols, &s.tmem_ptr);
        allocator.release_allocation_lock();
    }
    __syncwarp();
    tcgen05_before_thread_sync();
    // Initialize the leader's barriers before any remote arrivals.
    if constexpr (kNumCtas > 1)
        cute::cluster_arrive(), cute::cluster_wait();
    else
        __syncthreads();
    tcgen05_after_thread_sync();
    const uint32_t tmem_base = s.tmem_ptr;
    pdl_trigger();

    if (warp == 0) {
        if (cute::elect_one_sync()) {
            Ring<kCompStages> r;
            for (uint32_t t = 0; t < num_my_tiles; ++t) {
                uint32_t m_block, n_block;
                tile_coords(t, m_block, n_block);
                n_block = n_block < num_n_blocks ? n_block : num_n_blocks - 1;
                const uint8_t *src = tiles + static_cast<uint64_t>(n_block) *
                                                 num_k_blocks * C::kTileBytes;
                for (uint32_t kb = 0; kb < num_k_blocks; ++kb, r.advance()) {
                    s.comp_empty[r.idx].wait(r.phase ^ 1);
                    s.comp_full[r.idx].arrive_and_expect_tx(C::kTileBytes);
                    bulk_load(s.comp[r.idx], src + uint64_t(kb) * C::kTileBytes,
                              C::kTileBytes, s.comp_full[r.idx]);
                }
            }
        }
        __syncwarp();
    } else if (warp == 3) {
        if (cute::elect_one_sync()) {
            pdl_wait();
            Ring<kXStages> r;
            for (uint32_t t = 0; t < num_my_tiles; ++t) {
                uint32_t m_block, n_block;
                tile_coords(t, m_block, n_block);
                for (uint32_t kb = 0; kb < num_k_blocks; ++kb, r.advance()) {
                    s.x_empty[r.idx].wait(r.phase ^ 1);
                    const int32_t m_row = m_block * BLOCK_M +
                                          cta_rank * (BLOCK_M / kNumCtas) +
                                          pair * kXRows;
                    if constexpr (kNumCtas == 1) {
                        s.x_full[r.idx].arrive_and_expect_tx(kXBytes);
                        tma_load_2d(&tmap_x, s.x_full[r.idx], s.x[r.idx],
                                    kb * C::kBlockK, m_row, kEvictLast);
                    } else {
                        if (is_leader)
                            s.x_full[r.idx].arrive_and_expect_tx(kXBytes *
                                                                 kNumCtas);
                        else
                            s.x_full[r.idx].arrive(leader_rank);
                        if constexpr (kNumPairs == 1)
                            tma_load_2d_2sm(&tmap_x, s.x_full[r.idx],
                                            s.x[r.idx], kb * C::kBlockK, m_row,
                                            kEvictLast);
                        else
                            tma_load_2d_2sm_mc(
                                &tmap_x, s.x_full[r.idx],
                                s.x[r.idx] + pair * kXRows * C::kBlockK,
                                static_cast<uint16_t>(0b101u << cta_rank),
                                kb * C::kBlockK, m_row, kEvictLast);
                    }
                }
            }
        }
        __syncwarp();
    } else if (warp == 1) {
        if (is_leader && cute::elect_one_sync()) {
            const uint32_t kIdesc = static_cast<uint32_t>(
                cute::UMMA::make_runtime_instr_desc<
                    cute::bfloat16_t, cute::bfloat16_t, float,
                    C::kBlockN * kNumCtas, BLOCK_M, cute::UMMA::Major::K,
                    cute::UMMA::Major::K>() >>
                32);
            Ring<kXStages> xr;
            Ring<kAStages> ar;
            for (uint32_t t = 0; t < num_my_tiles; ++t) {
                const uint32_t accum = t % kNumAccBarriers;
                s.tmem_empty[accum].wait(((t / kNumAccBarriers) & 1) ^ 1);
                tcgen05_after_thread_sync();
                const uint32_t tmem_d = tmem_base + (t & 1) * kAccOdd;
                for (uint32_t kb = 0; kb < num_k_blocks;
                     ++kb, xr.advance(), ar.advance()) {
                    s.a_full[ar.idx].wait(ar.phase);
                    s.x_full[xr.idx].wait(xr.phase);
                    tcgen05_after_thread_sync();
                    const uint64_t desc_x = make_sw128_desc(s.x[xr.idx]);
                    const uint32_t tmem_a =
                        tmem_base + kAColBase + ar.idx * C::kAStageCols;
#    pragma unroll
                    for (uint32_t kk = 0; kk < C::kBlockK / C::kUmmaK; ++kk) {
                        if constexpr (kNumCtas == 1)
                            umma_bf16_ts(tmem_d, tmem_a + kk * (C::kUmmaK / 2),
                                         desc_x + 2 * kk, kIdesc,
                                         (kb | kk) != 0);
                        else
                            umma_bf16_ts_2sm(
                                tmem_d, tmem_a + kk * (C::kUmmaK / 2),
                                desc_x + 2 * kk, kIdesc, (kb | kk) != 0);
                    }
                    if constexpr (kNumPairs == 1)
                        commit(s.x_empty[xr.idx]);
                    else
                        umma_commit_2sm(s.x_empty[xr.idx], 0b1111);
                    commit(s.a_empty[ar.idx]);
                }
                commit(s.tmem_full[accum]);
            }
        }
        __syncwarp();
    } else if (warp >= 8) {
        const uint32_t wg = (threadIdx.x - 256) / 128;
        const uint32_t row = threadIdx.x % 128;
        const uint32_t tmem_lane = tmem_base + (((warp % 4) * 32) << 16);
        Ring<kCompStages> cr;
        Ring<kAStages> ar;
        cr.advance_by(wg), ar.advance_by(wg);
        const uint32_t total = num_my_tiles * num_k_blocks;
        // The checked zero high bit prevents ptxas from rematerializing the
        // mask.
        const uint32_t decode_mask = 0x87878787u ^ (total >> 31);
        for (uint32_t it = wg; it < total; it += C::kNumDecodeWGs,
                      cr.advance_by(C::kNumDecodeWGs),
                      ar.advance_by(C::kNumDecodeWGs)) {
            s.comp_full[cr.idx].wait(cr.phase);
            const uint4 *comp = s.comp[cr.idx];
            uint4 meta4[2], low4[4];
#    pragma unroll
            for (uint32_t q = 0; q < 2; ++q)
                meta4[q] = comp[q * C::kBlockN + row];
#    pragma unroll
            for (uint32_t p = 0; p < 4; ++p)
                low4[p] = comp[C::kMetaBytes / 16 + p * C::kBlockN + row];
            const uint32_t meta[8] = {meta4[0].x, meta4[0].y, meta4[0].z,
                                      meta4[0].w, meta4[1].x, meta4[1].y,
                                      meta4[1].z, meta4[1].w};
            const uint32_t low[16] = {
                low4[0].x, low4[0].y, low4[0].z, low4[0].w,
                low4[1].x, low4[1].y, low4[1].z, low4[1].w,
                low4[2].x, low4[2].y, low4[2].z, low4[2].w,
                low4[3].x, low4[3].y, low4[3].z, low4[3].w};
            uint32_t out[32];
#    pragma unroll
            for (uint32_t g = 0; g < 8; ++g) {
                const uint4 o = nf12_decode8(meta[g], low[2 * g],
                                             low[2 * g + 1], decode_mask);
                out[4 * g] = o.x, out[4 * g + 1] = o.y;
                out[4 * g + 2] = o.z, out[4 * g + 3] = o.w;
            }
            // Zero metadata selects an escape. Bit 31 of L0 selects global
            // storage.
            uint32_t meta_min = meta[0];
#    pragma unroll
            for (uint32_t g = 1; g < 8; ++g) meta_min = min(meta_min, meta[g]);
            if (meta_min == 0u) {
#    pragma unroll
                for (uint32_t g = 0; g < 8; ++g) {
                    if (meta[g] == 0u) {
                        const uint32_t l0 = low[2 * g];
                        const uint4 o =
                            (l0 >> 31) == 0
                                ? comp[C::kDenseTileBytes / 16 +
                                       (l0 % C::kTileEscapes)]
                                : __ldg(escapes +
                                        min(l0 & 0x7fffffffu, last_escape));
                        out[4 * g] = o.x, out[4 * g + 1] = o.y;
                        out[4 * g + 2] = o.z, out[4 * g + 3] = o.w;
                    }
                }
            }
            s.a_empty[ar.idx].wait(ar.phase ^ 1);
            tcgen05_after_thread_sync();
            tmem_store_32(tmem_lane + kAColBase + ar.idx * C::kAStageCols, out);
            tmem_store_wait();
            tcgen05_before_thread_sync();
            __syncwarp();
            // Keep the slot until TMEM stores have consumed all shared escape
            // loads.
            if (lane == 0) {
                s.comp_empty[cr.idx].arrive();
                leader_arrive(s.a_full[ar.idx]);
            }
        }
    } else if (warp >= 4) {
        const uint32_t ew = warp - 4;
        pdl_wait();
        uint32_t cd = 0;
        for (uint32_t t = 0; t < num_my_tiles; ++t) {
            uint32_t m_block, n_block;
            tile_coords(t, m_block, n_block);
            const uint32_t accum = t % kNumAccBarriers;
            s.tmem_full[accum].wait((t / kNumAccBarriers) & 1);
            tcgen05_after_thread_sync();
            const uint32_t m0 = m_block * BLOCK_M;
            const uint32_t m_valid = m - m0 < BLOCK_M ? m - m0 : BLOCK_M;
            const uint32_t num_chunks = ceil_div(m_valid, C::kStoreM);
            const uint32_t taddr =
                tmem_base + ((ew * 32) << 16) + (t & 1) * kAccOdd;
            auto release = [&] {
                tcgen05_before_thread_sync();
                __syncwarp();
                if (lane == 0) leader_arrive(s.tmem_empty[accum]);
            };
            auto load_chunk = [&](uint32_t c, uint32_t(&v)[16]) {
                tmem_load_16x256b_x2(taddr + c * C::kStoreM, v);
                tmem_load_16x256b_x2(taddr + (16 << 16) + c * C::kStoreM,
                                     v + 8);
            };
            auto write_chunk = [&](const uint32_t(&v)[16],
                                   __nv_bfloat16 *stage) {
                const uint32_t base = cute::cast_smem_ptr_to_uint(stage);
#    pragma unroll
                for (uint32_t p = 0; p < 2; ++p) {
                    uint32_t r[4];
#    pragma unroll
                    for (uint32_t i = 0; i < 4; ++i) {
                        const uint32_t j = 8 * (i / 2) + 4 * p + 2 * (i % 2);
                        r[i] = pack_bf16x2(__uint_as_float(v[j]) * alpha,
                                           __uint_as_float(v[j + 1]) * alpha);
                    }
                    const uint32_t tok = 8 * p + lane % 8;
                    stmatrix_x4_trans(
                        base + tok * 64 + (((lane / 8) ^ (tok / 2 % 4)) << 4),
                        r[0], r[1], r[2], r[3]);
                }
            };
            auto stage_chunk = [&](uint32_t c, __nv_bfloat16 *stage,
                                   bool last) {
                uint32_t v[16];
                load_chunk(c, v);
                tmem_load_wait();
                if (last) release();
                write_chunk(v, stage);
            };
            auto store_chunk = [&](uint32_t c, __nv_bfloat16 *stage) {
                cute::SM90_TMA_STORE_2D::copy(&tmap_d, stage,
                                              n_block * C::kBlockN + ew * 32,
                                              m0 + c * C::kStoreM);
            };
            if constexpr (kSliding) {
#    pragma unroll
                for (uint32_t part = 0; part < 2; ++part) {
                    const uint32_t first = part == 0 ? 0 : kOverlapChunks;
                    const uint32_t count = part == 0
                                               ? kOverlapChunks
                                               : kNumChunks - kOverlapChunks;
                    if (lane == 0) cute::tma_store_wait<0>();
                    __syncwarp();
#    pragma unroll 1
                    for (uint32_t i = 0; i < count; i += kEpiBatch) {
                        uint32_t v[kEpiBatch][16];
#    pragma unroll
                        for (uint32_t j = 0; j < kEpiBatch; ++j) {
                            const uint32_t c =
                                (t & 1) == 0 ? kNumChunks - 1 - (first + i + j)
                                             : first + i + j;
                            load_chunk(c, v[j]);
                        }
                        tmem_load_wait();
#    pragma unroll
                        for (uint32_t j = 0; j < kEpiBatch; ++j)
                            write_chunk(v[j], s.cd[ew][i + j]);
                    }
                    if (part == 0) release();
                    cute::tma_store_fence();
                    __syncwarp();
                    if (lane == 0) {
                        for (uint32_t i = 0; i < count; ++i) {
                            const uint32_t c =
                                (t & 1) == 0 ? kNumChunks - 1 - (first + i)
                                             : first + i;
                            if (c < num_chunks) store_chunk(c, s.cd[ew][i]);
                        }
                        cute::tma_store_arrive();
                    }
                }
            } else {
#    pragma unroll 1
                for (uint32_t c = 0; c < num_chunks; ++c) {
                    if (lane == 0) cute::tma_store_wait<kCDStages - 1>();
                    __syncwarp();
                    stage_chunk(c, s.cd[ew][cd], c == num_chunks - 1);
                    cute::tma_store_fence();
                    __syncwarp();
                    if (lane == 0) {
                        store_chunk(c, s.cd[ew][cd]);
                        cute::tma_store_arrive();
                    }
                    cd = cd + 1 == kCDStages ? 0 : cd + 1;
                }
            }
        }
        if (lane == 0) cute::tma_store_wait<0>();
        __syncwarp();
    }

    tcgen05_before_thread_sync();
    // Peer CTAs may still reference our SMEM and TMEM.
    if constexpr (kNumCtas > 1)
        cute::cluster_arrive(), cute::cluster_wait();
    else
        __syncthreads();
    if (warp == 2) {
        tcgen05_after_thread_sync();
        Allocator().free(tmem_base, C::kTmemCols);
    }
#endif
}

static CUtensorMap MakeNf12TensorMap2d(const void *ptr, uint64_t rows,
                                       uint64_t cols, uint32_t box_rows,
                                       uint32_t box_cols,
                                       CUtensorMapSwizzle swizzle) {
    CUtensorMap desc{};
    const uint64_t dims[2] = {cols, rows};
    const uint64_t strides[1] = {cols * sizeof(__nv_bfloat16)};
    const uint32_t box[2] = {box_cols, box_rows};
    const uint32_t elem_strides[2] = {1, 1};
    TORCH_CHECK(
        cuTensorMapEncodeTiled(
            &desc, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void *>(ptr),
            dims, strides, box, elem_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
            swizzle, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS,
        "NF12 GEMM: TMA descriptor encoding failed");
    return desc;
}

template <uint32_t BLOCK_M>
void Launch(const torch::Tensor &input, const torch::Tensor &tiles,
            const torch::Tensor &escapes, torch::Tensor &output, float alpha,
            uint32_t num_sms, bool use_pdl) {
    const uint32_t m = input.size(0);
    const uint32_t n = output.size(1);
    const uint32_t num_k_blocks = ceil_div(input.size(1), Nf12Config::kBlockK);
    constexpr uint32_t kCompStages = nf12_comp_stages<BLOCK_M>();
    constexpr uint32_t kXStages = nf12_x_stages<BLOCK_M>();
    constexpr uint32_t kAStages = nf12_a_stages<BLOCK_M>();
    constexpr uint32_t kNumCtas =
        nf12_num_ctas<BLOCK_M>() * nf12_num_pairs<BLOCK_M>();
    using Storage = Nf12SharedStorage<BLOCK_M, kCompStages, kXStages, kAStages>;
    const uint32_t k = static_cast<uint32_t>(input.size(1));

    const CUtensorMap tmap_x =
        MakeNf12TensorMap2d(input.data_ptr(), m, k, BLOCK_M / kNumCtas,
                            Nf12Config::kBlockK, CU_TENSOR_MAP_SWIZZLE_128B);
    const CUtensorMap tmap_d =
        MakeNf12TensorMap2d(output.data_ptr(), m, n, Nf12Config::kStoreM, 32,
                            CU_TENSOR_MAP_SWIZZLE_64B);

    auto kernel = nf12_gemm_kernel<BLOCK_M, kCompStages, kXStages, kAStages>;
    constexpr uint32_t kSmemBytes = sizeof(Storage);
    static thread_local int cached_device = -1;
    static thread_local uint32_t max_ctas = 0;
    const int device = input.get_device();
    if (cached_device != device) {
        HALOPS_CUDA_CHECK(cudaFuncSetAttribute(
            kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
        max_ctas = CurrentDeviceSmCount();
        if constexpr (kNumCtas > 1) {
            cudaLaunchAttribute attr{};
            attr.id = cudaLaunchAttributeClusterDimension;
            attr.val.clusterDim.x = kNumCtas;
            attr.val.clusterDim.y = attr.val.clusterDim.z = 1;
            cudaLaunchConfig_t config{};
            config.gridDim = dim3(kNumCtas);
            config.blockDim = dim3(Nf12Config::kNumThreads);
            config.dynamicSmemBytes = kSmemBytes;
            config.attrs = &attr;
            config.numAttrs = 1;
            int clusters = 0;
            HALOPS_CUDA_CHECK(
                cudaOccupancyMaxActiveClusters(&clusters, kernel, &config));
            TORCH_CHECK(clusters > 0, "NF12 GEMM: no resident clusters");
            max_ctas = static_cast<uint32_t>(clusters) * kNumCtas;
        }
        cached_device = device;
    }
    const uint32_t num_jobs =
        ceil_div(m, BLOCK_M) *
        ceil_div(ceil_div(n, Nf12Config::kBlockN), kNumCtas);
    const auto limit = num_sms ? std::min(num_sms, max_ctas) : max_ctas;
    const auto units = std::min(num_jobs, std::max(1u, limit / kNumCtas));
    // The decode mask assumes a zero high bit.
    TORCH_CHECK(
        uint64_t(ceil_div(num_jobs, units)) * num_k_blocks < (1ull << 31),
        "NF12 GEMM: too many K blocks per cluster");
    HALOPS_CUDA_CHECK(LaunchKernelWithPdl(
        kernel, dim3(units * kNumCtas), dim3(Nf12Config::kNumThreads),
        dim3(kNumCtas), kSmemBytes, GetCurrentCUDAStream(input), use_pdl,
        tmap_x, tmap_d, tiles.data_ptr<uint8_t>(),
        reinterpret_cast<const uint4 *>(escapes.data_ptr<int32_t>()),
        static_cast<uint32_t>(escapes.size(0) - 1), m, n, num_k_blocks, alpha));
}

}  // namespace nf12

void Nf12Gemm(const torch::Tensor &input, const torch::Tensor &tiles,
              const torch::Tensor &escapes, torch::Tensor &output, float alpha,
              int sm_count, bool use_pdl, int block_m) {
    using C = nf12::Nf12Config;
    TORCH_CHECK(input.is_cuda(), "NF12 GEMM requires CUDA input");
    const CudaDeviceGuard guard(input.device());
    auto check_matrix = [&](const torch::Tensor &t) {
        TORCH_CHECK(t.device() == input.device() && t.dim() == 2 &&
                        t.is_contiguous() &&
                        reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                    "NF12 GEMM expects contiguous, 16-byte aligned matrices on "
                    "the same CUDA device");
    };
    check_matrix(input);
    check_matrix(tiles);
    check_matrix(escapes);
    check_matrix(output);
    TORCH_CHECK(input.scalar_type() == torch::kBFloat16 &&
                    output.scalar_type() == torch::kBFloat16,
                "NF12 GEMM expects BF16 input and output");
    const int64_t m = input.size(0), n = output.size(1), k = input.size(1);
    TORCH_CHECK(
        output.size(0) == m && n > 0 && k > 0 && n % 8 == 0 && k % 8 == 0,
        "NF12 GEMM expects input [M,K] and output [M,N] with positive N,K "
        "divisible by 8");
    TORCH_CHECK(std::max({m, n, k}) <= std::numeric_limits<int32_t>::max(),
                "NF12 GEMM dimensions exceed TMA coordinate range");
    const int64_t nb = nf12::ceil_div(n, C::kBlockN);
    const int64_t kb = nf12::ceil_div(k, C::kBlockK);
    TORCH_CHECK(tiles.scalar_type() == torch::kUInt8 &&
                    tiles.size(0) == nb * kb && tiles.size(1) == C::kTileBytes,
                "NF12 GEMM: invalid packed tiles");
    TORCH_CHECK(escapes.scalar_type() == torch::kInt32 && escapes.size(0) > 0 &&
                    escapes.size(0) <= (1ll << 31) && escapes.size(1) == 4,
                "NF12 GEMM: invalid escape buffer");
    if (m == 0) return;
    int major = 0;
    HALOPS_CUDA_CHECK(cudaDeviceGetAttribute(
        &major, cudaDevAttrComputeCapabilityMajor, input.get_device()));
    TORCH_CHECK(major == 10, "NF12 GEMM is unsupported on this CUDA device");
    if (block_m == 0) {
        block_m = 16;
        while (block_m < m && block_m < 256) block_m *= 2;
    }
    auto launch = [&]<uint32_t BlockM>() {
        TORCH_CHECK(int64_t(nf12::ceil_div(m, BlockM)) * nb <=
                        std::numeric_limits<int32_t>::max(),
                    "NF12 GEMM: too many tiles");
        nf12::Launch<BlockM>(input, tiles, escapes, output, alpha,
                             std::max(sm_count, 0), use_pdl);
    };
    switch (block_m) {
        case 16:
            return launch.operator()<16>();
        case 32:
            return launch.operator()<32>();
        case 64:
            return launch.operator()<64>();
        case 128:
            return launch.operator()<128>();
        case 256:
            return launch.operator()<256>();
        default:
            TORCH_CHECK(false,
                        "NF12 GEMM: block_m must be 0, 16, 32, 64, 128 or 256");
    }
}

}  // namespace halops
