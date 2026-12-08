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
#include <math_constants.h>

#include <cute/arch/copy_sm80.hpp>
#include <cute/config.hpp>

#include "kernel/mla/decode_pair_mla/intrinsics.cuh"
#include "kernel/mla/decode_pair_mla/kernel_schedule.cuh"
#include "kernel/mla/decode_pair_mla/params.cuh"
#include "kernel/mla/decode_pair_mla/traits.cuh"

namespace halops::mla::detail {

// Resolves union KV indices and gathers raw KV tiles and scales into SMEM.
template <class C>
CUTE_DEVICE void index_warp(const HcaParams& p, const HcaMaps& maps,
                            typename C::Smem& sm, int cta, int w, int lane,
                            int cluster) {
    const int j = w * C::kWarp + lane;
    UnitCursor ahead = start_cursor<C>(sm, cluster);
    Unit au;
    int a_left = 0;
    int a_tile = 0;
    const auto fetch = [&](KeyRaw& r, int slot) {
        if (a_left == 0 && cursor_next<C>(ahead, p, sm.unit_lens, au)) {
            a_left = au.n;
            a_tile = au.off;
        }
        r = {false, false, 1};
        if (a_left > 0) {
            const int pos = a_tile * C::kTile + j;
            const int seg = pos < au.g.n_c4 ? 0 : 1;
            const int ub = seg == 0 ? pos : pos - au.g.n_c4;
            const int ua = ub - seg;
            const int* row = p.idx[seg] + int64_t(au.g.a) * p.ld[seg];
            r = {ua >= 0 && ua < au.g.len[seg][0], ub < au.g.len[seg][1], seg};
            if (r.in_a) cp_async4(&sm.idx_raw[w][slot][lane][0], row + ua);
            if (r.in_b) {
                cp_async4(&sm.idx_raw[w][slot][lane][1], row + p.ld[seg] + ub);
            }
            ++a_tile;
            --a_left;
        }
        cute::cp_async_fence();
    };
    const int n = sm.start[2];
    if constexpr (C::kDsa) {
        if (cta == 1) {
            CUTLASS_PRAGMA_UNROLL
            for (int s = 0; s < C::kStages; ++s) {
                CUTLASS_PRAGMA_UNROLL
                for (int c = 0; c < C::kDsaRopeBytes / C::kChunk; ++c) {
                    *reinterpret_cast<uint4*>(sm.rope_kv[s] +
                                              sw128_offset<C>(j, c)) =
                        uint4{0, 0, 0, 0};
                }
            }
            cutlass::arch::fence_view_async_shared();
        }
    }
    KeyRaw ring[C::kIndexDepth];
    CUTLASS_PRAGMA_UNROLL
    for (int k = 0; k < C::kIndexDepth; ++k) fetch(ring[k], k);
    const auto step = [&](int i, KeyRaw& r, int slot) {
        cute::cp_async_wait<C::kIndexDepth - 1>();
        __syncwarp();
        const int ka = r.in_a ? sm.idx_raw[w][slot][lane][0] : -1;
        const int kb = r.in_b ? sm.idx_raw[w][slot][lane][1] : -1;
        const int seg = r.seg;
        const bool okb = r.in_b && kb >= 0 && kb < p.pool_tokens[seg];
        const bool oka = r.in_a && ka >= 0 && ka < p.pool_tokens[seg];
        const int key = okb ? kb : ka;
        const bool va = oka && ka == key;
        const bool any = okb || va;
        const int page = key >> p.page_shift[seg];
        const int row = key & ((1 << p.page_shift[seg]) - 1);
        const int coord = any ? page * p.page_rows[seg] + row : -1;
        const uint32_t valid = __ballot_sync(~0u, cta == 0 ? va : okb);
        const uint32_t has = __ballot_sync(~0u, any);
        const int is = i % C::kIdxStages;
        Bar::wait(&sm.idx_empty[is], ((i / C::kIdxStages) & 1) ^ 1);
        if (lane == 0) {
            sm.valid[is][w] = valid;
            sm.any[is][w] = has;
            Bar::arrive(&sm.idx_full[is]);
        }
        const int s = i % C::kStages;
        Bar::wait(&sm.kv_empty[s], ((i / C::kStages) & 1) ^ 1);
        if constexpr (C::kDsa) {
            if (any) {
                const uint8_t* const base = p.pool[seg] +
                                            int64_t(page) * p.pool_stride[seg] +
                                            int64_t(row) * C::kDsaRowBytes;
                cp_async8(sm.scales.dsa_sc[s][j],
                          base + C::kDsaScaleOff +
                              cta * (C::kDsaScales / 2) * int(sizeof(float)));
                if (cta == 0) {
                    CUTLASS_PRAGMA_UNROLL
                    for (int c = 0; c < C::kDsaRopeBytes / C::kChunk; ++c) {
                        cp_async16(sm.rope_kv[s] + sw128_offset<C>(j, c),
                                   base + C::kDsaRopeOff + c * C::kChunk);
                    }
                }
            }
            cp_async_arrive_noinc(&sm.raw_full[s]);
            const int src = lane % C::kGroupsPerWarp * C::kGather;
            const int r0 = __shfl_sync(~0u, coord, src);
            const int r1 = __shfl_sync(~0u, coord, src + 1);
            const int r2 = __shfl_sync(~0u, coord, src + 2);
            const int r3 = __shfl_sync(~0u, coord, src + C::kGather - 1);
            if (lane == 0) {
                cutlass::arch::ClusterTransactionBarrier::arrive_and_expect_tx(
                    &sm.raw_full[s], C::kWarp * C::kDsaNopeHalf);
            }
            __syncwarp();
            if (lane < C::kGroupsPerWarp) {
                tma_gather4_no_hint(
                    &maps.raw[cta][0], &sm.raw_full[s],
                    sm.kv[s] + (w * C::kWarp + src) * C::kDsaNopeHalf,
                    cta * C::kHalfDims / 2, r0, r1, r2, r3);
            }
            __syncwarp();
        } else {
            const uint8_t* const sf =
                p.pool[seg] + int64_t(page) * p.pool_stride[seg] +
                (int64_t(1) << p.page_shift[seg]) * C::kRowBytes +
                row * C::kSfBytes;
            if (any) cp_async8(sm.scales.sf[s][j], sf);
            cp_async_arrive_noinc(&sm.raw_full[s]);
            const int src = lane % C::kGroupsPerWarp * C::kGather;
            const int r0 = __shfl_sync(~0u, coord, src);
            const int r1 = __shfl_sync(~0u, coord, src + 1);
            const int r2 = __shfl_sync(~0u, coord, src + 2);
            const int r3 = __shfl_sync(~0u, coord, src + C::kGather - 1);
            const int gseg = __shfl_sync(~0u, seg, src);
            if (lane == 0) {
                cutlass::arch::ClusterTransactionBarrier::arrive_and_expect_tx(
                    &sm.raw_full[s], C::kWarp * C::raw_pitch(cta));
            }
            __syncwarp();
            if (lane < C::kGroupsPerWarp) {
                const CUtensorMap* const map =
                    cta == 0 ? (gseg == 0 ? &maps.raw[0][0] : &maps.raw[0][1])
                             : (gseg == 0 ? &maps.raw[1][0] : &maps.raw[1][1]);
                tma_gather4_no_hint(
                    map, &sm.raw_full[s],
                    sm.kv[s] + (w * C::kWarp + src) * C::raw_pitch(cta),
                    cta * C::kHalfDims / 2, r0, r1, r2, r3);
            }
            __syncwarp();
        }
        fetch(r, slot);
    };
    for (int i = 0; i < n; i += C::kIndexDepth) {
        CUTLASS_PRAGMA_UNROLL
        for (int k = 0; k < C::kIndexDepth; ++k) {
            if (i + k < n) step(i + k, ring[k], k);
        }
    }
}

// Dequantizes gathered fp8 KV stages in place into SW128 bf16 tiles.
template <int kCta, class C>
CUTE_DEVICE void dequant_wg(typename C::Smem& sm, int n, int t) {
    if constexpr (C::kDsa) {
        constexpr int kChunks = C::kHalfDims / C::kChunk;
        constexpr int kLoads = C::kTile * kChunks / C::kWarpGroup;
        constexpr int kPitch = C::kDsaNopeHalf;
        constexpr int kGroupChunks = C::kDsaScaleGroup / C::kChunk;
        for (int i = 0; i < n; ++i) {
            const int s = i % C::kStages;
            const int is = i % C::kIdxStages;
            Bar::wait(&sm.idx_full[is], (i / C::kIdxStages) & 1);
            uint32_t any[2];
            any[0] = sm.any[is][0];
            if constexpr (C::kIndexWarps > 1) {
                any[1] = sm.any[is][1];
            } else {
                any[1] = 0u;
            }
            Bar::wait(&sm.raw_full[s], (i / C::kStages) & 1);
            uint8_t* const stage = sm.kv[s];
            uint4 raw[kLoads];
            float sc[kLoads];
            CUTLASS_PRAGMA_UNROLL
            for (int k = 0; k < kLoads; ++k) {
                const int e = t + k * C::kWarpGroup;
                const int row = e / kChunks;
                const int c = e % kChunks;
                raw[k] = *reinterpret_cast<const uint4*>(stage + row * kPitch +
                                                         c * C::kChunk);
                const float s0 = sm.scales.dsa_sc[s][row][c / kGroupChunks];
                sc[k] =
                    (any[row / C::kWarp] >> (row % C::kWarp)) & 1 ? s0 : 0.0f;
            }
            __syncwarp();
            if (t % C::kWarp == 0) Bar::arrive(&sm.idx_empty[is]);
            NamedBar::sync(C::kWarpGroup, C::kDequantBar);
            CUTLASS_PRAGMA_UNROLL
            for (int k = 0; k < kLoads; ++k) {
                const int e = t + k * C::kWarpGroup;
                const int row = e / kChunks;
                const int c = e % kChunks;
                const bool odd = (c / C::kChunksPerBlock) & 1;
                const int q0 = c % C::kChunksPerBlock * 2;
                uint8_t* const block =
                    stage + c / C::kChunksPerBlock * C::kBlockBytes;
                const uint4 first =
                    dequant8_f32<C>(odd ? raw[k].z : raw[k].x,
                                    odd ? raw[k].w : raw[k].y, sc[k]);
                const uint4 second =
                    dequant8_f32<C>(odd ? raw[k].x : raw[k].z,
                                    odd ? raw[k].y : raw[k].w, sc[k]);
                *reinterpret_cast<uint4*>(
                    block + sw128_offset<C>(row, q0 + odd)) = first;
                *reinterpret_cast<uint4*>(
                    block + sw128_offset<C>(row, q0 + !odd)) = second;
            }
            cutlass::arch::fence_view_async_shared();
            __syncwarp();
            if (t % C::kWarp == 0) Bar::arrive(&sm.kv_full[s], 0, 1);
        }
    } else {
        using Plan = HcaDequantPlan<C, kCta>;
        constexpr int kPitch = C::raw_pitch(kCta);
        for (int i = 0; i < n; ++i) {
            const int s = i % C::kStages;
            const int is = i % C::kIdxStages;
            Bar::wait(&sm.idx_full[is], (i / C::kIdxStages) & 1);
            const uint32_t any[2] = {sm.any[is][0], sm.any[is][1]};
            Bar::wait(&sm.raw_full[s], (i / C::kStages) & 1);
            uint8_t* const stage = sm.kv[s];
            uint4 raw[Plan::kFp8Loads];
            uint8_t e8[Plan::kFp8Loads];
            CUTLASS_PRAGMA_UNROLL
            for (int k = 0; k < Plan::kFp8Loads; ++k) {
                const int e = t + k * C::kWarpGroup;
                const int row = e / Plan::kFp8Chunks;
                const int c = e % Plan::kFp8Chunks;
                raw[k] = *reinterpret_cast<const uint4*>(stage + row * kPitch +
                                                         c * C::kChunk);
                const uint8_t sf = sm.scales.sf[s][row][kCta * C::kLocalBlocks +
                                                        c / C::kChunksPerBlock];
                e8[k] = (any[row / C::kWarp] >> (row % C::kWarp)) & 1 ? sf : 0;
            }
            constexpr int kRopeChunks = cute::max(Plan::kRopeChunks, 1);
            uint4 rope[cute::max(Plan::kRopeLoads, 1)];
            CUTLASS_PRAGMA_UNROLL
            for (int k = 0; k < Plan::kRopeLoads; ++k) {
                const int e = t + k * C::kWarpGroup;
                const int row = e / kRopeChunks;
                const int c = e % kRopeChunks;
                rope[k] = *reinterpret_cast<const uint4*>(
                    stage + row * kPitch + C::kNopeBytes1 + c * C::kChunk);
            }
            __syncwarp();
            if (t % C::kWarp == 0) Bar::arrive(&sm.idx_empty[is]);
            NamedBar::sync(C::kWarpGroup, C::kDequantBar);
            CUTLASS_PRAGMA_UNROLL
            for (int k = 0; k < Plan::kFp8Loads; ++k) {
                const int e = t + k * C::kWarpGroup;
                const int row = e / Plan::kFp8Chunks;
                const int c = e % Plan::kFp8Chunks;
                const bool odd = (c / C::kChunksPerBlock) & 1;
                const int q0 = c % C::kChunksPerBlock * 2;
                uint8_t* const block =
                    stage + c / C::kChunksPerBlock * C::kBlockBytes;
                const uint4 first =
                    dequant8<C>(odd ? raw[k].z : raw[k].x,
                                odd ? raw[k].w : raw[k].y, e8[k]);
                const uint4 second =
                    dequant8<C>(odd ? raw[k].x : raw[k].z,
                                odd ? raw[k].y : raw[k].w, e8[k]);
                *reinterpret_cast<uint4*>(
                    block + sw128_offset<C>(row, q0 + odd)) = first;
                *reinterpret_cast<uint4*>(
                    block + sw128_offset<C>(row, q0 + !odd)) = second;
            }
            CUTLASS_PRAGMA_UNROLL
            for (int k = 0; k < Plan::kRopeLoads; ++k) {
                const int e = t + k * C::kWarpGroup;
                const int row = e / kRopeChunks;
                const int c = e % kRopeChunks;
                *reinterpret_cast<uint4*>(
                    stage + (C::kLocalBlocks - 1) * C::kBlockBytes +
                    sw128_offset<C>(row, c)) = rope[k];
            }
            cutlass::arch::fence_view_async_shared();
            __syncwarp();
            if (t % C::kWarp == 0) Bar::arrive(&sm.kv_full[s], 0, 1);
        }
    }
}

// Issues 2-CTA QK^T UMMAs (and DSA rope ss-UMMAs) into double-buffered TMEM S.
template <class C>
CUTE_DEVICE void qk_warp(const HcaParams& p, typename C::Smem& sm,
                         uint32_t tmem, int cluster) {
    const uint32_t idesc = instr_desc<C, 2 * C::kTile, cute::UMMA::Major::K>();
    UnitCursor cur = start_cursor<C>(sm, cluster);
    Unit u;
    for (int i = 0, unit = 0; cursor_next<C>(cur, p, sm.unit_lens, u); ++unit) {
        Bar::wait(&sm.q_full, unit & 1);
        for (int k = 0; k < u.n; ++k, ++i) {
            const int s = i % C::kStages;
            const int sb = i % 2;
            Bar::wait(&sm.kv_full[s], (i / C::kStages) & 1);
            Bar::wait(&sm.s_empty[sb], ((i / 2) & 1) ^ 1);
            tcgen05_after_thread_sync();
            if (cute::elect_one_sync()) {
                CUTLASS_PRAGMA_UNROLL
                for (int ks = 0; ks < C::kQkSteps; ++ks) {
                    umma_ts_2cta(
                        tmem + C::kTmemS + sb * C::kTmemSCols,
                        tmem + C::kTmemQ + ks * C::kUmmaK / 2,
                        sw128_desc<C>(
                            sm.kv[s] +
                                ks / C::kKStepsPerBlock * C::kBlockBytes +
                                ks % C::kKStepsPerBlock * C::kKStepBytes,
                            C::kChunk),
                        idesc, ks > 0);
                }
                if constexpr (C::kDsa) {
                    CUTLASS_PRAGMA_UNROLL
                    for (int ks = 0; ks < C::kDsaRopeSteps; ++ks) {
                        umma_ss_2cta(
                            tmem + C::kTmemS + sb * C::kTmemSCols,
                            sw128_desc<C>(sm.q_rope + ks * C::kKStepBytes,
                                          C::kChunk),
                            sw128_desc<C>(sm.rope_kv[s] + ks * C::kKStepBytes,
                                          C::kChunk),
                            idesc, true);
                    }
                }
            }
            cutlass::arch::umma_arrive_multicast_2x1SM(&sm.s_full[sb],
                                                       C::kBothCtas);
            if (k == u.n - 1) {
                cutlass::arch::umma_arrive_multicast_2x1SM(&sm.q_empty,
                                                           C::kBothCtas);
            }
        }
    }
}

// Issues 2-CTA PV UMMAs into TMEM O and releases KV stages and P buffers.
template <class C>
CUTE_DEVICE void pv_warp(const HcaParams& p, typename C::Smem& sm,
                         uint32_t tmem, int cluster) {
    const uint32_t idesc = instr_desc<C, C::kPvN, cute::UMMA::Major::MN>();
    UnitCursor cur = start_cursor<C>(sm, cluster);
    Unit u;
    for (int i = 0, unit = 0; cursor_next<C>(cur, p, sm.unit_lens, u); ++unit) {
        for (int k = 0; k < u.n; ++k, ++i) {
            const int s = i % C::kStages;
            const int pb = i % 2;
            Bar::wait(&sm.p_full[pb], (i / 2) & 1);
            CUTLASS_PRAGMA_UNROLL
            for (int m = 0; m < C::kPvMmas; ++m) {
                if (k == 0 && unit > 0) {
                    Bar::wait(&sm.o_empty[m], (unit - 1) & 1);
                }
                tcgen05_after_thread_sync();
                if (cute::elect_one_sync()) {
                    CUTLASS_PRAGMA_UNROLL
                    for (int ks = 0; ks < C::kPvSteps; ++ks) {
                        umma_ss_2cta(
                            tmem + C::kTmemO + m * C::kPvN / 2,
                            sw128_desc<C>(sm.p[pb] + ks * C::kKStepBytes,
                                          C::kChunk),
                            sw128_desc<C>(
                                sm.kv[s] +
                                    m * C::kPvBlocksPerMma * C::kBlockBytes +
                                    ks * C::kUmmaK * C::kRowPitch,
                                C::kBlockBytes),
                            idesc, k > 0 || ks > 0);
                    }
                }
                __syncwarp();
            }
            cutlass::arch::umma_arrive_multicast_2x1SM(&sm.pv_done[pb],
                                                       C::kBothCtas);
            cutlass::arch::umma_arrive_multicast_2x1SM(&sm.kv_empty[s],
                                                       C::kBothCtas);
            if (k == u.n - 1) {
                cutlass::arch::umma_arrive_multicast_2x1SM(&sm.o_full,
                                                           C::kBothCtas);
            }
        }
    }
}

template <class C>
CUTE_DEVICE void wait_pv(typename C::Smem& sm, int j) {
    Bar::wait(&sm.pv_done[j % 2], (j / 2) & 1);
}

// Runs online softmax for one KV tile, rescaling TMEM O when the row max grows.
template <class C>
CUTE_DEVICE void softmax_tile(const HcaParams& p, typename C::Smem& sm, int i,
                              int k, uint32_t lane_base, int t, float& m,
                              float& l) {
    const int head = t % C::kHeads;
    const int half = t / C::kHeads;
    const int is = i % C::kIdxStages;
    const int sb = i % 2;
    constexpr int kHalf = C::kHalf;
    constexpr int kTmemSCols = C::kTmemSCols;
    constexpr int kQuads = kHalf / kQuad;
    Bar::wait(&sm.idx_full[is], (i / C::kIdxStages) & 1);
    const int vbit = (half * kHalf) & (C::kWarp - 1);
    const uint32_t valid = sm.valid[is][half * kHalf / C::kWarp];
    Bar::wait(&sm.s_full[sb], (i / 2) & 1);
    tcgen05_after_thread_sync();
    float4* const peer = reinterpret_cast<float4*>(sm.xchg[t ^ C::kHeads]);
    float own[kHalf];
    tmem_ld_32dp32bNx_wait<kHalf>(
        lane_base + C::kTmemS + sb * kTmemSCols + (half ^ 1) * kHalf, own);
    CUTLASS_PRAGMA_UNROLL
    for (int q = 0; q < kQuads; ++q) {
        peer[q ^ (t % kQuads)] =
            make_float4(own[kQuad * q], own[kQuad * q + 1], own[kQuad * q + 2],
                        own[kQuad * q + kQuad - 1]);
    }
    tmem_ld_32dp32bNx_wait<kHalf>(
        lane_base + C::kTmemS + sb * kTmemSCols + half * kHalf, own);
    tcgen05_before_thread_sync();
    __syncwarp();
    if (t % C::kWarp == 0) {
        Bar::arrive(&sm.s_empty[sb], 0, 1);
        Bar::arrive(&sm.idx_empty[is]);
    }
    pair_sync<C>(t);
    const float4* const got = reinterpret_cast<const float4*>(sm.xchg[t]);
    float local = -CUDART_INF_F;
    CUTLASS_PRAGMA_UNROLL
    for (int q = 0; q < kQuads; ++q) {
        const float4 v = got[q ^ ((t ^ C::kHeads) % kQuads)];
        const float add[kQuad] = {v.x, v.y, v.z, v.w};
        CUTLASS_PRAGMA_UNROLL
        for (int e = 0; e < kQuad; ++e) {
            const int c = kQuad * q + e;
            own[c] =
                (valid >> (vbit + c)) & 1 ? own[c] + add[e] : -CUDART_INF_F;
            local = fmaxf(local, own[c]);
        }
    }
    local *= p.scale_log2;
    sm.red[t] = local;
    pair_sync<C>(t);
    const float cur = fmaxf(local, sm.red[t ^ C::kHeads]);
    float factor = 1.0f;
    if (cur - m > C::kRescaleLog2) {
        const float m_new = fmaxf(m, cur);
        factor = exp2f(m - m_new);
        m = m_new;
    }
    float sum = 0.0f;
    uint32_t pk[kHalf / 2];
    CUTLASS_PRAGMA_UNROLL
    for (int c = 0; c < kHalf; c += 2) {
        const float p0 = exp2f(fmaf(own[c], p.scale_log2, -m));
        const float p1 = exp2f(fmaf(own[c + 1], p.scale_log2, -m));
        sum += p0 + p1;
        const nv_bfloat162 b2 = __floats2bfloat162_rn(p0, p1);
        pk[c / 2] = reinterpret_cast<const uint32_t&>(b2);
    }
    l = l * factor + sum;
    if (k > 0 && __any_sync(~0u, factor != 1.0f)) {
        wait_pv<C>(sm, i - 1);
        tcgen05_after_thread_sync();
        CUTLASS_PRAGMA_UNROLL
        for (int c0 = 0; c0 < C::kHalfDims; c0 += C::kTmemLd) {
            float o[C::kTmemLd];
            tmem_ld_32dp32bNx_wait<C::kTmemLd>(lane_base + C::kTmemO + c0, o);
            CUTLASS_PRAGMA_UNROLL
            for (int c = 0; c < C::kTmemLd; ++c) o[c] *= factor;
            tmem_st_32dp32bNx<C::kTmemLd>(lane_base + C::kTmemO + c0, o);
        }
        cutlass::arch::fence_view_async_tmem_store();
    }
    if (i > 1) wait_pv<C>(sm, i - 2);
    CUTLASS_PRAGMA_UNROLL
    for (int q = 0; q < kHalf / C::kElemsPerChunk; ++q) {
        *reinterpret_cast<uint4*>(
            sm.p[sb] +
            sw128_offset<C>(head, half * kHalf / C::kElemsPerChunk + q)) =
            reinterpret_cast<const uint4*>(pk)[q];
    }
    cutlass::arch::fence_view_async_shared();
    tcgen05_before_thread_sync();
    __syncwarp();
    if (t % C::kWarp == 0) Bar::arrive(&sm.p_full[sb], 0, 1);
}

// Drives online softmax across all units assigned to this cluster.
template <class C>
CUTE_DEVICE void softmax_wg(const HcaParams& p, typename C::Smem& sm,
                            uint32_t tmem, int t, int cluster) {
    const uint32_t lane_base =
        tmem + ((t / C::kWarp * C::kWarp) << C::kTmemRowShift);
    UnitCursor cur = start_cursor<C>(sm, cluster);
    Unit u;
    for (int i = 0, unit = 0; cursor_next<C>(cur, p, sm.unit_lens, u); ++unit) {
        float m = C::kMaxInit;
        float l = 0.0f;
        for (int k = 0; k < u.n; ++k, ++i) {
            softmax_tile<C>(p, sm, i, k, lane_base, t, m, l);
        }
        const int b = unit % 2;
        Bar::wait(&sm.ml_empty[b], ((unit / 2) & 1) ^ 1);
        sm.ml[b][t] = make_float2(m, l);
        __syncwarp();
        if (t % C::kWarp == 0) Bar::arrive(&sm.ml_full[b]);
    }
}

}  // namespace halops::mla::detail
