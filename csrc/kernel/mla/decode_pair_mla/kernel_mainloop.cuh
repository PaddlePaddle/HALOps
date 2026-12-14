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

#include <cute/config.hpp>

#include "kernel/mla/decode_pair_mla/intrinsics.cuh"
#include "kernel/mla/decode_pair_mla/kernel_schedule.cuh"
#include "kernel/mla/decode_pair_mla/params.cuh"
#include "kernel/mla/decode_pair_mla/traits.cuh"

namespace halops::mla::detail {

// One gather instruction per four lanes. pair_geom rounds the c128/SWA
// boundary to kGather, so all four coordinates use the same tensor map.
template <class C>
CUTE_DEVICE void gather_kv_rows(const HcaMaps& maps, typename C::Smem& sm,
                                int cta, int w, int lane, int s, int seg,
                                int coord, int pitch) {
    const int src = lane % C::kGroupsPerWarp * C::kGather;
    const int r0 = __shfl_sync(~0u, coord, src);
    const int r1 = __shfl_sync(~0u, coord, src + 1);
    const int r2 = __shfl_sync(~0u, coord, src + 2);
    const int r3 = __shfl_sync(~0u, coord, src + 3);
    const int map_seg = __shfl_sync(~0u, seg, src);
    int bytes_per_row = pitch;
    if constexpr (C::kDsa) {
        if (cta == 0) bytes_per_row += C::kDsaRopeBytes;
    }
    if (lane == 0) {
        cutlass::arch::ClusterTransactionBarrier::arrive_and_expect_tx(
            &sm.raw_full[s], C::kWarp * bytes_per_row);
    }
    __syncwarp();
    if (lane < C::kGroupsPerWarp) {
        tma_gather4_no_hint(&maps.raw[cta][map_seg], &sm.raw_full[s],
                            sm.kv[s] + (w * C::kWarp + src) * pitch,
                            cta * C::kHalfDims / 2, r0, r1, r2, r3);
        if constexpr (C::kDsa) {
            // Gather the inline RoPE suffix straight into the QK swizzle. The
            // zero-filled side in CTA 1 keeps its separate QK rail unchanged.
            if (cta == 0) {
                tma_gather4_no_hint(
                    &maps.dsa_rope[map_seg], &sm.raw_full[s],
                    sm.rope_kv[s] + (w * C::kWarp + src) * C::kDsaRopeBytes, 0,
                    r0, r1, r2, r3);
            }
        }
    }
}

// The union stream for a compact request row contains one key per position.
// Both CTAs need its data, but only the owning queries include it in softmax.
struct SharedIndex {
    int key, seg;
    bool participates;
};

template <int Seg>
CUTE_DEVICE SharedIndex shared_prefix_index(const HcaParams& p,
                                            const PairGeom& g, int cta,
                                            int col) {
    const int* row = p.idx[Seg] + int64_t(g.primary_row) * p.ld[Seg];
    const auto& len = g.len[Seg];
    const int id = col < max(len[0], len[1]) ? __ldg(row + col) : -1;
    return {id, Seg, col < (cta ? len[1] : len[0])};
}

template <class C>
CUTE_DEVICE SharedIndex shared_index(const HcaParams& p, const PairGeom& g,
                                     int cta, int pos) {
    if constexpr (C::kDsaSwa) {
        if (pos >= g.n_c4) {
            const int col = pos - g.n_c4;
            if constexpr (C::kSharedSwa)
                return shared_prefix_index<1>(p, g, cta, col);
            const int owner = col >= g.len[1][0];
            const int j = owner ? col - g.len[1][0] : col;
            const int* row = p.idx[1] + int64_t(g.a + owner) * p.ld[1];
            const int id =
                j < (owner ? g.len[1][1] : g.len[1][0]) ? __ldg(row + j) : -1;
            return {id, 1, cta == owner};
        }
    }
    return shared_prefix_index<0>(p, g, cta, pos);
}

// Prefetches the next tile's two index streams into registers while the
// current tile is gathered.
template <class C>
CUTE_DEVICE void index_warp(const HcaParams& p, const HcaMaps& maps,
                            typename C::Smem& sm, int cta, int w, int lane) {
    struct Keys {
        int a, b, seg;
        bool interior;
    };
    UnitCursor cur = start_cursor<C>(sm);
    Unit u;
    const int j = w * C::kWarp + lane;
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
    int i = 0;
    while (cursor_next<C>(cur, p, sm.unit_lens, u)) {
        const auto fetch_pair = [&](int tile) -> Keys {
            const int start = tile * C::kTile + w * C::kWarp;
            const int pos = start + lane;
            const auto& len = u.g.len;
            if constexpr (C::kDsaSwa) {
                const int seg = pos < u.g.n_c4 ? 0 : 1;
                const int col = seg == 0 ? pos : pos - u.g.n_c4;
                const int* row = p.idx[seg] + int64_t(u.g.a) * p.ld[seg];
                return {col < len[seg][0] ? __ldg(row + col) : -1, -1, seg,
                        false};
            }
            const int* primary = p.idx[0] + int64_t(u.g.a) * p.ld[0];
            if (start + C::kWarp <= min(len[0][0], len[0][1])) {
                return {__ldg(primary + pos), __ldg(primary + p.ld[0] + pos), 0,
                        true};
            }
            if constexpr (C::kDsa) {
                // A single segment. A lone query never addresses a partner row.
                return {pos < len[0][0] ? __ldg(primary + pos) : -1,
                        pos < len[0][1] ? __ldg(primary + p.ld[0] + pos) : -1,
                        0, false};
            }
            const int seg = pos < u.g.n_c4 ? 0 : 1;
            const int b = seg == 0 ? pos : pos - u.g.n_c4;
            const int a = b - seg;
            const int* row = p.idx[seg] + int64_t(u.g.a) * p.ld[seg];
            return {a >= 0 && a < len[seg][0] ? __ldg(row + a) : -1,
                    b < len[seg][1] ? __ldg(row + p.ld[seg] + b) : -1, seg,
                    false};
        };
        const auto fetch = [&](int tile) {
            if constexpr (C::kSharedTopk) {
                return shared_index<C>(p, u.g, cta, tile * C::kTile + j);
            } else {
                return fetch_pair(tile);
            }
        };
        auto next = fetch(u.off);
        for (int k = 0; k < u.n; ++k, ++i) {
            const auto keys = next;
            if (k + 1 < u.n) next = fetch(u.off + k + 1);
            const int seg = keys.seg;
            int key;
            uint32_t valid;
            bool any;
            if constexpr (C::kSharedTopk) {
                any = keys.key >= 0 && keys.key < p.pool_tokens[seg];
                key = any ? keys.key : 0;
                valid = __ballot_sync(~0u, any && keys.participates);
            } else {
                const bool a = keys.a >= 0 && keys.a < p.pool_tokens[seg];
                const bool b = keys.b >= 0 && keys.b < p.pool_tokens[seg];
                // B selects the union key when present; A participates only on
                // a match. Even an interior tile can contain invalid or unequal
                // IDs.
                key = b ? keys.b : (a ? keys.a : 0);
                const bool shared =
                    keys.interior && __all_sync(~0u, b && keys.a == keys.b);
                valid =
                    shared ? ~0u
                           : __ballot_sync(~0u, cta ? b : (a && keys.a == key));
                any = a || b;
            }
            const int shift = p.page_shift[seg];
            const int page = key >> shift;
            const int row = key & ((1 << shift) - 1);
            const int coord = any ? page * p.page_rows[seg] + row : -1;
            const int s = i % C::kStages;
            Bar::wait(&sm.kv_empty[s], ((i / C::kStages) & 1) ^ 1);
            if (lane == 0) sm.valid[s][w] = valid;
            if constexpr (C::kDsa) {
                gather_kv_rows<C>(maps, sm, cta, w, lane, s, seg, coord,
                                  C::kDsaNopeHalf);
                const uint8_t* base = p.pool[seg] +
                                      int64_t(page) * p.pool_stride[seg] +
                                      int64_t(row) * C::kDsaRowBytes;
                constexpr int kScaleHalf = C::kDsaScaleBytes / 2;
                static_assert(kScaleHalf == 8);
                cp_async8_zfill(sm.scales.dsa_sc[s][j],
                                base + C::kDsaScaleOff + cta * kScaleHalf, any);
            } else {
                const uint8_t* sf = p.pool[seg];
                if (any)
                    sf += int64_t(page) * p.pool_stride[seg] +
                          (int64_t(1) << shift) * C::kRowBytes +
                          row * C::kSfBytes;
                gather_kv_rows<C>(maps, sm, cta, w, lane, s, seg, coord,
                                  C::raw_pitch(cta));
                static_assert(C::kSfBytes == 8);
                cp_async8_zfill(sm.scales.sf[s][j], sf, any);
            }
            cp_async_arrive_noinc(&sm.raw_full[s]);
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
                sc[k] = sm.scales.dsa_sc[s][row][c / kGroupChunks];
            }
            // Packed BF16 multiply is exact for this dequantization when the
            // FP32 scales are losslessly representable as BF16 (e.g. UE8M0).
            uint32_t scale_bits = 0;
            CUTLASS_PRAGMA_UNROLL
            for (int k = 0; k < kLoads; ++k)
                scale_bits |= __float_as_uint(sc[k]);
            const bool narrow_scale =
                __all_sync(~0u, (scale_bits & 0xffffu) == 0);
            NamedBar::sync(C::kWarpGroup, C::kDequantBar);
            const auto store = [&](auto narrow) {
                CUTLASS_PRAGMA_UNROLL
                for (int k = 0; k < kLoads; ++k) {
                    const int e = t + k * C::kWarpGroup;
                    const int row = e / kChunks;
                    const int c = e % kChunks;
                    const bool odd = (c / C::kChunksPerBlock) & 1;
                    const int q0 = c % C::kChunksPerBlock * 2;
                    uint8_t* const block =
                        stage + c / C::kChunksPerBlock * C::kBlockBytes;
                    const auto convert = [&](uint32_t lo, uint32_t hi) {
                        if constexpr (decltype(narrow)::value) {
                            return dequant8<C>(lo, hi, __float2bfloat16(sc[k]));
                        } else {
                            return dequant8_f32<C>(lo, hi, sc[k]);
                        }
                    };
                    const uint4 first = convert(odd ? raw[k].z : raw[k].x,
                                                odd ? raw[k].w : raw[k].y);
                    const uint4 second = convert(odd ? raw[k].x : raw[k].z,
                                                 odd ? raw[k].y : raw[k].w);
                    *reinterpret_cast<uint4*>(
                        block + sw128_offset<C>(row, q0 + odd)) = first;
                    *reinterpret_cast<uint4*>(
                        block + sw128_offset<C>(row, q0 + !odd)) = second;
                }
            };
            if (narrow_scale)
                store(cute::true_type{});
            else
                store(cute::false_type{});
            cutlass::arch::fence_view_async_shared();
            __syncwarp();
            if (t % C::kWarp == 0) Bar::arrive(&sm.kv_full[s], 0, 1);
        }
    } else {
        using Plan = HcaDequantPlan<C, kCta>;
        constexpr int kPitch = C::raw_pitch(kCta);
        for (int i = 0; i < n; ++i) {
            const int s = i % C::kStages;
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
                e8[k] = sm.scales.sf[s][row][kCta * C::kLocalBlocks +
                                             c / C::kChunksPerBlock];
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
                const nv_bfloat16 scale =
                    __ushort_as_bfloat16(uint16_t(e8[k]) << C::kBf16Mant);
                const uint4 first =
                    dequant8<C>(odd ? raw[k].z : raw[k].x,
                                odd ? raw[k].w : raw[k].y, scale);
                const uint4 second =
                    dequant8<C>(odd ? raw[k].x : raw[k].z,
                                odd ? raw[k].y : raw[k].w, scale);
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
                         uint32_t tmem) {
    const uint32_t idesc = instr_desc<C, 2 * C::kTile, cute::UMMA::Major::K>();
    UnitCursor cur = start_cursor<C>(sm);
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
                         uint32_t tmem) {
    const uint32_t idesc = instr_desc<C, C::kPvN, cute::UMMA::Major::MN>();
    UnitCursor cur = start_cursor<C>(sm);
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
    const int sb = i % 2;
    constexpr int kHalf = C::kHalf;
    constexpr int kTmemSCols = C::kTmemSCols;
    constexpr int kQuads = kHalf / kQuad;
    const int vbit = (half * kHalf) & (C::kWarp - 1);
    const int word = half * kHalf / C::kWarp;
    Bar::wait(&sm.s_full[sb], (i / 2) & 1);
    // QK has consumed this KV stage. PV cannot release it until we publish P.
    const uint32_t valid = sm.valid[i % C::kStages][word];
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
                            uint32_t tmem, int t) {
    const uint32_t lane_base =
        tmem + ((t / C::kWarp * C::kWarp) << C::kTmemRowShift);
    UnitCursor cur = start_cursor<C>(sm);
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
