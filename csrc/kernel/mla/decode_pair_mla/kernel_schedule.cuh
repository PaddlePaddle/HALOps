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

#include <cute/arch/cluster_sm90.hpp>
#include <cute/config.hpp>

#include "kernel/mla/decode_pair_mla/params.cuh"
#include "kernel/mla/decode_pair_mla/traits.cuh"

namespace halops::mla::detail {

// Maps a pair index to its first token and partner presence in a request.
CUTE_DEVICE PairMap pair_map(const HcaParams& p, int pair) {
    const int ppr = (p.tokens_per_req + 1) / 2;
    const int r = pair / ppr;
    const int k = pair - r * ppr;
    PairMap m;
    m.request = r;
    m.a = r * p.tokens_per_req + 2 * k;
    m.has_b = 2 * k + 1 < p.tokens_per_req;
    return m;
}

// Loads raw c128 and SWA KV lengths for a pair from global memory.
CUTE_DEVICE PairLens load_lens(const HcaParams& p, int pair) {
    const PairMap m = pair_map(p, pair);
    PairLens l;
    CUTLASS_PRAGMA_UNROLL
    for (int seg = 0; seg < 2; ++seg) {
        l.v[seg][0] = __ldg(p.len[seg] + m.a);
        l.v[seg][1] = m.has_b ? __ldg(p.len[seg] + m.a + 1) : 0;
    }
    return l;
}

// Computes clamped segment lengths and tile count for a token pair.
template <class C>
CUTE_DEVICE PairGeom pair_geom(const HcaParams& p, int pair,
                               const PairLens& l) {
    PairGeom g;
    const PairMap m = pair_map(p, pair);
    g.a = m.a;
    g.primary_row = C::kSharedTopk ? m.request : m.a;
    g.has_b = m.has_b;
    CUTLASS_PRAGMA_UNROLL
    for (int seg = 0; seg < 2; ++seg) {
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < 2; ++i) {
            g.len[seg][i] = max(min(l.v[seg][i], p.ld[seg]), 0);
        }
    }
    const int n_c = max(g.len[0][0], g.len[0][1]);
    g.n_c4 = (n_c + C::kGather - 1) / C::kGather * C::kGather;
    if constexpr (C::kSharedSwa) {
        g.n_s = max(g.len[1][0], g.len[1][1]);
    } else if constexpr (C::kSharedTopk) {
        // Private windows have no overlap contract.
        g.n_s = g.len[1][0] + g.len[1][1];
    } else if constexpr (C::kDsaSwa) {
        g.n_s = g.len[1][0];
    } else {
        g.n_s = max(g.len[1][1], g.len[1][0] > 0 ? g.len[1][0] + 1 : 0);
    }
    g.n_tiles = max((g.n_c4 + g.n_s + C::kTile - 1) / C::kTile, 1);
    return g;
}

// Returns the start of cluster c's tile-weight range.
CUTE_DEVICE int range_lo(int c, int total, int clusters) {
    return int(uint64_t(c) * uint64_t(total) / uint64_t(clusters));
}

// Returns the cluster owning stream weight position pos.
CUTE_DEVICE int cluster_of(int clusters, int total, int pos) {
    return int((uint64_t(pos + 1) * clusters - 1) / uint64_t(total));
}

// Maps a capped schedule weight offset back to a real tile offset.
CUTE_DEVICE int w_to_tile(int wofs, int n_tiles, int w) {
    return int(int64_t(wofs) * n_tiles / w);
}

// Computes the scheduling weight of a pair, including fixed per-pair overhead.
CUTE_DEVICE int unit_weight(int n_tiles, int cap, int overhead) {
    return min(n_tiles, cap) + overhead;
}

// Computes the effective per-pair weight cap for the launch.
CUTE_DEVICE int effective_cap(const HcaParams& p, int total_unc, int clusters) {
    if (p.smax <= 0) return HcaSchedModel::kNoCap;
    const int quota = (total_unc + clusters - 1) / clusters;
    return max(p.smax * quota, HcaSchedModel::kCapFloor);
}

// Fast exact ceil(x / d) for non-negative x and positive d.
CUTE_DEVICE int ceil_div_f(int x, int d) {
    return x == 0 ? 0 : 1 + (x - 1) / d;
}

// Sizes the scheduled cluster count to the uncapped tile total.
CUTE_DEVICE int sched_clusters(const HcaParams& p, int total_unc) {
    if (!p.eff || p.eff == HcaSchedModel::kEffSpread) return p.clusters;
    const int tpc = p.tpc > 0 ? p.tpc : HcaSchedModel::kDefaultTpc;
    const int s = ceil_div_f(total_unc, tpc);
    return max(1, min(s, p.clusters));
}

// Advances a cluster's unit cursor to the next pair slice in its range.
template <class C>
CUTE_DEVICE bool cursor_next(UnitCursor& cur, const HcaParams& p,
                             const int4* table, Unit& u) {
    if (cur.left == 0) return false;
    PairLens lens;
    const int rel = cur.pair - cur.first_pair;
    if (rel < HcaSchedModel::kTableUnits) {
        const int4 v = table[rel];
        lens = {{{v.x, v.y}, {v.z, v.w}}};
    } else {
        lens = load_lens(p, cur.pair);
    }
    u.g = pair_geom<C>(p, cur.pair, lens);
    u.pair = cur.pair;
    const int wn = unit_weight(u.g.n_tiles, cur.cap, cur.overhead);
    u.off = cur.off;
    u.n = min(u.g.n_tiles - cur.off, cur.left);
    u.w0 = cur.wpair0;
    u.wn = wn;
    u.split = u.n != u.g.n_tiles;
    cur.left -= u.n;
    cur.off += u.n;
    if (cur.off == u.g.n_tiles) {
        ++cur.pair;
        cur.off = 0;
        cur.wpair0 += wn;
    }
    return true;
}

// Creates a unit cursor initialized at this cluster's scheduled range.
template <class C>
CUTE_DEVICE UnitCursor start_cursor(const typename C::Smem& sm) {
    return {sm.start[0], sm.start[1], sm.start[2], sm.wstart,
            sm.start[0], sm.cap,      sm.overhead};
}

// Returns true if cluster c owns at least one real tile of unit u.
CUTE_DEVICE bool part_has_tiles(int c, const Unit& u, int clusters, int total) {
    const int lo = max(range_lo(c, total, clusters) - u.w0, 0);
    const int hi = min(range_lo(c + 1, total, clusters) - u.w0, u.wn);
    return hi > lo &&
           w_to_tile(hi, u.g.n_tiles, u.wn) > w_to_tile(lo, u.g.n_tiles, u.wn);
}

// Invokes f(c) for every non-empty cluster participating in split unit u.
template <class F>
CUTE_DEVICE void for_parts(int clusters, const Unit& u, int first, int total,
                           F&& f) {
    const int end = u.w0 + u.wn;
    for (int c = first; c < clusters && range_lo(c, total, clusters) < end;
         ++c) {
        if (part_has_tiles(c, u, clusters, total)) {
            f(c);
        }
    }
}

// Returns the row index in lse_part for a (slot, cta, head) tuple.
template <class C>
CUTE_DEVICE int64_t part_row(int slot, int cta, int head) {
    return (int64_t(slot) * 2 + cta) * C::kHeads + head;
}

// Returns the global pointer to plane box bx of a partial O slot.
template <class C>
CUTE_DEVICE const float* part_box(const HcaParams& p, int slot, int cta,
                                  int bx) {
    return p.o_part +
           (int64_t(slot * 2 + cta) * C::kPlanes + bx * C::kPartBoxPlanes) *
               (C::kPlaneBytes / sizeof(float));
}

// Scans all pairs across the CTA to assign tile range and merge schedule.
template <class C>
CUTE_DEVICE void find_range(const HcaParams& p, typename C::Smem& sm,
                            int cluster) {
    __shared__ int part[C::kThreads / C::kWarp];
    __shared__ int part_max[C::kThreads / C::kWarp];
    __shared__ int part2[C::kThreads / C::kWarp];
    const int pairs =
        (p.tokens / p.tokens_per_req) * ((p.tokens_per_req + 1) / 2);
    const int per = (pairs + C::kThreads - 1) / C::kThreads;
    const int first = threadIdx.x * per;
    const int lane = threadIdx.x % C::kWarp;
    const int warp = threadIdx.x / C::kWarp;
    int4 keep[HcaSchedModel::kKeep];
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < HcaSchedModel::kKeep; ++j) {
        keep[j] = make_int4(0, 0, 0, 0);
    }
    const auto lens_of = [&](int q) {
        const int j = q - first;
        if (j >= 0 && j < min(per, HcaSchedModel::kKeep)) {
            int4 v = keep[0];
            CUTLASS_PRAGMA_UNROLL
            for (int k = 1; k < HcaSchedModel::kKeep; ++k) {
                if (j == k) v = keep[k];
            }
            return PairLens{{{v.x, v.y}, {v.z, v.w}}};
        }
        return load_lens(p, q);
    };

    int sum_unc = 0;
    int max_unc = 0;
    for (int q = first, j = 0; q < min(first + per, pairs); ++q, ++j) {
        const PairLens l = load_lens(p, q);
        CUTLASS_PRAGMA_UNROLL
        for (int k = 0; k < HcaSchedModel::kKeep; ++k) {
            if (j == k) {
                keep[k] = make_int4(l.v[0][0], l.v[0][1], l.v[1][0], l.v[1][1]);
            }
        }
        const int n = pair_geom<C>(p, q, l).n_tiles;
        sum_unc += n;
        max_unc = max(max_unc, n);
    }
    const auto cache_lens = [&](int q0) {
        const int count = min(HcaSchedModel::kTableUnits, pairs - q0);
        if (per <= HcaSchedModel::kKeep) {
            CUTLASS_PRAGMA_UNROLL
            for (int k = 0; k < HcaSchedModel::kKeep; ++k) {
                const int q = first + k;
                const int rel = q - q0;
                if (k < per && rel >= 0 && rel < count) {
                    sm.unit_lens[rel] = keep[k];
                }
            }
        } else if (int(threadIdx.x) < count) {
            const int q = q0 + threadIdx.x;
            const PairLens l = load_lens(p, q);
            sm.unit_lens[threadIdx.x] =
                make_int4(l.v[0][0], l.v[0][1], l.v[1][0], l.v[1][1]);
        }
    };

    // In the legacy schedule an unclipped, equal-weight stream has prefix q *
    // n. Prove this from this launch's lengths, not the widths of the index
    // rows.
    if constexpr (!C::kFuse) {
        const bool grouped =
            C::kDsa && C::kSharedTopk && p.eff == HcaSchedModel::kEffGrouped;
        if ((grouped || p.eff == HcaSchedModel::kEffLegacy) && !p.combine) {
            const int n = pair_geom<C>(p, 0, load_lens(p, 0)).n_tiles;
            const bool equal =
                first >= pairs ||
                (max_unc == n && sum_unc == min(per, pairs - first) * n);
            if (__syncthreads_and(equal)) {
                const int total = pairs * n;
                int sched = p.clusters;
                if (grouped) {
                    const int group = pairs / (sched - pairs);
                    if (n / (group + 1) <
                        max(group + 1, HcaSchedModel::kDefaultTpc))
                        sched = pairs;
                }
                const int cap = effective_cap(p, total, sched);
                if (cap >= n) {
                    const int lo = range_lo(
                        grouped ? min(cluster, sched) : cluster, total, sched);
                    const int hi = range_lo(
                        grouped ? min(cluster + 1, sched) : cluster + 1, total,
                        sched);
                    const int q0 = lo / n;
                    if (threadIdx.x == 0) {
                        sm.start[0] = q0;
                        sm.wstart = q0 * n;
                        sm.start[1] = lo - sm.wstart;
                        sm.start[2] = hi - lo;
                        sm.total = total;
                        sm.sched = sched;
                        sm.cap = cap;
                        sm.overhead = 0;
                        sm.comb = 0;
                        sm.n_mj = 0;
                    }
                    if (hi > lo) cache_lens(q0);
                    __syncthreads();
                    return;
                }
            }
        }
    }
    int incl_unc = sum_unc;
    {
        int m = max_unc;
        CUTLASS_PRAGMA_UNROLL
        for (int d = 1; d < C::kWarp; d *= 2) {
            const int v = __shfl_up_sync(~0u, incl_unc, d);
            if (lane >= d) incl_unc += v;
            m = max(m, __shfl_xor_sync(~0u, m, d));
        }
        if (lane == C::kWarp - 1) {
            part[warp] = incl_unc;
            part_max[warp] = m;
        }
    }
    __syncthreads();
    int total_unc = 0;
    int n_max = 0;
    int base_unc = 0;
    for (int w = 0; w < C::kThreads / C::kWarp; ++w) {
        base_unc += w < warp ? part[w] : 0;
        total_unc += part[w];
        n_max = max(n_max, part_max[w]);
    }
    // Non-uniform lengths have no common group geometry. Use the original
    // range partition; extra launched clusters own empty ranges.
    int sched = C::kDsa && C::kSharedTopk && p.eff == HcaSchedModel::kEffGrouped
                    ? pairs
                    : sched_clusters(p, total_unc);
    bool comb = p.combine;
    bool aligned = false;
    if (p.eff == HcaSchedModel::kEffAuto) {
        bool spread = false;
        const int pp = max(pairs, 1);
        const int h0 = max(ceil_div_f(total_unc, 2 * pp),
                           (n_max + HcaSchedModel::kDefaultSmax - 1) /
                               HcaSchedModel::kDefaultSmax);
        const int h1 = ceil_div_f(total_unc, sched);
        const int cu = HcaSchedModel::kCuBase + HcaSchedModel::kCuTile * n_max +
                       HcaSchedModel::kCuPair * pp;
        const int c0 = HcaSchedModel::kC0Base + HcaSchedModel::kC0Tile * h0 +
                       HcaSchedModel::kC0Pair * pp;
        const int c1 = HcaSchedModel::kC1Base + HcaSchedModel::kC1Tile * h1 +
                       HcaSchedModel::kC1Pair * pp;
        comb = p.combine && c1 < min(c0, cu);
        aligned = !comb && cu <= c0;
        if (float(p.clusters) * p.ks_rp < HcaSchedModel::kKsMinPartsF) {
            const int d0 = HcaSchedModel::kD0Base +
                           HcaSchedModel::kD0Tile * h0 +
                           HcaSchedModel::kD0Pair * pp;
            const int d1 = HcaSchedModel::kD1Base +
                           HcaSchedModel::kD1Tile * h1 +
                           HcaSchedModel::kD1Pair * pp;
            const int d3 =
                HcaSchedModel::kD3Base + HcaSchedModel::kD3Tile * h1 +
                HcaSchedModel::kD3Pair * pp +
                __float2int_rn(HcaSchedModel::kD3FanIn * sched * p.ks_rp);
            const int dm = min(min(d0, d1), d3);
            aligned = cu <= dm;
            spread = !aligned && d3 == dm;
            comb = p.combine && !aligned && !spread && d1 < d0;
        }
        const int kmax = min(n_max, p.ks_kmax);
        if (C::kFuse && !aligned && kmax >= HcaSchedModel::kKsMinParts &&
            n_max * pp == total_unc) {
            const float n = float(n_max);
            const float b = p.ks_b;
            const float fs = sched * p.ks_rp;
            const float hmin =
                ceilf(__fdividef(n, kmax) - HcaSchedModel::kKsCeilEps);
            const float hs = fmaxf(floorf(n * rsqrtf(n * p.ks_a)), hmin);
            float bc =
                comb ? HcaSchedModel::kKsTileCost * h1 + b * fs +
                           (fabsf(fs - rintf(fs)) > HcaSchedModel::kKsIntTol
                                ? HcaSchedModel::kKsIntPenalty
                                : 0.f)
                     : HcaSchedModel::kKsTileCost * ((n_max + 1) / 2) + 2.f * b;
            bc -= HcaSchedModel::kKsMargin;
            int best = 0;
            CUTLASS_PRAGMA_UNROLL
            for (int j = 0; j < 2; ++j) {
                const float h = hs + j;
                const float k =
                    ceilf(__fdividef(n, h) - HcaSchedModel::kKsCeilEps);
                const float c = HcaSchedModel::kKsTileCost * h + b * k;
                if (k >= HcaSchedModel::kKsMinPartsF && c < bc) {
                    bc = c;
                    best = int(k);
                }
            }
            if (best) {
                comb = true;
                sched = best * pp;
            }
        }
        if (!comb && !spread) sched = min((aligned ? 1 : 2) * pp, p.clusters);
    } else if (p.eff == HcaSchedModel::kEffSpread) {
        const int wide = (total_unc + p.clusters - 1) / p.clusters;
        if (n_max - wide < HcaSchedModel::kSpreadMinGain) {
            sched = min(max(pairs, 1), p.clusters);
            aligned = pairs <= p.clusters;
        }
    }
    const int cap = (p.eff == HcaSchedModel::kEffAuto && comb) || aligned
                        ? HcaSchedModel::kNoCap
                        : effective_cap(p, total_unc, sched);
    const int overhead = !comb && !aligned &&
                                 (p.eff == HcaSchedModel::kEffLegacy ||
                                  p.eff == HcaSchedModel::kEffSpread)
                             ? HcaSchedModel::kPairOverhead
                             : 0;
    if (threadIdx.x == 0) {
        sm.cap = cap;
        sm.overhead = overhead;
        sm.sched = sched;
        sm.comb = comb;
        if (p.combine && cluster == 0) *p.eff_g = comb ? sched : 0;
    }

    int sum = sum_unc;
    int incl = incl_unc;
    int base = base_unc;
    int total = total_unc;
    if (cap < n_max || overhead > 0) {
        sum = 0;
        for (int q = first; q < min(first + per, pairs); ++q) {
            sum += unit_weight(pair_geom<C>(p, q, lens_of(q)).n_tiles, cap,
                               overhead);
        }
        incl = sum;
        CUTLASS_PRAGMA_UNROLL
        for (int d = 1; d < C::kWarp; d *= 2) {
            const int v = __shfl_up_sync(~0u, incl, d);
            if (lane >= d) incl += v;
        }
        if (lane == C::kWarp - 1) part2[warp] = incl;
        __syncthreads();
        base = 0;
        total = 0;
        for (int w = 0; w < C::kThreads / C::kWarp; ++w) {
            base += w < warp ? part2[w] : 0;
            total += part2[w];
        }
    }
    const int lo = range_lo(min(cluster, sched), total, sched);
    const int hi = range_lo(min(cluster + 1, sched), total, sched);
    int pre = base + incl - sum;
    if (aligned) {
        if (first <= cluster && cluster < min(first + per, pairs)) {
            for (int q = first; q < cluster; ++q) {
                pre += pair_geom<C>(p, q, lens_of(q)).n_tiles;
            }
            sm.start[0] = cluster;
            sm.wstart = pre;
            sm.start[1] = 0;
            sm.start[2] = pair_geom<C>(p, cluster, lens_of(cluster)).n_tiles;
        } else if (threadIdx.x == 0 && cluster >= pairs) {
            sm.start[0] = 0;
            sm.start[2] = 0;
        }
    } else if (lo < hi && sum > 0 && pre <= lo && lo < pre + sum) {
        for (int q = first;; ++q) {
            const PairGeom g = pair_geom<C>(p, q, lens_of(q));
            const int w = unit_weight(g.n_tiles, cap, overhead);
            if (lo < pre + w) {
                if (cap == HcaSchedModel::kNoCap && overhead == 0) {
                    sm.start[0] = q;
                    sm.wstart = pre;
                    sm.start[1] = lo - pre;
                    sm.start[2] = hi - lo;
                } else {
                    int sq = q;
                    int spre = pre;
                    PairGeom sg = g;
                    int sw = w;
                    int t_lo = w_to_tile(lo - spre, sg.n_tiles, sw);
                    int t_hi = w_to_tile(min(hi - spre, sw), sg.n_tiles, sw);
                    while (t_hi == t_lo) {
                        spre += sw;
                        ++sq;
                        if (spre >= hi || sq >= pairs) break;
                        sg = pair_geom<C>(p, sq, lens_of(sq));
                        sw = unit_weight(sg.n_tiles, cap, overhead);
                        t_lo = 0;
                        t_hi = w_to_tile(min(hi - spre, sw), sg.n_tiles, sw);
                    }
                    if (t_hi > t_lo) {
                        sm.start[0] = sq;
                        sm.wstart = spre;
                        sm.start[1] = t_lo;
                        int tiles = t_hi - t_lo;
                        int wpos = spre + sw;
                        for (int qq = sq + 1; wpos < hi; ++qq) {
                            const PairGeom g2 =
                                pair_geom<C>(p, qq, lens_of(qq));
                            const int w2 =
                                unit_weight(g2.n_tiles, cap, overhead);
                            tiles +=
                                w_to_tile(min(hi - wpos, w2), g2.n_tiles, w2);
                            wpos += w2;
                        }
                        sm.start[2] = tiles;
                    } else {
                        sm.start[0] = 0;
                        sm.wstart = 0;
                        sm.start[1] = 0;
                        sm.start[2] = 0;
                    }
                }
                break;
            }
            pre += w;
        }
    }
    if (threadIdx.x == 0 && lo == hi && !aligned) {
        sm.start[0] = 0;
        sm.wstart = 0;
        sm.start[1] = 0;
        sm.start[2] = 0;
    }
    if (threadIdx.x == 0) {
        sm.total = total;
        sm.n_mj = 0;
    }
    if (sm.comb && cluster == 0 && threadIdx.x == 0) *p.total_g = total;
    __syncthreads();
    if constexpr (C::kFuse) {
        if (comb && p.fuse && cluster >= sched && pairs > 0) {
            const int q = (cluster - sched) % pairs;
            if (q >= first && q < min(first + per, pairs)) {
                int wq = base + incl - sum;
                for (int qq = first; qq < q; ++qq) {
                    wq += min(pair_geom<C>(p, qq, lens_of(qq)).n_tiles, cap);
                }
                const PairGeom g = pair_geom<C>(p, q, lens_of(q));
                const int f = cluster_of(sched, total, wq);
                const int l =
                    cluster_of(sched, total, wq + min(g.n_tiles, cap) - 1);
                if (l > f && (cute::block_rank_in_cluster() == 0 || g.has_b)) {
                    sm.mj[0] = make_int4(f, l, g.a, q * 2 + g.has_b);
                    sm.n_mj = 1;
                }
            }
            __syncthreads();
        }
    }
    if (sm.start[2] > 0) cache_lens(sm.start[0]);
    __syncthreads();
}

}  // namespace halops::mla::detail
