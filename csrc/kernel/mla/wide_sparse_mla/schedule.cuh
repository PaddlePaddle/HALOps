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
#include <cute/config.hpp>

#include "kernel/mla/wide_sparse_mla/params.cuh"

namespace halops::mla::wide_sparse {

CUTE_DEVICE int cta_g_start(int p, int total_blocks, int num_ctas) {
    return static_cast<int>((static_cast<int64_t>(total_blocks) * p) /
                            num_ctas);
}

CUTE_DEVICE int cta_g_end(int p, int total_blocks, int num_ctas) {
    return static_cast<int>((static_cast<int64_t>(total_blocks) * (p + 1)) /
                            num_ctas);
}

CUTE_DEVICE int cta_of_gblock(int g, int total_blocks, int num_ctas) {
    return static_cast<int>(((static_cast<int64_t>(g + 1) * num_ctas) - 1) /
                            total_blocks);
}

// Exact bijection on [0, T): maps logical token lt to physical token so all
// num_ctas SMs concurrently execute contiguous physical tokens (keeping draft
// tokens of each request hot in L2).
CUTE_DEVICE int map_logical_to_phys_tok(int lt, int T, int P) {
    if (P <= 0 || T <= P) return lt;
    const int q = T / P;
    const int r = T - q * P;
    const int big_total = r * (q + 1);
    int c = 0;
    int k = 0;
    if (lt < big_total) {
        c = lt / (q + 1);
        k = lt - c * (q + 1);
    } else {
        const int rem = lt - big_total;
        const int off = rem / q;
        c = r + off;
        k = rem - off * q;
    }
    return k * P + c;
}

// Compile-time ring buffer cursor. Power-of-two stages keep a single counter
// register and compute stage/phase via bitmask and shift.
template <int kNumBufs, bool kPow2 = ((kNumBufs & (kNumBufs - 1)) == 0)>
struct RingState {
    int idx_ = 0;
    bool phase_ = false;
    int prev_idx_ = 0;
    bool prev_phase_ = false;
    int count = 0;

    CUTE_DEVICE int idx() const { return idx_; }
    CUTE_DEVICE bool phase() const { return phase_; }
    CUTE_DEVICE int prev_idx() const { return prev_idx_; }
    CUTE_DEVICE bool prev_phase() const { return prev_phase_; }

    CUTE_DEVICE void step() {
        prev_idx_ = idx_;
        prev_phase_ = phase_;
        ++count;
        ++idx_;
        if (idx_ == kNumBufs) {
            idx_ = 0;
            phase_ = !phase_;
        }
    }
};

template <int kNumBufs>
struct RingState<kNumBufs, true> {
    int count = 0;

    CUTE_DEVICE int idx() const { return count & (kNumBufs - 1); }
    CUTE_DEVICE bool phase() const { return ((count / kNumBufs) & 1) != 0; }
    CUTE_DEVICE int prev_idx() const { return (count - 1) & (kNumBufs - 1); }
    CUTE_DEVICE bool prev_phase() const {
        return (((count - 1) / kNumBufs) & 1) != 0;
    }

    CUTE_DEVICE void step() { ++count; }
};

template <bool kUseSwizzle, int kTileTopk = WideMlaDims::kBlockTopk,
          bool kSkipTailBlocks = false, class Params, class Fn>
CUTE_DEVICE void for_each_tok(const Params& params, int cta_id, int g_start,
                              int g_end, Fn&& fn) {
    const int first_ltok = g_start / params.blocks_per_tok;
    const int last_ltok = (g_end - 1) / params.blocks_per_tok;
    bool tok_phase = false;
    CUTE_NO_UNROLL
    for (int ltok = first_ltok; ltok <= last_ltok; ++ltok) {
        const int tok_g0 = ltok * params.blocks_per_tok;
        const int start_b = max(0, g_start - tok_g0);
        const int raw_end_b = min(params.blocks_per_tok, g_end - tok_g0);
        const int phys_tok = kUseSwizzle ? map_logical_to_phys_tok(
                                               ltok, params.T, params.swizzle_P)
                                         : ltok;
        int topk_len = 0;
        int end_b = raw_end_b;
        if constexpr (kSkipTailBlocks) {
            topk_len = params.topk_len_ptr
                           ? max(0, min(__ldg(params.topk_len_ptr + phys_tok),
                                        params.K))
                           : params.K;
            const int eff_blocks =
                (topk_len > 0) ? ((topk_len - 1) / kTileTopk + 1) : 0;
            end_b = max(start_b, min(raw_end_b, eff_blocks));
        } else {
            topk_len =
                params.topk_len_ptr
                    ? min(__ldg(params.topk_len_ptr + phys_tok), params.K)
                    : params.K;
        }
        const int p_first =
            cta_of_gblock(tok_g0, params.total_blocks, params.num_ctas);
        const int p_last = cta_of_gblock(tok_g0 + params.blocks_per_tok - 1,
                                         params.total_blocks, params.num_ctas);
        const bool is_no_split = (p_first == p_last);
        const int accum_slot = 2 * cta_id + (ltok == first_ltok ? 0 : 1);
        TokJob job{phys_tok,    start_b,    end_b,     topk_len,
                   is_no_split, accum_slot, tok_phase, ltok == last_ltok};
        fn(job);
        if constexpr (kSkipTailBlocks) {
            if (end_b > start_b) {
                tok_phase = !tok_phase;
            }
        } else {
            tok_phase = !tok_phase;
        }
    }
}

}  // namespace halops::mla::wide_sparse
