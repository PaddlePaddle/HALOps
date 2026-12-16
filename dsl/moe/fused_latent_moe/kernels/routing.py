# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Router score normalization and top-k selection."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Uint32, Uint64

from ..layout import SIGNAL_OFFSETS
from .arith import float_bits
from .barrier import mapped_peer_base
from .ptx.memory import atom_add_u64
from .ptx.utils import device_trap


@cute.jit
def _router_sigmoid(logit: Float32) -> Float32:
    return Float32(1.0) / (Float32(1.0) + cute.math.exp(-logit, fastmath=False))


@cute.jit
def _router_select(keys: cute.Tensor, ids: cute.Tensor, count: cutlass.Constexpr):
    local_key = keys[0]
    for i in cutlass.range_constexpr(1, count):
        other = keys[i]
        if other > local_key:
            local_key = other
    key = cute.arch.warp_redux_sync(local_key, "max")
    local_id = Uint32(0xFFFFFFFF)
    for i in cutlass.range_constexpr(count):
        if keys[i] == key:
            local_id = min(local_id, ids[i])
    expert = cute.arch.warp_redux_sync(local_id, "min")
    for i in cutlass.range_constexpr(count):
        if ids[i] == expert:
            keys[i] = Uint32(0)
            ids[i] = Uint32(0xFFFFFFFF)
    return expert


class FusedLatentMoeRouterKernel:
    def __init__(
        self, layout, tokens, renormalize, padded, expert_scale=False, route_push=None
    ):
        self.tokens = tokens
        self.route_push = route_push
        self.experts = layout.num_experts
        self.splits = layout.router_splits
        self.expert_scale = expert_scale
        self.topk = layout.topk
        self.per_lane = (self.experts + 255) // 256
        self.logits_offset = layout.views["front_logits"].offset
        self.idx_offset = layout.views["topk_idx"].offset
        self.weight_offset = layout.views["topk_weights"].offset
        self.renormalize = renormalize
        self.padded = padded
        self.smem_bytes = (8 * 2 + 2) * self.topk * 4

    @cute.kernel
    def kernel(
        self,
        workspace: cute.Tensor,
        router_bias: cute.Tensor,
        valid_token_count,
        expert_scale,
        peer_ptrs=None,
        rank_idx=None,
    ):
        logits_offset = self.logits_offset
        experts = self.experts
        splits = self.splits
        idx_offset = self.idx_offset
        topk = self.topk
        weight_offset = self.weight_offset
        smem_bytes = self.smem_bytes
        padded = self.padded
        per_lane = self.per_lane
        renormalize = self.renormalize
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp, lane = Uint32(tid // 32), Uint32(tid % 32)
        base = workspace.iterator
        logits = cute.recast_ptr(base + logits_offset, dtype=Float32) + Uint32(
            row * experts * splits
        )
        out_idx = cute.recast_ptr(base + idx_offset, dtype=Uint64) + Uint32(row * topk)
        out_weight = cute.recast_ptr(base + weight_offset, dtype=Float32) + Uint32(
            row * topk
        )
        allocator = cutlass.utils.SmemAllocator()
        candidate_keys = cute.recast_ptr(
            allocator.allocate(smem_bytes, 16), dtype=Uint32
        )
        candidate_ids = candidate_keys + 8 * topk
        selected_ids = candidate_ids + 8 * topk
        selected_weights = cute.recast_ptr(selected_ids + topk, dtype=Float32)
        valid = True
        if cutlass.const_expr(padded):
            valid = Int32(row) < valid_token_count[0]
        if valid:
            keys = cute.make_rmem_tensor((per_lane,), Uint32)
            ids = cute.make_rmem_tensor((per_lane,), Uint32)
            for i in cutlass.range_constexpr(per_lane):
                expert = Uint32(i * 256) + Uint32(tid)
                keys[i] = Uint32(0)
                ids[i] = Uint32(0xFFFFFFFF)
                if expert < Uint32(experts):
                    raw = _router_sigmoid(logits[expert])
                    if cutlass.const_expr(splits == 2):
                        raw += _router_sigmoid(logits[expert + Uint32(experts)])
                    score = raw + router_bias[expert]
                    if score != score:
                        score = Float32(-1e30)
                    if score == Float32(0):
                        score = Float32(0)
                    bits = float_bits(score)
                    if (bits & Uint32(0x80000000)) != 0:
                        keys[i] = ~bits
                    else:
                        keys[i] = bits | Uint32(0x80000000)
                    ids[i] = expert
            for end in cutlass.range_constexpr(per_lane - 1):
                for off in cutlass.range_constexpr(per_lane - 1 - end):
                    ak = keys[off]
                    ai = ids[off]
                    bk = keys[off + 1]
                    bi = ids[off + 1]
                    take = bk > ak
                    keys[off] = bk if take else ak
                    keys[off + 1] = ak if take else bk
                    ids[off] = bi if take else ai
                    ids[off + 1] = ai if take else bi
            for i in cutlass.range(topk):
                key = cute.arch.warp_redux_sync(keys[0], "max")
                cand = ids[0] if keys[0] == key else Uint32(0xFFFFFFFF)
                eid = cute.arch.warp_redux_sync(cand, "min")
                if ids[0] == eid:
                    for off in cutlass.range_constexpr(per_lane - 1):
                        keys[off] = keys[off + 1]
                        ids[off] = ids[off + 1]
                    keys[per_lane - 1] = Uint32(0)
                    ids[per_lane - 1] = Uint32(0xFFFFFFFF)
                if lane == 0:
                    candidate_keys[warp * Uint32(topk) + Uint32(i)] = key
                    candidate_ids[warp * Uint32(topk) + Uint32(i)] = eid
            cute.arch.sync_threads()
            if warp == 0:
                keys2 = cute.make_rmem_tensor(((8 * topk + 31) // 32,), Uint32)
                ids2 = cute.make_rmem_tensor(((8 * topk + 31) // 32,), Uint32)
                for i in cutlass.range_constexpr((8 * topk + 31) // 32):
                    offset = Uint32(i * 32) + lane
                    keys2[i] = Uint32(0)
                    ids2[i] = Uint32(0xFFFFFFFF)
                    if offset < 8 * topk:
                        keys2[i] = candidate_keys[offset]
                        ids2[i] = candidate_ids[offset]
                for i in cutlass.range(topk):
                    eid = _router_select(keys2, ids2, (8 * topk + 31) // 32)
                    if lane == Uint32(i):
                        selected_ids[i] = eid
                cute.arch.sync_warp()
                if lane < topk:
                    eid = selected_ids[lane]
                    slot = Uint32(0)
                    for i in cutlass.range_constexpr(topk):
                        slot += Uint32(selected_ids[i] < eid)
                    out_idx[slot] = Uint64(eid)
                    if cutlass.const_expr(self.route_push is not None):
                        self._push_route(
                            base,
                            peer_ptrs,
                            rank_idx,
                            eid,
                            Uint32(row) * Uint32(topk) + slot,
                        )
                    candidate_keys[slot] = eid
                    raw = _router_sigmoid(logits[eid])
                    if cutlass.const_expr(splits == 2):
                        raw += _router_sigmoid(logits[eid + Uint32(experts)])
                    selected_weights[slot] = raw
                cute.arch.sync_warp()
                if lane < topk:
                    weight = selected_weights[lane]
                    if cutlass.const_expr(renormalize):
                        total = Float32(0)
                        for i in cutlass.range_constexpr(topk):
                            total += selected_weights[i]
                        if total > Float32(0):
                            weight /= total
                    if cutlass.const_expr(self.expert_scale):
                        weight *= expert_scale[candidate_keys[lane]]
                    out_weight[lane] = weight
        elif tid < topk:
            out_idx[tid] = Uint64(0xFFFFFFFFFFFFFFFF)
            out_weight[tid] = Float32(0)

    @cute.jit
    def _push_route(
        self,
        base: cute.Pointer,
        peer_ptrs: cute.Tensor,
        rank_idx: Uint32,
        eid: Uint32,
        token_topk: Uint32,
    ):
        """Claim this route's source slot and write its index into the owner."""
        num_ranks, local_experts, capacity = self.route_push
        signals = cute.recast_ptr(base, dtype=Uint32)
        send = signals + SIGNAL_OFFSETS["expert_send_count"] // 4
        slot = Uint32(atom_add_u64(send + eid * Uint32(2), Uint64(1)))
        dst_rank = eid // Uint32(local_experts)
        dst_local = eid % Uint32(local_experts)
        if slot < Uint32(capacity):
            dst = cute.make_ptr(
                Uint32,
                mapped_peer_base(peer_ptrs, dst_rank, num_ranks)
                + Uint64(SIGNAL_OFFSETS["size"])
                + Uint64(
                    (
                        (dst_local * Uint32(num_ranks) + rank_idx) * Uint32(capacity)
                        + slot
                    )
                    * Uint32(4)
                ),
                cute.AddressSpace.gmem,
            )
            dst[0] = token_topk
        else:
            device_trap()

    @cute.jit
    def __call__(
        self,
        workspace: cute.Tensor,
        router_bias: cute.Tensor,
        valid_token_count=None,
        expert_scale=None,
        peer_ptrs=None,
        rank_idx=None,
    ):
        self.kernel(
            workspace, router_bias, valid_token_count, expert_scale, peer_ptrs, rank_idx
        ).launch(grid=(self.tokens, 1, 1), block=(256, 1, 1))
