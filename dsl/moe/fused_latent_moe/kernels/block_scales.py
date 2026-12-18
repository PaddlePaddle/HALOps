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

"""MXFP8 scale loading and block-scaled matrix instructions."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Uint32, Uint64
from cutlass.cutlass_dsl import dsl_user_op

from .mma import kmajor_smem_desc, kmajor_smem_desc_from_start
from .ptx.emit import emit
from .ptx.memory import ld_acquire_gpu_u64, ld_global_u32x4
from .ptx.tcgen05 import mma_mxf8f6f4_2cta, utccp_sf_4x32_2cta


@cute.jit
def _wait_tile_rows(
    row_ready: cute.Pointer,
    first_row: Uint32,
    rows: cutlass.Constexpr,
    num_tokens: Uint32,
    ready_epoch: Uint64,
    lane: Uint32,
):
    """Poll all row-ready flags together so each tile needs one round trip per attempt."""
    missing = Uint32(0)
    for part in cutlass.range_constexpr((rows + 31) // 32):
        row = first_row + lane + Uint32(part * 32)
        if lane + Uint32(part * 32) < Uint32(rows) and row < num_tokens:
            if ld_acquire_gpu_u64(row_ready + row) != ready_epoch:
                missing = missing + Uint32(1)
    while cute.arch.vote_ballot_sync(missing == Uint32(0)) != Uint32(0xFFFFFFFF):
        missing = Uint32(0)
        for part in cutlass.range_constexpr((rows + 31) // 32):
            row = first_row + lane + Uint32(part * 32)
            if lane + Uint32(part * 32) < Uint32(rows) and row < num_tokens:
                if ld_acquire_gpu_u64(row_ready + row) != ready_epoch:
                    missing = missing + Uint32(1)
    cute.arch.sync_warp()


UE8M0_ONE_X4 = 0x7F7F7F7F


@dsl_user_op
def _fence_async_shared(*, loc=None, ip=None):
    emit(
        None,
        [],
        "fence.proxy.async.shared::cta;",
        "~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _fence_acq_rel_gpu(*, loc=None, ip=None):
    emit(
        None,
        [],
        "fence.acq_rel.gpu;",
        "~{memory}",
        loc=loc,
        ip=ip,
    )


MXFP8_SF_BATCH = 8


@cute.jit
def _load_sf_rows(
    words: cute.Tensor,
    weight_sf: cute.Pointer,
    first_row: Uint32,
    k_words: cutlass.Constexpr,
    k: Uint32,
    act_words: cutlass.Constexpr,
    batch_words: cutlass.Constexpr,
):
    """Weight scale words of rows first_row + 32 j, batch k .. k + MXFP8_SF_BATCH."""
    for j in cutlass.range_constexpr(4):
        row = weight_sf + (first_row + Uint32(32 * j)) * Uint32(k_words) + k
        for q in cutlass.range_constexpr(MXFP8_SF_BATCH // 4):
            v = ld_global_u32x4(row + Uint32(4 * q))
            for i in cutlass.range_constexpr(4):
                words[(4 * q + i) * batch_words + act_words + j] = v[i]


@cute.jit
def _mxfp8_sf_loader(
    sf_smem: cute.Pointer,
    weight_sf: cute.Pointer,
    act_sf: cute.Pointer,
    weight_row: Uint32,
    token_start: Uint32,
    num_tokens: Uint32,
    k_start: Uint32,
    k_tiles: Uint32,
    lane: Uint32,
    start_phase: Uint32,
    data_full: cute.Pointer,
    data_empty: cute.Pointer,
    stages: cutlass.Constexpr,
    k_words: cutlass.Constexpr,
    act_rows: cutlass.Constexpr,
    act_blocks: cutlass.Constexpr = 1,
    row_ready: cute.Pointer = None,
    ready_epoch: Uint64 = None,
    vector: cutlass.Constexpr = False,
):
    """Scatter token-major UE8M0 words into UTCCP order. Within each 128-row tile, row r
    maps to word (r % 32) * 4 + r // 32."""
    act_words = 4 * act_blocks
    stage_words = 128 * (act_blocks + 1)
    batch_words = act_words + 4
    words = cute.make_rmem_tensor((MXFP8_SF_BATCH * batch_words,), Uint32)
    if cutlass.const_expr(row_ready is not None):
        if cutlass.const_expr(vector):
            _load_sf_rows(
                words,
                weight_sf,
                weight_row + lane,
                k_words,
                k_start,
                act_words,
                batch_words,
            )
        else:
            for b in cutlass.range_constexpr(MXFP8_SF_BATCH):
                if Uint32(b) < k_tiles:
                    for j in cutlass.range_constexpr(4):
                        r = lane + Uint32(32 * j)
                        words[b * batch_words + act_words + j] = Uint32(
                            weight_sf[
                                (weight_row + r) * Uint32(k_words) + k_start + Uint32(b)
                            ]
                        )
        _wait_tile_rows(row_ready, token_start, act_rows, num_tokens, ready_epoch, lane)
    for first in cutlass.range(0, k_tiles, MXFP8_SF_BATCH):
        if cutlass.const_expr(vector):
            for j in cutlass.range_constexpr(act_words):
                vr = lane + Uint32(32 * j)
                if vr < Uint32(act_rows) and token_start + vr < num_tokens:
                    vrow = (
                        act_sf + (token_start + vr) * Uint32(k_words) + k_start + first
                    )
                    for q in cutlass.range_constexpr(MXFP8_SF_BATCH // 4):
                        vw = ld_global_u32x4(vrow + Uint32(4 * q))
                        for i in cutlass.range_constexpr(4):
                            words[(4 * q + i) * batch_words + j] = vw[i]
                else:
                    for b in cutlass.range_constexpr(MXFP8_SF_BATCH):
                        words[b * batch_words + j] = Uint32(UE8M0_ONE_X4)
            if cutlass.const_expr(row_ready is None):
                _load_sf_rows(
                    words,
                    weight_sf,
                    weight_row + lane,
                    k_words,
                    k_start + first,
                    act_words,
                    batch_words,
                )
            else:
                if first > Uint32(0):
                    _load_sf_rows(
                        words,
                        weight_sf,
                        weight_row + lane,
                        k_words,
                        k_start + first,
                        act_words,
                        batch_words,
                    )
        for b in cutlass.range_constexpr(MXFP8_SF_BATCH if not vector else 0):
            k = first + Uint32(b)
            if k < k_tiles:
                for j in cutlass.range_constexpr(act_words):
                    r = lane + Uint32(32 * j)
                    word = Uint32(UE8M0_ONE_X4)
                    if r < Uint32(act_rows) and token_start + r < num_tokens:
                        word = Uint32(
                            act_sf[(token_start + r) * Uint32(k_words) + k_start + k]
                        )
                    words[b * batch_words + j] = word
                if cutlass.const_expr(row_ready is None):
                    for j in cutlass.range_constexpr(4):
                        r = lane + Uint32(32 * j)
                        words[b * batch_words + act_words + j] = Uint32(
                            weight_sf[(weight_row + r) * Uint32(k_words) + k_start + k]
                        )
                else:
                    if first > Uint32(0):
                        for j in cutlass.range_constexpr(4):
                            r = lane + Uint32(32 * j)
                            words[b * batch_words + act_words + j] = Uint32(
                                weight_sf[
                                    (weight_row + r) * Uint32(k_words) + k_start + k
                                ]
                            )
        for b in cutlass.range_constexpr(MXFP8_SF_BATCH):
            k = first + Uint32(b)
            if k < k_tiles:
                stage = Uint32(k % stages)
                parity = start_phase ^ Uint32((k // stages) % 2)
                cute.arch.mbarrier_wait(data_empty + stage, parity ^ Uint32(1))
                stage_smem = sf_smem + stage * Uint32(stage_words)
                for j in cutlass.range_constexpr(act_words):
                    stage_smem[
                        Uint32(128 * (j // 4)) + lane * Uint32(4) + Uint32(j % 4)
                    ] = words[b * batch_words + j]
                for j in cutlass.range_constexpr(4):
                    stage_smem[
                        Uint32(128 * act_blocks) + lane * Uint32(4) + Uint32(j)
                    ] = words[b * batch_words + act_words + j]
                _fence_async_shared()
                cute.arch.sync_warp()
                if lane == Uint32(0):
                    cute.arch.mbarrier_arrive(
                        data_full + stage, peer_cta_rank_in_cluster=0
                    )


@cute.jit
def _issue_mxfp8_k128(
    weight_smem: cute.Pointer,
    act_smem: cute.Pointer,
    sf_smem: cute.Pointer,
    weight_bytes: Uint32,
    act_bytes: Uint32,
    acc: Uint32,
    act_sf_tmem: Uint32,
    weight_sf_tmem: Uint32,
    instr: Uint32,
    first: Uint32,
    act_blocks: cutlass.Constexpr = 1,
):
    """Issue one two-CTA MXFP8 K128 stage. Tiles wider than 128 need a second activation
    scale block before the weight scales."""
    sf_desc_hi = kmajor_smem_desc_from_start(Uint32(0), Uint32(128), False)
    act_sf_start = Uint32(sf_smem.toint()) >> Uint32(4)
    for b in cutlass.range_constexpr(act_blocks):
        utccp_sf_4x32_2cta(
            sf_desc_hi | Uint64(act_sf_start + Uint32(32 * b)),
            act_sf_tmem + Uint32(4 * b),
        )
    utccp_sf_4x32_2cta(
        sf_desc_hi | Uint64(act_sf_start + Uint32(32 * act_blocks)), weight_sf_tmem
    )
    for kk in cutlass.range_constexpr(4):
        w = kmajor_smem_desc(
            weight_smem, Uint32(1024), True, weight_bytes + Uint32(kk * 32)
        )
        x = kmajor_smem_desc(act_smem, Uint32(1024), True, act_bytes + Uint32(kk * 32))
        accumulate = Uint32(1) if kk > 0 else first
        mma_mxf8f6f4_2cta(
            w,
            x,
            acc,
            accumulate,
            instr | Uint32(kk << 29) | Uint32(16 * kk),
            weight_sf_tmem,
            act_sf_tmem,
        )
