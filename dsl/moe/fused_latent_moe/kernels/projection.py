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

"""Latent up projection and reduction."""

from __future__ import annotations

import inspect

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Uint16, Uint32, Uint64
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.cutlass_dsl import T, dsl_user_op

from ..layout import PROJECTION_K_TILE
from .arith import bits_float, f32_to_bf16_bits
from .block_scales import _issue_mxfp8_k128, _mxfp8_sf_loader, _wait_tile_rows
from .mma import bf16_instr_desc_hi, blockscaled_instr_desc_hi, kmajor_smem_desc
from .ptx.emit import emit
from .ptx.memory import (
    EVICT_FIRST,
    EVICT_LAST,
    EVICT_NORMAL,
    ld_global_u32x4,
    ld_global_u64,
    st_global_u64,
)
from .ptx.tcgen05 import (
    mma_f16_2cta,
    tcgen05_after_thread_sync,
    tcgen05_before_thread_sync,
    tcgen05_commit_2cta,
)
from .ptx.tma import bulk_g2s_1d, tile_g2s_2cta_2d

PROJECTION_EPILOGUE_WARPS = 4


@dsl_user_op
def _load_accumulator(address: Uint32, *, loc=None, ip=None):
    values = emit(
        ir.Type.parse("!llvm.struct<(i32,i32,i32,i32,i32,i32,i32,i32)>"),
        [address.ir_value(loc=loc, ip=ip)],
        "tcgen05.ld.sync.aligned.32x32b.x8.b32 {$0,$1,$2,$3,$4,$5,$6,$7}, [$8]; "
        "tcgen05.wait::ld.sync.aligned;",
        "=r,=r,=r,=r,=r,=r,=r,=r,r",
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.bitcast(T.f32(), llvm.extractvalue(T.i32(), values, [i])))
        for i in range(8)
    )


@dsl_user_op
def _ld_relaxed_gpu_f32(ptr: cute.Pointer, *, loc=None, ip=None) -> Float32:
    return Float32(
        emit(
            T.f32(),
            [ptr.toint(loc=loc, ip=ip).ir_value()],
            "ld.relaxed.gpu.global.f32 $0, [$1];",
            "=f,l",
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _front_tile_values(
    acc: Uint32,
    first: Uint32,
    part,
    split_rows: cutlass.Constexpr,
    lane: Uint32,
    splits: cutlass.Constexpr,
):
    """Eight rows of one lane's channel: the TMEM accumulator, or the split-K sum."""
    if cutlass.const_expr(splits == 1):
        return _load_accumulator(acc + first)
    values = []
    for i in cutlass.range_constexpr(8):
        value = Float32(0)
        for sp in cutlass.range_constexpr(splits):
            value = value + _ld_relaxed_gpu_f32(
                part + (Uint32(sp * split_rows + i) + first) * Uint32(32) + lane
            )
        values.append(value)
    return tuple(values)


@dsl_user_op
def _fence_projection_loads(*, loc=None, ip=None):
    emit(
        None,
        [],
        "fence.proxy.async.global;",
        "~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _try_wait_finalize_phase(
    barrier: cute.Pointer, phase: Uint32, *, loc=None, ip=None
) -> Uint32:
    complete = emit(
        T.i32(),
        [barrier.toint(loc=loc, ip=ip).ir_value(), phase.ir_value(loc=loc, ip=ip)],
        "{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 "
        "p, [$1], $2; selp.u32 $0, 1, 0, p; }",
        "=r,r,r,~{memory}",
        loc=loc,
        ip=ip,
    )
    return Uint32(complete)


@cute.jit
def _wait_finalize_phase(barrier: cute.Pointer, phase: Uint32) -> None:
    while _try_wait_finalize_phase(barrier, phase) == Uint32(0):
        pass


_MBARRIER_ARRIVE_HAS_SCOPE = (
    "scope" in inspect.signature(cute.arch.mbarrier_arrive).parameters
)


@cute.jit
def _arrive_finalize_phase(barrier: cute.Pointer, peer: cutlass.Constexpr) -> None:
    if cutlass.const_expr(_MBARRIER_ARRIVE_HAS_SCOPE):
        cute.arch.mbarrier_arrive(
            barrier, peer_cta_rank_in_cluster=peer, scope=nvvm.MemScopeKind.CLUSTER
        )
    else:
        nvvm.mbarrier_arrive(
            None,
            nvvm.mapa(
                llvm.PointerType.get(cute.AddressSpace.dsmem),
                barrier.to_llvm_ptr(),
                Int32(peer).ir_value(),
            ),
            count=Int32(1).ir_value(),
            scope=nvvm.MemScopeKind.CLUSTER,
        )


@cute.jit
def _projection_tile_geometry(
    projection: Uint32,
    channel_tile: Uint32,
    cta_rank: Uint32,
    k_tiles: cutlass.Constexpr,
    tile_rows: cutlass.Constexpr,
    data_stages: cutlass.Constexpr,
    channels_per_cta: cutlass.Constexpr,
):
    data_phase = (projection * Uint32(k_tiles // data_stages)) & Uint32(1)
    accum_stage = projection & Uint32(1)
    accum_phase = (projection // Uint32(2)) & Uint32(1)
    channel = (channel_tile * Uint32(2) + cta_rank) * Uint32(channels_per_cta)
    return (
        channel,
        data_phase,
        accum_stage,
        accum_phase,
        accum_stage * Uint32(tile_rows),
    )


@cute.jit
def _issue_projection_weight(
    weight_smem: cute.Pointer,
    weight_map: cute.Pointer,
    data_full: cute.Pointer,
    data_empty: cute.Pointer,
    stage: Uint32,
    parity: Uint32,
    k: Uint32,
    channel: Uint32,
    cta_rank: Uint32,
    weight_bytes: cutlass.Constexpr,
    latent_bytes: cutlass.Constexpr,
    hint: Uint64,
):
    cute.arch.mbarrier_wait(data_empty + stage, parity ^ Uint32(1))
    if cta_rank == Uint32(0):
        cute.arch.mbarrier_arrive_and_expect_tx(
            data_full + stage, 2 * (weight_bytes + latent_bytes)
        )
    else:
        cute.arch.mbarrier_arrive(data_full + stage, peer_cta_rank_in_cluster=0)
    tile_g2s_2cta_2d(
        weight_smem + stage * weight_bytes,
        weight_map,
        data_full + stage,
        k * Uint32(PROJECTION_K_TILE),
        channel,
        hint,
    )


@cute.jit
def _project_tile_2cta(
    slab: cute.Pointer,
    data_full: cute.Pointer,
    data_empty: cute.Pointer,
    accum_full: cute.Pointer,
    accum_empty: cute.Pointer,
    tmem_ptr: cute.Pointer,
    row_ready: cute.Pointer,
    weight_map: cute.Pointer,
    latent_map: cute.Pointer,
    out: cute.Tensor,
    shared_output: cute.Tensor,
    prefix: cute.Tensor,
    token_start: Uint32,
    channel_tile: Uint32,
    num_tokens: Uint32,
    ready_epoch: Uint64,
    projection: Uint32,
    cta_rank: Uint32,
    warp: Uint32,
    lane: Uint32,
    tile_rows: cutlass.Constexpr,
    hidden: cutlass.Constexpr,
    add3: cutlass.Constexpr,
    data_stages: cutlass.Constexpr,
    channels_per_cta: cutlass.Constexpr,
    parts: cute.Pointer,
    split: Uint32,
    splits: cutlass.Constexpr,
    out_hidden: cutlass.Constexpr,
    full_split_k_tile: cutlass.Constexpr,
    fp8: cutlass.Constexpr = False,
    weight_sf: cute.Pointer = None,
    latent_sf: cute.Pointer = None,
    addend_full: cute.Pointer = None,
    addend_empty: cute.Pointer = None,
    prefetch_addends: cutlass.Constexpr = False,
):
    """Project a tile through the TMA ring into TMEM. Warp 2 stages MXFP8 scales and warp
    3 can prefetch epilogue addends during MMA."""
    weight_bytes = channels_per_cta * PROJECTION_K_TILE * 2
    latent_bytes = tile_rows // 2 * PROJECTION_K_TILE * 2
    weight_smem = slab
    latent_smem = slab + data_stages * weight_bytes
    addend_row_bytes = channels_per_cta * 2
    addend_smem = cute.recast_ptr(
        slab + data_stages * (weight_bytes + latent_bytes + (1024 if fp8 else 0)),
        dtype=BFloat16,
    )
    k_tile = 128 if fp8 else PROJECTION_K_TILE
    k_step = 2 if fp8 else 1
    k_tiles = hidden // (k_tile * splits)
    k_start = split * Uint32(k_tiles)
    if cutlass.const_expr(full_split_k_tile):
        weight_hint = Uint64(EVICT_NORMAL)
        if num_tokens > Uint32(tile_rows):
            weight_hint = Uint64(EVICT_LAST)
    else:
        weight_hint = Uint64(EVICT_LAST if tile_rows > 32 else EVICT_FIRST)
        if cutlass.const_expr(tile_rows == 64 and splits == 2):
            weight_hint = Uint64(EVICT_FIRST)
    if warp == Uint32(0):
        first_channel, start_phase, _, _, _ = _projection_tile_geometry(
            projection,
            channel_tile,
            cta_rank,
            k_tiles,
            tile_rows,
            data_stages,
            channels_per_cta,
        )
        with cute.arch.elect_one():
            for stage in cutlass.range_constexpr(data_stages):
                _issue_projection_weight(
                    weight_smem,
                    weight_map,
                    data_full,
                    data_empty,
                    Uint32(stage),
                    start_phase,
                    (k_start + Uint32(stage)) * Uint32(k_step),
                    first_channel,
                    cta_rank,
                    weight_bytes,
                    latent_bytes,
                    weight_hint,
                )

        _wait_tile_rows(
            row_ready,
            token_start + cta_rank * Uint32(tile_rows // 2),
            tile_rows // 2,
            num_tokens,
            ready_epoch,
            lane,
        )
        _fence_projection_loads()
        with cute.arch.elect_one():
            for k in cutlass.range(k_tiles):
                stage = Uint32(k % data_stages)
                if k >= data_stages:
                    parity = start_phase ^ Uint32((k // data_stages) % 2)
                    _issue_projection_weight(
                        weight_smem,
                        weight_map,
                        data_full,
                        data_empty,
                        stage,
                        parity,
                        (k_start + Uint32(k)) * Uint32(k_step),
                        first_channel,
                        cta_rank,
                        weight_bytes,
                        latent_bytes,
                        weight_hint,
                    )
                tile_g2s_2cta_2d(
                    latent_smem + stage * latent_bytes,
                    latent_map,
                    data_full + stage,
                    (k_start + Uint32(k)) * Uint32(k_tile),
                    token_start + cta_rank * Uint32(tile_rows // 2),
                    Uint64(EVICT_LAST),
                )
    elif warp == Uint32(1) and cta_rank == Uint32(0):
        _, start_phase, accum_stage, accum_phase, accum_col = _projection_tile_geometry(
            projection,
            channel_tile,
            cta_rank,
            k_tiles,
            tile_rows,
            data_stages,
            channels_per_cta,
        )
        accum_addr = tmem_ptr[0] + accum_col
        with cute.arch.elect_one():
            _wait_finalize_phase(accum_empty + accum_stage, accum_phase ^ Uint32(1))
            tcgen05_after_thread_sync()
            for k in cutlass.range(k_tiles):
                stage = Uint32(k % data_stages)
                parity = start_phase ^ Uint32((k // data_stages) % 2)
                if cutlass.const_expr(fp8):
                    cute.arch.mbarrier_wait(data_full + stage, parity)
                    tcgen05_after_thread_sync()
                    sf_smem = cute.recast_ptr(
                        slab + data_stages * (weight_bytes + latent_bytes), dtype=Uint32
                    )
                    sf_tmem = tmem_ptr[0] + Uint32(2 * tile_rows)
                    _issue_mxfp8_k128(
                        weight_smem,
                        latent_smem,
                        sf_smem + stage * Uint32(256),
                        stage * Uint32(weight_bytes),
                        stage * Uint32(latent_bytes),
                        accum_addr,
                        sf_tmem,
                        sf_tmem + Uint32(4),
                        blockscaled_instr_desc_hi(
                            Uint32(tile_rows), Uint32(0), Uint32(0), Uint32(0)
                        ),
                        Uint32(k > 0),
                    )
                else:
                    instr = bf16_instr_desc_hi(Uint32(tile_rows), 2 * channels_per_cta)
                    cute.arch.mbarrier_wait(data_full + stage, parity)
                    tcgen05_after_thread_sync()
                    for kk in cutlass.range_constexpr(PROJECTION_K_TILE // 16):
                        w = kmajor_smem_desc(
                            weight_smem,
                            Uint32(1024),
                            True,
                            stage * Uint32(weight_bytes) + Uint32(kk * 32),
                        )
                        x = kmajor_smem_desc(
                            latent_smem,
                            Uint32(1024),
                            True,
                            stage * Uint32(latent_bytes) + Uint32(kk * 32),
                        )
                        mma_f16_2cta(w, x, accum_addr, Uint32(k > 0 or kk > 0), instr)
                tcgen05_commit_2cta(data_empty + stage, Uint16(3))
                if k == k_tiles - 1:
                    tcgen05_commit_2cta(accum_full + accum_stage, Uint16(3))
    elif warp == Uint32(2):
        if cutlass.const_expr(fp8):
            first_channel, start_phase, _, _, _ = _projection_tile_geometry(
                projection,
                channel_tile,
                cta_rank,
                k_tiles,
                tile_rows,
                data_stages,
                channels_per_cta,
            )
            sf_smem = cute.recast_ptr(
                slab + data_stages * (weight_bytes + latent_bytes), dtype=Uint32
            )
            _mxfp8_sf_loader(
                sf_smem,
                weight_sf,
                latent_sf,
                first_channel,
                token_start,
                num_tokens,
                k_start,
                Uint32(k_tiles),
                lane,
                start_phase,
                data_full,
                data_empty,
                data_stages,
                hidden // 128,
                tile_rows,
                row_ready=row_ready,
                ready_epoch=ready_epoch,
            )
    elif warp == Uint32(3):
        if cutlass.const_expr(prefetch_addends):
            first_channel, _, _, _, _ = _projection_tile_geometry(
                projection,
                channel_tile,
                cta_rank,
                k_tiles,
                tile_rows,
                data_stages,
                channels_per_cta,
            )
            cute.arch.mbarrier_wait(addend_empty, (projection & Uint32(1)) ^ Uint32(1))
            valid_rows = num_tokens - token_start
            if valid_rows > Uint32(tile_rows):
                valid_rows = Uint32(tile_rows)
            if lane == Uint32(0):
                cute.arch.mbarrier_arrive_and_expect_tx(
                    addend_full,
                    valid_rows * Uint32(addend_row_bytes * (2 if add3 else 1)),
                )
            cute.arch.sync_warp()
            for r_index in cutlass.range(Int32(lane), Int32(valid_rows), 32):
                r = Uint32(r_index)
                row = token_start + r
                bulk_g2s_1d(
                    addend_smem + r * Uint32(channels_per_cta),
                    shared_output.iterator
                    + cute.crd2idx((row, first_channel), shared_output.layout),
                    Uint32(addend_row_bytes),
                    addend_full,
                )
                if cutlass.const_expr(add3):
                    bulk_g2s_1d(
                        addend_smem
                        + (Uint32(tile_rows) + r) * Uint32(channels_per_cta),
                        prefix.iterator
                        + cute.crd2idx((row, first_channel), prefix.layout),
                        Uint32(addend_row_bytes),
                        addend_full,
                    )
    elif warp >= Uint32(4) and warp < Uint32(4 + PROJECTION_EPILOGUE_WARPS):
        first_channel, _, accum_stage, accum_phase, accum_col = (
            _projection_tile_geometry(
                projection,
                channel_tile,
                cta_rank,
                k_tiles,
                tile_rows,
                data_stages,
                channels_per_cta,
            )
        )
        accum_addr = tmem_ptr[0] + accum_col
        if cutlass.const_expr(prefetch_addends):
            cute.arch.mbarrier_wait(addend_full, projection & Uint32(1))
        cute.arch.mbarrier_wait(accum_full + accum_stage, accum_phase)
        tcgen05_after_thread_sync()
        epilogue_warp = warp - Uint32(4)
        address = accum_addr + (epilogue_warp << Uint32(21))
        channel = first_channel + epilogue_warp * Uint32(32) + lane
        first_row = token_start
        rows_per_warp = tile_rows
        if cutlass.const_expr(channels_per_cta == 64):
            channel = first_channel + (epilogue_warp & Uint32(1)) * Uint32(32) + lane
            first_row += (epilogue_warp >> Uint32(1)) * Uint32(tile_rows // 2)
            rows_per_warp = tile_rows // 2
        for offset in cutlass.range(0, rows_per_warp, 8):
            values = _load_accumulator(address + Uint32(offset))
            if offset == rows_per_warp - 8:
                tcgen05_before_thread_sync()
                cute.arch.sync_warp()
                if lane == Uint32(0):
                    _arrive_finalize_phase(accum_empty + accum_stage, 0)
            if cutlass.const_expr(splits > 1):
                for index in cutlass.range_constexpr(8):
                    row = first_row + Uint32(offset + index)
                    if row < num_tokens:
                        parts[
                            (row * Uint32(splits) + split) * Uint32(out_hidden)
                            + channel
                        ] = values[index]
            elif cutlass.const_expr(prefetch_addends):
                local = (
                    Uint32(offset) * Uint32(channels_per_cta)
                    + epilogue_warp * Uint32(32)
                    + lane
                )
                for index in cutlass.range_constexpr(8):
                    row = first_row + Uint32(offset + index)
                    if row < num_tokens:
                        val = values[index]
                        tile_index = local + Uint32(index * channels_per_cta)
                        shared_value = addend_smem[tile_index].to(Float32)
                        if cutlass.const_expr(add3):
                            val = (
                                (val.to(BFloat16).to(Float32) + shared_value)
                                .to(BFloat16)
                                .to(Float32)
                            )
                            val += addend_smem[
                                tile_index + Uint32(tile_rows * channels_per_cta)
                            ].to(Float32)
                        else:
                            val += shared_value
                        out[row, channel] = val.to(BFloat16)
            else:
                shared = cute.make_rmem_tensor((8,), Float32)
                addend = cute.make_rmem_tensor((8,), Float32)
                for index in cutlass.range_constexpr(8):
                    row = first_row + Uint32(offset + index)
                    shared[index] = Float32(0)
                    addend[index] = Float32(0)
                    if row < num_tokens:
                        shared[index] = shared_output[row, channel].to(Float32)
                        if cutlass.const_expr(add3):
                            addend[index] = prefix[row, channel].to(Float32)
                for index in cutlass.range_constexpr(8):
                    row = first_row + Uint32(offset + index)
                    if row < num_tokens:
                        val = values[index]
                        if cutlass.const_expr(add3):
                            val = (
                                (val.to(BFloat16).to(Float32) + shared[index])
                                .to(BFloat16)
                                .to(Float32)
                            )
                            val += addend[index]
                        else:
                            val += shared[index]
                        out[row, channel] = val.to(BFloat16)
        cute.arch.sync_warp()
        if cutlass.const_expr(prefetch_addends):
            if lane == Uint32(0):
                cute.arch.mbarrier_arrive(addend_empty)


class FusedLatentMoeProjectionReduceKernel:
    def __init__(self, layout, rows, has_prefix):
        self.rows = rows
        self.width = layout.shared_hidden
        self.has_prefix = has_prefix
        self.partials_offset = layout.views["projection_partials"].offset
        self.shared_offset = layout.views["shared_output"].offset
        per_block = 256 * 4
        self.grid = (rows * self.width + per_block - 1) // per_block

    @cute.kernel
    def kernel(self, workspace: cute.Tensor, out: cute.Tensor, prefix: cute.Tensor):
        block, _, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        element = Uint32((block * 256 + thread) * 4)
        if element < Uint32(self.rows * self.width):
            row = element // Uint32(self.width)
            col = element % Uint32(self.width)
            partials = cute.recast_ptr(
                workspace.iterator + Uint64(self.partials_offset), dtype=Float32
            )
            shared = cute.recast_ptr(
                workspace.iterator + Uint64(self.shared_offset), dtype=BFloat16
            )
            first = row * Uint32(2 * self.width) + col
            left = ld_global_u32x4(cute.recast_ptr(partials + first, dtype=Uint32))
            right = ld_global_u32x4(
                cute.recast_ptr(partials + first + Uint32(self.width), dtype=Uint32)
            )
            se = ld_global_u64(cute.recast_ptr(shared + element, dtype=Uint64))
            pref = Uint64(0)
            if cutlass.const_expr(self.has_prefix):
                pref = ld_global_u64(
                    cute.recast_ptr(prefix.iterator + element, dtype=Uint64)
                )
            packed = Uint64(0)
            for i in cutlass.range_constexpr(4):
                addend = bits_float(Uint32((se >> (16 * i)) & Uint64(0xFFFF)) << 16)
                val = bits_float(left[i]) + bits_float(right[i])
                if cutlass.const_expr(self.has_prefix):
                    p = bits_float(Uint32((pref >> (16 * i)) & Uint64(0xFFFF)) << 16)
                    val = (
                        (val.to(BFloat16).to(Float32) + addend).to(BFloat16).to(Float32)
                    )
                    val += p
                else:
                    val += addend
                packed |= Uint64(f32_to_bf16_bits(val)) << (16 * i)
            st_global_u64(cute.recast_ptr(out.iterator + element, dtype=Uint64), packed)

    @cute.jit
    def __call__(self, workspace: cute.Tensor, out: cute.Tensor, prefix: cute.Tensor):
        self.kernel(workspace, out, prefix).launch(
            grid=(self.grid, 1, 1), block=(256, 1, 1)
        )
