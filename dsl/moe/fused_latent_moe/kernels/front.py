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

"""Fused gate and latent down projection."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Uint8, Uint16, Uint32, Uint64

from ..layout import PROJECTION_CHANNELS_PER_CTA, PROJECTION_K_TILE
from .arith import abs_f32, f32x2_to_e4m3x2_bits, float_bits, fmax_f32, ue8m0_fp8_inv
from .block_scales import _issue_mxfp8_k128, _mxfp8_sf_loader
from .mma import bf16_instr_desc_hi, blockscaled_instr_desc_hi, kmajor_smem_desc
from .projection import _front_tile_values, _issue_projection_weight, _load_accumulator
from .ptx.memory import EVICT_FIRST, EVICT_LAST, atom_acq_rel_add_u32
from .ptx.tcgen05 import (
    mma_f16_2cta,
    tcgen05_after_thread_sync,
    tcgen05_before_thread_sync,
    tcgen05_commit_2cta,
    tmem_free_2cta,
)
from .ptx.tma import tile_g2s_2cta_2d

FRONT_DATA_STAGES = 8


FRONT_SF_BLOCK_BYTES = 128 * 4


FRONT_FP8_ROW_TILES = tuple(range(16, 257, 16))


class FusedLatentMoeFrontKernel:
    def __init__(self, layout, tokens, *, available_sms, smem_budget, fp8_fc1=False):
        self.tokens = tokens
        self.gate_columns = layout.router_splits * layout.num_experts
        self.hidden = layout.hidden
        self.input_hidden = layout.shared_hidden
        self.fp8_fc1 = fp8_fc1
        self.rows = (
            16 if tokens <= 32 else 32 if tokens <= 64 else 64 if tokens <= 192 else 128
        )
        self.channels_per_cta = PROJECTION_CHANNELS_PER_CTA
        output_columns = self.gate_columns + self.hidden
        if fp8_fc1 and (
            self.gate_columns % (2 * PROJECTION_CHANNELS_PER_CTA)
            or self.input_hidden % 128
        ):
            raise ValueError("MXFP8 fc1 needs 256-aligned gate columns and K128 input")
        if fp8_fc1 and tokens > 32:
            channel_tiles = (output_columns + 2 * PROJECTION_CHANNELS_PER_CTA - 1) // (
                2 * PROJECTION_CHANNELS_PER_CTA
            )
            fitting = [
                rows
                for rows in FRONT_FP8_ROW_TILES
                if 2 * channel_tiles * ((tokens + rows - 1) // rows) <= available_sms
            ]
            if fitting:
                self.rows = fitting[0]
        narrow_channels = PROJECTION_CHANNELS_PER_CTA // 2
        narrow_grid = 2 * (
            (output_columns + 2 * narrow_channels - 1) // (2 * narrow_channels)
        )
        row_tile_choices = () if fp8_fc1 else (16, 32, 64, 128)
        for rows in row_tile_choices:
            row_tiles = (tokens + rows - 1) // rows
            single_minimum_tile = row_tiles == 1 and rows == row_tile_choices[0]
            if (
                (row_tiles == 1 or rows == row_tile_choices[-1])
                and narrow_grid * row_tiles <= available_sms
                and (single_minimum_tile or 2 * tokens > row_tiles * rows)
            ):
                self.rows = rows
                self.channels_per_cta = narrow_channels
                break
        self.row_tiles = (tokens + self.rows - 1) // self.rows
        channels = 2 * self.channels_per_cta
        self.grid = 2 * self.row_tiles * ((output_columns + channels - 1) // channels)
        self.jobs = self.grid // 2
        self.splits = 1
        partials = layout.views.get("projection_partials")
        if (
            self.rows == 16
            and "front_split_counters" in layout.views
            and partials is not None
        ):
            for splits in (4, 2):
                if (
                    self.grid * splits <= available_sms
                    and self.input_hidden % (128 * splits) == 0
                    and self.input_hidden // splits >= 8 * PROJECTION_K_TILE
                    and splits * self.row_tiles * self.rows * output_columns * 4
                    <= partials.nbytes
                ):
                    self.splits = splits
                    self.partials_offset = partials.offset
                    self.counters_offset = layout.views["front_split_counters"].offset
                    break
        self.grid *= self.splits
        self.logits_offset = layout.views["front_logits"].offset
        self.x_offset = layout.views["x"].offset
        self.sf_offset = layout.views["x_sf"].offset
        self.weight_bytes = self.channels_per_cta * PROJECTION_K_TILE * 2
        self.input_bytes = self.rows // 2 * PROJECTION_K_TILE * 2
        self.early_shared = False
        self.vector_sf = False
        k_slices = self.input_hidden // PROJECTION_K_TILE // self.splits
        self.sf_act_blocks = (self.rows + 127) // 128
        sf_bytes = FRONT_SF_BLOCK_BYTES * (self.sf_act_blocks + 1) if fp8_fc1 else 0
        self.tmem_cols = max(
            32, 1 << (self.rows + 4 * self.sf_act_blocks + 3).bit_length()
        )
        bytes_per_stage = self.weight_bytes + self.input_bytes + sf_bytes + 16
        stages_fit = min(k_slices, (smem_budget - 16) // bytes_per_stage)
        self.stages = min(FRONT_DATA_STAGES, stages_fit)
        if self.grid <= available_sms and (
            self.row_tiles == 1 or tokens % self.rows == 0
        ):
            self.stages = max(self.stages, min(16, stages_fit, k_slices // 2))
        if fp8_fc1:
            k128_tiles = self.input_hidden // 128 // self.splits
            self.stages = min(
                self.stages, k128_tiles if self.splits > 1 else max(2, k128_tiles // 2)
            )
        if self.stages < 2:
            raise ValueError(
                "fused latent MoE Front needs shared memory for at least two TMA stages"
            )
        self.sf_smem_offset = self.stages * (self.weight_bytes + self.input_bytes)
        self.bar_offset = self.sf_smem_offset + self.stages * sf_bytes
        self.smem_bytes = 16 + self.stages * bytes_per_stage

    @cute.kernel
    def kernel(
        self,
        workspace: cute.Tensor,
        weight_map: cute.Tensor,
        input_map: cute.Tensor,
        fc1_map=None,
        fc1_input_map=None,
        fc1_sf=None,
        x_sf=None,
    ):
        row_tiles = self.row_tiles
        rows = self.rows
        smem_bytes = self.smem_bytes
        bar_offset = self.bar_offset
        weight_bytes = self.weight_bytes
        input_hidden = self.input_hidden
        input_bytes = self.input_bytes
        gate_columns = self.gate_columns
        hidden = self.hidden
        tokens = self.tokens
        logits_offset = self.logits_offset
        x_offset = self.x_offset
        sf_offset = self.sf_offset
        fp8_fc1 = self.fp8_fc1
        sf_act_blocks = self.sf_act_blocks
        block, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_in_cluster_idx()
        cta = Uint32(cta)
        warp, lane = Uint32(tid // 32), Uint32(tid % 32)
        splits = self.splits
        job = Uint32(block // 2)
        split = Uint32(0)
        if cutlass.const_expr(splits > 1):
            split = job // Uint32(self.jobs)
            job = job % Uint32(self.jobs)
        token_start = (job % Uint32(row_tiles)) * Uint32(rows)
        channel = (job // Uint32(row_tiles) * Uint32(2) + cta) * Uint32(
            self.channels_per_cta
        )
        allocator = cutlass.utils.SmemAllocator()
        slab = cute.recast_ptr(allocator.allocate(smem_bytes, 1024), dtype=Uint8)
        data_full = cute.recast_ptr(slab + bar_offset, dtype=Uint64)
        data_empty = data_full + self.stages
        accumulator_full = data_empty + self.stages
        tmem = cute.recast_ptr(accumulator_full + 1, dtype=Uint32)
        activation = slab + self.stages * weight_bytes
        sf_smem = cute.recast_ptr(slab + self.sf_smem_offset, dtype=Uint32)
        is_fp8 = False
        if cutlass.const_expr(fp8_fc1):
            is_fp8 = channel >= Uint32(gate_columns)
        else:
            fc1_map, fc1_input_map = weight_map, input_map
        if warp == 0:
            if lane < self.stages:
                if cta == 0:
                    cute.arch.mbarrier_init(data_full + lane, 4 if fp8_fc1 else 2)
                cute.arch.mbarrier_init(data_empty + lane, 1)
            if lane == 0:
                cute.arch.mbarrier_init(accumulator_full, 1)
            cute.arch.mbarrier_init_fence()
        if warp == 2:
            cute.arch.alloc_tmem(self.tmem_cols, tmem, is_two_cta=True)
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        k_tiles = Uint32(input_hidden // PROJECTION_K_TILE // splits)
        if is_fp8:
            k_tiles = Uint32(input_hidden // 128 // splits)
        k0 = split * k_tiles
        hint = Uint64(EVICT_FIRST)
        if cutlass.const_expr(row_tiles > 1):
            hint = Uint64(EVICT_LAST)
        if warp == 0:
            with cute.arch.elect_one():
                if is_fp8:
                    fc1_channel = channel - Uint32(gate_columns)
                    for k in cutlass.range(k_tiles):
                        stage = Uint32(k % self.stages)
                        phase = Uint32((k // self.stages) & 1)
                        _issue_projection_weight(
                            slab,
                            fc1_map.iterator,
                            data_full,
                            data_empty,
                            stage,
                            phase,
                            Uint32(2) * (k0 + Uint32(k)),
                            fc1_channel,
                            cta,
                            weight_bytes,
                            input_bytes,
                            hint,
                        )
                        tile_g2s_2cta_2d(
                            activation + stage * input_bytes,
                            fc1_input_map.iterator,
                            data_full + stage,
                            (k0 + Uint32(k)) * Uint32(128),
                            token_start + cta * Uint32(rows // 2),
                            Uint64(EVICT_LAST),
                        )
                        if cutlass.const_expr(self.early_shared):
                            if k == 2 * self.stages - 1:
                                cute.arch.griddepcontrol_launch_dependents()
                else:
                    for k in cutlass.range(k_tiles):
                        stage = Uint32(k % self.stages)
                        phase = Uint32((k // self.stages) & 1)
                        _issue_projection_weight(
                            slab,
                            weight_map.iterator,
                            data_full,
                            data_empty,
                            stage,
                            phase,
                            k0 + Uint32(k),
                            channel,
                            cta,
                            weight_bytes,
                            input_bytes,
                            hint,
                        )
                        tile_g2s_2cta_2d(
                            activation + stage * input_bytes,
                            input_map.iterator,
                            data_full + stage,
                            (k0 + Uint32(k)) * Uint32(PROJECTION_K_TILE),
                            token_start + cta * Uint32(rows // 2),
                            Uint64(EVICT_LAST),
                        )
                        if cutlass.const_expr(self.early_shared):
                            if k == 2 * self.stages - 1:
                                cute.arch.griddepcontrol_launch_dependents()
        elif warp == 1 and cta == 0:
            with cute.arch.elect_one():
                acc = tmem[0]
                if is_fp8:
                    instr = blockscaled_instr_desc_hi(
                        Uint32(rows), Uint32(0), Uint32(0), Uint32(0)
                    )
                    for k in cutlass.range(k_tiles):
                        stage = Uint32(k % self.stages)
                        phase = Uint32((k // self.stages) & 1)
                        cute.arch.mbarrier_wait(data_full + stage, phase)
                        tcgen05_after_thread_sync()
                        _issue_mxfp8_k128(
                            slab,
                            activation,
                            sf_smem + stage * Uint32(128 * (sf_act_blocks + 1)),
                            stage * Uint32(weight_bytes),
                            stage * Uint32(input_bytes),
                            acc,
                            acc + Uint32(rows),
                            acc + Uint32(rows + 4 * sf_act_blocks),
                            instr,
                            Uint32(k > 0),
                            sf_act_blocks,
                        )
                        tcgen05_commit_2cta(data_empty + stage, Uint16(3))
                else:
                    instr = bf16_instr_desc_hi(Uint32(rows), 2 * self.channels_per_cta)
                    for k in cutlass.range(k_tiles):
                        stage = Uint32(k % self.stages)
                        phase = Uint32((k // self.stages) & 1)
                        cute.arch.mbarrier_wait(data_full + stage, phase)
                        tcgen05_after_thread_sync()
                        for kk in cutlass.range_constexpr(PROJECTION_K_TILE // 16):
                            w = kmajor_smem_desc(
                                slab,
                                Uint32(1024),
                                True,
                                stage * Uint32(weight_bytes) + Uint32(kk * 32),
                            )
                            x = kmajor_smem_desc(
                                activation,
                                Uint32(1024),
                                True,
                                stage * Uint32(input_bytes) + Uint32(kk * 32),
                            )
                            mma_f16_2cta(w, x, acc, Uint32(k > 0 or kk > 0), instr)
                        tcgen05_commit_2cta(data_empty + stage, Uint16(3))
                tcgen05_commit_2cta(accumulator_full, Uint16(3))
        elif warp == 3:
            if cutlass.const_expr(fp8_fc1):
                k_words = input_hidden // 128
                if is_fp8:
                    _mxfp8_sf_loader(
                        sf_smem,
                        fc1_sf.iterator,
                        x_sf.iterator,
                        channel - Uint32(gate_columns),
                        token_start,
                        Uint32(tokens),
                        k0,
                        Uint32(k_tiles),
                        lane,
                        Uint32(0),
                        data_full,
                        data_empty,
                        self.stages,
                        k_words,
                        rows,
                        sf_act_blocks,
                        vector=self.vector_sf,
                    )
                else:
                    for k in cutlass.range(k_tiles):
                        stage = Uint32(k % self.stages)
                        phase = Uint32((k // self.stages) & 1)
                        cute.arch.mbarrier_wait(data_empty + stage, phase ^ Uint32(1))
                        if lane == 0:
                            cute.arch.mbarrier_arrive(
                                data_full + stage, peer_cta_rank_in_cluster=0
                            )
        elif warp >= 4:
            cute.arch.mbarrier_wait(accumulator_full, Uint32(0))
            tcgen05_after_thread_sync()
            acc = tmem[0] + ((warp - Uint32(4)) << Uint32(21))
            epilogue_warp = warp - Uint32(4)
            group_channel = channel + epilogue_warp * Uint32(32)
            row_base = token_start
            rows_per_warp = rows
            if cutlass.const_expr(self.channels_per_cta == 64):
                group_channel = channel + (epilogue_warp & Uint32(1)) * Uint32(32)
                row_base += (epilogue_warp >> Uint32(1)) * Uint32(rows // 2)
                rows_per_warp = rows // 2
            ch = group_channel + lane
            base = workspace.iterator
            last_split = True
            part = None
            split_rows = (
                rows if cutlass.const_expr(self.channels_per_cta != 64) else rows // 2
            )
            if cutlass.const_expr(splits > 1):
                tile = (job * Uint32(2) + cta) * Uint32(4) + epilogue_warp
                part = cute.recast_ptr(
                    base + self.partials_offset, dtype=Float32
                ) + tile * Uint32(splits * split_rows * 32)
                for first in cutlass.range(0, rows_per_warp, 8):
                    values = _load_accumulator(acc + Uint32(first))
                    for i in cutlass.range_constexpr(8):
                        part[
                            (split * Uint32(split_rows) + Uint32(first + i))
                            * Uint32(32)
                            + lane
                        ] = values[i]
                cute.arch.sync_warp()
                counter = (
                    cute.recast_ptr(base + self.counters_offset, dtype=Uint32) + tile
                )
                arrived = Uint32(0)
                if lane == Uint32(0):
                    arrived = atom_acq_rel_add_u32(counter, Uint32(1))
                arrived = cute.arch.shuffle_sync(arrived, 0)
                last_split = arrived == Uint32(splits - 1)
                if last_split:
                    if lane == Uint32(0):
                        counter[0] = Uint32(0)
                cute.arch.sync_warp()
            if not last_split:
                pass
            elif group_channel < Uint32(gate_columns):
                logits = cute.recast_ptr(base + logits_offset, dtype=Float32)
                for first in cutlass.range(0, rows_per_warp, 8):
                    values = _front_tile_values(
                        acc, Uint32(first), part, split_rows, lane, splits
                    )
                    first_row = row_base + Uint32(first)
                    first_index = first_row * Uint32(gate_columns) + ch
                    for i in cutlass.range_constexpr(8):
                        row = first_row + Uint32(i)
                        if cutlass.const_expr(tokens % rows == 0) or row < Uint32(
                            tokens
                        ):
                            logits[first_index + Uint32(i * gate_columns)] = values[i]
            elif group_channel < Uint32(gate_columns + hidden):
                ch_in_x = ch - Uint32(gate_columns)
                for first in cutlass.range(0, rows_per_warp, 8):
                    values = _front_tile_values(
                        acc, Uint32(first), part, split_rows, lane, splits
                    )
                    first_row = row_base + Uint32(first)
                    first_x = first_row * Uint32(hidden) + ch_in_x
                    first_sf = first_row * Uint32(hidden // 32) + ch_in_x // Uint32(32)
                    for i in cutlass.range_constexpr(8):
                        row = first_row + Uint32(i)
                        if cutlass.const_expr(tokens % rows == 0) or row < Uint32(
                            tokens
                        ):
                            val = values[i]
                            bf = val.to(BFloat16).to(Float32)
                            amax = abs_f32(bf)
                            for step in cutlass.range_constexpr(5):
                                amax = fmax_f32(
                                    amax, cute.arch.shuffle_sync_bfly(amax, 16 >> step)
                                )
                            raw_sf = fmax_f32(amax, Float32(1e-10)) * Float32(
                                1.0 / 448.0
                            )
                            sf = (float_bits(raw_sf) + Uint32(0x7FFFFF)) >> Uint32(23)
                            fp8 = f32x2_to_e4m3x2_bits(
                                bf * ue8m0_fp8_inv(sf), Float32(0)
                            )
                            (base + x_offset)[first_x + Uint32(i * hidden)] = Uint8(fp8)
                            if lane == 0:
                                (base + sf_offset)[
                                    first_sf + Uint32(i * (hidden // 32))
                                ] = Uint8(sf)
            tcgen05_before_thread_sync()
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if warp == 2:
            tmem_free_2cta(tmem[0], Uint32(self.tmem_cols))

    @cute.jit
    def __call__(
        self,
        workspace: cute.Tensor,
        weight_map: cute.Tensor,
        input_map: cute.Tensor,
        fc1_map=None,
        fc1_input_map=None,
        fc1_sf=None,
        x_sf=None,
    ):
        self.kernel(
            workspace, weight_map, input_map, fc1_map, fc1_input_map, fc1_sf, x_sf
        ).launch(
            grid=(self.grid, 1, 1),
            block=(256, 1, 1),
            cluster=(2, 1, 1),
            min_blocks_per_mp=1,
        )
