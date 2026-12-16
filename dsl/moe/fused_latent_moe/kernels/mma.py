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

"""SM100 mixed-MMA tile geometry, descriptors and K128 issue sequence."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Uint16, Uint32, Uint64
from cutlass._mlir.dialects import arith
from cutlass.cutlass_dsl import T, dsl_user_op

from .ptx.emit import emit
from .ptx.tcgen05 import (
    mma_f16_2cta,
    mma_mxf8f6f4_2cta,
    mma_mxf8f6f4_k128_2cta,
    tcgen05_after_thread_sync,
    tcgen05_commit_2cta,
    utccp_sf_4x32_2cta,
)


@cute.jit
def blockscaled_instr_desc_hi(
    umma_n: Uint32,
    weight_format: Uint32,
    weight_sf_byte: Uint32,
    activation_sf_byte: Uint32,
) -> Uint32:
    """Encode a block-scaled MMA with weight A and FP8 activation B. Round valid_m up to
    16 for the instruction's N dimension."""
    return (
        Uint32((16 << 24) | (1 << 23))
        | ((umma_n >> 3) << 17)
        | (weight_format << 7)
        | (weight_sf_byte << 29)
        | (activation_sf_byte << 4)
    )


@cute.jit
def kmajor_smem_desc(
    smem_ptr: cute.Pointer,
    stride_bytes: Uint32,
    swizzle_128: cutlass.Constexpr,
    byte_offset: Uint32,
) -> Uint64:
    """SM100 descriptor for reference K-major 128B data or UTCCP SF tile."""
    address = Uint64(smem_ptr.toint()) + Uint64(byte_offset)
    return kmajor_smem_desc_from_start(Uint32(address >> 4), stride_bytes, swizzle_128)


@cute.jit
def kmajor_smem_desc_from_start(
    start_address_16b: Uint32, stride_bytes: Uint32, swizzle_128: cutlass.Constexpr
) -> Uint64:
    """Keep descriptor flags fixed and replace only the reference low address."""
    swizzle_bits = Uint64(2 << 61) if cutlass.const_expr(swizzle_128) else Uint64(0)
    return (
        Uint64(start_address_16b & Uint32(0x3FFF))
        | (Uint64(stride_bytes >> 4) << 32)
        | (Uint64(1) << 46)
        | swizzle_bits
    )


@dsl_user_op
def _select_sfb_id(
    is_shared: Uint32, shared_id: Uint32, routed_id: Uint32, *, loc=None, ip=None
) -> Uint32:
    """Pure reference ternary for the shared/routed SFB byte ID."""
    return Uint32(
        arith.select(
            (is_shared != Uint32(0)).ir_value(loc=loc, ip=ip),
            shared_id.ir_value(loc=loc, ip=ip),
            routed_id.ir_value(loc=loc, ip=ip),
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def issue_mixed_k128(
    weight_desc_start: Uint32,
    activation_desc_start: Uint32,
    weight_sf_smem: cute.Pointer,
    activation_sf_smem: cute.Pointer,
    stage_idx: Uint32,
    data_desc_hi: Uint64,
    sf_desc_hi: Uint64,
    accum_tmem: Uint32,
    weight_sf_tmem: Uint32,
    activation_sf_tmem: Uint32,
    stage_empty_bar: cute.Pointer,
    accum_full_bar: cute.Pointer,
    instr_desc_base: Uint32,
    k_block: Uint32,
    last_k_block: Uint32,
    is_shared: Uint32,
    sf_block_m: cutlass.Constexpr,
    shared_weight_gran_k: cutlass.Constexpr,
    has_shared: cutlass.Constexpr,
    reuse_descriptors: cutlass.Constexpr,
    shared_bf16: cutlass.Constexpr = False,
) -> None:
    """Issue the two-CTA MMA after the stage-full wait. Commit each consumed stage to
    stage-empty and the last to accumulator-full."""
    tcgen05_after_thread_sync()
    weight_start = weight_desc_start
    activation_start = activation_desc_start

    with cute.arch.elect_one():
        shared_task = False
        if cutlass.const_expr(has_shared and shared_bf16):
            shared_task = is_shared != Uint32(0)
        if shared_task:
            for k in cutlass.range_constexpr(4):
                weight_desc = data_desc_hi | Uint64(weight_start + Uint32(2 * k))
                activation_desc = data_desc_hi | Uint64(
                    activation_start + Uint32(2 * k)
                )
                accumulate = Uint32(1) if k > 0 else Uint32(k_block > Uint32(0))
                mma_f16_2cta(
                    weight_desc,
                    activation_desc,
                    accum_tmem,
                    accumulate,
                    instr_desc_base,
                )
        else:
            activation_sf_start = Uint32(
                (
                    Uint32((activation_sf_smem + stage_idx * sf_block_m).toint())
                    >> Uint32(4)
                )
            )
            activation_sf_desc = sf_desc_hi | Uint64(activation_sf_start)
            utccp_sf_4x32_2cta(activation_sf_desc, activation_sf_tmem)
            if cutlass.const_expr(sf_block_m > 128):
                activation_sf_desc = sf_desc_hi | Uint64(
                    activation_sf_start + Uint32(32)
                )
                utccp_sf_4x32_2cta(activation_sf_desc, activation_sf_tmem + Uint32(4))
            copy_weight_sf = True
            if cutlass.const_expr(has_shared and shared_weight_gran_k == 128):
                copy_weight_sf = is_shared == Uint32(0) or k_block % Uint32(
                    4
                ) == Uint32(0)
            if copy_weight_sf:
                weight_sf_start = Uint32(
                    (Uint32((weight_sf_smem + stage_idx * 128).toint()) >> Uint32(4))
                )
                weight_sf_desc = sf_desc_hi | Uint64(weight_sf_start)
                utccp_sf_4x32_2cta(weight_sf_desc, weight_sf_tmem)

            runtime_instr_descs = ()
            for k in cutlass.range_constexpr(4):
                weight_sf_id = Uint32(k)
                if cutlass.const_expr(has_shared and shared_weight_gran_k == 128):
                    weight_sf_id = _select_sfb_id(
                        is_shared, k_block % Uint32(4), Uint32(k)
                    )
                runtime_instr_desc = (
                    instr_desc_base | (weight_sf_id << Uint32(29)) | Uint32(16 * k)
                )
                runtime_instr_descs += (runtime_instr_desc,)
            if cutlass.const_expr(reuse_descriptors):
                weight_desc = data_desc_hi | Uint64(weight_start)
                activation_desc = data_desc_hi | Uint64(activation_start)
                first_accumulate = Uint32(1) if k_block > Uint32(0) else Uint32(0)
                mma_mxf8f6f4_k128_2cta(
                    weight_desc,
                    activation_desc,
                    accum_tmem,
                    first_accumulate,
                    runtime_instr_descs[0],
                    runtime_instr_descs[1],
                    runtime_instr_descs[2],
                    runtime_instr_descs[3],
                    weight_sf_tmem,
                    activation_sf_tmem,
                )
            else:
                for k in cutlass.range_constexpr(4):
                    weight_desc = data_desc_hi | Uint64(weight_start + Uint32(2 * k))
                    activation_desc = data_desc_hi | Uint64(
                        activation_start + Uint32(2 * k)
                    )
                    accumulate = (
                        Uint32(1)
                        if k > 0
                        else Uint32(1) if k_block > Uint32(0) else Uint32(0)
                    )
                    mma_mxf8f6f4_2cta(
                        weight_desc,
                        activation_desc,
                        accum_tmem,
                        accumulate,
                        runtime_instr_descs[k],
                        weight_sf_tmem,
                        activation_sf_tmem,
                    )
        tcgen05_commit_2cta(stage_empty_bar, Uint16(3))
        if last_k_block != Uint32(0):
            tcgen05_commit_2cta(accum_full_bar, Uint16(3))
    cute.arch.sync_warp()


@dsl_user_op
def select_weight_format(is_shared: Uint32, *, loc=None, ip=None) -> Uint32:
    """Keep the reference's shared/routed descriptor choice in one MMA path."""
    return Uint32(
        emit(
            T.i32(),
            [is_shared.ir_value(loc=loc, ip=ip)],
            "{ .reg .pred p; setp.ne.u32 p, $1, 0; selp.b32 $0, 0, 5, p; }",
            "=r,r",
            pure=True,
        )
    )


@cute.jit
def bf16_instr_desc_hi(umma_n: Uint32, umma_m: cutlass.Constexpr = 256) -> Uint32:
    """Encode swapped BF16 A/B operands with FP32 accumulation for 2CTA MMA."""
    return (
        (Uint32(umma_m // 16) << 24)
        | ((umma_n >> 3) << 17)
        | (Uint32(1) << 10)
        | (Uint32(1) << 7)
        | (Uint32(1) << 4)
    )
