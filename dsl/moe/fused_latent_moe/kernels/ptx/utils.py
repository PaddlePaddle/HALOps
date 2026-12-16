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

"""Scalar PTX utilities, warp election and thread-group controls."""

from __future__ import annotations

import cutlass
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.cutlass_dsl import T, dsl_user_op

from .emit import emit


@dsl_user_op
def elect_one_sync(*, loc=None, ip=None) -> cutlass.Boolean:
    """Select one issuer with all threads of the active warp participating."""
    return cutlass.Boolean(nvvm.elect_sync(loc=loc, ip=ip))


@dsl_user_op
def read_clock64(*, loc=None, ip=None) -> cutlass.Uint64:
    """Read the per-SM cycle counter used by the reference wait deadlines."""
    return cutlass.Uint64(nvvm.read_ptx_sreg_clock64(T.i64(), loc=loc, ip=ip))


@dsl_user_op
def device_trap(*, loc=None, ip=None) -> None:
    """A timed-out barrier must fail the kernel, never resume as success."""
    emit(
        None,
        [],
        "trap;",
        "",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def sync_aligned(
    num_threads: cutlass.Constexpr, barrier_idx, *, loc=None, ip=None
) -> None:
    """Synchronize an aligned thread group with a static or runtime barrier ID."""
    if isinstance(barrier_idx, int):
        emit(
            None,
            [],
            f"bar.sync {barrier_idx}, {num_threads};",
            "",
        )
    else:
        emit(
            None,
            [barrier_idx.ir_value(loc=loc, ip=ip)],
            f"bar.sync $0, {num_threads};",
            "r",
        )


@dsl_user_op
def assume_u32_lt(
    value: cutlass.Uint32, bound: cutlass.Uint32, *, loc=None, ip=None
) -> None:
    """CuTe translation of the reference's unsigned __builtin_assume."""
    llvm.intr_assume(
        llvm.icmp(
            llvm.ICmpPredicate.ult,
            value.ir_value(loc=loc, ip=ip),
            bound.ir_value(loc=loc, ip=ip),
            loc=loc,
            ip=ip,
        ),
        [],
        [],
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def warp_first_set_bit(mask: cutlass.Uint32, *, loc=None, ip=None) -> cutlass.Uint32:
    """Unsigned __ffs(mask)-1, including UINT_MAX for an empty mask."""
    lane = emit(
        T.i32(),
        [mask.ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 reversed; .reg .b32 first; "
        "brev.b32 reversed, $1; "
        "bfind.shiftamt.u32 first, reversed; "
        "mov.b32 $0, first; }",
        "=r,r",
        pure=True,
    )
    return cutlass.Uint32(lane)


@dsl_user_op
def warp_nth_set_bit(
    mask: cutlass.Uint32, one_based_offset: cutlass.Uint32, *, loc=None, ip=None
) -> cutlass.Uint32:
    """PTX fns.b32, matching reference __fns(mask, 0, offset)."""
    lane = emit(
        T.i32(),
        [mask.ir_value(loc=loc, ip=ip), one_based_offset.ir_value(loc=loc, ip=ip)],
        "fns.b32 $0, $1, 0, $2;",
        "=r,r,r",
        pure=True,
    )
    return cutlass.Uint32(lane)


@dsl_user_op
def undefined_u32(*, loc=None, ip=None) -> cutlass.Uint32:
    return cutlass.Uint32(llvm.mlir_undef(T.i32(), loc=loc, ip=ip))


@dsl_user_op
def fence_acq_rel_sys(*, loc=None, ip=None):
    emit(
        None,
        [],
        "fence.acq_rel.sys;",
        "~{memory}",
    )
