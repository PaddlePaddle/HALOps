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

"""Typed PTX loads, stores and atomic operations with explicit scopes."""

from __future__ import annotations

import cutlass.cute as cute
from cutlass import Int32, Uint32, Uint64
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from .emit import emit

EVICT_NORMAL = 0x1000000000000000
EVICT_FIRST = 0x12F0000000000000
EVICT_LAST = 0x14F0000000000000


def _load(ptr, result_type, opcode, registers, loc, ip):
    address = ptr.toint(loc=loc, ip=ip).ir_value()
    return emit(
        result_type,
        [address],
        f"{opcode} $0, [$1];",
        registers,
        loc=loc,
        ip=ip,
    )


def _update(ptr, value, result_type, instruction, registers, loc, ip):
    operands = [ptr.toint(loc=loc, ip=ip).ir_value(), value.ir_value(loc=loc, ip=ip)]
    return emit(
        result_type,
        operands,
        instruction,
        registers,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_volatile_u32(ptr: cute.Pointer, *, loc=None, ip=None) -> Uint32:
    return Uint32(_load(ptr, T.i32(), "ld.volatile.global.b32", "=r,l", loc, ip))


@dsl_user_op
def ld_volatile_u64(ptr: cute.Pointer, *, loc=None, ip=None) -> Uint64:
    return Uint64(_load(ptr, T.i64(), "ld.volatile.global.b64", "=l,l", loc, ip))


@dsl_user_op
def ld_global_u64(ptr: cute.Pointer, *, loc=None, ip=None) -> Uint64:
    """Ordinary 64-bit load for source counts after the rank rendezvous."""
    return Uint64(_load(ptr, T.i64(), "ld.global.u64", "=l,l", loc, ip))


@dsl_user_op
def ld_peer_param_u64(ptr: cute.Pointer, *, loc=None, ip=None) -> Uint64:
    """Read one field of the by-value SymBuffer kernel parameter."""
    address = ptr.toint(loc=loc, ip=ip).ir_value()
    value = emit(
        T.i64(),
        [address],
        "{ .reg .b64 p; cvta.to.param::entry.u64 p, $1; ld.param.u64 $0, [p]; }",
        "=l,l",
        loc=loc,
        ip=ip,
    )
    return Uint64(value)


@dsl_user_op
def ld_acquire_gpu_u32(ptr: cute.Pointer, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _load(ptr, T.i32(), "ld.acquire.gpu.global.u32", "=r,l,~{memory}", loc, ip)
    )


@dsl_user_op
def ld_acquire_gpu_u64(ptr: cute.Pointer, *, loc=None, ip=None) -> Uint64:
    return Uint64(
        _load(ptr, T.i64(), "ld.acquire.gpu.global.u64", "=l,l,~{memory}", loc, ip)
    )


@dsl_user_op
def st_release_gpu_u64(ptr: cute.Pointer, value: Uint64, *, loc=None, ip=None) -> None:
    _update(
        ptr,
        value,
        None,
        "st.release.gpu.global.u64 [$0], $1;",
        "l,l,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def ld_acquire_sys_u64(ptr: cute.Pointer, *, loc=None, ip=None) -> Uint64:
    return Uint64(
        _load(ptr, T.i64(), "ld.acquire.sys.global.u64", "=l,l,~{memory}", loc, ip)
    )


@dsl_user_op
def red_release_gpu_add_u32(
    ptr: cute.Pointer, value: Uint32, *, loc=None, ip=None
) -> None:
    _update(
        ptr, value, None, "red.release.gpu.global.add.u32 [$0], $1;", "l,r", loc, ip
    )


@dsl_user_op
def red_gpu_add_u32(ptr: cute.Pointer, value: Uint32, *, loc=None, ip=None) -> None:
    _update(ptr, value, None, "red.gpu.global.add.u32 [$0], $1;", "l,r", loc, ip)


@dsl_user_op
def red_release_gpu_xor_u64(
    ptr: cute.Pointer, value: Uint64, *, loc=None, ip=None
) -> None:
    _update(
        ptr,
        value,
        None,
        "red.release.gpu.global.xor.b64 [$0], $1;",
        "l,l,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def atom_add_u32(ptr: cute.Pointer, value: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _update(
            ptr, value, T.i32(), "atom.global.add.u32 $0, [$1], $2;", "=r,l,r", loc, ip
        )
    )


@dsl_user_op
def atom_add_u64(ptr: cute.Pointer, value: Uint64, *, loc=None, ip=None) -> Uint64:
    return Uint64(
        _update(
            ptr, value, T.i64(), "atom.global.add.u64 $0, [$1], $2;", "=l,l,l", loc, ip
        )
    )


@dsl_user_op
def atom_sys_add_u64(ptr: cute.Pointer, value: Uint64, *, loc=None, ip=None) -> Uint64:
    return Uint64(
        _update(
            ptr,
            value,
            T.i64(),
            "atom.relaxed.sys.global.add.u64 $0, [$1], $2;",
            "=l,l,l,~{memory}",
            loc,
            ip,
        )
    )


@dsl_user_op
def atom_release_gpu_add_u32(
    ptr: cute.Pointer, value: Uint32, *, loc=None, ip=None
) -> Uint32:
    return Uint32(
        _update(
            ptr,
            value,
            T.i32(),
            "atom.release.gpu.global.add.u32 $0, [$1], $2;",
            "=r,l,r,~{memory}",
            loc,
            ip,
        )
    )


@dsl_user_op
def atom_shared_add_u32(
    ptr: cute.Pointer, value: Uint32, *, loc=None, ip=None
) -> Uint32:
    return Uint32(
        _update(
            ptr, value, T.i32(), "atom.shared.add.u32 $0, [$1], $2;", "=r,r,r", loc, ip
        )
    )


@dsl_user_op
def st_release_sys_u64(ptr: cute.Pointer, value: Uint64, *, loc=None, ip=None) -> None:
    _update(
        ptr,
        value,
        None,
        "st.release.sys.global.u64 [$0], $1;",
        "l,l,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def st_global_u64(ptr: cute.Pointer, value: Uint64, *, loc=None, ip=None) -> None:
    _update(ptr, value, None, "st.global.u64 [$0], $1;", "l,l", loc, ip)


@dsl_user_op
def ld_shared_u32x4(
    src_smem: cute.Pointer, *, loc=None, ip=None
) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    """Read one 16-byte BF16 peer-store vector from the swizzled L2 tile."""
    values = emit(
        ir.Type.parse("!llvm.struct<(i32,i32,i32,i32)>"),
        [src_smem.toint(loc=loc, ip=ip).ir_value()],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), values, [i])) for i in range(4))


@dsl_user_op
def st_global_u32x4(
    dst_gmem: cute.Pointer,
    value_0: Uint32,
    value_1: Uint32,
    value_2: Uint32,
    value_3: Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Store 16 bytes of BF16 to an aligned peer slot. The caller publishes the writes."""
    emit(
        None,
        [
            dst_gmem.toint(loc=loc, ip=ip).ir_value(),
            value_0.ir_value(loc=loc, ip=ip),
            value_1.ir_value(loc=loc, ip=ip),
            value_2.ir_value(loc=loc, ip=ip),
            value_3.ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
    )


@dsl_user_op
def ld_global_u32x4(
    src: cute.Pointer, *, loc=None, ip=None
) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    """Read one aligned 16-byte source scale-factor vector."""
    words = emit(
        ir.Type.parse("!llvm.struct<(i32,i32,i32,i32)>"),
        [src.toint(loc=loc, ip=ip).ir_value()],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), words, [i])) for i in range(4))


@dsl_user_op
def ld_global_u32x3(
    src: cute.Pointer, *, loc=None, ip=None
) -> tuple[Uint32, Uint32, Uint32]:
    """Read one valid row's source metadata before W2 shared stores."""
    values = emit(
        ir.Type.parse("!llvm.struct<(i32,i32,i32)>"),
        [src.toint(loc=loc, ip=ip).ir_value()],
        "ld.global.u32 $0, [$3]; ld.global.u32 $1, [$3+4]; ld.global.u32 $2, [$3+8];",
        "=r,=r,=r,l,~{memory}",
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), values, [i])) for i in range(3))


@dsl_user_op
def stmatrix_fp8x4_trans_late(
    base_smem: cute.Pointer,
    byte_offset: Uint32,
    packed_fp8x4: Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Form the swizzled W1 address in the STSM block so the temporary stays local."""
    emit(
        None,
        [
            base_smem.toint(loc=loc, ip=ip).ir_value(),
            byte_offset.ir_value(loc=loc, ip=ip),
            packed_fp8x4.ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b32 addr; add.u32 addr, $0, $1; "
        "stmatrix.sync.aligned.m16n8.x1.trans.shared.b8 [addr], {$2}; }",
        "r,r,r",
    )


@dsl_user_op
def stmatrix_bf16x8_trans(
    dst_smem: cute.Pointer,
    packed_bf16x2_0: Uint32,
    packed_bf16x2_1: Uint32,
    packed_bf16x2_2: Uint32,
    packed_bf16x2_3: Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Store four packed BF16 pairs per lane using the caller's register-to-output
    mapping."""
    emit(
        None,
        [
            dst_smem.toint(loc=loc, ip=ip).ir_value(),
            packed_bf16x2_0.ir_value(loc=loc, ip=ip),
            packed_bf16x2_1.ir_value(loc=loc, ip=ip),
            packed_bf16x2_2.ir_value(loc=loc, ip=ip),
            packed_bf16x2_3.ir_value(loc=loc, ip=ip),
        ],
        "stmatrix.sync.aligned.x4.m8n8.shared.b16.trans [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
    )


@dsl_user_op
def mapa_shared(ptr: cute.Pointer, peer_cta: Int32, *, loc=None, ip=None) -> Int32:
    address = ptr.toint(loc=loc, ip=ip).ir_value()
    mapped = emit(
        T.i32(),
        [address, peer_cta.ir_value(loc=loc, ip=ip)],
        "mapa.shared::cluster.u32 $0, $1, $2;",
        "=r,r,r",
        pure=True,
    )
    return Int32(mapped)


@dsl_user_op
def st_async_cluster_u32x4(
    task_ptr: cute.Pointer,
    mbar_ptr: cute.Pointer,
    peer_cta: Int32,
    word_offset: Int32,
    a: Uint32,
    b: Uint32,
    c: Uint32,
    d: Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    task_address = mapa_shared(task_ptr + word_offset, peer_cta, loc=loc, ip=ip)
    mbar_address = mapa_shared(mbar_ptr, peer_cta, loc=loc, ip=ip)
    emit(
        None,
        [
            task_address.ir_value(loc=loc, ip=ip),
            a.ir_value(loc=loc, ip=ip),
            b.ir_value(loc=loc, ip=ip),
            c.ir_value(loc=loc, ip=ip),
            d.ir_value(loc=loc, ip=ip),
            mbar_address.ir_value(loc=loc, ip=ip),
        ],
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.u32.v4 "
        "[$0], {$1, $2, $3, $4}, [$5];",
        "r,r,r,r,r,r",
    )


@dsl_user_op
def bulk_zero_shared(
    dst_smem: cute.Pointer, num_bytes: Uint32, *, loc=None, ip=None
) -> None:
    """Zero an eight-byte-aligned shared-memory region from one issuer."""
    emit(
        None,
        [
            Uint64(dst_smem.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip),
            Uint64(num_bytes).ir_value(loc=loc, ip=ip),
        ],
        "st.bulk.weak.shared::cta [$0], $1, 0;",
        "l,l,~{memory}",
    )


@dsl_user_op
def atom_acq_rel_add_u32(ptr: cute.Pointer, value: Uint32, *, loc=None, ip=None):
    result = emit(
        T.i32(),
        [ptr.toint().ir_value(), value.ir_value()],
        "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;",
        "=r,l,r,~{memory}",
    )
    return Uint32(result)


@dsl_user_op
def stmatrix_bf16x4_trans(
    dst_smem: cute.Pointer, packed0: Uint32, packed1: Uint32, *, loc=None, ip=None
) -> None:
    """Collective transpose store of two packed BF16 register pairs."""
    emit(
        None,
        [
            dst_smem.toint(loc=loc, ip=ip).ir_value(),
            packed0.ir_value(loc=loc, ip=ip),
            packed1.ir_value(loc=loc, ip=ip),
        ],
        "stmatrix.sync.aligned.x2.m8n8.shared.b16.trans [$0], {$1, $2};",
        "r,r,r",
    )
