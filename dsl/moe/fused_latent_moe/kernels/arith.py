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

"""Scalar conversions, quantization scales and warp reductions."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Uint16, Uint32
from cutlass.cutlass_dsl import T, dsl_user_op

from .ptx.emit import emit


@dsl_user_op
def float_bits(value: Float32, *, loc=None, ip=None) -> Uint32:
    bits = emit(
        T.i32(),
        [value.ir_value(loc=loc, ip=ip)],
        "mov.b32 $0, $1;",
        "=r,f",
        pure=True,
    )
    return Uint32(bits)


@dsl_user_op
def bits_float(bits: Uint32, *, loc=None, ip=None) -> Float32:
    value = emit(
        T.f32(),
        [bits.ir_value(loc=loc, ip=ip)],
        "mov.b32 $0, $1;",
        "=f,r",
        pure=True,
    )
    return Float32(value)


@dsl_user_op
def fast_rcp(value: Float32, *, loc=None, ip=None) -> Float32:
    reciprocal = emit(
        T.f32(),
        [value.ir_value(loc=loc, ip=ip)],
        "rcp.approx.ftz.f32 $0, $1;",
        "=f,f",
        pure=True,
    )
    return Float32(reciprocal)


@dsl_user_op
def abs_f32(value: Float32, *, loc=None, ip=None) -> Float32:
    absolute = emit(
        T.f32(),
        [value.ir_value(loc=loc, ip=ip)],
        "abs.f32 $0, $1;",
        "=f,f",
        pure=True,
    )
    return Float32(absolute)


@dsl_user_op
def f32_to_bf16_bits(value: Float32, *, loc=None, ip=None) -> Uint16:
    bits = emit(
        T.i16(),
        [value.ir_value(loc=loc, ip=ip)],
        "cvt.rn.bf16.f32 $0, $1;",
        "=h,f",
        pure=True,
    )
    return Uint16(bits)


@dsl_user_op
def f32x2_to_bf16x2_bits(low: Float32, high: Float32, *, loc=None, ip=None) -> Uint32:
    """Reference ``__float22bfloat162_rn``: low/high FP32 to BF16x2."""
    bits = emit(
        T.i32(),
        [high.ir_value(loc=loc, ip=ip), low.ir_value(loc=loc, ip=ip)],
        "cvt.rn.bf16x2.f32 $0, $1, $2;",
        "=r,f,f",
        pure=True,
    )
    return Uint32(bits)


@dsl_user_op
def bf16x2_min(a: Uint32, b: Uint32, *, loc=None, ip=None) -> Uint32:
    value = emit(
        T.i32(),
        [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
        "min.bf16x2 $0, $1, $2;",
        "=r,r,r",
        pure=True,
    )
    return Uint32(value)


@dsl_user_op
def bf16x2_max(a: Uint32, b: Uint32, *, loc=None, ip=None) -> Uint32:
    value = emit(
        T.i32(),
        [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
        "max.bf16x2 $0, $1, $2;",
        "=r,r,r",
        pure=True,
    )
    return Uint32(value)


@dsl_user_op
def f32x2_to_e4m3x2_bits(low: Float32, high: Float32, *, loc=None, ip=None) -> Uint16:
    """CUDA FP8x2 constructor: low byte from `low`, high from `high`."""
    pair = emit(
        T.i16(),
        [low.ir_value(loc=loc, ip=ip), high.ir_value(loc=loc, ip=ip)],
        "{ cvt.rn.satfinite.e4m3x2.f32 $0, $2, $1; }",
        "=h,f,f",
        pure=True,
    )
    return Uint16(pair)


@dsl_user_op
def fast_exp_neg_f32(sigmoid_arg: Float32, *, loc=None, ip=None) -> Float32:
    """Evaluate the fast negative-gate exponential for the W1 epilogue."""
    result = emit(
        T.f32(),
        [sigmoid_arg.ir_value(loc=loc, ip=ip)],
        "{ .reg .f32 exponent; "
        "mul.f32 exponent, $1, 0fBFB8AA3B; "
        "ex2.approx.f32 $0, exponent; }",
        "=f,f",
        pure=True,
    )
    return Float32(result)


@dsl_user_op
def bf16x2_high_f32_bits(packed: Uint32, *, loc=None, ip=None) -> Uint32:
    """Place the high BF16 lane in FP32 bits with one byte permutation."""
    bits = emit(
        T.i32(),
        [packed.ir_value(loc=loc, ip=ip)],
        "prmt.b32 $0, $1, 0, 0x3254;",
        "=r,r",
        pure=True,
    )
    return Uint32(bits)


@cute.jit
def ue8m0_fp8_scale_exp(amax: Float32) -> Uint32:
    """Compute the UE8M0 scale exponent for FP8 E4M3 quantization."""
    bits = float_bits(amax)
    rounded_exp = (bits + Uint32(0x1FFFFF)) >> 23
    rounded_exp = rounded_exp if rounded_exp > Uint32(113) else Uint32(113)
    return rounded_exp - Uint32(8)


@cute.jit
def ue8m0_fp8_inv(sf_exp: Uint32) -> Float32:
    inverse_exponent = Uint32(254) - sf_exp
    return bits_float(inverse_exponent << 23)


@dsl_user_op
def fmax_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    result = emit(
        T.f32(),
        [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
        "max.f32 $0, $1, $2;",
        "=f,f,f",
        pure=True,
    )
    return Float32(result)


@cute.jit
def warp_group4_max(value: Float32) -> Float32:
    for shift in cutlass.range_constexpr(3):
        peer_value = cute.arch.shuffle_sync_bfly(value, 4 << shift)
        value = fmax_f32(value, peer_value)
    return value


@cute.jit
def warp_inclusive_sum(value: Uint32, lane: Uint32) -> Uint32:
    """Full-warp inclusive sum for one expert-count wave."""
    for shift in cutlass.range_constexpr(5):
        offset = 1 << shift
        neighbor = cute.arch.shuffle_sync_up(value, offset, mask_and_clamp=0)
        if Uint32(offset) <= lane:
            value += neighbor
    return value


@dsl_user_op
def fma_rn(a: Float32, b: Float32, c: Float32, *, loc=None, ip=None) -> Float32:
    """Evaluate a single FP32 fused multiply-add with round-to-nearest."""
    return Float32(
        emit(
            T.f32(),
            [x.ir_value(loc=loc, ip=ip) for x in (a, b, c)],
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            pure=True,
        )
    )


@dsl_user_op
def tanh_approx(a: Float32, *, loc=None, ip=None) -> Float32:
    """Evaluate the native FP32 approximate hyperbolic tangent instruction."""
    return Float32(
        emit(
            T.f32(),
            [a.ir_value(loc=loc, ip=ip)],
            "tanh.approx.f32 $0, $1;",
            "=f,f",
            pure=True,
        )
    )
