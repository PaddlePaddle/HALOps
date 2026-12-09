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

"""Checked host contract for the complete fused latent MoE worker graph."""
from __future__ import annotations

from ctypes import c_float
from dataclasses import dataclass
from math import inf, isfinite
from typing import TYPE_CHECKING
import torch
from .heuristics import get_block_m_for_fused_latent_moe

if TYPE_CHECKING:
    from .api_buffer import FusedLatentMoeSymmBuffer


@dataclass(frozen=True)
class FusedLatentMoeCallConfig:
    """Kernel specialization parameters for one call, including scalars rounded to FP32."""

    tokens: int
    block_m: int
    hidden: int
    intermediate: int
    local_experts: int
    shared_experts: int
    shared_hidden: int
    shared_intermediate: int
    clamp: float
    beta: float
    linear_beta: float | None
    fast_math: bool
    routed_scale: float
    norm_eps: float


def _check_weight(w, shape, dtype, name):
    if (
        not isinstance(w, torch.Tensor)
        or w.dtype != dtype
        or not w.is_cuda
        or tuple(w.shape) != shape
        or not w.is_contiguous()
        or w.data_ptr() % 16
    ):
        raise ValueError(f"{name} requires aligned contiguous CUDA {dtype} {shape}")


def _overlaps(a, b):
    return (
        a.numel()
        and b.numel()
        and a.data_ptr() < b.data_ptr() + b.nbytes
        and b.data_ptr() < a.data_ptr() + a.nbytes
    )


def _sf_overlaps(sf, dst):
    """Intersect MN-major scale rows with a contiguous destination, skipping column padding."""
    if not dst.numel():
        return False
    start = dst.data_ptr() - sf.data_ptr()
    stop = start + dst.nbytes
    pitch = sf.stride(-1) * sf.element_size()
    row_bytes = sf.size(-2) * sf.element_size()
    # 3-D scales carry an expert axis ahead of the MN-major (rows, words) pair.
    columns = sf.size(0) * sf.size(-1) if sf.dim() == 3 else sf.size(-1)
    # First column whose last byte is at or after the destination start.
    column = max(0, (start - row_bytes) // pitch + 1)
    return column < columns and column * pitch < stop


def _check_scalar_u32(value, name):
    """The kernel reads this counter as a single int32, so a slice of a larger buffer is
    valid."""
    if (
        not isinstance(value, torch.Tensor)
        or value.dtype != torch.int32
        or value.numel() != 1
        or not value.is_cuda
    ):
        raise ValueError(f"{name} requires a CUDA torch.int32 scalar")


def _check_sf(sf, shape, name):
    if (
        not isinstance(sf, torch.Tensor)
        or sf.dtype != torch.int32
        or tuple(sf.shape) != shape
        or not sf.is_cuda
        or sf.stride(-2) != 1
        or sf.stride(-1) < shape[-2]
        or sf.stride(-1) % 4
        or sf.data_ptr() % 16
        or (sf.dim() == 3 and sf.stride(0) != sf.stride(-1) * shape[-1])
    ):
        raise ValueError(
            f"{name} requires aligned MN-major packed int32 scales {shape}"
        )


def _positive_f32(value, name):
    """Round a scalar kernel argument to FP32 and require it positive and finite."""
    value = c_float(float(value)).value
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return value


def _is_pair(value) -> bool:
    return isinstance(value, (tuple, list)) and len(value) == 2


def _check_operands(
    out,
    sym_buffer,
    *,
    l1_weights,
    l2_weights,
    shared_l1_weights,
    shared_l2_weights,
    shared_l1_quant,
    hidden_states,
    front_weight,
    router_bias,
    norm_weight,
    up_proj_weight,
    prefix_sum,
    valid_token_count,
    routed_expert_scale,
    fc1_quant,
    up_proj_weight_sf,
) -> None:
    """Validate tensor shapes, types, devices and storage overlap for one call."""
    if sym_buffer.buffer is None or sym_buffer.handle is None:
        raise ValueError("fused latent MoE symmetric buffer has been destroyed")
    if not isinstance(out, torch.Tensor) or out.ndim != 2:
        raise ValueError("final output requires BF16 [T,H_shared]")
    t = out.shape[0]
    if t > sym_buffer.num_max_tokens_per_rank:
        raise ValueError("tokens exceed symmetric capacity")
    experts = sym_buffer.num_experts
    if experts % 32:
        raise ValueError(
            "the fused latent MoE gate width must align to the K32 epilogue groups"
        )

    # Tuple-shaped arguments, before anything indexes them.
    if not (_is_pair(l1_weights) and _is_pair(l2_weights)):
        raise ValueError("routed weights must be transformed (FP4 payload, SF) pairs")
    # MXFP8 shared weights are (payload, scale) pairs; BF16 ones are tensors.
    shared_mxfp8 = isinstance(shared_l1_weights, (tuple, list))
    if shared_mxfp8 and not (
        _is_pair(shared_l1_weights) and _is_pair(shared_l2_weights)
    ):
        raise ValueError("MXFP8 shared weights need (payload, scale) pairs")
    if shared_mxfp8 != (shared_l1_quant is not None):
        raise ValueError("MXFP8 shared weights need shared_l1_quant and vice versa")
    if shared_l1_quant is not None and not _is_pair(shared_l1_quant):
        raise ValueError("shared_l1_quant requires (hidden states, scales)")
    if fc1_quant is not None and not (
        isinstance(fc1_quant, (tuple, list)) and len(fc1_quant) == 4
    ):
        raise ValueError("fc1_quant requires (weight, weight_sf, x, x_sf)")

    h, i = sym_buffer.hidden, sym_buffer.intermediate_hidden
    hs, si = sym_buffer.shared_hidden, sym_buffer.shared_intermediate_hidden
    e = experts // sym_buffer.group.size()
    gate_rows = sym_buffer.router_splits * experts
    bf16, fp32, fp8, i32 = (
        torch.bfloat16,
        torch.float32,
        torch.float8_e4m3fn,
        torch.int32,
    )

    # With MXFP8 down projection, front_weight holds only the gate rows.
    inputs = [(hidden_states, (t, hs), bf16, "hidden states")]
    if fc1_quant is not None:
        fc1_w, fc1_w_sf, fc1_x, fc1_x_sf = fc1_quant
        inputs += [
            (front_weight, (gate_rows, hs), bf16, "gate"),
            (fc1_w, (h, hs), fp8, "MXFP8 down projection"),
            (fc1_w_sf, (h, hs // 128), i32, "down projection scales"),
            (fc1_x, (t, hs), fp8, "MXFP8 hidden states"),
            (fc1_x_sf, (t, hs // 128), i32, "hidden state scales"),
        ]
    else:
        inputs.append(
            (front_weight, (gate_rows + h, hs), bf16, "gate and down-projection")
        )
    inputs += [
        (router_bias, (experts,), fp32, "router correction bias"),
        (norm_weight, (h,), bf16, "routed RMSNorm weight"),
    ]
    if up_proj_weight_sf is not None:
        inputs += [
            (up_proj_weight, (hs, h), fp8, "MXFP8 routed up projection"),
            (up_proj_weight_sf, (hs, h // 128), i32, "up projection scales"),
        ]
    else:
        inputs.append((up_proj_weight, (hs, h), bf16, "routed up projection"))
    inputs += [
        operand
        for operand in (
            (routed_expert_scale, (experts,), fp32, "per-expert route scale"),
            (prefix_sum, (t, hs), bf16, "prefix sum"),
        )
        if operand[0] is not None
    ]
    shared_x = (
        [(shared_l1_quant[0], (t, hs), fp8, "shared MXFP8 hidden states")]
        if shared_mxfp8
        else []
    )

    # Expert weights in their transformed slice-major layouts, and their
    # MN-major packed scales as (tensor, shape, name).
    weights = [
        (
            l1_weights[0],
            (e, i // 128, h // 128, 256, 64),
            torch.int8,
            "routed W1 slice-major payload",
        ),
        (
            l2_weights[0],
            (e, h // 256, i // 128, 256, 64),
            torch.int8,
            "routed W2 slice-major payload",
        ),
    ]
    scales = [
        (l1_weights[1], (e, 2 * i, h // 128), "routed W1 SF"),
        (l2_weights[1], (e, h, i // 128), "routed W2 SF"),
    ]
    if shared_mxfp8:
        weights += [
            (
                shared_l1_weights[0],
                (si // 128, hs // 128, 256, 128),
                fp8,
                "shared W1 slice-major MXFP8 payload",
            ),
            (
                shared_l2_weights[0],
                (hs // 256, si // 128, 256, 128),
                fp8,
                "shared W2 slice-major MXFP8 payload",
            ),
        ]
        scales += [
            (shared_l1_weights[1], (2 * si, hs // 128), "shared W1 MXFP8 scales"),
            (shared_l2_weights[1], (hs, si // 128), "shared W2 MXFP8 scales"),
        ]
    else:
        weights += [
            (
                shared_l1_weights,
                (si // 128, hs // 64, 256, 64),
                bf16,
                "shared W1 slice-major payload",
            ),
            (
                shared_l2_weights,
                (hs // 256, si // 64, 256, 64),
                bf16,
                "shared W2 slice-major payload",
            ),
        ]

    for tensor, shape, dtype, name in [
        (out, (t, hs), bf16, "final output"),
        *inputs,
        *weights,
        *shared_x,
    ]:
        _check_weight(tensor, shape, dtype, name)
    for sf, shape, name in scales:
        _check_sf(sf, shape, name)
    if valid_token_count is not None:
        _check_scalar_u32(valid_token_count, "valid token count")
    shared_x_sf = shared_l1_quant[1] if shared_mxfp8 else None
    if shared_x_sf is not None and (
        not isinstance(shared_x_sf, torch.Tensor)
        or shared_x_sf.dtype != i32
        or shared_x_sf.shape[0] < t
        or shared_x_sf.stride(0) != 1
        or not shared_x_sf.is_cuda
    ):
        raise ValueError("shared scales require token-fastest int32 [T, H/128]")

    # The kernels write out and the workspace. Front and projection inputs
    # must be on their device and alias neither.
    workspace = sym_buffer.buffer
    if out.device != workspace.device or _overlaps(out, workspace):
        raise ValueError(
            "final output must be on the workspace device and disjoint from it"
        )
    read_only = [tensor for tensor, *_ in inputs]
    if valid_token_count is not None:
        read_only.append(valid_token_count)
    if any(
        tensor.device != workspace.device
        or _overlaps(tensor, out)
        or _overlaps(tensor, workspace)
        for tensor in read_only
    ):
        raise ValueError(
            "fused latent MoE inputs must be on the workspace device and disjoint from writes"
        )
    # Expert weights: same device, which must be current, and disjoint from
    # both writes. Scales are MN-major with padded columns, so only their rows count.
    expert = [
        *(w for w, *_ in weights),
        *(sf for sf, *_ in scales),
        *(x for x, *_ in shared_x),
        *([shared_x_sf] if shared_x_sf is not None else []),
    ]
    if (
        any(tensor.device != workspace.device for tensor in expert)
        or torch.cuda.current_device() != workspace.device.index
    ):
        raise ValueError("all tensors must use the workspace and current CUDA device")
    if any(_overlaps(w, dst) for w, *_ in weights for dst in (out, workspace)) or any(
        _sf_overlaps(sf, dst) for sf, *_ in scales for dst in (out, workspace)
    ):
        raise ValueError("expert weights must be disjoint from output and workspace")
    if shared_x_sf is not None and _sf_overlaps(shared_x_sf, workspace):
        raise ValueError("shared scales must be disjoint from the workspace")


def _make_call_config(
    sym_buffer,
    tokens: int,
    shared_mxfp8: bool,
    *,
    recipe,
    activation,
    activation_clamp,
    activation_beta,
    activation_linear_beta,
    routed_scaling_factor,
    norm_eps,
    fast_math,
) -> FusedLatentMoeCallConfig:
    """Check and round the scalar arguments, then pick the routed M tile."""
    if activation != "situ":
        raise ValueError("fused latent MoE requires activation='situ'")
    if recipe != (1, 1, 32):
        raise ValueError("fused latent MoE requires recipe (1, 1, 32)")
    clamp = c_float(inf if activation_clamp is None else float(activation_clamp)).value
    beta = c_float(float(activation_beta)).value
    linear = (
        None
        if activation_linear_beta is None
        else c_float(float(activation_linear_beta)).value
    )
    if not (
        clamp >= 0
        and isfinite(beta)
        and beta > 0
        and (linear is None or (isfinite(linear) and linear > 0))
    ):
        raise ValueError(
            "clamp must be nonnegative; supplied betas finite and positive"
        )
    routed_scale = _positive_f32(routed_scaling_factor, "routed scaling factor")
    norm_eps = _positive_f32(norm_eps, "norm_eps")
    num_ranks = sym_buffer.group.size()
    block_m = get_block_m_for_fused_latent_moe(
        num_ranks,
        sym_buffer.num_experts,
        sym_buffer.num_max_tokens_per_rank,
        tokens,
        sym_buffer.num_topk,
        shared_mxfp8=shared_mxfp8,
    )
    return FusedLatentMoeCallConfig(
        tokens=tokens,
        block_m=block_m,
        hidden=sym_buffer.hidden,
        intermediate=sym_buffer.intermediate_hidden,
        local_experts=sym_buffer.num_experts // num_ranks,
        shared_experts=sym_buffer.num_shared_experts,
        shared_hidden=sym_buffer.shared_hidden,
        shared_intermediate=sym_buffer.shared_intermediate_hidden,
        clamp=clamp,
        beta=beta,
        linear_beta=linear,
        fast_math=bool(fast_math),
        routed_scale=routed_scale,
        norm_eps=norm_eps,
    )


def fp8_fp4_fused_latent_moe(
    out,
    l1_weights,
    l2_weights,
    sym_buffer: FusedLatentMoeSymmBuffer,
    *,
    hidden_states,
    front_weight,
    router_bias,
    shared_l1_weights,
    shared_l2_weights,
    norm_weight,
    up_proj_weight,
    prefix_sum=None,
    norm_eps=1e-6,
    routed_scaling_factor=1.0,
    route_renormalize=True,
    valid_token_count=None,
    routed_expert_scale=None,
    fc1_quant=None,
    up_proj_weight_sf=None,
    shared_l1_quant=None,
    recipe=(1, 1, 32),
    activation: str = "situ",
    activation_clamp=None,
    activation_beta=4.0,
    activation_linear_beta=25.0,
    fast_math=True,
):
    """Write the BF16 expert sum for live rows. Serialize workspace calls and replays."""
    _check_operands(
        out,
        sym_buffer,
        l1_weights=l1_weights,
        l2_weights=l2_weights,
        shared_l1_weights=shared_l1_weights,
        shared_l2_weights=shared_l2_weights,
        shared_l1_quant=shared_l1_quant,
        hidden_states=hidden_states,
        front_weight=front_weight,
        router_bias=router_bias,
        norm_weight=norm_weight,
        up_proj_weight=up_proj_weight,
        prefix_sum=prefix_sum,
        valid_token_count=valid_token_count,
        routed_expert_scale=routed_expert_scale,
        fc1_quant=fc1_quant,
        up_proj_weight_sf=up_proj_weight_sf,
    )
    config = _make_call_config(
        sym_buffer,
        out.shape[0],
        shared_l1_quant is not None,
        recipe=recipe,
        activation=activation,
        activation_clamp=activation_clamp,
        activation_beta=activation_beta,
        activation_linear_beta=activation_linear_beta,
        routed_scaling_factor=routed_scaling_factor,
        norm_eps=norm_eps,
        fast_math=fast_math,
    )

    t = config.tokens
    if fc1_quant is not None:
        fc1_quant = tuple(fc1_quant)
    routed = sym_buffer.routed_latent[:t]
    shared = sym_buffer.shared_output[:t]
    # The zero-row compute node still needs a nonempty map argument in its
    # ABI. No local SE task uses that descriptor on a zero-row rank.
    shared_x = hidden_states if t else sym_buffer.shared_output[:1]
    if shared_l1_quant is not None and not t:
        # Same placeholder for the MXFP8 activation. Keep the pair itself: it
        # is what selects the MXFP8 shared path, which every rank must take.
        placeholder = shared_x.view(torch.float8_e4m3fn)[:, : sym_buffer.shared_hidden]
        shared_l1_quant = (placeholder, shared_l1_quant[1])
    from .launch import launch_fused_latent_moe

    launch_fused_latent_moe(
        config,
        routed,
        l1_weights,
        l2_weights,
        sym_buffer,
        shared_l1_weights,
        shared_l2_weights,
        shared_x=shared_x,
        shared_y=shared,
        routed_norm=norm_weight if t else None,
        projection=(up_proj_weight, prefix_sum, out, up_proj_weight_sf) if t else None,
        front=(
            (
                front_weight,
                router_bias,
                valid_token_count,
                bool(route_renormalize),
                routed_expert_scale,
                fc1_quant,
            )
            if t
            else None
        ),
        shared_quant=shared_l1_quant,
    )
