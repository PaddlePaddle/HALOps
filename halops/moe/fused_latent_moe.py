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


"""Public fused latent MoE entry points: argument checks, the symmetric workspace and
weight-layout preparation. The CuTe DSL kernels, compiler and launcher live in
``dsl.moe.fused_latent_moe``."""

from __future__ import annotations

from ctypes import c_float
from dataclasses import astuple, dataclass, fields
from math import inf, isfinite
from typing import Tuple, overload
import types
import weakref

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

from dsl.moe.fused_latent_moe.heuristics import (
    get_block_m_for_fused_latent_moe,
    get_ring_tokens,
)
from dsl.moe.fused_latent_moe.layout import (
    FusedLatentMoeBufferLayout,
    TOKEN_ALIGNMENT,
    align,
)

__all__ = [
    "FusedLatentMoeSymmBuffer",
    "fp8_fp4_fused_latent_moe",
    "get_symm_buffer_for_fused_latent_moe",
    "pack_shared_act_sf_for_fused_latent_moe",
    "quantize_mxfp8_for_fused_latent_moe",
    "transform_shared_mxfp8_weight_for_fused_latent_moe",
    "transform_shared_mxfp8_weights_for_fused_latent_moe",
    "transform_shared_weight_for_fused_latent_moe",
    "transform_weights_for_fused_latent_moe",
]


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
    from dsl.moe.fused_latent_moe.launch import launch_fused_latent_moe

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


_LIVE_BUFFERS = weakref.WeakValueDictionary()


class FusedLatentMoeSymmBuffer:
    """Symmetric workspace shared by the ranks. Serialize calls and retire captured
    graphs before destruction."""

    _views = (
        "x",
        "x_sf",
        "topk_idx",
        "topk_weights",
        "shared_l2_acts",
        "shared_l2_acts_fp8",
        "shared_l2_acts_sf",
        "l1_acts",
        "l1_acts_sf",
        "l2_acts",
        "l2_acts_sf",
        "routed_latent",
        "shared_output",
        "routed_latent_fp8",
        "routed_latent_sf",
        "front_logits",
    )

    def __init__(
        self,
        group: dist.ProcessGroup,
        num_experts: int,
        num_max_tokens_per_rank: int,
        num_topk: int,
        hidden: int,
        intermediate_hidden: int,
        mma_type: str = "fp8xfp4",
        activation: str = "situ",
        base=None,
        *,
        num_shared_experts: int,
        shared_hidden: int,
        shared_intermediate_hidden: int,
        split_feature_routing: bool = False,
    ):
        self.group = group
        self.router_splits = 2 if split_feature_routing else 1
        self.rank_idx = dist.get_rank(group=group)
        num_ranks = group.size()
        self.num_experts = num_experts
        self.num_topk = num_topk
        self.hidden, self.intermediate_hidden = hidden, intermediate_hidden
        self.num_shared_experts = num_shared_experts
        self.shared_hidden = shared_hidden
        self.shared_intermediate_hidden = shared_intermediate_hidden
        self.mma_type, self.activation = mma_type, activation
        config_error = None
        status = -2
        try:
            if mma_type != "fp8xfp4":
                raise ValueError("fused latent MoE requires fp8xfp4")
            if activation != "situ":
                raise ValueError("fused latent MoE requires activation='situ'")
            if base is not None and not isinstance(base, FusedLatentMoeSymmBuffer):
                raise ValueError(
                    "base must be a fused latent MoE-compatible FusedLatentMoeSymmBuffer"
                )
            if num_max_tokens_per_rank <= 0 or hidden <= 0 or intermediate_hidden <= 0:
                raise ValueError(
                    "fused latent MoE capacity and routed dimensions must be positive"
                )
            self.num_max_tokens_per_rank = align(
                num_max_tokens_per_rank, TOKEN_ALIGNMENT
            )
            num_sms = torch.cuda.get_device_properties(
                torch.cuda.current_device()
            ).multi_processor_count
            ring_tokens, sf_ring_tokens = get_ring_tokens(
                num_ranks,
                num_experts,
                self.num_max_tokens_per_rank,
                num_topk,
                hidden,
                intermediate_hidden,
                num_sms,
            )
            self.layout = FusedLatentMoeBufferLayout(
                num_ranks,
                num_experts,
                self.num_max_tokens_per_rank,
                num_topk,
                hidden,
                intermediate_hidden,
                ring_tokens,
                sf_ring_tokens,
                num_shared_experts,
                shared_hidden,
                shared_intermediate_hidden,
                self.router_splits,
            )
            if base is None:
                from dsl.moe.fused_latent_moe.runtime import get_dispatch_sm_config

                status = -1
                self._requested_dispatch_sms, self._dispatch_sms = (
                    get_dispatch_sm_config(num_ranks=num_ranks)
                )
                status = -2
                if num_ranks > 1:
                    local_config = torch.tensor(
                        (self._dispatch_sms, *astuple(self.layout)),
                        dtype=torch.int64,
                        device="cuda",
                    )
        except (ValueError, RuntimeError, TypeError, ArithmeticError) as exc:
            if base is not None or num_ranks == 1:
                raise
            config_error = exc

        if base is None:
            if num_ranks > 1:
                if config_error is not None:
                    # Use an identical shape even when no local layout could be constructed.
                    values = (status,) + (0,) * len(fields(FusedLatentMoeBufferLayout))
                    local_config = torch.tensor(
                        values, dtype=torch.int64, device="cuda"
                    )
                group_configs = torch.empty(
                    (num_ranks, local_config.numel()),
                    dtype=local_config.dtype,
                    device=local_config.device,
                )
                dist.all_gather(list(group_configs.unbind()), local_config, group=group)
                configs = group_configs.tolist()
                invalid_layouts = [
                    rank for rank, config in enumerate(configs) if config[0] == -2
                ]
                invalid_dispatch = [
                    rank for rank, config in enumerate(configs) if config[0] == -1
                ]
                if invalid_layouts:
                    message = f"fused latent MoE workspace configuration failed on group ranks {invalid_layouts}"
                    if invalid_dispatch:
                        message += f"; dispatch SM configuration failed on group ranks {invalid_dispatch}"
                    raise ValueError(message) from config_error
                if invalid_dispatch:
                    raise ValueError(
                        f"fused latent MoE dispatch SM configuration failed on group ranks {invalid_dispatch}"
                    ) from config_error
                counts = [config[0] for config in configs]
                if any(count != counts[0] for count in counts):
                    raise ValueError(
                        f"fused latent MoE dispatch SM count must match on all ranks; got {counts}"
                    )
                mismatched_ranks = [
                    rank
                    for rank, config in enumerate(configs)
                    if config[1:] != configs[0][1:]
                ]
                if mismatched_ranks:
                    raise ValueError(
                        f"fused latent MoE workspace layout differs from group rank 0 on ranks {mismatched_ranks}"
                    )
            allocator = torch if num_ranks == 1 else symm_mem
            self.buffer = allocator.empty(
                self.layout.nbytes, dtype=torch.int8, device="cuda"
            )
            self.handle = (
                types.SimpleNamespace(buffer_ptrs=[self.buffer.data_ptr()])
                if group.size() == 1
                else symm_mem.rendezvous(self.buffer, group=group)
            )
            peer_addresses = tuple(int(ptr) for ptr in self.handle.buffer_ptrs)
            if (
                len(peer_addresses) != group.size()
                or any(ptr <= 0 or ptr % 16 for ptr in peer_addresses)
                or peer_addresses[self.rank_idx] != self.buffer.data_ptr()
            ):
                raise RuntimeError(
                    "symmetric rendezvous returned invalid peer addresses"
                )
            self.peer_addresses = peer_addresses
            self.buffer.zero_()
            group.barrier().wait()
            torch.cuda.synchronize()
        else:
            if base.buffer is None or base.handle is None or base.group is not group:
                raise ValueError("base must be a live allocation in the same group")
            for name in (
                "num_experts",
                "num_max_tokens_per_rank",
                "num_topk",
                "hidden",
                "intermediate_hidden",
                "num_shared_experts",
                "shared_hidden",
                "shared_intermediate_hidden",
                "mma_type",
                "activation",
                "router_splits",
            ):
                if getattr(base, name) != getattr(self, name):
                    raise ValueError(f"incompatible base: {name}")
            if self.layout != base.layout:
                raise ValueError("incompatible base: fused latent MoE workspace layout")
            if self.layout.nbytes > base.buffer.nbytes:
                raise ValueError("base allocation too small")
            self._requested_dispatch_sms = base._requested_dispatch_sms
            self._dispatch_sms = base._dispatch_sms
            self.buffer, self.handle = base.buffer, base.handle
            peer_addresses = tuple(int(ptr) for ptr in self.handle.buffer_ptrs)
            if (
                len(peer_addresses) != group.size()
                or any(ptr <= 0 or ptr % 16 for ptr in peer_addresses)
                or peer_addresses[self.rank_idx] != self.buffer.data_ptr()
            ):
                raise RuntimeError("base rendezvous returned invalid peer addresses")
            # Each child graph keeps a by-value SymBuffer built from the base allocation's
            # peer addresses.
            self.peer_addresses = peer_addresses
        for name in self._views:
            spec = self.layout.views[name]
            if spec.nbytes == 0:
                view = None
            else:
                dtype = getattr(torch, spec.dtype)
                elem_size = torch.empty((), dtype=dtype).element_size()
                raw = self.buffer.narrow(0, spec.offset, spec.nbytes).view(dtype)
                view = (
                    raw.as_strided(spec.shape, spec.stride)
                    if spec.stride
                    else raw.view(spec.shape)
                )
                if spec.nbytes % elem_size:
                    raise AssertionError(f"unaligned view {name}")
            setattr(self, name, view)
        _LIVE_BUFFERS[id(self)] = self

    def destroy(self):
        if self.buffer is not None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "destroy fused latent MoE workspaces outside stream capture"
                )
            pointer = self.buffer.data_ptr()
            shared = any(
                other is not self
                and other.buffer is not None
                and other.buffer.data_ptr() == pointer
                for other in tuple(_LIVE_BUFFERS.values())
            )
            if not shared:
                from dsl.moe.fused_latent_moe.launch import drop_workspace_graphs

                drop_workspace_graphs(pointer)
        _LIVE_BUFFERS.pop(id(self), None)
        for name in self._views:
            setattr(self, name, None)
        self.peer_addresses = self.handle = self.buffer = self.group = None


def get_symm_buffer_for_fused_latent_moe(
    group: dist.ProcessGroup,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    mma_type: str = "fp8xfp4",
    activation: str = "situ",
    *,
    num_shared_experts: int,
    shared_hidden: int,
    shared_intermediate_hidden: int,
    split_feature_routing: bool = False,
) -> FusedLatentMoeSymmBuffer:
    return FusedLatentMoeSymmBuffer(
        group,
        num_experts,
        num_max_tokens_per_rank,
        num_topk,
        hidden,
        intermediate_hidden,
        mma_type,
        activation,
        num_shared_experts=num_shared_experts,
        shared_hidden=shared_hidden,
        shared_intermediate_hidden=shared_intermediate_hidden,
        split_feature_routing=split_feature_routing,
    )


def _fused_latent_moe_interleave_rows(t: torch.Tensor) -> torch.Tensor:
    if t.ndim not in (2, 3) or t.shape[-2] % 16:
        raise ValueError("W1 rows must be a multiple of 16")
    grouped = t if t.ndim == 3 else t.unsqueeze(0)
    groups, rows = grouped.shape[:2]
    half = rows // 2
    gate = grouped[:, :half].reshape(groups, half // 8, 8, *grouped.shape[2:])
    up = grouped[:, half:].reshape(groups, half // 8, 8, *grouped.shape[2:])
    result = torch.empty_like(grouped).copy_(
        torch.stack((gate, up), dim=2).reshape(grouped.shape)
    )
    return result if t.ndim == 3 else result.squeeze(0)


def _fused_latent_moe_transpose_sf(sf: torch.Tensor) -> torch.Tensor:
    if sf.dtype != torch.int32 or sf.ndim not in (2, 3) or sf.shape[-2] % 128:
        raise ValueError("SF must be packed int32 with 128-aligned rows")
    grouped = sf if sf.ndim == 3 else sf.unsqueeze(0)
    groups, rows, packs = grouped.shape
    result = torch.empty_like(grouped).copy_(
        grouped.reshape(groups, -1, 4, 32, packs).transpose(2, 3).reshape(grouped.shape)
    )
    return result if sf.ndim == 3 else result.squeeze(0)


def _fused_latent_moe_slice_major(weight, segment: int = 64):
    """Pack K segments by 256-row slice. Segment widths are in bytes."""
    rows, cols = weight.shape[-2:]
    if not weight.is_contiguous() or rows % 256 or cols % segment:
        raise ValueError("slice-major weights require contiguous whole N256/K segments")
    return (
        weight.view(*weight.shape[:-2], rows // 256, 256, cols // segment, segment)
        .transpose(-3, -2)
        .contiguous()
    )


@overload
def transform_weights_for_fused_latent_moe(
    l1_weights: Tuple[torch.Tensor, torch.Tensor],
    l2_weights: Tuple[torch.Tensor, torch.Tensor],
    activation: str = "situ",
) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]: ...


@overload
def transform_weights_for_fused_latent_moe(
    l1_weights: torch.Tensor,
    l2_weights: torch.Tensor,
    activation: str = "situ",
) -> Tuple[torch.Tensor, torch.Tensor]: ...


def transform_weights_for_fused_latent_moe(
    l1_weights, l2_weights, activation: str = "situ"
):
    """Pack routed FP4 or shared BF16 weights outside graph capture. Routed scales must
    be dense MN-major int32 with four K32 scales per word."""
    if activation != "situ":
        raise ValueError("fused latent MoE requires activation='situ'")
    if isinstance(l1_weights, torch.Tensor) and isinstance(l2_weights, torch.Tensor):
        if (
            l1_weights.dtype != torch.bfloat16
            or l2_weights.dtype != torch.bfloat16
            or l1_weights.ndim != 2
            or l2_weights.ndim != 2
            or l1_weights.shape != (2 * l2_weights.shape[1], l2_weights.shape[0])
            or not l1_weights.is_cuda
            or l1_weights.device != l2_weights.device
            or l1_weights.device.index != torch.cuda.current_device()
        ):
            raise ValueError("shared transform requires BF16 W1[2Is,Hs], W2[Hs,Is]")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("transform weights outside capture")
        for tensor in (l1_weights, l2_weights):
            tensor.record_stream(torch.cuda.current_stream())
        source_storage = {
            l1_weights.untyped_storage().data_ptr(),
            l2_weights.untyped_storage().data_ptr(),
        }
        packed = [
            _fused_latent_moe_slice_major(w)
            for w in (_fused_latent_moe_interleave_rows(l1_weights), l2_weights)
        ]
        # A degenerate K64 permutation may return a view of its input.
        packed = [
            t.clone() if t.untyped_storage().data_ptr() in source_storage else t
            for t in packed
        ]
        return packed[0], packed[1]
    pairs = (l1_weights, l2_weights)
    if any(
        not isinstance(pair, (tuple, list))
        or len(pair) != 2
        or any(not isinstance(t, torch.Tensor) for t in pair)
        for pair in pairs
    ):
        raise ValueError("transform needs two original quantized (payload, SF) pairs")
    if any(payload.ndim != 3 or payload.dtype != torch.int8 for payload, _ in pairs):
        raise ValueError("routed transform requires 3D packed int8 FP4 payloads")
    if any(
        not t.is_cuda or t.device.index != torch.cuda.current_device()
        for pair in pairs
        for t in pair
    ):
        raise ValueError("transform inputs must use the current CUDA device")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("transform weights outside CUDA Graph capture")
    stream = torch.cuda.current_stream()
    for pair in pairs:
        for tensor in pair:
            tensor.record_stream(stream)
    source_storage = {pair[0].untyped_storage().data_ptr() for pair in pairs}
    raw1, raw2 = _fused_latent_moe_interleave_rows(l1_weights[0]), l2_weights[0]
    packed = [_fused_latent_moe_slice_major(w) for w in (raw1, raw2)]
    # A degenerate K128 permutation may return a view of its input.
    packed = [
        t.clone() if t.untyped_storage().data_ptr() in source_storage else t
        for t in packed
    ]
    sf1 = _fused_latent_moe_transpose_sf(
        _fused_latent_moe_interleave_rows(l1_weights[1])
    )
    sf2 = _fused_latent_moe_transpose_sf(l2_weights[1])
    return (packed[0], sf1), (packed[1], sf2)


def transform_shared_weight_for_fused_latent_moe(
    weight: torch.Tensor, *, is_gate_up: bool
) -> torch.Tensor:
    """Pack a BF16 shared weight into 256-row slices, interleaving W1 gate and up rows in
    groups of eight."""
    if weight.dtype != torch.bfloat16 or weight.ndim != 2 or not weight.is_contiguous():
        raise ValueError("shared weights must be contiguous 2D BF16")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("transform weights outside capture")
    weight.record_stream(torch.cuda.current_stream())
    source = weight.untyped_storage().data_ptr()
    packed = _fused_latent_moe_slice_major(
        _fused_latent_moe_interleave_rows(weight) if is_gate_up else weight
    )
    # A degenerate K64 permutation may return a view of its input.
    return packed.clone() if packed.untyped_storage().data_ptr() == source else packed


def transform_shared_mxfp8_weights_for_fused_latent_moe(l1_weights, l2_weights):
    """Pack shared E4M3 weights into 256-row slices and transpose their MN-major int32
    scales to UTCCP order."""
    pairs = (l1_weights, l2_weights)
    for pair in pairs:
        if (
            not isinstance(pair, (tuple, list))
            or len(pair) != 2
            or pair[0].dtype != torch.float8_e4m3fn
            or pair[1].dtype != torch.int32
            or pair[0].ndim != 2
            or pair[1].ndim != 2
        ):
            raise ValueError(
                "shared MXFP8 weights need (E4M3 [N,K], int32 [N,K/128]) pairs"
            )
        if not pair[0].is_cuda or not pair[1].is_cuda:
            raise ValueError("shared MXFP8 weights must be CUDA tensors")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("transform weights outside capture")
    (w1, sf1), (w2, sf2) = pairs
    stream = torch.cuda.current_stream()
    for pair in pairs:
        for tensor in pair:
            tensor.record_stream(stream)
    source_storage = {pair[0].untyped_storage().data_ptr() for pair in pairs}
    payloads = [
        _fused_latent_moe_slice_major(_fused_latent_moe_interleave_rows(w1), 128),
        _fused_latent_moe_slice_major(w2, 128),
    ]
    payloads = [
        t.clone() if t.untyped_storage().data_ptr() in source_storage else t
        for t in payloads
    ]
    scales = [
        _fused_latent_moe_transpose_sf(_fused_latent_moe_interleave_rows(sf1)),
        _fused_latent_moe_transpose_sf(sf2),
    ]
    return (payloads[0], scales[0]), (payloads[1], scales[1])


def transform_shared_mxfp8_weight_for_fused_latent_moe(
    payload: torch.Tensor, sf: torch.Tensor, *, is_gate_up: bool
):
    """Pack a single MXFP8 weight and its scales. Gate and up rows use the same eight-row
    interleave."""
    if (
        payload.dtype != torch.float8_e4m3fn
        or sf.dtype != torch.int32
        or payload.ndim != 2
        or sf.ndim != 2
        or not payload.is_cuda
        or not sf.is_cuda
    ):
        raise ValueError(
            "shared MXFP8 weight needs E4M3 [N,K] and int32 [N,K/128] CUDA tensors"
        )
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("transform weights outside capture")
    stream = torch.cuda.current_stream()
    payload.record_stream(stream)
    sf.record_stream(stream)
    source = payload.untyped_storage().data_ptr()
    packed = _fused_latent_moe_slice_major(
        _fused_latent_moe_interleave_rows(payload) if is_gate_up else payload, 128
    )
    if packed.untyped_storage().data_ptr() == source:
        packed = packed.clone()
    scale = _fused_latent_moe_transpose_sf(
        _fused_latent_moe_interleave_rows(sf) if is_gate_up else sf
    )
    return packed, scale


def pack_shared_act_sf_for_fused_latent_moe(
    sf: torch.Tensor, capacity: int, rows: int
) -> torch.Tensor:
    """Reorder packed UE8M0 scales into token-fastest UTCCP layout. Pad the last row
    block with unit scales."""
    if sf.ndim != 2 or sf.dtype != torch.int32 or sf.shape[0] != rows:
        raise ValueError("activation scales must be int32 [rows, K/128]")
    align = (capacity + 127) // 128 * 128
    words = sf.shape[1]
    # The MTMA scale window only covers whole 128-row blocks, so the padding
    # never needs to reach the full capacity.
    padded_rows = (rows + 127) // 128 * 128
    blocks = padded_rows // 128
    if padded_rows > rows:
        # A partial 128-row block permutes its padding rows into the body.
        padded = torch.full(
            (padded_rows, words), 0x7F7F7F7F, dtype=torch.int32, device=sf.device
        )
        padded[:rows] = sf
        permuted = (
            padded.view(blocks, 4, 32, words)
            .transpose(1, 2)
            .reshape(padded_rows, words)
        )
        out = torch.empty((words, align), dtype=torch.int32, device=sf.device)
        out[:, :padded_rows].copy_(permuted.T)
        return out.T
    # Allocate token-fastest and permute the source with a pure view: the whole
    # repack is one strided copy instead of four launches.
    out = torch.empty((words, align), dtype=torch.int32, device=sf.device)
    out[:, :rows].view(words, blocks, 32, 4).copy_(
        sf.view(blocks, 4, 32, words).permute(3, 0, 2, 1)
    )
    return out.T


def quantize_mxfp8_for_fused_latent_moe(
    x: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize BF16 rows to E4M3 and pack four K32 UE8M0 scales into each row-major
    int32 word."""
    if x.ndim != 2 or x.dtype != torch.bfloat16 or x.shape[1] % 128:
        raise ValueError("MXFP8 quantization needs BF16 [N, K] with K % 128 == 0")
    grouped = x.float().reshape(x.shape[0], x.shape[1] // 32, 32)
    scale = (grouped.abs().amax(-1).clamp_min(1e-10) * (1.0 / 448.0)).contiguous()
    exp = (scale.view(torch.int32) + 0x7FFFFF) >> 23
    inv = ((254 - exp) << 23).view(torch.float32)
    payload = (grouped * inv.unsqueeze(-1)).reshape_as(x).to(torch.float8_e4m3fn)
    return payload.contiguous(), exp.to(torch.uint8).contiguous().view(torch.int32)
