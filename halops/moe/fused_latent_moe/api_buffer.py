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

"""Public fused latent MoE allocation and weight-layout entrypoints."""

from __future__ import annotations

from dataclasses import astuple, fields
from typing import Tuple, overload
import types
import weakref

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

from .api import fp8_fp4_fused_latent_moe as fp8_fp4_fused_latent_moe
from .heuristics import (
    get_block_m_for_fused_latent_moe as get_block_m_for_fused_latent_moe,
)
from .heuristics import get_ring_tokens
from .layout import FusedLatentMoeBufferLayout, TOKEN_ALIGNMENT, align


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
                from .runtime import get_dispatch_sm_config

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
                from .launch import drop_workspace_graphs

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
