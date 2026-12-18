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

"""Expert weight packing and activation scale conversion."""

from __future__ import annotations

from typing import Tuple, overload

import torch


def _interleave_gate_up(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim not in (2, 3) or tensor.size(-2) % 16:
        raise ValueError("W1 rows must be a multiple of 16")
    rows, columns = tensor.shape[-2:]
    tiles = tensor.reshape(*tensor.shape[:-2], 2, rows // 16, 8, columns)
    result = torch.empty_like(tensor)
    result.view(*tensor.shape[:-2], rows // 16, 2, 8, columns).copy_(
        tiles.transpose(-4, -3)
    )
    return result


def _permute_scale_rows(scales: torch.Tensor) -> torch.Tensor:
    if (
        scales.dtype != torch.int32
        or scales.ndim not in (2, 3)
        or scales.size(-2) % 128
    ):
        raise ValueError("SF must be packed int32 with 128-aligned rows")
    rows, words = scales.shape[-2:]
    tiles = scales.reshape(*scales.shape[:-2], rows // 128, 4, 32, words)
    result = torch.empty_like(scales)
    result.view(*scales.shape[:-2], rows // 128, 32, 4, words).copy_(
        tiles.transpose(-3, -2)
    )
    return result


def _pack_slices(weight, segment: int = 64):
    """Pack K segments by 256-row slice. Segment widths are in tensor elements."""
    rows, cols = weight.shape[-2:]
    if not weight.is_contiguous() or rows % 256 or cols % segment:
        raise ValueError("slice-major weights require contiguous whole N256/K segments")
    tiles = weight.view(*weight.shape[:-2], rows // 256, 256, cols // segment, segment)
    packed = tiles.transpose(-3, -2)
    return packed.clone() if packed.is_contiguous() else packed.contiguous()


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
        return _pack_slices(_interleave_gate_up(l1_weights)), _pack_slices(l2_weights)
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
    payload1 = _pack_slices(_interleave_gate_up(l1_weights[0]))
    payload2 = _pack_slices(l2_weights[0])
    sf1 = _permute_scale_rows(_interleave_gate_up(l1_weights[1]))
    sf2 = _permute_scale_rows(l2_weights[1])
    return (payload1, sf1), (payload2, sf2)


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
    return _pack_slices(_interleave_gate_up(weight) if is_gate_up else weight)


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
    return (
        transform_shared_mxfp8_weight_for_fused_latent_moe(
            *l1_weights, is_gate_up=True
        ),
        transform_shared_mxfp8_weight_for_fused_latent_moe(
            *l2_weights, is_gate_up=False
        ),
    )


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
    packed = _pack_slices(_interleave_gate_up(payload) if is_gate_up else payload, 128)
    scale = _permute_scale_rows(_interleave_gate_up(sf) if is_gate_up else sf)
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
    padded_rows = (rows + 127) // 128 * 128
    blocks = padded_rows // 128
    if padded_rows > rows:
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
