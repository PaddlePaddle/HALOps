"""
# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""

from typing import Dict, Optional, Tuple

import torch

import halops.halops_kernel as halops_kernel
from halops.mla.vha_postmix_quant import vha_postmix_quant

__all__ = [
    "mla_output_proj",
    "gated_output_proj",
    "vha_gated_output_proj",
]

_GATED_OUTPUT_PROJ_MAX_TOKENS = 512
_GATED_OUTPUT_PROJ_FLAGS = 64
_GATED_OUTPUT_PROJ_WORKSPACE_CACHE: Dict[
    Tuple[torch.device, int, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
] = {}


def _get_gated_output_proj_workspace(
    device: torch.device, olora: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    stream_id = int(torch.cuda.current_stream(device).cuda_stream)
    key = (device, stream_id, olora)
    cached = _GATED_OUTPUT_PROJ_WORKSPACE_CACHE.get(key)
    if cached is not None:
        return cached
    olora_fp8 = torch.empty(
        (_GATED_OUTPUT_PROJ_MAX_TOKENS, olora),
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    olora_sf = torch.empty(
        (_GATED_OUTPUT_PROJ_MAX_TOKENS, olora // 32),
        dtype=torch.uint8,
        device=device,
    )
    flags = torch.zeros(
        (_GATED_OUTPUT_PROJ_FLAGS,),
        dtype=torch.int32,
        device=device,
    )
    ws = (olora_fp8, olora_sf, flags)
    if not torch.cuda.is_current_stream_capturing():
        _GATED_OUTPUT_PROJ_WORKSPACE_CACHE[key] = ws
    return ws


def mla_output_proj(
    q_or_x: torch.Tensor,
    positions: torch.Tensor,
    freqs_real: torch.Tensor,
    wo_a_weight: torch.Tensor,
    wo_a_sf: torch.Tensor,
    wo_b_weight: torch.Tensor,
    wo_b_sf: torch.Tensor,
    out: torch.Tensor,
    workspace: torch.Tensor,
    attn_sink: Optional[torch.Tensor] = None,
    c128_attn_len: Optional[torch.Tensor] = None,
) -> None:
    """MLA output projection after an ``mla_attention`` launch, on SM100.

    Computes ``out = wo_b(quant(wo_a(quant(rope^-1(combine(O))))))``: the
    split-KV LSE combine and inverse RoPE of O, group-32 e4m3 / ue8m0
    quantization, the grouped wo_a GEMM, group-32 quantization and the wo_b
    GEMM, as two PDL-chained kernels.  It also zeroes the attention's barrier
    banks, so the preceding ``mla_attention`` may pass ``reset_barriers=False``.

    The wo_a weight stacks G output groups: group g maps O columns
    [g * K, (g + 1) * K) of the flat [T, 64 * 512] O to its 2 * H / G rows of
    o_lora, with K = 64 * 512 / G.  o_lora is twice the hidden size H.  The
    fixed work split needs H a multiple of 512 and at most 4096, K a multiple
    of 512 and 2 * H / G a multiple of 256.

    Args:
        q_or_x: [T, 64 * 512] bfloat16, contiguous, 1 <= T <= 640.  The
            ``q_or_x`` of the attention launch, which holds O on return of
            ``mla_attention``; read only.
        positions: [T] int32 token positions of the attention launch.
        freqs_real: [max_pos, 64] float32 RoPE table of the attention launch.
        wo_a_weight: [2 * H, 64 * 512 / G] float8_e4m3fn wo_a weight.
        wo_a_sf: [2 * H, 64 * 512 / G / 32] uint8 SfAtom ue8m0 scale of
            ``wo_a_weight``.
        wo_b_weight: [H, 2 * H] float8_e4m3fn wo_b weight.
        wo_b_sf: [H, 2 * H / 32] uint8 SfAtom ue8m0 scale of ``wo_b_weight``.
        out: [T, H] bfloat16, contiguous; written in place.
        workspace: uint8 workspace of the attention launch.
        attn_sink: [64] float32 attention sink of the attention launch, or None
            if it had none.
        c128_attn_len: ``c128_attn_len`` of the attention launch (None on SWA
            layers).  Only whether it is None is used: it selects the SWA or
            HCA plan slot of ``workspace``, so it must match the attention
            launch.

    Returns:
        None. The result is written in place to ``out``.
    """
    halops_kernel.combine_with_rope_quant(
        q_or_x,
        positions,
        freqs_real,
        attn_sink,
        c128_attn_len,
        wo_a_weight,
        wo_b_weight,
        workspace,
    )
    halops_kernel.mla_output_proj(
        wo_a_weight,
        wo_a_sf,
        wo_b_weight,
        wo_b_sf,
        out,
        workspace,
    )


def gated_output_proj(
    xq: torch.Tensor,
    xsf: torch.Tensor,
    wo_a_weight: torch.Tensor,
    wo_a_sf: torch.Tensor,
    gate: torch.Tensor,
    wo_b_weight: torch.Tensor,
    wo_b_sf: torch.Tensor,
    out: torch.Tensor,
    olora_fp8: torch.Tensor,
    olora_sf: torch.Tensor,
    flags: torch.Tensor,
    use_pdl: bool = True,
    clear_flags: bool = False,
) -> torch.Tensor:
    """Zero-Split-K persistent MXFP8 ``wo_a + sigmoid-gate quant + wo_b``.

    Computes ``out = wo_b(quant(wo_a(xq) * sigmoid(gate)))`` bit-identically to
    ``batch_gemm(..., epilogue=EpilogueOp.SigmoidGateMulQuant) -> dense_gemm(...)``
    for ``1 <= T <= 512`` on devices with compute capability ``>= 10.0``.
    Writes ``out`` in place and returns it.

    Args:
        xq: Contiguous 16-byte-aligned float8_e4m3fn ``[G, AlignSfM(T), D]``.
        xsf: Contiguous 16-byte-aligned uint8 scale factors for ``xq``.
        wo_a_weight: Contiguous 16-byte-aligned float8_e4m3fn ``[G, R, D]``.
        wo_a_sf: Contiguous 16-byte-aligned uint8 scale factors for ``wo_a_weight``.
        gate: Row-contiguous 32-byte-aligned bfloat16 ``[T, G * R]`` gate logits.
        wo_b_weight: Contiguous 16-byte-aligned float8_e4m3fn ``[H, G * R]``.
        wo_b_sf: Contiguous 16-byte-aligned uint8 scale factors for ``wo_b_weight``.
        out: Contiguous 16-byte-aligned bfloat16 ``[T, H]`` output written in place.
        olora_fp8: Contiguous 16-byte-aligned float8_e4m3fn workspace with at
            least ``AlignSfM(T) * G * R`` elements.
        olora_sf: Contiguous 16-byte-aligned uint8 workspace with at least
            ``AlignSfM(T) * (G * R // 32)`` elements.
        flags: Contiguous int32 barrier workspace with at least 64 elements.
        use_pdl: Enable Programmatic Dependent Launch (on by default).
        clear_flags: If ``True``, asynchronously zero ``flags`` before launch.

    Returns:
        The ``out`` tensor written in place.
    """
    return halops_kernel.gated_output_proj(
        xq,
        xsf,
        wo_a_weight,
        wo_a_sf,
        gate,
        wo_b_weight,
        wo_b_sf,
        out,
        olora_fp8,
        olora_sf,
        flags,
        use_pdl,
        clear_flags,
    )


def vha_gated_output_proj(
    o: torch.Tensor,
    mix: torch.Tensor,
    freqs: torch.Tensor,
    positions: torch.Tensor,
    wo_a_weight: torch.Tensor,
    wo_a_sf: torch.Tensor,
    gate: torch.Tensor,
    wo_b_weight: torch.Tensor,
    wo_b_sf: torch.Tensor,
    out: torch.Tensor,
    olora_fp8: Optional[torch.Tensor] = None,
    olora_sf: Optional[torch.Tensor] = None,
    flags: Optional[torch.Tensor] = None,
    groups: int = 8,
    use_pdl: bool = True,
) -> torch.Tensor:
    """Two-kernel PDL HCA output projection chain.

    Runs ``vha_postmix_quant(..., pad_group_rows=True, clear_flags=flags)``
    followed by ``gated_output_proj(..., clear_flags=False)``, writing ``out``
    in place and returning it.

    Args:
        o: Contiguous CUDA bfloat16 attention output ``[T, 64, 512]``.
        mix: Contiguous CUDA bfloat16 ``[64, 64]`` head-mixing matrix.
        freqs: Contiguous CUDA float32 ``[max_pos, 64]`` RoPE ``(cos, sin)`` table.
        positions: CUDA int32 or int64 ``[T]`` token positions.
        wo_a_weight: Contiguous 16-byte-aligned float8_e4m3fn ``[G, R, D]``.
        wo_a_sf: Contiguous 16-byte-aligned uint8 scale factors for ``wo_a_weight``.
        gate: Row-contiguous 32-byte-aligned bfloat16 ``[T, G * R]`` gate logits.
        wo_b_weight: Contiguous 16-byte-aligned float8_e4m3fn ``[H, G * R]``.
        wo_b_sf: Contiguous 16-byte-aligned uint8 scale factors for ``wo_b_weight``.
        out: Contiguous 16-byte-aligned bfloat16 ``[T, H]`` output written in place.
        olora_fp8: Optional pre-allocated float8_e4m3fn workspace.
        olora_sf: Optional pre-allocated uint8 scale workspace.
        flags: Optional pre-allocated int32 barrier workspace.
        groups: Number of head groups dividing 64 (default 8).
        use_pdl: Enable Programmatic Dependent Launch (on by default).

    Returns:
        The ``out`` tensor written in place.
    """
    if olora_fp8 is None or olora_sf is None or flags is None:
        olora = int(wo_a_weight.shape[0]) * int(wo_a_weight.shape[1])
        ws_fp8, ws_sf, ws_flags = _get_gated_output_proj_workspace(o.device, olora)
        if olora_fp8 is None:
            olora_fp8 = ws_fp8
        if olora_sf is None:
            olora_sf = ws_sf
        if flags is None:
            flags = ws_flags
    xq, xsf = vha_postmix_quant(
        o,
        mix,
        freqs,
        positions,
        groups=groups,
        group_major=True,
        use_pdl=use_pdl,
        pad_group_rows=True,
        clear_flags=flags,
    )
    return gated_output_proj(
        xq,
        xsf,
        wo_a_weight,
        wo_a_sf,
        gate,
        wo_b_weight,
        wo_b_sf,
        out,
        olora_fp8,
        olora_sf,
        flags,
        use_pdl=use_pdl,
        clear_flags=False,
    )
