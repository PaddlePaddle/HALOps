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

from typing import Optional

import torch

import halops.halops_kernel as halops_kernel

__all__ = ["decode_pair_mla"]


def decode_pair_mla(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    indices: torch.Tensor,
    lengths: torch.Tensor,
    attn_sink: Optional[torch.Tensor],
    softmax_scale: float,
    tokens_per_req: int,
    c128_k_cache: Optional[torch.Tensor] = None,
    c128_indices: Optional[torch.Tensor] = None,
    c128_lengths: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    use_pdl: bool = True,
    *,
    swa_k_cache: Optional[torch.Tensor] = None,
    swa_indices: Optional[torch.Tensor] = None,
    swa_lengths: Optional[torch.Tensor] = None,
    shared_topk: bool = False,
    shared_swa: bool = False,
) -> torch.Tensor:
    """Unified HCA / DSA sparse fp8 decode pair MLA attention.

    The packed KV format and optional segments select the mode. Pass each
    optional segment's cache, indices and lengths together, or omit all three:

    - **Paired planar KV** (584 bytes, all ``c128_*`` provided): the two
      queries in a pair must agree on valid IDs where the lists overlap.
      Compressed lists align at the same column. Windows are newest first:
      column ``j`` of the first query aligns with column ``j+1`` of the next.
      Each query has its own lengths and mask. These alignment preconditions
      are not checked on device; arbitrary independent lists are unsupported.
    - **Shared planar KV** (584 bytes, ``shared_topk=True``, no extra pool):
      one ordered row per request, with a separate prefix length per query.
    - **DSA mode** (656-byte cache, all ``c128_*`` are ``None``):
      by default token ``t`` attends ``k_cache`` rows ``indices[t, :lengths[t]]``,
      contracting QK over all 576 dims (512 fp8 latent + 64 bf16 rope) and
      accumulating 512-dim values.  Requires ``q`` shaped ``[T, 64, 576]``
      (or ``[T, 1, 64, 576]``), ``k_cache`` shaped
      ``[pages, page_size, 1, 656]``, and ``tokens_per_req >= 1`` dividing
      ``T``. Without ``swa_*``, use ``tokens_per_req=1`` for independent
      (rather than pair-aligned) top-k lists. With all three ``swa_*``
      arguments, each query attends both segments in one softmax, with the
      sink counted once. By default both lists are per query. IDs are local
      to each pool; entries are not deduplicated.

    Negative or out-of-range indices are skipped, ``attn_sink`` joins the
    softmax denominator when given, and a row with no valid key yields 0.

    Args:
        q: Contiguous bfloat16 queries, ``[T, 64, 512]`` (planar) or
            ``[T, 64, 576]`` (DSA), or 4-D ``[T, 1, 64, D]``.
        k_cache: Primary uint8 KV cache: ``[pages, page_size, 1, 584]`` planar
            cache (page data plane then scale plane; page stride multiple of 576 B) or
            ``[pages, page_size, 1, 656]`` inline cache (DSA, page stride
            multiple of 656 B).
        indices: Contiguous int32 ``[T, W]`` (or ``[T, 1, W]``) token indices.
            With ``shared_topk=True``, use one ordered row per request:
            ``[B, W]`` or ``[B, 1, W]``, where ``B = T // tokens_per_req``.
        lengths: Contiguous int32 ``[T]`` valid key counts.
        attn_sink: Optional contiguous float32 ``[64]`` per-head sink logits (finite
            or ``-inf``). Each head adds ``exp(sink)`` to the final denominator
            exactly once across all segments and splits, with no value term.
            ``None`` disables it for all heads; ``-inf`` disables one head.
        softmax_scale: Finite positive scale applied to QK^T logits, not the sink.
        tokens_per_req: Tokens per request dividing ``T`` (``>= 2`` in two-segment HCA,
            ``>= 1`` otherwise).
        c128_k_cache: Optional uint8 ``[pages, page_size, 1, 584]`` c128 cache
            for HCA mode.
        c128_indices: Optional int32 ``[T, Wc]`` (or ``[T, 1, Wc]``) c128
            indices for HCA mode.
        c128_lengths: Optional int32 ``[T]`` c128 valid counts for HCA mode.
        out: Optional 32-byte-aligned contiguous bfloat16 output, disjoint from inputs, with
            ``T * 64 * 512`` elements.
        use_pdl: Enable Programmatic Dependent Launch (on by default).
        swa_k_cache: DSA-only optional second 656-byte pool in the same layout
            as ``k_cache``; its page size/stride may differ.
        swa_indices: Contiguous int32 window IDs, ``[T, W]`` or ``[T, 1, W]``.
            With ``shared_swa=True``, pass ``[B, W]`` or ``[B, 1, W]`` instead.
        swa_lengths: int32 ``[T]`` window lengths. Pass all three ``swa_*``
            arguments together or omit all three. A zero length contributes no keys.
        shared_topk: Single-segment planar or inline DSA. Query ``t`` uses the
            first ``lengths[t]`` IDs of row ``t // tokens_per_req``.
        shared_swa: With ``shared_topk=True`` and a second DSA pool, supply one
            ordered window row per request. Query ``t`` uses the first
            ``swa_lengths[t]`` IDs of row ``t // tokens_per_req``. The pair
            gathers shared entries once; equal per-query rows are not detected.

    Returns:
        Contiguous bfloat16 output tensor (shaped like ``q`` in either 584-byte mode, or
        ``[T, 64, 512]`` in DSA mode, or ``out`` if provided).

    Note:
        The first call on a device allocates a persistent split workspace
        shared across modes. Warm up before CUDA graph capture. Calls on the same
        device (including graph replays) must not overlap on different streams.
    """
    return halops_kernel.decode_pair_mla(
        q,
        k_cache,
        indices,
        lengths,
        attn_sink,
        softmax_scale,
        tokens_per_req,
        c128_k_cache,
        c128_indices,
        c128_lengths,
        out,
        use_pdl,
        swa_k_cache=swa_k_cache,
        swa_indices=swa_indices,
        swa_lengths=swa_lengths,
        shared_topk=shared_topk,
        shared_swa=shared_swa,
    )
