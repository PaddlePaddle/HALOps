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
) -> torch.Tensor:
    """Unified HCA / DSA sparse fp8 decode pair MLA attention.

    Dispatches by whether the optional compressed segment (``c128_k_cache``,
    ``c128_indices``, ``c128_lengths``) is provided; the three arguments must
    either all be provided or all be ``None``:

    - **HCA two-segment mode** (all ``c128_*`` provided): token ``t`` attends
      ``k_cache`` (SWA) rows ``indices[t, :lengths[t]]`` and ``c128_k_cache``
      rows ``c128_indices[t, :c128_lengths[t]]``.  Matches FlashMLA's fp8
      sparse decode with ``extra_k_cache``.  Tokens ``2j`` and ``2j + 1`` of
      a request attend the union of their lists, gathered and dequantized
      once; when ``tokens_per_req`` is odd, the last token runs unpaired.
      Requires ``q`` shaped ``[T, 64, 512]`` (or ``[T, 1, 64, 512]``),
      ``k_cache`` / ``c128_k_cache`` shaped ``[pages, page_size, 1, 584]``,
      and ``tokens_per_req >= 2`` dividing ``T``.
    - **DSA single-segment full-MLA mode** (all ``c128_*`` are ``None``):
      token ``t`` attends ``k_cache`` rows ``indices[t, :lengths[t]]``,
      contracting QK over all 576 dims (512 fp8 latent + 64 bf16 rope) and
      accumulating 512-dim values.  Requires ``q`` shaped ``[T, 64, 576]``
      (or ``[T, 1, 64, 576]``), ``k_cache`` shaped
      ``[pages, page_size, 1, 656]``, and ``tokens_per_req >= 1`` dividing
      ``T``.

    Negative or out-of-range indices are skipped, ``attn_sink`` joins the
    softmax denominator when given, and a row with no valid key yields 0.

    Args:
        q: Contiguous bfloat16 queries, ``[T, 64, 512]`` (HCA) or
            ``[T, 64, 576]`` (DSA), or 4-D ``[T, 1, 64, D]``.
        k_cache: Primary uint8 KV cache: ``[pages, page_size, 1, 584]`` SWA
            cache (HCA, page stride multiple of 576 B) or
            ``[pages, page_size, 1, 656]`` inline cache (DSA, page stride
            multiple of 656 B).
        indices: Contiguous int32 ``[T, W]`` (or ``[T, 1, W]``) token indices.
        lengths: Contiguous int32 ``[T]`` valid key counts.
        attn_sink: Optional contiguous float32 ``[64]`` per-head sink logits.
        softmax_scale: Scale applied to QK^T logits.
        tokens_per_req: Tokens per request dividing ``T`` (``>= 2`` for HCA,
            ``>= 1`` for DSA).
        c128_k_cache: Optional uint8 ``[pages, page_size, 1, 584]`` c128 cache
            for HCA mode.
        c128_indices: Optional int32 ``[T, Wc]`` (or ``[T, 1, Wc]``) c128
            indices for HCA mode.
        c128_lengths: Optional int32 ``[T]`` c128 valid counts for HCA mode.
        out: Optional pre-allocated contiguous bfloat16 output buffer with
            ``T * 64 * 512`` elements.
        use_pdl: Enable Programmatic Dependent Launch (on by default).

    Returns:
        Contiguous bfloat16 output tensor (shaped like ``q`` in HCA mode, or
        ``[T, 64, 512]`` in DSA mode, or ``out`` if provided).

    Note:
        The first call on a device allocates a persistent split workspace
        shared across HCA and DSA (about 20 MB with 152 SMs); invoke it before
        CUDA graph capture.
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
    )
