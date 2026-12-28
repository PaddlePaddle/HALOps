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

from typing import Optional, Tuple

import torch

import halops.halops_kernel as halops_kernel

__all__ = ["prefill_pair_mla", "prefill_pair_mla_postmix_quant"]


def _resolve_mma_dtype(mma_dtype: Optional[torch.dtype]) -> str:
    if mma_dtype is None or mma_dtype == torch.bfloat16:
        return "bf16"
    if mma_dtype == torch.float8_e4m3fn:
        return "fp8_e4m3"
    raise ValueError(
        f"prefill_pair_mla: unsupported mma_dtype={mma_dtype!r}; "
        "expected torch.bfloat16 or torch.float8_e4m3fn"
    )


def prefill_pair_mla(
    q: torch.Tensor,
    swa_k_cache: torch.Tensor,
    swa_indices: torch.Tensor,
    swa_lengths: torch.Tensor,
    c128_k_cache: torch.Tensor,
    c128_indices: torch.Tensor,
    c128_lengths: torch.Tensor,
    attn_sink: Optional[torch.Tensor],
    softmax_scale: float,
    cu_seqlens: torch.Tensor,
    cu_pairs: torch.Tensor,
    use_pdl: bool = True,
    swa_shift: int = 1,
    q_positions: Optional[torch.Tensor] = None,
    q_freqs: Optional[torch.Tensor] = None,
    q_norm_eps: float = 1e-6,
    c128_cu_rows: Optional[torch.Tensor] = None,
    c128_total_rows: int = -1,
    mma_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Sparse FP8/FP4 MLA prefill attention over a SWA and a compressed segment.

    Each token attends its SWA rows plus its compressed (``c128_*``) rows with
    an optional per-head sink, like FlashMLA's sparse fp8
    ``flash_mla_with_kvcache`` with ``extra_k_cache``.  A 2-CTA cluster
    attends two consecutive tokens ``a = 2j``, ``b = 2j + 1`` of a request
    over the union of their lists, so each KV row is dequantized once for
    both.  The lists must therefore have the structure of a causal prefill
    chunk, or the result is wrong (no out-of-bounds reads):

    - SWA: newest first, ``a``'s list is ``b``'s shifted by ``swa_shift``.
    - compressed: ``a``'s list is a prefix of ``b``'s.  This holds for HCA
      and dense C4 but not for top-k lists (sparse C4); only HCA is tested.

    Both quantized KV pools (FP8/FP4) are dequantized here, not in Python: one
    predq pass fills a dynamically allocated bf16 workspace with each request's
    compressed reference copy and a compact chronological SWA span for TMA.

    Under CP round-robin pass the local request boundaries and
    ``swa_shift = cp``; padding rows go in one extra trailing request.

    With ``q_positions`` and ``q_freqs``, ``q`` is the raw projection and the
    kernel applies fused ``q_norm_rope`` (weightless RMS norm, RoPE on dims
    448..511).  It is more accurate than, but not bit-exact with,
    ``fused_q_norm_rope`` followed by this kernel.

    The first call on a device allocates a small fixed-size persistent scratch
    for split-pair merges (do not run calls concurrently on one device); the
    bf16 predq KV workspace is allocated dynamically per call through PyTorch's
    caching allocator and released when the call returns.

    Args:
        q: [T, 64, 512] or [T, 1, 64, 512] bfloat16, contiguous; with
            ``q_positions`` any 16 B aligned token stride is allowed (each
            token's heads contiguous).
        swa_k_cache: [pages, page_size, 1, row_bytes] uint8 KV cache; both
            pools must share one format.  FP8 rows are 584 B (448
            float8_e4m3fn NoPE + 64 bfloat16 RoPE + 8 B UE8M0 scales, one per
            64 NoPE dims, scales after a page's rows); FP4 rows are 288 B
            (256 B packed e2m1 codes over all 512 dims + 32 float8_e4m3fn
            scales, one per 16 dims, scales after a page's rows).
            ``page_size`` is a power of two and the page stride is 16 B aligned
            and covers the page.
        swa_indices: [T, W] or [T, 1, W] int32 contiguous SWA row ids, newest
            first; ``W`` in [1, 128].  A negative id is an empty row.
        swa_lengths: [T] int32 valid SWA rows per token.
        c128_k_cache: Compressed cache, same layout as ``swa_k_cache``.
        c128_indices: [T, Wc] or [T, 1, Wc] int32 contiguous row ids, oldest
            first, ``Wc`` in [1, 2^29].  A negative id is an empty row, so
            rows past the extend tokens may keep their -1 padding.
        c128_lengths: [T] int32 valid compressed rows per token.
        attn_sink: Optional [64] float32 per-head sink logits.
        softmax_scale: Scale of ``q k^T``.
        cu_seqlens: [R + 1] int32 request token offsets, from 0 to T.
        cu_pairs: [R + 1] int32 request pair offsets (``ceil(len / 2)`` per
            request).
        use_pdl: Enable Programmatic Dependent Launch.
        swa_shift: Position gap of a pair's tokens, in [1, 128].
        q_positions: Optional [T] int32 / int64 token positions; enables the
            fused q_norm_rope.
        q_freqs: [P, 32] complex64 or [P, 64] float32 RoPE table,
            ``P > max(q_positions)``.
        q_norm_eps: Epsilon of the fused RMS norm.
        c128_cu_rows: Optional ``[R + 1]`` int32 cumulative 64-row-aligned c128
            workspace offsets per request for ragged predq packing (starts at 0,
            ends at ``c128_total_rows``).  Must be paired with non-negative
            ``c128_total_rows``; omit both for uniform per-request allocation.
        c128_total_rows: Total c128 workspace rows (equal to ``c128_cu_rows[-1]``,
            a multiple of 64) passed on host to avoid a D2H sync.
        mma_dtype: Tensor Core MMA precision for both ``Q K^T`` and ``P V``.
            Defaults to ``None`` (equivalent to ``torch.bfloat16``).  Pass
            ``torch.float8_e4m3fn`` to run 2-CTA SM100 FP8 Tensor Core MMA with
            dual-warpgroup ping-pong softmax, staging both FP8 (584 B) and FP4
            (288 B) KV caches directly into an FP8 workspace.

    Returns:
        A new contiguous bfloat16 tensor shaped like ``q``.

    Example:
        >>> from halops import prefill_pair_mla
        >>>
        >>> lens = torch.tensor([1023, 1, 2048], dtype=torch.int32, device="cuda")
        >>> cu_seqlens = torch.nn.functional.pad(lens.cumsum(0), (1, 0)).int()
        >>> cu_pairs = torch.nn.functional.pad(
        ...     ((lens + 1) // 2).cumsum(0), (1, 0)).int()
        >>> o = prefill_pair_mla(
        ...     q, swa_cache, swa_idx, swa_len, c128_cache, c_idx, c_len,
        ...     sink, 512 ** -0.5, cu_seqlens=cu_seqlens, cu_pairs=cu_pairs)
    """
    mma_dtype_str = _resolve_mma_dtype(mma_dtype)
    return halops_kernel.prefill_pair_mla(
        q,
        swa_k_cache,
        swa_indices,
        swa_lengths,
        c128_k_cache,
        c128_indices,
        c128_lengths,
        attn_sink,
        softmax_scale,
        cu_seqlens,
        cu_pairs,
        use_pdl,
        swa_shift,
        q_positions,
        q_freqs,
        q_norm_eps,
        c128_cu_rows,
        c128_total_rows,
        mma_dtype_str,
    )


def prefill_pair_mla_postmix_quant(
    q: torch.Tensor,
    swa_k_cache: torch.Tensor,
    swa_indices: torch.Tensor,
    swa_lengths: torch.Tensor,
    c128_k_cache: torch.Tensor,
    c128_indices: torch.Tensor,
    c128_lengths: torch.Tensor,
    attn_sink: Optional[torch.Tensor],
    softmax_scale: float,
    cu_seqlens: torch.Tensor,
    cu_pairs: torch.Tensor,
    mix: torch.Tensor,
    postmix_freqs: torch.Tensor,
    postmix_positions: torch.Tensor,
    groups: int = 8,
    group_major: bool = True,
    use_pdl: bool = True,
    swa_shift: int = 1,
    q_positions: Optional[torch.Tensor] = None,
    q_freqs: Optional[torch.Tensor] = None,
    q_norm_eps: float = 1e-6,
    c128_cu_rows: Optional[torch.Tensor] = None,
    c128_total_rows: int = -1,
    mma_dtype: Optional[torch.dtype] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused ``prefill_pair_mla`` + inverse RoPE + VHA postmix + MXFP8 quant.

    Returns ``(xq, xsf)`` identical to running ``prefill_pair_mla(..., mma_dtype=mma_dtype)``
    followed by ``vha_postmix_quant(..., groups=groups, group_major=group_major)``.
    """
    mma_dtype_str = _resolve_mma_dtype(mma_dtype)
    xq, xsf = halops_kernel.prefill_pair_mla_postmix_quant(
        q,
        swa_k_cache,
        swa_indices,
        swa_lengths,
        c128_k_cache,
        c128_indices,
        c128_lengths,
        attn_sink,
        softmax_scale,
        cu_seqlens,
        cu_pairs,
        mix,
        postmix_freqs,
        postmix_positions,
        groups,
        group_major,
        use_pdl,
        swa_shift,
        q_positions,
        q_freqs,
        q_norm_eps,
        c128_cu_rows,
        c128_total_rows,
        mma_dtype_str,
    )
    return xq, xsf
