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

__all__ = [
    "decode_wide_sparse_mla",
    "prefill_wide_sparse_mla",
    "gather_unpack_lowrank_128",
]


def decode_wide_sparse_mla(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    lowrank_cache: torch.Tensor,
    indices: torch.Tensor,
    softmax_scale: float,
    topk_lengths: Optional[torch.Tensor] = None,
    attn_sink: Optional[torch.Tensor] = None,
    q_rope: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    use_pdl: bool = True,
    *,
    evict_first: Optional[bool] = None,
    l2_swizzle: bool = True,
    max_ctas: int = 0,
) -> torch.Tensor:
    """Wide sparse MLA decode / speculative verify attention (h_q=64, d_qk=704, d_v=640).

    Directly consumes a 656-byte FP8 KV cache (512 e4m3 nope + 4 fp32 group scales +
    64 bf16 rope) together with a BF16 (128 bf16) or FP8-packed (128 e4m3 + 1 fp32
    scale) low-rank auxiliary cache without materializing a wide BF16 copy.

    Negative or out-of-range indices are skipped; a query with no valid keys yields 0.

    Args:
        q: BFloat16 queries of shape ``[T, 64, 704]`` (``[q_c | q_lowrank | q_rope]``),
            or ``[T, 64, 640]`` when ``q_rope`` is passed separately. Last dim must be
            contiguous and row/token strides 16-byte aligned.
        kv_cache: Contiguous uint8 FP8 KV cache whose last dimension is ``656`` bytes
            (e.g., ``[N_kv, 656]`` or ``[pages, page_size, 1, 656]``).
        lowrank_cache: Auxiliary low-rank cache with matching ``N_kv`` rows:
            either ``bfloat16`` with last dim ``128`` (16-byte aligned base pointer
            and row stride), or ``uint8`` / ``float8_e4m3fn`` with last dim
            ``>= 132`` bytes (128 e4m3 elements followed by 1 fp32 scale). Rows with
            16-byte aligned base pointer and row stride ``>= 144`` bytes (e.g.
            ``144`` bytes/row) use the optimized 16B-aligned decode path; 4-byte
            aligned compact rows (e.g. ``132`` bytes/row) automatically dispatch to
            the legacy compatibility path.
        indices: Contiguous int32 ``[T, K]`` KV slot indices.
        softmax_scale: Finite positive scale applied to ``Q K^T`` logits (not sink).
        topk_lengths: Optional contiguous int32 ``[T]`` valid key counts per token.
        attn_sink: Optional contiguous float32 ``[64]`` per-head attention sink logits.
        q_rope: Optional bfloat16 ``[T, 64, 64]`` rotary query slice.
        out: Optional contiguous bfloat16 ``[T, 64, 640]`` output buffer.
        use_pdl: Enable Programmatic Dependent Launch (on by default).
        evict_first: Optional L2 cache hint override for KV gathers. Defaults to
            ``False`` on the 16B-aligned decode path and ``T <= 128`` on the legacy
            132B compatibility path.
        l2_swizzle: Enable wave-round-robin token swizzle for multi-token batches
            (improves L2 reuse across speculative verify tokens).
        max_ctas: Optional CTA cap (``0`` uses the built-in exact-split heuristic).

    Returns:
        Contiguous bfloat16 tensor of shape ``[T, 64, 640]`` (or ``out`` if provided).

    Note:
        When split-KV is active, the temporary accumulation workspace is allocated
        through PyTorch's CUDA caching allocator (compatible with multi-stream
        execution and CUDA graph capture/replay).
    """
    return halops_kernel.decode_wide_sparse_mla(
        q,
        kv_cache,
        lowrank_cache,
        indices,
        softmax_scale,
        topk_lengths,
        attn_sink,
        q_rope,
        out,
        use_pdl,
        evict_first=evict_first,
        l2_swizzle=l2_swizzle,
        max_ctas=max_ctas,
    )


def prefill_wide_sparse_mla(
    q: torch.Tensor,
    k_c: torch.Tensor,
    k_lowrank: torch.Tensor,
    k_rope: torch.Tensor,
    indices: torch.Tensor,
    softmax_scale: float,
    topk_lengths: Optional[torch.Tensor] = None,
    attn_sink: Optional[torch.Tensor] = None,
    q_rope: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    use_pdl: bool = True,
    *,
    max_ctas: int = 0,
) -> torch.Tensor:
    """Wide sparse MLA native BF16 prefill attention (h_q=64, d_qk=704, d_v=640).

    Directly reads separate (optionally strided) BF16 ``k_c``, ``k_lowrank``, and
    ``k_rope`` tensors via a 4-stage 3-TMA-warp pipeline without materializing a
    concatenated ``[N_kv, 704]`` buffer.

    Args:
        q: BFloat16 queries of shape ``[T, 64, 704]`` (or ``[T, 64, 640]`` with
            ``q_rope``). Last dim must be contiguous and strides 16-byte aligned.
        k_c: BFloat16 ``[N_kv, 512]`` latent key/value matrix (may be a strided slice
            such as ``kv[:, :512]`` with 16-byte aligned row stride).
        k_lowrank: BFloat16 ``[N_kv, 128]`` low-rank auxiliary key/value matrix.
        k_rope: BFloat16 ``[N_kv, 64]`` rotary key matrix (may be a strided slice
            such as ``kv[:, 512:]`` with 16-byte aligned row stride).
        indices: Contiguous int32 ``[T, K]`` KV row indices.
        softmax_scale: Finite positive scale applied to ``Q K^T`` logits.
        topk_lengths: Optional contiguous int32 ``[T]`` valid key counts per token.
        attn_sink: Optional contiguous float32 ``[64]`` per-head attention sink logits.
        q_rope: Optional bfloat16 ``[T, 64, 64]`` rotary query slice.
        out: Optional contiguous bfloat16 ``[T, 64, 640]`` output buffer.
        use_pdl: Enable Programmatic Dependent Launch (on by default).
        max_ctas: Optional CTA cap (``0`` uses the built-in heuristic).

    Returns:
        Contiguous bfloat16 tensor of shape ``[T, 64, 640]`` (or ``out`` if provided).
    """
    return halops_kernel.prefill_wide_sparse_mla(
        q,
        k_c,
        k_lowrank,
        k_rope,
        indices,
        softmax_scale,
        topk_lengths,
        attn_sink,
        q_rope,
        out,
        use_pdl,
        max_ctas=max_ctas,
    )


def gather_unpack_lowrank_128(
    lowrank_buf: torch.Tensor,
    row_map: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Gather and unpack 128-dim FP8 (132/144 B/row) or BF16 low-rank rows to BF16.

    Args:
        lowrank_buf: Source low-rank buffer on CUDA (``>= 2D``, contiguous last dim):
            either ``bfloat16`` with last dim ``128``, or ``uint8`` / ``float8_e4m3fn``
            with last dim ``>= 132`` bytes (128 e4m3 values + 1 fp32 scale).
        row_map: Optional contiguous int32 row indices into ``lowrank_buf``.
            Out-of-range or negative entries produce zero rows. When omitted, all
            rows are unpacked in place order.

    Returns:
        Contiguous bfloat16 tensor of shape ``[n, 128]``.
    """
    return halops_kernel.gather_unpack_lowrank_128(lowrank_buf, row_map)
