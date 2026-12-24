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

import math

import pytest
import torch

from halops import (
    gather_unpack_lowrank_128,
    decode_wide_sparse_mla,
    decode_wide_sparse_mla_fp4,
    prefill_wide_sparse_mla,
)

HEADS = 64
D_NOPE = 512
D_LOWRANK = 128
D_ROPE = 64
D_V = D_NOPE + D_LOWRANK  # 640
D_QK = D_V + D_ROPE  # 704
FP8_KV_ROW_BYTES = 656
FP8_LOWRANK_ROW_BYTES = 144
SCALE = 1.0 / math.sqrt(D_QK)

WIDE_BF16_ATOL = 2e-2
WIDE_BF16_RTOL = 2e-2
WIDE_FP8_ATOL = 3e-2
WIDE_FP8_RTOL = 3e-2
UNPACK_ATOL = 1e-2
UNPACK_RTOL = 1e-2


def _make_fp8_kv_cache(n_pool: int):
    """Build packed 656-byte FP8 KV cache and its BF16-dequantized reference."""
    nope_f32 = torch.randn(n_pool, D_NOPE, dtype=torch.float32) * 0.5
    groups = nope_f32.view(n_pool, 4, 128)
    amax = groups.abs().amax(dim=-1).clamp(min=1e-6)
    scales = (amax / 448.0).to(torch.float32)
    q_fp8 = (groups / scales.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    rope_bf16 = torch.randn(n_pool, D_ROPE, dtype=torch.bfloat16) * 0.5

    kv_u8 = torch.empty(n_pool, FP8_KV_ROW_BYTES, dtype=torch.uint8)
    kv_u8[:, :512] = q_fp8.view(torch.uint8).reshape(n_pool, 512)
    kv_u8[:, 512:528] = scales.contiguous().view(torch.uint8).reshape(n_pool, 16)
    kv_u8[:, 528:656] = rope_bf16.contiguous().view(torch.uint8).reshape(n_pool, 128)

    nope_deq = (
        (q_fp8.float() * scales.to(torch.bfloat16).float().unsqueeze(-1))
        .reshape(n_pool, D_NOPE)
        .to(torch.bfloat16)
    )
    return kv_u8, nope_deq, rope_bf16


def _make_fp8_lowrank_cache(
    n_pool: int, dtype=torch.uint8, row_bytes: int = FP8_LOWRANK_ROW_BYTES
):
    """Build FP8 lowrank cache (128 e4m3 + 1 fp32 scale + optional padding) and ref."""
    z_f32 = torch.randn(n_pool, D_LOWRANK, dtype=torch.float32) * 0.5
    amax = z_f32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    scale = (amax / 448.0).to(torch.float32)
    q_fp8 = (z_f32 / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

    buf = torch.zeros(n_pool, row_bytes, dtype=torch.uint8)
    buf[:, :128] = q_fp8.view(torch.uint8)
    buf[:, 128:132] = scale.contiguous().view(torch.uint8)
    if dtype == torch.float8_e4m3fn:
        buf = buf.view(torch.float8_e4m3fn)
    z_ref = (q_fp8.float() * scale.to(torch.bfloat16).float()).to(torch.bfloat16)
    return buf, z_ref


def _reference_wide_sparse_mla(
    q_full: torch.Tensor,
    k_c: torch.Tensor,
    k_z: torch.Tensor,
    k_rope: torch.Tensor,
    indices: torch.Tensor,
    softmax_scale: float,
    topk_lengths: torch.Tensor | None = None,
    attn_sink: torch.Tensor | None = None,
) -> torch.Tensor:
    """FP32 reference attention over BF16-dequantized wide keys."""
    t_len = q_full.shape[0]
    n_kv = k_c.shape[0]
    out = torch.zeros(t_len, HEADS, D_V, dtype=torch.bfloat16, device=q_full.device)
    k_full = torch.cat([k_c, k_z, k_rope], dim=-1).float()
    v_full = k_full[:, :D_V]

    for t in range(t_len):
        idx_row = indices[t]
        if topk_lengths is not None:
            valid_len = max(0, min(int(topk_lengths[t].item()), idx_row.numel()))
            idx_row = idx_row[:valid_len]
        keep = idx_row[(idx_row >= 0) & (idx_row < n_kv)].long()
        if keep.numel() == 0:
            continue
        kt = k_full[keep]
        vt = v_full[keep]
        logits = (q_full[t].float() @ kt.T) * softmax_scale
        if attn_sink is not None:
            m = torch.maximum(logits.amax(dim=-1), attn_sink.float())
            p = torch.exp(logits - m[:, None])
            denom = p.sum(dim=-1) + torch.exp(attn_sink.float() - m)
        else:
            m = logits.amax(dim=-1)
            p = torch.exp(logits - m[:, None])
            denom = p.sum(dim=-1)
        out[t] = ((p @ vt) / denom[:, None]).to(torch.bfloat16)
    return out


@pytest.mark.parametrize(
    "t_len,k_width,n_pool,use_sink,var_len",
    [
        (1, 32, 256, False, False),
        (1, 2048, 4096, True, False),
        (4, 2176, 4096, True, True),
        (7, 512, 2048, False, True),
        (48, 256, 2048, True, True),
        (128, 128, 1024, False, False),
        (152, 128, 1024, True, False),
        (160, 128, 1024, True, True),
        (320, 64, 1024, False, True),
    ],
)
def test_decode_wide_sparse_mla_bf16_lowrank(t_len, k_width, n_pool, use_sink, var_len):
    q = torch.randn(t_len, HEADS, D_QK, dtype=torch.bfloat16) * 0.5
    kv_u8, k_c_ref, k_rope_ref = _make_fp8_kv_cache(n_pool)
    z_bf16 = torch.randn(n_pool, D_LOWRANK, dtype=torch.bfloat16) * 0.5
    indices = torch.randint(0, n_pool, (t_len, k_width), dtype=torch.int32)
    topk_len = (
        torch.randint(1, k_width + 1, (t_len,), dtype=torch.int32) if var_len else None
    )
    sink = torch.randn(HEADS, dtype=torch.float32) * 0.5 if use_sink else None

    out = decode_wide_sparse_mla(
        q, kv_u8, z_bf16, indices, SCALE, topk_lengths=topk_len, attn_sink=sink
    )
    ref = _reference_wide_sparse_mla(
        q, k_c_ref, z_bf16, k_rope_ref, indices, SCALE, topk_len, sink
    )
    torch.testing.assert_close(out, ref, atol=WIDE_FP8_ATOL, rtol=WIDE_FP8_RTOL)


@pytest.mark.parametrize("z_dtype", [torch.uint8, torch.float8_e4m3fn])
@pytest.mark.parametrize(
    "t_len,k_width,n_pool",
    [
        (1, 64, 512),
        (6, 2176, 4096),
        (48, 256, 2048),
        (160, 128, 1024),
    ],
)
def test_decode_wide_sparse_mla_fp8_lowrank(z_dtype, t_len, k_width, n_pool):
    q = torch.randn(t_len, HEADS, D_QK, dtype=torch.bfloat16) * 0.5
    kv_u8, k_c_ref, k_rope_ref = _make_fp8_kv_cache(n_pool)
    z_fp8, z_ref = _make_fp8_lowrank_cache(n_pool, dtype=z_dtype)
    indices = torch.randint(0, n_pool, (t_len, k_width), dtype=torch.int32)
    topk_len = torch.randint(1, k_width + 1, (t_len,), dtype=torch.int32)
    sink = torch.randn(HEADS, dtype=torch.float32) * 0.5

    out = decode_wide_sparse_mla(
        q, kv_u8, z_fp8, indices, SCALE, topk_lengths=topk_len, attn_sink=sink
    )
    ref = _reference_wide_sparse_mla(
        q, k_c_ref, z_ref, k_rope_ref, indices, SCALE, topk_len, sink
    )
    torch.testing.assert_close(out, ref, atol=WIDE_FP8_ATOL, rtol=WIDE_FP8_RTOL)


@pytest.mark.parametrize(
    "use_q_rope,paged_kv,prealloc_out,use_pdl,evict_first,l2_swizzle,max_ctas",
    [
        (True, False, False, True, None, True, 0),
        (False, True, True, False, True, False, 0),
        (True, True, True, True, False, True, 8),
    ],
)
def test_decode_wide_sparse_mla_options(
    use_q_rope, paged_kv, prealloc_out, use_pdl, evict_first, l2_swizzle, max_ctas
):
    t_len, k_width, pages, page_size = 12, 128, 8, 64
    n_pool = pages * page_size
    q_full = torch.randn(t_len, HEADS, D_QK, dtype=torch.bfloat16) * 0.5
    kv_u8, k_c_ref, k_rope_ref = _make_fp8_kv_cache(n_pool)
    z_fp8, z_ref = _make_fp8_lowrank_cache(n_pool)
    indices = torch.randint(0, n_pool, (t_len, k_width), dtype=torch.int32)

    q_in = q_full[:, :, :D_V].contiguous() if use_q_rope else q_full
    q_rope_in = q_full[:, :, D_V:].contiguous() if use_q_rope else None
    kv_in = kv_u8.view(pages, page_size, 1, FP8_KV_ROW_BYTES) if paged_kv else kv_u8
    out_buf = (
        torch.empty(t_len, HEADS, D_V, dtype=torch.bfloat16) if prealloc_out else None
    )

    out = decode_wide_sparse_mla(
        q_in,
        kv_in,
        z_fp8,
        indices,
        SCALE,
        q_rope=q_rope_in,
        out=out_buf,
        use_pdl=use_pdl,
        evict_first=evict_first,
        l2_swizzle=l2_swizzle,
        max_ctas=max_ctas,
    )
    if prealloc_out:
        assert out.data_ptr() == out_buf.data_ptr()
    ref = _reference_wide_sparse_mla(q_full, k_c_ref, z_ref, k_rope_ref, indices, SCALE)
    torch.testing.assert_close(out, ref, atol=WIDE_FP8_ATOL, rtol=WIDE_FP8_RTOL)


@pytest.mark.parametrize("fp8_z", [False, True])
def test_decode_wide_sparse_mla_edge_cases(fp8_z):
    n_pool = 128
    kv_u8, k_c_ref, k_rope_ref = _make_fp8_kv_cache(n_pool)
    if fp8_z:
        z_in, z_ref = _make_fp8_lowrank_cache(n_pool)
    else:
        z_in = torch.randn(n_pool, D_LOWRANK, dtype=torch.bfloat16) * 0.5
        z_ref = z_in

    # T = 0
    q0 = torch.empty(0, HEADS, D_QK, dtype=torch.bfloat16)
    idx0 = torch.empty(0, 64, dtype=torch.int32)
    out0 = decode_wide_sparse_mla(q0, kv_u8, z_in, idx0, SCALE)
    assert out0.shape == (0, HEADS, D_V)

    # K = 0
    q2 = torch.randn(2, HEADS, D_QK, dtype=torch.bfloat16)
    idx_empty = torch.empty(2, 0, dtype=torch.int32)
    out_empty = decode_wide_sparse_mla(q2, kv_u8, z_in, idx_empty, SCALE)
    assert torch.equal(out_empty, torch.zeros_like(out_empty))

    # Mix of all -1, out-of-range, topk_len == 0, and partial valid rows
    q4 = torch.randn(4, HEADS, D_QK, dtype=torch.bfloat16) * 0.5
    indices = torch.full((4, 64), -1, dtype=torch.int32)
    indices[1, :10] = torch.arange(10, dtype=torch.int32)
    indices[1, 10:15] = n_pool + 5
    indices[2, :20] = torch.arange(20, dtype=torch.int32)
    indices[3, :40] = torch.arange(40, dtype=torch.int32)
    topk_len = torch.tensor([64, 64, 0, 17], dtype=torch.int32)
    sink = torch.randn(HEADS, dtype=torch.float32)

    out4 = decode_wide_sparse_mla(
        q4, kv_u8, z_in, indices, SCALE, topk_lengths=topk_len, attn_sink=sink
    )
    ref4 = _reference_wide_sparse_mla(
        q4, k_c_ref, z_ref, k_rope_ref, indices, SCALE, topk_len, sink
    )
    assert torch.equal(out4[0], torch.zeros_like(out4[0]))
    assert torch.equal(out4[2], torch.zeros_like(out4[2]))
    torch.testing.assert_close(out4, ref4, atol=WIDE_FP8_ATOL, rtol=WIDE_FP8_RTOL)


@pytest.mark.parametrize("fp8_z", [False, True])
def test_decode_wide_sparse_mla_cuda_graph(fp8_z):
    t_len, k_width, n_pool = 24, 128, 512
    q = torch.randn(t_len, HEADS, D_QK, dtype=torch.bfloat16) * 0.5
    kv_u8, _, _ = _make_fp8_kv_cache(n_pool)
    z_in = (
        _make_fp8_lowrank_cache(n_pool)[0]
        if fp8_z
        else torch.randn(n_pool, D_LOWRANK, dtype=torch.bfloat16) * 0.5
    )
    indices = torch.randint(0, n_pool, (t_len, k_width), dtype=torch.int32)
    topk_len = torch.randint(1, k_width + 1, (t_len,), dtype=torch.int32)
    sink = torch.randn(HEADS, dtype=torch.float32) * 0.5
    out_eager = decode_wide_sparse_mla(
        q, kv_u8, z_in, indices, SCALE, topk_lengths=topk_len, attn_sink=sink
    )

    out_graph = torch.empty_like(out_eager)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        decode_wide_sparse_mla(
            q,
            kv_u8,
            z_in,
            indices,
            SCALE,
            topk_lengths=topk_len,
            attn_sink=sink,
            out=out_graph,
        )
    out_graph.zero_()
    g.replay()
    torch.testing.assert_close(out_graph, out_eager, atol=0.0, rtol=0.0)


@pytest.mark.parametrize(
    "t_len,k_width,n_kv,strided_kv,use_sink,var_len",
    [
        (1, 32, 256, False, False, False),
        (7, 256, 1024, True, True, True),
        (64, 512, 2048, True, True, True),
        (152, 128, 1024, True, False, False),
        (256, 128, 1024, True, True, True),
        (512, 256, 1024, True, True, False),
        (512, 300, 1024, True, True, True),
        (600, 512, 2048, False, False, False),
    ],
)
def test_prefill_wide_sparse_mla(t_len, k_width, n_kv, strided_kv, use_sink, var_len):
    q = torch.randn(t_len, HEADS, D_QK, dtype=torch.bfloat16) * 0.5
    if strided_kv:
        kv_packed = torch.randn(n_kv, D_NOPE + D_ROPE, dtype=torch.bfloat16) * 0.5
        k_c = kv_packed[:, :D_NOPE]
        k_rope = kv_packed[:, D_NOPE:]
    else:
        k_c = torch.randn(n_kv, D_NOPE, dtype=torch.bfloat16) * 0.5
        k_rope = torch.randn(n_kv, D_ROPE, dtype=torch.bfloat16) * 0.5
    k_lowrank = torch.randn(n_kv, D_LOWRANK, dtype=torch.bfloat16) * 0.5
    indices = torch.randint(0, n_kv, (t_len, k_width), dtype=torch.int32)
    topk_len = (
        torch.randint(0, k_width + 1, (t_len,), dtype=torch.int32) if var_len else None
    )
    if var_len and t_len >= 512:
        topk_len[0] = 0
        topk_len[1] = 33
        indices[2, :] = -1
    sink = torch.randn(HEADS, dtype=torch.float32) * 0.5 if use_sink else None

    out = prefill_wide_sparse_mla(
        q, k_c, k_lowrank, k_rope, indices, SCALE, topk_lengths=topk_len, attn_sink=sink
    )
    ref = _reference_wide_sparse_mla(
        q, k_c, k_lowrank, k_rope, indices, SCALE, topk_len, sink
    )
    torch.testing.assert_close(out, ref, atol=WIDE_BF16_ATOL, rtol=WIDE_BF16_RTOL)


def test_prefill_wide_sparse_mla_options_and_edges():
    n_kv = 256
    kv_packed = torch.randn(n_kv, D_NOPE + D_ROPE, dtype=torch.bfloat16) * 0.5
    k_c, k_rope = kv_packed[:, :D_NOPE], kv_packed[:, D_NOPE:]
    k_lowrank = torch.randn(n_kv, D_LOWRANK, dtype=torch.bfloat16) * 0.5

    # T = 0
    q0 = torch.empty(0, HEADS, D_QK, dtype=torch.bfloat16)
    idx0 = torch.empty(0, 64, dtype=torch.int32)
    assert prefill_wide_sparse_mla(q0, k_c, k_lowrank, k_rope, idx0, SCALE).shape == (
        0,
        HEADS,
        D_V,
    )

    # K = 0
    q2 = torch.randn(2, HEADS, D_QK, dtype=torch.bfloat16)
    out_empty = prefill_wide_sparse_mla(
        q2, k_c, k_lowrank, k_rope, torch.empty(2, 0, dtype=torch.int32), SCALE
    )
    assert torch.equal(out_empty, torch.zeros_like(out_empty))

    # Separate q_rope, preallocated out, use_pdl=False, and all -1 / OOB indices
    q_full = torch.randn(4, HEADS, D_QK, dtype=torch.bfloat16) * 0.5
    indices = torch.full((4, 64), -1, dtype=torch.int32)
    indices[1, :15] = torch.arange(15, dtype=torch.int32)
    indices[2, :10] = n_kv + 3
    indices[3, :33] = torch.arange(33, dtype=torch.int32)
    out_buf = torch.empty(4, HEADS, D_V, dtype=torch.bfloat16)

    out = prefill_wide_sparse_mla(
        q_full[:, :, :D_V].contiguous(),
        k_c,
        k_lowrank,
        k_rope,
        indices,
        SCALE,
        q_rope=q_full[:, :, D_V:].contiguous(),
        out=out_buf,
        use_pdl=False,
        max_ctas=8,
    )
    assert out.data_ptr() == out_buf.data_ptr()
    ref = _reference_wide_sparse_mla(q_full, k_c, k_lowrank, k_rope, indices, SCALE)
    assert torch.equal(out[0], torch.zeros_like(out[0]))
    assert torch.equal(out[2], torch.zeros_like(out[2]))
    torch.testing.assert_close(out, ref, atol=WIDE_BF16_ATOL, rtol=WIDE_BF16_RTOL)


@pytest.mark.parametrize("src_mode", ["fp8_u8_132", "fp8_u8_144", "fp8_e4m3", "bf16"])
@pytest.mark.parametrize("use_row_map", [False, True])
def test_gather_unpack_lowrank_128(src_mode, use_row_map):
    n_src = 256
    if src_mode == "fp8_u8_132":
        src, ref_all = _make_fp8_lowrank_cache(n_src, dtype=torch.uint8, row_bytes=132)
    elif src_mode == "fp8_u8_144":
        src, ref_all = _make_fp8_lowrank_cache(n_src, dtype=torch.uint8, row_bytes=144)
    elif src_mode == "fp8_e4m3":
        src, ref_all = _make_fp8_lowrank_cache(
            n_src, dtype=torch.float8_e4m3fn, row_bytes=144
        )
    else:
        src = torch.randn(n_src, D_LOWRANK, dtype=torch.bfloat16) * 0.5
        ref_all = src

    if use_row_map:
        row_map = torch.tensor([0, 7, -1, n_src + 5, 255, 13], dtype=torch.int32)
        out = gather_unpack_lowrank_128(src, row_map)
        expected = torch.zeros(row_map.numel(), D_LOWRANK, dtype=torch.bfloat16)
        valid = (row_map >= 0) & (row_map < n_src)
        expected[valid] = ref_all[row_map[valid].long()]
    else:
        out = gather_unpack_lowrank_128(src)
        expected = ref_all

    if src_mode == "bf16":
        assert torch.equal(out, expected)
    else:
        torch.testing.assert_close(out, expected, atol=UNPACK_ATOL, rtol=UNPACK_RTOL)

    # Empty row_map
    empty_out = gather_unpack_lowrank_128(src, torch.empty(0, dtype=torch.int32))
    assert empty_out.shape == (0, D_LOWRANK)


@pytest.mark.parametrize(
    "case,match",
    [
        ("bad_q_dtype", "q must be bfloat16"),
        ("bad_q_dim", "q must have shape"),
        ("bad_scale", "softmax_scale must be finite and positive"),
        ("bad_kv_width", "kv_cache must be contiguous uint8 with last dim 656"),
        ("bad_z_rows", "lowrank_cache row count must match kv_cache row count"),
        ("bad_z_fp8_bytes", "FP8 lowrank_cache must have >= 132 bytes"),
        ("bad_z_fp8_align", "16-byte aligned"),
        ("bad_indices_dtype", "indices must be contiguous int32"),
        ("bad_sink_shape", "attn_sink must be contiguous float32"),
    ],
)
def test_decode_wide_sparse_mla_invalid_inputs(case, match):
    q = torch.randn(2, HEADS, D_QK, dtype=torch.bfloat16)
    kv = torch.zeros(64, FP8_KV_ROW_BYTES, dtype=torch.uint8)
    z = torch.zeros(64, D_LOWRANK, dtype=torch.bfloat16)
    idx = torch.zeros(2, 32, dtype=torch.int32)
    scale = SCALE
    sink = None

    if case == "bad_q_dtype":
        q = q.float()
    elif case == "bad_q_dim":
        q = torch.randn(2, HEADS, 576, dtype=torch.bfloat16)
    elif case == "bad_scale":
        scale = 0.0
    elif case == "bad_kv_width":
        kv = torch.zeros(64, 584, dtype=torch.uint8)
    elif case == "bad_z_rows":
        z = torch.zeros(32, D_LOWRANK, dtype=torch.bfloat16)
    elif case == "bad_z_fp8_bytes":
        z = torch.zeros(64, 128, dtype=torch.uint8)
    elif case == "bad_z_fp8_align":
        z = torch.zeros(64, 132, dtype=torch.uint8)
    elif case == "bad_indices_dtype":
        idx = idx.long()
    elif case == "bad_sink_shape":
        sink = torch.zeros(32, dtype=torch.float32)

    with pytest.raises(RuntimeError, match=match):
        decode_wide_sparse_mla(q, kv, z, idx, scale, attn_sink=sink)


def test_gather_unpack_lowrank_128_misaligned_rejected():
    with pytest.raises(RuntimeError, match="4-byte aligned"):
        gather_unpack_lowrank_128(torch.zeros(8, 133, dtype=torch.uint8))
    bf16_unaligned = torch.zeros(8, 130, dtype=torch.bfloat16)[:, :D_LOWRANK]
    with pytest.raises(RuntimeError, match="8-byte aligned"):
        gather_unpack_lowrank_128(bf16_unaligned)


def test_non_exact_max_splits_boundary():
    torch.manual_seed(7)
    T, K, num_pool, max_ctas = 3, 6144, 256, 191
    q = torch.randn(T, HEADS, D_QK, dtype=torch.bfloat16) * 0.25
    kv_fp8, k_c_ref, k_rope_ref = _make_fp8_kv_cache(num_pool)
    z_bf16 = torch.randn(num_pool, D_LOWRANK, dtype=torch.bfloat16) * 0.25
    indices = torch.randint(0, num_pool, (T, K), dtype=torch.int32)
    ref = _reference_wide_sparse_mla(q, k_c_ref, z_bf16, k_rope_ref, indices, SCALE)

    out_dec = decode_wide_sparse_mla(
        q, kv_fp8, z_bf16, indices, SCALE, max_ctas=max_ctas
    )
    torch.testing.assert_close(out_dec, ref, atol=WIDE_FP8_ATOL, rtol=WIDE_FP8_RTOL)

    out_pre = prefill_wide_sparse_mla(
        q, k_c_ref, z_bf16, k_rope_ref, indices, SCALE, max_ctas=max_ctas
    )
    torch.testing.assert_close(out_pre, ref, atol=WIDE_BF16_ATOL, rtol=WIDE_BF16_RTOL)


def test_decode_cuda_graph_and_multistream():
    torch.manual_seed(11)
    T, K, num_pool = 4, 512, 256
    q = torch.randn(T, HEADS, D_QK, dtype=torch.bfloat16) * 0.25
    kv_fp8, k_c_ref, k_rope_ref = _make_fp8_kv_cache(num_pool)
    z_bf16 = torch.randn(num_pool, D_LOWRANK, dtype=torch.bfloat16) * 0.25
    indices = torch.randint(0, num_pool, (T, K), dtype=torch.int32)
    out = torch.empty(T, HEADS, D_V, dtype=torch.bfloat16)
    ref = _reference_wide_sparse_mla(q, k_c_ref, z_bf16, k_rope_ref, indices, SCALE)

    decode_wide_sparse_mla(q, kv_fp8, z_bf16, indices, SCALE, out=out, max_ctas=16)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        decode_wide_sparse_mla(q, kv_fp8, z_bf16, indices, SCALE, out=out, max_ctas=16)

    q_big = torch.randn(8, HEADS, D_QK, dtype=torch.bfloat16) * 0.25
    idx_big = torch.randint(0, num_pool, (8, 2048), dtype=torch.int32)
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(s1):
        out1 = decode_wide_sparse_mla(
            q_big, kv_fp8, z_bf16, idx_big, SCALE, max_ctas=200
        )
    with torch.cuda.stream(s2):
        out2 = decode_wide_sparse_mla(
            q_big, kv_fp8, z_bf16, idx_big, SCALE, max_ctas=200
        )
    torch.cuda.synchronize()
    torch.testing.assert_close(out1, out2, atol=0.0, rtol=0.0)

    out.zero_()
    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out, ref, atol=WIDE_FP8_ATOL, rtol=WIDE_FP8_RTOL)


@pytest.mark.parametrize(
    "t_len,k_width,n_pool,use_sink,var_len",
    [
        (1, 32, 256, False, False),
        (1, 2048, 4096, True, False),
        (7, 2176, 4096, True, True),
        (64, 512, 2048, True, True),
        (160, 128, 1024, False, False),
        (320, 64, 1024, True, True),
    ],
)
def test_decode_wide_sparse_mla_fp8_tma_144b(t_len, k_width, n_pool, use_sink, var_len):
    q = torch.randn(t_len, HEADS, D_QK, dtype=torch.bfloat16) * 0.5
    kv_u8, k_c_ref, k_rope_ref = _make_fp8_kv_cache(n_pool)
    z_u8, z_ref = _make_fp8_lowrank_cache(n_pool, dtype=torch.uint8, row_bytes=144)
    z_e4m3 = z_u8.view(torch.float8_e4m3fn)
    indices = torch.randint(0, n_pool, (t_len, k_width), dtype=torch.int32)
    topk_len = (
        torch.randint(1, k_width + 1, (t_len,), dtype=torch.int32) if var_len else None
    )
    sink = torch.randn(HEADS, dtype=torch.float32) * 0.5 if use_sink else None

    ref = _reference_wide_sparse_mla(
        q, k_c_ref, z_ref, k_rope_ref, indices, SCALE, topk_len, sink
    )
    out_u8 = decode_wide_sparse_mla(
        q, kv_u8, z_u8, indices, SCALE, topk_lengths=topk_len, attn_sink=sink
    )
    out_e4m3 = decode_wide_sparse_mla(
        q, kv_u8, z_e4m3, indices, SCALE, topk_lengths=topk_len, attn_sink=sink
    )

    torch.testing.assert_close(out_u8, ref, atol=WIDE_FP8_ATOL, rtol=WIDE_FP8_RTOL)
    torch.testing.assert_close(out_e4m3, out_u8, atol=0.0, rtol=0.0)


def test_decode_wide_sparse_mla_fp8_tma_144b_edges():
    n_pool = 256
    kv_u8, k_c_ref, k_rope_ref = _make_fp8_kv_cache(n_pool)
    z_144, z_ref = _make_fp8_lowrank_cache(n_pool, dtype=torch.uint8, row_bytes=144)

    q_full = torch.randn(4, HEADS, D_QK, dtype=torch.bfloat16) * 0.5
    q_cz = q_full[..., :D_V].contiguous()
    q_rp = q_full[..., D_V:].contiguous()
    indices = torch.randint(-8, n_pool + 8, (4, 128), dtype=torch.int32)
    indices[2, :] = -1
    ref = _reference_wide_sparse_mla(q_full, k_c_ref, z_ref, k_rope_ref, indices, SCALE)

    out_paged = decode_wide_sparse_mla(
        q_cz, kv_u8, z_144.view(16, 16, 1, 144), indices, SCALE, q_rope=q_rp
    )
    out_strided = decode_wide_sparse_mla(
        q_cz, kv_u8, z_144[:, :132], indices, SCALE, q_rope=q_rp
    )
    torch.testing.assert_close(out_paged, ref, atol=WIDE_FP8_ATOL, rtol=WIDE_FP8_RTOL)
    torch.testing.assert_close(out_strided, out_paged, atol=0.0, rtol=0.0)
    assert torch.all(out_paged[2] == 0)

    row_map = torch.tensor([-1, 0, 17, n_pool, 255], dtype=torch.int32)
    unp_144 = gather_unpack_lowrank_128(z_144, row_map)
    expected = torch.zeros(5, D_LOWRANK, dtype=torch.bfloat16)
    expected[1] = z_ref[0]
    expected[2] = z_ref[17]
    expected[4] = z_ref[255]
    torch.testing.assert_close(unp_144, expected, atol=UNPACK_ATOL, rtol=UNPACK_RTOL)


@pytest.mark.parametrize(
    "t_len,k_width,n_kv,max_ctas",
    [
        (1, 2176, 4096, 0),
        (4, 2176, 4096, 0),
        (19, 2176, 8192, 32),
        (16, 2176, 36864, 0),
        (180, 512, 36864, 0),
    ],
)
def test_prefill_wide_sparse_mla_split_and_large_nkv(t_len, k_width, n_kv, max_ctas):
    q = torch.randn(t_len, HEADS, D_QK, dtype=torch.bfloat16) * 0.5
    k_c = torch.randn(n_kv, D_NOPE, dtype=torch.bfloat16) * 0.5
    k_lowrank = torch.randn(n_kv, D_LOWRANK, dtype=torch.bfloat16) * 0.5
    k_rope = torch.randn(n_kv, D_ROPE, dtype=torch.bfloat16) * 0.5
    indices = torch.randint(0, n_kv, (t_len, k_width), dtype=torch.int32)
    topk_len = torch.randint(0, k_width + 1, (t_len,), dtype=torch.int32)
    topk_len[0] = 0
    if t_len > 2:
        topk_len[1] = 17
        topk_len[2] = 65
    sink = torch.randn(HEADS, dtype=torch.float32) * 0.3

    out = prefill_wide_sparse_mla(
        q,
        k_c,
        k_lowrank,
        k_rope,
        indices,
        SCALE,
        topk_lengths=topk_len,
        attn_sink=sink,
        max_ctas=max_ctas,
    )
    ref = _reference_wide_sparse_mla(
        q, k_c, k_lowrank, k_rope, indices, SCALE, topk_len, sink
    )
    assert torch.equal(out[0], torch.zeros_like(out[0]))
    torch.testing.assert_close(out, ref, atol=WIDE_BF16_ATOL, rtol=WIDE_BF16_RTOL)


def test_gather_unpack_lowrank_128_vectorized_strides():
    n_src = 97
    z_fp8_160, z_ref = _make_fp8_lowrank_cache(n_src, dtype=torch.uint8, row_bytes=160)
    out_fp8 = gather_unpack_lowrank_128(z_fp8_160[:, :144])
    torch.testing.assert_close(out_fp8, z_ref, atol=UNPACK_ATOL, rtol=UNPACK_RTOL)

    bf16_272 = torch.randn(n_src, D_LOWRANK + 8, dtype=torch.bfloat16) * 0.5
    assert torch.equal(
        gather_unpack_lowrank_128(bf16_272[:, :D_LOWRANK]),
        bf16_272[:, :D_LOWRANK],
    )

    # 8-byte aligned (non-16-byte) BF16 stride exercises scalar/64-bit fallback
    bf16_264 = torch.randn(n_src, D_LOWRANK + 4, dtype=torch.bfloat16) * 0.5
    assert torch.equal(
        gather_unpack_lowrank_128(bf16_264[:, :D_LOWRANK]),
        bf16_264[:, :D_LOWRANK],
    )


def test_decode_wide_sparse_mla_fp8_144b_non_exact_split_cudagraph():
    torch.manual_seed(17)
    n_pool = 512
    t_len, k_width, max_ctas = 3, 2176, 17
    kv_u8, k_c_ref, k_rope_ref = _make_fp8_kv_cache(n_pool)
    z_144, z_ref = _make_fp8_lowrank_cache(n_pool, dtype=torch.uint8, row_bytes=144)
    q = torch.randn(t_len, HEADS, D_QK, dtype=torch.bfloat16) * 0.5
    indices = torch.randint(0, n_pool, (t_len, k_width), dtype=torch.int32)
    topk_len = torch.tensor([2176, 513, 0], dtype=torch.int32)
    sink = torch.randn(HEADS, dtype=torch.float32) * 0.3

    eager = decode_wide_sparse_mla(
        q,
        kv_u8,
        z_144,
        indices,
        SCALE,
        topk_lengths=topk_len,
        attn_sink=sink,
        max_ctas=max_ctas,
    )
    ref = _reference_wide_sparse_mla(
        q, k_c_ref, z_ref, k_rope_ref, indices, SCALE, topk_len, sink
    )
    assert torch.equal(eager[2], torch.zeros_like(eager[2]))
    torch.testing.assert_close(eager, ref, atol=WIDE_FP8_ATOL, rtol=WIDE_FP8_RTOL)

    out_buf = torch.empty_like(eager)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            decode_wide_sparse_mla(
                q,
                kv_u8,
                z_144,
                indices,
                SCALE,
                topk_lengths=topk_len,
                attn_sink=sink,
                out=out_buf,
                max_ctas=max_ctas,
            )
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        decode_wide_sparse_mla(
            q,
            kv_u8,
            z_144,
            indices,
            SCALE,
            topk_lengths=topk_len,
            attn_sink=sink,
            out=out_buf,
            max_ctas=max_ctas,
        )
    out_buf.zero_()
    for _ in range(3):
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_buf, eager)


@pytest.mark.parametrize("k_width", [64, 128])
@pytest.mark.parametrize("max_ctas", [0, 24])
def test_prefill_wide_sparse_mla_bn64_small_k_empty_blocks(k_width, max_ctas):
    torch.manual_seed(23 + k_width + max_ctas)
    t_len, n_kv = 16, 4096
    q = torch.randn(t_len, HEADS, D_QK, dtype=torch.bfloat16) * 0.5
    k_c = torch.randn(n_kv, D_NOPE, dtype=torch.bfloat16) * 0.5
    k_lowrank = torch.randn(n_kv, D_LOWRANK, dtype=torch.bfloat16) * 0.5
    k_rope = torch.randn(n_kv, D_ROPE, dtype=torch.bfloat16) * 0.5
    indices = torch.randint(0, n_kv, (t_len, k_width), dtype=torch.int32)
    topk_len = torch.full((t_len,), k_width, dtype=torch.int32)
    topk_len[0] = 0
    topk_len[1] = 17
    topk_len[2] = 64
    topk_len[3] = 0
    if k_width > 64:
        topk_len[4] = 65
        topk_len[5] = 1

    sink = torch.randn(HEADS, dtype=torch.float32) * 0.3
    out = prefill_wide_sparse_mla(
        q,
        k_c,
        k_lowrank,
        k_rope,
        indices,
        SCALE,
        topk_lengths=topk_len,
        attn_sink=sink,
        max_ctas=max_ctas,
    )
    ref = _reference_wide_sparse_mla(
        q, k_c, k_lowrank, k_rope, indices, SCALE, topk_len, sink
    )
    assert torch.equal(out[0], torch.zeros_like(out[0]))
    assert torch.equal(out[3], torch.zeros_like(out[3]))
    torch.testing.assert_close(out, ref, atol=WIDE_BF16_ATOL, rtol=WIDE_BF16_RTOL)


_FP4_E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    + [-0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def _hadamard64_matrix(device) -> torch.Tensor:
    h2 = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32, device=device)
    h = h2
    for _ in range(5):
        h = torch.kron(h, h2)
    return h * 0.125


def _quantize_e2m1_nibbles(x: torch.Tensor) -> torch.Tensor:
    ax = x.abs().clamp(max=6.0)
    thresholds = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
    idx = sum((ax > t).to(torch.int32) for t in thresholds)
    nib = idx | (((x < 0.0) & (idx != 0)).to(torch.int32) << 3)
    return (nib[..., 0::2] | (nib[..., 1::2] << 4)).to(torch.uint8)


def _dequant_e2m1_nibbles(packed: torch.Tensor) -> torch.Tensor:
    lut = _FP4_E2M1_LUT.to(packed.device)
    out = torch.empty(
        *packed.shape[:-1], packed.shape[-1] * 2, dtype=torch.float32, device=lut.device
    )
    out[..., 0::2] = lut[(packed & 0x0F).long()]
    out[..., 1::2] = lut[((packed >> 4) & 0x0F).long()]
    return out


def _make_fp4_kv_cache(n_pool: int):
    nope = torch.randn(n_pool, D_NOPE, dtype=torch.float32) * 0.5
    rope = torch.randn(n_pool, D_ROPE, dtype=torch.float32) * 0.5

    ts = (nope.abs().amax(dim=-1).clamp(min=1e-30) / 2688.0).contiguous()
    grp = nope.view(n_pool, 32, 16)
    s16_fp8 = (grp.abs().amax(dim=-1) / (6.0 * ts[:, None])).clamp(0.0, 448.0)
    s16_fp8 = s16_fp8.to(torch.float8_e4m3fn)
    eff = (s16_fp8.float() * ts[:, None]).clamp(min=1e-30)
    codes = _quantize_e2m1_nibbles(grp / eff[:, :, None]).reshape(n_pool, 256)
    codes = codes.contiguous()
    k_c_ref = (_dequant_e2m1_nibbles(codes).view(n_pool, 32, 16) * eff[:, :, None])
    k_c_ref = k_c_ref.reshape(n_pool, D_NOPE).to(torch.bfloat16)

    h64 = _hadamard64_matrix(nope.device)
    rgrp = (rope @ h64).to(torch.bfloat16).float().view(n_pool, 4, 16)
    rs_fp8 = (rgrp.abs().amax(dim=-1) / 6.0).clamp(min=2.0**-9, max=448.0)
    rs_fp8 = rs_fp8.to(torch.float8_e4m3fn)
    rcodes = _quantize_e2m1_nibbles(rgrp / rs_fp8.float()[:, :, None])
    rcodes = rcodes.reshape(n_pool, 32).contiguous()
    rope_packed = torch.cat(
        [rcodes.reshape(-1), rs_fp8.view(torch.uint8).reshape(-1)]
    ).contiguous()
    k_rope_h = _dequant_e2m1_nibbles(rcodes).view(n_pool, 4, 16)
    k_rope_ref = ((k_rope_h * rs_fp8.float()[:, :, None]).reshape(n_pool, D_ROPE) @ h64)
    k_rope_ref = k_rope_ref.to(torch.bfloat16)
    s16 = s16_fp8.view(torch.uint8).contiguous()
    return (codes, s16, ts, rope_packed), k_c_ref, k_rope_ref


def _make_fp4_z_cache(n_pool: int, z_mode: str):
    if z_mode == "fp8_144":
        return _make_fp8_lowrank_cache(n_pool, row_bytes=144)
    if z_mode == "fp8_132":
        return _make_fp8_lowrank_cache(n_pool, row_bytes=132)
    z = torch.randn(n_pool, D_LOWRANK, dtype=torch.bfloat16) * 0.5
    return z, z


@pytest.mark.parametrize("fp8_mma", [False, True])
@pytest.mark.parametrize("z_mode", ["bf16", "fp8_144", "fp8_132"])
@pytest.mark.parametrize(
    "t_len,k_width,n_pool,use_sink,var_len",
    [
        (1, 32, 256, False, False),
        (4, 2176, 4096, True, True),
        (144, 1920, 4096, True, True),
        (320, 64, 1024, False, True),
    ],
)
def test_decode_wide_sparse_mla_fp4_accuracy(
    fp8_mma, z_mode, t_len, k_width, n_pool, use_sink, var_len
):
    torch.manual_seed(42)
    q = torch.randn(t_len, HEADS, D_QK, dtype=torch.bfloat16) * 0.5
    fp4_kv, k_c_ref, k_rope_ref = _make_fp4_kv_cache(n_pool)
    z_in, z_ref = _make_fp4_z_cache(n_pool, z_mode)
    indices = torch.randint(0, n_pool, (t_len, k_width), dtype=torch.int32)
    topk_len = (
        torch.randint(1, k_width + 1, (t_len,), dtype=torch.int32) if var_len else None
    )
    sink = torch.randn(HEADS, dtype=torch.float32) * 0.5 if use_sink else None

    out = decode_wide_sparse_mla_fp4(
        q,
        *fp4_kv,
        z_in,
        indices,
        SCALE,
        topk_lengths=topk_len,
        attn_sink=sink,
        fp8_mma=fp8_mma,
    )
    ref = _reference_wide_sparse_mla(
        q, k_c_ref, z_ref, k_rope_ref, indices, SCALE, topk_len, sink
    )
    if fp8_mma:
        torch.testing.assert_close(out, ref, atol=9e-2, rtol=9e-2)
        if topk_len is None:
            torch.testing.assert_close(out, ref, atol=4.5e-2, rtol=4.5e-2)
        elif (topk_len >= 8).any():
            mask = topk_len >= 8
            torch.testing.assert_close(out[mask], ref[mask], atol=4.5e-2, rtol=4.5e-2)
    else:
        torch.testing.assert_close(out, ref, atol=WIDE_FP8_ATOL, rtol=WIDE_FP8_RTOL)
    if ref.float().norm() > 0:
        cos = torch.nn.functional.cosine_similarity(
            out.float().flatten(), ref.float().flatten(), dim=0
        ).item()
        assert cos > (0.9992 if fp8_mma else 0.9998), f"low cosine similarity: {cos}"


@pytest.mark.parametrize("fp8_mma", [False, True])
@pytest.mark.parametrize("z_mode", ["bf16", "fp8_144", "fp8_132"])
def test_decode_wide_sparse_mla_fp4_options_edges_and_cuda_graph(fp8_mma, z_mode):
    torch.manual_seed(23)
    n_pool = 512
    fp4_kv, k_c_ref, k_rope_ref = _make_fp4_kv_cache(n_pool)
    z_in, z_ref = _make_fp4_z_cache(n_pool, z_mode)
    sink = torch.randn(HEADS, dtype=torch.float32) * 0.5
    tol = 4.5e-2 if fp8_mma else WIDE_FP8_ATOL

    # Split q_rope, preallocated out, evict_first, l2_swizzle, use_pdl=False
    q_opt = torch.randn(8, HEADS, D_QK, dtype=torch.bfloat16) * 0.5
    idx_opt = torch.randint(0, n_pool, (8, 128), dtype=torch.int32)
    out_buf = torch.empty(8, HEADS, D_V, dtype=torch.bfloat16)
    out_opt = decode_wide_sparse_mla_fp4(
        q_opt[:, :, :D_V].contiguous(),
        *fp4_kv,
        z_in,
        idx_opt,
        SCALE,
        q_rope=q_opt[:, :, D_V:].contiguous(),
        out=out_buf,
        use_pdl=False,
        evict_first=True,
        l2_swizzle=False,
        max_ctas=8,
        fp8_mma=fp8_mma,
    )
    assert out_opt.data_ptr() == out_buf.data_ptr()
    ref_opt = _reference_wide_sparse_mla(
        q_opt, k_c_ref, z_ref, k_rope_ref, idx_opt, SCALE
    )
    torch.testing.assert_close(out_opt, ref_opt, atol=tol, rtol=tol)

    # T = 0, K = 0, and mixed -1 / OOB / topk_len == 0 / partial valid + sink
    assert decode_wide_sparse_mla_fp4(
        torch.empty(0, HEADS, D_QK, dtype=torch.bfloat16),
        *fp4_kv,
        z_in,
        torch.empty(0, 64, dtype=torch.int32),
        SCALE,
        fp8_mma=fp8_mma,
    ).shape == (0, HEADS, D_V)
    out_empty = decode_wide_sparse_mla_fp4(
        torch.randn(2, HEADS, D_QK, dtype=torch.bfloat16),
        *fp4_kv,
        z_in,
        torch.empty(2, 0, dtype=torch.int32),
        SCALE,
        fp8_mma=fp8_mma,
    )
    assert torch.equal(out_empty, torch.zeros_like(out_empty))

    q4 = torch.randn(4, HEADS, D_QK, dtype=torch.bfloat16) * 0.3
    idx4 = torch.randint(0, n_pool, (4, 128), dtype=torch.int32)
    idx4[0, :], idx4[1, :64], idx4[1, 64:], idx4[3, 17:] = -1, n_pool + 10, -5, -1
    tl4 = torch.tensor([128, 128, 0, 20], dtype=torch.int32)
    out4 = decode_wide_sparse_mla_fp4(
        q4,
        *fp4_kv,
        z_in,
        idx4,
        SCALE,
        topk_lengths=tl4,
        attn_sink=sink,
        fp8_mma=fp8_mma,
    )
    ref4 = _reference_wide_sparse_mla(
        q4, k_c_ref, z_ref, k_rope_ref, idx4, SCALE, tl4, sink
    )
    assert torch.equal(out4[:3], torch.zeros_like(out4[:3]))
    torch.testing.assert_close(out4, ref4, atol=tol, rtol=tol)

    # Non-exact split-KV + multi-stream CUDA Graph capture & replay
    q_g = torch.randn(3, HEADS, D_QK, dtype=torch.bfloat16) * 0.25
    idx_g = torch.randint(0, n_pool, (3, 2176), dtype=torch.int32)
    tl_g = torch.tensor([2176, 513, 0], dtype=torch.int32)
    eager = decode_wide_sparse_mla_fp4(
        q_g,
        *fp4_kv,
        z_in,
        idx_g,
        SCALE,
        topk_lengths=tl_g,
        attn_sink=sink,
        max_ctas=17,
        fp8_mma=fp8_mma,
    )
    ref_g = _reference_wide_sparse_mla(
        q_g, k_c_ref, z_ref, k_rope_ref, idx_g, SCALE, tl_g, sink
    )
    assert torch.equal(eager[2], torch.zeros_like(eager[2]))
    torch.testing.assert_close(eager, ref_g, atol=tol, rtol=tol)

    out_g = torch.empty_like(eager)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            decode_wide_sparse_mla_fp4(
                q_g,
                *fp4_kv,
                z_in,
                idx_g,
                SCALE,
                topk_lengths=tl_g,
                attn_sink=sink,
                out=out_g,
                max_ctas=17,
                fp8_mma=fp8_mma,
            )
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        decode_wide_sparse_mla_fp4(
            q_g,
            *fp4_kv,
            z_in,
            idx_g,
            SCALE,
            topk_lengths=tl_g,
            attn_sink=sink,
            out=out_g,
            max_ctas=17,
            fp8_mma=fp8_mma,
        )
    out_g.zero_()
    for _ in range(3):
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_g, eager)


@pytest.mark.parametrize(
    "bad_arg,bad_val,match",
    [
        (0, lambda n: torch.zeros(n, 128, dtype=torch.uint8), "kv_codes must be"),
        (1, lambda n: torch.zeros(n // 2, 32, dtype=torch.uint8), "kv_s16 must be"),
        (2, lambda n: torch.ones(n, dtype=torch.bfloat16), "kv_ts must be"),
        (3, lambda n: torch.zeros(n * 32, dtype=torch.uint8), "kv_rope must be"),
        (4, lambda n: torch.zeros(n // 2, D_LOWRANK, dtype=torch.bfloat16), "match"),
        (4, lambda n: torch.zeros(n, 128, dtype=torch.uint8), ">= 132 bytes"),
        (4, lambda n: torch.zeros(n, 133, dtype=torch.uint8), "4-byte aligned"),
    ],
)
def test_decode_wide_sparse_mla_fp4_invalid_inputs(bad_arg, bad_val, match):
    n = 64
    q = torch.randn(2, HEADS, D_QK, dtype=torch.bfloat16)
    args = [
        torch.zeros(n, 256, dtype=torch.uint8),
        torch.zeros(n, 32, dtype=torch.uint8),
        torch.ones(n, dtype=torch.float32),
        torch.zeros(n * 36, dtype=torch.uint8),
        torch.zeros(n, D_LOWRANK, dtype=torch.bfloat16),
    ]
    args[bad_arg] = bad_val(n)
    idx = torch.zeros(2, 32, dtype=torch.int32)
    with pytest.raises(RuntimeError, match=match):
        decode_wide_sparse_mla_fp4(q, *args, idx, SCALE)


def _alloc_vmm_guarded_u8(num_bytes: int):
    import ctypes

    libcuda = ctypes.CDLL("libcuda.so.1")

    class _CUmemLocation(ctypes.Structure):
        _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]

    class _CUmemAllocationProp(ctypes.Structure):
        _fields_ = [
            ("type", ctypes.c_int),
            ("requestedHandleTypes", ctypes.c_int),
            ("location", _CUmemLocation),
            ("win32HandleMetaData", ctypes.c_void_p),
            ("allocFlags_compressionType", ctypes.c_ubyte),
            ("allocFlags_gpuDirectRDMACapable", ctypes.c_ubyte),
            ("allocFlags_usage", ctypes.c_ushort),
            ("allocFlags_reserved", ctypes.c_ubyte * 4),
        ]

    class _CUmemAccessDesc(ctypes.Structure):
        _fields_ = [("location", _CUmemLocation), ("flags", ctypes.c_int)]

    _ = torch.empty(1, device="cuda")
    dev = torch.cuda.current_device()
    prop = _CUmemAllocationProp()
    prop.type = 1  # CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location = _CUmemLocation(1, dev)  # CU_MEM_LOCATION_TYPE_DEVICE

    gran = ctypes.c_size_t(0)
    if (
        libcuda.cuMemGetAllocationGranularity(ctypes.byref(gran), ctypes.byref(prop), 0)
        != 0
    ):
        pytest.skip("CUDA VMM API unavailable")
    g = gran.value
    mapped = ((num_bytes + g - 1) // g) * g
    total_va = mapped + g

    va_base = ctypes.c_uint64(0)
    assert (
        libcuda.cuMemAddressReserve(
            ctypes.byref(va_base),
            ctypes.c_size_t(total_va),
            ctypes.c_size_t(g),
            ctypes.c_uint64(0),
            ctypes.c_ulonglong(0),
        )
        == 0
    )
    handle = ctypes.c_uint64(0)
    assert (
        libcuda.cuMemCreate(
            ctypes.byref(handle),
            ctypes.c_size_t(mapped),
            ctypes.byref(prop),
            ctypes.c_ulonglong(0),
        )
        == 0
    )
    assert (
        libcuda.cuMemMap(
            ctypes.c_uint64(va_base.value),
            ctypes.c_size_t(mapped),
            ctypes.c_size_t(0),
            handle,
            ctypes.c_ulonglong(0),
        )
        == 0
    )
    access = _CUmemAccessDesc(_CUmemLocation(1, dev), 3)  # PROT_READWRITE
    assert (
        libcuda.cuMemSetAccess(
            ctypes.c_uint64(va_base.value),
            ctypes.c_size_t(mapped),
            ctypes.byref(access),
            ctypes.c_size_t(1),
        )
        == 0
    )

    start_ptr = va_base.value + mapped - num_bytes
    assert start_ptr % 16 == 0 and start_ptr + num_bytes == va_base.value + mapped

    class _View:
        __cuda_array_interface__ = {
            "shape": (num_bytes,),
            "typestr": "|u1",
            "data": (start_ptr, False),
            "version": 3,
        }

    tensor = torch.as_tensor(_View(), device="cuda")

    def _cleanup():
        torch.cuda.synchronize()
        libcuda.cuMemUnmap(ctypes.c_uint64(va_base.value), ctypes.c_size_t(mapped))
        libcuda.cuMemRelease(handle)
        libcuda.cuMemAddressFree(
            ctypes.c_uint64(va_base.value), ctypes.c_size_t(total_va)
        )

    return tensor, _cleanup



@pytest.mark.parametrize("fp8_mma", [False, True])
def test_decode_wide_sparse_mla_fp4_vmm_guard_pool_top(fp8_mma):
    """Verify FP4 TMA gather4 + 144B lowrank hits slot N_kv - 1 against VMM guards."""
    torch.manual_seed(37)
    n_pool, t_len, k_width = 4096, 8, 2176
    (codes_src, s16_src, ts_src, rope_src), k_c_ref, k_rope_ref = _make_fp4_kv_cache(
        n_pool
    )
    z_src, z_ref = _make_fp8_lowrank_cache(n_pool, dtype=torch.uint8, row_bytes=144)

    codes_raw, clean_codes = _alloc_vmm_guarded_u8(n_pool * 256)
    s16_raw, clean_s16 = _alloc_vmm_guarded_u8(n_pool * 32)
    ts_raw, clean_ts = _alloc_vmm_guarded_u8(n_pool * 4)
    rope_raw, clean_rope = _alloc_vmm_guarded_u8(n_pool * 36)
    z_raw, clean_z = _alloc_vmm_guarded_u8(n_pool * 144)
    try:
        kv_codes = codes_raw.view(n_pool, 256)
        kv_s16 = s16_raw.view(n_pool, 32)
        kv_ts = ts_raw.view(torch.float32)
        kv_rope = rope_raw
        z_144 = z_raw.view(n_pool, 144)

        kv_codes.copy_(codes_src)
        kv_s16.copy_(s16_src)
        kv_ts.copy_(ts_src)
        kv_rope.copy_(rope_src)
        z_144.copy_(z_src)

        q = torch.randn(t_len, HEADS, D_QK, dtype=torch.bfloat16) * 0.5
        indices = torch.randint(0, n_pool, (t_len, k_width), dtype=torch.int32)
        indices[:, 0:4] = n_pool - 1
        indices[:, -4:] = n_pool - 1
        topk_len = torch.full((t_len,), k_width, dtype=torch.int32)
        sink = torch.randn(HEADS, dtype=torch.float32) * 0.3

        out = decode_wide_sparse_mla_fp4(
            q,
            kv_codes,
            kv_s16,
            kv_ts,
            kv_rope,
            z_144,
            indices,
            SCALE,
            topk_lengths=topk_len,
            attn_sink=sink,
            fp8_mma=fp8_mma,
        )
        torch.cuda.synchronize()
        ref = _reference_wide_sparse_mla(
            q, k_c_ref, z_ref, k_rope_ref, indices, SCALE, topk_len, sink
        )
        tol = 4.5e-2 if fp8_mma else WIDE_FP8_ATOL
        torch.testing.assert_close(out, ref, atol=tol, rtol=tol)
    finally:
        clean_z()
        clean_rope()
        clean_ts()
        clean_s16()
        clean_codes()
