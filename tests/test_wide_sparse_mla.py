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
import warnings

import pytest
import torch

from halops import (
    gather_unpack_lowrank_128,
    decode_wide_sparse_mla,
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
        ("bad_z_fp8_align", "4-byte aligned"),
        ("bad_z_fp8_stride_small", "row stride >= 132 bytes"),
        ("bad_z_fp8_stride_zero", "row stride >= 132 bytes"),
        ("bad_z_fp8_stride_zero_4d", "row stride >= 132 bytes"),
        ("bad_z_outer_noncontig", "flattenable without copy"),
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
        z = torch.zeros(64, 133, dtype=torch.uint8)
    elif case == "bad_z_fp8_stride_small":
        z = torch.zeros(64 * 144, dtype=torch.uint8).as_strided((64, 132), (128, 1))
    elif case == "bad_z_fp8_stride_zero":
        z = torch.zeros(1, 144, dtype=torch.uint8).expand(64, 144)
    elif case == "bad_z_fp8_stride_zero_4d":
        z = torch.zeros(1, 1, 1, 144, dtype=torch.uint8).expand(1, 64, 1, 144)
    elif case == "bad_z_outer_noncontig":
        z = torch.zeros(16, 2, 4, 144, dtype=torch.uint8)[:, 1, :, :]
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
    z_132 = z_u8[:, :132].contiguous()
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
    out_132 = decode_wide_sparse_mla(
        q, kv_u8, z_132, indices, SCALE, topk_lengths=topk_len, attn_sink=sink
    )

    torch.testing.assert_close(out_u8, ref, atol=WIDE_FP8_ATOL, rtol=WIDE_FP8_RTOL)
    torch.testing.assert_close(out_e4m3, out_u8, atol=0.0, rtol=0.0)
    torch.testing.assert_close(out_132, ref, atol=WIDE_FP8_ATOL, rtol=WIDE_FP8_RTOL)
    torch.testing.assert_close(out_u8, out_132, atol=WIDE_FP8_ATOL, rtol=WIDE_FP8_RTOL)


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


@pytest.mark.parametrize("row_bytes", [132, 144])
def test_decode_wide_sparse_mla_fp8_144b_non_exact_split_cudagraph(row_bytes):
    torch.manual_seed(17)
    n_pool = 512
    t_len, k_width, max_ctas = 3, 2176, 17
    kv_u8, k_c_ref, k_rope_ref = _make_fp8_kv_cache(n_pool)
    z_144, z_ref = _make_fp8_lowrank_cache(
        n_pool, dtype=torch.uint8, row_bytes=row_bytes
    )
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


def _alloc_vmm_guarded_u8(num_bytes: int, align: int = 16):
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
        pytest.skip("CUDA VMM not supported in this environment")
    g = gran.value
    mapped = ((num_bytes + g - 1) // g) * g
    total_va = mapped + g

    va_base = ctypes.c_uint64(0)
    handle = ctypes.c_uint64(0)
    va_reserved = False
    handle_created = False
    mapped_ok = False
    try:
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
        va_reserved = True
        assert (
            libcuda.cuMemCreate(
                ctypes.byref(handle),
                ctypes.c_size_t(mapped),
                ctypes.byref(prop),
                ctypes.c_ulonglong(0),
            )
            == 0
        )
        handle_created = True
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
        mapped_ok = True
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
        assert (
            start_ptr % align == 0 and start_ptr + num_bytes == va_base.value + mapped
        )

        class _View:
            __cuda_array_interface__ = {
                "shape": (num_bytes,),
                "typestr": "|u1",
                "data": (start_ptr, False),
                "version": 3,
            }

        tensor = torch.as_tensor(_View(), device="cuda")
    except Exception:
        if mapped_ok:
            libcuda.cuMemUnmap(ctypes.c_uint64(va_base.value), ctypes.c_size_t(mapped))
        if handle_created:
            libcuda.cuMemRelease(handle)
        if va_reserved:
            libcuda.cuMemAddressFree(
                ctypes.c_uint64(va_base.value), ctypes.c_size_t(total_va)
            )
        raise

    def _cleanup():
        libcuda.cuMemUnmap(ctypes.c_uint64(va_base.value), ctypes.c_size_t(mapped))
        libcuda.cuMemRelease(handle)
        libcuda.cuMemAddressFree(
            ctypes.c_uint64(va_base.value), ctypes.c_size_t(total_va)
        )

    return tensor, _cleanup


@pytest.mark.parametrize(
    "n_pool,t_len,k_width,z_view_mode",
    [
        (4096, 8, 2176, "u8_144"),
        (4096, 8, 2176, "u8_132_slice"),
        (4096, 8, 2176, "e4m3_144"),
        (1, 4, 32, "u8_144"),
        (4096, 8, 2176, "u8_132_legacy"),
        (4096, 8, 2176, "e4m3_132_legacy"),
        (1, 4, 32, "u8_132_legacy"),
    ],
)
def test_decode_wide_sparse_mla_fp8_144b_vmm_guard_pool_top(
    n_pool, t_len, k_width, z_view_mode
):
    """Verify both 144B fast path and 132B legacy path access slot == N_kv - 1 flush against an unmapped VMM guard page."""
    is_legacy_132 = z_view_mode.endswith("_legacy")
    row_bytes = 132 if is_legacy_132 else 144
    align = 4 if is_legacy_132 else 16
    kv_src, k_c_ref, k_rope_ref = _make_fp8_kv_cache(n_pool)
    z_src, z_ref = _make_fp8_lowrank_cache(
        n_pool, dtype=torch.uint8, row_bytes=row_bytes
    )

    clean_kv = None
    clean_z = None
    kv_raw = z_raw = kv_u8 = z_144 = z_in = g = None
    try:
        kv_raw, clean_kv = _alloc_vmm_guarded_u8(n_pool * 656, align=16)
        z_raw, clean_z = _alloc_vmm_guarded_u8(n_pool * row_bytes, align=align)
        kv_u8 = kv_raw.view(n_pool, 656)
        z_144 = z_raw.view(n_pool, row_bytes)
        kv_u8.copy_(kv_src)
        z_144.copy_(z_src)

        if z_view_mode == "u8_132_slice":
            z_in = z_144[:, :132]
        elif z_view_mode in ("e4m3_144", "e4m3_132_legacy"):
            z_in = z_144.view(torch.float8_e4m3fn)
        else:
            z_in = z_144

        q = torch.randn(t_len, HEADS, D_QK, dtype=torch.bfloat16) * 0.5
        indices = torch.randint(0, n_pool, (t_len, k_width), dtype=torch.int32)
        # Stress all 4 lanes of gather4 hitting the exact last pool row n_pool - 1
        indices[:, 0:4] = n_pool - 1
        indices[:, -4:] = n_pool - 1
        topk_len = torch.full((t_len,), k_width, dtype=torch.int32)
        sink = torch.randn(HEADS, dtype=torch.float32) * 0.3

        out = decode_wide_sparse_mla(
            q, kv_u8, z_in, indices, SCALE, topk_lengths=topk_len, attn_sink=sink
        )
        torch.cuda.synchronize()
        ref = _reference_wide_sparse_mla(
            q, k_c_ref, z_ref, k_rope_ref, indices, SCALE, topk_len, sink
        )
        torch.testing.assert_close(out, ref, atol=WIDE_FP8_ATOL, rtol=WIDE_FP8_RTOL)

        out_g = torch.empty_like(out)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                decode_wide_sparse_mla(
                    q,
                    kv_u8,
                    z_in,
                    indices,
                    SCALE,
                    topk_lengths=topk_len,
                    attn_sink=sink,
                    out=out_g,
                )
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            decode_wide_sparse_mla(
                q,
                kv_u8,
                z_in,
                indices,
                SCALE,
                topk_lengths=topk_len,
                attn_sink=sink,
                out=out_g,
            )
        out_g.zero_()
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_g, out)
    finally:
        try:
            torch.cuda.synchronize()
        except RuntimeError as exc:
            warnings.warn(
                f"CUDA synchronize failed during VMM cleanup: {exc}",
                RuntimeWarning,
                stacklevel=1,
            )
        g = None
        z_in = z_144 = kv_u8 = z_raw = kv_raw = None
        if clean_z is not None:
            clean_z()
        if clean_kv is not None:
            clean_kv()


def test_decode_wide_sparse_mla_fp8_dispatch_alignment_and_4d_singleton():
    """Verify non-16B-aligned >=144B rows fall back to legacy and N=1 4D 144B slices work."""
    n_pool, t_len, k_width = 64, 4, 64
    kv_u8, k_c_ref, k_rope_ref = _make_fp8_kv_cache(n_pool)
    z_144, z_ref = _make_fp8_lowrank_cache(n_pool, dtype=torch.uint8, row_bytes=144)
    q = torch.randn(t_len, HEADS, D_QK, dtype=torch.bfloat16) * 0.5
    indices = torch.randint(0, n_pool, (t_len, k_width), dtype=torch.int32)
    ref = _reference_wide_sparse_mla(q, k_c_ref, z_ref, k_rope_ref, indices, SCALE)

    # 144B stride with +4B base pointer offset (4B-aligned, non-16B-aligned -> legacy)
    raw = torch.zeros(n_pool * 144 + 16, dtype=torch.uint8)
    z_unaligned_ptr = raw[4 : 4 + n_pool * 144].view(n_pool, 144)
    z_unaligned_ptr.copy_(z_144)
    out_ptr = decode_wide_sparse_mla(q, kv_u8, z_unaligned_ptr, indices, SCALE)
    torch.testing.assert_close(out_ptr, ref, atol=WIDE_FP8_ATOL, rtol=WIDE_FP8_RTOL)

    # 16B base pointer with 148B row stride (%4 == 0, %16 != 0 -> legacy)
    z_148 = torch.zeros(n_pool, 148, dtype=torch.uint8)
    z_148[:, :132].copy_(z_144[:, :132])
    out_148 = decode_wide_sparse_mla(q, kv_u8, z_148, indices, SCALE)
    torch.testing.assert_close(out_148, ref, atol=WIDE_FP8_ATOL, rtol=WIDE_FP8_RTOL)

    # N_pool == 1 with 4D sliced 144B layout (keeps physical 144B stride without reshape collapse)
    kv_1, kc_1, kr_1 = _make_fp8_kv_cache(1)
    z_1, z1_ref = _make_fp8_lowrank_cache(1, dtype=torch.uint8, row_bytes=144)
    idx_1 = torch.zeros((2, 32), dtype=torch.int32)
    q_1 = q[:2]
    ref_1 = _reference_wide_sparse_mla(q_1, kc_1, z1_ref, kr_1, idx_1, SCALE)
    out_1 = decode_wide_sparse_mla(
        q_1, kv_1, z_1.view(1, 1, 1, 144)[..., :132], idx_1, SCALE
    )
    torch.testing.assert_close(out_1, ref_1, atol=WIDE_FP8_ATOL, rtol=WIDE_FP8_RTOL)


def test_consecutive_single_block_barrier_regression():
    """Verify consecutive num_b==1 tokens on a single CTA across BN64, BN32, and Decode."""
    torch.manual_seed(31)
    t_len, n_kv = 4, 256
    q = torch.randn(t_len, HEADS, D_QK, dtype=torch.bfloat16) * 0.5
    sink = torch.randn(HEADS, dtype=torch.float32) * 0.3

    # BN64 prefill: T=4, K=64, max_ctas=1 -> 4 consecutive num_b==1 jobs on 1 CTA
    k_c = torch.randn(n_kv, D_NOPE, dtype=torch.bfloat16) * 0.5
    k_z = torch.randn(n_kv, D_LOWRANK, dtype=torch.bfloat16) * 0.5
    k_r = torch.randn(n_kv, D_ROPE, dtype=torch.bfloat16) * 0.5
    idx64 = torch.randint(0, n_kv, (t_len, 64), dtype=torch.int32)
    ref64 = _reference_wide_sparse_mla(q, k_c, k_z, k_r, idx64, SCALE, attn_sink=sink)
    out64 = prefill_wide_sparse_mla(
        q, k_c, k_z, k_r, idx64, SCALE, attn_sink=sink, max_ctas=1
    )
    torch.testing.assert_close(out64, ref64, atol=WIDE_BF16_ATOL, rtol=WIDE_BF16_RTOL)

    # BN32 prefill (K=32 < 64): T=4, K=32, max_ctas=1 -> 4 consecutive num_b==1 jobs
    idx32 = torch.randint(0, n_kv, (t_len, 32), dtype=torch.int32)
    ref32 = _reference_wide_sparse_mla(q, k_c, k_z, k_r, idx32, SCALE, attn_sink=sink)
    out32 = prefill_wide_sparse_mla(
        q, k_c, k_z, k_r, idx32, SCALE, attn_sink=sink, max_ctas=1
    )
    torch.testing.assert_close(out32, ref32, atol=WIDE_BF16_ATOL, rtol=WIDE_BF16_RTOL)

    # Decode (FP8 144B & BF16): T=4, K=32, max_ctas=1 -> 4 consecutive num_b==1 jobs
    kv_u8, kc_d, kr_d = _make_fp8_kv_cache(n_kv)
    z_144, kz_d = _make_fp8_lowrank_cache(n_kv, dtype=torch.uint8, row_bytes=144)
    ref_d_fp8 = _reference_wide_sparse_mla(
        q, kc_d, kz_d, kr_d, idx32, SCALE, attn_sink=sink
    )
    out_d_fp8 = decode_wide_sparse_mla(
        q, kv_u8, z_144, idx32, SCALE, attn_sink=sink, max_ctas=1
    )
    torch.testing.assert_close(
        out_d_fp8, ref_d_fp8, atol=WIDE_FP8_ATOL, rtol=WIDE_FP8_RTOL
    )
    ref_d_bf16 = _reference_wide_sparse_mla(
        q, kc_d, k_z, kr_d, idx32, SCALE, attn_sink=sink
    )
    out_d_bf16 = decode_wide_sparse_mla(
        q, kv_u8, k_z, idx32, SCALE, attn_sink=sink, max_ctas=1
    )
    torch.testing.assert_close(
        out_d_bf16, ref_d_bf16, atol=WIDE_FP8_ATOL, rtol=WIDE_FP8_RTOL
    )
