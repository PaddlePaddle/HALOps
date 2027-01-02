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

import re

import pytest
import torch

from halops import EpilogueOp, dense_gemm, interleave_gate_up
from tests.utils.fp4_utils import MXFP4_BLOCK_SIZE, NVFP4_BLOCK_SIZE

from tests.utils.gemm_utils import (
    BF16_TOL,
    W4A4_TOL,
    W8A8_MXFP8_TOL,
    per_block_cast_to_nvfp4,
    per_block_cast_to_fp8,
    per_block_cast_to_mxfp4,
    per_token_cast_to_nvfp4,
    per_token_cast_to_fp8,
    per_token_cast_to_mxfp4,
    reorder_sf_to_cutlass,
    sfatom_offsets,
    sfatom_rows,
    ue8m0_to_float32,
)

FP8_BLOCK_SIZE = 32


# =====================================================================
# Reference implementation
# =====================================================================


def ref_gemm(x, w, sfa, sfb, block_size=32):
    """
    Reference implementation of single-expert FP8 GEMM.
    x: (m, k) fp8, w: (n, k) fp8
    sfa: (m, k//block_size) ue8m0, sfb: (n, k//block_size) ue8m0
    """
    sfa_scale = ue8m0_to_float32(sfa)  # (m, k_blocks)
    sfb_scale = ue8m0_to_float32(sfb)  # (n, k_blocks)

    x_f32 = x.to(torch.float32)
    sfa_expanded = torch.repeat_interleave(sfa_scale, block_size, dim=1)
    x_deq = x_f32 * sfa_expanded

    w_f32 = w.to(torch.float32)
    sfb_expanded = torch.repeat_interleave(sfb_scale, block_size, dim=1)
    w_deq = w_f32 * sfb_expanded

    return torch.matmul(x_deq, w_deq.T).to(torch.bfloat16)


def ref_gemm_w4a4(x_fp4_float, w_fp4_float):
    """Reference single-expert W4A4 GEMM on dequantized float32 inputs.

    Recipe-agnostic: the NVFP4 and MXFP4 tests share it because both callers
    pass values already dequantized with their own scale factors.
    """
    return torch.matmul(x_fp4_float, w_fp4_float.T).to(torch.bfloat16)


def ref_gemm_bf16(x, w):
    """FP32 matmul rounded to BF16."""
    return torch.matmul(x.to(torch.float32), w.to(torch.float32).T).to(torch.bfloat16)


# =====================================================================
# Kernel invocation and input builders
# =====================================================================


def gemm_wrapper(
    x, w, sfa, sfb, bias=None, alpha=None, sm_count=-1, mode="w8a8-mxfp8", use_pdl=False
):
    output = torch.zeros([x.shape[0], w.shape[0]], dtype=torch.bfloat16)
    dense_gemm(x, w, sfa, sfb, output, bias, alpha, sm_count, mode, use_pdl)
    return output


def make_w8a8_mxfp8_inputs(m, n, k):
    """Quantize random BF16 x/w to FP8 and return kernel + reference inputs."""
    x_origin = torch.randn([m, k], dtype=torch.bfloat16)
    w_origin = torch.randn([n, k], dtype=torch.bfloat16)

    x, sfa_logical = per_token_cast_to_fp8(x_origin, FP8_BLOCK_SIZE)
    w, sfb_logical = per_block_cast_to_fp8(w_origin, FP8_BLOCK_SIZE)

    sfa = reorder_sf_to_cutlass(sfa_logical, x.shape[0], x.shape[1] // FP8_BLOCK_SIZE)
    sfb = reorder_sf_to_cutlass(sfb_logical, w.shape[0], w.shape[1] // FP8_BLOCK_SIZE)
    return dict(
        x=x, w=w, sfa=sfa, sfb=sfb, sfa_logical=sfa_logical, sfb_logical=sfb_logical
    )


def make_nvfp4_inputs(m, n, k):
    """Quantize random BF16 x/w to NVFP4 and return kernel + reference inputs."""
    x_origin = torch.randn([m, k], dtype=torch.bfloat16)
    w_origin = torch.randn([n, k], dtype=torch.bfloat16)

    x_packed, sfa_logical, x_fp4_float = per_token_cast_to_nvfp4(
        x_origin, NVFP4_BLOCK_SIZE
    )
    w_packed, sfb_logical, w_fp4_float = per_block_cast_to_nvfp4(
        w_origin, NVFP4_BLOCK_SIZE
    )

    kb_dim = k // NVFP4_BLOCK_SIZE
    sfa = reorder_sf_to_cutlass(sfa_logical, m, kb_dim)
    sfb = reorder_sf_to_cutlass(sfb_logical, n, kb_dim)

    # Single expert: alpha is [1]
    alpha = torch.ones([1], dtype=torch.float32)
    return dict(
        x_packed=x_packed,
        w_packed=w_packed,
        sfa=sfa,
        sfb=sfb,
        alpha=alpha,
        x_fp4_float=x_fp4_float,
        w_fp4_float=w_fp4_float,
    )


def make_mxfp4_inputs(m, n, k):
    """Quantize random BF16 x/w to MXFP4 and return kernel + reference inputs."""
    x_origin = torch.randn([m, k], dtype=torch.bfloat16)
    w_origin = torch.randn([n, k], dtype=torch.bfloat16)

    x_packed, sfa_logical, x_fp4_float = per_token_cast_to_mxfp4(
        x_origin, MXFP4_BLOCK_SIZE
    )
    w_packed, sfb_logical, w_fp4_float = per_block_cast_to_mxfp4(
        w_origin, MXFP4_BLOCK_SIZE
    )

    kb_dim = k // MXFP4_BLOCK_SIZE
    sfa = reorder_sf_to_cutlass(sfa_logical, m, kb_dim)
    sfb = reorder_sf_to_cutlass(sfb_logical, n, kb_dim)

    # MXFP4 has no global alpha: the UE8M0 block scales carry the full scale.
    return dict(
        x_packed=x_packed,
        w_packed=w_packed,
        sfa=sfa,
        sfb=sfb,
        x_fp4_float=x_fp4_float,
        w_fp4_float=w_fp4_float,
    )


def make_empty_inputs(m, n, k, mode, x_shape=None, out_shape=None):
    """Uninitialized kernel inputs for argument-validation tests."""
    if mode == "w8a8-mxfp8":
        x = torch.empty(x_shape or [m, k], dtype=torch.float8_e4m3fn)
        w = torch.empty([n, k], dtype=torch.float8_e4m3fn)
        sfa = torch.empty([m, k // 32], dtype=torch.uint8)
        sfb = torch.empty([n, k // 32], dtype=torch.uint8)
        alpha = None
    elif mode == "w4a4-nvfp4":
        x = torch.empty(x_shape or [m, k // 2], dtype=torch.uint8)
        w = torch.empty([n, k // 2], dtype=torch.uint8)
        sfa = torch.empty([m, k // 16], dtype=torch.uint8)
        sfb = torch.empty([n, k // 16], dtype=torch.uint8)
        alpha = torch.ones([1], dtype=torch.float32)
    elif mode == "bf16":
        x = torch.empty(x_shape or [m, k], dtype=torch.bfloat16)
        w = torch.empty([n, k], dtype=torch.bfloat16)
        sfa = sfb = alpha = None
    else:
        raise ValueError(f"Unsupported mode for empty inputs: {mode!r}")
    out = torch.empty(out_shape or [m, n], dtype=torch.bfloat16)
    return x, w, sfa, sfb, out, alpha


# =====================================================================
# W8A8-MXFP8 (FP8) tests
# =====================================================================


@pytest.mark.parametrize(
    "m, n, k",
    [
        (4096, 7168, 3584),
        (64, 7168, 3584),
        (128, 256, 256),
        (64, 128, 256),
    ],
    ids=[
        "large_m-4096x7168x3584",
        "small_m-64x7168x3584",
        "aligned-128x256x256",
        "aligned-64x128x256",
    ],
)
def test_gemm_w8a8_mxfp8(m, n, k):
    inp = make_w8a8_mxfp8_inputs(m, n, k)
    ref_out = ref_gemm(inp["x"], inp["w"], inp["sfa_logical"], inp["sfb_logical"])
    output = gemm_wrapper(
        inp["x"], inp["w"], inp["sfa"], inp["sfb"], sm_count=-1, mode="w8a8-mxfp8"
    )
    torch.testing.assert_close(
        output.to(torch.float32),
        ref_out.to(torch.float32),
        **W8A8_MXFP8_TOL,
        msg=lambda s: f"W8A8-MXFP8 dense_gemm m={m}, n={n}, k={k}: {s}",
    )


@pytest.mark.parametrize("mode", ["w8a8-mxfp8", "w4a4-nvfp4", "w4a4-mxfp4"])
@pytest.mark.parametrize(
    "m, n, k",
    [(16, 7168, 4096), (64, 4096, 512), (512, 4096, 1024), (4096, 7168, 2048)],
)
def test_gemm_sigmoid(mode, m, n, k):
    args, kwargs, _, _ = make_mode_inputs(mode, m, n, k)
    alpha = kwargs.get("alpha")
    ref = torch.empty([m, n], dtype=torch.bfloat16)
    dense_gemm(*args, ref, None, alpha, -1, mode)
    output = torch.empty([m, n], dtype=torch.bfloat16)
    dense_gemm(*args, output, None, alpha, -1, mode, True, EpilogueOp.Sigmoid)
    torch.testing.assert_close(
        output.float(), torch.sigmoid(ref.float()), rtol=1e-2, atol=4e-3
    )


@pytest.mark.parametrize("m, n, k", [(1024, 4096, 1024), (2048, 7168, 512)])
def test_gemm_sigmoid_bias(m, n, k):
    args, _, _, _ = make_mode_inputs("w8a8-mxfp8", m, n, k)
    bias = torch.rand([n], dtype=torch.bfloat16)
    ref = torch.empty([m, n], dtype=torch.bfloat16)
    dense_gemm(*args, ref, bias, None, -1, "w8a8-mxfp8")
    output = torch.empty([m, n], dtype=torch.bfloat16)
    dense_gemm(*args, output, bias, None, -1, "w8a8-mxfp8", True, EpilogueOp.Sigmoid)
    torch.testing.assert_close(
        output.float(), torch.sigmoid(ref.float()), rtol=1e-2, atol=8e-3
    )


E4M3_REL_ULP = 2**-3
E4M3_MIN_SUBNORMAL = 2**-9


@pytest.mark.parametrize(
    "m, n, k, with_bias, beta, linear_beta",
    [
        (16, 8192, 4096, False, 4.0, 25.0),
        (64, 16384, 1024, False, 4.0, 25.0),
        (100, 4096, 512, False, 4.0, 25.0),
        (512, 4096, 1024, False, 4.0, 25.0),
        (4096, 7168, 2048, False, 4.0, 25.0),
        (1024, 4096, 1024, True, 4.0, 25.0),
        (16, 8192, 4096, True, 4.0, 25.0),
        (100, 4096, 512, True, 4.0, 25.0),
        (16, 8192, 4096, False, 2.0, None),
        (512, 4096, 1024, False, 1.0, 8.0),
    ],
)
def test_gemm_situ_quant(m, n, k, with_bias, beta, linear_beta):
    inp = make_w8a8_mxfp8_inputs(m, n, k)

    def deq(q, e):
        return q.float() * ue8m0_to_float32(e).repeat_interleave(FP8_BLOCK_SIZE, 1)

    y = deq(inp["x"], inp["sfa_logical"]) @ deq(inp["w"], inp["sfb_logical"]).T
    bias = torch.randn([n], dtype=torch.bfloat16) if with_bias else None
    gate, up = (y + (bias.float() if with_bias else 0)).chunk(2, dim=1)
    ref = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
    if linear_beta is not None:
        up = linear_beta * torch.tanh(up / linear_beta)
    ref = (ref * up).to(torch.bfloat16).float()

    w = interleave_gate_up(inp["w"])
    sfb = reorder_sf_to_cutlass(
        interleave_gate_up(inp["sfb_logical"]), n, k // FP8_BLOCK_SIZE
    )
    b = interleave_gate_up(bias) if with_bias else None
    q = torch.empty([m, n // 2], dtype=torch.float8_e4m3fn)
    kb_out = n // 2 // FP8_BLOCK_SIZE
    sf = torch.zeros([sfatom_rows(m) * kb_out], dtype=torch.uint8)
    dense_gemm(
        inp["x"],
        w,
        inp["sfa"],
        sfb,
        q,
        b,
        None,
        -1,
        "w8a8-mxfp8",
        True,
        EpilogueOp.SituQuant,
        sf,
        beta,
        linear_beta,
    )
    scale = ue8m0_to_float32(sf[sfatom_offsets(m, kb_out)])
    scale = scale.repeat_interleave(FP8_BLOCK_SIZE, 1)
    err = (q.float() * scale - ref).abs()
    assert (err <= ref.abs() * E4M3_REL_ULP + scale * E4M3_MIN_SUBNORMAL).all()


@pytest.mark.parametrize("epilogue", [EpilogueOp.Identity, EpilogueOp.SituQuant])
@pytest.mark.parametrize("m, n, k", [(1344, 16384, 1024), (100, 7168, 512)])
def test_gemm_no_out_of_bounds_write(m, n, k, epilogue):
    """Output and scale tensors are views of larger sentinel-filled buffers;
    the bytes past the views must stay untouched."""
    args, _, _, _ = make_mode_inputs("w8a8-mxfp8", m, n, k)
    guard = 128
    sentinel = 0x5A
    quant = epilogue == EpilogueOp.SituQuant
    out_n = n // 2 if quant else n
    dtype = torch.float8_e4m3fn if quant else torch.bfloat16
    out_buf = torch.full(
        [(m + guard) * out_n * dtype.itemsize], sentinel, dtype=torch.uint8
    )
    out = out_buf[: m * out_n * dtype.itemsize].view(dtype).view(m, out_n)
    sf_len = sfatom_rows(m) * out_n // FP8_BLOCK_SIZE
    sf_buf = torch.full([sf_len + guard], sentinel, dtype=torch.uint8)
    sf = sf_buf[:sf_len] if quant else None
    dense_gemm(*args, out, None, None, -1, "w8a8-mxfp8", True, epilogue, sf)
    torch.cuda.synchronize()
    assert (out_buf[m * out_n * dtype.itemsize :] == sentinel).all()
    assert (sf_buf[sf_len:] == sentinel).all()


# =====================================================================
# W4A4 (NVFP4) tests
# =====================================================================


@pytest.mark.parametrize(
    "m, n, k",
    [
        (4096, 7168, 3584),
        (128, 256, 512),
    ],
    ids=["large_m-4096x7168x3584", "aligned-128x256x512"],
)
def test_gemm_nvfp4(m, n, k):
    inp = make_nvfp4_inputs(m, n, k)
    ref_out = ref_gemm_w4a4(inp["x_fp4_float"], inp["w_fp4_float"])
    output = gemm_wrapper(
        inp["x_packed"],
        inp["w_packed"],
        inp["sfa"],
        inp["sfb"],
        alpha=inp["alpha"],
        sm_count=-1,
        mode="w4a4-nvfp4",
    )
    torch.testing.assert_close(
        output.to(torch.float32),
        ref_out.to(torch.float32),
        **W4A4_TOL,
        msg=lambda s: f"W4A4 dense_gemm m={m}, n={n}, k={k}: {s}",
    )


# =====================================================================
# W4A4 (MXFP4) tests
# =====================================================================


@pytest.mark.parametrize(
    "m, n, k",
    [
        (4096, 7168, 3584),
        (128, 256, 512),
        (64, 256, 512),
    ],
    ids=["large_m-4096x7168x3584", "aligned-128x256x512", "small_m-64x256x512"],
)
def test_gemm_mxfp4(m, n, k):
    inp = make_mxfp4_inputs(m, n, k)
    ref_out = ref_gemm_w4a4(inp["x_fp4_float"], inp["w_fp4_float"])
    output = gemm_wrapper(
        inp["x_packed"],
        inp["w_packed"],
        inp["sfa"],
        inp["sfb"],
        sm_count=-1,
        mode="w4a4-mxfp4",
    )
    torch.testing.assert_close(
        output.to(torch.float32),
        ref_out.to(torch.float32),
        **W4A4_TOL,
        msg=lambda s: f"MXFP4 dense_gemm m={m}, n={n}, k={k}: {s}",
    )


def test_gemm_mxfp4_rejects_alpha():
    """MXFP4 has no global alpha; only NVFP4 uses one."""
    inp = make_mxfp4_inputs(128, 256, 512)
    alpha = torch.ones([1], dtype=torch.float32)
    with pytest.raises(RuntimeError, match=re.escape("does not take alpha")):
        gemm_wrapper(
            inp["x_packed"],
            inp["w_packed"],
            inp["sfa"],
            inp["sfb"],
            alpha=alpha,
            sm_count=-1,
            mode="w4a4-mxfp4",
        )


def test_gemm_mxfp4_bad_scale_shape():
    """An NVFP4-shaped (K//16) scale must be rejected for MXFP4."""
    m, n, k = 128, 256, 512
    x = torch.empty([m, k // 2], dtype=torch.uint8)
    w = torch.empty([n, k // 2], dtype=torch.uint8)
    sfa = torch.empty([m, k // 16], dtype=torch.uint8)
    sfb = torch.empty([n, k // 16], dtype=torch.uint8)
    out = torch.empty([m, n], dtype=torch.bfloat16)
    with pytest.raises(
        RuntimeError, match=re.escape("scale-factor shape does not match mode")
    ):
        dense_gemm(x, w, sfa, sfb, out, None, None, -1, "w4a4-mxfp4")


@pytest.mark.parametrize(
    "m, n, k",
    [
        pytest.param(4096, 256, 256, id="large_m-4096x256x256"),
        pytest.param(1024, 1600, 4096, id="ntail-1024x1600x4096"),
        pytest.param(2048, 1600, 4096, id="ntail-2048x1600x4096"),
        pytest.param(4096, 1600, 4096, id="ntail-4096x1600x4096"),
        pytest.param(8192, 1600, 4096, id="ntail-8192x1600x4096"),
        pytest.param(16384, 1600, 4096, id="ntail-16384x1600x4096"),
        pytest.param(4096, 128, 4096, id="large_m_n128-4096x128x4096"),
        pytest.param(8192, 128, 4096, id="large_m_n128-8192x128x4096"),
        pytest.param(128, 256, 256, id="mid_m-128x256x256"),
        pytest.param(1024, 1536, 4096, id="mid_m_odd_n-1024x1536x4096"),
        pytest.param(64, 256, 256, id="small_m_swapab-64x256x256"),
        pytest.param(64, 4096, 8192, id="small_m_deep_k-64x4096x8192"),
        pytest.param(256, 8192, 1024, id="short_k_pair-256x8192x1024"),
        pytest.param(256, 8192, 1088, id="short_k_pair_odd_k-256x8192x1088"),
        pytest.param(512, 1536, 4096, id="n96-512x1536x4096"),
        pytest.param(512, 1600, 4096, id="n96_tail-512x1600x4096"),
        pytest.param(128, 4096, 3584, id="deep_n64-128x4096x3584"),
        pytest.param(1024, 7168, 4096, id="pair192_tail-1024x7168x4096"),
        pytest.param(16384, 1536, 4096, id="pair192-16384x1536x4096"),
        pytest.param(1024, 4096, 2048, id="pair224-one-wave"),
        pytest.param(2048, 4096, 16384, id="pair224-two-waves"),
        pytest.param(1024, 4352, 4096, id="pair224-extra-wave-fallback"),
        pytest.param(14336, 1856, 3584, id="long_grid_tail-14336x1856x3584"),
        pytest.param(16384, 4096, 8192, id="dual_m-16384x4096x8192"),
        pytest.param(8192, 8192, 1024, id="tma-store-square"),
        pytest.param(8448, 16384, 1024, id="tma-store-m-fast"),
        pytest.param(8192, 9216, 1024, id="tma-store-stream-k-fallback"),
        pytest.param(8192, 8192, 1088, id="tma-store-k-fallback"),
        pytest.param(8192, 7168, 4096, id="group16-two-groups"),
        pytest.param(16384, 7168, 4096, id="group16-four-groups"),
        pytest.param(8192, 6912, 4096, id="group16-stream-k-fallback"),
        pytest.param(8192, 3072, 8192, id="stream_k_tail-8192x3072x8192"),
    ],
)
def test_gemm_bf16(m, n, k):
    output, ref_out, tol = run_mode_gemm("bf16", m, n, k)
    torch.testing.assert_close(
        output.to(torch.float32),
        ref_out.to(torch.float32),
        **tol,
        msg=lambda s: f"BF16 dense_gemm m={m}, n={n}, k={k}: {s}",
    )


@pytest.mark.parametrize("use_pdl", [False, True])
@pytest.mark.parametrize("layout", ["aligned", "offset", "strided"])
def test_gemm_bf16_tma_store(monkeypatch, use_pdl, layout):
    # Force the new epilogue on any SM count. Exercise buffer reuse across
    # tiles, a short final K loop and the caller's output view boundaries.
    monkeypatch.setenv("HALOPS_BF16_ORACLE_CFG", "31")
    m, n, k = 3072, 4352, 448
    args, _, ref, tol = make_mode_inputs("bf16", m, n, k)
    if layout == "strided":
        buf = torch.full((m, n + 2), 42, dtype=torch.bfloat16)
        out = buf[:, 1:-1]
    else:
        pad = 1 if layout == "offset" else 16
        buf = torch.full((m * n + 2 * pad,), 42, dtype=torch.bfloat16)
        out = buf[pad:-pad].view(m, n)
    dense_gemm(*args, out, mode="bf16", use_pdl=use_pdl)
    torch.testing.assert_close(out.float(), ref.float(), **tol)
    if layout == "strided":
        assert (buf[:, [0, -1]] == 42).all()
    else:
        assert (buf[:pad] == 42).all() and (buf[-pad:] == 42).all()


@pytest.mark.parametrize(
    "m,n,k,previous,current",
    [
        pytest.param(16384, 32768, 1024, "31", "56", id="linear"),
        pytest.param(8192, 7168, 4096, "30", "57", id="group16-8192"),
        pytest.param(16384, 7168, 4096, "30", "57", id="group16"),
    ],
)
def test_gemm_bf16_tma_evict_d(monkeypatch, m, n, k, previous, current):
    # TMA writeback must preserve all data and store boundaries.
    x, w, _, _, ref, _ = make_empty_inputs(m, n, k, "bf16")
    x.normal_()
    w.normal_()
    monkeypatch.setenv("HALOPS_BF16_ORACLE_CFG", previous)
    dense_gemm(x, w, None, None, ref, sm_count=152, mode="bf16")
    buf = torch.full((m * n + 64,), -999.0, dtype=x.dtype, device=x.device)
    out = buf[32:-32].view(m, n)
    monkeypatch.setenv("HALOPS_BF16_ORACLE_CFG", current)
    dense_gemm(x, w, None, None, out, sm_count=152, mode="bf16")
    assert torch.equal(out, ref)
    assert torch.all(buf[:32] == -999) and torch.all(buf[-32:] == -999)


@pytest.mark.parametrize("m,n", [(384, 256), (512, 320)])
def test_gemm_bf16_tma_store_rejects_partial_tile(monkeypatch, m, n):
    monkeypatch.setenv("HALOPS_BF16_ORACLE_CFG", "31")
    x, w, _, _, out, _ = make_empty_inputs(m, n, 256, "bf16")
    with pytest.raises(RuntimeError, match="BF16 oracle tile does not fit shape"):
        dense_gemm(x, w, None, None, out, mode="bf16")


@pytest.mark.parametrize("use_pdl", [False, True])
def test_gemm_bf16_group16(monkeypatch, use_pdl):
    # Force the grouped order even outside the tuned SM count. Cross a
    # group boundary with an odd number of N tiles and a short K loop.
    monkeypatch.setenv("HALOPS_BF16_ORACLE_CFG", "30")
    output, ref_out, tol = run_mode_gemm("bf16", 8192, 768, 448, use_pdl=use_pdl)
    torch.testing.assert_close(output.float(), ref_out.float(), **tol)


def test_gemm_bf16_group16_rejects_partial_group(monkeypatch):
    monkeypatch.setenv("HALOPS_BF16_ORACLE_CFG", "30")
    x, w, _, _, out, _ = make_empty_inputs(4352, 256, 256, "bf16")
    with pytest.raises(RuntimeError, match="BF16 oracle tile does not fit shape"):
        dense_gemm(x, w, None, None, out, mode="bf16")


@pytest.mark.parametrize("use_pdl", [False, True])
@pytest.mark.parametrize("m,n,k", [(256, 256, 64), (1280, 6656, 2112)])
def test_gemm_bf16_pair224(monkeypatch, m, n, k, use_pdl):
    # Force both PDL variants on any SM count. The final tile has 32 or
    # 160 valid columns, exercising one or both epilogue warp groups.
    monkeypatch.setenv("HALOPS_BF16_ORACLE_CFG", "29")
    output, ref_out, tol = run_mode_gemm("bf16", m, n, k, use_pdl=use_pdl)
    torch.testing.assert_close(output.float(), ref_out.float(), **tol)


@pytest.mark.parametrize("use_pdl", [False, True])
@pytest.mark.parametrize(
    "m,n", [(256, 16384), (512, 32768), (1024, 8448), (2048, 8192)]
)
def test_gemm_bf16_short_k_224(monkeypatch, m, n, use_pdl):
    # Compare against the original 224 pair, including partial final columns
    # in either warp group, idle pairs and multiple accumulator reuses.
    x, w, _, _, ref, _ = make_empty_inputs(m, n, 1024, "bf16")
    x.normal_()
    w.normal_()
    monkeypatch.setenv("HALOPS_BF16_ORACLE_CFG", "29")
    dense_gemm(x, w, None, None, ref, mode="bf16", use_pdl=use_pdl)
    buf = torch.full((m * n + 64,), -999.0, dtype=x.dtype, device=x.device)
    out = buf[32:-32].view(m, n)
    monkeypatch.setenv("HALOPS_BF16_ORACLE_CFG", "52")
    dense_gemm(x, w, None, None, out, mode="bf16", use_pdl=use_pdl)
    assert torch.equal(out, ref)
    assert torch.all(buf[:32] == -999) and torch.all(buf[-32:] == -999)


@pytest.mark.parametrize(
    "m,n,previous,candidate",
    [(2048, 8192, 52, 53), (1024, 16384, 52, 53), (2048, 16384, 0, 54)],
)
def test_gemm_bf16_staggered_short_k_224(monkeypatch, m, n, previous, candidate):
    # Pairs finish in different waves. The last store must complete
    # without waiting for another tile's A/B requests.
    x, w, _, _, ref, _ = make_empty_inputs(m, n, 1024, "bf16")
    x.normal_()
    w.normal_()
    monkeypatch.setenv("HALOPS_BF16_ORACLE_CFG", str(previous))
    dense_gemm(x, w, None, None, ref, mode="bf16")
    buf = torch.full((m * n + 64,), -999.0, dtype=x.dtype, device=x.device)
    out = buf[32:-32].view(m, n)
    monkeypatch.setenv("HALOPS_BF16_ORACLE_CFG", str(candidate))
    dense_gemm(x, w, None, None, out, mode="bf16")
    assert torch.equal(out, ref)
    assert torch.all(buf[:32] == -999) and torch.all(buf[-32:] == -999)


@pytest.mark.parametrize(
    "m,n,k", [(768, 8192, 1024), (512, 8224, 1024), (512, 8192, 1088)]
)
def test_gemm_bf16_short_k_224_rejects_unsupported_shape(monkeypatch, m, n, k):
    monkeypatch.setenv("HALOPS_BF16_ORACLE_CFG", "52")
    x, w, _, _, out, _ = make_empty_inputs(m, n, k, "bf16")
    with pytest.raises(RuntimeError, match="BF16 oracle tile does not fit shape"):
        dense_gemm(x, w, None, None, out, mode="bf16")


@pytest.mark.parametrize("use_pdl", [False, True])
@pytest.mark.parametrize("cfg", [28, 32])
@pytest.mark.parametrize("m,n,k", [(512, 256, 64), (8192, 1792, 448)])
def test_gemm_bf16_dual_m(monkeypatch, cfg, m, n, k, use_pdl):
    # Exercise the two accumulator slots even on GPUs outside the tuned
    # dispatch range. The second shape wraps the four-stage input pipeline.
    monkeypatch.setenv("HALOPS_BF16_ORACLE_CFG", str(cfg))
    output, ref_out, tol = run_mode_gemm("bf16", m, n, k, use_pdl=use_pdl)
    torch.testing.assert_close(output.float(), ref_out.float(), **tol)


@pytest.mark.parametrize("cfg", [28, 32])
def test_gemm_bf16_dual_m_rejects_half_tile(monkeypatch, cfg):
    monkeypatch.setenv("HALOPS_BF16_ORACLE_CFG", str(cfg))
    x, w, _, _, out, _ = make_empty_inputs(768, 256, 256, "bf16")
    with pytest.raises(RuntimeError, match="BF16 oracle tile does not fit shape"):
        dense_gemm(x, w, None, None, out, mode="bf16")


@pytest.mark.parametrize("use_pdl", [False, True])
@pytest.mark.parametrize("m,n,k", [(1024, 1600, 2112), (2048, 832, 4096)])
def test_gemm_bf16_pair96(monkeypatch, m, n, k, use_pdl):
    monkeypatch.setenv("HALOPS_BF16_ORACLE_CFG", "33")
    output, ref_out, tol = run_mode_gemm("bf16", m, n, k, use_pdl=use_pdl)
    torch.testing.assert_close(output.float(), ref_out.float(), **tol)


@pytest.mark.parametrize("use_pdl", [False, True])
@pytest.mark.parametrize(
    "cfg,n",
    [
        (34, 1600),
        (35, 1600),
        (35, 1664),
        (36, 4224),
        (36, 4288),
        (37, 4160),
        (37, 4288),
        (51, 3712),
    ],
)
def test_gemm_bf16_pair_guarded_tail(monkeypatch, cfg, n, use_pdl):
    # Exercise both sides of the 2x2 partition and 16-column tails on
    # the 112- and 176-column tiles. Use multiple waves for stage reuse.
    monkeypatch.setenv("HALOPS_BF16_ORACLE_CFG", str(cfg))
    m = 1024
    args, _, ref, tol = make_mode_inputs("bf16", m, n, 2112)
    buf = torch.full((m * n + 256,), 42, dtype=torch.bfloat16)
    out = buf[128:-128].view(m, n)
    out.fill_(float("nan"))
    dense_gemm(*args, out, mode="bf16", use_pdl=use_pdl)
    torch.testing.assert_close(out.float(), ref.float(), **tol)
    assert (buf[:128] == 42).all() and (buf[-128:] == 42).all()


@pytest.mark.parametrize("cfg", [34, 35, 36, 37, 51])
def test_gemm_bf16_pair_rejects_unaligned_n(monkeypatch, cfg):
    monkeypatch.setenv("HALOPS_BF16_ORACLE_CFG", str(cfg))
    x, w, _, _, out, _ = make_empty_inputs(512, 1568, 256, "bf16")
    with pytest.raises(RuntimeError, match="BF16 oracle tile does not fit shape"):
        dense_gemm(x, w, None, None, out, mode="bf16")


@pytest.mark.parametrize("use_pdl", [False, True])
@pytest.mark.parametrize(
    "cfg,m,n,k",
    [
        (38, 128, 4096, 2112),
        (39, 4096, 128, 4032),
        (40, 512, 1664, 4032),
        (41, 256, 4288, 1088),
        (42, 512, 4096, 1984),
        (43, 256, 4288, 3648),
        (44, 1024, 4096, 8256),
        (45, 256, 7168, 4032),
        (46, 512, 4096, 3648),
        (47, 512, 7168, 4032),
        (48, 128, 7168, 3648),
        (49, 128, 4096, 4032),
        (50, 2048, 1472, 4032),
        (61, 512, 4096, 2048),
        (62, 64, 8192, 1024),
        (63, 128, 4096, 2048),
        (63, 64, 7168, 4096),
        (64, 64, 4096, 2048),
        (64, 64, 4096, 3584),
        (64, 64, 4096, 4096),
        (64, 64, 4096, 8192),
        (64, 64, 4096, 16384),
    ],
)
def test_gemm_bf16_direct_grid(monkeypatch, cfg, m, n, k, use_pdl):
    # Odd K-tile counts exercise the remainder of the two-step main loop.
    # Use a guard on both sides of the output to detect stray tail stores.
    monkeypatch.setenv("HALOPS_BF16_ORACLE_CFG", str(cfg))
    args, _, ref, tol = make_mode_inputs("bf16", m, n, k)
    buf = torch.full((m * n + 256,), 42, dtype=torch.bfloat16)
    out = buf[128:-128].view(m, n)
    out.fill_(float("nan"))
    dense_gemm(*args, out, sm_count=152, mode="bf16", use_pdl=use_pdl)
    torch.testing.assert_close(out.float(), ref.float(), **tol)
    assert (buf[:128] == 42).all() and (buf[-128:] == 42).all()


@pytest.mark.parametrize("cfg,n", [(68, 1600), (69, 1536)])
def test_gemm_bf16_row_tma_rejects_wrong_width(monkeypatch, cfg, n):
    # The 4x16 mapping cannot cover the last four CTA pairs at N=1600.
    monkeypatch.setenv("HALOPS_BF16_ORACLE_CFG", str(cfg))
    x, w, _, _, out, _ = make_empty_inputs(512, n, 4096, "bf16")
    with pytest.raises(RuntimeError, match="BF16 oracle tile does not fit shape"):
        dense_gemm(x, w, None, None, out, mode="bf16", sm_count=152)


@pytest.mark.parametrize("use_pdl", [False, True])
@pytest.mark.parametrize(
    "m,n,k,old_cfg",
    [
        (128, 8192, 1024, 41),
        (128, 16384, 1024, 26),
        (256, 8192, 1024, 42),
        (256, 4096, 2048, 41),
        (512, 1536, 4096, 40),
        (512, 1600, 4096, 40),
        (512, 4096, 3584, 46),
        (512, 4096, 4096, 46),
    ],
)
def test_gemm_bf16_single_wave_dispatch(monkeypatch, m, n, k, old_cfg, use_pdl):
    # Check the full K loop and partial N tiles against the previous
    # dispatch and FP32, including reuse of shared memory slots.
    args, _, golden, tol = make_mode_inputs("bf16", m, n, k)
    ref = torch.empty_like(golden)
    kwargs = dict(mode="bf16", sm_count=152, use_pdl=use_pdl)
    monkeypatch.setenv("HALOPS_BF16_ORACLE_CFG", str(old_cfg))
    dense_gemm(*args, ref, **kwargs)
    monkeypatch.delenv("HALOPS_BF16_ORACLE_CFG")
    buf = torch.full((m * n + 256,), -99, dtype=ref.dtype)
    out = buf[128:-128].view(m, n)
    out.fill_(float("nan"))
    dense_gemm(*args, out, **kwargs)
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
    torch.testing.assert_close(out.float(), golden.float(), **tol)
    assert (buf[:128] == -99).all() and (buf[-128:] == -99).all()


@pytest.mark.parametrize("use_pdl", [False, True])
@pytest.mark.parametrize("layout", ["packed", "offset", "strided"])
@pytest.mark.parametrize("m", [64, 128, 256])
def test_gemm_bf16_warp_split_k(monkeypatch, use_pdl, layout, m):
    # Match the original eight-way Stream-K reduction, including its FP32
    # summation order. Also exercise the packed temporary and copy-back.
    n, k = 128, 4096
    args, _, golden, tol = make_mode_inputs("bf16", m, n, k)
    ref = torch.empty_like(golden)
    kwargs = dict(mode="bf16", sm_count=152, use_pdl=use_pdl)
    monkeypatch.setenv("HALOPS_BF16_ORACLE_CFG", "20")
    dense_gemm(*args, ref, **kwargs)
    monkeypatch.delenv("HALOPS_BF16_ORACLE_CFG")

    offset = 129 if layout == "offset" else 128
    stride = n + 1 if layout == "strided" else n
    buf = torch.full((offset + m * stride + 128,), -99, dtype=ref.dtype)
    rows = buf[offset:-128].view(m, stride)
    out = rows[:, :n]
    out.fill_(float("nan"))
    dense_gemm(*args, out, **kwargs)
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
    torch.testing.assert_close(out.float(), golden.float(), **tol)
    assert (buf[:offset] == -99).all() and (buf[-128:] == -99).all()
    assert (rows[:, n:] == -99).all()


@pytest.mark.parametrize("use_pdl", [False, True])
@pytest.mark.parametrize("n", [16384, 32768])
def test_gemm_bf16_swap_weight_cache(monkeypatch, n, use_pdl):
    # Changing the retention policy must preserve the exact BF16 result.
    x, w, _, _, ref, _ = make_empty_inputs(64, n, 1024, "bf16")
    x.normal_()
    w.normal_()
    out = torch.empty_like(ref)
    for cfg, dst in [(21, ref), (65, out)]:
        monkeypatch.setenv("HALOPS_BF16_ORACLE_CFG", str(cfg))
        dense_gemm(x, w, None, None, dst, mode="bf16", use_pdl=use_pdl)
    assert torch.equal(out, ref)


@pytest.mark.parametrize(
    "m,n,previous,mixed",
    [(2048, 8192, 53, 58), (2048, 16384, 54, 59), (4096, 8192, 1, 60)],
)
def test_gemm_bf16_mixed_n_tail(monkeypatch, m, n, previous, mixed):
    # The last wave starts at different N offsets across the M rows.
    # A missing store or an incorrect B offset must be visible.
    k = 1024
    x, w, _, _, ref, _ = make_empty_inputs(m, n, k, "bf16")
    x.normal_()
    w.normal_()
    monkeypatch.setenv("HALOPS_BF16_ORACLE_CFG", str(previous))
    dense_gemm(x, w, None, None, ref, sm_count=152, mode="bf16")
    buf = torch.full((m * n + 256,), -999.0, dtype=x.dtype, device=x.device)
    out = buf[128:-128].view(m, n)
    out.fill_(float("nan"))
    monkeypatch.setenv("HALOPS_BF16_ORACLE_CFG", str(mixed))
    dense_gemm(x, w, None, None, out, sm_count=152, mode="bf16")
    assert torch.equal(out, ref)
    assert torch.all(buf[:128] == -999) and torch.all(buf[-128:] == -999)


def test_gemm_bf16_long_k_224(monkeypatch):
    # Both schedules cover four M rows and a partial 19th N column.
    m, n, k = 1024, 4096, 16384
    x, w, _, _, ref, _ = make_empty_inputs(m, n, k, "bf16")
    x.normal_()
    w.normal_()
    monkeypatch.setenv("HALOPS_BF16_ORACLE_CFG", "44")
    dense_gemm(x, w, None, None, ref, sm_count=152, mode="bf16")
    buf = torch.full((m * n + 64,), -999.0, dtype=x.dtype, device=x.device)
    out = buf[32:-32].view(m, n)
    monkeypatch.setenv("HALOPS_BF16_ORACLE_CFG", "55")
    dense_gemm(x, w, None, None, out, sm_count=152, mode="bf16")
    assert torch.equal(out, ref)
    assert torch.all(buf[:32] == -999) and torch.all(buf[-32:] == -999)


@pytest.mark.parametrize("cfg,n,sm_count", [(39, 4928, 152), (41, 8192, 126)])
def test_gemm_bf16_direct_grid_rejects_extra_wave(monkeypatch, cfg, n, sm_count):
    monkeypatch.setenv("HALOPS_BF16_ORACLE_CFG", str(cfg))
    x, w, _, _, out, _ = make_empty_inputs(128, n, 2048, "bf16")
    with pytest.raises(RuntimeError, match="direct grid requires one wave"):
        dense_gemm(x, w, None, None, out, sm_count=sm_count, mode="bf16")


def test_gemm_bf16_rejects_non_bf16_input():
    x, w, _, _, out, _ = make_empty_inputs(128, 256, 256, "bf16")
    with pytest.raises(RuntimeError, match=re.escape("input must be bfloat16")):
        dense_gemm(x.half(), w, None, None, out, None, None, -1, "bf16")


def test_gemm_bf16_rejects_epilogue_op():
    x, w, _, _, out, _ = make_empty_inputs(128, 256, 256, "bf16")
    with pytest.raises(
        RuntimeError, match=re.escape("supports EpilogueOp.Identity only")
    ):
        dense_gemm(
            x, w, None, None, out, None, None, -1, "bf16", False, EpilogueOp.Sigmoid
        )


@pytest.mark.parametrize(
    "mode, expected",
    [
        ("w8a8-mxfp8", "w8a8-mxfp8 dense GEMM requires sfa/sfb scale factors"),
        ("w4a4-nvfp4", "W4A4 dense GEMM requires sfa/sfb scale factors"),
    ],
)
def test_gemm_quant_requires_scale_factors(mode, expected):
    x, w, _, _, out, alpha = make_empty_inputs(128, 256, 256, mode)
    with pytest.raises(RuntimeError, match=re.escape(expected)):
        dense_gemm(x, w, None, None, out, None, alpha, -1, mode)


# =====================================================================
# Unsupported shapes
# =====================================================================


@pytest.mark.parametrize(
    "mode, m, n, k, x_shape, out_shape, expected",
    [
        pytest.param(
            "w8a8-mxfp8",
            128,
            256,
            96,
            None,
            None,
            "No dense w8a8-mxfp8 tile for M=128 (grid M=128), N=256, K=96",
            id="w8a8_mxfp8_bad_k",
        ),
        # Shape-aware dispatch includes N=128 tiles; N=255 fits none of them.
        pytest.param(
            "w8a8-mxfp8",
            128,
            255,
            128,
            None,
            None,
            "No dense w8a8-mxfp8 tile for M=128 (grid M=128), N=255, K=128",
            id="w8a8_mxfp8_bad_n",
        ),
        pytest.param(
            "w4a4-nvfp4",
            128,
            256,
            48,
            None,
            None,
            "No dense w4a4-nvfp4 tile for M=128 (grid M=128), N=256, K=48",
            id="nvfp4_bad_k",
        ),
        pytest.param(
            "bf16",
            128,
            256,
            96,
            None,
            None,
            "BF16 GEMM mid M K must be divisible by 64",
            id="bf16_bad_k",
        ),
        pytest.param(
            "w8a8-mxfp8",
            128,
            256,
            128,
            [128, 1, 128],
            None,
            "input must be a 2D tensor",
            id="bad_rank_input",
        ),
        pytest.param(
            "w8a8-mxfp8",
            128,
            256,
            128,
            None,
            [128, 256, 1],
            "output must be a 2D tensor",
            id="bad_rank_output",
        ),
    ],
)
def test_gemm_unsupported_shapes(mode, m, n, k, x_shape, out_shape, expected):
    x, w, sfa, sfb, out, alpha = make_empty_inputs(m, n, k, mode, x_shape, out_shape)
    with pytest.raises(RuntimeError, match=re.escape(expected)):
        dense_gemm(x, w, sfa, sfb, out, None, alpha, -1, mode)


# =====================================================================
# Determinism
# =====================================================================


def test_gemm_w8a8_mxfp8_determinism():
    """Determinism: identical inputs must produce bitwise-identical outputs."""
    inp = make_w8a8_mxfp8_inputs(128, 256, 256)
    args = (inp["x"], inp["w"], inp["sfa"], inp["sfb"])
    out1 = gemm_wrapper(*args, sm_count=-1, mode="w8a8-mxfp8")
    out2 = gemm_wrapper(*args, sm_count=-1, mode="w8a8-mxfp8")
    assert torch.equal(out1, out2), "W8A8-MXFP8 dense_gemm output is not deterministic"


def test_gemm_mxfp4_determinism():
    """Determinism: identical inputs must produce bitwise-identical outputs."""
    inp = make_mxfp4_inputs(128, 256, 512)
    args = (inp["x_packed"], inp["w_packed"], inp["sfa"], inp["sfb"])
    out1 = gemm_wrapper(*args, sm_count=-1, mode="w4a4-mxfp4")
    out2 = gemm_wrapper(*args, sm_count=-1, mode="w4a4-mxfp4")
    assert torch.equal(out1, out2), "MXFP4 dense_gemm output is not deterministic"


def test_gemm_nvfp4_determinism():
    """Determinism: identical inputs must produce bitwise-identical outputs."""
    inp = make_nvfp4_inputs(128, 256, 512)
    args = (inp["x_packed"], inp["w_packed"], inp["sfa"], inp["sfb"])
    out1 = gemm_wrapper(*args, alpha=inp["alpha"], sm_count=-1, mode="w4a4-nvfp4")
    out2 = gemm_wrapper(*args, alpha=inp["alpha"], sm_count=-1, mode="w4a4-nvfp4")
    assert torch.equal(out1, out2), "W4A4 dense_gemm output is not deterministic"


# =====================================================================
# Unaligned M (activation and output are not padded)
# =====================================================================


def make_mode_inputs(mode, m, n, k):
    """Build the kernel arguments, reference output and tolerance for ``mode``."""
    if mode == "bf16":
        x = torch.randn([m, k], dtype=torch.bfloat16)
        w = torch.randn([n, k], dtype=torch.bfloat16)
        ref_out = ref_gemm_bf16(x, w)
        return (x, w, None, None), {}, ref_out, BF16_TOL

    if mode == "w8a8-mxfp8":
        inp = make_w8a8_mxfp8_inputs(m, n, k)
        ref_out = ref_gemm(inp["x"], inp["w"], inp["sfa_logical"], inp["sfb_logical"])
        args = (inp["x"], inp["w"], inp["sfa"], inp["sfb"])
        return args, {}, ref_out, W8A8_MXFP8_TOL

    if mode == "w4a4-nvfp4":
        inp = make_nvfp4_inputs(m, n, k)
        ref_out = ref_gemm_w4a4(inp["x_fp4_float"], inp["w_fp4_float"])
        args = (inp["x_packed"], inp["w_packed"], inp["sfa"], inp["sfb"])
        return args, {"alpha": inp["alpha"]}, ref_out, W4A4_TOL

    assert mode == "w4a4-mxfp4", f"unexpected mode {mode!r}"
    inp = make_mxfp4_inputs(m, n, k)
    ref_out = ref_gemm_w4a4(inp["x_fp4_float"], inp["w_fp4_float"])
    args = (inp["x_packed"], inp["w_packed"], inp["sfa"], inp["sfb"])
    return args, {}, ref_out, W4A4_TOL


def run_mode_gemm(mode, m, n, k, use_pdl=False):
    """Run one GEMM in ``mode`` and return ``(kernel_out, ref_out, tol)``."""
    args, kwargs, ref_out, tol = make_mode_inputs(mode, m, n, k)
    kwargs.update(sm_count=-1, mode=mode, use_pdl=use_pdl)
    return gemm_wrapper(*args, **kwargs), ref_out, tol


@pytest.mark.parametrize(
    "mode, m, n, k",
    [
        ("w8a8-mxfp8", 129, 1024, 1024),
        ("w8a8-mxfp8", 200, 1024, 1024),
        ("w8a8-mxfp8", 300, 1024, 1024),
        ("w8a8-mxfp8", 449, 1024, 1024),
        ("w8a8-mxfp8", 200, 8192, 4096),
        ("w8a8-mxfp8", 1000, 8192, 4096),
        ("w4a4-nvfp4", 129, 1024, 1024),
        ("w4a4-nvfp4", 200, 1024, 1024),
        ("w4a4-nvfp4", 300, 1024, 1024),
        ("w4a4-mxfp4", 129, 1024, 1024),
        ("w4a4-mxfp4", 200, 1024, 1024),
        ("w4a4-mxfp4", 300, 1024, 1024),
    ],
    ids=lambda v: str(v) if not isinstance(v, str) else v,
)
def test_gemm_unaligned_m(mode, m, n, k):
    """M does not have to be padded to 128: the activation, the output and the
    reference all stay at the true M.  Only the scale factors cover whole
    128-row SfAtoms, which is what ``reorder_sf_to_cutlass`` already produces."""
    output, ref_out, tol = run_mode_gemm(mode, m, n, k)
    torch.testing.assert_close(
        output.to(torch.float32),
        ref_out.to(torch.float32),
        **tol,
        msg=lambda s: f"{mode} unaligned M dense_gemm m={m}, n={n}, k={k}: {s}",
    )


def test_gemm_unaligned_m_end_to_end():
    """The user flow with no manual pad/slice: quantize, call, read [m, n]."""
    from halops import group_wise_quant

    m, n, k = 300, 1024, 2048
    x_bf16 = torch.randn([m, k], dtype=torch.bfloat16)
    w_bf16 = torch.randn([n, k], dtype=torch.bfloat16)

    x, sfa = group_wise_quant(x_bf16, mode="w8a8-mxfp8")
    w, sfb = group_wise_quant(w_bf16, mode="w8a8-mxfp8")
    assert list(x.shape) == [m, k], "quantized data must keep its row count"
    assert list(sfa.shape) == [(m + 127) // 128 * 128, k // FP8_BLOCK_SIZE]

    out = torch.empty([m, n], dtype=torch.bfloat16)
    dense_gemm(x, w, sfa, sfb, out, None, None, -1, "w8a8-mxfp8")

    x_ref, sfa_logical = per_token_cast_to_fp8(x_bf16, FP8_BLOCK_SIZE)
    w_ref, sfb_logical = per_block_cast_to_fp8(w_bf16, FP8_BLOCK_SIZE)
    torch.testing.assert_close(
        out, ref_gemm(x_ref, w_ref, sfa_logical, sfb_logical), **W8A8_MXFP8_TOL
    )


def test_gemm_unaligned_m_bias_requires_multiple_of_256():
    """The bias epilogue cannot stop before M, so an unaligned M is rejected
    instead of writing past the caller's rows."""
    m, n, k = 200, 1024, 1024
    inp = make_w8a8_mxfp8_inputs(m, n, k)
    bias = torch.rand([n], dtype=torch.bfloat16)
    out = torch.empty([m, n], dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match=re.escape("multiple of 256")):
        dense_gemm(
            inp["x"],
            inp["w"],
            inp["sfa"],
            inp["sfb"],
            out,
            bias,
            None,
            -1,
            "w8a8-mxfp8",
        )


# =====================================================================
# Programmatic Dependent Launch (PDL)
# =====================================================================


@pytest.mark.parametrize(
    "mode, m, n, k",
    [
        ("w8a8-mxfp8", 1024, 2048, 2048),
        ("w8a8-mxfp8", 128, 256, 256),
        ("w4a4-nvfp4", 1024, 2048, 2048),
        ("w4a4-mxfp4", 1024, 2048, 2048),
    ],
    ids=[
        "w8a8-mxfp8-1024x2048x2048",
        "w8a8-mxfp8-128x256x256",
        "w4a4-nvfp4-1024x2048x2048",
        "w4a4-mxfp4-1024x2048x2048",
    ],
)
def test_gemm_pdl_matches_plain_launch(mode, m, n, k):
    """PDL changes when the kernel may start, never what it computes.

    The same inputs are passed to a plain and a PDL launch; both must be
    bit-exact and match the reference.
    """
    args, kwargs, ref_out, tol = make_mode_inputs(mode, m, n, k)

    plain_kwargs = dict(kwargs, sm_count=-1, mode=mode, use_pdl=False)
    pdl_kwargs = dict(kwargs, sm_count=-1, mode=mode, use_pdl=True)
    plain_out = gemm_wrapper(*args, **plain_kwargs)
    pdl_out = gemm_wrapper(*args, **pdl_kwargs)

    assert torch.equal(
        pdl_out, plain_out
    ), f"{mode} dense_gemm m={m}, n={n}, k={k}: PDL changed the output"
    torch.testing.assert_close(
        pdl_out.to(torch.float32),
        ref_out.to(torch.float32),
        **tol,
        msg=lambda s: f"{mode} PDL dense_gemm m={m}, n={n}, k={k}: {s}",
    )


@pytest.mark.parametrize("mode", ["w8a8-mxfp8", "w4a4-mxfp4", "w4a4-nvfp4"])
def test_gemm_pdl_after_group_wise_quant(mode):
    """The quantize -> GEMM chain with PDL on both kernels must be exact.

    Neither the quantization nor the GEMM synchronizes in between, so the GEMM
    is allowed to start while ``group_wise_quant`` still runs; its grid
    dependency wait is what makes the two overlap safely.
    """
    from halops import group_wise_quant

    m, n, k = 512, 1024, 1024
    x_bf16 = torch.randn([m, k], dtype=torch.bfloat16)
    w_bf16 = torch.randn([n, k], dtype=torch.bfloat16)
    alpha = torch.ones([1], dtype=torch.float32) if mode == "w4a4-nvfp4" else None

    x_ref, sfa_ref = group_wise_quant(x_bf16, mode=mode)
    w_ref, sfb_ref = group_wise_quant(w_bf16, mode=mode)
    ref_out = torch.empty([m, n], dtype=torch.bfloat16)
    dense_gemm(x_ref, w_ref, sfa_ref, sfb_ref, ref_out, None, alpha, -1, mode, False)

    for _ in range(8):
        x, sfa = group_wise_quant(x_bf16, mode=mode, use_pdl=True)
        w, sfb = group_wise_quant(w_bf16, mode=mode, use_pdl=True)
        out = torch.empty([m, n], dtype=torch.bfloat16)
        dense_gemm(x, w, sfa, sfb, out, None, alpha, -1, mode, True)
        assert torch.equal(
            out, ref_out
        ), f"{mode}: PDL quantize -> GEMM chain diverged from the plain chain"


if __name__ == "__main__":
    pytest.main([__file__])
