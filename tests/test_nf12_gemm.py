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

from dataclasses import replace

import pytest
import torch

from halops import dense_gemm, nf12_gemm, nf12_pack, nf12_unpack

# ErnieLite BF16 dense projections, including N smaller than a cluster, an
# incomplete N tile, a full multi-CTA grid and a larger M.
DECODE = (64, 128, 4096)
N_TAIL = (128, 1600, 4096)
WIDE = (64, 8192, 1024)
LARGE_M = (256, 128, 4096)


def _weight(shape, device):
    _, n, k = shape
    return (torch.randn(n, k, device=device) * 0.02).bfloat16()


def test_nf12_roundtrip():
    weight = _weight(N_TAIL, "cpu")
    weight[:, ::64] = -0.0
    weight[::2, 1::64] = 0.0
    packed = nf12_pack(weight)
    assert packed.tiles.shape == (13 * 64, 12416)
    assert packed.escapes.shape[0] > 1
    assert packed.num_escaped_groups > 8 * len(packed.tiles)
    assert torch.equal(nf12_unpack(packed).view(torch.int16), weight.view(torch.int16))


def test_nf12_zero_metadata():
    _, n, k = DECODE
    w = torch.full((n, k), 2.0**-15, dtype=torch.bfloat16, device="cpu")
    packed = nf12_pack(w, scale=0)
    assert packed.escape_rate == 1
    assert packed.escapes.shape[0] == n * k // 8 - 8 * len(packed.tiles)
    assert torch.equal(nf12_unpack(packed), w)
    packed = nf12_pack(w)
    assert packed.scale == 2 and packed.escape_rate == 0
    assert torch.equal(nf12_unpack(packed), w)
    w.fill_(2.0**-8)
    packed = nf12_pack(w)
    assert packed.escape_rate == 0 and packed.bits_per_weight < 12.2
    assert torch.equal(nf12_unpack(packed), w)


def test_nf12_invalid_parameters():
    m, n, k = DECODE
    w = _weight(DECODE, "cpu")
    x = w[:m]
    with pytest.raises(ValueError, match="BF16 matrix"):
        nf12_pack(w.float())
    with pytest.raises(ValueError, match="multiples of 8"):
        nf12_pack(w[:, 1:])
    with pytest.raises(ValueError, match="scale"):
        nf12_pack(w, scale=200)
    for value in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises(ValueError, match="finite"):
            nf12_pack(torch.full_like(w, value))
    packed = nf12_pack(w)
    out = torch.empty((m, n), device="cpu", dtype=torch.bfloat16)
    with pytest.raises(TypeError, match="requires a packed weight"):
        nf12_gemm(x, w)
    with pytest.raises(ValueError, match="matching K"):
        nf12_gemm(x[:, : k // 2], packed)
    with pytest.raises(ValueError, match="output"):
        nf12_gemm(x, packed, out.float())


@pytest.mark.parametrize("m", [255, 257, 512])
def test_nf12_multi_tile_and_tail(m):
    _, _, k = LARGE_M
    w = _weight(LARGE_M, "cuda")
    packed = nf12_pack(w)
    x = torch.eye(m, k, device="cuda", dtype=torch.bfloat16)
    out = nf12_gemm(x, packed)
    assert torch.equal(out, w[:, :m].T)


@pytest.mark.parametrize("shape", [DECODE, N_TAIL, WIDE, LARGE_M])
@pytest.mark.parametrize("use_pdl", [False, True])
def test_nf12_dense(shape, use_pdl):
    m, n, k = shape
    w = _weight(shape, "cuda")
    packed = nf12_pack(w)
    assert torch.equal(nf12_unpack(packed).view(torch.int16), w.view(torch.int16))
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    buf = torch.full((m + 2, n), -1.0, device="cuda", dtype=torch.bfloat16)
    out = buf[1:-1]
    nf12_gemm(x, packed, out, use_pdl=use_pdl)
    assert (buf[0] == -1).all() and (buf[-1] == -1).all()
    _check_gemm(out, x, w)


def _check_gemm(out, x, w):
    # Bound the FP64 reference workspace for the 50304-row LM head.
    xd = x.double()
    for start in range(0, w.shape[0], 4096):
        wd = w[start : start + 4096].double()
        ref = xd @ wd.T
        _, exp = torch.frexp(ref)
        tol = (
            torch.ldexp(torch.ones_like(ref), exp - 8)
            + (xd.abs() @ wd.abs().T) * 2.0**-16
        )
        actual = out[:, start : start + len(wd)].double()
        assert ((actual - ref).abs() <= tol).all()


def _check_decode(w, packed, block_m=0):
    k = w.shape[1]
    # One-hot inputs isolate the decoded weights without accumulation error.
    for start in range(0, k, 128):
        x = w.new_zeros((min(128, k - start), k))
        x[:, start:].diagonal().fill_(1)
        out = nf12_gemm(x, packed, block_m=block_m)
        assert torch.equal(out, w[:, start : start + 128].T)


@pytest.fixture(scope="module")
def lm_head():
    gen = torch.Generator(device="cuda").manual_seed(2026)
    w = (torch.randn(50304, 4096, device="cuda", generator=gen) * 0.02).bfloat16()
    packed = nf12_pack(w)
    assert packed.bits_per_weight < 12.2 and packed.escape_rate < 0.01
    _check_decode(w, packed)
    return w, packed


@pytest.mark.parametrize("m", [1, 8, 16, 32, 64, 100, 128, 255])
def test_nf12_lm_head(lm_head, m):
    w, packed = lm_head
    x = torch.randn(m, w.shape[1], device="cuda", dtype=torch.bfloat16)
    _check_gemm(nf12_gemm(x, packed), x, w)


def _outlier_weight(n, k, fraction):
    # BF16 exponents 118..121 with outliers shifted by +/-12.
    bits = torch.randint(118 << 7, 122 << 7, (n, k), device="cuda", dtype=torch.int32)
    bits |= torch.randint_like(bits, 2) << 15
    w = bits.to(torch.int16).view(torch.bfloat16)
    mask = torch.rand(n, k, device="cuda") < fraction
    factor = torch.where(torch.rand(n, k, device="cuda") < 0.5, 2.0**12, 2.0**-12)
    return torch.where(mask, (w.float() * factor).bfloat16(), w)


@pytest.mark.parametrize(
    "m,n,k,fraction",
    [
        (1, 128, 64, 0.0),
        (5, 200, 72, 0.01),
        (17, 1000, 4096, 0.002),
        (129, 384, 192, 0.0),
        (40, 256, 1024, 0.5),
    ],
)
def test_nf12_ragged_and_overflow(m, n, k, fraction):
    w = _outlier_weight(n, k, fraction)
    packed = nf12_pack(w)
    _check_decode(w, packed)
    if fraction == 0.5:
        assert packed.escapes.shape[0] > 1000
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    _check_gemm(nf12_gemm(x, packed), x, w)


@pytest.mark.parametrize("block_m", [16, 32, 64, 128, 256])
def test_nf12_block_m(block_m):
    w = _outlier_weight(1152, 4096, 0.002)
    x = torch.randn(200, 4096, device="cuda", dtype=torch.bfloat16)
    packed = nf12_pack(w)
    _check_decode(w, packed, block_m)
    _check_gemm(nf12_gemm(x, packed, block_m=block_m), x, w)


@pytest.mark.parametrize("sm_count", [1, 7])
def test_nf12_sm_count(sm_count):
    w = _outlier_weight(2048, 1024, 0.01)
    x = torch.randn(48, 1024, device="cuda", dtype=torch.bfloat16)
    _check_gemm(nf12_gemm(x, nf12_pack(w), sm_count=sm_count), x, w)


def test_nf12_pdl_chain():
    w = _outlier_weight(4096, 4096, 0.002)
    packed = nf12_pack(w)
    x = torch.randn(64, 4096, device="cuda", dtype=torch.bfloat16)
    first = nf12_gemm(x, packed, use_pdl=False)
    ref = nf12_gemm(first, packed, use_pdl=False)
    mid = torch.full_like(first, float("nan"))
    out = torch.full_like(ref, float("nan"))
    nf12_gemm(x, packed, mid, use_pdl=True)
    assert nf12_gemm(mid, packed, out, use_pdl=True) is out
    assert torch.equal(out, ref)
    _check_gemm(out, mid, w)


def test_nf12_zero_tokens():
    w = _weight((0, 256, 128), "cuda")
    assert nf12_gemm(w.new_empty((0, 128)), nf12_pack(w)).shape == (0, 256)


@pytest.mark.parametrize("block_m", [16, 32, 64, 128, 256])
def test_nf12_exact_decode(block_m):
    m, n, k = LARGE_M
    w = _weight(LARGE_M, "cuda")
    w[:, ::16] = 0
    packed = nf12_pack(w, scale=3)
    assert packed.escapes.shape[0] > 1
    x = torch.zeros((m, k), device="cuda", dtype=torch.bfloat16)
    out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    for col in range(0, k, m):
        x.zero_()
        x[:, col : col + m].diagonal().fill_(1)
        assert nf12_gemm(x, packed, out, block_m=block_m) is out
        assert torch.equal(out, w[:, col : col + m].T)


@pytest.mark.parametrize("shape", [DECODE, LARGE_M])
def test_nf12_packed_only(shape):
    m, n, k = shape
    w = _weight(shape, "cuda")
    w[:, ::16] = 0
    packed = nf12_pack(w, scale=3)
    assert packed.escapes.shape[0] > 1
    expected = w[:, :m].T.contiguous()
    del w

    x = torch.eye(m, k, device="cuda", dtype=torch.bfloat16)
    out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    assert nf12_gemm(x, packed, out) is out
    assert torch.equal(out, expected)
    assert torch.equal(nf12_gemm(x, packed), expected)


@pytest.mark.parametrize("m", [64, 256])
def test_nf12_dense_selection(m):
    n, k = 32768, 1024
    w = torch.full((n, k), 2.0**-8, device="cuda", dtype=torch.bfloat16)
    packed = nf12_pack(w, scale=0)
    x = torch.eye(m, k, device=w.device, dtype=w.dtype)
    out = w.new_empty((m, n))
    dense_gemm(x, w, None, None, out, mode="bf16")
    assert torch.equal(out, w[:, :m].T)
    # Only the NF12 path inspects packed tile dimensions. This distinguishes
    # the launches even when both valid kernels return identical BF16 values.
    bad = replace(packed, tiles=packed.tiles[:-1])
    if (
        m == 64
        and torch.cuda.get_device_properties(w.device).multi_processor_count == 152
    ):
        with pytest.raises(RuntimeError, match="packed tiles"):
            dense_gemm(x, w, None, None, out, mode="bf16", packed_weight=bad)
    else:
        out.zero_()
        dense_gemm(x, w, None, None, out, mode="bf16", packed_weight=bad)
        assert torch.equal(out, w[:, :m].T)


@pytest.mark.parametrize("m", [0, 17])
def test_nf12_dense_tail(m):
    w = _weight((m, 200, 72), "cuda")
    x = torch.eye(m, 72, device=w.device, dtype=w.dtype)
    out = w.new_empty((m, 200))
    dense_gemm(
        x,
        w,
        None,
        None,
        out,
        mode="bf16",
        packed_weight=nf12_pack(w, scale=3),
        use_pdl=False,
    )
    assert torch.equal(out, w[:, :m].T)


def test_nf12_dense_invalid_inputs():
    w = _weight(DECODE, "cuda")
    packed = nf12_pack(w)
    x = w[:64]
    out = w.new_empty((len(x), len(w)))
    with pytest.raises(TypeError, match="nf12_pack"):
        dense_gemm(x, w, None, None, out, mode="bf16", packed_weight=w)
    with pytest.raises(ValueError, match="weight shape"):
        dense_gemm(x, w[:64], None, None, out, mode="bf16", packed_weight=packed)
    with pytest.raises(RuntimeError, match="contiguous"):
        dense_gemm(
            x.T.contiguous().T, w, None, None, out, mode="bf16", packed_weight=packed
        )
    with pytest.raises(RuntimeError, match="mode='bf16'"):
        dense_gemm(x, w, None, None, out, mode="w4a4-mxfp4", packed_weight=packed)


@pytest.mark.parametrize(
    "shape,auto",
    [(DECODE, False), ((64, 32768, 1024), True), ((256, 32768, 1024), True)],
)
def test_nf12_cuda_graph(shape, auto):
    m, n, k = shape
    w = _weight(shape, "cuda")
    packed = nf12_pack(w)
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)

    def run():
        if auto:
            dense_gemm(x, w, None, None, out, mode="bf16", packed_weight=packed)
        else:
            nf12_gemm(x, packed, out)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run()
        x.zero_()
        x[:, 0] = 1
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    assert torch.equal(out, w[:, 0].expand(m, n))


def test_nf12_invalid_buffers():
    m, n, k = DECODE
    w = _weight(DECODE, "cuda")
    packed = nf12_pack(w)
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="block_m"):
        nf12_gemm(x, packed, block_m=48)
    with pytest.raises(RuntimeError, match="packed tiles"):
        nf12_gemm(x, replace(packed, tiles=packed.tiles[:-1]))
    with pytest.raises(RuntimeError, match="escape buffer"):
        nf12_gemm(x, replace(packed, escapes=packed.escapes[:0]))
    with pytest.raises(RuntimeError, match="contiguous"):
        nf12_gemm(x.T.contiguous().T, packed)
