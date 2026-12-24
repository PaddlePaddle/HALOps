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
# incomplete N tile, a full multi-CTA grid and the M=256 dispatch boundary.
DECODE = (64, 128, 4096)
N_TAIL = (128, 1600, 4096)
WIDE = (64, 8192, 1024)
FALLBACK = (256, 128, 4096)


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
    packed = nf12_pack(w)
    out = torch.empty((m, n), device="cpu", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="only once"):
        nf12_gemm(x, packed, packed)
    with pytest.raises(ValueError, match="requires a packed weight"):
        nf12_gemm(x, w)
    with pytest.raises(ValueError, match="plain BF16"):
        dense_gemm(x, packed, None, None, out, mode="bf16", bias=w[:, 0])
    with pytest.raises(ValueError, match="matching K"):
        nf12_gemm(x[:, : k // 2], w, packed)
    with pytest.raises(ValueError, match="output"):
        nf12_gemm(x, w, packed, out.float())
    with pytest.raises(ValueError, match="plain BF16"):
        dense_gemm(x, w, None, None, out, nf12_weight=packed)
    with pytest.raises(ValueError, match="plain BF16"):
        dense_gemm(x, w, None, None, out, bias=w[:, 0], mode="bf16", nf12_weight=packed)


def test_nf12_matmul_fallback():
    m, n, k = FALLBACK
    x = torch.randn(m, k, device="cpu", dtype=torch.bfloat16)
    w = _weight(FALLBACK, "cpu")
    packed = nf12_pack(w)
    expected = x @ w.T
    assert torch.equal(nf12_gemm(x, w, packed), expected)
    out = torch.empty((m, n), device="cpu", dtype=torch.bfloat16)
    assert dense_gemm(x, w, None, None, out, mode="bf16", nf12_weight=packed) is None
    assert torch.equal(out, expected)


@pytest.mark.parametrize("shape", [DECODE, N_TAIL, WIDE])
@pytest.mark.parametrize("use_pdl", [False, True])
def test_nf12_dense_cuda(shape, use_pdl):
    m, n, k = shape
    w = _weight(shape, "cuda")
    packed = nf12_pack(w)
    assert torch.equal(nf12_unpack(packed).view(torch.int16), w.view(torch.int16))
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    buf = torch.full((m + 2, n), -1.0, device="cuda", dtype=torch.bfloat16)
    out = buf[1:-1]
    dense_gemm(x, w, None, None, out, mode="bf16", nf12_weight=packed, use_pdl=use_pdl)
    assert (buf[0] == -1).all() and (buf[-1] == -1).all()
    # The source kernel's FP64 oracle allows one BF16 ULP and the FP32
    # accumulation error, including when large terms cancel.
    xd, wd = x.double(), w.double()
    ref = xd @ wd.T
    _, exp = torch.frexp(ref)
    tol = (
        torch.ldexp(torch.ones_like(ref), exp - 8) + (xd.abs() @ wd.abs().T) * 2.0**-16
    )
    assert ((out.double() - ref).abs() <= tol).all()


@pytest.mark.parametrize("block_m", [16, 32, 64, 128, 256])
def test_nf12_exact_decode_cuda(block_m):
    m, n, k = FALLBACK
    w = _weight(FALLBACK, "cuda")
    w[:, ::16] = 0
    packed = nf12_pack(w, scale=3)
    assert packed.escapes.shape[0] > 1
    x = torch.zeros((m, k), device="cuda", dtype=torch.bfloat16)
    out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    for col in range(0, k, m):
        x.zero_()
        x[:, col : col + m].diagonal().fill_(1)
        assert nf12_gemm(x, w, packed, out, block_m=block_m) is out
        assert torch.equal(out, w[:, col : col + m].T)


@pytest.mark.parametrize("shape", [DECODE, FALLBACK])
def test_nf12_packed_only_cuda(shape):
    m, n, k = shape
    w = _weight(shape, "cuda")
    w[:, ::16] = 0
    packed = nf12_pack(w, scale=3)
    assert packed.escapes.shape[0] > 1
    expected = w[:, :m].T.contiguous()
    del w

    x = torch.eye(m, k, device="cuda", dtype=torch.bfloat16)
    out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    assert dense_gemm(x, packed, None, None, out, mode="bf16") is None
    assert torch.equal(out, expected)
    assert torch.equal(nf12_gemm(x, packed), expected)


def test_nf12_cuda_graph():
    m, n, k = DECODE
    w = _weight(DECODE, "cuda")
    packed = nf12_pack(w)
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        nf12_gemm(x, w, packed, out)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            nf12_gemm(x, w, packed, out)
        x.zero_()
        x[:, 0] = 1
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    assert torch.equal(out, w[:, 0].expand(m, n))


def test_nf12_invalid_buffers_cuda():
    m, n, k = DECODE
    w = _weight(DECODE, "cuda")
    packed = nf12_pack(w)
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="block_m"):
        nf12_gemm(x, w, packed, block_m=48)
    with pytest.raises(RuntimeError, match="packed tiles"):
        nf12_gemm(x, w, replace(packed, tiles=packed.tiles[:-1]))
    with pytest.raises(RuntimeError, match="escape buffer"):
        nf12_gemm(x, w, replace(packed, escapes=packed.escapes[:0]))
    with pytest.raises(RuntimeError, match="contiguous"):
        nf12_gemm(x.T.contiguous().T, w, packed)
