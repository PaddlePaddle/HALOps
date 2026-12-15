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

import itertools

import pytest
import torch
import torch.nn.functional as F

from halops.mhc.fused_hc_head import fused_hc_head

HC = 4
HIDDEN = 4096
NORM_EPS = 1e-6
HC_EPS = 1e-6
BF16_ATOL = 2e-2
BF16_RTOL = 1e-2
MIN_COS = 0.999999
TOKENS = [
    1,
    2,
    7,
    8,
    24,
    32,
    64,
    128,
    152,
    153,
    224,
    255,
    256,
    304,
    305,
    384,
    456,
    457,
    512,
    4096,
]


def _make_inputs(num_tokens, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed + num_tokens * 17)
    x = torch.randn((num_tokens, HC, HIDDEN), generator=g, device="cuda").bfloat16()
    hc_fn = torch.randn((HC, HC * HIDDEN), generator=g, device="cuda") * 0.01
    hc_scale = torch.tensor([1.7], device="cuda", dtype=torch.float32)
    hc_base = torch.randn((HC,), generator=g, device="cuda", dtype=torch.float32)
    return x, hc_fn, hc_scale, hc_base


def _torch_ref(
    x, hc_fn, hc_scale, hc_base, norm_eps=NORM_EPS, hc_eps=HC_EPS, return_mean=False
):
    xf = x.float()
    flat = xf.flatten(1)
    rsqrt = torch.rsqrt(flat.square().mean(-1, keepdim=True) + norm_eps)
    mixes = F.linear(flat, hc_fn) * rsqrt
    pre = torch.sigmoid(mixes * hc_scale + hc_base) + hc_eps
    y = (
        ((pre[:, 0:1] * xf[:, 0] + pre[:, 1:2] * xf[:, 1]) + pre[:, 2:3] * xf[:, 2])
        + pre[:, 3:4] * xf[:, 3]
    ).to(x.dtype)
    if return_mean:
        aux_mean = ((((xf[:, 0] + xf[:, 1]) + xf[:, 2]) + xf[:, 3]) * 0.25).to(x.dtype)
        return y, aux_mean
    return y


@pytest.mark.parametrize("num_tokens", TOKENS)
@pytest.mark.parametrize("return_mean", [False, True])
def test_fused_hc_head_accuracy(num_tokens, return_mean):
    x, hc_fn, hc_scale, hc_base = _make_inputs(num_tokens, seed=3)
    x_orig = x.clone()
    out = fused_hc_head(
        x,
        hc_fn,
        hc_scale,
        hc_base,
        norm_eps=NORM_EPS,
        hc_eps=HC_EPS,
        return_mean=return_mean,
    )
    ref = _torch_ref(
        x_orig,
        hc_fn,
        hc_scale,
        hc_base,
        norm_eps=NORM_EPS,
        hc_eps=HC_EPS,
        return_mean=return_mean,
    )
    # Input x must remain untouched because downstream pre_hc_head reads it.
    assert torch.equal(x, x_orig)

    if return_mean:
        y, aux_mean = out
        ref_y, ref_mean = ref
        assert y.shape == (num_tokens, HIDDEN) and y.dtype == torch.bfloat16
        assert aux_mean.shape == (num_tokens, HIDDEN)
        assert aux_mean.dtype == torch.bfloat16
        assert torch.equal(aux_mean, ref_mean)
        assert torch.equal(aux_mean, x_orig.mean(dim=1))
    else:
        y, ref_y = out, ref
        assert y.shape == (num_tokens, HIDDEN) and y.dtype == torch.bfloat16

    torch.testing.assert_close(y.float(), ref_y.float(), atol=BF16_ATOL, rtol=BF16_RTOL)
    cos = F.cosine_similarity(
        y.double().flatten(), ref_y.double().flatten(), dim=0
    ).item()
    assert cos >= MIN_COS


@pytest.mark.parametrize("return_mean", [False, True])
def test_zero_tokens(return_mean):
    x, hc_fn, hc_scale, hc_base = _make_inputs(0)
    out = fused_hc_head(x, hc_fn, hc_scale, hc_base, return_mean=return_mean)
    if return_mean:
        y, aux_mean = out
        assert y.shape == (0, HIDDEN) and y.dtype == torch.bfloat16
        assert aux_mean.shape == (0, HIDDEN) and aux_mean.dtype == torch.bfloat16
        assert y.device == x.device and aux_mean.device == x.device
    else:
        assert out.shape == (0, HIDDEN) and out.dtype == torch.bfloat16
        assert out.device == x.device


@pytest.mark.parametrize("num_tokens", [1, 64, 256, 384])
@pytest.mark.parametrize("return_mean", [False, True])
def test_pdl_and_return_mean_bitwise_parity(num_tokens, return_mean):
    x, hc_fn, hc_scale, hc_base = _make_inputs(num_tokens, seed=7)
    out_pdl = fused_hc_head(
        x, hc_fn, hc_scale, hc_base, return_mean=return_mean, use_pdl=True
    )
    out_no_pdl = fused_hc_head(
        x, hc_fn, hc_scale, hc_base, return_mean=return_mean, use_pdl=False
    )
    if return_mean:
        assert torch.equal(out_pdl[0], out_no_pdl[0])
        assert torch.equal(out_pdl[1], out_no_pdl[1])
        y_only = fused_hc_head(
            x, hc_fn, hc_scale, hc_base, return_mean=False, use_pdl=True
        )
        assert torch.equal(out_pdl[0], y_only)
    else:
        assert torch.equal(out_pdl, out_no_pdl)


def test_batch_invariance_across_tile_regimes():
    x_large, hc_fn, hc_scale, hc_base = _make_inputs(512, seed=11)
    y_512, m_512 = fused_hc_head(x_large, hc_fn, hc_scale, hc_base, return_mean=True)
    for n in (384, 256, 1):
        y_n, m_n = fused_hc_head(
            x_large[:n].contiguous(), hc_fn, hc_scale, hc_base, return_mean=True
        )
        assert torch.equal(y_512[:n], y_n)
        assert torch.equal(m_512[:n], m_n)


def test_pure_fp32_no_tf32_truncation():
    # Construct hc_fn with identical TF32 bits (1.0f) plus a +-2^-12 FP32 tail
    # below the 10-bit TF32 mantissa so TF32 truncation would collapse y to 0.
    x = torch.empty((4, HC, HIDDEN), device="cuda", dtype=torch.bfloat16)
    x[:, 0] = 1.0
    x[:, 1] = -1.0
    x[:, 2] = 1.0
    x[:, 3] = -1.0
    delta = 2.0**-12
    signs = x[0].float().flatten()
    hc_fn = torch.full((HC, HC * HIDDEN), 1.0, device="cuda", dtype=torch.float32)
    hc_fn[0] = 1.0 + delta * signs
    hc_fn[1] = 1.0 - delta * signs
    hc_scale = torch.tensor([1.0], device="cuda", dtype=torch.float32)
    hc_base = torch.zeros((HC,), device="cuda", dtype=torch.float32)
    out = fused_hc_head(x, hc_fn, hc_scale, hc_base, norm_eps=0.0, hc_eps=0.0)
    ref = _torch_ref(x, hc_fn, hc_scale, hc_base, norm_eps=0.0, hc_eps=0.0)
    assert out.float().mean().item() > 0.9
    torch.testing.assert_close(out.float(), ref.float(), atol=BF16_ATOL, rtol=BF16_RTOL)


def test_aux_mean_sequential_order_matches_torch_mean():
    # Exact-midpoint absorption tuple where left-to-right FP32 summation
    # (((a0 + a1) + a2) + a3) * 0.25 differs by 1 bf16 ULP from pairwise.
    vals = [0.23828125, 2.109375, -9.220093488693237e-8, -1.0390625]
    perms = list(itertools.permutations(vals))
    x = torch.zeros((len(perms), HC, HIDDEN), device="cuda", dtype=torch.bfloat16)
    for row, p in enumerate(perms):
        for s in range(HC):
            x[row, s, :] = p[s]
    _, hc_fn, hc_scale, hc_base = _make_inputs(len(perms), seed=31)
    _, aux_mean = fused_hc_head(x, hc_fn, hc_scale, hc_base, return_mean=True)
    assert torch.equal(aux_mean, x.mean(dim=1))


def test_scalar_hc_scale_and_custom_eps():
    x, hc_fn, hc_scale, hc_base = _make_inputs(16, seed=19)
    scale_0d = hc_scale.squeeze(0)
    out = fused_hc_head(
        x, hc_fn, scale_0d, hc_base, norm_eps=1e-5, hc_eps=0.0, return_mean=True
    )
    ref = _torch_ref(
        x, hc_fn, scale_0d, hc_base, norm_eps=1e-5, hc_eps=0.0, return_mean=True
    )
    torch.testing.assert_close(
        out[0].float(), ref[0].float(), atol=BF16_ATOL, rtol=BF16_RTOL
    )
    assert torch.equal(out[1], ref[1])


@pytest.mark.parametrize("num_tokens", [32, 256, 384, 512])
@pytest.mark.parametrize("return_mean", [False, True])
@pytest.mark.parametrize("use_pdl", [False, True])
def test_cuda_graph_capture_and_replay(num_tokens, return_mean, use_pdl):
    x, hc_fn, hc_scale, hc_base = _make_inputs(num_tokens, seed=23)
    eager = fused_hc_head(
        x, hc_fn, hc_scale, hc_base, return_mean=return_mean, use_pdl=use_pdl
    )
    # Warmup before capture on a non-default stream.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fused_hc_head(
            x, hc_fn, hc_scale, hc_base, return_mean=return_mean, use_pdl=use_pdl
        )
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = fused_hc_head(
            x, hc_fn, hc_scale, hc_base, return_mean=return_mean, use_pdl=use_pdl
        )
    graph.replay()
    torch.cuda.synchronize()

    if return_mean:
        assert torch.equal(captured[0], eager[0])
        assert torch.equal(captured[1], eager[1])
    else:
        assert torch.equal(captured, eager)


def test_pdl_dynamic_scale_and_base():
    x, hc_fn, _, _ = _make_inputs(64, seed=29)
    hc_scale = torch.zeros((1,), device="cuda", dtype=torch.float32)
    hc_base = torch.zeros((HC,), device="cuda", dtype=torch.float32)
    src_scale = torch.tensor([1.35], device="cuda", dtype=torch.float32)
    src_base = torch.tensor([0.2, -0.4, 0.7, -0.1], device="cuda", dtype=torch.float32)
    # Write hc_scale and hc_base dynamically on the same stream right before
    # launching fused_hc_head with PDL enabled.
    hc_scale.copy_(src_scale)
    hc_base.copy_(src_base)
    out = fused_hc_head(x, hc_fn, hc_scale, hc_base, return_mean=True, use_pdl=True)
    ref = fused_hc_head(x, hc_fn, src_scale, src_base, return_mean=True, use_pdl=False)
    assert torch.equal(out[0], ref[0])
    assert torch.equal(out[1], ref[1])


def _bad_x_cpu(d):
    d["x"] = d["x"].cpu()


def _bad_x_rank(d):
    d["x"] = d["x"].reshape(8, HC * HIDDEN)


def _bad_x_shape(d):
    d["x"] = d["x"][:, :, :2048].contiguous()


def _bad_x_dtype(d):
    d["x"] = d["x"].float()


def _bad_x_non_contiguous(d):
    d["x"] = d["x"].transpose(0, 1).contiguous().transpose(0, 1)


def _bad_hc_fn_shape(d):
    d["hc_fn"] = d["hc_fn"][:, :8192].contiguous()


def _bad_hc_fn_dtype(d):
    d["hc_fn"] = d["hc_fn"].bfloat16()


def _bad_hc_scale_numel(d):
    d["hc_scale"] = torch.ones((2,), device="cuda", dtype=torch.float32)


def _bad_hc_base_shape(d):
    d["hc_base"] = d["hc_base"][:2].contiguous()


def _bad_norm_eps(d):
    d["norm_eps"] = -1e-6


def _bad_x_misaligned(d):
    buf = torch.empty(8 * HC * HIDDEN + 1, device="cuda", dtype=torch.bfloat16)
    d["x"] = buf[1:].view(8, HC, HIDDEN)


def _bad_hc_fn_cpu(d):
    d["hc_fn"] = d["hc_fn"].cpu()


def _bad_hc_fn_misaligned(d):
    buf = torch.empty(HC * HC * HIDDEN + 1, device="cuda", dtype=torch.float32)
    d["hc_fn"] = buf[1:].view(HC, HC * HIDDEN)


def _bad_hc_scale_cpu(d):
    d["hc_scale"] = d["hc_scale"].cpu()


def _bad_hc_base_cpu(d):
    d["hc_base"] = d["hc_base"].cpu()


def _bad_norm_eps_inf(d):
    d["norm_eps"] = float("inf")


def _bad_hc_eps(d):
    d["hc_eps"] = float("nan")


@pytest.mark.parametrize(
    "mutate, match",
    [
        pytest.param(_bad_x_cpu, "x must be a CUDA tensor", id="x_cpu"),
        pytest.param(_bad_x_rank, "x must be 3D", id="x_rank"),
        pytest.param(_bad_x_shape, "only supports hc=4 and hidden=4096", id="x_shape"),
        pytest.param(_bad_x_dtype, "x must be a contiguous BFloat16", id="x_dtype"),
        pytest.param(
            _bad_x_non_contiguous, "x must be a contiguous BFloat16", id="x_layout"
        ),
        pytest.param(
            _bad_x_misaligned, "x data pointer must be 8-byte aligned", id="x_align"
        ),
        pytest.param(_bad_hc_fn_cpu, "hc_fn must be a contiguous Float", id="fn_cpu"),
        pytest.param(
            _bad_hc_fn_shape, "hc_fn must be a contiguous Float", id="fn_shape"
        ),
        pytest.param(
            _bad_hc_fn_dtype, "hc_fn must be a contiguous Float", id="fn_dtype"
        ),
        pytest.param(
            _bad_hc_fn_misaligned,
            "hc_fn data pointer must be 16-byte aligned",
            id="fn_align",
        ),
        pytest.param(
            _bad_hc_scale_cpu, "hc_scale must be a contiguous 1-element", id="scale_cpu"
        ),
        pytest.param(
            _bad_hc_scale_numel, "hc_scale must be a contiguous 1-element", id="scale"
        ),
        pytest.param(
            _bad_hc_base_cpu, "hc_base must be a contiguous Float", id="base_cpu"
        ),
        pytest.param(
            _bad_hc_base_shape, "hc_base must be a contiguous Float", id="base"
        ),
        pytest.param(
            _bad_norm_eps, "norm_eps must be finite and non-negative", id="norm_eps"
        ),
        pytest.param(
            _bad_norm_eps_inf,
            "norm_eps must be finite and non-negative",
            id="norm_eps_inf",
        ),
        pytest.param(_bad_hc_eps, "hc_eps must be finite", id="hc_eps"),
    ],
)
def test_rejects_invalid_inputs(mutate, match):
    x, hc_fn, hc_scale, hc_base = _make_inputs(8)
    d = dict(
        x=x,
        hc_fn=hc_fn,
        hc_scale=hc_scale,
        hc_base=hc_base,
        norm_eps=NORM_EPS,
        hc_eps=HC_EPS,
    )
    mutate(d)
    with pytest.raises(RuntimeError, match=match):
        fused_hc_head(**d)
