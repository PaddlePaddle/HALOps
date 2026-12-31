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

from halops import group_wise_quant
from halops.mhc.megallmhc import megallmhc

HC = 4
HIDDEN = 4096
HC3 = HC * (2 + HC)
LOG2E = math.log2(math.e)
EPS = 1e-6
POST_MULT = 2.0
SINKHORN_REPEAT = 20
TOL = dict(post=(4e-7, 1e-6), comb=(5e-7, 1.5e-6), layer=(2.5e-4, 1.6e-2))
MIN_COS = 0.99999
TOKENS = [
    1,
    2,
    7,
    8,
    15,
    16,
    28,
    29,
    31,
    32,
    48,
    64,
    96,
    127,
    128,
    129,
    160,
    192,
    255,
    256,
    384,
    511,
    512,
    513,
    640,
    768,
    896,
    1023,
    1024,
    1025,
    1536,
]
SF_BLOCK_ROWS = 128
SF_WORDS = HIDDEN // 128
SHARED_SF_PAD = 0x7F7F7F7F


def _kwargs(fleet):
    return dict(
        rms_eps=EPS,
        hc_pre_eps=EPS,
        hc_sinkhorn_eps=EPS,
        hc_post_mult_value=POST_MULT,
        sinkhorn_repeat=SINKHORN_REPEAT,
        norm_eps=EPS,
        mhc_align_fleet=fleet,
    )


def _round_tf32(x):
    u = x.contiguous().view(torch.int32)
    return ((u + 0x1000) & ~0x1FFF).view(torch.float32)


def _fma(a, b, c):
    return (a.double() * b.double() + c.double()).float()


def _sigmoid(z):
    return 1.0 / (1.0 + torch.exp(-z))


def _row_sum(c):
    return (c[..., 0:1] + c[..., 2:3]) + (c[..., 1:2] + c[..., 3:4])


def _col_sum(c):
    return (c[..., 0:1, :] + c[..., 2:3, :]) + (c[..., 1:2, :] + c[..., 3:4, :])


def _sinkhorn(logits, fleet):
    rmax = logits.amax(dim=-1, keepdim=True)
    if fleet:
        c = torch.exp2((logits - rmax) * LOG2E)
    else:
        c = torch.exp(logits - rmax)
    c = c / _row_sum(c) + EPS
    c = c / (_col_sum(c) + EPS)
    for _ in range(SINKHORN_REPEAT - 1):
        c = c / (_row_sum(c) + EPS)
        c = c / (_col_sum(c) + EPS)
    return c


def _reference(d, fleet):
    """Torch reference in fp32: ``|z|^2 = tr(G)``, ``|y|^2 = pre^T G pre``.

    ``G`` is the Gram of the bf16 ``residual_out`` per token. Returns
    ``(residual_out, post_out, comb_out, layer_out)``.
    """
    t = d["x"].shape[0]
    hin = d["x"].float()
    if d["shared"] is not None:
        hin = (d["x"].double() + d["shared"].double()).float()
    res = d["residual"].view(t, HC, HIDDEN).float()
    cmb = d["comb"].reshape(t, HC, HC).float()
    acc = _fma(
        d["post"].reshape(t, HC)[:, :, None],
        hin[:, None, :],
        cmb[:, 0, :, None] * res[:, 0, None, :],
    )
    for i in range(1, HC):
        acc = _fma(cmb[:, i, :, None], res[:, i, None, :], acc)
    residual_out = acc.bfloat16()
    cur = residual_out.float()
    w = _round_tf32(d["fn"]).view(HC3, HC, -1)
    wz = (cur[:, None] * w[None]).sum(dim=(2, 3))
    gram = (cur[:, :, None, :] * cur[:, None, :, :]).sum(dim=-1)
    ms = ((gram[:, 0, 0] + gram[:, 1, 1]) + (gram[:, 2, 2] + gram[:, 3, 3])) / (
        HC * HIDDEN
    )
    rms = 1.0 / (torch.sqrt(ms) + EPS) if fleet else torch.rsqrt(ms + EPS)
    m = wz * rms[:, None]
    s, b = d["hc_scale"], d["hc_base"]
    pre = _sigmoid(_fma(m[:, :HC], s[0], b[:HC])) + EPS
    post = _sigmoid(_fma(m[:, HC : 2 * HC], s[1], b[HC : 2 * HC])) * POST_MULT
    logits = _fma(m[:, 2 * HC :], s[2], b[2 * HC :]).view(-1, HC, HC)
    comb = _sinkhorn(logits, fleet)
    y = pre[:, 0, None] * cur[:, 0]
    for j in range(1, HC):
        y = _fma(pre[:, j, None], cur[:, j], y)
    y = y.bfloat16()
    y_sqsum = (pre[:, :, None] * gram * pre[:, None, :]).sum(dim=(1, 2))
    rn = torch.rsqrt(y_sqsum / HIDDEN + EPS)
    layer = ((y.float() * rn[:, None]) * d["norm_weight"].float()).bfloat16()
    return residual_out, post, comb, layer


def _error(out, ref):
    a, b = out.double().flatten(), ref.double().flatten()
    return ((a - b).norm() / b.norm()).item(), (a - b).abs().max().item()


def _cos(out, ref):
    a, b = out.double().flatten(), ref.double().flatten()
    return torch.nn.functional.cosine_similarity(a, b, dim=0).item()


def _inputs(num_tokens, has_shared, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    randn = lambda *s: torch.randn(*s, generator=g, device="cuda")  # noqa: E731
    rand = lambda *s: torch.rand(*s, generator=g, device="cuda")  # noqa: E731
    pre_base = randn(HC) * 0.2 + torch.tensor([3.0, -3.0, -3.0, -3.0], device="cuda")
    comb_base = torch.eye(HC, device="cuda") * 6.0 - 3.0
    hc_base = torch.cat(
        [pre_base, rand(HC) * -0.3, (comb_base + randn(HC, HC) * 0.3).flatten()]
    )
    lo = torch.tensor([0.05, 0.03, 0.1], device="cuda")
    hi = torch.tensor([0.2, 0.08, 0.4], device="cuda")
    comb_logits = comb_base + randn(num_tokens, HC, HC)
    return dict(
        x=randn(num_tokens, HIDDEN).bfloat16(),
        residual=randn(num_tokens, HC, HIDDEN).bfloat16(),
        post=2.0 * _sigmoid(randn(num_tokens, HC) * 0.3 - 0.2),
        comb=_sinkhorn(comb_logits, False),
        fn=randn(HC3, HC * HIDDEN) * 0.05,
        hc_scale=lo + (hi - lo) * rand(3),
        hc_base=hc_base,
        norm_weight=(randn(HIDDEN) * 0.02 + 0.4).bfloat16(),
        shared=(randn(num_tokens, HIDDEN).bfloat16() if has_shared else None),
    )


def _utccp_shared_sf_ref(sf_u8, pitch):
    t = sf_u8.shape[0]
    padded = ((t + SF_BLOCK_ROWS - 1) // SF_BLOCK_ROWS) * SF_BLOCK_ROWS
    out = torch.empty((SF_WORDS, pitch), dtype=torch.int32, device=sf_u8.device)
    if padded > 0:
        pad = torch.full(
            (padded, SF_WORDS), SHARED_SF_PAD, dtype=torch.int32, device=sf_u8.device
        )
        pad[:t] = sf_u8.contiguous().view(torch.int32)
        perm = (
            pad.view(padded // SF_BLOCK_ROWS, 4, 32, SF_WORDS)
            .transpose(1, 2)
            .reshape(padded, SF_WORDS)
        )
        out[:, :padded] = perm.T
    return out


def _run(
    d,
    fleet,
    use_pdl=True,
    swizzle=False,
    token_tiles=4,
    shared_sf=None,
    shared_sf_pitch=None,
    moe_out=None,
    valid_count=None,
):
    return megallmhc(
        d["x"], d["residual"], d["post"], d["comb"], d["fn"], d["hc_scale"],
        d["hc_base"], d["norm_weight"], shared=d["shared"], use_pdl=use_pdl,
        use_swizzle=swizzle, token_tiles=token_tiles, shared_sf=shared_sf,
        shared_sf_pitch=shared_sf_pitch, moe_out=moe_out,
        valid_count=valid_count, **_kwargs(fleet),
    )  # fmt: skip


@pytest.mark.parametrize("num_tokens", TOKENS)
@pytest.mark.parametrize("has_shared", [False, True])
@pytest.mark.parametrize("fleet", [True, False])
@pytest.mark.parametrize("swizzle", [False, True])
def test_megallmhc(num_tokens, has_shared, fleet, swizzle):
    d = _inputs(num_tokens, has_shared, seed=num_tokens)
    residual_out, layer_out, post_out, comb_out, q, sf = _run(d, fleet, swizzle=swizzle)
    ref_res, ref_post, ref_comb, ref_layer = _reference(d, fleet)
    cos = _cos(residual_out, ref_res)
    assert cos >= MIN_COS, ("residual", cos)
    for name, a, b in (
        ("post", post_out, ref_post),
        ("comb", comb_out, ref_comb),
        ("layer", layer_out, ref_layer),
    ):
        rel, max_abs = _error(a, b)
        rel_tol, abs_tol = TOL[name]
        assert rel <= rel_tol and max_abs <= abs_tol, (name, rel, max_abs)
    ref_q, ref_sf = group_wise_quant(layer_out, mode="w8a8-mxfp8", use_swizzle=swizzle)
    for name, a, b in (("q", q.float(), ref_q.float()), ("sf", sf, ref_sf)):
        cos = _cos(a, b)
        assert cos >= MIN_COS, (name, cos)


@pytest.mark.parametrize("num_tokens", [16, 100, 512])
def test_bitwise_deterministic(num_tokens):
    d = _inputs(num_tokens, True, seed=3)
    base = _run(d, True, use_pdl=False)
    for use_pdl in (False, True):
        for a, b in zip(_run(d, True, use_pdl=use_pdl), base):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def test_fleet_off_by_default():
    d = _inputs(64, True, seed=5)
    kw = _kwargs(False)
    del kw["mhc_align_fleet"]
    out = megallmhc(
        d["x"], d["residual"], d["post"], d["comb"], d["fn"], d["hc_scale"],
        d["hc_base"], d["norm_weight"], shared=d["shared"], **kw,
    )  # fmt: skip
    for a, b in zip(out, _run(d, False)):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.mark.parametrize("swizzle", [False, True])
def test_zero_tokens(swizzle):
    shapes = [(0, 4, 4096), (0, 4096), (0, 4), (0, 4, 4), (0, 4096), (0, 128)]
    d = _inputs(0, False, seed=0)
    out = _run(d, True, swizzle=swizzle)
    assert [tuple(t.shape) for t in out] == shapes
    ssf = torch.full((SF_WORDS, 128), -1, dtype=torch.int32, device="cuda")
    moe = torch.empty((0, HIDDEN), dtype=torch.bfloat16, device="cuda")
    vc = torch.tensor([0], dtype=torch.int32, device="cuda")
    out2 = _run(
        d, True, swizzle=swizzle, shared_sf=ssf, shared_sf_pitch=128,
        moe_out=moe, valid_count=vc,
    )  # fmt: skip
    assert [tuple(t.shape) for t in out2] == shapes
    assert torch.all(ssf == -1)
    # Empty slice from a pitched buffer with explicit pitch or 0 pitch must succeed.
    out3 = _run(
        d, True, swizzle=swizzle, shared_sf=ssf[:, :0], shared_sf_pitch=128
    )  # fmt: skip
    assert [tuple(t.shape) for t in out3] == shapes
    out4 = _run(
        d, True, swizzle=swizzle, shared_sf=ssf.T[:0, :], shared_sf_pitch=0
    )  # fmt: skip
    assert [tuple(t.shape) for t in out4] == shapes


@pytest.mark.parametrize("num_tokens", [16, 96, 160, 192, 512, 1025])
@pytest.mark.parametrize("token_tiles", [1, 2, 7, 8])
def test_token_tiles_invariance(num_tokens, token_tiles):
    d = _inputs(num_tokens, True, seed=num_tokens + 41)
    base = _run(d, False, token_tiles=4)
    out = _run(d, False, token_tiles=token_tiles)
    for a, b in zip(out, base):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def test_16b_aligned_readonly_inputs_accepted():
    d = _inputs(16, True, seed=55)
    # Shift x by 16 bytes (8 bf16 elements): 16B aligned, NOT 32B aligned.
    buf = torch.empty(d["x"].numel() + 8, dtype=torch.bfloat16, device="cuda")
    buf[8:].copy_(d["x"].reshape(-1))
    d16 = dict(d, x=buf[8:].view_as(d["x"]))
    for a, b in zip(_run(d16, False), _run(d, False)):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.mark.parametrize(
    "num_tokens", [1, 7, 16, 31, 32, 127, 128, 129, 160, 192, 256, 512, 1024, 1025]
)
@pytest.mark.parametrize("transpose_sf", [False, True])
@pytest.mark.parametrize("pass_pitch", [False, True])
@pytest.mark.parametrize("sliced", [False, True])
def test_shared_sf_utccp(num_tokens, transpose_sf, pass_pitch, sliced):
    d = _inputs(num_tokens, num_tokens % 2 == 1, seed=num_tokens + 7)
    base = _run(d, False, swizzle=False)
    padded = ((num_tokens + SF_BLOCK_ROWS - 1) // SF_BLOCK_ROWS) * SF_BLOCK_ROWS
    pitch = padded + SF_BLOCK_ROWS
    storage = torch.full((SF_WORDS, pitch), -1, dtype=torch.int32, device="cuda")
    sf_view = storage[:, :padded] if sliced else storage
    sf_arg = sf_view.T if transpose_sf else sf_view
    out = _run(
        d,
        False,
        swizzle=False,
        shared_sf=sf_arg,
        shared_sf_pitch=pitch if pass_pitch else None,
    )
    for a, b in zip(out, base):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    ref = _utccp_shared_sf_ref(base[5], pitch)
    assert torch.equal(storage[:, :padded], ref[:, :padded])
    assert torch.all(storage[:, padded:] == -1)


@pytest.mark.parametrize("num_tokens", [1, 32, 127, 128, 192, 512])
def test_shared_sf_with_swizzle(num_tokens):
    d = _inputs(num_tokens, True, seed=num_tokens + 19)
    base_row = _run(d, False, swizzle=False)
    base_swz = _run(d, False, swizzle=True)
    padded = ((num_tokens + SF_BLOCK_ROWS - 1) // SF_BLOCK_ROWS) * SF_BLOCK_ROWS
    pitch = padded + SF_BLOCK_ROWS
    storage = torch.full((SF_WORDS, pitch), -1, dtype=torch.int32, device="cuda")
    moe = torch.full((num_tokens, HIDDEN), 3.5, dtype=torch.bfloat16, device="cuda")
    v_val = num_tokens // 2
    vc = torch.tensor([v_val], dtype=torch.int32, device="cuda")
    out = _run(
        d,
        False,
        swizzle=True,
        shared_sf=storage,
        shared_sf_pitch=pitch,
        moe_out=moe,
        valid_count=vc,
    )
    for a, b in zip(out, base_swz):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    ref = _utccp_shared_sf_ref(base_row[5], pitch)
    assert torch.equal(storage[:, :padded], ref[:, :padded])
    assert torch.all(storage[:, padded:] == -1)
    if v_val > 0:
        assert torch.all(moe[:v_val] == 3.5)
    if v_val < num_tokens:
        assert torch.all(moe[v_val:] == 0)


@pytest.mark.parametrize("num_tokens", [1, 16, 32, 160, 192, 512, 1024, 1025])
@pytest.mark.parametrize("valid_mode", ["neg", "zero", "half", "full", "over"])
@pytest.mark.parametrize("scalar_vc", [False, True])
def test_moe_out_tail_zero(num_tokens, valid_mode, scalar_vc):
    d = _inputs(num_tokens, False, seed=num_tokens + 13)
    valid_map = {
        "neg": -3,
        "zero": 0,
        "half": num_tokens // 2,
        "full": num_tokens,
        "over": num_tokens + 7,
    }
    raw_valid = valid_map[valid_mode]
    sentinel = torch.tensor(3.5, dtype=torch.bfloat16, device="cuda")
    moe = torch.full(
        (num_tokens, HIDDEN), sentinel.item(), dtype=torch.bfloat16, device="cuda"
    )
    vc = torch.tensor(
        raw_valid if scalar_vc else [raw_valid], dtype=torch.int32, device="cuda"
    )
    _run(d, False, swizzle=False, moe_out=moe, valid_count=vc)
    clamped = max(0, min(raw_valid, num_tokens))
    if clamped > 0:
        assert torch.all(moe[:clamped] == sentinel)
    if clamped < num_tokens:
        assert torch.all(moe[clamped:] == 0)


@pytest.mark.parametrize("num_tokens", [32, 192, 512, 1024])
def test_cuda_graph_replay_varying_valid_count(num_tokens):
    d = _inputs(num_tokens, True, seed=num_tokens + 31)
    padded = ((num_tokens + SF_BLOCK_ROWS - 1) // SF_BLOCK_ROWS) * SF_BLOCK_ROWS
    pitch = padded + SF_BLOCK_ROWS
    ssf = torch.full((SF_WORDS, pitch), -1, dtype=torch.int32, device="cuda")
    moe = torch.full((num_tokens, HIDDEN), 2.5, dtype=torch.bfloat16, device="cuda")
    vc = torch.tensor([num_tokens], dtype=torch.int32, device="cuda")
    # Warm up eager outside capture, then capture and replay with changing inputs.
    _run(
        d,
        False,
        swizzle=False,
        shared_sf=ssf,
        shared_sf_pitch=pitch,
        moe_out=moe,
        valid_count=vc,
    )
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_out = _run(
            d, False, swizzle=False, shared_sf=ssf, shared_sf_pitch=pitch,
            moe_out=moe, valid_count=vc,
        )  # fmt: skip
    for next_valid in (num_tokens, num_tokens // 2, 0, num_tokens - 1):
        d2 = _inputs(num_tokens, True, seed=num_tokens + next_valid + 100)
        d["x"].copy_(d2["x"])
        d["shared"].copy_(d2["shared"])
        moe.fill_(2.5)
        ssf.fill_(-1)
        vc.fill_(next_valid)
        graph.replay()
        eager_out = _run(d, False, swizzle=False)
        for a, b in zip(g_out, eager_out):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
        ref_ssf = _utccp_shared_sf_ref(eager_out[5], pitch)
        assert torch.equal(ssf[:, :padded], ref_ssf[:, :padded])
        assert torch.all(ssf[:, padded:] == -1)
        if next_valid > 0:
            assert torch.all(moe[:next_valid] == 2.5)
        if next_valid < num_tokens:
            assert torch.all(moe[next_valid:] == 0)


@pytest.mark.parametrize("pair", [(192, 256), (1025, 1536)])
def test_multistream_and_concurrent_cuda_graphs(pair):
    t_a, t_b = pair
    d_a = _inputs(t_a, True, seed=71)
    d_b = _inputs(t_b, False, seed=73)
    ref_a = _run(d_a, False, swizzle=False)
    ref_b = _run(d_b, True, swizzle=False)
    s_a, s_b = torch.cuda.Stream(), torch.cuda.Stream()
    torch.cuda.synchronize()
    # Concurrent eager execution on two independent non-blocking streams.
    for _ in range(16):
        with torch.cuda.stream(s_a):
            out_a = _run(d_a, False, swizzle=False)
        with torch.cuda.stream(s_b):
            out_b = _run(d_b, True, swizzle=False)
    torch.cuda.synchronize()
    for a, r in zip(out_a, ref_a):
        assert torch.equal(a.view(torch.uint8), r.view(torch.uint8))
    for b, r in zip(out_b, ref_b):
        assert torch.equal(b.view(torch.uint8), r.view(torch.uint8))

    # Capture two graphs directly on fresh streams (no prior warmup on those streams)
    # and replay both concurrently across streams.
    s_ga, s_gb = torch.cuda.Stream(), torch.cuda.Stream()
    g_a, g_b = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(g_a, stream=s_ga):
        go_a = _run(d_a, False, swizzle=False)
    with torch.cuda.graph(g_b, stream=s_gb):
        go_b = _run(d_b, True, swizzle=False)
    torch.cuda.synchronize()
    for _ in range(16):
        with torch.cuda.stream(s_ga):
            g_a.replay()
        with torch.cuda.stream(s_gb):
            g_b.replay()
    torch.cuda.synchronize()
    for a, r in zip(go_a, ref_a):
        assert torch.equal(a.view(torch.uint8), r.view(torch.uint8))
    for b, r in zip(go_b, ref_b):
        assert torch.equal(b.view(torch.uint8), r.view(torch.uint8))


def _bad_x(d):
    d["x"] = d["x"][:, :2048].contiguous()


def _bad_dtype(d):
    d["residual"] = d["residual"].float()


def _non_contiguous(d):
    d["residual"] = d["residual"].transpose(0, 1).contiguous().transpose(0, 1)


def _bad_numel(d):
    d["post"] = d["post"][:-1]


def _bad_shared(d):
    d["shared"] = d["x"][:-1]


def _bad_device(d):
    d["norm_weight"] = d["norm_weight"].cpu()


def _unaligned_x(d):
    buf = torch.empty(d["x"].numel() + 1, dtype=torch.bfloat16, device="cuda")
    d["x"] = buf[1:].view_as(d["x"])


def _unaligned_post(d):
    buf = torch.empty(d["post"].numel() + 1, dtype=torch.float32, device="cuda")
    d["post"] = buf[1:].view_as(d["post"])


@pytest.mark.parametrize(
    "mutate, error",
    [
        pytest.param(_bad_x, "unsupported hidden size 2048", id="x_hidden"),
        pytest.param(_bad_dtype, "residual must be a contiguous BFloat16", id="dtype"),
        pytest.param(_non_contiguous, "residual must be a contiguous", id="layout"),
        pytest.param(_bad_numel, "post must be .* of 32 elements", id="numel"),
        pytest.param(_bad_shared, "shared must be .* of 32768 elements", id="shared"),
        pytest.param(_bad_device, "norm_weight must be .* on cuda", id="device"),
        pytest.param(_unaligned_x, "x pointer must be 16-byte aligned", id="align_x"),
        pytest.param(
            _unaligned_post, "post pointer must be 16-byte aligned", id="align_post"
        ),
    ],
)
def test_rejects(mutate, error):
    d = _inputs(8, False, seed=0)
    mutate(d)
    with pytest.raises(RuntimeError, match=error):
        _run(d, True)


@pytest.mark.parametrize("bad_tiles", [0, -2])
def test_rejects_token_tiles(bad_tiles):
    d = _inputs(8, False, seed=0)
    with pytest.raises(RuntimeError, match="token_tiles must be >= 1"):
        _run(d, True, token_tiles=bad_tiles)


def _pitched_sf_overlapping_x(d):
    raw = d["x"].view(torch.int32).reshape(-1)
    # 32 x 256 pitched storage sliced to [32, 128] (rows_avail < pitch) overlapping x.
    storage = raw[: SF_WORDS * 256].view(SF_WORDS, 256)
    return {"shared_sf": storage[:, :128], "shared_sf_pitch": 256}


def _pitched_sf_overlapping_moe_out(d):
    moe = torch.empty((8, HIDDEN), dtype=torch.bfloat16, device="cuda")
    storage = moe.view(torch.int32).reshape(-1)[: SF_WORDS * 256].view(SF_WORDS, 256)
    vc = torch.tensor([4], dtype=torch.int32, device="cuda")
    return {
        "shared_sf": storage.T[:128, :],
        "shared_sf_pitch": 256,
        "moe_out": moe,
        "valid_count": vc,
    }


def _pitched_sf_overlapping_valid_count(d):
    storage = torch.empty((SF_WORDS, 256), dtype=torch.int32, device="cuda")
    moe = torch.empty((8, HIDDEN), dtype=torch.bfloat16, device="cuda")
    vc = storage[1, 10:11]
    return {
        "shared_sf": storage[:, :128],
        "shared_sf_pitch": 256,
        "moe_out": moe,
        "valid_count": vc,
    }


def _unaligned_moe_out_16b(d):
    buf = torch.empty(8 * HIDDEN + 8, dtype=torch.bfloat16, device="cuda")
    return {
        "moe_out": buf[8:].view(8, HIDDEN),
        "valid_count": torch.tensor([4], dtype=torch.int32, device="cuda"),
    }


def _dlpack_alias_sf_overlapping_x(d):
    alias = torch.from_dlpack(d["x"]).view(torch.int32).reshape(-1)
    storage = alias[: SF_WORDS * 256].view(SF_WORDS, 256)
    return {"shared_sf": storage[:, :128], "shared_sf_pitch": 256}


@pytest.mark.parametrize(
    "extra, error",
    [
        pytest.param(
            lambda d: {"shared_sf_pitch": 128},
            "shared_sf_pitch requires shared_sf",
            id="pitch_without_sf",
        ),
        pytest.param(
            lambda d: {
                "shared_sf": torch.empty((16, 128), dtype=torch.int32, device="cuda")
            },
            "shared_sf must have shape",
            id="sf_bad_shape",
        ),
        pytest.param(
            lambda d: {
                "shared_sf": torch.empty(
                    (SF_WORDS, 96), dtype=torch.int32, device="cuda"
                )
            },
            "shared_sf pitch .* invalid",
            id="sf_bad_pitch",
        ),
        pytest.param(
            lambda d: {
                "shared_sf": torch.empty(
                    (SF_WORDS, 128), dtype=torch.int32, device="cuda"
                ),
                "shared_sf_pitch": 256,
            },
            "shared_sf_pitch .* must match",
            id="sf_pitch_mismatch",
        ),
        pytest.param(
            lambda d: {
                "shared_sf": torch.empty(
                    (1, 128), dtype=torch.int32, device="cuda"
                ).expand(SF_WORDS, 128),
            },
            "shared_sf must have shape",
            id="sf_broadcast",
        ),
        pytest.param(
            lambda d: {
                "shared_sf": d["x"]
                .view(torch.int32)
                .reshape(-1)[: SF_WORDS * 128]
                .view(SF_WORDS, 128),
            },
            "overlap",
            id="sf_overlap_x",
        ),
        pytest.param(_pitched_sf_overlapping_x, "overlap", id="sf_pitched_overlap_x"),
        pytest.param(
            _pitched_sf_overlapping_moe_out, "overlap", id="sf_pitched_overlap_moe_out"
        ),
        pytest.param(
            _pitched_sf_overlapping_valid_count, "overlap", id="sf_pitched_overlap_vc"
        ),
        pytest.param(
            _dlpack_alias_sf_overlapping_x, "overlap", id="sf_dlpack_overlap_x"
        ),
        pytest.param(
            _unaligned_moe_out_16b,
            "moe_out pointer must be 32-byte aligned",
            id="moe_align_32b",
        ),
        pytest.param(
            lambda d: {
                "moe_out": torch.empty((8, HIDDEN), dtype=torch.bfloat16, device="cuda")
            },
            "moe_out and valid_count must both",
            id="moe_without_vc",
        ),
        pytest.param(
            lambda d: {
                "valid_count": torch.tensor([4], dtype=torch.int32, device="cuda")
            },
            "moe_out and valid_count must both",
            id="vc_without_moe",
        ),
        pytest.param(
            lambda d: {
                "moe_out": torch.empty(
                    (4, HIDDEN), dtype=torch.bfloat16, device="cuda"
                ),
                "valid_count": torch.tensor([4], dtype=torch.int32, device="cuda"),
            },
            "moe_out must have shape",
            id="moe_bad_shape",
        ),
        pytest.param(
            lambda d: {
                "moe_out": torch.empty(
                    (8, HIDDEN), dtype=torch.bfloat16, device="cuda"
                ),
                "valid_count": torch.tensor([4, 4], dtype=torch.int32, device="cuda"),
            },
            "valid_count must be a contiguous 1-element Int",
            id="vc_bad_numel",
        ),
        pytest.param(
            lambda d: {
                "moe_out": d["x"],
                "valid_count": torch.tensor([4], dtype=torch.int32, device="cuda"),
            },
            "overlap",
            id="moe_overlap_x",
        ),
    ],
)
def test_rejects_optional_outputs(extra, error):
    d = _inputs(8, False, seed=0)
    with pytest.raises(RuntimeError, match=error):
        _run(d, True, **extra(d))


@pytest.mark.parametrize("bad_repeat", [0, -1])
def test_rejects_sinkhorn_repeat(bad_repeat):
    d = _inputs(8, False, seed=0)
    kw = _kwargs(True)
    kw["sinkhorn_repeat"] = bad_repeat
    with pytest.raises(RuntimeError, match="sinkhorn_repeat must be in"):
        megallmhc(
            d["x"], d["residual"], d["post"], d["comb"], d["fn"], d["hc_scale"],
            d["hc_base"], d["norm_weight"], **kw,
        )  # fmt: skip
