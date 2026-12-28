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

from __future__ import annotations

import os
import subprocess
import sys
from typing import NamedTuple

import pytest
import torch

from halops import prefill_pair_mla
from tests.utils.prefill_pair_mla_utils import (
    C128_PAGE,
    DIM,
    FP4_ROW_BYTES,
    FP4_SWA_PAGE,
    HEADS,
    SCALE,
    Batch,
    Req,
    cp_local,
    cu_offsets,
    dequant,
    fp4_page_stride,
    fp4_pool,
    fp8_pool,
    grid_rows,
    make_batch,
    make_cache,
    make_fp4_cache,
    positions,
    q_norm_rope,
    references,
    rope_freqs,
    score,
)

# Both the kernel and FlashMLA round P and O to bf16: against the fp32
# reference they measure RMS ~2.0e-3 and a worst element ~7e-3.
RMS_TOL = 2.5e-3
MAX_TOL = 1.2e-2


class Case(NamedTuple):
    """One batch of requests; exercises names the kernel path it adds."""

    name: str
    reqs: list[Req]
    exercises: str
    quick: bool = False


def params(cases: list[Case]):
    """One param per case; `quick` rides along as a marker."""
    return [
        pytest.param(c, marks=[pytest.mark.quick] if c.quick else [], id=c.name)
        for c in cases
    ]


# Odd chunks, a 1-token request, a chunk starting at position 0.
VARLEN_REQS = [
    Req(1023, 65536),
    Req(1, 70001),
    Req(2048, 131072),
    Req(517, 517),
    Req(2, 9000),
]

# SWA replay: a replay start inside and outside the 128-key window, and
# requests with the arena overlay but no clamp.
REPLAY_REQS = [
    Req(1023, 65536, 37),
    Req(1, 70001, 0),
    Req(517, 517, 0),
    Req(2, 9000, 1),
    Req(300, 4000, 127),
    Req(777, 50000, 60, clamp=False),
    Req(64, 8000, 3, clamp=False),
]

# One request of T tokens.  kQst: a pair has at most 5 key
# tiles; predq: c128 width >= 512 with T >= 256, or width 256 with T >= 4096.
UNIFORM_CASES = [
    Case("T2-ctx256", [Req(2, 256)], "kQst, one pair, combine", quick=True),
    Case("T64-ctx4K", [Req(64, 4096)], "kQst, 32 pairs, combine", quick=True),
    Case("T2048-ctx2K", [Req(2048, 2048)], "kQst, no combine, chunk from 0"),
    Case("T1024-ctx32K", [Req(1024, 32768)], "streaming, fp8 c128"),
    Case("T1024-ctx64K", [Req(1024, 65536)], "predq, c128 width 512"),
    Case("T4096-ctx32K", [Req(4096, 32768)], "predq, c128 width 256"),
    Case("T64-ctx1M", [Req(64, 1048576)], "streaming, 32 pairs, combine"),
    Case("T256-ctx1M", [Req(256, 1048576)], "predq, long key streams"),
]

COMBINE = Case("combine", [Req(2, 65536)], "one pair split by the combine kernel")
QST = Case("qst", [Req(2048, 2048)], "kQst kernels")
STREAMING = Case("streaming", VARLEN_REQS, "streaming kernels with predq")

CP_RANKS = [
    pytest.param(cp, rank, id=f"cp{cp}-rank{rank}")
    for cp, rank in ((2, 1), (4, 0), (8, 7))
]


def run(batch: Batch, sink: bool = True, **kwargs) -> torch.Tensor:
    return prefill_pair_mla(
        batch.q,
        batch.swa,
        batch.swa_idx,
        batch.swa_len,
        batch.c128,
        batch.c_idx,
        batch.c_len,
        batch.sink if sink else None,
        SCALE,
        **kwargs,
    )


def run_flashmla(batch: Batch) -> torch.Tensor:
    fm = pytest.importorskip("sgl_kernel.flash_mla")
    return fm.flash_mla_with_kvcache(
        q=batch.q,
        k_cache=batch.swa,
        head_dim_v=DIM,
        block_table=None,
        cache_seqlens=None,
        tile_scheduler_metadata=fm.get_mla_metadata()[0],
        softmax_scale=SCALE,
        is_fp8_kvcache=True,
        indices=batch.swa_idx,
        topk_length=batch.swa_len,
        attn_sink=batch.sink,
        extra_k_cache=batch.c128,
        extra_indices_in_kvcache=batch.c_idx,
        extra_topk_length=batch.c_len,
    )[0]


def check(o: torch.Tensor, batch: Batch, sink: bool = True, rows=None):
    """Against the fp32 reference on rows (default every row)."""
    assert torch.isfinite(o).all(), "non-finite output"
    if rows is None:
        rows = list(range(batch.q.shape[0]))
    refs = references(batch, rows, sink)
    worst, rms = score(o, rows, refs)
    assert rms <= RMS_TOL and worst <= MAX_TOL, f"rms {rms:.3e} max {worst:.3e}"
    return rows, refs, worst, rms


def varlen_kwargs(lens: list[int], swa_shift: int = 1) -> dict:
    cu_seqlens, cu_pairs = cu_offsets(lens)
    return dict(cu_seqlens=cu_seqlens, cu_pairs=cu_pairs, swa_shift=swa_shift)


def case_kwargs(case: Case) -> dict:
    return varlen_kwargs([r.tokens for r in case.reqs])


def cp_reqs(cp: int) -> list[Req]:
    """VARLEN_REQS with the token count padded to a multiple of cp."""
    reqs = list(VARLEN_REQS)
    pad = -sum(r.tokens for r in reqs) % cp
    if pad:  # the padding rows form one more request
        reqs.append(Req(pad, pad))
    return reqs


@pytest.mark.parametrize("case", params(UNIFORM_CASES))
def test_uniform(case: Case):
    """One request, against the fp32 reference."""
    batch = make_batch(case.reqs)
    check(run(batch, **case_kwargs(case)), batch)


# FP4 predq must decode the same bf16 rows as the LUT reference.  Shared-grid
# fp8/fp4 pools additionally require bit-exact outputs through the same run path.
@pytest.mark.parametrize(
    "tokens,ctx",
    [
        pytest.param(32, 2048),
        pytest.param(1, 1, marks=pytest.mark.quick),
        pytest.param(7, 300, marks=pytest.mark.quick),
    ],
)
def test_fp4_matches_fp8_bitexact(tokens: int, ctx: int):
    """Identical decoded rows -> the kernel must be bitwise identical."""

    def grid_cache(pages, page_size):
        return fp8_pool(grid_rows(pages * page_size), page_size)

    fp8 = make_batch(
        [Req(tokens, ctx)], swa_page=FP4_SWA_PAGE, cache_factory=grid_cache
    )
    swa_rows = torch.arange(fp8.swa.shape[0] * fp8.swa.shape[1], device="cuda")
    c128_rows = torch.arange(fp8.c128.shape[0] * fp8.c128.shape[1], device="cuda")
    swa_k, c128_k = dequant(fp8.swa, swa_rows), dequant(fp8.c128, c128_rows)
    fp4 = fp8._replace(
        swa=fp4_pool(swa_k, FP4_SWA_PAGE),
        c128=fp4_pool(c128_k, C128_PAGE),
    )
    assert torch.equal(swa_k, dequant(fp4.swa, swa_rows))
    assert torch.equal(c128_k, dequant(fp4.c128, c128_rows))
    kwargs = varlen_kwargs([tokens])
    assert torch.equal(run(fp8, **kwargs), run(fp4, **kwargs))


@pytest.mark.parametrize(
    "tokens,ctx",
    [
        pytest.param(64, 4096),
        pytest.param(256, 1024),
        pytest.param(17, 700, marks=pytest.mark.quick),
    ],
)
def test_fp4_accuracy(tokens: int, ctx: int):
    """Random fp4 bytes against the shared fp32 attention and LUT decoding."""
    batch = make_batch(
        [Req(tokens, ctx)], swa_page=FP4_SWA_PAGE, cache_factory=make_fp4_cache
    )
    check(run(batch, **varlen_kwargs([tokens])), batch)


@pytest.mark.quick
def test_varlen():
    """Requests of different lengths through cu_seqlens / cu_pairs."""
    batch = make_batch(VARLEN_REQS)
    check(run(batch, **case_kwargs(STREAMING)), batch)


def test_replay():
    """SWA keys partly read from the per-request replay arena."""
    batch = make_batch(REPLAY_REQS)
    check(run(batch, **varlen_kwargs([r.tokens for r in REPLAY_REQS])), batch)


@pytest.mark.parametrize("cp,rank", CP_RANKS)
def test_cp(cp: int, rank: int):
    """CP round-robin: rank's tokens of a cp-way split."""
    local, lens = cp_local(make_batch(cp_reqs(cp)), cp, rank)
    check(run(local, **varlen_kwargs(lens, swa_shift=cp)), local)


def test_no_sink():
    """attn_sink = None, with an odd request length."""
    batch = make_batch([Req(517, 517)])
    check(run(batch, sink=False, **varlen_kwargs([517])), batch, sink=False)


@pytest.mark.parametrize("sink", [True, False], ids=["sink", "no-sink"])
@pytest.mark.parametrize(
    "req", [Req(2, 65536), Req(512, 262144)], ids=["combine", "in-kernel-merge"]
)
def test_no_keys(req: Req, sink: bool):
    """Tokens with no valid key output zeros, also when their pair is split:
    one pair is split by the combine kernel, 256 pairs are cut by the
    in-kernel merge's range boundaries."""
    batch = make_batch([req])
    swa_len, c_len = batch.swa_len.clone(), batch.c_len.clone()
    swa_len[0::2] = 0
    c_len[0::2] = 0
    batch = batch._replace(swa_len=swa_len, c_len=c_len)
    o = run(batch, sink, **varlen_kwargs([req.tokens])).view(-1, HEADS, DIM)
    assert torch.isfinite(o).all(), "non-finite output"
    assert not o[0::2].any(), "a token with no keys has non-zero output"
    check(o, batch, sink, rows=list(range(1, req.tokens, 2)))


def skip_keys(idx: torch.Tensor, lens: torch.Tensor, rows: int) -> torch.Tensor:
    """idx with some row ids inside the lengths replaced, the same way in
    every token so pairs keep their structure: v % 7 == 3 by -1 and
    v % 11 == 5 by v + rows (past the pool)."""
    inside = torch.arange(idx.shape[-1], device=idx.device) < lens[:, None, None]
    far = torch.where(inside & (idx % 11 == 5), idx + rows, idx)
    return torch.where(inside & (idx % 7 == 3), -1, far)


TRAP_ENV = "PREFILL_PAIR_MLA_TRAP"


def expect_trap(case: str) -> None:
    """Run test_trap_<case> in a fresh process and require it to fail on the
    kernel's trap: a device-side trap poisons the CUDA context, so the case
    must not run in the process that checks it."""
    r = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            __file__,
            "-q",
            "-p",
            "no:cacheprovider",
            "-k",
            f"trap_{case}",
        ],
        capture_output=True,
        text=True,
        timeout=1800,
        env=dict(os.environ, **{TRAP_ENV: "1"}),
    )
    log = r.stdout + r.stderr
    assert "no tests ran" not in log, log
    assert r.returncode != 0, f"trap_{case} did not fail:\n{log}"
    # Whatever the trap reported before dying: the launch error, or the
    # printf when the context flushed it.
    assert "unspecified launch failure" in log or "invalid KV metadata" in log, log


def test_invalid_keys():
    """Out-of-pool and negative row ids are empty rows, not an error."""
    req = Req(1024, 65536)
    batch = make_batch([req])
    batch = batch._replace(
        swa_idx=skip_keys(
            batch.swa_idx, batch.swa_len, batch.swa.shape[0] * batch.swa.shape[1]
        ),
        c_idx=skip_keys(
            batch.c_idx, batch.c_len, batch.c128.shape[0] * batch.c128.shape[1]
        ),
    )
    o = run(batch, **varlen_kwargs([req.tokens])).view(-1, HEADS, DIM)
    assert torch.isfinite(o).all(), "non-finite output"


def test_padding_rows():
    """Rows past the extend tokens keep sglang's -1 c128 padding and a clamped
    length of 1: they attend nothing and must not count as broken metadata."""
    reqs = [Req(1024, 65536), Req(1000, 65536), Req(2, 65536)]
    batch = make_batch(reqs)
    pad = batch.c_idx.shape[0] - 2  # the trailing request is the padding
    batch = batch._replace(
        # rows(core.c128_page_indices, -1) / rows(core.c128_topk_lengths_clamp1, 1)
        c_idx=torch.cat(
            [batch.c_idx[:pad], batch.c_idx.new_full(batch.c_idx[pad:].shape, -1)]
        ),
        c_len=torch.cat([batch.c_len[:pad], batch.c_len.new_full((2,), 1)]),
        # rows(core.swa_page_indices, 0) / rows(core.swa_topk_lengths, 1)
        swa_idx=torch.cat(
            [
                batch.swa_idx[:pad],
                batch.swa_idx.new_zeros(batch.swa_idx[pad:].shape),
            ]
        ),
        swa_len=torch.cat([batch.swa_len[:pad], batch.swa_len.new_full((2,), 1)]),
    )
    o = run(batch, **varlen_kwargs([r.tokens for r in reqs])).view(-1, HEADS, DIM)
    check(o, batch, rows=list(range(pad)))


def test_c128_not_prefix():
    """c128 lists that are not a prefix of the request's last token's would
    read the wrong workspace rows, so the kernel traps."""
    expect_trap("c128_not_prefix")


@pytest.mark.skipif(not os.environ.get(TRAP_ENV), reason="runs only from expect_trap")
def test_trap_c128_not_prefix():
    """Pair (100, 101) with both c128 lists moved one row up, and pair
    (600, 601) with only 601's rows after a's first 448 changed: neither
    nests under the request's last token."""
    req = Req(1024, 65536)
    batch = make_batch([req])
    c_idx, c_len = batch.c_idx.clone(), batch.c_len.clone()
    cols = torch.arange(c_idx.shape[-1], device="cuda")
    for t in (100, 101):
        c_idx[t, 0] = torch.where(cols < c_len[t], cols + 1, -1)
    c_len[600], c_len[601] = 448, 512
    c_idx[600, 0] = torch.where(cols < 448, cols, -1)
    c_idx[601, 0] = torch.where(cols < 448, cols, cols + 1)
    batch = batch._replace(c_idx=c_idx, c_len=c_len)
    run(batch, **varlen_kwargs([req.tokens]))
    torch.cuda.synchronize()


@pytest.mark.parametrize("case", params([COMBINE, QST, STREAMING]))
def test_no_pdl(case: Case):
    """Without PDL; the default call (with PDL) agrees."""
    batch = make_batch(case.reqs)
    kwargs = case_kwargs(case)
    o = run(batch, use_pdl=False, **kwargs)
    check(o, batch)
    assert torch.equal(run(batch, **kwargs), o)


def test_page_size():
    """Pool page sizes other than the default 128 (SWA) and 2 (c128)."""
    batch = make_batch(VARLEN_REQS, 64, 1)
    check(run(batch, **case_kwargs(STREAMING)), batch)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 GPUs")
@pytest.mark.parametrize("case", params([COMBINE, STREAMING]))
def test_other_device(case: Case):
    """cuda:1 inputs, the current device being cuda:0, run on cuda:1 with its
    own workspaces and give cuda:0's bits."""
    batch = make_batch(case.reqs)
    kwargs = case_kwargs(case)
    o = run(batch, **kwargs)

    def to1(x):  # keeps the caches' padded page stride
        if not torch.is_tensor(x):
            return x
        y = torch.empty_strided(x.shape, x.stride(), dtype=x.dtype, device="cuda:1")
        return y.copy_(x)

    batch1 = batch._replace(**{k: to1(v) for k, v in batch._asdict().items()})
    o1 = run(batch1, **{k: to1(v) for k, v in kwargs.items()})
    assert o1.device == torch.device("cuda:1")
    assert torch.equal(o1.cpu(), o.cpu())
    assert torch.equal(run(batch, **kwargs), o)


@pytest.mark.parametrize("case", params([COMBINE, STREAMING]))
def test_cuda_graph(case: Case):
    """A call captured after an eager one of the same shape replays on new q
    like an eager call."""
    batch = make_batch(case.reqs)
    kwargs = case_kwargs(case)
    run(batch, **kwargs)  # sizes the workspaces outside the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        o = run(batch, **kwargs)
    for _ in range(2):
        batch.q.copy_(torch.randn_like(batch.q))
        graph.replay()
        assert torch.equal(o, run(batch, **kwargs))


def test_empty():
    """T = 0 returns an empty output without a launch."""
    batch = make_batch([Req(2, 256)])
    batch = batch._replace(
        q=batch.q[:0],
        swa_idx=batch.swa_idx[:0],
        swa_len=batch.swa_len[:0],
        c_idx=batch.c_idx[:0],
        c_len=batch.c_len[:0],
    )
    assert run(batch, **varlen_kwargs([0])).numel() == 0


FLASHMLA_CASES = [
    Case("uniform", [Req(1024, 65536)], "predq"),
    Case("replay", REPLAY_REQS, "varlen with the replay arena"),
]


@pytest.mark.parametrize("case", params(FLASHMLA_CASES))
def test_vs_flashmla(case: Case):
    """Not less accurate than FlashMLA on the same inputs."""
    batch = make_batch(case.reqs)
    o = run(batch, **case_kwargs(case))
    rows, refs, worst, rms = check(o, batch)
    fm_worst, fm_rms = score(run_flashmla(batch), rows, refs)
    assert (
        rms <= fm_rms * 1.02 and worst <= fm_worst * 1.25
    ), f"rms {rms:.3e} vs flashmla {fm_rms:.3e}, max {worst:.3e} vs {fm_worst:.3e}"


# Fused q_norm_rope: q is a raw projection (per-head scales, a few outlier
# channels).
QNR_EPS = 1e-6
QNR_CASES = [
    Case("short", [Req(64, 256)], "kQst kernels", quick=True),
    Case("uniform-fp8", [Req(1024, 32768)], "streaming, fp8 c128"),
    Case("uniform", [Req(1024, 65536)], "streaming, predq"),
    Case("varlen", VARLEN_REQS, "varlen, predq"),
    Case("replay", REPLAY_REQS, "varlen with the replay arena"),
]


def qnr_inputs(reqs: list[Req]):
    """A batch with a raw q, its token positions and RoPE frequencies."""
    batch = make_batch(reqs)
    t = batch.q.shape[0]
    q = torch.randn(t, HEADS, DIM, device="cuda")
    q *= torch.rand(1, HEADS, 1, device="cuda") * 4 + 0.5
    q[..., torch.randint(0, DIM, (8,), device="cuda")] *= 20
    batch = batch._replace(q=q.bfloat16())
    return batch, positions(reqs), rope_freqs(max(r.ctx for r in reqs))


def run_qnr(batch: Batch, pos, freqs, **kwargs) -> torch.Tensor:
    return run(batch, q_positions=pos, q_freqs=freqs, q_norm_eps=QNR_EPS, **kwargs)


def score_qnr(o: torch.Tensor, batch: Batch, q_ref: torch.Tensor):
    assert torch.isfinite(o).all(), "non-finite output"
    rows = list(range(batch.q.shape[0]))
    return score(o, rows, references(batch, rows, q=q_ref))


@pytest.mark.parametrize("case", params(QNR_CASES))
def test_qnr(case: Case):
    """Against fp32 q_norm_rope and attention, and not less accurate than
    q_norm_rope rounded to bf16 first (the unfused path)."""
    batch, pos, freqs = qnr_inputs(case.reqs)
    kwargs = case_kwargs(case)
    q_ref = q_norm_rope(batch.q, pos, freqs, QNR_EPS)
    worst, rms = score_qnr(run_qnr(batch, pos, freqs, **kwargs), batch, q_ref)
    assert rms <= RMS_TOL and worst <= MAX_TOL, f"rms {rms:.3e} max {worst:.3e}"
    unfused = run(batch._replace(q=q_ref.bfloat16()), **kwargs)
    sep_worst, sep_rms = score_qnr(unfused, batch, q_ref)
    assert (
        rms <= sep_rms * 1.02 and worst <= sep_worst * 1.25
    ), f"rms {rms:.3e} vs unfused {sep_rms:.3e}, max {worst:.3e} vs {sep_worst:.3e}"


@pytest.mark.parametrize("layout", ["int32-pos-fp32-freqs", "q-4d", "q-strided"])
def test_qnr_layouts(layout: str):
    """int32 positions with float32 frequencies, a [T, 1, 64, 512] q, or a q
    with a token stride give the bits of the default layout."""
    batch, pos, freqs = qnr_inputs(VARLEN_REQS)
    kwargs = case_kwargs(STREAMING)
    o = run_qnr(batch, pos, freqs, **kwargs)
    if layout == "int32-pos-fp32-freqs":
        pos, freqs = pos.int(), torch.view_as_real(freqs).flatten(-2).contiguous()
    elif layout == "q-4d":
        batch = batch._replace(q=batch.q.unsqueeze(1))
    else:
        t = batch.q.shape[0]
        wide = torch.zeros(t, 3 * HEADS * DIM, dtype=torch.bfloat16, device="cuda")
        q_view = wide[:, HEADS * DIM : 2 * HEADS * DIM].view(t, HEADS, DIM)
        q_view.copy_(batch.q)
        batch = batch._replace(q=q_view)
    o2 = run_qnr(batch, pos, freqs, **kwargs)
    assert o2.shape == batch.q.shape
    assert torch.equal(o2.view_as(o), o)


def test_qnr_cp():
    """CP round-robin: the last rank's tokens and positions of a 4-way split."""
    cp, rank = 4, 3
    batch, pos, freqs = qnr_inputs(cp_reqs(cp))
    local, lens = cp_local(batch, cp, rank)
    lpos = pos[rank::cp].contiguous()
    o = run_qnr(local, lpos, freqs, **varlen_kwargs(lens, swa_shift=cp))
    worst, rms = score_qnr(o, local, q_norm_rope(local.q, lpos, freqs, QNR_EPS))
    assert rms <= RMS_TOL and worst <= MAX_TOL, f"rms {rms:.3e} max {worst:.3e}"


# Invalid inputs: each case changes some arguments of a valid call (the
# 64 tokens of ARG_REQ as two 32-token requests) and expects the host check
# that names the violated constraint.
ARG_REQ = Req(64, 256)


@pytest.fixture
def prefill_args() -> dict:
    """Valid `prefill_pair_mla` arguments for ARG_REQ."""
    b = make_batch([ARG_REQ])
    return dict(
        q=b.q,
        swa_k_cache=b.swa,
        swa_indices=b.swa_idx,
        swa_lengths=b.swa_len,
        c128_k_cache=b.c128,
        c128_indices=b.c_idx,
        c128_lengths=b.c_len,
        attn_sink=b.sink,
        softmax_scale=SCALE,
        **cu_args(),
    )


def qnr_args() -> dict:
    return dict(q_positions=positions([ARG_REQ]), q_freqs=rope_freqs(ARG_REQ.ctx))


def cu_args(dtype: torch.dtype = torch.int32) -> dict:
    t = ARG_REQ.tokens
    return dict(
        cu_seqlens=torch.tensor([0, t // 2, t], dtype=dtype, device="cuda"),
        cu_pairs=torch.tensor([0, t // 4, t // 2], dtype=dtype, device="cuda"),
    )


def strided(x: torch.Tensor) -> torch.Tensor:
    """x's values with a last-dim stride of 2 (not contiguous)."""
    return torch.stack([x, x], -1)[..., 0]


def raw_q(token_stride: int, offset: int = 0) -> torch.Tensor:
    """[T, 64, 512] bf16 view of a [T, token_stride] buffer at offset."""
    buf = torch.zeros(ARG_REQ.tokens, token_stride, dtype=torch.bfloat16, device="cuda")
    return buf[:, offset : offset + HEADS * DIM].view(-1, HEADS, DIM)


def short_stride_cache(pages: int = 2, page_size: int = 128) -> torch.Tensor:
    """[pages, page_size, 1, 584] with a page stride of page_size * 576 B."""
    buf = torch.zeros(pages * page_size * 584, dtype=torch.uint8, device="cuda")
    return buf.as_strided((pages, page_size, 1, 584), (page_size * 576, 584, 584, 1))


def strided_fp4_cache(stride: int, pages: int = 2) -> torch.Tensor:
    """fp4 c128 pool [pages, 2, 1, 288] with an explicit page stride."""
    buf = torch.zeros(
        pages * fp4_page_stride(C128_PAGE), dtype=torch.uint8, device="cuda"
    )
    return buf.as_strided(
        (pages, C128_PAGE, 1, FP4_ROW_BYTES),
        (stride, FP4_ROW_BYTES, FP4_ROW_BYTES, 1),
    )


QNR_Q_MSG = "view with contiguous heads"
Q_MSG = "q must be a contiguous bfloat16"
CU_MSG = "cu_seqlens / cu_pairs must be contiguous int32"
CACHE_MSG = "k caches must be uint8"
IDX_MSG = "indices must be contiguous int32"
QNR_TAB_MSG = "q_positions must be contiguous int64 / int32"

INVALID_ARGS = [
    pytest.param(
        lambda a: a.update(swa_shift=0), "swa_shift must be in", id="swa_shift-0"
    ),
    pytest.param(
        lambda a: a.update(q_positions=qnr_args()["q_positions"]),
        "q_positions and q_freqs go together",
        id="positions-only",
    ),
    pytest.param(lambda a: a.update(q=a["q"].float()), Q_MSG, id="q-fp32"),
    pytest.param(
        lambda a: a.update(q=a["q"][..., :32, :].contiguous()),
        "unsupported q dims",
        id="q-32-heads",
    ),
    pytest.param(
        lambda a: a.update(qnr_args(), q=strided(a["q"])),
        QNR_Q_MSG,
        id="qnr-q-head-stride",
    ),
    pytest.param(
        lambda a: a.update(qnr_args(), q=raw_q(HEADS * DIM + 8, offset=1)),
        QNR_Q_MSG,
        id="qnr-q-misaligned",
    ),
    pytest.param(
        lambda a: a.update(qnr_args(), q_positions=positions([ARG_REQ]).float()),
        QNR_TAB_MSG,
        id="qnr-positions-fp32",
    ),
    pytest.param(
        lambda a: a.update(
            qnr_args(), q_freqs=rope_freqs(ARG_REQ.ctx)[:, :16].contiguous()
        ),
        QNR_TAB_MSG,
        id="qnr-freqs-16",
    ),
    pytest.param(lambda a: a.update(cu_args(torch.int64)), CU_MSG, id="cu-int64"),
    pytest.param(
        lambda a: a.update({k: v[:1] for k, v in cu_args().items()}),
        CU_MSG,
        id="cu-no-request",
    ),
    pytest.param(
        lambda a: a.update(cu_pairs=a["cu_pairs"][:2]), CU_MSG, id="cu-pairs-short"
    ),
    pytest.param(
        lambda a: a.update(cu_seqlens=strided(a["cu_seqlens"])),
        CU_MSG,
        id="cu-strided",
    ),
    pytest.param(
        lambda a: a.update(attn_sink=a["attn_sink"][:32]),
        "attn_sink must be a contiguous float32",
        id="sink-32",
    ),
    # c128 is checked first, so a swa case also passes the c128 checks.
    pytest.param(
        lambda a: a.update(swa_k_cache=a["swa_k_cache"][..., :576]),
        CACHE_MSG,
        id="cache-row-576",
    ),
    pytest.param(
        lambda a: a.update(swa_k_cache=short_stride_cache()),
        CACHE_MSG,
        id="cache-page-stride-short",
    ),
    pytest.param(
        lambda a: a.update(c128_k_cache=make_cache(4, 3)),
        CACHE_MSG,
        id="cache-page-3",
    ),
    pytest.param(
        lambda a: a.update(swa_k_cache=make_fp4_cache(1, FP4_SWA_PAGE)),
        "share one row format",
        id="mixed-formats",
    ),
    pytest.param(
        lambda a: a.update(
            swa_k_cache=make_fp4_cache(1, FP4_SWA_PAGE),
            c128_k_cache=strided_fp4_cache(C128_PAGE * FP4_ROW_BYTES - 16),
        ),
        CACHE_MSG,
        id="fp4-page-stride-short",
    ),
    pytest.param(
        lambda a: a.update(
            swa_k_cache=make_fp4_cache(1, FP4_SWA_PAGE),
            c128_k_cache=strided_fp4_cache(C128_PAGE * FP4_ROW_BYTES + 8),
        ),
        CACHE_MSG,
        id="fp4-page-stride-unaligned",
    ),
    pytest.param(
        lambda a: a.update(
            swa_k_cache=make_fp4_cache(1, FP4_SWA_PAGE),
            c128_k_cache=make_fp4_cache(1, C128_PAGE)[..., : FP4_ROW_BYTES - 16],
        ),
        CACHE_MSG,
        id="fp4-row-272",
    ),
    pytest.param(
        lambda a: a.update(swa_indices=a["swa_indices"].long()),
        IDX_MSG,
        id="indices-int64",
    ),
    pytest.param(
        lambda a: a.update(swa_lengths=a["swa_lengths"][:32]),
        IDX_MSG,
        id="lengths-32-tokens",
    ),
    pytest.param(
        lambda a: a.update(
            c128_cu_rows=torch.tensor([0, 64, 128], dtype=torch.int32, device="cuda")
        ),
        "c128_cu_rows and non-negative c128_total_rows go together",
        id="c128-cu-rows-only",
    ),
    pytest.param(
        lambda a: a.update(
            c128_cu_rows=torch.tensor([0, 64, 128], dtype=torch.int64, device="cuda"),
            c128_total_rows=128,
        ),
        "c128_cu_rows must be contiguous int32",
        id="c128-cu-rows-int64",
    ),
    pytest.param(
        lambda a: a.update(
            c128_cu_rows=torch.tensor([0, 64, 100], dtype=torch.int32, device="cuda"),
            c128_total_rows=100,
        ),
        "c128_total_rows must be a non-negative multiple of 64",
        id="c128-total-rows-unaligned",
    ),
]


@pytest.mark.quick
@pytest.mark.parametrize("mutate,match", INVALID_ARGS)
def test_invalid_args(prefill_args: dict, mutate, match: str):
    """Inputs outside the host checks are rejected before the launch."""
    mutate(prefill_args)
    with pytest.raises(RuntimeError, match=match):
        prefill_pair_mla(**prefill_args)


def test_dynamic_predq_over_512mb():
    """Dynamic predq workspace handles >512 MiB rectangular shapes and releases
    the scratch after returning."""
    from halops import prefill_pair_mla_postmix_quant

    # 107 requests (2 long + 105 short) + 1 CP4 trailing padding segment = 108 segs.
    # Wc = 5401 -> align64 = 5440 -> 108 * 5440 = 587,520 rows (~573.75 MiB > 512 MiB).
    reqs = [Req(1, 691357), Req(1, 691357)] + [Req(1, 512) for _ in range(105)]
    cp, rank = 4, 0
    pad = -sum(r.tokens for r in reqs) % cp
    reqs_padded = reqs + ([Req(pad, pad)] if pad else [])
    local, lens = cp_local(make_batch(reqs_padded), cp, rank)
    # Trim make_batch's 64-aligned width to unaligned 5401 to exercise tile rounding.
    local = local._replace(c_idx=local.c_idx[..., :5401].contiguous())
    assert len(lens) == 108
    assert local.c_idx.shape[-1] == 5401

    kwargs = varlen_kwargs(lens, swa_shift=cp)
    torch.cuda.synchronize()
    alloc_before = torch.cuda.memory_allocated()
    o = run(local, **kwargs)
    torch.cuda.synchronize()
    alloc_after = torch.cuda.memory_allocated()
    # Output tensor is tiny (~2 MiB); the 574 MiB predq scratch must not linger.
    delta_mib = (alloc_after - alloc_before) / (1 << 20)
    assert alloc_after - alloc_before < (
        64 << 20
    ), f"predq scratch was not released: delta={delta_mib:.1f} MiB"
    check(o, local, rows=[0, 1, 2, local.q.shape[0] - 2])

    # Fused postmix_quant path must also accept >512 MiB dynamic predq workspace.
    t = local.q.shape[0]
    mix = torch.eye(HEADS, dtype=torch.bfloat16, device="cuda")
    pos = torch.arange(t, dtype=torch.int64, device="cuda")
    freqs = rope_freqs(max(t, 16))
    xq, xsf = prefill_pair_mla_postmix_quant(
        local.q,
        local.swa,
        local.swa_idx,
        local.swa_len,
        local.c128,
        local.c_idx,
        local.c_len,
        local.sink,
        SCALE,
        mix=mix,
        postmix_freqs=freqs,
        postmix_positions=pos,
        **kwargs,
    )
    assert torch.isfinite(xq.float()).all()
    assert xsf.numel() > 0


@pytest.mark.quick
def test_dynamic_predq_nan_poisoned_allocator():
    """Uninitialized empty kv_rows filled with NaNs from the caching allocator
    must never leak into attention outputs (partial tiles, odd lengths, empty keys)."""
    # Poison the caching allocator with NaN-filled bf16 blocks.
    poison = torch.full(
        (128 * 1024, DIM), float("nan"), dtype=torch.bfloat16, device="cuda"
    )
    del poison

    batch = make_batch(VARLEN_REQS)
    check(run(batch, **case_kwargs(STREAMING)), batch)

    # Also test a mix of 0-key and partial-tile rows under NaN-poisoned storage.
    poison = torch.full(
        (128 * 1024, DIM), float("nan"), dtype=torch.bfloat16, device="cuda"
    )
    del poison
    req = Req(64, 5000)
    b2 = make_batch([req])
    swa_len, c_len = b2.swa_len.clone(), b2.c_len.clone()
    swa_len[0::2] = 0
    c_len[0::2] = 0
    b2 = b2._replace(swa_len=swa_len, c_len=c_len)
    o2 = run(b2, **varlen_kwargs([req.tokens])).view(-1, HEADS, DIM)
    assert torch.isfinite(o2).all()
    assert not o2[0::2].any()
    check(o2, b2, rows=list(range(1, req.tokens, 2)))


def _ragged_c128_kwargs(
    lens: list[int], c_len: torch.Tensor
) -> tuple[torch.Tensor, int]:
    """Build tile-aligned cumulative c128 row offsets [R + 1] and total rows."""
    cu = [0]
    off = 0
    for n in lens:
        if n == 0:
            rows = 0
        else:
            last_len = int(c_len[off + n - 1].item())
            rows = ((last_len + 63) // 64) * 64
        cu.append(cu[-1] + rows)
        off += n
    return torch.tensor(cu, dtype=torch.int32, device="cuda"), cu[-1]


@pytest.mark.quick
def test_ragged_c128_bitexact():
    """Ragged c128_cu_rows produces bitwise-identical outputs to uniform packing
    across varlen, CP with 0-token segments, >512 MiB mixed batch, postmix_quant,
    all-zero c128, and CUDA Graph capture."""
    from halops import prefill_pair_mla_postmix_quant

    # 1. Varlen mixed lengths (bit-exact vs uniform).
    batch = make_batch(VARLEN_REQS)
    lens = [r.tokens for r in VARLEN_REQS]
    kw = varlen_kwargs(lens)
    cu_rows, total_rows = _ragged_c128_kwargs(lens, batch.c_len)
    ref_o = run(batch, **kw)
    rag_o = run(batch, **kw, c128_cu_rows=cu_rows, c128_total_rows=total_rows)
    assert torch.equal(rag_o, ref_o)

    # 2. CP4 with 0-token local segments and >512 MiB uniform shape (bit-exact).
    reqs = [Req(1, 691357), Req(1, 691357)] + [Req(1, 512) for _ in range(105)]
    cp = 4
    pad = -sum(r.tokens for r in reqs) % cp
    reqs_padded = reqs + ([Req(pad, pad)] if pad else [])
    local, cp_lens = cp_local(make_batch(reqs_padded), cp, 0)
    local = local._replace(c_idx=local.c_idx[..., :5401].contiguous())
    kw_cp = varlen_kwargs(cp_lens, swa_shift=cp)
    cu_cp, tot_cp = _ragged_c128_kwargs(cp_lens, local.c_len)
    assert tot_cp < 64 * 1024  # << 587,520 uniform rows
    assert torch.equal(
        run(local, **kw_cp, c128_cu_rows=cu_cp, c128_total_rows=tot_cp),
        run(local, **kw_cp),
    )

    # 3. Fused postmix_quant bit-exact vs uniform.
    t = local.q.shape[0]
    mix = torch.eye(HEADS, dtype=torch.bfloat16, device="cuda")
    pos = torch.arange(t, dtype=torch.int64, device="cuda")
    freqs = rope_freqs(max(t, 16))
    xq_u, xsf_u = prefill_pair_mla_postmix_quant(
        local.q,
        local.swa,
        local.swa_idx,
        local.swa_len,
        local.c128,
        local.c_idx,
        local.c_len,
        local.sink,
        SCALE,
        mix=mix,
        postmix_freqs=freqs,
        postmix_positions=pos,
        **kw_cp,
    )
    xq_r, xsf_r = prefill_pair_mla_postmix_quant(
        local.q,
        local.swa,
        local.swa_idx,
        local.swa_len,
        local.c128,
        local.c_idx,
        local.c_len,
        local.sink,
        SCALE,
        mix=mix,
        postmix_freqs=freqs,
        postmix_positions=pos,
        c128_cu_rows=cu_cp,
        c128_total_rows=tot_cp,
        **kw_cp,
    )
    assert torch.equal(xq_r, xq_u) and torch.equal(xsf_r, xsf_u)

    # 4. All-zero c128_total_rows == 0 (SWA-only tokens).
    b0 = make_batch([Req(16, 256), Req(8, 256)])
    b0 = b0._replace(c_len=torch.zeros_like(b0.c_len))
    kw0 = varlen_kwargs([16, 8])
    cu0 = torch.tensor([0, 0, 0], dtype=torch.int32, device="cuda")
    assert torch.equal(
        run(b0, **kw0, c128_cu_rows=cu0, c128_total_rows=0), run(b0, **kw0)
    )

    # 5. CUDA Graph capture with ragged c128_cu_rows replays bit-exact.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        o_g = run(batch, **kw, c128_cu_rows=cu_rows, c128_total_rows=total_rows)
    batch.q.copy_(torch.randn_like(batch.q))
    graph.replay()
    assert torch.equal(
        o_g, run(batch, **kw, c128_cu_rows=cu_rows, c128_total_rows=total_rows)
    )


# ==============================================================================
# FP8 MMA (mma_dtype=torch.float8_e4m3fn) tests: C8A8 (584 B FP8 KV) and C4A8 (288 B FP4 KV)
# ==============================================================================

# FP8 MMA quantizes Q, K/V (*4 prescale), and softmax P (*4 prescale) to
# float8_e4m3fn (3-bit mantissa).  Verify both:
# 1) tight agreement with the quantized FP8-MMA reference (catches any kernel,
#    lazy-rescale, or barrier/tiling bug), and
# 2) end-to-end error against the unquantized FP32 reference (calibrated to the
#    true 3-bit E4M3 quantization floor of make_cache / make_fp4_cache, matching
#    official eb5_c4a8_hca_decode's ~7.8e-2 RMS on make_fp4_cache).
FP8_SIM_RMS_TOL = 2.0e-2
FP8_SIM_MAX_TOL = 1.6e-1
FP8_FP32_RMS_TOL = 6.0e-2
FP8_FP32_MAX_TOL = 4.5e-1
FP4_FP32_RMS_TOL = 9.0e-2
FP4_FP32_MAX_TOL = 5.5e-1


def fp8_references(batch: Batch, rows, sink: bool = True, q=None) -> torch.Tensor:
    """Quantized FP8-MMA reference [len(rows), 64, 512] for tokens ``rows``."""
    width = batch.swa_idx.shape[-1] + batch.c_idx.shape[-1]
    chunk = max(1, (1 << 26) // (width * DIM))
    out = []
    for i in range(0, len(rows), chunk):
        t = torch.tensor(rows[i : i + chunk], device=batch.q.device)
        keys, ok = [], []
        for cache, idx, n in (
            (batch.swa, batch.swa_idx, batch.swa_len),
            (batch.c128, batch.c_idx, batch.c_len),
        ):
            ix = idx[t, 0].long()
            m = torch.arange(ix.shape[1], device=ix.device) < n[t, None]
            m &= (ix >= 0) & (ix < cache.shape[0] * cache.shape[1])
            k = dequant(cache, torch.where(m, ix, 0).flatten()).view(*ix.shape, DIM)
            k_e4m3 = (k.float() * 4.0).to(torch.float8_e4m3fn).float()
            keys.append(torch.where(m[..., None], k_e4m3, torch.zeros_like(k_e4m3)))
            ok.append(m)
        kv, ok = torch.cat(keys, 1), torch.cat(ok, 1)
        if q is None:
            qt_bf16 = batch.q[t, 0].bfloat16()
            amax = qt_bf16.float().abs().amax(-1, keepdim=True)
            qs = torch.where(amax > 1e-6, 448.0 / amax, torch.ones_like(amax))
            q_e4m3 = (qt_bf16 * qs.bfloat16()).to(torch.float8_e4m3fn).float()
            eff_sc = SCALE * torch.where(
                amax.squeeze(-1) > 1e-6,
                amax.squeeze(-1) / (448.0 * 4.0),
                torch.full_like(amax.squeeze(-1), 0.25),
            )
        else:
            # Fused q_norm_rope scales pre-norm RoPE'd bf16 Q to [-448, 448] and
            # folds 1 / rms into the score scale; approximate with normalized q.
            qt = q[t].float()
            amax = qt.abs().amax(-1, keepdim=True)
            qs = torch.where(amax > 1e-6, 448.0 / amax, torch.ones_like(amax))
            q_e4m3 = (qt.bfloat16() * qs.bfloat16()).to(torch.float8_e4m3fn).float()
            eff_sc = SCALE * torch.where(
                amax.squeeze(-1) > 1e-6,
                amax.squeeze(-1) / (448.0 * 4.0),
                torch.full_like(amax.squeeze(-1), 0.25),
            )
        s = torch.einsum("nhd,nkd->nhk", q_e4m3, kv) * eff_sc[..., None]
        s = s.masked_fill(~ok[:, None], float("-inf"))
        m = s.amax(-1)
        p_e4m3 = (
            (torch.exp(s - m[..., None]) * 4.0)
            .masked_fill(~ok[:, None], 0.0)
            .to(torch.float8_e4m3fn)
            .float()
        )
        den = p_e4m3.sum(-1)
        if sink:
            den = den + torch.exp(batch.sink - m) * 4.0
        has_any = ok.any(-1)[:, None]
        o_chunk = torch.where(
            has_any[..., None] & (den[..., None] > 0),
            torch.einsum("nhk,nkd->nhd", p_e4m3, kv)
            / (4.0 * den[..., None].clamp_min(1e-30)),
            torch.zeros(
                (t.numel(), HEADS, DIM), dtype=torch.float32, device=kv.device
            ),
        )
        out.append(o_chunk)
    return torch.cat(out)


def check_fp8(o: torch.Tensor, batch: Batch, sink: bool = True, rows=None, q=None):
    """Verify against both exact FP8-MMA simulation and FP32 reference."""
    assert torch.isfinite(o).all(), "non-finite output in fp8_mma"
    if rows is None:
        rows = list(range(batch.q.shape[0]))
    is_fp4 = batch.swa.shape[-1] == FP4_ROW_BYTES
    rms_tol = FP4_FP32_RMS_TOL if is_fp4 else FP8_FP32_RMS_TOL
    max_tol = FP4_FP32_MAX_TOL if is_fp4 else FP8_FP32_MAX_TOL
    refs = references(batch, rows, sink, q=q)
    worst, rms = score(o, rows, refs)
    assert rms <= rms_tol and worst <= max_tol, (
        f"fp8_mma vs fp32 rms {rms:.3e} (tol {rms_tol:.3e}) "
        f"max {worst:.3e} (tol {max_tol:.3e})"
    )
    width = batch.swa_idx.shape[-1] + batch.c_idx.shape[-1]
    if width <= 1024:
        sim_rows = rows[:: max(1, len(rows) // 16)]
        sim_refs = fp8_references(batch, sim_rows, sink, q=q)
        sim_worst, sim_rms = score(o, sim_rows, sim_refs)
        sim_rms_tol = 2.8e-2 if q is not None else FP8_SIM_RMS_TOL
        sim_max_tol = 3.2e-1 if q is not None else FP8_SIM_MAX_TOL
        assert (
            sim_rms <= sim_rms_tol and sim_worst <= sim_max_tol
        ), f"fp8_mma vs fp8_sim rms {sim_rms:.3e} max {sim_worst:.3e}"
    return rows, refs, worst, rms


FP8_UNIFORM_CASES = [
    Case("T2-ctx256", [Req(2, 256)], "kQst, one pair, combine", quick=True),
    Case("T64-ctx4K", [Req(64, 4096)], "kQst, 32 pairs, combine", quick=True),
    Case("T2048-ctx2K", [Req(2048, 2048)], "kQst, no combine"),
    Case("T1024-ctx64K", [Req(1024, 65536)], "streaming, predq"),
    Case("T64-ctx1M", [Req(64, 1048576)], "combine, long key streams"),
]


@pytest.mark.parametrize("case", params(FP8_UNIFORM_CASES))
def test_fp8_mma_uniform(case: Case):
    """FP8 MMA (C8A8) across kQst, combine, and streaming prefill shapes."""
    batch = make_batch(case.reqs)
    check_fp8(run(batch, mma_dtype=torch.float8_e4m3fn, **case_kwargs(case)), batch)


@pytest.mark.parametrize(
    "tokens,ctx",
    [
        pytest.param(64, 4096, marks=pytest.mark.quick),
        pytest.param(256, 1024),
        pytest.param(17, 700, marks=pytest.mark.quick),
    ],
)
def test_fp8_mma_fp4_cache(tokens: int, ctx: int):
    """FP8 MMA over 288 B FP4 KV pools (C4A8)."""
    batch = make_batch(
        [Req(tokens, ctx)], swa_page=FP4_SWA_PAGE, cache_factory=make_fp4_cache
    )
    check_fp8(
        run(batch, mma_dtype=torch.float8_e4m3fn, **varlen_kwargs([tokens])), batch
    )


@pytest.mark.quick
def test_fp8_mma_varlen_and_replay():
    """Varlen requests and SWA replay arena under mma_dtype=torch.float8_e4m3fn."""
    for reqs in (VARLEN_REQS, REPLAY_REQS):
        batch = make_batch(reqs)
        check_fp8(
            run(
                batch,
                mma_dtype=torch.float8_e4m3fn,
                **varlen_kwargs([r.tokens for r in reqs]),
            ),
            batch,
        )


@pytest.mark.parametrize("cp,rank", CP_RANKS)
def test_fp8_mma_cp(cp: int, rank: int):
    """CP round-robin with swa_shift=cp under mma_dtype=torch.float8_e4m3fn."""
    local, lens = cp_local(make_batch(cp_reqs(cp)), cp, rank)
    check_fp8(
        run(local, mma_dtype=torch.float8_e4m3fn, **varlen_kwargs(lens, swa_shift=cp)),
        local,
    )


@pytest.mark.parametrize("case", params(QNR_CASES))
def test_fp8_mma_qnr(case: Case):
    """Fused q_norm_rope + per-head dynamic FP8 Q quantization."""
    batch, pos, freqs = qnr_inputs(case.reqs)
    kwargs = case_kwargs(case)
    q_ref = q_norm_rope(batch.q, pos, freqs, QNR_EPS)
    o = run_qnr(batch, pos, freqs, mma_dtype=torch.float8_e4m3fn, **kwargs)
    _, _, _, rms = check_fp8(o, batch, q=q_ref)
    unfused = run(
        batch._replace(q=q_ref.bfloat16()), mma_dtype=torch.float8_e4m3fn, **kwargs
    )
    _, sep_rms = score_qnr(unfused, batch, q_ref)
    assert rms <= sep_rms * 1.05, f"fused qnr rms {rms:.3e} vs unfused {sep_rms:.3e}"


@pytest.mark.parametrize("sink", [True, False], ids=["sink", "no-sink"])
@pytest.mark.parametrize(
    "req", [Req(2, 65536), Req(512, 262144)], ids=["combine", "in-kernel-merge"]
)
def test_fp8_mma_no_keys(req: Req, sink: bool):
    """Zero-key tokens output exact zeros under mma_dtype=torch.float8_e4m3fn."""
    batch = make_batch([req])
    swa_len, c_len = batch.swa_len.clone(), batch.c_len.clone()
    swa_len[0::2] = 0
    c_len[0::2] = 0
    batch = batch._replace(swa_len=swa_len, c_len=c_len)
    o = run(
        batch, sink, mma_dtype=torch.float8_e4m3fn, **varlen_kwargs([req.tokens])
    ).view(-1, HEADS, DIM)
    assert torch.isfinite(o).all(), "non-finite output"
    assert not o[0::2].any(), "a token with no keys has non-zero output"
    check_fp8(o, batch, sink, rows=list(range(1, req.tokens, 2)))


@pytest.mark.quick
def test_fp8_mma_pdl_empty_and_coexistence():
    """Verify use_pdl=False agreement, T=0 empty input, invalid mma_dtype, and workspace isolation."""
    batch = make_batch(VARLEN_REQS)
    kwargs = case_kwargs(STREAMING)
    o_bf16 = run(batch, mma_dtype=torch.bfloat16, **kwargs)
    o_fp8 = run(batch, mma_dtype=torch.float8_e4m3fn, **kwargs)
    o_fp8_nopdl = run(batch, use_pdl=False, mma_dtype=torch.float8_e4m3fn, **kwargs)
    assert torch.equal(o_fp8, o_fp8_nopdl)
    # Interleaved BF16 call must remain bit-exact after FP8 call.
    assert torch.equal(o_bf16, run(batch, mma_dtype=torch.bfloat16, **kwargs))
    assert torch.equal(o_bf16, run(batch, **kwargs))

    with pytest.raises(ValueError, match="unsupported mma_dtype"):
        run(batch, mma_dtype=torch.float16, **kwargs)

    empty = batch._replace(
        q=batch.q[:0],
        swa_idx=batch.swa_idx[:0],
        swa_len=batch.swa_len[:0],
        c_idx=batch.c_idx[:0],
        c_len=batch.c_len[:0],
    )
    assert (
        run(empty, mma_dtype=torch.float8_e4m3fn, **varlen_kwargs([0])).numel() == 0
    )


@pytest.mark.parametrize("case", params([COMBINE, STREAMING]))
def test_fp8_mma_cuda_graph(case: Case):
    """CUDA Graph capture and replay under mma_dtype=torch.float8_e4m3fn."""
    batch = make_batch(case.reqs)
    kwargs = case_kwargs(case)
    run(batch, mma_dtype=torch.float8_e4m3fn, **kwargs)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        o = run(batch, mma_dtype=torch.float8_e4m3fn, **kwargs)
    for _ in range(2):
        batch.q.copy_(torch.randn_like(batch.q))
        graph.replay()
        assert torch.equal(o, run(batch, mma_dtype=torch.float8_e4m3fn, **kwargs))


@pytest.mark.quick
@pytest.mark.parametrize("use_fp4", [False, True], ids=["fp8_584b", "fp4_288b"])
def test_fp8_mma_ragged_c128_bitexact(use_fp4: bool):
    """Ragged c128_cu_rows under mma_dtype=torch.float8_e4m3fn is bit-exact against uniform predq
    packing for both 584 B FP8 and 288 B FP4 (including 768-stride c128 pages),
    CP4 0-token segments, all-zero c128_total_rows==0, and CUDA Graph replay."""
    from halops import prefill_pair_mla_postmix_quant

    mk = (
        (
            lambda reqs: make_batch(
                reqs, swa_page=FP4_SWA_PAGE, cache_factory=make_fp4_cache
            )
        )
        if use_fp4
        else make_batch
    )

    # 1. Varlen mixed lengths (bit-exact vs uniform).
    batch = mk(VARLEN_REQS)
    if use_fp4:
        assert batch.c128.stride(0) == 768 and batch.swa.stride(0) == 73728
    lens = [r.tokens for r in VARLEN_REQS]
    kw = varlen_kwargs(lens)
    cu_rows, total_rows = _ragged_c128_kwargs(lens, batch.c_len)
    ref_o = run(batch, mma_dtype=torch.float8_e4m3fn, **kw)
    rag_o = run(
        batch,
        mma_dtype=torch.float8_e4m3fn,
        c128_cu_rows=cu_rows,
        c128_total_rows=total_rows,
        **kw,
    )
    assert torch.equal(rag_o, ref_o)
    check_fp8(rag_o, batch)

    # 2. CP4 with 0-token local segments and >512K uniform rows (bit-exact).
    reqs = [Req(1, 691357), Req(1, 691357)] + [Req(1, 512) for _ in range(105)]
    cp = 4
    pad = -sum(r.tokens for r in reqs) % cp
    reqs_padded = reqs + ([Req(pad, pad)] if pad else [])
    local, cp_lens = cp_local(mk(reqs_padded), cp, 0)
    local = local._replace(c_idx=local.c_idx[..., :5401].contiguous())
    kw_cp = varlen_kwargs(cp_lens, swa_shift=cp)
    cu_cp, tot_cp = _ragged_c128_kwargs(cp_lens, local.c_len)
    assert tot_cp < 64 * 1024
    o_cp_rag = run(
        local,
        mma_dtype=torch.float8_e4m3fn,
        c128_cu_rows=cu_cp,
        c128_total_rows=tot_cp,
        **kw_cp,
    )
    assert torch.equal(
        o_cp_rag, run(local, mma_dtype=torch.float8_e4m3fn, **kw_cp)
    )

    # 3. Fused postmix_quant with mma_dtype=torch.float8_e4m3fn: ragged bit-exact vs uniform.
    t = local.q.shape[0]
    mix = torch.eye(HEADS, dtype=torch.bfloat16, device="cuda")
    pos = torch.arange(t, dtype=torch.int64, device="cuda")
    freqs = rope_freqs(max(t, 16))
    xq_u, xsf_u = prefill_pair_mla_postmix_quant(
        local.q,
        local.swa,
        local.swa_idx,
        local.swa_len,
        local.c128,
        local.c_idx,
        local.c_len,
        local.sink,
        SCALE,
        mix=mix,
        postmix_freqs=freqs,
        postmix_positions=pos,
        mma_dtype=torch.float8_e4m3fn,
        **kw_cp,
    )
    xq_r, xsf_r = prefill_pair_mla_postmix_quant(
        local.q,
        local.swa,
        local.swa_idx,
        local.swa_len,
        local.c128,
        local.c_idx,
        local.c_len,
        local.sink,
        SCALE,
        mix=mix,
        postmix_freqs=freqs,
        postmix_positions=pos,
        c128_cu_rows=cu_cp,
        c128_total_rows=tot_cp,
        mma_dtype=torch.float8_e4m3fn,
        **kw_cp,
    )
    assert torch.equal(xq_r, xq_u) and torch.equal(xsf_r, xsf_u)

    # 4. All-zero c128_total_rows == 0 (SWA-only tokens).
    b0 = mk([Req(16, 256), Req(8, 256)])
    b0 = b0._replace(c_len=torch.zeros_like(b0.c_len))
    kw0 = varlen_kwargs([16, 8])
    cu0 = torch.tensor([0, 0, 0], dtype=torch.int32, device="cuda")
    assert torch.equal(
        run(
            b0,
            mma_dtype=torch.float8_e4m3fn,
            c128_cu_rows=cu0,
            c128_total_rows=0,
            **kw0,
        ),
        run(b0, mma_dtype=torch.float8_e4m3fn, **kw0),
    )

    # 5. CUDA Graph capture with ragged c128_cu_rows + mma_dtype=torch.float8_e4m3fn.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        o_g = run(
            batch,
            mma_dtype=torch.float8_e4m3fn,
            c128_cu_rows=cu_rows,
            c128_total_rows=total_rows,
            **kw,
        )
    batch.q.copy_(torch.randn_like(batch.q))
    graph.replay()
    assert torch.equal(
        o_g,
        run(
            batch,
            mma_dtype=torch.float8_e4m3fn,
            c128_cu_rows=cu_rows,
            c128_total_rows=total_rows,
            **kw,
        ),
    )


@pytest.mark.quick
@pytest.mark.parametrize("use_fp4", [False, True], ids=["fp8_584b", "fp4_288b"])
def test_fp8_mma_nan_poisoned_allocator(use_fp4: bool):
    """Uninitialized uint8 kv_rows poisoned with 0x7F (float8_e4m3fn NaN) must
    never leak into mma_dtype=torch.float8_e4m3fn outputs across partial tiles or 0-key rows."""
    mk = (
        (
            lambda reqs: make_batch(
                reqs, swa_page=FP4_SWA_PAGE, cache_factory=make_fp4_cache
            )
        )
        if use_fp4
        else make_batch
    )
    poison = torch.full((256 * 1024, DIM), 0x7F, dtype=torch.uint8, device="cuda")
    del poison
    batch = mk(VARLEN_REQS)
    check_fp8(
        run(batch, mma_dtype=torch.float8_e4m3fn, **case_kwargs(STREAMING)), batch
    )

    poison = torch.full((256 * 1024, DIM), 0x7F, dtype=torch.uint8, device="cuda")
    del poison
    req = Req(64, 5000)
    b2 = mk([req])
    swa_len, c_len = b2.swa_len.clone(), b2.c_len.clone()
    swa_len[0::2] = 0
    c_len[0::2] = 0
    b2 = b2._replace(swa_len=swa_len, c_len=c_len)
    o2 = run(
        b2, mma_dtype=torch.float8_e4m3fn, **varlen_kwargs([req.tokens])
    ).view(-1, HEADS, DIM)
    assert torch.isfinite(o2).all()
    assert not o2[0::2].any()
    check_fp8(o2, b2, rows=list(range(1, req.tokens, 2)))


@pytest.mark.quick
@pytest.mark.parametrize("use_fp4", [False, True], ids=["fp8_584b", "fp4_288b"])
@pytest.mark.parametrize(
    "reqs,use_qnr",
    [
        pytest.param([Req(2, 65536)], False, id="combine"),
        pytest.param(VARLEN_REQS, False, id="varlen"),
        pytest.param(VARLEN_REQS, True, id="varlen-qnr"),
    ],
)
def test_fp8_mma_postmix_quant_matches_unfused(
    use_fp4: bool, reqs: list[Req], use_qnr: bool
):
    """Fused prefill_pair_mla_postmix_quant(..., mma_dtype=torch.float8_e4m3fn) matches
    prefill_pair_mla(..., mma_dtype=torch.float8_e4m3fn) followed by vha_postmix_quant."""
    from halops import prefill_pair_mla_postmix_quant, vha_postmix_quant
    from tests.utils.gemm_utils import MXFP8_BLOCK_SIZE, ulp_diff

    mk = (
        (lambda r: make_batch(r, swa_page=FP4_SWA_PAGE, cache_factory=make_fp4_cache))
        if use_fp4
        else make_batch
    )
    batch = mk(reqs)
    t = batch.q.shape[0]
    pos = positions(reqs)
    freqs = rope_freqs(max(r.ctx for r in reqs))
    freqs_f32 = torch.view_as_real(freqs).reshape(freqs.size(0), 64).contiguous()
    mix = (
        torch.eye(HEADS, device="cuda")
        + torch.randn(HEADS, HEADS, device="cuda") * 0.05
    ).bfloat16()
    kw = varlen_kwargs([r.tokens for r in reqs])
    qnr_kw = (
        dict(q_positions=pos, q_freqs=freqs, q_norm_eps=QNR_EPS) if use_qnr else {}
    )
    o = run(batch, mma_dtype=torch.float8_e4m3fn, **qnr_kw, **kw).view(t, HEADS, DIM)
    ref_q, ref_sf = vha_postmix_quant(
        o, mix, freqs_f32, pos, groups=8, group_major=True
    )
    xq, xsf = prefill_pair_mla_postmix_quant(
        batch.q,
        batch.swa,
        batch.swa_idx,
        batch.swa_len,
        batch.c128,
        batch.c_idx,
        batch.c_len,
        batch.sink,
        SCALE,
        mix=mix,
        postmix_freqs=freqs,
        postmix_positions=pos,
        groups=8,
        group_major=True,
        mma_dtype=torch.float8_e4m3fn,
        **qnr_kw,
        **kw,
    )
    sf_diff = (xsf.int() - ref_sf.int()).abs()
    assert sf_diff.max() <= 1 and (sf_diff > 0).float().mean() <= 1e-3
    rows = 8 * t
    same_scale = (sf_diff == 0)[:rows].repeat_interleave(MXFP8_BLOCK_SIZE, -1)
    code_diff = ulp_diff(xq.view(rows, -1), ref_q.view(rows, -1))
    assert code_diff[same_scale].max() <= 1


@pytest.mark.quick
def test_fp8_mma_fp4_qnr_and_cp():
    """C4A8 full path: 288 B FP4 KV (768-stride c128, 73728-stride swa) + QNR + CP=4."""
    cp, rank = 4, 2
    reqs = cp_reqs(cp)
    batch = make_batch(reqs, swa_page=FP4_SWA_PAGE, cache_factory=make_fp4_cache)
    t = batch.q.shape[0]
    q = (
        torch.randn(t, HEADS, DIM, device="cuda")
        * (torch.rand(1, HEADS, 1, device="cuda") * 4 + 0.5)
    ).bfloat16()
    batch = batch._replace(q=q)
    pos = positions(reqs)
    freqs = rope_freqs(max(r.ctx for r in reqs))
    local, lens = cp_local(batch, cp, rank)
    lpos = pos[rank::cp].contiguous()
    o = run_qnr(
        local, lpos, freqs, mma_dtype=torch.float8_e4m3fn, **varlen_kwargs(lens, swa_shift=cp)
    )
    q_ref = q_norm_rope(local.q, lpos, freqs, QNR_EPS)
    check_fp8(o, local, q=q_ref)
