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


def _with_empty_c128_history(
    batch: Batch, reqs: list[Req], empty_len: int = 1, empty_idx: int = -1
) -> tuple[Batch, torch.Tensor]:
    """Match HCA clamped-1 metadata: positions < 127 have no completed c128
    block, so their first slot holds an invalid id (e.g. -1) while c_len may
    still be clamped to 1 (or explicitly set to 0)."""
    pos = positions(reqs)
    empty = pos < 127
    c_idx = batch.c_idx.clone()
    c_len = batch.c_len.clone()
    c_idx[empty] = -1
    if empty_idx != -1:
        c_idx[empty, :, 0] = empty_idx
    c_len[empty] = empty_len
    return batch._replace(c_idx=c_idx, c_len=c_len), empty


@pytest.mark.quick
@pytest.mark.parametrize(
    "req",
    [
        pytest.param(Req(64, 140), id="combine-126-127"),
        pytest.param(Req(256, 256), id="noncombine-126-127"),
    ],
)
def test_empty_c128_history_causal_boundary(req: Req):
    """Positions 0..126 with clamped c128_lengths=1 and c128_indices[:,0]=-1
    must not attend C0 (including in pair (126, 127) where 127 uses C0), across
    both prefill_pair_mla and prefill_pair_mla_postmix_quant."""
    from halops import prefill_pair_mla_postmix_quant

    base = make_batch([req])
    clamped, empty = _with_empty_c128_history(base, [req], empty_len=1)
    zero_len, _ = _with_empty_c128_history(base, [req], empty_len=0)
    kw = varlen_kwargs([req.tokens])

    o_clamped = run(clamped, **kw)
    o_zero = run(zero_len, **kw)
    assert torch.equal(o_clamped, o_zero)
    check(o_clamped, clamped)

    # Causal invariance: mutating C0 must not change outputs for positions < 127,
    # while position 127 (which validly attends C0) must change.
    mutated_c128 = make_cache(clamped.c128.shape[0], clamped.c128.shape[1])
    o_mut = run(clamped._replace(c128=mutated_c128), **kw)
    assert torch.equal(o_clamped[empty], o_mut[empty])
    pos127 = int((positions([req]) == 127).nonzero(as_tuple=True)[0].item())
    assert not torch.equal(o_clamped[pos127], o_mut[pos127])

    # Verify fused and combine paths of prefill_pair_mla_postmix_quant as well.
    t = req.tokens
    mix = torch.eye(HEADS, dtype=torch.bfloat16, device="cuda")
    pos = torch.arange(t, dtype=torch.int64, device="cuda")
    freqs = rope_freqs(max(t, 16))
    pm_kw = dict(mix=mix, postmix_freqs=freqs, postmix_positions=pos, **kw)
    xq_c, xsf_c = prefill_pair_mla_postmix_quant(
        clamped.q,
        clamped.swa,
        clamped.swa_idx,
        clamped.swa_len,
        clamped.c128,
        clamped.c_idx,
        clamped.c_len,
        clamped.sink,
        SCALE,
        **pm_kw,
    )
    xq_z, xsf_z = prefill_pair_mla_postmix_quant(
        zero_len.q,
        zero_len.swa,
        zero_len.swa_idx,
        zero_len.swa_len,
        zero_len.c128,
        zero_len.c_idx,
        zero_len.c_len,
        zero_len.sink,
        SCALE,
        **pm_kw,
    )
    assert torch.equal(xq_c, xq_z) and torch.equal(xsf_c, xsf_z)

    xq_m, _ = prefill_pair_mla_postmix_quant(
        clamped.q,
        clamped.swa,
        clamped.swa_idx,
        clamped.swa_len,
        mutated_c128,
        clamped.c_idx,
        clamped.c_len,
        clamped.sink,
        SCALE,
        **pm_kw,
    )
    assert torch.equal(xq_c[:, empty], xq_m[:, empty])
    assert not torch.equal(xq_c[:, pos127], xq_m[:, pos127])


@pytest.mark.quick
def test_empty_c128_short_seq_out_of_pool_and_ragged():
    """Short sequences (<128 tokens) with clamped length 1 and negative or
    out-of-pool first index must normalize to length 0 without softmax
    denominator bias or ragged c128_cu_rows traps."""
    req = Req(60, 60)
    base = make_batch([req])
    pool_tokens = base.c128.shape[0] * base.c128.shape[1]
    clamped_neg1, _ = _with_empty_c128_history(base, [req], empty_len=1, empty_idx=-1)
    clamped_oop, _ = _with_empty_c128_history(
        base, [req], empty_len=1, empty_idx=pool_tokens
    )
    zero_len, _ = _with_empty_c128_history(base, [req], empty_len=0)
    kw = varlen_kwargs([req.tokens])

    o_zero = run(zero_len, **kw)
    o_neg1 = run(clamped_neg1, **kw)
    o_oop = run(clamped_oop, **kw)
    assert torch.equal(o_neg1, o_zero)
    assert torch.equal(o_oop, o_zero)
    check(o_neg1, clamped_neg1)

    # Ragged packing with 0 rows allocated for an empty-history segment.
    cu0 = torch.tensor([0, 0], dtype=torch.int32, device="cuda")
    assert torch.equal(
        run(clamped_neg1, **kw, c128_cu_rows=cu0, c128_total_rows=0), o_zero
    )
    assert torch.equal(
        run(clamped_oop, **kw, c128_cu_rows=cu0, c128_total_rows=0), o_zero
    )


@pytest.mark.quick
def test_empty_c128_cp_prefix_padding_and_cuda_graph():
    """Mixed batch with pos-0 request, cached-prefix continuation, short
    request, and trailing -1 padding under CP1, CP4, ragged packing, and
    CUDA Graph replay."""
    from halops import prefill_pair_mla_postmix_quant

    base_reqs = [Req(260, 260), Req(64, 512), Req(60, 60)]
    pad_tokens = 4
    reqs = base_reqs + [Req(pad_tokens, pad_tokens)]
    raw_batch = make_batch(reqs)
    real_n = sum(r.tokens for r in base_reqs)

    clamped, _ = _with_empty_c128_history(raw_batch, reqs, empty_len=1)
    zero_len, _ = _with_empty_c128_history(raw_batch, reqs, empty_len=0)
    # Match SGLang padding rows: swa_idx=0, swa_len=1, c128_idx=-1, c128_len=1/0.
    for name, b in (("clamped", clamped), ("zero", zero_len)):
        swa_idx = b.swa_idx.clone()
        swa_len = b.swa_len.clone()
        swa_idx[real_n:] = 0
        swa_len[real_n:] = 1
        updated = b._replace(swa_idx=swa_idx, swa_len=swa_len)
        if name == "clamped":
            clamped = updated
        else:
            zero_len = updated

    # CP1: bit-exact vs zero_len, accuracy on real rows, ragged packing with 0
    # rows for both the short request and the trailing padding segment.
    lens = [r.tokens for r in reqs]
    kw = varlen_kwargs(lens)
    o_c = run(clamped, **kw)
    o_z = run(zero_len, **kw)
    assert torch.equal(o_c, o_z)
    check(o_c, clamped, rows=list(range(real_n)))

    cu_rows, total_rows = _ragged_c128_kwargs(lens, zero_len.c_len)
    assert int(cu_rows[3] - cu_rows[2]) == 0 and int(cu_rows[4] - cu_rows[3]) == 0
    assert torch.equal(
        run(clamped, **kw, c128_cu_rows=cu_rows, c128_total_rows=total_rows), o_z
    )

    # CUDA Graph replay on clamped-1 empty history.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        o_g = run(clamped, **kw)
    clamped.q.copy_(torch.randn_like(clamped.q))
    graph.replay()
    assert torch.equal(o_g, run(clamped, **kw))

    # CP4 across boundary ranks (rank 0 jumps 124->128; rank 3 jumps 123->127).
    for rank in (0, 3):
        loc_c, cp_lens = cp_local(clamped, 4, rank)
        loc_z, _ = cp_local(zero_len, 4, rank)
        kw_cp = varlen_kwargs(cp_lens, swa_shift=4)
        oc_cp = run(loc_c, **kw_cp)
        oz_cp = run(loc_z, **kw_cp)
        assert torch.equal(oc_cp, oz_cp)
        real_cp = sum(cp_lens[:-1])
        check(oc_cp, loc_c, rows=list(range(real_cp)))

        t = loc_c.q.shape[0]
        mix = torch.eye(HEADS, dtype=torch.bfloat16, device="cuda")
        pos = torch.arange(t, dtype=torch.int64, device="cuda")
        freqs = rope_freqs(max(t, 16))
        pm_kw = dict(mix=mix, postmix_freqs=freqs, postmix_positions=pos, **kw_cp)
        xq_c, xsf_c = prefill_pair_mla_postmix_quant(
            loc_c.q,
            loc_c.swa,
            loc_c.swa_idx,
            loc_c.swa_len,
            loc_c.c128,
            loc_c.c_idx,
            loc_c.c_len,
            loc_c.sink,
            SCALE,
            **pm_kw,
        )
        xq_z, xsf_z = prefill_pair_mla_postmix_quant(
            loc_z.q,
            loc_z.swa,
            loc_z.swa_idx,
            loc_z.swa_len,
            loc_z.c128,
            loc_z.c_idx,
            loc_z.c_len,
            loc_z.sink,
            SCALE,
            **pm_kw,
        )
        assert torch.equal(xq_c, xq_z) and torch.equal(xsf_c, xsf_z)


def _dequant_mxfp8(xq: torch.Tensor, xsf: torch.Tensor, rows: int) -> torch.Tensor:
    from tests.utils.gemm_utils import (
        MXFP8_BLOCK_SIZE,
        sfatom_offsets,
        ue8m0_to_float32,
    )

    q2d = xq.view(rows, -1).float()
    kb_dim = q2d.shape[1] // MXFP8_BLOCK_SIZE
    off = sfatom_offsets(rows, kb_dim).to(xsf.device)
    scale = ue8m0_to_float32(xsf.reshape(-1)[off])
    return q2d * scale.repeat_interleave(MXFP8_BLOCK_SIZE, dim=-1)


def _check_postmix_vs_unfused(
    xq: torch.Tensor,
    xsf: torch.Tensor,
    ref_q: torch.Tensor,
    ref_sf: torch.Tensor,
    rows: int,
    allow_split_diff: bool = False,
) -> None:
    from tests.utils.gemm_utils import MXFP8_BLOCK_SIZE, sfatom_offsets, ulp_diff

    assert xq.shape == ref_q.shape and xsf.shape == ref_sf.shape
    assert torch.isfinite(xq.float()).all()
    q2d_x = xq.view(rows, -1)
    q2d_r = ref_q.view(rows, -1)
    kb_dim = q2d_x.shape[1] // MXFP8_BLOCK_SIZE
    off = sfatom_offsets(rows, kb_dim).to(xsf.device)
    sf_x = xsf.reshape(-1)[off]
    sf_r = ref_sf.reshape(-1)[off]

    # Verify all SfAtom padding bytes past logical `rows` are strictly 0.
    pad_mask = torch.ones(xsf.numel(), dtype=torch.bool, device=xsf.device)
    pad_mask[off.reshape(-1)] = False
    assert torch.equal(
        xsf.reshape(-1)[pad_mask],
        torch.zeros(int(pad_mask.sum().item()), dtype=xsf.dtype, device=xsf.device),
    )

    sf_diff = (sf_x.int() - sf_r.int()).abs()
    assert sf_diff.max() <= 1 and (sf_diff > 0).float().mean() <= 2e-3
    if allow_split_diff:
        # When ctx >= 64k (n_tiles >= 8), unfused streaming prefill_pair_mla
        # splits boundary pairs across clusters while kQst+kPostmix keeps whole
        # pairs; ~1e-3 bf16 merge diffs can move ~0.5% of values by 1 FP8 ULP
        # (12.5% step -> ~4e-3 rel_rms), well within W8A8_MXFP8_TOL (2e-2).
        dq_x = _dequant_mxfp8(xq, xsf, rows)
        dq_r = _dequant_mxfp8(ref_q, ref_sf, rows)
        diff = (dq_x - dq_r).abs()
        rms = diff.square().mean().sqrt().item()
        ref_rms = dq_r.square().mean().sqrt().item()
        worst = diff.max().item()
        idx = int(diff.argmax().item())
        rel_rms = rms / max(ref_rms, 1e-6)
        assert rel_rms <= 1e-2 and worst <= max(
            MAX_TOL, 0.15 * dq_r.view(-1)[idx].abs().item()
        ), (
            f"rms={rms:.3e} ref_rms={ref_rms:.3e} rel_rms={rel_rms:.3e} "
            f"worst={worst:.3e} at idx={idx} x={dq_x.view(-1)[idx].item():.4f} "
            f"r={dq_r.view(-1)[idx].item():.4f} "
            f"xq={xq.view(-1)[idx].item()} rq={ref_q.view(-1)[idx].item()}"
        )
        return
    same_scale = (sf_diff == 0).repeat_interleave(MXFP8_BLOCK_SIZE, dim=-1)
    code_diff = ulp_diff(q2d_x, q2d_r)
    assert code_diff[same_scale].max() <= 1


POSTMIX_QST_CASES = [
    Case("short-prompt", [Req(256, 512)], "kQst+kPostmix short prompt", quick=True),
    Case("8k", [Req(256, 8192)], "kQst+kPostmix 8k (3 tiles)"),
    Case("32k", [Req(512, 32768)], "kQst+kPostmix 32k (6 tiles)", quick=True),
    Case("64k", [Req(512, 65536)], "kQst+kPostmix 64k (10 tiles)"),
    Case("128k-streaming", [Req(256, 131072)], "kPostmix streaming (>10 tiles)"),
    Case(
        "varlen-odd",
        [Req(257, 32768), Req(1, 4096), Req(129, 8192), Req(3, 512)],
        "kQst+kPostmix varlen with odd/lone tokens",
        quick=True,
    ),
]


@pytest.mark.parametrize("qnr", [True, False], ids=["qnr", "no-qnr"])
@pytest.mark.parametrize("case", params(POSTMIX_QST_CASES))
def test_postmix_quant_qst_paths(case: Case, qnr: bool):
    """kQst+kPostmix (up to 10 tiles: short/8k/32k/64k/varlen) and streaming
    fallback (>10 tiles) match unfused prefill_pair_mla + vha_postmix_quant."""
    from halops import prefill_pair_mla_postmix_quant, vha_postmix_quant

    if qnr:
        batch, pos, freqs = qnr_inputs(case.reqs)
    else:
        batch = make_batch(case.reqs)
        pos = positions(case.reqs)
        freqs = rope_freqs(max(r.ctx for r in case.reqs))
    kwargs = case_kwargs(case)
    qnr_kw = dict(q_positions=pos, q_freqs=freqs, q_norm_eps=QNR_EPS) if qnr else {}
    freqs_f32 = torch.view_as_real(freqs).flatten(-2).contiguous()
    mix = (
        torch.eye(HEADS, device="cuda") + torch.randn(HEADS, HEADS, device="cuda") * 0.1
    ).bfloat16()
    groups = 8
    rows = groups * batch.q.shape[0]

    o_ref = run(batch, **kwargs, **qnr_kw).view(-1, HEADS, DIM)
    ref_q, ref_sf = vha_postmix_quant(o_ref, mix, freqs_f32, pos, groups, True)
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
        groups=groups,
        group_major=True,
        **kwargs,
        **qnr_kw,
    )
    _check_postmix_vs_unfused(
        xq,
        xsf,
        ref_q,
        ref_sf,
        rows,
        allow_split_diff=max(r.ctx for r in case.reqs) >= 65536,
    )


@pytest.mark.quick
@pytest.mark.parametrize("qnr", [True, False], ids=["qnr", "no-qnr"])
def test_postmix_quant_qst_cp4_layouts_and_graph(qnr: bool):
    """kQst+kPostmix under CP4 (swa_shift=4), varlen, distinct postmix RoPE,
    token-major / groups=4 layouts, ragged c128, no-PDL, and CUDA Graph."""
    from halops import prefill_pair_mla_postmix_quant, vha_postmix_quant

    cp, rank = 4, 0
    reqs = [Req(1024, 32768), Req(257, 8192), Req(3, 512)]
    pad = -sum(r.tokens for r in reqs) % cp
    if pad:
        reqs.append(Req(pad, pad))
    if qnr:
        full_batch, full_pos, freqs = qnr_inputs(reqs)
    else:
        full_batch = make_batch(reqs)
        full_pos = positions(reqs)
        freqs = rope_freqs(max(r.ctx for r in reqs))
    local, lens = cp_local(full_batch, cp, rank)
    lpos = full_pos[rank::cp].contiguous()
    kw = varlen_kwargs(lens, swa_shift=cp)
    qnr_kw = dict(q_positions=lpos, q_freqs=freqs, q_norm_eps=QNR_EPS) if qnr else {}
    freqs_f32 = torch.view_as_real(freqs).flatten(-2).contiguous()
    mix = (
        torch.eye(HEADS, device="cuda") + torch.randn(HEADS, HEADS, device="cuda") * 0.1
    ).bfloat16()

    # 1. CP4 + group_major=True + shared RoPE vs unfused reference.
    o_ref = run(local, **kw, **qnr_kw).view(-1, HEADS, DIM)
    ref_q, ref_sf = vha_postmix_quant(o_ref, mix, freqs_f32, lpos, 8, True)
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
        postmix_positions=lpos,
        groups=8,
        group_major=True,
        **kw,
        **qnr_kw,
    )
    _check_postmix_vs_unfused(xq, xsf, ref_q, ref_sf, 8 * local.q.shape[0])

    # 2. use_pdl=False and ragged c128_cu_rows agree bit-exact.
    xq_npdl, xsf_npdl = prefill_pair_mla_postmix_quant(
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
        postmix_positions=lpos,
        groups=8,
        group_major=True,
        use_pdl=False,
        **kw,
        **qnr_kw,
    )
    assert torch.equal(xq_npdl, xq) and torch.equal(xsf_npdl, xsf)

    cu_rows, tot_rows = _ragged_c128_kwargs(lens, local.c_len)
    xq_rag, xsf_rag = prefill_pair_mla_postmix_quant(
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
        postmix_positions=lpos,
        groups=8,
        group_major=True,
        c128_cu_rows=cu_rows,
        c128_total_rows=tot_rows,
        **kw,
        **qnr_kw,
    )
    assert torch.equal(xq_rag, xq) and torch.equal(xsf_rag, xsf)

    # 3. Distinct postmix RoPE (postmix_same_rope=False) + token-major + groups=4.
    pm_pos = (lpos + 7).clamp(max=freqs.shape[0] - 1).int().contiguous()
    pm_freqs = rope_freqs(freqs.shape[0], theta=50000.0)
    pm_freqs_f32 = torch.view_as_real(pm_freqs).flatten(-2).contiguous()
    ref_q2, ref_sf2 = vha_postmix_quant(o_ref, mix, pm_freqs_f32, pm_pos, 4, False)
    xq2, xsf2 = prefill_pair_mla_postmix_quant(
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
        postmix_freqs=pm_freqs,
        postmix_positions=pm_pos,
        groups=4,
        group_major=False,
        **kw,
        **qnr_kw,
    )
    _check_postmix_vs_unfused(xq2, xsf2, ref_q2, ref_sf2, 4 * local.q.shape[0])

    # 4. CUDA Graph replay matches eager bit-exact.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        xq_g, xsf_g = prefill_pair_mla_postmix_quant(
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
            postmix_positions=lpos,
            groups=8,
            group_major=True,
            **kw,
            **qnr_kw,
        )
    local.q.copy_(torch.randn_like(local.q))
    graph.replay()
    xq_e, xsf_e = prefill_pair_mla_postmix_quant(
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
        postmix_positions=lpos,
        groups=8,
        group_major=True,
        **kw,
        **qnr_kw,
    )
    assert torch.equal(xq_g, xq_e) and torch.equal(xsf_g, xsf_e)


POSTMIX_QST_EMPTY_CLUSTER_CASES = [
    Case(
        "mixed-32k-256",
        [Req(2, 32768)] + [Req(2, 256)] * 65,
        "kQst+kPostmix !combine with empty clusters (mixed 32k/short ctx)",
        quick=True,
    ),
    Case(
        "mixed-64k-256",
        [Req(2, 65536)] + [Req(2, 256)] * 65,
        "streaming kPostmix !combine with empty clusters (mixed long/short ctx)",
        quick=True,
    ),
    Case(
        "even-short-45",
        [Req(2, 512)] * 45,
        "kQst+kPostmix !combine with empty clusters (num_pairs < clusters)",
        quick=True,
    ),
]


@pytest.mark.parametrize("qnr", [True, False], ids=["qnr", "no-qnr"])
@pytest.mark.parametrize("case", params(POSTMIX_QST_EMPTY_CLUSTER_CASES))
def test_postmix_quant_qst_empty_clusters(case: Case, qnr: bool):
    """Empty clusters (lo == hi) under kQst+kPostmix (!combine && qst_pm) must
    have zero SMEM WAW race in find_range and match the unfused reference."""
    from halops import prefill_pair_mla_postmix_quant, vha_postmix_quant

    if qnr:
        batch, pos, freqs = qnr_inputs(case.reqs)
    else:
        batch = make_batch(case.reqs)
        pos = positions(case.reqs)
        freqs = rope_freqs(max(r.ctx for r in case.reqs))
    kwargs = case_kwargs(case)
    qnr_kw = dict(q_positions=pos, q_freqs=freqs, q_norm_eps=QNR_EPS) if qnr else {}
    freqs_f32 = torch.view_as_real(freqs).flatten(-2).contiguous()
    mix = (
        torch.eye(HEADS, device="cuda") + torch.randn(HEADS, HEADS, device="cuda") * 0.1
    ).bfloat16()
    groups = 8
    rows = groups * batch.q.shape[0]

    o_ref = run(batch, **kwargs, **qnr_kw).view(-1, HEADS, DIM)
    ref_q, ref_sf = vha_postmix_quant(o_ref, mix, freqs_f32, pos, groups, True)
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
        groups=groups,
        group_major=True,
        **kwargs,
        **qnr_kw,
    )
    _check_postmix_vs_unfused(
        xq,
        xsf,
        ref_q,
        ref_sf,
        rows,
        allow_split_diff=max(r.ctx for r in case.reqs) >= 65536,
    )


@pytest.mark.quick
@pytest.mark.parametrize("qnr", [True, False], ids=["qnr", "no-qnr"])
@pytest.mark.parametrize("sink", [True, False], ids=["sink", "no-sink"])
def test_postmix_quant_qst_zero_keys_and_no_sink(qnr: bool, sink: bool):
    """kQst+kPostmix handles 0-key tokens (sum == 0 -> scale = 0 on CTA 0,
    CTA 1, and full 0-key pairs) and attn_sink=None (sink_log2 = -inf)."""
    from halops import prefill_pair_mla_postmix_quant, vha_postmix_quant

    reqs = [Req(256, 2048), Req(3, 512), Req(1, 512)]
    if qnr:
        batch, pos, freqs = qnr_inputs(reqs)
    else:
        batch = make_batch(reqs)
        pos = positions(reqs)
        freqs = rope_freqs(max(r.ctx for r in reqs))

    swa_len, c_len = batch.swa_len.clone(), batch.c_len.clone()
    zero_mask = torch.zeros(batch.q.shape[0], dtype=torch.bool, device="cuda")
    zero_mask[0:256:4] = True  # CTA 0 of even pairs (req 0; ref 255 stays non-zero)
    zero_mask[5:256:8] = True  # CTA 1 of odd pairs (req 0)
    zero_mask[8:10] = True  # full 0-key pair (req 0)
    zero_mask[256] = True  # CTA 0 of odd 3-token request (req 1; ref 258 non-zero)
    zero_mask[259] = True  # lone 0-key token (1-token req 2; len == ref_len == 0)
    swa_len[zero_mask] = 0
    c_len[zero_mask] = 0
    batch = batch._replace(swa_len=swa_len, c_len=c_len)

    kwargs = varlen_kwargs([r.tokens for r in reqs])
    qnr_kw = dict(q_positions=pos, q_freqs=freqs, q_norm_eps=QNR_EPS) if qnr else {}
    freqs_f32 = torch.view_as_real(freqs).flatten(-2).contiguous()
    mix = (
        torch.eye(HEADS, device="cuda") + torch.randn(HEADS, HEADS, device="cuda") * 0.1
    ).bfloat16()
    groups = 8
    rows = groups * batch.q.shape[0]

    o_ref = run(batch, sink=sink, **kwargs, **qnr_kw).view(-1, HEADS, DIM)
    ref_q, ref_sf = vha_postmix_quant(o_ref, mix, freqs_f32, pos, groups, True)
    xq, xsf = prefill_pair_mla_postmix_quant(
        batch.q,
        batch.swa,
        batch.swa_idx,
        batch.swa_len,
        batch.c128,
        batch.c_idx,
        batch.c_len,
        batch.sink if sink else None,
        SCALE,
        mix=mix,
        postmix_freqs=freqs,
        postmix_positions=pos,
        groups=groups,
        group_major=True,
        **kwargs,
        **qnr_kw,
    )
    assert (
        not xq[:, zero_mask].float().any()
    ), "0-key token must produce all-zero output"
    _check_postmix_vs_unfused(xq, xsf, ref_q, ref_sf, rows)


@pytest.mark.quick
@pytest.mark.parametrize("qnr", [True, False], ids=["qnr", "no-qnr"])
@pytest.mark.parametrize("rank", [0, 3], ids=["rank0", "rank3"])
def test_postmix_quant_tiny_cp4_combine_bit_exact(qnr: bool, rank: int):
    """Tiny CP4 short-prompt batches (combine=True, 2*pairs <= clusters, e.g.
    4 short prompts totaling 51 tokens -> 12-13 local tokens/GPU) stay bit-exact
    against unfused prefill_pair_mla + vha_postmix_quant."""
    from halops import prefill_pair_mla_postmix_quant, vha_postmix_quant

    cp = 4
    reqs = [Req(12, 12), Req(13, 13), Req(14, 14), Req(12, 12)]
    if qnr:
        full_batch, full_pos, freqs = qnr_inputs(reqs)
    else:
        full_batch = make_batch(reqs)
        full_pos = positions(reqs)
        freqs = rope_freqs(max(r.ctx for r in reqs))
    local, lens = cp_local(full_batch, cp, rank)
    lpos = full_pos[rank::cp].contiguous()
    kw = varlen_kwargs(lens, swa_shift=cp)
    qnr_kw = dict(q_positions=lpos, q_freqs=freqs, q_norm_eps=QNR_EPS) if qnr else {}
    freqs_f32 = torch.view_as_real(freqs).flatten(-2).contiguous()
    mix = (
        torch.eye(HEADS, device="cuda") + torch.randn(HEADS, HEADS, device="cuda") * 0.1
    ).bfloat16()
    groups = 8
    rows = groups * local.q.shape[0]

    o_ref = run(local, **kw, **qnr_kw).view(-1, HEADS, DIM)
    ref_q, ref_sf = vha_postmix_quant(o_ref, mix, freqs_f32, lpos, groups, True)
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
        postmix_positions=lpos,
        groups=groups,
        group_major=True,
        **kw,
        **qnr_kw,
    )
    assert torch.equal(xq, ref_q) and torch.equal(xsf, ref_sf)
    _check_postmix_vs_unfused(xq, xsf, ref_q, ref_sf, rows)
