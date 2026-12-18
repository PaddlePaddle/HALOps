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

import pytest
import torch

from halops import decode_pair_mla

HEADS, DIM, NOPE, ROPE = 64, 512, 448, 64
ROW = NOPE + 2 * ROPE
SF = 8
WINDOW = 128
SCALE = DIM**-0.5
RTOL = 2e-2
DSA_NOPE = 512
DSA_QK = DSA_NOPE + ROPE
DSA_SCALES = 4
DSA_SCALE_GROUP = 128
DSA_ROW = DSA_NOPE + DSA_SCALES * 4 + 2 * ROPE
DSA_SCALE = DSA_QK**-0.5


def make_cache(pages, page_size, gen):
    """uint8 [pages, page_size, 1, 584] view of FlashMLA's fp8 cache: a page
    holds page_size data rows, then page_size scale rows; its stride is a
    multiple of 576 bytes."""
    stride = (page_size * (ROW + SF) + ROW - 1) // ROW * ROW
    buf = torch.zeros(pages, stride, dtype=torch.uint8)
    data = buf[:, : page_size * ROW].view(pages, page_size, ROW)
    nope = (torch.randn(pages, page_size, NOPE, generator=gen) * 64).clamp(-448, 448)
    data[..., :NOPE] = nope.to(torch.float8_e4m3fn).view(torch.uint8)
    rope = torch.randn(pages, page_size, ROPE, generator=gen).bfloat16()
    data[..., NOPE:] = rope.view(torch.uint8).view(pages, page_size, 2 * ROPE)
    sf = buf[:, page_size * ROW : page_size * (ROW + SF)].view(pages, page_size, SF)
    sf[..., : NOPE // 64] = torch.randint(
        118, 124, (pages, page_size, NOPE // 64), dtype=torch.uint8, generator=gen
    )
    return buf[:, : page_size * (ROW + SF)].view(pages, page_size, 1, ROW + SF)


def dequant(cache, idx):
    """bf16 [n, 512] keys of the cache's token indices idx (all valid)."""
    pages, page_size = cache.shape[:2]
    flat = torch.as_strided(cache, (pages, cache.stride(0)), (cache.stride(0), 1))
    page, row = (idx // page_size)[:, None], (idx % page_size)[:, None]
    data = flat[page, row * ROW + torch.arange(ROW)]
    sf = flat[page, page_size * ROW + row * SF + torch.arange(NOPE // 64)]
    scale = torch.exp2(sf.float() - 127).repeat_interleave(64, -1)
    nope = (data[:, :NOPE].view(torch.float8_e4m3fn).float() * scale).bfloat16()
    return torch.cat([nope, data[:, NOPE:].contiguous().view(torch.bfloat16)], -1)


def valid_keys(cache, idx, length):
    n = cache.shape[0] * cache.shape[1]
    keep = idx[: max(min(int(length), idx.numel()), 0)]
    return keep[(keep >= 0) & (keep < n)].long()


def reference(q, swa, swa_idx, swa_len, c128, c_idx, c_len, sink):
    """fp32 attention over the bf16-dequantized keys, sink in the denominator."""
    out = torch.zeros_like(q)
    for t in range(q.shape[0]):
        k = torch.cat(
            [
                dequant(swa, valid_keys(swa, swa_idx[t], swa_len[t])),
                dequant(c128, valid_keys(c128, c_idx[t], c_len[t])),
            ]
        ).float()
        if k.shape[0] == 0:
            continue
        s = q[t].float() @ k.T * SCALE
        m = torch.maximum(s.amax(-1), sink)
        p = torch.exp(s - m[:, None])
        o = p @ k / (p.sum(-1) + torch.exp(sink - m))[:, None]
        out[t] = o.bfloat16()
    return out


def make_batch(tokens, tpr, n_c128, seed):
    """Verify-step inputs: request r is tokens [r * tpr, (r + 1) * tpr); token
    j's SWA window is the 128 newest rows up to its own position (newest
    first, shifted by one per token); the request's c128 list is shared, its
    last token sees one more row (the pair's lengths differ by 1)."""
    gen = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
    reqs = tokens // tpr
    r, j = torch.arange(tokens) // tpr, torch.arange(tokens) % tpr
    swa_pages = (WINDOW + tpr) // 128 + 2
    swa = make_cache(reqs * swa_pages, 128, gen)
    newest = r * swa_pages * 128 + WINDOW + tpr + j
    swa_idx = (newest[:, None] - torch.arange(WINDOW)).int()
    swa_len = torch.full((tokens,), WINDOW, dtype=torch.int32)
    c_rows = n_c128 + 1
    c_pages = c_rows // 2 + 1
    c128 = make_cache(reqs * c_pages, 2, gen)
    lists = torch.stack(
        [
            torch.randperm(c_pages * 2, generator=gen)[:c_rows] + req * c_pages * 2
            for req in range(reqs)
        ]
    )
    c_idx = torch.full((tokens, (c_rows + 63) // 64 * 64), -1, dtype=torch.int32)
    c_idx[:, :c_rows] = lists[r].int()
    c_len = torch.where(j == tpr - 1, c_rows, n_c128).int()
    q = torch.randn(tokens, HEADS, DIM, generator=gen).bfloat16()
    sink = torch.randn(HEADS, generator=gen)
    return q, swa, swa_idx, swa_len, c128, c_idx, c_len, sink


def run_hca(args, tpr, **kw):
    q, swa, swa_idx, swa_len, c128, c_idx, c_len, sink = args
    return decode_pair_mla(
        q,
        swa,
        swa_idx,
        swa_len,
        sink,
        SCALE,
        tpr,
        c128_k_cache=c128,
        c128_indices=c_idx,
        c128_lengths=c_len,
        **kw,
    )


def assert_close(out, ref, rows=None):
    rows = torch.ones(out.shape[0], dtype=torch.bool) if rows is None else rows
    d = (out.float() - ref.float())[rows].abs().flatten(1).amax(-1)
    bound = RTOL * ref.float()[rows].abs().flatten(1).amax(-1).clamp_min(1e-3)
    assert torch.isfinite(out[rows]).all()
    assert (d <= bound).all(), f"max rel err {(d / bound).max().item() * RTOL:.3g}"


@pytest.mark.parametrize(
    "tokens, tpr",
    [
        (8, 2),
        (8, 4),
        (8, 8),
        (64, 4),
        (64, 8),
        (128, 4),
        (128, 8),
        (256, 8),
        (768, 4),
        (1536, 8),
        (6, 3),
        (24, 3),
        (30, 5),
        (768, 3),
        (765, 5),
    ],
)
def test_decode_pair_mla_hca_matches_reference(tokens, tpr):
    """Small batches give a pair one or two clusters, larger ones split the
    tile stream, so pairs are cut and merged at every size.  Odd tokens_per_req
    leaves each request's last token unpaired (the lone CTA-1 path)."""
    args = make_batch(tokens, tpr, 860, seed=tokens + tpr)
    assert_close(run_hca(args, tpr), reference(*args))


def test_decode_pair_mla_hca_nan_query_isolated_lone():
    """A NaN in a lone (odd-request) token's query stays local, and a NaN in
    another token does not reach the lone one."""
    args = make_batch(24, 3, 860, seed=4)
    args[0][2, 1, 9] = float("nan")
    args[0][7, 0, 0] = float("nan")
    rows = torch.ones(24, dtype=torch.bool)
    rows[2] = rows[7] = False
    assert_close(run_hca(args, 3), reference(*args), rows)


def test_decode_pair_mla_hca_long_and_short_lists():
    """c128 lists of 2000 and 7000 rows (more tiles than a cluster's share at
    T = 8) and a list shorter than a tile."""
    for n_c128, tpr in [(2000, 2), (7000, 8), (40, 4)]:
        args = make_batch(8, tpr, n_c128, seed=n_c128)
        assert_close(run_hca(args, tpr), reference(*args))


def test_decode_pair_mla_hca_irregular_rows():
    """Invalid and short rows are exact: a padding request (one key at index
    0, the rest -1), all-invalid rows, a pair with no keys, an earlier token
    with the longer c128 list, indices past the end of a cache and a
    shortened SWA window."""
    tokens, tpr = 32, 4
    args = make_batch(tokens, tpr, 300, seed=7)
    q, swa, swa_idx, swa_len, c128, c_idx, c_len, sink = args
    pad = slice(tokens - tpr, tokens)
    swa_idx[pad] = -1
    swa_idx[pad, 0] = 0
    swa_len[pad] = 1
    c_idx[pad] = -1
    c_len[pad] = torch.tensor([0, 1, 1, 0], dtype=torch.int32)
    c_len[4:6] = 0
    swa_len[4:6] = 0
    c_len[8] = 301
    c_len[9] = 300
    swa_idx[10, ::3] = swa.shape[0] * swa.shape[1] + 5
    c_idx[11, 5:40] = c128.shape[0] * c128.shape[1]
    swa_len[12] = 37
    # A missing ID does not mask the other query at the same column.
    c_idx[14, 1:32] = -1
    out = run_hca(args, tpr)
    assert_close(out, reference(*args))
    assert torch.all(out[4:6] == 0)


def test_decode_pair_mla_hca_graph_replay_lengths():
    """Replay the same descriptors with equal, unequal, then equal tile counts."""
    clusters = torch.cuda.get_device_properties(0).multi_processor_count // 2
    # One extra pair selects the legacy schedule and cuts through multi-tile pairs.
    args = make_batch(2 * (clusters + 1), 2, 256, seed=23)
    _, _, _, swa_len, _, _, c_len, sink = args
    # Empty first tokens in every pair: even a dense split must merge to zero.
    c_len[::2] = 0
    swa_len[::2] = 0
    sink.fill_(-float("inf"))
    run_hca(args, 2)  # initialize the shared workspace before capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run_hca(args, 2)

    for lengths, n in ((c_len[1::2], 256), (c_len[1::4], 0), (c_len[1::2], 32)):
        lengths.fill_(n)
        out.fill_(float("nan"))  # replay must overwrite even the empty rows
        graph.replay()
        assert_close(out, reference(*args))
        assert torch.all(out[::2] == 0)


def test_decode_pair_mla_hca_nan_query_isolated():
    """A NaN in one token's query reaches no other token, not even its pair
    partner, which shares the KV tiles."""
    args = make_batch(64, 4, 860, seed=3)
    args[0][5, 3, 7] = float("nan")
    rows = torch.ones(64, dtype=torch.bool)
    rows[5] = False
    assert_close(run_hca(args, 4), reference(*args), rows)


def test_decode_pair_mla_hca_deterministic_and_inplace():
    """Split pairs are merged in a fixed order: reruns are bit-identical; the
    4-D shapes and a given out buffer are accepted."""
    tokens, tpr = 256, 8
    args = make_batch(tokens, tpr, 860, seed=11)
    ref = run_hca(args, tpr)
    q, swa, swa_idx, swa_len, c128, c_idx, c_len, sink = args
    out = torch.full((tokens, 1, HEADS, DIM), float("nan"), dtype=torch.bfloat16)
    got = decode_pair_mla(
        q[:, None],
        swa,
        swa_idx[:, None],
        swa_len,
        sink,
        SCALE,
        tpr,
        c128_k_cache=c128,
        c128_indices=c_idx[:, None],
        c128_lengths=c_len,
        out=out,
        use_pdl=False,
    )
    assert got.data_ptr() == out.data_ptr()
    assert torch.equal(got.view_as(ref), ref)


def test_decode_pair_mla_hca_matches_flash_mla():
    """Same inputs through FlashMLA's fp8 sparse decode, when available."""
    fm = pytest.importorskip("sgl_kernel.flash_mla")
    tokens, tpr = 128, 4
    args = make_batch(tokens, tpr, 860, seed=5)
    q, swa, swa_idx, swa_len, c128, c_idx, c_len, sink = args
    ref = fm.flash_mla_with_kvcache(
        q=q[:, None],
        k_cache=swa,
        head_dim_v=DIM,
        block_table=None,
        cache_seqlens=None,
        tile_scheduler_metadata=fm.get_mla_metadata()[0],
        softmax_scale=SCALE,
        is_fp8_kvcache=True,
        indices=swa_idx[:, None],
        topk_length=swa_len,
        attn_sink=sink,
        extra_k_cache=c128,
        extra_indices_in_kvcache=c_idx[:, None],
        extra_topk_length=c_len,
    )[0][:, 0]
    assert_close(run_hca(args, tpr), ref)


@pytest.mark.parametrize(
    "tpr, expected",
    [
        pytest.param(1, "tokens_per_req must be >= 2", id="tpr1"),
        pytest.param(
            16, "tokens_per_req must be >= 2 and divide T", id="tpr_not_dividing"
        ),
        pytest.param(
            3, "tokens_per_req must be >= 2 and divide T", id="tpr_not_dividing_odd"
        ),
    ],
)
def test_decode_pair_mla_hca_errors(tpr, expected):
    args = make_batch(8, 4, 60, seed=1)
    with pytest.raises(RuntimeError, match=expected):
        run_hca(args, tpr)


@pytest.mark.parametrize("requests,tpr", [(2, 1), (3, 7), (20, 8)])
def test_decode_pair_mla_v4_shared_graph(requests, tpr):
    """Even/odd groups, different prefixes, and lengths changing under capture."""
    gen = torch.Generator(device=torch.get_default_device()).manual_seed(584 + tpr)
    cache = make_cache(5, 128, gen)
    tokens = requests * tpr
    q = torch.randn(tokens, HEADS, DIM, generator=gen).bfloat16()
    ids = torch.randint(640, (requests, 139), generator=gen, dtype=torch.int32)
    ids[:, 4:7] = ids[:, 1:2].clone()
    ids[:, 9::13] = -1
    ids[:, 12::17] = 640
    lengths = (ids.size(1) + 1 - torch.arange(tokens) % tpr).int()
    sink = torch.linspace(-4, 4, HEADS)
    sink[::2] = -float("inf")
    out = torch.empty_like(q[:, None])
    args = (q[:, None], cache, ids[:, None], lengths, sink, SCALE, tpr)
    decode_pair_mla(*args, shared_topk=True, out=out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got = decode_pair_mla(*args, shared_topk=True, out=out)
    assert got.data_ptr() == out.data_ptr()
    for replay in range(2):
        if replay:
            ids.copy_(ids.roll(3, dims=1))
            lengths[::3] = -1
            lengths[1::3] = 31
        expanded = ids.repeat_interleave(tpr, dim=0)
        # Use the FP32 page-plane reference with no keys in its second segment.
        ref = reference(
            q, cache, expanded, lengths, cache, expanded[:, :0], lengths, sink
        )
        out.fill_(float("nan"))
        graph.replay()
        assert_close(out[:, 0], ref)


def test_decode_pair_mla_v4_shared_contract():
    q, cache, ids, lengths, _, _, _, sink = make_batch(8, 4, 60, seed=584)
    compact = ids[::4].contiguous()

    def run(q=q, pool=cache, idx=compact, lens=lengths, **kwargs):
        return decode_pair_mla(
            q, pool, idx, lens, sink, SCALE, 4, shared_topk=True, **kwargs
        )

    assert run(q=q[:0], idx=compact[:0], lens=lengths[:0]).shape == q[:0].shape
    assert torch.all(run(idx=compact[:, :0]) == 0)
    with pytest.raises(RuntimeError, match="indices"):
        run(idx=ids)
    with pytest.raises(RuntimeError, match="lengths"):
        run(lens=lengths[:2])
    with pytest.raises(RuntimeError, match="packed"):
        run(pool=cache[:, ::2])
    with pytest.raises(RuntimeError, match="512"):
        run(q=torch.zeros((8, HEADS, DSA_QK), dtype=q.dtype))
    with pytest.raises(RuntimeError, match="swa_"):
        run(swa_k_cache=cache, swa_indices=ids, swa_lengths=lengths)


def make_dsa_cache(pages, page_size, gen, pad_rows=0):
    """Inline DSA fp8 cache; optional physical padding is not addressable by ID."""
    buf = torch.zeros(pages, page_size + pad_rows, DSA_ROW, dtype=torch.uint8)
    buf = buf[:, :page_size]
    nope = (torch.randn(pages, page_size, DSA_NOPE, generator=gen) * 64).clamp(
        -448, 448
    )
    buf[..., :DSA_NOPE] = nope.to(torch.float8_e4m3fn).view(torch.uint8)
    scales = torch.exp2(
        torch.randint(
            118, 124, (pages, page_size, DSA_SCALES), dtype=torch.uint8, generator=gen
        ).float()
        - 127
    )
    buf[..., DSA_NOPE : DSA_NOPE + DSA_SCALES * 4] = scales.view(torch.uint8)
    rope = torch.randn(pages, page_size, ROPE, generator=gen).bfloat16()
    buf[..., DSA_NOPE + DSA_SCALES * 4 :] = rope.view(torch.uint8).view(
        pages, page_size, 2 * ROPE
    )
    return buf.view(pages, page_size, 1, DSA_ROW)


def dequant_dsa(cache, idx):
    """bf16 [n, 576] keys (512 dequantized latent + 64 rope) for valid indices."""
    page_size = cache.size(1)
    rows = cache[idx // page_size, idx % page_size, 0]
    nope = rows[:, :DSA_NOPE].view(torch.float8_e4m3fn).float()
    scales = (
        rows[:, DSA_NOPE : DSA_NOPE + DSA_SCALES * 4]
        .contiguous()
        .view(torch.float32)
        .repeat_interleave(DSA_SCALE_GROUP, -1)
    )
    rope = rows[:, DSA_NOPE + DSA_SCALES * 4 :].contiguous().view(torch.bfloat16)
    return torch.cat([(nope * scales).bfloat16(), rope], -1)


def reference_dsa(q, cache, idx, lengths, sink, swa=None):
    """Concatenate each query's valid keys (duplicates included) before softmax."""
    pools = [(cache, idx, lengths)]
    if swa is not None:
        pools.append(swa)
    out = torch.zeros(q.shape[0], HEADS, DSA_NOPE, dtype=torch.bfloat16)
    for t in range(q.shape[0]):
        k = torch.cat(
            [
                dequant_dsa(pool, valid_keys(pool, ids[t], lens[t]))
                for pool, ids, lens in pools
            ]
        ).float()
        if k.shape[0] == 0:
            continue
        s = q[t].float() @ k.T * DSA_SCALE
        m = s.amax(-1) if sink is None else torch.maximum(s.amax(-1), sink)
        p = torch.exp(s - m[:, None])
        denom = p.sum(-1) + (0.0 if sink is None else torch.exp(sink - m))
        out[t] = (p @ k[:, :DSA_NOPE] / denom[:, None]).bfloat16()
    return out


def make_dsa_batch(tokens, tpr, n_keys, seed):
    """Verify-step DSA inputs with per-request shared prefix lists."""
    gen = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
    reqs = tokens // tpr
    r, j = torch.arange(tokens) // tpr, torch.arange(tokens) % tpr
    rows = n_keys + 1
    page_size = 64
    pages_per_req = (rows + page_size - 1) // page_size + 1
    cache = make_dsa_cache(reqs * pages_per_req, page_size, gen)
    lists = torch.stack(
        [
            torch.randperm(pages_per_req * page_size, generator=gen)[:rows]
            + req * pages_per_req * page_size
            for req in range(reqs)
        ]
    )
    idx = torch.full((tokens, (rows + 63) // 64 * 64), -1, dtype=torch.int32)
    idx[:, :rows] = lists[r].int()
    lengths = torch.where(j == tpr - 1, rows, n_keys).int()
    q = torch.randn(tokens, HEADS, DSA_QK, generator=gen).bfloat16()
    sink = torch.randn(HEADS, generator=gen)
    return q, cache, idx, lengths, sink


def run_dsa(args, tpr, **kw):
    q, cache, idx, lengths, sink = args
    return decode_pair_mla(q, cache, idx, lengths, sink, DSA_SCALE, tpr, **kw)


@pytest.mark.parametrize(
    "tokens, tpr, n_keys",
    [
        (4, 1, 256),
        (8, 2, 512),
        (12, 3, 512),
        (30, 5, 512),
        (64, 4, 512),
        (256, 8, 512),
    ],
)
def test_decode_pair_mla_dsa_matches_reference(tokens, tpr, n_keys):
    """DSA matches the fp32 reference across tpr=1, even/odd tpr, and split regimes."""
    args = make_dsa_batch(tokens, tpr, n_keys, seed=100 + tokens + tpr)
    assert_close(run_dsa(args, tpr), reference_dsa(*args))


def make_dsa_swa_batch(tokens):
    """Two separately populated pools; neither sparse list is shared by a pair."""
    gen = torch.Generator(device=torch.get_default_device()).manual_seed(53)

    def pool(pages, page_size, pad_rows, width):
        cache = make_dsa_cache(pages, page_size, gen, pad_rows)
        n = pages * page_size
        ids = torch.randint(n, (tokens, width), dtype=torch.int32, generator=gen)
        ids[:, 19::31] = -1
        ids[:, 27::37] = n
        lengths = torch.randint(
            1, width + 1, (tokens,), dtype=torch.int32, generator=gen
        )
        return cache, ids, lengths

    cache, idx, lengths = pool(7, 32, 1, 131)
    swa, s_idx, s_len = pool(9, 8, 3, 79)
    q = torch.randn(tokens, HEADS, DSA_QK, generator=gen).bfloat16()
    sink = torch.linspace(0.0, 5.0, HEADS)
    sink[::2] = -float("inf")
    # With equal logits, row 0 is a 3:2 weighted mix of distinct values at ID 17.
    q[0].zero_()
    idx[0, :3] = s_idx[0, :2] = 17
    lengths[:5] = torch.tensor([3, -7, 65, 4, idx.size(1) + 11], dtype=torch.int32)
    s_len[:5] = torch.tensor([2, 73, -1, 5, s_idx.size(1) + 9], dtype=torch.int32)
    idx[3, :4] = -1
    s_idx[3, :5] = swa.size(0) * swa.size(1)  # OOB here, valid in the top-k pool
    return (q, cache, idx, lengths, sink), (swa, s_idx, s_len)


@pytest.mark.parametrize("tokens,tpr", [(8, 1), (9, 3), (16, 8)])
def test_decode_pair_mla_dsa_swa_matches_reference(tokens, tpr):
    args, (swa, s_idx, s_len) = make_dsa_swa_batch(tokens)
    q, cache, idx, lengths, sink = args
    out = torch.full((tokens, 1, HEADS, DSA_NOPE), float("nan"), dtype=q.dtype)
    got = decode_pair_mla(
        q[:, None],
        cache,
        idx[:, None],
        lengths,
        sink,
        DSA_SCALE,
        tpr,
        out=out,
        use_pdl=False,
        swa_k_cache=swa,
        swa_indices=s_idx[:, None],
        swa_lengths=s_len,
    )
    assert got.shape == out.shape and got.data_ptr() == out.data_ptr()
    assert_close(out[:, 0], reference_dsa(*args, swa=(swa, s_idx, s_len)))
    assert torch.all(out[3] == 0)


def test_decode_pair_mla_dsa_swa_graph_replay():
    args, swa = make_dsa_swa_batch(8)
    q, cache, idx, lengths, _ = args
    args = q, cache, idx, lengths, None
    s_cache, s_idx, s_len = swa
    kwargs = dict(swa_k_cache=s_cache, swa_indices=s_idx, swa_lengths=s_len)
    run_dsa(args, 8, **kwargs)  # initialize workspace before capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run_dsa(args, 8, **kwargs)

    for pool, ids, lens in ((cache, idx, lengths), swa):
        # Change both ragged lists at their captured addresses, one pool per replay.
        ids.copy_((ids + 7) % (pool.size(0) * pool.size(1)))
        lens[::2] = 0
        lens[1::2] = ids.size(1)
        out.fill_(float("nan"))
        graph.replay()
        assert_close(out, reference_dsa(*args, swa=swa))
    assert torch.all(out[::2] == 0)


def test_decode_pair_mla_dsa_swa_errors():
    args, (swa, s_idx, s_len) = make_dsa_swa_batch(8)
    kwargs = dict(swa_k_cache=swa, swa_indices=s_idx, swa_lengths=s_len)
    for mask in range(1, 7):  # every nonempty proper subset of the three kwargs
        partial = {k: v for i, (k, v) in enumerate(kwargs.items()) if mask & (1 << i)}
        with pytest.raises(RuntimeError):
            run_dsa(args, 8, **partial)

    hca = make_batch(8, 4, 60, seed=59)
    with pytest.raises(RuntimeError):
        run_hca(hca, 4, **kwargs)  # c128 and DSA SWA may not be combined
    for invalid in (
        dict(swa_k_cache=hca[1]),  # 584-byte HCA rows, not 656-byte DSA rows
        dict(swa_k_cache=swa[:, :3]),  # non-power-of-two page size
        dict(swa_k_cache=swa[:, ::2]),  # gaps between logical rows of a page
        dict(swa_indices=s_idx.reshape(1, 8, -1)),  # same numel, not [T, 1, W]
        dict(swa_indices=s_idx.long()),
        dict(swa_lengths=s_len[:-1]),
    ):
        with pytest.raises(RuntimeError):
            run_dsa(args, 8, **(kwargs | invalid))
    with pytest.raises(RuntimeError):
        run_dsa(args, 3, **kwargs)  # unpaired execution must still validate user tpr


@pytest.mark.parametrize(
    "tpr,window",
    [
        (1, "private"),
        (3, "private"),
        (8, None),
        (8, "private"),
        (1, "shared"),
        (5, "shared"),
        (8, "shared"),
    ],
)
def test_decode_pair_mla_dsa_shared_topk(tpr, window):
    """Compact IDs have per-query prefix lengths, including at graph replay."""
    args, swa = make_dsa_swa_batch(8 * tpr)
    q, cache, idx, lengths, sink = args
    shared = idx[::tpr].contiguous()
    s_cache, s_idx, s_len = swa
    shared_swa = window == "shared"
    if shared_swa:
        s_idx = s_idx[::tpr].contiguous()
    kwargs = (
        dict(
            swa_k_cache=s_cache,
            swa_indices=s_idx[:, None],
            swa_lengths=s_len,
            shared_swa=shared_swa,
        )
        if window
        else {}
    )
    out = torch.empty((len(q), 1, HEADS, DSA_NOPE), dtype=q.dtype)
    packed = (q[:, None], cache, shared[:, None], lengths, sink)
    run_dsa(packed, tpr, out=out, shared_topk=True, **kwargs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got = run_dsa(packed, tpr, out=out, shared_topk=True, **kwargs)
    assert got.data_ptr() == out.data_ptr()
    for replay in range(2):
        if replay:
            shared.copy_(shared.roll(7, dims=1))
            lengths[::2], lengths[1::2] = 0, shared.size(1)
            s_idx.copy_(s_idx.roll(3, dims=1))
            s_len[::2], s_len[1::2] = s_idx.size(1), 0
            lengths[:2] = s_len[:2] = 0  # one completely empty unit
        expanded = shared.repeat_interleave(tpr, 0)
        window_ids = s_idx.repeat_interleave(tpr, 0) if shared_swa else s_idx
        ref = reference_dsa(
            q,
            cache,
            expanded,
            lengths,
            sink,
            (s_cache, window_ids, s_len) if window else None,
        )
        out.fill_(float("nan"))
        graph.replay()
        assert_close(out[:, 0], ref)
        if replay:
            assert torch.all(out[:2] == 0)


@pytest.mark.parametrize("empty_primary", [False, True])
def test_decode_pair_mla_shared_swa_empty_segment(empty_primary):
    tpr = 3
    (q, cache, idx, lengths, _), (swa, win, wl) = make_dsa_swa_batch(2 * tpr)
    ids = idx[::tpr].contiguous()
    win = win[::tpr].contiguous()
    if empty_primary:
        ids = ids[:, :0]
    else:
        win = win[:, :0]
    out = run_dsa(
        (q, cache, ids, lengths, None),
        tpr,
        shared_topk=True,
        shared_swa=True,
        swa_k_cache=swa,
        swa_indices=win,
        swa_lengths=wl,
    )
    ref = reference_dsa(
        q,
        cache,
        ids.repeat_interleave(tpr, 0),
        lengths,
        None,
        (swa, win.repeat_interleave(tpr, 0), wl),
    )
    assert_close(out, ref)


def test_decode_pair_mla_dsa_shared_schedule_replay():
    """A captured grid must handle grouped, short aligned, and ragged lengths."""
    clusters = torch.cuda.get_device_properties(0).multi_processor_count // 2
    # Even pair count just above half a resident wave; odd tpr includes lone CTAs.
    tpr = 3
    requests = clusters // 4 + 1
    q, cache, idx, lengths, sink = make_dsa_batch(requests * tpr, tpr, 1535, seed=71)
    shared = idx[::tpr].contiguous()
    shared[::5, :512] = -1
    sink[::2] = -float("inf")
    lengths.fill_(shared.size(1))
    args = q, cache, shared, lengths, sink
    run_dsa(args, tpr, shared_topk=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run_dsa(args, tpr, shared_topk=True)

    expanded = shared.repeat_interleave(tpr, 0)
    for width in (shared.size(1), 31, None, shared.size(1)):
        if width is None:
            lengths[::3] = 0
            lengths[1::3] = shared.size(1)
        else:
            lengths.fill_(width)
        out.fill_(float("nan"))
        graph.replay()
        assert_close(out, reference_dsa(q, cache, expanded, lengths, sink))


def test_decode_pair_mla_dsa_shared_topk_errors():
    args, swa = make_dsa_swa_batch(16)
    q, cache, idx, lengths, sink = args
    kwargs = dict(swa_k_cache=swa[0], swa_indices=swa[1], swa_lengths=swa[2])
    shared = idx[::8].contiguous()
    for ids, lens in [(idx, lengths), (shared[None], lengths), (shared, lengths[:2])]:
        with pytest.raises(RuntimeError):
            run_dsa((q, cache, ids, lens, sink), 8, shared_topk=True, **kwargs)
    with pytest.raises(RuntimeError):
        run_dsa(
            (q, cache, shared, lengths, sink),
            8,
            shared_topk=True,
            **(kwargs | {"swa_indices": swa[1][::8].contiguous()}),
        )
    with pytest.raises(RuntimeError, match="shared_swa requires"):
        run_dsa(args, 8, shared_swa=True, **kwargs)
    with pytest.raises(RuntimeError, match="shared_swa requires"):
        run_dsa((q, cache, shared, lengths, sink), 8, shared_topk=True, shared_swa=True)
    with pytest.raises(RuntimeError, match="indices"):
        run_dsa(
            (q, cache, shared, lengths, sink),
            8,
            shared_topk=True,
            shared_swa=True,
            **kwargs,
        )
    with pytest.raises(RuntimeError, match="shared_topk cannot be combined with c128"):
        run_hca(make_batch(8, 4, 60, seed=59), 4, shared_topk=True)


def test_decode_pair_mla_dsa_independent_graph_replay():
    """Eight queries share a request's cache, not its sparse IDs: dispatch as tpr=1."""
    clusters = torch.cuda.get_device_properties(0).multi_processor_count // 2
    # Beyond the DSA combine cutoff; two clusters per query on a full SM100 GPU.
    tokens = 8 * (clusters // 64 + 1)
    q, cache, pool_ids, lengths, sink = make_dsa_batch(tokens, 8, 1023, seed=47)
    idx = pool_ids.gather(1, torch.rand(pool_ids.shape).argsort(dim=1)[:, :637])
    # Ten tiles with unpadded tails: five tiles per cluster in the two-part split.
    lengths.copy_(idx.size(1) - torch.arange(tokens, dtype=torch.int32) % 8)
    idx[0::8, :320] = -1  # empty first partial
    idx[1::8, 320:] = cache.shape[0] * cache.shape[1]  # empty second partial
    idx[2::8] = -1  # both partials empty, even for heads without a sink
    idx[3::8, 31::64] = -1
    sink.fill_(6.0)
    sink[::2] = -float("inf")
    args = q, cache, idx, lengths, sink
    run_dsa(args, 1)  # initialize workspace before capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run_dsa(args, 1)

    for short in (False, True):
        if short:  # unequal tile counts at the same captured addresses
            lengths[3::8] = 33
            lengths[4::8] = 0
        out.fill_(float("nan"))
        graph.replay()
        assert_close(out, reference_dsa(*args))
        assert torch.all(out[2::8] == 0)


def test_decode_pair_mla_dsa_boundaries():
    """DSA handles attn_sink=None, use_pdl=False, 4D inplace out, zero-length/oob rows, and NaN isolation."""
    args = make_dsa_batch(16, 4, 200, seed=21)
    q, cache, idx, lengths, sink = args
    lengths[0:2] = 0
    idx[2, ::5] = -1
    idx[3, 4:20] = cache.shape[0] * cache.shape[1] + 7
    out_nosink = decode_pair_mla(
        q, cache, idx, lengths, None, DSA_SCALE, 4, use_pdl=False
    )
    ref_nosink = reference_dsa(q, cache, idx, lengths, None)
    assert_close(out_nosink, ref_nosink)
    assert torch.all(out_nosink[0:2] == 0)

    out_buf = torch.full((16, 1, HEADS, DSA_NOPE), float("nan"), dtype=torch.bfloat16)
    got = decode_pair_mla(
        q[:, None],
        cache,
        idx[:, None],
        lengths,
        sink,
        DSA_SCALE,
        4,
        out=out_buf,
        use_pdl=True,
    )
    assert got.data_ptr() == out_buf.data_ptr()
    assert_close(got[:, 0], reference_dsa(q, cache, idx, lengths, sink))

    q_nan = q.clone()
    q_nan[5, 2, 11] = float("nan")
    rows = torch.ones(16, dtype=torch.bool)
    rows[5] = False
    assert_close(
        decode_pair_mla(q_nan, cache, idx, lengths, sink, DSA_SCALE, 4),
        reference_dsa(q_nan, cache, idx, lengths, sink),
        rows,
    )


def test_decode_pair_mla_hca_pool_boundary_errors():
    """Invalid HCA pool page_size=0, pages=0, or undersized stride(0) fail cleanly without poisoning CUDA."""
    args = make_batch(8, 4, 60, seed=31)
    q, swa, swa_idx, swa_len, c128, c_idx, c_len, sink = args
    raw = torch.zeros(16 * ROW, dtype=torch.uint8)
    bad_page0_strided = torch.as_strided(
        raw, (2, 0, 1, ROW + SF), (2 * ROW, ROW + SF, ROW + SF, 1)
    )
    bad_stride_small = torch.as_strided(
        raw, (2, 2, 1, ROW + SF), (ROW, ROW + SF, ROW + SF, 1)
    )
    bad_pages0 = torch.empty((0, 2, 1, ROW + SF), dtype=torch.uint8)

    for bad_pool in (bad_page0_strided, bad_stride_small, bad_pages0):
        with pytest.raises(RuntimeError):
            decode_pair_mla(
                q,
                bad_pool,
                swa_idx,
                swa_len,
                sink,
                SCALE,
                4,
                c128_k_cache=c128,
                c128_indices=c_idx,
                c128_lengths=c_len,
            )
        with pytest.raises(RuntimeError):
            decode_pair_mla(
                q,
                swa,
                swa_idx,
                swa_len,
                sink,
                SCALE,
                4,
                c128_k_cache=bad_pool,
                c128_indices=c_idx,
                c128_lengths=c_len,
            )

    assert_close(run_hca(args, 4), reference(*args))


def test_decode_pair_mla_dsa_pool_boundary_errors():
    """Invalid DSA pool page_size=0 (stride0/strided), pages=0, undersized stride(0), and bad tpr fail cleanly."""
    args = make_dsa_batch(8, 2, 128, seed=37)
    q, cache, idx, lengths, sink = args
    raw = torch.zeros(16 * DSA_ROW, dtype=torch.uint8)
    bad_page0_stride0 = torch.empty((2, 0, 1, DSA_ROW), dtype=torch.uint8)
    bad_page0_strided = torch.as_strided(
        raw, (2, 0, 1, DSA_ROW), (2 * DSA_ROW, DSA_ROW, DSA_ROW, 1)
    )
    bad_stride_small = torch.as_strided(
        raw, (2, 4, 1, DSA_ROW), (DSA_ROW, DSA_ROW, DSA_ROW, 1)
    )
    bad_pages0 = torch.empty((0, 2, 1, DSA_ROW), dtype=torch.uint8)

    for bad_pool in (
        bad_page0_stride0,
        bad_page0_strided,
        bad_stride_small,
        bad_pages0,
    ):
        with pytest.raises(RuntimeError):
            decode_pair_mla(q, bad_pool, idx, lengths, sink, DSA_SCALE, 2)

    for bad_tpr in (0, 3):
        with pytest.raises(
            RuntimeError, match="tokens_per_req must be >= 1 and divide T"
        ):
            decode_pair_mla(q, cache, idx, lengths, sink, DSA_SCALE, bad_tpr)

    assert_close(run_dsa(args, 2), reference_dsa(*args))


def test_decode_pair_mla_partial_c128_and_dim_mismatch_errors():
    """Partial c128_* arguments and HCA/DSA q or k_cache dim mismatches fail cleanly."""
    hca_args = make_batch(8, 4, 60, seed=41)
    q_hca, swa, swa_idx, swa_len, c128, c_idx, c_len, sink_hca = hca_args
    dsa_args = make_dsa_batch(8, 4, 60, seed=43)
    q_dsa, dsa_cache, dsa_idx, dsa_len, sink_dsa = dsa_args

    partial_cases = [
        (c128, None, None),
        (None, c_idx, None),
        (None, None, c_len),
        (c128, c_idx, None),
        (c128, None, c_len),
        (None, c_idx, c_len),
    ]
    for ck, ci, cl in partial_cases:
        with pytest.raises(RuntimeError, match="c128_k_cache"):
            decode_pair_mla(
                q_hca,
                swa,
                swa_idx,
                swa_len,
                sink_hca,
                SCALE,
                4,
                c128_k_cache=ck,
                c128_indices=ci,
                c128_lengths=cl,
            )

    with pytest.raises(RuntimeError, match="512"):
        decode_pair_mla(
            q_dsa,
            swa,
            swa_idx,
            swa_len,
            sink_hca,
            SCALE,
            4,
            c128_k_cache=c128,
            c128_indices=c_idx,
            c128_lengths=c_len,
        )
    with pytest.raises(RuntimeError, match="584"):
        decode_pair_mla(
            q_hca,
            dsa_cache,
            swa_idx,
            swa_len,
            sink_hca,
            SCALE,
            4,
            c128_k_cache=c128,
            c128_indices=c_idx,
            c128_lengths=c_len,
        )
    with pytest.raises(RuntimeError, match="576"):
        decode_pair_mla(q_hca, dsa_cache, dsa_idx, dsa_len, sink_dsa, DSA_SCALE, 4)
    with pytest.raises(RuntimeError, match="656"):
        decode_pair_mla(q_dsa, swa, dsa_idx, dsa_len, sink_dsa, DSA_SCALE, 4)

    assert_close(run_hca(hca_args, 4), reference(*hca_args))
    assert_close(run_dsa(dsa_args, 4), reference_dsa(*dsa_args))


@pytest.mark.parametrize(
    "layout, shared, window, tpr, requests, width",
    [
        ("planar", False, True, 2, 1, 8192),
        ("planar", False, True, 3, 20, 320),
        ("planar", True, False, 3, 1, 19),
        ("inline", False, False, 1, 1, 1024),
        ("inline", False, False, 2, 16, 512),
        ("inline", False, True, 3, 1, 1024),
        ("inline", True, False, 2, 16, 512),
        ("inline", True, True, 8, 10, 2048),
    ],
)
def test_decode_pair_mla_sink_mass(layout, shared, window, tpr, requests, width):
    """With zero Q every occurrence of a key has mass 1, even across splits."""
    tokens = requests * tpr
    planar = layout == "planar"
    cache_fn = make_cache if planar else make_dsa_cache
    dequant_fn = dequant if planar else dequant_dsa
    gen = torch.Generator(device=torch.get_default_device()).manual_seed(73)
    cache = cache_fn(2, 64, gen)
    q = torch.zeros(tokens, HEADS, DIM if planar else DSA_QK, dtype=torch.bfloat16)
    ids = torch.zeros(requests if shared else tokens, width, dtype=torch.int32)
    lens = torch.full((tokens,), width, dtype=torch.int32)
    v = dequant_fn(cache, ids[0, :1].long())[0, :DIM].float()
    total = lens.float()
    numerator = total[:, None] * v
    kwargs = {"shared_topk": shared}
    if window:
        second = cache_fn(2, 64, gen)
        win = torch.ones(tokens, 7, dtype=torch.int32)
        wl = torch.full_like(lens, win.size(1))
        w = dequant_fn(second, win[0, :1].long())[0, :DIM].float()
        total = total + wl
        numerator = numerator + wl[:, None] * w
        if planar:
            kwargs.update(c128_k_cache=cache, c128_indices=ids, c128_lengths=lens)
            cache, ids, lens = second, win, wl
        else:
            kwargs.update(swa_k_cache=second, swa_indices=win, swa_lengths=wl)
    logits = torch.linspace(-2, 2, HEADS) + total[0].log()
    logits[::3] = -float("inf")
    for sink in (None, logits):
        out = decode_pair_mla(q, cache, ids, lens, sink, 0.125, tpr, **kwargs)
        mass = 0 if sink is None else sink.exp()
        ref = numerator[:, None, :] / (total[:, None] + mass)[:, :, None]
        torch.testing.assert_close(
            out.float(), ref.expand_as(out), rtol=0.012, atol=0.0001
        )
    # Keep reported lengths large so invalid IDs still exercise the split merge.
    ids.fill_(-1)
    if window:
        kwargs["c128_indices" if planar else "swa_indices"].fill_(-1)
    for sink in (None, logits):
        out = decode_pair_mla(q, cache, ids, lens, sink, 0.125, tpr, **kwargs)
        assert torch.all(out == 0)


def test_decode_pair_mla_fp32_dequant_rounding():
    gen = torch.Generator(device=torch.get_default_device()).manual_seed(19)
    cache = make_dsa_cache(1, 64, gen)
    row = cache[0, 0, 0]
    row[:DSA_NOPE] = (
        torch.full((DSA_NOPE,), 1.5).to(torch.float8_e4m3fn).view(torch.uint8)
    )
    scales = torch.tensor([1.003, 0.997, 1.0, 2.0], dtype=torch.float32)
    row[DSA_NOPE : DSA_NOPE + scales.nbytes] = scales.view(torch.uint8)
    ids = torch.zeros((1, 1), dtype=torch.int32)
    q = torch.zeros((1, HEADS, DSA_QK), dtype=torch.bfloat16)
    out = run_dsa((q, cache, ids, torch.ones_like(ids[0]), None), 1)
    value = (1.5 * scales.repeat_interleave(DSA_SCALE_GROUP)).bfloat16()
    assert torch.equal(out, value.expand_as(out))


def test_decode_pair_mla_input_contract():
    args = make_dsa_batch(2, 1, 3, seed=61)
    q, cache, ids, lens, sink = args
    for scale in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(RuntimeError, match="softmax_scale"):
            decode_pair_mla(*args, scale, 1)
    with pytest.raises(RuntimeError, match="packed"):
        run_dsa((q, cache[:, ::2], ids, lens, sink), 1)
    hca = make_batch(4, 2, 21, seed=73)
    with pytest.raises(RuntimeError, match="packed"):
        run_hca((hca[0], hca[1][:, ::2], *hca[2:]), 2)
    with pytest.raises(RuntimeError, match="32-byte aligned"):
        offset_out = torch.empty(len(q) * HEADS * DIM + 8, dtype=q.dtype)[8:]
        run_dsa(args, 1, out=offset_out)
    with pytest.raises(RuntimeError):
        run_dsa(args, 1, out=q.flatten()[: len(q) * HEADS * DIM])


def test_decode_pair_mla_sink_ragged_merge_graph():
    """One long pair spans several clusters; change per-head sink at replay."""
    clusters = torch.cuda.get_device_properties(0).multi_processor_count // 2
    pairs = clusters // 8 + 1
    q, cache, idx, lengths, sink = make_dsa_batch(2 * pairs, 2, 1023, seed=32)
    q.zero_()
    idx.zero_()
    lengths.fill_(1)
    lengths[:2] = idx.size(1)
    v = dequant_dsa(cache, idx[0, :1].long())[0, :DIM].float()
    args = q, cache, idx, lengths, sink
    run_dsa(args, 2)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run_dsa(args, 2)
    for logit in (-float("inf"), 0.0, 7.0):
        sink.fill_(logit)
        sink[::2] = -float("inf")
        out.fill_(float("nan"))
        graph.replay()
        n = lengths.float()[:, None]
        expected = (n / (n + sink.exp()))[:, :, None] * v
        torch.testing.assert_close(out.float(), expected, rtol=0.012, atol=0.0001)


def _reference_predequant(q, swa_k, swa_idx, swa_len, c128_k, c_idx, c_len, sink):
    """Exact FP32 reference using pre-dequantized key tables for large batches."""
    out = torch.zeros_like(q)
    n_swa = swa_k.shape[0]
    n_c128 = c128_k.shape[0]
    for t in range(q.shape[0]):
        s_keep = swa_idx[t, : max(min(int(swa_len[t]), swa_idx.shape[1]), 0)]
        s_keep = s_keep[(s_keep >= 0) & (s_keep < n_swa)].long()
        c_keep = c_idx[t, : max(min(int(c_len[t]), c_idx.shape[1]), 0)]
        c_keep = c_keep[(c_keep >= 0) & (c_keep < n_c128)].long()
        k = torch.cat([swa_k[s_keep], c128_k[c_keep]]).float()
        if k.shape[0] == 0:
            continue
        s = q[t].float() @ k.T * SCALE
        m = s.amax(-1) if sink is None else torch.maximum(s.amax(-1), sink)
        p = torch.exp(s - m[:, None])
        denom = p.sum(-1) + (0.0 if sink is None else torch.exp(sink - m))
        out[t] = (p @ k / denom[:, None]).bfloat16()
    return out


def _make_compact_hca_padding_batch(bs, tpr, raw_bs, n_c128, seed):
    """Compact HCA batch with realistic 85K live rows and 1-tile trailing padding."""
    gen = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
    tokens = bs * tpr
    swa_pages = 16
    swa = make_cache(swa_pages, 128, gen)
    swa_n = swa_pages * 128
    c_pages = 512
    c128 = make_cache(c_pages, 2, gen)
    c_n = c_pages * 2

    swa_idx = torch.randint(
        0, swa_n, (tokens, WINDOW), dtype=torch.int32, generator=gen
    )
    swa_len = torch.full((tokens,), WINDOW, dtype=torch.int32)
    c_width = (n_c128 + 64) // 64 * 64
    c_idx = torch.full((tokens, c_width), -1, dtype=torch.int32)
    r = torch.arange(tokens) // tpr
    j = torch.arange(tokens) % tpr
    req_lists = torch.randint(
        0, c_n, (bs, n_c128 + 1), dtype=torch.int32, generator=gen
    )
    c_idx[:, : n_c128 + 1] = req_lists[r]
    c_len = torch.where(j == tpr - 1, n_c128 + 1, n_c128).int()
    # Keep SWA partner overlap contract: token 2k+1 has newest + shifted window of 2k.
    for pair_a in range(0, tokens, tpr):
        for k in range(0, tpr - 1, 2):
            base = int(
                torch.randint(
                    WINDOW + 2, swa_n - 2, (1,), generator=gen, device=swa.device
                ).item()
            )
            swa_idx[pair_a + k] = base - torch.arange(WINDOW, dtype=torch.int32)
            swa_idx[pair_a + k + 1] = (base + 1) - torch.arange(
                WINDOW, dtype=torch.int32
            )

    if raw_bs < bs:
        pad = slice(raw_bs * tpr, tokens)
        swa_idx[pad] = -1
        swa_idx[pad, 0] = 0
        swa_len[pad] = 1
        c_idx[pad] = -1
        c_idx[pad, 0] = 0
        c_len[pad] = 1

    q = torch.randn(tokens, HEADS, DIM, generator=gen).bfloat16()
    sink = torch.randn(HEADS, generator=gen)
    return q, swa, swa_idx, swa_len, c128, c_idx, c_len, sink


@pytest.mark.parametrize(
    "bs, tpr, raw_bs",
    [
        (40, 8, 1),
        (40, 8, 16),
        (40, 8, 20),
        (40, 8, 32),
        (40, 8, 33),
        (40, 8, 39),
        (40, 8, 40),
        (64, 6, 61),
        (64, 6, 62),
        (64, 6, 63),
        (64, 6, 64),
    ],
)
def test_decode_pair_mla_hca_padding_batches(bs, tpr, raw_bs):
    """HCA bs=40/64 buckets with trailing 1-tile padding match FP32 reference."""
    args = _make_compact_hca_padding_batch(
        bs, tpr, raw_bs, n_c128=664, seed=1000 + bs * 100 + raw_bs
    )
    q, swa, swa_idx, swa_len, c128, c_idx, c_len, sink = args
    out = torch.full_like(q, float("nan"))
    got = run_hca(args, tpr, out=out)
    assert got.data_ptr() == out.data_ptr()
    swa_k = dequant(swa, torch.arange(swa.shape[0] * swa.shape[1]))
    c128_k = dequant(c128, torch.arange(c128.shape[0] * c128.shape[1]))
    ref = _reference_predequant(q, swa_k, swa_idx, swa_len, c128_k, c_idx, c_len, sink)
    assert_close(out, ref)


@pytest.mark.parametrize(
    "bs, tpr, raw_bs",
    [
        (40, 7, 1),
        (40, 7, 16),
        (40, 7, 20),
        (40, 7, 32),
        (40, 7, 33),
        (40, 7, 39),
        (40, 7, 40),
        (64, 6, 61),
        (64, 6, 62),
        (64, 6, 63),
        (64, 6, 64),
    ],
)
def test_decode_pair_mla_draft_shared_padding_batches(bs, tpr, raw_bs):
    """Draft shared_topk=True bs=40/64 buckets with trailing padding match FP32."""
    gen = torch.Generator(device=torch.get_default_device()).manual_seed(
        2000 + bs * 100 + raw_bs
    )
    tokens = bs * tpr
    kv_len = 512
    pages = 16
    cache = make_cache(pages, 128, gen)
    n_tok = pages * 128
    ids = torch.randint(0, n_tok, (bs, kv_len), dtype=torch.int32, generator=gen)
    lengths = torch.full((tokens,), kv_len, dtype=torch.int32)
    # Vary per-token prefix lengths slightly within live requests.
    lengths -= (torch.arange(tokens) % tpr).int()
    if raw_bs < bs:
        ids[raw_bs:] = -1
        ids[raw_bs:, 0] = 0
        lengths[raw_bs * tpr :] = 1

    q = torch.randn(tokens, HEADS, DIM, generator=gen).bfloat16()
    sink = torch.randn(HEADS, generator=gen)
    out = torch.full_like(q, float("nan"))
    got = decode_pair_mla(
        q, cache, ids, lengths, sink, SCALE, tpr, out=out, shared_topk=True
    )
    assert got.data_ptr() == out.data_ptr()
    cache_k = dequant(cache, torch.arange(n_tok))
    expanded = ids.repeat_interleave(tpr, dim=0)
    ref = _reference_predequant(
        q, cache_k, expanded, lengths, cache_k[:0], expanded[:, :0], lengths, sink
    )
    assert_close(out, ref)


def test_decode_pair_mla_weighted_schedule_stress():
    """Stress-test weighted scheduling across 120+ ragged/outlier/boundary shapes.

    Mixes ultra-short (n_tiles=1,2,3) and extreme outlier pairs (cap < n_max)
    across pair counts spanning mc-1, mc, mc+1, 2*mc, 3*mc for both HCA and
    shared_topk=True to verify zero deadlocks, zero dropped rows, and FP32 parity.
    """
    mc = torch.cuda.get_device_properties(0).multi_processor_count // 2
    gen = torch.Generator(device=torch.get_default_device()).manual_seed(20261215)
    # Shared compact pools so 120+ GPU cases run quickly while keeping full randomness.
    swa_pages = 8
    swa = make_cache(swa_pages, 128, gen)
    swa_n = swa_pages * 128
    swa_k = dequant(swa, torch.arange(swa_n))

    c_pages = 256
    c128 = make_cache(c_pages, 2, gen)
    c_n = c_pages * 2
    c128_k = dequant(c128, torch.arange(c_n))
    sink = torch.randn(HEADS, generator=gen)

    # Target pair counts hitting kEffAuto, kEffSpread, kEffLegacy boundaries.
    pair_targets = [
        1,
        2,
        mc // 2,
        mc - 2,
        mc - 1,
        mc,
        mc + 1,
        mc + 2,
        mc + 5,
        2 * mc - 1,
        2 * mc,
        2 * mc + 1,
        3 * mc,
    ]
    tprs = [2, 3, 4, 6, 7, 8]

    cases_run = 0
    for idx_case in range(120):
        tpr = tprs[idx_case % len(tprs)]
        ppr = (tpr + 1) // 2
        target_pairs = pair_targets[idx_case % len(pair_targets)]
        bs = max(1, (target_pairs + ppr - 1) // ppr)
        # Exercise exact pair_targets when tpr=2 (ppr=1) or adjust bs cleanly.
        if idx_case < len(pair_targets):
            tpr = 2
            ppr = 1
            bs = target_pairs
        tokens = bs * tpr
        mode = idx_case % 6

        # Build per-request lengths spanning n_tiles=1..3, normal, and huge outliers.
        req_c_lens = []
        req_s_lens = []
        for r in range(bs):
            if mode == 0:
                # Ultra-short mixed (n_tiles = 1, 2, 3) to heavily trigger w > n_tiles.
                cl = [0, 1, 60, 64, 120, 128][
                    int(torch.randint(0, 6, (1,), generator=gen).item())
                ]
                sl = [0, 1, 4, 32, 64][
                    int(torch.randint(0, 5, (1,), generator=gen).item())
                ]
            elif mode == 1:
                # Extreme outlier (triggers cap < n_max + overhead > 0 simultaneously).
                if r == 0 or (bs > 4 and r == bs // 2):
                    cl = 6400  # ~100+ tiles
                    sl = 128
                else:
                    cl = [0, 1, 4][int(torch.randint(0, 3, (1,), generator=gen).item())]
                    sl = [0, 1, 2][int(torch.randint(0, 3, (1,), generator=gen).item())]
            elif mode == 2:
                # Trailing 1-tile padding after long requests.
                cut = max(1, (bs * ((idx_case % 7) + 1)) // 8)
                cl = 664 if r < cut else 1
                sl = 128 if r < cut else 1
            elif mode == 3:
                # Leading 1-tile padding before long requests + scattered 2-tile rows.
                cl = 1 if r < bs // 3 else (64 if r % 5 == 0 else 512)
                sl = 1 if r < bs // 3 else (64 if r % 5 == 0 else 128)
            elif mode == 4:
                # All 1-tile except one 2-tile pair (bypasses equal-length fast path).
                cl = 64 if r == bs - 1 else 1
                sl = 64 if r == bs - 1 else 1
            else:
                # Interleaved multi-scale random lengths including 0-key empty pairs.
                choices = [0, 1, 32, 64, 128, 192, 664, 2400]
                cl = choices[
                    int(torch.randint(0, len(choices), (1,), generator=gen).item())
                ]
                sl = [0, 1, 32, 128][
                    int(torch.randint(0, 4, (1,), generator=gen).item())
                ]
            req_c_lens.append(cl)
            req_s_lens.append(sl)

        # Ensure c_width accommodates outlier lengths (reuse valid pool IDs).
        max_cl = max(max(req_c_lens), 1)
        c_width = (max_cl + 63) // 64 * 64
        q = torch.randn(tokens, HEADS, DIM, generator=gen).bfloat16()
        out = torch.full_like(q, float("nan"))

        if idx_case % 3 == 0:
            # Shared planar (Draft shared_topk=True) stress.
            s_width = max(c_width, 64)
            ids = torch.randint(
                0, swa_n, (bs, s_width), dtype=torch.int32, generator=gen
            )
            lengths = torch.empty(tokens, dtype=torch.int32)
            for r in range(bs):
                lengths[r * tpr : (r + 1) * tpr] = req_c_lens[r]
            decode_pair_mla(
                q, swa, ids, lengths, sink, SCALE, tpr, out=out, shared_topk=True
            )
            assert torch.isfinite(
                out
            ).all(), f"Non-finite output in stress case {idx_case}"
            expanded = ids.repeat_interleave(tpr, dim=0)
            ref = _reference_predequant(
                q, swa_k, expanded, lengths, c128_k[:0], expanded[:, :0], lengths, sink
            )
            assert_close(out, ref)
        else:
            # HCA paired planar stress.
            swa_idx = torch.zeros((tokens, WINDOW), dtype=torch.int32)
            swa_len = torch.empty(tokens, dtype=torch.int32)
            c_idx = torch.randint(
                0, c_n, (bs, c_width), dtype=torch.int32, generator=gen
            )
            c_idx = c_idx.repeat_interleave(tpr, dim=0).contiguous()
            c_len = torch.empty(tokens, dtype=torch.int32)
            for r in range(bs):
                s0, s1 = r * tpr, (r + 1) * tpr
                c_len[s0:s1] = req_c_lens[r]
                swa_len[s0:s1] = req_s_lens[r]
                for k in range(0, tpr, 2):
                    base = WINDOW + 2 + ((r * tpr + k) % (swa_n - WINDOW - 4))
                    swa_idx[s0 + k] = base - torch.arange(WINDOW, dtype=torch.int32)
                    if k + 1 < tpr:
                        swa_idx[s0 + k + 1] = (base + 1) - torch.arange(
                            WINDOW, dtype=torch.int32
                        )
            decode_pair_mla(
                q,
                swa,
                swa_idx,
                swa_len,
                sink,
                SCALE,
                tpr,
                c128_k_cache=c128,
                c128_indices=c_idx,
                c128_lengths=c_len,
                out=out,
            )
            assert torch.isfinite(
                out
            ).all(), f"Non-finite output in stress case {idx_case}"
            ref = _reference_predequant(
                q, swa_k, swa_idx, swa_len, c128_k, c_idx, c_len, sink
            )
            assert_close(out, ref)
        cases_run += 1

    assert cases_run == 120
