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

import math

import pytest
import torch

import halops
from halops.mla.mla_output_proj import (
    _GATED_OUTPUT_PROJ_WORKSPACE_CACHE,
    _get_gated_output_proj_workspace,
)
from tests.utils.gemm_utils import sfatom_offsets, sfatom_rows

HEADS = 64
HEAD_DIM = 512
ROPE_DIM = 64
GROUPS = 8
GROUP_K = (HEADS // GROUPS) * HEAD_DIM  # 4096
O_LORA_RANK = 1024
OLORA = GROUPS * O_LORA_RANK  # 8192
HIDDEN = 4096
Q_UP = HEADS * HEAD_DIM  # 32768
MERGED_Q_GATE_COLS = Q_UP + OLORA  # 40960
MAX_POS = 4096

ALL_REGIME_T = [
    pytest.param(1, id="t1"),
    pytest.param(8, id="t8"),
    pytest.param(16, id="t16"),
    pytest.param(17, id="t17"),
    pytest.param(24, id="t24"),
    pytest.param(32, id="t32"),
    pytest.param(33, id="t33"),
    pytest.param(64, id="t64"),
    pytest.param(65, id="t65"),
    pytest.param(128, id="t128"),
    pytest.param(129, id="t129"),
    pytest.param(200, id="t200"),
    pytest.param(256, id="t256"),
    pytest.param(257, id="t257"),
    pytest.param(300, id="t300"),
    pytest.param(384, id="t384"),
    pytest.param(496, id="t496"),
    pytest.param(504, id="t504"),
    pytest.param(512, id="t512"),
]


@pytest.fixture(scope="module")
def static_weights():
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(2026)
    mix = (
        (
            torch.eye(HEADS, device=device, dtype=torch.float32)
            + torch.randn(
                (HEADS, HEADS), generator=gen, device=device, dtype=torch.float32
            )
            * 0.05
        )
        .to(torch.bfloat16)
        .contiguous()
    )
    theta = torch.rand(
        (MAX_POS, ROPE_DIM // 2),
        generator=gen,
        device=device,
        dtype=torch.float32,
    ) * (2.0 * math.pi)
    freqs = torch.stack([theta.cos(), theta.sin()], dim=-1).flatten(-2).contiguous()

    wo_a_bf16 = (
        (
            torch.randn(
                (OLORA, GROUP_K), generator=gen, device=device, dtype=torch.float32
            )
            * 0.02
        )
        .to(torch.bfloat16)
        .contiguous()
    )
    wo_a_q, wo_a_sf = halops.group_wise_quant(
        wo_a_bf16, mode="w8a8-mxfp8", use_swizzle=True
    )
    wo_a_weight = wo_a_q.view(GROUPS, O_LORA_RANK, GROUP_K).contiguous()
    wo_a_sf = (
        wo_a_sf.view(torch.uint8).view(GROUPS, O_LORA_RANK, GROUP_K // 32).contiguous()
    )

    wo_b_bf16 = (
        (
            torch.randn(
                (HIDDEN, OLORA), generator=gen, device=device, dtype=torch.float32
            )
            * 0.02
        )
        .to(torch.bfloat16)
        .contiguous()
    )
    wo_b_q, wo_b_sf = halops.group_wise_quant(
        wo_b_bf16, mode="w8a8-mxfp8", use_swizzle=True
    )
    wo_b_weight = wo_b_q.contiguous()
    wo_b_sf = wo_b_sf.view(torch.uint8).contiguous()
    return mix, freqs, wo_a_weight, wo_a_sf, wo_b_weight, wo_b_sf


def _make_activations(t: int, seed: int):
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(seed)
    o = (
        (
            torch.randn(
                (t, HEADS, HEAD_DIM), generator=gen, device=device, dtype=torch.float32
            )
            * 0.25
        )
        .to(torch.bfloat16)
        .contiguous()
    )
    positions = torch.randint(
        0, MAX_POS, (t,), generator=gen, device=device, dtype=torch.int64
    )
    qg = (
        torch.randn(
            (t, MERGED_Q_GATE_COLS), generator=gen, device=device, dtype=torch.float32
        )
        * 1.5
    ).to(torch.bfloat16)
    gate = qg[:, Q_UP:]
    return o, positions, gate


def _make_dirty_workspace(rows: int, olora: int = OLORA):
    device = torch.device("cuda")
    olora_fp8 = torch.full((rows, olora), 0x5A, dtype=torch.uint8, device=device).view(
        torch.float8_e4m3fn
    )
    olora_sf = torch.full((rows, olora // 32), 0xFF, dtype=torch.uint8, device=device)
    flags = torch.full((64,), 7, dtype=torch.int32, device=device)
    return olora_fp8, olora_sf, flags


def _reference_chain(
    o,
    mix,
    freqs,
    positions,
    wo_a_weight,
    wo_a_sf,
    gate,
    wo_b_weight,
    wo_b_sf,
    use_pdl=True,
):
    t = o.shape[0]
    t_sf = sfatom_rows(t)
    xq, xsf = halops.vha_postmix_quant(
        o, mix, freqs, positions, groups=GROUPS, group_major=True, use_pdl=use_pdl
    )
    y = torch.empty((t, OLORA), dtype=torch.float8_e4m3fn, device=o.device)
    y_sf = torch.empty((t_sf * (OLORA // 32),), dtype=torch.uint8, device=o.device)
    halops.batch_gemm(
        xq,
        wo_a_weight,
        xsf,
        wo_a_sf,
        y,
        mode="w8a8-mxfp8",
        epilogue=halops.EpilogueOp.SigmoidGateMulQuant,
        output_sf=y_sf,
        gate=gate,
        use_pdl=use_pdl,
    )
    out = torch.full((t, HIDDEN), 1.25, dtype=torch.bfloat16, device=o.device)
    halops.dense_gemm(
        y, wo_b_weight, y_sf, wo_b_sf, out, mode="w8a8-mxfp8", use_pdl=use_pdl
    )
    return out


def _assert_sf_padding_zero(
    sf: torch.Tensor, valid_rows: int, total_rows: int, kb_dim: int
):
    if valid_rows >= total_rows:
        return
    flat = sf.flatten()
    offsets = sfatom_offsets(total_rows, kb_dim).to(sf.device)
    pad_vals = flat[offsets[valid_rows:total_rows]]
    assert torch.all(pad_vals == 0)


@pytest.mark.parametrize("t", ALL_REGIME_T)
def test_vha_gated_output_proj_bit_exact(static_weights, t: int):
    mix, freqs, wo_a_weight, wo_a_sf, wo_b_weight, wo_b_sf = static_weights
    o, positions, gate = _make_activations(t, seed=1000 + t)
    ref = _reference_chain(
        o, mix, freqs, positions, wo_a_weight, wo_a_sf, gate, wo_b_weight, wo_b_sf
    )
    out = torch.full((t, HIDDEN), 1.25, dtype=torch.bfloat16, device=o.device)
    ret = halops.vha_gated_output_proj(
        o,
        mix,
        freqs,
        positions,
        wo_a_weight,
        wo_a_sf,
        gate,
        wo_b_weight,
        wo_b_sf,
        out,
        groups=GROUPS,
        use_pdl=True,
    )
    assert ret.data_ptr() == out.data_ptr()
    assert torch.equal(out, ref)


def test_dirty_sentinel_workspace_reuse_sequence(static_weights):
    """Dirty finite FP8 (0x5A), dirty SF (0xFF), and dirty flags (7) static
    workspace reused across T=512->384->300->24 remains 0-ULP bit-exact."""
    mix, freqs, wo_a_weight, wo_a_sf, wo_b_weight, wo_b_sf = static_weights
    olora_fp8, olora_sf, flags = _make_dirty_workspace(512)
    for step, t in enumerate((512, 384, 300, 24)):
        o, positions, gate = _make_activations(t, seed=2000 + step * 31 + t)
        ref = _reference_chain(
            o, mix, freqs, positions, wo_a_weight, wo_a_sf, gate, wo_b_weight, wo_b_sf
        )
        out = torch.full((t, HIDDEN), -0.75, dtype=torch.bfloat16, device=o.device)
        halops.vha_gated_output_proj(
            o,
            mix,
            freqs,
            positions,
            wo_a_weight,
            wo_a_sf,
            gate,
            wo_b_weight,
            wo_b_sf,
            out,
            olora_fp8=olora_fp8,
            olora_sf=olora_sf,
            flags=flags,
            groups=GROUPS,
            use_pdl=True,
        )
        assert torch.equal(out, ref)
        t_sf = sfatom_rows(t)
        _assert_sf_padding_zero(olora_sf[:t_sf], t, t_sf, OLORA // 32)


def test_minimal_contract_buffer_t384(static_weights):
    """T=384 with exact minimal contract sizes (384*8192 fp8, 384*256 sf, 64
    flags) performs zero out-of-bounds reads/writes and stays 0-ULP."""
    mix, freqs, wo_a_weight, wo_a_sf, wo_b_weight, wo_b_sf = static_weights
    t = 384
    o, positions, gate = _make_activations(t, seed=3840)
    ref = _reference_chain(
        o, mix, freqs, positions, wo_a_weight, wo_a_sf, gate, wo_b_weight, wo_b_sf
    )
    olora_fp8, olora_sf, flags = _make_dirty_workspace(384)
    assert olora_fp8.numel() == 384 * OLORA
    assert olora_sf.numel() == 384 * (OLORA // 32)
    assert flags.numel() == 64

    out = torch.full((t, HIDDEN), 1.5, dtype=torch.bfloat16, device=o.device)
    halops.vha_gated_output_proj(
        o,
        mix,
        freqs,
        positions,
        wo_a_weight,
        wo_a_sf,
        gate,
        wo_b_weight,
        wo_b_sf,
        out,
        olora_fp8=olora_fp8,
        olora_sf=olora_sf,
        flags=flags,
        groups=GROUPS,
        use_pdl=True,
    )
    torch.cuda.synchronize()
    assert torch.equal(out, ref)


@pytest.mark.parametrize("t", [24, 64, 128, 256, 384, 504, 512])
@pytest.mark.parametrize("use_pdl", [True, False], ids=["pdl", "nopdl"])
def test_standalone_gated_output_proj_clear_flags(
    static_weights, t: int, use_pdl: bool
):
    """Standalone halops.gated_output_proj(..., clear_flags=True) clears dirty
    flags=7 and matches the baseline chain bit-for-bit."""
    mix, freqs, wo_a_weight, wo_a_sf, wo_b_weight, wo_b_sf = static_weights
    o, positions, gate = _make_activations(t, seed=4000 + t)
    ref = _reference_chain(
        o,
        mix,
        freqs,
        positions,
        wo_a_weight,
        wo_a_sf,
        gate,
        wo_b_weight,
        wo_b_sf,
        use_pdl=use_pdl,
    )
    t_sf = sfatom_rows(t)
    xq, xsf = halops.vha_postmix_quant(
        o,
        mix,
        freqs,
        positions,
        groups=GROUPS,
        group_major=True,
        use_pdl=use_pdl,
        pad_group_rows=True,
    )
    assert xq.shape == (GROUPS, t_sf, GROUP_K)
    assert xsf.shape == (GROUPS * t_sf, GROUP_K // 32)
    olora_fp8, olora_sf, flags = _make_dirty_workspace(t_sf)
    out = torch.full((t, HIDDEN), 2.0, dtype=torch.bfloat16, device=o.device)
    ret = halops.gated_output_proj(
        xq,
        xsf,
        wo_a_weight,
        wo_a_sf,
        gate,
        wo_b_weight,
        wo_b_sf,
        out,
        olora_fp8,
        olora_sf,
        flags,
        use_pdl=use_pdl,
        clear_flags=True,
    )
    assert ret.data_ptr() == out.data_ptr()
    assert torch.equal(out, ref)
    _assert_sf_padding_zero(olora_sf, t, t_sf, OLORA // 32)


@pytest.mark.parametrize("t", [24, 64, 256, 384, 504, 512])
def test_cuda_graph_repeated_replay_bit_exact(static_weights, t: int):
    """CUDA Graph capture and repeated replay match eager and baseline
    bit-for-bit without flag races."""
    mix, freqs, wo_a_weight, wo_a_sf, wo_b_weight, wo_b_sf = static_weights
    o, positions, gate = _make_activations(t, seed=5000 + t)
    ref = _reference_chain(
        o, mix, freqs, positions, wo_a_weight, wo_a_sf, gate, wo_b_weight, wo_b_sf
    )
    eager_out = torch.full((t, HIDDEN), 1.25, dtype=torch.bfloat16, device=o.device)
    halops.vha_gated_output_proj(
        o,
        mix,
        freqs,
        positions,
        wo_a_weight,
        wo_a_sf,
        gate,
        wo_b_weight,
        wo_b_sf,
        eager_out,
        groups=GROUPS,
        use_pdl=True,
    )
    assert torch.equal(eager_out, ref)

    graph_out = torch.full((t, HIDDEN), -1.25, dtype=torch.bfloat16, device=o.device)
    g = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        halops.vha_gated_output_proj(
            o,
            mix,
            freqs,
            positions,
            wo_a_weight,
            wo_a_sf,
            gate,
            wo_b_weight,
            wo_b_sf,
            graph_out,
            groups=GROUPS,
            use_pdl=True,
        )
    for _ in range(5):
        graph_out.fill_(-2.5)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(graph_out, eager_out)


@pytest.mark.parametrize("t", [1, 24, 128, 300, 504, 512])
def test_vha_postmix_quant_pad_group_rows_and_clear_flags(static_weights, t: int):
    mix, freqs, *_ = static_weights
    o, positions, _ = _make_activations(t, seed=6000 + t)
    ref_q, ref_sf = halops.vha_postmix_quant(
        o, mix, freqs, positions, groups=GROUPS, group_major=True, use_pdl=False
    )
    flags = torch.full((64,), 7, dtype=torch.int32, device=o.device)
    t_sf = sfatom_rows(t)
    q, sf = halops.vha_postmix_quant(
        o,
        mix,
        freqs,
        positions,
        groups=GROUPS,
        group_major=True,
        use_pdl=True,
        pad_group_rows=True,
        clear_flags=flags,
    )
    assert q.shape == (GROUPS, t_sf, GROUP_K)
    assert sf.shape == (GROUPS * t_sf, GROUP_K // 32)
    assert torch.all(flags == 0)
    assert torch.equal(q[:, :t, :].view(torch.uint8), ref_q.view(torch.uint8))

    kb_dim = GROUP_K // 32
    ref_offsets = sfatom_offsets(GROUPS * t, kb_dim).to(o.device)
    pad_offsets = sfatom_offsets(GROUPS * t_sf, kb_dim).to(o.device)
    ref_sf_flat = ref_sf.flatten()
    pad_sf_flat = sf.flatten()
    for grp in range(GROUPS):
        ref_grp = ref_sf_flat[ref_offsets[grp * t : (grp + 1) * t]]
        pad_grp = pad_sf_flat[pad_offsets[grp * t_sf : grp * t_sf + t]]
        assert torch.equal(pad_grp, ref_grp)
        if t < t_sf:
            trail = pad_sf_flat[pad_offsets[grp * t_sf + t : (grp + 1) * t_sf]]
            assert torch.all(trail == 0)


def test_workspace_cache_keyed_by_stream():
    device = torch.device("cuda")
    s1 = torch.cuda.Stream(device=device)
    s2 = torch.cuda.Stream(device=device)
    _GATED_OUTPUT_PROJ_WORKSPACE_CACHE.clear()
    with torch.cuda.stream(s1):
        ws1_a = _get_gated_output_proj_workspace(device, OLORA)
        ws1_b = _get_gated_output_proj_workspace(device, OLORA)
    with torch.cuda.stream(s2):
        ws2 = _get_gated_output_proj_workspace(device, OLORA)
    assert ws1_a[0].data_ptr() == ws1_b[0].data_ptr()
    assert ws1_a[1].data_ptr() == ws1_b[1].data_ptr()
    assert ws1_a[2].data_ptr() == ws1_b[2].data_ptr()
    assert ws1_a[0].data_ptr() != ws2[0].data_ptr()
    assert ws1_a[1].data_ptr() != ws2[1].data_ptr()
    assert ws1_a[2].data_ptr() != ws2[2].data_ptr()
    assert torch.all(ws1_a[2] == 0)
    assert torch.all(ws2[2] == 0)


@pytest.mark.parametrize(
    "case,match",
    [
        pytest.param(
            "pad_requires_group_major",
            "pad_group_rows requires group_major=True",
            id="pad-token-major",
        ),
        pytest.param("bad_gate_stride", "32-byte aligned", id="gate-stride"),
        pytest.param("bad_gate_ptr", "32-byte aligned", id="gate-ptr"),
        pytest.param("bad_flags_len", "flags must be contiguous int32", id="flags-len"),
        pytest.param("bad_olora_len", "olora_fp8 must be contiguous", id="olora-len"),
        pytest.param(
            "bad_olora_sf_len", "olora_sf must be contiguous", id="olora-sf-len"
        ),
        pytest.param(
            "bad_out_ptr", "out data pointer must be 16-byte aligned", id="out-ptr"
        ),
        pytest.param(
            "bad_olora_fp8_ptr",
            "olora_fp8 data pointer must be 16-byte aligned",
            id="olora-fp8-ptr",
        ),
        pytest.param(
            "bad_olora_sf_ptr",
            "olora_sf data pointer must be 16-byte aligned",
            id="olora-sf-ptr",
        ),
        pytest.param(
            "bad_xq_ptr", "xq data pointer must be 16-byte aligned", id="xq-ptr"
        ),
        pytest.param(
            "bad_xsf_ptr", "xsf data pointer must be 16-byte aligned", id="xsf-ptr"
        ),
        pytest.param(
            "bad_wo_a_weight_ptr",
            "wo_a_weight data pointer must be 16-byte aligned",
            id="wo-a-ptr",
        ),
        pytest.param(
            "bad_wo_b_weight_ptr",
            "wo_b_weight data pointer must be 16-byte aligned",
            id="wo-b-ptr",
        ),
        pytest.param(
            "overlap_out_gate", "single memory location", id="overlap-out-gate"
        ),
        pytest.param(
            "overlap_olora_xq", "single memory location", id="overlap-olora-xq"
        ),
        pytest.param(
            "overlap_out_olora", "single memory location", id="overlap-out-olora"
        ),
        pytest.param(
            "overlap_sf_flags", "single memory location", id="overlap-sf-flags"
        ),
        pytest.param("bad_t_over_max", "T must be in", id="t-over-max"),
    ],
)
def test_invalid_inputs(static_weights, case: str, match: str):
    mix, freqs, wo_a_weight, wo_a_sf, wo_b_weight, wo_b_sf = static_weights
    t = 64
    t_sf = sfatom_rows(t)
    o, positions, gate = _make_activations(t, seed=7000)
    if case == "pad_requires_group_major":
        with pytest.raises(RuntimeError, match=match):
            halops.vha_postmix_quant(
                o,
                mix,
                freqs,
                positions,
                groups=GROUPS,
                group_major=False,
                pad_group_rows=True,
            )
        return

    xq, xsf = halops.vha_postmix_quant(
        o, mix, freqs, positions, groups=GROUPS, group_major=True, pad_group_rows=True
    )
    olora_fp8, olora_sf, flags = _make_dirty_workspace(t_sf)
    out = torch.empty((t, HIDDEN), dtype=torch.bfloat16, device=o.device)

    if case == "bad_gate_stride":
        wide = torch.empty((t, OLORA + 8), dtype=torch.bfloat16, device=o.device)
        gate = wide[:, :OLORA]
    elif case == "bad_gate_ptr":
        wide = torch.empty((t, OLORA + 16), dtype=torch.bfloat16, device=o.device)
        gate = wide[:, 8 : OLORA + 8]
    elif case == "bad_flags_len":
        flags = torch.zeros((32,), dtype=torch.int32, device=o.device)
    elif case == "bad_olora_len":
        olora_fp8 = olora_fp8[: t_sf - 1]
    elif case == "bad_olora_sf_len":
        olora_sf = olora_sf[: t_sf - 1]
    elif case == "bad_out_ptr":
        buf = torch.empty((t * HIDDEN + 4,), dtype=torch.bfloat16, device=o.device)
        out = buf[1 : 1 + t * HIDDEN].view(t, HIDDEN)
    elif case == "bad_olora_fp8_ptr":
        buf = torch.empty((t_sf * OLORA + 8,), dtype=torch.uint8, device=o.device)
        olora_fp8 = (
            buf[1 : 1 + t_sf * OLORA].view(torch.float8_e4m3fn).view(t_sf, OLORA)
        )
    elif case == "bad_olora_sf_ptr":
        buf = torch.empty(
            (t_sf * (OLORA // 32) + 8,), dtype=torch.uint8, device=o.device
        )
        olora_sf = buf[1 : 1 + t_sf * (OLORA // 32)].view(t_sf, OLORA // 32)
    elif case == "bad_xq_ptr":
        buf = torch.empty(
            (GROUPS * t_sf * GROUP_K + 8,), dtype=torch.uint8, device=o.device
        )
        xq = (
            buf[1 : 1 + GROUPS * t_sf * GROUP_K]
            .view(torch.float8_e4m3fn)
            .view(GROUPS, t_sf, GROUP_K)
        )
    elif case == "bad_xsf_ptr":
        buf = torch.empty((xsf.numel() + 8,), dtype=torch.uint8, device=o.device)
        xsf = buf[1 : 1 + xsf.numel()].view_as(xsf)
    elif case == "bad_wo_a_weight_ptr":
        buf = torch.empty(
            (wo_a_weight.numel() + 8,), dtype=torch.uint8, device=o.device
        )
        wo_a_weight = (
            buf[1 : 1 + wo_a_weight.numel()]
            .view(torch.float8_e4m3fn)
            .view_as(wo_a_weight)
        )
    elif case == "bad_wo_b_weight_ptr":
        buf = torch.empty(
            (wo_b_weight.numel() + 8,), dtype=torch.uint8, device=o.device
        )
        wo_b_weight = (
            buf[1 : 1 + wo_b_weight.numel()]
            .view(torch.float8_e4m3fn)
            .view_as(wo_b_weight)
        )
    elif case == "overlap_out_gate":
        buf = torch.empty((t, OLORA), dtype=torch.bfloat16, device=o.device)
        gate = buf
        out = buf.view(-1)[: t * HIDDEN].view(t, HIDDEN)
    elif case == "overlap_olora_xq":
        olora_fp8 = xq.view(-1)[: t_sf * OLORA].view(t_sf, OLORA)
    elif case == "overlap_out_olora":
        buf = torch.empty(
            (max(t * HIDDEN * 2, t_sf * OLORA),), dtype=torch.uint8, device=o.device
        )
        out = buf[: t * HIDDEN * 2].view(torch.bfloat16).view(t, HIDDEN)
        olora_fp8 = buf[: t_sf * OLORA].view(torch.float8_e4m3fn).view(t_sf, OLORA)
    elif case == "overlap_sf_flags":
        flags = olora_sf.view(-1)[: 64 * 4].view(torch.int32)
    elif case == "bad_t_over_max":
        out = torch.empty((513, HIDDEN), dtype=torch.bfloat16, device=o.device)

    with pytest.raises(RuntimeError, match=match):
        halops.gated_output_proj(
            xq,
            xsf,
            wo_a_weight,
            wo_a_sf,
            gate,
            wo_b_weight,
            wo_b_sf,
            out,
            olora_fp8,
            olora_sf,
            flags,
            clear_flags=True,
        )
