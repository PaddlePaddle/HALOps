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

import os
import re
import subprocess
import sys
import zlib

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from halops import (
    get_workspace_for_moe,
    group_wise_quant,
    mega_ll_moe,
    transform_weights_for_moe,
)

_FP8_MAX = 448.0  # e4m3 dynamic range
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_WORLD = 4  # the production tensor-parallel size
_ROW = re.compile(r"\[rank (\d+)\] (\S+): [^\n]*? -> (OK|FAIL)")
_TOL = 1.5e-1
_TOL_ROUTING = 1e-1


def _tp_size():
    """The tensor-parallel size this run uses: 4 on a four-GPU box, else 1."""
    return _WORLD if torch.cuda.device_count() >= _WORLD else 1


def _quant_fp8_block_wise(w, block_row=128, block_col=128):
    """Block-wise FP8 quantization. w: [E, rows, cols] -> (fp8, scales)."""
    Ee, rows, cols = w.shape
    rb = (rows + block_row - 1) // block_row
    cb = (cols + block_col - 1) // block_col
    scales = torch.zeros(Ee, rb, cb, device=w.device, dtype=torch.float32)
    # Convert one block at a time: an fp32 copy of the whole expert stack would
    # cost 4 GiB here, and the result is rounded to fp8 once either way.
    w_fp8 = torch.empty(w.shape, dtype=torch.float8_e4m3fn, device=w.device)
    for ri in range(rb):
        r0, r1 = ri * block_row, min((ri + 1) * block_row, rows)
        for ci in range(cb):
            c0, c1 = ci * block_col, min((ci + 1) * block_col, cols)
            block = w[:, r0:r1, c0:c1].float()
            amax = block.abs().amax(dim=(1, 2), keepdim=True).clamp(min=1e-12)
            s = amax / _FP8_MAX
            scales[:, ri, ci] = s.reshape(Ee)
            w_fp8[:, r0:r1, c0:c1] = (
                (block / s).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
            )
    return w_fp8, scales


def _pow2_block_quant(w):
    """[rows, cols] -> (fp8 e4m3, fp32 scales [rows/128, cols/128]), power-of-two scales."""
    r, c = w.shape
    blocks = w.float().reshape(r // 128, 128, c // 128, 128)
    amax = blocks.abs().amax(dim=(1, 3), keepdim=True).clamp(min=1e-12)
    s = torch.exp2(torch.ceil(torch.log2(amax / _FP8_MAX)))
    q = (blocks / s).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
    return q.reshape(r, c).contiguous(), s.reshape(r // 128, c // 128).contiguous()


def _mxfp8_quant(w):
    """[rows, cols] -> (fp8 e4m3, uint8 UE8M0 scales [rows, cols/32]): one scale per row per 32 columns."""
    r, c = w.shape
    blocks = w.float().reshape(r, c // 32, 32)
    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    exp = torch.ceil(torch.log2(amax / _FP8_MAX)).clamp(-126, 127)
    q = (blocks / torch.exp2(exp)).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
    return q.reshape(r, c).contiguous(), (exp + 127).squeeze(-1).to(torch.uint8)


def _quant_fp8_group_wise(x, group_size=128):
    """Per-token-dynamic quant over the last dim; `x` is [..., K], bf16 or fp32."""
    x_float = x.float()
    shape = x_float.shape
    groups = shape[-1] // group_size
    blocks = x_float.reshape(*shape[:-1], groups, group_size)
    amax = blocks.abs().amax(dim=-1).clamp(min=1e-10)
    scales = amax * (1.0 / _FP8_MAX)
    q = (blocks / scales[..., None]).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
    return q.reshape(shape), scales


def _quant_mxfp8_activation(x):
    """The kernel's per-token, per-32-K UE8M0 activation quantizer."""
    xf = x.float()
    shape = xf.shape
    blocks = xf.reshape(*shape[:-1], shape[-1] // 32, 32)
    amax = blocks.abs().amax(-1).clamp(min=1e-10)
    biased = torch.ceil(torch.log2(amax * (1.0 / 448.0))) + 127.0
    scale = torch.exp2(biased.clamp(0.0, 254.0) - 127.0)
    q = (blocks / scale[..., None]).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
    return q.reshape(shape), scale


def _dequant_fp8_block_wise(weight, scale):
    """Dequantize an FP8 weight [N, K] with one fp32 scale per 128x128 block."""
    rows, cols = weight.shape
    assert scale.shape == ((rows + 127) // 128, (cols + 127) // 128)
    expanded = scale.float().repeat_interleave(128, 0).repeat_interleave(128, 1)
    return weight.float() * expanded[:rows, :cols]


def _sf_offsets(rows, cols, device):
    """Byte offset of every (row, group) in the CUTLASS SfAtom table."""
    m = torch.arange(rows, device=device)
    g = torch.arange(cols, device=device)
    return (
        (m[:, None] // 128) * (cols // 4) * 512
        + (g[None, :] // 4) * 512
        + (m[:, None] % 32) * 16
        + ((m[:, None] % 128) // 32) * 4
        + (g[None, :] % 4)
    )


def _sf_to_plain(scale, rows, cols):
    """CUTLASS SfAtom scale [ceil(rows/128)*128, cols] -> plain [rows, cols]."""
    return scale.reshape(-1)[_sf_offsets(rows, cols, scale.device)]


def _plain_to_sf(plain):
    """Plain [rows, cols] scale rows -> the CUTLASS SfAtom table."""
    rows, cols = plain.shape
    table = torch.empty_like(plain)
    table.reshape(-1)[_sf_offsets(rows, cols, plain.device)] = plain
    return table


def _dequant_mxfp8(q, scale, group_size=32):
    """Dequantize an MXFP8 tensor to bf16; the UE8M0 scale is a plain table."""
    out = q.float().reshape(*scale.shape, group_size) * scale[..., None]
    return out.reshape(q.shape).bfloat16()


# E2M1 code -> value; the sign bit is the top one.
_FP4_VALUES = [
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
]


def _dequant_mxfp4_weight(weight, scale):
    """Dequantize an MXFP4 weight [rows, K/2] (low nibble first) to bf16."""
    rows, packed = weight.shape
    lut = torch.tensor(_FP4_VALUES, device=weight.device, dtype=torch.float32)
    codes = torch.stack([weight & 0x0F, weight >> 4], dim=-1).reshape(rows, -1)
    values = lut[codes.long()]
    groups = packed * 2 // 32
    plain = torch.exp2(_sf_to_plain(scale, rows, groups).float() - 127.0)
    out = values.reshape(rows, groups, 32) * plain[..., None]
    return out.reshape(rows, packed * 2).bfloat16()


def _dequant_mxfp8_weight(weight, scale):
    """Dequantize an MXFP8 weight [rows, K] to bf16; the scale is SfAtom."""
    rows, k = weight.shape
    plain = torch.exp2(_sf_to_plain(scale, rows, k // 32).float() - 127.0)
    return _dequant_mxfp8(weight, plain)


class MoEParams:
    """Configuration and input tensors for one `mega_ll_moe` call."""

    def __init__(
        self,
        use_latent=True,
        activation="silu",
        quant_mode="w8a8-blockwise",
        latent_dtype="fp8",
        latent_use_swizzle=False,
        intermediate_size=512,
        *,
        latent_size=2048,
        routing="",
        seed=0,
        common_seed=None,
        device=None,
    ):
        self.hidden_size = 4096
        self.intermediate_size = intermediate_size
        self.latent_size = latent_size
        self.num_experts = 512
        self.num_router_gates = 2
        self.use_latent = use_latent
        self.scoring_func = "sigmoid"
        self.renormalize = True
        self.activation = activation
        self.situ_beta = 4.0
        self.situ_linear_beta = 25.0
        self.quant_mode = quant_mode
        self.latent_dtype = latent_dtype
        # The latent and shared groups are MXFP8 under both MX recipes.
        self.mxfp8_groups = quant_mode != "w8a8-blockwise"
        self.mxfp8_group = "w8a8-mxfp8"
        # Both latent projections read the caller's SfAtom tables.
        self.latent_use_swizzle = latent_use_swizzle
        self.init_weights(seed=seed, common_seed=common_seed, device=device)
        self.init_tail_weights(device=device)
        self.init_routing(routing, device=device)

    def init_weights(self, *, seed: int = 0, device=None, common_seed=None):
        """Random weights and buffers for the launch this instance describes.

        With ``common_seed`` the router and the latent-down weight come from their own
        stream, so instances that differ in ``seed`` (the ranks of a TP group, each with
        its own experts) still share them.
        """
        dev = torch.device(device or "cuda")

        e, h, n = self.num_experts, self.hidden_size, self.intermediate_size
        z = self.latent_size if self.use_latent else h
        g = torch.Generator(device=dev).manual_seed(seed)
        gc = (
            g
            if common_seed is None
            else torch.Generator(device=dev).manual_seed(common_seed)
        )

        router = (torch.randn(e, h, device=dev, generator=gc) / h**0.5).bfloat16()
        if self.num_router_gates == 2:
            router = torch.cat([router, router.flip(0)], dim=0)

        w13_raw = torch.randn(
            e, 2 * n, z, device=dev, generator=g, dtype=torch.bfloat16
        ).mul_(0.1)
        w2_raw = torch.randn(
            e, z, n, device=dev, generator=g, dtype=torch.bfloat16
        ).mul_(0.1)
        if self.quant_mode == "w4a8-mxfp4":
            # Routed experts only: packed nibbles, one UE8M0 byte per 32.
            w13, s13 = group_wise_quant(
                w13_raw.reshape(e * 2 * n, z).bfloat16(),
                mode="w4a4-mxfp4",
                use_swizzle=True,
            )
            w2, s2 = group_wise_quant(
                w2_raw.reshape(e * z, n).bfloat16(),
                mode="w4a4-mxfp4",
                use_swizzle=True,
            )
            w13, s13 = w13.reshape(e, 2 * n, z // 2), s13.reshape(e, 2 * n, z // 32)
            w2, s2 = w2.reshape(e, z, n // 2), s2.reshape(e, z, n // 32)
        elif self.quant_mode == "w8a8-mxfp8":
            # One SfAtom table per expert: whole 128-row atoms, so the
            # experts quantize as one stacked [E * rows, K] tensor.
            w13, s13 = group_wise_quant(
                w13_raw.reshape(e * 2 * n, z).bfloat16(),
                mode=self.quant_mode,
                use_swizzle=True,
            )
            w2, s2 = group_wise_quant(
                w2_raw.reshape(e * z, n).bfloat16(),
                mode=self.quant_mode,
                use_swizzle=True,
            )
            w13, s13 = w13.reshape(e, 2 * n, z), s13.reshape(e, 2 * n, z // 32)
            w2, s2 = w2.reshape(e, z, n), s2.reshape(e, z, n // 32)
        else:
            w13, s13 = _quant_fp8_block_wise(w13_raw)
            w2, s2 = _quant_fp8_block_wise(w2_raw)
        latent_w = latent_s = None
        if self.use_latent:
            # The kernel reads [L, H]: quantize in that layout, since a 1x32
            # MX scale grid cannot be transposed after quantization.
            raw = torch.randn(1, z, h, device=dev, generator=gc) * 0.1
            if self.latent_dtype == "bf16":
                latent_w, latent_s = raw[0].bfloat16().contiguous(), None
            elif self.mxfp8_groups:
                latent_w, latent_s = group_wise_quant(
                    raw[0].bfloat16(),
                    mode=self.mxfp8_group,
                    use_swizzle=self.latent_use_swizzle,
                )
            else:
                latent_w, latent_s = _quant_fp8_block_wise(raw)
                latent_w, latent_s = latent_w[0], latent_s[0]

        self.router_weight = router
        self.expert_down_weights = w2
        self.expert_down_weights_scale = s2
        self.latent_down_weight = latent_w
        self.latent_down_weight_scale = latent_s

        shared_up_raw = torch.randn(1, 2 * n, h, device=dev, generator=g) * 0.1
        shared_down_raw = torch.randn(1, h, n, device=dev, generator=g) * 0.1
        if self.mxfp8_groups:
            shared_up, shared_up_s = group_wise_quant(
                shared_up_raw[0].bfloat16(), mode=self.mxfp8_group, use_swizzle=True
            )
            shared_down, shared_down_s = group_wise_quant(
                shared_down_raw[0].bfloat16(),
                mode=self.mxfp8_group,
                use_swizzle=True,
            )
        else:
            shared_up, shared_up_s = _quant_fp8_block_wise(shared_up_raw)
            shared_down, shared_down_s = _quant_fp8_block_wise(shared_down_raw)
            shared_up, shared_up_s = shared_up[0], shared_up_s[0]
            shared_down, shared_down_s = shared_down[0], shared_down_s[0]
        # The reference keeps the natural row order; only the kernel reads the
        # packed up weights.
        self.expert_up_weights_ref = w13
        self.expert_up_weights_scale_ref = s13
        self.shared_up_weight_ref = shared_up
        self.shared_up_weight_scale_ref = shared_up_s
        (
            self.expert_up_weights,
            self.expert_up_weights_scale,
            self.shared_up_weight,
            self.shared_up_weight_scale,
        ) = transform_weights_for_moe(
            w13,
            s13,
            shared_up,
            shared_up_s,
        )
        self.shared_down_weight = shared_down
        self.shared_down_weight_scale = shared_down_s
        return self

    def init_routing(self, routing, *, device=None, seed=7):
        """The router's selection bias and routed scaling, neutral unless asked.

        ``routing`` joins "bias" (a random ``e_score_correction_bias``) and "scale"
        (a random learnable scale) with "+"; what it leaves out stays zeros / ones.
        "nobias" / "noscale" leave the tensor neutral and hand the kernel None instead.
        They come from a fixed seed: every rank routes the same tokens, so every rank
        needs the same router.
        """
        dev = torch.device(device or "cuda")
        g = torch.Generator(device=dev).manual_seed(seed)
        e = self.num_experts
        parts = routing.split("+")
        self.correction_bias = torch.zeros(e, device=dev)
        self.per_expert_scale = torch.ones(e, device=dev)
        if "bias" in parts:
            self.correction_bias = torch.randn(e, device=dev, generator=g) * 0.3
        if "skew" in parts:
            # Exercise a full expert slab alongside sparsely routed experts.
            self.correction_bias[0] = 4.0
        if "scale" in parts:
            self.per_expert_scale = 0.5 + 1.5 * torch.rand(e, device=dev, generator=g)
        self.none_bias = "nobias" in parts
        self.none_scale = "noscale" in parts
        self.tol = _TOL
        if routing:
            self.shared_down_weight.zero_()
            self.tol = _TOL_ROUTING
        return self

    def init_tail_weights(self, *, seed: int = 1, device=None):
        """The fused tail's operands: latent_up and the RMSNorm weight.

        The latent up projection uses BF16 without scales or E4M3 with
        power-of-two 128x128 scales for "w8a8-blockwise" and a UE8M0 scale
        per row per 32 columns for MX.
        ``latent_up_dequant`` is the fp32 weight the kernel should reproduce.
        """
        dev = torch.device(device or "cuda")
        g = torch.Generator(device=dev).manual_seed(seed)
        h, z = self.hidden_size, self.latent_size
        w = torch.randn(h, z, device=dev, generator=g) * 0.05
        if self.latent_dtype == "bf16":
            self.latent_up_weight = w.bfloat16().contiguous()
            self.latent_up_weight_scale = None
            self.latent_up_dequant = self.latent_up_weight.float()
        elif self.quant_mode == "w8a8-blockwise":
            self.latent_up_weight, self.latent_up_weight_scale = _pow2_block_quant(w)
            self.latent_up_dequant = (
                self.latent_up_weight.float()
                * self.latent_up_weight_scale.repeat_interleave(
                    128, 0
                ).repeat_interleave(128, 1)
            )
        else:
            w = w * torch.exp2(torch.randint(-1, 2, (h, 1), device=dev, generator=g))
            w = w * torch.exp2(
                torch.randint(-1, 2, (1, z // 32), device=dev, generator=g)
            ).repeat_interleave(32, 1)
            self.latent_up_weight, plain = _mxfp8_quant(w)
            self.latent_up_weight_scale = (
                _plain_to_sf(plain) if self.latent_use_swizzle else plain
            )
            self.latent_up_dequant = self.latent_up_weight.float() * torch.exp2(
                plain.float() - 127
            ).repeat_interleave(32, 1)
        self.norm_weight = (
            1.0 + 0.1 * torch.randn(z, device=dev, generator=g)
        ).bfloat16()
        self.eps = 1e-5
        return self


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(1)
    torch.cuda.manual_seed_all(1)


def _situ_glu(gate, up, beta, linear_beta):
    """SiTU: sigmoid(gate) times the soft-capped gate and up operands."""

    def _soft_cap(x, beta):
        return x if beta <= 0.0 else beta * torch.tanh(x / beta)

    return _soft_cap(gate, beta) * torch.sigmoid(gate) * _soft_cap(up, linear_beta)


class MoERef:
    """Reference implementation of the latent MoE, in fp32 torch ops."""

    def __init__(self, moe_params):
        self.moe_params = moe_params

    def _router_scores(self, input):
        """The router's selection key: sigmoid of each gate's logits, summed."""
        router_weight = self.moe_params.router_weight
        # The gates are stacked along the weight's rows; score each and sum.
        logits = input.float() @ router_weight.float().transpose(-1, -2)
        logits = logits.view(input.shape[0], self.moe_params.num_router_gates, -1)
        return torch.sigmoid(logits).sum(1)

    def _routing_sigmoid_topk_from_scores(self, scores, top_k):
        """The greedy topk->renormalize over already-scored rows."""
        M = scores.shape[0]
        ids = torch.zeros(M, top_k, dtype=torch.int64, device=scores.device)
        weights = torch.zeros(M, top_k, dtype=torch.float32, device=scores.device)
        p = self.moe_params
        s = scores + p.correction_bias
        for k in range(top_k):
            _, idx = s.max(dim=-1)
            weights[:, k] = scores.gather(1, idx.unsqueeze(1)).squeeze(1)
            ids[:, k] = idx
            s.scatter_(1, idx.unsqueeze(1), float("-inf"))
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        return weights * p.per_expert_scale[ids], ids

    def matmul_fp8(self, x, y_fp8, y_scale, group_size=128):
        """Return dequantized ``x @ y.T`` in bf16.

        ``x`` is [K] or [M, K] in bf16 and takes a per-token dynamic
        quantization over every ``group_size`` K values: 128 for the MoE
        input, 64 for the gated activation.  Weights are [N, K], with one
        scale per 128x128 block.  The product is accumulated in fp32 and
        rounded once, like the kernel's bf16 output.
        """
        assert x.ndim in (1, 2)
        assert y_fp8.ndim == 2 and x.shape[-1] == y_fp8.shape[-1]
        assert group_size in (64, 128) and x.shape[-1] % group_size == 0

        x_fp8, x_scale = _quant_fp8_group_wise(x, group_size=group_size)
        blocks = x_fp8.float().reshape(*x_scale.shape, group_size)
        activations = (blocks * x_scale.float().unsqueeze(-1)).reshape(x_fp8.shape)
        return (activations @ _dequant_fp8_block_wise(y_fp8, y_scale).T).bfloat16()

    def matmul_mxfp8(self, x, y_fp8, y_scale, sfatom=True):
        """Return dequantized ``x @ y.T`` in bf16 under the 1x32 MXFP8 recipe.

        ``x`` is [K] or [M, K] in bf16 and takes the kernel's per-token UE8M0
        quantization; weights are [N, K] with an SfAtom scale table, or a plain
        [N, K/32] one when ``sfatom`` is false (the latent projection, whose
        kernel builds the SfAtom itself).
        """
        xq, x_scale = _quant_mxfp8_activation(x)
        if sfatom:
            weight = _dequant_mxfp8_weight(y_fp8, y_scale)
        else:
            weight = _dequant_mxfp8(y_fp8, torch.exp2(y_scale.float() - 127.0))
        return _dequant_mxfp8(xq, x_scale) @ weight.T

    def matmul_mxfp4(self, x, y_packed, y_scale):
        """Return dequantized ``x @ y.T`` in bf16: fp8 activations, MXFP4 weights.

        ``x`` is [K] or [M, K] in bf16 and takes the kernel's per-token UE8M0
        quantization; ``y_packed`` is [N, K/2] with an SfAtom scale table.
        """
        xq, x_scale = _quant_mxfp8_activation(x)
        weight = _dequant_mxfp4_weight(y_packed, y_scale)
        return _dequant_mxfp8(xq, x_scale) @ weight.T

    def _shared_expert(self, input):
        """The shared expert: gate/up over the hidden space, then down."""
        p = self.moe_params
        n = p.intermediate_size
        if p.mxfp8_groups:
            # The natural [gate | up] rows and their SfAtom tables; the kernel
            # reads the packed copy instead.
            up_out = self.matmul_mxfp8(
                input,
                p.shared_up_weight_ref,
                p.shared_up_weight_scale_ref,
            )
            act = self._gated_act(up_out[:, :n], up_out[:, n:], 1.0)
            return self.matmul_mxfp8(
                act, p.shared_down_weight, p.shared_down_weight_scale
            )

        up_out = self.matmul_fp8(
            input, p.shared_up_weight_ref, p.shared_up_weight_scale_ref
        )
        act = self._gated_act(up_out[:, :n], up_out[:, n:], 1.0)

        return self.matmul_fp8(
            act,
            p.shared_down_weight,
            p.shared_down_weight_scale,
            group_size=64,
        )

    def _gated_act(self, gate, up, rw):
        """The kernel's epilogue combine, fp32; the knobs come from the params."""
        p = self.moe_params
        if p.activation == "silu":
            return rw * up * F.silu(gate)
        return rw * _situ_glu(gate, up, p.situ_beta, p.situ_linear_beta)

    def routed_experts(
        self,
        z,
        up_weights,
        up_scales,
        down_weights,
        down_scales,
        topk_w,
        topk_ids,
        n,
        k,
    ):
        """The expert stage over `z`, in the recipe the experts run."""
        mode = self.moe_params.quant_mode
        if mode == "w4a8-mxfp4":

            def up_gemm(x, w, scale):
                return self.matmul_mxfp4(x, w, scale)

            down_gemm = up_gemm
        elif mode == "w8a8-mxfp8":

            def up_gemm(x, w, scale):
                return self.matmul_mxfp8(x, w, scale)

            down_gemm = up_gemm
        else:

            def up_gemm(x, w, scale):
                return self.matmul_fp8(x, w, scale)

            def down_gemm(x, w, scale):
                return self.matmul_fp8(x, w, scale, group_size=64)

        out = torch.zeros(z.shape[0], k, device=z.device, dtype=torch.float32)
        for tok in range(z.shape[0]):
            for ki in range(topk_ids.shape[1]):
                eid = int(topk_ids[tok, ki])
                weight = float(topk_w[tok, ki])
                raw = up_gemm(z[tok], up_weights[eid], up_scales[eid])
                act = self._gated_act(raw[:n], raw[n:], weight)
                out[tok] += down_gemm(act, down_weights[eid], down_scales[eid])
        return out.bfloat16()

    def _latent_down(self, input):
        """z = x @ W_latent^T in the recipe the latent group runs."""
        p = self.moe_params
        if p.latent_dtype == "bf16":
            return (
                input.float() @ p.latent_down_weight.float().transpose(-1, -2)
            ).bfloat16()
        if p.mxfp8_groups:
            return self.matmul_mxfp8(
                input,
                p.latent_down_weight,
                p.latent_down_weight_scale,
                sfatom=p.latent_use_swizzle,
            )

        return self.matmul_fp8(
            input,
            p.latent_down_weight,
            p.latent_down_weight_scale,
        )

    def tail(self, routed_outs, shared_outs):
        """The fused tail over the TP ranks' outputs, in fp32:
        latent_up(RMSNorm(sum of routed)) + sum of shared."""
        p = self.moe_params
        routed = torch.stack([t.float() for t in routed_outs]).sum(0).bfloat16().float()
        rms = torch.rsqrt(routed.pow(2).mean(-1, keepdim=True) + p.eps)
        normed = (routed * rms * p.norm_weight.float()).bfloat16().float()
        latent_up = p.latent_up_dequant
        return normed @ latent_up.t() + torch.stack(
            [t.float() for t in shared_outs]
        ).sum(0)

    def __call__(self, input, top_k):
        shared_out = self._shared_expert(input)

        scores = self._router_scores(input)
        topk_w, topk_ids = self._routing_sigmoid_topk_from_scores(scores, top_k)
        latent_out = self._latent_down(input)

        routed_out = self.routed_experts(
            latent_out,
            self.moe_params.expert_up_weights_ref,
            self.moe_params.expert_up_weights_scale_ref,
            self.moe_params.expert_down_weights,
            self.moe_params.expert_down_weights_scale,
            topk_w,
            topk_ids,
            self.moe_params.intermediate_size,
            latent_out.shape[1],
        )
        return routed_out, shared_out


class MoEFused:
    def __init__(self, moe_params, tp, grid_cap=0):
        self.moe_params = moe_params
        self.tp = tp
        self.grid_cap = grid_cap
        self.workspace = None

    def __call__(self, input, top_k):
        p = self.moe_params
        num_tokens = input.size(0)
        if self.workspace is None:
            self.workspace = get_workspace_for_moe(
                num_tokens,
                *self.tp,
                hidden_size=p.hidden_size,
                intermediate_size=p.intermediate_size,
                latent_size=p.latent_size if p.use_latent else 0,
                num_experts=p.num_experts,
                num_router_gates=p.num_router_gates,
            )
        out = torch.empty(
            num_tokens, p.hidden_size, dtype=torch.bfloat16, device=input.device
        )
        mega_ll_moe(
            input,
            p.router_weight,
            p.expert_up_weights,
            p.expert_up_weights_scale,
            p.expert_down_weights,
            p.expert_down_weights_scale,
            p.shared_up_weight,
            p.shared_up_weight_scale,
            p.shared_down_weight,
            p.shared_down_weight_scale,
            p.latent_down_weight,
            p.latent_down_weight_scale,
            p.latent_up_weight,
            p.latent_up_weight_scale,
            p.norm_weight,
            None if p.none_bias else p.correction_bias,
            None if p.none_scale else p.per_expert_scale,
            out,
            self.workspace,
            top_k,
            p.num_router_gates,
            p.scoring_func,
            p.renormalize,
            p.activation,
            p.situ_beta,
            p.situ_linear_beta,
            eps=p.eps,
            quant_mode=p.quant_mode,
            grid_cap=self.grid_cap,
            routed_use_swizzle=p.mxfp8_groups,
            shared_use_swizzle=p.mxfp8_groups,
            latent_use_swizzle=p.latent_use_swizzle,
        )
        return out


def _all_gather(t):
    if not dist.is_initialized():
        return [t]
    gathered = [torch.empty_like(t) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, t)
    return gathered


def _check_outputs(ref, x, top_k, out, tol=_TOL):
    """(ok, text) for one launch: the end-to-end output against MoERef (all ranks' routed / shared, then the tail)."""
    expected = ref.tail(*(_all_gather(t) for t in ref(x, top_k)))
    err = (out.float() - expected).norm(dim=-1) / expected.norm(dim=-1)
    ok = bool((err < tol).all()) and bool(torch.isfinite(out).all())
    return ok, f"max_token_rel_l2={err.max().item():.2e}"


def _run_accuracy(p, tp, grid_cap, m, top_k, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(m, p.hidden_size, device="cuda", generator=g).bfloat16()
    # Keep the multicast workspace alive through the launch and the reference
    # all-gather, so no rank releases its buffers while a peer still uses them.
    fused = MoEFused(p, tp, grid_cap)
    out = fused(x, top_k)
    torch.cuda.synchronize()
    ok, text = _check_outputs(MoERef(p), x, top_k, out, p.tol)
    if p.quant_mode == "w8a8-blockwise" and p.intermediate_size == 1024:
        # Eight Down steps wrap the input ring within the first task. A stale
        # phase can affect just one row and still pass the reference tolerance.
        for i in range(8):
            if not torch.equal(fused(x, top_k), out):
                ok = False
                text += f" repeat {i + 1} differed"
    return ok, text


def _run_graph(p, tp, grid_cap, m, top_k, seed):
    """CUDA graph capture + multi-replay must produce correct results."""
    ref = MoERef(p)
    x = torch.randn(m, p.hidden_size, device="cuda", dtype=torch.bfloat16)
    fused = MoEFused(p, tp, grid_cap)
    # Warmup: packs the weights and allocates the workspace outside the capture.
    for _ in range(3):
        fused(x, top_k)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fused(x, top_k)
    torch.cuda.synchronize()
    ok, texts = True, []
    for i in range(4):
        g = torch.Generator(device="cuda").manual_seed(seed + 200 + i)
        x.copy_(torch.randn(m, p.hidden_size, device="cuda", generator=g))
        graph.replay()
        torch.cuda.synchronize()
        good, text = _check_outputs(ref, x, top_k, out, p.tol)
        ok &= good
        texts.append(text)
    return ok, f"replays: {' | '.join(texts)}"


def _tail_worker():
    """One rank of the TP run (launched by ``moe_run`` or directly under torchrun)."""
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    torch.set_default_device(dev)
    dist.init_process_group("nccl", device_id=dev)
    group = dist.group.WORLD.group_name
    tp = (group, rank, world)
    grid_cap = int(os.environ.get("TAIL_GRID_CAP", "0"))

    params = {}

    def get_params(
        activation, quant_mode, routing, intermediate_size, latent_size, latent_dtype
    ):
        # Both activations share the same weights for this shape and routing.
        key = (quant_mode, routing, intermediate_size, latent_size, latent_dtype)
        if key not in params:
            p = MoEParams(
                use_latent=True,
                activation=activation,
                quant_mode=quant_mode,
                latent_dtype=latent_dtype,
                intermediate_size=intermediate_size,
                latent_size=latent_size,
                routing=routing,
                # The MXFP8 accuracy cases also cover the SfAtom latent tables.
                latent_use_swizzle=quant_mode == "w8a8-mxfp8",
                seed=100 + rank,
                common_seed=0,
                device=dev,
            )
            if intermediate_size == 1024:
                # Give both routed and shared outputs appreciable weight.
                p.shared_down_weight_scale.mul_(1 / 32)
            if latent_dtype == "bf16":
                p.norm_weight.fill_(65536.0)
            params[key] = p
        params[key].activation = activation
        return params[key]

    ok = True
    for case in os.environ["MOE_CASES"].split(","):
        kind, m_field, k_field, activation, mode_field = case.split("-", 4)
        mode_field, _, shape = mode_field.partition(":")
        dimensions = shape.split(":") if shape else []
        intermediate_size = int(dimensions[0]) if dimensions else 512
        latent_size = int(dimensions[1]) if len(dimensions) > 1 else 2048
        mode_field, _, routing = mode_field.partition("@")
        quant_mode, _, latent_dtype = mode_field.partition("~")
        m, top_k = int(m_field[1:]), int(k_field[1:])
        run = _run_accuracy if kind == "accuracy" else _run_graph
        seed = zlib.crc32(case.encode())
        p = get_params(
            activation,
            quant_mode,
            routing,
            intermediate_size,
            latent_size,
            latent_dtype or "fp8",
        )
        good, text = run(p, tp, grid_cap, m, top_k, seed)
        ok &= good
        print(f"[rank {rank}] {case}: {text} -> {'OK' if good else 'FAIL'}", flush=True)
    dist.barrier()
    if rank == 0:
        print("RESULT:", "ALL_OK" if ok else "FAILED", flush=True)
    dist.destroy_process_group()
    sys.exit(0 if ok else 1)


def _case_id(item):
    """The worker case of an accuracy / CUDA graph test item; None for the other tests."""
    callspec = getattr(item, "callspec", None)
    if callspec is None:
        return None
    p = callspec.params
    if item.originalname == "test_moe_intermediate_size_1024":
        return f"accuracy-m{p['num_tokens']}-k8-silu-w8a8-blockwise:1024"
    if item.originalname == "test_moe_32_tokens":
        suffix = f"@{p['routing']}" if p["routing"] else ""
        return f"accuracy-m{p['num_tokens']}-k10-situ-{p['quant_mode']}{suffix}"
    modes = {
        "test_moe_accuracy": "w8a8-blockwise",
        "test_mxfp8_moe_accuracy": "w8a8-mxfp8",
        "test_w4a8_mxfp4_moe_accuracy": "w4a8-mxfp4",
    }
    if item.originalname in modes:
        return (
            f"accuracy-m{p['num_tokens']}-k{p.get('top_k', 8)}-"
            f"{p['activation']}-{modes[item.originalname]}"
        )
    if item.originalname == "test_bf16_latent_moe_accuracy":
        return f"accuracy-m{p['num_tokens']}-k8-silu-{p['quant_mode']}~bf16"
    if item.originalname == "test_bf16_latent_moe_cuda_graph_replay":
        return f"graph-m{p['num_tokens']}-k8-silu-w4a8-mxfp4~bf16"
    if item.originalname == "test_moe_routing_params":
        return f"accuracy-m{p['num_tokens']}-k8-silu-{p['quant_mode']}@{p['routing']}"
    if item.originalname == "test_moe_cuda_graph_replay":
        return f"graph-m{p['num_tokens']}-k8-{p['activation']}-{p['quant_mode']}"
    return None


@pytest.fixture(scope="module")
def moe_run(request):
    """Run the worker once under torchrun for the cases of the selected tests; return (status, tp, output)."""
    tp = _tp_size()
    if torch.cuda.device_count() < tp:
        pytest.skip(f"needs {tp} GPU(s)")
    cases = [case for case in map(_case_id, request.session.items) if case]
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={tp}",
        os.path.abspath(__file__),
    ]
    env = dict(os.environ, MOE_CASES=",".join(cases), PYTHONPATH=_ROOT)
    proc = subprocess.run(
        cmd, cwd=_ROOT, env=env, capture_output=True, text=True, timeout=3600
    )
    out = proc.stdout + proc.stderr
    if tp > 1 and "NVLS multicast" in out:
        pytest.skip("the fused tail needs an NVLS multicast capable node")
    status = {}
    for rank, case, res in _ROW.findall(out):
        status[(case, int(rank))] = res == "OK"
    return status, tp, out


def _check_case(moe_run, case):
    status, tp, out = moe_run
    ranks = [status.get((case, r)) for r in range(tp)]
    errors = "\n".join(line for line in out.splitlines() if "Error" in line)
    details = f"{errors[-1500:]}\n--- end of worker output ---\n{out[-1500:]}"
    assert None not in ranks, f"no result for {case} on every rank:\n{details}"
    assert all(ranks), f"{case} failed on some rank:\n{details}"


@pytest.mark.parametrize("num_tokens", [1, 2, 4, 8, 9, 16])
@pytest.mark.parametrize("top_k", [1, 8, 10])
@pytest.mark.parametrize("activation", ["silu", "situ"])
def test_moe_accuracy(request, moe_run, num_tokens, top_k, activation):
    _check_case(moe_run, _case_id(request.node))


@pytest.mark.parametrize("num_tokens", [1, 8, 9, 16])
@pytest.mark.parametrize("activation", ["silu", "situ"])
def test_mxfp8_moe_accuracy(request, moe_run, num_tokens, activation):
    _check_case(moe_run, _case_id(request.node))


@pytest.mark.parametrize("num_tokens", [1, 8, 9, 16])
@pytest.mark.parametrize("activation", ["silu", "situ"])
def test_w4a8_mxfp4_moe_accuracy(request, moe_run, num_tokens, activation):
    _check_case(moe_run, _case_id(request.node))


@pytest.mark.parametrize("num_tokens", [1, 8, 9, 16, 17, 32])
@pytest.mark.parametrize("quant_mode", ["w8a8-blockwise", "w8a8-mxfp8", "w4a8-mxfp4"])
def test_bf16_latent_moe_accuracy(request, moe_run, num_tokens, quant_mode):
    _check_case(moe_run, _case_id(request.node))


@pytest.mark.parametrize("num_tokens", [1, 9, 16, 32])
def test_bf16_latent_moe_cuda_graph_replay(request, moe_run, num_tokens):
    _check_case(moe_run, _case_id(request.node))


@pytest.mark.parametrize("num_tokens", [1, 9, 16])
@pytest.mark.parametrize("quant_mode", ["w8a8-blockwise", "w4a8-mxfp4"])
@pytest.mark.parametrize(
    "routing",
    [
        "bias+scale",
        "nobias+scale",
        "bias+noscale",
        "nobias+noscale",
    ],
)
def test_moe_routing_params(request, moe_run, num_tokens, quant_mode, routing):
    """The router bias steers the top-k; the routed scaling follows the renormalization."""
    _check_case(moe_run, _case_id(request.node))


@pytest.mark.parametrize("num_tokens", [1, 2, 4, 8, 16, 32])
@pytest.mark.parametrize("quant_mode", ["w4a8-mxfp4"])
@pytest.mark.parametrize("activation", ["situ"])
def test_moe_cuda_graph_replay(request, moe_run, num_tokens, quant_mode, activation):
    _check_case(moe_run, _case_id(request.node))


@pytest.mark.parametrize("num_tokens,routing", [(17, ""), (32, ""), (32, "skew")])
@pytest.mark.parametrize("quant_mode", ["w8a8-blockwise", "w8a8-mxfp8", "w4a8-mxfp4"])
def test_moe_32_tokens(request, moe_run, num_tokens, routing, quant_mode):
    """Exercise both ends of the BS32 schedule at maximum routing capacity."""
    _check_case(moe_run, _case_id(request.node))


@pytest.mark.parametrize("num_tokens", [8, 16, 32])
def test_moe_intermediate_size_1024(request, moe_run, num_tokens):
    """Check ring reuse in every token schedule with a two-CTA cluster."""
    _check_case(moe_run, _case_id(request.node))


def test_mxfp4_routed_down_widths():
    """Compare repeated rows at every eight-column boundary with the BS16 path."""
    p = MoEParams(quant_mode="w4a8-mxfp4", activation="situ", routing="skew")
    tp = (None, 0, 1)
    x = torch.randn(16, p.hidden_size, device="cuda", dtype=torch.bfloat16)
    reference = MoEFused(p, tp)
    expected = reference(x, 10)
    fused = MoEFused(p, tp)
    # Expert 0 gets all rows. Experts unique to either token get n or 32-n.
    for n in (8, 9, 16, 17, 24, 25):
        idx = (torch.arange(32, device=x.device) >= n).long()
        torch.testing.assert_close(fused(x[idx], 10), expected[idx], atol=0, rtol=0)


def test_mxfp4_routed_up_token_windows():
    """Check each aligned start and end, including gaps between routed rows."""
    p = MoEParams(quant_mode="w4a8-mxfp4", activation="situ")
    # With top_k=1 the sign of input column 0 chooses expert 0 or 1.
    p.router_weight.zero_()
    p.router_weight[0, 0] = 1
    p.router_weight[1, 0] = -1
    tp = (None, 0, 1)
    reference = MoEFused(p, tp)
    fused = MoEFused(p, tp)
    g = torch.Generator(device="cuda").manual_seed(42)
    x = torch.randn(32, p.hidden_size, device="cuda", generator=g).bfloat16()
    for first in (0, 8, 16, 24):
        for last in range(first + 7, 32, 8):
            x[:, 0] = -1
            x[first, 0] = x[last, 0] = 1
            expected = torch.cat([reference(half, 1) for half in x.chunk(2)])
            torch.testing.assert_close(fused(x, 1), expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "gates,intermediate_size,latent_size",
    [(1, 512, 2048), (2, 512, 2048), (2, 1024, 2048), (2, 512, 1024)],
)
def test_mxfp4_router_and_down_tasks(gates, intermediate_size, latent_size):
    """Compare tiled Down outputs to the BS16 row-major path at both widths."""
    p = MoEParams(
        quant_mode="w4a8-mxfp4",
        activation="situ",
        routing="bias+scale",
        intermediate_size=intermediate_size,
        latent_size=latent_size,
    )
    p.num_router_gates = gates
    p.router_weight = p.router_weight[: gates * p.num_experts]
    tp = (None, 0, 1)
    reference = MoEFused(p, tp)
    fused = MoEFused(p, tp)
    g = torch.Generator(device="cuda").manual_seed(17)
    # Vary the inputs and the number of unused slots between consecutive tokens.
    for n, top_k in ((32, 10), (17, 1), (24, 8), (23, 3), (31, 10), (19, 9), (32, 1)):
        x = torch.randn(32, p.hidden_size, device="cuda", generator=g).bfloat16()
        expected = torch.cat([reference(half, top_k) for half in x.chunk(2)])
        torch.testing.assert_close(fused(x[:n], top_k), expected[:n], atol=0, rtol=0)


def test_mxfp8_activation_rounding():
    x = torch.zeros(1, 64)
    x[0, :2] = torch.tensor([448.0, 1.1])
    x[0, 32:34] = torch.tensor([896.0, -2.2])
    q, scale = _quant_mxfp8_activation(x)
    assert q.dtype == torch.float8_e4m3fn
    torch.testing.assert_close(scale, torch.tensor([[1.0, 2.0]]))
    torch.testing.assert_close(q.float()[0, [1, 33]], torch.tensor([1.125, -1.125]))


def test_moe_rejects_oversized_cluster():
    p = MoEParams(quant_mode="w4a8-mxfp4", intermediate_size=256)
    # Limit the grid so even a missing cluster check cannot launch the kernel.
    fused = MoEFused(p, (None, 0, 1), grid_cap=8)
    x = torch.randn(32, p.hidden_size, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="cluster of 8 CTAs, maximum is 4"):
        fused(x, 10)


def test_moe_rejects_wrong_expert_count():
    p = MoEParams(quant_mode="w4a8-mxfp4")
    p.router_weight = p.router_weight[: -p.num_router_gates]
    fused = MoEFused(p, (None, 0, 1))
    x = torch.zeros(32, p.hidden_size, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="512 experts per gate, got 511"):
        fused(x, 10)


if __name__ == "__main__":
    if "WORLD_SIZE" in os.environ:
        _tail_worker()
    else:
        pytest.main([__file__, "-v", "-s"])
