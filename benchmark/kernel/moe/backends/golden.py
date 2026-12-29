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

import torch
import torch.distributed as dist
import torch.nn.functional as F


@torch.no_grad()
def _dequant_weight(
    weight: torch.Tensor, scale: torch.Tensor, sfatom: bool = True
) -> torch.Tensor:
    """Decode blockwise FP8 or MXFP8/MXFP4 weights to BF16.

    ``sfatom`` selects the CUTLASS SfAtom scale table.
    """
    if scale.dtype == torch.float32:
        rows, cols = weight.shape[-2:]
        blocks = weight.float().reshape(
            *weight.shape[:-2], rows // 128, 128, cols // 128, 128
        )
        return (blocks * scale[..., :, None, :, None]).reshape(weight.shape).bfloat16()

    rows, groups = scale.shape[-2:]
    if sfatom:
        from halops.moe.mega_ll_moe_utils import _sf_atom_offsets

        offsets = _sf_atom_offsets(rows, groups, scale.device)
        plain = scale.reshape(*scale.shape[:-2], -1)[..., offsets]
    else:
        plain = scale
    decoded_scale = torch.exp2(plain.float() - 127.0)
    if weight.dtype == torch.uint8:
        lut = torch.tensor(
            [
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
            ],
            device=weight.device,
            dtype=torch.float32,
        )
        codes = torch.stack((weight & 0xF, weight >> 4), dim=-1)
        values = lut[codes.long()]
    else:
        values = weight.float()
    blocks = values.reshape(*scale.shape, 32)
    return (
        (blocks * decoded_scale[..., None])
        .reshape(*weight.shape[:-1], groups * 32)
        .bfloat16()
    )


def _route(inp: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Select experts from the sum of both gates, breaking ties by expert ID.

    ``correction_bias`` steers the selection only; the renormalized combine
    weights keep the raw scores and are then scaled per selected expert.
    """
    x = inp["input_bf16"]
    # The dual router publishes FP32 scores without rounding logits to BF16.
    tokens = x.shape[0]
    logits = torch.matmul(x.float(), inp["router_weight_fp32"].transpose(-1, -2))
    logits = logits.view(tokens, inp["num_router_gates"], -1)
    scores = (
        torch.sigmoid(logits)
        if inp["scoring_func"] == "sigmoid"
        else torch.softmax(logits, dim=-1)
    ).sum(dim=1)
    bias = inp.get("correction_bias")
    selection = scores + bias if bias is not None else scores
    ids = torch.argsort(selection, dim=-1, descending=True, stable=True)[
        :, : inp["top_k"]
    ]
    weights = scores.gather(1, ids)
    if inp["renormalize"]:
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    scale = inp.get("per_expert_scale")
    if scale is not None:
        weights = weights * scale[ids]
    return weights, ids


def _activate(up: torch.Tensor, inp: dict) -> torch.Tensor:
    gate, value = up.float().chunk(2, dim=-1)
    if inp["activation"] == "silu":
        return F.silu(gate) * value
    beta, linear_beta = inp["situ_beta"], inp["situ_linear_beta"]
    capped_gate = beta * torch.tanh(gate / beta) if beta > 0 else gate
    capped_value = (
        linear_beta * torch.tanh(value / linear_beta) if linear_beta > 0 else value
    )
    return capped_gate * torch.sigmoid(gate) * capped_value


def _mxfp8_activation(x: torch.Tensor) -> torch.Tensor:
    """Round each 32-element group to E4M3 with a power-of-two scale."""
    groups = x.float().unflatten(-1, (-1, 32))
    amax = groups.abs().amax(dim=-1, keepdim=True).clamp_min(1e-10)
    scale = torch.exp2(torch.ceil(torch.log2(amax * (1.0 / 448.0))))
    quant = (groups / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (quant.float() * scale).flatten(-2)


@torch.no_grad()
def routed_and_shared(
    inp: dict, *, quantized: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """This rank's routed latent and shared-expert partial, both bf16."""
    weights, ids = _route(inp)
    tokens, top_k = ids.shape
    # The quantized reference keeps gate/up accumulators in FP32 until activation.
    activation = _mxfp8_activation if quantized else torch.Tensor.bfloat16
    x = activation(inp["input_bf16"])
    latent_x = inp["input_bf16"] if inp.get("latent_dtype") == "bf16" else x
    latent = (latent_x @ inp["latent_down_weight"].to(latent_x.dtype).T).bfloat16()
    latent = activation(latent)

    def expert_gemm(acts: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        # Cast only the selected experts and release each set after its GEMM.
        selected = weight[ids.flatten()].to(acts.dtype)
        return torch.bmm(acts.unsqueeze(1), selected.transpose(1, 2)).squeeze(1)

    up = expert_gemm(latent.repeat_interleave(top_k, dim=0), inp["expert_up_weights"])
    routed_act = activation(_activate(up, inp) * weights.reshape(-1, 1))
    routed_each = expert_gemm(routed_act, inp["expert_down_weights"]).bfloat16()
    routed = routed_each.reshape(tokens, top_k, -1).float().sum(dim=1).bfloat16()
    shared_up = x @ inp["shared_up_weight"].to(x.dtype).T
    shared_act = activation(_activate(shared_up, inp))
    shared = shared_act @ inp["shared_down_weight"].to(x.dtype).T
    return routed, shared.bfloat16()


@torch.no_grad()
def tail(inp: dict, routed: torch.Tensor, shared: torch.Tensor) -> torch.Tensor:
    """RMSNorm + latent_up over the summed routed latent, plus the summed shared."""
    routed_float = routed.float()
    rms = torch.rsqrt(routed_float.square().mean(dim=-1, keepdim=True) + inp["eps"])
    normed = (routed_float * rms * inp["tail_norm_weight"].float()).bfloat16()
    latent_up = normed @ inp["latent_up_weight"].T
    return (latent_up.float() + shared.float()).bfloat16()


@torch.no_grad()
def run_mega_ll_moe_golden(inp: dict, *, quantized: bool = False) -> torch.Tensor:
    """Compute the BF16 reference, optionally emulating MXFP8 activations."""
    routed, shared = routed_and_shared(inp, quantized=quantized)
    if inp.get("tp_size", 1) > 1:
        routed, shared = routed.float(), shared.float()
        dist.all_reduce(routed, op=dist.ReduceOp.SUM)
        dist.all_reduce(shared, op=dist.ReduceOp.SUM)
        routed = routed.bfloat16()
    return tail(inp, routed, shared)
