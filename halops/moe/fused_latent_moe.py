# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Public fused latent MoE operator and preparation helpers."""

from __future__ import annotations

import torch

from dsl.moe.fused_latent_moe.packing import (
    pack_shared_act_sf_for_fused_latent_moe,
    quantize_mxfp8_for_fused_latent_moe,
    transform_shared_mxfp8_weight_for_fused_latent_moe,
    transform_shared_mxfp8_weights_for_fused_latent_moe,
    transform_shared_weight_for_fused_latent_moe,
    transform_weights_for_fused_latent_moe,
)
from dsl.moe.fused_latent_moe.workspace import (
    FusedLatentMoeSymmBuffer,
    get_symm_buffer_for_fused_latent_moe,
)

from ._fused_latent_moe_utils import _check_operands, _make_call_config

__all__ = [
    "FusedLatentMoeSymmBuffer",
    "fp8_fp4_fused_latent_moe",
    "get_symm_buffer_for_fused_latent_moe",
    "pack_shared_act_sf_for_fused_latent_moe",
    "quantize_mxfp8_for_fused_latent_moe",
    "transform_shared_mxfp8_weight_for_fused_latent_moe",
    "transform_shared_mxfp8_weights_for_fused_latent_moe",
    "transform_shared_weight_for_fused_latent_moe",
    "transform_weights_for_fused_latent_moe",
]


def fp8_fp4_fused_latent_moe(
    out,
    l1_weights,
    l2_weights,
    sym_buffer: FusedLatentMoeSymmBuffer,
    *,
    hidden_states,
    front_weight,
    router_bias,
    shared_l1_weights,
    shared_l2_weights,
    norm_weight,
    up_proj_weight,
    prefix_sum=None,
    norm_eps=1e-6,
    routed_scaling_factor=1.0,
    route_renormalize=True,
    valid_token_count=None,
    routed_expert_scale=None,
    fc1_quant=None,
    up_proj_weight_sf=None,
    shared_l1_quant=None,
    recipe=(1, 1, 32),
    activation: str = "situ",
    activation_clamp=None,
    activation_beta=4.0,
    activation_linear_beta=25.0,
    fast_math=True,
):
    """Run the routed and shared experts of a latent MoE layer on SM100.

    The routed branch projects the input to latent width, combines the top-k
    expert outputs, applies RMSNorm and projects back to model width. The
    final output adds the shared expert output and the optional residual.

    Shapes below use T for local token rows, D for model width, H for latent
    width, and I and J for the routed and shared intermediate widths. E is
    the total number of routed experts and L is the number on this rank.
    Use tensors on the workspace's current CUDA device. Dense operands are
    contiguous and 16-byte aligned. Each packed int32 scale word holds four
    UE8M0 scales for consecutive groups of 32 values along K.

    Args:
        out: Preallocated [T, D] bfloat16 output, written in place. Use
            storage disjoint from the inputs and workspace.
        l1_weights: Routed gate/up weights. Pass the first result of
            ``transform_weights_for_fused_latent_moe`` for logical W1
            [L, 2*I, H] (gate rows first) and W2 [L, H, I]. Each result
            pairs a tile-packed int8 FP4 payload with MN-major int32 scales.
        l2_weights: Routed down weights. Pass the second result of the same
            transform, corresponding to W2.
        sym_buffer: Workspace returned by ``get_symm_buffer_for_fused_latent_moe``
            for this process group, expert counts, top-k and layer widths.
            T must fit its per-rank capacity. Serialize calls and graph
            replays that share this workspace.
        hidden_states: [T, D] bfloat16 input token activations.
        front_weight: BF16 router and latent down-projection weights. Let
            G = E for ordinary routing or 2*E for split-feature routing.
            With BF16 down projection, concatenate the [G, D] gate rows and
            [H, D] projection rows in that order. With ``fc1_quant``, pass
            only the [G, D] gate matrix.
        router_bias: [E] float32 correction added to expert scores for top-k
            selection. The selected route weights use the unbiased scores.
        shared_l1_weights: Shared gate/up weights, logical shape [2*J, D].
            For BF16, pass the first result of
            ``transform_weights_for_fused_latent_moe(shared_w1, shared_w2)``.
            For MXFP8, pass the first (E4M3 payload, packed int32 scales)
            pair from ``transform_shared_mxfp8_weights_for_fused_latent_moe``
            and supply ``shared_l1_quant``.
        shared_l2_weights: Shared down weights, logical shape [D, J]. Pass
            the second result of the transform used for ``shared_l1_weights``.
        norm_weight: [H] bfloat16 RMSNorm gain for the combined routed output.
        up_proj_weight: [D, H] projection from latent to model width. Pass
            bfloat16 weights or float8_e4m3fn weights with ``up_proj_weight_sf``.
        prefix_sum: Optional [T, D] bfloat16 residual added to the final sum.
        norm_eps: Positive finite RMSNorm epsilon. Defaults to 1e-6.
        routed_scaling_factor: Positive finite multiplier applied to the
            combined routed output before RMSNorm. Defaults to 1.0.
        route_renormalize: If True (default), normalize each token's selected
            route weights by their sum when positive. False uses raw scores.
        valid_token_count: Optional one-element CUDA int32 tensor in [0, T].
            Only the first that many rows are live. None routes all T rows.
        routed_expert_scale: Optional [E] float32 multipliers indexed by
            expert ID, applied after optional route renormalization.
        fc1_quant: Optional MXFP8 latent down projection. Pass
            ``(weight, weight_sf, x, x_sf)`` with E4M3 payloads [H, D] and
            [T, D] and row-major int32 scales [H, D//128] and [T, D//128],
            respectively. Use ``quantize_mxfp8_for_fused_latent_moe`` on the
            BF16 weight and input to obtain the two pairs. G must be a
            multiple of 256. None uses the BF16 rows in ``front_weight``.
        up_proj_weight_sf: Optional [D, H//128] row-major packed int32 scales
            from quantizing the up projection. Pass None for BF16 weights.
        shared_l1_quant: For MXFP8 shared weights, pass ``(x_fp8, shared_sf)``.
            Quantize ``hidden_states`` to get the [T, D] E4M3 payload and
            row-major scales, then call ``pack_shared_act_sf_for_fused_latent_moe(
            x_sf, sym_buffer.num_max_tokens_per_rank, T)`` to get the padded,
            token-fastest int32 scales. Pass None for BF16 shared weights.
        recipe: Routed quantization recipe. Pass (1, 1, 32), the default.
        activation: Expert gate/up activation. Pass "situ", the default.
        activation_clamp: Optional nonnegative bound c applied before SiTU.
            Caps gate values at c and clips up values to [-c, c]. None
            disables clipping.
        activation_beta: Positive finite gate softcap b. The SiTU gate term
            is ``b * tanh(gate / b) * sigmoid(gate)``. Defaults to 4.0.
        activation_linear_beta: Positive finite up softcap b, giving
            ``b * tanh(up / b)``. None uses the up value directly.
            Defaults to 25.0.
        fast_math: Use approximate exponential, reciprocal and tanh in
            SiTU when True (default).

    Returns:
        None. Read the live token rows from ``out``.

    Example:
        With a workspace, transformed expert weights and BF16 projections:

        >>> out = torch.empty_like(hidden_states)
        >>> fp8_fp4_fused_latent_moe(
        ...     out, l1_weights, l2_weights, sym_buffer,
        ...     hidden_states=hidden_states,
        ...     front_weight=torch.cat((gate_weight, down_weight), dim=0),
        ...     router_bias=router_bias,
        ...     shared_l1_weights=shared_l1_weights,
        ...     shared_l2_weights=shared_l2_weights,
        ...     norm_weight=norm_weight, up_proj_weight=up_proj_weight,
        ... )
    """
    _check_operands(
        out,
        sym_buffer,
        l1_weights=l1_weights,
        l2_weights=l2_weights,
        shared_l1_weights=shared_l1_weights,
        shared_l2_weights=shared_l2_weights,
        shared_l1_quant=shared_l1_quant,
        hidden_states=hidden_states,
        front_weight=front_weight,
        router_bias=router_bias,
        norm_weight=norm_weight,
        up_proj_weight=up_proj_weight,
        prefix_sum=prefix_sum,
        valid_token_count=valid_token_count,
        routed_expert_scale=routed_expert_scale,
        fc1_quant=fc1_quant,
        up_proj_weight_sf=up_proj_weight_sf,
    )
    config = _make_call_config(
        sym_buffer,
        out.shape[0],
        shared_l1_quant is not None,
        recipe=recipe,
        activation=activation,
        activation_clamp=activation_clamp,
        activation_beta=activation_beta,
        activation_linear_beta=activation_linear_beta,
        routed_scaling_factor=routed_scaling_factor,
        norm_eps=norm_eps,
        fast_math=fast_math,
    )

    t = config.tokens
    if fc1_quant is not None:
        fc1_quant = tuple(fc1_quant)
    routed = sym_buffer.routed_latent[:t]
    shared = sym_buffer.shared_output[:t]
    shared_x = hidden_states if t else sym_buffer.shared_output[:1]
    if shared_l1_quant is not None and not t:
        placeholder = shared_x.view(torch.float8_e4m3fn)[:, : sym_buffer.shared_hidden]
        shared_l1_quant = (placeholder, shared_l1_quant[1])
    from dsl.moe.fused_latent_moe.launch import launch_fused_latent_moe

    launch_fused_latent_moe(
        config,
        routed,
        l1_weights,
        l2_weights,
        sym_buffer,
        shared_l1_weights,
        shared_l2_weights,
        shared_x=shared_x,
        shared_y=shared,
        routed_norm=norm_weight if t else None,
        projection=(up_proj_weight, prefix_sum, out, up_proj_weight_sf) if t else None,
        front=(
            (
                front_weight,
                router_bias,
                valid_token_count,
                bool(route_renormalize),
                routed_expert_scale,
                fc1_quant,
            )
            if t
            else None
        ),
        shared_quant=shared_l1_quant,
    )
