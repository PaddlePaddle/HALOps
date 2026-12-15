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

import argparse
import os
import time
import torch
import torch.distributed as dist
import triton
import triton.language as tl
from flashinfer import rmsnorm

from halops.moe import fused_latent_moe
import deep_gemm
from deep_gemm.utils import per_token_cast_to_fp4, per_token_cast_to_fp8
from deep_gemm.utils.math import cast_back_from_fp8
from deep_gemm.utils.dist import dist_print, init_dist
from deep_gemm.testing import calc_diff

# SGLang's CUDA per-token-group quant, migrated into benchmark/fused_latent_moe/sglang_quant (see its README)
from sglang_quant import per_token_group_quant


def cast_to_mxfp8(x: torch.Tensor):
    # E4M3 payload with per-32 UE8M0 scales, packed 4 per int32 (the layout fused latent MoE expects)
    return per_token_cast_to_fp8(x, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)


# Adapted from SGLang's _eb5_router_topk_kernel. Each warp routes one ERNIE5 token.
@triton.jit
def _router_topk_kernel(
    logits,
    bias,
    expert_scale,
    topk_weights,
    topk_idx,
    num_experts: tl.constexpr,
    num_topk: tl.constexpr,
    expert_block: tl.constexpr,
    topk_block: tl.constexpr,
):
    row = tl.program_id(0)
    offs_e = tl.arange(0, expert_block)
    mask_e = offs_e < num_experts
    offs_k = tl.arange(0, topk_block)
    mask_k = offs_k < num_topk
    b = tl.load(bias + offs_e, mask=mask_e, other=0.0)
    tl.extra.cuda.gdc_wait()
    base = logits + row * num_experts * 2
    x0 = tl.load(base + offs_e, mask=mask_e, other=-float("inf"))
    x1 = tl.load(base + num_experts + offs_e, mask=mask_e, other=-float("inf"))
    # The bias only affects the selection; the weight is the unbiased score
    cur = tl.where(mask_e, tl.sigmoid(x0) + tl.sigmoid(x1) + b, -float("inf"))
    ids = tl.zeros([topk_block], dtype=tl.int32)
    for k in tl.static_range(num_topk):
        win = tl.min(tl.where(cur == tl.max(cur, 0), offs_e, num_experts), 0)
        ids = tl.where(offs_k == k, win, ids)
        cur = tl.where(offs_e == win, -float("inf"), cur)
    # Re-read the winners' logits instead of reducing the scores per round
    ids = tl.where(mask_k, ids, 0)
    weights = tl.sigmoid(tl.load(base + ids, mask=mask_k, other=0.0)) + tl.sigmoid(
        tl.load(base + num_experts + ids, mask=mask_k, other=0.0)
    )
    weights = tl.where(mask_k, weights, 0.0)
    tl.extra.cuda.gdc_launch_dependents()
    total = tl.sum(weights, 0)
    weights = (
        weights
        / tl.where(total != 0.0, total, 1.0)
        * tl.load(expert_scale + ids, mask=mask_k, other=1.0)
    )
    tl.store(topk_weights + row * num_topk + offs_k, weights, mask=mask_k)
    tl.store(topk_idx + row * num_topk + offs_k, ids, mask=mask_k)


# Latent MXFP8 cast into the Mega MoE buffer, shared SiTU and the final add
@triton.jit
def _pre_dispatch_kernel(
    latent,
    ids,
    weights,
    x,
    x_sf,
    topk_idx,
    topk_weights,
    hidden: tl.constexpr,
    num_topk: tl.constexpr,
    sf_stride: tl.constexpr,
    num_groups: tl.constexpr,
    topk_block: tl.constexpr,
):
    row = tl.program_id(0)
    groups = tl.arange(0, num_groups)
    col = groups[:, None] * 32 + tl.arange(0, 32)[None, :]
    slot = tl.arange(0, topk_block)
    tl.extra.cuda.gdc_wait()
    val = tl.load(latent + row * hidden + col).to(tl.float32)
    exp = (
        (tl.maximum(tl.max(tl.abs(val), 1), 1e-10) * (1.0 / 448.0)).to(
            tl.uint32, bitcast=True
        )
        + 0x7FFFFF
    ) >> 23
    inv = ((254 - exp) << 23).to(tl.float32, bitcast=True)
    tl.store(
        x + row * hidden + col,
        (val * inv[:, None]).to(tl.float8e4nv).to(tl.uint8, bitcast=True),
    )
    tl.store(x_sf + row * sf_stride + groups, exp.to(tl.uint8))
    tl.store(
        topk_idx + row * num_topk + slot,
        tl.load(ids + row * num_topk + slot, slot < num_topk),
        slot < num_topk,
    )
    tl.store(
        topk_weights + row * num_topk + slot,
        tl.load(weights + row * num_topk + slot, slot < num_topk),
        slot < num_topk,
    )
    tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _tanh(x):
    return tl.inline_asm_elementwise(
        "tanh.approx.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _situ_kernel(
    gate_up,
    out,
    num_elements,
    width: tl.constexpr,
    beta: tl.constexpr,
    linear_beta: tl.constexpr,
    block: tl.constexpr,
):
    idx = tl.program_id(0) * block + tl.arange(0, block)
    in_idx = idx + idx // width * width
    mask = idx < num_elements
    tl.extra.cuda.gdc_wait()
    gate = tl.load(gate_up + in_idx, mask).to(tl.float32)
    up = tl.load(gate_up + in_idx + width, mask).to(tl.float32)
    tl.extra.cuda.gdc_launch_dependents()
    gate = beta * _tanh(gate * (1.0 / beta)) / (1.0 + tl.exp(-gate))
    up = linear_beta * _tanh(up * (1.0 / linear_beta))
    tl.store(out + idx, gate * up, mask)


@triton.jit
def _add3_kernel(a, b, c, y, num_elements, block: tl.constexpr):
    # (a + b) is rounded to BF16 before adding c, as SGLang's Add3 does
    idx = tl.program_id(0) * block + tl.arange(0, block)
    mask = idx < num_elements
    tl.extra.cuda.gdc_wait()
    ab = (
        tl.load(a + idx, mask).to(tl.float32) + tl.load(b + idx, mask).to(tl.float32)
    ).to(tl.bfloat16)
    tl.store(
        y + idx,
        (ab.to(tl.float32) + tl.load(c + idx, mask).to(tl.float32)).to(tl.bfloat16),
        mask,
    )


# noinspection PyShadowingNames
def test(local_rank: int, num_local_ranks: int, args: argparse.Namespace):
    rank_idx, num_ranks, group = init_dist(local_rank, num_local_ranks)
    torch.manual_seed(rank_idx)

    # Settings
    num_experts, num_topk = args.num_experts, args.num_topk
    num_experts_per_rank = num_experts // num_ranks
    hidden, intermediate_hidden = args.hidden, args.intermediate_hidden
    shared_hidden, shared_intermediate_hidden = (
        args.shared_hidden,
        args.shared_intermediate_hidden,
    )
    beta, linear_beta = args.activation_beta, args.activation_linear_beta
    norm_eps = 1e-6

    # SGLang reserves 2 SMs for Mega MoE and enables PDL
    deep_gemm.set_num_sms(
        torch.cuda.get_device_properties(local_rank).multi_processor_count - 2
    )
    deep_gemm.set_pdl(True)

    # Allocate symmetric memory
    buffer = fused_latent_moe.get_symm_buffer_for_fused_latent_moe(
        group,
        num_experts,
        args.num_max_tokens_per_rank,
        num_topk,
        hidden,
        intermediate_hidden,
        num_shared_experts=1,
        shared_hidden=shared_hidden,
        shared_intermediate_hidden=shared_intermediate_hidden,
        split_feature_routing=True,
    )
    mega_buffer = deep_gemm.get_symm_buffer_for_mega_moe(
        group,
        num_experts,
        args.num_max_tokens_per_rank,
        num_topk,
        hidden,
        intermediate_hidden,
        mma_type="fp8xfp4",
    )

    # Routed experts: FP4 weights with per-32 UE8M0 scales
    def cast_weights_to_fp4(bf16_weights: torch.Tensor):
        num_groups, n, k = bf16_weights.shape
        w = torch.empty((num_groups, n, k // 2), dtype=torch.int8)
        w_sf = torch.empty((num_groups, n, k // 32), dtype=torch.float)
        for i in range(num_groups):
            w[i], w_sf[i] = per_token_cast_to_fp4(
                bf16_weights[i], use_ue8m0=True, gran_k=32
            )
        return w, deep_gemm.transform_sf_into_required_layout(
            w_sf, n, k, (1, 32), num_groups
        )

    l1_weights = cast_weights_to_fp4(
        torch.randn(
            (num_experts_per_rank, intermediate_hidden * 2, hidden),
            dtype=torch.bfloat16,
        )
        * 0.05
    )
    l2_weights = cast_weights_to_fp4(
        torch.randn(
            (num_experts_per_rank, hidden, intermediate_hidden), dtype=torch.bfloat16
        )
        * 0.05
    )
    fused_latent_moe_l1_weights, fused_latent_moe_l2_weights = (
        fused_latent_moe.transform_weights_for_fused_latent_moe(l1_weights, l2_weights)
    )
    mega_l1_weights, mega_l2_weights = deep_gemm.transform_weights_for_mega_moe(
        l1_weights, l2_weights, activation="situ", mma_type="fp8xfp4"
    )

    # Shared expert: BF16 by default, MXFP8 (E4M3 + per-32 UE8M0) with --shared-mxfp8
    shared_l1_weights = (
        torch.randn(
            (shared_intermediate_hidden * 2, shared_hidden), dtype=torch.bfloat16
        )
        * 0.05
    )
    shared_l2_weights = (
        torch.randn((shared_hidden, shared_intermediate_hidden), dtype=torch.bfloat16)
        * 0.05
    )
    if args.shared_mxfp8:

        def mxfp8_pair(w):
            payload, sf = per_token_cast_to_fp8(w, use_ue8m0=True, gran_k=32)
            sf_packed = deep_gemm.transform_sf_into_required_layout(
                sf, w.shape[0], w.shape[1], (1, 32)
            )
            return payload, sf_packed

        l1_q = mxfp8_pair(shared_l1_weights)
        l2_q = mxfp8_pair(shared_l2_weights)
        fused_latent_moe_shared_l1_weights, fused_latent_moe_shared_l2_weights = (
            fused_latent_moe.transform_shared_mxfp8_weights_for_fused_latent_moe(
                l1_q, l2_q
            )
        )
        # The single-weight form (one linear layer at a time) must match the pair form
        for (payload, sf), packed, gate_up in (
            (l1_q, fused_latent_moe_shared_l1_weights, True),
            (l2_q, fused_latent_moe_shared_l2_weights, False),
        ):
            single = (
                fused_latent_moe.transform_shared_mxfp8_weight_for_fused_latent_moe(
                    payload, sf, is_gate_up=gate_up
                )
            )
            assert torch.equal(single[0].view(torch.uint8), packed[0].view(torch.uint8))
            assert (
                torch.equal(single[1], packed[1])
                and single[1].stride() == packed[1].stride()
            )
        # SGLang runs the same quantized weights through DeepGEMM MXFP8 GEMMs; the
        # (payload, packed MN-major SF) pairs are already in DeepGEMM's layout
        dg_shared_l1_weights, dg_shared_l2_weights = l1_q, l2_q
    else:
        fused_latent_moe_shared_l1_weights, fused_latent_moe_shared_l2_weights = (
            fused_latent_moe.transform_weights_for_fused_latent_moe(
                shared_l1_weights, shared_l2_weights
            )
        )

    # Router (split feature: two gate halves) and per-expert scales
    gate_weight = (
        torch.randn((num_experts * 2, shared_hidden), dtype=torch.bfloat16)
        * shared_hidden**-0.5
    )
    router_bias = torch.randn(num_experts, dtype=torch.float) * 0.05
    expert_scale = 1 + 0.1 * torch.randn(num_experts, dtype=torch.float)

    # Latent projections in MXFP8: fc1 (down, shared_hidden -> hidden) and fc2 (up, hidden -> shared_hidden)
    # DeepGEMM gets the same values with its scales transformed once into the packed MN-major layout
    fc1_bf16 = (
        torch.randn((hidden, shared_hidden), dtype=torch.bfloat16) * shared_hidden**-0.5
    )
    fc1 = cast_to_mxfp8(fc1_bf16)
    fc2_bf16 = torch.randn((shared_hidden, hidden), dtype=torch.bfloat16) * hidden**-0.5
    fc2 = cast_to_mxfp8(fc2_bf16)
    mxfp8_recipe = (1, 32)

    def cast_to_deep_gemm_mxfp8(x: torch.Tensor):
        x_fp8, x_sf = per_token_cast_to_fp8(x, use_ue8m0=True, gran_k=32)
        return x_fp8, deep_gemm.transform_sf_into_required_layout(
            x_sf, x.size(0), x.size(1), mxfp8_recipe
        )

    if not args.sglang_service:
        dg_fc1, dg_fc2 = (
            cast_to_deep_gemm_mxfp8(
                cast_back_from_fp8(*w, gran_k=32, use_packed_ue8m0=True).to(
                    torch.bfloat16
                )
            )
            for w in (fc1, fc2)
        )
    norm_weight = (1 + 0.1 * torch.randn(hidden)).to(torch.bfloat16)

    def run_fused_latent_moe(x, x_fp8, x_sf, residual, y, valid=None):
        if args.sglang_service:
            x_fp8, x_sf, shared_sf = _quantize_activation(x, args.shared_mxfp8)
        elif args.shared_mxfp8:
            shared_sf = fused_latent_moe.pack_shared_act_sf_for_fused_latent_moe(
                x_sf, args.num_max_tokens_per_rank, x.size(0)
            )
        fused_latent_moe.fp8_fp4_fused_latent_moe(
            y,
            fused_latent_moe_l1_weights,
            fused_latent_moe_l2_weights,
            buffer,
            hidden_states=x,
            front_weight=gate_weight,
            router_bias=router_bias,
            routed_expert_scale=expert_scale,
            fc1_quant=(*fc1, x_fp8, x_sf),
            shared_l1_weights=fused_latent_moe_shared_l1_weights,
            shared_l2_weights=fused_latent_moe_shared_l2_weights,
            norm_weight=norm_weight,
            up_proj_weight=fc2[0],
            up_proj_weight_sf=fc2[1],
            norm_eps=norm_eps,
            prefix_sum=residual,
            routed_scaling_factor=args.routed_scaling_factor,
            activation_beta=beta,
            activation_linear_beta=linear_beta,
            valid_token_count=valid,
            shared_l1_quant=(x_fp8, shared_sf) if args.shared_mxfp8 else None,
        )
        return y

    # The SGLang baseline overlaps its shared expert with routing and the MXFP8 projections.
    side_stream = torch.cuda.Stream()

    def sglang_quant(t: torch.Tensor):
        # Pretranspose the scale buffer so SGLang writes UE8M0 bytes in DeepGEMM's packed
        # MN-major order.
        m, k = t.shape
        t_fp8 = torch.empty((m, k), dtype=torch.float8_e4m3fn)
        t_sf = torch.empty((k // 128, triton.cdiv(m, 4) * 4), dtype=torch.int32).T[:m]
        per_token_group_quant(t, t_fp8, t_sf, 32, scale_ue8m0=True, use_pdl=True)
        return t_fp8, t_sf

    def run_sglang(x, dg_x, residual, y):
        num_tokens = x.size(0)
        main_stream = torch.cuda.current_stream()

        # Shared expert. It depends only on x, so the side stream forks at the start and
        # overlaps the gate GEMM and the router
        side_stream.wait_stream(main_stream)
        with torch.cuda.stream(side_stream):
            mid = torch.empty(
                (num_tokens, shared_intermediate_hidden), dtype=torch.bfloat16
            )
            shared = torch.empty((num_tokens, shared_hidden), dtype=torch.bfloat16)
            if args.shared_mxfp8:
                # Reuses the previous layer's MXFP8 hidden states, as fused latent MoE does
                gate_up = torch.empty(
                    (num_tokens, shared_intermediate_hidden * 2), dtype=torch.bfloat16
                )
                deep_gemm.fp8_gemm_nt(
                    dg_x,
                    dg_shared_l1_weights,
                    gate_up,
                    recipe_a=mxfp8_recipe,
                    recipe_b=mxfp8_recipe,
                )
            else:
                gate_up = torch.mm(x, shared_l1_weights.T)
            _situ_kernel[(triton.cdiv(mid.numel(), 4096),)](
                gate_up,
                mid,
                mid.numel(),
                shared_intermediate_hidden,
                beta,
                linear_beta,
                4096,
                num_warps=8,
                launch_pdl=True,
            )
            if args.shared_mxfp8:
                deep_gemm.fp8_gemm_nt(
                    sglang_quant(mid),
                    dg_shared_l2_weights,
                    shared,
                    recipe_a=mxfp8_recipe,
                    recipe_b=mxfp8_recipe,
                )
            else:
                torch.mm(mid, shared_l2_weights.T, out=shared)

        # Router: one gate GEMM over both halves, then the fused scoring/TopK kernel
        logits = torch.mm(x, gate_weight.T, out_dtype=torch.float)
        topk_idx = torch.empty((num_tokens, num_topk), dtype=torch.int32)
        topk_weights = torch.empty((num_tokens, num_topk), dtype=torch.float)
        _router_topk_kernel[(num_tokens,)](
            logits,
            router_bias,
            expert_scale,
            topk_weights,
            topk_idx,
            num_experts,
            num_topk,
            triton.next_power_of_2(num_experts),
            triton.next_power_of_2(num_topk),
            num_warps=1,
            launch_pdl=True,
        )

        # fc1, then cast the latent and routes into the Mega MoE buffer
        latent = torch.empty((num_tokens, hidden), dtype=torch.bfloat16)
        deep_gemm.fp8_gemm_nt(
            dg_x, dg_fc1, latent, recipe_a=mxfp8_recipe, recipe_b=mxfp8_recipe
        )
        _pre_dispatch_kernel[(num_tokens,)](
            latent,
            topk_idx,
            topk_weights,
            mega_buffer.x.view(torch.uint8),
            mega_buffer.x_sf.view(torch.uint8),
            mega_buffer.topk_idx,
            mega_buffer.topk_weights,
            hidden,
            num_topk,
            mega_buffer.x_sf.stride(0) * mega_buffer.x_sf.element_size(),
            hidden // 32,
            triton.next_power_of_2(num_topk),
            num_warps=8,
            launch_pdl=True,
        )

        # Routed experts
        routed = torch.empty((num_tokens, hidden), dtype=torch.bfloat16)
        deep_gemm.fp8_fp4_mega_moe(
            routed,
            mega_l1_weights,
            mega_l2_weights,
            mega_buffer,
            recipe=(1, 1, 32),
            activation="situ",
        )
        if args.routed_scaling_factor != 1:
            routed.mul_(args.routed_scaling_factor)

        # RMSNorm and fc2
        normed = rmsnorm(routed, norm_weight, eps=norm_eps, enable_pdl=True)
        projected = torch.empty((num_tokens, shared_hidden), dtype=torch.bfloat16)
        deep_gemm.fp8_gemm_nt(
            sglang_quant(normed),
            dg_fc2,
            projected,
            recipe_a=mxfp8_recipe,
            recipe_b=mxfp8_recipe,
        )

        # Add the shared expert and the residual
        main_stream.wait_stream(side_stream)
        if residual is None:
            return torch.add(projected, shared, out=y)
        _add3_kernel[(triton.cdiv(y.numel(), 4096),)](
            projected,
            shared,
            residual,
            y,
            y.numel(),
            4096,
            num_warps=8,
            launch_pdl=True,
        )
        return y

    if args.sglang_service:
        from sglang.srt.internal.layers.moe.fused_latent_moe import _quantize_activation
        from sglang.kernels.ops.attention.dsv4.moe import mega_moe_pre_dispatch
        from sglang.kernels.ops.kimi_k3.activation import situ_and_mul
        from sglang.srt.internal.layers.moe.eb5_fused_topk import (
            fused_split_feature_topk,
        )
        from sglang.srt.layers.quantization.fp8_utils import (
            deepgemm_w8a8_block_fp8_linear_with_fallback,
            quant_weight_ue8m0,
            transform_scale_ue8m0,
        )

        def block_weight(w):
            payload, scale = quant_weight_ue8m0(w, [128, 128])
            return payload, transform_scale_ue8m0(scale, mn=w.size(0))

        def linear(x, weights):
            payload, scale = weights
            return deepgemm_w8a8_block_fp8_linear_with_fallback(
                x, payload, [128, 128], scale
            )

        block_fc1, block_fc2, block_gate_up, block_down = map(
            block_weight, (fc1_bf16, fc2_bf16, shared_l1_weights, shared_l2_weights)
        )
        # Only the distributed routed kernel reserves two SMs. Dense GEMMs
        # in the service use the full device.
        routed_sms = deep_gemm.get_num_sms()
        all_sms = torch.cuda.get_device_properties(local_rank).multi_processor_count
        deep_gemm.set_num_sms(all_sms)

        def service_mega(x, valid):
            main = torch.cuda.current_stream()
            side_stream.wait_stream(main)
            with torch.cuda.stream(side_stream):
                mid = linear(x, block_gate_up)
                act = torch.empty(
                    (x.size(0), shared_intermediate_hidden),
                    dtype=x.dtype,
                    device=x.device,
                )
                situ_and_mul(mid, act, beta, linear_beta)
                shared = linear(act, block_down)

            logits = torch.nn.functional.linear(x, gate_weight)
            scores, ids, _ = fused_split_feature_topk(
                logits, router_bias, num_topk, True, "sigmoid", expert_scale, valid
            )
            latent = linear(x, block_fc1)
            mega_moe_pre_dispatch(
                latent,
                ids,
                scores,
                mega_buffer.x,
                mega_buffer.x_sf,
                mega_buffer.topk_idx,
                mega_buffer.topk_weights,
            )
            routed = torch.empty_like(latent)
            deep_gemm.set_num_sms(routed_sms)
            try:
                deep_gemm.fp8_fp4_mega_moe(
                    routed,
                    mega_l1_weights,
                    mega_l2_weights,
                    mega_buffer,
                    recipe=(1, 1, 32),
                    activation="situ",
                    fast_math=True,
                )
            finally:
                deep_gemm.set_num_sms(all_sms)
            if args.routed_scaling_factor != 1:
                routed.mul_(args.routed_scaling_factor)
            projected = linear(
                rmsnorm(routed, norm_weight, eps=norm_eps, enable_pdl=True), block_fc2
            )
            main.wait_stream(side_stream)
            # Most target layers defer the shared add to the next mHC.
            return projected, shared

    dist_print("Config:", once_in_node=True)
    dist_print(
        f" > Tokens: {args.num_tokens}/{args.num_max_tokens_per_rank}",
        once_in_node=True,
    )
    dist_print(f" > Hidden: {shared_hidden} -> latent {hidden}", once_in_node=True)
    dist_print(
        f" > Intermediate: {intermediate_hidden} (shared {shared_intermediate_hidden})",
        once_in_node=True,
    )
    dist_print(f" > Experts: {num_topk}/{num_experts}", once_in_node=True)
    dist_print(
        f" > Buffer: {buffer.buffer.nbytes / 2 ** 30:.3f} GiB", once_in_node=True
    )
    dist_print(once_in_node=True)

    # Flush L2 after the barrier for each timing window and report the slowest rank's
    # median.
    l2_flush = torch.empty(int(256e6 // 4), dtype=torch.int)

    def bench_graph(
        fn, num_warmups: int = 5, num_tests: int = 30, inner_iters: int = 20
    ):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
        times = []
        for i in range(num_warmups + num_tests):
            dist.barrier()
            l2_flush.zero_()
            torch.cuda.synchronize()
            time.sleep(0.005)
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
            start.record()
            for _ in range(inner_iters):
                graph.replay()
            end.record()
            torch.cuda.synchronize()
            if i >= num_warmups:
                times.append(start.elapsed_time(end) / inner_iters / 1e3)
        del graph
        t = torch.tensor(sorted(times)[len(times) // 2], dtype=torch.double)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return t.item()

    # Optional: dump a torch profiler trace and a per-kernel table of a graph replay into
    # `args.profile`, one file per rank and path
    def profile_graph(fn, tag: str, num_tokens: int):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as prof:
            for _ in range(args.profile_iters):
                graph.replay()
            torch.cuda.synchronize()
        stem = os.path.join(args.profile, f"{tag}_t{num_tokens}_rank{rank_idx}")
        prof.export_chrome_trace(stem + ".json")
        with open(stem + ".txt", "w") as f:
            f.write(
                prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=80)
            )
        del graph

    for num_tokens in args.num_tokens:
        assert 0 < num_tokens <= args.num_max_tokens_per_rank
        x = torch.randn((num_tokens, shared_hidden), dtype=torch.bfloat16) * 0.5
        if args.sglang_service:
            y = torch.empty_like(x)
            live = args.valid_tokens or num_tokens
            valid = torch.tensor([live], dtype=torch.int32, device=x.device)

            def fused_forward():
                return run_fused_latent_moe(x, None, None, None, y, valid)

            def mega_forward():
                return service_mega(x, valid)

            actual = fused_forward()
            projected, shared = mega_forward()
            diff = calc_diff(actual[:live], (projected + shared)[:live])
            assert (
                diff < args.max_diff
            ), f"Rank {rank_idx}, {live}/{num_tokens} rows: diff {diff}"
        else:
            x_fp8, x_sf = cast_to_mxfp8(x)
            dg_x = cast_to_deep_gemm_mxfp8(x)
            residual = (torch.randn((num_tokens, shared_hidden)) * 0.125).to(
                torch.bfloat16
            )
            y = torch.empty((num_tokens, shared_hidden), dtype=torch.bfloat16)
            y_sglang = torch.empty_like(y)

            # Check correctness against SGLang, with and without the residual
            diff = 0
            for r in (None, residual):
                diff = max(
                    diff,
                    calc_diff(
                        run_fused_latent_moe(x, x_fp8, x_sf, r, y),
                        run_sglang(x, dg_x, r, y_sglang),
                    ),
                )
            if diff >= args.max_diff:
                with torch.no_grad():
                    err = (
                        run_fused_latent_moe(x, x_fp8, x_sf, residual, y).float()
                        - run_sglang(x, dg_x, residual, y_sglang).float()
                    ).abs()
                    row_err = err.amax(dim=1)
                    worst = torch.topk(
                        row_err, min(6, row_err.numel())
                    ).indices.tolist()
                    bands = [
                        round(float(row_err[i : i + 8].amax()), 5)
                        for i in range(0, row_err.numel() - 7, 8)
                    ]
                    print(
                        f"Rank {rank_idx}: worst rows {worst} "
                        f"errors {[round(float(row_err[i]), 5) for i in worst]}",
                        flush=True,
                    )
                    print(f"Rank {rank_idx}: per-8-row amax {bands}", flush=True)
            assert (
                diff < args.max_diff
            ), f"Rank {rank_idx}, {num_tokens} tokens: diff {diff}"

            def fused_forward():
                return run_fused_latent_moe(x, x_fp8, x_sf, residual, y)

            def mega_forward():
                return run_sglang(x, dg_x, residual, y_sglang)

        t_fused_latent_moe = bench_graph(fused_forward)
        t_sglang = bench_graph(mega_forward)
        diff = torch.tensor(diff, dtype=torch.double)
        dist.all_reduce(diff, op=dist.ReduceOp.MAX)
        dist_print(
            f" > {num_tokens:5} tokens | diff: {diff.item():.2e} | "
            f"fused_latent_moe {t_fused_latent_moe * 1e6:6.1f} us | SGLang {t_sglang * 1e6:6.1f} us | {t_sglang / t_fused_latent_moe:.2f}x",
            once_in_node=True,
        )

        # Profile after the benchmark so the gate timings above stay unperturbed by CUPTI
        if args.profile:
            dist.barrier()
            l2_flush.zero_()
            torch.cuda.synchronize()
            profile_graph(fused_forward, "fused_latent_moe", num_tokens)
            profile_graph(mega_forward, "sglang", num_tokens)
            dist_print(
                f" > {num_tokens:5} tokens | profile written to {args.profile}",
                once_in_node=True,
            )

    # Exit
    dist.barrier()
    buffer.destroy()
    mega_buffer.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Test fused latent MoE against SGLang Mega MoE with the ERNIE5 configuration"
    )
    parser.add_argument(
        "--num-processes", type=int, default=4, help="Number of processes to spawn"
    )
    parser.add_argument(
        "--num-max-tokens-per-rank",
        type=int,
        default=1024,
        help="Number of maximum tokens per rank",
    )
    parser.add_argument(
        "--num-tokens",
        type=lambda s: [int(t) for t in s.split(",")],
        default=[8, 32, 64, 100, 128, 256, 512, 1024],
        help="Comma-separated tokens per rank to test",
    )
    parser.add_argument("--hidden", type=int, default=2048, help="Latent hidden size")
    parser.add_argument(
        "--intermediate-hidden",
        type=int,
        default=2048,
        help="Routed expert intermediate size",
    )
    parser.add_argument(
        "--shared-hidden", type=int, default=4096, help="Model hidden size"
    )
    parser.add_argument(
        "--shared-intermediate-hidden",
        type=int,
        default=2048,
        help="Shared expert intermediate size",
    )
    parser.add_argument(
        "--num-experts", type=int, default=512, help="Number of experts"
    )
    parser.add_argument(
        "--num-topk", type=int, default=10, help="Number of expert selections"
    )
    parser.add_argument(
        "--activation-beta",
        type=float,
        default=4.0,
        help="SiTU gate beta (SGLang requires 4)",
    )
    parser.add_argument(
        "--activation-linear-beta",
        type=float,
        default=25.0,
        help="SiTU linear beta (SGLang requires 25)",
    )
    parser.add_argument(
        "--routed-scaling-factor",
        type=float,
        default=1.0,
        help="Routed output scale before RMSNorm",
    )
    # Mega MoE multiplies the route weight before quantizing the L2 input and fused latent MoE after,
    # which alone puts the two about 1.2e-4 apart
    parser.add_argument(
        "--max-diff",
        type=float,
        default=2e-4,
        help="Maximum calc_diff between fused latent MoE and SGLang",
    )
    # Optional profiling: with a directory, dump a chrome trace and a kernel table per rank
    # (one per token count, for both the fused latent MoE and the SGLang path); timings are unaffected
    parser.add_argument(
        "--shared-mxfp8",
        action="store_true",
        help="Run the shared expert as MXFP8 instead of BF16",
    )
    parser.add_argument(
        "--profile",
        default=None,
        metavar="DIR",
        help="Write torch profiler traces of graph replays into DIR",
    )
    parser.add_argument(
        "--profile-iters",
        type=int,
        default=10,
        help="Graph replays to profile per path",
    )
    parser.add_argument(
        "--sglang-service",
        action="store_true",
        help="Reproduce the EB5 MXFP8-shared decode comparison using the installed SGLang kernels",
    )
    parser.add_argument(
        "--valid-tokens", type=int, help="Live rows per rank in the service CUDA graph"
    )
    args = parser.parse_args()
    if args.valid_tokens is not None and (
        not args.sglang_service or not 0 < args.valid_tokens <= min(args.num_tokens)
    ):
        parser.error(
            "--valid-tokens requires --sglang-service and must fit every graph"
        )
    if args.sglang_service:
        args.shared_mxfp8 = True
        # This benchmark only needs JIT kernels for the requested shapes.
        os.environ.setdefault("SGLANG_JIT_DEEPGEMM_PRECOMPILE", "0")
        os.environ["SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK"] = str(
            args.num_max_tokens_per_rank
        )
        print(
            f'SGLang service path; valid rows per rank: {args.valid_tokens or "all"}',
            flush=True,
        )
    if args.shared_mxfp8 and args.max_diff == parser.get_default("max_diff"):
        # Small input differences can round shared activations to adjacent E4M3 values.
        args.max_diff = 3e-3

    if args.profile:
        os.makedirs(args.profile, exist_ok=True)

    torch.multiprocessing.spawn(
        test, args=(args.num_processes, args), nprocs=args.num_processes
    )
