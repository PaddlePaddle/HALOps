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

import pytest
import torch
import torch.distributed as dist

import halops
from halops.moe import fused_latent_moe
from dsl.moe.fused_latent_moe.heuristics import (
    get_block_m_for_fused_latent_moe,
    get_ring_tokens,
    num_max_live_pool_blocks,
)
from dsl.moe.fused_latent_moe.layout import ROUTED_BLOCK_M, align, ceil_div

# Smallest geometry the kernel accepts: hidden % 256 == 0, intermediate % 128 == 0 and
# the experts a multiple of 32 (K32 epilogue groups). One rank owns every expert.
NUM_EXPERTS = 32
NUM_TOPK = 2
HIDDEN = 256
INTERMEDIATE = 128
SHARED_HIDDEN = 256
SHARED_INTERMEDIATE = 128
NUM_TOKENS = 8
MAX_TOKENS_PER_RANK = 16
# Random FP4 payload bytes are always valid E2M1 pairs. UE8M0 scale bytes 110..119 stay
# far from the 0 and 255 (NaN) codes, so the output is finite for any payload.
SF_BYTE_RANGE = (110, 120)


@pytest.fixture
def single_rank_group():
    # The buffer only needs a group of size 1; gloo with an in-memory store avoids
    # NCCL and any launcher environment.
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    yield dist.group.WORLD
    dist.destroy_process_group()


def _packed_scales(experts, rows, k):
    """Random UE8M0 bytes, four K32 scales per int32, rows fastest (MN-major)."""
    low, high = SF_BYTE_RANGE
    sf = torch.randint(low, high, (experts, k // 128, rows, 4), dtype=torch.uint8)
    return sf.view(torch.int32).view(experts, k // 128, rows).transpose(-1, -2)


def _random_fp4_weights(experts, rows, k):
    payload = torch.randint(-128, 128, (experts, rows, k // 2), dtype=torch.int8)
    return payload, _packed_scales(experts, rows, k)


def test_fp8_fp4_fused_latent_moe_single_rank(single_rank_group):
    buffer = fused_latent_moe.get_symm_buffer_for_fused_latent_moe(
        single_rank_group,
        NUM_EXPERTS,
        MAX_TOKENS_PER_RANK,
        NUM_TOPK,
        HIDDEN,
        INTERMEDIATE,
        num_shared_experts=1,
        shared_hidden=SHARED_HIDDEN,
        shared_intermediate_hidden=SHARED_INTERMEDIATE,
    )
    try:
        l1_weights, l2_weights = (
            fused_latent_moe.transform_weights_for_fused_latent_moe(
                _random_fp4_weights(NUM_EXPERTS, 2 * INTERMEDIATE, HIDDEN),
                _random_fp4_weights(NUM_EXPERTS, HIDDEN, INTERMEDIATE),
            )
        )
        shared_l1_weights, shared_l2_weights = (
            fused_latent_moe.transform_weights_for_fused_latent_moe(
                torch.randn(
                    2 * SHARED_INTERMEDIATE, SHARED_HIDDEN, dtype=torch.bfloat16
                )
                * 0.05,
                torch.randn(SHARED_HIDDEN, SHARED_INTERMEDIATE, dtype=torch.bfloat16)
                * 0.05,
            )
        )
        # NaN-filled output: finiteness below also proves every live row was written.
        out = torch.full(
            (NUM_TOKENS, SHARED_HIDDEN), float("nan"), dtype=torch.bfloat16
        )
        fused_latent_moe.fp8_fp4_fused_latent_moe(
            out,
            l1_weights,
            l2_weights,
            buffer,
            hidden_states=torch.randn(NUM_TOKENS, SHARED_HIDDEN, dtype=torch.bfloat16),
            # BF16 gate rows followed by the BF16 latent down projection.
            front_weight=torch.randn(
                NUM_EXPERTS + HIDDEN, SHARED_HIDDEN, dtype=torch.bfloat16
            )
            * SHARED_HIDDEN**-0.5,
            router_bias=torch.randn(NUM_EXPERTS, dtype=torch.float32) * 0.05,
            shared_l1_weights=shared_l1_weights,
            shared_l2_weights=shared_l2_weights,
            norm_weight=torch.ones(HIDDEN, dtype=torch.bfloat16),
            up_proj_weight=torch.randn(SHARED_HIDDEN, HIDDEN, dtype=torch.bfloat16)
            * HIDDEN**-0.5,
        )
        torch.cuda.synchronize()
        assert torch.isfinite(out.float()).all()
        assert out.float().abs().amax() > 0
    finally:
        buffer.destroy()


def test_public_entry_point():
    assert halops.fp8_fp4_fused_latent_moe is fused_latent_moe.fp8_fp4_fused_latent_moe


@pytest.mark.parametrize("device_sms", [148, 149])
def test_ring_capacity_for_compute_partitions(device_sms):
    # EP4, 32 experts, top-10. At 448 tokens the BM240 path needs 82
    # live blocks on 136 compute SMs; sizing solely for 148 SMs gave 80.
    ranks, experts, capacity, topk = 4, 32, 896, 10
    local_experts = experts // ranks
    ring, sf_ring = get_ring_tokens(
        ranks, experts, capacity, topk, 2048, 2048, device_sms
    )
    for bm in ROUTED_BLOCK_M:
        pool = ceil_div(capacity * ranks * min(topk, local_experts), bm) + local_experts
        assert ring % bm == 0
        assert sf_ring >= (ring // bm) * align(bm, 128)
        for compute_sms in range(32, device_sms, 2):
            assert ring // bm >= num_max_live_pool_blocks(pool, compute_sms, 2048, 2048)


@pytest.mark.parametrize("rows", [1, 128, 129])
def test_shared_scale_layout(rows):
    scales = torch.arange(rows * 2, dtype=torch.int32).view(rows, 2)
    packed = fused_latent_moe.pack_shared_act_sf_for_fused_latent_moe(scales, 256, rows)
    assert packed.stride() == (1, 256)
    row = torch.arange(rows)
    indices = row // 128 * 128 + row % 32 * 4 + row % 128 // 32
    torch.testing.assert_close(packed[indices], scales)


def test_mxfp8_rejects_unaligned_width():
    with pytest.raises(ValueError, match="K % 128"):
        fused_latent_moe.quantize_mxfp8_for_fused_latent_moe(
            torch.ones((2, 96), dtype=torch.bfloat16)
        )


@pytest.mark.parametrize(
    ("experts", "topk", "tokens", "shared_mxfp8", "expected_bm"),
    [
        (512, 10, 0, True, 128),
        (512, 10, 32, True, 48),
        (512, 10, 64, True, 48),
        (512, 10, 96, True, 48),
        (512, 10, 128, True, 48),
        (512, 10, 160, True, 64),
        (512, 10, 192, True, 64),
        (512, 10, 256, True, 96),
        (512, 10, 320, True, 96),
        (512, 10, 384, True, 96),
        (512, 10, 512, True, 96),
        (512, 10, 768, True, 128),
        (512, 8, 160, True, 48),
        (512, 8, 192, True, 64),
        (512, 8, 256, True, 64),
        (512, 8, 320, True, 96),
        (512, 8, 384, True, 96),
        (512, 8, 512, True, 96),
        (32, 10, 512, False, 240),
        (32, 10, 512, True, 192),
    ],
)
def test_routed_block_m_heuristic(experts, topk, tokens, shared_mxfp8, expected_bm):
    bm = get_block_m_for_fused_latent_moe(
        4, experts, 1024, tokens, topk, shared_mxfp8=shared_mxfp8
    )
    assert bm == expected_bm
