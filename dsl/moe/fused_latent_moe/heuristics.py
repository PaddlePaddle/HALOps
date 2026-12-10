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

"""fused latent MoE block, ring and role-local shared-memory sizing rules."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import ceil, erfc, log, sqrt
from struct import pack, unpack

from .layout import (
    CANDIDATE_BLOCK_M,
    ROUTED_BLOCK_M,
    RING_TOKEN_ALIGNMENT,
    COMBINE_WARPS,
    COMPUTE_ROLE,
    DISPATCH_ROLE,
    FINALIZE_ROLE,
    WORKER_ROLES,
    FINALIZE_THREADS,
    SharedStorageLayout,
    align,
    ceil_div,
    get_role_shared_layout,
)


SMEM_CAPACITY = 232448
BLOCK_N = 128
BLOCK_K = 128


def _f32(value):
    return unpack("f", pack("f", value))[0]


# ERNIE5 EP4 expert loads have a measured coefficient of variation of 0.43 to 0.53.
ROUTED_LOAD_CV = 0.45
# Express the cost of rereading an expert's weights in equivalent padded MMA rows.
BLOCK_COST_ROWS = 1000
# Estimates within this fraction keep the larger tile (fewer M-blocks if
# the skew is heavier than modeled).
BLOCK_COST_TIE = 0.01


def _expected_m_blocks(expected: float, block_m: int) -> float:
    """E[ceil(load / block_m)] per expert for a lognormal load of the given mean."""
    if expected <= 0:
        return 0.0
    var = log(1 + ROUTED_LOAD_CV * ROUTED_LOAD_CV)
    mean_log, scale = log(expected) - var / 2, sqrt(2 * var)
    blocks, k = 1.0, 1
    while True:
        spill = 0.5 * erfc((log(k * block_m) - mean_log) / scale)
        if spill < 1e-7:
            return blocks
        blocks += spill
        k += 1


def _select_routed_block_m(expected: float, block_m: int) -> int:
    """Balance repeated weight loads against padded MMA rows for tiles up to 128 rows."""
    if block_m > 128:
        return block_m
    candidates = [m for m in ROUTED_BLOCK_M if m <= 128]
    cost = {
        m: _expected_m_blocks(expected, m) * (BLOCK_COST_ROWS + m) for m in candidates
    }
    best = min(cost.values())
    return max(m for m in candidates if cost[m] <= best * (1 + BLOCK_COST_TIE))


def get_block_m_for_fused_latent_moe(
    num_ranks: int,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_tokens: int,
    num_topk: int,
    mma_type: str = "fp8xfp4",
    *,
    shared_mxfp8: bool = False,
) -> int:
    if (
        num_ranks <= 0
        or num_experts <= 0
        or num_experts % num_ranks
        or num_tokens < 0
        or num_tokens > num_max_tokens_per_rank
        or num_topk <= 0
        or num_topk > min(32, num_experts)
        or mma_type != "fp8xfp4"
    ):
        raise ValueError("invalid fused latent MoE block query")
    # Round every load-estimate operation to float32 for stable tile thresholds.
    expected = _f32(
        _f32(_f32(_f32(num_tokens) * _f32(num_ranks)) * _f32(num_topk))
        / _f32(num_experts)
    )
    covered = _f32(expected + _f32(sqrt(expected)))
    block_m = 16 if expected <= 10 else 32
    if expected > 24:
        # Allow two standard deviations of routing skew to avoid reloading an expert's
        # weights.
        covered = _f32(expected + _f32(2 * _f32(sqrt(expected))))
        num_blocks = ceil(_f32(covered / 240))
        if num_blocks == 1 and covered > 192 and num_experts // num_ranks < 14:
            num_blocks = 2
        for candidate in CANDIDATE_BLOCK_M:
            if candidate < 64:
                continue
            block_m = candidate
            if _f32(num_blocks * candidate) >= covered:
                break
        # Accept one extra weight pass if it saves at least a full tile of padded MMA work.
        legacy_rows = _f32(num_blocks * block_m)
        for candidate in (96, 128, 192):
            if candidate >= block_m:
                break
            candidate_blocks = ceil(_f32(covered / candidate))
            if candidate_blocks - num_blocks > 1:
                continue
            rows = _f32(candidate_blocks * candidate)
            if _f32(rows + candidate) <= legacy_rows:
                block_m = candidate
                break
    atom = CANDIDATE_BLOCK_M[0]
    if num_tokens > atom:
        shared_m = get_shared_block_m(block_m, num_tokens)
        # Use one ring when a common tile covers twice the expected routed load.
        covered_peak = 2 * covered
        peak = next(
            (m for m in CANDIDATE_BLOCK_M if m >= covered_peak), CANDIDATE_BLOCK_M[-1]
        )
        if shared_m > 4 * atom:
            # Keep the routed tile when the estimated skew would already fill the shared
            # tile.
            if covered_peak <= shared_m:
                block_m = max(block_m, shared_m // 2, peak)
        elif atom // 2 <= covered <= atom:
            # With roughly one routed atom per expert, the larger tile
            # also gives Dispatch room to widen its reservation traversal.
            block_m = max(block_m, min(2 * shared_m, 4 * atom))
        else:
            block_m = max(block_m, min(shared_m, max(2 * atom, peak)))
    block_m = max(ROUTED_BLOCK_M[0], block_m)
    if shared_mxfp8 and block_m == 240:
        # A 192-row tile keeps epilogue stores aligned with the 32-row UTCCP scale groups.
        return 192
    # Choose small tiles by expected weight passes and padding.
    return _select_routed_block_m(float(expected), block_m)


def get_shared_block_m(block_m: int, tokens: int) -> int:
    shared_tiles = (16, 32, 64, 96, 128)
    widest = shared_tiles[-1]
    # Group the rows into at most two adjacent shared M tiles for weight reuse.
    if block_m <= widest and ceil_div(tokens, widest) <= 2:
        return next((m for m in shared_tiles if m >= tokens), widest)
    return block_m


def num_l1_warmup_waves(
    total_m_blocks: int, num_clusters: int, l1_n_clusters: int, l2_n_clusters: int
) -> int:
    first_l2_m = ceil_div(num_clusters, l2_n_clusters)
    first_l2_waves = ceil_div(first_l2_m * l1_n_clusters, num_clusters)
    diff = max(0, l1_n_clusters - l2_n_clusters)
    interleave = ceil_div(l1_n_clusters + (total_m_blocks - 1) * diff, num_clusters) + 1
    return max(first_l2_waves, interleave)


def num_max_live_pool_blocks(
    total_m_blocks: int, num_sms: int, hidden: int, intermediate: int
) -> int:
    if num_sms < 2 or num_sms % 2 or hidden % 256 or intermediate * 2 % 256:
        raise ValueError("invalid fused latent MoE cluster/ring geometry")
    clusters = num_sms // 2
    l1_n = intermediate * 2 // 256
    l2_n = hidden // 256
    l1_waves = ceil_div(total_m_blocks * l1_n, clusters)
    warmup = min(num_l1_warmup_waves(total_m_blocks, clusters, l1_n, l2_n), l1_waves)
    live_after_warmup = ceil_div(min(warmup * clusters, total_m_blocks * l1_n), l1_n)
    frontier = ceil_div(total_m_blocks * (l2_n - l1_n), l2_n) if l2_n > l1_n else 0
    wave_margin = ceil_div(clusters, min(l1_n, l2_n))
    return min(total_m_blocks, live_after_warmup + frontier + wave_margin)


def get_ring_tokens(
    num_ranks: int,
    num_experts: int,
    capacity: int,
    topk: int,
    hidden: int,
    intermediate: int,
    num_sms: int,
) -> tuple[int, int]:
    local_experts = num_experts // num_ranks
    max_routed = capacity * num_ranks * min(topk, local_experts)
    if num_sms < 2:
        raise ValueError("ring sizing requires at least one two-SM cluster")
    # A workspace serves multiple Green partitions. Wave rounding makes the
    # live-block count nonmonotonic in the number of two-SM compute clusters.
    compute_partitions = range(2, num_sms + 1, 2)
    largest = 0
    for bm in CANDIDATE_BLOCK_M:
        pool_blocks = ceil_div(max_routed, bm) + local_experts
        live_blocks = max(
            num_max_live_pool_blocks(pool_blocks, compute_sms, hidden, intermediate)
            for compute_sms in compute_partitions
        )
        largest = max(largest, live_blocks * bm)
    ring_tokens = align(largest, RING_TOKEN_ALIGNMENT)
    sf_tokens = max((ring_tokens // bm) * align(bm, 128) for bm in ROUTED_BLOCK_M)
    return ring_tokens, sf_tokens


@dataclass(frozen=True)
class RoleConfig:
    role: int
    block_m: int
    block_n: int
    block_k: int
    store_m_l1: int
    store_m_l2: int
    dispatch_threads: int
    threads: int
    num_stages: int
    dynamic_smem: int
    load_m: int
    sf_block_m: int
    swizzle_acts: int
    swizzle_weights: int
    swizzle_output: int
    routing_warps: int
    pull_bytes: int
    shared_layout: SharedStorageLayout
    pull_depth: int = 1


def _compact_dual_ring(
    shared_m: int,
    routed_m: int,
    num_experts: int,
    pull_bytes: int,
    shared_depth: int,
    routed_depth: int,
    epilogue_geometry: dict[str, int],
    omit_shared_sf: bool = True,
) -> tuple[int, SharedStorageLayout]:
    # Preserve both initial depths, prioritizing additional shared stages.
    for shared_stages in range(32 - routed_depth, shared_depth - 1, -1):
        for routed_stages in range(32 - shared_stages, routed_depth - 1, -1):
            layout = get_role_shared_layout(
                COMPUTE_ROLE,
                shared_m,
                num_experts,
                pull_bytes,
                shared_stages,
                routed_ring=(routed_m, routed_stages),
                omit_shared_sf=omit_shared_sf,
                **epilogue_geometry,
            )
            if layout.field_end <= SMEM_CAPACITY:
                return shared_stages, layout
    raise ValueError("compacted dual rings cannot fit their initial depths")


# Tokens each dispatch warp keeps in flight on the single-chunk pull path.
DISPATCH_PULL_DEPTH = 8


@lru_cache(maxsize=256)
def get_role_config(
    role: int,
    block_m: int,
    num_experts: int,
    hidden: int,
    *,
    local_experts: int,
    routed_block_m: int | None = None,
    route_entries: int = 0,
    shared_mxfp8: bool = False,
) -> RoleConfig:
    if role not in WORKER_ROLES or block_m not in CANDIDATE_BLOCK_M:
        raise ValueError("invalid fused latent MoE role/block M")
    pull_bytes = hidden
    while pull_bytes > 8192:
        if pull_bytes % 2:
            raise ValueError("raw-address pull must divide hidden bytes")
        pull_bytes //= 2
    store1 = (
        8 if block_m == 48 else 16 if block_m <= 96 else 32 if block_m <= 192 else 24
    )
    store2 = 8 if block_m == 240 else store1
    # Large local expert tables need 96 registers per dispatch thread.
    # Keep that path within the per-SM register budget.
    routing_warps = (24 if local_experts <= 64 else 12) if block_m >= 96 else 8
    if role == DISPATCH_ROLE and 64 <= block_m < 96 and route_entries >= 16 * 32:
        # Widen only if one CTA can afford its TMA pull rows.
        expanded_layout = get_role_shared_layout(
            role,
            block_m,
            num_experts,
            pull_bytes,
            2,
            store_m_l1=store1,
            store_m_l2=store2,
            dispatch_warps=16,
            block_n=BLOCK_N,
            block_k=BLOCK_K,
            sf_block_m=align(block_m, 128),
        )
        # Registers never limit it: 16 warps x 32 lanes x 48 or 96 registers
        # (fewer or more than 64 local experts) stays below the 64K budget.
        if expanded_layout.field_end <= SMEM_CAPACITY:
            routing_warps = 16
    dispatch_threads = routing_warps * 32 if role == DISPATCH_ROLE else 128
    dispatch_warps = dispatch_threads // 32
    smem_cd = align(max(2 * store1 * 128 * 2, 2 * store2 * 128 * 2), 1024)
    smem_amax = store1 * 8 * 4
    stage = block_m // 2 * 128 + 128 * 128 + align(block_m, 128) * 4 + 128 * 4 + 16
    # The launch budget uses four base dispatch warps. The actual Dispatch
    # layout below uses the selected warp count and two stages.
    budget_dispatch = (
        1024
        if role == COMPUTE_ROLE
        else align(num_experts * 4, 1024) + align(4 * pull_bytes, 1024)
    )
    budget_barriers = (4 + 4 + 4) * 8
    budget_fixed = budget_dispatch + smem_cd + smem_amax + budget_barriers + 2 * 32 + 4
    budget_stages = (SMEM_CAPACITY - budget_fixed) // stage
    if budget_stages < 2:
        raise ValueError("insufficient shared memory for two TMA stages")
    dynamic_smem = budget_fixed + budget_stages * stage
    stages = 2 if role == DISPATCH_ROLE else budget_stages
    # Actual SharedStorage uses the widened dispatch pull region. Keep its byte
    # count distinct from the launch allocation retained by the reference.
    actual_dispatch = (
        1024
        if role == COMPUTE_ROLE
        else align(num_experts * 4, 1024) + align(dispatch_warps * pull_bytes, 1024)
    )
    actual_barriers = (dispatch_warps + 4 + 4) * 8
    fixed = actual_dispatch + smem_cd + smem_amax + actual_barriers + 2 * 32 + 4
    if role != DISPATCH_ROLE and fixed + stages * stage > dynamic_smem:
        raise ValueError("role shared-storage footprint exceeds launch allocation")
    threads = (
        dispatch_threads
        if role == DISPATCH_ROLE
        else FINALIZE_THREADS if role == FINALIZE_ROLE else 384
    )
    layout_geometry = dict(
        store_m_l1=store1,
        store_m_l2=store2,
        dispatch_warps=dispatch_warps,
        block_n=BLOCK_N,
        block_k=BLOCK_K,
        sf_block_m=align(block_m, 128),
    )
    shared_layout = get_role_shared_layout(
        role, block_m, num_experts, pull_bytes, stages, **layout_geometry
    )
    if routed_block_m is not None:
        if not (
            role == COMPUTE_ROLE
            and 16 <= routed_block_m < block_m <= 128
            and routed_block_m in CANDIDATE_BLOCK_M
        ):
            raise ValueError("invalid fused compute routed/shared M widths")
        for routed_stages in range(32 - stages, stages, -1):
            candidate = get_role_shared_layout(
                role,
                block_m,
                num_experts,
                pull_bytes,
                stages,
                routed_ring=(routed_block_m, routed_stages),
                **layout_geometry,
            )
            if candidate.field_end <= SMEM_CAPACITY:
                shared_layout = candidate
                dynamic_smem = candidate.field_end
                break
        if shared_layout.routed_payload is not None:
            epilogue = get_role_config(
                role, routed_block_m, num_experts, hidden, local_experts=local_experts
            )
            stages, shared_layout = _compact_dual_ring(
                block_m,
                routed_block_m,
                num_experts,
                pull_bytes,
                stages,
                shared_layout.routed_payload.stages,
                dict(
                    layout_geometry,
                    store_m_l1=epilogue.store_m_l1,
                    store_m_l2=epilogue.store_m_l2,
                ),
                omit_shared_sf=not shared_mxfp8,
            )
            dynamic_smem = shared_layout.field_end
    pull_depth = 1
    if role == DISPATCH_ROLE and pull_bytes == hidden and (hidden // 128) % 4 == 0:
        # A single-chunk pull can also bulk-copy its packed scales, so each
        # warp keeps several tokens in flight when shared memory allows.
        for depth in range(DISPATCH_PULL_DEPTH, 1, -1):
            candidate = get_role_shared_layout(
                role,
                block_m,
                num_experts,
                pull_bytes,
                stages,
                pull_depth=depth,
                pull_extra_bytes=hidden // 32,
                **layout_geometry,
            )
            if candidate.field_end <= SMEM_CAPACITY:
                shared_layout, pull_depth = candidate, depth
                break
    if role == DISPATCH_ROLE:
        # The dispatch layout has no MMA planes; use its actual footprint.
        dynamic_smem = shared_layout.field_end
        if dynamic_smem > SMEM_CAPACITY:
            raise ValueError("dispatch pull region exceeds shared memory")
    if shared_layout.field_end > dynamic_smem:
        raise ValueError("role shared storage exceeds its launch allocation")
    return RoleConfig(
        role,
        block_m,
        BLOCK_N,
        BLOCK_K,
        store1,
        store2,
        dispatch_threads,
        threads,
        stages,
        dynamic_smem,
        block_m // 2,
        align(block_m, 128),
        128,
        128,
        64,
        routing_warps,
        pull_bytes,
        shared_layout,
        pull_depth,
    )


def get_combine_geometry(hidden: int) -> tuple[int, int, int]:
    """Split the row into aligned warp chunks for register-resident reduction."""
    if hidden <= 0 or hidden % 256:
        raise ValueError("finalize requires whole 256-column vector groups")
    # Limit each lane to two 256-column groups when the row width allows it.
    groups = hidden // 256
    candidates = [
        chunks for chunks in range(1, COMBINE_WARPS + 1) if groups % chunks == 0
    ]
    # Then use as many warps as divide the row: per-row latency is the
    # dependent TopK load chain of each lane.
    chunks = min(candidates, key=lambda c: (max(0, groups // c - 2), -c))
    vectors_per_lane = groups // chunks
    return chunks, vectors_per_lane * 512, vectors_per_lane
