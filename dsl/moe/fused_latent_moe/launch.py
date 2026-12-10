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

"""Compile per-role cubins and prepare TensorMaps for the fused latent MoE child graph."""

from __future__ import annotations

from collections import OrderedDict
import ctypes
from dataclasses import dataclass
import hashlib
from math import inf
import os
from pathlib import Path
import pickle
import re

from cutlass import Float32, Uint32
from cutlass.cute.runtime import from_dlpack
import torch
from cuda.bindings import driver as cu

from .kernels.fused_latent_moe import (
    MXFP8_SF_BATCH,
    FusedLatentMoeProjectionReduceKernel,
    FusedLatentMoeFrontKernel,
    FusedLatentMoeRoleKernel,
    FusedLatentMoeRouterKernel,
)
from .layout import (
    COMBINE_WARPS,
    COMPUTE_ROLE,
    DISPATCH_ROLE,
    FINALIZE_ROLE,
    WORKER_ROLES,
    FRONT_ROLE,
    ROUTER_ROLE,
    ASSIST_WORKER_ROLES,
    ROUTED_ASSIST_ROLE,
    VALID_ROLE_ORDERS,
    PROJECTION_REDUCE_ROLE,
    CANDIDATE_BLOCK_M,
    MAX_EXPERTS,
    MAX_EXPERTS_PER_RANK,
    MAX_RANKS,
    PROJECTION_CHANNELS_PER_CTA,
    PROJECTION_K_TILE,
    PROJECTION_ROW_TILES,
    align,
    ceil_div,
)
from .runtime import ChildGraph, KernelArgs, RoleBinary, capture_info, get_context
from .compiler import (
    COMPILE_LOCK,
    PTXAS_OPTIONS,
    CompilerIdentity,
    assemble_ptx,
    compile_kernel,
    compiler_identity,
    device_compile_target,
)
from .heuristics import (
    SMEM_CAPACITY,
    get_combine_geometry,
    get_role_config,
    get_shared_block_m,
    num_max_live_pool_blocks,
)
from .tma import (
    TmaDescriptorSpec,
    make_tma_2d_desc,
    make_tma_sf_desc,
)


TMA_MAP_COUNT = 18
# CuTe emits the first TensorMap, workspace pointer and clamp before maps 1..17.
_COMPUTE_MAP_ORDINALS = (4, *range(7, TMA_MAP_COUNT + 6))


@dataclass(frozen=True)
class FusedLatentMoeTmaPlan:
    """Fixed eighteen-map ABI for routed FP8/FP4 and independent BF16 shared."""

    l1_acts: TmaDescriptorSpec
    l1_acts_sf: TmaDescriptorSpec
    l1_weights: TmaDescriptorSpec
    l1_weights_sf: TmaDescriptorSpec
    l1_output: TmaDescriptorSpec
    l2_acts: TmaDescriptorSpec
    l2_acts_sf: TmaDescriptorSpec
    l2_weights: TmaDescriptorSpec
    l2_weights_sf: TmaDescriptorSpec
    shared_l1_acts: TmaDescriptorSpec
    shared_l1_acts_sf: TmaDescriptorSpec
    shared_l1_weights: TmaDescriptorSpec
    shared_l1_weights_sf: TmaDescriptorSpec
    shared_l1_output: TmaDescriptorSpec
    shared_l2_acts: TmaDescriptorSpec
    shared_l2_acts_sf: TmaDescriptorSpec
    shared_l2_weights: TmaDescriptorSpec
    shared_l2_weights_sf: TmaDescriptorSpec

    def ordered(self) -> tuple[TmaDescriptorSpec, ...]:
        return tuple(getattr(self, name) for name in self.__dataclass_fields__)


def _fused_latent_moe_weight_map(tensor, block_k, load_n, swizzle, *, shared=False):
    experts = 1 if shared else tensor.shape[0]

    # Collapse the adjacent N-slice and K-tile axes into one map dimension.
    # Both CTAs still load their own 128-row box from the same 256-row slice.
    slices, kb, rows, segment = tensor.shape[-4:]
    element_bytes = tensor.element_size()
    row_bytes = segment * element_bytes
    tile_bytes = rows * row_bytes
    return TmaDescriptorSpec(
        tensor.data_ptr(),
        tensor.dtype,
        (block_k, rows, slices * kb, experts),
        (row_bytes, tile_bytes, slices * kb * tile_bytes),
        (swizzle // element_bytes if swizzle else block_k, load_n, 1, 1),
        swizzle,
    )


def build_fused_latent_moe_tma_plan(
    config,
    sym_buffer,
    l1_weights,
    l2_weights,
    shared_l1_weights,
    shared_l2_weights,
    *,
    shared_x,
    shared_block_m: int,
    shared_quant=None,
) -> FusedLatentMoeTmaPlan:
    """Describe tile-repacked weights and their original scales. Bind live tensor
    addresses at launch."""
    bk, bn = config.block_k, config.block_n
    h, i = sym_buffer.hidden, sym_buffer.intermediate_hidden
    sf_m = config.sf_block_m
    ring, sf_ring = sym_buffer.layout.ring_tokens, sym_buffer.layout.sf_ring_tokens
    shared_i = sym_buffer.shared_intermediate_hidden
    shared_h = sym_buffer.shared_hidden

    def acts(t, inner, outer, block_inner, block_outer, swizzle):
        return make_tma_2d_desc(
            t, inner, outer, block_inner, block_outer, t.stride(-2), swizzle
        )

    def scales(t, mn, k, block_mn, gran, groups):
        return make_tma_sf_desc(
            t,
            mn,
            k,
            block_mn,
            gran,
            groups,
            (bk + gran * 4 - 1) // (gran * 4),
            t.stride(-1),
        )

    routed = (
        acts(sym_buffer.l1_acts, h, ring, bk, config.load_m, config.swizzle_acts),
        scales(sym_buffer.l1_acts_sf, sf_ring, h, sf_m, 32, 1),
        _fused_latent_moe_weight_map(l1_weights[0], bk, bn, config.swizzle_weights),
        scales(
            l1_weights[1],
            2 * i,
            h,
            bn,
            32,
            sym_buffer.num_experts // sym_buffer.group.size(),
        ),
        acts(
            sym_buffer.l2_acts,
            i,
            ring,
            bn // 2,
            config.store_m_l1,
            config.swizzle_output,
        ),
        acts(sym_buffer.l2_acts, i, ring, bk, config.load_m, config.swizzle_acts),
        scales(sym_buffer.l2_acts_sf, sf_ring, i, sf_m, 32, 1),
        _fused_latent_moe_weight_map(l2_weights[0], bk, bn, config.swizzle_weights),
        scales(
            l2_weights[1],
            h,
            i,
            bn,
            32,
            sym_buffer.num_experts // sym_buffer.group.size(),
        ),
    )
    shared_load_m = shared_block_m // 2
    capacity = sym_buffer.num_max_tokens_per_rank
    if shared_quant is None:
        shared = (
            acts(shared_x, shared_h, shared_x.shape[0], 64, shared_load_m, 128),
            routed[1],
            _fused_latent_moe_weight_map(
                shared_l1_weights, 64, bn, swizzle=config.swizzle_weights, shared=True
            ),
            routed[3],
            acts(
                sym_buffer.shared_l2_acts,
                shared_i,
                capacity,
                64,
                config.store_m_l1,
                128,
            ),
            acts(sym_buffer.shared_l2_acts, shared_i, capacity, 64, shared_load_m, 128),
            routed[6],
            _fused_latent_moe_weight_map(
                shared_l2_weights, 64, bn, swizzle=config.swizzle_weights, shared=True
            ),
            routed[8],
        )
    else:
        # MXFP8 uses one scale per 32 values. The caller supplies activation scales, and
        # shared L1 writes output scales to the workspace.
        shared = (
            acts(
                shared_quant[0],
                shared_h,
                shared_quant[0].shape[0],
                128,
                shared_load_m,
                config.swizzle_acts,
            ),
            scales(shared_quant[1], shared_quant[1].shape[0], shared_h, sf_m, 32, 1),
            _fused_latent_moe_weight_map(
                shared_l1_weights[0],
                128,
                bn,
                swizzle=config.swizzle_weights,
                shared=True,
            ),
            scales(shared_l1_weights[1], 2 * shared_i, shared_h, bn, 32, 1),
            acts(
                sym_buffer.shared_l2_acts_fp8,
                shared_i,
                capacity,
                64,
                config.store_m_l1,
                config.swizzle_output,
            ),
            acts(
                sym_buffer.shared_l2_acts_fp8,
                shared_i,
                capacity,
                128,
                shared_load_m,
                config.swizzle_acts,
            ),
            scales(sym_buffer.shared_l2_acts_sf, sf_ring, shared_i, sf_m, 32, 1),
            _fused_latent_moe_weight_map(
                shared_l2_weights[0],
                128,
                bn,
                swizzle=config.swizzle_weights,
                shared=True,
            ),
            scales(shared_l2_weights[1], shared_h, shared_i, bn, 32, 1),
        )
    return FusedLatentMoeTmaPlan(*routed, *shared)


# Large latent batches benefit from more dispatch SMs because routed compute waits on token
# pulls.
LARGE_BATCH_DISPATCH_TOKENS = 896
LARGE_BATCH_DISPATCH_SMS = 16


def _select_dispatch_sms(tokens: int, sym_buffer) -> int:
    """Size the dispatch grid for the local batch. Per-source readiness lets small rank
    groups choose independently."""
    if (
        sym_buffer.group.size() <= 8
        and tokens >= LARGE_BATCH_DISPATCH_TOKENS
        and sym_buffer.hidden <= 2048
    ):
        return LARGE_BATCH_DISPATCH_SMS
    return sym_buffer._requested_dispatch_sms


ROUTE_PUSH_MIN_TOKENS = 512
# MXFP8 projections from this batch use the smallest one-wave row tile.
# Below it (8/32 tokens) the packed tiles are measured no slower.
SPREAD_PROJECTION_MIN_TOKENS = 65


def _routed_weight_linger(config, num_topk: int) -> bool:
    """Keep weights cached when an average expert would span at least two M-blocks."""
    tokens_per_expert = ceil_div(config.tokens * num_topk, config.local_experts)
    return tokens_per_expert >= 2 * config.block_m


_COMPILER_IDENTITY: dict[str, CompilerIdentity] = {}


def _compiler_identity(target: str) -> CompilerIdentity:
    """Cache the toolchain and source identity per process and target. Restart after
    editing the package."""
    identity = _COMPILER_IDENTITY.get(target)
    if identity is None:
        identity = compiler_identity(
            target,
            FusedLatentMoeRoleKernel.__call__,
            Path(__file__).resolve().parent,
            "fused_latent_moe_role",
        )
        _COMPILER_IDENTITY[target] = identity
    return identity


@dataclass
class _Entry:
    """Cache the binaries, argument buffers and child graph together. Eviction releases
    the graph."""

    binaries: tuple[RoleBinary, ...]
    arguments: tuple[KernelArgs, ...]
    workspace_ptr: int
    graph: ChildGraph | None = None


# One entry per (layer weights, token count, buffers); eager callers with many
# layers and token buckets raise the capacity with FUSED_LATENT_MOE_CACHE_CAPACITY.
_CACHE_CAPACITY = max(
    16, int(os.environ.get("FUSED_LATENT_MOE_CACHE_CAPACITY", "16") or 16)
)
_CACHE: OrderedDict[tuple, _Entry] = OrderedDict()
# Graphs evicted during stream capture; destroying one is prohibited until it ends.
_DEFERRED_GRAPHS: list[ChildGraph] = []
_BINARY_CACHE: dict[tuple, tuple[RoleBinary, ...]] = {}


def _disk_cache_path(key: tuple) -> Path | None:
    """Cache cubins on disk by source and toolchain identity. Keys containing
    process-local addresses are ineligible."""
    root = os.environ.get("FUSED_LATENT_MOE_BINARY_CACHE_DIR")
    if not root:
        return None
    text = repr(key)
    if re.search(r" at 0x[0-9a-f]+", text):
        return None
    digest = hashlib.sha256(text.encode()).hexdigest()
    return Path(root) / f"fused_latent_moe_{digest}.pkl"


def _load_disk_binaries(path: Path | None):
    if path is None or not path.is_file():
        return None
    try:
        with path.open("rb") as f:
            stored = pickle.load(f)
        binaries = tuple(RoleBinary(**item) for item in stored)
    except Exception:
        return None
    if tuple(item.role for item in binaries) not in VALID_ROLE_ORDERS:
        return None
    return binaries


def _store_disk_binaries(path: Path | None, binaries) -> None:
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        with tmp.open("wb") as f:
            pickle.dump(
                [
                    dict(
                        role=b.role,
                        cubin=b.cubin,
                        smem_bytes=b.smem_bytes,
                        threads=b.threads,
                        grid=b.grid,
                        cluster=b.cluster,
                        programmatic_dependencies=b.programmatic_dependencies,
                    )
                    for b in binaries
                ],
                f,
            )
        os.replace(tmp, path)
    except OSError:
        pass


def _get_or_compile_binaries(key: tuple, compile_roles) -> tuple[RoleBinary, ...]:
    """Publish a complete cubin set once per binary key."""
    with COMPILE_LOCK:
        binaries = _BINARY_CACHE.get(key)
        if binaries is None:
            path = _disk_cache_path(key)
            binaries = _load_disk_binaries(path)
            if binaries is None:
                binaries = tuple(compile_roles())
                if tuple(item.role for item in binaries) not in VALID_ROLE_ORDERS:
                    raise RuntimeError(
                        "fused latent MoE role compilation did not produce the required nodes"
                    )
                _store_disk_binaries(path, binaries)
            _BINARY_CACHE[key] = binaries
        return binaries


class _SymBufferValue(ctypes.Structure):
    """592-byte by-value symmetric peer-buffer launch argument."""

    _fields_ = (
        ("base", ctypes.c_int64),
        ("offsets", ctypes.c_int64 * 72),
        ("rank_idx", ctypes.c_uint32),
    )


def _sym_buffer_value(sym_buffer) -> _SymBufferValue:
    addresses = tuple(int(ptr) for ptr in sym_buffer.peer_addresses)
    rank = int(sym_buffer.rank_idx)
    if (
        not 1 <= len(addresses) <= 72
        or not 0 <= rank < len(addresses)
        or any(ptr <= 0 or ptr >= 1 << 64 or ptr % 16 for ptr in addresses)
    ):
        raise ValueError("invalid symmetric peer address set")
    base = int(sym_buffer.buffer.data_ptr())
    if addresses[rank] != base:
        raise ValueError("local symmetric buffer differs from rendezvous base")
    value = _SymBufferValue()
    value.base = base if base < 1 << 63 else base - (1 << 64)
    for i, address in enumerate(addresses):
        delta = address - base
        if not -(1 << 63) <= delta < (1 << 63):
            raise ValueError("symmetric peer offset exceeds signed int64")
        value.offsets[i] = delta
    value.rank_idx = rank
    if ctypes.sizeof(value) != 592 or (
        _SymBufferValue.base.offset,
        _SymBufferValue.offsets.offset,
        _SymBufferValue.rank_idx.offset,
    ) != (0, 8, 584):
        raise AssertionError("SymBuffer by-value ABI changed")
    return value


def _clean_cute_ptx(ptx: str) -> str:
    return ptx[:-1] if ptx.endswith("\x00") else ptx


def _rewrite_value_formal(
    ptx: str,
    ordinal: int,
    value_bytes: int,
    alignment: int,
    *,
    raw_param_address: bool = False,
) -> str:
    """Replace a CuTe pointer formal with a by-value TensorMap or SymBuffer and use its
    parameter-space address."""
    declaration = re.compile(
        r"(?m)^([ \t]*\.param[ \t]+\.align[ \t]+8[ \t]+\.b8[ \t]+)"
        rf"([A-Za-z0-9_.$]+_param_{ordinal})\[8\](,?)[ \t]*$"
    )
    matches = list(declaration.finditer(ptx))
    if len(matches) != 1:
        raise RuntimeError(f"CuTe value formal {ordinal} changed")
    name = matches[0].group(2)
    load = re.compile(
        r"(?m)^([ \t]*)ld\.param\.(?:u64|b64)[ \t]+(%rd[0-9]+),[ \t]*\["
        + re.escape(name)
        + r"\];[ \t]*$"
    )
    if len(load.findall(ptx)) != 1:
        raise RuntimeError(f"CuTe value formal {ordinal} pointer load changed")
    ptx = declaration.sub(
        lambda m: re.sub(r"\.align[ \t]+8\b", f".align {alignment}", m.group(1))
        + f"{name}[{value_bytes}]{m.group(3)}",
        ptx,
        count=1,
    )
    # Keep compute TensorMaps in parameter space across task selection. Peer accesses use a
    # generic address.
    address_op = "mov.b64" if raw_param_address else "cvta.param::entry.u64"
    return load.sub(
        lambda m: f"{m.group(1)}{address_op} {m.group(2)}, {name};", ptx, count=1
    )


def _convert_compute_map_uses(ptx: str) -> str:
    """Convert parameter-space TensorMap addresses before compute prefetches and W1 TMA
    stores."""
    register_decl = re.compile(
        r"(?m)^([ \t]*\.reg[ \t]+\.b64[ \t]+%rd<)([0-9]+)(>;[ \t]*)$"
    )
    declarations = register_decl.findall(ptx)
    if len(declarations) != 1:
        raise RuntimeError("compute 64-bit PTX register declaration changed")
    next_reg = int(declarations[0][1])
    prefetch = re.compile(
        r"(?m)^([ \t]*prefetch\.tensormap[ \t]+\[)(%rd[0-9]+)" r"(\];[ \t]*)$"
    )
    s2g = re.compile(
        r"(?m)^([ \t]*cp\.async\.bulk\.tensor\.2d\.global\.shared"
        r"[^\n]*?\[)(%rd[0-9]+)(,[ \t]*\{[^\n]+)$"
    )

    def converted_use(match: re.Match[str]) -> str:
        nonlocal next_reg
        prefix, raw_addr, suffix = match.groups()
        generic = f"%rd{next_reg}"
        next_reg += 1
        indent = re.match(r"[ \t]*", prefix).group(0)
        return (
            f"{indent}cvta.param.u64 {generic}, {raw_addr};\n"
            f"{prefix}{generic}{suffix}"
        )

    ptx = prefetch.sub(converted_use, ptx)
    ptx = s2g.sub(converted_use, ptx)
    return register_decl.sub(
        lambda m: m.group(1) + str(next_reg) + m.group(3), ptx, count=1
    )


def _device_compile_target(device: torch.device) -> str:
    major, minor = torch.cuda.get_device_capability(device)
    if (major, minor) not in ((10, 0), (10, 3)):
        raise NotImplementedError(
            "SM100 fused latent MoE requires compute capability 10.0 or 10.3"
        )
    return device_compile_target((major, minor))


def _entry_formals(ptx: str) -> list[str]:
    """The ``.param`` lines of the kernel entry signature."""
    start = re.search(
        r"(?m)^[ \t]*\.visible[ \t]+\.entry[ \t]+[A-Za-z0-9_.$]+\([ \t]*$", ptx
    ).end()
    end = start + re.search(r"(?m)^\)[ \t]*$", ptx[start:]).start()
    return [line for line in ptx[start:end].splitlines() if line.strip()]


def _order_compute_value_formals(ptx: str) -> str:
    """Match the launch ABI by moving the clamp and shared output pointer before the 18
    TensorMaps."""
    formals = _entry_formals(ptx)
    if len(formals) != TMA_MAP_COUNT + 6:
        raise RuntimeError(f"compute formal count changed: {len(formals)}")
    order = (0, 1, 2, 3, 6, 5, *_COMPUTE_MAP_ORDINALS)
    ordered = [formals[i].rstrip().rstrip(",") for i in order]
    return ptx.replace("\n".join(formals), ",\n".join(ordered), 1)


def _kernel_profile_name(
    node_role: int,
    *,
    block_m: int = 0,
    fc1: bool = False,
    shared_mxfp8: bool = False,
    projection: bool = False,
    fp8_projection: bool = False,
    route_push: bool = False,
) -> str:
    """Return a short, stable role name that makes graph traces readable."""
    names = {
        FRONT_ROLE: "fused_latent_moe_front_gemm",
        ROUTER_ROLE: "fused_latent_moe_router",
        DISPATCH_ROLE: "fused_latent_moe_dispatch",
        COMPUTE_ROLE: f"fused_latent_moe_compute_bm{block_m}",
        ROUTED_ASSIST_ROLE: f"fused_latent_moe_routed_assist_bm{block_m}",
        FINALIZE_ROLE: "fused_latent_moe_finalize",
        PROJECTION_REDUCE_ROLE: "fused_latent_moe_projection_reduce",
    }
    name = names[node_role]
    if node_role == FRONT_ROLE and fc1:
        name += "_fp8fc1"
    if node_role == DISPATCH_ROLE and route_push:
        name += "_route_push"
    if node_role == COMPUTE_ROLE and shared_mxfp8:
        name += "_shared_mxfp8"
    if node_role == FINALIZE_ROLE and projection:
        name += "_projection"
        if fp8_projection:
            name += "_fp8"
    return name


def _assemble_role_value_params(
    ptx: str,
    role: int,
    dump_dir: str,
    *,
    target: str,
    kernel_name: str,
    with_projection: bool = False,
    ptxas_options: tuple[str, ...] = PTXAS_OPTIONS,
) -> tuple[str, bytes, str]:
    """Pass the peer SymBuffer and maps by value, then assemble with a readable name."""
    ptx = _rewrite_value_formal(_clean_cute_ptx(ptx), 1, 592, 8)
    if role == COMPUTE_ROLE:
        for map_ordinal in _COMPUTE_MAP_ORDINALS:
            ptx = _rewrite_value_formal(
                ptx, map_ordinal, 128, 128, raw_param_address=True
            )
        ptx = _order_compute_value_formals(_convert_compute_map_uses(ptx))
    elif with_projection:
        # The finalize projection's two TensorMaps are its last formals.
        count = len(_entry_formals(ptx))
        for ordinal in (count - 2, count - 1):
            ptx = _rewrite_value_formal(ptx, ordinal, 128, 128)
    return assemble_ptx(
        ptx,
        dump_dir,
        f"role{role}_value_params",
        target=target,
        kernel_name=kernel_name,
        ptxas_options=ptxas_options,
    )


def _front_tensors(front) -> tuple:
    """Collect front tensors for cache keys, including optional expert scales and MXFP8
    FC1 operands."""
    if not front:
        return ()
    expert_scale = front[4]
    fc1 = front[5]
    return (*front[:3], expert_scale, *(fc1 or ()))


def _tensor_slot(tensor) -> tuple | None:
    if tensor is None:
        return None
    return (
        tensor.data_ptr(),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
        tensor.device.index,
    )


def _tensor_slots(tensors) -> tuple | None:
    """Positional slots, so an absent optional tensor cannot shift the others."""
    if tensors is None:
        return None
    if isinstance(tensors, torch.Tensor):
        return _tensor_slot(tensors)
    return tuple(_tensor_slot(tensor) for tensor in tensors)


def _capture_key(
    context,
    config,
    sym_buffer,
    y,
    l1_weights,
    l2_weights,
    shared_l1_weights,
    shared_l2_weights,
    *,
    shared_x,
    shared_y,
    routed_norm,
    projection,
    front,
    shared_quant,
) -> tuple:
    """Every input of ``prepare_role_binaries``: config, workspace, context and tensors."""
    if front is not None:
        front_weight, router_bias, valid_token_count, renormalize, expert_scale, fc1 = (
            front
        )
        front = (
            _tensor_slots((front_weight, router_bias, valid_token_count, expert_scale)),
            bool(renormalize),
            _tensor_slots(fc1),
        )
    return (
        context,
        config,
        sym_buffer.layout,
        sym_buffer.buffer.data_ptr(),
        tuple(sym_buffer.peer_addresses),
        sym_buffer.rank_idx,
        sym_buffer._requested_dispatch_sms,
        sym_buffer._dispatch_sms,
        _tensor_slot(y),
        _tensor_slots(l1_weights),
        _tensor_slots(l2_weights),
        _tensor_slots(shared_l1_weights),
        _tensor_slots(shared_l2_weights),
        _tensor_slot(shared_x),
        _tensor_slot(shared_y),
        _tensor_slot(routed_norm),
        _tensor_slots(projection),
        front,
        _tensor_slots(shared_quant),
    )


def _tensor_metadata(tensor: torch.Tensor) -> tuple:
    return (tuple(tensor.shape), tuple(tensor.stride()), str(tensor.dtype))


def _binary_key(
    compiler_identity: CompilerIdentity,
    role_kernels: tuple,
    role_resources: tuple,
    combine_resources: tuple,
    sym_buffer,
    y: torch.Tensor,
    weights: tuple,
) -> tuple:
    """Key generated code by kernel attributes and tensor metadata. Live addresses belong
    in the capture key."""
    key = (
        compiler_identity,
        tuple(tuple(sorted(vars(kernel).items())) for kernel in role_kernels),
        role_resources,
        combine_resources,
        sym_buffer.layout.nbytes,
        _tensor_metadata(sym_buffer.buffer),
        _tensor_metadata(y),
        tuple(_tensor_metadata(tensor) for tensor in weights),
    )
    return key


def _check_supported(config, sym_buffer) -> None:
    if (
        not 1 <= sym_buffer.group.size() <= MAX_RANKS
        or not 1 <= config.local_experts <= MAX_EXPERTS_PER_RANK
        or sym_buffer.group.size() * config.local_experts > MAX_EXPERTS
        or not 0 < sym_buffer.num_topk
        or sym_buffer.num_topk > min(32, sym_buffer.num_experts)
        or config.shared_experts < 1
    ):
        raise NotImplementedError(
            "current CuTe device path needs 1..512 experts/rank, <=2048 total experts, 1<=topk<=min(32,num_experts); fused latent MoE requires shared experts"
        )
    if (
        config.hidden <= 0
        or config.intermediate <= 0
        or config.hidden % 256 != 0
        or config.intermediate % 128 != 0
        or (2 * config.intermediate) // 128 > 64
        or config.block_m not in CANDIDATE_BLOCK_M
        or config.tokens < 0
    ):
        raise NotImplementedError(
            "current CuTe device math slice needs 2CTA H/I geometry, <=64 W1 N blocks, supported BM and nonnegative T"
        )


def _check_ring_capacity(config, sym_buffer, compute_sms: int) -> None:
    """Recheck the full-device ring against the actual Green compute partition."""
    layout = sym_buffer.layout
    block_m = config.block_m
    if layout.ring_tokens % block_m:
        raise ValueError("fused latent MoE ring capacity must contain whole M blocks")
    max_routed = (
        sym_buffer.num_max_tokens_per_rank
        * sym_buffer.group.size()
        * min(sym_buffer.num_topk, config.local_experts)
    )
    max_pool_blocks = ceil_div(max_routed, block_m) + config.local_experts
    live_blocks = num_max_live_pool_blocks(
        max_pool_blocks, compute_sms, config.hidden, config.intermediate
    )
    ring_blocks = layout.ring_tokens // block_m
    if live_blocks > ring_blocks:
        raise ValueError(
            "fused latent MoE ring capacity is insufficient for Green compute SMs"
        )
    if layout.sf_ring_tokens < ring_blocks * align(block_m, 128):
        raise ValueError(
            "fused latent MoE SF ring capacity is insufficient for block M"
        )


def _encode_tensor_maps(specs: tuple[TmaDescriptorSpec, ...]) -> bytes:
    payloads = []
    for spec in specs:
        # getPtr() borrows memory from the descriptor. Keep its owner alive
        # until string_at has copied the by-value kernel argument.
        descriptor = spec.encode()
        payloads.append(ctypes.string_at(descriptor.getPtr(), 128))
    return b"".join(payloads)


def prepare_role_binaries(
    config,
    y: torch.Tensor,
    l1_weights: tuple[torch.Tensor, torch.Tensor],
    l2_weights: tuple[torch.Tensor, torch.Tensor],
    sym_buffer,
    shared_l1_weights,
    shared_l2_weights,
    context,
    *,
    shared_x,
    shared_y,
    routed_norm=None,
    projection=None,
    front=None,
    shared_quant=None,
):
    """Encode the TensorMaps, compile each role once per shape, build the launch arguments."""
    _check_supported(config, sym_buffer)
    if config.shared_experts != sym_buffer.num_shared_experts:
        raise ValueError("configuration and symmetric-buffer shared experts disagree")
    requested_dispatch_sms = _select_dispatch_sms(config.tokens, sym_buffer)
    if (
        requested_dispatch_sms == sym_buffer._requested_dispatch_sms
        and context.dispatch_sms != sym_buffer._dispatch_sms
    ):
        raise ValueError(
            "fused latent MoE context dispatch SM count must match the workspace"
        )
    projection_tensors = projection or ()
    device = sym_buffer.buffer.device
    # MXFP8 shared experts pass (payload, scales) pairs instead of one tensor.
    shared_tensors = (
        (*shared_l1_weights, *shared_l2_weights)
        if isinstance(shared_l1_weights, (tuple, list))
        else (shared_l1_weights, shared_l2_weights)
    )
    weights = (
        *l1_weights,
        *l2_weights,
        *(
            x
            for x in (
                *shared_tensors,
                shared_x,
                shared_y,
                routed_norm,
                *projection_tensors,
                *_front_tensors(front),
                *(shared_quant or ()),
            )
            if x is not None
        ),
    )
    tensors = (y, *weights)
    if (
        device.type != "cuda"
        or torch.cuda.current_device() != device.index
        or int(context.device) != device.index
        or any(tensor.device != device for tensor in tensors)
    ):
        raise ValueError(
            "role tensors and Green contexts must use the current CUDA device"
        )
    _check_ring_capacity(config, sym_buffer, context.compute_sms)
    compiler_target = _device_compile_target(sym_buffer.buffer.device)
    compiler_identity = _compiler_identity(compiler_target)
    routed_weight_linger = _routed_weight_linger(config, sym_buffer.num_topk)
    shared_block_m = get_shared_block_m(config.block_m, config.tokens)
    if shared_quant is not None and shared_block_m % 128:
        # Use 128-row shared tiles for wide routed tiles so UTCCP scales stay aligned and
        # the shared tile fits the ring.
        shared_block_m = 128
    # Two or more shared M-blocks pair their weight reads on adjacent
    # clusters; the shared stream then requests L2 residency.
    shared_weight_linger = ceil_div(config.tokens, shared_block_m) >= 2
    storage_block_m = max(config.block_m, shared_block_m)
    routed_block_m = config.block_m if config.block_m < shared_block_m <= 128 else None
    shared_mxfp8 = shared_quant is not None
    epilogue_config = get_role_config(
        COMPUTE_ROLE,
        config.block_m,
        sym_buffer.num_experts,
        config.hidden,
        local_experts=config.local_experts,
        shared_mxfp8=shared_mxfp8,
    )
    role_configs = tuple(
        get_role_config(
            role,
            storage_block_m if role == COMPUTE_ROLE else config.block_m,
            sym_buffer.num_experts,
            config.hidden,
            local_experts=config.local_experts,
            routed_block_m=routed_block_m if role == COMPUTE_ROLE else None,
            route_entries=(
                config.tokens * sym_buffer.num_topk if role == DISPATCH_ROLE else 0
            ),
            shared_mxfp8=shared_mxfp8 and role == COMPUTE_ROLE,
        )
        for role in WORKER_ROLES
    )
    # The source summary aggregates at most one warp worth of ranks.
    # Select its protocol from group-wide geometry, including zero-token ranks.
    per_source_ready = sym_buffer.group.size() <= 32
    # For large batches the router can write remote route indices directly. Each rank makes
    # this choice independently.
    route_push = (
        bool(front)
        and per_source_ready
        and sym_buffer.group.size() <= 8
        and config.tokens >= ROUTE_PUSH_MIN_TOKENS
    )
    tokens_per_pass = role_configs[0].routing_warps * (32 // sym_buffer.num_topk)
    # At most four routing iterations on the publishing CTA.
    single_cta_routes = per_source_ready and config.tokens <= 4 * tokens_per_pass
    role_resources = tuple(
        (
            item.num_stages,
            item.dynamic_smem,
            item.threads,
            item.shared_layout.routed_payload,
        )
        for item in role_configs
    )
    finalize_config = role_configs[2]
    finalize_layout = finalize_config.shared_layout
    combine_reusable_bytes = finalize_layout.reusable_bytes
    if finalize_layout.field_end > finalize_config.dynamic_smem:
        raise ValueError("finalize shared storage exceeds its launch allocation")
    combine_geometry = None
    tile_rows = projection_stages = 0
    spread = spread_full_tile = False
    projection_channels = PROJECTION_CHANNELS_PER_CTA
    projection_splits = 1
    prefetch_addends = False
    fp8_projection = bool(projection) and projection[3] is not None
    if projection:
        clusters = context.compute_sms // 2
        channels = config.shared_hidden // (2 * projection_channels)
        packed_rows = next((m for m in PROJECTION_ROW_TILES if config.tokens <= m), 0)
        tile_rows = next(
            (m for m in PROJECTION_ROW_TILES if config.tokens <= 2 * m),
            PROJECTION_ROW_TILES[-1],
        )
        # Prefetch MXFP8 addends and avoid a separate reduction except for a full 128-row
        # tile.
        split_fp8 = not fp8_projection or packed_rows == PROJECTION_ROW_TILES[-1]
        if (
            packed_rows
            and config.tokens > packed_rows // 2
            and 2 * channels <= clusters
        ):
            tile_rows = packed_rows
            if "projection_partials" in sym_buffer.layout.views:
                if split_fp8:
                    projection_splits = 2
            elif not fp8_projection:
                # Block-scaled MMA has only the M256 two-CTA channel tile here.
                projection_channels //= 2
        elif "projection_partials" in sym_buffer.layout.views:
            rows_per_wave = ceil_div(config.tokens, tile_rows)
            partial_rows = sym_buffer.layout.views["projection_partials"].shape[0]
            # A two-tile tail may split K when both halves can occupy at
            # most one wave each and the partial allocation covers all rows.
            if (
                rows_per_wave == 2
                and config.tokens <= partial_rows
                and rows_per_wave * channels <= clusters
                and not fp8_projection
            ):
                projection_splits = 2
        spread_full_tile = (
            projection_splits > 1
            and tile_rows == PROJECTION_ROW_TILES[-1]
            and config.tokens == tile_rows
            and (front is None or front[2] is None)
        )
        spread = False
        if fp8_projection and config.tokens >= SPREAD_PROJECTION_MIN_TOKENS:
            # Use the smallest projection row tile whose clusters fit in one wave.
            rows = next(
                (
                    m
                    for m in PROJECTION_ROW_TILES
                    if ceil_div(config.tokens, m) * channels <= clusters
                ),
                None,
            )
            if rows is not None and rows < tile_rows:
                tile_rows = rows
                projection_splits = 1
                spread = True
        combine_geometry = get_combine_geometry(config.hidden)
        combine_end = align(COMBINE_WARPS * 4, 1024)
        # One MXFP8 K128 stage has the same bytes as one BF16 K64 stage.
        k_slices = config.hidden // (
            (128 if fp8_projection else PROJECTION_K_TILE) * projection_splits
        )
        # Each projection job restarts at stage zero. Multiple jobs on a
        # cluster must leave the ring at that slot with a well-defined phase.
        for rows in reversed(PROJECTION_ROW_TILES):
            if rows > tile_rows:
                continue
            jobs = (
                ceil_div(config.tokens, rows)
                * (config.shared_hidden // (2 * projection_channels))
                * projection_splits
            )
            stage_bytes = PROJECTION_K_TILE * 2 * (projection_channels + rows // 2) + (
                1024 if fp8_projection else 0
            )
            projection_stages = next(
                (
                    stages
                    for stages in (10, 8, 7, 6, 4, 2)
                    if stages <= min(k_slices, finalize_config.num_stages)
                    and combine_end + stages * stage_bytes <= combine_reusable_bytes
                    and (jobs <= clusters or k_slices % stages == 0)
                ),
                0,
            )
            if projection_stages:
                tile_rows = rows
                break
        if not projection_stages:
            raise ValueError(
                "fused latent MoE combine and projection exceed the available shared memory"
            )
        if (
            projection_splits == 1
            and projection_channels == PROJECTION_CHANNELS_PER_CTA
        ):
            # Stage the tile's shared_output (and prefix) rows in SMEM beside
            # the ring, trading ring depth for addends loaded during the MMA.
            addend_bytes = (
                tile_rows
                * projection_channels
                * 2
                * (1 if projection[1] is None else 2)
            )
            jobs = ceil_div(config.tokens, tile_rows) * (
                config.shared_hidden // (2 * projection_channels)
            )
            stage_bytes = PROJECTION_K_TILE * 2 * (
                projection_channels + tile_rows // 2
            ) + (1024 if fp8_projection else 0)
            addend_stages = next(
                (
                    stages
                    for stages in (10, 8, 7, 6, 4, 2)
                    if stages <= projection_stages
                    and combine_end + stages * stage_bytes + addend_bytes
                    <= combine_reusable_bytes
                    and (jobs <= clusters or k_slices % stages == 0)
                ),
                0,
            )
            if addend_stages:
                projection_stages = addend_stages
                prefetch_addends = True
    # Enable the measured weight hints for one fully occupied, widest
    # split-K tile. A live row count can change on each graph replay.
    full_split_k_tile = (
        projection_splits > 1
        and tile_rows == PROJECTION_ROW_TILES[-1]
        and config.tokens == tile_rows
        and (front is None or front[2] is None)
    )
    # Compute's repeated-weight hints keep following the full 128-row batch
    # when the projection is spread over smaller tiles.
    compute_full_tile = spread_full_tile if projection and spread else full_split_k_tile
    combine_resources = (
        combine_reusable_bytes,
        combine_geometry,
        tile_rows,
        projection_stages,
        projection_channels,
        projection_splits,
        full_split_k_tile,
        prefetch_addends,
        compute_full_tile,
    )
    layout = sym_buffer.layout
    tma_plan = build_fused_latent_moe_tma_plan(
        epilogue_config,
        sym_buffer,
        l1_weights,
        l2_weights,
        shared_l1_weights,
        shared_l2_weights,
        shared_x=shared_x,
        shared_block_m=shared_block_m,
        shared_quant=shared_quant,
    )
    maps = _encode_tensor_maps(tma_plan.ordered())
    projection_maps = b""
    if projection:
        up = projection[0]
        latent = sym_buffer.routed_latent_fp8[: config.tokens] if fp8_projection else y
        box_k = 128 if fp8_projection else PROJECTION_K_TILE
        projection_specs = (
            make_tma_2d_desc(
                up,
                config.hidden,
                config.shared_hidden,
                box_k,
                projection_channels,
                up.stride(0),
                128,
            ),
            make_tma_2d_desc(
                latent,
                config.hidden,
                config.tokens,
                box_k,
                tile_rows // 2,
                latent.stride(0),
                128,
            ),
        )
        projection_maps = _encode_tensor_maps(projection_specs)
    front_kernels = ()
    front_maps = b""
    if front:
        front_weight, _, valid_token_count, renormalize = front[:4]
        expert_scale = front[4]
        fc1 = front[5]
        gate_columns = layout.router_splits * sym_buffer.num_experts
        available_sms = context.compute_sms
        if context.binds_primary(True):
            available_sms += context.dispatch_sms
        status, smem_budget = cu.cuDeviceGetAttribute(
            cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
            context.device,
        )
        if status != cu.CUresult.CUDA_SUCCESS:
            raise RuntimeError(
                f"cannot query fused latent MoE Front shared memory limit: {status}"
            )
        front_gemm = FusedLatentMoeFrontKernel(
            layout,
            config.tokens,
            available_sms=available_sms,
            smem_budget=min(smem_budget, SMEM_CAPACITY),
            fp8_fc1=fc1 is not None,
        )
        if fc1 is not None:
            # Two 16-byte loads per row and batch of scale words.
            k128 = front_gemm.input_hidden // 128
            front_gemm.vector_sf = (
                all(
                    t.data_ptr() % 16 == 0
                    and t.dim() == 2
                    and t.stride(1) == 1
                    and t.stride(0) == k128
                    for t in (fc1[1], fc1[3])
                )
                and (k128 // front_gemm.splits) % MXFP8_SF_BATCH == 0
            )
        router = FusedLatentMoeRouterKernel(
            layout,
            config.tokens,
            renormalize,
            valid_token_count is not None,
            expert_scale=expert_scale is not None,
            route_push=(
                (
                    sym_buffer.group.size(),
                    config.local_experts,
                    sym_buffer.num_max_tokens_per_rank,
                )
                if route_push
                else None
            ),
        )
        front_kernels = (front_gemm, router)
        front_specs = (
            make_tma_2d_desc(
                front_weight,
                config.shared_hidden,
                gate_columns + (0 if fc1 is not None else config.hidden),
                PROJECTION_K_TILE,
                front_gemm.channels_per_cta,
                front_weight.stride(0),
                128,
            ),
            make_tma_2d_desc(
                shared_x,
                config.shared_hidden,
                config.tokens,
                PROJECTION_K_TILE,
                front_gemm.rows // 2,
                shared_x.stride(0),
                128,
            ),
        )
        if fc1 is not None:
            # FP8 K128 boxes have the same 128-byte rows as BF16 K64.
            fc1_weight, _, fc1_x, _ = fc1
            front_specs += (
                make_tma_2d_desc(
                    fc1_weight,
                    config.shared_hidden,
                    config.hidden,
                    128,
                    front_gemm.channels_per_cta,
                    fc1_weight.stride(0),
                    128,
                ),
                make_tma_2d_desc(
                    fc1_x,
                    config.shared_hidden,
                    config.tokens,
                    128,
                    front_gemm.rows // 2,
                    fc1_x.stride(0),
                    128,
                ),
            )
        front_maps = _encode_tensor_maps(front_specs)
    local_entries = config.tokens * sym_buffer.num_topk
    route_entries = local_entries * sym_buffer.group.size()
    store_rows = max(epilogue_config.store_m_l1, epilogue_config.store_m_l2)
    # Enable dispatch assist when local routes can fill a store group per cluster on
    # distinct experts.
    full_expert_blocks = min(config.local_experts, local_entries // store_rows)
    worker_clusters = (context.compute_sms + context.dispatch_sms) // 2
    assist = (
        bool(front)
        and context.dispatch_sms % 2 == 0
        and (
            route_entries >= 2 * sym_buffer.num_experts * store_rows
            or full_expert_blocks >= worker_clusters
        )
    )
    worker_roles = ASSIST_WORKER_ROLES if assist else WORKER_ROLES
    role_kernels = []
    for node_role in worker_roles:
        routed_assist = node_role == ROUTED_ASSIST_ROLE
        role = COMPUTE_ROLE if routed_assist else node_role
        index = WORKER_ROLES.index(role)
        role_kernel = FusedLatentMoeRoleKernel(
            role,
            context.dispatch_sms,
            context.compute_sms,
            config.block_m,
            config.hidden,
            config.intermediate,
            config.tokens,
            sym_buffer.group.size(),
            config.local_experts,
            config.shared_experts,
            sym_buffer.num_max_tokens_per_rank,
            ring_tokens=layout.ring_tokens,
            sf_ring_tokens=layout.sf_ring_tokens,
            topk=sym_buffer.num_topk,
            shared_hidden=config.shared_hidden,
            shared_intermediate=config.shared_intermediate,
            activation_beta=config.beta,
            activation_linear_beta=config.linear_beta,
            # Only the clamp-presence flag specializes the binary. The
            # actual FP32 value is a kernel argument on every replay.
            activation_clamp=0.0 if config.clamp != inf else inf,
            fast_math=config.fast_math,
            routed_weight_linger=routed_weight_linger,
            full_split_k_tile=(
                compute_full_tile
                if role == COMPUTE_ROLE
                else full_split_k_tile and role == FINALIZE_ROLE
            ),
            shared_weight_linger=shared_weight_linger,
            role_config=role_configs[index],
            per_source_ready=per_source_ready,
            route_push=route_push and role == DISPATCH_ROLE,
            single_cta_routes=single_cta_routes,
            shared_block_m=shared_block_m if role == COMPUTE_ROLE else config.block_m,
            epilogue_config=epilogue_config if role == COMPUTE_ROLE else None,
            combine_geometry=combine_geometry if role == FINALIZE_ROLE else None,
            projection_tile_rows=tile_rows if role != COMPUTE_ROLE else 0,
            projection_stages=projection_stages if role == FINALIZE_ROLE else 0,
            projection_channels=projection_channels,
            projection_splits=projection_splits if role == FINALIZE_ROLE else 1,
            routed_assist=routed_assist,
            fp8_projection=fp8_projection and role == FINALIZE_ROLE,
            projection_prefetch_addends=prefetch_addends and role == FINALIZE_ROLE,
            has_prefix=bool(
                role == FINALIZE_ROLE and projection and projection[1] is not None
            ),
            shared_mxfp8=shared_mxfp8 and role == COMPUTE_ROLE,
        )
        role_kernels.append(role_kernel)
    binary_key = _binary_key(
        compiler_identity,
        (*front_kernels, *role_kernels),
        role_resources,
        combine_resources,
        sym_buffer,
        y,
        weights,
    )

    def compile_roles():
        signal_view = from_dlpack(sym_buffer.buffer.view(torch.int32))
        peer_view = from_dlpack(sym_buffer.buffer.view(torch.int64).flatten()[:74])
        # These views supply CuTe's pointer type/shape only. Every
        # TensorMap pointer load becomes a host-supplied value param.
        map_storage = sym_buffer.buffer.view(torch.uint8).flatten()
        map_views = tuple(
            from_dlpack(map_storage[i * 128 : (i + 1) * 128])
            for i in range(TMA_MAP_COUNT)
        )
        y_view = from_dlpack(y)
        shared_y_view = from_dlpack(shared_y)
        common_views = (signal_view, peer_view, Uint32(0), Uint32(0))
        compiled_binaries = []
        if front_kernels:
            gemm_policy, router_policy = front_kernels
            workspace_view = from_dlpack(map_storage)
            valid_view = (
                None
                if valid_token_count is None
                else from_dlpack(valid_token_count.view(1))
            )

            def assemble_front(ptx, dump_dir):
                ptx = _clean_cute_ptx(ptx)
                for ordinal in (1, 2, 3, 4) if fc1 is not None else (1, 2):
                    ptx = _rewrite_value_formal(ptx, ordinal, 128, 128)
                return assemble_ptx(
                    ptx,
                    dump_dir,
                    "fused_latent_moe_front_gemm",
                    target=compiler_target,
                    kernel_name=_kernel_profile_name(FRONT_ROLE, fc1=fc1 is not None),
                    ptxas_options=compiler_identity.ptxas_options,
                )

            def assemble_router(ptx, dump_dir):
                ptx = _clean_cute_ptx(ptx)
                if route_push:
                    # The peer SymBuffer follows the router's tensor formals.
                    route_formals = (
                        2 + int(valid_view is not None) + int(expert_scale is not None)
                    )
                    ptx = _rewrite_value_formal(ptx, route_formals, 592, 8)
                return assemble_ptx(
                    ptx,
                    dump_dir,
                    "fused_latent_moe_router",
                    target=compiler_target,
                    kernel_name=_kernel_profile_name(ROUTER_ROLE),
                    ptxas_options=compiler_identity.ptxas_options,
                )

            front_args = (workspace_view, *map_views[:2])
            if fc1 is not None:
                front_args += (
                    *map_views[2:4],
                    from_dlpack(fc1[1]),
                    from_dlpack(fc1[3]),
                )
            gemm_cubin = compile_kernel(
                gemm_policy, front_args, compiler_identity, assemble_front
            )
            router_cubin = compile_kernel(
                router_policy,
                (
                    workspace_view,
                    from_dlpack(front[1]),
                    valid_view,
                    None if expert_scale is None else from_dlpack(expert_scale),
                    *((peer_view, Uint32(0)) if route_push else ()),
                ),
                compiler_identity,
                assemble_router,
            )
            compiled_binaries.extend(
                (
                    RoleBinary(
                        FRONT_ROLE,
                        gemm_cubin,
                        gemm_policy.smem_bytes,
                        256,
                        gemm_policy.grid,
                        (2, 1, 1),
                    ),
                    RoleBinary(
                        ROUTER_ROLE,
                        router_cubin,
                        router_policy.smem_bytes,
                        256,
                        router_policy.tokens,
                    ),
                )
            )
        for node_role, role_kernel in zip(worker_roles, role_kernels):
            role = role_kernel.role
            index = WORKER_ROLES.index(role)
            compile_args = common_views
            if role == COMPUTE_ROLE:
                compile_args += (
                    map_views[0],
                    shared_y_view,
                    Float32(0.0),
                    *map_views[1:],
                )
            elif role == FINALIZE_ROLE:
                compile_args += (None, y_view, None)
                if projection:
                    prefix, out = projection[1:3]
                    compile_args += (None,) * (TMA_MAP_COUNT - 1) + (
                        from_dlpack(routed_norm),
                        Float32(1e-6),
                        Float32(1.0),
                        from_dlpack(out),
                        shared_y_view,
                        from_dlpack(out if prefix is None else prefix),
                        from_dlpack(projection[3]) if fp8_projection else None,
                        *map_views[:2],
                    )
            cubin = compile_kernel(
                role_kernel,
                compile_args,
                compiler_identity,
                lambda ptx, dump_dir: _assemble_role_value_params(
                    ptx,
                    role,
                    dump_dir,
                    target=compiler_target,
                    kernel_name=_kernel_profile_name(
                        node_role,
                        block_m=config.block_m,
                        shared_mxfp8=shared_mxfp8 and role == COMPUTE_ROLE,
                        projection=bool(projection),
                        fp8_projection=fp8_projection,
                        route_push=route_push and role == DISPATCH_ROLE,
                    ),
                    with_projection=role == FINALIZE_ROLE and bool(projection),
                    ptxas_options=compiler_identity.ptxas_options,
                ),
            )
            role_config = role_configs[index]
            compiled_binaries.append(
                RoleBinary(
                    node_role,
                    cubin,
                    role_config.dynamic_smem,
                    role_config.threads,
                    (
                        context.dispatch_sms
                        if node_role in (DISPATCH_ROLE, ROUTED_ASSIST_ROLE)
                        else (
                            context.compute_sms
                            if role == COMPUTE_ROLE
                            else role_kernel.finalize_sms
                        )
                    ),
                    cluster=(
                        (2, 1, 1)
                        if role == COMPUTE_ROLE or (role == FINALIZE_ROLE and tile_rows)
                        else (1, 1, 1)
                    ),
                )
            )
        if projection_splits > 1:
            prefix, out = projection[1:3]
            reduce = FusedLatentMoeProjectionReduceKernel(
                layout, config.tokens, prefix is not None
            )

            def assemble_reduce(ptx, dump_dir):
                return assemble_ptx(
                    _clean_cute_ptx(ptx),
                    dump_dir,
                    "fused_latent_moe_projection_reduce",
                    target=compiler_target,
                    kernel_name=_kernel_profile_name(PROJECTION_REDUCE_ROLE),
                    ptxas_options=compiler_identity.ptxas_options,
                )

            cubin = compile_kernel(
                reduce,
                (
                    from_dlpack(map_storage),
                    from_dlpack(out),
                    from_dlpack(out if prefix is None else prefix),
                ),
                compiler_identity,
                assemble_reduce,
            )
            compiled_binaries.append(
                RoleBinary(PROJECTION_REDUCE_ROLE, cubin, 0, 256, reduce.grid)
            )
        return compiled_binaries

    binaries = _get_or_compile_binaries(binary_key, compile_roles)
    signal_arg = ctypes.c_void_p(sym_buffer.buffer.data_ptr())
    peer_arg = _sym_buffer_value(sym_buffer)
    rank_arg = ctypes.c_uint32(sym_buffer.rank_idx)
    token_arg = ctypes.c_uint32(config.tokens)
    clamp_arg = ctypes.c_float(config.clamp)
    map_args = tuple(
        (ctypes.c_uint8 * 128).from_buffer_copy(maps[i * 128 : (i + 1) * 128])
        for i in range(TMA_MAP_COUNT)
    )
    # compute writes shared output to the workspace for finalize.
    shared_y_arg = ctypes.c_void_p(shared_y.data_ptr())
    common_args = (signal_arg, peer_arg, rank_arg, token_arg)
    arguments = (
        common_args,
        (*common_args, clamp_arg, shared_y_arg, *map_args),
        (*common_args, ctypes.c_void_p(y.data_ptr())),
    )
    if projection:
        prefix, out = projection[1:3]
        prefix = out if prefix is None else prefix
        projection_maps = tuple(
            (ctypes.c_uint8 * 128).from_buffer_copy(
                projection_maps[offset : offset + 128]
            )
            for offset in (0, 128)
        )
        arguments = (
            *arguments[:2],
            (
                *arguments[2],
                ctypes.c_void_p(routed_norm.data_ptr()),
                ctypes.c_float(config.norm_eps),
                ctypes.c_float(config.routed_scale),
                ctypes.c_void_p(out.data_ptr()),
                shared_y_arg,
                ctypes.c_void_p(prefix.data_ptr()),
                *(
                    (ctypes.c_void_p(projection[3].data_ptr()),)
                    if fp8_projection
                    else ()
                ),
                *projection_maps,
            ),
        )
    if any(b.role == ROUTED_ASSIST_ROLE for b in binaries):
        dispatch_args, compute_args, finalize_args = arguments
        arguments = (dispatch_args, compute_args, compute_args, finalize_args)
    if projection_splits > 1:
        arguments = (
            *arguments,
            (
                signal_arg,
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_void_p(prefix.data_ptr()),
            ),
        )
    if front:
        fc1 = front[5]
        expert_scale = front[4]
        map_count = 4 if fc1 is not None else 2
        maps = tuple(
            (ctypes.c_uint8 * 128).from_buffer_copy(front_maps[offset : offset + 128])
            for offset in range(0, 128 * map_count, 128)
        )
        front_args = (signal_arg, *maps)
        if fc1 is not None:
            front_args += (
                ctypes.c_void_p(fc1[1].data_ptr()),
                ctypes.c_void_p(fc1[3].data_ptr()),
            )
        route_args = (signal_arg, ctypes.c_void_p(front[1].data_ptr()))
        if front[2] is not None:
            route_args += (ctypes.c_void_p(front[2].data_ptr()),)
        if expert_scale is not None:
            route_args += (ctypes.c_void_p(expert_scale.data_ptr()),)
        if route_push:
            route_args += (peer_arg, rank_arg)
        arguments = (front_args, route_args, *arguments)
    return list(binaries), arguments


def _close_graph(graph: ChildGraph | None, capturing: bool) -> None:
    if graph is None:
        return
    if capturing:
        _DEFERRED_GRAPHS.append(graph)
    else:
        graph.close()


def drop_workspace_graphs(workspace_ptr: int) -> None:
    """Release prepared calls for a workspace. Callers must retire all graphs using its
    tensors before destroying it."""
    with COMPILE_LOCK:
        while _DEFERRED_GRAPHS:
            _DEFERRED_GRAPHS.pop().close()
        for key in [
            key for key, entry in _CACHE.items() if entry.workspace_ptr == workspace_ptr
        ]:
            _close_graph(_CACHE.pop(key).graph, False)


def launch_fused_latent_moe(
    config,
    y,
    l1_weights,
    l2_weights,
    sym_buffer,
    shared_l1_weights,
    shared_l2_weights,
    *,
    shared_x,
    shared_y,
    routed_norm=None,
    projection=None,
    front=None,
    shared_quant=None,
) -> None:
    context = get_context(
        num_ranks=sym_buffer.group.size(),
        requested_dispatch_sms=_select_dispatch_sms(config.tokens, sym_buffer),
    )
    tensors = dict(
        shared_x=shared_x,
        shared_y=shared_y,
        routed_norm=routed_norm,
        projection=projection,
        front=front,
        shared_quant=shared_quant,
    )
    key = _capture_key(
        context,
        config,
        sym_buffer,
        y,
        l1_weights,
        l2_weights,
        shared_l1_weights,
        shared_l2_weights,
        **tensors,
    )
    stream = torch.cuda.current_stream().cuda_stream
    capture = capture_info(stream)
    capturing = capture is not None
    with COMPILE_LOCK:
        if not capturing:
            while _DEFERRED_GRAPHS:
                _DEFERRED_GRAPHS.pop().close()
        entry = _CACHE.get(key)
        if entry is None:
            binaries, arguments = prepare_role_binaries(
                config,
                y,
                l1_weights,
                l2_weights,
                sym_buffer,
                shared_l1_weights,
                shared_l2_weights,
                context,
                **tensors,
            )
            entry = _CACHE[key] = _Entry(
                tuple(binaries),
                tuple(KernelArgs(a) for a in arguments),
                sym_buffer.buffer.data_ptr(),
            )
            while len(_CACHE) > _CACHE_CAPACITY:
                _close_graph(_CACHE.popitem(last=False)[1].graph, capturing)
        else:
            _CACHE.move_to_end(key)
        if entry.graph is None:
            entry.graph = ChildGraph(context, entry.binaries, entry.arguments, stream)
        # The caller keeps every tensor (and the workspace) alive while a graph
        # that uses them can still run, as with any torch CUDA graph.
        entry.graph.launch(stream, capture)
