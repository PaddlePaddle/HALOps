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

"""Manage CUDA Green Context pairs and child graphs. Captured graphs can reference
context pairs for the process lifetime."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import hashlib
from typing import Sequence

import torch
from cuda.bindings import driver as cu

from .compiler import COMPILE_LOCK
from .layout import (
    COMPUTE_ROLE,
    DISPATCH_ROLE,
    FINALIZE_ROLE,
    FRONT_ROLE,
    PROJECTION_REDUCE_ROLE,
    ROUTED_ASSIST_ROLE,
    ROUTER_ROLE,
    VALID_ROLE_ORDERS,
)


def _check_cuda_success(result):
    """Check the CUDA driver result and unpack the returned values, returning a single
    value directly."""
    if result[0] != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA driver call failed: {result[0]}")
    return result[1] if len(result) == 2 else result[1:]


def _get_requested_dispatch_sms(
    num_ranks: int, requested_dispatch_sms: int | None = None
) -> int:
    """Returns the explicit request, else 8 dispatch SMs on <=8 ranks and 16 above."""
    if isinstance(num_ranks, bool) or not isinstance(num_ranks, int) or num_ranks < 1:
        raise ValueError("num_ranks must be a positive integer")
    if requested_dispatch_sms is not None:
        return requested_dispatch_sms
    return 8 if num_ranks <= 8 else 16


@dataclass(frozen=True)
class GreenContextPolicy:
    """Define the SM split and graph placement. Equal policies share a context pair."""

    requested_dispatch_sms: (
        int  # the split CUDA actually makes is the pair's dispatch_sms
    )
    # Small rank groups with a Front node use the primary context to avoid cross-context
    # graph edges.
    primary_front_graphs: bool


def _resolve_policy(
    num_ranks: int, requested_dispatch_sms: int | None = None
) -> GreenContextPolicy:
    return GreenContextPolicy(
        requested_dispatch_sms=_get_requested_dispatch_sms(
            num_ranks, requested_dispatch_sms
        ),
        primary_front_graphs=num_ranks <= 8,
    )


_SM = cu.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM
_WORKQUEUE_CONFIG = cu.CUdevResourceType.CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG
_GREEN_CTX_BALANCED = cu.CUdevWorkqueueConfigScope.CU_WORKQUEUE_SCOPE_GREEN_CTX_BALANCED


def _get_sm_split(device, requested_dispatch_sms: int):
    """Split the device into (compute, dispatch) SM resources, compute aligned."""
    whole = _check_cuda_success(cu.cuDeviceGetDevResource(device, _SM))
    total = whole.sm.smCount
    alignment = max(2, whole.sm.smCoscheduledAlignment)
    minimum = max(2, whole.sm.minSmPartitionSize)
    if not (minimum <= requested_dispatch_sms < total):
        raise ValueError("invalid dispatch SM request")
    compute_target = ((total - requested_dispatch_sms) // alignment) * alignment
    compute, _, dispatch = _check_cuda_success(
        cu.cuDevSmResourceSplitByCount(1, whole, 0, compute_target)
    )
    compute = compute[0]
    if compute.sm.smCount < 32 or compute.sm.smCount % 2 or dispatch.sm.smCount <= 1:
        raise RuntimeError("unsupported Green SM partition")
    return compute, dispatch


def _get_balanced_workqueue():
    """One workqueue per Green context, or None where the driver has no such resource."""
    primary = _check_cuda_success(cu.cuCtxGetCurrent())
    result = cu.cuCtxGetDevResource(primary, _WORKQUEUE_CONFIG)
    if result[0] in (
        cu.CUresult.CUDA_ERROR_INVALID_RESOURCE_TYPE,
        cu.CUresult.CUDA_ERROR_NOT_SUPPORTED,
    ):
        return None
    resource = _check_cuda_success(result)
    if resource.wqConfig.wqConcurrencyLimit < 2:
        raise RuntimeError("CUDA workqueue resource cannot support two Green workers")
    resource.wqConfig.sharingScope = _GREEN_CTX_BALANCED
    resource.wqConfig.wqConcurrencyLimit = 1
    return resource


@dataclass(frozen=True)
class RoleBinary:
    role: int
    cubin: bytes
    smem_bytes: int
    threads: int
    grid: int
    cluster: tuple[int, int, int] = (1, 1, 1)
    programmatic_dependencies: tuple[int, ...] = ()
    cubin_digest: bytes = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, "cubin_digest", hashlib.sha256(self.cubin).digest())


class KernelArgs:
    def __init__(self, values: Sequence[ctypes._SimpleCData]):
        self.values = tuple(values)
        pointers = [ctypes.addressof(value) for value in self.values]
        self.pointers = (ctypes.c_void_p * len(pointers))(*pointers)

    @property
    def pointer(self) -> int:
        return ctypes.addressof(self.pointers)


def capture_info(stream: int):
    """None outside stream capture, else the capture's (graph, dependencies, edges, count)."""
    status, capture_status, _, parent, dependencies, edges, count = (
        cu.cuStreamGetCaptureInfo(stream)
    )
    if status != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cannot inspect CUDA stream capture: {status}")
    if capture_status == cu.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_NONE:
        return None
    if capture_status != cu.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE:
        raise RuntimeError("invalid CUDA stream capture state")
    return parent, dependencies, edges, count


# (role, cubin digest) -> library kernel. Libraries are never unloaded.
_KERNELS: dict[tuple, object] = {}


def _load_kernel(binary: RoleBinary):
    key = (binary.role, binary.cubin_digest)
    kernel = _KERNELS.get(key)
    if kernel is None:
        library = _check_cuda_success(
            cu.cuLibraryLoadData(binary.cubin, None, None, 0, None, None, 0)
        )
        kernels = _check_cuda_success(cu.cuLibraryEnumerateKernels(1, library))
        if isinstance(kernels, tuple):
            kernels = kernels[0]
        kernel = _KERNELS[key] = kernels[0]
    return kernel


class ChildGraph:
    """The role nodes of one call as a CUDA graph, bound to a Green context pair."""

    def __init__(
        self,
        owner: "GreenContextPair",
        binaries: Sequence[RoleBinary],
        arguments: Sequence[KernelArgs],
        stream: int,
    ):
        roles = tuple(x.role for x in binaries)
        if roles not in VALID_ROLE_ORDERS:
            raise ValueError(
                f"invalid fused latent MoE role order {roles}, expected one of {VALID_ROLE_ORDERS}"
            )
        if len(arguments) != len(roles):
            raise ValueError("expected one argument vector per role")
        self.executable = None
        self.arguments = tuple(arguments)
        primary = owner.binds_primary(roles[0] == FRONT_ROLE)
        self.graph = _check_cuda_success(cu.cuGraphCreate(0))
        try:
            self._add_nodes(owner, binaries, primary, stream)
        except Exception:
            self.close()
            raise
        # Capture only needs the template. Instantiate lazily on an eager
        # launch; cuGraphInstantiate is prohibited during stream capture.

    def _add_nodes(self, owner, binaries, primary: bool, stream: int) -> None:
        roles = tuple(x.role for x in binaries)
        nodes = {}
        dep_roles = {FINALIZE_ROLE: (DISPATCH_ROLE, COMPUTE_ROLE)}
        if roles[0] == FRONT_ROLE:
            dep_roles.update(
                {
                    ROUTER_ROLE: (FRONT_ROLE,),
                    DISPATCH_ROLE: (ROUTER_ROLE,),
                    COMPUTE_ROLE: (ROUTER_ROLE,),
                }
            )
        if roles[-1] == PROJECTION_REDUCE_ROLE:
            dep_roles[PROJECTION_REDUCE_ROLE] = (FINALIZE_ROLE,)
        for binary, role_args in zip(binaries, self.arguments):
            kernel = _load_kernel(binary)
            _check_cuda_success(
                cu.cuKernelSetAttribute(
                    cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    binary.smem_bytes,
                    kernel,
                    owner.device,
                )
            )
            if binary.role == ROUTED_ASSIST_ROLE:
                if not owner._can_launch_routed_assist(
                    kernel, binary, stream if primary else None
                ):
                    continue
                dep_roles[ROUTED_ASSIST_ROLE] = (DISPATCH_ROLE,)
                dep_roles[FINALIZE_ROLE] = (COMPUTE_ROLE, ROUTED_ASSIST_ROLE)
            params = cu.CUgraphNodeParams()
            params.type = cu.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL
            params.kernel.kern = kernel
            # Dispatch and routed assist share the dispatch partition. Other roles use the
            # compute partition.
            params.kernel.ctx = (
                owner.primary_context
                if primary
                else owner.contexts[
                    0 if binary.role in (DISPATCH_ROLE, ROUTED_ASSIST_ROLE) else 1
                ]
            )
            params.kernel.gridDimX = binary.grid
            params.kernel.gridDimY = params.kernel.gridDimZ = 1
            params.kernel.blockDimX = binary.threads
            params.kernel.blockDimY = params.kernel.blockDimZ = 1
            params.kernel.sharedMemBytes = binary.smem_bytes
            params.kernel.kernelParams = role_args.pointer
            dependency_roles = dep_roles.get(binary.role, ())
            dependencies = [nodes[role] for role in dependency_roles]
            edge_data = None
            if binary.programmatic_dependencies:
                edge_data = [cu.CUgraphEdgeData() for _ in dependencies]
                for role in binary.programmatic_dependencies:
                    edge = edge_data[dependency_roles.index(role)]
                    edge.type = (
                        cu.CUgraphDependencyType.CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC
                    )
                    edge.from_port = cu.CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC
            node = _check_cuda_success(
                cu.cuGraphAddNode(
                    self.graph, dependencies, edge_data, len(dependencies), params
                )
            )
            if binary.cluster != (1, 1, 1):
                attr = cu.CUkernelNodeAttrValue()
                attr.clusterDim.x, attr.clusterDim.y, attr.clusterDim.z = binary.cluster
                _check_cuda_success(
                    cu.cuGraphKernelNodeSetAttribute(
                        node,
                        cu.CUkernelNodeAttrID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
                        attr,
                    )
                )
            nodes[binary.role] = node

    def launch(self, stream: int, capture) -> None:
        """Add the graph as a child node of an active capture, else launch it."""
        if capture is not None:
            parent, dependencies, edges, count = capture
            params = cu.CUgraphNodeParams()
            params.type = cu.CUgraphNodeType.CU_GRAPH_NODE_TYPE_GRAPH
            params.graph.graph = self.graph
            child = _check_cuda_success(
                cu.cuGraphAddNode(parent, dependencies, edges, count, params)
            )
            _check_cuda_success(
                cu.cuStreamUpdateCaptureDependencies(
                    stream,
                    [child],
                    None,
                    1,
                    cu.CUstreamUpdateCaptureDependencies_flags.CU_STREAM_SET_CAPTURE_DEPENDENCIES,
                )
            )
            return
        if self.executable is None:
            self.executable = _check_cuda_success(cu.cuGraphInstantiate(self.graph, 0))
        _check_cuda_success(cu.cuGraphLaunch(self.executable, stream))

    def close(self) -> None:
        """Destroy the graph; outer graphs that captured it keep their own clone."""
        if self.executable is not None:
            _check_cuda_success(cu.cuGraphExecDestroy(self.executable))
            self.executable = None
        if self.graph is not None:
            _check_cuda_success(cu.cuGraphDestroy(self.graph))
            self.graph = None


class GreenContextPair:
    """Create the CUDA-aligned SM partition, using the requested dispatch size when
    supplied."""

    def __init__(self, policy: GreenContextPolicy):
        torch.cuda.init()
        self.primary_context = _check_cuda_success(cu.cuCtxGetCurrent())
        self.primary_front_graphs = policy.primary_front_graphs
        self.device = _check_cuda_success(cu.cuDeviceGet(torch.cuda.current_device()))
        compute, dispatch = _get_sm_split(self.device, policy.requested_dispatch_sms)
        self.compute_sms = compute.sm.smCount
        self.dispatch_sms = dispatch.sm.smCount
        workqueue = _get_balanced_workqueue()
        self.contexts = []
        for part in (dispatch, compute):
            resources = [part] if workqueue is None else [part, workqueue]
            descriptor = _check_cuda_success(
                cu.cuDevResourceGenerateDesc(resources, len(resources))
            )
            green = _check_cuda_success(
                cu.cuGreenCtxCreate(
                    descriptor,
                    self.device,
                    cu.CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM,
                )
            )
            self.contexts.append(_check_cuda_success(cu.cuCtxFromGreenCtx(green)))
            if part is dispatch:
                # Routed-assist occupancy is queried on the dispatch partition.
                self.dispatch_stream = _check_cuda_success(
                    cu.cuGreenCtxStreamCreate(
                        green, cu.CUstream_flags.CU_STREAM_NON_BLOCKING, 0
                    )
                )
        self._assist_support: dict[tuple, bool] = {}

    def binds_primary(self, front: bool) -> bool:
        """Whether a role graph (with or without a Front node) uses the primary context."""
        return bool(front) and self.primary_front_graphs

    def _can_launch_routed_assist(self, kernel, binary: RoleBinary, stream) -> bool:
        # Query cluster occupancy on the actual launch stream because the split remainder
        # has no co-scheduling guarantee.
        green = stream is None
        key = (
            int(kernel),
            binary.grid,
            binary.threads,
            binary.smem_bytes,
            binary.cluster,
            green,
        )
        if key not in self._assist_support:
            attr = cu.CUlaunchAttribute()
            attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
            (
                attr.value.clusterDim.x,
                attr.value.clusterDim.y,
                attr.value.clusterDim.z,
            ) = binary.cluster
            config = cu.CUlaunchConfig()
            config.gridDimX, config.gridDimY, config.gridDimZ = binary.grid, 1, 1
            config.blockDimX, config.blockDimY, config.blockDimZ = binary.threads, 1, 1
            config.sharedMemBytes = binary.smem_bytes
            config.hStream = self.dispatch_stream if green else cu.CUstream(stream)
            config.attrs, config.numAttrs = [attr], 1
            result = cu.cuOccupancyMaxActiveClusters(cu.CUfunction(int(kernel)), config)
            if result[0] in (
                cu.CUresult.CUDA_ERROR_INVALID_CLUSTER_SIZE,
                cu.CUresult.CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION,
                cu.CUresult.CUDA_ERROR_NOT_SUPPORTED,
                cu.CUresult.CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES,
                cu.CUresult.CUDA_ERROR_INVALID_VALUE,
            ):
                supported = False
            else:
                supported = _check_cuda_success(result) > 0
            self._assist_support[key] = supported
        return self._assist_support[key]


_PAIRS: dict[tuple[int, GreenContextPolicy], GreenContextPair] = {}


def get_dispatch_sm_config(*, num_ranks: int) -> tuple[int, int]:
    """Resolve the requested and actual dispatch budget without creating a context."""
    requested = _get_requested_dispatch_sms(num_ranks)
    device = _check_cuda_success(cu.cuDeviceGet(torch.cuda.current_device()))
    _, dispatch = _get_sm_split(device, requested)
    return requested, dispatch.sm.smCount


def get_context(
    *, num_ranks: int, requested_dispatch_sms: int | None = None
) -> GreenContextPair:
    """Reuse the Green Context pair for the current CUDA context and dispatch policy."""
    policy = _resolve_policy(num_ranks, requested_dispatch_sms)
    key = (int(_check_cuda_success(cu.cuCtxGetCurrent())), policy)
    pair = _PAIRS.get(key)
    if pair is None:
        with COMPILE_LOCK:
            pair = _PAIRS.get(key)
            if pair is None:
                pair = _PAIRS[key] = GreenContextPair(policy)
    return pair
