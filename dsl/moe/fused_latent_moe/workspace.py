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

"""Lifetime and tensor views of the symmetric expert-parallel workspace."""

from __future__ import annotations

from dataclasses import astuple, fields
import types
import weakref

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

from .heuristics import get_ring_tokens
from .layout import FusedLatentMoeBufferLayout, TOKEN_ALIGNMENT, align


_LIVE_BUFFERS = weakref.WeakValueDictionary()


class FusedLatentMoeSymmBuffer:
    """Symmetric workspace shared by the ranks. Serialize calls and retire captured
    graphs before destruction."""

    _views = (
        "x",
        "x_sf",
        "topk_idx",
        "topk_weights",
        "shared_l2_acts",
        "shared_l2_acts_fp8",
        "shared_l2_acts_sf",
        "l1_acts",
        "l1_acts_sf",
        "l2_acts",
        "l2_acts_sf",
        "routed_latent",
        "shared_output",
        "routed_latent_fp8",
        "routed_latent_sf",
        "front_logits",
    )

    def __init__(
        self,
        group: dist.ProcessGroup,
        num_experts: int,
        num_max_tokens_per_rank: int,
        num_topk: int,
        hidden: int,
        intermediate_hidden: int,
        mma_type: str = "fp8xfp4",
        activation: str = "situ",
        base=None,
        *,
        num_shared_experts: int,
        shared_hidden: int,
        shared_intermediate_hidden: int,
        split_feature_routing: bool = False,
    ):
        self.group = group
        self.router_splits = 2 if split_feature_routing else 1
        self.rank_idx = dist.get_rank(group=group)
        num_ranks = group.size()
        self.num_experts = num_experts
        self.num_topk = num_topk
        self.hidden, self.intermediate_hidden = hidden, intermediate_hidden
        self.num_shared_experts = num_shared_experts
        self.shared_hidden = shared_hidden
        self.shared_intermediate_hidden = shared_intermediate_hidden
        self.mma_type, self.activation = mma_type, activation
        config_error = None
        status = -2
        try:
            if mma_type != "fp8xfp4":
                raise ValueError("fused latent MoE requires fp8xfp4")
            if activation != "situ":
                raise ValueError("fused latent MoE requires activation='situ'")
            if base is not None and not isinstance(base, FusedLatentMoeSymmBuffer):
                raise ValueError(
                    "base must be a fused latent MoE-compatible FusedLatentMoeSymmBuffer"
                )
            if num_max_tokens_per_rank <= 0 or hidden <= 0 or intermediate_hidden <= 0:
                raise ValueError(
                    "fused latent MoE capacity and routed dimensions must be positive"
                )
            self.num_max_tokens_per_rank = align(
                num_max_tokens_per_rank, TOKEN_ALIGNMENT
            )
            num_sms = torch.cuda.get_device_properties(
                torch.cuda.current_device()
            ).multi_processor_count
            ring_tokens, sf_ring_tokens = get_ring_tokens(
                num_ranks,
                num_experts,
                self.num_max_tokens_per_rank,
                num_topk,
                hidden,
                intermediate_hidden,
                num_sms,
            )
            self.layout = FusedLatentMoeBufferLayout(
                num_ranks,
                num_experts,
                self.num_max_tokens_per_rank,
                num_topk,
                hidden,
                intermediate_hidden,
                ring_tokens,
                sf_ring_tokens,
                num_shared_experts,
                shared_hidden,
                shared_intermediate_hidden,
                self.router_splits,
            )
            if base is None:
                from dsl.moe.fused_latent_moe.runtime import get_dispatch_sm_config

                status = -1
                self._requested_dispatch_sms, self._dispatch_sms = (
                    get_dispatch_sm_config(num_ranks=num_ranks)
                )
                status = -2
                if num_ranks > 1:
                    local_config = torch.tensor(
                        (self._dispatch_sms, *astuple(self.layout)),
                        dtype=torch.int64,
                        device="cuda",
                    )
        except (ValueError, RuntimeError, TypeError, ArithmeticError) as exc:
            if base is not None or num_ranks == 1:
                raise
            config_error = exc

        if base is None:
            if num_ranks > 1:
                if config_error is not None:
                    values = (status,) + (0,) * len(fields(FusedLatentMoeBufferLayout))
                    local_config = torch.tensor(
                        values, dtype=torch.int64, device="cuda"
                    )
                group_configs = torch.empty(
                    (num_ranks, local_config.numel()),
                    dtype=local_config.dtype,
                    device=local_config.device,
                )
                dist.all_gather(list(group_configs.unbind()), local_config, group=group)
                configs = group_configs.tolist()
                invalid_layouts = [
                    rank for rank, config in enumerate(configs) if config[0] == -2
                ]
                invalid_dispatch = [
                    rank for rank, config in enumerate(configs) if config[0] == -1
                ]
                if invalid_layouts:
                    message = f"fused latent MoE workspace configuration failed on group ranks {invalid_layouts}"
                    if invalid_dispatch:
                        message += f"; dispatch SM configuration failed on group ranks {invalid_dispatch}"
                    raise ValueError(message) from config_error
                if invalid_dispatch:
                    raise ValueError(
                        f"fused latent MoE dispatch SM configuration failed on group ranks {invalid_dispatch}"
                    ) from config_error
                counts = [config[0] for config in configs]
                if any(count != counts[0] for count in counts):
                    raise ValueError(
                        f"fused latent MoE dispatch SM count must match on all ranks; got {counts}"
                    )
                mismatched_ranks = [
                    rank
                    for rank, config in enumerate(configs)
                    if config[1:] != configs[0][1:]
                ]
                if mismatched_ranks:
                    raise ValueError(
                        f"fused latent MoE workspace layout differs from group rank 0 on ranks {mismatched_ranks}"
                    )
            allocator = torch if num_ranks == 1 else symm_mem
            self.buffer = allocator.empty(
                self.layout.nbytes, dtype=torch.int8, device="cuda"
            )
            self.handle = (
                types.SimpleNamespace(buffer_ptrs=[self.buffer.data_ptr()])
                if group.size() == 1
                else symm_mem.rendezvous(self.buffer, group=group)
            )
            self._bind_peers("symmetric")
            self.buffer.zero_()
            group.barrier().wait()
            torch.cuda.synchronize()
        else:
            if base.buffer is None or base.handle is None or base.group is not group:
                raise ValueError("base must be a live allocation in the same group")
            for name in (
                "num_experts",
                "num_max_tokens_per_rank",
                "num_topk",
                "hidden",
                "intermediate_hidden",
                "num_shared_experts",
                "shared_hidden",
                "shared_intermediate_hidden",
                "mma_type",
                "activation",
                "router_splits",
            ):
                if getattr(base, name) != getattr(self, name):
                    raise ValueError(f"incompatible base: {name}")
            if self.layout != base.layout:
                raise ValueError("incompatible base: fused latent MoE workspace layout")
            if self.layout.nbytes > base.buffer.nbytes:
                raise ValueError("base allocation too small")
            self._requested_dispatch_sms = base._requested_dispatch_sms
            self._dispatch_sms = base._dispatch_sms
            self.buffer, self.handle = base.buffer, base.handle
            self._bind_peers("base")
        views = self.layout.views
        for name in self._views:
            setattr(self, name, self._tensor_view(views[name]))
        _LIVE_BUFFERS[id(self)] = self

    def _bind_peers(self, source):
        addresses = tuple(map(int, self.handle.buffer_ptrs))
        if (
            len(addresses) != self.group.size()
            or any(ptr <= 0 or ptr % 16 for ptr in addresses)
            or addresses[self.rank_idx] != self.buffer.data_ptr()
        ):
            raise RuntimeError(f"{source} rendezvous returned invalid peer addresses")
        self.peer_addresses = addresses

    def _tensor_view(self, spec):
        if not spec.nbytes:
            return None
        raw = self.buffer.narrow(0, spec.offset, spec.nbytes).view(
            getattr(torch, spec.dtype)
        )
        return (
            raw.as_strided(spec.shape, spec.stride)
            if spec.stride
            else raw.view(spec.shape)
        )

    def destroy(self):
        if self.buffer is not None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "destroy fused latent MoE workspaces outside stream capture"
                )
            pointer = self.buffer.data_ptr()
            shared = any(
                other is not self
                and other.buffer is not None
                and other.buffer.data_ptr() == pointer
                for other in tuple(_LIVE_BUFFERS.values())
            )
            if not shared:
                from dsl.moe.fused_latent_moe.launch import drop_workspace_graphs

                drop_workspace_graphs(pointer)
        _LIVE_BUFFERS.pop(id(self), None)
        for name in self._views:
            setattr(self, name, None)
        self.peer_addresses = self.handle = self.buffer = self.group = None


def get_symm_buffer_for_fused_latent_moe(
    group: dist.ProcessGroup,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    mma_type: str = "fp8xfp4",
    activation: str = "situ",
    *,
    num_shared_experts: int,
    shared_hidden: int,
    shared_intermediate_hidden: int,
    split_feature_routing: bool = False,
) -> FusedLatentMoeSymmBuffer:
    return FusedLatentMoeSymmBuffer(
        group,
        num_experts,
        num_max_tokens_per_rank,
        num_topk,
        hidden,
        intermediate_hidden,
        mma_type,
        activation,
        num_shared_experts=num_shared_experts,
        shared_hidden=shared_hidden,
        shared_intermediate_hidden=shared_intermediate_hidden,
        split_feature_routing=split_feature_routing,
    )
