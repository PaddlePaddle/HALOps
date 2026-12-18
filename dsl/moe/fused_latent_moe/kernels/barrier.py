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

"""Dispatch thread-group and grid synchronization."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Uint32, Uint64

from ..layout import SIGNAL_OFFSETS
from .ptx.memory import (
    atom_release_gpu_add_u32,
    ld_acquire_gpu_u32,
    ld_peer_param_u64,
)
from .ptx.utils import (
    device_trap,
    read_clock64,
)

DEFAULT_NVLINK_BARRIER_TIMEOUT_SECS = 3600
_WAIT_TIMEOUT_CYCLES = 60 * 2_000_000_000


@cute.jit
def sync_dispatch_threads() -> None:
    """Synchronize all threads in the dispatch CTA."""
    cute.arch.sync_threads()


@cute.jit
def grid_sync(
    signals: cute.Tensor,
    block: Uint32,
    tid: Uint32,
    num_sms: cutlass.Constexpr,
    counter_index: cutlass.Constexpr,
) -> None:
    """Reference high-bit tagged grid barrier; the counter survives replays."""
    sync_dispatch_threads()
    if tid == Uint32(0):
        counter = (
            signals.iterator + SIGNAL_OFFSETS["grid_sync_count"] // 4 + counter_index
        )
        increment = (
            (Uint32(0x80000000) - Uint32(num_sms - 1))
            if block == Uint32(0)
            else Uint32(1)
        )
        previous = atom_release_gpu_add_u32(counter, increment)
        current = previous
        start_clock = read_clock64()
        while ((current ^ previous) & Uint32(0x80000000)) == Uint32(0):
            current = ld_acquire_gpu_u32(counter)
            if ((current ^ previous) & Uint32(0x80000000)) == Uint32(0) and Uint64(
                read_clock64() - start_clock
            ) >= Uint64(_WAIT_TIMEOUT_CYCLES):
                cute.printf(
                    "fused latent MoE grid sync timeout: sm={} thread={} grid_sync_idx={} "
                    "old={} current={} expected_tag={}",
                    block,
                    tid,
                    counter_index,
                    previous,
                    current,
                    previous ^ Uint32(0x80000000),
                )
                device_trap()
    sync_dispatch_threads()


@cute.jit
def mapped_peer_base(
    peer_info: cute.Tensor, rank: Uint32, num_ranks: cutlass.Constexpr
) -> Uint64:
    """Reference SymBuffer::map(base, rank) using signed relative bytes."""
    base = ld_peer_param_u64(peer_info.iterator)
    if cutlass.const_expr(num_ranks > 1):
        base += ld_peer_param_u64(peer_info.iterator + Uint32(1) + rank)
    return base
