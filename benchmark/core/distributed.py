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

from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable, TypeVar

import torch
import torch.distributed as dist

from core.timing import TimingResult, bench_gpu_time

T = TypeVar("T")


def _run_rank(rank, init_method, bench_entry_func, backend_name, cases):
    cfg = cases[0]
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        "nccl",
        init_method=init_method,
        rank=rank,
        world_size=cfg["tp_size"],
        device_id=device,
        timeout=timedelta(seconds=cfg.get("timeout", 300)),
    )
    try:
        results = [] if rank == 0 else None
        for case in cases:
            result = bench_entry_func(
                case,
                backend_name,
                case.get("dry_run_iters", 10),
                case.get("repeat_iters", 50),
                case.get("cold_l2_cache", True),
                case.get("use_cuda_graph", False),
                case.get("timing_method", "event"),
            )
            if rank == 0:
                results.append(result)
        return results
    finally:
        dist.destroy_process_group()


def run_distributed_bench(
    bench_entry_func: Callable[..., T | None], backend_name: str, cases: list[dict]
) -> list[T]:
    """Run one config on a local NCCL group and return rank 0's results in order.

    The entry function has the same signature as in run_bench_for_backend.
    All ranks execute every case. Only rank 0 needs to return a result.
    """
    from torch.distributed.elastic.multiprocessing import (
        DefaultLogsSpecs,
        start_processes,
    )

    if not cases:
        return []
    cfg = cases[0]
    world = cfg["tp_size"]
    if world < 2 or any(case["tp_size"] != world for case in cases):
        raise ValueError("distributed cases must share the same tp_size > 1")
    if torch.cuda.device_count() < world:
        devices = ",".join(map(str, range(world)))
        raise ValueError(
            f"tp_size={world} requires {world} visible GPUs, use --gpu={devices}"
        )

    timeout = cfg.get("timeout", 300)
    with TemporaryDirectory() as tmp:
        rendezvous = (Path(tmp) / "store").as_uri()
        workers = start_processes(
            name=cfg.get("scenario", "benchmark"),
            entrypoint=_run_rank,
            args={
                rank: (rank, rendezvous, bench_entry_func, backend_name, cases)
                for rank in range(world)
            },
            envs={rank: {"OMP_NUM_THREADS": "1"} for rank in range(world)},
            logs_specs=DefaultLogsSpecs(log_dir=tmp),
        )
        try:
            result = workers.wait(timeout=timeout, period=0.1)
            if result is None:
                raise TimeoutError(f"TP{world} benchmark exceeded {timeout}s")
            if result.failures:
                raise RuntimeError(f"TP{world} benchmark failed: {result.failures}")
            return result.return_values[0]
        finally:
            workers.close()


def bench_distributed_gpu_time(
    fn: Callable, input_args: tuple, *, method: str = "event", **kwargs
) -> TimingResult | None:
    """Return each sample's maximum device time on rank 0 only."""
    timing = bench_gpu_time(
        fn, input_args, method=method, before_warmup=dist.barrier, **kwargs
    )
    # The slowest rank can change between samples. Reduce before the median.
    samples = torch.tensor(timing.device_us, device="cuda", dtype=torch.float32)
    dist.reduce(samples, dst=0, op=dist.ReduceOp.MAX)
    if dist.get_rank() != 0:
        return None
    timing.device_us = samples.tolist()
    return timing
