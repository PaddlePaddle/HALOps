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
from typing import Callable, NamedTuple
import re
import torch
import torch.distributed as dist


class RefcheckResult(NamedTuple):
    """Per-backend correctness check result against a reference backend.

    Attributes:
        passed: Whether the output matches the reference within atol/rtol.
        max_atol: Maximum absolute difference vs reference.
        avg_atol: Mean absolute difference vs reference.
        max_rtol: Maximum relative difference vs reference.
        avg_rtol: Mean relative difference vs reference.
        mismatch_pct: Percentage of elements exceeding tolerance (from assert_close).
    """

    passed: bool
    max_atol: float | None = None
    avg_atol: float | None = None
    max_rtol: float | None = None
    avg_rtol: float | None = None
    mismatch_pct: float | None = None


def _run_and_flatten(
    name: str, run_fn: Callable, inp_dict: dict
) -> torch.Tensor | None:
    """Run a backend and return its flattened float-CPU output, None on error."""
    try:
        out = run_fn(inp_dict)
        torch.cuda.synchronize()
        return out.float().cpu().reshape(-1)
    except Exception as e:
        print(f"[REFCHECK] {name}: run failed -- {e}")
        return None


def _compare_to_reference(
    name: str,
    reference_name: str | None,
    out_flat: torch.Tensor,
    reference_out: torch.Tensor,
    atol: float,
    rtol: float,
    report: bool = True,
) -> RefcheckResult:
    """Compare a candidate output against the reference into a RefcheckResult."""
    diff = (out_flat - reference_out).abs()
    max_atol = diff.max().item()
    avg_atol = diff.mean().item()
    rel_diff = diff / reference_out.abs().clamp(min=1e-12)
    max_rtol = rel_diff.max().item()
    avg_rtol = rel_diff.mean().item()

    try:
        torch.testing.assert_close(out_flat, reference_out, atol=atol, rtol=rtol)
        passed, mismatch_pct = True, 0.0
    except AssertionError as e:
        msg = str(e)
        m = re.search(r"Mismatched elements: \d+ / \d+ \(([\d.]+)%\)", msg)
        mismatch_pct = float(m.group(1)) if m else 100.0
        summary = " | ".join(
            ln.strip() for ln in msg.strip().splitlines() if ln.strip()
        )
        if report:
            print(
                f"[WARN] {name} vs {reference_name}: max_atol={max_atol:.6f}, "
                f"avg_atol={avg_atol:.6f}, max_rtol={max_rtol:.6f}, "
                f"avg_rtol={avg_rtol:.6f}, {summary}"
            )
        passed = False
    return RefcheckResult(
        passed=passed,
        max_atol=max_atol,
        avg_atol=avg_atol,
        max_rtol=max_rtol,
        avg_rtol=avg_rtol,
        mismatch_pct=mismatch_pct,
    )


def _reduce_refcheck_result(
    result: RefcheckResult, device: torch.device
) -> RefcheckResult | None:
    passed = torch.tensor([int(result.passed)], dtype=torch.int32, device=device)
    dist.all_reduce(passed, op=dist.ReduceOp.MIN)

    max_values = torch.tensor(
        [result.max_atol or 0.0, result.max_rtol or 0.0],
        dtype=torch.float64,
        device=device,
    )
    dist.all_reduce(max_values, op=dist.ReduceOp.MAX)

    mean_values = torch.tensor(
        [
            result.avg_atol or 0.0,
            result.avg_rtol or 0.0,
            result.mismatch_pct or 0.0,
        ],
        dtype=torch.float64,
        device=device,
    )
    dist.all_reduce(mean_values, op=dist.ReduceOp.SUM)

    if dist.get_rank() != 0:
        return None
    world = dist.get_world_size()
    return RefcheckResult(
        passed=bool(passed.item()),
        max_atol=float(max_values[0].item()),
        avg_atol=float(mean_values[0].item() / world),
        max_rtol=float(max_values[1].item()),
        avg_rtol=float(mean_values[1].item() / world),
        mismatch_pct=float(mean_values[2].item() / world),
    )


def _outputs_are_replicated(output: torch.Tensor) -> bool:
    ndim = torch.tensor([output.dim()], dtype=torch.int64, device=output.device)
    ndim_min = ndim.clone()
    ndim_max = ndim.clone()
    dist.all_reduce(ndim_min, op=dist.ReduceOp.MIN)
    dist.all_reduce(ndim_max, op=dist.ReduceOp.MAX)
    if ndim_min.item() != ndim_max.item():
        return False

    if output.dim():
        shape = torch.tensor(output.shape, dtype=torch.int64, device=output.device)
        shape_min = shape.clone()
        shape_max = shape.clone()
        dist.all_reduce(shape_min, op=dist.ReduceOp.MIN)
        dist.all_reduce(shape_max, op=dist.ReduceOp.MAX)
        if not torch.equal(shape_min, shape_max):
            return False

    reference = output.clone()
    dist.broadcast(reference, src=0)
    same = torch.tensor(
        [int(output.eq(reference).all())], dtype=torch.int32, device=output.device
    )
    dist.all_reduce(same, op=dist.ReduceOp.MIN)
    return bool(same.item())


def _check_output(
    name: str,
    reference_name: str,
    output: torch.Tensor,
    reference_fn: Callable[[], torch.Tensor],
    *,
    refcheck: bool = True,
    eager_fn: Callable[[], torch.Tensor] | None = None,
    atol: float = 1e-2,
    rtol: float = 1e-2,
    require_replicated: bool = False,
) -> RefcheckResult | None:
    """Compare each rank's output with its rank-local distributed reference.

    The reference function runs on every rank and returns the expected output
    for that rank. TP references usually return the same full tensor on every
    rank; EP references may return different rank-local tensors.
    """
    checks = torch.ones(2, dtype=torch.int32, device=output.device)
    checks[0] = torch.isfinite(output).all()
    if refcheck and eager_fn is not None:
        # Eager may overwrite the same buffer that holds the replay result.
        output = output.clone()
        eager = eager_fn()
        checks[1] = output.shape == eager.shape and output.eq(eager).all()

    # All ranks must agree before entering the next collective or raising.
    dist.all_reduce(checks, op=dist.ReduceOp.MIN)
    finite, matches = checks.tolist()
    if not finite:
        raise RuntimeError(f"{name}: non-finite distributed output")
    if not matches:
        raise RuntimeError(f"{name}: CUDA Graph replay differs from eager output")
    if require_replicated and not _outputs_are_replicated(output):
        raise RuntimeError(f"{name}: outputs differ across ranks")
    if not refcheck:
        return None

    expected = reference_fn()
    reference_present = torch.tensor(
        [int(expected is not None)], dtype=torch.int32, device=output.device
    )
    dist.all_reduce(reference_present, op=dist.ReduceOp.MIN)
    if not reference_present.item():
        raise RuntimeError(f"{reference_name}: missing rank-local reference output")

    reference_finite = torch.isfinite(expected).all()
    finite = torch.tensor(
        [int(reference_finite)], dtype=torch.int32, device=output.device
    )
    dist.all_reduce(finite, op=dist.ReduceOp.MIN)
    if not finite.item():
        raise RuntimeError(f"{reference_name}: non-finite rank-local reference output")

    if output.shape != expected.shape:
        local = RefcheckResult(passed=False, mismatch_pct=100.0)
    else:
        local = _compare_to_reference(
            name,
            reference_name,
            output.float().cpu().flatten(),
            expected.float().cpu().flatten(),
            atol,
            rtol,
            report=False,
        )
    result = _reduce_refcheck_result(local, output.device)
    if result is not None and not result.passed:
        print(
            f"[WARN] {name} vs {reference_name}: max_atol={result.max_atol:.6f}, "
            f"avg_atol={result.avg_atol:.6f}, max_rtol={result.max_rtol:.6f}, "
            f"avg_rtol={result.avg_rtol:.6f}, rank-local comparison failed"
        )
    return result


def check_distributed_output(
    name: str,
    reference_name: str,
    output: torch.Tensor,
    reference_fn: Callable[[], torch.Tensor],
    *,
    refcheck: bool = True,
    eager_fn: Callable[[], torch.Tensor] | None = None,
    atol: float = 1e-2,
    rtol: float = 1e-2,
) -> RefcheckResult | None:
    """Compare each rank's output with its rank-local reference."""
    return _check_output(
        name,
        reference_name,
        output,
        reference_fn,
        refcheck=refcheck,
        eager_fn=eager_fn,
        atol=atol,
        rtol=rtol,
    )


def check_replicated_output(
    name: str,
    reference_name: str,
    output: torch.Tensor,
    reference_fn: Callable[[], torch.Tensor],
    *,
    refcheck: bool = True,
    eager_fn: Callable[[], torch.Tensor] | None = None,
    atol: float = 1e-2,
    rtol: float = 1e-2,
) -> RefcheckResult | None:
    """Compare rank-local references and require identical rank outputs."""
    return _check_output(
        name,
        reference_name,
        output,
        reference_fn,
        refcheck=refcheck,
        eager_fn=eager_fn,
        atol=atol,
        rtol=rtol,
        require_replicated=True,
    )


def run_refcheck(
    backend_names: list[str],
    run_fns: dict[str, Callable],
    inp_dicts: dict[str, dict],
    atol: float = 1e-2,
    rtol: float = 1e-2,
    print_detail: bool = False,
) -> dict[str, RefcheckResult]:
    """
    run_fns:   {backend_name: fn}  -- fn(inp_dict) -> Tensor
    inp_dicts: {backend_name: inp_dict}
    Returns {backend_name: RefcheckResult}.
    """
    reference_out: torch.Tensor | None = None
    reference_name: str | None = None
    results: dict[str, RefcheckResult] = {}

    for name in backend_names:
        out_flat = _run_and_flatten(name, run_fns[name], inp_dicts[name])
        if out_flat is None:
            results[name] = RefcheckResult(passed=False)
            continue

        if torch.isnan(out_flat).any() or torch.isinf(out_flat).any():
            print(f"[REFCHECK] {name}: output contains NaN/Inf -- fail")
            results[name] = RefcheckResult(passed=False)
            continue

        if reference_out is None:
            # Degenerate reference guard: if every element is within atol of
            # zero, the reference backend produced an all-zero / near-zero
            # tensor and any comparison against it is meaningless. Flag every
            # backend as failed with a sentinel mismatch of 200%.
            if out_flat.abs().max().item() < atol:
                print(
                    f"[REFCHECK] reference '{name}' output is degenerate "
                    f"(all |values| < atol={atol}); marking all backends failed"
                )
                results = {
                    n: RefcheckResult(passed=False, mismatch_pct=200.0)
                    for n in backend_names
                }
                break
            reference_out, reference_name = out_flat, name
            results[name] = RefcheckResult(passed=True)
            continue

        if out_flat.numel() != reference_out.numel():
            print(
                f"[WARN] {name} vs {reference_name}: shape mismatch, "
                f"numel {out_flat.numel()} vs {reference_out.numel()}"
            )
            results[name] = RefcheckResult(passed=False)
            continue

        results[name] = _compare_to_reference(
            name, reference_name, out_flat, reference_out, atol, rtol
        )

    if print_detail:
        print(f"refcheck results: {results}")
    return results
