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

import math
from dataclasses import dataclass
from functools import partial
from itertools import product

import torch
import torch.distributed as dist

from core.distributed import bench_distributed_gpu_time, run_distributed_bench
from core.metrics import BenchmarkMetrics, compute_moe_metrics
from core.output import (
    MoeRowResult,
    append_moe_csv,
    print_scenario_header,
    print_table_header,
    print_table_row,
)
from core.refcheck import (
    RefcheckResult,
    check_replicated_output,
    run_refcheck,
)
from core.runner import (
    expand_batch_sizes,
    run_bench_for_backend,
    run_refcheck_cross_backends,
)
from core.timing import TimingResult, bench_gpu_time
from kernel.moe.backends.golden import (
    _dequant_weight,
    _route,
    run_mega_ll_moe_golden,
)
from kernel.moe.backends.halops import run_mega_ll_moe


MOE_MODES = ("w8a8-blockwise", "w8a8-mxfp8", "w4a8-mxfp4")
MOE_REFERENCES = {
    "golden": run_mega_ll_moe_golden,
    "quantized": partial(run_mega_ll_moe_golden, quantized=True),
}
MOE_SHAPE = dict(
    hidden_size=4096, intermediate_size=512, latent_size=2048, num_experts=512
)


@dataclass
class MoeInput:
    """Inputs with quantized weights and scales before layout conversion."""

    input: torch.Tensor
    weights: dict[str, torch.Tensor]
    options: dict
    routing: dict[str, torch.Tensor | None]


@dataclass
class MoeBenchmarkResult:
    timing: TimingResult
    bytes_io: int
    active_experts: int | None = None
    check: RefcheckResult | None = None


def _validate_config(cfg: dict) -> dict:
    options = {
        **MOE_SHAPE,
        "batch_size": 1,
        "top_k": 8,
        "tp_size": 1,
        "quant_mode": "w8a8-blockwise",
        "latent_dtype": "fp8",
        "scoring_func": "sigmoid",
        "renormalize": True,
        "routed_use_swizzle": True,
        "shared_use_swizzle": True,
        "latent_use_swizzle": False,
        "activation": "silu",
        "situ_beta": 4.0,
        "situ_linear_beta": 25.0,
        "eps": 1e-5,
        "grid_cap": 0,
        "seed": 0,
        "routing": "bias+perexpert",
        "refcheck_reference": "golden",
        **cfg,
    }
    for name, value in MOE_SHAPE.items():
        if options[name] != value:
            raise ValueError(f"MegaLLMoE requires {name}={value}")
    parts = set(filter(None, str(options["routing"]).split("+")))
    if not parts <= {"bias", "perexpert"}:
        raise ValueError(
            f"routing must combine 'bias' and 'perexpert', got {options['routing']!r}"
        )
    if options["tp_size"] not in (1, 4):
        raise ValueError("MegaLLMoE requires tp_size=1 or 4")
    if (
        not isinstance(options["batch_size"], int)
        or not 1 <= options["batch_size"] <= 32
    ):
        raise ValueError("batch_size (tokens) must be an integer in [1, 32]")
    if not isinstance(options["top_k"], int) or not 1 <= options["top_k"] <= 10:
        raise ValueError("top_k must be an integer in [1, 10]")
    if options["quant_mode"] not in MOE_MODES:
        raise ValueError(f"quant_mode must be one of {MOE_MODES}")
    if options["refcheck_reference"] not in MOE_REFERENCES:
        raise ValueError("MoE refcheck_reference must be golden or quantized")
    if (
        options["refcheck_reference"] == "quantized"
        and options["quant_mode"] == "w8a8-blockwise"
    ):
        raise ValueError("quantized reference requires w8a8-mxfp8 or w4a8-mxfp4")
    latent_dtype = options["latent_dtype"]
    if latent_dtype == "fp8":
        options["latent_dtype"] = "fp8"
    elif latent_dtype in ("bf16", "bfloat16"):
        options["latent_dtype"] = "bf16"
    else:
        raise ValueError("latent_dtype must be 'fp8' or 'bf16'")
    if options["scoring_func"] not in ("sigmoid", "softmax"):
        raise ValueError("scoring_func must be sigmoid or softmax")
    if options["activation"] not in ("silu", "situ"):
        raise ValueError("activation must be silu or situ")
    if not isinstance(options["renormalize"], bool):
        raise ValueError("renormalize must be a boolean")
    for name in (
        "routed_use_swizzle",
        "shared_use_swizzle",
        "latent_use_swizzle",
    ):
        if not isinstance(options[name], bool):
            raise ValueError(f"{name} must be a boolean")
    if not all(
        math.isfinite(options[key]) for key in ("eps", "situ_beta", "situ_linear_beta")
    ):
        raise ValueError("eps, situ_beta and situ_linear_beta must be finite")
    if options["eps"] <= 0 or options["grid_cap"] < 0:
        raise ValueError("eps must be positive and grid_cap must be nonnegative")
    return options


@torch.no_grad()
def _build_inputs(cfg: dict) -> MoeInput:
    options = _validate_config(cfg)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(options["seed"])
    # All ranks share tokens, routing, latent projections and norm weights.
    experts = generator
    if options["tp_size"] > 1:
        experts = torch.Generator(device=device).manual_seed(
            options["seed"] + 100 + dist.get_rank()
        )

    def normal(shape, scale=1.0, gen=None):
        return torch.randn(
            shape,
            device=device,
            dtype=torch.bfloat16,
            generator=generator if gen is None else gen,
        ).mul_(scale)

    h, n, z, e = (options[key] for key in MOE_SHAPE)
    x = normal((options["batch_size"], h))
    weights = {
        "router_weight": normal((2 * e, h), h**-0.5),
        "expert_up_weights": normal((e, 2 * n, z), z**-0.5, experts),
        "expert_down_weights": normal((e, z, n), n**-0.5, experts),
        "shared_up_weight": normal((2 * n, h), h**-0.5, experts),
        "shared_down_weight": normal((h, n), n**-0.5, experts),
        "latent_down_weight": normal((z, h), h**-0.5),
        "latent_up_weight": normal((h, z), z**-0.5),
        "tail_norm_weight": normal((z,), 0.1).add_(1.0),
    }
    # Router steering stays neutral: a zero bias keeps the selection (and the
    # active-expert count) unchanged, a unit scale keeps the combine weights.
    parts = set(filter(None, str(options["routing"]).split("+")))
    routing = {
        "correction_bias": (torch.zeros(e, device=device) if "bias" in parts else None),
        "per_expert_scale": (
            torch.ones(e, device=device) if "perexpert" in parts else None
        ),
    }
    return MoeInput(x, _quantize_weights(weights, options), options, routing)


def _quant_fp8_blockwise(weight: torch.Tensor, power_of_two=False):
    """Quantize 128x128 blocks, optionally rounding scales up to powers of two."""
    rows, cols = weight.shape[-2:]
    blocks = weight.float().reshape(
        *weight.shape[:-2], rows // 128, 128, cols // 128, 128
    )
    scale = blocks.abs().amax(dim=(-3, -1), keepdim=True).clamp_min(1e-12) / 448.0
    if power_of_two:
        scale = torch.exp2(torch.ceil(torch.log2(scale)))
    quant = (blocks / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return quant.reshape_as(weight), scale.squeeze(-3).squeeze(-1).contiguous()


@torch.no_grad()
def _quantize_weights(weights: dict, options: dict) -> dict:
    from halops import group_wise_quant

    quant_mode = options["quant_mode"]

    quantized = {}
    for name, weight in weights.items():
        if name in ("router_weight", "tail_norm_weight"):
            quantized[name] = weight
            continue
        if (
            name in ("latent_down_weight", "latent_up_weight")
            and options["latent_dtype"] == "bf16"
        ):
            quant, scale = weight.contiguous(), None
        elif name == "latent_up_weight":
            if quant_mode == "w8a8-blockwise":
                quant, scale = _quant_fp8_blockwise(weight, power_of_two=True)
            else:
                quant, scale = group_wise_quant(
                    weight.flatten(0, -2),
                    mode="w8a8-mxfp8",
                    use_swizzle=options["latent_use_swizzle"],
                )
                quant = quant.reshape(*weight.shape[:-1], quant.shape[-1])
                scale = scale.reshape(*weight.shape[:-1], weight.shape[-1] // 32)
        elif quant_mode == "w8a8-blockwise":
            quant, scale = _quant_fp8_blockwise(weight)
        else:
            mode = (
                "w4a4-mxfp4"
                if name.startswith("expert_") and quant_mode == "w4a8-mxfp4"
                else "w8a8-mxfp8"
            )
            if name == "latent_down_weight":
                use_swizzle = options["latent_use_swizzle"]
            elif name in ("shared_up_weight", "expert_up_weights"):
                # The up scale tables are packed with the interleaved rows, so
                # they must come from the SfAtom form.
                use_swizzle = True
            elif name.startswith("shared_"):  # shared_down_weight
                use_swizzle = options["shared_use_swizzle"]
            else:  # expert_down_weights
                use_swizzle = options["routed_use_swizzle"]
            quant, scale = group_wise_quant(
                weight.flatten(0, -2), mode=mode, use_swizzle=use_swizzle
            )
            quant = quant.reshape(*weight.shape[:-1], quant.shape[-1])
            scale = scale.reshape(*weight.shape[:-1], weight.shape[-1] // 32)
        quantized[name] = quant
        quantized[name + "_scale"] = scale
    return quantized


@torch.no_grad()
def adapt_halops(raw: MoeInput) -> dict:
    from halops import get_workspace_for_moe, transform_weights_for_moe

    quantized = dict(raw.weights)
    (
        quantized["expert_up_weights"],
        quantized["expert_up_weights_scale"],
        quantized["shared_up_weight"],
        quantized["shared_up_weight_scale"],
    ) = transform_weights_for_moe(
        quantized["expert_up_weights"],
        quantized["expert_up_weights_scale"],
        quantized["shared_up_weight"],
        quantized["shared_up_weight_scale"],
    )
    tp_size = raw.options["tp_size"]
    group_name = dist.group.WORLD.group_name if tp_size > 1 else None
    rank = dist.get_rank() if tp_size > 1 else 0
    return {
        **raw.options,
        **quantized,
        **raw.routing,
        "input": raw.input,
        "out": torch.empty_like(raw.input),
        "num_router_gates": 2,
        "workspace": get_workspace_for_moe(
            raw.input.size(0),
            group_name,
            rank,
            tp_size,
            hidden_size=raw.options["hidden_size"],
            intermediate_size=raw.options["intermediate_size"],
            latent_size=raw.options["latent_size"],
            num_experts=raw.options["num_experts"],
        ),
    }


@torch.no_grad()
def _active_experts(raw: MoeInput) -> int:
    return int(
        _route(
            {
                **raw.options,
                **raw.routing,
                "input_bf16": raw.input,
                "router_weight_fp32": raw.weights["router_weight"].float(),
                "num_router_gates": 2,
            }
        )[1]
        .unique()
        .numel()
    )


@torch.no_grad()
def adapt_golden(raw: MoeInput) -> dict:
    weights = {}
    for name, weight in raw.weights.items():
        if name.endswith("_scale"):
            continue
        if name in ("router_weight", "tail_norm_weight"):
            weights[name] = weight
        elif (
            name in ("latent_down_weight", "latent_up_weight")
            and raw.options["latent_dtype"] == "bf16"
        ):
            weights[name] = weight
        else:
            scale_name = name + "_scale"
            if name in ("latent_down_weight", "latent_up_weight"):
                sfatom = raw.options["latent_use_swizzle"]
            elif name in ("shared_up_weight", "expert_up_weights"):
                # The up scale tables are packed with the interleaved rows.
                sfatom = True
            elif name.startswith("shared_"):  # shared_down_weight
                sfatom = raw.options["shared_use_swizzle"]
            else:  # expert_down_weights
                sfatom = raw.options["routed_use_swizzle"]
            weights[name] = _dequant_weight(
                weight, raw.weights[scale_name], sfatom=sfatom
            )
    return {
        **raw.options,
        **raw.routing,
        **weights,
        "input_bf16": raw.input,
        "router_weight_fp32": raw.weights["router_weight"].float(),
        "num_router_gates": 2,
    }


def _get_backends(names):
    registry = {
        "halops": (adapt_halops, run_mega_ll_moe),
        "golden": (adapt_golden, run_mega_ll_moe_golden),
    }
    unknown = set(names) - registry.keys()
    if unknown:
        raise ValueError(f"unknown MoE backends: {sorted(unknown)}")
    return {name: registry[name] for name in names}


@torch.no_grad()
def _refcheck_entry(
    cfg, ordered_names, refcheck_reference, refcheck_atol=1e-2, refcheck_rtol=1e-2
):
    """Subprocess entry for the refcheck: every backend against the reference."""
    options = _validate_config({**cfg, "refcheck_reference": refcheck_reference})
    ordered = [refcheck_reference] + [
        name for name in ordered_names if name != refcheck_reference
    ]
    backends = _get_backends(ordered[1:])
    backends[refcheck_reference] = (adapt_golden, MOE_REFERENCES[refcheck_reference])
    raw = _build_inputs({**cfg, **options})
    results = run_refcheck(
        ordered,
        {name: run for name, (_, run) in backends.items()},
        {name: adapt(raw) for name, (adapt, _) in backends.items()},
        atol=refcheck_atol,
        rtol=refcheck_rtol,
    )
    # The generic runner can promote the next backend if the reference failed.
    # A HALOps self-comparison cannot validate the selected MoE reference.
    if not results[refcheck_reference].passed:
        return {name: results[refcheck_reference] for name in ordered}
    return results


def _bytes_io(inputs: dict, num_experts: int, name: str, unique_experts: int) -> int:
    """Per-GPU bytes touched: the weights it reads plus the input and output."""
    bytes_io = inputs["input"].numel() * inputs["input"].element_size() * 2
    for key, value in inputs.items():
        if not isinstance(value, torch.Tensor) or "weight" not in key:
            continue
        if name == "golden" and key == "router_weight":
            continue
        count = value.numel()
        if key.startswith("expert_"):
            count = count // num_experts * unique_experts
        bytes_io += count * value.element_size()
    return bytes_io


@torch.no_grad()
def _bench_entry(
    cfg, name, dry_run_iters, repeat_iters, cold_l2_cache, use_cuda_graph, timing_method
) -> MoeBenchmarkResult | None:
    """Subprocess entry: build inputs, adapt, bench a single backend."""
    options = _validate_config(cfg)
    raw = _build_inputs({**cfg, **options})
    adapt_fn, run_fn = _get_backends([name])[name]
    inputs = adapt_fn(raw)
    tp = options["tp_size"] > 1
    if not tp:
        active_experts = _active_experts(raw)
        del raw
    measure = bench_distributed_gpu_time if tp else bench_gpu_time
    timing = measure(
        run_fn,
        (inputs,),
        dry_run_iters=dry_run_iters,
        repeat_iters=repeat_iters,
        cold_l2_cache=cold_l2_cache,
        use_cuda_graph=use_cuda_graph,
        method=timing_method,
        calls_per_graph=options.get("calls_per_graph", 1),
    )
    check = None
    if tp:
        reference = options["refcheck_reference"]
        check = check_replicated_output(
            name,
            reference,
            inputs["out"],
            reference_fn=lambda: MOE_REFERENCES[reference](adapt_golden(raw)),
            refcheck=options.get("refcheck", True),
            eager_fn=(lambda: run_fn(inputs)) if use_cuda_graph else None,
            atol=options.get("refcheck_atol", 0.15),
            rtol=options.get("refcheck_rtol", 0.15),
        )
        if dist.get_rank() != 0:
            return None
        active_experts = _active_experts(raw)
    bytes_io = _bytes_io(inputs, options["num_experts"], name, active_experts)
    return MoeBenchmarkResult(timing, bytes_io, active_experts, check)


def run_scenario(cfg: dict) -> None:
    """Benchmark the full fused operator on one GPU or a local TP group."""
    latent_dtypes = cfg.get("latent_dtype", "fp8")
    if isinstance(latent_dtypes, (list, tuple)):
        if not latent_dtypes:
            raise ValueError("latent_dtype list must not be empty")
        for latent_dtype in latent_dtypes:
            run_scenario({**cfg, "latent_dtype": latent_dtype})
        return
    backend_names = list(dict.fromkeys(cfg.get("backends", ["halops"])))
    _get_backends(backend_names)
    if not backend_names:
        raise ValueError("backends must not be empty")
    backend_names.sort(key=lambda name: name != "halops")
    tp4 = cfg.get("tp_size", 1) == 4
    method = cfg.get("timing_method", "event" if tp4 else "profiler")
    if tp4 and backend_names != ["halops"]:
        raise ValueError("TP4 benchmarks only the halops backend")
    if cfg.get("dry_run_iters", 10) < 1 or cfg.get("repeat_iters", 50) < 1:
        raise ValueError("dry_run_iters and repeat_iters must be positive")
    cases = [
        _validate_config({**batch_cfg, "top_k": k, "quant_mode": mode})
        for mode, batch_cfg, k in product(
            cfg.get("quant_modes", [cfg.get("quant_mode", "w8a8-blockwise")]),
            expand_batch_sizes(cfg),
            cfg.get("top_k_list", [cfg.get("top_k", 8)]),
        )
    ]
    if not cases:
        raise ValueError("MoE case lists must not be empty")
    tp_results = run_distributed_bench(_bench_entry, "halops", cases) if tp4 else None
    failed = []
    for case_index, local in enumerate(cases):
        top_k = local["top_k"]
        do_refcheck = local.get("refcheck", True)
        results = {}
        if do_refcheck and "halops" in backend_names and not tp4:
            results = run_refcheck_cross_backends(
                _refcheck_entry,
                local,
                backend_names,
                local["refcheck_reference"],
                refcheck_atol=local.get("refcheck_atol", 0.15),
                refcheck_rtol=local.get("refcheck_rtol", 0.15),
                use_subprocess=local.get("use_subprocess", True),
                timeout=local.get("timeout", 300),
            )
        baseline_us = 0.0
        for index, name in enumerate(backend_names):
            if tp_results is not None:
                status, timing = "OK", tp_results[case_index]
            else:
                status, timing = run_bench_for_backend(
                    _bench_entry,
                    name,
                    local,
                    local.get("dry_run_iters", 10),
                    local.get("repeat_iters", 50),
                    local.get("cold_l2_cache", True),
                    local.get("use_cuda_graph", False),
                    method,
                    use_subprocess=local.get("use_subprocess", True),
                    timeout=local.get("timeout", 300),
                )
            metrics = BenchmarkMetrics()
            if status == "OK":
                metrics = compute_moe_metrics(
                    timing.timing,
                    local["batch_size"],
                    top_k,
                    **MOE_SHAPE,
                    dtype_bytes=2 if name == "golden" else 1,
                    baseline_us=baseline_us,
                    gpu_type=local.get("gpu_type", "sm100"),
                    bytes_io=timing.bytes_io,
                )
                if name == "halops":
                    baseline_us = metrics.median_us
            check = timing.check if timing and timing.check else results.get(name)
            if status != "OK":
                failed.append(
                    f"tokens={local['batch_size']}, top_k={top_k}, {name}: {status}"
                )
            row = MoeRowResult(
                scenario="mega_ll_moe",
                backend=name,
                tokens=local["batch_size"],
                top_k=top_k,
                **MOE_SHAPE,
                active_experts=timing.active_experts if timing else None,
                tp_size=local["tp_size"],
                quant_mode=local["quant_mode"],
                dtype=local["latent_dtype"],
                activation=local["activation"],
                scoring_func=local["scoring_func"],
                renormalize=local["renormalize"],
                grid_cap=local["grid_cap"],
                use_cuda_graph=local.get("use_cuda_graph", False),
                metrics=metrics,
                refcheck_pass=check.passed if check else None,
                case_tag=local.get("case_tag", ""),
                status=status,
                mismatch_pct=check.mismatch_pct if check else None,
                max_atol=check.max_atol if check else None,
                avg_atol=check.avg_atol if check else None,
                refcheck_reference=local["refcheck_reference"],
                refcheck_atol=local.get("refcheck_atol", 0.15),
                refcheck_rtol=local.get("refcheck_rtol", 0.15),
            )
            if index == 0:
                print_scenario_header(row)
                print_table_header()
            print_table_row(row)
            append_moe_csv(row, local.get("output_path", "results/mega_ll_moe.csv"))
    if failed:
        raise RuntimeError("MoE benchmark failed: " + "; ".join(failed))
