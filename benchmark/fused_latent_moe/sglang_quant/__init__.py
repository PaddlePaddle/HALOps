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

"""Build SGLang's per-token group quantizer on first use as a PyTorch extension."""
import os
import threading
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parent
_BUILD_LOCK = threading.Lock()
_MODULE = None


def _cuda_arch() -> int:
    major, minor = torch.cuda.get_device_capability()
    return major * 100 + minor * 10


def _jit_module():
    global _MODULE
    with _BUILD_LOCK:
        if _MODULE is not None:
            return _MODULE
        from torch.utils.cpp_extension import load

        arch = _cuda_arch()
        # The kernel static-asserts that the injected arch equals __CUDA_ARCH__, so build
        # for the current device only instead of whatever TORCH_CUDA_ARCH_LIST says.
        os.environ.setdefault(
            "TORCH_CUDA_ARCH_LIST", f"{arch // 100}.{arch % 100 // 10}"
        )
        _MODULE = load(
            name="fused_latent_moe_sglang_quant",
            sources=[str(_ROOT / "binding.cu")],
            extra_include_paths=[str(_ROOT / "include"), str(_ROOT)],
            extra_cuda_cflags=[
                f"-DSGL_CUDA_ARCH={arch}",
                "-std=c++20",
                "--use_fast_math",
                "-O3",
            ],
            verbose=bool(os.getenv("SGLANG_QUANT_VERBOSE")),
        )
        return _MODULE


def _arch_supports_pdl() -> bool:
    return torch.cuda.get_device_capability()[0] >= 9


def _infer_scale_layout(output_s: torch.Tensor, scale_ue8m0: bool, num_groups: int):
    """Return ``(row_major, aligned)`` for ``output_s`` (same rule as SGLang)."""
    row_major = output_s.stride(-2) >= output_s.stride(-1)
    if output_s.dtype == torch.int32:
        if not scale_ue8m0:
            raise ValueError("int32-packed scale buffers require scale_ue8m0=True")
        return row_major, num_groups % 4 == 0
    if output_s.dtype == torch.float32:
        if scale_ue8m0:
            raise ValueError("scale_ue8m0=True requires an int32-packed output_s")
        return row_major, True
    raise ValueError(f"Unsupported output_s dtype {output_s.dtype}")


def _allocate_outputs(
    input: torch.Tensor,
    group_size: int,
    out_dtype: torch.dtype,
    scale_ue8m0: bool,
    column_major_scales: bool,
):
    hidden = input.shape[-1]
    out_shape = (*input.shape[:-1], hidden)
    output_q = torch.empty(out_shape, device=input.device, dtype=out_dtype)

    num_groups = hidden // group_size
    num_tokens = output_q.numel() // hidden
    if scale_ue8m0:
        packed_groups = (num_groups + 3) // 4
        if column_major_scales:
            # DeepGEMM MN-major: int32 [packed_groups, align(tokens, 4)], token-major view
            sf_mn = (num_tokens + 3) // 4 * 4
            storage = torch.empty(
                (packed_groups, sf_mn), device=input.device, dtype=torch.int32
            )
            output_s = storage.T[:num_tokens]
        else:
            output_s = torch.empty(
                (*out_shape[:-1], packed_groups), device=input.device, dtype=torch.int32
            )
    elif column_major_scales:
        storage = torch.empty(
            (num_groups, num_tokens), device=input.device, dtype=torch.float32
        )
        output_s = storage.T
    else:
        output_s = torch.empty(
            (*out_shape[:-1], num_groups), device=input.device, dtype=torch.float32
        )
    return output_q, output_s


def per_token_group_quant(
    input: torch.Tensor,
    output_q: torch.Tensor = None,
    output_s: torch.Tensor = None,
    group_size: int = 128,
    scale_ue8m0: bool = False,
    *,
    out_dtype: torch.dtype = None,
    column_major_scales: bool = False,
    use_pdl: bool = True,
):
    """Return quantized E4M3 tokens and per-group scales. Supply both output buffers to
    reuse storage."""
    if output_q is None:
        assert output_s is None
        output_q, output_s = _allocate_outputs(
            input,
            group_size,
            out_dtype or torch.float8_e4m3fn,
            scale_ue8m0,
            column_major_scales,
        )
    else:
        assert output_s is not None
        assert out_dtype is None or out_dtype == output_q.dtype
    num_groups = output_q.shape[-1] // group_size
    _infer_scale_layout(output_s, scale_ue8m0, num_groups)  # validate before the launch
    _jit_module().per_token_group_quant(
        input,
        output_q,
        output_s,
        int(group_size),
        bool(scale_ue8m0),
        bool(use_pdl) and _arch_supports_pdl(),
    )
    return output_q, output_s
