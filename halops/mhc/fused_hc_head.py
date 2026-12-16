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

from typing import Tuple, Union

import torch

import halops.halops_kernel as halops_kernel

__all__ = ["fused_hc_head"]


def fused_hc_head(
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_eps: float = 1e-6,
    hc_eps: float = 1e-6,
    return_mean: bool = False,
    use_pdl: bool = True,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Fused mHC head contraction with optional 4-stream mean for ``hc=4, hidden=4096``.

    Reads ``x`` once into registers without modifying it, accumulates ``sumsq``
    and ``hc_fn @ x.flatten(1)`` in pure FP32, computes
    ``pre = sigmoid(mix * rsqrt(sumsq / 16384 + norm_eps) * hc_scale + hc_base) + hc_eps``,
    and contracts ``y[d] = bf16(((pre[0]*x0 + pre[1]*x1) + pre[2]*x2) + pre[3]*x3)``.
    When ``return_mean=True``, also outputs
    ``aux_mean[d] = bf16((((x0 + x1) + x2) + x3) * 0.25)`` in the same pass.

    Args:
        x: Contiguous CUDA bfloat16 tensor of shape ``[T, 4, 4096]`` (read-only).
        hc_fn: Contiguous CUDA float32 tensor of shape ``[4, 16384]``.
        hc_scale: Contiguous CUDA float32 tensor with 1 element.
        hc_base: Contiguous CUDA float32 tensor of shape ``[4]``.
        norm_eps: Non-negative finite epsilon for the input RMS denominator.
        hc_eps: Finite additive epsilon applied after sigmoid.
        return_mean: If ``True``, return ``(y, aux_mean)``; otherwise return ``y``.
        use_pdl: Enable Programmatic Dependent Launch (on by default).

    Returns:
        ``y`` of shape ``[T, 4096]`` bfloat16 when ``return_mean=False``, or
        ``(y, aux_mean)`` (both ``[T, 4096]`` bfloat16) when ``return_mean=True``.
    """
    outs = halops_kernel.fused_hc_head(
        x,
        hc_fn,
        hc_scale,
        hc_base,
        float(norm_eps),
        float(hc_eps),
        bool(return_mean),
        bool(use_pdl),
    )
    if return_mean:
        return outs[0], outs[1]
    return outs[0]
