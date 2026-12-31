"""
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
"""

from typing import Optional

import torch

import halops.halops_kernel as halops_kernel
from halops.ops import Nf12Weight

__all__ = ["nf12_gemm"]


def nf12_gemm(
    input: torch.Tensor,
    weight: Nf12Weight,
    output: Optional[torch.Tensor] = None,
    sm_count: int = -1,
    use_pdl: bool = True,
    block_m: int = 0,
) -> torch.Tensor:
    """Compute BF16 input [M, K] @ weight [N, K].T with a prepacked weight.

    Pass the result of nf12_pack as weight. All M use the NF12 kernel.
    Set block_m to 16, 32, 64, 128 or 256 to force the corresponding kernel.
    The kernel reads contiguous BF16 input and writes contiguous BF16 output
    [M, N] on the same CUDA device. An omitted output is allocated here.
    """
    if not isinstance(weight, Nf12Weight):
        raise TypeError("nf12_gemm requires a packed weight from nf12_pack")
    n, k = weight.n, weight.k
    if input.ndim != 2 or input.shape[1] != k or input.dtype != torch.bfloat16:
        raise ValueError("input must be a BF16 matrix [M, K] with matching K")
    m = input.shape[0]
    if output is not None and (
        output.shape != (m, n)
        or output.dtype != torch.bfloat16
        or output.device != input.device
    ):
        raise ValueError("output must be a BF16 matrix [M, N] on the input device")
    if output is None:
        output = input.new_empty((m, n))
    halops_kernel.nf12_gemm(
        input,
        weight.tiles,
        weight.escapes,
        output,
        2.0**-weight.scale,
        sm_count,
        use_pdl,
        block_m,
    )
    return output
