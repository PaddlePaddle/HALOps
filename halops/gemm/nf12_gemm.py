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

from dataclasses import dataclass
from typing import Optional, Union

import torch

import halops.halops_kernel as halops_kernel
from halops.ops import nf12

__all__ = ["Nf12Weight", "nf12_pack", "nf12_unpack", "nf12_gemm"]

FALLBACK_M = 256


@dataclass(frozen=True, eq=False)
class Nf12Weight:
    """Packed NF12 weight of an [n, k] BF16 matrix."""

    tiles: torch.Tensor  # uint8 [ceil(n / 128) * ceil(k / 64), TILE_BYTES]
    escapes: torch.Tensor  # int32 [max(1, overflow escapes), 4]
    scale: int  # weights are stored times 2^scale
    n: int
    k: int
    num_escaped_groups: int

    @property
    def bits_per_weight(self) -> float:
        nbytes = self.tiles.numel() + self.escapes.numel() * 4
        return nbytes * 8 / (self.n * self.k)

    @property
    def escape_rate(self) -> float:
        return self.num_escaped_groups / (self.n * self.k // 8)


@torch.no_grad()
def nf12_pack(weight: torch.Tensor, scale: Optional[int] = None) -> Nf12Weight:
    """Pack a BF16 [N, K] weight once, before inference or CUDA graph capture.

    N and K must be positive multiples of eight. Each 128 x 64 tile stores
    eight exceptional groups inline and indexes any others in an overflow
    buffer. The optional exponent shift must preserve the weight bit for bit.
    Repack after modifying the weight. The returned buffers are read-only.
    """
    tiles, escapes, shift, count = nf12.nf12_pack(weight, scale)
    return Nf12Weight(tiles, escapes, shift, *weight.shape, count)


def nf12_unpack(packed: Nf12Weight) -> torch.Tensor:
    """Recover the original BF16 [N, K] weight from the packed buffers."""
    return nf12.nf12_unpack(
        packed.tiles, packed.escapes, packed.scale, packed.n, packed.k
    )


def nf12_gemm(
    input: torch.Tensor,
    weight: Union[torch.Tensor, Nf12Weight],
    nf12_weight: Optional[Nf12Weight] = None,
    output: Optional[torch.Tensor] = None,
    sm_count: int = -1,
    use_pdl: bool = True,
    block_m: int = 0,
) -> torch.Tensor:
    """Compute BF16 input [M, K] @ weight [N, K].T with a prepacked weight.

    Pass a packed weight alone to use NF12 for any M. Exceptional groups
    are restored from the packed buffers. Passing the original BF16 weight
    with its matching nf12_weight uses native HALOps BF16 for M >= 256
    when block_m=0. Native BF16 shape and alignment requirements apply.
    Set block_m to 16, 32, 64, 128 or 256 to force the corresponding kernel.
    The kernel reads contiguous BF16 input and writes contiguous BF16 output
    [M, N] on the same CUDA device. An omitted output is allocated here.
    """
    if isinstance(weight, Nf12Weight):
        if nf12_weight is not None:
            raise ValueError("pass the packed weight only once")
        packed = weight
        original = None
    else:
        if nf12_weight is None:
            raise ValueError("nf12_gemm requires a packed weight from nf12_pack")
        packed = nf12_weight
        original = weight
        if original.dtype != torch.bfloat16 or original.shape != (packed.n, packed.k):
            raise ValueError("weight must be the original [N, K] BF16 matrix")
        if input.device != original.device:
            raise ValueError("input and weight must be on the same device")
    n, k = packed.n, packed.k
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
    if original is not None and block_m == 0 and m >= FALLBACK_M:
        if not input.is_cuda or not all(
            t.is_contiguous() and t.data_ptr() % 16 == 0
            for t in (input, original, output)
        ):
            raise ValueError(
                "Native BF16 requires contiguous, 16-byte aligned CUDA matrices"
            )
        from halops.gemm.dense_gemm import dense_gemm

        dense_gemm(
            input,
            original,
            None,
            None,
            output,
            sm_count=sm_count,
            mode="bf16",
            use_pdl=use_pdl,
        )
        return output
    halops_kernel.nf12_gemm(
        input,
        packed.tiles,
        packed.escapes,
        output,
        2.0**-packed.scale,
        sm_count,
        use_pdl,
        block_m,
    )
    return output
