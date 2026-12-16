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

"""Host TensorMap construction and CUDA encoding utilities."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from cuda.bindings import driver as cu

_DTYPE = {
    torch.int32: cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_INT32,
    torch.float32: cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
    torch.bfloat16: cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
    torch.float8_e4m3fn: cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8,
    torch.int8: cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B,
}
_SWIZZLE = {
    0: cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE,
    32: cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_32B,
    64: cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_64B,
    128: cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
}


@dataclass(frozen=True)
class TmaDescriptorSpec:
    address: int
    dtype: torch.dtype
    dims: tuple[int, ...]
    strides_bytes: tuple[int, ...]
    box: tuple[int, ...]
    swizzle_bytes: int

    def __post_init__(self) -> None:
        rank = len(self.dims)
        if self.dtype not in _DTYPE or rank not in (2, 3, 4, 5):
            raise ValueError("unsupported fused latent MoE TMA descriptor type/rank")
        if len(self.strides_bytes) != rank - 1 or len(self.box) != rank:
            raise ValueError("invalid fused latent MoE TMA rank")
        if self.swizzle_bytes not in _SWIZZLE or self.address % 16:
            raise ValueError("unaligned fused latent MoE TMA base or swizzle")
        if any(x <= 0 for x in self.dims + self.box):
            raise ValueError("fused latent MoE TMA dimensions must be positive")
        if any(x % 16 for x in self.strides_bytes):
            raise ValueError("fused latent MoE TMA strides must be 16-byte aligned")

    def encode(self) -> cu.CUtensorMap:
        """Encode only at launch preparation, with a CUDA context current."""
        status, tensor_map = cu.cuTensorMapEncodeTiled(
            _DTYPE[self.dtype],
            len(self.dims),
            self.address,
            tuple(cu.cuuint64_t(x) for x in self.dims),
            tuple(cu.cuuint64_t(x) for x in self.strides_bytes),
            tuple(cu.cuuint32_t(x) for x in self.box),
            tuple(cu.cuuint32_t(1) for _ in self.dims),
            cu.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
            _SWIZZLE[self.swizzle_bytes],
            cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            cu.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        )
        if status != cu.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuTensorMapEncodeTiled failed: {status}")
        return tensor_map


def make_tma_2d_desc(
    tensor: torch.Tensor,
    inner: int,
    outer: int,
    block_inner: int,
    block_outer: int,
    outer_stride: int,
    swizzle: int,
) -> TmaDescriptorSpec:
    """Construct a 2D map, including FP4 unpack to 8-bit shared memory."""
    if tensor.dtype == torch.int8 and inner % 128:
        raise ValueError("FP4 unpack requires a 128-element aligned K axis")
    element_bytes = tensor.element_size()
    tile_width = swizzle // element_bytes if swizzle else block_inner
    return TmaDescriptorSpec(
        tensor.data_ptr(),
        tensor.dtype,
        (inner, outer),
        (outer_stride * element_bytes,),
        (tile_width, block_outer),
        swizzle,
    )


def make_tma_sf_desc(
    tensor: torch.Tensor,
    mn: int,
    k: int,
    block_mn: int,
    gran_k: int,
    groups: int,
    smem_outer: int,
    sf_k_stride: int = 0,
) -> TmaDescriptorSpec:
    """Construct a K-major packed-int32 UE8M0 map with the MN axis first."""
    if tensor.dtype != torch.int32 or gran_k not in (32, 128):
        raise ValueError("fused latent MoE SF is packed int32 at K32 or K128")
    aligned_mn = (mn + 3) // 4 * 4
    outer_stride = sf_k_stride or aligned_mn
    if outer_stride < aligned_mn:
        raise ValueError("SF K stride shorter than aligned MN axis")
    k_packs = (k + gran_k * 4 - 1) // (gran_k * 4)
    return make_tma_2d_desc(
        tensor, aligned_mn, k_packs * groups, block_mn, smem_outer, outer_stride, 0
    )
