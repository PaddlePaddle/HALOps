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

import pytest
import torch

import halops
from halops.moe import fused_latent_moe


def test_public_entry_point():
    assert halops.fp8_fp4_fused_latent_moe is fused_latent_moe.fp8_fp4_fused_latent_moe


@pytest.mark.parametrize("rows", [1, 128, 129])
def test_shared_scale_layout(rows):
    scales = torch.arange(rows * 2, dtype=torch.int32).view(rows, 2)
    packed = fused_latent_moe.pack_shared_act_sf_for_fused_latent_moe(scales, 256, rows)
    assert packed.stride() == (1, 256)
    row = torch.arange(rows)
    indices = row // 128 * 128 + row % 32 * 4 + row % 128 // 32
    torch.testing.assert_close(packed[indices], scales)


def test_mxfp8_rejects_unaligned_width():
    with pytest.raises(ValueError, match="K % 128"):
        fused_latent_moe.quantize_mxfp8_for_fused_latent_moe(
            torch.ones((2, 96), dtype=torch.bfloat16)
        )
