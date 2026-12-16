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

"""MLIR inline assembly for SM100 instructions."""

from cutlass._mlir.dialects import llvm


def emit(result_type, operands, instruction, constraints, *, pure=False, **location):
    return llvm.inline_asm(
        result_type,
        operands,
        instruction,
        constraints,
        has_side_effects=not pure,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        **location,
    )
