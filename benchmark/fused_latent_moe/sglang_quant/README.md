# sglang_quant — migrated SGLang `per_token_group_quant`

`benchmark/fused_latent_moe/bench_fused_latent_moe.py` uses SGLang as the reference implementation. SGLang's unified
JIT `per_token_group_quant` is its default CUDA quant path (it supersedes the `8bit` v2 kernels),
and that is what quantizes the fc2 MXFP8 input there. This directory holds that operator, migrated
into this repo so the test can call it without the SGLang JIT runtime.

## Provenance

Copied from SGLang commit `57b69709`.

| file here | source |
|---|---|
| `per_token_group_quant.cuh` | `python/sglang/kernels/jit/csrc/gemm/per_token_group_quant.cuh` |
| `include/sgl_kernel/utils.cuh`, `type.cuh`, `math.cuh`, `vec.cuh`, `warp.cuh`, `tile.cuh`, `utils.h`, `source_location.h` | `python/sglang/kernels/jit/include/sgl_kernel/` |
| `include/sgl_kernel/deepseek_v4/fp8_utils.cuh` | `python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/` |
| `binding.cu` | new (replaces the host wrapper) |

The device implementation follows SGLang's `detail::*`, `QuantTrait`, `run_packed16`,
`run_fp32` and `per_token_group_quant_flat_kernel`. Scale-inside `int32` packing, the `ceil` UE8M0
exponent, the `+-448` clamp and the 32B/lane vectorized IO are all unchanged, so the operator is
bit-identical to SGLang's.

## What changed in the migration

* **Host wrapper**: SGLang's `build_quant_context` (tvm-ffi `TensorView`, `SymbolicSize`,
  `TensorMatcher`) is replaced by `run_flat`, which takes raw pointers, element strides and a
  `cudaStream_t`; its checks are preserved one-for-one as `CHECK_HOST`. `binding.cu` adds the ATen
  entry point (shape/dtype/stride validation, scale-layout inference identical to SGLang's
  `_infer_scale_layout`) and a runtime dispatch over the `QuantTrait` template parameters.
* **Dropped dependencies**: `sgl_kernel/tensor.h`, `tvm/ffi/*` and `dlpack/dlpack.h`. The only
  uses were the DLDevice-based `host::LaunchKernel` overload (stream now always passed explicitly)
  and the `kDLGPU` / `dtype_bytes` helpers of the TensorMatcher validation. torch's bundled headers
  ship no `<dlpack/dlpack.h>`.
* **Dropped kernels**: the EP-MoE *masked* schedule (`MaskedQuantKernelParams`,
  `per_token_group_quant_masked_kernel`, `PerTokenGroupQuantMaskedKernel`) and the
  `fuse_silu_and_mul` instantiations are not migrated — the flat schedule is all the test needs.
  The `QuantTrait` still implements both, so re-enabling them is a copy away.
* **Instantiated combinations**: fp8_e4m3 output, inputs bf16/fp16/fp32, group sizes
  16/32/64/128/256, UE8M0 and fp32 scales, row-major and col-major scale buffers (UE8M0 packed
  4-per-int32 or unpacked), PDL on/off. `ScaleStoreArgs` alignment is chosen from
  `num_groups % 4`, matching SGLang's `kAligned` rule, including the zeroing of pack-tail bytes.
  `int8` output is compiled out (unused here).

Compile flags mirror SGLang's JIT (`--use_fast_math`). The kernel static-asserts that the injected
`-DSGL_CUDA_ARCH` equals `__CUDA_ARCH__`, so the extension is built for the current device only.

## Python API

    from sglang_quant import per_token_group_quant
    per_token_group_quant(input, output_q=None, output_s=None, group_size=128,
                          scale_ue8m0=False, *, out_dtype=None, column_major_scales=False,
                          use_pdl=True) -> (output_q, output_s)

Same semantics as `sglang.kernels.ops.quantization.per_token_group_quant.per_token_group_quant`,
minus the masked/MoE arguments. `output_s` layouts (inferred from the buffer passed in):

    float32 contiguous  -> row-major fp32 scales
    float32 transposed  -> col-major fp32 scales
    int32   transposed  -> col-major UE8M0 bytes packed 4-per-int32 (DeepGEMM MN-major)
    int32   contiguous  -> row-major UE8M0 bytes packed 4-per-int32

The extension is compiled once on first use with `torch.utils.cpp_extension.load` and cached in
torch's extension directory (`SGLANG_QUANT_VERBOSE=1` shows the build log).

## Verification

Checked against the Triton kernel it replaced (`_mxfp8_cast_kernel`, bf16, group 32, col-major
UE8M0) for 1…1024 tokens: zero fp8-byte and zero scale-byte mismatches. Every instantiated
combination was also checked against a bit-exact torch reference (UE8M0 exponent
`((amax * 1/448).bits + 0x7fffff) >> 23`, pow-2 rescale): exact, including the zeroed pack tail for
`num_groups % 4 != 0`. The fp32-scale path differs from a naive reference by at most one fp8 code
because `--use_fast_math` turns `448 / amax` into a reciprocal, exactly as in SGLang.
