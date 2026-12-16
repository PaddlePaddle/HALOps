# Fused latent MoE on SM100

`halops.fp8_fp4_fused_latent_moe` runs ERNIE5 routing, latent projections,
routed FP4 experts, the shared expert and RMSNorm. Import the operator and its
workspace and weight preparation helpers together with
`from halops.moe import fused_latent_moe`. These entry points live in
`halops/moe/fused_latent_moe.py`; the CuTe DSL kernels, compiler and launcher
live in `dsl/moe/fused_latent_moe/`.

The fused latent MoE launcher creates two CUDA Green Context partitions from the current GPU.
For up to 8 ranks it requests 8 Dispatch SMs, and for larger rank groups it requests 16.
The CUDA driver rounds the split to its co-scheduling alignment. The Compute partition receives
the remaining aligned SMs and must contain at least 32 SMs. The Dispatch partition must contain
more than one SM.

| Kernel role | SM partition | Work |
|---|---|---|
| Front | Compute partition, or the primary context for graphs with Front on up to 8 ranks | Front GEMM for gate and fc1 latent projection |
| Router | Compute partition, or the primary context for graphs with Front on up to 8 ranks | Sigmoid scoring, correction bias, TopK selection and route-weight normalization |
| Dispatch | Dispatch partition | Pull route indices and source tokens, publish per-expert counts and move routed inputs |
| Compute | Compute partition | Persistent routed-expert and shared-expert workers, including FP4 or MXFP8 block-scaled MMA |
| Routed assist | Dispatch partition | Optional routed-input assist that overlaps Dispatch and Compute work |
| Finalize | Compute partition | Combine expert outputs, apply normalization and run the optional up projection |

The standard HALOps installation includes this operator and its toolchain.
To build from source with your current PyTorch installation, run
`python -m pip install --no-build-isolation .` from the HALOps checkout.
The PTX rewrites support CuTe DSL 4.6.2 through 4.8.x. The generated PTX needs
a CUDA 13 assembler new enough for its PTX ISA version: 4.6 emits 9.3 (CUDA
13.3+) and 4.8 emits 9.4 (CUDA 13.4+). The launcher uses the environment's
CUDA 13 wheel when available; a CUDA 13.0-13.2 toolkit is too old for either.
Set `FUSED_LATENT_MOE_PTXAS` to select another assembler and
`FUSED_LATENT_MOE_BINARY_CACHE_DIR` to persist compiled roles between runs.

The latency benchmark uses DeepGEMM and FlashInfer and builds the SGLang reference
quantizer with NVCC. Pass `--shared-mxfp8` for the MXFP8 shared expert,
and `--profile DIR` to save traces with per-role kernel names.

```bash
python benchmark/fused_latent_moe/bench_fused_latent_moe.py --num-tokens 8,128,512
```

To compare against the EB5 decode service, run in its SGLang environment.
For 136 requests over four ranks with eight verify positions each, use

```bash
python benchmark/fused_latent_moe/bench_fused_latent_moe.py --sglang-service --shared-mxfp8 --num-tokens 320 --valid-tokens 272
```

Both arms start with BF16 activations. The MegaMoE baseline uses SGLang's
blockwise FP8 linears and returns the projected and shared outputs at the
deferred mHC-add boundary. The accuracy check adds those outputs outside the
timed graph and compares only live rows. Weights and routing inputs are synthetic.
