[English](README.md) | 简体中文

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/halops-logo-dark.svg">
  <img alt="HALOps" src="docs/images/halops-logo-light.svg" width="50%">
</picture>

# **H**igh-performance **A**ccelerated **L**LM **Op**erator**s**

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![CUDA](https://img.shields.io/badge/CUDA-13.0%2B-76B900.svg?logo=nvidia&logoColor=white)](docs/build_guide_CN.md)
[![GPU](https://img.shields.io/badge/GPU-SM100-76B900.svg)](docs/build_guide_CN.md)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.13%2B-EE4C2C.svg?logo=pytorch&logoColor=white)](pyproject.toml)

</div>

HALOps（High-performance Accelerated LLM Operators）是文心团队开发的大模型推理高性能算子库。算子充分利用 NVIDIA GPU 硬件特性，并配合 PDL、多流 overlap、算子融合与 MegaKernel 等手段压缩 kernel 间的空泡，让计算、访存与通信尽可能满载，服务高吞吐、低时延的推理场景。

[核心能力](#核心能力) | [性能](#性能) | [硬件与软件要求](#硬件与软件要求) | [快速开始](#快速开始) | [文档](https://paddlepaddle.github.io/HALOps/) | [构建指南](docs/build_guide_CN.md) | [Benchmark 指南](benchmark/README.md#简体中文) | [贡献指南](CONTRIBUTING.md#简体中文)

## 核心能力

HALOps 面向 SM100 架构从零设计，基于 CUTLASS / CuTe 直接使用 tcgen05、TMEM 与 TMA 等新硬件特性，覆盖大模型推理的 Attention、MoE 与 MLA 关键路径。

- **GQA Attention**：支持变长 prefill 与 paged-KV decode，覆盖 BF16 / FP8 KV cache、GQA 与投机解码等推理场景，结合 split-KV 并行、自适应规约与前后处理算子融合，在长上下文与小 batch decode 下充分释放 SM100 的算力与带宽。
- **多精度 GEMM**：支持 FP8（MXFP8）与 FP4（NVFP4 / MXFP4）block-scaled GEMM，覆盖 dense、batched 与 MoE grouped 场景，结合超轻量开销的灵活 tile 配置与 pre-mapping tile 调度等策略，在 SM100 架构上在多数场景下取得了业界领先的性能。
- **巨内核稀疏 MLA**：支持 HCA 与 SWA 的高性能巨内核（MegaKernel）稀疏 attention，消除 kernel 调度与中间结果的显存往返开销，并通过 tile 级流水编排掩盖计算与访存开销，进一步提升 GPU 算力利用率。
- **低时延解码算子**：面向小并发、小计算规模的解码场景，提供低时延 GEMM、MegaLLMoE 巨内核与 One-Pass mHC 等算子，并配套相应量化算子。

## 性能
以下数据均在 SM100 架构上测试：MXFP8 Dense GEMM 在部分场景下性能领先 DeepGEMM 与 FlashInfer；MegaMLA 在小并发场景下全面领先多流结合 PDL 的实现方式。

<table>
  <tr>
    <td width="50%"><img alt="HALOps vs DeepGEMM vs FlashInfer on dense W8A8 GEMM" src="docs/images/dense_w8a8_performance_halops_vs_backends.png"></td>
    <td width="50%"><img alt="HALOps MegaMLA vs multi-stream + PDL on the HCA attention layer" src="docs/images/megamla_hca_performance_halops_vs_baseline.png"></td>
  </tr>
  <tr>
    <td align="center"><sub>图 1：Dense Mxfp8 W8A8 GEMM 性能对比</sub></td>
    <td align="center"><sub>图 2：HCA attention 层性能对比</sub></td>
  </tr>
</table>

## 硬件与软件要求

| 组件 | 要求 |
| --- | --- |
| GPU | SM100 GPU |
| CUDA Toolkit | 13.0 或更高版本，硬件架构 `compute_100f/sm_100f` |
| NVIDIA Driver | 与 CUDA 13.x 兼容的 R580 或更新版本 |
| Python / PyTorch | Python 3.10+；PyTorch 2.13+ |

驱动要求以 [NVIDIA CUDA compatibility matrix](https://docs.nvidia.com/deploy/cuda-compatibility/) 为准；源码构建的完整环境要求见 [构建指南](docs/build_guide_CN.md)。

## 快速开始

### 从 wheel 安装

预编译包支持 Python 3.12 + CUDA 13.2，平台为 Linux x86_64 与 aarch64。安装 CUDA 13.2 版 PyTorch 后，可直接安装 [HALOps 预编译包](https://www.paddlepaddle.org.cn/packages/stable/cu132/halops/)：

```bash
python -m pip install halops==0.2.0 -f https://www.paddlepaddle.org.cn/packages/stable/cu132/halops/
```

其他 Python 或 CUDA 版本请[从源码构建](#从源码构建)。

### 从源码构建

需要自行编译时，在仓库根目录执行：

```bash
git submodule update --init --recursive
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation --no-deps -v .
```

开发态安装、wheel 构建、CUDA 路径配置与编译并发控制见 [构建指南](docs/build_guide_CN.md)。

### 验证安装

安装后可通过一个 W8A8-MXFP8 dense GEMM 简单示例验证量化和计算链路，预期输出为 `torch.Size([128, 256]) torch.bfloat16`。

```python
import torch

from halops import dense_gemm, group_wise_quant

M, N, K = 128, 256, 512
a = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
b = torch.randn((N, K), device="cuda", dtype=torch.bfloat16)

a_fp8, scale_a = group_wise_quant(a, mode="w8a8-mxfp8", use_swizzle=True)
b_fp8, scale_b = group_wise_quant(b, mode="w8a8-mxfp8", use_swizzle=True)
output = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)

dense_gemm(a_fp8, b_fp8, scale_a, scale_b, output, mode="w8a8-mxfp8")
print(output.shape, output.dtype)
```

原生 BF16 不需要量化，scale factor 传 `None` 即可：

```python
output = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
dense_gemm(a, b, None, None, output, mode="bf16")
print(output.shape, output.dtype)
```

使用 NF12 时，在 CUDA Graph 捕获前将 BF16 权重打包一次。N 和 K 须为 8 的正整数倍。权重更新后需重新打包。

```python
from halops import nf12_gemm, nf12_pack

packed = nf12_pack(b)
nf12_gemm(a, packed, output=output)
```

直接将 `packed` 作为权重传入时，所有 M 都使用 NF12 内核，打包后即可释放 `b`。内核从压缩块和溢出缓冲区还原离群值，以 FP32 累加并输出 BF16。用 `packed.bits_per_weight` 查看计入填充和离群值的平均存储位数，用 `halops.nf12_unpack(packed)` 还原原始 BF16 权重。

同时保留两份权重时，调用 `dense_gemm(a, b, None, None, output, mode="bf16", packed_weight=packed)` 由 C++ 自动选择内核。省略 `packed_weight` 时走原生 Dense。框架可在建图前用 `halops.select_bf16_gemm(M, N, K, sm_count=sms, escape_rate=packed.escape_rate)` 查询 `"dense"` 或 `"nf12"`，其中 `sms` 为实际使用的 SM 数。

在 152 SM 上，按[实测配置](benchmark/configs/gemm/dense_bf16_nf12.yaml)优先选择 NF12 的范围为 ErnieLite 的 `(M, 32768, 1024)`（M 为 64、128，异常组比例 ≤ 0.3%）和 EB5 TP4 LM Head 的 `(M, 50304, 4096)`（M 为 64、128、256，异常组比例 ≤ 5%）。其余形状优先 Dense。[不满足 Dense 对齐条件的形状](benchmark/configs/gemm/dense_bf16_nf12_tail.yaml) 可由 NF12 执行。

## 路线图

- **全面的 GEMM 支持矩阵**：覆盖 W4A8 等类型的 GEMM，打造全量化类型的 GEMM 支持矩阵，满足不同推理性能与效果需求下的选择。
- **更高性能的巨内核方案**：覆盖更多场景的通算融合，以及计算与访存 overlap 的优化方案。

## 如何贡献

开发环境、代码质量、测试要求和提交检查项见 [CONTRIBUTING.md](CONTRIBUTING.md#简体中文)。

## 致谢

HALOps 基于 [CUTLASS](https://github.com/NVIDIA/cutlass) 与 [CuTe](https://github.com/NVIDIA/cutlass/tree/main/include/cute) 构建，感谢 CUTLASS 开发者的工作。同时感谢 [FlashInfer](https://github.com/flashinfer-ai/flashinfer)、[FlashMLA](https://github.com/deepseek-ai/FlashMLA) 与 [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) 在大模型推理算子上的先行探索，为 HALOps 的设计带来了诸多启发，也为我们验证实现提供了重要参照。

## 许可证

HALOps 使用 [Apache License 2.0](LICENSE)。
