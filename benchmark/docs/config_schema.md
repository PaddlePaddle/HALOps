# YAML 配置说明

配置文件通常位于 `configs/<op>/`，其中 `<op>` 必须是 `benchmark.py` 中已注册的算子类别。当前支持 `attention`、`gemm` 和 `moe`。

## 加载规则

- `scenario` 必须在对应算子类别的 `SCENARIOS` 中注册。
- `batch_sizes` 逐项展开为 `batch_size`，两者均未配置时使用 `1`。每份配置只调用一次 scenario；TP4 的 MoE 在场景内展开所有测试点并复用同一个进程组。
- 自动发现使用递归扫描，但仅接收直接父目录名为已注册算子类别的 `.yaml` 或 `.yml` 文件。
- 裸文件名仅在 `<configs_dir>/<op>/` 的直接子目录中匹配；带目录的相对路径基于 `--configs-dir` 解析；绝对路径不受 `--configs-dir` 限制。所有显式路径均根据直接父目录名识别算子类别。

`timing_method`、`dry_run_iters`、`repeat_iters`、`use_subprocess`、`case_tag`、`output_path` 等字段由命令行或入口程序统一控制，YAML 中的同名字段会被忽略；具体见 [README 常用选项](../README.md#常用选项)。

## 通用字段

按用途分为四类。

**基本**

| 字段 | 必选 | 默认 | 说明 |
|---|---|---|---|
| `scenario` | 是 | — | 测试场景名称 |
| `backends` | 是 | — | 参与性能测试的 backend 列表；应包含 `halops` 并置于首位，以统一 speedup 口径 |

**正确性校验**

`refcheck`、`refcheck_reference`、`refcheck_atol`、`refcheck_rtol` 的取值与默认值见 [正确性校验机制](refcheck.md#配置)。

**测量控制**

| 字段 | 必选 | 默认 | 说明 |
|---|---|---|---|
| `cold_l2_cache` | 否 | `true` | 每次测量前清空 GPU L2 cache |
| `use_cuda_graph` | 否 | `false` | 在支持 Graph 的场景中捕获并重放。命令行传入 `--cuda-graph` 时开启，省略时沿用此设置 |
| `timeout` | 否 | `120` | subprocess 超时时间，单位为秒 |

**环境与输入**

| 字段 | 必选 | 默认 | 说明 |
|---|---|---|---|
| `gpu_type` | 否 | `sm100` | 选择 roofline 和带宽峰值参数，可选 `sm80`/`sm90`/`sm100`；未知值回退 `sm100`，不自动检测实际 GPU |
| `input_scale` | 否 | `2.0`/`1.0` | 随机输入的缩放系数（decode 默认 `2.0`，prefill 默认 `1.0`） |

## 场景字段

场景参数分两类：

- **遍历维度参数**：以列表填写。程序对各列表按组合（笛卡尔积）逐一展开，每个组合生成并运行一个 case；填的值越多，扫描的测试点越多。
- **普通参数**：填单个固定值，对本场景所有 case 共用。

例如 `decode_gqa` 配置 `batch_sizes: [1, 16]`、`s_kv_list: [1024, 4096]`、`mtp_steps_list: [0]`，会展开为 2 × 2 × 1 = 4 个 case：`(1, 1024, 0)`、`(1, 4096, 0)`、`(16, 1024, 0)`、`(16, 4096, 0)`；每个 case 再对 `backends` 里的所有实现各测一遍。想扫更多测试点，就往对应列表里多加值。

## Attention 场景

### `decode_gqa`

遍历维度参数：

- `batch_sizes`（默认 `[1]`）：batch size 列表。
- `s_kv_list`（必选）：KV 序列长度列表。
- `mtp_steps_list`（默认 `[0]`）：MTP 步数列表，`s_q = 1 + mtp_steps`。

普通参数：

- `num_q_heads`、`num_kv_heads`、`head_dim`、`dtype`（必选）。FP8 dtype 可写为 `float8_e4m3fn`、`e4m3` 或 `fp8`。
- `use_write_cache`（默认 `false`）：是否使用 write-cache kernel 构造输入。
- `cache_quant_type`：FP8 默认 `block_wise_fp8`，其他 dtype 默认 `none`。

约束：`num_q_heads % num_kv_heads == 0`，且 `(1 + max(mtp_steps_list)) × (num_q_heads / num_kv_heads) <= 64`。

### `prefill_dense`

遍历维度参数：

- `batch_sizes`（默认 `[1]`）：batch size 列表。
- `s_kv_list`（必选）：序列长度列表；该场景中 `s_q = s_kv`。

普通参数：

- `num_q_heads`、`num_kv_heads`、`head_dim`、`dtype`、`causal`（必选）。

### `prefill_chunked_gqa`

遍历维度参数：

- `batch_sizes`（默认 `[1]`）：batch size 列表。
- `prefix_len_list`、`chunk_len_list`（必选）：前缀长度和 chunk 长度列表。

普通参数：

- `num_q_heads`、`num_kv_heads`、`head_dim`、`dtype`（必选）。
- `cache_quant_type`（默认 `none`）。

该场景默认不执行 refcheck；需要校验时应显式设置 `refcheck: true`。

## GEMM 场景

### `dense_gemm`

遍历维度参数：

- `shapes`（必选）：`[M, N, K]` 列表，每项生成一个 case。

普通参数：

- `mode`（默认 `w8a8-mxfp8`）：支持 `w8a8-mxfp8`、`w4a4-nvfp4` 与原生 BF16 `bf16`（kernel 与 `group_wise_quant` 也支持 `w4a4-mxfp4`，但 benchmark 暂未生成对应的量化输入）。`bf16` 模式下不生成量化输入，`sfa`/`sfb` 为 `None`，且要求 `K` 为 `64` 的倍数。
- `sm_count`（默认 `-1`）：`-1` 表示不限制 SM 数量。
- `mode: bf16` 时，`halops` 测原生 Dense，`halops(nf12)` 在计时前打包并固定使用 NF12。带宽按等价 BF16 输入输出字节数计算。见 [双路径对比](../configs/gemm/dense_bf16_nf12.yaml) 和 [仅 NF12 支持的形状](../configs/gemm/dense_bf16_nf12_tail.yaml)。
- BF16 可指定 `weight_std`，按给定标准差生成 FP32 正态权重后转 BF16。此时 `seed`（默认 2026）固定权重，各后端使用相同输入。省略 `weight_std` 时沿用原有的 BF16 随机输入。

### `batch_gemm`

遍历维度参数：

- `shapes`（必选）：`[B, M, N, K]` 列表，每项生成一个 case；第 `b` 个 batch 计算 `input[b] @ weight[b]^T`。

普通参数：

- `mode`（默认 `bf16`）：当前仅支持原生 BF16 `bf16`，要求 `K` 为 `64` 的倍数。
- `sm_count`（默认 `-1`）。

### `group_masked` 和 `group_contiguous`

遍历维度参数：

- `shapes`（必选）：`[num_experts, max_m, N, K]` 列表，每项生成一个 case。

普通参数：

- `mode`（默认 `w8a8-mxfp8`）：支持 `w8a8-mxfp8`、`w4a4-nvfp4` 与原生 BF16 `bf16`（grouped kernel 与 `group_wise_quant` 也支持 `w4a4-mxfp4`，但 benchmark 暂未生成对应的量化输入）。`bf16` 模式要求 `K` 为 `64` 的倍数。
- `sm_count`（默认 `-1`）。

所有现有 GEMM 场景均要求 `K` 为 `32` 的倍数。

## MoE 场景

### `mega_ll_moe`

- `batch_sizes`（默认 `[1]`）：token 数，取值为 `1..16`。
- `top_k_list`（默认 `[8]`）：选择专家数，取值为 `1..10`。
- `tp_size` 可选 `1`（默认）或 `4`。TP4 使用 `--gpu` 指定的前四张 GPU，要求支持 NVLS multicast。`timeout` 对整个四卡配置生效。
- `calls_per_graph` 默认为 `1`。使用 `event` 且 `use_cuda_graph=true` 时，每张图捕获这么多次调用，重放时间按调用数均摊。
- `quant_modes` 可一次指定多个量化模式，与 `batch_sizes` 和 `top_k_list` 组合遍历。省略时读取 `quant_mode`。
- `quant_mode`：`w8a8-blockwise`（默认）、`w8a8-mxfp8` 或 `w4a8-mxfp4`。
- `activation`：`silu`（默认）或 `situ`。SiTU 可配置 `situ_beta`（默认 `4.0`）和 `situ_linear_beta`（默认 `25.0`）。
- `scoring_func`：`sigmoid`（默认）或 `softmax`；`renormalize` 默认 `true`。
- `eps`：RMSNorm epsilon，默认 `1e-5`。
- `seed`：输入与原始 BF16 权重的随机种子，默认 `0`。
- `grid_cap`：kernel CTA 上限，默认 `0`。
- `backends`：`halops`。

TP4 默认使用 `event`，每次采样取四卡耗时的最大值，再计算 `median_us` 和 `std_us`。开启 `refcheck` 时，Graph 重放结果先与相同输入的普通调用逐元素核对。随后将各卡的 routed 和 shared 分片分别求和，用 BF16 golden 检查所有 rank 的输出。

固定形状为 `hidden_size=4096`、`intermediate_size=512`、`latent_size=2048`、`num_experts=512`，配置其他形状会报错。

原生 BF16 模式要求 `K` 为 `64` 的倍数。
