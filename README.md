# Mini LLaMA Prefill v11

`v11` 是一个面向 TinyLlama-1.1B 的 C++17/CUDA 推理 Runtime。它在 `v10` 完整 FP32 Runtime 上增加了真实 BF16 混合精度路径：权重、Activation 和 KV Cache 以 BF16 存储，GEMM、Norm 归约、Attention Softmax 和 online state 等数值敏感计算保留 FP32。

Runtime 支持从 Hugging Face 导出 TinyLlama bundle，并完整执行：

```text
Embedding
-> 22 x GQA Decoder Block
-> Prefill / per-layer KV Cache
-> single-token Decode
-> Final RMSNorm
-> LM Head
-> GPU Argmax
-> Greedy Generation
```

Python 只用于权重导出、tokenizer、Hugging Face reference 和测试驱动；模型主体计算在 C++/CUDA 内完成。

## 已验证模型

```text
model:                   TinyLlama/TinyLlama-1.1B-Chat-v1.0
vocab_size:              32000
hidden_size:             2048
intermediate_size:       5632
num_hidden_layers:       22
num_attention_heads:     32
num_key_value_heads:     4
head_dim:                64
group_size:              8
max_position_embeddings: 2048
rope_theta:              10000
rms_norm_eps:            1e-5
tie_word_embeddings:     false
```

## v11 混合精度策略

BF16 不是“所有运算都使用 16 位”。本项目区分存储 dtype 和计算 dtype。

| 内容 | FP32 Runtime | BF16 Runtime |
|---|---:|---:|
| Linear / Embedding / RMSNorm 权重 | FP32 | BF16 |
| Block Activation、Q/K/V、Attention/MLP 输出 | FP32 | BF16 |
| K/V Cache | FP32 | BF16 |
| RoPE cos/sin cache | FP32 | FP32 |
| RMSNorm sum/rsqrt | FP32 | FP32 |
| GEMM accumulation | FP32 | FP32 |
| Attention dot/scale/max/exp/sum/acc | FP32 | FP32 |
| Split-KV partial max/sum/acc 和 merge | FP32 | FP32 |
| SwiGLU SiLU/exp/乘法 | FP32 | FP32 |
| LM Head logits | FP32 | FP32 |
| Argmax 比较 | FP32 | FP32 |

`Tensor` 显式保存 `DType::Float32` 或 `DType::BFloat16`，`numel()` 和 `nbytes()` 分离：

```text
FP32: nbytes = numel * 4
BF16: nbytes = numel * 2
```

所有分配和 host/device copy 都使用 `nbytes()`，不会把 BF16 默认当成 4-byte 元素。Bundle loader 同时验证 manifest dtype、shape、numel 和文件字节数；命令行 dtype 与 bundle dtype 不一致时直接报错。

## CUDA 算子

- GEMM：FP32 路径使用严格 SGEMM；BF16 路径使用 `cublasGemmEx`，A/B 为 `CUDA_R_16BF`，`CUBLAS_COMPUTE_32F` 累加。普通 Linear 输出 BF16，LM Head 输出 FP32 logits。
- RMSNorm：BF16 输入转 FP32 做平方和、warp/block reduction 和 `rsqrt`，最终写回 BF16。
- Residual / Add+RMSNorm：加法与归约在 FP32 中完成，residual state 和 normalized state 均写回 BF16。
- RoPE：Q/K 使用 BF16，cos/sin 保留 FP32，rotation 在 FP32 内完成；支持 `AdjacentPairs`、`LlamaHalfSplit`、position offset 和 QH/KVH 不同。
- Prefill Attention：BF16 Q/K/V 直接进入 naive/tiled kernel，不创建整体 FP32 中间 Tensor。QK dot、online softmax 和 P@V accumulator 使用 FP32。
- Decode Attention：three-stage、fused subgroup 和 Split-KV 均支持 BF16 Q/K/V cache；scores/probs 和 Split-KV partial state 仍为 FP32。
- SwiGLU：gate/up 从 BF16 读取，SiLU、`exp` 和乘法在 FP32 中完成，输出 BF16。

FP32 baseline 通过 `CUBLAS_PEDANTIC_MATH`/FP32 compute 路径禁用 TF32，性能对比没有借 TF32 偷换基线精度。

## 目录结构

```text
include/                  Tensor、Runtime、KV Cache 和算子接口
src/                      每个算子独立的 C++/CUDA 实现
benchmarks/               GEMM、Prefill/Decode Attention benchmark
tests/                    synthetic、Split-KV 和全模型 correctness
tools/                    bundle 导出、生成驱动、HF 对比
model_artifacts/          本地模型 bundle（git 忽略）
generation_outputs/       生成结果（git 忽略）
```

## 构建

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate mini-llm-a40
cd ~/mini_llama_prefill

cmake -S . -B build-a40 -G Ninja \
  -DCMAKE_CUDA_COMPILER="$CONDA_PREFIX/bin/nvcc" \
  -DCUDAToolkit_ROOT="$CONDA_PREFIX" \
  -DCMAKE_CXX_COMPILER="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++" \
  -DCMAKE_CUDA_HOST_COMPILER="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++" \
  -DCMAKE_CUDA_ARCHITECTURES=86

cmake --build build-a40 -j
```

## 导出模型

BF16 bundle 保存真实 16-bit BF16 bit pattern，不是 FP16，也不是转回 FP32 后伪装的 BF16：

```bash
CUDA_VISIBLE_DEVICES=0 python tools/export_hf_llama_model.py \
  --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --dtype bfloat16 \
  --output model_artifacts/tinyllama_bf16 \
  --device cpu
```

FP32 bundle 使用 `--dtype float32 --output model_artifacts/tinyllama_fp32`。两套 bundle 可同时保留，不会相互覆盖。

## 运行生成

```bash
CUDA_VISIBLE_DEVICES=0 python tools/run_tinyllama.py \
  --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --bundle model_artifacts/tinyllama_bf16 \
  --binary ./build-a40/llama_generate \
  --dtype bf16 \
  --prompt "The capital of France is" \
  --max-new-tokens 16 \
  --output generation_outputs/bf16_english
```

把 `--dtype bf16` 和 bundle 换成 `fp32`/`tinyllama_fp32` 即可运行 FP32。`metrics.json` 记录 Prefill、Decode mean/P50、权重/KV/workspace/峰值显存、最终 cache length 以及测量区间的 `cudaMalloc`/`cudaFree` 次数。

## Correctness

Hugging Face reference 使用 `torch_dtype=torch.bfloat16`、eager Attention，并禁用 TF32。BF16 checkpoint 保留原始 2-byte 数据，比较脚本从 `uint16` bit pattern 恢复 BF16 后再计算误差。

### 16-token 真实生成

| Prompt | HF BF16 IDs / CUDA BF16 IDs | Exact | CUDA FP32 与 BF16 |
|---|---|---:|---:|
| `The capital of France is` | `[3681, 29889, 13, 13, 29906, 29889, 350, 29889, 315, 29889, 450, 7483, 310, 7400, 338, 13476]` | PASS | 不同 |
| `中国的首都是` | `[232, 150, 173, 30755, 30882, 850, 991, 597, 1636, 29889, 29920, 2918, 6905, 29889, 510, 29914]` | PASS | 相同 |
| `def fibonacci(n):` | `[13, 1678, 565, 302, 1275, 29871, 29900, 29901, 13, 4706, 736, 29871, 29900, 13, 1678, 25342]` | PASS | 相同 |

英文 FP32 IDs 为：

```text
[3681, 29889, 13, 13, 29906, 29889, 350, 29889,
 450, 7483, 310, 9556, 338, 5115, 29889, 13]
```

BF16 不需要与 FP32 token 序列完全一致，主要 correctness 标准是 CUDA BF16 与 HF BF16。

### 逐层数值对比

以英文 Prefill 为代表：

| Tensor | max_abs | mean_abs | cosine | finite | 初始门槛 |
|---|---:|---:|---:|---:|---:|
| Embedding | 0 | 0 | 1.000001 | PASS | PASS |
| Layer 0 | 1.953e-3 | 4.253e-5 | 0.999994 | PASS | PASS |
| Layer 11 | 1.563e-2 | 1.158e-3 | 1.000001 | PASS | FAIL |
| Layer 21 | 1.000 | 6.280e-3 | 0.999847 | PASS | FAIL |
| Final RMSNorm | 5.281 | 2.025e-2 | 0.999517 | PASS | FAIL |
| Last-token logits | 1.425e-1 | 2.896e-2 | 0.999984 | PASS | FAIL |

三个 prompt 的 16 步 Argmax 和 token IDs 均与 HF BF16 完全一致，且所有 checkpoint 都无 NaN/Inf；但严格逐层绝对误差门槛并未全部通过。误差从 RoPE 后 K cache 开始明显，后续层中存在少量 outlier channel；本项目没有把门槛放宽到 `1.0/10.0` 来制造 PASS。因此，当前状态应准确表述为：

```text
BF16 exact-token correctness: PASS
BF16 finite check:            PASS
BF16 strict layer thresholds: FAIL
```

复现：

```bash
CUDA_VISIBLE_DEVICES=0 python tests/run_full_model_correctness.py \
  --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --bundle model_artifacts/tinyllama_bf16 \
  --binary ./build-a40/llama_generate \
  --dtype bf16 \
  --max-new-tokens 16 \
  --output artifacts_full_model_bf16
```

## A40 性能

测试环境：NVIDIA A40（SM86），CUDA device 0，`mini-llm-a40` 环境，prompt 为 `The capital of France is`，16 个新 token。

| 指标 | FP32 | BF16 | BF16 收益 |
|---|---:|---:|---:|
| Model weights | 4196.36 MiB | 2098.18 MiB | 50.00% 减少 |
| KV Cache (`max_seq_len=256`) | 11.00 MiB | 5.50 MiB | 50.00% 减少 |
| Decode workspace | 1.729 MiB | 1.729 MiB | FP32 state 保留 |
| Peak GPU memory | 4490.25 MiB | 2394.25 MiB | 46.68% 减少 |
| Prefill | 9.002 ms | 5.053 ms | 1.78x |
| Mean Decode | 8.169 ms | 5.393 ms | 1.51x |
| P50 Decode | 8.167 ms | 5.391 ms | 1.51x |
| Decode throughput | 122.42 tok/s | 185.42 tok/s | 1.51x |

BF16 总显存不会精确减半，因为 logits、Attention/Split-KV workspace、RoPE cache、cuBLAS 状态和 allocator overhead 仍包含 FP32 或固定成本。

### GEMM benchmark

| Shape | FP32 ms | BF16 ms | Speedup | BF16 max_abs | cosine |
|---|---:|---:|---:|---:|---:|
| QKV M=1, K=2048, N=2560 | 0.03927 | 0.02196 | 1.79x | 1.935e-4 | 0.999917 |
| QKV M=16, K=2048, N=2560 | 0.04618 | 0.02232 | 2.07x | 通过 | 通过 |
| QKV M=128, K=2048, N=2560 | 0.09313 | 0.03364 | 2.77x | 通过 | 通过 |
| Gate/Up M=1, K=2048, N=5632 | 0.08402 | 0.05304 | 1.58x | 通过 | 通过 |
| Down M=1, K=5632, N=2048 | 0.08325 | 0.04700 | 1.77x | 通过 | 通过 |
| LM Head M=1, K=2048, N=32000 | 0.44933 | 0.23368 | 1.92x | 通过 | 通过 |

Nsight Compute 在当前服务器上因 `ERR_NVGPUCTRPERM` 无法读取 `sm__inst_executed_pipe_tensor`。因此采用可复现的禁用 Tensor Core 对照作为证据：QKV `M=128,K=2048,N=2560` 默认 BF16 为 `0.03344 ms`，设置 `MINI_LLAMA_DISABLE_BF16_TENSOR_CORES=1` 后为 `0.13946 ms`，默认路径快 `4.17x`。这是实测证据，不是仅根据 `cublasGemmEx` API 名称做的推断。

```bash
CUDA_VISIBLE_DEVICES=0 python tests/run_gemm_correctness.py \
  ./build-a40/gemm_bench --all
```

## 64-token 稳定性

BF16 64-token 生成已完成：

```text
prompt length:                         6
generated tokens:                     64
final KV cache length:                69
mean decode:                          5.514 ms
decode throughput:                    181.35 tok/s
peak GPU memory:                      2394.25 MiB
cudaMalloc during measured inference: 0
cudaFree during measured inference:   0
NaN/Inf:                              none
CUDA error:                           none
```

最终 cache length 为 `prompt_len + generated_tokens - 1 = 69`：第一个 token 由 Prefill logits 产生，后续 63 个 token 各提交一次 Decode cache。显存峰值在生成期间保持稳定。

## Regression

```bash
CUDA_VISIBLE_DEVICES=0 python tests/run_block_correctness.py \
  ./build-a40/block_prefill --all

CUDA_VISIBLE_DEVICES=0 python tests/run_decode_correctness.py \
  ./build-a40/block_prefill_decode --all

CUDA_VISIBLE_DEVICES=0 python tests/run_split_kv_correctness.py \
  ./build-a40/decode_attention_bench --all

CUDA_VISIBLE_DEVICES=0 ctest --test-dir build-a40 --output-on-failure
```

本次 A40 结果：Prefill 8/8 shape PASS，Decode 7/7 shape PASS，Split-KV 84/84 PASS，AdjacentPairs/LlamaHalfSplit RoPE PASS，CTest 9/9 PASS。全模型 BF16 测试因上述严格逐层门槛会返回 FAIL，这是预期的诚实结果，不应被误解为 token mismatch 或 NaN/Inf。

## 当前限制

- Runtime 当前针对 batch 1 greedy generation，未实现 continuous batching、paged attention、top-k/top-p、CUDA Graph、FP8/INT8。
- BF16 已实现完整 Prefill/Decode 与 exact-token 对齐，但与 HF eager 的运算顺序和 BF16 rounding point 不完全一致，严格逐层绝对误差仍需收敛。
- Nsight Compute hardware counter 需要管理员开放 NVIDIA performance counter 权限；当前使用 Tensor Core on/off 对照数据验证。
- Attention benchmark 已有 FP32 的完整 shape/dispatch 工具；BF16 全模型路径已实测，但 benchmark CLI 尚未对所有独立 attention 算子暴露 `--dtype bf16` sweep。
- 默认 CTest 不下载模型、不依赖 TinyLlama bundle；真实全模型对齐需要本地 Hugging Face 模型和已导出 bundle。

## 测试产物

模型 bundle、Hugging Face cache、tokenizer、correctness checkpoints、generation outputs、CSV、Nsight 报告、日志和构建可执行文件均不提交到 Git。`.gitignore` 使用精确目录规则，不使用会误伤正常测试资源的全局 `*.bin`。
