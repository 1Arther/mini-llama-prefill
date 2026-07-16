# Mini LLaMA Prefill v10

`v10` 是一个面向 TinyLlama 的完整 FP32 C++/CUDA 推理 Runtime。它从真实
Hugging Face 权重出发，在 CUDA 中执行 Embedding、22 层 Decoder、Prefill、
逐层 KV Cache、单 token Decode、Final RMSNorm、LM Head、GPU Argmax 和
Greedy Generation。

Python 不参与模型主体计算，只负责：

1. 使用 Hugging Face tokenizer 把文本转换为 token IDs；
2. 把 Hugging Face 权重导出成项目的 FP32 bundle；
3. 启动 C++ 可执行程序并解码生成 token；
4. 运行 Hugging Face / 手写 PyTorch correctness reference。

## 已验证模型

```text
model:                   TinyLlama/TinyLlama-1.1B-Chat-v1.0
model_type:              llama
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
bos_token_id:            1
eos_token_id:            2
```

当前 Runtime 只接受以下配置：

```text
model_type=llama
dtype=float32
hidden_act=silu
pretraining_tp=1
attention_bias=false
mlp_bias=false
标准、未缩放的 LLaMA RoPE
hidden_size=q_heads*head_dim
q_heads%kv_heads=0
```

Exporter 和 C++ loader 会明确拒绝不支持的 bias、激活、tensor parallel 配置、
非标准 RoPE scaling 以及非法 shape，不会静默忽略。

## 端到端结构

```text
text
  -> Hugging Face tokenizer                         Python
  -> token IDs
  -> Embedding lookup [T,H]                         CUDA
  -> Decoder layer 0
  -> ...
  -> Decoder layer 21                               C++/CUDA
  -> Final RMSNorm
  -> last-token LM Head [1,V]
  -> deterministic GPU Argmax
  -> generated token g0
  -> Embedding(g0)
  -> 22-layer one-token Decode with per-layer KV Cache
  -> LM Head + Argmax
  -> g1, g2, ...
  -> tokenizer.decode                               Python
```

每个 Decoder Block 复用 v9 已验证的算子链：

```text
RMSNorm
-> packed QKV GEMM
-> Q/K/V layout transform
-> LLaMA half-split RoPE
-> GQA causal attention
-> output GEMM
-> residual add
-> RMSNorm
-> gate/up GEMM
-> SwiGLU
-> down GEMM
-> residual add
```

Prefill 继续使用已有 MHA/GQA/MQA dispatch；Decode 继续使用已有 three-stage、
fused subgroup 和 Split-KV dispatch。

## 目录职责

```text
include/llama_model_bundle.h  全模型 manifest 与流式权重读取接口
include/rope_cache.h          22 层共享 RoPE cache
include/llama_kv_cache.h      多层 KV Cache 与统一提交
include/llama_model.h         Embedding + Decoder Stack + Final Norm + LM Head
include/llama_causal_lm.h     Greedy Generation 时序

src/embedding_cuda.cu         GPU Embedding lookup 与 last-row 提取
src/argmax_cuda.cu            确定性 GPU Argmax
src/rope_cache.cpp            RoPE cos/sin cache 构建
src/llama_kv_cache.cpp        多层 cache 管理
src/llama_model_bundle.cpp    完整 bundle 严格 parser
src/llama_model.cpp           22 层 Prefill/Decode Runtime
src/llama_causal_lm.cpp       生成循环、计时与 checkpoint
src/llama_generate_main.cpp   C++ CLI

tools/export_hf_llama_model.py  全模型权重导出
tools/run_tinyllama.py          文本入口
tools/compare_full_llama.py     HF / manual / CUDA 逐层比较
tests/run_full_model_correctness.py  三 prompt 端到端测试
```

v9 的 `LlamaLayerBundle`、`real_llama_layer` 和单层测试保持原样可用。

## 全模型 Bundle

导出目录：

```text
model_artifacts/tinyllama_fp32/
├── manifest.cfg
├── manifest.json
├── embed_tokens.bin             [V,H]
├── final_norm.bin               [H]
├── lm_head.bin                  [H,V]，仅 untied 时存在
└── layers/
    ├── 000/
    │   ├── rms1.bin             [H]
    │   ├── rms2.bin             [H]
    │   ├── wqkv.bin             [H,H+2*KVH*D]
    │   ├── wo.bin               [H,H]
    │   ├── wgate.bin            [H,I]
    │   ├── wup.bin              [H,I]
    │   └── wdown.bin            [I,H]
    ├── ...
    └── 021/
```

Hugging Face Linear 权重是 `[out_features,in_features]`，项目 GEMM 使用
`A[M,K] * B[K,N]`，因此所有 Linear 权重在导出时转置。Packed QKV 顺序固定为：

```text
[Q | K | V]
```

`manifest.cfg` 给 C++ parser 使用；`manifest.json` 为每个 tensor 文件记录
`path/shape/numel/dtype/bytes/sha256/finite`。Exporter 写完后重新读取文件，
验证字节数、SHA256 和所有元素有限。C++ 至少再次验证每个文件的预期 shape
和实际字节数，错误消息包含完整文件路径。

全模型 loader 不会先把 1.1B 参数全部放进 host vector。它逐层执行：

```text
读取一层 7 个文件 -> 上传 GPU -> 构造 Block -> 释放该层 host vector
```

Embedding、Final Norm 和 LM Head 同样逐文件读取并立即释放 host 临时数据。
若 `tie_word_embeddings=true`，LM Head 直接通过 transpose-B GEMM 使用设备上的
Embedding table，不导出、不分配第二份权重。

## RoPE 与 KV Cache

真实 LLaMA 使用 half-split 配对：

```text
(d, d + rotary_dim/2)
```

22 个 Block 共享同一个 `RopeCache`，cache 布局为：

```text
cos/sin: [runtime_max_seq_len, rotary_dim/2]
```

每层 K/V 数据独立，布局固定为连续 BHSD：

```text
[B, KVH, max_seq_len, D]
```

多层 Decode 使用事务式提交：所有 Block 都在相同 `position` 写入各自
`cache[position]`，但不立即修改 length。只有 22 层和 Final RMSNorm 都成功后，
`LlamaKVCache::set_length_all(position+1)` 才统一提交。若中途失败，已写数据仍处于
不可见区域，不会被下一次 attention 读取。Prefill 也在全层成功后统一提交 `T`。

## 生成时序

生成第一个 token 时只做一次 prompt Prefill：

```text
Prefill(prompt) -> logits(prompt last position) -> argmax -> g0
```

之后才把 `g0` 作为 Decode 输入：

```text
Decode(g0) -> g1
Decode(g1) -> g2
...
```

不会错误地把 prompt 最后一个 token 再 Decode 一次。Argmax 在单个 CUDA block
上规约任意大小 vocab；值相同时选择更小 token ID，发现 NaN/Inf 时明确报错，
每步只拷回最终 token ID 和有限性标志，不拷回完整 logits。

## 显存与分配

`Tensor` 使用按精确字节数复用的 CUDA caching allocator。正式计时前，Runtime
用相同 prompt shape 和独立临时 cache 预热 Prefill/Decode；临时状态随后销毁，
不会影响正式生成。最终三组实测的正式推理区间均为：

```text
cudaMalloc calls during measured inference: 0
```

A40、`max_seq_len=256` 的实测/计算内存：

| 项目 | MiB |
|---|---:|
| Embedding | 250.000 |
| 22 层 Decoder 权重 | 3696.344 |
| Final RMSNorm | 0.008 |
| LM Head | 250.000 |
| 总权重 | 4196.352 |
| 共享 RoPE cache | 0.063 |
| 22 层 KV Cache | 11.000 |
| 22 层 Decode workspace | 1.729 |
| 进程峰值 GPU memory | 4490.250 |

## 构建

```bash
cd ~/mini_llama_prefill
conda activate mini-llm-a40

cmake -S . -B build-a40 -G Ninja \
  -DCMAKE_CUDA_COMPILER="$CONDA_PREFIX/bin/nvcc" \
  -DCUDAToolkit_ROOT="$CONDA_PREFIX" \
  -DCMAKE_CXX_COMPILER="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++" \
  -DCMAKE_CUDA_HOST_COMPILER="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++" \
  -DCMAKE_CUDA_ARCHITECTURES=86

cmake --build build-a40 --clean-first -j
```

cuBLAS handle 全局复用，并显式设置 `CUBLAS_PEDANTIC_MATH`，避免 A40 默认 TF32
在 22 层后累积误差。

## 导出权重

```bash
CUDA_VISIBLE_DEVICES=0 python tools/export_hf_llama_model.py \
  --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --output model_artifacts/tinyllama_fp32 \
  --device cpu
```

目标目录非空时 exporter 会拒绝覆盖；明确传入 `--force` 才会重建。网络受限时：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

## 文本生成

英文：

```bash
CUDA_VISIBLE_DEVICES=0 python tools/run_tinyllama.py \
  --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --bundle model_artifacts/tinyllama_fp32 \
  --binary ./build-a40/llama_generate \
  --prompt "The capital of France is" \
  --max-new-tokens 16 \
  --output generation_outputs/english
```

中文和代码：

```bash
CUDA_VISIBLE_DEVICES=0 python tools/run_tinyllama.py \
  --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --bundle model_artifacts/tinyllama_fp32 \
  --binary ./build-a40/llama_generate \
  --prompt "中国的首都是" \
  --max-new-tokens 16 \
  --output generation_outputs/chinese

CUDA_VISIBLE_DEVICES=0 python tools/run_tinyllama.py \
  --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --bundle model_artifacts/tinyllama_fp32 \
  --binary ./build-a40/llama_generate \
  --prompt "def fibonacci(n):" \
  --max-new-tokens 16 \
  --output generation_outputs/code
```

`run_tinyllama.py` 会记录是否加入 BOS、是否使用 chat template 和实际 prompt
token IDs。C++ 输出：

```text
prompt_ids.txt
generated_ids.txt
all_ids.txt
metrics.json
```

加 `--dump-checkpoints` 后还会导出 Prefill 与每个 Decode 步骤的 Embedding、
Layer 0/11/21、Final Norm、last-token logits、argmax 以及三层有效 K/V cache。
未使用的 `[current_len,max_seq_len)` cache 区域不会导出。

## Correctness

完整测试：

```bash
CUDA_VISIBLE_DEVICES=0 python tests/run_full_model_correctness.py \
  --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --bundle model_artifacts/tinyllama_fp32 \
  --binary ./build-a40/llama_generate \
  --max-new-tokens 8 \
  --output artifacts_full_model
```

Reference 每步把 `prompt + 已生成 token` 完整重算，避免依赖 Transformers Cache
API 版本；比较 Embedding、Layer 0/11/21、Final Norm、logits、argmax 和有效 K/V
cache。英文短 prompt 还会流式读取 bundle，手写执行全部 22 层，与 HF 交叉验证。

英文 Prefill 的代表性误差：

| Checkpoint | max_abs | mean_abs |
|---|---:|---:|
| Embedding | 0 | 0 |
| Layer 0 | 1.192093e-7 | 3.360995e-9 |
| Layer 11 | 6.103516e-5 | 7.486981e-8 |
| Layer 21 | 1.068115e-4 | 3.827668e-7 |
| Final RMSNorm | 5.839467e-4 | 1.188681e-6 |
| Last-token logits | 1.525879e-5 | 2.319748e-6 |

三组 8-token greedy 结果：

| Prompt | Prompt IDs | HF/CUDA generated IDs | Exact |
|---|---|---|---|
| `The capital of France is` | `1 450 7483 310 3444 338` | `3681 29889 13 13 29906 29889 350 29889` | PASS |
| `中国的首都是` | `1 29871 30275 30356 30210 31688 30769 30392` | `232 150 173 30755 30882 850 991 597` | PASS |
| `def fibonacci(n):` | `1 822 18755 265 21566 29898 29876 1125` | `13 1678 565 302 1275 29871 29900 29901` | PASS |

对应生成片段分别为 `Paris.`、`哪里？](https://` 和 `if n == 0:`。文本自然度
不是 correctness 标准；核心标准是相同输入下逐层误差受控且每步 argmax 完全一致。

## A40 性能

环境：A40、FP32、batch=1、`max_seq_len=256`、8 个生成 token。CUDA Event 只
统计模型推理，不含权重加载、tokenizer、文件 IO 和预热。

| Prompt | T | Prefill ms | Prefill tok/s | Mean Decode ms | Decode tok/s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| 英文 | 6 | 8.977 | 668.409 | 8.149 | 122.710 | 4490.250 |
| 中文 | 8 | 9.089 | 880.164 | 8.148 | 122.734 | 4490.250 |
| 代码 | 8 | 9.084 | 880.629 | 8.182 | 122.223 | 4490.250 |

权重加载约 2.4–2.6 秒，不计入上述推理延迟。

## Regression

普通 CTest 不下载真实模型：

```bash
CUDA_VISIBLE_DEVICES=0 ctest --test-dir build-a40 --output-on-failure
```

真实模型测试只有配置以下参数时才注册：

```bash
-DREAL_LLAMA_MODEL_DIR=TinyLlama/TinyLlama-1.1B-Chat-v1.0
-DREAL_LLAMA_BUNDLE_DIR=$PWD/model_artifacts/tinyllama_fp32
```

v10 已回归：Synthetic Prefill、Synthetic Decode、MHA/GQA/MQA、D64/D128、
AdjacentPairs、LlamaHalfSplit、Split-KV、v9 real layer 0 short/T=128、layer 1
short，以及完整 TinyLlama 三 prompt 测试。

## 当前限制

```text
batch=1
FP32 only
greedy argmax only
TinyLlama validated
连续 BHSD KV Cache
无 Paged Attention
无 continuous batching
无 FP16/BF16
无量化
无 top-k/top-p
```
