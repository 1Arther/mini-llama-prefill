# Mini LLaMA Prefill / Decode CUDA 原型（v9）

这是一个用于学习和验证的单层 LLaMA-style Transformer CUDA FP32 原型。v9 在 v8 的合成权重 Prefill/Decode、GQA、KV Cache、Decode Attention 与 Split-KV 基础上，新增“真实 Hugging Face LLaMA 单层”导出、加载、运行和数值对齐。

当前仍然不是完整 LLM runtime：没有 tokenizer runtime、embedding、多层 decoder stack、lm_head、sampling、FP16/BF16、量化、Paged KV Cache 或 continuous batching。v9 的目标是：把一个真实 HF LLaMA decoder layer 的权重和真实 hidden states 接入现有 CUDA 单层 Block，并证明 CUDA 输出与 PyTorch 手写 reference、HF DecoderLayer 输出一致。

## 1. Block 数据流

Prefill 输入输出：

```text
input : [B*T, H]
output: [B*T, H]
```

Decode 输入输出：

```text
input : [B, H]
output: [B, H]
```

计算链路：

```text
x
-> RMSNorm
-> QKV GEMM
-> attn_layout_transform
-> RoPE(Q/K)
-> Attention
-> Output GEMM
-> Residual Add + RMSNorm
-> Gate/Up GEMM
-> SwiGLU
-> Down GEMM
-> Residual Add
-> y
```

`forward_prefill(input, KVCache*)` 会把 RoPE 后的 K 和 V 写入 cache；`forward_decode(input, KVCache&)` 只处理一个 token，使用 `position = cache.length()` 做 RoPE offset，写入当前 K/V 后对 `[0, position + 1)` 做 GQA decode attention。checkpoint 中的 `q_cuda.bin` / `k_cuda.bin` 均为 RoPE 后张量，`v_cuda.bin` 不做 RoPE。

## 2. 合成路径与真实路径

合成路径继续使用 v8 默认行为：

```text
RoPE style = adjacent_pairs
pair       = (0,1), (2,3), ...
weights    = 程序内随机生成 FP32
```

真实 HF LLaMA 路径使用：

```text
RoPE style = llama_half_split
pair       = (d, d + rotary_dim / 2)
weights    = tools/export_hf_llama_layer.py 从 HF 模型导出 FP32
```

新增枚举：

```cpp
enum class RopeStyle {
    AdjacentPairs,
    LlamaHalfSplit
};
```

`AdjacentPairs` 是默认值，保证原有合成测试不迁移、不破坏。真实 LLaMA bundle 的 `manifest.cfg` 必须写 `rope_style=llama_half_split`。

## 3. HF 权重布局

HF `nn.Linear.weight` 存储为：

```text
[out_features, in_features]
```

本项目 GEMM 接口为：

```text
C[M, N] = A[M, K] * B[K, N]
```

因此导出脚本会对所有 Linear 权重转置成 `[in_features, out_features]`：

```python
wq = q_proj.weight.float().t().contiguous()
wk = k_proj.weight.float().t().contiguous()
wv = v_proj.weight.float().t().contiguous()
wqkv = torch.cat([wq, wk, wv], dim=1)
```

真实 bundle 的权重 shape：

```text
rms1  : [H]
rms2  : [H]
wqkv  : [H, H + 2 * KVH * D]，顺序 [Q | K | V]
wo    : [H, H]
wgate : [H, I]
wup   : [H, I]
wdown : [I, H]
```

## 4. Bundle 格式

导出目录默认放在 `model_artifacts/`，该目录已加入 `.gitignore`，不会提交真实模型数据。

核心文件：

```text
manifest.json
manifest.cfg
token_ids.bin
attention_mask.bin
prefill_input.bin
hf_prefill_output.bin
decode_input_0.bin
hf_decode_output_0.bin
...
rms1.bin rms2.bin wqkv.bin wo.bin wgate.bin wup.bin wdown.bin
```

`manifest.cfg` 是 C++ loader 使用的 key=value 文件，必需字段：

```text
model_name, layer_index, dtype, batch, prefill_len, decode_steps,
hidden, intermediate, q_heads, kv_heads, head_dim, group_size,
max_position_embeddings, rope_theta, rotary_dim, rope_style,
rms_eps, qkv_width
```

C++ loader 会检查重复 key、缺失 key、整数/浮点解析、dtype、QKV 宽度和每个 `.bin` 文件字节数。`manifest.json` 记录 shape、numel、dtype、bytes、sha256，供人工审计。

## 5. 真实 LLaMA 使用方式

首次下载 TinyLlama 如果直连 HF 失败，可以使用镜像：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

导出 layer 0 短 prefill + decode：

```bash
CUDA_VISIBLE_DEVICES=0 python tools/export_hf_llama_layer.py \
  --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --layer-index 0 \
  --max-prefill-tokens 32 \
  --decode-steps 2 \
  --output model_artifacts/tinyllama_l0_t32_d2 \
  --device cuda
```

运行 C++ CUDA 单层：

```bash
CUDA_VISIBLE_DEVICES=0 ./build/real_llama_layer \
  --bundle model_artifacts/tinyllama_l0_t32_d2 \
  --output artifacts_real
```

对齐 HF、PyTorch 手写 reference 和 CUDA checkpoint：

```bash
CUDA_VISIBLE_DEVICES=0 python tools/compare_real_llama.py \
  --bundle model_artifacts/tinyllama_l0_t32_d2 \
  --artifacts artifacts_real
```

输出目录 `artifacts_real/` 已加入 `.gitignore`。其中：

```text
artifacts_real/meta.json
artifacts_real/prefill/qkv_cuda.bin
artifacts_real/prefill/q_cuda.bin
artifacts_real/prefill/k_cuda.bin
artifacts_real/prefill/v_cuda.bin
artifacts_real/prefill/attn_cuda.bin
artifacts_real/prefill/mlp_cuda.bin
artifacts_real/prefill/block_cuda.bin
artifacts_real/prefill/cache_k_cuda.bin
artifacts_real/prefill/cache_v_cuda.bin
artifacts_real/decode_i/...
```

## 6. 本次实测结果（A40 / CUDA FP32）

目标模型：`TinyLlama/TinyLlama-1.1B-Chat-v1.0`。

模型结构确认：

```text
QH=32
KVH=4
D=64
group_size=8
```

layer 0，短 prefill，`prefill_len=11`，`decode_steps=2`：

```text
prefill manual vs HF block  max_abs=8.940697e-08  mean_abs=2.548411e-09  PASS
prefill block cuda          max_abs=5.960464e-08  mean_abs=1.840504e-09  PASS
decode 0 manual vs HF       max_abs=3.725290e-08  mean_abs=2.751264e-09  PASS
decode 0 block cuda         max_abs=1.490116e-08  mean_abs=1.190159e-09  PASS
decode 1 manual vs HF       max_abs=8.940697e-08  mean_abs=1.700272e-09  PASS
decode 1 block cuda         max_abs=5.960464e-08  mean_abs=9.801511e-10  PASS
Real LLaMA Correctness: PASS
```

layer 0，长 prefill，`prefill_len=128`，`decode_steps=1`：

```text
prefill manual vs HF block  max_abs=1.788139e-07  mean_abs=3.811337e-09  PASS
prefill block cuda          max_abs=1.192093e-07  mean_abs=1.926405e-09  PASS
decode 0 manual vs HF       max_abs=7.450581e-08  mean_abs=7.978130e-09  PASS
decode 0 block cuda         max_abs=2.980232e-08  mean_abs=1.937934e-09  PASS
Real LLaMA Correctness: PASS
```

layer 1，短 prefill，`prefill_len=11`，`decode_steps=2`：

```text
prefill manual vs HF block  max_abs=8.940697e-08  mean_abs=7.467542e-09  PASS
prefill block cuda          max_abs=5.960464e-08  mean_abs=5.010551e-09  PASS
decode 0 manual vs HF       max_abs=5.960464e-08  mean_abs=4.700894e-09  PASS
decode 0 block cuda         max_abs=1.490116e-08  mean_abs=2.789960e-09  PASS
decode 1 manual vs HF       max_abs=5.960464e-08  mean_abs=2.074742e-09  PASS
decode 1 block cuda         max_abs=9.313226e-09  mean_abs=1.236899e-09  PASS
Real LLaMA Correctness: PASS
```

默认阈值：`max_abs <= 5e-4` 且 `mean_abs <= 1e-5`。

## 7. 构建与回归

```bash
conda activate mini-llm-a40
cd ~/mini_llama_prefill
cmake --build build --clean-first -j
```

合成 prefill：

```bash
CUDA_VISIBLE_DEVICES=0 ./build/block_prefill
CUDA_VISIBLE_DEVICES=0 python tools/compare_torch.py
```

合成 decode：

```bash
CUDA_VISIBLE_DEVICES=0 ./build/block_prefill_decode
CUDA_VISIBLE_DEVICES=0 python tools/compare_decode_torch.py
```

RoPE style 独立测试：

```bash
CUDA_VISIBLE_DEVICES=0 ctest --test-dir build --output-on-failure -R rope_style_correctness
```

完整 CTest：

```bash
CUDA_VISIBLE_DEVICES=0 ctest --test-dir build --output-on-failure
```

## 8. v9 新增文件

```text
include/model_bundle.h
src/model_bundle.cpp
src/real_llama_main.cpp
tools/export_hf_llama_layer.py
tools/compare_real_llama.py
tests/rope_style_dump.cpp
tests/run_rope_style_correctness.py
```

## 9. 边界

v9 只验证单个 decoder layer：真实 hidden states 输入、真实 layer weights、真实 HF layer 输出。它不负责从 token 到 embedding，也不负责多层串联和 logits。下一阶段如果要继续做完整 Mini LLaMA runtime，需要新增 tokenizer/embedding/layer stack/lm_head，以及更适合实际推理的 FP16/BF16 和 KV cache 管理。
