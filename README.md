# Mini LLaMA Prefill / Decode CUDA 原型（v7）

这是一个面向学习和验证的单层 LLaMA-style Transformer CUDA FP32 原型。v7 在 v6 的 GQA Prefill Block 基础上补齐了统一 KV Cache、Prefill 写 cache、单 token Decode，以及 GQA Decode Attention 的三段式与 fused subgroup 两条实现。

当前仍然不是完整 LLM runtime：没有 tokenizer、embedding、多层 decoder、sampling、lm_head、FP16/BF16/Tensor Core 和真实权重加载。本仓库重点是把单层 Transformer Block 的 Prefill/Decode 数据流和 CUDA kernel correctness 先跑通。

## 1. 当前能力

Prefill 输入输出：

```text
input : [B*T, H]
output: [B*T, H]
```

Decode 输入输出：

```text
input : [B, H]      # 单 token
output: [B, H]
```

Block 链路：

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

Prefill 阶段 attention 使用当前序列的 Q/K/V；如果传入 `KVCache*`，会把 RoPE 后的 K/V 写入 cache。Decode 阶段只输入一个 token，先投影出 Q/K/V，对 Q/K 做带 position offset 的 RoPE，再把当前 token 的 K/V 写入 cache，最后对完整 cache 做 GQA decode attention。

## 2. GQA 与 KV Cache 布局

显式区分 Q heads 和 KV heads：

```text
D = H / q_heads
group_size = q_heads / kv_heads
kv_head = q_head / group_size
```

Prefill 临时 Q/K/V 使用 BHSD：

```text
q: [B, q_heads,  T, D]
k: [B, kv_heads, T, D]
v: [B, kv_heads, T, D]
```

统一 KV Cache 固定为：

```text
key_cache  : [B, KVH, max_seq_len, D]
value_cache: [B, KVH, max_seq_len, D]
```

线性地址：

```text
((b * KVH + kvh) * max_seq_len + pos) * D + d
```

`KVCache::length()` 表示当前已经写入并允许 attention 访问的 token 数。Prefill 写入 `[0, T)` 后 length 变为 `T`；第 `i` 个 decode token 写入 `position = length`，attention 使用 `cache_len = position + 1`，成功后 length 更新为 `position + 1`。

## 3. Prefill 与 Decode 接口

核心接口在 `TransformerBlockLayer`：

```cpp
TransformerBlockOutput forward_prefill(Tensor input, KVCache* cache = nullptr);
TransformerDecodeOutput forward_decode(Tensor input, KVCache& cache);
```

`forward_prefill`：

```text
[B*T, H]
-> RMSNorm
-> QKV GEMM
-> layout transform 得到 q/k/v
-> RoPE(q/k, position_offset=0)
-> 可选写入 cache 的 k/v
-> causal prefill attention
-> 后续 Output GEMM + MLP
```

`forward_decode`：

```text
[B, H]
-> RMSNorm
-> QKV GEMM, T=1
-> layout transform 得到 q/k/v
-> RoPE(q/k, position_offset=cache.length)
-> 写入 cache[position]
-> GQA decode attention over cache[0:position+1]
-> 后续 Output GEMM + MLP
```

错误路径会直接抛异常：空 cache decode、cache 维度不匹配、decode 输入 shape 不是 `[B,H]`、cache 溢出等都在测试中覆盖。

## 4. Decode Attention 实现

Decode attention 输入：

```text
q      : [B, QH, D]
k_cache: [B, KVH, max_seq_len, D]
v_cache: [B, KVH, max_seq_len, D]
out    : [B, QH*D]
```

三段式实现：

```text
1. q @ k -> scores [B, QH, cache_len]
2. softmax(scores)
3. probs @ v -> out [B, QH*D]
```

Fused subgroup 实现：

```text
blockDim.x = 128
BLOCK_N = 32
LANES_PER_TOKEN = 4
每个 block 负责一个 (B, QH)
每个 4-lane subgroup 协作计算一个 token 的 QK score
使用 online softmax：m/l/acc 逐 tile 更新
不在 shared/global memory 中保存完整 scores/probs
```

online softmax 更新公式：

```text
m_new = max(m_old, tile_max)
alpha = exp(m_old - m_new)
p = exp(score - m_new)
l_new = alpha * l_old + sum(p)
acc = alpha * acc_old + p @ V_tile
```

当前 fused subgroup 支持 `D=64` 和 `D=128`，cache tail 不要求是 tile size 整数倍。

## 5. Dispatch 策略

Prefill attention 沿用 v6 的 naive / tiled / D128 warp-tiled dispatch。Decode attention 的默认策略基于 A40 实测：

```text
D in {64, 128} && cache_len <= 128 -> fused_subgroup
其他已支持 shape                         -> three_stage
```

可以打开日志观察实际路径：

```bash
MINI_LLAMA_LOG_DECODE_ATTENTION_DISPATCH=1 ./build-a40/block_prefill_decode ...
```

说明：fused subgroup 在短 cache 上收益明显，但 cache_len >= 256 时三段式更快，因此默认不会强行走 fused。

## 6. 构建

推荐环境：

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

已有 `build` 目录时也可以直接：

```bash
cmake --build build -j
```

## 7. 正确性验证

Prefill 对齐：

```bash
CUDA_VISIBLE_DEVICES=0 ./build-a40/block_prefill
CUDA_VISIBLE_DEVICES=0 python tools/compare_torch.py
```

Prefill + Decode 对齐：

```bash
CUDA_VISIBLE_DEVICES=0 ./build-a40/block_prefill_decode \
  --batch 1 \
  --prefill-len 16 \
  --decode-steps 2 \
  --hidden 512 \
  --q-heads 8 \
  --kv-heads 2 \
  --intermediate 2048 \
  --max-seq-len 128
CUDA_VISIBLE_DEVICES=0 python tools/compare_decode_torch.py
```

完整测试：

```bash
CUDA_VISIBLE_DEVICES=0 python tests/run_decode_correctness.py ./build-a40/block_prefill_decode --all
CUDA_VISIBLE_DEVICES=0 ctest --test-dir build-a40 --output-on-failure
```

本轮 A40 实测通过：

```text
ctest: 5/5 passed
block_correctness_smoke      PASS
block_correctness_all_shapes PASS
decode_correctness_smoke     PASS
decode_correctness_all       PASS
decode_error_cases           PASS
```

代表性 Prefill 误差：

```text
Packed QKV max_abs=5.960464e-08
Q          max_abs=5.960464e-08
K          max_abs=5.960464e-08
V          max_abs=5.960464e-08
Attention  max_abs=1.490116e-08
MLP        max_abs=4.656613e-10
Block      max_abs=1.490116e-08
```

代表性 Decode 误差：

```text
gqa_decode D=64:
Prefill K Cache max_abs=2.682209e-07
Prefill V Cache max_abs=1.788139e-07
Decode QKV      max_abs=1.490116e-07
Decode Q        max_abs=2.682209e-07
Decode K        max_abs=2.384186e-07
Decode V        max_abs=1.490116e-07
Attention       max_abs=4.470348e-08
Block           max_abs=2.980232e-08
K Cache         max_abs=2.682209e-07
V Cache         max_abs=1.788139e-07

gqa_d128:
Prefill K Cache max_abs=5.066395e-07
Prefill V Cache max_abs=2.384186e-07
Decode Q        max_abs=4.470348e-07
Decode K        max_abs=2.980232e-07
Attention       max_abs=5.960464e-08
Block           max_abs=7.450581e-08
```

RoPE 后的 Q/K cache 在长序列上受 C++ cache 生成与 PyTorch reference 浮点路径差异影响，测试阈值单独设为 `5e-5`；Attention、MLP、Block 仍按 `1e-5` 校验。

## 8. Decode Attention Benchmark

单次 benchmark：

```bash
CUDA_VISIBLE_DEVICES=0 ./build-a40/decode_attention_bench \
  --batch 1 \
  --cache-len 128 \
  --max-seq-len 8192 \
  --q-heads 32 \
  --kv-heads 8 \
  --head-dim 128 \
  --warmup 20 \
  --iters 200 \
  --repeat 3
```

A40 结果：

```text
B=1, cache_len=128, max_seq_len=8192, QH=32, KVH=8, D=128
three_stage      32.373760 us, max_abs=0.000000e+00, speedup=1.000x
fused_subgroup   22.384642 us, max_abs=2.235174e-08, speedup=1.446x
default_dispatch 22.384642 us, max_abs=2.235174e-08, speedup=1.446x
```

Sweep：

```bash
CUDA_VISIBLE_DEVICES=0 python tools/run_decode_attention_sweep.py \
  --binary ./build-a40/decode_attention_bench \
  --output /tmp/decode_sweep_qh32_kvh8_d128_v7.csv \
  --q-heads 32 \
  --kv-heads 8 \
  --head-dim 128 \
  --warmup 20 \
  --iters 200 \
  --repeat 3
```

A40 sweep 关键结果：

```text
cache_len  default_path      default_us  max_abs_error
1          fused_subgroup      4.874240  0.000000e+00
16         fused_subgroup      5.928960  2.235174e-08
32         fused_subgroup      7.091200  2.235174e-08
64         fused_subgroup     12.175360  1.862645e-08
128        fused_subgroup     22.251520  2.235174e-08
256        three_stage        35.256317  0.000000e+00
512        three_stage        42.373119  0.000000e+00
1024       three_stage       104.663040  0.000000e+00
2048       three_stage       202.173431  0.000000e+00
4096       three_stage       377.625610  0.000000e+00
8192       three_stage       721.914917  0.000000e+00
```

## 9. Artifact

`block_prefill` 写到 `artifacts/`：

```text
qkv_cuda.bin
q_cuda.bin
k_cuda.bin
v_cuda.bin
attn_cuda.bin
mlp_cuda.bin
block_cuda.bin
meta.json
```

`block_prefill_decode` 写到 `artifacts_decode/`：

```text
meta.json
prefill_input.bin
prefill_k_cuda.bin
prefill_v_cuda.bin
cache_k_after_prefill.bin
cache_v_after_prefill.bin
decode_input_i.bin
decode_i_qkv_cuda.bin
decode_i_q_cuda.bin
decode_i_k_cuda.bin
decode_i_v_cuda.bin
decode_i_attn_cuda.bin
decode_i_block_cuda.bin
cache_k_after_decode_i.bin
cache_v_after_decode_i.bin
```

这些文件用于 PyTorch reference 对齐，不应提交到 git。

## 10. 代码结构

```text
include/kv_cache.h                     统一 KVCache 类
include/ops.h                          CUDA op 接口
include/transformer_block.h            Prefill/Decode Block 接口
src/kv_cache.cpp                       KVCache host 侧状态管理
src/kv_cache_cuda.cu                   Prefill/Decode K/V cache 写入
src/gqa_decode_attention_cuda.cu       三段式与 fused subgroup decode attention
src/attention_cuda.cu                  Prefill causal attention
src/attn_layout_transform_cuda.cu      packed QKV -> BHSD Q/K/V
src/rope_cuda.cu                       Q/K fused RoPE cache kernel
src/transformer_block.cpp              单层 Block Prefill/Decode 编排
src/decode_main.cpp                    Prefill + Decode demo 与 artifact 导出
benchmarks/decode_attention_bench.cu   decode attention benchmark
tools/compare_decode_torch.py          PyTorch decode reference 对齐
tools/run_decode_attention_sweep.py    decode attention sweep
tests/run_decode_correctness.py        多 shape correctness
tests/decode_error_cases.cpp           直接 API 异常路径测试
```
