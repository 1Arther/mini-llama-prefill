# Mini LLaMA Prefill / Decode CUDA 原型（v8）

这是一个面向学习和验证的单层 LLaMA-style Transformer CUDA FP32 原型。v8 在 v7 的 MHA/GQA/MQA Prefill、统一 KV Cache、单 token Decode、three-stage / fused subgroup Decode Attention 基础上，新增 Split-KV Decode Attention，用于提升长 cache decode 的并行度。

当前仍然不是完整 LLM runtime：没有 tokenizer、embedding、多层 decoder、lm_head、sampling、真实权重加载、FP16/BF16、Tensor Core、Paged KV Cache 或 continuous batching。本仓库的目标是把单层 Transformer Block 的 Prefill/Decode 数据流和 CUDA kernel correctness 先跑通。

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

`forward_prefill(input, KVCache*)` 会把 RoPE 后的 K 和 V 写入 cache；`forward_decode(input, KVCache&)` 只处理一个 token，使用 `position = cache.length()` 做 RoPE offset，写入当前 K/V 后对 `[0, position + 1)` 做 GQA decode attention。attention 成功后才更新 host 侧 cache length。

## 2. GQA 与 KV Cache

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

Decode attention 不会把 K/V 展开成 QH 份，kernel 内按 `kv_head = q_head / group_size` 读取。

## 3. 为什么需要 Split-KV

v7 的 fused subgroup kernel 是一个 CTA 负责一个 `(B, q_head)`。当 cache_len 很长时，每个 CTA 必须串行扫描所有 KV tile，grid 通常只有 `B * QH` 个 CTA，GPU 并行度不足。Split-KV 把同一个 `(B, q_head)` 的 cache range 再切成多个 split，让 grid 变成：

```text
grid = [num_splits, QH, B]
```

这样长 cache 下会有更多 CTA 并行扫描 KV。Split-KV 是两 kernel 路径：

```text
partial kernel + merge kernel
```

benchmark 中的 Split-KV latency 包含两次 kernel launch 的总耗时。

## 4. Split-KV 数学

每个 split 只在自己的 token 区间内计算未归一化 partial state：

```text
m_j   = max(score_s) within split j
l_j   = sum_s exp(score_s - m_j)
acc_j = sum_s exp(score_s - m_j) * V_s
```

merge 阶段使用稳定 softmax 合并，不能直接平均 partial output：

```text
m = max_j(m_j)
weight_j = exp(m_j - m)
l = sum_j weight_j * l_j
acc[d] = sum_j weight_j * acc_j[d]
out[d] = acc[d] / l
```

`num_splits=1` 时也走同一套公式，因此数学上仍与 three-stage reference 对齐。

## 5. Split-KV Kernel 设计

Partial kernel：

```text
grid.x = num_splits
grid.y = num_q_heads
grid.z = B
blockDim.x = 128
BLOCK_N = 32
LANES_PER_TOKEN = 4
```

每个 CTA 负责一个 `(b, q_head, split_id)`：

```text
split_start = split_id * split_size
split_end = min(split_start + split_size, cache_len)
```

QK 计算复用 v7 fused subgroup 方式：

```text
token_in_tile = threadIdx.x / 4
subgroup_lane = threadIdx.x % 4
lane 0: d=0,4,8,...
lane 1: d=1,5,9,...
lane 2: d=2,6,10,...
lane 3: d=3,7,11,...
```

每个 4-lane subgroup 通过 `__shfl_down_sync(..., width=4)` 得到一个 token 的 score。Decode 只扫描有效历史 `[0, cache_len)`，没有 future token，因此 mask 只需要处理 split tail 和 tile tail。

Accumulator：

```text
D=64 : threadIdx.x < 64 负责输出维度
D=128: threadIdx.x < 128 负责输出维度
```

不使用 atomicAdd；只在 split 结束时写一次 partial workspace。

Merge kernel：

```text
一个 CTA 负责一个 (B, QH)
先归约 global_max
再归约 global_sum
最后每个 d 合并 partial_acc 并除以 global_sum
```

## 6. Workspace

`DecodeAttentionWorkspace` 在 Block 构造或 benchmark 计时前一次性分配：

```text
scores      : [B, QH, max_seq_len]
probs       : [B, QH, max_seq_len]
partial_max : [B, QH, max_num_splits]
partial_sum : [B, QH, max_num_splits]
partial_acc : [B, QH, max_num_splits, D]
```

```text
max_num_splits = ceil(max_seq_len / min_split_size)
min_split_size = 128
```

Split-KV 不依赖 scores/probs；scores/probs 只保留给 three-stage。`forward_decode` 和 benchmark timing loop 内不做 workspace 分配。

典型显存占用示例，`B=1,QH=32,D=128,max_seq_len=16384,min_split_size=128`：

```text
scores + probs      ~= 4.00 MiB
partial_max/sum     ~= 0.03 MiB
partial_acc         ~= 2.00 MiB
total workspace     ~= 6.03 MiB
```

## 7. Decode Dispatch

默认 decode attention 现在有三条路径：

```text
cache_len <= 128 -> fused_subgroup
129 <= cache_len < 256 -> three_stage
cache_len >= 256 -> split_kv
```

Split-KV 默认 split_size 来自 A40 实测：

```text
D=64, B=1:
  cache_len >= 16384 -> split_size=256
  otherwise          -> split_size=128

D=64, B>1:
  cache_len >= 16384 -> split_size=512
  cache_len >= 8192  -> split_size=256
  otherwise          -> split_size=128

D=128, QH<32:
  cache_len >= 16384 -> split_size=256
  otherwise          -> split_size=128

D=128, QH>=32:
  cache_len >= 16384 -> split_size=1024
  cache_len >= 8192  -> split_size=512
  cache_len >= 4096  -> split_size=256
  otherwise          -> split_size=128
```

打开 dispatch 日志：

```bash
MINI_LLAMA_LOG_DECODE_ATTENTION_DISPATCH=1 ./build-a40/block_prefill_decode ...
```

日志示例：

```text
decode attention dispatch: fused_subgroup
decode attention dispatch: three_stage
decode attention dispatch: split_kv split_size=512 num_splits=16
```

## 8. 构建

```bash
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

## 9. Correctness

Prefill：

```bash
CUDA_VISIBLE_DEVICES=0 ./build-a40/block_prefill
CUDA_VISIBLE_DEVICES=0 python tools/compare_torch.py
```

本轮结果：

```text
Packed QKV max_abs=5.960464e-08
Q          max_abs=5.960464e-08
K          max_abs=5.960464e-08
V          max_abs=5.960464e-08
Attention  max_abs=1.490116e-08
MLP        max_abs=4.656613e-10
Block      max_abs=1.490116e-08
Correctness: PASS
```

Decode：

```bash
CUDA_VISIBLE_DEVICES=0 ./build-a40/block_prefill_decode \
  --batch 1 --prefill-len 16 --decode-steps 2 \
  --hidden 512 --q-heads 8 --kv-heads 2 \
  --intermediate 2048 --max-seq-len 128
CUDA_VISIBLE_DEVICES=0 python tools/compare_decode_torch.py
```

代表性结果：

```text
Prefill K Cache  max_abs=2.682209e-07
Prefill V Cache  max_abs=1.788139e-07
Decode QKV       max_abs=1.490116e-07
Decode Q         max_abs=2.682209e-07
Decode K         max_abs=2.384186e-07
Decode V         max_abs=1.490116e-07
Attention        max_abs=4.470348e-08
Block            max_abs=2.980232e-08
K Cache          max_abs=2.682209e-07
V Cache          max_abs=1.788139e-07
Decode Correctness: PASS
```

Split-KV tail correctness：

```bash
CUDA_VISIBLE_DEVICES=0 python tests/run_split_kv_correctness.py \
  ./build-a40/decode_attention_bench --all
```

覆盖：

```text
cache_len: 127/128/129, 255/256/257, 511/512/513,
           1023/1024/1025, 2047/2048/2049,
           4095/4096/4097, 8191/8192/8193
D:         64, 128
QH/KVH:    8/2, 8/1, 32/8
split:     128, 256, 512, 1024, 2048
```

结果：84/84 PASS，最大 split error 约 `2.793968e-08`，阈值 `1e-5`。

CTest：

```text
7/7 passed
block_correctness_smoke
block_correctness_all_shapes
decode_correctness_smoke
decode_correctness_all
decode_error_cases
split_kv_correctness_smoke
split_kv_correctness_all
```

## 10. Benchmark

所有数据来自 A40，FP32，`warmup=20,iters=200,repeat=3`。Split-KV 延迟包含 partial kernel 和 merge kernel 两次 launch。

### QH=8, KVH=2, D=64

| cache_len | three_stage_us | fused_subgroup_us | split_kv_us | split_size | num_splits | default_us | fastest | max_abs |
|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 128 | 21.790720 | 19.886080 | 23.157761 | 512 | 1 | 19.886080 | fused_subgroup | 1.676381e-08 |
| 512 | 32.184319 | 73.328636 | 23.198719 | 128 | 4 | 23.193602 | default_dispatch | 1.210719e-08 |
| 2048 | 74.782722 | 287.032318 | 25.410559 | 128 | 16 | 25.395201 | default_dispatch | 1.210719e-08 |
| 8192 | 487.511017 | 1797.770142 | 44.738560 | 128 | 64 | 44.661762 | default_dispatch | 1.676381e-08 |
| 16384 | 980.930542 | 3590.743164 | 77.537277 | 256 | 64 | 77.547516 | split_kv_256 | 1.391163e-08 |

### QH=8, KVH=2, D=128

| cache_len | three_stage_us | fused_subgroup_us | split_kv_us | split_size | num_splits | default_us | fastest | max_abs |
|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 128 | 31.774721 | 22.174721 | 25.758718 | 128 | 1 | 22.179838 | fused_subgroup | 2.235174e-08 |
| 512 | 42.163197 | 82.590721 | 25.768959 | 128 | 4 | 25.774080 | split_kv_128 | 1.583248e-08 |
| 2048 | 84.741112 | 324.408295 | 28.876802 | 128 | 16 | 28.881920 | split_kv_128 | 2.002344e-08 |
| 8192 | 538.234863 | 2109.798340 | 56.755199 | 128 | 64 | 56.744961 | default_dispatch | 1.979060e-08 |
| 16384 | 1064.540161 | 4217.185547 | 100.807678 | 256 | 64 | 101.294083 | split_kv_256 | 1.245644e-08 |

### QH=32, KVH=8, D=128

| cache_len | three_stage_us | fused_subgroup_us | split_kv_us | split_size | num_splits | default_us | fastest | max_abs |
|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 128 | 32.235519 | 22.261761 | 25.779200 | 2048 | 1 | 22.251520 | default_dispatch | 2.048910e-08 |
| 512 | 42.419201 | 82.785286 | 28.211201 | 128 | 4 | 28.200960 | default_dispatch | 2.793968e-08 |
| 2048 | 202.373123 | 534.881287 | 54.328316 | 128 | 16 | 54.369278 | split_kv_128 | 2.328306e-08 |
| 8192 | 723.773438 | 2128.542725 | 187.202560 | 512 | 16 | 187.299850 | split_kv_512 | 1.932494e-08 |
| 16384 | 1594.726440 | 4255.856445 | 374.942688 | 1024 | 16 | 363.105286 | default_dispatch | 2.772411e-08 |

额外 sweep：

```text
QH=8,KVH=1,D=64      PASS，default 与最快候选基本一致
B=2,QH=8,KVH=2,D=64  PASS，8192 默认 split=256，16384 默认 split=512
```

## 11. 常用命令

单例 benchmark：

```bash
CUDA_VISIBLE_DEVICES=0 ./build-a40/decode_attention_bench \
  --batch 1 \
  --cache-len 8192 \
  --max-seq-len 16384 \
  --q-heads 32 \
  --kv-heads 8 \
  --head-dim 128 \
  --split-sizes 128,256,512,1024,2048 \
  --warmup 20 \
  --iters 200 \
  --repeat 3
```

CSV sweep：

```bash
CUDA_VISIBLE_DEVICES=0 python tools/run_decode_attention_sweep.py \
  --binary ./build-a40/decode_attention_bench \
  --output /tmp/decode_d128_qh32_a40.csv \
  --q-heads 32 \
  --kv-heads 8 \
  --head-dim 128 \
  --max-seq-len 16384 \
  --warmup 20 \
  --iters 200 \
  --repeat 3
```

CSV 字段：

```text
B,cache_len,max_seq_len,q_heads,kv_heads,group_size,D,kernel,
split_size,num_splits,avg_us,max_abs_error,speedup_vs_three_stage,supported
```

## 12. 代码结构

```text
include/decode_attention_workspace.h   Decode Attention 持久化 workspace
include/kv_cache.h                     统一 KV Cache
include/ops.h                          CUDA op 接口
include/transformer_block.h            Prefill/Decode Block 接口
src/decode_attention_workspace.cpp     workspace 分配与访问
src/gqa_decode_attention_cuda.cu       three-stage/fused/split-kv decode attention
src/kv_cache_cuda.cu                   K/V 写入 cache
src/transformer_block.cpp              Prefill/Decode 编排
benchmarks/decode_attention_bench.cu   three/fused/split/default benchmark
tools/run_decode_attention_sweep.py    decode attention CSV sweep
tools/compare_decode_torch.py          PyTorch decode reference
tests/run_decode_correctness.py        Block 级 decode correctness
tests/run_split_kv_correctness.py      Split-KV tail correctness
tests/decode_error_cases.cpp           直接 API 异常测试
```

## 13. 当前限制

```text
只支持 FP32
Split-KV fused partial 当前支持 D=64 / D=128
workspace 按 max_seq_len 静态分配
没有 Paged Attention
没有多层 decoder / generation loop
没有真实模型权重加载
没有 Tensor Core 路径
```
