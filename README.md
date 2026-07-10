# Mini LLaMA Prefill Block：CUDA FP32 推理原型

这是一个面向学习、验证和逐步优化的 **单层 LLaMA-style Transformer Prefill Block** CUDA 项目。

当前版本是 v4，定位仍然是 correctness-first：先把完整 Transformer Block 的 FP32 前向链路、数据布局、多 shape 验证和 attention benchmark 基础设施打牢，再继续推进更激进的 kernel 优化。

项目不是完整 LLM runtime，也不是 vLLM / TensorRT-LLM / FlashAttention 的替代品。

---

## 1. 当前实现范围

当前实现的是一个单层 Transformer Block 的 Prefill forward。

输入：

```text
x: [B, T, H]
```

输出：

```text
y: [B, T, H]
```

完整计算链路：

```text
x
→ RMSNorm
→ QKV GEMM
→ QKV layout transform
→ RoPE(Q/K)
→ causal attention
→ output GEMM
→ residual add + RMSNorm
→ gate/up GEMM
→ SwiGLU
→ down GEMM
→ residual add
→ y
```

默认 correctness shape：

```text
B=1
T=16
H=64
heads=4
D=16
I=128
max_seq_len=16
```

其中：

```text
D = H / heads
I = MLP intermediate size
```

---

## 2. 当前没有实现的内容

当前还没有实现：

```text
tokenizer
embedding
多层 decoder stack
KV Cache
GQA / MQA decode
generation loop
sampling
final norm
lm_head
FP16 / BF16 / Tensor Core GEMM
真实模型权重加载器
完整 serving runtime
```

所以它更准确的定位是：

```text
FP32 CUDA Transformer Block correctness prototype
```

---

## 3. 工程结构

```text
.
├── CMakeLists.txt
├── README.md
├── include/
│   ├── cuda_context.h
│   ├── cuda_utils.cuh
│   ├── layer.h
│   ├── network.h
│   ├── ops.h
│   ├── tensor.h
│   └── transformer_block.h
├── src/
│   ├── attention_cuda.cu
│   ├── attn_layout_transform_cuda.cu
│   ├── cuda_context.cpp
│   ├── gemm_cuda.cu
│   ├── main.cpp
│   ├── network.cpp
│   ├── residual_add_cuda.cu
│   ├── rmsnorm_cuda.cu
│   ├── rope_cuda.cu
│   ├── swiglu_cuda.cu
│   ├── tensor.cpp
│   └── transformer_block.cpp
├── tools/
│   └── compare_torch.py
├── tests/
│   └── run_block_correctness.py
├── benchmarks/
│   └── attention_bench.cu
├── artifacts/
└── build-a40/
```

核心文件：

| 文件 | 作用 |
| --- | --- |
| `src/main.cpp` | 运行 Block Prefill，支持命令行 shape，导出 artifacts |
| `tools/compare_torch.py` | PyTorch reference，对齐 QKV / Attention / MLP / Block，并返回 PASS/FAIL 退出码 |
| `tests/run_block_correctness.py` | 多 shape correctness runner，串行运行，避免共享 `artifacts/` 并发冲突 |
| `benchmarks/attention_bench.cu` | 独立 causal attention benchmark，使用 CUDA Event 计时 |
| `src/attention_cuda.cu` | naive fallback、tiled online-softmax、D=128 row-online candidate 和 dispatch |
| `include/ops.h` | CUDA 算子 public 声明，以及 benchmark-only attention wrapper |
| `src/transformer_block.cpp` | 单层 Transformer Block 串联逻辑 |

---

## 4. 数据布局

Block 输入输出语义：

```text
x: [B, T, H]
y: [B, T, H]
```

GEMM 内部按连续内存展平为：

```text
[B*T, H]
```

QKV projection 输出：

```text
packed_qkv: [B*T, 3*H]
```

`attn_layout_transform_cuda_forward` 会把 packed QKV 拆成 BHSD：

```text
q: [B, heads, T, D]
k: [B, heads, T, D]
v: [B, heads, T, D]
```

BHSD 线性地址：

```text
((b * heads + h) * T + t) * D + d
```

Attention 输出写回：

```text
out: [B*T, heads*D]
```

线性地址：

```text
out[(b * T + qpos) * (heads * D) + h * D + d]
```

v4 没有改变任何 Tensor 数据布局。

---

## 5. 已实现算子状态

| 算子 | 当前实现 |
| --- | --- |
| GEMM | cuBLAS FP32 GEMM |
| RMSNorm | CUDA RMSNorm |
| Add + RMSNorm | fused residual add + RMSNorm |
| Residual Add | scalar fallback + float4 fast path |
| QKV Layout Transform | packed QKV 到 BHSD |
| RoPE | cos/sin cache，Q/K fused，float2 fast path / scalar fallback |
| Causal Attention | naive correctness fallback + tiled online-softmax + D=128 row-online candidate |
| SwiGLU | scalar fused + float4 fast path |

---

## 6. 命令行 Shape

v4 开始，`block_prefill` 支持命令行 shape。

参数：

```text
--batch
--seq-len
--hidden
--heads
--intermediate
--max-seq-len
```

不传参数时保持默认：

```text
B=1
T=16
H=64
heads=4
I=128
max_seq_len=16
```

示例：

```bash
CUDA_VISIBLE_DEVICES=0 ./build-a40/block_prefill \
  --batch 1 \
  --seq-len 128 \
  --hidden 256 \
  --heads 4 \
  --intermediate 1024 \
  --max-seq-len 128
```

启动时会打印实际配置：

```text
B
T
H
heads
D
I
max_seq_len
```

`artifacts/meta.json` 也会记录实际运行 shape，包括：

```text
B, T, H, heads, D, I, max_seq_len, eps
```

参数检查包括：

```text
batch > 0
seq_len > 0
hidden > 0
heads > 0
intermediate > 0
hidden % heads == 0
head_dim % 2 == 0
max_seq_len >= seq_len
```

---

## 7. PyTorch 对齐脚本

运行：

```bash
CUDA_VISIBLE_DEVICES=0 python tools/compare_torch.py
```

脚本会读取：

```text
artifacts/meta.json
artifacts/*.bin
```

并对齐：

```text
QKV
Attention
MLP
Block
```

阈值：

```text
QKV max_abs <= 1e-5
Attention max_abs <= 1e-5
MLP max_abs <= 1e-5
Block max_abs <= 1e-5
```

全部通过时：

```text
Correctness: PASS
exit code 0
```

任意一项失败、文件缺失、文件大小和 meta shape 不一致时：

```text
Correctness: FAIL
exit code != 0
```

---

## 8. CTest

v4 已接入 CTest。

重新配置：

```bash
cmake -S . -B build-a40 -G Ninja \
  -DCMAKE_CUDA_COMPILER="$CONDA_PREFIX/bin/nvcc" \
  -DCUDAToolkit_ROOT="$CONDA_PREFIX" \
  -DCMAKE_CXX_COMPILER="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++" \
  -DCMAKE_CUDA_HOST_COMPILER="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++" \
  -DCMAKE_CUDA_ARCHITECTURES=86
```

编译：

```bash
cmake --build build-a40 --clean-first -j
```

运行测试：

```bash
CUDA_VISIBLE_DEVICES=0 ctest --test-dir build-a40 --output-on-failure
```

当前注册两个测试：

```text
block_correctness_smoke
block_correctness_all_shapes
```

`block_correctness_smoke` 只跑默认小 shape，适合频繁运行。

`block_correctness_all_shapes` 会跑 v4 的多 shape 验证表。

---

## 9. 多 Shape Correctness

手动运行：

```bash
CUDA_VISIBLE_DEVICES=0 tests/run_block_correctness.py ./build-a40/block_prefill --all
```

v4 覆盖：

```text
fallback_t16
bm4_t64
bm8_t128
bm16_t512
tail_t65
tail_t127
tail_t129
tail_t511
tail_t513
d128_t128
```

当前 A40 实测结果：

| name | B | T | H | heads | D | I | dispatch | QKV max_abs | Attention max_abs | MLP max_abs | Block max_abs | status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| fallback_t16 | 1 | 16 | 64 | 4 | 16 | 128 | naive_fallback | 5.960464e-08 | 1.490116e-08 | 4.656613e-10 | 1.490116e-08 | PASS |
| bm4_t64 | 1 | 64 | 256 | 4 | 64 | 1024 | tiled_bm4_d64_float4 | 1.490116e-07 | 4.470348e-08 | 1.024455e-08 | 2.980232e-08 | PASS |
| bm8_t128 | 1 | 128 | 256 | 4 | 64 | 1024 | tiled_bm8_d64_float4 | 1.788139e-07 | 1.192093e-07 | 9.313226e-09 | 2.980232e-08 | PASS |
| bm16_t512 | 1 | 512 | 256 | 4 | 64 | 1024 | tiled_bm16_d64_float4 | 2.384186e-07 | 4.842877e-08 | 1.303852e-08 | 2.980232e-08 | PASS |
| tail_t65 | 1 | 65 | 256 | 4 | 64 | 1024 | tiled_bm4_d64_float4 | 1.639128e-07 | 4.470348e-08 | 1.117587e-08 | 2.980232e-08 | PASS |
| tail_t127 | 1 | 127 | 256 | 4 | 64 | 1024 | tiled_bm4_d64_float4 | 1.788139e-07 | 5.960464e-08 | 1.303852e-08 | 2.980232e-08 | PASS |
| tail_t129 | 1 | 129 | 256 | 4 | 64 | 1024 | tiled_bm8_d64_float4 | 1.788139e-07 | 4.470348e-08 | 1.117587e-08 | 2.980232e-08 | PASS |
| tail_t511 | 1 | 511 | 256 | 4 | 64 | 1024 | tiled_bm8_d64_float4 | 2.384186e-07 | 8.940697e-08 | 1.117587e-08 | 2.980232e-08 | PASS |
| tail_t513 | 1 | 513 | 256 | 4 | 64 | 1024 | tiled_bm16_d64_float4 | 2.682209e-07 | 4.470348e-08 | 1.117587e-08 | 2.980232e-08 | PASS |
| d128_t128 | 1 | 128 | 512 | 4 | 128 | 2048 | naive_fallback | 3.576279e-07 | 8.940697e-08 | 3.725290e-08 | 5.960464e-08 | PASS |

说明：默认 `T=16,D=16` 只覆盖 naive fallback。v4 开始系统验证 BM4、BM8、BM16、query tail、K/V tail 和 D=128 fallback。

---

## 10. Attention Dispatch 日志

默认不打印 attention dispatch。

需要观察实际路径时设置：

```bash
MINI_LLAMA_LOG_ATTENTION_DISPATCH=1
```

示例输出：

```text
attention dispatch: naive_fallback
attention dispatch: tiled_bm4_d64_float4
attention dispatch: tiled_bm8_d64_float4
attention dispatch: tiled_bm16_d64_float4
```

当前 dispatch 规则：

```text
T < 64 或 D > 64:
  naive_fallback

T >= 512 且 D <= 64:
  tiled_bm16

T >= 128 且 D <= 64:
  tiled_bm8

64 <= T < 128 且 D <= 64:
  tiled_bm4
```

D=128 当前默认回退 naive fallback。row-online D=128 candidate 只在 benchmark 中显式运行，不作为默认 dispatch。

---

## 11. Attention Benchmark

构建后运行：

```bash
CUDA_VISIBLE_DEVICES=0 ./build-a40/attention_bench \
  --batch 1 \
  --seq-len 128 \
  --heads 4 \
  --head-dim 64 \
  --warmup 20 \
  --iters 200
```

benchmark 输出字段：

```text
kernel
avg_ms
max_abs_error
speedup_vs_naive
```

计时方式：

```text
CUDA Event
warmup 后再计时
不把 H2D / D2H / 初始化算进 kernel latency
naive fallback 输出作为 correctness reference
```

当前 A40 实测结果如下。

### T=64, D=64

| kernel | avg_ms | max_abs_error | speedup_vs_naive |
| --- | ---: | ---: | ---: |
| naive_fallback | 0.012001 | 0.000000e+00 | 1.000x |
| default_dispatch | 0.010071 | 2.980232e-08 | 1.192x |
| tiled_bm4 | 0.010051 | 2.980232e-08 | 1.194x |
| tiled_bm8 | 0.014003 | 2.980232e-08 | 0.857x |
| tiled_bm16 | 0.021985 | 2.980232e-08 | 0.546x |
| row_online_d128 | N/A | N/A | N/A |

### T=128, D=64

| kernel | avg_ms | max_abs_error | speedup_vs_naive |
| --- | ---: | ---: | ---: |
| naive_fallback | 0.034043 | 0.000000e+00 | 1.000x |
| default_dispatch | 0.024878 | 4.470348e-08 | 1.368x |
| tiled_bm4 | 0.019497 | 4.470348e-08 | 1.746x |
| tiled_bm8 | 0.024893 | 4.470348e-08 | 1.368x |
| tiled_bm16 | 0.039219 | 4.470348e-08 | 0.868x |
| row_online_d128 | N/A | N/A | N/A |

### T=512, D=64

| kernel | avg_ms | max_abs_error | speedup_vs_naive |
| --- | ---: | ---: | ---: |
| naive_fallback | 0.321567 | 0.000000e+00 | 1.000x |
| default_dispatch | 0.159104 | 3.352761e-08 | 2.021x |
| tiled_bm4 | 0.149284 | 3.352761e-08 | 2.154x |
| tiled_bm8 | 0.142986 | 3.352761e-08 | 2.249x |
| tiled_bm16 | 0.158899 | 3.352761e-08 | 2.024x |
| row_online_d128 | N/A | N/A | N/A |

### T=128, D=128

| kernel | avg_ms | max_abs_error | speedup_vs_naive |
| --- | ---: | ---: | ---: |
| naive_fallback | 0.060293 | 0.000000e+00 | 1.000x |
| default_dispatch | 0.060273 | 0.000000e+00 | 1.000x |
| tiled_bm4 | N/A | N/A | N/A |
| tiled_bm8 | N/A | N/A | N/A |
| tiled_bm16 | N/A | N/A | N/A |
| row_online_d128 | 0.092524 | 2.980232e-08 | 0.652x |

### T=512, D=128

| kernel | avg_ms | max_abs_error | speedup_vs_naive |
| --- | ---: | ---: | ---: |
| naive_fallback | 0.603459 | 0.000000e+00 | 1.000x |
| default_dispatch | 0.603044 | 0.000000e+00 | 1.001x |
| tiled_bm4 | N/A | N/A | N/A |
| tiled_bm8 | N/A | N/A | N/A |
| tiled_bm16 | N/A | N/A | N/A |
| row_online_d128 | 1.054101 | 3.352761e-08 | 0.572x |

结论：D=64 tiled path correctness 通过，并且部分 shape 快于 naive。D=128 默认 dispatch 仍是 naive fallback；row-online D=128 candidate 数学正确，但当前 A40 实测慢于 naive，因此不默认启用。

---

## 12. 开发约束

1. 保持 C++17 / CUDA 17。
2. 不引入第三方参数解析库和测试框架。
3. 不改变 Tensor 数据布局。
4. 不删除 naive correctness fallback。
5. 不默认启用未经过 benchmark 验证的新路径。
6. benchmark 使用 CUDA Event 计时。
7. 多 shape correctness 禁止并行运行，因为共享 `artifacts/`。
8. build、artifacts、benchmark 临时输出不应提交。

---

## 13. 后续计划

1. 根据 A40 benchmark 重新评估默认 dispatch，例如 T=128 和 T=512 下 BM4/BM8 的取舍。
2. 实现真正的 D=128 BLOCK_M × BLOCK_N tiled attention。
3. 增加 FP16 / BF16 和 Tensor Core GEMM 路径。
4. 引入真实权重加载。
5. 扩展多层 decoder stack。
6. 实现 KV Cache 和 decode step。
