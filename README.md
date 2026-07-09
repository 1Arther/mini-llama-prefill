# Mini LLaMA Prefill Block：CUDA FP32 推理原型

这是一个面向学习和验证的 **单层 LLaMA-style Transformer Prefill Block** CUDA 项目。

项目目标不是做完整 LLM 推理框架，而是把 Transformer Block 里的关键算子逐个拆出来，用清晰的 C++ / CUDA 代码串成一条可以和 PyTorch reference 对齐的 prefill 前向链路。

当前版本强调三件事：

1. 算子边界清楚，每个 CUDA kernel 独立成文件。
2. Block 级链路完整，可以验证中间结果和最终输出。
3. 先保证 FP32 correctness，再逐步替换局部算子的优化实现。

当前默认在 NVIDIA A40 / `sm_86` 上测试，使用 Conda CUDA 13.x 工具链构建。

---

## 1. 当前实现范围

当前实现的是 **一个 Transformer Block 的 Prefill forward**。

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
→ attn_layout_transform
→ RoPE(Q/K)
→ Causal Attention
→ Output GEMM
→ Residual Add
→ RMSNorm
→ Gate/Up GEMM
→ SwiGLU
→ Down GEMM
→ Residual Add
→ y
```

默认 correctness shape：

```text
B  = 1
T  = 16
H  = 64
Hn = 4
D  = 16
I  = 128
```

其中：

```text
B  : batch size
T  : sequence length
H  : hidden size
Hn : number of attention heads
D  : head_dim = H / Hn
I  : MLP intermediate size
```

---

## 2. 这个项目不是完整 LLM Runtime

当前没有实现下面这些内容：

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
多 batch 真实 serving runtime
模型权重加载器
```

所以它更准确的定位是：

```text
FP32 CUDA Transformer Block correctness prototype
```

也就是一个可以逐步替换优化算子的 Mini LLaMA Block 骨架。

---

## 3. 工程目录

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
├── artifacts/
├── build/
└── build-a40/
```

核心文件说明：

| 文件 | 作用 |
| --- | --- |
| `include/tensor.h`, `src/tensor.cpp` | 简单 Tensor 封装，负责 shape、numel、host/device 数据拷贝和 CUDA 内存生命周期 |
| `include/cuda_utils.cuh` | CUDA 错误检查辅助宏 |
| `include/cuda_context.h`, `src/cuda_context.cpp` | 持久化 cuBLAS handle，避免每次 GEMM 重复创建 handle |
| `include/ops.h` | 所有 CUDA 算子的统一声明 |
| `include/transformer_block.h`, `src/transformer_block.cpp` | 单层 Transformer Block 的配置、权重、forward 串联逻辑 |
| `src/gemm_cuda.cu` | 基于 cuBLAS 的 FP32 GEMM |
| `src/rmsnorm_cuda.cu` | RMSNorm 与 Add + RMSNorm fused |
| `src/residual_add_cuda.cu` | residual add，包含 scalar path 和 float4 fast path |
| `src/attn_layout_transform_cuda.cu` | 将 packed QKV 转换成 Q/K/V BHSD 布局 |
| `src/rope_cuda.cu` | RoPE cache + Q/K fused kernel |
| `src/attention_cuda.cu` | causal attention correctness fallback 与实验性 tiled online-softmax path |
| `src/swiglu_cuda.cu` | SwiGLU，包含 scalar path 和 float4 fast path |
| `src/main.cpp` | C++ 端生成固定随机输入和权重，运行 Block，并导出 artifacts |
| `tools/compare_torch.py` | PyTorch reference，对齐 QKV、Attention、MLP、Block 输出 |

---

## 4. 数据布局

### 4.1 Block 输入输出

Block 输入输出保持：

```text
x: [B, T, H]
y: [B, T, H]
```

在 GEMM 前会按连续内存解释为：

```text
[B * T, H]
```

### 4.2 QKV Projection 输出

QKV GEMM 输出 packed layout：

```text
packed_qkv: [B * T, 3 * H]
```

每个 token 的最后一维按下面顺序排列：

```text
[Q | K | V]
```

### 4.3 Attention 内部布局

`attn_layout_transform_cuda_forward` 会把 packed QKV 拆成：

```text
q: [B, Hn, T, D]
k: [B, Hn, T, D]
v: [B, Hn, T, D]
```

也就是 BHSD layout。

线性地址：

```text
((b * Hn + h) * T + t) * D + d
```

Attention 输出再写回 Block 主链路 layout：

```text
out: [B, T, H]
```

线性地址：

```text
out[(b * T + qpos) * (Hn * D) + h * D + d]
```

---

## 5. 已实现算子

| 算子 | 当前状态 |
| --- | --- |
| GEMM | cuBLAS FP32 GEMM |
| RMSNorm | CUDA kernel，按最后一维做均方归一化 |
| Add + RMSNorm | fused kernel，同时输出 residual 和 norm |
| Residual Add | scalar fallback + float4 vectorized fast path |
| QKV Layout Transform | packed `[B*T, 3H]` 到 Q/K/V `[B, Hn, T, D]` |
| RoPE | 预生成 cos/sin cache，Q/K fused，支持 float2 fast path 与 scalar fallback |
| Causal Attention | correctness-first naive fallback；保留实验性 tiled online-softmax path |
| SwiGLU | scalar fused + float4 vectorized fast path |

---

## 6. Residual Add

文件：

```text
src/residual_add_cuda.cu
```

功能：

```text
out[i] = a[i] + b[i]
```

当前实现包含两条路径：

```text
scalar path:
  每个 thread 处理 1 个 float

float4 path:
  每个 thread 处理 4 个连续 float
```

float4 path 的启用条件：

```text
n >= 4
输入 a 16-byte 对齐
输入 b 16-byte 对齐
输出 out 16-byte 对齐
```

如果不满足条件，则自动回退 scalar kernel。

这个算子主要用于 Transformer 里的两处残差相加：

```text
residual = x + attention_output
residual = residual + mlp_output
```

---

## 7. RMSNorm 与 Add + RMSNorm

文件：

```text
src/rmsnorm_cuda.cu
```

RMSNorm 数学形式：

```text
rms = sqrt(mean(x^2) + eps)
y = x / rms * weight
```

`add_rmsnorm_fused_cuda_forward` 用于融合下面两步：

```text
residual = input + residual
norm = RMSNorm(residual)
```

返回：

```cpp
struct AddRmsNormResult {
    Tensor norm;
    Tensor residual;
};
```

这样可以减少一次 kernel launch，并减少 residual 中间结果的一次额外读写。

---

## 8. RoPE

文件：

```text
src/rope_cuda.cu
```

当前 RoPE 使用预构建 cache：

```text
cos_cache: [max_seq_len, rotary_dim / 2]
sin_cache: [max_seq_len, rotary_dim / 2]
```

forward 时不再在 kernel 内计算 `powf/cosf/sinf`，只读取 cache。

当前 prefill 使用：

```text
position_offset = 0
```

接口已经预留 decode 场景：

```text
position_offset = past_len
```

Q/K 输入布局：

```text
q: [B, num_q_heads, T, head_dim]
k: [B, num_kv_heads, T, head_dim]
```

当前项目仍是标准 MHA：

```text
num_q_heads == num_kv_heads
```

但接口已经拆分 Q heads 和 KV heads，后续可以向 GQA 扩展。

---

## 9. Causal Attention

文件：

```text
src/attention_cuda.cu
```

数学形式：

```text
score(q, k) = dot(q, k) / sqrt(head_dim)
score 被 causal mask 屏蔽未来 token
prob = softmax(score)
out = prob @ v
```

当前保留 correctness-first fallback，用于保证任意基础 shape 的正确性。

同时文件中保留了实验性 tiled online-softmax path。它遵循 FlashAttention-style online softmax 的核心更新形式：

```text
m_new = max(m_old, tile_max)
alpha = exp(m_old - m_new)
p = exp(score - m_new)
l_new = alpha * l_old + sum(p)
acc = alpha * acc_old + p @ V_tile
```

但当前版本不声明为生产级 FlashAttention。

原因：

1. 当前默认 correctness shape 很小，短序列下 naive 更稳定。
2. D=128 高性能路径还需要进一步做 BLOCK_M > 1 的 Q tile 协作设计。
3. 不同 GPU 架构上 tile 参数和 dispatch 条件需要分别 benchmark。

当前 README 只把 attention 描述为：

```text
correctness fallback + experimental online-softmax candidate
```

---

## 10. SwiGLU

文件：

```text
src/swiglu_cuda.cu
```

数学形式：

```text
SwiGLU(gate, up) = SiLU(gate) * up
SiLU(x) = x / (1 + exp(-x))
```

当前实现包含：

```text
scalar fused kernel
float4 fused kernel
```

float4 path 的启用条件：

```text
numel >= 4
gate 16-byte 对齐
up 16-byte 对齐
out 16-byte 对齐
```

不满足条件自动回退 scalar path。

当前使用 `expf`，没有使用 `__expf`。

原因是当前阶段优先和 PyTorch 对齐，`expf` 的数值行为更稳。后续如果做性能版本，可以单独 benchmark `__expf` 或 fast math 对误差和速度的影响。

---

## 11. 构建环境

当前 A40 测试环境：

| 项目 | 配置 |
| --- | --- |
| 服务器 | `172.16.20.32` |
| GPU | NVIDIA A40 |
| Conda 环境 | `mini-llm-a40` |
| CUDA arch | `sm_86` |
| 构建目录 | `build-a40` |
| 数据类型 | FP32 |

激活环境：

```bash
conda activate mini-llm-a40
```

推荐重新配置构建目录：

```bash
cd ~/mini_llama_prefill

cmake -S . -B build-a40 -G Ninja \
  -DCMAKE_CUDA_COMPILER="$CONDA_PREFIX/bin/nvcc" \
  -DCUDAToolkit_ROOT="$CONDA_PREFIX" \
  -DCMAKE_CXX_COMPILER="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++" \
  -DCMAKE_CUDA_HOST_COMPILER="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++" \
  -DCMAKE_CUDA_ARCHITECTURES=86
```

编译：

```bash
cmake --build build-a40 -j
```

如果想排除增量构建缓存影响，可以执行：

```bash
cmake --build build-a40 --clean-first -j
```

---

## 12. 运行验证

先运行 C++ Block，生成 artifacts：

```bash
CUDA_VISIBLE_DEVICES=0 ./build-a40/block_prefill
```

成功时会输出：

```text
wrote artifacts under artifacts/
```

再运行 PyTorch reference 对齐：

```bash
CUDA_VISIBLE_DEVICES=0 python tools/compare_torch.py
```

`compare_torch.py` 会读取 C++ 导出的 artifacts，然后分别对齐：

```text
QKV 输出
Attention 输出
MLP 输出
整个 Block 输出
```

---

## 13. 当前 A40 正确性结果

在当前 `mini-llm-a40` 环境中，执行：

```bash
cmake --build build-a40 --clean-first -j
CUDA_VISIBLE_DEVICES=0 ./build-a40/block_prefill
CUDA_VISIBLE_DEVICES=0 python tools/compare_torch.py
```

得到结果：

```text
QKV        max_abs=5.960464e-08 mean_abs=2.615707e-09
Attention  max_abs=1.490116e-08 mean_abs=2.094318e-09
MLP        max_abs=4.656613e-10 mean_abs=6.040590e-11
Block      max_abs=1.490116e-08 mean_abs=4.069989e-10
```

这些误差在当前 FP32 correctness 测试下可以接受。

`ctest` 当前没有注册测试用例：

```bash
ctest --test-dir build-a40 --output-on-failure
```

输出：

```text
No tests were found!!!
```

所以当前主要验证入口是：

```text
block_prefill + tools/compare_torch.py
```

---

## 14. 开发约束

为了让这个项目适合作为 CUDA 算子学习和迭代基线，当前建议遵守：

1. 每个算子单独放在自己的 `.cu` 文件中。
2. 新增优化路径必须保留 correctness fallback。
3. 改 attention / RoPE / SwiGLU 这类数值敏感算子后，必须跑 PyTorch reference。
4. 不同 GPU 的 benchmark 结果不要混写。
5. 不要把实验性 fast path 写成默认最优结论，除非有对应 shape 的实测 speedup 和 max diff。
6. README 中只描述当前代码真实具备的能力。

---

## 15. 后续计划

推荐后续按这个顺序推进：

1. 给 `ctest` 接入最小 correctness 测试。
2. 增加独立 benchmark harness，分别测 residual add、SwiGLU、RoPE、Attention。
3. 为 A40 单独确认 attention dispatch 条件。
4. 实现 D=128 的真实 BLOCK_M × BLOCK_N tiled attention。
5. 增加 FP16 / BF16 路径，并引入 Tensor Core GEMM。
6. 接入真实 LLaMA 权重导出和加载。
7. 扩展到多层 decoder stack。
8. 实现 KV Cache 和 decode step。

---

## 16. 一句话总结

这个项目当前已经完成了一个可以和 PyTorch 对齐的 **FP32 单层 Mini LLaMA Prefill Block**。

它的价值不在于已经最快，而在于：

```text
链路完整、算子独立、结果可对齐、后续可以逐个替换优化 kernel。
```
