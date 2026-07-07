# Mini LLaMA Prefill Block：CUDA FP32 推理原型

## 1. 项目定位

`mini_llama_prefill` 是一个手写 CUDA 的单层 LLaMA-style Transformer Prefill Block 原型。当前目标是把一个可组合、可验证、结构清晰的 Transformer Block 跑通，并为后续继续替换单个 CUDA 算子提供工程骨架。

它当前不是完整 LLM runtime，也不是生产级 FlashAttention / vLLM 替代品：

- 没有 tokenizer
- 没有 embedding
- 没有多层 decoder stack
- 没有 KV Cache
- 没有 GQA decode
- 没有完整 generation loop
- 没有 embedding / final norm / LM head
- 当前以 FP32 correctness-first 为主

## 2. 当前计算图

单层 Prefill Block 的计算链路如下：

```text
x
-> RMSNorm
-> QKV Projection
-> QKV Layout Transform
-> RoPE
-> Causal Attention
-> Output Projection
-> Residual Add
-> RMSNorm
-> Gate Projection + Up Projection
-> SwiGLU
-> Down Projection
-> Residual Add
-> y
```

主要 shape 约定：

```text
输入:
x: [B, T, H]

内部 GEMM 展平:
[B*T, H]

Q/K/V:
[B, Hn, T, D]

Attention 输出:
[B*T, H]

其中:
D = H / Hn
```

Q/K/V 使用 BHSD layout，标量地址为：

```text
((b * Hn + h) * T + t) * D + d
```

Attention 输出保持 `[B*T, Hn*D]`，语义为 `out[b, qpos, h, d]`，地址为：

```text
(b * T + qpos) * (Hn * D) + h * D + d
```

## 3. 工程结构

```text
include/
  tensor.h                 Tensor 资源类，管理 shape / device / memory
  layer.h                  Layer 抽象接口
  network.h                简单 Sequential 容器
  cuda_utils.cuh            CUDA 错误检查和 Tensor device 检查
  cuda_context.h            进程级 CUDA 上下文，持久化 cuBLAS handle
  ops.h                    CUDA 算子接口声明
  transformer_block.h       TransformerBlockLayer 配置、权重和输出结构

src/
  tensor.cpp                Tensor 内存申请、释放、host/device 拷贝
  network.cpp               Sequential 容器实现
  cuda_context.cpp          cuBLAS handle 生命周期管理
  gemm_cuda.cu              cuBLAS FP32 GEMM
  rmsnorm_cuda.cu           RMSNorm 与 Add + RMSNorm fused
  residual_add_cuda.cu      residual add
  attn_layout_transform_cuda.cu  QKV 拆分与 BHSD layout transform
  rope_cuda.cu              RoPE cache 驱动的 Q/K fused kernel
  attention_cuda.cu         causal attention fallback 与 tiled online-softmax candidate
  swiglu_cuda.cu            SwiGLU
  transformer_block.cpp     单层 Transformer Block forward
  main.cpp                  构造随机输入/权重，运行 block，导出 checkpoint

tools/
  compare_torch.py          PyTorch reference 对齐脚本

build/
  CMake 构建产物目录，不应提交到 Git
```

## 4. 已实现 CUDA 算子

| 算子 | 当前实现状态 |
| --- | --- |
| GEMM | cuBLAS FP32，复用持久化 cuBLAS handle |
| RMSNorm | CUDA kernel，包含 warp/block reduction，支持 float4 fast path 与 scalar fallback |
| Add + RMSNorm | fused residual add + RMSNorm，减少中间读写和 kernel launch |
| Residual Add | 独立逐元素 CUDA kernel |
| QKV Layout Transform | 将 `[B*T, 3H]` 拆成 BHSD `Q/K/V: [B, Hn, T, D]`，包含 float4 multirow dispatch |
| RoPE | 预生成 cos/sin cache，Q/K fused，float2 fast path + scalar fallback |
| Causal Attention | naive correctness fallback + tiled online-softmax candidate |
| SwiGLU | `SiLU(gate) * up` CUDA kernel |

### RoPE 状态

RoPE 当前使用预生成 cache，不在 RoPE kernel 内计算 `powf/cosf/sinf`。

- Q/K layout: BHSD，即 `[B, Hn, T, D]`
- cos/sin cache shape: `[max_seq_len, rotary_dim / 2]`
- 当前 prefill 使用 `position_offset = 0`
- RoPE 接口已经为未来 GQA / decode position offset 预留参数
- Q/K 在同一个 fused CUDA kernel 中原地旋转
- 满足对齐条件时使用 `float2` 每线程处理一个 RoPE pair，否则走 scalar fallback

### Attention 当前状态

Attention 目前保持谨慎的 correctness-first dispatch：

- naive kernel 是默认 correctness fallback
- tiled online-softmax 路径已经实现为实验候选
- 短序列默认回退 naive，避免 tiled kernel 的 shared memory 和同步开销盖过收益
- 当前默认 D=128 走 naive fallback
- D=128 row-online candidate 数学正确，临时 benchmark 中相对 naive 的最大误差约 `3.725e-08`
- D=128 row-online candidate 在当前 RTX 5090 benchmark 中速度约为 naive 的 `0.41x ~ 0.69x`，因此未进入默认 dispatch
- 当前保留它作为 online softmax / FlashAttention-style 设计实验，不把它描述为最终 FlashAttention 实现
- 后续目标是实现 `BLOCK_M > 1` 的 Q tile x KV tile 协作版本，并用实际 benchmark 决定 dispatch

## 5. 构建与运行

当前验证环境使用 conda 环境中的 CUDA Toolkit 和编译器，不依赖 `/usr/local/cuda`。

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate mini-llm-cuda

cd ~/mini_llama_prefill

cmake -S . -B build -G Ninja \
  -DCMAKE_CUDA_COMPILER="$CONDA_PREFIX/bin/nvcc" \
  -DCUDAToolkit_ROOT="$CONDA_PREFIX" \
  -DCMAKE_CXX_COMPILER="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++" \
  -DCMAKE_CUDA_HOST_COMPILER="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++" \
  -DCMAKE_CUDA_ARCHITECTURES=120

cmake --build build -j

CUDA_VISIBLE_DEVICES=2 ./build/block_prefill

CUDA_VISIBLE_DEVICES=2 python tools/compare_torch.py
```

`block_prefill` 会生成 `artifacts/` 下的输入、权重和 CUDA checkpoint，`tools/compare_torch.py` 会用 PyTorch reference 做数值对齐。

## 6. 正确性验证

最近一次 PyTorch reference 对齐结果如下，输入和权重均为固定随机种子生成：

```text
QKV        max_abs=5.960464e-08 mean_abs=2.615707e-09
Attention  max_abs=1.490116e-08 mean_abs=2.093167e-09
MLP        max_abs=4.656613e-10 mean_abs=6.060485e-11
Block      max_abs=1.490116e-08 mean_abs=4.143885e-10
```

对齐项包括：

- QKV Projection 输出
- Attention 输出
- MLP 输出
- 整个 Transformer Block 输出

这些结果只说明当前 FP32 原型在当前测试配置下与 PyTorch reference 数值对齐，不代表生产性能结论。

## 7. Attention 当前 benchmark 说明

当前 RTX 5090 上的临时 attention benchmark 用于指导 dispatch，未写入仓库。有效结论如下：

```text
B=1 T=16 H=4 D=16
path=naive_short
naive_ms=0.005145 optimized_ms=0.005103 speedup=1.008x
naive_vs_naive=0 max_diff=0

B=1 T=128 H=32 D=128
path=naive_d128_fallback
naive_ms=0.100211 optimized_ms=0.100659 speedup=0.996x
naive_vs_naive=0 max_diff=0

B=1 T=512 H=32 D=128
path=naive_d128_fallback
naive_ms=1.297872 optimized_ms=1.293552 speedup=1.003x
naive_vs_naive=0 max_diff=0

B=1 T=2048 H=32 D=128
path=naive_d128_fallback
naive_ms=34.709743 optimized_ms=34.763714 speedup=0.998x
naive_vs_naive=0 max_diff=0
```

D=128 row-online candidate 单独测试时数值正确，但速度慢于 naive：

```text
T=128  row_online_d128 speedup=0.432x max_diff=3.725e-08
T=512  row_online_d128 speedup=0.409x max_diff=3.725e-08
T=2048 row_online_d128 speedup=0.693x max_diff=3.725e-08
```

因此当前默认 dispatch 对 D=128 仍使用 naive fallback。README 中不混入独立 attention 算子仓库在 A40 上的 benchmark 数据。

## 8. 当前限制与下一步

当前限制：

- 仅实现单层 Transformer Block
- FP32 correctness-first 原型
- Attention 的 D=128 高性能版本尚未完成
- 未实现 GQA
- 未实现 KV Cache / decode
- 未实现 tokenizer / embedding / final norm / LM head
- 未实现完整 generation loop
- 未接真实模型权重

可能的下一步：

- 多层 prefill block 组合
- 真实模型权重加载
- TinyLlama 第 0 层对齐
- GQA decode attention
- KV Cache
- Tensor Core / FP16 / BF16 路径
- 更成熟的 D=128 tiled online-softmax / FlashAttention-style kernel
