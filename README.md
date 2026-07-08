# Mini LLaMA Prefill Block：CUDA FP32 推理原型

本项目是一个手写 CUDA 的单层 LLaMA-style Transformer Prefill Block，用于学习和验证 Transformer 推理链路中的核心 CUDA 算子。

当前版本定位是：

```text
FP32 correctness-first CUDA Transformer Block prototype

它不是完整 LLM runtime，也不是 vLLM / TensorRT-LLM / FlashAttention 的替代品。

当前暂未实现：

- tokenizer
- embedding
- 多层 decoder stack
- KV Cache
- GQA decode
- generation loop
- final norm / lm_head
- FP16 / BF16 / Tensor Core 路径
1. 当前计算图

当前实现的是一个单层 LLaMA-style Transformer Prefill Block：

x
→ RMSNorm
→ QKV Projection
→ QKV Layout Transform
→ RoPE
→ Causal Attention
→ Output Projection
→ Residual Add
→ RMSNorm
→ Gate Projection + Up Projection
→ SwiGLU
→ Down Projection
→ Residual Add
→ y

主要 shape：

输入:
x: [B, T, H]

GEMM 内部:
[B*T, H]

Q/K/V:
[B, Hn, T, D]

Attention 输出:
[B*T, H]

其中:
D = H / Hn

当前默认 correctness shape：

B  = 1
T  = 16
H  = 64
Hn = 4
D  = 16
I  = 128
2. 工程结构
.
├── include/
│   ├── tensor.h
│   ├── cuda_utils.cuh
│   ├── cuda_context.h
│   ├── ops.h
│   ├── layer.h
│   ├── network.h
│   └── transformer_block.h
├── src/
│   ├── tensor.cpp
│   ├── cuda_context.cpp
│   ├── gemm_cuda.cu
│   ├── rmsnorm_cuda.cu
│   ├── residual_add_cuda.cu
│   ├── attn_layout_transform_cuda.cu
│   ├── rope_cuda.cu
│   ├── attention_cuda.cu
│   ├── swiglu_cuda.cu
│   ├── transformer_block.cpp
│   ├── network.cpp
│   └── main.cpp
├── tools/
│   └── compare_torch.py
├── artifacts/
└── build/

核心文件说明：

文件	作用
tensor.h / tensor.cpp	简单 Tensor 封装，管理 shape、device、host/device 数据拷贝
cuda_context.h / cuda_context.cpp	持久化 cuBLAS handle，避免每次 GEMM 重复创建
gemm_cuda.cu	基于 cuBLAS 的 FP32 GEMM
rmsnorm_cuda.cu	RMSNorm 与 Add + RMSNorm fused
attn_layout_transform_cuda.cu	QKV packed 输出拆分并转换为 BHSD layout
rope_cuda.cu	RoPE cache + Q/K fused float2 kernel
attention_cuda.cu	causal attention correctness fallback 与 tiled online-softmax candidate
swiglu_cuda.cu	SwiGLU 激活
residual_add_cuda.cu	residual add
transformer_block.cpp	单层 Transformer Block 串联逻辑
tools/compare_torch.py	PyTorch reference 对齐验证
3. 已实现算子
算子	当前实现
GEMM	cuBLAS FP32
RMSNorm	warp reduction，float4 fast path / scalar fallback
Add + RMSNorm	fused residual add + RMSNorm
QKV Layout Transform	packed QKV → Q/K/V，输出 BHSD
RoPE	预生成 cos/sin cache，Q/K fused，float2 fast path / scalar fallback
Causal Attention	naive correctness fallback + tiled online-softmax experimental path
SwiGLU	SiLU(gate) * up
Residual Add	elementwise add
4. RoPE 当前实现

RoPE 输入布局：

Q: [B, Hn, T, D]
K: [B, Hn, T, D]

即 BHSD。

RoPE cache 在 TransformerBlock 构造阶段生成并上传 GPU：

cos_cache: [max_seq_len, rotary_dim / 2]
sin_cache: [max_seq_len, rotary_dim / 2]

当前 prefill：

position_offset = 0

接口已经为后续 decode / KV cache 预留：

position_offset = past_len

当前 Mini LLaMA 仍是 MHA：

num_q_heads = num_kv_heads

但 RoPE 接口已经拆分 QH / KVH，为后续 GQA 预留。

5. Attention 当前状态

当前 attention_cuda.cu 中保留了 naive correctness fallback。

同时实现了 tiled online-softmax experimental path，但它不是最终 FlashAttention：

- 当前短序列默认走 naive
- D=128 当前默认回退 naive
- D=128 row-online candidate 数学正确，但在 RTX 5090 当前测试中慢于 naive
- 后续真正高性能版本应改为 BLOCK_M > 1 的 Q tile × KV tile 协作设计

因此本项目当前 Attention 仍以 correctness-first 为主，不声称已经实现生产级 FlashAttention。

6. A40 构建与运行

A40 测试环境：

项目	配置
GPU	NVIDIA A40
Driver	590.48.01
CUDA Toolkit	Conda CUDA 13.0
NVCC	13.0.88
编译架构	sm_86
Conda 环境	mini-llm-a40
数据类型	FP32

构建命令：

conda activate mini-llm-a40

cd ~/mini_llama_prefill

rm -rf build-a40

cmake -S . -B build-a40 -G Ninja \
  -DCMAKE_CUDA_COMPILER="$CONDA_PREFIX/bin/nvcc" \
  -DCUDAToolkit_ROOT="$CONDA_PREFIX" \
  -DCMAKE_CXX_COMPILER="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++" \
  -DCMAKE_CUDA_HOST_COMPILER="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++" \
  -DCMAKE_CUDA_ARCHITECTURES=86

cmake --build build-a40 -j

运行 C++ Block：

CUDA_VISIBLE_DEVICES=0 ./build-a40/block_prefill

PyTorch 对齐：

CUDA_VISIBLE_DEVICES=0 python tools/compare_torch.py
7. RTX 5090 构建方式

RTX 5090 对应 sm_120。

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

注意：A40 和 RTX 5090 的性能结果不能混写。不同 GPU 架构下，同一个 kernel 的最优 dispatch 和 tile 参数可能不同。

8. A40 正确性验证

在 NVIDIA A40 / sm_86 上验证通过：

QKV        max_abs=5.960464e-08 mean_abs=2.615707e-09
Attention  max_abs=1.490116e-08 mean_abs=2.094318e-09
MLP        max_abs=4.656613e-10 mean_abs=6.040590e-11
Block      max_abs=1.490116e-08 mean_abs=4.069989e-10

这说明当前 CUDA Block 在 A40 上可以正确运行，并且与 PyTorch reference 对齐。

9. RTX 5090 正确性验证

在 RTX 5090 / sm_120 上验证通过：

QKV        max_abs=5.960464e-08 mean_abs=2.615707e-09
Attention  max_abs=1.490116e-08 mean_abs=2.093167e-09
MLP        max_abs=4.656613e-10 mean_abs=6.060485e-11
Block      max_abs=1.490116e-08 mean_abs=4.143885e-10

A40 与 RTX 5090 上的 correctness 结果基本一致。

10. 当前限制

当前版本仍有以下限制：

- 单层 Transformer Block
- FP32 correctness-first
- Attention D=128 高性能版本尚未完成
- 未实现 GQA
- 未实现 KV Cache / decode
- 未实现 tokenizer / embedding / final norm / lm_head
- 未接真实 TinyLlama 权重
- 未实现 FP16 / BF16 / Tensor Core 路径
11. 下一步计划

优先级建议：

1. 在 A40 上补完整 Block latency benchmark
2. 将 RoPE / layout transform / RMSNorm 的 A40 benchmark 与 Mini LLaMA 结果统一
3. 实现 BLOCK_M > 1 的 D=128 tiled attention
4. 接入 GQA：QH != KVH
5. 接入 KV Cache 与 decode path
6. 对齐 TinyLlama 第 0 层真实权重
7. 扩展为多层 prefill
8. 加入 FP16 / BF16 / Tensor Core 优化路径