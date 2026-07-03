# mini-llama-prefill

一个模仿 `mini-cnn-infer` 架构组织的最小 Transformer Block Prefill 项目。当前阶段目标不是做完整 LLaMA runtime，而是先把一个可组合、可对齐的 Transformer Block 跑通。

## 架构

```text
include/
  tensor.h              # Tensor 资源类，负责 shape/device/memory
  layer.h               # Layer 抽象接口
  network.h             # Sequential 容器
  ops.h                 # CUDA backend 算子接口声明
  cuda_utils.cuh         # CUDA 检查和 Tensor device 检查
  transformer_block.h   # TransformerBlockLayer
src/
  tensor.cpp
  network.cpp
  gemm_cuda.cu
  residual_add_cuda.cu
  rmsnorm_cuda.cu
  attn_layout_transform_cuda.cu
  rope_cuda.cu
  attention_cuda.cu
  swiglu_cuda.cu
  transformer_block.cpp
  main.cpp              # 构造输入/权重，运行 block，导出 checkpoint
tools/
  compare_torch.py      # PyTorch reference 对齐
```

`main.cpp` 不再直接串 kernel。真正的 block 逻辑在 `TransformerBlockLayer` 里：

```text
x
-> RMSNorm
-> QKV GEMM
-> attn_layout_transform
-> RoPE(Q/K)
-> causal attention prefill
-> Output GEMM
-> residual add
-> RMSNorm
-> Gate/Up GEMM
-> SwiGLU
-> Down GEMM
-> residual add
```

## 当前实现

- FP32 only
- GEMM 使用 cuBLAS
- `residual_add` 为独立 CUDA op
- `add_rmsnorm_fused` 为 fused residual add + RMSNorm
- `flash_attention_prefill_cuda_forward` 当前是 correctness-first causal attention，保留接口用于后续替换真正优化版 FlashAttention
- 代码按 `Tensor / Layer / Sequential / 单算子 CUDA backend / TransformerBlockLayer` 分层；每个算子都有独立 `.cu` 文件，方便单独优化和替换

## 构建

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate mini-llm-cuda
export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$PATH
cmake -S . -B build
cmake --build build -j
```

## 运行

```bash
./build/block_prefill
python tools/compare_torch.py
```

`block_prefill` 会写出：

- `artifacts/qkv_cuda.bin`
- `artifacts/attn_cuda.bin`
- `artifacts/mlp_cuda.bin`
- `artifacts/block_cuda.bin`

PyTorch reference 会对齐：

- QKV 输出误差
- Attention 输出误差
- MLP 输出误差
- 整个 Block 输出误差

## 当前参考结果

```text
QKV        max_abs=5.960464e-08 mean_abs=1.903724e-09
Attention  max_abs=1.490116e-08 mean_abs=1.483599e-09
MLP        max_abs=6.984919e-10 mean_abs=5.983392e-11
Block      max_abs=1.490116e-08 mean_abs=3.108198e-10
```

重新运行后以本机输出为准。
