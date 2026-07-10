# Mini LLaMA Prefill Block：CUDA FP32 GQA 原型

这是一个单层 LLaMA-style Transformer Prefill Block CUDA correctness prototype。v6 的重点是把原来的 MHA Prefill 扩展为 MHA/GQA/MQA 通用路径，并保持 Q/K/V 不在 CUDA global memory 中按 Q heads 展开。

当前仍然不是完整 LLM runtime：没有 tokenizer、embedding、多层 decoder、KV Cache、decode、sampling、lm_head、FP16/BF16/Tensor Core 或真实权重加载。

## 1. Block 链路

输入输出：

```text
x: [B, T, H]
y: [B, T, H]
```

计算链路：

```text
x
-> RMSNorm
-> QKV GEMM
-> attn_layout_transform
-> RoPE(Q/K)
-> causal attention
-> Output GEMM
-> Residual Add + RMSNorm
-> Gate/Up GEMM
-> SwiGLU
-> Down GEMM
-> Residual Add
-> y
```

默认 correctness shape：

```text
B=1, T=16, H=64, q_heads=4, kv_heads=4, D=16, group_size=1, I=128
```

## 2. GQA 数据布局

v6 使用显式 `q_heads` 和 `kv_heads`：

```text
D = H / q_heads
group_size = q_heads / kv_heads
kv_head = q_head / group_size
```

Q/K/V 使用 BHSD，但 Q 和 K/V 的 head 数不同：

```text
q: [B, q_heads,  T, D]
k: [B, kv_heads, T, D]
v: [B, kv_heads, T, D]
```

CUDA index：

```text
q[((b * q_heads  + qh)  * T + t) * D + d]
k[((b * kv_heads + kvh) * T + t) * D + d]
v[((b * kv_heads + kvh) * T + t) * D + d]
```

Attention 输出保持 Mini LLaMA Block 约定：

```text
out: [B*T, q_heads*D]
out[(b * T + qpos) * (q_heads * D) + qh * D + d]
```

QKV Projection 的 packed 宽度不再是 `3H`：

```text
q_width   = q_heads  * D = H
kv_width  = kv_heads * D
qkv_width = q_width + 2 * kv_width
```

`attn_layout_transform` 从 `[B*T, qkv_width]` 拆成 Q/K/V。PyTorch reference 为了表达 GQA 会使用 `repeat_interleave`，CUDA attention kernel 不会把 K/V 在 global memory 中复制成 QH 份。

## 3. 构建与验证

当前服务器环境：

```bash
conda activate mini-llm-a40
cd ~/mini_llama_prefill
cmake --build build -j
```

默认 MHA correctness：

```bash
CUDA_VISIBLE_DEVICES=0 ./build/block_prefill
CUDA_VISIBLE_DEVICES=0 python tools/compare_torch.py
```

GQA 示例：

```bash
CUDA_VISIBLE_DEVICES=0 ./build/block_prefill \
  --batch 1 \
  --seq-len 128 \
  --hidden 512 \
  --q-heads 8 \
  --kv-heads 2 \
  --intermediate 2048 \
  --max-seq-len 128
CUDA_VISIBLE_DEVICES=0 python tools/compare_torch.py
```

完整 correctness：

```bash
CUDA_VISIBLE_DEVICES=0 python tests/run_block_correctness.py ./build/block_prefill --all
CUDA_VISIBLE_DEVICES=0 ctest --test-dir build --output-on-failure
```

`block_prefill` 会写出：

```text
artifacts/qkv_cuda.bin
artifacts/q_cuda.bin
artifacts/k_cuda.bin
artifacts/v_cuda.bin
artifacts/attn_cuda.bin
artifacts/mlp_cuda.bin
artifacts/block_cuda.bin
artifacts/meta.json
```

`meta.json` 字段使用 `q_heads/kv_heads/group_size`，不再使用模糊的 `heads`。

## 4. Attention Dispatch

需要观察 dispatch 时：

```bash
MINI_LLAMA_LOG_ATTENTION_DISPATCH=1
```

当前 v6 dispatch：

```text
D == 128:
  if T >= 128 or q_heads >= 8 -> warp_tiled_d128
  else                         -> naive_fallback

D > 64 且 D != 128:
  naive_fallback

D <= 64:
  if T < 64                         -> naive_fallback
  else if q_heads >= 8 && T >= 512  -> tiled_bm16
  else if T >= 256 or (q_heads >= 8 && T >= 128) -> tiled_bm8
  else                              -> tiled_bm4
```

D64 tiled kernel 支持 MHA/GQA/MQA，D128 使用 warp 协作的 online-softmax kernel。所有路径都支持 `T` 不是 tile size 整数倍和 causal mask。

## 5. Attention Benchmark

单次 benchmark：

```bash
CUDA_VISIBLE_DEVICES=0 ./build/attention_bench \
  --batch 1 \
  --seq-len 128 \
  --q-heads 8 \
  --kv-heads 2 \
  --head-dim 64 \
  --warmup 20 \
  --iters 200 \
  --repeat 3
```

CSV sweep：

```bash
CUDA_VISIBLE_DEVICES=0 python tools/run_attention_sweep.py \
  --binary ./build/attention_bench \
  --output /tmp/attention_sweep.csv \
  --q-heads 8 \
  --kv-heads 2 \
  --head-dim 64
```

CSV 字段：

```text
B,T,q_heads,kv_heads,group_size,D,kernel,avg_ms,max_abs_error,speedup_vs_naive,supported
```

## 6. 本轮实测结果

环境：A40，`CUDA_VISIBLE_DEVICES=0`，FP32，`warmup=20,iters=200,repeat=3`。

Correctness 全部通过：

```text
fallback_t16       B=1,T=16, H=64,   q_heads=4,  kv_heads=4, D=16,  dispatch=naive_fallback
mha_d64_t128       B=1,T=128,H=256,  q_heads=4,  kv_heads=4, D=64,  dispatch=tiled_bm4
gqa_2to1_d64       B=1,T=128,H=512,  q_heads=8,  kv_heads=4, D=64,  dispatch=tiled_bm8
gqa_4to1_tail      B=1,T=129,H=512,  q_heads=8,  kv_heads=2, D=64,  dispatch=tiled_bm8
mqa_d64            B=1,T=128,H=512,  q_heads=8,  kv_heads=1, D=64,  dispatch=tiled_bm8
gqa_8to1_long      B=1,T=512,H=2048, q_heads=32, kv_heads=4, D=64,  dispatch=tiled_bm16
gqa_4to1_d128      B=1,T=128,H=1024, q_heads=8,  kv_heads=2, D=128, dispatch=warp_tiled_d128
gqa_d128_tail      B=1,T=129,H=1024, q_heads=8,  kv_heads=2, D=128, dispatch=warp_tiled_d128
```

代表性误差：

```text
gqa_8to1_long: Attention=1.927838e-07, MLP=5.066395e-07, Block=5.066395e-07
gqa_4to1_d128: Attention=1.192093e-07, MLP=1.341105e-07, Block=1.415610e-07
gqa_d128_tail: Attention=1.192093e-07, MLP=1.266599e-07, Block=1.341105e-07
```

RoPE 后 Q/K checkpoint 在长序列上会受 C++ host cache 与 PyTorch reference 浮点路径影响，测试阈值单独设为 `5e-5`；Attention/MLP/Block 仍按 `1e-5` 校验。

Benchmark：

```text
B=1,T=128,q_heads=8,kv_heads=8,D=64
naive_fallback   0.055066 ms, max_abs=0,            speedup=1.000x
default_dispatch 0.029199 ms, max_abs=3.725290e-08, speedup=1.886x

B=1,T=128,q_heads=8,kv_heads=2,D=64
naive_fallback   0.053432 ms, max_abs=0,            speedup=1.000x
default_dispatch 0.029220 ms, max_abs=2.980232e-08, speedup=1.829x

B=1,T=128,q_heads=8,kv_heads=1,D=64
naive_fallback   0.053565 ms, max_abs=0,            speedup=1.000x
default_dispatch 0.029507 ms, max_abs=2.980232e-08, speedup=1.815x

B=1,T=128,q_heads=8,kv_heads=2,D=128
naive_fallback   0.095493 ms, max_abs=0,            speedup=1.000x
default_dispatch 0.075556 ms, max_abs=2.980232e-08, speedup=1.264x
warp_tiled_d128  0.075561 ms, max_abs=2.980232e-08, speedup=1.264x
```

## 7. 代码结构

```text
include/ops.h                         CUDA op 接口
include/transformer_block.h           Block 配置、权重、checkpoint 输出
src/attn_layout_transform_cuda.cu      packed QKV -> GQA BHSD Q/K/V
src/attention_cuda.cu                  naive/tiled/warp attention kernels 与 dispatch
src/rope_cuda.cu                       Q/K fused RoPE cache kernel
src/transformer_block.cpp              单层 Prefill Block 编排
src/main.cpp                           CLI、随机权重、artifact 导出
tools/compare_torch.py                 PyTorch reference 对齐
tools/run_attention_sweep.py           attention benchmark CSV sweep
tests/run_block_correctness.py         MHA/GQA/MQA correctness 和非法 shape 测试
```
