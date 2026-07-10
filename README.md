# Mini LLaMA Prefill Block：CUDA FP32 推理原型

这是一个单层 LLaMA-style Transformer Prefill Block CUDA correctness prototype。v5 的重点是把 attention benchmark 做成可扫 shape、可导出 CSV 的工具，并基于 A40 实测调整 D=64/D=128 的默认 dispatch。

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
-> QKV layout transform
-> RoPE(Q/K)
-> causal attention
-> output GEMM
-> residual add + RMSNorm
-> gate/up GEMM
-> SwiGLU
-> down GEMM
-> residual add
-> y
```

默认 correctness shape：

```text
B=1, T=16, H=64, heads=4, D=16, I=128
```

## 2. 数据布局

Q/K/V 使用 BHSD：

```text
q/k/v: [B, heads, T, D]
index = ((b * heads + h) * T + t) * D + d
```

Attention 输出：

```text
out: [B*T, heads*D]
index = (b * T + qpos) * (heads * D) + h * D + d
```

v5 没有改变 Tensor 数据布局。

## 3. 构建与基础验证

```bash
conda activate mini-llm-a40
cd ~/mini_llama_prefill

cmake -S . -B build-a40 -G Ninja \
  -DCMAKE_CUDA_COMPILER="$CONDA_PREFIX/bin/nvcc" \
  -DCUDAToolkit_ROOT="$CONDA_PREFIX" \
  -DCMAKE_CXX_COMPILER="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++" \
  -DCMAKE_CUDA_HOST_COMPILER="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++" \
  -DCMAKE_CUDA_ARCHITECTURES=86

cmake --build build-a40 --clean-first -j
```

默认 Block correctness：

```bash
rm -rf artifacts
CUDA_VISIBLE_DEVICES=0 ./build-a40/block_prefill
CUDA_VISIBLE_DEVICES=0 python tools/compare_torch.py
```

CTest：

```bash
CUDA_VISIBLE_DEVICES=0 ctest --test-dir build-a40 --output-on-failure
```

## 4. 命令行 Shape

`block_prefill` 支持：

```text
--batch
--seq-len
--hidden
--heads
--intermediate
--max-seq-len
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

`artifacts/meta.json` 记录实际运行的 `B/T/H/heads/D/I/max_seq_len/eps`。

## 5. Attention Dispatch

默认不打印 dispatch。需要观察时：

```bash
MINI_LLAMA_LOG_ATTENTION_DISPATCH=1
```

v5 A40 dispatch：

```text
D == 128:
  if T >= 128 or heads >= 8 -> warp_tiled_d128
  else                       -> naive_fallback

D > 64:
  naive_fallback

D <= 64:
  if T < 64                  -> naive_fallback
  else if heads >= 8 && T>=512 -> tiled_bm16
  else if T>=256 or (heads>=8 && T>=128) -> tiled_bm8
  else                       -> tiled_bm4
```

D=64 dispatch 来自 A40 heads=4/8 sweep。D=128 `warp_tiled_d128` 已在目标 correctness shape 通过，并且在连续多个 T 上快于 naive，因此进入默认 dispatch；T=64,heads=4 保留 naive，因为实测 naive 更快。

## 6. Attention Benchmark

单次 benchmark：

```bash
CUDA_VISIBLE_DEVICES=0 ./build-a40/attention_bench \
  --batch 1 \
  --seq-len 128 \
  --heads 4 \
  --head-dim 64 \
  --warmup 20 \
  --iters 200 \
  --repeat 3
```

CSV 模式：

```bash
CUDA_VISIBLE_DEVICES=0 ./build-a40/attention_bench \
  --seq-len 128 --heads 4 --head-dim 64 --csv
```

CSV 字段：

```text
B,T,heads,D,kernel,avg_ms,max_abs_error,speedup_vs_naive,supported
```

unsupported kernel 使用：

```text
N/A,N/A,N/A,false
```

`--repeat N` 表示完整重复 benchmark N 轮，最终取中位数；默认 `repeat=3`。

## 7. Attention Sweep

D=64 sweep：

```bash
CUDA_VISIBLE_DEVICES=0 python tools/run_attention_sweep.py \
  --binary ./build-a40/attention_bench \
  --output attention_d64_h4_a40.csv \
  --heads 4 \
  --head-dim 64 \
  --warmup 20 \
  --iters 200
```

D=128 sweep：

```bash
CUDA_VISIBLE_DEVICES=0 python tools/run_attention_sweep.py \
  --binary ./build-a40/attention_bench \
  --output attention_d128_h4_a40.csv \
  --heads 4 \
  --head-dim 128 \
  --warmup 20 \
  --iters 200
```

生成的 CSV 默认不提交；README 中只保留整理后的 A40 实测结果。

## 8. D=64 A40 Sweep 结果

表中时间单位为 ms，`gap` 是 default 相对最快正确 kernel 的差距。

### heads=4, D=64

| T | BM4 | BM8 | BM16 | default | fastest | gap |
| ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 64 | 0.010112 | 0.014003 | 0.022001 | 0.010112 | default_dispatch | 0.00% |
| 96 | 0.015447 | 0.019379 | 0.030510 | 0.015437 | default_dispatch | 0.00% |
| 128 | 0.019533 | 0.024868 | 0.039229 | 0.019533 | default_dispatch | 0.00% |
| 192 | 0.033403 | 0.038856 | 0.056663 | 0.033403 | default_dispatch | 0.00% |
| 256 | 0.053668 | 0.050821 | 0.074348 | 0.050785 | default_dispatch | 0.00% |
| 384 | 0.096589 | 0.089349 | 0.123259 | 0.089052 | default_dispatch | 0.00% |
| 512 | 0.149289 | 0.142679 | 0.158828 | 0.142828 | tiled_bm8 | 0.10% |
| 768 | 0.304210 | 0.271299 | 0.283141 | 0.271590 | tiled_bm8 | 0.11% |
| 1024 | 0.500925 | 0.435041 | 0.439475 | 0.435564 | tiled_bm8 | 0.12% |

### heads=8, D=64

| T | BM4 | BM8 | BM16 | default | fastest | gap |
| ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 64 | 0.012017 | 0.014095 | 0.021862 | 0.012012 | default_dispatch | 0.00% |
| 96 | 0.020818 | 0.022892 | 0.030541 | 0.020792 | default_dispatch | 0.00% |
| 128 | 0.029686 | 0.028713 | 0.039424 | 0.028708 | default_dispatch | 0.00% |
| 192 | 0.053356 | 0.049101 | 0.071255 | 0.049091 | default_dispatch | 0.00% |
| 256 | 0.082217 | 0.076759 | 0.089370 | 0.076759 | default_dispatch | 0.00% |
| 384 | 0.158648 | 0.139336 | 0.155894 | 0.139361 | tiled_bm8 | 0.02% |
| 512 | 0.261965 | 0.225085 | 0.214108 | 0.214241 | tiled_bm16 | 0.06% |
| 768 | 0.550804 | 0.454395 | 0.426394 | 0.426163 | default_dispatch | 0.00% |
| 1024 | 0.938066 | 0.764534 | 0.690652 | 0.691174 | tiled_bm16 | 0.08% |

v5 调优前，heads=4 的 T=128/192 默认 BM8 明显慢于 BM4，T>=512 默认 BM16 慢于 BM8。v5 调优后，heads=4/8 的 default 与最快正确 kernel 差距均约小于 0.2%。

## 9. D=128 Warp-Tiled Candidate

新增 kernel：

```cpp
template<int BLOCK_M, int BLOCK_N>
__global__ void attention_warp_tiled_d128_kernel(...)
```

当前固定：

```text
D=128
BLOCK_M=4
BLOCK_N=32
THREADS=128
WARPS=4
```

映射：

```text
warp 0 -> query row 0
warp 1 -> query row 1
warp 2 -> query row 2
warp 3 -> query row 3
```

每个 lane 负责 4 个维度：

```text
d0 = lane
d1 = lane + 32
d2 = lane + 64
d3 = lane + 96
```

Q/K dot 使用每 lane 4 维 partial，然后用 `__shfl_down_sync` 做 warp reduction。K/V tile 放 shared memory，供 4 个 warp 复用。每个 lane 用寄存器维护 4 个 accumulator：`acc0..acc3`。kernel 使用 online softmax：

```text
m_new = max(m_old, tile_max)
alpha = exp(m_old - m_new)
p = exp(score - m_new)
l_new = alpha * l_old + sum(p)
acc = alpha * acc_old + p @ V
```

支持 query tail、K/V tile tail 和 causal mask；不会存储完整 T 长度 scores/probs。

## 10. D=128 Correctness

独立 attention benchmark 使用 naive fallback 作为 reference，warp_tiled_d128 结果：

| T | max_abs_error | status |
| ---: | ---: | --- |
| 64 | 2.980232e-08 | PASS |
| 65 | 2.980232e-08 | PASS |
| 127 | 2.980232e-08 | PASS |
| 128 | 2.235174e-08 | PASS |
| 129 | 2.980232e-08 | PASS |
| 256 | 4.470348e-08 | PASS |
| 511 | 4.470348e-08 | PASS |
| 512 | 2.980232e-08 | PASS |
| 513 | 2.980232e-08 | PASS |
| 1024 | 2.980232e-08 | PASS |

Block correctness 额外覆盖：

| shape | dispatch | Attention max_abs | Block max_abs | status |
| --- | --- | ---: | ---: | --- |
| T=128,H=512,heads=4,D=128 | warp_tiled_d128 | 8.940697e-08 | 5.960464e-08 | PASS |
| T=129,H=512,heads=4,D=128 | warp_tiled_d128 | 8.940697e-08 | 4.470348e-08 | PASS |
| T=512,H=512,heads=4,D=128 | warp_tiled_d128 | 1.192093e-07 | 5.960464e-08 | PASS |

## 11. D=128 A40 Benchmark

### heads=4, D=128

| T | naive | row_online | warp_tiled | default | fastest | gap |
| ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 64 | 0.019226 | 0.031447 | 0.021693 | 0.019220 | default_dispatch | 0.00% |
| 128 | 0.060396 | 0.092564 | 0.045020 | 0.045030 | warp_tiled_d128 | 0.02% |
| 256 | 0.172554 | 0.297001 | 0.145198 | 0.145203 | warp_tiled_d128 | 0.00% |
| 512 | 0.603525 | 1.053650 | 0.474926 | 0.475090 | warp_tiled_d128 | 0.03% |
| 1024 | 2.141261 | 4.018724 | 1.710556 | 1.710526 | default_dispatch | 0.00% |

### heads=8, D=128

| T | naive | row_online | warp_tiled | default | fastest | gap |
| ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 64 | 0.035133 | 0.052618 | 0.023235 | 0.023199 | default_dispatch | 0.00% |
| 128 | 0.093189 | 0.159053 | 0.074972 | 0.075080 | warp_tiled_d128 | 0.14% |
| 256 | 0.316083 | 0.546729 | 0.240148 | 0.240271 | warp_tiled_d128 | 0.05% |
| 512 | 1.132646 | 2.062787 | 0.878807 | 0.878653 | default_dispatch | 0.00% |
| 1024 | 4.198677 | 7.814569 | 3.258977 | 3.259515 | warp_tiled_d128 | 0.02% |

`row_online_d128` 保留为 candidate，但 v5 A40 实测仍慢于 naive 和 warp_tiled。`warp_tiled_d128` 已进入默认 dispatch：heads=4 从 T>=128 启用，heads>=8 从 T>=64 启用。

## 12. 多 Shape Correctness Runner

```bash
CUDA_VISIBLE_DEVICES=0 tests/run_block_correctness.py ./build-a40/block_prefill --all
```

当前覆盖 D=16、D=64、D=128、BM4/BM8/BM16、query tail、K/V tail 和 D=128 long sequence。

## 13. 开发约束

1. 保持 C++17 / CUDA。
2. 不引入第三方库。
3. 不改变 Tensor 数据布局。
4. 不删除 naive fallback、BM4/BM8/BM16 或 row_online_d128 candidate。
5. 不默认启用 correctness 或性能未验证的新路径。
6. benchmark 使用 CUDA Event，不把 H2D/D2H/初始化计入 kernel latency。
7. 不提交 build、artifacts、CSV 或临时日志。
