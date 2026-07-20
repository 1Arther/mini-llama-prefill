#include "ops.h"
#include "cuda_utils.cuh"
#include "dtype_cuda.cuh"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace {

/**
 * @brief 历史 correctness-first fallback。
 * Q/K/V: [B, QH,
      KVH, T, D]    # BHSD
 * 这个 kernel 保留给极端 shape 使用，例如 head_dim 超过当前 optimized
 * kernel 支持范围时。默认路径已经不走它。
 *
 * 注意：fallback 会在 shared memory 中保存整行 score/probability，
 * 因此不是 FlashAttention-style 实现。
 */
template <typename TType>
__global__ void attention_naive_fallback_kernel(
    const TType* q,
    const TType* k,
    const TType* v,
    TType* out,
    int B,
    int T,
    int QH,
    int KVH,
    int D) {

  int qpos = blockIdx.x;
  int qh = blockIdx.y;
  int b = blockIdx.z;
  int tid = threadIdx.x;
  const int group_size = QH / KVH;
  const int kvh = qh / group_size;

  extern __shared__ float smem[];
  float* reduce = smem;
  float* probs = smem + blockDim.x;

  const int q_base = ((b * QH + qh) * T + qpos) * D;
  const float scale = rsqrtf(static_cast<float>(D));

  float local_max = -CUDART_INF_F;

  for (int key = tid; key < T; key += blockDim.x) {
    float score = -CUDART_INF_F;

    if (key <= qpos) {
      const int k_base = ((b * KVH + kvh) * T + key) * D;
      float dot = 0.0f;

      for (int d = 0; d < D; ++d) {
        dot += load_as_float(q, q_base + d) * load_as_float(k, k_base + d);
      }

      score = dot * scale;
    }

    probs[key] = score;
    local_max = fmaxf(local_max, score);
  }

  // 确保整行 score 都写入 shared memory 后，再进入 max reduction。
  __syncthreads();

  reduce[tid] = local_max;
  __syncthreads();

  //block级归并
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      reduce[tid] = fmaxf(reduce[tid], reduce[tid + stride]);
    }

    __syncthreads();
  }

  const float row_max = reduce[0];
  float local_sum = 0.0f;

  for (int key = tid; key < T; key += blockDim.x) {
    const float p = key <= qpos ? expf(probs[key] - row_max) : 0.0f;
    probs[key] = p;
    local_sum += p;
  }

  // 确保整行 probability 都写入 shared memory 后，再进入 sum reduction。
  __syncthreads();

  reduce[tid] = local_sum;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      reduce[tid] += reduce[tid + stride];
    }

    __syncthreads();
  }

  const float inv_sum = 1.0f / reduce[0];

  for (int d = tid; d < D; d += blockDim.x) {
    float acc = 0.0f;

    for (int key = 0; key <= qpos; ++key) {
      const float prob = probs[key] * inv_sum;
      const int v_idx = ((b * KVH + kvh) * T + key) * D + d;
      acc += prob * load_as_float(v, v_idx);
    }

    store_from_float(out, (b * T + qpos) * (QH * D) + qh * D + d, acc);
  }
}

/**
 * @brief Mini LLaMA 适配版 tiled causal attention。
 *
 * 外部函数历史上叫 naive，但这里默认运行的是 FlashAttention-style
 * tiled online softmax kernel。
 *
 * 输入 Q/K/V 布局保持 BHSD：
 *
 *   q/k/v[b, h, t, d]
 *   -> ((b * QH + qh) * T + t) * D + d
 *
 * 输出布局保持当前 Mini LLaMA 约定：
 *
 *   out[b, qpos, h, d]
 *   -> (b * T + qpos) * (QH * D) + qh * D + d
 *
 * 每个 CUDA block 处理同一个 (b, h) 下的 BLOCK_M 个 query row，
 * 每轮加载 BLOCK_N 个 K/V token。对完全位于 query tile 右侧的
 * K/V tile 直接 break，实现 causal tile skipping。
 *
 * Q[b,h,qpos,:] · K[b,h,key,:]
 * USE_FLOAT4=true 时，Q/K/V 从 global memory 以 float4 向量化加载到
 * shared memory；否则走 scalar load。两条路径共享同一套 online
 * softmax 数学逻辑。
 */
template<typename TType, int BLOCK_M, int BLOCK_N, int MAX_D, bool USE_FLOAT4>
__global__ void attention_tiled_online_kernel(
    const TType* __restrict__ q,
    const TType* __restrict__ k,
    const TType* __restrict__ v,
    TType* __restrict__ out,
    int B,
    int T,
    int QH,
    int KVH,
    int D,
    float scale) {

  constexpr int THREADS = 128;
  constexpr int SMEM_D = MAX_D + 1;
  constexpr int ITEMS_PER_THREAD =
      (BLOCK_M * MAX_D + THREADS - 1) / THREADS;

  const int tid = threadIdx.x;
  const int q_block = blockIdx.x;
  const int qh = blockIdx.y;
  const int b = blockIdx.z;
  const int group_size = QH / KVH;
  const int kvh = qh / group_size;

  const int q_start = q_block * BLOCK_M;
  int q_end = q_start + BLOCK_M - 1;
  if (q_end >= T) {
    q_end = T - 1;
  }

  const TType* q_base = q + (b * QH + qh) * T * D;
  const TType* k_base = k + (b * KVH + kvh) * T * D;
  const TType* v_base = v + (b * KVH + kvh) * T * D;

  __shared__ float q_smem[BLOCK_M][SMEM_D];
  __shared__ float k_smem[BLOCK_N][SMEM_D];
  __shared__ float v_smem[BLOCK_N][SMEM_D];

  /**
   * score_smem 先保存 score tile，online softmax 更新后复用为
   * probability cache，避免 accumulator 阶段重复计算 exp。
   */
  __shared__ float score_smem[BLOCK_M][BLOCK_N];

  __shared__ float m_smem[BLOCK_M];
  __shared__ float l_smem[BLOCK_M];
  __shared__ float m_new_smem[BLOCK_M];
  __shared__ float l_new_smem[BLOCK_M];

  float acc_reg[ITEMS_PER_THREAD];

  #pragma unroll
  for (int item = 0; item < ITEMS_PER_THREAD; ++item) {
    acc_reg[item] = 0.0f;
  }

  if constexpr (USE_FLOAT4) {
    const int D4 = D / 4;

    for (int idx4 = tid; idx4 < BLOCK_M * D4; idx4 += blockDim.x) {
      const int qi = idx4 / D4;
      const int d4 = idx4 % D4;
      const int d = d4 * 4;
      const int qpos = q_start + qi;

      float4 q_vec = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

      if (qpos < T) {
        q_vec = *reinterpret_cast<const float4*>(q_base + qpos * D + d);
      }

      q_smem[qi][d + 0] = q_vec.x;
      q_smem[qi][d + 1] = q_vec.y;
      q_smem[qi][d + 2] = q_vec.z;
      q_smem[qi][d + 3] = q_vec.w;
    }
  } else {
    for (int idx = tid; idx < BLOCK_M * D; idx += blockDim.x) {
      const int qi = idx / D;
      const int d = idx % D;
      const int qpos = q_start + qi;

      q_smem[qi][d] = qpos < T ? load_as_float(q_base, qpos * D + d) : 0.0f;
    }
  }

  if (tid < BLOCK_M) {
    m_smem[tid] = -FLT_MAX;
    l_smem[tid] = 0.0f;
    m_new_smem[tid] = -FLT_MAX;
    l_new_smem[tid] = 0.0f;
  }

  __syncthreads();

  for (int k_start = 0; k_start < T; k_start += BLOCK_N) {
    /**
     * causal tile skipping：如果整个 K/V tile 都在当前 query tile 的右侧，
     * 这个 tile 以及之后的 tile 都是 future token，直接跳过。
     */
    if (k_start > q_end) {
      break;
    }

    if constexpr (USE_FLOAT4) {
      const int D4 = D / 4;

      for (int idx4 = tid; idx4 < BLOCK_N * D4; idx4 += blockDim.x) {
        const int kj = idx4 / D4;
        const int d4 = idx4 % D4;
        const int d = d4 * 4;
        const int key = k_start + kj;

        float4 k_vec = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 v_vec = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        if (key < T) {
          k_vec = *reinterpret_cast<const float4*>(k_base + key * D + d);
          v_vec = *reinterpret_cast<const float4*>(v_base + key * D + d);
        }

        k_smem[kj][d + 0] = k_vec.x;
        k_smem[kj][d + 1] = k_vec.y;
        k_smem[kj][d + 2] = k_vec.z;
        k_smem[kj][d + 3] = k_vec.w;

        v_smem[kj][d + 0] = v_vec.x;
        v_smem[kj][d + 1] = v_vec.y;
        v_smem[kj][d + 2] = v_vec.z;
        v_smem[kj][d + 3] = v_vec.w;
      }
    } else {
      for (int idx = tid; idx < BLOCK_N * D; idx += blockDim.x) {
        const int kj = idx / D;
        const int d = idx % D;
        const int key = k_start + kj;

        if (key < T) {
          k_smem[kj][d] = load_as_float(k_base, key * D + d);
          v_smem[kj][d] = load_as_float(v_base, key * D + d);
        } else {
          k_smem[kj][d] = 0.0f;
          v_smem[kj][d] = 0.0f;
        }
      }
    }

    __syncthreads();

    for (int idx = tid; idx < BLOCK_M * BLOCK_N; idx += blockDim.x) {
      const int qi = idx / BLOCK_N;
      const int kj = idx % BLOCK_N;
      const int qpos = q_start + qi;
      const int key = k_start + kj;

      float score = -FLT_MAX;

      if (qpos < T && key < T && key <= qpos) {
        float dot = 0.0f;

        for (int d = 0; d < D; ++d) {
          dot += q_smem[qi][d] * k_smem[kj][d];
        }

        score = dot * scale;
      }

      score_smem[qi][kj] = score;
    }

    __syncthreads();

    if (tid < BLOCK_M) {
      const int qi = tid;
      const int qpos = q_start + qi;

      float m_old = m_smem[qi];
      float l_old = l_smem[qi];
      float tile_max = -FLT_MAX;

      if (qpos < T) {
        #pragma unroll
        for (int kj = 0; kj < BLOCK_N; ++kj) {
          tile_max = fmaxf(tile_max, score_smem[qi][kj]);
        }
      }

      const float m_new = fmaxf(m_old, tile_max);
      const float alpha =
          (m_old == -FLT_MAX) ? 0.0f : __expf(m_old - m_new);

      float tile_sum = 0.0f;

      if (qpos < T) {
        #pragma unroll
        for (int kj = 0; kj < BLOCK_N; ++kj) {
          const float score = score_smem[qi][kj];
          float p = 0.0f;

          if (score != -FLT_MAX) {
            p = __expf(score - m_new);
          }

          tile_sum += p;
          score_smem[qi][kj] = p;
        }
      }

      m_new_smem[qi] = m_new;
      l_new_smem[qi] = alpha * l_old + tile_sum;
    }

    __syncthreads();

    /**
     * online softmax accumulator 更新：
     *
     * m_new = max(m_old, tile_max)
     * alpha = exp(m_old - m_new)
     * p     = exp(score - m_new)
     * l_new = alpha * l_old + sum(p)
     * acc   = alpha * acc_old + p @ V_tile
     *
     * acc_reg 保存未除以 l 的 numerator，最终统一写 acc / l。
     */
    #pragma unroll
    for (int item = 0; item < ITEMS_PER_THREAD; ++item) {
      const int idx = tid + item * THREADS;

      if (idx < BLOCK_M * D) {
        const int qi = idx / D;
        const int d = idx % D;
        const int qpos = q_start + qi;

        if (qpos < T) {
          const float m_old = m_smem[qi];
          const float m_new = m_new_smem[qi];
          const float alpha =
              (m_old == -FLT_MAX) ? 0.0f : __expf(m_old - m_new);

          float acc = acc_reg[item] * alpha;

          #pragma unroll
          for (int kj = 0; kj < BLOCK_N; ++kj) {
            const float p = score_smem[qi][kj];
            acc += p * v_smem[kj][d];
          }

          acc_reg[item] = acc;
        }
      }
    }

    __syncthreads();

    if (tid < BLOCK_M) {
      m_smem[tid] = m_new_smem[tid];
      l_smem[tid] = l_new_smem[tid];
    }

    __syncthreads();
  }

  #pragma unroll
  for (int item = 0; item < ITEMS_PER_THREAD; ++item) {
    const int idx = tid + item * THREADS;

    if (idx < BLOCK_M * D) {
      const int qi = idx / D;
      const int d = idx % D;
      const int qpos = q_start + qi;

      if (qpos < T) {
        const float denom = l_smem[qi];
        const float value = denom > 0.0f ? acc_reg[item] / denom : 0.0f;

        store_from_float(
            out, (b * T + qpos) * (QH * D) + qh * D + d, value);
      }
    }
  }
}


/**
 * @brief D=128 row-online candidate kernel。
 *
 * 该 kernel 每个 block 处理一个 (b, h, qpos) row，按 BLOCK_N 分块遍历 K/V。
 * 它不保存完整 T 长度 scores/probs，只保存当前 K/V tile 的 probability，
 * 并用 shared acc_smem[D] 让线程协作维护 128 维 accumulator。
 *
 * 当前 benchmark 显示它正确但慢于 naive fallback，因此先作为候选实现保留，
 * 默认 dispatch 不走该路径。
 */
template<int BLOCK_N, int MAX_D>
__global__ void attention_row_online_d128_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    int B,
    int T,
    int QH,
    int KVH,
    int D,
    float scale) {

  const int qpos = blockIdx.x;
  const int qh = blockIdx.y;
  const int b = blockIdx.z;
  const int tid = threadIdx.x;
  const int group_size = QH / KVH;
  const int kvh = qh / group_size;

  constexpr int SMEM_D = MAX_D + 1;

  __shared__ float q_smem[SMEM_D];
  __shared__ float k_smem[BLOCK_N][SMEM_D];
  __shared__ float v_smem[BLOCK_N][SMEM_D];
  __shared__ float prob_smem[BLOCK_N];
  __shared__ float acc_smem[SMEM_D];
  __shared__ float m_smem;
  __shared__ float l_smem;
  __shared__ float alpha_smem;

  const float* q_base = q + (b * QH + qh) * T * D;
  const float* k_base = k + (b * KVH + kvh) * T * D;
  const float* v_base = v + (b * KVH + kvh) * T * D;

  for (int d = tid; d < D; d += blockDim.x) {
    q_smem[d] = q_base[qpos * D + d];
    acc_smem[d] = 0.0f;
  }

  if (tid == 0) {
    m_smem = -CUDART_INF_F;
    l_smem = 0.0f;
    alpha_smem = 0.0f;
  }

  __syncthreads();

  for (int k_start = 0; k_start <= qpos; k_start += BLOCK_N) {
    for (int idx = tid; idx < BLOCK_N * D; idx += blockDim.x) {
      const int kj = idx / D;
      const int d = idx % D;
      const int key = k_start + kj;

      if (key <= qpos && key < T) {
        k_smem[kj][d] = k_base[key * D + d];
        v_smem[kj][d] = v_base[key * D + d];
      } else {
        k_smem[kj][d] = 0.0f;
        v_smem[kj][d] = 0.0f;
      }
    }

    __syncthreads();

    for (int kj = tid; kj < BLOCK_N; kj += blockDim.x) {
      const int key = k_start + kj;
      float score = -CUDART_INF_F;

      if (key <= qpos && key < T) {
        float dot = 0.0f;

        for (int d = 0; d < D; ++d) {
          dot += q_smem[d] * k_smem[kj][d];
        }

        score = dot * scale;
      }

      prob_smem[kj] = score;
    }

    __syncthreads();

    if (tid == 0) {
      float tile_max = -CUDART_INF_F;

      #pragma unroll
      for (int kj = 0; kj < BLOCK_N; ++kj) {
        tile_max = fmaxf(tile_max, prob_smem[kj]);
      }

      const float m_old = m_smem;
      const float l_old = l_smem;
      const float m_new = fmaxf(m_old, tile_max);
      const float alpha =
          (m_old == -CUDART_INF_F) ? 0.0f : expf(m_old - m_new);

      float tile_sum = 0.0f;

      #pragma unroll
      for (int kj = 0; kj < BLOCK_N; ++kj) {
        const float score = prob_smem[kj];
        float p = 0.0f;

        if (score != -CUDART_INF_F) {
          p = expf(score - m_new);
        }

        prob_smem[kj] = p;
        tile_sum += p;
      }

      m_smem = m_new;
      l_smem = alpha * l_old + tile_sum;
      alpha_smem = alpha;
    }

    __syncthreads();

    for (int d = tid; d < D; d += blockDim.x) {
      float acc = acc_smem[d] * alpha_smem;

      #pragma unroll
      for (int kj = 0; kj < BLOCK_N; ++kj) {
        acc += prob_smem[kj] * v_smem[kj][d];
      }

      acc_smem[d] = acc;
    }

    __syncthreads();
  }

  for (int d = tid; d < D; d += blockDim.x) {
    const float value = l_smem > 0.0f ? acc_smem[d] / l_smem : 0.0f;
    out[(b * T + qpos) * (QH * D) + qh * D + d] = value;
  }
}


/**
 * @brief D=128 warp-tiled online-softmax candidate。
 *
 * block 内固定 4 个 warp：
 *
 *   warp 0 -> query row 0
 *   warp 1 -> query row 1
 *   warp 2 -> query row 2
 *   warp 3 -> query row 3
 *
 * 每个 lane 负责 4 个 head_dim 维度：
 *
 *   d0 = lane
 *   d1 = lane + 32
 *   d2 = lane + 64
 *   d3 = lane + 96
 *
 * K/V 以 BLOCK_N tile 放入 shared memory，供 4 个 query warp 复用。
 * 每个 lane 用寄存器维护 4 个 accumulator，不使用 shared acc[128]
 * 作为主 accumulator。
 */
template<int BLOCK_M, int BLOCK_N>
__global__ void attention_warp_tiled_d128_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    int B,
    int T,
    int QH,
    int KVH,
    float scale) {

  constexpr int D = 128;
  constexpr int THREADS = 128;
  constexpr unsigned FULL_MASK = 0xffffffffu;

  const int tid = threadIdx.x;
  const int warp_id = tid / 32;
  const int lane = tid % 32;
  const int q_block = blockIdx.x;
  const int qh = blockIdx.y;
  const int b = blockIdx.z;
  const int group_size = QH / KVH;
  const int kvh = qh / group_size;
  const int qi = warp_id;
  const int qpos = q_block * BLOCK_M + qi;

  __shared__ float k_smem[BLOCK_N][D + 1];
  __shared__ float v_smem[BLOCK_N][D + 1];
  __shared__ float score_smem[BLOCK_M][BLOCK_N];

  const float* q_base = q + (b * QH + qh) * T * D;
  const float* k_base = k + (b * KVH + kvh) * T * D;
  const float* v_base = v + (b * KVH + kvh) * T * D;

  const bool valid_q = qpos < T;

  const int d0 = lane;
  const int d1 = lane + 32;
  const int d2 = lane + 64;
  const int d3 = lane + 96;

  const float q0 = valid_q ? q_base[qpos * D + d0] : 0.0f;
  const float q1 = valid_q ? q_base[qpos * D + d1] : 0.0f;
  const float q2 = valid_q ? q_base[qpos * D + d2] : 0.0f;
  const float q3 = valid_q ? q_base[qpos * D + d3] : 0.0f;

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  float acc2 = 0.0f;
  float acc3 = 0.0f;
  float m = -CUDART_INF_F;
  float l = 0.0f;

  for (int k_start = 0; k_start < T; k_start += BLOCK_N) {
    for (int idx = tid; idx < BLOCK_N * D; idx += THREADS) {
      const int kj = idx / D;
      const int d = idx % D;
      const int key = k_start + kj;

      if (key < T) {
        k_smem[kj][d] = k_base[key * D + d];
        v_smem[kj][d] = v_base[key * D + d];
      } else {
        k_smem[kj][d] = 0.0f;
        v_smem[kj][d] = 0.0f;
      }
    }

    __syncthreads();

    if (qi < BLOCK_M) {
      for (int kj = 0; kj < BLOCK_N; ++kj) {
        const int key = k_start + kj;
        float score = -CUDART_INF_F;

        if (valid_q && key < T && key <= qpos) {
          float partial =
              q0 * k_smem[kj][d0] +
              q1 * k_smem[kj][d1] +
              q2 * k_smem[kj][d2] +
              q3 * k_smem[kj][d3];

          #pragma unroll
          for (int offset = 16; offset > 0; offset >>= 1) {
            partial += __shfl_down_sync(FULL_MASK, partial, offset);
          }

          score = __shfl_sync(FULL_MASK, partial, 0) * scale;
        }

        if (lane == 0) {
          score_smem[qi][kj] = score;
        }
      }
    }

    __syncthreads();

    if (qi < BLOCK_M && valid_q) {
      float tile_max = -CUDART_INF_F;
      #pragma unroll
      for (int kj = 0; kj < BLOCK_N; ++kj) {
        tile_max = fmaxf(tile_max, score_smem[qi][kj]);
      }

      const float m_new = fmaxf(m, tile_max);
      const float alpha = (m == -CUDART_INF_F) ? 0.0f : expf(m - m_new);

      float tile_sum = 0.0f;
      float tile_acc0 = 0.0f;
      float tile_acc1 = 0.0f;
      float tile_acc2 = 0.0f;
      float tile_acc3 = 0.0f;

      #pragma unroll
      for (int kj = 0; kj < BLOCK_N; ++kj) {
        const float score = score_smem[qi][kj];
        float prob = 0.0f;
        if (score != -CUDART_INF_F) {
          prob = expf(score - m_new);
        }

        tile_sum += prob;
        tile_acc0 += prob * v_smem[kj][d0];
        tile_acc1 += prob * v_smem[kj][d1];
        tile_acc2 += prob * v_smem[kj][d2];
        tile_acc3 += prob * v_smem[kj][d3];
      }

      acc0 = acc0 * alpha + tile_acc0;
      acc1 = acc1 * alpha + tile_acc1;
      acc2 = acc2 * alpha + tile_acc2;
      acc3 = acc3 * alpha + tile_acc3;
      l = l * alpha + tile_sum;
      m = m_new;
    }

    __syncthreads();
  }

  if (valid_q) {
    const float inv_l = l > 0.0f ? 1.0f / l : 0.0f;
    const int out_base = (b * T + qpos) * (QH * D) + qh * D;
    out[out_base + d0] = acc0 * inv_l;
    out[out_base + d1] = acc1 * inv_l;
    out[out_base + d2] = acc2 * inv_l;
    out[out_base + d3] = acc3 * inv_l;
  }
}

void launch_warp_tiled_d128_candidate(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    Tensor& out,
    int B,
    int T,
    int QH,
    int KVH,
    int D) {

  if (D != 128) {
    throw std::runtime_error("warp_tiled_d128 candidate requires head_dim == 128");
  }

  constexpr int BLOCK_M = 4;
  constexpr int BLOCK_N = 32;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));

  dim3 grid((T + BLOCK_M - 1) / BLOCK_M, QH, B);
  dim3 block(128);

  attention_warp_tiled_d128_kernel<BLOCK_M, BLOCK_N>
      <<<grid, block>>>(
          q.data(),
          k.data(),
          v.data(),
          out.data(),
          B,
          T,
          QH,
      KVH,
          scale);
}

bool is_aligned_16(const float* ptr) {
  return reinterpret_cast<std::uintptr_t>(ptr) % alignof(float4) == 0;
}

bool should_log_attention_dispatch() {
  const char* value = std::getenv("MINI_LLAMA_LOG_ATTENTION_DISPATCH");
  return value != nullptr && value[0] != '\0' && value[0] != '0';
}

void log_attention_dispatch(const char* name) {
  if (should_log_attention_dispatch()) {
    std::cerr << "attention dispatch: " << name << "\n";
  }
}


void launch_naive_fallback(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    Tensor& out,
    int B,
    int T,
    int QH,
    int KVH,
    int D) {

  dim3 grid(T, QH, B);
  const int threads = 256;
  const size_t smem = (threads + T) * sizeof(float);

  if (q.dtype() == DType::Float32) {
    attention_naive_fallback_kernel<float><<<grid, threads, smem>>>(
        q.data(), k.data(), v.data(), out.data(), B, T, QH, KVH, D);
  } else {
    attention_naive_fallback_kernel<__nv_bfloat16><<<grid, threads, smem>>>(
        static_cast<const __nv_bfloat16*>(q.raw_data()),
        static_cast<const __nv_bfloat16*>(k.raw_data()),
        static_cast<const __nv_bfloat16*>(v.raw_data()),
        static_cast<__nv_bfloat16*>(out.raw_data()), B, T, QH, KVH, D);
  }
}


[[maybe_unused]]
void launch_row_online_d128_candidate(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    Tensor& out,
    int B,
    int T,
    int QH,
    int KVH,
    int D) {

  constexpr int BLOCK_N = 32;
  constexpr int MAX_D = 128;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));

  dim3 grid(T, QH, B);
  dim3 block(128);

  attention_row_online_d128_kernel<BLOCK_N, MAX_D>
      <<<grid, block>>>(
          q.data(),
          k.data(),
          v.data(),
          out.data(),
          B,
          T,
          QH,
      KVH,
          D,
          scale);
}

template<int BLOCK_M, int MAX_D, bool USE_FLOAT4>
void launch_tiled_online(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    Tensor& out,
    int B,
    int T,
    int QH,
    int KVH,
    int D) {

  constexpr int BLOCK_N = 32;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));

  dim3 grid((T + BLOCK_M - 1) / BLOCK_M, QH, B);
  dim3 block(128);

  if (q.dtype() == DType::Float32) {
    attention_tiled_online_kernel<float, BLOCK_M, BLOCK_N, MAX_D, USE_FLOAT4>
        <<<grid, block>>>(q.data(), k.data(), v.data(), out.data(),
                         B, T, QH, KVH, D, scale);
  } else {
    attention_tiled_online_kernel<__nv_bfloat16, BLOCK_M, BLOCK_N, MAX_D, false>
        <<<grid, block>>>(
            static_cast<const __nv_bfloat16*>(q.raw_data()),
            static_cast<const __nv_bfloat16*>(k.raw_data()),
            static_cast<const __nv_bfloat16*>(v.raw_data()),
            static_cast<__nv_bfloat16*>(out.raw_data()),
            B, T, QH, KVH, D, scale);
  }
}

void dispatch_tiled_online_attention(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    Tensor& out,
    int B,
    int T,
    int QH,
    int KVH,
    int D) {

  const bool use_float4 = q.dtype() == DType::Float32 &&
      (D % 4 == 0) &&
      is_aligned_16(q.data()) &&
      is_aligned_16(k.data()) &&
      is_aligned_16(v.data());

  /**
   * Dispatch 参考独立 attention 项目的 BM4/BM8/BM16 思路，
   * 但按 Mini LLaMA 的目标 shape 调整：
   *
   * - T < 64 的短序列直接走 naive，避免 tiled 开销盖过收益；
   * - T>=128 且 D<=64 时走 BM8；
   * - T>=512 且 D<=64 时走 BM16，提高长序列 query tile 复用；
   * - D=128 已有 row-online candidate，但实测慢于 naive，默认回退；
   * - 未验证或 D>64 的 shape 回退到 naive fallback，保证正确性优先。
   */
  if (D == 128) {
    if (q.dtype() == DType::BFloat16) {
      log_attention_dispatch("bf16_tiled_bm4_d128_scalar");
      launch_tiled_online<4, 128, false>(q, k, v, out, B, T, QH, KVH, D);
      return;
    }
    if (T >= 128 || QH >= 8) {
      log_attention_dispatch("warp_tiled_d128");
      launch_warp_tiled_d128_candidate(q, k, v, out, B, T, QH,
      KVH, D);
    } else {
      log_attention_dispatch("naive_fallback");
      launch_naive_fallback(q, k, v, out, B, T, QH,
      KVH, D);
    }
    return;
  }

  if (T < 64 || D > 64) {
    log_attention_dispatch("naive_fallback");
    launch_naive_fallback(q, k, v, out, B, T, QH,
      KVH, D);
    return;
  }

  /**
   * A40 v5 sweep 结果：
   *
   * - q_heads=4,D=64: 64<=T<256 走 BM4，T>=256 走 BM8 更稳。
   * - q_heads=8,D=64: 64<=T<128 走 BM4，128<=T<512 走 BM8，
   *   T>=512 走 BM16 更快。
   *
   * 因此只按少量区间调度，避免为每个单独 T 写硬编码。
   */
  const bool prefer_bm16 = (QH >= 8 && T >= 512);
  const bool prefer_bm8 = (T >= 256) || (QH >= 8 && T >= 128);

  if (prefer_bm16) {
    if (use_float4) {
      log_attention_dispatch("tiled_bm16_d64_float4");
      launch_tiled_online<16, 64, true>(q, k, v, out, B, T, QH,
      KVH, D);
    } else {
      log_attention_dispatch("tiled_bm16_d64_scalar");
      launch_tiled_online<16, 64, false>(q, k, v, out, B, T, QH,
      KVH, D);
    }
  } else if (prefer_bm8) {
    if (use_float4) {
      log_attention_dispatch("tiled_bm8_d64_float4");
      launch_tiled_online<8, 128, true>(q, k, v, out, B, T, QH,
      KVH, D);
    } else {
      log_attention_dispatch("tiled_bm8_d64_scalar");
      launch_tiled_online<8, 128, false>(q, k, v, out, B, T, QH,
      KVH, D);
    }
  } else {
    if (use_float4) {
      log_attention_dispatch("tiled_bm4_d64_float4");
      launch_tiled_online<4, 128, true>(q, k, v, out, B, T, QH,
      KVH, D);
    } else {
      log_attention_dispatch("tiled_bm4_d64_scalar");
      launch_tiled_online<4, 128, false>(q, k, v, out, B, T, QH,
      KVH, D);
    }
  }
}

}  // namespace

/**
 * @brief Causal attention CUDA forward。
 *
 * 函数名保留历史上的 naive 名称，避免修改 TransformerBlock 和 ops.h。
 * 当前内部默认 dispatch 到 FlashAttention-style tiled online softmax kernel。
 *
 * 输入：
 *
 * q / k / v:
 *   [B, num_heads, T, head_dim]，即 BHSD
 *
 * 输出：
 *
 * out:
 *   [B * T, num_heads * head_dim]
 */
namespace {

void validate_attention_out(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const Tensor& out) {
  assert_cuda_tensor(q);
  assert_cuda_tensor(k);
  assert_cuda_tensor(v);
  assert_cuda_tensor(out);
  if (q.dtype() != k.dtype() || q.dtype() != v.dtype() || q.dtype() != out.dtype()) {
    throw std::runtime_error("attention Q/K/V/output dtypes must match");
  }
}

void launch_checked_d64_tiled(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    Tensor& out,
    int B,
    int T,
    int QH,
    int KVH,
    int D,
    int block_m) {
  if (D > 64) {
    throw std::runtime_error("tiled BM4/BM8/BM16 wrappers require head_dim <= 64");
  }

  const bool use_float4 = q.dtype() == DType::Float32 &&
      (D % 4 == 0) &&
      is_aligned_16(q.data()) &&
      is_aligned_16(k.data()) &&
      is_aligned_16(v.data());

  if (block_m == 4) {
    if (use_float4) {
      launch_tiled_online<4, 128, true>(q, k, v, out, B, T, QH,
      KVH, D);
    } else {
      launch_tiled_online<4, 128, false>(q, k, v, out, B, T, QH,
      KVH, D);
    }
  } else if (block_m == 8) {
    if (use_float4) {
      launch_tiled_online<8, 128, true>(q, k, v, out, B, T, QH,
      KVH, D);
    } else {
      launch_tiled_online<8, 128, false>(q, k, v, out, B, T, QH,
      KVH, D);
    }
  } else if (block_m == 16) {
    if (use_float4) {
      launch_tiled_online<16, 64, true>(q, k, v, out, B, T, QH,
      KVH, D);
    } else {
      launch_tiled_online<16, 64, false>(q, k, v, out, B, T, QH,
      KVH, D);
    }
  } else {
    throw std::runtime_error("unsupported tiled block_m");
  }
}

}  // namespace

void causal_attention_dispatch_cuda_forward_out(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    Tensor& out,
    int B,
    int T,
    int num_q_heads,
    int num_kv_heads,
    int head_dim) {
  validate_attention_out(q, k, v, out);
  if (num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0) {
    throw std::runtime_error("attention requires positive q_heads, kv_heads and head_dim");
  }
  if (num_q_heads % num_kv_heads != 0) {
    throw std::runtime_error("attention requires num_q_heads % num_kv_heads == 0");
  }
  dispatch_tiled_online_attention(
      q, k, v, out, B, T, num_q_heads, num_kv_heads, head_dim);
  CHECK_CUDA(cudaGetLastError());
}

void causal_attention_naive_fallback_cuda_forward_out(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    Tensor& out,
    int B,
    int T,
    int num_q_heads,
    int num_kv_heads,
    int head_dim) {
  validate_attention_out(q, k, v, out);
  if (num_q_heads % num_kv_heads != 0) {
    throw std::runtime_error("attention requires num_q_heads % num_kv_heads == 0");
  }
  launch_naive_fallback(q, k, v, out, B, T, num_q_heads, num_kv_heads, head_dim);
  CHECK_CUDA(cudaGetLastError());
}

void causal_attention_tiled_bm4_cuda_forward_out(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    Tensor& out,
    int B,
    int T,
    int num_q_heads,
    int num_kv_heads,
    int head_dim) {
  validate_attention_out(q, k, v, out);
  launch_checked_d64_tiled(q, k, v, out, B, T, num_q_heads, num_kv_heads, head_dim, 4);
  CHECK_CUDA(cudaGetLastError());
}

void causal_attention_tiled_bm8_cuda_forward_out(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    Tensor& out,
    int B,
    int T,
    int num_q_heads,
    int num_kv_heads,
    int head_dim) {
  validate_attention_out(q, k, v, out);
  launch_checked_d64_tiled(q, k, v, out, B, T, num_q_heads, num_kv_heads, head_dim, 8);
  CHECK_CUDA(cudaGetLastError());
}

void causal_attention_tiled_bm16_cuda_forward_out(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    Tensor& out,
    int B,
    int T,
    int num_q_heads,
    int num_kv_heads,
    int head_dim) {
  validate_attention_out(q, k, v, out);
  launch_checked_d64_tiled(q, k, v, out, B, T, num_q_heads, num_kv_heads, head_dim, 16);
  CHECK_CUDA(cudaGetLastError());
}

void causal_attention_row_online_d128_cuda_forward_out(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    Tensor& out,
    int B,
    int T,
    int num_q_heads,
    int num_kv_heads,
    int head_dim) {
  validate_attention_out(q, k, v, out);
  if (head_dim != 128) {
    throw std::runtime_error("row_online_d128 wrapper requires head_dim == 128");
  }
  launch_row_online_d128_candidate(q, k, v, out, B, T, num_q_heads, num_kv_heads, head_dim);
  CHECK_CUDA(cudaGetLastError());
}

void causal_attention_warp_tiled_d128_cuda_forward_out(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    Tensor& out,
    int B,
    int T,
    int num_q_heads,
    int num_kv_heads,
    int head_dim) {
  validate_attention_out(q, k, v, out);
  if (head_dim != 128) {
    throw std::runtime_error("warp_tiled_d128 wrapper requires head_dim == 128");
  }
  launch_warp_tiled_d128_candidate(q, k, v, out, B, T, num_q_heads, num_kv_heads, head_dim);
  CHECK_CUDA(cudaGetLastError());
}

Tensor causal_attention_naive_cuda_forward(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    int B,
    int T,
    int num_q_heads,
    int num_kv_heads,
    int head_dim) {
  Tensor out({B * T, num_q_heads * head_dim}, DeviceType::CUDA, q.dtype());
  causal_attention_dispatch_cuda_forward_out(
      q,
      k,
      v,
      out,
      B,
      T,
      num_q_heads,
      num_kv_heads,
      head_dim);
  return out;
}
