#include "ops.h"
#include "cuda_utils.cuh"
#include <cuda_runtime.h>
#include <math_constants.h>

namespace {
__global__ void attention_kernel(const float* q, const float* k, const float* v, float* out, int B, int T, int Hn, int D) {
  int qpos = blockIdx.x;
  int h = blockIdx.y;
  int b = blockIdx.z;
  int tid = threadIdx.x;
  extern __shared__ float smem[];
  float* reduce = smem;
  float* probs = smem + blockDim.x;
  int q_base = ((b * Hn + h) * T + qpos) * D;
  float scale = rsqrtf((float)D);

  float local_max = -CUDART_INF_F;
  for (int key = tid; key < T; key += blockDim.x) {
    float score = -CUDART_INF_F;
    if (key <= qpos) {
      int k_base = ((b * Hn + h) * T + key) * D;
      float dot = 0.0f;
      for (int d = 0; d < D; ++d) dot += q[q_base + d] * k[k_base + d];
      score = dot * scale;
    }
    probs[key] = score;
    local_max = fmaxf(local_max, score);
  }
  reduce[tid] = local_max;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) reduce[tid] = fmaxf(reduce[tid], reduce[tid + stride]);
    __syncthreads();
  }
  float row_max = reduce[0];

  float local_sum = 0.0f;
  for (int key = tid; key < T; key += blockDim.x) {
    float p = key <= qpos ? expf(probs[key] - row_max) : 0.0f;
    probs[key] = p;
    local_sum += p;
  }
  reduce[tid] = local_sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) reduce[tid] += reduce[tid + stride];
    __syncthreads();
  }
  float inv_sum = 1.0f / reduce[0];

  for (int d = tid; d < D; d += blockDim.x) {
    float acc = 0.0f;
    for (int key = 0; key <= qpos; ++key) {
      acc += probs[key] * inv_sum * v[((b * Hn + h) * T + key) * D + d];
    }
    out[(b * T + qpos) * (Hn * D) + h * D + d] = acc;
  }
}
}

Tensor flash_attention_prefill_cuda_forward(const Tensor& q, const Tensor& k, const Tensor& v, int B, int T, int num_heads, int head_dim) {
  assert_cuda_tensor(q);
  assert_cuda_tensor(k);
  assert_cuda_tensor(v);
  Tensor out({B * T, num_heads * head_dim}, DeviceType::CUDA);
  dim3 grid(T, num_heads, B);
  size_t smem = (256 + T) * sizeof(float);
  attention_kernel<<<grid, 256, smem>>>(q.data(), k.data(), v.data(), out.data(), B, T, num_heads, head_dim);
  return out;
}
