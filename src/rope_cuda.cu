#include "ops.h"
#include "cuda_utils.cuh"
#include <cmath>

namespace {
__global__ void rope_kernel(float* q, float* k, int B, int T, int Hn, int D) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = B * Hn * T * (D / 2);
  if (idx >= total) return;
  int pair = idx % (D / 2);
  int t = (idx / (D / 2)) % T;
  int h = (idx / ((D / 2) * T)) % Hn;
  int b = idx / ((D / 2) * T * Hn);
  float angle = t * powf(10000.0f, -2.0f * pair / D);
  float c = cosf(angle), s = sinf(angle);
  int base = ((b * Hn + h) * T + t) * D + 2 * pair;
  float q0 = q[base], q1 = q[base + 1], k0 = k[base], k1 = k[base + 1];
  q[base] = q0 * c - q1 * s;
  q[base + 1] = q0 * s + q1 * c;
  k[base] = k0 * c - k1 * s;
  k[base + 1] = k0 * s + k1 * c;
}
}

void rope_qk_cuda_inplace(Tensor& q, Tensor& k, int B, int T, int num_heads, int head_dim) {
  assert_cuda_tensor(q);
  assert_cuda_tensor(k);
  int n = B * T * num_heads * (head_dim / 2);
  rope_kernel<<<(n + 255) / 256, 256>>>(q.data(), k.data(), B, T, num_heads, head_dim);
}
