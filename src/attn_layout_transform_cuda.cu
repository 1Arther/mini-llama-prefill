#include "ops.h"
#include "cuda_utils.cuh"
#include <utility>

namespace {
__global__ void layout_kernel(const float* packed, float* q, float* k, float* v, int B, int T, int Hn, int D) {
  int total = B * T * Hn * D;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  int d = idx % D;
  int h = (idx / D) % Hn;
  int t = (idx / (D * Hn)) % T;
  int b = idx / (D * Hn * T);
  int packed_base = ((b * T + t) * (3 * Hn) + h) * D + d;
  int out_idx = ((b * Hn + h) * T + t) * D + d;
  q[out_idx] = packed[packed_base];
  k[out_idx] = packed[packed_base + Hn * D];
  v[out_idx] = packed[packed_base + 2 * Hn * D];
}
}

QKV attn_layout_transform_cuda_forward(const Tensor& packed_qkv, int B, int T, int num_heads, int head_dim) {
  assert_cuda_tensor(packed_qkv);
  Tensor q({B, num_heads, T, head_dim}, DeviceType::CUDA);
  Tensor k({B, num_heads, T, head_dim}, DeviceType::CUDA);
  Tensor v({B, num_heads, T, head_dim}, DeviceType::CUDA);
  int n = B * T * num_heads * head_dim;
  layout_kernel<<<(n + 255) / 256, 256>>>(packed_qkv.data(), q.data(), k.data(), v.data(), B, T, num_heads, head_dim);
  return QKV{std::move(q), std::move(k), std::move(v)};
}
