#include "ops.h"
#include "cuda_utils.cuh"
#include <cuda_bf16.h>

#include <stdexcept>
#include <utility>

namespace {

template <typename TType>
__global__ void layout_q_kernel(
    const TType* __restrict__ packed,
    TType* __restrict__ q,
    int B,
    int T,
    int QH,
    int KVH,
    int D) {
  const long long total = static_cast<long long>(B) * QH * T * D;
  const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }

  const int d = static_cast<int>(idx % D);
  const int t = static_cast<int>((idx / D) % T);
  const int qh = static_cast<int>((idx / (static_cast<long long>(D) * T)) % QH);
  const int b = static_cast<int>(idx / (static_cast<long long>(D) * T * QH));

  const int q_width = QH * D;
  const int kv_width = KVH * D;
  const int qkv_width = q_width + 2 * kv_width;
  const long long packed_idx =
      (static_cast<long long>(b) * T + t) * qkv_width + qh * D + d;

  q[idx] = packed[packed_idx];
}

template <typename TType>
__global__ void layout_kv_kernel(
    const TType* __restrict__ packed,
    TType* __restrict__ k,
    TType* __restrict__ v,
    int B,
    int T,
    int QH,
    int KVH,
    int D) {
  const long long total = static_cast<long long>(B) * KVH * T * D;
  const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }

  const int d = static_cast<int>(idx % D);
  const int t = static_cast<int>((idx / D) % T);
  const int kvh = static_cast<int>((idx / (static_cast<long long>(D) * T)) % KVH);
  const int b = static_cast<int>(idx / (static_cast<long long>(D) * T * KVH));

  const int q_width = QH * D;
  const int kv_width = KVH * D;
  const int qkv_width = q_width + 2 * kv_width;
  const long long row_base = (static_cast<long long>(b) * T + t) * qkv_width;

  k[idx] = packed[row_base + q_width + kvh * D + d];
  v[idx] = packed[row_base + q_width + kv_width + kvh * D + d];
}

void validate_layout_inputs(
    const Tensor& packed_qkv,
    int B,
    int T,
    int QH,
    int KVH,
    int D) {
  assert_cuda_tensor(packed_qkv);
  if (B <= 0 || T <= 0 || QH <= 0 || KVH <= 0 || D <= 0) {
    throw std::runtime_error("attn_layout_transform: shape values must be positive");
  }
  if (QH % KVH != 0) {
    throw std::runtime_error("attn_layout_transform: num_q_heads must be divisible by num_kv_heads");
  }

  const long long qkv_width = static_cast<long long>(QH) * D +
      2LL * static_cast<long long>(KVH) * D;
  const long long expected = static_cast<long long>(B) * T * qkv_width;
  if (static_cast<long long>(packed_qkv.numel()) != expected) {
    throw std::runtime_error("attn_layout_transform: packed_qkv numel mismatch");
  }
}

}  // namespace

QKV attn_layout_transform_cuda_forward(
    const Tensor& packed_qkv,
    int B,
    int T,
    int num_q_heads,
    int num_kv_heads,
    int head_dim) {
  validate_layout_inputs(packed_qkv, B, T, num_q_heads, num_kv_heads, head_dim);

  const DType dtype = packed_qkv.dtype();
  Tensor q({B, num_q_heads, T, head_dim}, DeviceType::CUDA, dtype);
  Tensor k({B, num_kv_heads, T, head_dim}, DeviceType::CUDA, dtype);
  Tensor v({B, num_kv_heads, T, head_dim}, DeviceType::CUDA, dtype);

  constexpr int threads = 256;
  const long long q_total = static_cast<long long>(B) * num_q_heads * T * head_dim;
  const long long kv_total = static_cast<long long>(B) * num_kv_heads * T * head_dim;

  if (dtype == DType::Float32) {
    layout_q_kernel<float><<<static_cast<int>((q_total + threads - 1) / threads), threads>>>(
        packed_qkv.data(), q.data(), B, T, num_q_heads, num_kv_heads, head_dim);
  } else {
    layout_q_kernel<__nv_bfloat16><<<static_cast<int>((q_total + threads - 1) / threads), threads>>>(
        static_cast<const __nv_bfloat16*>(packed_qkv.raw_data()),
        static_cast<__nv_bfloat16*>(q.raw_data()),
        B, T, num_q_heads, num_kv_heads, head_dim);
  }
  CHECK_CUDA(cudaGetLastError());

  if (dtype == DType::Float32) {
    layout_kv_kernel<float><<<static_cast<int>((kv_total + threads - 1) / threads), threads>>>(
        packed_qkv.data(), k.data(), v.data(),
        B, T, num_q_heads, num_kv_heads, head_dim);
  } else {
    layout_kv_kernel<__nv_bfloat16><<<static_cast<int>((kv_total + threads - 1) / threads), threads>>>(
        static_cast<const __nv_bfloat16*>(packed_qkv.raw_data()),
        static_cast<__nv_bfloat16*>(k.raw_data()),
        static_cast<__nv_bfloat16*>(v.raw_data()),
        B, T, num_q_heads, num_kv_heads, head_dim);
  }
  CHECK_CUDA(cudaGetLastError());

  return QKV{std::move(q), std::move(k), std::move(v)};
}
