#include "ops.h"
#include "cuda_utils.cuh"

#include <cuda_runtime.h>

#include <stdexcept>

namespace {

__global__ void kv_cache_write_kernel(
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    int B,
    int T,
    int KVH,
    int D,
    int max_seq_len,
    int position_offset) {
  const long long total = static_cast<long long>(B) * KVH * T * D;
  const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }

  const int d = static_cast<int>(idx % D);
  const int t = static_cast<int>((idx / D) % T);
  const int kvh = static_cast<int>((idx / (static_cast<long long>(D) * T)) % KVH);
  const int b = static_cast<int>(idx / (static_cast<long long>(D) * T * KVH));

  const long long cache_idx =
      ((static_cast<long long>(b) * KVH + kvh) * max_seq_len +
       (position_offset + t)) * D + d;

  k_cache[cache_idx] = k[idx];
  v_cache[cache_idx] = v[idx];
}

void validate_cache_write(
    const Tensor& k,
    const Tensor& v,
    const Tensor& k_cache,
    const Tensor& v_cache,
    int B,
    int T,
    int KVH,
    int D,
    int max_seq_len,
    int position_offset) {
  assert_cuda_tensor(k);
  assert_cuda_tensor(v);
  assert_cuda_tensor(k_cache);
  assert_cuda_tensor(v_cache);

  if (B <= 0 || T <= 0 || KVH <= 0 || D <= 0 || max_seq_len <= 0) {
    throw std::runtime_error("kv_cache_write_prefill_cuda: shape values must be positive");
  }
  if (position_offset < 0 || position_offset + T > max_seq_len) {
    throw std::runtime_error("kv_cache_write_prefill_cuda: position range exceeds cache capacity");
  }

  const long long kv_numel = static_cast<long long>(B) * KVH * T * D;
  const long long cache_numel = static_cast<long long>(B) * KVH * max_seq_len * D;
  if (static_cast<long long>(k.numel()) != kv_numel ||
      static_cast<long long>(v.numel()) != kv_numel) {
    throw std::runtime_error("kv_cache_write_prefill_cuda: K/V input numel mismatch");
  }
  if (static_cast<long long>(k_cache.numel()) != cache_numel ||
      static_cast<long long>(v_cache.numel()) != cache_numel) {
    throw std::runtime_error("kv_cache_write_prefill_cuda: cache numel mismatch");
  }
}

}  // namespace

void kv_cache_write_prefill_cuda(
    const Tensor& k,
    const Tensor& v,
    Tensor& k_cache,
    Tensor& v_cache,
    int B,
    int T,
    int num_kv_heads,
    int head_dim,
    int max_seq_len,
    int position_offset) {
  validate_cache_write(
      k, v, k_cache, v_cache,
      B, T, num_kv_heads, head_dim, max_seq_len, position_offset);

  constexpr int threads = 256;
  const long long total = static_cast<long long>(B) * num_kv_heads * T * head_dim;
  const int blocks = static_cast<int>((total + threads - 1) / threads);
  kv_cache_write_kernel<<<blocks, threads>>>(
      k.data(),
      v.data(),
      k_cache.data(),
      v_cache.data(),
      B,
      T,
      num_kv_heads,
      head_dim,
      max_seq_len,
      position_offset);
  CHECK_CUDA(cudaGetLastError());
}
