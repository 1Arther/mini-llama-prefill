#include "ops.h"
#include "cuda_utils.cuh"
#include "dtype_cuda.cuh"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace {

constexpr int kSoftmaxThreads = 256;
constexpr int kFusedThreads = 128;
constexpr int kFusedBlockN = 32;
constexpr int kLanesPerToken = 4;

void validate_decode_attention(
    const Tensor& q,
    const Tensor& k_cache,
    const Tensor& v_cache,
    const Tensor& out,
    int B,
    int cache_len,
    int max_seq_len,
    int QH,
    int KVH,
    int D) {
  assert_cuda_tensor(q);
  assert_cuda_tensor(k_cache);
  assert_cuda_tensor(v_cache);
  assert_cuda_tensor(out);
  if (B <= 0 || cache_len <= 0 || max_seq_len <= 0 || QH <= 0 || KVH <= 0 || D <= 0) {
    throw std::runtime_error("gqa_decode_attention: shape values must be positive");
  }
  if (cache_len > max_seq_len) {
    throw std::runtime_error("gqa_decode_attention: cache_len exceeds max_seq_len");
  }
  if (QH % KVH != 0) {
    throw std::runtime_error("gqa_decode_attention: q_heads must be divisible by kv_heads");
  }
  if (static_cast<long long>(q.numel()) != static_cast<long long>(B) * QH * D) {
    throw std::runtime_error("gqa_decode_attention: q numel mismatch");
  }
  const long long cache_numel = static_cast<long long>(B) * KVH * max_seq_len * D;
  if (static_cast<long long>(k_cache.numel()) != cache_numel ||
      static_cast<long long>(v_cache.numel()) != cache_numel) {
    throw std::runtime_error("gqa_decode_attention: cache numel mismatch");
  }
  if (static_cast<long long>(out.numel()) != static_cast<long long>(B) * QH * D) {
    throw std::runtime_error("gqa_decode_attention: out numel mismatch");
  }
  if (q.dtype() != k_cache.dtype() || q.dtype() != v_cache.dtype() ||
      q.dtype() != out.dtype()) {
    throw std::runtime_error("gqa_decode_attention: activation/cache/output dtypes must match");
  }
}

void validate_workspace(const Tensor& scores, const Tensor& probs, int B, int QH, int max_seq_len) {
  assert_cuda_tensor(scores);
  assert_cuda_tensor(probs);
  if (scores.dtype() != DType::Float32 || probs.dtype() != DType::Float32) {
    throw std::runtime_error("gqa_decode_attention: scores/probs must be float32");
  }
  const long long n = static_cast<long long>(B) * QH * max_seq_len;
  if (static_cast<long long>(scores.numel()) != n || static_cast<long long>(probs.numel()) != n) {
    throw std::runtime_error("gqa_decode_attention: workspace numel mismatch");
  }
}

bool should_log_decode_dispatch() {
  const char* value = std::getenv("MINI_LLAMA_LOG_DECODE_ATTENTION_DISPATCH");
  return value != nullptr && value[0] != '\0' && value[0] != '0';
}

void log_decode_dispatch(const char* name) {
  if (should_log_decode_dispatch()) {
    std::cerr << "decode attention dispatch: " << name << "\n";
  }
}

void log_decode_dispatch_split(int split_size, int num_splits) {
  if (should_log_decode_dispatch()) {
    std::cerr << "decode attention dispatch: split_kv split_size="
              << split_size << " num_splits=" << num_splits << "\n";
  }
}

template <typename TType>
__global__ void decode_qk_kernel(
    const TType* __restrict__ q,
    const TType* __restrict__ k_cache,
    float* __restrict__ scores,
    int B,
    int cache_len,
    int max_seq_len,
    int QH,
    int KVH,
    int D,
    float scale) {
  const long long total = static_cast<long long>(B) * QH * cache_len;
  const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }

  const int s = static_cast<int>(idx % cache_len);
  const int qh = static_cast<int>((idx / cache_len) % QH);
  const int b = static_cast<int>(idx / (static_cast<long long>(cache_len) * QH));
  const int group_size = QH / KVH;
  const int kvh = qh / group_size;

  const long long q_base = (static_cast<long long>(b) * QH + qh) * D;
  const long long k_base = ((static_cast<long long>(b) * KVH + kvh) * max_seq_len + s) * D;
  float dot = 0.0f;
  for (int d = 0; d < D; ++d) {
    dot += load_as_float(q, q_base + d) * load_as_float(k_cache, k_base + d);
  }
  scores[(static_cast<long long>(b) * QH + qh) * max_seq_len + s] = dot * scale;
}

__global__ void decode_softmax_kernel(
    const float* __restrict__ scores,
    float* __restrict__ probs,
    int B,
    int cache_len,
    int max_seq_len,
    int QH) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int rows = B * QH;
  if (row >= rows) {
    return;
  }

  __shared__ float smem[kSoftmaxThreads];
  const long long base = static_cast<long long>(row) * max_seq_len;
  float local_max = -CUDART_INF_F;
  for (int s = tid; s < cache_len; s += blockDim.x) {
    local_max = fmaxf(local_max, scores[base + s]);
  }
  smem[tid] = local_max;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      smem[tid] = fmaxf(smem[tid], smem[tid + stride]);
    }
    __syncthreads();
  }
  const float row_max = smem[0];

  float local_sum = 0.0f;
  for (int s = tid; s < cache_len; s += blockDim.x) {
    const float p = expf(scores[base + s] - row_max);
    probs[base + s] = p;
    local_sum += p;
  }
  smem[tid] = local_sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      smem[tid] += smem[tid + stride];
    }
    __syncthreads();
  }
  const float inv_sum = 1.0f / smem[0];
  for (int s = tid; s < cache_len; s += blockDim.x) {
    probs[base + s] *= inv_sum;
  }
}

template <typename TType>
__global__ void decode_pv_kernel(
    const float* __restrict__ probs,
    const TType* __restrict__ v_cache,
    TType* __restrict__ out,
    int B,
    int cache_len,
    int max_seq_len,
    int QH,
    int KVH,
    int D) {
  const long long total = static_cast<long long>(B) * QH * D;
  const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }

  const int d = static_cast<int>(idx % D);
  const int qh = static_cast<int>((idx / D) % QH);
  const int b = static_cast<int>(idx / (static_cast<long long>(D) * QH));
  const int group_size = QH / KVH;
  const int kvh = qh / group_size;
  const long long prob_base = (static_cast<long long>(b) * QH + qh) * max_seq_len;

  float acc = 0.0f;
  for (int s = 0; s < cache_len; ++s) {
    const long long v_idx = ((static_cast<long long>(b) * KVH + kvh) * max_seq_len + s) * D + d;
    acc += probs[prob_base + s] * load_as_float(v_cache, v_idx);
  }
  store_from_float(out, idx, acc);
}

template <typename TType>
__global__ void decode_fused_subgroup_kernel(
    const TType* __restrict__ q,
    const TType* __restrict__ k_cache,
    const TType* __restrict__ v_cache,
    TType* __restrict__ out,
    int B,
    int cache_len,
    int max_seq_len,
    int QH,
    int KVH,
    int D,
    float scale) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int qh = row % QH;
  const int b = row / QH;
  const int group_size = QH / KVH;
  const int kvh = qh / group_size;
  const int token_lane = tid % kLanesPerToken;
  const int tile_token = tid / kLanesPerToken;

  __shared__ float score_smem[kFusedBlockN];
  __shared__ float prob_smem[kFusedBlockN];
  __shared__ float m_smem;
  __shared__ float l_smem;
  __shared__ float alpha_smem;

  const long long q_base = (static_cast<long long>(b) * QH + qh) * D;
  float acc = 0.0f;
  float m = -CUDART_INF_F;
  float l = 0.0f;
  if (tid == 0) {
    m_smem = -CUDART_INF_F;
    l_smem = 0.0f;
    alpha_smem = 0.0f;
  }
  __syncthreads();

  for (int tile_start = 0; tile_start < cache_len; tile_start += kFusedBlockN) {
    const int s = tile_start + tile_token;
    float partial = 0.0f;
    if (tile_token < kFusedBlockN && s < cache_len) {
      const long long k_base = ((static_cast<long long>(b) * KVH + kvh) * max_seq_len + s) * D;
      for (int d = token_lane; d < D; d += kLanesPerToken) {
        partial += load_as_float(q, q_base + d) * load_as_float(k_cache, k_base + d);
      }
    }
    for (int offset = 2; offset > 0; offset >>= 1) {
      partial += __shfl_down_sync(0xffffffffu, partial, offset, kLanesPerToken);
    }
    if (token_lane == 0) {
      score_smem[tile_token] = (s < cache_len) ? partial * scale : -CUDART_INF_F;
    }
    __syncthreads();

    if (tid == 0) {
      float tile_max = -CUDART_INF_F;
      for (int j = 0; j < kFusedBlockN; ++j) {
        tile_max = fmaxf(tile_max, score_smem[j]);
      }
      const float m_old = m_smem;
      const float l_old = l_smem;
      const float m_new = fmaxf(m_old, tile_max);
      const float alpha = (m_old == -CUDART_INF_F) ? 0.0f : expf(m_old - m_new);
      float tile_sum = 0.0f;
      for (int j = 0; j < kFusedBlockN; ++j) {
        float p = 0.0f;
        if (score_smem[j] != -CUDART_INF_F) {
          p = expf(score_smem[j] - m_new);
        }
        prob_smem[j] = p;
        tile_sum += p;
      }
      m_smem = m_new;
      l_smem = alpha * l_old + tile_sum;
      alpha_smem = alpha;
    }
    __syncthreads();

    if (tid < D) {
      float next = acc * alpha_smem;
      for (int j = 0; j < kFusedBlockN; ++j) {
        const int key = tile_start + j;
        if (key < cache_len) {
          const long long v_idx = ((static_cast<long long>(b) * KVH + kvh) * max_seq_len + key) * D + tid;
          next += prob_smem[j] * load_as_float(v_cache, v_idx);
        }
      }
      acc = next;
    }
    __syncthreads();
    m = m_smem;
    l = l_smem;
  }

  if (tid < D) {
    const float inv_l = l > 0.0f ? 1.0f / l : 0.0f;
    store_from_float(
        out, (static_cast<long long>(b) * QH + qh) * D + tid, acc * inv_l);
  }
}



template <typename TType>
__global__ void decode_split_kv_partial_kernel(
    const TType* __restrict__ q,
    const TType* __restrict__ k_cache,
    const TType* __restrict__ v_cache,
    float* __restrict__ partial_max,
    float* __restrict__ partial_sum,
    float* __restrict__ partial_acc,
    int B,
    int cache_len,
    int max_seq_len,
    int QH,
    int KVH,
    int D,
    int split_size,
    int max_num_splits,
    float scale) {
  const int split_id = blockIdx.x;
  const int qh = blockIdx.y;
  const int b = blockIdx.z;
  const int tid = threadIdx.x;
  const int token_lane = tid % kLanesPerToken;
  const int tile_token = tid / kLanesPerToken;

  const int split_start = split_id * split_size;
  const int split_end = min(split_start + split_size, cache_len);
  const int group_size = QH / KVH;
  const int kvh = qh / group_size;
  const long long q_base = (static_cast<long long>(b) * QH + qh) * D;
  const long long partial_base = (static_cast<long long>(b) * QH + qh) * max_num_splits + split_id;
  const long long acc_base = partial_base * D;

  __shared__ float score_smem[kFusedBlockN];
  __shared__ float prob_smem[kFusedBlockN];
  __shared__ float m_smem;
  __shared__ float l_smem;
  __shared__ float alpha_smem;

  float acc = 0.0f;
  if (tid == 0) {
    m_smem = -CUDART_INF_F;
    l_smem = 0.0f;
    alpha_smem = 0.0f;
  }
  __syncthreads();

  for (int tile_start = split_start; tile_start < split_end; tile_start += kFusedBlockN) {
    const int s = tile_start + tile_token;
    float partial = 0.0f;
    if (tile_token < kFusedBlockN && s < split_end) {
      const long long k_base = ((static_cast<long long>(b) * KVH + kvh) * max_seq_len + s) * D;
      for (int d = token_lane; d < D; d += kLanesPerToken) {
        partial += load_as_float(q, q_base + d) * load_as_float(k_cache, k_base + d);
      }
    }
    for (int offset = 2; offset > 0; offset >>= 1) {
      partial += __shfl_down_sync(0xffffffffu, partial, offset, kLanesPerToken);
    }
    if (token_lane == 0) {
      score_smem[tile_token] = (s < split_end) ? partial * scale : -CUDART_INF_F;
    }
    __syncthreads();

    if (tid == 0) {
      float tile_max = -CUDART_INF_F;
      for (int j = 0; j < kFusedBlockN; ++j) {
        tile_max = fmaxf(tile_max, score_smem[j]);
      }
      const float m_old = m_smem;
      const float l_old = l_smem;
      const float m_new = fmaxf(m_old, tile_max);
      const float alpha = (m_old == -CUDART_INF_F) ? 0.0f : expf(m_old - m_new);
      float tile_sum = 0.0f;
      for (int j = 0; j < kFusedBlockN; ++j) {
        float p = 0.0f;
        if (score_smem[j] != -CUDART_INF_F) {
          p = expf(score_smem[j] - m_new);
        }
        prob_smem[j] = p;
        tile_sum += p;
      }
      m_smem = m_new;
      l_smem = alpha * l_old + tile_sum;
      alpha_smem = alpha;
    }
    __syncthreads();

    if (tid < D) {
      float next = acc * alpha_smem;
      for (int j = 0; j < kFusedBlockN; ++j) {
        const int key = tile_start + j;
        if (key < split_end) {
          const long long v_idx = ((static_cast<long long>(b) * KVH + kvh) * max_seq_len + key) * D + tid;
          next += prob_smem[j] * load_as_float(v_cache, v_idx);
        }
      }
      acc = next;
    }
    __syncthreads();
  }

  if (tid == 0) {
    partial_max[partial_base] = m_smem;
    partial_sum[partial_base] = l_smem;
  }
  if (tid < D) {
    partial_acc[acc_base + tid] = acc;
  }
}

template <typename TType>
__global__ void decode_split_kv_merge_kernel(
    const float* __restrict__ partial_max,
    const float* __restrict__ partial_sum,
    const float* __restrict__ partial_acc,
    TType* __restrict__ out,
    int B,
    int QH,
    int D,
    int num_splits,
    int max_num_splits) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  if (row >= B * QH) {
    return;
  }

  __shared__ float reduce_smem[kFusedThreads];
  __shared__ float global_max_smem;
  __shared__ float global_sum_smem;

  const long long split_base = static_cast<long long>(row) * max_num_splits;
  float local_max = -CUDART_INF_F;
  for (int split = tid; split < num_splits; split += blockDim.x) {
    local_max = fmaxf(local_max, partial_max[split_base + split]);
  }
  reduce_smem[tid] = local_max;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      reduce_smem[tid] = fmaxf(reduce_smem[tid], reduce_smem[tid + stride]);
    }
    __syncthreads();
  }
  if (tid == 0) {
    global_max_smem = reduce_smem[0];
  }
  __syncthreads();

  float local_sum = 0.0f;
  for (int split = tid; split < num_splits; split += blockDim.x) {
    local_sum += expf(partial_max[split_base + split] - global_max_smem) *
                 partial_sum[split_base + split];
  }
  reduce_smem[tid] = local_sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      reduce_smem[tid] += reduce_smem[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    global_sum_smem = reduce_smem[0];
  }
  __syncthreads();

  if (tid < D) {
    float acc = 0.0f;
    for (int split = 0; split < num_splits; ++split) {
      const float weight = expf(partial_max[split_base + split] - global_max_smem);
      const long long acc_idx = (split_base + split) * D + tid;
      acc += weight * partial_acc[acc_idx];
    }
    const float inv_sum = global_sum_smem > 0.0f ? 1.0f / global_sum_smem : 0.0f;
    store_from_float(out, static_cast<long long>(row) * D + tid, acc * inv_sum);
  }
}

void validate_split_workspace(
    const Tensor& partial_max,
    const Tensor& partial_sum,
    const Tensor& partial_acc,
    int B,
    int QH,
    int D,
    int num_splits,
    int* max_num_splits_out) {
  assert_cuda_tensor(partial_max);
  assert_cuda_tensor(partial_sum);
  assert_cuda_tensor(partial_acc);
  if (partial_max.dtype() != DType::Float32 || partial_sum.dtype() != DType::Float32 ||
      partial_acc.dtype() != DType::Float32) {
    throw std::runtime_error("split-kv decode attention workspace must be float32");
  }
  const long long rows = static_cast<long long>(B) * QH;
  if (partial_max.numel() == 0 || partial_sum.numel() == 0 || partial_acc.numel() == 0) {
    throw std::runtime_error("split-kv decode attention: empty workspace");
  }
  if (static_cast<long long>(partial_max.numel()) != static_cast<long long>(partial_sum.numel())) {
    throw std::runtime_error("split-kv decode attention: partial max/sum size mismatch");
  }
  if (static_cast<long long>(partial_max.numel()) % rows != 0) {
    throw std::runtime_error("split-kv decode attention: partial workspace rows mismatch");
  }
  const int max_num_splits = static_cast<int>(static_cast<long long>(partial_max.numel()) / rows);
  if (num_splits > max_num_splits) {
    throw std::runtime_error("split-kv decode attention: num_splits exceeds workspace capacity");
  }
  const long long acc_numel = rows * max_num_splits * D;
  if (static_cast<long long>(partial_acc.numel()) != acc_numel) {
    throw std::runtime_error("split-kv decode attention: partial_acc size mismatch");
  }
  *max_num_splits_out = max_num_splits;
}

int ceil_div_int(int a, int b) {
  return (a + b - 1) / b;
}

bool supports_split_kv(int D) {
  return D == 64 || D == 128;
}

int default_split_size_for(int D, int cache_len, int QH, int B) {
  if (D == 64) {
    if (B > 1) {
      if (cache_len >= 16384) {
        return 512;
      }
      if (cache_len >= 8192) {
        return 256;
      }
    }
    return cache_len >= 16384 ? 256 : 128;
  }
  if (QH >= 32) {
    if (cache_len >= 16384) {
      return 1024;
    }
    if (cache_len >= 8192) {
      return 512;
    }
    if (cache_len >= 4096) {
      return 256;
    }
    return 128;
  }
  return cache_len >= 16384 ? 256 : 128;
}

bool supports_fused_subgroup(int D) {
  return D == 64 || D == 128;
}

}  // namespace

void gqa_decode_attention_three_stage_cuda_forward_out(
    const Tensor& q,
    const Tensor& k_cache,
    const Tensor& v_cache,
    Tensor& scores,
    Tensor& probs,
    Tensor& out,
    int B,
    int cache_len,
    int max_seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim) {
  validate_decode_attention(q, k_cache, v_cache, out, B, cache_len, max_seq_len, num_q_heads, num_kv_heads, head_dim);
  validate_workspace(scores, probs, B, num_q_heads, max_seq_len);
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

  const long long score_total = static_cast<long long>(B) * num_q_heads * cache_len;
  if (q.dtype() == DType::Float32) {
    decode_qk_kernel<float><<<static_cast<int>((score_total + 255) / 256), 256>>>(
        q.data(), k_cache.data(), scores.data(), B, cache_len, max_seq_len,
        num_q_heads, num_kv_heads, head_dim, scale);
  } else {
    decode_qk_kernel<__nv_bfloat16><<<static_cast<int>((score_total + 255) / 256), 256>>>(
        static_cast<const __nv_bfloat16*>(q.raw_data()),
        static_cast<const __nv_bfloat16*>(k_cache.raw_data()), scores.data(),
        B, cache_len, max_seq_len, num_q_heads, num_kv_heads, head_dim, scale);
  }
  CHECK_CUDA(cudaGetLastError());

  decode_softmax_kernel<<<B * num_q_heads, kSoftmaxThreads>>>(
      scores.data(), probs.data(), B, cache_len, max_seq_len, num_q_heads);
  CHECK_CUDA(cudaGetLastError());

  const long long out_total = static_cast<long long>(B) * num_q_heads * head_dim;
  if (q.dtype() == DType::Float32) {
    decode_pv_kernel<float><<<static_cast<int>((out_total + 255) / 256), 256>>>(
        probs.data(), v_cache.data(), out.data(), B, cache_len, max_seq_len,
        num_q_heads, num_kv_heads, head_dim);
  } else {
    decode_pv_kernel<__nv_bfloat16><<<static_cast<int>((out_total + 255) / 256), 256>>>(
        probs.data(), static_cast<const __nv_bfloat16*>(v_cache.raw_data()),
        static_cast<__nv_bfloat16*>(out.raw_data()), B, cache_len, max_seq_len,
        num_q_heads, num_kv_heads, head_dim);
  }
  CHECK_CUDA(cudaGetLastError());
}

void gqa_decode_attention_fused_subgroup_cuda_forward_out(
    const Tensor& q,
    const Tensor& k_cache,
    const Tensor& v_cache,
    Tensor& out,
    int B,
    int cache_len,
    int max_seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim) {
  validate_decode_attention(q, k_cache, v_cache, out, B, cache_len, max_seq_len, num_q_heads, num_kv_heads, head_dim);
  if (!supports_fused_subgroup(head_dim)) {
    throw std::runtime_error("fused subgroup decode attention supports D=64 or D=128");
  }
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  if (q.dtype() == DType::Float32) {
    decode_fused_subgroup_kernel<float><<<B * num_q_heads, kFusedThreads>>>(
        q.data(), k_cache.data(), v_cache.data(), out.data(), B, cache_len,
        max_seq_len, num_q_heads, num_kv_heads, head_dim, scale);
  } else {
    decode_fused_subgroup_kernel<__nv_bfloat16><<<B * num_q_heads, kFusedThreads>>>(
        static_cast<const __nv_bfloat16*>(q.raw_data()),
        static_cast<const __nv_bfloat16*>(k_cache.raw_data()),
        static_cast<const __nv_bfloat16*>(v_cache.raw_data()),
        static_cast<__nv_bfloat16*>(out.raw_data()), B, cache_len, max_seq_len,
        num_q_heads, num_kv_heads, head_dim, scale);
  }
  CHECK_CUDA(cudaGetLastError());
}

void gqa_decode_attention_split_kv_cuda_forward_out(
    const Tensor& q,
    const Tensor& k_cache,
    const Tensor& v_cache,
    Tensor& partial_max,
    Tensor& partial_sum,
    Tensor& partial_acc,
    Tensor& out,
    int B,
    int cache_len,
    int max_seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int split_size) {
  validate_decode_attention(q, k_cache, v_cache, out, B, cache_len, max_seq_len,
                            num_q_heads, num_kv_heads, head_dim);
  if (!supports_split_kv(head_dim)) {
    throw std::runtime_error("split-kv decode attention supports D=64 or D=128");
  }
  if (split_size <= 0) {
    throw std::runtime_error("split-kv decode attention: split_size must be positive");
  }
  const int num_splits = ceil_div_int(cache_len, split_size);
  int max_num_splits = 0;
  validate_split_workspace(
      partial_max, partial_sum, partial_acc,
      B, num_q_heads, head_dim, num_splits, &max_num_splits);

  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  dim3 partial_grid(num_splits, num_q_heads, B);
  if (q.dtype() == DType::Float32) {
    decode_split_kv_partial_kernel<float><<<partial_grid, kFusedThreads>>>(
        q.data(), k_cache.data(), v_cache.data(),
        partial_max.data(), partial_sum.data(), partial_acc.data(),
        B, cache_len, max_seq_len, num_q_heads, num_kv_heads, head_dim,
        split_size, max_num_splits, scale);
  } else {
    decode_split_kv_partial_kernel<__nv_bfloat16><<<partial_grid, kFusedThreads>>>(
        static_cast<const __nv_bfloat16*>(q.raw_data()),
        static_cast<const __nv_bfloat16*>(k_cache.raw_data()),
        static_cast<const __nv_bfloat16*>(v_cache.raw_data()),
        partial_max.data(), partial_sum.data(), partial_acc.data(),
        B, cache_len, max_seq_len, num_q_heads, num_kv_heads, head_dim,
        split_size, max_num_splits, scale);
  }
  CHECK_CUDA(cudaGetLastError());

  if (q.dtype() == DType::Float32) {
    decode_split_kv_merge_kernel<float><<<B * num_q_heads, kFusedThreads>>>(
        partial_max.data(), partial_sum.data(), partial_acc.data(), out.data(),
        B, num_q_heads, head_dim, num_splits, max_num_splits);
  } else {
    decode_split_kv_merge_kernel<__nv_bfloat16><<<B * num_q_heads, kFusedThreads>>>(
        partial_max.data(), partial_sum.data(), partial_acc.data(),
        static_cast<__nv_bfloat16*>(out.raw_data()), B, num_q_heads, head_dim,
        num_splits, max_num_splits);
  }
  CHECK_CUDA(cudaGetLastError());
}

void gqa_decode_attention_dispatch_cuda_forward_out(
    const Tensor& q,
    const Tensor& k_cache,
    const Tensor& v_cache,
    DecodeAttentionWorkspaceView workspace,
    Tensor& out,
    int B,
    int cache_len,
    int max_seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim) {
  if (supports_fused_subgroup(head_dim) && cache_len <= 128) {
    log_decode_dispatch("fused_subgroup");
    gqa_decode_attention_fused_subgroup_cuda_forward_out(
        q, k_cache, v_cache, out, B, cache_len, max_seq_len,
        num_q_heads, num_kv_heads, head_dim);
    return;
  }

  const int split_size = default_split_size_for(head_dim, cache_len, num_q_heads, B);
  const int num_splits = split_size > 0 ? ceil_div_int(cache_len, split_size) : 0;
  if (supports_split_kv(head_dim) && cache_len >= 256 && num_splits > 1) {
    log_decode_dispatch_split(split_size, num_splits);
    gqa_decode_attention_split_kv_cuda_forward_out(
        q, k_cache, v_cache,
        workspace.partial_max, workspace.partial_sum, workspace.partial_acc,
        out, B, cache_len, max_seq_len, num_q_heads, num_kv_heads,
        head_dim, split_size);
    return;
  }

  log_decode_dispatch("three_stage");
  gqa_decode_attention_three_stage_cuda_forward_out(
      q, k_cache, v_cache, workspace.scores, workspace.probs, out,
      B, cache_len, max_seq_len, num_q_heads, num_kv_heads, head_dim);
}

Tensor gqa_decode_attention_cuda_forward(
    const Tensor& q,
    const Tensor& k_cache,
    const Tensor& v_cache,
    DecodeAttentionWorkspaceView workspace,
    int B,
    int cache_len,
    int max_seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim) {
  Tensor out({B, num_q_heads * head_dim}, DeviceType::CUDA, q.dtype());
  gqa_decode_attention_dispatch_cuda_forward_out(
      q, k_cache, v_cache, workspace, out,
      B, cache_len, max_seq_len, num_q_heads, num_kv_heads, head_dim);
  return out;
}
