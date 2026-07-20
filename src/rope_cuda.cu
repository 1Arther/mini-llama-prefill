#include "ops.h"
#include "cuda_utils.cuh"
#include "dtype_cuda.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>

namespace {

/**
 * @brief 将一个二维 pair 按 RoPE 公式旋转。
 *
 * 输入 pair：
 *
 * (x0, x1)
 *
 * 输出 pair：
 *
 * (x0 * cos - x1 * sin,
 *  x0 * sin + x1 * cos)
 *
 * cos / sin 都来自预构建 cache，kernel 内不做幂函数或三角函数计算。
 */
__device__ __forceinline__ float2 rotate_pair(
    float2 x,
    float c,
    float s) {

  return make_float2(
      x.x * c - x.y * s,
      x.x * s + x.y * c);
}

/**
 * @brief float2 快路径：Q/K 使用同一个 fused kernel。
 *
 * 当前项目的 Q/K 布局固定为 BHSD：
 *
 * q/k[b, h, t, d]
 *   -> ((b * heads + h) * T + t) * head_dim + d
 *
 * 每个 work_id 对应一个 RoPE pair。
 *
 * work_id 拆解方式：
 *
 * pair = local % rotary_pairs
 * t    = (local / rotary_pairs) % T
 * h    = (local / (rotary_pairs * T)) % heads
 * b    = local / (rotary_pairs * T * heads)
 *
 * 前 total_q 个 work_id 处理 Q，后 total_k 个 work_id 处理 K。
 * 这样 Q 和 K 共用同一段旋转逻辑，也方便后续 GQA：
 * Q 使用 num_q_heads，K 使用 num_kv_heads。
 */
__global__ void rope_qk_fused_float2_kernel(
    float* q,                 // Q，layout: [B, QH, T, D]
    float* k,                 // K，layout: [B, KVH, T, D]
    const float* cos_cache,   // [max_seq_len, rotary_pairs]
    const float* sin_cache,   // [max_seq_len, rotary_pairs]
    int B,                    // batch size
    int T,                    // 当前序列长度
    int num_q_heads,          // Q 的 head 数
    int num_kv_heads,         // K 的 head 数
    int head_dim,             // 每个 head 的维度 D
    int rotary_pairs,         // 实际参与旋转的二维 pair 数
    int position_offset,      // decode 时的位置偏移
    long long total_q,        // Q 需要处理的 pair 总数
    long long total_work){     // Q + K 需要处理的 pair 总数

  const long long work_id =
      static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;

  if (work_id >= total_work) {
    return;
  }

  const bool is_q = work_id < total_q;
  const long long local = is_q ? work_id : work_id - total_q;
  const int heads = is_q ? num_q_heads : num_kv_heads;

  const int pair = static_cast<int>(local % rotary_pairs);
  const int t = static_cast<int>((local / rotary_pairs) % T);
  const int h = static_cast<int>((local / (rotary_pairs * T)) % heads);
  const int b = static_cast<int>(local / (static_cast<long long>(rotary_pairs) * T * heads));

  /**
   * cache shape:
   *
   * [max_seq_len, rotary_dim / 2]
   *
   * position_offset 当前 prefill 为 0。
   * 后续 decode 时，如果本次 token 的真实位置从 past_len 开始，
   * 就可以把 position_offset 设为 past_len，复用同一 kernel。
   */
  const int cache_idx =
      (position_offset + t) * rotary_pairs + pair;

  const float c = cos_cache[cache_idx];
  const float s = sin_cache[cache_idx];

  /**
   * BHSD scalar 地址。
   *
   * 这里只旋转 [0, rotary_dim) 的维度，
   * 因为 work_id 只覆盖 rotary_pairs。
   * [rotary_dim, head_dim) 保持原值不变。
   */
  const int base =
      ((b * heads + h) * T + t) * head_dim + 2 * pair;

  float* tensor = is_q ? q : k;
  float2* pair_ptr = reinterpret_cast<float2*>(tensor + base);

  const float2 x = *pair_ptr;
  *pair_ptr = rotate_pair(x, c, s);
}

/**
 * @brief scalar fallback。
 *
 * 当 Q/K 指针不满足 float2 的 8 字节对齐要求时，
 * 使用两个 float 读写同一个 RoPE pair。
 *
 * fallback 仍然是 fused Q/K，仍然读取同一份 cache，
 * 只是不用向量化 load/store。
 */
template <typename TType>
__global__ void rope_qk_fused_scalar_kernel(
    TType* q,
    TType* k,
    const float* cos_cache,
    const float* sin_cache,
    int B,
    int T,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int rotary_pairs,
    int position_offset,
    long long total_q,
    long long total_work) {

  const long long work_id =
      static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;

  if (work_id >= total_work) {
    return;
  }

  const bool is_q = work_id < total_q;
  const long long local = is_q ? work_id : work_id - total_q;
  const int heads = is_q ? num_q_heads : num_kv_heads;

  const int pair = static_cast<int>(local % rotary_pairs);
  const int t = static_cast<int>((local / rotary_pairs) % T);
  const int h = static_cast<int>((local / (rotary_pairs * T)) % heads);
  const int b = static_cast<int>(local / (static_cast<long long>(rotary_pairs) * T * heads));

  const int cache_idx =
      (position_offset + t) * rotary_pairs + pair;

  const float c = cos_cache[cache_idx];
  const float s = sin_cache[cache_idx];

  const int base =
      ((b * heads + h) * T + t) * head_dim + 2 * pair;

  TType* tensor = is_q ? q : k;

  const float x0 = load_as_float(tensor, base);
  const float x1 = load_as_float(tensor, base + 1);

  store_from_float(tensor, base, x0 * c - x1 * s);
  store_from_float(tensor, base + 1, x0 * s + x1 * c);
}


/**
 * @brief Hugging Face LLaMA half-split RoPE。
 *
 * LLaMA 的 rotate_half 不是相邻维度配对，而是：
 *
 *   first  = x[..., 0 : rotary_dim / 2]
 *   second = x[..., rotary_dim / 2 : rotary_dim]
 *   out_first  = first  * cos - second * sin
 *   out_second = second * cos + first  * sin
 *
 * 因此这里不能复用 adjacent-pair 的 float2 地址假设。
 * 每个线程处理一个 half-split pair，并且同一个 kernel fused 处理 Q/K。
 */
template <typename TType>
__global__ void rope_qk_llama_half_split_kernel(
    TType* q,
    TType* k,
    const float* cos_cache,
    const float* sin_cache,
    int B,
    int T,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int rotary_pairs,
    int position_offset,
    long long total_q,
    long long total_work) {

  const long long work_id =
      static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;

  if (work_id >= total_work) {
    return;
  }

  const bool is_q = work_id < total_q;
  const long long local = is_q ? work_id : work_id - total_q;
  const int heads = is_q ? num_q_heads : num_kv_heads;

  const int pair = static_cast<int>(local % rotary_pairs);
  const int t = static_cast<int>((local / rotary_pairs) % T);
  const int h = static_cast<int>((local / (rotary_pairs * T)) % heads);
  const int b = static_cast<int>(local / (static_cast<long long>(rotary_pairs) *
                                          T * heads));

  const int cache_idx =
      (position_offset + t) * rotary_pairs + pair;
  const float c = cos_cache[cache_idx];
  const float s = sin_cache[cache_idx];

  TType* tensor = is_q ? q : k;
  const int base = ((b * heads + h) * T + t) * head_dim;

  const int first_idx = base + pair;
  const int second_idx = base + pair + rotary_pairs;

  const float first = load_as_float(tensor, first_idx);
  const float second = load_as_float(tensor, second_idx);

  store_from_float(tensor, first_idx, first * c - second * s);
  store_from_float(tensor, second_idx, second * c + first * s);
}

bool is_aligned_for_float2(const float* ptr) {
  return reinterpret_cast<std::uintptr_t>(ptr) % alignof(float2) == 0;
}

}  // namespace

/**
 * @brief 使用预构建 cache，原地对 BHSD Q/K 应用 RoPE。
 *
 * 当前 MHA 调用方式：
 *
 * num_q_heads = num_kv_heads = num_heads
 * rotary_dim = head_dim
 * position_offset = 0
 *
 * 接口已经把 Q head 和 KV head 拆开，
 * 但这里只负责 RoPE，不改变 attention/layout 的 MHA 行为。
 */
void rope_qk_cuda_inplace(
    Tensor& q,
    Tensor& k,
    const Tensor& cos_cache,
    const Tensor& sin_cache,
    int B,
    int T,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int rotary_dim,
    int position_offset,
    RopeStyle rope_style) {

  assert_cuda_tensor(q);
  assert_cuda_tensor(k);
  assert_cuda_tensor(cos_cache);
  assert_cuda_tensor(sin_cache);

  if (q.dtype() != k.dtype()) {
    throw std::runtime_error("RoPE Q/K dtypes must match");
  }
  if (cos_cache.dtype() != DType::Float32 || sin_cache.dtype() != DType::Float32) {
    throw std::runtime_error("RoPE cos/sin cache must remain float32");
  }

  if (head_dim % 2 != 0 || rotary_dim % 2 != 0) {
    throw std::runtime_error(
        "head_dim and rotary_dim must be even for RoPE");
  }

  if (rotary_dim <= 0 || rotary_dim > head_dim) {
    throw std::runtime_error(
        "rotary_dim must be in (0, head_dim]");
  }

  if (position_offset < 0) {
    throw std::runtime_error(
        "position_offset must be non-negative");
  }

  if (cos_cache.shape().size() != 2 ||
      sin_cache.shape().size() != 2) {
    throw std::runtime_error(
        "RoPE cache must be 2D [max_seq_len, rotary_dim / 2]");
  }

  const int rotary_pairs = rotary_dim / 2;

  if (cos_cache.shape()[1] != rotary_pairs ||
      sin_cache.shape()[1] != rotary_pairs) {
    throw std::runtime_error(
        "RoPE cache second dim must equal rotary_dim / 2");
  }

  if (cos_cache.shape()[0] != sin_cache.shape()[0]) {
    throw std::runtime_error(
        "cos_cache and sin_cache must have same max_seq_len");
  }

  if (position_offset + T > cos_cache.shape()[0]) {
    throw std::runtime_error(
        "RoPE cache does not cover requested positions");
  }

  const long long total_q =
      static_cast<long long>(B) * num_q_heads * T * rotary_pairs;
  const long long total_k =
      static_cast<long long>(B) * num_kv_heads * T * rotary_pairs;
  const long long total_work = total_q + total_k;

  if (total_work == 0) {
    return;
  }

  const int threads = 256;
  const int blocks = static_cast<int>((total_work + threads - 1) / threads);

  /**
   * cudaMalloc 返回的 Tensor data 通常满足 float2 对齐。
   * 这里仍然显式检查，保证未来如果 Tensor 引入 view/slice，
   * 不满足 8 字节对齐时可以自动切到 scalar fallback。
   */
  if (rope_style == RopeStyle::LlamaHalfSplit) {
    if (q.dtype() == DType::Float32) {
      rope_qk_llama_half_split_kernel<float><<<blocks, threads>>>(
          q.data(), k.data(), cos_cache.data(), sin_cache.data(), B, T,
          num_q_heads, num_kv_heads, head_dim, rotary_pairs, position_offset,
          total_q, total_work);
    } else {
      rope_qk_llama_half_split_kernel<__nv_bfloat16><<<blocks, threads>>>(
          static_cast<__nv_bfloat16*>(q.raw_data()),
          static_cast<__nv_bfloat16*>(k.raw_data()),
          cos_cache.data(), sin_cache.data(), B, T, num_q_heads, num_kv_heads,
          head_dim, rotary_pairs, position_offset, total_q, total_work);
    }
    CHECK_CUDA(cudaGetLastError());
    return;
  }

  const bool use_float2 = q.dtype() == DType::Float32 &&
      is_aligned_for_float2(q.data()) &&
      is_aligned_for_float2(k.data());

  if (use_float2) {
    rope_qk_fused_float2_kernel<<<blocks, threads>>>(
        q.data(),
        k.data(),
        cos_cache.data(),
        sin_cache.data(),
        B,
        T,
        num_q_heads,
        num_kv_heads,
        head_dim,
        rotary_pairs,
        position_offset,
        total_q,
        total_work);
  } else {
    if (q.dtype() == DType::Float32) {
      rope_qk_fused_scalar_kernel<float><<<blocks, threads>>>(
          q.data(), k.data(), cos_cache.data(), sin_cache.data(), B, T,
          num_q_heads, num_kv_heads, head_dim, rotary_pairs, position_offset,
          total_q, total_work);
    } else {
      rope_qk_fused_scalar_kernel<__nv_bfloat16><<<blocks, threads>>>(
          static_cast<__nv_bfloat16*>(q.raw_data()),
          static_cast<__nv_bfloat16*>(k.raw_data()),
          cos_cache.data(), sin_cache.data(), B, T, num_q_heads, num_kv_heads,
          head_dim, rotary_pairs, position_offset, total_q, total_work);
    }
  }

  CHECK_CUDA(cudaGetLastError());
}
