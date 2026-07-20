#include "ops.h"
#include "cuda_utils.cuh"
#include "dtype_cuda.cuh"

#include <cstdint>
#include <stdexcept>
#include <utility>

namespace {

constexpr int kThreads = 256;
constexpr int kMaxWarps = 32;

// ============================================================
// Warp / Block reduction
// ============================================================

__device__ __forceinline__ float warp_reduce_sum(float value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffff, value, offset);
  }
  return value;
}

/**
 * 每个 thread 传入一个局部值，返回整个 block 的和。
 *
 * warp_sums 由 kernel 提供，大小至少为 32。
 * kThreads=256 时实际只会使用 8 个元素。
 */
__device__ __forceinline__ float block_reduce_sum(
    float value,
    float* warp_sums) {

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int warp_count = (blockDim.x + 31) / 32;

  // 先做 warp 内规约。
  value = warp_reduce_sum(value);

  // 每个 warp 的 lane 0 写一个局部和。
  if (lane == 0) {
    warp_sums[warp] = value;
  }

  __syncthreads();

  // 第 0 个 warp 对所有 warp 的局部和做第二次规约。
  if (warp == 0) {
    float warp_value = lane < warp_count ? warp_sums[lane] : 0.0f;
    warp_value = warp_reduce_sum(warp_value);

    if (lane == 0) {
      warp_sums[0] = warp_value;
    }
  }

  __syncthreads();

  return warp_sums[0];
}

// ============================================================
// RMSNorm: scalar + warp reduction
// ============================================================

__global__ void rmsnorm_scalar_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int rows,
    int hidden,
    float eps) {

  const int row = blockIdx.x;

  if (row >= rows) {
    return;
  }

  const int tid = threadIdx.x;
  const size_t base = static_cast<size_t>(row) * hidden;

  __shared__ float warp_sums[kMaxWarps];
  __shared__ float inv_rms;

  float square_sum = 0.0f;

  for (int i = tid; i < hidden; i += blockDim.x) {
    const float x = input[base + i];
    square_sum += x * x;
  }

  const float total_sum = block_reduce_sum(square_sum, warp_sums);

  if (tid == 0) {
    inv_rms = rsqrtf(total_sum / static_cast<float>(hidden) + eps);
  }

  __syncthreads();

  for (int i = tid; i < hidden; i += blockDim.x) {
    output[base + i] = input[base + i] * inv_rms * weight[i];
  }
}

__global__ void rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ output,
    int rows,
    int hidden,
    float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  if (row >= rows) return;
  const long long base = static_cast<long long>(row) * hidden;
  __shared__ float warp_sums[kMaxWarps];
  __shared__ float inv_rms;
  float square_sum = 0.0f;
  for (int i = tid; i < hidden; i += blockDim.x) {
    const float x = load_as_float(input, base + i);
    square_sum += x * x;
  }
  const float total_sum = block_reduce_sum(square_sum, warp_sums);
  if (tid == 0) {
    inv_rms = rsqrtf(total_sum / static_cast<float>(hidden) + eps);
  }
  __syncthreads();
  for (int i = tid; i < hidden; i += blockDim.x) {
    const float value = load_as_float(input, base + i) * inv_rms *
                        load_as_float(weight, i);
    store_from_float(output, base + i, value);
  }
}

// ============================================================
// RMSNorm: float4 vectorized
//
// 要求：
// 1. hidden % 4 == 0
// 2. input / weight / output 都是 16-byte 对齐
// ============================================================

__global__ void rmsnorm_vec4_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int rows,
    int hidden,
    float eps) {

  const int row = blockIdx.x;

  if (row >= rows) {
    return;
  }

  const int tid = threadIdx.x;
  const int hidden4 = hidden / 4;
  const size_t base4 = static_cast<size_t>(row) * hidden4;

  const float4* input4 = reinterpret_cast<const float4*>(input);
  const float4* weight4 = reinterpret_cast<const float4*>(weight);
  float4* output4 = reinterpret_cast<float4*>(output);

  __shared__ float warp_sums[kMaxWarps];
  __shared__ float inv_rms;

  float square_sum = 0.0f;

  for (int i = tid; i < hidden4; i += blockDim.x) {
    const float4 x = input4[base4 + i];

    square_sum += x.x * x.x;
    square_sum += x.y * x.y;
    square_sum += x.z * x.z;
    square_sum += x.w * x.w;
  }

  const float total_sum = block_reduce_sum(square_sum, warp_sums);

  if (tid == 0) {
    inv_rms = rsqrtf(total_sum / static_cast<float>(hidden) + eps);
  }

  __syncthreads();

  for (int i = tid; i < hidden4; i += blockDim.x) {
    const float4 x = input4[base4 + i];
    const float4 w = weight4[i];

    output4[base4 + i] = make_float4(
        x.x * inv_rms * w.x,
        x.y * inv_rms * w.y,
        x.z * inv_rms * w.z,
        x.w * inv_rms * w.w);
  }
}

// ============================================================
// Add + RMSNorm: scalar fused
//
// residual_out = input + residual
// norm         = RMSNorm(residual_out)
//
// 第一遍只求平方和；第二遍重新计算 input + residual。
// 这样不会先写 residual_out、再从 global memory 读回来。
// ============================================================

__global__ void add_rmsnorm_fused_scalar_kernel(
    const float* __restrict__ input,
    const float* __restrict__ residual,
    const float* __restrict__ weight,
    float* __restrict__ norm,
    float* __restrict__ residual_out,
    int rows,
    int hidden,
    float eps) {

  const int row = blockIdx.x;

  if (row >= rows) {
    return;
  }

  const int tid = threadIdx.x;
  const size_t base = static_cast<size_t>(row) * hidden;

  __shared__ float warp_sums[kMaxWarps];
  __shared__ float inv_rms;

  float square_sum = 0.0f;

  // Pass 1: 计算 (input + residual)^2 的和。
  for (int i = tid; i < hidden; i += blockDim.x) {
    const float value = input[base + i] + residual[base + i];
    square_sum += value * value;
  }

  const float total_sum = block_reduce_sum(square_sum, warp_sums);

  if (tid == 0) {
    inv_rms = rsqrtf(total_sum / static_cast<float>(hidden) + eps);
  }

  __syncthreads();

  // Pass 2: 重新计算 residual，并写出两个结果。
  for (int i = tid; i < hidden; i += blockDim.x) {
    const float value = input[base + i] + residual[base + i];

    residual_out[base + i] = value;
    norm[base + i] = value * inv_rms * weight[i];
  }
}

__global__ void add_rmsnorm_fused_bf16_kernel(
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ norm,
    __nv_bfloat16* __restrict__ residual_out,
    int rows,
    int hidden,
    float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  if (row >= rows) return;
  const long long base = static_cast<long long>(row) * hidden;
  __shared__ float warp_sums[kMaxWarps];
  __shared__ float inv_rms;
  float square_sum = 0.0f;
  for (int i = tid; i < hidden; i += blockDim.x) {
    const float value = load_as_float(input, base + i) +
                        load_as_float(residual, base + i);
    square_sum += value * value;
  }
  const float total_sum = block_reduce_sum(square_sum, warp_sums);
  if (tid == 0) {
    inv_rms = rsqrtf(total_sum / static_cast<float>(hidden) + eps);
  }
  __syncthreads();
  for (int i = tid; i < hidden; i += blockDim.x) {
    const float value = load_as_float(input, base + i) +
                        load_as_float(residual, base + i);
    store_from_float(residual_out, base + i, value);
    store_from_float(norm, base + i,
                     value * inv_rms * load_as_float(weight, i));
  }
}

// ============================================================
// Add + RMSNorm: float4 fused
// ============================================================

__global__ void add_rmsnorm_fused_vec4_kernel(
    const float* __restrict__ input,
    const float* __restrict__ residual,
    const float* __restrict__ weight,
    float* __restrict__ norm,
    float* __restrict__ residual_out,
    int rows,
    int hidden,
    float eps) {

  const int row = blockIdx.x;

  if (row >= rows) {
    return;
  }

  const int tid = threadIdx.x;
  const int hidden4 = hidden / 4;
  const size_t base4 = static_cast<size_t>(row) * hidden4;

  const float4* input4 = reinterpret_cast<const float4*>(input);
  const float4* residual4 = reinterpret_cast<const float4*>(residual);
  const float4* weight4 = reinterpret_cast<const float4*>(weight);

  float4* norm4 = reinterpret_cast<float4*>(norm);
  float4* residual_out4 = reinterpret_cast<float4*>(residual_out);

  __shared__ float warp_sums[kMaxWarps];
  __shared__ float inv_rms;

  float square_sum = 0.0f;

  // Pass 1: 计算平方和。
  for (int i = tid; i < hidden4; i += blockDim.x) {
    const float4 x = input4[base4 + i];
    const float4 r = residual4[base4 + i];

    const float v0 = x.x + r.x;
    const float v1 = x.y + r.y;
    const float v2 = x.z + r.z;
    const float v3 = x.w + r.w;

    square_sum += v0 * v0;
    square_sum += v1 * v1;
    square_sum += v2 * v2;
    square_sum += v3 * v3;
  }

  const float total_sum = block_reduce_sum(square_sum, warp_sums);

  if (tid == 0) {
    inv_rms = rsqrtf(total_sum / static_cast<float>(hidden) + eps);
  }

  __syncthreads();

  // Pass 2: 同时写 residual_out 和 norm。
  for (int i = tid; i < hidden4; i += blockDim.x) {
    const float4 x = input4[base4 + i];
    const float4 r = residual4[base4 + i];
    const float4 w = weight4[i];

    const float4 value = make_float4(
        x.x + r.x,
        x.y + r.y,
        x.z + r.z,
        x.w + r.w);

    residual_out4[base4 + i] = value;

    norm4[base4 + i] = make_float4(
        value.x * inv_rms * w.x,
        value.y * inv_rms * w.y,
        value.z * inv_rms * w.z,
        value.w * inv_rms * w.w);
  }
}

// ============================================================
// Host-side helpers
// ============================================================

//判断一个指针地址是否16字节对齐
bool is_aligned_16(const void* ptr) {
  return (reinterpret_cast<std::uintptr_t>(ptr) & 0xF) == 0;
}

bool can_use_vec4(
    const float* input,
    const float* weight,
    const float* output,
    int hidden) {

  return hidden % 4 == 0 &&
         is_aligned_16(input) &&
         is_aligned_16(weight) &&
         is_aligned_16(output);
}

void validate_rmsnorm_inputs(
    const Tensor& input,
    const Tensor& weight,
    float eps) {

  assert_cuda_tensor(input);
  assert_cuda_tensor(weight);

  if (input.dtype() != weight.dtype()) {
    throw std::runtime_error("RMSNorm input and weight dtypes must match");
  }

  if (input.shape().empty()) {
    throw std::runtime_error("RMSNorm input shape cannot be empty");
  }

  const int hidden = input.shape().back();

  if (hidden <= 0 || input.numel() % hidden != 0) {
    throw std::runtime_error("Invalid RMSNorm input shape");
  }

  if (weight.numel() != static_cast<size_t>(hidden)) {
    throw std::runtime_error(
        "RMSNorm weight.numel() must equal hidden size");
  }

  if (eps <= 0.0f) {
    throw std::runtime_error("RMSNorm eps must be positive");
  }
}

}  // namespace

// ============================================================
// Public API
// ============================================================

Tensor rmsnorm_cuda_forward(
    const Tensor& input,
    const Tensor& weight,
    float eps) {

  validate_rmsnorm_inputs(input, weight, eps);

  const int hidden = input.shape().back();
  const int rows = static_cast<int>(input.numel() / hidden);

  Tensor out(input.shape(), DeviceType::CUDA, input.dtype());

  if (input.dtype() == DType::BFloat16) {
    rmsnorm_bf16_kernel<<<rows, kThreads>>>(
        static_cast<const __nv_bfloat16*>(input.raw_data()),
        static_cast<const __nv_bfloat16*>(weight.raw_data()),
        static_cast<__nv_bfloat16*>(out.raw_data()), rows, hidden, eps);
    CHECK_CUDA(cudaGetLastError());
    return out;
  }

  const bool use_vec4 = can_use_vec4(
      input.data(),
      weight.data(),
      out.data(),
      hidden);

  if (use_vec4) {
    rmsnorm_vec4_kernel<<<rows, kThreads>>>(
        input.data(),
        weight.data(),
        out.data(),
        rows,
        hidden,
        eps);
  } else {
    rmsnorm_scalar_kernel<<<rows, kThreads>>>(
        input.data(),
        weight.data(),
        out.data(),
        rows,
        hidden,
        eps);
  }

  CHECK_CUDA(cudaGetLastError());

  return out;
}

AddRmsNormResult add_rmsnorm_fused_cuda_forward(
    const Tensor& input,
    const Tensor& residual,
    const Tensor& weight,
    float eps) {

  validate_rmsnorm_inputs(input, weight, eps);
  assert_cuda_tensor(residual);

  if (residual.shape() != input.shape()) {
    throw std::runtime_error(
        "Add + RMSNorm input and residual shapes must match");
  }
  if (residual.dtype() != input.dtype()) {
    throw std::runtime_error("Add + RMSNorm input dtypes must match");
  }

  const int hidden = input.shape().back();
  const int rows = static_cast<int>(input.numel() / hidden);

  AddRmsNormResult result{
      Tensor(input.shape(), DeviceType::CUDA, input.dtype()),
      Tensor(input.shape(), DeviceType::CUDA, input.dtype())};

  if (input.dtype() == DType::BFloat16) {
    add_rmsnorm_fused_bf16_kernel<<<rows, kThreads>>>(
        static_cast<const __nv_bfloat16*>(input.raw_data()),
        static_cast<const __nv_bfloat16*>(residual.raw_data()),
        static_cast<const __nv_bfloat16*>(weight.raw_data()),
        static_cast<__nv_bfloat16*>(result.norm.raw_data()),
        static_cast<__nv_bfloat16*>(result.residual.raw_data()),
        rows, hidden, eps);
    CHECK_CUDA(cudaGetLastError());
    return result;
  }

  const bool use_vec4 =
      can_use_vec4(
          input.data(),
          weight.data(),
          result.norm.data(),
          hidden) &&
      is_aligned_16(residual.data()) &&
      is_aligned_16(result.residual.data());

  if (use_vec4) {
    add_rmsnorm_fused_vec4_kernel<<<rows, kThreads>>>(
        input.data(),
        residual.data(),
        weight.data(),
        result.norm.data(),
        result.residual.data(),
        rows,
        hidden,
        eps);
  } else {
    add_rmsnorm_fused_scalar_kernel<<<rows, kThreads>>>(
        input.data(),
        residual.data(),
        weight.data(),
        result.norm.data(),
        result.residual.data(),
        rows,
        hidden,
        eps);
  }

  CHECK_CUDA(cudaGetLastError());

  return result;
}
