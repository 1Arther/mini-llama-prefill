#include "ops.h"
#include "cuda_utils.cuh"

namespace {
constexpr int kThreads = 256;

__inline__ __device__ float warp_reduce_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
  return v;
}

__global__ void rmsnorm_kernel(const float* input, const float* weight, float* output, int rows, int hidden, float eps) {
  int row = blockIdx.x;
  int tid = threadIdx.x;
  int base = row * hidden;
  float ss = 0.0f;
  for (int i = tid; i < hidden; i += blockDim.x) ss += input[base + i] * input[base + i];
  ss = warp_reduce_sum(ss);
  __shared__ float warp_sums[8];
  int lane = tid & 31;
  int warp = tid >> 5;
  if (lane == 0) warp_sums[warp] = ss;
  __syncthreads();
  float total = (tid < blockDim.x / 32) ? warp_sums[lane] : 0.0f;
  if (warp == 0) total = warp_reduce_sum(total);
  __shared__ float inv_rms;
  if (tid == 0) inv_rms = rsqrtf(total / hidden + eps);
  __syncthreads();
  for (int i = tid; i < hidden; i += blockDim.x) output[base + i] = input[base + i] * inv_rms * weight[i];
}

__global__ void add_rmsnorm_fused_kernel(const float* input, const float* residual, const float* weight,
                                         float* norm, float* residual_out, int rows, int hidden, float eps) {
  int row = blockIdx.x;
  int tid = threadIdx.x;
  int base = row * hidden;
  float ss = 0.0f;
  for (int i = tid; i < hidden; i += blockDim.x) {
    float v = input[base + i] + residual[base + i];
    residual_out[base + i] = v;
    ss += v * v;
  }
  ss = warp_reduce_sum(ss);
  __shared__ float warp_sums[8];
  int lane = tid & 31;
  int warp = tid >> 5;
  if (lane == 0) warp_sums[warp] = ss;
  __syncthreads();
  float total = (tid < blockDim.x / 32) ? warp_sums[lane] : 0.0f;
  if (warp == 0) total = warp_reduce_sum(total);
  __shared__ float inv_rms;
  if (tid == 0) inv_rms = rsqrtf(total / hidden + eps);
  __syncthreads();
  for (int i = tid; i < hidden; i += blockDim.x) norm[base + i] = residual_out[base + i] * inv_rms * weight[i];
}
}

Tensor rmsnorm_cuda_forward(const Tensor& input, const Tensor& weight, float eps) {
  assert_cuda_tensor(input);
  assert_cuda_tensor(weight);
  Tensor out(input.shape(), DeviceType::CUDA);
  int hidden = input.shape().back();
  int rows = (int)(input.numel() / hidden);
  rmsnorm_kernel<<<rows, kThreads>>>(input.data(), weight.data(), out.data(), rows, hidden, eps);
  return out;
}

AddRmsNormResult add_rmsnorm_fused_cuda_forward(const Tensor& input, const Tensor& residual, const Tensor& weight, float eps) {
  assert_cuda_tensor(input);
  assert_cuda_tensor(residual);
  assert_cuda_tensor(weight);
  AddRmsNormResult r{Tensor(input.shape(), DeviceType::CUDA), Tensor(input.shape(), DeviceType::CUDA)};
  int hidden = input.shape().back();
  int rows = (int)(input.numel() / hidden);
  add_rmsnorm_fused_kernel<<<rows, kThreads>>>(input.data(), residual.data(), weight.data(), r.norm.data(), r.residual.data(), rows, hidden, eps);
  return r;
}
