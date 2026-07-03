#include "ops.h"
#include "cuda_utils.cuh"

namespace {
__global__ void residual_add_kernel(const float* a, const float* b, float* out, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) out[idx] = a[idx] + b[idx];
}
}

Tensor residual_add_cuda_forward(const Tensor& a, const Tensor& b) {
  assert_cuda_tensor(a);
  assert_cuda_tensor(b);
  Tensor out(a.shape(), DeviceType::CUDA);
  residual_add_kernel<<<(a.numel() + 255) / 256, 256>>>(a.data(), b.data(), out.data(), (int)a.numel());
  return out;
}
