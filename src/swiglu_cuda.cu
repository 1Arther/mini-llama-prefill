#include "ops.h"
#include "cuda_utils.cuh"
#include <cmath>

namespace {
__global__ void swiglu_kernel(const float* gate, const float* up, float* out, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    float g = gate[idx];
    out[idx] = (g / (1.0f + expf(-g))) * up[idx];
  }
}
}

Tensor swiglu_cuda_forward(const Tensor& gate, const Tensor& up) {
  assert_cuda_tensor(gate);
  assert_cuda_tensor(up);
  Tensor out(gate.shape(), DeviceType::CUDA);
  swiglu_kernel<<<(gate.numel() + 255) / 256, 256>>>(gate.data(), up.data(), out.data(), (int)gate.numel());
  return out;
}
