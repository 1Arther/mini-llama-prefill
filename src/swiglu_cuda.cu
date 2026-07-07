#include "ops.h"
#include "cuda_utils.cuh"

#include <cmath>

namespace {

/**
 * @brief SwiGLU 激活 kernel。
 *
 * 数学形式：
 *
 * SwiGLU(gate, up) = SiLU(gate) * up
 *
 * SiLU(x) = x / (1 + exp(-x))
 *
 * 每个 thread 处理一个元素。
 */
__global__ void swiglu_kernel(
    const float* gate,
    const float* up,
    float* out,
    int n) {

  int idx = blockIdx.x * blockDim.x + threadIdx.x;

  if (idx < n) {
    float g = gate[idx];

    // SiLU(gate) * up。
    out[idx] =
        (g / (1.0f + expf(-g))) * up[idx];
  }
}

}  // namespace

/**
 * @brief SwiGLU CUDA wrapper。
 *
 * gate 和 up 的 shape 必须一致。
 */
Tensor swiglu_cuda_forward(
    const Tensor& gate,
    const Tensor& up) {

  assert_cuda_tensor(gate);
  assert_cuda_tensor(up);

  Tensor out(gate.shape(), DeviceType::CUDA);

  swiglu_kernel<<<
      (gate.numel() + 255) / 256,
      256>>>(
      gate.data(),
      up.data(),
      out.data(),
      static_cast<int>(gate.numel()));

  CHECK_CUDA(cudaGetLastError());

  return out;
}