#include "ops.h"
#include "cuda_utils.cuh"

namespace {

/**
 * @brief 逐元素残差相加。
 *
 * 数学形式：
 *
 * out[i] = a[i] + b[i]
 *
 * Transformer 中对应：
 *
 * x = residual + attention_output
 *
 * 或：
 *
 * y = residual + mlp_output
 *
 * 每个 thread 处理一个元素。
 */
__global__ void residual_add_kernel(
    const float* a,
    const float* b,
    float* out,
    int n) {

  int idx = blockIdx.x * blockDim.x + threadIdx.x;

  if (idx < n) {
    out[idx] = a[idx] + b[idx];
  }
}

}  // namespace

/**
 * @brief CUDA residual add host wrapper。
 *
 * 输入 a、b shape 必须相同。
 */
Tensor residual_add_cuda_forward(
    const Tensor& a,
    const Tensor& b) {

  assert_cuda_tensor(a);
  assert_cuda_tensor(b);

  Tensor out(a.shape(), DeviceType::CUDA);

  residual_add_kernel<<<
      (a.numel() + 255) / 256,
      256>>>(
      a.data(),
      b.data(),
      out.data(),
      static_cast<int>(a.numel()));

  CHECK_CUDA(cudaGetLastError());

  return out;
}