#include "ops.h"
#include "cuda_utils.cuh"
#include "dtype_cuda.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace {

constexpr int kThreads = 256;

/**
 * @brief 判断指针是否 16-byte 对齐。
 *
 * float4 一次处理 4 个 float，总共 16 bytes。
 * 只有 gate / up / out 三个指针都 16-byte 对齐时，
 * 才安全走 float4 fast path。
 */
inline bool is_aligned_16(const void* ptr) {
  return (reinterpret_cast<std::uintptr_t>(ptr) & 0xF) == 0;
}

/**
 * @brief SiLU 激活函数。
 *
 * SiLU(x) = x / (1 + exp(-x))
 *
 * 这里使用 expf，而不是 __expf。
 *
 * 原因：
 *   expf 精度更稳定，更适合当前项目和 PyTorch 对齐。
 *   __expf 可能更快，但误差可能变大，后面再考虑。
 */
__device__ __forceinline__ float silu_device(float x) {
  return x / (1.0f + expf(-x));
}

/**
 * @brief SwiGLU scalar fused kernel。
 *
 * 数学形式：
 *
 * out[i] = SiLU(gate[i]) * up[i]
 *
 * 每个 thread 处理 1 个 float。
 */
template <typename T>
__global__ void swiglu_scalar_kernel(
    const T* __restrict__ gate,
    const T* __restrict__ up,
    T* __restrict__ out,
    int64_t n) {

  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

  if (idx < n) {
    const float g = load_as_float(gate, idx);
    const float u = load_as_float(up, idx);
    store_from_float(out, idx, silu_device(g) * u);
  }
}

/**
 * @brief SwiGLU float4 fused kernel。
 *
 * 每个 thread 处理 4 个连续 float：
 *
 * gate4 = [g0, g1, g2, g3]
 * up4   = [u0, u1, u2, u3]
 * out4  = [
 *   SiLU(g0) * u0,
 *   SiLU(g1) * u1,
 *   SiLU(g2) * u2,
 *   SiLU(g3) * u3
 * ]
 *
 * 注意：
 *
 * float4 只减少访存指令和 index 计算，
 * 不减少 expf 次数。
 *
 * 你在独立 swiglu 项目里的 A40 结果也说明：
 *   v2_fused_float4 correctness 没问题，
 *   但性能不一定稳定快于 scalar fused。
 */
__global__ void swiglu_float4_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int64_t n) {

  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

  const int64_t n4 = n / 4;

  const float4* __restrict__ gate4 =
      reinterpret_cast<const float4*>(gate);
  const float4* __restrict__ up4 =
      reinterpret_cast<const float4*>(up);
  float4* __restrict__ out4 =
      reinterpret_cast<float4*>(out);

  if (idx < n4) {
    const float4 g = gate4[idx];
    const float4 u = up4[idx];

    float4 o;
    o.x = silu_device(g.x) * u.x;
    o.y = silu_device(g.y) * u.y;
    o.z = silu_device(g.z) * u.z;
    o.w = silu_device(g.w) * u.w;

    out4[idx] = o;
  }

  // 处理 n 不能被 4 整除时剩下的 1~3 个元素。
  const int64_t tail_idx = n4 * 4 + idx;

  if (tail_idx < n) {
    const float g = gate[tail_idx];
    const float u = up[tail_idx];

    out[tail_idx] = silu_device(g) * u;
  }
}

/**
 * @brief SwiGLU 输入检查。
 */
void validate_swiglu_inputs(
    const Tensor& gate,
    const Tensor& up) {

  assert_cuda_tensor(gate);
  assert_cuda_tensor(up);

  if (gate.shape() != up.shape()) {
    throw std::runtime_error(
        "swiglu_cuda_forward: gate and up shapes must match");
  }
  if (gate.dtype() != up.dtype()) {
    throw std::runtime_error("swiglu_cuda_forward: input dtypes must match");
  }
}

}  // namespace

/**
 * @brief SwiGLU CUDA wrapper。
 *
 * 输入：
 *
 * gate: [B, T, intermediate]
 * up:   [B, T, intermediate]
 *
 * 输出：
 *
 * out = SiLU(gate) * up
 */
Tensor swiglu_cuda_forward(
    const Tensor& gate,
    const Tensor& up) {

  validate_swiglu_inputs(gate, up);

  Tensor out(gate.shape(), DeviceType::CUDA, gate.dtype());

  const int64_t n = static_cast<int64_t>(gate.numel());

  if (n == 0) {
    return out;
  }

  const bool use_float4 =
      gate.dtype() == DType::Float32 && n >= 4 &&
      is_aligned_16(gate.data()) &&
      is_aligned_16(up.data()) &&
      is_aligned_16(out.data());

  if (use_float4) {
    const int64_t n4 = n / 4;

    const int blocks = static_cast<int>(
        (n4 + kThreads - 1) / kThreads);

    swiglu_float4_kernel<<<blocks, kThreads>>>(
        gate.data(),
        up.data(),
        out.data(),
        n);
  } else {
    const int blocks = static_cast<int>(
        (n + kThreads - 1) / kThreads);

    if (gate.dtype() == DType::Float32) {
      swiglu_scalar_kernel<float><<<blocks, kThreads>>>(
          gate.data(), up.data(), out.data(), n);
    } else {
      swiglu_scalar_kernel<__nv_bfloat16><<<blocks, kThreads>>>(
          static_cast<const __nv_bfloat16*>(gate.raw_data()),
          static_cast<const __nv_bfloat16*>(up.raw_data()),
          static_cast<__nv_bfloat16*>(out.raw_data()), n);
    }
  }

  CHECK_CUDA(cudaGetLastError());

  return out;
}
