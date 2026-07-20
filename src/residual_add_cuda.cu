#include "ops.h"
#include "cuda_utils.cuh"
#include "dtype_cuda.cuh"

#include <cstdint>
#include <stdexcept>

namespace {

constexpr int kThreads = 256;

/**
 * @brief 判断指针是否 16-byte 对齐。
 *
 * float4 load/store 要求地址最好是 16-byte 对齐。
 * cudaMalloc 返回的地址一般天然满足高字节对齐，
 * 但这里还是保留检查，避免错误使用。
 */
inline bool is_aligned_16(const void* ptr) {
  return (reinterpret_cast<std::uintptr_t>(ptr) & 0xF) == 0;
}

/**
 * @brief scalar fallback residual add。
 *
 * 每个 thread 处理 1 个 float。
 *
 * 数学形式：
 *
 * out[i] = a[i] + b[i]
 */
template <typename T>
__global__ void residual_add_scalar_kernel(
    const T* __restrict__ a,
    const T* __restrict__ b,
    T* __restrict__ out,
    int64_t n) {

  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

  if (idx < n) {
    store_from_float(out, idx, load_as_float(a, idx) + load_as_float(b, idx));
  }
}

/**
 * @brief float4 vectorized residual add。
 *
 * 每个 thread 处理 4 个 float。
 *
 * 好处：
 *
 * 1. 一次 load/store 处理 4 个连续元素
 * 2. 减少 index 计算开销
 * 3. 对大 tensor 更容易跑满 memory bandwidth
 *
 * 注意：
 *
 * n 不一定能被 4 整除，所以最后还要处理 tail。
 */
__global__ void residual_add_vec4_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int64_t n) {

  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

  const int64_t n4 = n / 4;

  const float4* __restrict__ a4 =
      reinterpret_cast<const float4*>(a);
  const float4* __restrict__ b4 =
      reinterpret_cast<const float4*>(b);
  float4* __restrict__ out4 =
      reinterpret_cast<float4*>(out);

  // 主体部分：一次处理 4 个 float
  if (idx < n4) {
    const float4 av = a4[idx];
    const float4 bv = b4[idx];

    out4[idx] = make_float4(
        av.x + bv.x,
        av.y + bv.y,
        av.z + bv.z,
        av.w + bv.w);
  }

  // 尾部部分：处理 n % 4 个剩余元素
  const int64_t tail_idx = n4 * 4 + idx;

  if (tail_idx < n) {
    out[tail_idx] = a[tail_idx] + b[tail_idx];
  }
}

/**
 * @brief residual add 输入检查。
 */
void validate_residual_add_inputs(
    const Tensor& a,
    const Tensor& b) {

  assert_cuda_tensor(a);
  assert_cuda_tensor(b);

  if (a.shape() != b.shape()) {
    throw std::runtime_error(
        "residual_add: input shapes must match");
  }
  if (a.dtype() != b.dtype()) {
    throw std::runtime_error("residual_add: input dtypes must match");
  }
}

}  // namespace

/**
 * @brief CUDA residual add host wrapper。
 *
 * 输入：
 *
 * a:   [*, hidden] 或任意连续 shape
 * b:   与 a shape 相同
 *
 * 输出：
 *
 * out = a + b
 */
Tensor residual_add_cuda_forward(
    const Tensor& a,
    const Tensor& b) {

  validate_residual_add_inputs(a, b);

  Tensor out(a.shape(), DeviceType::CUDA, a.dtype());

  const int64_t n = static_cast<int64_t>(a.numel());

  if (n == 0) {
    return out;
  }

  const bool use_vec4 =
      a.dtype() == DType::Float32 && n >= 4 &&
      is_aligned_16(a.data()) &&
      is_aligned_16(b.data()) &&
      is_aligned_16(out.data());

  if (use_vec4) {
    const int64_t n4 = n / 4;
    const int blocks = static_cast<int>(
        (n4 + kThreads - 1) / kThreads);

    residual_add_vec4_kernel<<<blocks, kThreads>>>(
        a.data(),
        b.data(),
        out.data(),
        n);
  } else {
    const int blocks = static_cast<int>(
        (n + kThreads - 1) / kThreads);

    if (a.dtype() == DType::Float32) {
      residual_add_scalar_kernel<float><<<blocks, kThreads>>>(
          a.data(), b.data(), out.data(), n);
    } else {
      residual_add_scalar_kernel<__nv_bfloat16><<<blocks, kThreads>>>(
          static_cast<const __nv_bfloat16*>(a.raw_data()),
          static_cast<const __nv_bfloat16*>(b.raw_data()),
          static_cast<__nv_bfloat16*>(out.raw_data()), n);
    }
  }

  CHECK_CUDA(cudaGetLastError());

  return out;
}
