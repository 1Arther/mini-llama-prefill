#include "ops.h"
#include "cuda_utils.cuh"

#include <cuda_runtime.h>

#include <climits>
#include <cfloat>
#include <cmath>
#include <stdexcept>

namespace {

constexpr int kThreads = 256;

struct ArgmaxPair {
  float value;
  int index;
};

__device__ __forceinline__ ArgmaxPair better(ArgmaxPair left, ArgmaxPair right) {
  if (right.value > left.value ||
      (right.value == left.value && right.index < left.index)) {
    return right;
  }
  return left;
}

__global__ void argmax_kernel(
    const float* __restrict__ logits,
    int vocab_size,
    int* __restrict__ result) {
  __shared__ float values[kThreads];
  __shared__ int indices[kThreads];
  __shared__ int finite_flags[kThreads];

  ArgmaxPair local{-FLT_MAX, INT_MAX};
  int all_finite = 1;
  for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
    const float value = logits[i];
    if (!isfinite(value)) {
      all_finite = 0;
      continue;
    }
    local = better(local, ArgmaxPair{value, i});
  }

  values[threadIdx.x] = local.value;
  indices[threadIdx.x] = local.index;
  finite_flags[threadIdx.x] = all_finite;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      const ArgmaxPair merged = better(
          ArgmaxPair{values[threadIdx.x], indices[threadIdx.x]},
          ArgmaxPair{values[threadIdx.x + stride], indices[threadIdx.x + stride]});
      values[threadIdx.x] = merged.value;
      indices[threadIdx.x] = merged.index;
      finite_flags[threadIdx.x] &= finite_flags[threadIdx.x + stride];
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    result[0] = indices[0];
    result[1] = finite_flags[0];
  }
}

class PersistentArgmaxResult {
public:
  PersistentArgmaxResult() { CHECK_CUDA(cudaMalloc(&data_, 2 * sizeof(int))); }
  ~PersistentArgmaxResult() { cudaFree(data_); }
  PersistentArgmaxResult(const PersistentArgmaxResult&) = delete;
  PersistentArgmaxResult& operator=(const PersistentArgmaxResult&) = delete;
  int* data() { return data_; }

private:
  int* data_ = nullptr;
};

}  // namespace

int32_t argmax_cuda(const Tensor& logits) {
  assert_cuda_tensor(logits);
  if (logits.shape().size() != 2 || logits.shape()[0] != 1 || logits.shape()[1] <= 0) {
    throw std::runtime_error("argmax_cuda expects logits shape [1, vocab_size]");
  }

  // 结果 buffer 首次调用时创建，生成循环内不重复 cudaMalloc/cudaFree。
  static PersistentArgmaxResult device_result;
  argmax_kernel<<<1, kThreads>>>(
      logits.data(), logits.shape()[1], device_result.data());
  CHECK_CUDA(cudaGetLastError());

  int host_result[2] = {-1, 0};
  CHECK_CUDA(cudaMemcpy(
      host_result, device_result.data(), sizeof(host_result), cudaMemcpyDeviceToHost));
  if (host_result[1] == 0 || host_result[0] < 0) {
    throw std::runtime_error("argmax_cuda rejected NaN/Inf logits");
  }
  return static_cast<int32_t>(host_result[0]);
}
