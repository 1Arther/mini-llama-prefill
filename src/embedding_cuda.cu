#include "ops.h"
#include "cuda_utils.cuh"
#include "dtype_cuda.cuh"

#include <cuda_runtime.h>

#include <stdexcept>

namespace {

template <typename T>
__global__ void embedding_lookup_kernel(
    const T* __restrict__ weight,
    const int32_t* __restrict__ token_ids,
    T* __restrict__ output,
    int num_tokens,
    int vocab_size,
    int hidden) {
  const long long index =
      static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long total = static_cast<long long>(num_tokens) * hidden;
  if (index >= total) return;

  const int token_position = static_cast<int>(index / hidden);
  const int column = static_cast<int>(index % hidden);
  const int32_t token_id = token_ids[token_position];

  // Host runtime 已先做范围校验；这里仍保留边界保护，防止非法设备输入越界。
  if (token_id < 0 || token_id >= vocab_size) {
    store_from_float(output, index, 0.0f);
    return;
  }
  output[index] = weight[static_cast<long long>(token_id) * hidden + column];
}

template <typename T>
__global__ void copy_last_row_kernel(
    const T* __restrict__ input,
    T* __restrict__ output,
    int rows,
    int hidden) {
  const int column = blockIdx.x * blockDim.x + threadIdx.x;
  if (column < hidden) {
    output[column] = input[static_cast<long long>(rows - 1) * hidden + column];
  }
}

}  // namespace

Tensor embedding_lookup_cuda_forward(
    const Tensor& embedding_weight,
    const int32_t* token_ids,
    int num_tokens,
    int vocab_size,
    int hidden) {
  assert_cuda_tensor(embedding_weight);
  if (token_ids == nullptr) throw std::runtime_error("token_ids device pointer is null");
  if (num_tokens <= 0 || vocab_size <= 0 || hidden <= 0) {
    throw std::runtime_error("embedding dimensions must be positive");
  }
  if (embedding_weight.shape() != std::vector<int>({vocab_size, hidden})) {
    throw std::runtime_error("embedding weight shape must be [vocab_size, hidden]");
  }

  Tensor output({num_tokens, hidden}, DeviceType::CUDA, embedding_weight.dtype());
  constexpr int threads = 256;
  const long long total = static_cast<long long>(num_tokens) * hidden;
  const int blocks = static_cast<int>((total + threads - 1) / threads);
  if (embedding_weight.dtype() == DType::Float32) {
    embedding_lookup_kernel<float><<<blocks, threads>>>(
        embedding_weight.data(), token_ids, output.data(),
        num_tokens, vocab_size, hidden);
  } else {
    embedding_lookup_kernel<__nv_bfloat16><<<blocks, threads>>>(
        static_cast<const __nv_bfloat16*>(embedding_weight.raw_data()), token_ids,
        static_cast<__nv_bfloat16*>(output.raw_data()), num_tokens, vocab_size, hidden);
  }
  CHECK_CUDA(cudaGetLastError());
  return output;
}

Tensor last_row_cuda_forward(const Tensor& input) {
  assert_cuda_tensor(input);
  if (input.shape().size() != 2 || input.shape()[0] <= 0 || input.shape()[1] <= 0) {
    throw std::runtime_error("last_row expects a non-empty 2D tensor");
  }
  const int rows = input.shape()[0];
  const int hidden = input.shape()[1];
  Tensor output({1, hidden}, DeviceType::CUDA, input.dtype());
  constexpr int threads = 256;
  if (input.dtype() == DType::Float32) {
    copy_last_row_kernel<float><<<(hidden + threads - 1) / threads, threads>>>(
        input.data(), output.data(), rows, hidden);
  } else {
    copy_last_row_kernel<__nv_bfloat16><<<(hidden + threads - 1) / threads, threads>>>(
        static_cast<const __nv_bfloat16*>(input.raw_data()),
        static_cast<__nv_bfloat16*>(output.raw_data()), rows, hidden);
  }
  CHECK_CUDA(cudaGetLastError());
  return output;
}
