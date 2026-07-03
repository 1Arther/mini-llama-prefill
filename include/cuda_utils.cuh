#pragma once

#include "tensor.h"
#include <cuda_runtime.h>
#include <stdexcept>

#define CHECK_CUDA(call) do { cudaError_t e = (call); if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); } while (0)

inline void assert_cuda_tensor(const Tensor& t) {
  if (t.device() != DeviceType::CUDA) throw std::runtime_error("expected CUDA tensor");
}
