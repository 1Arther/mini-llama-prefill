#include "ops.h"
#include "cuda_utils.cuh"
#include <cublas_v2.h>
#include <stdexcept>

#define CHECK_CUBLAS(call) do { cublasStatus_t s = (call); if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS failure"); } while (0)

Tensor gemm_cuda_forward(const Tensor& a, const Tensor& b) {
  assert_cuda_tensor(a);
  assert_cuda_tensor(b);
  int M = a.shape()[0];
  int K = a.shape()[1];
  int N = b.shape()[1];
  Tensor c({M, N}, DeviceType::CUDA);

  cublasHandle_t handle;
  CHECK_CUBLAS(cublasCreate(&handle));
  const float alpha = 1.0f;
  const float beta = 0.0f;
  CHECK_CUBLAS(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                           N, M, K,
                           &alpha,
                           b.data(), N,
                           a.data(), K,
                           &beta,
                           c.data(), N));
  CHECK_CUBLAS(cublasDestroy(handle));
  return c;
}
