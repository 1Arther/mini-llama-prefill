#include "ops.h"

#include "cuda_context.h"
#include "cuda_utils.cuh"

#include <stdexcept>

Tensor gemm_cuda_forward(const Tensor& a, const Tensor& b) {
    assert_cuda_tensor(a);
    assert_cuda_tensor(b);

    if (a.shape().size() != 2 || b.shape().size() != 2) {
        throw std::runtime_error("gemm_cuda_forward expects 2D tensors");
    }

    const int M = a.shape()[0];
    const int K = a.shape()[1];
    const int N = b.shape()[1];

    if (b.shape()[0] != K) {
        throw std::runtime_error("gemm_cuda_forward shape mismatch");
    }

    Tensor c({M, N}, DeviceType::CUDA);

    const float alpha = 1.0f;
    const float beta = 0.0f;

    cublasHandle_t handle = CudaContext::instance().cublas_handle();

    // Row-major C[M, N] = A[M, K] * B[K, N]
    // cuBLAS is column-major, so swap A/B and swap M/N.
    CUBLAS_CHECK(cublasSgemm(
        handle,
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        N,
        M,
        K,
        &alpha,
        b.data(),
        N,
        a.data(),
        K,
        &beta,
        c.data(),
        N));

    return c;
}