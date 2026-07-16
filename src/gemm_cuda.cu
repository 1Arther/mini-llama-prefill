#include "ops.h"

#include "cuda_context.h"
#include "cuda_utils.cuh"

#include <stdexcept>

/**
 * @brief 使用 cuBLAS 执行 float32 GEMM。
 *
 * 数学目标：
 *
 * C[M, N] = A[M, K] * B[K, N]
 *
 * 当前 Tensor 按 row-major 存储，
 * 但 cuBLAS 默认按 column-major 解释矩阵。
 *
 * 因此调用 cuBLAS 时要使用等价变换：
 *
 * C^T = B^T * A^T
 *
 * 所以：
 *
 * cublasSgemm(handle, N, M, K, B, A, C)
 *
 * 逻辑上仍然是：
 *
 * C = A * B
 */
Tensor gemm_cuda_forward(const Tensor& a, const Tensor& b) {
    assert_cuda_tensor(a);
    assert_cuda_tensor(b);

    // 当前 GEMM 只支持二维矩阵。
    if (a.shape().size() != 2 || b.shape().size() != 2) {
        throw std::runtime_error(
            "gemm_cuda_forward expects 2D tensors");
    }

    /**
     * A:
     *   [M, K]
     *
     * B:
     *   [K, N]
     *
     * C:
     *   [M, N]
     */
    const int M = a.shape()[0];
    const int K = a.shape()[1];
    const int N = b.shape()[1];

    // 检查 A 的列数是否等于 B 的行数。
    if (b.shape()[0] != K) {
        throw std::runtime_error(
            "gemm_cuda_forward shape mismatch");
    }

    Tensor c({M, N}, DeviceType::CUDA);

    // 标准 GEMM：
    //
    // C = alpha * A * B + beta * C
    //
    // 当前不需要累加旧 C，因此 beta = 0。
    const float alpha = 1.0f;
    const float beta = 0.0f;

    /**
     * 从全局 CUDA Context 获取长期复用的 handle。
     *
     * 不再每次 GEMM 都：
     *
     * cublasCreate
     * cublasSgemm
     * cublasDestroy
     */
    cublasHandle_t handle =
        CudaContext::instance().cublas_handle();

    /**
     * Row-major 到 column-major 的映射。
     *
     * 原始目标：
     *
     * C[M, N] = A[M, K] * B[K, N]
     *
     * cuBLAS 看到的是列主序，
     * 所以等价执行：
     *
     * C^T[N, M] = B^T[N, K] * A^T[K, M]
     *
     * 因此：
     *
     * m = N
     * n = M
     * k = K
     *
     * 传入顺序：
     *
     * B, A
     */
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

Tensor gemm_cuda_forward_transpose_b(const Tensor& a, const Tensor& b) {
    assert_cuda_tensor(a);
    assert_cuda_tensor(b);
    if (a.shape().size() != 2 || b.shape().size() != 2) {
        throw std::runtime_error("transpose-B GEMM expects 2D tensors");
    }

    const int M = a.shape()[0];
    const int K = a.shape()[1];
    const int N = b.shape()[0];
    if (b.shape()[1] != K) {
        throw std::runtime_error("transpose-B GEMM shape mismatch");
    }

    Tensor c({M, N}, DeviceType::CUDA);
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasHandle_t handle = CudaContext::instance().cublas_handle();

    // Row-major 目标 C=A*B^T 等价为 column-major C^T=B*A^T。
    // b 的 row-major [N,K] 内存在 cuBLAS 中被看作 [K,N]，因此 op=T。
    CUBLAS_CHECK(cublasSgemm(
        handle,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        N,
        M,
        K,
        &alpha,
        b.data(),
        K,
        a.data(),
        K,
        &beta,
        c.data(),
        N));
    return c;
}
