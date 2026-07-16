#include "cuda_context.h"

/**
 * @brief 获取全局唯一的 CUDA 上下文。
 *
 * 第一次调用时：
 *
 * static CudaContext context;
 *
 * 会创建对象，并调用 CudaContext 构造函数。
 *
 * 后续所有调用都返回同一个对象，
 * 所以所有 GEMM 共享同一个 cuBLAS handle。
 */
CudaContext& CudaContext::instance() {
    static CudaContext context;
    return context;
}

/**
 * @brief 创建 cuBLAS handle。
 *
 * handle 内部保存 cuBLAS 执行状态。
 *
 * 后续 cublasSgemm 等函数需要传入该 handle。
 */
CudaContext::CudaContext() {
    CUBLAS_CHECK(cublasCreate(&handle_));

    // A40 默认允许的 TF32 会在 22 层后放大误差。v10 的目标是严格 FP32
    // correctness，因此显式使用 pedantic math，所有 SGEMM 都保留 FP32 乘法。
    CUBLAS_CHECK(cublasSetMathMode(handle_, CUBLAS_PEDANTIC_MATH));
}

/**
 * @brief 程序退出时销毁 cuBLAS handle。
 *
 * 析构函数通常不建议抛异常，
 * 所以这里不使用 CUBLAS_CHECK。
 */
CudaContext::~CudaContext() {
    if (handle_ != nullptr) {
        cublasDestroy(handle_);
        handle_ = nullptr;
    }
}
