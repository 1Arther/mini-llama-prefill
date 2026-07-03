#include "cuda_context.h"

CudaContext& CudaContext::instance() {
    static CudaContext context;
    return context;
}

CudaContext::CudaContext() {
    CUBLAS_CHECK(cublasCreate(&handle_));
}

CudaContext::~CudaContext() {
    if (handle_ != nullptr) {
        cublasDestroy(handle_);
        handle_ = nullptr;
    }
}