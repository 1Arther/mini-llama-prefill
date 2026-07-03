#pragma once

#include <cublas_v2.h>

#include <stdexcept>
#include <string>

inline void cublas_check(
    cublasStatus_t status,
    const char* expr,
    const char* file,
    int line) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(
            std::string("cuBLAS error code ") +
            std::to_string(static_cast<int>(status)) +
            " at " + file + ":" + std::to_string(line) +
            " for " + expr);
    }
}

#define CUBLAS_CHECK(call) \
    cublas_check((call), #call, __FILE__, __LINE__)

class CudaContext {
public:
    static CudaContext& instance();

    CudaContext(const CudaContext&) = delete;
    CudaContext& operator=(const CudaContext&) = delete;

    [[nodiscard]] cublasHandle_t cublas_handle() const noexcept {
        return handle_;
    }

private:
    CudaContext();
    ~CudaContext();

    cublasHandle_t handle_ = nullptr;
};