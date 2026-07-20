#include "ops.h"

#include "cuda_context.h"
#include "cuda_utils.cuh"

#include <cstdlib>
#include <stdexcept>

namespace {

void validate_gemm(const Tensor& a, const Tensor& b, bool transpose_b) {
  assert_cuda_tensor(a);
  assert_cuda_tensor(b);
  if (a.shape().size() != 2 || b.shape().size() != 2) {
    throw std::runtime_error("GEMM expects 2D tensors");
  }
  const int k = a.shape()[1];
  const int b_k = transpose_b ? b.shape()[1] : b.shape()[0];
  if (b_k != k) {
    throw std::runtime_error("GEMM shape mismatch");
  }
  if (a.dtype() != b.dtype()) {
    throw std::runtime_error("GEMM input dtypes must match");
  }
}

class ScopedBf16MathMode {
public:
  explicit ScopedBf16MathMode(cublasHandle_t handle) : handle_(handle) {
    CUBLAS_CHECK(cublasSetMathMode(handle_, CUBLAS_DEFAULT_MATH));
  }
  ~ScopedBf16MathMode() {
    // 析构路径不能抛异常；恢复失败会在后续 cuBLAS 调用中暴露。
    (void)cublasSetMathMode(handle_, CUBLAS_PEDANTIC_MATH);
  }

private:
  cublasHandle_t handle_;
};

Tensor gemm_impl(
    const Tensor& a,
    const Tensor& b,
    bool transpose_b,
    DType output_dtype) {
  validate_gemm(a, b, transpose_b);

  const int m = a.shape()[0];
  const int k = a.shape()[1];
  const int n = transpose_b ? b.shape()[0] : b.shape()[1];
  Tensor c({m, n}, DeviceType::CUDA, output_dtype);

  const float alpha = 1.0f;
  const float beta = 0.0f;
  cublasHandle_t handle = CudaContext::instance().cublas_handle();

  if (a.dtype() == DType::Float32) {
    if (output_dtype != DType::Float32) {
      throw std::runtime_error("FP32 GEMM requires FP32 output");
    }
    CUBLAS_CHECK(cublasSgemm(
        handle,
        transpose_b ? CUBLAS_OP_T : CUBLAS_OP_N,
        CUBLAS_OP_N,
        n,
        m,
        k,
        &alpha,
        b.data(),
        transpose_b ? k : n,
        a.data(),
        k,
        &beta,
        c.data(),
        n));
    return c;
  }

  if (a.dtype() != DType::BFloat16) {
    throw std::runtime_error("unsupported GEMM dtype");
  }

  const char* disable_tensor_cores = std::getenv("MINI_LLAMA_DISABLE_BF16_TENSOR_CORES");
  const bool use_pedantic = disable_tensor_cores != nullptr &&
                            disable_tensor_cores[0] != '\0' &&
                            disable_tensor_cores[0] != '0';
  ScopedBf16MathMode math_mode(handle);
  if (use_pedantic) {
    CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH));
  }
  CUBLAS_CHECK(cublasGemmEx(
      handle,
      transpose_b ? CUBLAS_OP_T : CUBLAS_OP_N,
      CUBLAS_OP_N,
      n,
      m,
      k,
      &alpha,
      b.raw_data(),
      CUDA_R_16BF,
      transpose_b ? k : n,
      a.raw_data(),
      CUDA_R_16BF,
      k,
      &beta,
      c.raw_data(),
      to_cuda_data_type(output_dtype),
      n,
      use_pedantic ? CUBLAS_COMPUTE_32F_PEDANTIC : CUBLAS_COMPUTE_32F,
      use_pedantic ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  return c;
}

}  // namespace

Tensor gemm_cuda_forward(const Tensor& a, const Tensor& b) {
  return gemm_impl(a, b, false, a.dtype());
}

Tensor gemm_cuda_forward_fp32_output(const Tensor& a, const Tensor& b) {
  return gemm_impl(a, b, false, DType::Float32);
}

Tensor gemm_cuda_forward_transpose_b(const Tensor& a, const Tensor& b) {
  return gemm_impl(a, b, true, DType::Float32);
}
