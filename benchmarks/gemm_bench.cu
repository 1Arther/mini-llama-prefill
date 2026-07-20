#include "ops.h"
#include "cuda_utils.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

__global__ void f32_to_bf16_kernel(
    const float* input, __nv_bfloat16* output, long long count) {
  const long long index = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count) output[index] = __float2bfloat16_rn(input[index]);
}

__global__ void bf16_to_f32_kernel(
    const __nv_bfloat16* input, float* output, long long count) {
  const long long index = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count) output[index] = __bfloat162float(input[index]);
}

float elapsed_ms(cudaEvent_t start, cudaEvent_t stop) {
  float result = 0.0f;
  CHECK_CUDA(cudaEventElapsedTime(&result, start, stop));
  return result;
}

template <typename Fn>
float benchmark(Fn fn, int warmup, int iterations) {
  for (int i = 0; i < warmup; ++i) {
    Tensor output = fn();
  }
  CHECK_CUDA(cudaDeviceSynchronize());
  cudaEvent_t start{}, stop{};
  CHECK_CUDA(cudaEventCreate(&start));
  CHECK_CUDA(cudaEventCreate(&stop));
  CHECK_CUDA(cudaEventRecord(start));
  for (int i = 0; i < iterations; ++i) {
    Tensor output = fn();
  }
  CHECK_CUDA(cudaEventRecord(stop));
  CHECK_CUDA(cudaEventSynchronize(stop));
  const float result = elapsed_ms(start, stop) / iterations;
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  return result;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    int m = 1, k = 2048, n = 2560, warmup = 5, iterations = 20;
    bool fp32_output = false;
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      auto next = [&]() { return std::stoi(argv[++i]); };
      if (arg == "--m") m = next();
      else if (arg == "--k") k = next();
      else if (arg == "--n") n = next();
      else if (arg == "--warmup") warmup = next();
      else if (arg == "--iters") iterations = next();
      else if (arg == "--fp32-output") fp32_output = true;
      else throw std::runtime_error("unknown argument: " + arg);
    }
    if (m <= 0 || k <= 0 || n <= 0 || warmup < 0 || iterations <= 0) {
      throw std::runtime_error("invalid GEMM benchmark dimensions/iterations");
    }

    std::vector<float> host_a(static_cast<size_t>(m) * k);
    std::vector<float> host_b(static_cast<size_t>(k) * n);
    for (size_t i = 0; i < host_a.size(); ++i) {
      host_a[i] = 0.05f * std::sin(static_cast<float>(i % 4093) * 0.013f);
    }
    for (size_t i = 0; i < host_b.size(); ++i) {
      host_b[i] = 0.05f * std::cos(static_cast<float>(i % 4099) * 0.017f);
    }

    Tensor a32({m, k}, DeviceType::CUDA);
    Tensor b32({k, n}, DeviceType::CUDA);
    a32.from_host(host_a);
    b32.from_host(host_b);
    Tensor a16({m, k}, DeviceType::CUDA, DType::BFloat16);
    Tensor b16({k, n}, DeviceType::CUDA, DType::BFloat16);
    constexpr int threads = 256;
    f32_to_bf16_kernel<<<(a32.numel() + threads - 1) / threads, threads>>>(
        a32.data(), static_cast<__nv_bfloat16*>(a16.raw_data()), a32.numel());
    f32_to_bf16_kernel<<<(b32.numel() + threads - 1) / threads, threads>>>(
        b32.data(), static_cast<__nv_bfloat16*>(b16.raw_data()), b32.numel());
    CHECK_CUDA(cudaGetLastError());

    Tensor reference = gemm_cuda_forward(a32, b32);
    auto bf16_gemm = [&]() {
      return fp32_output ? gemm_cuda_forward_fp32_output(a16, b16)
                         : gemm_cuda_forward(a16, b16);
    };
    Tensor bf16_result = bf16_gemm();
    Tensor bf16_as_f32({m, n}, DeviceType::CUDA);
    if (bf16_result.dtype() == DType::Float32) {
      CHECK_CUDA(cudaMemcpy(
          bf16_as_f32.data(), bf16_result.data(), bf16_result.nbytes(),
          cudaMemcpyDeviceToDevice));
    } else {
      bf16_to_f32_kernel<<<(bf16_result.numel() + threads - 1) / threads, threads>>>(
          static_cast<const __nv_bfloat16*>(bf16_result.raw_data()),
          bf16_as_f32.data(), bf16_result.numel());
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    const auto ref = reference.to_host();
    const auto actual = bf16_as_f32.to_host();
    double max_abs = 0.0, mean_abs = 0.0, dot = 0.0, norm_a = 0.0, norm_b = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
      const double diff = std::abs(static_cast<double>(actual[i]) - ref[i]);
      max_abs = std::max(max_abs, diff);
      mean_abs += diff;
      dot += static_cast<double>(actual[i]) * ref[i];
      norm_a += static_cast<double>(actual[i]) * actual[i];
      norm_b += static_cast<double>(ref[i]) * ref[i];
    }
    mean_abs /= ref.size();
    const double cosine = dot / std::sqrt(norm_a * norm_b);

    const float fp32_ms = benchmark([&]() { return gemm_cuda_forward(a32, b32); }, warmup, iterations);
    const float bf16_ms = benchmark(bf16_gemm, warmup, iterations);
    const double operations = 2.0 * m * static_cast<double>(k) * n;
    std::cout << "M=" << m << " K=" << k << " N=" << n
              << " output=" << (fp32_output ? "float32" : "bfloat16") << '\n'
              << "fp32_ms=" << fp32_ms << " fp32_tflops=" << operations / fp32_ms / 1e9 << '\n'
              << "bf16_ms=" << bf16_ms << " bf16_tflops=" << operations / bf16_ms / 1e9 << '\n'
              << "speedup=" << fp32_ms / bf16_ms << '\n'
              << "max_abs=" << max_abs << " mean_abs=" << mean_abs
              << " cosine=" << cosine << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
