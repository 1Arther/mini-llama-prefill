#pragma once
// 避免该头文件被重复包含。

#include "tensor.h"
#include <cuda_runtime.h>
#include <stdexcept>

/**
 * @brief 检查 CUDA Runtime API 调用是否成功。
 *
 * 用法：
 *
 *   CHECK_CUDA(cudaMalloc(&ptr, bytes));
 *   CHECK_CUDA(cudaMemcpy(...));
 *   CHECK_CUDA(cudaDeviceSynchronize());
 *
 * 如果 CUDA 调用失败，则抛出异常。
 *
 * do { ... } while (0) 的写法让宏在 if/else 中也能安全使用：
 *
 * if (ok)
 *   CHECK_CUDA(...);
 * else
 *   ...
 */
#define CHECK_CUDA(call)                                                     \
    do {                                                                     \
        cudaError_t e = (call);                                              \
        if (e != cudaSuccess) {                                              \
            throw std::runtime_error(cudaGetErrorString(e));                 \
        }                                                                    \
    } while (0)

/**
 * @brief 断言 Tensor 位于 CUDA 设备。
 *
 * 大部分 CUDA kernel wrapper 都要求输入 Tensor 是 GPU Tensor。
 * 如果误把 CPU Tensor 传进 CUDA 算子，会直接抛异常。
 *
 * @param t 待检查的 Tensor。
 */
inline void assert_cuda_tensor(const Tensor& t) {
    if (t.device() != DeviceType::CUDA) {
        throw std::runtime_error("expected CUDA tensor");
    }
}