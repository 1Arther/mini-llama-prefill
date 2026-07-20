#pragma once

#include <cuda_bf16.h>

template <typename T>
__device__ __forceinline__ float load_as_float(const T* pointer, long long index) {
  return static_cast<float>(pointer[index]);
}

template <>
__device__ __forceinline__ float load_as_float<__nv_bfloat16>(
    const __nv_bfloat16* pointer,
    long long index) {
  return __bfloat162float(pointer[index]);
}

template <typename T>
__device__ __forceinline__ void store_from_float(T* pointer, long long index, float value) {
  pointer[index] = static_cast<T>(value);
}

template <>
__device__ __forceinline__ void store_from_float<__nv_bfloat16>(
    __nv_bfloat16* pointer,
    long long index,
    float value) {
  pointer[index] = __float2bfloat16_rn(value);
}

