#include "tensor.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <iostream>
#include <stdexcept>

/**
 * @brief CUDA Runtime API 错误检查。
 *
 * Tensor 内部涉及：
 *
 * cudaMalloc
 * cudaMemcpy
 *
 * 所以在这里单独定义。
 *
 * 后续建议统一改为：
 *
 * #include "cuda_utils.cuh"
 */
#define CHECK_CUDA(call)                                                     \
  do {                                                                       \
    cudaError_t e = (call);                                                  \
    if (e != cudaSuccess) {                                                  \
      throw std::runtime_error(cudaGetErrorString(e));                       \
    }                                                                        \
  } while (0)

/**
 * @brief 默认构造空 Tensor。
 *
 * 默认：
 *
 * data_   = nullptr
 * numel_  = 0
 * device_ = CPU
 */
Tensor::Tensor()
    : data_(nullptr),
      numel_(0),
      device_(DeviceType::CPU) {}

/**
 * @brief 创建 Tensor 并立即申请内存。
 */
Tensor::Tensor(
    const std::vector<int>& shape,
    DeviceType device)
    : data_(nullptr),
      shape_(shape),
      numel_(calc_numel(shape)),
      device_(device) {

  allocate();
}

/**
 * @brief 自动释放 Tensor 所有内存。
 */
Tensor::~Tensor() {
  release();
}

/**
 * @brief 移动构造。
 *
 * 把 other 的资源所有权转移到当前 Tensor。
 */
Tensor::Tensor(Tensor&& other) noexcept
    : data_(other.data_),
      shape_(std::move(other.shape_)),
      numel_(other.numel_),
      device_(other.device_) {

  // 防止 other 析构时重复释放内存。
  other.data_ = nullptr;
  other.numel_ = 0;
}

/**
 * @brief 移动赋值。
 *
 * 当前对象先释放旧资源，
 * 再接管 other 的资源。
 */
Tensor& Tensor::operator=(Tensor&& other) noexcept {
  if (this != &other) {
    release();

    data_ = other.data_;
    shape_ = std::move(other.shape_);
    numel_ = other.numel_;
    device_ = other.device_;

    other.data_ = nullptr;
    other.numel_ = 0;
  }

  return *this;
}

float* Tensor::data() {
  return data_;
}

const float* Tensor::data() const {
  return data_;
}

const std::vector<int>& Tensor::shape() const {
  return shape_;
}

size_t Tensor::numel() const {
  return numel_;
}

DeviceType Tensor::device() const {
  return device_;
}

/**
 * @brief 将 host vector 拷贝到当前 Tensor。
 *
 * CPU Tensor：
 *
 * host vector -> CPU Tensor
 *
 * CUDA Tensor：
 *
 * host vector -> cudaMemcpy -> GPU Tensor
 */
void Tensor::from_host(
    const std::vector<float>& host_data) {

  if (host_data.size() != numel_) {
    throw std::runtime_error(
        "Tensor::from_host size mismatch");
  }

  if (device_ == DeviceType::CPU) {
    std::copy(
        host_data.begin(),
        host_data.end(),
        data_);
  } else {
    CHECK_CUDA(cudaMemcpy(
        data_,
        host_data.data(),
        numel_ * sizeof(float),
        cudaMemcpyHostToDevice));
  }
}

/**
 * @brief 将 Tensor 数据拷贝回 CPU vector。
 *
 * 主要用于：
 *
 * - 数值对齐
 * - 保存中间结果
 * - 调试输出
 */
std::vector<float> Tensor::to_host() const {
  std::vector<float> host(numel_);

  if (device_ == DeviceType::CPU) {
    std::copy(
        data_,
        data_ + numel_,
        host.begin());
  } else {
    CHECK_CUDA(cudaMemcpy(
        host.data(),
        data_,
        numel_ * sizeof(float),
        cudaMemcpyDeviceToHost));
  }

  return host;
}

/**
 * @brief 用指定值填充 Tensor。
 *
 * 当前 CUDA 版本的实现是：
 *
 * 先在 CPU 创建 vector
 * 再 HostToDevice memcpy
 *
 * 这适合初始化和测试，
 * 但不适合高频使用。
 *
 * 后续可改为：
 *
 * fill_kernel<<<...>>>
 *
 * 或者 value == 0 时使用 cudaMemset。
 */
void Tensor::fill(float value) {
  if (device_ == DeviceType::CPU) {
    std::fill(data_, data_ + numel_, value);
  } else {
    std::vector<float> host(numel_, value);

    CHECK_CUDA(cudaMemcpy(
        data_,
        host.data(),
        numel_ * sizeof(float),
        cudaMemcpyHostToDevice));
  }
}

/**
 * @brief 打印 Tensor shape。
 */
void Tensor::print_shape() const {
  std::cout << "[";

  for (size_t i = 0; i < shape_.size(); ++i) {
    std::cout << shape_[i]
              << (i + 1 == shape_.size() ? "" : ", ");
  }

  std::cout << "]\n";
}

/**
 * @brief 根据 device_ 申请 Tensor 内存。
 */
void Tensor::allocate() {
  if (numel_ == 0) {
    return;
  }

  if (device_ == DeviceType::CPU) {
    data_ = new float[numel_];
  } else {
    CHECK_CUDA(cudaMalloc(
        &data_,
        numel_ * sizeof(float)));
  }
}

/**
 * @brief 根据 device_ 释放 Tensor 内存。
 */
void Tensor::release() {
  if (!data_) {
    return;
  }

  if (device_ == DeviceType::CPU) {
    delete[] data_;
  } else {
    cudaFree(data_);
  }

  data_ = nullptr;
}

/**
 * @brief 计算 shape 的元素总数。
 *
 * 例如：
 *
 * [2, 3, 4] -> 24
 */
size_t Tensor::calc_numel(
    const std::vector<int>& shape) {

  size_t n = 1;

  for (int d : shape) {
    n *= static_cast<size_t>(d);
  }

  return n;
}