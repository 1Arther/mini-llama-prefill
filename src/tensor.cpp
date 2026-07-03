#include "tensor.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <iostream>
#include <stdexcept>

#define CHECK_CUDA(call) do { cudaError_t e = (call); if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); } while (0)

Tensor::Tensor() : data_(nullptr), numel_(0), device_(DeviceType::CPU) {}

Tensor::Tensor(const std::vector<int>& shape, DeviceType device)
    : data_(nullptr), shape_(shape), numel_(calc_numel(shape)), device_(device) {
  allocate();
}

Tensor::~Tensor() { release(); }

Tensor::Tensor(Tensor&& other) noexcept
    : data_(other.data_), shape_(std::move(other.shape_)), numel_(other.numel_), device_(other.device_) {
  other.data_ = nullptr;
  other.numel_ = 0;
}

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

float* Tensor::data() { return data_; }
const float* Tensor::data() const { return data_; }
const std::vector<int>& Tensor::shape() const { return shape_; }
size_t Tensor::numel() const { return numel_; }
DeviceType Tensor::device() const { return device_; }

void Tensor::from_host(const std::vector<float>& host_data) {
  if (host_data.size() != numel_) throw std::runtime_error("Tensor::from_host size mismatch");
  if (device_ == DeviceType::CPU) {
    std::copy(host_data.begin(), host_data.end(), data_);
  } else {
    CHECK_CUDA(cudaMemcpy(data_, host_data.data(), numel_ * sizeof(float), cudaMemcpyHostToDevice));
  }
}

std::vector<float> Tensor::to_host() const {
  std::vector<float> host(numel_);
  if (device_ == DeviceType::CPU) {
    std::copy(data_, data_ + numel_, host.begin());
  } else {
    CHECK_CUDA(cudaMemcpy(host.data(), data_, numel_ * sizeof(float), cudaMemcpyDeviceToHost));
  }
  return host;
}

void Tensor::fill(float value) {
  if (device_ == DeviceType::CPU) {
    std::fill(data_, data_ + numel_, value);
  } else {
    std::vector<float> host(numel_, value);
    CHECK_CUDA(cudaMemcpy(data_, host.data(), numel_ * sizeof(float), cudaMemcpyHostToDevice));
  }
}

void Tensor::print_shape() const {
  std::cout << "[";
  for (size_t i = 0; i < shape_.size(); ++i) {
    std::cout << shape_[i] << (i + 1 == shape_.size() ? "" : ", ");
  }
  std::cout << "]\n";
}

void Tensor::allocate() {
  if (numel_ == 0) return;
  if (device_ == DeviceType::CPU) data_ = new float[numel_];
  else CHECK_CUDA(cudaMalloc(&data_, numel_ * sizeof(float)));
}

void Tensor::release() {
  if (!data_) return;
  if (device_ == DeviceType::CPU) delete[] data_;
  else cudaFree(data_);
  data_ = nullptr;
}

size_t Tensor::calc_numel(const std::vector<int>& shape) {
  size_t n = 1;
  for (int d : shape) n *= static_cast<size_t>(d);
  return n;
}
