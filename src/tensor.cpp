#include "tensor.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <iostream>
#include <map>
#include <mutex>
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

namespace {

/**
 * @brief 按精确字节数复用 CUDA allocation 的进程级缓存。
 *
 * Transformer 每层会产生许多短生命周期 Tensor。直接 cudaFree 会隐式同步，
 * 下一 token 又重新 cudaMalloc。缓存分配器把已释放 block 留在 free list；用
 * prompt 同长度预热后，正式生成只发生 O(1) map 操作，不再调用系统分配器。
 */
class CudaTensorAllocator {
public:
  static CudaTensorAllocator& instance() {
    static CudaTensorAllocator allocator;
    return allocator;
  }

  void* allocate(size_t bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto range = free_blocks_.equal_range(bytes);
    if (range.first != range.second) {
      void* pointer = range.first->second;
      free_blocks_.erase(range.first);
      return pointer;
    }
    void* pointer = nullptr;
    CHECK_CUDA(cudaMalloc(&pointer, bytes));
    ++system_allocations_;
    return pointer;
  }

  void release(void* pointer, size_t bytes) noexcept {
    if (!pointer) return;
    std::lock_guard<std::mutex> lock(mutex_);
    free_blocks_.emplace(bytes, pointer);
  }

  size_t system_allocations() const noexcept {
    return system_allocations_.load();
  }

  size_t system_frees() const noexcept {
    return system_frees_.load();
  }

  ~CudaTensorAllocator() {
    for (const auto& block : free_blocks_) {
      if (cudaFree(block.second) == cudaSuccess) ++system_frees_;
    }
  }

private:
  std::multimap<size_t, void*> free_blocks_;
  mutable std::mutex mutex_;
  std::atomic<size_t> system_allocations_{0};
  std::atomic<size_t> system_frees_{0};
};

}  // namespace

std::size_t dtype_size(DType dtype) {
  switch (dtype) {
    case DType::Float32: return 4;
    case DType::BFloat16: return 2;
  }
  throw std::runtime_error("unsupported tensor dtype");
}

const char* dtype_name(DType dtype) {
  switch (dtype) {
    case DType::Float32: return "float32";
    case DType::BFloat16: return "bfloat16";
  }
  return "unknown";
}

cudaDataType_t to_cuda_data_type(DType dtype) {
  switch (dtype) {
    case DType::Float32: return CUDA_R_32F;
    case DType::BFloat16: return CUDA_R_16BF;
  }
  throw std::runtime_error("unsupported CUDA tensor dtype");
}

DType parse_dtype(const std::string& value) {
  if (value == "float32" || value == "fp32") return DType::Float32;
  if (value == "bfloat16" || value == "bf16") return DType::BFloat16;
  throw std::runtime_error("unsupported dtype: " + value);
}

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
      dtype_(DType::Float32),
      device_(DeviceType::CPU) {}

/**
 * @brief 创建 Tensor 并立即申请内存。
 */
Tensor::Tensor(
    const std::vector<int>& shape,
    DeviceType device,
    DType dtype)
    : data_(nullptr),
      shape_(shape),
      numel_(calc_numel(shape)),
      dtype_(dtype),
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
      dtype_(other.dtype_),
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
    dtype_ = other.dtype_;
    device_ = other.device_;

    other.data_ = nullptr;
    other.numel_ = 0;
  }

  return *this;
}

float* Tensor::data() {
  if (dtype_ != DType::Float32) {
    throw std::runtime_error("Tensor::data<float> requires float32 dtype");
  }
  return static_cast<float*>(data_);
}

const float* Tensor::data() const {
  if (dtype_ != DType::Float32) {
    throw std::runtime_error("Tensor::data<float> requires float32 dtype");
  }
  return static_cast<const float*>(data_);
}

void* Tensor::raw_data() { return data_; }
const void* Tensor::raw_data() const { return data_; }

const std::vector<int>& Tensor::shape() const {
  return shape_;
}

size_t Tensor::numel() const {
  return numel_;
}

size_t Tensor::nbytes() const { return numel_ * dtype_size(dtype_); }

DType Tensor::dtype() const { return dtype_; }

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

  if (dtype_ != DType::Float32) {
    throw std::runtime_error("Tensor::from_host(vector<float>) requires float32 dtype");
  }

  if (host_data.size() != numel_) {
    throw std::runtime_error(
        "Tensor::from_host size mismatch");
  }

  if (device_ == DeviceType::CPU) {
    std::copy(
        host_data.begin(),
        host_data.end(),
        static_cast<float*>(data_));
  } else {
    CHECK_CUDA(cudaMemcpy(
        data_,
        host_data.data(),
        nbytes(),
        cudaMemcpyHostToDevice));
  }
}

void Tensor::from_host_bytes(const void* host_data, size_t bytes) {
  if (bytes != nbytes()) {
    throw std::runtime_error("Tensor::from_host_bytes byte count mismatch");
  }
  if (bytes != 0 && host_data == nullptr) {
    throw std::runtime_error("Tensor::from_host_bytes received null data");
  }
  if (device_ == DeviceType::CPU) {
    std::memcpy(data_, host_data, bytes);
  } else {
    CHECK_CUDA(cudaMemcpy(data_, host_data, bytes, cudaMemcpyHostToDevice));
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
  if (dtype_ != DType::Float32) {
    throw std::runtime_error("Tensor::to_host requires float32 dtype");
  }
  std::vector<float> host(numel_);

  if (device_ == DeviceType::CPU) {
    const float* typed = static_cast<const float*>(data_);
    std::copy(
        typed,
        typed + numel_,
        host.begin());
  } else {
    CHECK_CUDA(cudaMemcpy(
        host.data(),
        data_,
        nbytes(),
        cudaMemcpyDeviceToHost));
  }

  return host;
}

std::vector<std::uint8_t> Tensor::to_host_bytes() const {
  std::vector<std::uint8_t> host(nbytes());
  if (device_ == DeviceType::CPU) {
    std::memcpy(host.data(), data_, nbytes());
  } else {
    CHECK_CUDA(cudaMemcpy(host.data(), data_, nbytes(), cudaMemcpyDeviceToHost));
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
  if (dtype_ != DType::Float32) {
    if (value == 0.0f) {
      if (device_ == DeviceType::CPU) {
        std::memset(data_, 0, nbytes());
      } else {
        CHECK_CUDA(cudaMemset(data_, 0, nbytes()));
      }
      return;
    }
    throw std::runtime_error("non-zero Tensor::fill currently requires float32 dtype");
  }
  if (device_ == DeviceType::CPU) {
    float* typed = static_cast<float*>(data_);
    std::fill(typed, typed + numel_, value);
  } else {
    std::vector<float> host(numel_, value);

    CHECK_CUDA(cudaMemcpy(
        data_,
        host.data(),
        nbytes(),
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
    data_ = new std::uint8_t[nbytes()];
  } else {
    data_ = CudaTensorAllocator::instance().allocate(nbytes());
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
    delete[] static_cast<std::uint8_t*>(data_);
  } else {
    CudaTensorAllocator::instance().release(data_, nbytes());
  }

  data_ = nullptr;
}

size_t cuda_tensor_system_allocation_count() {
  return CudaTensorAllocator::instance().system_allocations();
}

size_t cuda_tensor_system_free_count() {
  return CudaTensorAllocator::instance().system_frees();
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
