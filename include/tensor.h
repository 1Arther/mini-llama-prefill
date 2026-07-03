#pragma once
#include <cstddef>
#include <vector>

enum class DeviceType { CPU = 0, CUDA = 1 };

class Tensor {
 public:
  Tensor();
  Tensor(const std::vector<int>& shape, DeviceType device);
  ~Tensor();
  Tensor(const Tensor&) = delete;
  Tensor& operator=(const Tensor&) = delete;
  Tensor(Tensor&& other) noexcept;
  Tensor& operator=(Tensor&& other) noexcept;

  float* data();
  const float* data() const;
  const std::vector<int>& shape() const;
  size_t numel() const;
  DeviceType device() const;

  void from_host(const std::vector<float>& host_data);
  std::vector<float> to_host() const;
  void fill(float value);
  void print_shape() const;

 private:
  void allocate();
  void release();
  static size_t calc_numel(const std::vector<int>& shape);

  float* data_;
  std::vector<int> shape_;
  size_t numel_;
  DeviceType device_;
};
