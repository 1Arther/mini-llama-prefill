#pragma once
#include "layer.h"
#include <memory>
#include <vector>

class Sequential {
 public:
  void add(std::shared_ptr<Layer> layer);
  Tensor forward(Tensor input);
 private:
  std::vector<std::shared_ptr<Layer>> layers_;
};
