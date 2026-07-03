#pragma once
#include "tensor.h"

class Layer {
 public:
  virtual ~Layer() = default;
  virtual Tensor forward(Tensor input) = 0;
};
