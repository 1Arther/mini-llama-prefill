#include "network.h"
#include <utility>

void Sequential::add(std::shared_ptr<Layer> layer) {
  layers_.push_back(std::move(layer));
}

Tensor Sequential::forward(Tensor input) {
  Tensor x = std::move(input);
  for (auto& layer : layers_) {
    x = layer->forward(std::move(x));
  }
  return x;
}
