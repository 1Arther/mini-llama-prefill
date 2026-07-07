#include "network.h"

#include <utility>

/**
 * @brief 在 Sequential 尾部添加一层。
 *
 * std::move 的作用：
 *
 * 将 shared_ptr 的所有权转移进 layers_，
 * 避免不必要的引用计数操作。
 */
void Sequential::add(std::shared_ptr<Layer> layer) {
  layers_.push_back(std::move(layer));
}

/**
 * @brief 顺序执行所有 Layer。
 *
 * 逻辑等价于：
 *
 * x = layer0(x)
 * x = layer1(x)
 * x = layer2(x)
 * ...
 *
 * Tensor 禁止拷贝，只允许 move，
 * 因此每次 forward 都显式转移 x 的所有权。
 */
Tensor Sequential::forward(Tensor input) {
  Tensor x = std::move(input);

  for (auto& layer : layers_) {
    x = layer->forward(std::move(x));
  }

  return x;
}