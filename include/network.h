#pragma once

#include "layer.h"

#include <memory>
#include <vector>

/**
 * @brief 顺序执行多个 Layer 的容器。
 *
 * 对应最简单的网络结构：
 *
 * input
 *   -> layer_0
 *   -> layer_1
 *   -> layer_2
 *   -> ...
 *   -> output
 *
 * 例如未来可以这样组织：
 *
 * Sequential model;
 * model.add(std::make_shared<EmbeddingLayer>(...));
 * model.add(std::make_shared<TransformerBlockLayer>(...));
 * model.add(std::make_shared<TransformerBlockLayer>(...));
 * model.add(std::make_shared<FinalRMSNormLayer>(...));
 */
class Sequential {
public:
    /**
     * @brief 向网络尾部添加一个 Layer。
     *
     * 使用 shared_ptr 是为了统一管理不同派生类对象的生命周期。
     *
     * @param layer 待加入的网络层。
     */
    void add(std::shared_ptr<Layer> layer);

    /**
     * @brief 依次执行所有 Layer。
     *
     * 内部逻辑类似：
     *
     * for (auto& layer : layers_) {
     *     input = layer->forward(std::move(input));
     * }
     *
     * @param input 网络输入。
     * @return 最后一层输出。
     */
    Tensor forward(Tensor input);

private:
    /**
     * @brief 顺序保存网络层。
     *
     * vector 的元素顺序就是模型 forward 的执行顺序。
     */
    std::vector<std::shared_ptr<Layer>> layers_;
};