#pragma once

#include "tensor.h"

/**
 * @brief 神经网络层的抽象基类。
 *
 * 所有网络层都继承 Layer，例如：
 *
 * - TransformerBlockLayer
 * - RMSNormLayer
 * - LinearLayer
 * - EmbeddingLayer
 *
 * Layer 只规定一件事：
 * 所有层都必须实现 forward。
 */
class Layer {
public:
    /**
     * @brief 虚析构函数。
     *
     * 因为 Layer 会被 std::shared_ptr<Layer> 等基类指针持有，
     * 所以析构函数必须是 virtual。
     *
     * 否则：
     *
     * std::shared_ptr<Layer> p = std::make_shared<TransformerBlockLayer>(...);
     *
     * 销毁时可能不会正确调用派生类析构函数。
     */
    virtual ~Layer() = default;

    /**
     * @brief 执行该层前向计算。
     *
     * 例如：
     *
     * input
     *   -> RMSNorm
     *   -> Attention
     *   -> MLP
     *   -> output
     *
     * 注意：
     * Tensor 不允许拷贝，但支持 move。
     * 因此这里按值传入 Tensor，调用时通常会发生 move，
     * 避免不必要的数据拷贝。
     *
     * @param input 输入 Tensor。
     * @return 当前 Layer 的输出 Tensor。
     */
    virtual Tensor forward(Tensor input) = 0;
};