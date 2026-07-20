#pragma once

#include "tensor.h"

/**
 * @brief Decode Attention 复用 workspace。
 *
 * three-stage 路径需要 scores/probs；Split-KV 路径需要每个 split 的
 * partial_max / partial_sum / partial_acc。所有 Tensor 在构造时一次性分配，
 * forward_decode 和 benchmark 计时循环内只复用，不做动态显存分配。
 */
class DecodeAttentionWorkspace {
public:
    DecodeAttentionWorkspace();

    DecodeAttentionWorkspace(
        int batch,
        int num_q_heads,
        int max_seq_len,
        int head_dim,
        int min_split_size,
        DeviceType device,
        DType activation_dtype = DType::Float32);

    DecodeAttentionWorkspace(const DecodeAttentionWorkspace&) = delete;
    DecodeAttentionWorkspace& operator=(const DecodeAttentionWorkspace&) = delete;

    DecodeAttentionWorkspace(DecodeAttentionWorkspace&&) noexcept = default;
    DecodeAttentionWorkspace& operator=(DecodeAttentionWorkspace&&) noexcept = default;

    Tensor& scores();
    Tensor& probs();
    Tensor& partial_max();
    Tensor& partial_sum();
    Tensor& partial_acc();

    const Tensor& scores() const;
    const Tensor& probs() const;
    const Tensor& partial_max() const;
    const Tensor& partial_sum() const;
    const Tensor& partial_acc() const;

    int batch() const;
    int num_q_heads() const;
    int max_seq_len() const;
    int head_dim() const;
    int max_num_splits() const;
    int min_split_size() const;
    DType activation_dtype() const;

private:
    Tensor scores_;
    Tensor probs_;
    Tensor partial_max_;
    Tensor partial_sum_;
    Tensor partial_acc_;

    int batch_ = 0;
    int num_q_heads_ = 0;
    int max_seq_len_ = 0;
    int head_dim_ = 0;
    int max_num_splits_ = 0;
    int min_split_size_ = 0;
    DType activation_dtype_ = DType::Float32;
};

/**
 * @brief CUDA op 使用的轻量 workspace view，避免默认 decode 接口参数过长。
 */
struct DecodeAttentionWorkspaceView {
    Tensor& scores;
    Tensor& probs;
    Tensor& partial_max;
    Tensor& partial_sum;
    Tensor& partial_acc;
};
