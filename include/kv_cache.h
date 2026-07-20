#pragma once

#include "tensor.h"

/**
 * @brief 单层 Decode 使用的统一 GQA KV Cache。
 *
 * Cache 固定采用 BHSD 风格：
 *
 *   key/value: [B, KVH, max_seq_len, D]
 *
 * 线性地址：
 *
 *   ((b * KVH + kv_head) * max_seq_len + position) * D + d
 *
 * length_ 表示当前已经写入并允许 attention 访问的 token 数。
 */
class KVCache {
public:
    KVCache(
        int batch,
        int num_kv_heads,
        int max_seq_len,
        int head_dim,
        DeviceType device,
        DType dtype = DType::Float32);

    KVCache(const KVCache&) = delete;
    KVCache& operator=(const KVCache&) = delete;

    KVCache(KVCache&&) noexcept = default;
    KVCache& operator=(KVCache&&) noexcept = default;

    Tensor& key();
    Tensor& value();

    const Tensor& key() const;
    const Tensor& value() const;

    int batch() const;
    int num_kv_heads() const;
    int max_seq_len() const;
    int head_dim() const;

    int length() const;
    int remaining() const;

    void set_length(int length);
    void reset();

private:
    Tensor key_;
    Tensor value_;

    int batch_ = 0;
    int num_kv_heads_ = 0;
    int max_seq_len_ = 0;
    int head_dim_ = 0;
    int length_ = 0;
};
