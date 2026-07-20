#pragma once

#include "kv_cache.h"

#include <vector>

/**
 * @brief 完整模型的逐层 KV Cache 容器。
 *
 * 每层数据彼此独立，但公开 length 时要求全部层一致。全模型 forward 在所有
 * 层成功后才统一 set_length，从而避免中途异常留下部分已提交状态。
 */
class LlamaKVCache {
public:
  LlamaKVCache(
      int num_layers,
      int batch,
      int num_kv_heads,
      int max_seq_len,
      int head_dim,
      DeviceType device,
      DType dtype = DType::Float32);

  KVCache& layer(int index);
  const KVCache& layer(int index) const;

  int num_layers() const;
  int length() const;
  int max_seq_len() const;

  void set_length_all(int length);
  void reset();
  void validate_consistent_lengths() const;

private:
  std::vector<KVCache> layers_;
  int max_seq_len_ = 0;
};
