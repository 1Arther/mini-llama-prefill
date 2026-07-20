#include "llama_kv_cache.h"

#include <stdexcept>

LlamaKVCache::LlamaKVCache(
    int num_layers,
    int batch,
    int num_kv_heads,
    int max_seq_len,
    int head_dim,
    DeviceType device,
    DType dtype)
    : max_seq_len_(max_seq_len) {
  if (num_layers <= 0) {
    throw std::runtime_error("LlamaKVCache num_layers must be positive");
  }
  layers_.reserve(static_cast<size_t>(num_layers));
  for (int i = 0; i < num_layers; ++i) {
    layers_.emplace_back(batch, num_kv_heads, max_seq_len, head_dim, device, dtype);
  }
}

KVCache& LlamaKVCache::layer(int index) {
  if (index < 0 || index >= num_layers()) {
    throw std::runtime_error("LlamaKVCache layer index out of range");
  }
  return layers_[static_cast<size_t>(index)];
}

const KVCache& LlamaKVCache::layer(int index) const {
  if (index < 0 || index >= num_layers()) {
    throw std::runtime_error("LlamaKVCache layer index out of range");
  }
  return layers_[static_cast<size_t>(index)];
}

int LlamaKVCache::num_layers() const { return static_cast<int>(layers_.size()); }
int LlamaKVCache::max_seq_len() const { return max_seq_len_; }

void LlamaKVCache::validate_consistent_lengths() const {
  const int expected = layers_.empty() ? 0 : layers_.front().length();
  for (size_t i = 1; i < layers_.size(); ++i) {
    if (layers_[i].length() != expected) {
      throw std::runtime_error(
          "inconsistent per-layer KV Cache lengths at layer " +
          std::to_string(i));
    }
  }
}

int LlamaKVCache::length() const {
  validate_consistent_lengths();
  return layers_.empty() ? 0 : layers_.front().length();
}

void LlamaKVCache::set_length_all(int length) {
  // 先验证所有层容量，再提交，保证参数错误时不产生部分更新。
  if (length < 0 || length > max_seq_len_) {
    throw std::runtime_error("model KV Cache length is out of range");
  }
  for (auto& cache : layers_) {
    cache.set_length(length);
  }
}

void LlamaKVCache::reset() {
  for (auto& cache : layers_) {
    cache.reset();
  }
}
