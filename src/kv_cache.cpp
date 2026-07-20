#include "kv_cache.h"

#include <stdexcept>
#include <vector>

namespace {

void require_positive(int value, const char* name) {
  if (value <= 0) {
    throw std::runtime_error(std::string(name) + " must be > 0");
  }
}

std::vector<int> checked_cache_shape(
    int batch,
    int num_kv_heads,
    int max_seq_len,
    int head_dim) {
  // 先校验再创建 Tensor，避免错误维度进入显存分配路径。
  require_positive(batch, "batch");
  require_positive(num_kv_heads, "num_kv_heads");
  require_positive(max_seq_len, "max_seq_len");
  require_positive(head_dim, "head_dim");
  return {batch, num_kv_heads, max_seq_len, head_dim};
}

}  // namespace

KVCache::KVCache(
    int batch,
    int num_kv_heads,
    int max_seq_len,
    int head_dim,
    DeviceType device,
    DType dtype)
    : key_(checked_cache_shape(batch, num_kv_heads, max_seq_len, head_dim), device, dtype),
      value_(checked_cache_shape(batch, num_kv_heads, max_seq_len, head_dim), device, dtype),
      batch_(batch),
      num_kv_heads_(num_kv_heads),
      max_seq_len_(max_seq_len),
      head_dim_(head_dim),
      length_(0) {}

Tensor& KVCache::key() { return key_; }
Tensor& KVCache::value() { return value_; }

const Tensor& KVCache::key() const { return key_; }
const Tensor& KVCache::value() const { return value_; }

int KVCache::batch() const { return batch_; }
int KVCache::num_kv_heads() const { return num_kv_heads_; }
int KVCache::max_seq_len() const { return max_seq_len_; }
int KVCache::head_dim() const { return head_dim_; }

int KVCache::length() const { return length_; }
int KVCache::remaining() const { return max_seq_len_ - length_; }

void KVCache::set_length(int length) {
  if (length < 0 || length > max_seq_len_) {
    throw std::runtime_error("KVCache length must satisfy 0 <= length <= max_seq_len");
  }
  length_ = length;
}

void KVCache::reset() {
  // Cache 中 length 之外的数据视为无效，不需要清零整块显存。
  length_ = 0;
}
