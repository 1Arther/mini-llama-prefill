#include "decode_attention_workspace.h"

#include <stdexcept>
#include <vector>

namespace {

void require_positive(int value, const char* name) {
  if (value <= 0) {
    throw std::runtime_error(std::string(name) + " must be > 0");
  }
}

int ceil_div(int a, int b) {
  return (a + b - 1) / b;
}

int checked_max_num_splits(
    int batch,
    int num_q_heads,
    int max_seq_len,
    int head_dim,
    int min_split_size) {
  // 所有 Tensor shape 都经由这里校验，避免非法维度进入分配路径。
  require_positive(batch, "batch");
  require_positive(num_q_heads, "num_q_heads");
  require_positive(max_seq_len, "max_seq_len");
  require_positive(head_dim, "head_dim");
  require_positive(min_split_size, "min_split_size");
  return ceil_div(max_seq_len, min_split_size);
}

std::vector<int> scores_shape(
    int batch,
    int num_q_heads,
    int max_seq_len,
    int head_dim,
    int min_split_size) {
  (void)checked_max_num_splits(
      batch, num_q_heads, max_seq_len, head_dim, min_split_size);
  return {batch, num_q_heads, max_seq_len};
}

std::vector<int> partial_shape(
    int batch,
    int num_q_heads,
    int max_seq_len,
    int head_dim,
    int min_split_size) {
  return {
      batch,
      num_q_heads,
      checked_max_num_splits(
          batch, num_q_heads, max_seq_len, head_dim, min_split_size)};
}

std::vector<int> partial_acc_shape(
    int batch,
    int num_q_heads,
    int max_seq_len,
    int head_dim,
    int min_split_size) {
  return {
      batch,
      num_q_heads,
      checked_max_num_splits(
          batch, num_q_heads, max_seq_len, head_dim, min_split_size),
      head_dim};
}

}  // namespace

DecodeAttentionWorkspace::DecodeAttentionWorkspace() = default;

DecodeAttentionWorkspace::DecodeAttentionWorkspace(
    int batch,
    int num_q_heads,
    int max_seq_len,
    int head_dim,
    int min_split_size,
    DeviceType device,
    DType activation_dtype)
    : scores_(scores_shape(batch, num_q_heads, max_seq_len, head_dim, min_split_size), device),
      probs_(scores_shape(batch, num_q_heads, max_seq_len, head_dim, min_split_size), device),
      partial_max_(partial_shape(batch, num_q_heads, max_seq_len, head_dim, min_split_size), device),
      partial_sum_(partial_shape(batch, num_q_heads, max_seq_len, head_dim, min_split_size), device),
      partial_acc_(partial_acc_shape(batch, num_q_heads, max_seq_len, head_dim, min_split_size), device),
      batch_(batch),
      num_q_heads_(num_q_heads),
      max_seq_len_(max_seq_len),
      head_dim_(head_dim),
      max_num_splits_(checked_max_num_splits(
          batch, num_q_heads, max_seq_len, head_dim, min_split_size)),
      min_split_size_(min_split_size),
      activation_dtype_(activation_dtype) {}

Tensor& DecodeAttentionWorkspace::scores() { return scores_; }
Tensor& DecodeAttentionWorkspace::probs() { return probs_; }
Tensor& DecodeAttentionWorkspace::partial_max() { return partial_max_; }
Tensor& DecodeAttentionWorkspace::partial_sum() { return partial_sum_; }
Tensor& DecodeAttentionWorkspace::partial_acc() { return partial_acc_; }

const Tensor& DecodeAttentionWorkspace::scores() const { return scores_; }
const Tensor& DecodeAttentionWorkspace::probs() const { return probs_; }
const Tensor& DecodeAttentionWorkspace::partial_max() const { return partial_max_; }
const Tensor& DecodeAttentionWorkspace::partial_sum() const { return partial_sum_; }
const Tensor& DecodeAttentionWorkspace::partial_acc() const { return partial_acc_; }

int DecodeAttentionWorkspace::batch() const { return batch_; }
int DecodeAttentionWorkspace::num_q_heads() const { return num_q_heads_; }
int DecodeAttentionWorkspace::max_seq_len() const { return max_seq_len_; }
int DecodeAttentionWorkspace::head_dim() const { return head_dim_; }
int DecodeAttentionWorkspace::max_num_splits() const { return max_num_splits_; }
int DecodeAttentionWorkspace::min_split_size() const { return min_split_size_; }
DType DecodeAttentionWorkspace::activation_dtype() const { return activation_dtype_; }
