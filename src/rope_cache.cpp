#include "rope_cache.h"

#include <cmath>
#include <stdexcept>
#include <vector>

namespace {

Tensor build_cache(
    int max_seq_len,
    int rotary_dim,
    float rope_theta,
    bool cosine,
    DeviceType device) {
  const int pairs = rotary_dim / 2;
  std::vector<float> host(static_cast<size_t>(max_seq_len) * pairs);

  for (int position = 0; position < max_seq_len; ++position) {
    for (int pair = 0; pair < pairs; ++pair) {
      // LLaMA 与相邻 pair 风格使用相同频率表，区别只在 kernel 的维度配对。
      const float inv_freq = std::pow(
          rope_theta,
          -2.0f * static_cast<float>(pair) / static_cast<float>(rotary_dim));
      const float angle = static_cast<float>(position) * inv_freq;
      host[static_cast<size_t>(position) * pairs + pair] =
          cosine ? std::cos(angle) : std::sin(angle);
    }
  }

  Tensor out({max_seq_len, pairs}, device);
  out.from_host(host);
  return out;
}

}  // namespace

RopeCache::RopeCache(
    int max_seq_len,
    int rotary_dim,
    float rope_theta,
    RopeStyle style,
    DeviceType device)
    : max_seq_len_(max_seq_len),
      rotary_dim_(rotary_dim),
      rope_theta_(rope_theta),
      style_(style) {
  if (max_seq_len <= 0) {
    throw std::runtime_error("RoPE max_seq_len must be positive");
  }
  if (rotary_dim <= 0 || rotary_dim % 2 != 0) {
    throw std::runtime_error("RoPE rotary_dim must be positive and even");
  }
  if (!(rope_theta > 0.0f) || !std::isfinite(rope_theta)) {
    throw std::runtime_error("RoPE theta must be positive and finite");
  }

  cos_ = build_cache(max_seq_len, rotary_dim, rope_theta, true, device);
  sin_ = build_cache(max_seq_len, rotary_dim, rope_theta, false, device);
}

const Tensor& RopeCache::cos() const { return cos_; }
const Tensor& RopeCache::sin() const { return sin_; }
int RopeCache::max_seq_len() const { return max_seq_len_; }
int RopeCache::rotary_dim() const { return rotary_dim_; }
float RopeCache::rope_theta() const { return rope_theta_; }
RopeStyle RopeCache::style() const { return style_; }
