#pragma once

#include "ops.h"
#include "tensor.h"

/**
 * @brief 可被全部 Decoder 层共享的 RoPE cos/sin 缓存。
 *
 * 缓存布局固定为 [max_seq_len, rotary_dim / 2]。对象拥有两块 Tensor，
 * Block 仅通过 shared_ptr 引用它，因此 22 层不会重复占用同一份显存。
 */
class RopeCache {
public:
  RopeCache(
      int max_seq_len,
      int rotary_dim,
      float rope_theta,
      RopeStyle style,
      DeviceType device);

  const Tensor& cos() const;
  const Tensor& sin() const;

  int max_seq_len() const;
  int rotary_dim() const;
  float rope_theta() const;
  RopeStyle style() const;

private:
  Tensor cos_;
  Tensor sin_;
  int max_seq_len_ = 0;
  int rotary_dim_ = 0;
  float rope_theta_ = 10000.0f;
  RopeStyle style_ = RopeStyle::AdjacentPairs;
};
