#pragma once
#include "layer.h"
#include "ops.h"
#include <vector>

struct TransformerBlockConfig {
  int batch = 1;
  int seq_len = 16;
  int hidden = 64;
  int num_heads = 4;
  int intermediate = 128;
  float eps = 1e-5f;
  DeviceType device = DeviceType::CUDA;
};

struct TransformerBlockWeights {
  std::vector<float> rms1, rms2;
  std::vector<float> wqkv, wo, wgate, wup, wdown;
};

struct TransformerBlockOutput {
  Tensor y;
  Tensor qkv;
  Tensor attn;
  Tensor mlp;
};

class TransformerBlockLayer : public Layer {
 public:
  TransformerBlockLayer(const TransformerBlockConfig& config, const TransformerBlockWeights& weights);
  Tensor forward(Tensor input) override;
  TransformerBlockOutput forward_with_checkpoints(Tensor input);
 private:
  TransformerBlockConfig cfg_;
  Tensor rms1_, rms2_, wqkv_, wo_, wgate_, wup_, wdown_;
};
