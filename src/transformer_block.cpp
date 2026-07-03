#include "transformer_block.h"
#include <utility>

namespace {
Tensor make_weight(const std::vector<int>& shape, DeviceType device, const std::vector<float>& values) {
  Tensor t(shape, device);
  t.from_host(values);
  return t;
}
}

TransformerBlockLayer::TransformerBlockLayer(const TransformerBlockConfig& config, const TransformerBlockWeights& weights)
    : cfg_(config),
      rms1_(make_weight({config.hidden}, config.device, weights.rms1)),
      rms2_(make_weight({config.hidden}, config.device, weights.rms2)),
      wqkv_(make_weight({config.hidden, 3 * config.hidden}, config.device, weights.wqkv)),
      wo_(make_weight({config.hidden, config.hidden}, config.device, weights.wo)),
      wgate_(make_weight({config.hidden, config.intermediate}, config.device, weights.wgate)),
      wup_(make_weight({config.hidden, config.intermediate}, config.device, weights.wup)),
      wdown_(make_weight({config.intermediate, config.hidden}, config.device, weights.wdown)) {}

Tensor TransformerBlockLayer::forward(Tensor input) {
  return forward_with_checkpoints(std::move(input)).y;
}

TransformerBlockOutput TransformerBlockLayer::forward_with_checkpoints(Tensor input) {
  const int B = cfg_.batch;
  const int T = cfg_.seq_len;
  const int H = cfg_.hidden;
  const int heads = cfg_.num_heads;
  const int D = H / heads;

  Tensor x_norm = rmsnorm_cuda_forward(input, rms1_, cfg_.eps);
  Tensor qkv = gemm_cuda_forward(x_norm, wqkv_);
  QKV qkv_split = attn_layout_transform_cuda_forward(qkv, B, T, heads, D);
  rope_qk_cuda_inplace(qkv_split.q, qkv_split.k, B, T, heads, D);
  Tensor attn = flash_attention_prefill_cuda_forward(qkv_split.q, qkv_split.k, qkv_split.v, B, T, heads, D);
  Tensor attn_proj = gemm_cuda_forward(attn, wo_);
  AddRmsNormResult post_attn = add_rmsnorm_fused_cuda_forward(attn_proj, input, rms2_, cfg_.eps);

  Tensor gate = gemm_cuda_forward(post_attn.norm, wgate_);
  Tensor up = gemm_cuda_forward(post_attn.norm, wup_);
  Tensor act = swiglu_cuda_forward(gate, up);
  Tensor mlp = gemm_cuda_forward(act, wdown_);
  Tensor y = residual_add_cuda_forward(post_attn.residual, mlp);

  return TransformerBlockOutput{std::move(y), std::move(qkv), std::move(attn), std::move(mlp)};
}
