#include "transformer_block.h"

#include <cmath>
#include <memory>
#include <stdexcept>
#include <utility>

namespace {

/**
 * @brief 从 host vector 创建并初始化 Tensor 权重。
 *
 * 过程：
 *
 * host std::vector<float>
 *      ->
 * Tensor(device)
 *      ->
 * from_host
 *      ->
 * GPU weight tensor
 */
Tensor make_weight(
    const std::vector<int>& shape,
    DeviceType device,
    const HostTensorData& values) {

  Tensor t(shape, device, values.dtype);

  if (t.numel() != values.size()) {
    throw std::runtime_error("weight shape and host storage size mismatch");
  }
  t.from_host_bytes(values.data(), values.nbytes());

  return t;
}

int resolved_head_dim(const TransformerBlockConfig& cfg) {
  if (cfg.num_q_heads <= 0 || cfg.hidden % cfg.num_q_heads != 0) {
    throw std::runtime_error("hidden must be divisible by positive num_q_heads");
  }
  return cfg.hidden / cfg.num_q_heads;
}

int resolved_rotary_dim(const TransformerBlockConfig& cfg) {
  return cfg.rotary_dim > 0 ? cfg.rotary_dim : resolved_head_dim(cfg);
}

int resolved_max_seq_len(const TransformerBlockConfig& cfg) {
  return cfg.max_seq_len > 0 ? cfg.max_seq_len : cfg.seq_len;
}

}  // namespace

/**
 * @brief 构造一个 Transformer Block。
 *
 * 将 host 侧权重 vector 上传到 GPU Tensor。
 *
 * 当前权重布局：
 *
 * rms1:
 *   [H]
 *
 * rms2:
 *   [H]
 *
 * wqkv:
 *   [H, 3H]
 *
 * wo:
 *   [H, H]
 *
 * wgate / wup:
 *   [H, I]
 *
 * wdown:
 *   [I, H]
 */
TransformerBlockLayer::TransformerBlockLayer(
    const TransformerBlockConfig& config,
    const TransformerBlockWeights& weights)
    : TransformerBlockLayer(
          config,
          weights,
          std::make_shared<RopeCache>(
              resolved_max_seq_len(config),
              resolved_rotary_dim(config),
              config.rope_theta,
              config.rope_style,
              config.device)) {}

TransformerBlockLayer::TransformerBlockLayer(
    const TransformerBlockConfig& config,
    const TransformerBlockWeights& weights,
    std::shared_ptr<RopeCache> rope_cache)
    : cfg_(config),

      rms1_(make_weight(
          {config.hidden},
          config.device,
          weights.rms1)),

      rms2_(make_weight(
          {config.hidden},
          config.device,
          weights.rms2)),

      wqkv_(make_weight(
          {config.hidden, config.hidden +
              2 * (config.hidden / config.num_q_heads) * config.num_kv_heads},
          config.device,
          weights.wqkv)),

      wo_(make_weight(
          {config.hidden, config.hidden},
          config.device,
          weights.wo)),

      wgate_(make_weight(
          {config.hidden, config.intermediate},
          config.device,
          weights.wgate)),

      wup_(make_weight(
          {config.hidden, config.intermediate},
          config.device,
          weights.wup)),

      wdown_(make_weight(
          {config.intermediate, config.hidden},
          config.device,
          weights.wdown)),
      rope_cache_(std::move(rope_cache)) {

  if (cfg_.hidden % cfg_.num_q_heads != 0) {
    throw std::runtime_error(
        "hidden must be divisible by num_q_heads");
  }

  if (cfg_.num_q_heads % cfg_.num_kv_heads != 0) {
    throw std::runtime_error(
        "num_q_heads must be divisible by num_kv_heads");
  }

  const int head_dim = cfg_.hidden / cfg_.num_q_heads;

  max_seq_len_ = cfg_.max_seq_len > 0
      ? cfg_.max_seq_len
      : cfg_.seq_len;

  rotary_dim_ = cfg_.rotary_dim > 0
      ? cfg_.rotary_dim
      : head_dim;

  rope_theta_ = cfg_.rope_theta;

  if (max_seq_len_ < cfg_.seq_len) {
    throw std::runtime_error(
        "max_seq_len must cover seq_len for prefill");
  }

  if (head_dim % 2 != 0 || rotary_dim_ % 2 != 0) {
    throw std::runtime_error(
        "head_dim and rotary_dim must be even for RoPE");
  }

  if (rotary_dim_ <= 0 || rotary_dim_ > head_dim) {
    throw std::runtime_error(
        "rotary_dim must be in (0, head_dim]");
  }

  if (!rope_cache_) {
    throw std::runtime_error("TransformerBlockLayer requires a RoPE cache");
  }
  if (rope_cache_->max_seq_len() < max_seq_len_ ||
      rope_cache_->rotary_dim() != rotary_dim_ ||
      rope_cache_->style() != cfg_.rope_style ||
      std::abs(rope_cache_->rope_theta() - rope_theta_) > 1e-6f) {
    throw std::runtime_error("shared RoPE cache does not match block config");
  }

  decode_attention_workspace_ = DecodeAttentionWorkspace(
      cfg_.batch,
      cfg_.num_q_heads,
      max_seq_len_,
      head_dim,
      128,
      cfg_.device,
      cfg_.compute_dtype);
}

/**
 * @brief 标准 Layer forward 接口。
 *
 * 外部只需要最终输出时调用该函数。
 */
Tensor TransformerBlockLayer::forward(Tensor input) {
  return forward_prefill(std::move(input), nullptr).y;
}

TransformerBlockOutput
TransformerBlockLayer::forward_with_checkpoints(Tensor input) {
  return forward_prefill(std::move(input), nullptr);
}

namespace {

void validate_cache_matches_block(
    const KVCache& cache,
    const TransformerBlockConfig& cfg,
    int head_dim) {
  if (cache.batch() != cfg.batch) {
    throw std::runtime_error("KVCache batch does not match block config");
  }
  if (cache.num_kv_heads() != cfg.num_kv_heads) {
    throw std::runtime_error("KVCache num_kv_heads does not match block config");
  }
  if (cache.head_dim() != head_dim) {
    throw std::runtime_error("KVCache head_dim does not match block config");
  }
  if (cache.max_seq_len() < cfg.max_seq_len) {
    throw std::runtime_error("KVCache capacity must cover block max_seq_len");
  }
}

void validate_2d_input(const Tensor& input, int rows, int hidden, const char* name) {
  if (input.shape().size() != 2 || input.shape()[0] != rows || input.shape()[1] != hidden) {
    throw std::runtime_error(std::string(name) + " input shape mismatch");
  }
}

}  // namespace

/**
 * @brief Transformer Block 的完整 Prefill forward。
 *
 * input 使用二维 Tensor 表示 [B*T, H]。如果传入 cache，第一版只允许
 * 写入空 cache，写入范围为 [0, T)，且写入的是 RoPE 后的 K 和原始 V。
 */
TransformerBlockOutput
TransformerBlockLayer::forward_prefill(Tensor input, KVCache* cache) {
  return forward_prefill_at_position(std::move(input), cache, 0, true);
}

TransformerBlockOutput
TransformerBlockLayer::forward_prefill_at_position(
    Tensor input,
    KVCache* cache,
    int position,
    bool commit_length) {
  const int B = cfg_.batch;
  const int H = cfg_.hidden;
  const int q_heads = cfg_.num_q_heads;
  const int kv_heads = cfg_.num_kv_heads;
  const int D = H / q_heads;

  if (input.shape().size() != 2 || input.shape()[1] != H ||
      input.shape()[0] <= 0 || input.shape()[0] % B != 0) {
    throw std::runtime_error("prefill input shape must be [B*T, H]");
  }
  const int T = input.shape()[0] / B;
  if (position < 0 || position + T > max_seq_len_) {
    throw std::runtime_error("prefill positions exceed RoPE cache capacity");
  }
  if (cache != nullptr) {
    validate_cache_matches_block(*cache, cfg_, D);
    if (cache->length() != position) {
      throw std::runtime_error("prefill cache length must equal explicit position");
    }
    if (T > cache->max_seq_len()) {
      throw std::runtime_error("forward_prefill length exceeds KVCache capacity");
    }
  }

  Tensor x_norm = rmsnorm_cuda_forward(input, rms1_, cfg_.eps);
  Tensor qkv = gemm_cuda_forward(x_norm, wqkv_);
  QKV qkv_split = attn_layout_transform_cuda_forward(qkv, B, T, q_heads, kv_heads, D);

  rope_qk_cuda_inplace(
      qkv_split.q,
      qkv_split.k,
      rope_cache_->cos(),
      rope_cache_->sin(),
      B,
      T,
      q_heads,
      kv_heads,
      D,
      rotary_dim_,
      position,
      cfg_.rope_style);

  if (cache != nullptr) {
    kv_cache_write_prefill_cuda(
        qkv_split.k,
        qkv_split.v,
        cache->key(),
        cache->value(),
        B,
        T,
        kv_heads,
        D,
        cache->max_seq_len(),
        position);
    if (commit_length) {
      cache->set_length(position + T);
    }
  }

  Tensor attn = causal_attention_naive_cuda_forward(
      qkv_split.q,
      qkv_split.k,
      qkv_split.v,
      B,
      T,
      q_heads,
      kv_heads,
      D);
  Tensor attn_proj = gemm_cuda_forward(attn, wo_);
  AddRmsNormResult post_attn = add_rmsnorm_fused_cuda_forward(
      attn_proj, input, rms2_, cfg_.eps);

  Tensor gate = gemm_cuda_forward(post_attn.norm, wgate_);
  Tensor up = gemm_cuda_forward(post_attn.norm, wup_);
  Tensor act = swiglu_cuda_forward(gate, up);
  Tensor mlp = gemm_cuda_forward(act, wdown_);
  Tensor y = residual_add_cuda_forward(post_attn.residual, mlp);

  return TransformerBlockOutput{
      std::move(y),
      std::move(qkv),
      std::move(qkv_split.q),
      std::move(qkv_split.k),
      std::move(qkv_split.v),
      std::move(attn),
      std::move(mlp)};
}

TransformerDecodeOutput
TransformerBlockLayer::forward_decode(Tensor input, KVCache& cache) {
  return forward_decode_at_position(
      std::move(input), cache, cache.length(), true);
}

TransformerDecodeOutput
TransformerBlockLayer::forward_decode_at_position(
    Tensor input,
    KVCache& cache,
    int position,
    bool commit_length) {
  const int B = cfg_.batch;
  const int H = cfg_.hidden;
  const int q_heads = cfg_.num_q_heads;
  const int kv_heads = cfg_.num_kv_heads;
  const int D = H / q_heads;

  validate_2d_input(input, B, H, "decode");
  validate_cache_matches_block(cache, cfg_, D);
  if (position <= 0) {
    throw std::runtime_error("forward_decode requires a non-empty KVCache; run prefill first");
  }
  if (position != cache.length()) {
    throw std::runtime_error("decode position must equal current visible cache length");
  }
  if (position >= cache.max_seq_len()) {
    throw std::runtime_error("forward_decode cache is full");
  }

  Tensor x_norm = rmsnorm_cuda_forward(input, rms1_, cfg_.eps);
  Tensor qkv = gemm_cuda_forward(x_norm, wqkv_);
  QKV qkv_split = attn_layout_transform_cuda_forward(qkv, B, 1, q_heads, kv_heads, D);

  rope_qk_cuda_inplace(
      qkv_split.q,
      qkv_split.k,
      rope_cache_->cos(),
      rope_cache_->sin(),
      B,
      1,
      q_heads,
      kv_heads,
      D,
      rotary_dim_,
      position,
      cfg_.rope_style);

  kv_cache_write_prefill_cuda(
      qkv_split.k,
      qkv_split.v,
      cache.key(),
      cache.value(),
      B,
      1,
      kv_heads,
      D,
      cache.max_seq_len(),
      position);

  const int new_cache_len = position + 1;
  Tensor attn = gqa_decode_attention_cuda_forward(
      qkv_split.q,
      cache.key(),
      cache.value(),
      DecodeAttentionWorkspaceView{
          decode_attention_workspace_.scores(),
          decode_attention_workspace_.probs(),
          decode_attention_workspace_.partial_max(),
          decode_attention_workspace_.partial_sum(),
          decode_attention_workspace_.partial_acc()},
      B,
      new_cache_len,
      cache.max_seq_len(),
      q_heads,
      kv_heads,
      D);
  if (commit_length) {
    cache.set_length(new_cache_len);
  }

  Tensor attn_proj = gemm_cuda_forward(attn, wo_);
  AddRmsNormResult post_attn = add_rmsnorm_fused_cuda_forward(
      attn_proj, input, rms2_, cfg_.eps);

  Tensor gate = gemm_cuda_forward(post_attn.norm, wgate_);
  Tensor up = gemm_cuda_forward(post_attn.norm, wup_);
  Tensor act = swiglu_cuda_forward(gate, up);
  Tensor mlp = gemm_cuda_forward(act, wdown_);
  Tensor y = residual_add_cuda_forward(post_attn.residual, mlp);

  return TransformerDecodeOutput{
      std::move(y),
      std::move(qkv),
      std::move(qkv_split.q),
      std::move(qkv_split.k),
      std::move(qkv_split.v),
      std::move(attn),
      position,
      new_cache_len};
}
