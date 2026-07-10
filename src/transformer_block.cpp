#include "transformer_block.h"

#include <cmath>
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
    const std::vector<float>& values) {

  Tensor t(shape, device);

  t.from_host(values);

  return t;
}

/**
 * @brief 构造 RoPE cache 并上传到目标设备。
 *
 * cache shape:
 *
 * [max_seq_len, rotary_dim / 2]
 *
 * 其中 pair 表示 RoPE 的二维旋转组：
 *
 * dim = 2 * pair
 * dim + 1
 *
 * cache[position, pair] 对应：
 *
 * angle = position * rope_theta^(-2 * pair / rotary_dim)
 *
 * CUDA kernel 只读这个表，kernel 内不再调用 powf/cosf/sinf。
 */
Tensor make_rope_cache(
    int max_seq_len,
    int rotary_dim,
    float rope_theta,
    bool build_cos,
    DeviceType device) {

  const int rotary_pairs = rotary_dim / 2;

  std::vector<float> host(
      static_cast<size_t>(max_seq_len) * rotary_pairs);

  for (int pos = 0; pos < max_seq_len; ++pos) {
    for (int pair = 0; pair < rotary_pairs; ++pair) {
      const float inv_freq = std::pow(
          rope_theta,
          -2.0f * static_cast<float>(pair) /
              static_cast<float>(rotary_dim));

      const float angle = static_cast<float>(pos) * inv_freq;

      host[static_cast<size_t>(pos) * rotary_pairs + pair] =
          build_cos ? std::cos(angle) : std::sin(angle);
    }
  }

  Tensor cache({max_seq_len, rotary_pairs}, device);
  cache.from_host(host);

  return cache;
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
          weights.wdown)) {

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

  /**
   * RoPE cache 在构造函数里一次性生成。
   *
   * forward 时只把 cache 指针传给 CUDA kernel，
   * 不做 cudaMalloc / cudaMemcpy / 三角函数重算。
   */
  rope_cos_cache_ = make_rope_cache(
      max_seq_len_,
      rotary_dim_,
      rope_theta_,
      true,
      cfg_.device);

  rope_sin_cache_ = make_rope_cache(
      max_seq_len_,
      rotary_dim_,
      rope_theta_,
      false,
      cfg_.device);
}

/**
 * @brief 标准 Layer forward 接口。
 *
 * 外部只需要最终输出时调用该函数。
 */
Tensor TransformerBlockLayer::forward(Tensor input) {
  return forward_with_checkpoints(std::move(input)).y;
}

/**
 * @brief Transformer Block 的完整 Prefill forward。
 *
 * 输入：
 *
 * input:
 *   [B*T, H]
 *
 * 语义上等价于：
 *
 * [B, T, H]
 *
 * 计算图：
 *
 * input
 *   -> RMSNorm
 *   -> QKV GEMM
 *   -> QKV layout transform
 *   -> RoPE
 *   -> causal attention
 *   -> output projection
 *   -> residual add + RMSNorm
 *   -> gate/up GEMM
 *   -> SwiGLU
 *   -> down GEMM
 *   -> residual add
 *   -> output
 */
TransformerBlockOutput
TransformerBlockLayer::forward_with_checkpoints(Tensor input) {
  const int B = cfg_.batch;
  const int T = cfg_.seq_len;
  const int H = cfg_.hidden;
  const int q_heads = cfg_.num_q_heads;
  const int kv_heads = cfg_.num_kv_heads;

  /**
   * 每个 attention head 的维度。
   *
   * 要求：
   *
   * H % q_heads == 0
   */
  const int D = H / q_heads;

  /**
   * ========================================
   * Attention 子层
   * ========================================
   */

  /**
   * Pre-Attention RMSNorm。
   *
   * x_norm:
   *   [B*T, H]
   */
  Tensor x_norm =
      rmsnorm_cuda_forward(
          input,
          rms1_,
          cfg_.eps);

  /**
   * QKV Projection。
   *
   * [B*T, H] * [H, 3H]
   *
   * ->
   *
   * [B*T, 3H]
   */
  Tensor qkv =
      gemm_cuda_forward(
          x_norm,
          wqkv_);

  /**
   * 拆分 Q / K / V 并转成：
   *
   * [B, heads, T, D]
   */
  QKV qkv_split =
      attn_layout_transform_cuda_forward(
          qkv,
          B,
          T,
          q_heads,
          kv_heads,
          D);

  /**
   * 对 Q/K 施加 RoPE。
   *
   * 注意：
   *
   * V 不做 RoPE。
   */
  rope_qk_cuda_inplace(
      qkv_split.q,
      qkv_split.k,
      rope_cos_cache_,
      rope_sin_cache_,
      B,
      T,
      q_heads,
      kv_heads,
      D,
      rotary_dim_,
      0);

  /**
   * Causal Attention。
   *
   * 输入：
   *
   * Q/K/V:
   *   [B, heads, T, D]
   *
   * 输出：
   *
   * attn:
   *   [B*T, H]
   */
  Tensor attn =
      causal_attention_naive_cuda_forward(
          qkv_split.q,
          qkv_split.k,
          qkv_split.v,
          B,
          T,
          q_heads,
          kv_heads,
          D);

  /**
   * Attention Output Projection。
   *
   * [B*T, H] * [H, H]
   *
   * ->
   *
   * [B*T, H]
   */
  Tensor attn_proj =
      gemm_cuda_forward(
          attn,
          wo_);

  /**
   * Post-Attention:
   *
   * residual = input + attn_proj
   * norm = RMSNorm(residual)
   *
   * 这里使用 Add + RMSNorm 融合算子。
   */
  AddRmsNormResult post_attn =
      add_rmsnorm_fused_cuda_forward(
          attn_proj,
          input,
          rms2_,
          cfg_.eps);

  /**
   * ========================================
   * MLP 子层：SwiGLU
   * ========================================
   */

  /**
   * Gate projection：
   *
   * [B*T, H] * [H, I]
   *
   * ->
   *
   * [B*T, I]
   */
  Tensor gate =
      gemm_cuda_forward(
          post_attn.norm,
          wgate_);

  /**
   * Up projection：
   *
   * [B*T, H] * [H, I]
   *
   * ->
   *
   * [B*T, I]
   */
  Tensor up =
      gemm_cuda_forward(
          post_attn.norm,
          wup_);

  /**
   * SwiGLU：
   *
   * act = SiLU(gate) * up
   *
   * act:
   *   [B*T, I]
   */
  Tensor act =
      swiglu_cuda_forward(
          gate,
          up);

  /**
   * Down projection：
   *
   * [B*T, I] * [I, H]
   *
   * ->
   *
   * [B*T, H]
   */
  Tensor mlp =
      gemm_cuda_forward(
          act,
          wdown_);

  /**
   * 最后一处 residual add：
   *
   * y = post_attn.residual + mlp
   *
   * y:
   *   [B*T, H]
   */
  Tensor y =
      residual_add_cuda_forward(
          post_attn.residual,
          mlp);

  /**
   * 返回中间 checkpoint，
   * 方便和 PyTorch reference 做逐层对齐。
   */
  return TransformerBlockOutput{
      std::move(y),
      std::move(qkv),
      std::move(qkv_split.q),
      std::move(qkv_split.k),
      std::move(qkv_split.v),
      std::move(attn),
      std::move(mlp)};
}