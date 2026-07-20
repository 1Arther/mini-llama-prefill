#pragma once

#include "decode_attention_workspace.h"
#include "tensor.h"

#include <cstdint>

/**
 * @brief Attention 中拆分后的 Q、K、V。
 *
 * 当前常见布局可理解为：
 *
 * q: [B, num_heads, T, head_dim]
 * k: [B, num_heads, T, head_dim]
 * v: [B, num_heads, T, head_dim]
 *
 * 其中：
 * B         : batch size
 * T         : sequence length
 * num_heads : attention head 数量
 * head_dim  : 每个 head 的维度
 */

/**
 * @brief RoPE 维度配对方式。
 *
 * AdjacentPairs 对应当前合成测试使用的相邻二维 pair：
 * (0,1), (2,3), ...
 *
 * LlamaHalfSplit 对应 Hugging Face LLaMA 的 rotate_half 约定：
 * 前半维和后半维配对，即 (d, d + rotary_dim / 2)。
 */
enum class RopeStyle {
    AdjacentPairs,
    LlamaHalfSplit
};

struct QKV {
    Tensor q;
    Tensor k;
    Tensor v;
};

/**
 * @brief Add + RMSNorm 融合算子的输出。
 *
 * Transformer 中常见模式：
 *
 * residual = input + branch_output
 * norm = RMSNorm(residual)
 *
 * 融合后一次 kernel 同时返回：
 *
 * - residual：残差相加后的结果
 * - norm：供下一子层使用的归一化结果
 */
struct AddRmsNormResult {
    Tensor norm;
    Tensor residual;
};

/**
 * @brief 两个 CUDA Tensor 做逐元素相加。
 *
 * a, b 的 shape 必须一致。
 *
 * @return a + b。
 */
Tensor residual_add_cuda_forward(const Tensor& a, const Tensor& b);

/**
 * @brief RMSNorm 前向计算。
 *
 * 对于最后一个维度 H：
 *
 * rms = sqrt(mean(x^2) + eps)
 * y = x / rms * weight
 *
 * @param input  输入 Tensor，通常 shape 为 [B, T, H]。
 * @param weight RMSNorm 缩放参数，通常 shape 为 [H]。
 * @param eps    防止除零的数值稳定项。
 * @return RMSNorm 输出。
 */
Tensor rmsnorm_cuda_forward(
    const Tensor& input,
    const Tensor& weight,
    float eps);

/**
 * @brief 融合执行 residual add 与 RMSNorm。
 *
 * 等价于：
 *
 * residual = input + residual
 * norm = RMSNorm(residual, weight, eps)
 *
 * 之所以融合，是为了减少：
 *
 * - 一次 kernel launch
 * - residual 中间结果的一次额外读写
 *
 * @param input    当前分支输出。
 * @param residual 原始残差分支。
 * @param weight   RMSNorm 权重。
 * @param eps      RMSNorm 数值稳定项。
 * @return 同时返回 norm 和 residual。
 */
AddRmsNormResult add_rmsnorm_fused_cuda_forward(
    const Tensor& input,
    const Tensor& residual,
    const Tensor& weight,
    float eps);

/**
 * @brief 矩阵乘法。
 *
 * 数学形式：
 *
 * C[M, N] = A[M, K] * B[K, N]
 *
 * 当前实现内部通过 cuBLAS 完成。
 *
 * @param a 左矩阵，shape 为 [M, K]。
 * @param b 右矩阵，shape 为 [K, N]。
 * @return 输出矩阵，shape 为 [M, N]。
 */
Tensor gemm_cuda_forward(const Tensor& a, const Tensor& b);

/** @brief BF16/FP32 输入矩阵乘法，但强制输出 FP32；用于 LM Head logits。 */
Tensor gemm_cuda_forward_fp32_output(const Tensor& a, const Tensor& b);

/**
 * @brief 计算 A[M,K] * B[N,K]^T，用于 tied embedding 的 LM Head。
 */
Tensor gemm_cuda_forward_transpose_b(const Tensor& a, const Tensor& b);

/**
 * @brief 从常驻 GPU embedding table 中查找 token 行。
 *
 * token_ids 指向 CUDA int32 buffer，输出布局为 [num_tokens, hidden]。
 */
Tensor embedding_lookup_cuda_forward(
    const Tensor& embedding_weight,
    const int32_t* token_ids,
    int num_tokens,
    int vocab_size,
    int hidden);

/** @brief 复制二维 Tensor 的最后一行，供 Prefill LM Head 使用。 */
Tensor last_row_cuda_forward(const Tensor& input);

/**
 * @brief 在 GPU 上对 [1, vocab_size] logits 做确定性 argmax。
 *
 * 相同值选择较小 token ID；发现 NaN/Inf 时抛出异常，只回传最终两个 int。
 */
int32_t argmax_cuda(const Tensor& logits);

/**
 * @brief 将 packed QKV 拆分并转换为 attention 所需布局。
 *
 * 输入通常来自 QKV Projection：
 *
 * packed_qkv: [B * T, 3 * H]
 *
 * 输出转换为：
 *
 * q: [B, num_heads, T, head_dim]
 * k: [B, num_heads, T, head_dim]
 * v: [B, num_heads, T, head_dim]
 *
 * 当前版本是标准 MHA。
 * 后续升级 GQA 时，需要把 K/V 的 head 数单独改成 num_kv_heads。
 *
 * @param packed_qkv Q/K/V 拼接后的投影输出。
 * @param B batch size。
 * @param T sequence length。
 * @param num_heads attention head 数。
 * @param head_dim 每个 head 的维度。
 * @return 拆分后的 QKV。
 */
QKV attn_layout_transform_cuda_forward(
    const Tensor& packed_qkv,
    int B,
    int T,
    int num_q_heads,
    int num_kv_heads,
    int head_dim);

/**
 * @brief 使用预构建 RoPE cache，原地对 Q、K 应用位置编码。
 *
 * 当前 Q/K 布局固定为 BHSD：
 *
 * q/k[b, h, t, d]
 *   -> ((b * heads + h) * T + t) * head_dim + d
 *
 * cos_cache / sin_cache 的 shape 为：
 *
 * [max_seq_len, rotary_dim / 2]
 *
 * kernel 内只读取 cache，不再计算 powf/cosf/sinf。
 * Q 和 K 会在同一个 fused kernel 中完成旋转。
 *
 * @param q Q Tensor，shape 为 [B, num_q_heads, T, head_dim]，会被原地修改。
 * @param k K Tensor，shape 为 [B, num_kv_heads, T, head_dim]，会被原地修改。
 * @param cos_cache 预构建 cos 表，shape 为 [max_seq_len, rotary_dim / 2]。
 * @param sin_cache 预构建 sin 表，shape 为 [max_seq_len, rotary_dim / 2]。
 * @param B batch size。
 * @param T sequence length。
 * @param num_q_heads Q head 数，当前 MHA 下等于 num_kv_heads。
 * @param num_kv_heads K/V head 数，为后续 GQA 预留。
 * @param head_dim 每个 head 的完整维度。
 * @param rotary_dim 实际参与 RoPE 的前 rotary_dim 个维度。
 * @param position_offset decode 阶段的起始位置偏移；prefill 默认为 0。
 */
void rope_qk_cuda_inplace(
    Tensor& q,
    Tensor& k,
    const Tensor& cos_cache,
    const Tensor& sin_cache,
    int B,
    int T,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int rotary_dim,
    int position_offset = 0,
    RopeStyle rope_style = RopeStyle::AdjacentPairs);


/**
 * @brief 将 RoPE 后的 K 和 V 写入统一 KV Cache。
 *
 * 输入 K/V: [B, KVH, T, D]
 * Cache:    [B, KVH, max_seq_len, D]
 */
void kv_cache_write_prefill_cuda(
    const Tensor& k,
    const Tensor& v,
    Tensor& k_cache,
    Tensor& v_cache,
    int B,
    int T,
    int num_kv_heads,
    int head_dim,
    int max_seq_len,
    int position_offset);

/**
 * @brief 朴素 causal attention baseline。
 *
 * 当前版本的计算逻辑：
 *
 * score(q, k) = q * k / sqrt(head_dim)
 * score 中未来 token 的位置被 causal mask 屏蔽
 * prob = softmax(score)
 * out = prob * v
 *
 * 当前实现属于 correctness-first baseline，
 * 不是 tiled / online softmax 风格的 FlashAttention。
 *
 * @param q Q，shape 通常为 [B, num_heads, T, head_dim]。
 * @param k K，shape 通常为 [B, num_heads, T, head_dim]。
 * @param v V，shape 通常为 [B, num_heads, T, head_dim]。
 * @return attention 输出，shape 通常为 [B, T, H] 或等价布局。
 */
Tensor causal_attention_naive_cuda_forward(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    int B,
    int T,
    int num_q_heads,
    int num_kv_heads,
    int head_dim);


/**
 * @brief benchmark 专用：默认 attention dispatch 的 in-place 输出版本。
 *
 * 该接口不改变 TransformerBlock 使用的 public forward，
 * 只用于 benchmark 预分配 out 后避免把 Tensor 分配时间算进 kernel latency。
 */
void causal_attention_dispatch_cuda_forward_out(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    Tensor& out,
    int B,
    int T,
    int num_q_heads,
    int num_kv_heads,
    int head_dim);

/** @brief benchmark 专用：强制 naive fallback，输出写入预分配 out。 */
void causal_attention_naive_fallback_cuda_forward_out(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    Tensor& out,
    int B,
    int T,
    int num_q_heads,
    int num_kv_heads,
    int head_dim);

/** @brief benchmark 专用：强制 tiled BM4 路径，要求 head_dim <= 64。 */
void causal_attention_tiled_bm4_cuda_forward_out(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    Tensor& out,
    int B,
    int T,
    int num_q_heads,
    int num_kv_heads,
    int head_dim);

/** @brief benchmark 专用：强制 tiled BM8 路径，要求 head_dim <= 64。 */
void causal_attention_tiled_bm8_cuda_forward_out(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    Tensor& out,
    int B,
    int T,
    int num_q_heads,
    int num_kv_heads,
    int head_dim);

/** @brief benchmark 专用：强制 tiled BM16 路径，要求 head_dim <= 64。 */
void causal_attention_tiled_bm16_cuda_forward_out(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    Tensor& out,
    int B,
    int T,
    int num_q_heads,
    int num_kv_heads,
    int head_dim);

/** @brief benchmark 专用：D=128 row-online candidate，要求 head_dim == 128。 */
void causal_attention_row_online_d128_cuda_forward_out(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    Tensor& out,
    int B,
    int T,
    int num_q_heads,
    int num_kv_heads,
    int head_dim);


/**
 * @brief benchmark 专用：D=128 warp-tiled candidate，要求 head_dim == 128。
 */
void causal_attention_warp_tiled_d128_cuda_forward_out(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    Tensor& out,
    int B,
    int T,
    int num_q_heads,
    int num_kv_heads,
    int head_dim);


/** @brief GQA Decode Attention 三段式 baseline。 */
void gqa_decode_attention_three_stage_cuda_forward_out(
    const Tensor& q,
    const Tensor& k_cache,
    const Tensor& v_cache,
    Tensor& scores,
    Tensor& probs,
    Tensor& out,
    int B,
    int cache_len,
    int max_seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim);

/** @brief GQA Decode Attention 4-lane subgroup fused online-softmax。 */
void gqa_decode_attention_fused_subgroup_cuda_forward_out(
    const Tensor& q,
    const Tensor& k_cache,
    const Tensor& v_cache,
    Tensor& out,
    int B,
    int cache_len,
    int max_seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim);

/** @brief GQA Decode Attention Split-KV，两 kernel：partial + merge。 */
void gqa_decode_attention_split_kv_cuda_forward_out(
    const Tensor& q,
    const Tensor& k_cache,
    const Tensor& v_cache,
    Tensor& partial_max,
    Tensor& partial_sum,
    Tensor& partial_acc,
    Tensor& out,
    int B,
    int cache_len,
    int max_seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int split_size);

/** @brief benchmark 专用：默认 GQA Decode Attention dispatch 的 out 版本。 */
void gqa_decode_attention_dispatch_cuda_forward_out(
    const Tensor& q,
    const Tensor& k_cache,
    const Tensor& v_cache,
    DecodeAttentionWorkspaceView workspace,
    Tensor& out,
    int B,
    int cache_len,
    int max_seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim);

/** @brief GQA Decode Attention 默认 dispatch，输出 [B, QH*D]。 */
Tensor gqa_decode_attention_cuda_forward(
    const Tensor& q,
    const Tensor& k_cache,
    const Tensor& v_cache,
    DecodeAttentionWorkspaceView workspace,
    int B,
    int cache_len,
    int max_seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim);

/**
 * @brief SwiGLU 激活函数。
 *
 * 数学形式：
 *
 * output = SiLU(gate) * up
 *
 * 其中：
 *
 * SiLU(x) = x / (1 + exp(-x))
 *
 * LLaMA-style MLP 常见结构：
 *
 * gate = x * W_gate
 * up   = x * W_up
 * out  = SwiGLU(gate, up)
 *
 * @param gate gate projection 输出。
 * @param up   up projection 输出。
 * @return SwiGLU 输出。
 */
Tensor swiglu_cuda_forward(
    const Tensor& gate,
    const Tensor& up);
