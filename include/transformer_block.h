#pragma once

#include "layer.h"
#include "decode_attention_workspace.h"
#include "kv_cache.h"
#include "ops.h"
#include "rope_cache.h"

#include <memory>
#include <cstring>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

/**
 * @brief 单层 LLaMA-style Transformer Block 的配置。
 *
 * 当前对应标准 MHA Prefill Block。
 *
 * 计算链路：
 *
 * input
 *   -> RMSNorm
 *   -> QKV Projection
 *   -> QKV Layout Transform
 *   -> RoPE
 *   -> Causal Attention
 *   -> Output Projection
 *   -> Residual Add
 *   -> RMSNorm
 *   -> Gate / Up Projection
 *   -> SwiGLU
 *   -> Down Projection
 *   -> Residual Add
 *   -> output
 */
struct TransformerBlockConfig {
    /**
     * @brief batch size。
     *
     * 第一版通常设为 1。
     */
    int batch = 1;

    /**
     * @brief Prefill 阶段的 sequence length。
     *
     * 例如输入 16 个 token，则 seq_len = 16。
     */
    int seq_len = 16;

    /**
     * @brief hidden size。
     *
     * 即 Transformer 的隐藏维度 H。
     *
     * 输入输出通常为：
     *
     * [B, T, H]
     */
    int hidden = 64;

    /**
     * @brief Attention Query Head 数量。
     *
     * num_q_heads 决定 hidden 和 attention 输出宽度：
     *
     * hidden = num_q_heads * head_dim
     */
    int num_q_heads = 4;

    /**
     * @brief Attention K/V Head 数量。
     *
     * num_kv_heads 决定 K/V 投影宽度和 K/V head 数。
     * MHA: num_q_heads == num_kv_heads
     * GQA: num_q_heads > num_kv_heads
     * MQA: num_kv_heads == 1
     */
    int num_kv_heads = 4;

    /**
     * @brief MLP 中间层维度。
     *
     * SwiGLU 的 gate / up 投影输出大小。
     *
     * 常见关系：
     *
     * intermediate > hidden
     */
    int intermediate = 128;

    /**
     * @brief RMSNorm 数值稳定项。
     *
     * 避免 rms 为 0 时出现除零。
     */
    float eps = 1e-5f;

    /**
     * @brief RoPE cache 支持的最大序列长度。
     *
     * 构造 TransformerBlockLayer 时会一次性预计算：
     *
     * cos_cache[position, pair]
     * sin_cache[position, pair]
     *
     * forward 里只读取 cache，不重新分配或重新计算。
     */
    int max_seq_len = 16;

    /**
     * @brief RoPE 作用的维度。
     *
     * 0 表示使用完整 head_dim。
     * 该值必须为偶数，且不能大于 head_dim。
     */
    int rotary_dim = 0;

    /**
     * @brief RoPE theta 参数。
     *
     * 经典 LLaMA / RoPE 默认值为 10000。
     */
    float rope_theta = 10000.0f;

    /**
     * @brief RoPE 维度配对风格。
     *
     * 合成 v8 测试继续使用 AdjacentPairs；真实 HF LLaMA 权重必须使用
     * LlamaHalfSplit，才能和 transformers 的 rotate_half 行为一致。
     */
    RopeStyle rope_style = RopeStyle::AdjacentPairs;

    /**
     * @brief Tensor 和权重放置的设备。
     *
     * 当前默认 CUDA。
     */
    DeviceType device = DeviceType::CUDA;

    /** @brief v11 仅允许权重、activation、KV cache 使用同一 runtime dtype。 */
    DType compute_dtype = DType::Float32;
};

/**
 * @brief 单层 Transformer Block 所需的权重。
 *
 * 当前所有权重先以 host vector 形式传入，
 * 构造 TransformerBlockLayer 时会被复制到 GPU Tensor。
 *
 * 后续接真实模型时：
 *
 * - Python 导出 .bin
 * - C++ 读取为 vector<float>
 * - 再传入本结构
 */
struct HostTensorData {
    DType dtype = DType::Float32;
    std::vector<float> float_values;
    std::vector<std::uint8_t> bytes;

    HostTensorData() = default;
    HostTensorData(std::vector<float> values) { *this = std::move(values); }

    HostTensorData& operator=(std::vector<float> values) {
        dtype = DType::Float32;
        float_values = std::move(values);
        bytes.clear();
        return *this;
    }

    void resize(size_t count) {
        require_float32();
        float_values.resize(count);
    }

    void assign(size_t count, float value) {
        require_float32();
        float_values.assign(count, value);
    }

    float& operator[](size_t index) {
        require_float32();
        return float_values[index];
    }

    const float& operator[](size_t index) const {
        require_float32();
        return float_values[index];
    }

    size_t size() const {
        return dtype == DType::Float32
            ? float_values.size()
            : bytes.size() / dtype_size(dtype);
    }

    size_t nbytes() const { return size() * dtype_size(dtype); }

    const void* data() const {
        return dtype == DType::Float32
            ? static_cast<const void*>(float_values.data())
            : static_cast<const void*>(bytes.data());
    }

    const std::vector<float>& as_float32() const {
        require_float32();
        return float_values;
    }

    operator const std::vector<float>&() const { return as_float32(); }

private:
    void require_float32() const {
        if (dtype != DType::Float32) {
            throw std::runtime_error("HostTensorData float access requires float32 dtype");
        }
    }
};

struct TransformerBlockWeights {
    /**
     * @brief 第一处 RMSNorm 权重。
     *
     * shape:
     *
     * [hidden]
     */
    HostTensorData rms1;

    /**
     * @brief 第二处 RMSNorm 权重。
     *
     * shape:
     *
     * [hidden]
     */
    HostTensorData rms2;

    /**
     * @brief QKV 投影权重。
     *
     * 当前标准 MHA 设计中：
     *
     * wqkv shape:
     * [hidden, 3 * hidden]
     *
     * 输入：
     *
     * [B*T, hidden]
     *
     * 输出：
     *
     * [B*T, 3*hidden]
     */
    HostTensorData wqkv;

    /**
     * @brief Attention 输出投影权重。
     *
     * shape:
     *
     * [hidden, hidden]
     */
    HostTensorData wo;

    /**
     * @brief SwiGLU gate projection 权重。
     *
     * shape:
     *
     * [hidden, intermediate]
     */
    HostTensorData wgate;

    /**
     * @brief SwiGLU up projection 权重。
     *
     * shape:
     *
     * [hidden, intermediate]
     */
    HostTensorData wup;

    /**
     * @brief MLP down projection 权重。
     *
     * shape:
     *
     * [intermediate, hidden]
     */
    HostTensorData wdown;
};

/**
 * @brief 带中间 checkpoint 的 Transformer Block 输出。
 *
 * 用于 PyTorch 对齐与调试。
 *
 * 不只检查最终 y，
 * 还可以分别检查：
 *
 * - qkv 是否正确
 * - attention 是否正确
 * - mlp 是否正确
 */
struct TransformerBlockOutput {
    /**
     * @brief 整个 Transformer Block 的最终输出。
     *
     * shape:
     *
     * [B, T, H]
     */
    Tensor y;

    /**
     * @brief QKV projection 输出。
     *
     * 通常 shape:
     *
     * [B*T, 3*H]
     */
    Tensor qkv;

    /**
     * @brief layout transform 后的 Q。
     *
     * shape: [B, num_q_heads, T, head_dim]
     */
    Tensor q;

    /**
     * @brief layout transform 后的 K。
     *
     * shape: [B, num_kv_heads, T, head_dim]
     */
    Tensor k;

    /**
     * @brief layout transform 后的 V。
     *
     * shape: [B, num_kv_heads, T, head_dim]
     */
    Tensor v;

    /**
     * @brief Attention 子层输出。
     *
     * 通常 shape:
     *
     * [B, T, H]
     */
    Tensor attn;

    /**
     * @brief MLP 子层输出。
     *
     * 通常 shape:
     *
     * [B, T, H]
     */
    Tensor mlp;
};


/**
 * @brief 单 token Decode 的 checkpoint 输出。
 */
struct TransformerDecodeOutput {
    Tensor y;
    Tensor qkv;
    Tensor q;
    Tensor k;
    Tensor v;
    Tensor attn;

    int position = 0;
    int cache_length = 0;
};

/**
 * @brief LLaMA-style 单层 Transformer Block。
 *
 * 继承 Layer，因此可以被 Sequential 容器管理。
 *
 * 当前仅实现 Prefill forward：
 *
 * 输入完整序列 [B, T, H]
 * 输出完整序列 [B, T, H]
 *
 * 后续支持 Decode 时，可以新增：
 *
 * forward_decode(...)
 *
 * 并配合 KV Cache 和 GQA Decode Attention。
 */
class TransformerBlockLayer : public Layer {
public:
    /**
     * @brief 根据配置和 host 权重创建 Transformer Block。
     *
     * 构造过程通常包括：
     *
     * 1. 保存 config
     * 2. 为 RMSNorm / GEMM 权重创建 CUDA Tensor
     * 3. 将 host vector 权重拷贝到 GPU
     *
     * @param config 模型结构配置。
     * @param weights host 侧权重。
     */
    TransformerBlockLayer(
        const TransformerBlockConfig& config,
        const TransformerBlockWeights& weights);

    /**
     * @brief 使用外部共享 RoPE cache 构造 Block。
     *
     * 完整模型的全部层传入同一个 shared_ptr；旧的两参数构造函数仍会为单层
     * 自己创建 cache，保持 v9 测试与 real_llama_layer 的行为不变。
     */
    TransformerBlockLayer(
        const TransformerBlockConfig& config,
        const TransformerBlockWeights& weights,
        std::shared_ptr<RopeCache> rope_cache);

    /**
     * @brief Transformer Block 标准前向接口。
     *
     * 只返回最终输出。
     *
     * @param input 输入 Tensor，shape 为 [B, T, H]。
     * @return 输出 Tensor，shape 为 [B, T, H]。
     */
    Tensor forward(Tensor input) override;

    /**
     * @brief 带 checkpoint 的前向计算。
     *
     * 用于 correctness test。
     *
     * 例如：
     *
     * auto out = block.forward_with_checkpoints(std::move(x));
     *
     * 然后将：
     *
     * out.qkv
     * out.attn
     * out.mlp
     * out.y
     *
     * 分别与 PyTorch reference 对齐。
     *
     * @param input 输入 Tensor。
     * @return 包含中间结果和最终输出的结构体。
     */
    TransformerBlockOutput forward_with_checkpoints(Tensor input);

    /**
     * @brief Prefill forward，可选将 RoPE 后的 K/V 写入空 KVCache。
     */
    TransformerBlockOutput forward_prefill(
        Tensor input,
        KVCache* cache = nullptr);

    /**
     * @brief 在显式位置写 Prefill cache，并由调用方决定是否提交 length。
     */
    TransformerBlockOutput forward_prefill_at_position(
        Tensor input,
        KVCache* cache,
        int position,
        bool commit_length);

    /**
     * @brief 单 token Decode forward，输入 shape 为 [B, H]。
     */
    TransformerDecodeOutput forward_decode(
        Tensor input,
        KVCache& cache);

    /**
     * @brief 在指定 position 执行单 token Decode。
     *
     * commit_length=false 时只写 cache[position]，不改变可见长度。完整模型在
     * 所有层成功后统一提交，提供跨层事务语义。
     */
    TransformerDecodeOutput forward_decode_at_position(
        Tensor input,
        KVCache& cache,
        int position,
        bool commit_length);

private:
    /**
     * @brief 当前 Block 的结构配置。
     */
    TransformerBlockConfig cfg_;

    /**
     * @brief 第一层 RMSNorm 权重。
     *
     * shape: [hidden]
     */
    Tensor rms1_;

    /**
     * @brief 第二层 RMSNorm 权重。
     *
     * shape: [hidden]
     */
    Tensor rms2_;

    /**
     * @brief QKV Projection 权重。
     *
     * shape: [hidden, 3 * hidden]
     */
    Tensor wqkv_;

    /**
     * @brief Attention Output Projection 权重。
     *
     * shape: [hidden, hidden]
     */
    Tensor wo_;

    /**
     * @brief SwiGLU gate projection 权重。
     *
     * shape: [hidden, intermediate]
     */
    Tensor wgate_;

    /**
     * @brief SwiGLU up projection 权重。
     *
     * shape: [hidden, intermediate]
     */
    Tensor wup_;

    /**
     * @brief MLP down projection 权重。
     *
     * shape: [intermediate, hidden]
     */
    Tensor wdown_;

    /**
     * @brief RoPE cos cache。
     *
     * shape: [max_seq_len_, rotary_dim_ / 2]
     *
     * 这里把 position 和 pair 维度提前展平成连续表，
     * CUDA kernel 只需要按：
     *
     * (position_offset + t) * rotary_pairs + pair
     *
     * 读取即可。
     */
    std::shared_ptr<RopeCache> rope_cache_;

    /**
     * @brief Decode Attention 持久化 workspace。
     *
     * three-stage 复用 scores/probs；Split-KV 复用 partial_max /
     * partial_sum / partial_acc。构造 Block 时一次性分配。
     */
    DecodeAttentionWorkspace decode_attention_workspace_;

    /**
     * @brief RoPE cache 覆盖的最大 position 数。
     */
    int max_seq_len_ = 0;

    /**
     * @brief 实际参与旋转的维度，必须为偶数。
     */
    int rotary_dim_ = 0;

    /**
     * @brief RoPE theta，构造 cache 时使用。
     */
    float rope_theta_ = 10000.0f;
};
