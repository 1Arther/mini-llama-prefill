#pragma once

#include "transformer_block.h"

#include <string>
#include <vector>

/**
 * @brief 真实 LLaMA 单层导出 bundle 的结构配置。
 *
 * manifest.cfg 使用 key=value 文本格式，C++ 只读运行必须的信息；
 * manifest.json 继续留给 Python 记录 sha256、shape 等更详细的审计信息。
 */
struct LlamaLayerBundleConfig {
    std::string model_name;
    int layer_index = 0;
    std::string dtype;
    int batch = 1;
    int prefill_len = 0;
    int decode_steps = 0;
    int hidden = 0;
    int intermediate = 0;
    int q_heads = 0;
    int kv_heads = 0;
    int head_dim = 0;
    int group_size = 0;
    int max_position_embeddings = 0;
    float rope_theta = 10000.0f;
    int rotary_dim = 0;
    RopeStyle rope_style = RopeStyle::AdjacentPairs;
    float rms_eps = 1e-5f;
    int qkv_width = 0;
};

/**
 * @brief C++ 运行 real_llama_layer 所需的完整 bundle。
 */
struct LlamaLayerBundle {
    LlamaLayerBundleConfig config;
    TransformerBlockWeights weights;
    std::vector<float> prefill_input;
    std::vector<std::vector<float>> decode_inputs;
};

LlamaLayerBundle load_llama_layer_bundle(const std::string& bundle_dir);
