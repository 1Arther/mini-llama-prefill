#pragma once

#include "transformer_block.h"

#include <string>
#include <vector>

/** @brief 完整 LLaMA 模型 bundle 中经过严格校验的结构配置。 */
struct LlamaModelConfig {
  std::string model_name;
  std::string model_type;
  std::string dtype;
  DType compute_dtype = DType::Float32;
  std::string hidden_act;

  int vocab_size = 0;
  int hidden_size = 0;
  int intermediate_size = 0;
  int num_layers = 0;
  int num_q_heads = 0;
  int num_kv_heads = 0;
  int head_dim = 0;
  int group_size = 0;
  int max_position_embeddings = 0;
  int rotary_dim = 0;

  float rms_eps = 1e-5f;
  float rope_theta = 10000.0f;
  RopeStyle rope_style = RopeStyle::LlamaHalfSplit;

  int bos_token_id = -1;
  int eos_token_id = -1;
  int pad_token_id = -1;
  int pretraining_tp = 1;

  bool tie_word_embeddings = false;
  bool attention_bias = false;
  bool mlp_bias = false;
};

/**
 * @brief 轻量全模型 bundle 句柄。
 *
 * 它只保存 manifest 和根目录，不在 host 同时持有 22 层权重。调用方逐层读取、
 * 上传 GPU 后即可释放临时 vector，控制 CPU 峰值内存。
 */
struct LlamaModelBundle {
  std::string root;
  LlamaModelConfig config;
};

LlamaModelBundle load_llama_model_bundle(const std::string& model_dir);

TransformerBlockWeights load_llama_model_layer_weights(
    const LlamaModelBundle& bundle,
    int layer_index);

HostTensorData load_llama_model_tensor(
    const LlamaModelBundle& bundle,
    const std::string& relative_path,
    const std::vector<int>& expected_shape);
