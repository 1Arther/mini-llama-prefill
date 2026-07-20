#pragma once

#include "llama_kv_cache.h"
#include "llama_model_bundle.h"
#include "rope_cache.h"
#include "transformer_block.h"

#include <cstdint>
#include <map>
#include <memory>
#include <vector>

struct HostTensorCheckpoint {
  std::vector<int> shape;
  DType dtype = DType::Float32;
  std::vector<std::uint8_t> bytes;

  size_t numel() const {
    return bytes.size() / dtype_size(dtype);
  }
};

/** @brief 单个 Prefill/Decode 步骤的全模型 correctness checkpoint。 */
struct FullModelCheckpoints {
  HostTensorCheckpoint embedding;
  std::map<int, HostTensorCheckpoint> layer_outputs;
  HostTensorCheckpoint final_norm;
  HostTensorCheckpoint logits;
  std::map<int, HostTensorCheckpoint> key_cache;
  std::map<int, HostTensorCheckpoint> value_cache;
  int32_t next_token = -1;
  int cache_length = 0;
};

struct ModelMemoryStats {
  double gpu_free_before_mb = 0.0;
  double gpu_free_after_mb = 0.0;
  double embedding_mb = 0.0;
  double decoder_layers_mb = 0.0;
  double final_norm_mb = 0.0;
  double lm_head_mb = 0.0;
  double total_weights_mb = 0.0;
  double rope_cache_mb = 0.0;
  double decode_workspace_mb = 0.0;
  double kv_cache_mb = 0.0;
};

/** @brief TinyLlama FP32 Decoder 主体：Embedding、全部 Block、Final RMSNorm、LM Head。 */
class LlamaModel {
public:
  static LlamaModel load_from_bundle(
      const std::string& model_dir,
      int runtime_max_seq_len,
      DType runtime_dtype = DType::Float32);

  LlamaModel(LlamaModel&&) noexcept = default;
  LlamaModel& operator=(LlamaModel&&) noexcept = default;
  LlamaModel(const LlamaModel&) = delete;
  LlamaModel& operator=(const LlamaModel&) = delete;

  Tensor forward_prefill(
      const std::vector<int32_t>& token_ids,
      LlamaKVCache& cache,
      FullModelCheckpoints* checkpoints = nullptr);

  Tensor forward_decode(
      int32_t token_id,
      LlamaKVCache& cache,
      FullModelCheckpoints* checkpoints = nullptr);

  Tensor compute_last_token_logits(const Tensor& final_hidden);

  const LlamaModelConfig& config() const;
  const ModelMemoryStats& memory_stats() const;
  int runtime_max_seq_len() const;

private:
  LlamaModel() = default;

  void upload_token_ids(const std::vector<int32_t>& token_ids);
  void capture_cache_checkpoints(
      const LlamaKVCache& cache,
      FullModelCheckpoints& checkpoints) const;

  LlamaModelConfig config_;
  int runtime_max_seq_len_ = 0;
  Tensor embedding_weight_;
  std::vector<std::unique_ptr<TransformerBlockLayer>> layers_;
  Tensor final_norm_weight_;
  Tensor lm_head_weight_;
  std::shared_ptr<RopeCache> rope_cache_;

  // shared_ptr<void> 配合 cudaFree deleter，保证模型 move 后设备 ID buffer 仍只释放一次。
  std::shared_ptr<void> token_ids_storage_;
  int32_t* token_ids_device_ = nullptr;
  ModelMemoryStats memory_stats_;
};
