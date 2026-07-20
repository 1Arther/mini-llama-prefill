#pragma once

#include "llama_model.h"

#include <cstdint>
#include <string>
#include <vector>

struct GenerationResult {
  std::vector<int32_t> prompt_ids;
  std::vector<int32_t> generated_ids;
  bool stopped_on_eos = false;
  float prefill_ms = 0.0f;
  std::vector<float> decode_ms;
  double peak_gpu_memory_mb = 0.0;
  int final_cache_length = 0;
  size_t cuda_mallocs_during_inference = 0;
  size_t cuda_frees_during_inference = 0;
};

/** @brief 在 LlamaModel 之上实现严格 greedy 的 CausalLM 生成时序。 */
class LlamaForCausalLM {
public:
  static LlamaForCausalLM load(
      const std::string& model_dir,
      int max_seq_len,
      DType runtime_dtype = DType::Float32);

  GenerationResult generate(
      const std::vector<int32_t>& prompt_ids,
      int max_new_tokens,
      bool dump_checkpoints,
      const std::string& output_dir);

  const LlamaModel& model() const;

private:
  explicit LlamaForCausalLM(LlamaModel model);
  LlamaModel model_;
};
