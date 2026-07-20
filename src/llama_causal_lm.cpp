#include "llama_causal_lm.h"

#include "ops.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace fs = std::filesystem;

namespace {

#define CHECK_CUDA_LM(call)                                                   \
  do {                                                                        \
    const cudaError_t error = (call);                                          \
    if (error != cudaSuccess) {                                                \
      throw std::runtime_error(cudaGetErrorString(error));                     \
    }                                                                         \
  } while (0)

class EventPair {
public:
  EventPair() {
    CHECK_CUDA_LM(cudaEventCreate(&start_));
    CHECK_CUDA_LM(cudaEventCreate(&stop_));
  }
  ~EventPair() {
    cudaEventDestroy(start_);
    cudaEventDestroy(stop_);
  }
  void start() { CHECK_CUDA_LM(cudaEventRecord(start_)); }
  float stop() {
    CHECK_CUDA_LM(cudaEventRecord(stop_));
    CHECK_CUDA_LM(cudaEventSynchronize(stop_));
    float ms = 0.0f;
    CHECK_CUDA_LM(cudaEventElapsedTime(&ms, start_, stop_));
    return ms;
  }

private:
  cudaEvent_t start_{};
  cudaEvent_t stop_{};
};

HostTensorCheckpoint capture_tensor_local(const Tensor& tensor) {
  return HostTensorCheckpoint{tensor.shape(), tensor.dtype(), tensor.to_host_bytes()};
}

void write_checkpoint(const fs::path& path, const HostTensorCheckpoint& tensor) {
  fs::create_directories(path.parent_path());
  std::ofstream output(path, std::ios::binary);
  if (!output) throw std::runtime_error("failed to write checkpoint: " + path.string());
  output.write(reinterpret_cast<const char*>(tensor.bytes.data()),
               static_cast<std::streamsize>(tensor.bytes.size()));
}

std::string layer_file(int layer) {
  char buffer[32];
  std::snprintf(buffer, sizeof(buffer), "layer_%03d.bin", layer);
  return buffer;
}

void dump_step(const fs::path& root, const FullModelCheckpoints& checkpoints) {
  fs::create_directories(root);
  std::vector<std::pair<std::string, const HostTensorCheckpoint*>> tensors;
  tensors.emplace_back("embedding.bin", &checkpoints.embedding);
  for (const auto& item : checkpoints.layer_outputs) {
    tensors.emplace_back(layer_file(item.first), &item.second);
  }
  tensors.emplace_back("final_norm.bin", &checkpoints.final_norm);
  tensors.emplace_back("logits.bin", &checkpoints.logits);
  for (const auto& item : checkpoints.key_cache) {
    char name[64];
    std::snprintf(name, sizeof(name), "cache_k_layer_%03d.bin", item.first);
    tensors.emplace_back(name, &item.second);
  }
  for (const auto& item : checkpoints.value_cache) {
    char name[64];
    std::snprintf(name, sizeof(name), "cache_v_layer_%03d.bin", item.first);
    tensors.emplace_back(name, &item.second);
  }

  for (const auto& item : tensors) {
    write_checkpoint(root / item.first, *item.second);
  }

  std::ofstream manifest(root / "manifest.json");
  manifest << "{\n  \"tensors\": [\n";
  for (size_t i = 0; i < tensors.size(); ++i) {
    const auto& name = tensors[i].first;
    const auto& tensor = *tensors[i].second;
    manifest << "    {\"path\": \"" << name << "\", \"dtype\": \""
             << dtype_name(tensor.dtype) << "\", \"shape\": [";
    for (size_t d = 0; d < tensor.shape.size(); ++d) {
      if (d) manifest << ',';
      manifest << tensor.shape[d];
    }
    manifest << "], \"numel\": " << tensor.numel()
             << ", \"bytes\": " << tensor.bytes.size() << "}"
             << (i + 1 == tensors.size() ? "\n" : ",\n");
  }
  manifest << "  ]\n}\n";
  std::ofstream token(root / "next_token.txt");
  token << checkpoints.next_token << '\n';
}

double current_used_gpu_mb() {
  size_t free_bytes = 0;
  size_t total_bytes = 0;
  CHECK_CUDA_LM(cudaMemGetInfo(&free_bytes, &total_bytes));
  return static_cast<double>(total_bytes - free_bytes) / (1024.0 * 1024.0);
}

}  // namespace

LlamaForCausalLM::LlamaForCausalLM(LlamaModel model)
    : model_(std::move(model)) {}

LlamaForCausalLM LlamaForCausalLM::load(
    const std::string& model_dir,
    int max_seq_len,
    DType runtime_dtype) {
  return LlamaForCausalLM(
      LlamaModel::load_from_bundle(model_dir, max_seq_len, runtime_dtype));
}

GenerationResult LlamaForCausalLM::generate(
    const std::vector<int32_t>& prompt_ids,
    int max_new_tokens,
    bool dump_checkpoints,
    const std::string& output_dir) {
  if (prompt_ids.empty()) throw std::runtime_error("prompt must not be empty");
  if (max_new_tokens <= 0) throw std::runtime_error("max_new_tokens must be positive");
  if (static_cast<int>(prompt_ids.size()) + max_new_tokens > model_.runtime_max_seq_len()) {
    throw std::runtime_error("prompt_len + max_new_tokens exceeds runtime max_seq_len");
  }

  const auto& cfg = model_.config();
  GenerationResult result;
  result.prompt_ids = prompt_ids;
  result.peak_gpu_memory_mb = current_used_gpu_mb();
  EventPair timer;

  // 用完全相同的 prompt shape 预热所有 GEMM/kernel/临时 Tensor 尺寸，并在独立
  // cache 上走一次 Decode。该状态随后销毁，不会修改正式生成的 token 或 cache。
  {
    LlamaKVCache warmup_cache(
        cfg.num_layers, 1, cfg.num_kv_heads, model_.runtime_max_seq_len(),
        cfg.head_dim, DeviceType::CUDA, cfg.compute_dtype);
    Tensor warm_hidden = model_.forward_prefill(prompt_ids, warmup_cache, nullptr);
    Tensor warm_logits = model_.compute_last_token_logits(warm_hidden);
    const int32_t warm_token = argmax_cuda(warm_logits);
    Tensor warm_decode = model_.forward_decode(warm_token, warmup_cache, nullptr);
    Tensor warm_decode_logits = model_.compute_last_token_logits(warm_decode);
    (void)argmax_cuda(warm_decode_logits);
    CHECK_CUDA_LM(cudaDeviceSynchronize());
  }

  LlamaKVCache cache(
      cfg.num_layers, 1, cfg.num_kv_heads, model_.runtime_max_seq_len(),
      cfg.head_dim, DeviceType::CUDA, cfg.compute_dtype);
  const size_t allocations_before_inference = cuda_tensor_system_allocation_count();
  const size_t frees_before_inference = cuda_tensor_system_free_count();

  FullModelCheckpoints prefill_checkpoints;
  timer.start();
  Tensor hidden = model_.forward_prefill(
      prompt_ids, cache, dump_checkpoints ? &prefill_checkpoints : nullptr);
  Tensor logits = model_.compute_last_token_logits(hidden);
  const int32_t first_token = argmax_cuda(logits);
  result.prefill_ms = timer.stop();
  result.generated_ids.push_back(first_token);
  result.peak_gpu_memory_mb = std::max(result.peak_gpu_memory_mb, current_used_gpu_mb());

  if (dump_checkpoints) {
    prefill_checkpoints.logits = capture_tensor_local(logits);
    prefill_checkpoints.next_token = first_token;
    dump_step(fs::path(output_dir) / "prefill", prefill_checkpoints);
  }
  if (first_token == cfg.eos_token_id) {
    result.stopped_on_eos = true;
    result.final_cache_length = cache.length();
    result.cuda_mallocs_during_inference =
        cuda_tensor_system_allocation_count() - allocations_before_inference;
    result.cuda_frees_during_inference =
        cuda_tensor_system_free_count() - frees_before_inference;
    return result;
  }

  // g0 来自 Prefill logits；只有为了产生 g1 才把 g0 送入 Decode。
  while (static_cast<int>(result.generated_ids.size()) < max_new_tokens) {
    const int step = static_cast<int>(result.generated_ids.size()) - 1;
    const int32_t decode_input = result.generated_ids.back();
    FullModelCheckpoints decode_checkpoints;

    timer.start();
    Tensor decode_hidden = model_.forward_decode(
        decode_input, cache, dump_checkpoints ? &decode_checkpoints : nullptr);
    Tensor decode_logits = model_.compute_last_token_logits(decode_hidden);
    const int32_t next_token = argmax_cuda(decode_logits);
    result.decode_ms.push_back(timer.stop());
    result.generated_ids.push_back(next_token);
    result.peak_gpu_memory_mb = std::max(result.peak_gpu_memory_mb, current_used_gpu_mb());

    if (dump_checkpoints) {
      decode_checkpoints.logits = capture_tensor_local(decode_logits);
      decode_checkpoints.next_token = next_token;
      char directory[32];
      std::snprintf(directory, sizeof(directory), "decode_%03d", step);
      dump_step(fs::path(output_dir) / directory, decode_checkpoints);
    }
    if (next_token == cfg.eos_token_id) {
      result.stopped_on_eos = true;
      break;
    }
  }
  result.cuda_mallocs_during_inference =
      cuda_tensor_system_allocation_count() - allocations_before_inference;
  result.cuda_frees_during_inference =
      cuda_tensor_system_free_count() - frees_before_inference;
  result.final_cache_length = cache.length();
  return result;
}

const LlamaModel& LlamaForCausalLM::model() const { return model_; }
