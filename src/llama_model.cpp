#include "llama_model.h"

#include "cuda_context.h"
#include "ops.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace {

#define CHECK_CUDA_MODEL(call)                                                \
  do {                                                                        \
    const cudaError_t error = (call);                                          \
    if (error != cudaSuccess) {                                                \
      throw std::runtime_error(cudaGetErrorString(error));                     \
    }                                                                         \
  } while (0)

constexpr double kMiB = 1024.0 * 1024.0;

Tensor device_tensor(const std::vector<int>& shape, const HostTensorData& host) {
  Tensor tensor(shape, DeviceType::CUDA, host.dtype);
  if (tensor.numel() != host.size()) {
    throw std::runtime_error("model tensor host storage size mismatch");
  }
  tensor.from_host_bytes(host.data(), host.nbytes());
  return tensor;
}

HostTensorCheckpoint capture_tensor(const Tensor& tensor) {
  return HostTensorCheckpoint{tensor.shape(), tensor.dtype(), tensor.to_host_bytes()};
}

std::vector<int> checkpoint_layers(int num_layers) {
  std::vector<int> result = {0, num_layers / 2, num_layers - 1};
  std::sort(result.begin(), result.end());
  result.erase(std::unique(result.begin(), result.end()), result.end());
  return result;
}

bool should_capture_layer(int layer, int num_layers) {
  const auto selected = checkpoint_layers(num_layers);
  return std::find(selected.begin(), selected.end(), layer) != selected.end();
}

HostTensorCheckpoint capture_valid_cache(const Tensor& tensor, int valid_len) {
  const auto& shape = tensor.shape();
  if (shape.size() != 4 || shape[0] != 1) {
    throw std::runtime_error("full-model cache checkpoint expects B=1 BHSD tensor");
  }
  const int heads = shape[1];
  const int max_seq_len = shape[2];
  const int head_dim = shape[3];
  if (valid_len < 0 || valid_len > max_seq_len) {
    throw std::runtime_error("cache checkpoint valid length is out of range");
  }

  const std::vector<std::uint8_t> full = tensor.to_host_bytes();
  const size_t element_size = dtype_size(tensor.dtype());
  std::vector<std::uint8_t> packed(
      static_cast<size_t>(heads) * valid_len * head_dim * element_size);
  for (int head = 0; head < heads; ++head) {
    const size_t source = static_cast<size_t>(head) * max_seq_len * head_dim * element_size;
    const size_t destination = static_cast<size_t>(head) * valid_len * head_dim * element_size;
    const size_t copy_bytes = static_cast<size_t>(valid_len) * head_dim * element_size;
    std::memcpy(packed.data() + destination, full.data() + source, copy_bytes);
  }
  return HostTensorCheckpoint{
      {heads, valid_len, head_dim}, tensor.dtype(), std::move(packed)};
}

double bytes_to_mb(size_t bytes) { return static_cast<double>(bytes) / kMiB; }

}  // namespace

LlamaModel LlamaModel::load_from_bundle(
    const std::string& model_dir,
    int runtime_max_seq_len,
    DType runtime_dtype) {
  // 提前创建全局 cuBLAS handle，使 lazy init 不污染随后记录的推理延迟。
  (void)CudaContext::instance();
  LlamaModelBundle bundle = load_llama_model_bundle(model_dir);
  const auto& cfg = bundle.config;
  if (cfg.compute_dtype != runtime_dtype) {
    throw std::runtime_error(
        std::string("runtime dtype ") + dtype_name(runtime_dtype) +
        " does not match bundle dtype " + dtype_name(cfg.compute_dtype));
  }
  if (runtime_max_seq_len <= 0 || runtime_max_seq_len > cfg.max_position_embeddings) {
    throw std::runtime_error(
        "runtime max sequence length must be within model max_position_embeddings");
  }

  LlamaModel model;
  model.config_ = cfg;
  model.runtime_max_seq_len_ = runtime_max_seq_len;

  size_t free_before = 0;
  size_t total_before = 0;
  CHECK_CUDA_MODEL(cudaMemGetInfo(&free_before, &total_before));
  model.memory_stats_.gpu_free_before_mb = bytes_to_mb(free_before);

  // 顶层权重也逐文件读取、上传、释放 host vector。
  {
    auto host = load_llama_model_tensor(
        bundle, "embed_tokens.bin", {cfg.vocab_size, cfg.hidden_size});
    model.embedding_weight_ = device_tensor({cfg.vocab_size, cfg.hidden_size}, host);
    model.memory_stats_.embedding_mb = bytes_to_mb(host.nbytes());
  }
  {
    auto host = load_llama_model_tensor(bundle, "final_norm.bin", {cfg.hidden_size});
    model.final_norm_weight_ = device_tensor({cfg.hidden_size}, host);
    model.memory_stats_.final_norm_mb = bytes_to_mb(host.nbytes());
  }
  if (!cfg.tie_word_embeddings) {
    auto host = load_llama_model_tensor(
        bundle, "lm_head.bin", {cfg.hidden_size, cfg.vocab_size});
    model.lm_head_weight_ = device_tensor({cfg.hidden_size, cfg.vocab_size}, host);
    model.memory_stats_.lm_head_mb = bytes_to_mb(host.nbytes());
  }

  model.rope_cache_ = std::make_shared<RopeCache>(
      runtime_max_seq_len,
      cfg.rotary_dim,
      cfg.rope_theta,
      cfg.rope_style,
      DeviceType::CUDA);
  model.memory_stats_.rope_cache_mb = bytes_to_mb(
      static_cast<size_t>(runtime_max_seq_len) * cfg.rotary_dim * sizeof(float));

  TransformerBlockConfig block_cfg;
  block_cfg.batch = 1;
  block_cfg.seq_len = 1;  // Prefill 实际 T 从输入 shape 动态读取。
  block_cfg.hidden = cfg.hidden_size;
  block_cfg.num_q_heads = cfg.num_q_heads;
  block_cfg.num_kv_heads = cfg.num_kv_heads;
  block_cfg.intermediate = cfg.intermediate_size;
  block_cfg.eps = cfg.rms_eps;
  block_cfg.max_seq_len = runtime_max_seq_len;
  block_cfg.rotary_dim = cfg.rotary_dim;
  block_cfg.rope_theta = cfg.rope_theta;
  block_cfg.rope_style = cfg.rope_style;
  block_cfg.device = DeviceType::CUDA;
  block_cfg.compute_dtype = cfg.compute_dtype;

  model.layers_.reserve(static_cast<size_t>(cfg.num_layers));
  size_t decoder_weight_bytes = 0;
  for (int layer = 0; layer < cfg.num_layers; ++layer) {
    // 临时 TransformerBlockWeights 在本次循环末尾销毁，不累计 1.1B host 参数。
    TransformerBlockWeights weights = load_llama_model_layer_weights(bundle, layer);
    decoder_weight_bytes +=
        weights.rms1.nbytes() + weights.rms2.nbytes() + weights.wqkv.nbytes() +
        weights.wo.nbytes() + weights.wgate.nbytes() + weights.wup.nbytes() +
        weights.wdown.nbytes();
    model.layers_.push_back(std::make_unique<TransformerBlockLayer>(
        block_cfg, weights, model.rope_cache_));
    std::cout << "Loaded decoder layer " << layer + 1 << '/' << cfg.num_layers << "\n";
  }
  model.memory_stats_.decoder_layers_mb = bytes_to_mb(decoder_weight_bytes);

  const int splits = (runtime_max_seq_len + 127) / 128;
  const size_t workspace_floats_per_layer =
      static_cast<size_t>(2) * cfg.num_q_heads * runtime_max_seq_len +
      static_cast<size_t>(2) * cfg.num_q_heads * splits +
      static_cast<size_t>(cfg.num_q_heads) * splits * cfg.head_dim;
  model.memory_stats_.decode_workspace_mb = bytes_to_mb(
      workspace_floats_per_layer * cfg.num_layers * sizeof(float));
  model.memory_stats_.kv_cache_mb = bytes_to_mb(
      static_cast<size_t>(2) * cfg.num_layers * cfg.num_kv_heads *
      runtime_max_seq_len * cfg.head_dim * dtype_size(cfg.compute_dtype));

  void* token_storage = nullptr;
  CHECK_CUDA_MODEL(cudaMalloc(
      &token_storage, static_cast<size_t>(runtime_max_seq_len) * sizeof(int32_t)));
  model.token_ids_storage_ = std::shared_ptr<void>(
      token_storage, [](void* pointer) { if (pointer) cudaFree(pointer); });
  model.token_ids_device_ = static_cast<int32_t*>(token_storage);

  model.memory_stats_.total_weights_mb =
      model.memory_stats_.embedding_mb + model.memory_stats_.decoder_layers_mb +
      model.memory_stats_.final_norm_mb + model.memory_stats_.lm_head_mb;

  size_t free_after = 0;
  size_t total_after = 0;
  CHECK_CUDA_MODEL(cudaMemGetInfo(&free_after, &total_after));
  model.memory_stats_.gpu_free_after_mb = bytes_to_mb(free_after);

  std::cout << "GPU memory before loading: " << model.memory_stats_.gpu_free_before_mb << " MiB free\n"
            << "Embedding: " << model.memory_stats_.embedding_mb << " MiB\n"
            << "Decoder layer weights: " << model.memory_stats_.decoder_layers_mb << " MiB\n"
            << "Final norm: " << model.memory_stats_.final_norm_mb << " MiB\n"
            << "LM head: " << model.memory_stats_.lm_head_mb << " MiB\n"
            << "Total weights: " << model.memory_stats_.total_weights_mb << " MiB\n"
            << "GPU memory after loading: " << model.memory_stats_.gpu_free_after_mb << " MiB free\n";
  return model;
}

void LlamaModel::upload_token_ids(const std::vector<int32_t>& token_ids) {
  if (token_ids.empty() || static_cast<int>(token_ids.size()) > runtime_max_seq_len_) {
    throw std::runtime_error("token ID count is empty or exceeds runtime capacity");
  }
  for (int32_t token_id : token_ids) {
    if (token_id < 0 || token_id >= config_.vocab_size) {
      throw std::runtime_error("token ID is outside [0, vocab_size)");
    }
  }
  CHECK_CUDA_MODEL(cudaMemcpy(
      token_ids_device_, token_ids.data(), token_ids.size() * sizeof(int32_t),
      cudaMemcpyHostToDevice));
}

Tensor LlamaModel::forward_prefill(
    const std::vector<int32_t>& token_ids,
    LlamaKVCache& cache,
    FullModelCheckpoints* checkpoints) {
  if (cache.num_layers() != config_.num_layers || cache.length() != 0) {
    throw std::runtime_error("Prefill requires an empty, correctly sized model KV Cache");
  }
  if (static_cast<int>(token_ids.size()) > cache.max_seq_len()) {
    throw std::runtime_error("prompt exceeds model KV Cache capacity");
  }

  upload_token_ids(token_ids);
  Tensor hidden = embedding_lookup_cuda_forward(
      embedding_weight_, token_ids_device_, static_cast<int>(token_ids.size()),
      config_.vocab_size, config_.hidden_size);
  if (checkpoints) checkpoints->embedding = capture_tensor(hidden);

  for (int layer = 0; layer < config_.num_layers; ++layer) {
    TransformerBlockOutput output = layers_[static_cast<size_t>(layer)]->
        forward_prefill_at_position(std::move(hidden), &cache.layer(layer), 0, false);
    hidden = std::move(output.y);
    if (checkpoints && should_capture_layer(layer, config_.num_layers)) {
      checkpoints->layer_outputs[layer] = capture_tensor(hidden);
    }
  }

  Tensor final_hidden = rmsnorm_cuda_forward(hidden, final_norm_weight_, config_.rms_eps);
  if (checkpoints) checkpoints->final_norm = capture_tensor(final_hidden);

  // 只有所有 Decoder 层和 final norm 都成功，才统一提交可见长度。
  cache.set_length_all(static_cast<int>(token_ids.size()));
  if (checkpoints) capture_cache_checkpoints(cache, *checkpoints);
  return final_hidden;
}

Tensor LlamaModel::forward_decode(
    int32_t token_id,
    LlamaKVCache& cache,
    FullModelCheckpoints* checkpoints) {
  const int position = cache.length();
  if (position <= 0 || position >= cache.max_seq_len()) {
    throw std::runtime_error("Decode requires non-empty cache with remaining capacity");
  }

  upload_token_ids({token_id});
  Tensor hidden = embedding_lookup_cuda_forward(
      embedding_weight_, token_ids_device_, 1, config_.vocab_size, config_.hidden_size);
  if (checkpoints) checkpoints->embedding = capture_tensor(hidden);

  for (int layer = 0; layer < config_.num_layers; ++layer) {
    TransformerDecodeOutput output = layers_[static_cast<size_t>(layer)]->
        forward_decode_at_position(std::move(hidden), cache.layer(layer), position, false);
    hidden = std::move(output.y);
    if (checkpoints && should_capture_layer(layer, config_.num_layers)) {
      checkpoints->layer_outputs[layer] = capture_tensor(hidden);
    }
  }

  Tensor final_hidden = rmsnorm_cuda_forward(hidden, final_norm_weight_, config_.rms_eps);
  if (checkpoints) checkpoints->final_norm = capture_tensor(final_hidden);

  cache.set_length_all(position + 1);
  if (checkpoints) capture_cache_checkpoints(cache, *checkpoints);
  return final_hidden;
}

Tensor LlamaModel::compute_last_token_logits(const Tensor& final_hidden) {
  Tensor last = last_row_cuda_forward(final_hidden);
  if (config_.tie_word_embeddings) {
    return gemm_cuda_forward_transpose_b(last, embedding_weight_);
  }
  return gemm_cuda_forward_fp32_output(last, lm_head_weight_);
}

void LlamaModel::capture_cache_checkpoints(
    const LlamaKVCache& cache,
    FullModelCheckpoints& checkpoints) const {
  cache.validate_consistent_lengths();
  checkpoints.cache_length = cache.length();
  for (int layer : checkpoint_layers(config_.num_layers)) {
    checkpoints.key_cache[layer] =
        capture_valid_cache(cache.layer(layer).key(), cache.length());
    checkpoints.value_cache[layer] =
        capture_valid_cache(cache.layer(layer).value(), cache.length());
  }
}

const LlamaModelConfig& LlamaModel::config() const { return config_; }
const ModelMemoryStats& LlamaModel::memory_stats() const { return memory_stats_; }
int LlamaModel::runtime_max_seq_len() const { return runtime_max_seq_len_; }
