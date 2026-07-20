#include "llama_causal_lm.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct Args {
  std::string model_dir;
  std::string input_ids;
  int max_new_tokens = 16;
  int max_seq_len = 256;
  std::string output;
  DType dtype = DType::Float32;
  bool dump_checkpoints = false;
};

void usage(const char* program) {
  std::cerr
      << "Usage: " << program << " --model-dir DIR --input-ids FILE --output DIR\n"
      << "       [--dtype fp32|bf16] [--max-new-tokens N] [--max-seq-len N]"
         " [--dump-checkpoints]\n";
}

Args parse_args(int argc, char** argv) {
  Args args;
  for (int i = 1; i < argc; ++i) {
    const std::string value = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error(value + " requires a value");
      return argv[++i];
    };
    if (value == "--model-dir") args.model_dir = next();
    else if (value == "--input-ids") args.input_ids = next();
    else if (value == "--max-new-tokens") args.max_new_tokens = std::stoi(next());
    else if (value == "--max-seq-len") args.max_seq_len = std::stoi(next());
    else if (value == "--output") args.output = next();
    else if (value == "--dtype") args.dtype = parse_dtype(next());
    else if (value == "--dump-checkpoints") args.dump_checkpoints = true;
    else if (value == "--help") {
      usage(argv[0]);
      std::exit(0);
    } else {
      throw std::runtime_error("unknown argument: " + value);
    }
  }
  if (args.model_dir.empty() || args.input_ids.empty() || args.output.empty()) {
    throw std::runtime_error("--model-dir, --input-ids and --output are required");
  }
  return args;
}

std::vector<int32_t> read_ids(const fs::path& path) {
  std::ifstream input(path);
  if (!input) throw std::runtime_error("failed to open input IDs: " + path.string());
  std::vector<int32_t> ids;
  long long value = 0;
  while (input >> value) {
    if (value < 0 || value > std::numeric_limits<int32_t>::max()) {
      throw std::runtime_error("input token ID does not fit int32");
    }
    ids.push_back(static_cast<int32_t>(value));
  }
  if (!input.eof()) throw std::runtime_error("input IDs file contains invalid text");
  if (ids.empty()) throw std::runtime_error("input IDs file is empty");
  return ids;
}

void write_ids(const fs::path& path, const std::vector<int32_t>& ids) {
  std::ofstream output(path);
  if (!output) throw std::runtime_error("failed to write IDs: " + path.string());
  for (size_t i = 0; i < ids.size(); ++i) {
    if (i) output << ' ';
    output << ids[i];
  }
  output << '\n';
}

std::string json_ids(const std::vector<int32_t>& ids) {
  std::ostringstream out;
  out << '[';
  for (size_t i = 0; i < ids.size(); ++i) {
    if (i) out << ',';
    out << ids[i];
  }
  out << ']';
  return out.str();
}

double mean(const std::vector<float>& values) {
  if (values.empty()) return 0.0;
  return std::accumulate(values.begin(), values.end(), 0.0) / values.size();
}

double percentile50(std::vector<float> values) {
  if (values.empty()) return 0.0;
  std::sort(values.begin(), values.end());
  const size_t n = values.size();
  return n % 2 ? values[n / 2] : 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Args args = parse_args(argc, argv);
    if (args.max_new_tokens <= 0 || args.max_seq_len <= 0) {
      throw std::runtime_error("max-new-tokens and max-seq-len must be positive");
    }
    const std::vector<int32_t> prompt_ids = read_ids(args.input_ids);
    fs::create_directories(args.output);

    const auto load_start = std::chrono::steady_clock::now();
    LlamaForCausalLM runtime = LlamaForCausalLM::load(
        args.model_dir, args.max_seq_len, args.dtype);
    const auto load_end = std::chrono::steady_clock::now();
    const double load_ms = std::chrono::duration<double, std::milli>(
        load_end - load_start).count();

    GenerationResult result = runtime.generate(
        prompt_ids, args.max_new_tokens, args.dump_checkpoints, args.output);
    std::vector<int32_t> all_ids = result.prompt_ids;
    all_ids.insert(all_ids.end(), result.generated_ids.begin(), result.generated_ids.end());
    write_ids(fs::path(args.output) / "prompt_ids.txt", result.prompt_ids);
    write_ids(fs::path(args.output) / "generated_ids.txt", result.generated_ids);
    write_ids(fs::path(args.output) / "all_ids.txt", all_ids);

    const double decode_mean = mean(result.decode_ms);
    const double decode_p50 = percentile50(result.decode_ms);
    const double decode_min = result.decode_ms.empty()
        ? 0.0 : *std::min_element(result.decode_ms.begin(), result.decode_ms.end());
    const double decode_max = result.decode_ms.empty()
        ? 0.0 : *std::max_element(result.decode_ms.begin(), result.decode_ms.end());
    const auto& cfg = runtime.model().config();
    const auto& memory = runtime.model().memory_stats();

    std::ofstream metrics(fs::path(args.output) / "metrics.json");
    metrics << std::fixed << std::setprecision(6)
            << "{\n"
            << "  \"model\": \"" << cfg.model_name << "\",\n"
            << "  \"dtype\": \"" << dtype_name(cfg.compute_dtype) << "\",\n"
            << "  \"prompt_length\": " << result.prompt_ids.size() << ",\n"
            << "  \"max_new_tokens\": " << args.max_new_tokens << ",\n"
            << "  \"generated_ids\": " << json_ids(result.generated_ids) << ",\n"
            << "  \"stopped_on_eos\": " << (result.stopped_on_eos ? "true" : "false") << ",\n"
            << "  \"model_load_ms\": " << load_ms << ",\n"
            << "  \"prefill_ms\": " << result.prefill_ms << ",\n"
            << "  \"prefill_tokens_per_second\": "
            << (1000.0 * result.prompt_ids.size() / result.prefill_ms) << ",\n"
            << "  \"decode_step_ms\": [";
    for (size_t i = 0; i < result.decode_ms.size(); ++i) {
      if (i) metrics << ',';
      metrics << result.decode_ms[i];
    }
    metrics << "],\n"
            << "  \"mean_decode_ms\": " << decode_mean << ",\n"
            << "  \"p50_decode_ms\": " << decode_p50 << ",\n"
            << "  \"min_decode_ms\": " << decode_min << ",\n"
            << "  \"max_decode_ms\": " << decode_max << ",\n"
            << "  \"decode_tokens_per_second\": "
            << (decode_mean > 0.0 ? 1000.0 / decode_mean : 0.0) << ",\n"
            << "  \"peak_gpu_memory_mb\": " << result.peak_gpu_memory_mb << ",\n"
            << "  \"embedding_mb\": " << memory.embedding_mb << ",\n"
            << "  \"decoder_layers_mb\": " << memory.decoder_layers_mb << ",\n"
            << "  \"final_norm_mb\": " << memory.final_norm_mb << ",\n"
            << "  \"lm_head_mb\": " << memory.lm_head_mb << ",\n"
            << "  \"total_weights_mb\": " << memory.total_weights_mb << ",\n"
            << "  \"rope_cache_mb\": " << memory.rope_cache_mb << ",\n"
            << "  \"decode_workspace_mb\": " << memory.decode_workspace_mb << ",\n"
            << "  \"kv_cache_mb\": " << memory.kv_cache_mb << ",\n"
            << "  \"final_cache_length\": " << result.final_cache_length << ",\n"
            << "  \"cuda_mallocs_during_inference\": "
            << result.cuda_mallocs_during_inference << ",\n"
            << "  \"cuda_frees_during_inference\": "
            << result.cuda_frees_during_inference << "\n"
            << "}\n";

    if (args.dump_checkpoints) {
      std::ofstream meta(fs::path(args.output) / "meta.json");
      meta << "{\n"
           << "  \"model\": \"" << cfg.model_name << "\",\n"
           << "  \"dtype\": \"" << dtype_name(cfg.compute_dtype) << "\",\n"
           << "  \"prompt_ids\": " << json_ids(result.prompt_ids) << ",\n"
           << "  \"generated_ids\": " << json_ids(result.generated_ids) << ",\n"
           << "  \"num_layers\": " << cfg.num_layers << ",\n"
           << "  \"hidden_size\": " << cfg.hidden_size << ",\n"
           << "  \"q_heads\": " << cfg.num_q_heads << ",\n"
           << "  \"kv_heads\": " << cfg.num_kv_heads << ",\n"
           << "  \"head_dim\": " << cfg.head_dim << ",\n"
           << "  \"checkpoint_layers\": [0," << cfg.num_layers / 2 << ','
           << cfg.num_layers - 1 << "],\n"
           << "  \"cache_layout\": \"[KVH,current_len,D]\"\n"
           << "}\n";
    }

    std::cout << std::fixed << std::setprecision(3)
              << "Model: " << cfg.model_name << '\n'
              << "Prompt length: " << result.prompt_ids.size() << '\n'
              << "Max new tokens: " << args.max_new_tokens << '\n'
              << "Generated token IDs: " << json_ids(result.generated_ids) << '\n'
              << "Stopped on EOS: " << (result.stopped_on_eos ? "yes" : "no") << '\n'
              << "Model load time: " << load_ms << " ms\n"
              << "Prefill latency: " << result.prefill_ms << " ms\n"
              << "Prefill tokens/s: " << 1000.0 * result.prompt_ids.size() / result.prefill_ms << '\n'
              << "Decode step latencies: ";
    for (float value : result.decode_ms) std::cout << value << ' ';
    std::cout << "ms\nMean decode latency: " << decode_mean
              << " ms\nDecode tokens/s: " << (decode_mean > 0.0 ? 1000.0 / decode_mean : 0.0)
              << "\nPeak GPU memory: " << result.peak_gpu_memory_mb << " MiB\n";
    std::cout << "cudaMalloc calls during measured inference: "
              << result.cuda_mallocs_during_inference << '\n'
              << "cudaFree calls during measured inference: "
              << result.cuda_frees_during_inference << '\n'
              << "Final KV cache length: " << result.final_cache_length << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    usage(argv[0]);
    return 1;
  }
}
