#include "llama_model_bundle.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;

namespace {

std::string trim(const std::string& value) {
  size_t begin = 0;
  while (begin < value.size() &&
         std::isspace(static_cast<unsigned char>(value[begin]))) {
    ++begin;
  }
  size_t end = value.size();
  while (end > begin &&
         std::isspace(static_cast<unsigned char>(value[end - 1]))) {
    --end;
  }
  return value.substr(begin, end - begin);
}

std::map<std::string, std::string> read_cfg(const fs::path& path) {
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error("failed to open full-model manifest: " + path.string());
  }

  std::map<std::string, std::string> values;
  std::string line;
  int line_number = 0;
  while (std::getline(input, line)) {
    ++line_number;
    line = trim(line);
    if (line.empty() || line[0] == '#') {
      continue;
    }
    const size_t separator = line.find('=');
    if (separator == std::string::npos) {
      throw std::runtime_error(
          "manifest.cfg line " + std::to_string(line_number) + " is not key=value");
    }
    const std::string key = trim(line.substr(0, separator));
    const std::string value = trim(line.substr(separator + 1));
    if (key.empty() || value.empty()) {
      throw std::runtime_error(
          "manifest.cfg line " + std::to_string(line_number) + " has empty key/value");
    }
    if (!values.emplace(key, value).second) {
      throw std::runtime_error("duplicate manifest key: " + key);
    }
  }
  return values;
}

const std::string& required(
    const std::map<std::string, std::string>& values,
    const std::string& key) {
  const auto it = values.find(key);
  if (it == values.end()) {
    throw std::runtime_error("missing manifest key: " + key);
  }
  return it->second;
}

int parse_int(const std::map<std::string, std::string>& values, const std::string& key) {
  const std::string& text = required(values, key);
  size_t used = 0;
  long long parsed = 0;
  try {
    parsed = std::stoll(text, &used, 10);
  } catch (const std::exception&) {
    throw std::runtime_error("invalid integer manifest value for " + key + ": " + text);
  }
  if (used != text.size() || parsed < std::numeric_limits<int>::min() ||
      parsed > std::numeric_limits<int>::max()) {
    throw std::runtime_error("invalid integer manifest value for " + key + ": " + text);
  }
  return static_cast<int>(parsed);
}

float parse_float(const std::map<std::string, std::string>& values, const std::string& key) {
  const std::string& text = required(values, key);
  size_t used = 0;
  float parsed = 0.0f;
  try {
    parsed = std::stof(text, &used);
  } catch (const std::exception&) {
    throw std::runtime_error("invalid float manifest value for " + key + ": " + text);
  }
  if (used != text.size() || !std::isfinite(parsed)) {
    throw std::runtime_error("invalid float manifest value for " + key + ": " + text);
  }
  return parsed;
}

bool parse_bool(const std::map<std::string, std::string>& values, const std::string& key) {
  const std::string& text = required(values, key);
  if (text == "true") return true;
  if (text == "false") return false;
  throw std::runtime_error("invalid boolean manifest value for " + key + ": " + text);
}

RopeStyle parse_rope_style(const std::string& text) {
  if (text == "llama_half_split") return RopeStyle::LlamaHalfSplit;
  if (text == "adjacent_pairs") return RopeStyle::AdjacentPairs;
  throw std::runtime_error("unsupported rope_style: " + text);
}

std::string shape_string(const std::vector<int>& shape) {
  std::ostringstream out;
  out << '[';
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i) out << ',';
    out << shape[i];
  }
  out << ']';
  return out.str();
}

size_t checked_numel(const std::vector<int>& shape) {
  size_t result = 1;
  for (int dimension : shape) {
    if (dimension <= 0) {
      throw std::runtime_error("tensor shape dimensions must be positive");
    }
    if (result > std::numeric_limits<size_t>::max() / static_cast<size_t>(dimension)) {
      throw std::runtime_error("tensor shape numel overflow");
    }
    result *= static_cast<size_t>(dimension);
  }
  return result;
}

std::string layer_name(int index) {
  std::ostringstream out;
  out.width(3);
  out.fill('0');
  out << index;
  return out.str();
}

}  // namespace

HostTensorData load_llama_model_tensor(
    const LlamaModelBundle& bundle,
    const std::string& relative_path,
    const std::vector<int>& expected_shape) {
  const fs::path path = fs::path(bundle.root) / relative_path;
  const size_t numel = checked_numel(expected_shape);
  const uintmax_t expected_bytes = numel * dtype_size(bundle.config.compute_dtype);

  std::error_code ec;
  const uintmax_t actual_bytes = fs::file_size(path, ec);
  if (ec || actual_bytes != expected_bytes) {
    throw std::runtime_error(
        "model tensor size mismatch: path=" + path.string() +
        " expected_shape=" + shape_string(expected_shape) +
        " expected_bytes=" + std::to_string(expected_bytes) +
        " actual_bytes=" + (ec ? std::string("unavailable") : std::to_string(actual_bytes)));
  }

  std::ifstream input(path, std::ios::binary);
  HostTensorData values;
  values.dtype = bundle.config.compute_dtype;
  if (values.dtype == DType::Float32) {
    values.float_values.resize(numel);
  } else {
    values.bytes.resize(static_cast<size_t>(expected_bytes));
  }
  void* destination = values.dtype == DType::Float32
      ? static_cast<void*>(values.float_values.data())
      : static_cast<void*>(values.bytes.data());
  input.read(reinterpret_cast<char*>(destination),
             static_cast<std::streamsize>(expected_bytes));
  if (!input) {
    throw std::runtime_error("failed to read model tensor: " + path.string());
  }
  return values;
}

LlamaModelBundle load_llama_model_bundle(const std::string& model_dir) {
  const fs::path root = fs::absolute(model_dir);
  const auto values = read_cfg(root / "manifest.cfg");
  const std::set<std::string> known = {
      "model_name", "model_type", "dtype", "element_size", "vocab_size", "hidden_size",
      "intermediate_size", "num_layers", "q_heads", "kv_heads", "head_dim",
      "group_size", "max_position_embeddings", "rms_eps", "rope_theta",
      "rotary_dim", "rope_style", "hidden_act", "tie_word_embeddings",
      "bos_token_id", "eos_token_id", "pad_token_id", "pretraining_tp",
      "attention_bias", "mlp_bias"};
  for (const auto& item : values) {
    if (!known.count(item.first)) {
      throw std::runtime_error("unknown full-model manifest key: " + item.first);
    }
  }

  LlamaModelBundle bundle;
  bundle.root = root.string();
  auto& cfg = bundle.config;
  cfg.model_name = required(values, "model_name");
  cfg.model_type = required(values, "model_type");
  cfg.dtype = required(values, "dtype");
  cfg.compute_dtype = parse_dtype(cfg.dtype);
  cfg.hidden_act = required(values, "hidden_act");
  cfg.vocab_size = parse_int(values, "vocab_size");
  cfg.hidden_size = parse_int(values, "hidden_size");
  cfg.intermediate_size = parse_int(values, "intermediate_size");
  cfg.num_layers = parse_int(values, "num_layers");
  cfg.num_q_heads = parse_int(values, "q_heads");
  cfg.num_kv_heads = parse_int(values, "kv_heads");
  cfg.head_dim = parse_int(values, "head_dim");
  cfg.group_size = parse_int(values, "group_size");
  cfg.max_position_embeddings = parse_int(values, "max_position_embeddings");
  cfg.rms_eps = parse_float(values, "rms_eps");
  cfg.rope_theta = parse_float(values, "rope_theta");
  cfg.rotary_dim = parse_int(values, "rotary_dim");
  cfg.rope_style = parse_rope_style(required(values, "rope_style"));
  cfg.tie_word_embeddings = parse_bool(values, "tie_word_embeddings");
  cfg.bos_token_id = parse_int(values, "bos_token_id");
  cfg.eos_token_id = parse_int(values, "eos_token_id");
  cfg.pad_token_id = parse_int(values, "pad_token_id");
  cfg.pretraining_tp = parse_int(values, "pretraining_tp");
  cfg.attention_bias = parse_bool(values, "attention_bias");
  cfg.mlp_bias = parse_bool(values, "mlp_bias");

  if (cfg.model_type != "llama") throw std::runtime_error("only model_type=llama is supported");
  const int manifest_element_size = values.count("element_size")
      ? parse_int(values, "element_size")
      : 4;  // v10 FP32 manifest 没有该字段。
  if (manifest_element_size != static_cast<int>(dtype_size(cfg.compute_dtype))) {
    throw std::runtime_error("manifest element_size does not match dtype");
  }
  if (cfg.hidden_act != "silu") throw std::runtime_error("only hidden_act=silu is supported");
  if (cfg.pretraining_tp != 1) throw std::runtime_error("pretraining_tp must equal 1");
  if (cfg.attention_bias) throw std::runtime_error("attention_bias=true is unsupported");
  if (cfg.mlp_bias) throw std::runtime_error("mlp_bias=true is unsupported");
  if (cfg.vocab_size <= 0 || cfg.hidden_size <= 0 || cfg.intermediate_size <= 0 ||
      cfg.num_layers <= 0 || cfg.num_q_heads <= 0 || cfg.num_kv_heads <= 0 ||
      cfg.head_dim <= 0 || cfg.max_position_embeddings <= 0) {
    throw std::runtime_error("full-model dimensions must be positive");
  }
  if (cfg.hidden_size != cfg.num_q_heads * cfg.head_dim) {
    throw std::runtime_error("hidden_size != q_heads * head_dim");
  }
  if (cfg.num_q_heads % cfg.num_kv_heads != 0) {
    throw std::runtime_error("q_heads must be divisible by kv_heads");
  }
  if (cfg.group_size != cfg.num_q_heads / cfg.num_kv_heads) {
    throw std::runtime_error("group_size != q_heads / kv_heads");
  }
  if (cfg.rotary_dim <= 0 || cfg.rotary_dim % 2 != 0 || cfg.rotary_dim > cfg.head_dim) {
    throw std::runtime_error("rotary_dim must be even and within head_dim");
  }
  if (!(cfg.rms_eps > 0.0f) || !(cfg.rope_theta > 0.0f)) {
    throw std::runtime_error("rms_eps and rope_theta must be positive");
  }

  int layer_directories = 0;
  const fs::path layers_root = root / "layers";
  if (!fs::is_directory(layers_root)) {
    throw std::runtime_error("missing layers directory: " + layers_root.string());
  }
  for (const auto& entry : fs::directory_iterator(layers_root)) {
    if (entry.is_directory()) ++layer_directories;
  }
  if (layer_directories != cfg.num_layers) {
    throw std::runtime_error(
        "num_layers does not match layers/ directory count: expected " +
        std::to_string(cfg.num_layers) + ", got " + std::to_string(layer_directories));
  }
  for (int i = 0; i < cfg.num_layers; ++i) {
    if (!fs::is_directory(layers_root / layer_name(i))) {
      throw std::runtime_error("missing layer directory: " +
                               (layers_root / layer_name(i)).string());
    }
  }
  return bundle;
}

TransformerBlockWeights load_llama_model_layer_weights(
    const LlamaModelBundle& bundle,
    int layer_index) {
  const auto& cfg = bundle.config;
  if (layer_index < 0 || layer_index >= cfg.num_layers) {
    throw std::runtime_error("model layer index out of range");
  }
  const std::string prefix = "layers/" + layer_name(layer_index) + "/";
  const int qkv_width = cfg.hidden_size + 2 * cfg.num_kv_heads * cfg.head_dim;

  TransformerBlockWeights weights;
  weights.rms1 = load_llama_model_tensor(bundle, prefix + "rms1.bin", {cfg.hidden_size});
  weights.rms2 = load_llama_model_tensor(bundle, prefix + "rms2.bin", {cfg.hidden_size});
  weights.wqkv = load_llama_model_tensor(
      bundle, prefix + "wqkv.bin", {cfg.hidden_size, qkv_width});
  weights.wo = load_llama_model_tensor(
      bundle, prefix + "wo.bin", {cfg.hidden_size, cfg.hidden_size});
  weights.wgate = load_llama_model_tensor(
      bundle, prefix + "wgate.bin", {cfg.hidden_size, cfg.intermediate_size});
  weights.wup = load_llama_model_tensor(
      bundle, prefix + "wup.bin", {cfg.hidden_size, cfg.intermediate_size});
  weights.wdown = load_llama_model_tensor(
      bundle, prefix + "wdown.bin", {cfg.intermediate_size, cfg.hidden_size});
  return weights;
}
