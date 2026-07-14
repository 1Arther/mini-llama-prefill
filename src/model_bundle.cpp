#include "model_bundle.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;

namespace {

std::string trim(const std::string& s) {
  size_t b = 0;
  while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  size_t e = s.size();
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return s.substr(b, e - b);
}

std::map<std::string, std::string> read_cfg(const fs::path& path) {
  std::ifstream f(path);
  if (!f) {
    throw std::runtime_error("failed to open manifest.cfg: " + path.string());
  }
  std::map<std::string, std::string> kv;
  std::string line;
  int lineno = 0;
  while (std::getline(f, line)) {
    ++lineno;
    line = trim(line);
    if (line.empty() || line[0] == '#') continue;
    const size_t pos = line.find('=');
    if (pos == std::string::npos) {
      throw std::runtime_error("manifest.cfg line " + std::to_string(lineno) +
                               " is not key=value");
    }
    std::string key = trim(line.substr(0, pos));
    std::string value = trim(line.substr(pos + 1));
    if (key.empty()) {
      throw std::runtime_error("manifest.cfg line " + std::to_string(lineno) +
                               " has empty key");
    }
    if (!kv.emplace(key, value).second) {
      throw std::runtime_error("duplicate manifest.cfg key: " + key);
    }
  }
  return kv;
}

int parse_int(const std::map<std::string, std::string>& kv, const std::string& k) {
  auto it = kv.find(k);
  if (it == kv.end()) throw std::runtime_error("missing manifest key: " + k);
  size_t pos = 0;
  int v = std::stoi(it->second, &pos);
  if (pos != it->second.size()) throw std::runtime_error("invalid int key: " + k);
  return v;
}

float parse_float(const std::map<std::string, std::string>& kv, const std::string& k) {
  auto it = kv.find(k);
  if (it == kv.end()) throw std::runtime_error("missing manifest key: " + k);
  size_t pos = 0;
  float v = std::stof(it->second, &pos);
  if (pos != it->second.size()) throw std::runtime_error("invalid float key: " + k);
  return v;
}

std::string parse_str(const std::map<std::string, std::string>& kv, const std::string& k) {
  auto it = kv.find(k);
  if (it == kv.end()) throw std::runtime_error("missing manifest key: " + k);
  return it->second;
}

RopeStyle parse_rope_style(const std::string& s) {
  if (s == "adjacent_pairs" || s == "AdjacentPairs") return RopeStyle::AdjacentPairs;
  if (s == "llama_half_split" || s == "LlamaHalfSplit") return RopeStyle::LlamaHalfSplit;
  throw std::runtime_error("unsupported rope_style: " + s);
}

std::vector<float> read_float_bin(const fs::path& path, size_t expected_numel) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("failed to open bin file: " + path.string());
  const std::streamsize bytes = f.tellg();
  const std::streamsize expected = static_cast<std::streamsize>(expected_numel * sizeof(float));
  if (bytes != expected) {
    throw std::runtime_error("bin size mismatch for " + path.string() +
                             ": got " + std::to_string(bytes) +
                             " bytes, expected " + std::to_string(expected));
  }
  f.seekg(0);
  std::vector<float> data(expected_numel);
  f.read(reinterpret_cast<char*>(data.data()), bytes);
  if (!f) throw std::runtime_error("failed to read bin file: " + path.string());
  return data;
}

void warn_unknown_keys(const std::map<std::string, std::string>& kv) {
  const std::set<std::string> known = {
      "model_name", "layer_index", "dtype", "batch", "prefill_len",
      "decode_steps", "hidden", "intermediate", "q_heads", "kv_heads",
      "head_dim", "group_size", "max_position_embeddings", "rope_theta",
      "rotary_dim", "rope_style", "rms_eps", "qkv_width"};
  for (const auto& item : kv) {
    if (!known.count(item.first)) {
      std::cerr << "warning: unknown manifest key ignored: " << item.first << "\n";
    }
  }
}

}  // namespace

LlamaLayerBundle load_llama_layer_bundle(const std::string& bundle_dir) {
  const fs::path root(bundle_dir);
  const auto kv = read_cfg(root / "manifest.cfg");
  warn_unknown_keys(kv);

  LlamaLayerBundle out;
  auto& c = out.config;
  c.model_name = parse_str(kv, "model_name");
  c.layer_index = parse_int(kv, "layer_index");
  c.dtype = parse_str(kv, "dtype");
  c.batch = parse_int(kv, "batch");
  c.prefill_len = parse_int(kv, "prefill_len");
  c.decode_steps = parse_int(kv, "decode_steps");
  c.hidden = parse_int(kv, "hidden");
  c.intermediate = parse_int(kv, "intermediate");
  c.q_heads = parse_int(kv, "q_heads");
  c.kv_heads = parse_int(kv, "kv_heads");
  c.head_dim = parse_int(kv, "head_dim");
  c.group_size = parse_int(kv, "group_size");
  c.max_position_embeddings = parse_int(kv, "max_position_embeddings");
  c.rope_theta = parse_float(kv, "rope_theta");
  c.rotary_dim = parse_int(kv, "rotary_dim");
  c.rope_style = parse_rope_style(parse_str(kv, "rope_style"));
  c.rms_eps = parse_float(kv, "rms_eps");
  c.qkv_width = parse_int(kv, "qkv_width");

  if (c.dtype != "float32") throw std::runtime_error("only float32 bundle is supported");
  if (c.hidden != c.q_heads * c.head_dim) throw std::runtime_error("hidden != q_heads * head_dim");
  if (c.group_size != c.q_heads / c.kv_heads) throw std::runtime_error("invalid group_size");
  if (c.qkv_width != c.hidden + 2 * c.kv_heads * c.head_dim) throw std::runtime_error("invalid qkv_width");

  auto& w = out.weights;
  w.rms1 = read_float_bin(root / "rms1.bin", c.hidden);
  w.rms2 = read_float_bin(root / "rms2.bin", c.hidden);
  w.wqkv = read_float_bin(root / "wqkv.bin", static_cast<size_t>(c.hidden) * c.qkv_width);
  w.wo = read_float_bin(root / "wo.bin", static_cast<size_t>(c.hidden) * c.hidden);
  w.wgate = read_float_bin(root / "wgate.bin", static_cast<size_t>(c.hidden) * c.intermediate);
  w.wup = read_float_bin(root / "wup.bin", static_cast<size_t>(c.hidden) * c.intermediate);
  w.wdown = read_float_bin(root / "wdown.bin", static_cast<size_t>(c.intermediate) * c.hidden);

  out.prefill_input = read_float_bin(root / "prefill_input.bin",
      static_cast<size_t>(c.batch) * c.prefill_len * c.hidden);
  for (int i = 0; i < c.decode_steps; ++i) {
    out.decode_inputs.push_back(read_float_bin(
        root / ("decode_input_" + std::to_string(i) + ".bin"),
        static_cast<size_t>(c.batch) * c.hidden));
  }
  return out;
}
