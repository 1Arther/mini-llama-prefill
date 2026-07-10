#include "transformer_block.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#define CHECK_CUDA(call)                                                     \
  do {                                                                       \
    cudaError_t e = (call);                                                  \
    if (e != cudaSuccess) {                                                  \
      std::cerr << cudaGetErrorString(e) << "\n";                            \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)

namespace {

void print_usage(const char* argv0) {
  std::cerr
      << "Usage: " << argv0 << " [options]\n\n"
      << "Options:\n"
      << "  --batch N          batch size, default 1\n"
      << "  --seq-len N        prefill sequence length, default 16\n"
      << "  --hidden N         hidden size, default 64\n"
      << "  --q-heads N        query heads, default 4\n"
      << "  --kv-heads N       key/value heads, default 4\n"
      << "  --intermediate N   MLP intermediate size, default 128\n"
      << "  --max-seq-len N    RoPE cache max sequence length, default 16\n"
      << "  --help             show this message\n";
}

int parse_positive_int(const std::string& name, const std::string& value) {
  try {
    size_t pos = 0;
    const int parsed = std::stoi(value, &pos);
    if (pos != value.size()) {
      throw std::invalid_argument("trailing characters");
    }
    return parsed;
  } catch (const std::exception&) {
    throw std::runtime_error(name + " expects an integer value, got: " + value);
  }
}

TransformerBlockConfig parse_args(int argc, char** argv) {
  TransformerBlockConfig cfg;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help") {
      print_usage(argv[0]);
      std::exit(0);
    }

    auto need_value = [&](const std::string& name) -> std::string {
      if (i + 1 >= argc) {
        throw std::runtime_error(name + " requires a value");
      }
      return argv[++i];
    };

    if (arg == "--batch") {
      cfg.batch = parse_positive_int(arg, need_value(arg));
    } else if (arg == "--seq-len") {
      cfg.seq_len = parse_positive_int(arg, need_value(arg));
    } else if (arg == "--hidden") {
      cfg.hidden = parse_positive_int(arg, need_value(arg));
    } else if (arg == "--q-heads") {
      cfg.num_q_heads = parse_positive_int(arg, need_value(arg));
    } else if (arg == "--kv-heads") {
      cfg.num_kv_heads = parse_positive_int(arg, need_value(arg));
    } else if (arg == "--intermediate") {
      cfg.intermediate = parse_positive_int(arg, need_value(arg));
    } else if (arg == "--max-seq-len") {
      cfg.max_seq_len = parse_positive_int(arg, need_value(arg));
    } else {
      throw std::runtime_error("unknown argument: " + arg);
    }
  }
  return cfg;
}

void validate_config(const TransformerBlockConfig& cfg) {
  auto require_positive = [](int value, const char* name) {
    if (value <= 0) {
      throw std::runtime_error(std::string(name) + " must be > 0");
    }
  };

  require_positive(cfg.batch, "batch");
  require_positive(cfg.seq_len, "seq_len");
  require_positive(cfg.hidden, "hidden");
  require_positive(cfg.num_q_heads, "q_heads");
  require_positive(cfg.num_kv_heads, "kv_heads");
  require_positive(cfg.intermediate, "intermediate");
  require_positive(cfg.max_seq_len, "max_seq_len");

  if (cfg.hidden % cfg.num_q_heads != 0) {
    throw std::runtime_error("hidden must be divisible by q_heads");
  }
  if (cfg.num_q_heads % cfg.num_kv_heads != 0) {
    throw std::runtime_error("q_heads must be divisible by kv_heads");
  }

  const int head_dim = cfg.hidden / cfg.num_q_heads;
  if (head_dim % 2 != 0) {
    throw std::runtime_error("head_dim must be even for RoPE");
  }
  if (cfg.max_seq_len < cfg.seq_len) {
    throw std::runtime_error("max_seq_len must be >= seq_len");
  }
}

std::vector<float> random_vec(size_t n, float scale, int seed_offset) {
  std::mt19937 gen(1234 + seed_offset + static_cast<int>(n));
  std::uniform_real_distribution<float> dist(-scale, scale);
  std::vector<float> v(n);
  for (auto& x : v) {
    x = dist(gen);
  }
  return v;
}

void write_bin(const std::string& path, const std::vector<float>& v) {
  std::ofstream f(path, std::ios::binary);
  if (!f) {
    throw std::runtime_error("failed to open output file: " + path);
  }
  f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
}

void dump_tensor(const std::string& path, const Tensor& t) {
  write_bin(path, t.to_host());
}

void write_meta(const TransformerBlockConfig& cfg) {
  const int D = cfg.hidden / cfg.num_q_heads;
  const int group_size = cfg.num_q_heads / cfg.num_kv_heads;
  std::ofstream meta("artifacts/meta.json");
  if (!meta) {
    throw std::runtime_error("failed to open artifacts/meta.json");
  }
  meta
      << "{\n"
      << "  \"B\": " << cfg.batch << ",\n"
      << "  \"T\": " << cfg.seq_len << ",\n"
      << "  \"H\": " << cfg.hidden << ",\n"
      << "  \"q_heads\": " << cfg.num_q_heads << ",\n"
      << "  \"kv_heads\": " << cfg.num_kv_heads << ",\n"
      << "  \"D\": " << D << ",\n"
      << "  \"group_size\": " << group_size << ",\n"
      << "  \"I\": " << cfg.intermediate << ",\n"
      << "  \"max_seq_len\": " << cfg.max_seq_len << ",\n"
      << "  \"eps\": " << cfg.eps << "\n"
      << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    CHECK_CUDA(cudaSetDevice(0));
    TransformerBlockConfig cfg = parse_args(argc, argv);
    validate_config(cfg);

    const int rows = cfg.batch * cfg.seq_len;
    const int D = cfg.hidden / cfg.num_q_heads;
    const int group_size = cfg.num_q_heads / cfg.num_kv_heads;
    const int qkv_width = cfg.hidden + 2 * cfg.num_kv_heads * D;

    std::cout
        << "Mini LLaMA Prefill config:\n"
        << "  B=" << cfg.batch << "\n"
        << "  T=" << cfg.seq_len << "\n"
        << "  H=" << cfg.hidden << "\n"
        << "  QH=" << cfg.num_q_heads << "\n"
        << "  KVH=" << cfg.num_kv_heads << "\n"
        << "  D=" << D << "\n"
        << "  group_size=" << group_size << "\n"
        << "  I=" << cfg.intermediate << "\n"
        << "  max_seq_len=" << cfg.max_seq_len << "\n";

    TransformerBlockWeights w;
    w.rms1.resize(cfg.hidden);
    w.rms2.resize(cfg.hidden);
    for (int i = 0; i < cfg.hidden; ++i) {
      w.rms1[i] = 1.0f + 0.01f * std::sin(static_cast<float>(i));
      w.rms2[i] = 1.0f + 0.01f * std::cos(static_cast<float>(i));
    }

    w.wqkv = random_vec(static_cast<size_t>(cfg.hidden) * qkv_width, 0.02f, 1);
    w.wo = random_vec(static_cast<size_t>(cfg.hidden) * cfg.hidden, 0.02f, 2);
    w.wgate = random_vec(static_cast<size_t>(cfg.hidden) * cfg.intermediate, 0.02f, 3);
    w.wup = random_vec(static_cast<size_t>(cfg.hidden) * cfg.intermediate, 0.02f, 4);
    w.wdown = random_vec(static_cast<size_t>(cfg.intermediate) * cfg.hidden, 0.02f, 5);

    std::vector<float> x_host = random_vec(static_cast<size_t>(rows) * cfg.hidden, 0.2f, 6);
    Tensor x({rows, cfg.hidden}, DeviceType::CUDA);
    x.from_host(x_host);

    TransformerBlockLayer block(cfg, w);
    TransformerBlockOutput out = block.forward_with_checkpoints(std::move(x));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::system("mkdir -p artifacts");
    write_bin("artifacts/x.bin", x_host);
    write_bin("artifacts/rms1.bin", w.rms1);
    write_bin("artifacts/rms2.bin", w.rms2);
    write_bin("artifacts/wqkv.bin", w.wqkv);
    write_bin("artifacts/wo.bin", w.wo);
    write_bin("artifacts/wgate.bin", w.wgate);
    write_bin("artifacts/wup.bin", w.wup);
    write_bin("artifacts/wdown.bin", w.wdown);

    dump_tensor("artifacts/qkv_cuda.bin", out.qkv);
    dump_tensor("artifacts/q_cuda.bin", out.q);
    dump_tensor("artifacts/k_cuda.bin", out.k);
    dump_tensor("artifacts/v_cuda.bin", out.v);
    dump_tensor("artifacts/attn_cuda.bin", out.attn);
    dump_tensor("artifacts/mlp_cuda.bin", out.mlp);
    dump_tensor("artifacts/block_cuda.bin", out.y);
    write_meta(cfg);

    std::cout << "wrote artifacts under artifacts/\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n\n";
    print_usage(argv[0]);
    return 1;
  }
}
