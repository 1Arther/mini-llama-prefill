#include "kv_cache.h"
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

struct DecodeConfig {
  TransformerBlockConfig block;
  int prefill_len = 16;
  int decode_steps = 2;
};

void print_usage(const char* argv0) {
  std::cerr
      << "Usage: " << argv0 << " [options]\n\n"
      << "Options:\n"
      << "  --batch N          default 1\n"
      << "  --prefill-len N    default 16\n"
      << "  --decode-steps N   default 2\n"
      << "  --hidden N         default 64\n"
      << "  --q-heads N        default 4\n"
      << "  --kv-heads N       default 4\n"
      << "  --intermediate N   default 128\n"
      << "  --max-seq-len N    default 128\n"
      << "  --help             show this message\n";
}

int parse_int(const std::string& name, const std::string& value) {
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

DecodeConfig parse_args(int argc, char** argv) {
  DecodeConfig cfg;
  cfg.block.seq_len = cfg.prefill_len;
  cfg.block.max_seq_len = 128;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help") {
      print_usage(argv[0]);
      std::exit(0);
    }
    auto need = [&](const std::string& name) -> std::string {
      if (i + 1 >= argc) {
        throw std::runtime_error(name + " requires a value");
      }
      return argv[++i];
    };

    if (arg == "--batch") {
      cfg.block.batch = parse_int(arg, need(arg));
    } else if (arg == "--prefill-len") {
      cfg.prefill_len = parse_int(arg, need(arg));
      cfg.block.seq_len = cfg.prefill_len;
    } else if (arg == "--decode-steps") {
      cfg.decode_steps = parse_int(arg, need(arg));
    } else if (arg == "--hidden") {
      cfg.block.hidden = parse_int(arg, need(arg));
    } else if (arg == "--q-heads") {
      cfg.block.num_q_heads = parse_int(arg, need(arg));
    } else if (arg == "--kv-heads") {
      cfg.block.num_kv_heads = parse_int(arg, need(arg));
    } else if (arg == "--intermediate") {
      cfg.block.intermediate = parse_int(arg, need(arg));
    } else if (arg == "--max-seq-len") {
      cfg.block.max_seq_len = parse_int(arg, need(arg));
    } else {
      throw std::runtime_error("unknown argument: " + arg);
    }
  }
  return cfg;
}

void validate_config(const DecodeConfig& cfg) {
  const auto& b = cfg.block;
  if (b.batch <= 0 || cfg.prefill_len <= 0 || cfg.decode_steps <= 0 ||
      b.hidden <= 0 || b.num_q_heads <= 0 || b.num_kv_heads <= 0 ||
      b.intermediate <= 0 || b.max_seq_len <= 0) {
    throw std::runtime_error("all shape values must be positive");
  }
  if (b.hidden % b.num_q_heads != 0) {
    throw std::runtime_error("hidden must be divisible by q_heads");
  }
  if (b.num_q_heads % b.num_kv_heads != 0) {
    throw std::runtime_error("q_heads must be divisible by kv_heads");
  }
  const int D = b.hidden / b.num_q_heads;
  if (D % 2 != 0) {
    throw std::runtime_error("head_dim must be even for RoPE");
  }
  if (cfg.prefill_len + cfg.decode_steps > b.max_seq_len) {
    throw std::runtime_error("prefill_len + decode_steps must be <= max_seq_len");
  }
}

std::vector<float> random_vec(size_t n, float scale, int seed_offset) {
  std::mt19937 gen(1234 + seed_offset + static_cast<int>(n));
  std::uniform_real_distribution<float> dist(-scale, scale);
  std::vector<float> v(n);
  for (float& x : v) {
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

void write_meta(const DecodeConfig& cfg) {
  const auto& b = cfg.block;
  const int D = b.hidden / b.num_q_heads;
  const int group_size = b.num_q_heads / b.num_kv_heads;
  std::ofstream meta("artifacts_decode/meta.json");
  if (!meta) {
    throw std::runtime_error("failed to open artifacts_decode/meta.json");
  }
  meta
      << "{\n"
      << "  \"B\": " << b.batch << ",\n"
      << "  \"prefill_len\": " << cfg.prefill_len << ",\n"
      << "  \"decode_steps\": " << cfg.decode_steps << ",\n"
      << "  \"H\": " << b.hidden << ",\n"
      << "  \"q_heads\": " << b.num_q_heads << ",\n"
      << "  \"kv_heads\": " << b.num_kv_heads << ",\n"
      << "  \"D\": " << D << ",\n"
      << "  \"group_size\": " << group_size << ",\n"
      << "  \"I\": " << b.intermediate << ",\n"
      << "  \"max_seq_len\": " << b.max_seq_len << ",\n"
      << "  \"eps\": " << b.eps << "\n"
      << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    CHECK_CUDA(cudaSetDevice(0));
    DecodeConfig run_cfg = parse_args(argc, argv);
    validate_config(run_cfg);
    TransformerBlockConfig& cfg = run_cfg.block;
    cfg.seq_len = run_cfg.prefill_len;

    const int B = cfg.batch;
    const int H = cfg.hidden;
    const int D = H / cfg.num_q_heads;
    const int qkv_width = H + 2 * cfg.num_kv_heads * D;

    std::cout << "Mini LLaMA Prefill+Decode config:\n"
              << "  B=" << B << "\n"
              << "  prefill_len=" << run_cfg.prefill_len << "\n"
              << "  decode_steps=" << run_cfg.decode_steps << "\n"
              << "  H=" << H << "\n"
              << "  QH=" << cfg.num_q_heads << "\n"
              << "  KVH=" << cfg.num_kv_heads << "\n"
              << "  D=" << D << "\n"
              << "  max_seq_len=" << cfg.max_seq_len << "\n";

    TransformerBlockWeights w;
    w.rms1.resize(H);
    w.rms2.resize(H);
    for (int i = 0; i < H; ++i) {
      w.rms1[i] = 1.0f + 0.01f * std::sin(static_cast<float>(i));
      w.rms2[i] = 1.0f + 0.01f * std::cos(static_cast<float>(i));
    }
    w.wqkv = random_vec(static_cast<size_t>(H) * qkv_width, 0.02f, 1);
    w.wo = random_vec(static_cast<size_t>(H) * H, 0.02f, 2);
    w.wgate = random_vec(static_cast<size_t>(H) * cfg.intermediate, 0.02f, 3);
    w.wup = random_vec(static_cast<size_t>(H) * cfg.intermediate, 0.02f, 4);
    w.wdown = random_vec(static_cast<size_t>(cfg.intermediate) * H, 0.02f, 5);

    std::system("rm -rf artifacts_decode && mkdir -p artifacts_decode");
    write_meta(run_cfg);
    write_bin("artifacts_decode/rms1.bin", w.rms1);
    write_bin("artifacts_decode/rms2.bin", w.rms2);
    write_bin("artifacts_decode/wqkv.bin", w.wqkv);
    write_bin("artifacts_decode/wo.bin", w.wo);
    write_bin("artifacts_decode/wgate.bin", w.wgate);
    write_bin("artifacts_decode/wup.bin", w.wup);
    write_bin("artifacts_decode/wdown.bin", w.wdown);

    TransformerBlockLayer block(cfg, w);
    KVCache cache(B, cfg.num_kv_heads, cfg.max_seq_len, D, cfg.device);

    const size_t prefill_numel = static_cast<size_t>(B) * run_cfg.prefill_len * H;
    std::vector<float> prefill_host = random_vec(prefill_numel, 0.2f, 6);
    Tensor prefill_x({B * run_cfg.prefill_len, H}, DeviceType::CUDA);
    prefill_x.from_host(prefill_host);
    write_bin("artifacts_decode/prefill_input.bin", prefill_host);

    std::cout << "Prefill length: " << run_cfg.prefill_len << "\n";
    TransformerBlockOutput prefill_out = block.forward_prefill(std::move(prefill_x), &cache);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::cout << "Cache length after prefill: " << cache.length() << "\n";

    dump_tensor("artifacts_decode/prefill_k_cuda.bin", prefill_out.k);
    dump_tensor("artifacts_decode/prefill_v_cuda.bin", prefill_out.v);
    dump_tensor("artifacts_decode/cache_k_after_prefill.bin", cache.key());
    dump_tensor("artifacts_decode/cache_v_after_prefill.bin", cache.value());

    for (int step = 0; step < run_cfg.decode_steps; ++step) {
      std::vector<float> decode_host = random_vec(static_cast<size_t>(B) * H, 0.2f, 100 + step);
      Tensor decode_x({B, H}, DeviceType::CUDA);
      decode_x.from_host(decode_host);
      write_bin("artifacts_decode/decode_input_" + std::to_string(step) + ".bin", decode_host);

      std::cout << "Decode step: " << step << "\n"
                << "Current position: " << cache.length() << "\n"
                << "Cache length before: " << cache.length() << "\n";
      TransformerDecodeOutput decode_out = block.forward_decode(std::move(decode_x), cache);
      CHECK_CUDA(cudaDeviceSynchronize());
      std::cout << "Cache length after: " << cache.length() << "\n";

      const std::string prefix = "artifacts_decode/decode_" + std::to_string(step);
      dump_tensor(prefix + "_qkv_cuda.bin", decode_out.qkv);
      dump_tensor(prefix + "_q_cuda.bin", decode_out.q);
      dump_tensor(prefix + "_k_cuda.bin", decode_out.k);
      dump_tensor(prefix + "_v_cuda.bin", decode_out.v);
      dump_tensor(prefix + "_attn_cuda.bin", decode_out.attn);
      dump_tensor(prefix + "_block_cuda.bin", decode_out.y);
      dump_tensor("artifacts_decode/cache_k_after_decode_" + std::to_string(step) + ".bin", cache.key());
      dump_tensor("artifacts_decode/cache_v_after_decode_" + std::to_string(step) + ".bin", cache.value());
    }

    std::cout << "wrote artifacts under artifacts_decode/\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n\n";
    print_usage(argv[0]);
    return 1;
  }
}
