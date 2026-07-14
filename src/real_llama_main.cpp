#include "kv_cache.h"
#include "model_bundle.h"

#include <cuda_runtime.h>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#define CHECK_CUDA(call)                                                     \
  do {                                                                       \
    cudaError_t e = (call);                                                  \
    if (e != cudaSuccess) {                                                  \
      throw std::runtime_error(cudaGetErrorString(e));                       \
    }                                                                        \
  } while (0)

namespace fs = std::filesystem;

namespace {

struct Args {
  std::string bundle;
  std::string output = "artifacts_real";
  bool prefill_only = false;
};

void usage(const char* argv0) {
  std::cerr << "Usage: " << argv0 << " --bundle DIR [--output DIR] [--prefill-only]\n";
}

Args parse_args(int argc, char** argv) {
  Args args;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--help") {
      usage(argv[0]);
      std::exit(0);
    } else if (a == "--bundle") {
      if (i + 1 >= argc) throw std::runtime_error("--bundle requires value");
      args.bundle = argv[++i];
    } else if (a == "--output") {
      if (i + 1 >= argc) throw std::runtime_error("--output requires value");
      args.output = argv[++i];
    } else if (a == "--prefill-only") {
      args.prefill_only = true;
    } else {
      throw std::runtime_error("unknown argument: " + a);
    }
  }
  if (args.bundle.empty()) throw std::runtime_error("--bundle is required");
  return args;
}

void write_bin(const fs::path& path, const std::vector<float>& data) {
  fs::create_directories(path.parent_path());
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("failed to open output: " + path.string());
  f.write(reinterpret_cast<const char*>(data.data()),
          static_cast<std::streamsize>(data.size() * sizeof(float)));
}

void dump_tensor(const fs::path& path, const Tensor& t) {
  write_bin(path, t.to_host());
}

const char* rope_style_name(RopeStyle style) {
  return style == RopeStyle::LlamaHalfSplit ? "llama_half_split" : "adjacent_pairs";
}

void write_meta(const fs::path& root, const LlamaLayerBundleConfig& c) {
  fs::create_directories(root);
  std::ofstream f(root / "meta.json");
  if (!f) throw std::runtime_error("failed to write meta.json");
  f << "{\n"
    << "  \"model_name\": \"" << c.model_name << "\",\n"
    << "  \"layer_index\": " << c.layer_index << ",\n"
    << "  \"B\": " << c.batch << ",\n"
    << "  \"prefill_len\": " << c.prefill_len << ",\n"
    << "  \"decode_steps\": " << c.decode_steps << ",\n"
    << "  \"H\": " << c.hidden << ",\n"
    << "  \"I\": " << c.intermediate << ",\n"
    << "  \"q_heads\": " << c.q_heads << ",\n"
    << "  \"kv_heads\": " << c.kv_heads << ",\n"
    << "  \"D\": " << c.head_dim << ",\n"
    << "  \"rotary_dim\": " << c.rotary_dim << ",\n"
    << "  \"rope_theta\": " << c.rope_theta << ",\n"
    << "  \"rope_style\": \"" << rope_style_name(c.rope_style) << "\",\n"
    << "  \"qk_checkpoint\": \"after_rope\"\n"
    << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    CHECK_CUDA(cudaSetDevice(0));
    Args args = parse_args(argc, argv);
    LlamaLayerBundle bundle = load_llama_layer_bundle(args.bundle);
    const auto& c = bundle.config;

    TransformerBlockConfig cfg;
    cfg.batch = c.batch;
    cfg.seq_len = c.prefill_len;
    cfg.hidden = c.hidden;
    cfg.num_q_heads = c.q_heads;
    cfg.num_kv_heads = c.kv_heads;
    cfg.intermediate = c.intermediate;
    cfg.eps = c.rms_eps;
    cfg.max_seq_len = c.max_position_embeddings;
    cfg.rotary_dim = c.rotary_dim;
    cfg.rope_theta = c.rope_theta;
    cfg.rope_style = c.rope_style;
    cfg.device = DeviceType::CUDA;

    const fs::path out_root(args.output);
    fs::remove_all(out_root);
    fs::create_directories(out_root);
    write_meta(out_root, c);

    TransformerBlockLayer block(cfg, bundle.weights);
    KVCache cache(c.batch, c.kv_heads, c.max_position_embeddings, c.head_dim, DeviceType::CUDA);

    Tensor prefill_x({c.batch * c.prefill_len, c.hidden}, DeviceType::CUDA);
    prefill_x.from_host(bundle.prefill_input);
    TransformerBlockOutput prefill = block.forward_prefill(std::move(prefill_x), &cache);
    CHECK_CUDA(cudaDeviceSynchronize());

    const fs::path pre = out_root / "prefill";
    dump_tensor(pre / "qkv_cuda.bin", prefill.qkv);
    dump_tensor(pre / "q_cuda.bin", prefill.q);
    dump_tensor(pre / "k_cuda.bin", prefill.k);
    dump_tensor(pre / "v_cuda.bin", prefill.v);
    dump_tensor(pre / "attn_cuda.bin", prefill.attn);
    dump_tensor(pre / "mlp_cuda.bin", prefill.mlp);
    dump_tensor(pre / "block_cuda.bin", prefill.y);
    dump_tensor(pre / "cache_k_cuda.bin", cache.key());
    dump_tensor(pre / "cache_v_cuda.bin", cache.value());

    if (!args.prefill_only) {
      for (int i = 0; i < c.decode_steps; ++i) {
        Tensor dx({c.batch, c.hidden}, DeviceType::CUDA);
        dx.from_host(bundle.decode_inputs.at(i));
        TransformerDecodeOutput dec = block.forward_decode(std::move(dx), cache);
        CHECK_CUDA(cudaDeviceSynchronize());
        const fs::path dp = out_root / ("decode_" + std::to_string(i));
        dump_tensor(dp / "qkv_cuda.bin", dec.qkv);
        dump_tensor(dp / "q_cuda.bin", dec.q);
        dump_tensor(dp / "k_cuda.bin", dec.k);
        dump_tensor(dp / "v_cuda.bin", dec.v);
        dump_tensor(dp / "attn_cuda.bin", dec.attn);
        dump_tensor(dp / "block_cuda.bin", dec.y);
        dump_tensor(dp / "cache_k_cuda.bin", cache.key());
        dump_tensor(dp / "cache_v_cuda.bin", cache.value());
      }
    }

    std::cout << "wrote real artifacts under " << args.output << "\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    usage(argv[0]);
    return 1;
  }
}
