#include "ops.h"
#include "cuda_utils.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Config {
  int B = 1;
  int T = 128;
  int Hn = 4;
  int D = 64;
  int warmup = 20;
  int iters = 200;
};

using AttentionFn = void (*)(
    const Tensor&,
    const Tensor&,
    const Tensor&,
    Tensor&,
    int,
    int,
    int,
    int);

void usage(const char* argv0) {
  std::cerr
      << "Usage: " << argv0 << " [options]\n\n"
      << "Options:\n"
      << "  --batch N      default 1\n"
      << "  --seq-len N    default 128\n"
      << "  --heads N      default 4\n"
      << "  --head-dim N   default 64\n"
      << "  --warmup N     default 20\n"
      << "  --iters N      default 200\n";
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

Config parse_args(int argc, char** argv) {
  Config cfg;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need = [&](const std::string& name) -> std::string {
      if (i + 1 >= argc) {
        throw std::runtime_error(name + " requires a value");
      }
      return argv[++i];
    };

    if (arg == "--batch") {
      cfg.B = parse_int(arg, need(arg));
    } else if (arg == "--seq-len") {
      cfg.T = parse_int(arg, need(arg));
    } else if (arg == "--heads") {
      cfg.Hn = parse_int(arg, need(arg));
    } else if (arg == "--head-dim") {
      cfg.D = parse_int(arg, need(arg));
    } else if (arg == "--warmup") {
      cfg.warmup = parse_int(arg, need(arg));
    } else if (arg == "--iters") {
      cfg.iters = parse_int(arg, need(arg));
    } else if (arg == "--help") {
      usage(argv[0]);
      std::exit(0);
    } else {
      throw std::runtime_error("unknown argument: " + arg);
    }
  }

  if (cfg.B <= 0 || cfg.T <= 0 || cfg.Hn <= 0 || cfg.D <= 0 ||
      cfg.warmup < 0 || cfg.iters <= 0) {
    throw std::runtime_error("all shape values and iters must be positive");
  }

  return cfg;
}

std::vector<float> random_vec(size_t n, int seed_offset) {
  std::mt19937 gen(2027 + seed_offset + static_cast<int>(n));
  std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
  std::vector<float> v(n);
  for (float& x : v) {
    x = dist(gen);
  }
  return v;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) {
    throw std::runtime_error("max_abs_diff size mismatch");
  }
  float max_abs = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    max_abs = std::max(max_abs, std::abs(a[i] - b[i]));
  }
  return max_abs;
}

float time_kernel(
    AttentionFn fn,
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    Tensor& out,
    const Config& cfg) {
  for (int i = 0; i < cfg.warmup; ++i) {
    fn(q, k, v, out, cfg.B, cfg.T, cfg.Hn, cfg.D);
  }
  CHECK_CUDA(cudaDeviceSynchronize());

  cudaEvent_t start;
  cudaEvent_t stop;
  CHECK_CUDA(cudaEventCreate(&start));
  CHECK_CUDA(cudaEventCreate(&stop));

  CHECK_CUDA(cudaEventRecord(start));
  for (int i = 0; i < cfg.iters; ++i) {
    fn(q, k, v, out, cfg.B, cfg.T, cfg.Hn, cfg.D);
  }
  CHECK_CUDA(cudaEventRecord(stop));
  CHECK_CUDA(cudaEventSynchronize(stop));

  float ms = 0.0f;
  CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
  CHECK_CUDA(cudaEventDestroy(start));
  CHECK_CUDA(cudaEventDestroy(stop));

  return ms / static_cast<float>(cfg.iters);
}

void print_result(
    const std::string& kernel,
    float avg_ms,
    float max_abs_error,
    float naive_ms) {
  std::cout
      << std::left << std::setw(24) << kernel
      << " avg_ms=" << std::fixed << std::setprecision(6) << avg_ms
      << " max_abs_error=" << std::scientific << std::setprecision(6)
      << max_abs_error
      << " speedup_vs_naive=" << std::fixed << std::setprecision(3)
      << (naive_ms > 0.0f ? naive_ms / avg_ms : 0.0f)
      << "x\n";
}

void print_na(const std::string& kernel) {
  std::cout
      << std::left << std::setw(24) << kernel
      << " avg_ms=N/A max_abs_error=N/A speedup_vs_naive=N/A\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    CHECK_CUDA(cudaSetDevice(0));
    const Config cfg = parse_args(argc, argv);
    const size_t qkv_numel =
        static_cast<size_t>(cfg.B) * cfg.Hn * cfg.T * cfg.D;
    std::cout
        << "Attention benchmark config: "
        << "B=" << cfg.B << " "
        << "T=" << cfg.T << " "
        << "heads=" << cfg.Hn << " "
        << "D=" << cfg.D << " "
        << "warmup=" << cfg.warmup << " "
        << "iters=" << cfg.iters << "\n";

    Tensor q({cfg.B, cfg.Hn, cfg.T, cfg.D}, DeviceType::CUDA);
    Tensor k({cfg.B, cfg.Hn, cfg.T, cfg.D}, DeviceType::CUDA);
    Tensor v({cfg.B, cfg.Hn, cfg.T, cfg.D}, DeviceType::CUDA);
    Tensor ref({cfg.B * cfg.T, cfg.Hn * cfg.D}, DeviceType::CUDA);
    Tensor out({cfg.B * cfg.T, cfg.Hn * cfg.D}, DeviceType::CUDA);

    q.from_host(random_vec(qkv_numel, 1));
    k.from_host(random_vec(qkv_numel, 2));
    v.from_host(random_vec(qkv_numel, 3));

    causal_attention_naive_fallback_cuda_forward_out(
        q, k, v, ref, cfg.B, cfg.T, cfg.Hn, cfg.D);
    CHECK_CUDA(cudaDeviceSynchronize());
    const std::vector<float> ref_host = ref.to_host();

    const float naive_ms = time_kernel(
        causal_attention_naive_fallback_cuda_forward_out,
        q,
        k,
        v,
        out,
        cfg);
    CHECK_CUDA(cudaDeviceSynchronize());
    print_result(
        "naive_fallback",
        naive_ms,
        max_abs_diff(ref_host, out.to_host()),
        naive_ms);

    auto bench = [&](const std::string& name, AttentionFn fn) {
      out.fill(0.0f);
      const float avg_ms = time_kernel(fn, q, k, v, out, cfg);
      CHECK_CUDA(cudaDeviceSynchronize());
      print_result(
          name,
          avg_ms,
          max_abs_diff(ref_host, out.to_host()),
          naive_ms);
    };

    bench("default_dispatch", causal_attention_dispatch_cuda_forward_out);

    if (cfg.D <= 64) {
      bench("tiled_bm4", causal_attention_tiled_bm4_cuda_forward_out);
      bench("tiled_bm8", causal_attention_tiled_bm8_cuda_forward_out);
      bench("tiled_bm16", causal_attention_tiled_bm16_cuda_forward_out);
    } else {
      print_na("tiled_bm4");
      print_na("tiled_bm8");
      print_na("tiled_bm16");
    }

    if (cfg.D == 128) {
      bench("row_online_d128", causal_attention_row_online_d128_cuda_forward_out);
    } else {
      print_na("row_online_d128");
    }

    return 0;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    usage(argv[0]);
    return 1;
  }
}
