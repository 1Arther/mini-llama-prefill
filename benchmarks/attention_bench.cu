#include "ops.h"
#include "cuda_utils.cuh"

#include <cuda_runtime.h>

#include <algorithm>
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
  int QH = 4;
  int KVH = 4;
  int D = 64;
  int warmup = 20;
  int iters = 200;
  int repeat = 3;
  bool csv = false;
};

struct BenchResult {
  std::string kernel;
  bool supported = true;
  float avg_ms = 0.0f;
  float max_abs_error = 0.0f;
  float speedup_vs_naive = 0.0f;
};

using AttentionFn = void (*)(
    const Tensor&,
    const Tensor&,
    const Tensor&,
    Tensor&,
    int,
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
      << "  --q-heads N    default 4\n"
      << "  --kv-heads N   default 4\n"
      << "  --head-dim N   default 64\n"
      << "  --warmup N     default 20\n"
      << "  --iters N      default 200\n"
      << "  --repeat N     full benchmark repeats, default 3\n"
      << "  --csv          print machine-readable CSV rows only\n";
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
    } else if (arg == "--q-heads") {
      cfg.QH = parse_int(arg, need(arg));
    } else if (arg == "--kv-heads") {
      cfg.KVH = parse_int(arg, need(arg));
    } else if (arg == "--head-dim") {
      cfg.D = parse_int(arg, need(arg));
    } else if (arg == "--warmup") {
      cfg.warmup = parse_int(arg, need(arg));
    } else if (arg == "--iters") {
      cfg.iters = parse_int(arg, need(arg));
    } else if (arg == "--repeat") {
      cfg.repeat = parse_int(arg, need(arg));
    } else if (arg == "--csv") {
      cfg.csv = true;
    } else if (arg == "--help") {
      usage(argv[0]);
      std::exit(0);
    } else {
      throw std::runtime_error("unknown argument: " + arg);
    }
  }

  if (cfg.B <= 0 || cfg.T <= 0 || cfg.QH <= 0 || cfg.KVH <= 0 || cfg.D <= 0 ||
      cfg.warmup < 0 || cfg.iters <= 0 || cfg.repeat <= 0) {
    throw std::runtime_error("shape values, iters, and repeat must be positive");
  }
  if (cfg.QH % cfg.KVH != 0) {
    throw std::runtime_error("q_heads must be divisible by kv_heads");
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

float median(std::vector<float> values) {
  if (values.empty()) {
    throw std::runtime_error("cannot compute median of empty vector");
  }
  std::sort(values.begin(), values.end());
  const size_t mid = values.size() / 2;
  if (values.size() % 2 == 1) {
    return values[mid];
  }
  return 0.5f * (values[mid - 1] + values[mid]);
}

float time_kernel_once(
    AttentionFn fn,
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    Tensor& out,
    const Config& cfg) {
  for (int i = 0; i < cfg.warmup; ++i) {
    fn(q, k, v, out, cfg.B, cfg.T, cfg.QH, cfg.KVH, cfg.D);
  }
  CHECK_CUDA(cudaDeviceSynchronize());

  cudaEvent_t start;
  cudaEvent_t stop;
  CHECK_CUDA(cudaEventCreate(&start));
  CHECK_CUDA(cudaEventCreate(&stop));

  CHECK_CUDA(cudaEventRecord(start));
  for (int i = 0; i < cfg.iters; ++i) {
    fn(q, k, v, out, cfg.B, cfg.T, cfg.QH, cfg.KVH, cfg.D);
  }
  CHECK_CUDA(cudaEventRecord(stop));
  CHECK_CUDA(cudaEventSynchronize(stop));

  float ms = 0.0f;
  CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
  CHECK_CUDA(cudaEventDestroy(start));
  CHECK_CUDA(cudaEventDestroy(stop));

  return ms / static_cast<float>(cfg.iters);
}

BenchResult bench_kernel(
    const std::string& name,
    AttentionFn fn,
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    Tensor& out,
    const std::vector<float>& ref_host,
    const Config& cfg,
    float naive_ms) {
  std::vector<float> samples;
  samples.reserve(static_cast<size_t>(cfg.repeat));

  for (int r = 0; r < cfg.repeat; ++r) {
    out.fill(0.0f);
    samples.push_back(time_kernel_once(fn, q, k, v, out, cfg));
  }
  CHECK_CUDA(cudaDeviceSynchronize());

  BenchResult result;
  result.kernel = name;
  result.avg_ms = median(samples);
  result.max_abs_error = max_abs_diff(ref_host, out.to_host());
  result.speedup_vs_naive = naive_ms > 0.0f ? naive_ms / result.avg_ms : 0.0f;
  return result;
}

BenchResult unsupported(const std::string& name) {
  BenchResult result;
  result.kernel = name;
  result.supported = false;
  return result;
}

void print_human(const BenchResult& result) {
  if (!result.supported) {
    std::cout
        << std::left << std::setw(24) << result.kernel
        << " avg_ms=N/A max_abs_error=N/A speedup_vs_naive=N/A\n";
    return;
  }

  std::cout
      << std::left << std::setw(24) << result.kernel
      << " avg_ms=" << std::fixed << std::setprecision(6) << result.avg_ms
      << " max_abs_error=" << std::scientific << std::setprecision(6)
      << result.max_abs_error
      << " speedup_vs_naive=" << std::fixed << std::setprecision(3)
      << result.speedup_vs_naive
      << "x\n";
}

void print_csv(const Config& cfg, const BenchResult& result) {
  std::cout
      << cfg.B << ","
      << cfg.T << ","
      << cfg.QH << ","
      << cfg.KVH << ","
      << (cfg.QH / cfg.KVH) << ","
      << cfg.D << ","
      << result.kernel << ",";

  if (!result.supported) {
    std::cout << "N/A,N/A,N/A,false\n";
    return;
  }

  std::cout
      << std::fixed << std::setprecision(6) << result.avg_ms << ","
      << std::scientific << std::setprecision(6) << result.max_abs_error << ","
      << std::fixed << std::setprecision(3) << result.speedup_vs_naive << ","
      << "true\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    CHECK_CUDA(cudaSetDevice(0));
    const Config cfg = parse_args(argc, argv);
    const int group_size = cfg.QH / cfg.KVH;
    const size_t q_numel =
        static_cast<size_t>(cfg.B) * cfg.QH * cfg.T * cfg.D;
    const size_t kv_numel =
        static_cast<size_t>(cfg.B) * cfg.KVH * cfg.T * cfg.D;

    if (!cfg.csv) {
      std::cout
          << "Attention benchmark config: "
          << "B=" << cfg.B << " "
          << "T=" << cfg.T << " "
          << "q_heads=" << cfg.QH << " "
          << "kv_heads=" << cfg.KVH << " "
          << "group_size=" << group_size << " "
          << "D=" << cfg.D << " "
          << "warmup=" << cfg.warmup << " "
          << "iters=" << cfg.iters << " "
          << "repeat=" << cfg.repeat << "\n";
    }

    Tensor q({cfg.B, cfg.QH, cfg.T, cfg.D}, DeviceType::CUDA);
    Tensor k({cfg.B, cfg.KVH, cfg.T, cfg.D}, DeviceType::CUDA);
    Tensor v({cfg.B, cfg.KVH, cfg.T, cfg.D}, DeviceType::CUDA);
    Tensor ref({cfg.B * cfg.T, cfg.QH * cfg.D}, DeviceType::CUDA);
    Tensor out({cfg.B * cfg.T, cfg.QH * cfg.D}, DeviceType::CUDA);

    q.from_host(random_vec(q_numel, 1));
    k.from_host(random_vec(kv_numel, 2));
    v.from_host(random_vec(kv_numel, 3));

    causal_attention_naive_fallback_cuda_forward_out(
        q, k, v, ref, cfg.B, cfg.T, cfg.QH, cfg.KVH, cfg.D);
    CHECK_CUDA(cudaDeviceSynchronize());
    const std::vector<float> ref_host = ref.to_host();

    std::vector<BenchResult> results;
    results.reserve(8);

    BenchResult naive = bench_kernel(
        "naive_fallback",
        causal_attention_naive_fallback_cuda_forward_out,
        q,
        k,
        v,
        out,
        ref_host,
        cfg,
        0.0f);
    naive.speedup_vs_naive = 1.0f;
    results.push_back(naive);

    const float naive_ms = naive.avg_ms;

    results.push_back(bench_kernel(
        "default_dispatch",
        causal_attention_dispatch_cuda_forward_out,
        q,
        k,
        v,
        out,
        ref_host,
        cfg,
        naive_ms));

    if (cfg.D <= 64) {
      results.push_back(bench_kernel(
          "tiled_bm4",
          causal_attention_tiled_bm4_cuda_forward_out,
          q,
          k,
          v,
          out,
          ref_host,
          cfg,
          naive_ms));
      results.push_back(bench_kernel(
          "tiled_bm8",
          causal_attention_tiled_bm8_cuda_forward_out,
          q,
          k,
          v,
          out,
          ref_host,
          cfg,
          naive_ms));
      results.push_back(bench_kernel(
          "tiled_bm16",
          causal_attention_tiled_bm16_cuda_forward_out,
          q,
          k,
          v,
          out,
          ref_host,
          cfg,
          naive_ms));
    } else {
      results.push_back(unsupported("tiled_bm4"));
      results.push_back(unsupported("tiled_bm8"));
      results.push_back(unsupported("tiled_bm16"));
    }

    if (cfg.D == 128) {
      results.push_back(bench_kernel(
          "row_online_d128",
          causal_attention_row_online_d128_cuda_forward_out,
          q,
          k,
          v,
          out,
          ref_host,
          cfg,
          naive_ms));
      results.push_back(bench_kernel(
          "warp_tiled_d128",
          causal_attention_warp_tiled_d128_cuda_forward_out,
          q,
          k,
          v,
          out,
          ref_host,
          cfg,
          naive_ms));
    } else {
      results.push_back(unsupported("row_online_d128"));
      results.push_back(unsupported("warp_tiled_d128"));
    }

    for (const BenchResult& result : results) {
      if (cfg.csv) {
        print_csv(cfg, result);
      } else {
        print_human(result);
      }
    }

    return 0;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    usage(argv[0]);
    return 1;
  }
}
