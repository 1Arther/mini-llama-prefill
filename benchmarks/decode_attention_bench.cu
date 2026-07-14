#include "decode_attention_workspace.h"
#include "ops.h"
#include "cuda_utils.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Config {
  int B = 1;
  int cache_len = 128;
  int max_seq_len = 8192;
  int QH = 32;
  int KVH = 8;
  int D = 128;
  int warmup = 20;
  int iters = 200;
  int repeat = 3;
  bool csv = false;
  std::vector<int> split_sizes = {128, 256, 512, 1024, 2048};
};

struct Result {
  std::string kernel;
  int split_size = 0;
  int num_splits = 0;
  bool supported = true;
  float avg_us = 0.0f;
  float max_abs_error = 0.0f;
  float speedup_vs_three_stage = 0.0f;
};

using ThreeStageFn = void (*)(
    const Tensor&, const Tensor&, const Tensor&, Tensor&, Tensor&, Tensor&,
    int, int, int, int, int, int);
using FusedFn = void (*)(
    const Tensor&, const Tensor&, const Tensor&, Tensor&,
    int, int, int, int, int, int);
using SplitFn = void (*)(
    const Tensor&, const Tensor&, const Tensor&,
    Tensor&, Tensor&, Tensor&, Tensor&,
    int, int, int, int, int, int, int);
using DispatchFn = void (*)(
    const Tensor&, const Tensor&, const Tensor&,
    DecodeAttentionWorkspaceView, Tensor&,
    int, int, int, int, int, int);

int parse_int(const std::string& name, const std::string& value) {
  try {
    size_t pos = 0;
    const int v = std::stoi(value, &pos);
    if (pos != value.size()) throw std::invalid_argument("trailing");
    return v;
  } catch (...) {
    throw std::runtime_error(name + " expects integer value");
  }
}

std::vector<int> parse_int_list(const std::string& value) {
  std::vector<int> out;
  std::stringstream ss(value);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) {
      out.push_back(parse_int("--split-sizes", item));
    }
  }
  if (out.empty()) {
    throw std::runtime_error("--split-sizes must contain at least one value");
  }
  return out;
}

void usage(const char* argv0) {
  std::cerr
      << "Usage: " << argv0 << " [options]\n"
      << "  --batch N\n"
      << "  --cache-len N\n"
      << "  --max-seq-len N\n"
      << "  --q-heads N\n"
      << "  --kv-heads N\n"
      << "  --head-dim N\n"
      << "  --split-sizes 128,256,512,1024,2048\n"
      << "  --warmup N\n"
      << "  --iters N\n"
      << "  --repeat N\n"
      << "  --csv\n";
}

Config parse_args(int argc, char** argv) {
  Config cfg;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    auto need = [&](const std::string& name) -> std::string {
      if (i + 1 >= argc) throw std::runtime_error(name + " requires value");
      return argv[++i];
    };
    if (arg == "--batch") cfg.B = parse_int(arg, need(arg));
    else if (arg == "--cache-len") cfg.cache_len = parse_int(arg, need(arg));
    else if (arg == "--max-seq-len") cfg.max_seq_len = parse_int(arg, need(arg));
    else if (arg == "--q-heads") cfg.QH = parse_int(arg, need(arg));
    else if (arg == "--kv-heads") cfg.KVH = parse_int(arg, need(arg));
    else if (arg == "--head-dim") cfg.D = parse_int(arg, need(arg));
    else if (arg == "--split-sizes") cfg.split_sizes = parse_int_list(need(arg));
    else if (arg == "--warmup") cfg.warmup = parse_int(arg, need(arg));
    else if (arg == "--iters") cfg.iters = parse_int(arg, need(arg));
    else if (arg == "--repeat") cfg.repeat = parse_int(arg, need(arg));
    else if (arg == "--csv") cfg.csv = true;
    else if (arg == "--help") { usage(argv[0]); std::exit(0); }
    else throw std::runtime_error("unknown argument: " + arg);
  }
  if (cfg.B <= 0 || cfg.cache_len <= 0 || cfg.max_seq_len <= 0 || cfg.QH <= 0 ||
      cfg.KVH <= 0 || cfg.D <= 0 || cfg.warmup < 0 || cfg.iters <= 0 || cfg.repeat <= 0) {
    throw std::runtime_error("shape values must be positive");
  }
  if (cfg.cache_len > cfg.max_seq_len) {
    throw std::runtime_error("cache_len must be <= max_seq_len");
  }
  if (cfg.QH % cfg.KVH != 0) {
    throw std::runtime_error("q_heads must be divisible by kv_heads");
  }
  for (int s : cfg.split_sizes) {
    if (s <= 0) throw std::runtime_error("split sizes must be positive");
  }
  std::sort(cfg.split_sizes.begin(), cfg.split_sizes.end());
  cfg.split_sizes.erase(std::unique(cfg.split_sizes.begin(), cfg.split_sizes.end()), cfg.split_sizes.end());
  return cfg;
}

std::vector<float> random_vec(size_t n, int seed) {
  std::mt19937 gen(2029 + seed + static_cast<int>(n));
  std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
  std::vector<float> v(n);
  for (float& x : v) x = dist(gen);
  return v;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) throw std::runtime_error("diff size mismatch");
  float m = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
  return m;
}

float median(std::vector<float> v) {
  std::sort(v.begin(), v.end());
  size_t mid = v.size() / 2;
  return v.size() % 2 ? v[mid] : 0.5f * (v[mid - 1] + v[mid]);
}

float time_three(ThreeStageFn fn, const Tensor& q, const Tensor& k, const Tensor& v,
                 Tensor& scores, Tensor& probs, Tensor& out, const Config& cfg) {
  for (int i = 0; i < cfg.warmup; ++i) {
    fn(q, k, v, scores, probs, out, cfg.B, cfg.cache_len, cfg.max_seq_len, cfg.QH, cfg.KVH, cfg.D);
  }
  CHECK_CUDA(cudaDeviceSynchronize());
  cudaEvent_t start, stop;
  CHECK_CUDA(cudaEventCreate(&start));
  CHECK_CUDA(cudaEventCreate(&stop));
  CHECK_CUDA(cudaEventRecord(start));
  for (int i = 0; i < cfg.iters; ++i) {
    fn(q, k, v, scores, probs, out, cfg.B, cfg.cache_len, cfg.max_seq_len, cfg.QH, cfg.KVH, cfg.D);
  }
  CHECK_CUDA(cudaEventRecord(stop));
  CHECK_CUDA(cudaEventSynchronize(stop));
  float ms = 0.0f;
  CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
  CHECK_CUDA(cudaEventDestroy(start));
  CHECK_CUDA(cudaEventDestroy(stop));
  return ms * 1000.0f / static_cast<float>(cfg.iters);
}

float time_fused(FusedFn fn, const Tensor& q, const Tensor& k, const Tensor& v,
                 Tensor& out, const Config& cfg) {
  for (int i = 0; i < cfg.warmup; ++i) {
    fn(q, k, v, out, cfg.B, cfg.cache_len, cfg.max_seq_len, cfg.QH, cfg.KVH, cfg.D);
  }
  CHECK_CUDA(cudaDeviceSynchronize());
  cudaEvent_t start, stop;
  CHECK_CUDA(cudaEventCreate(&start));
  CHECK_CUDA(cudaEventCreate(&stop));
  CHECK_CUDA(cudaEventRecord(start));
  for (int i = 0; i < cfg.iters; ++i) {
    fn(q, k, v, out, cfg.B, cfg.cache_len, cfg.max_seq_len, cfg.QH, cfg.KVH, cfg.D);
  }
  CHECK_CUDA(cudaEventRecord(stop));
  CHECK_CUDA(cudaEventSynchronize(stop));
  float ms = 0.0f;
  CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
  CHECK_CUDA(cudaEventDestroy(start));
  CHECK_CUDA(cudaEventDestroy(stop));
  return ms * 1000.0f / static_cast<float>(cfg.iters);
}

float time_split(SplitFn fn, const Tensor& q, const Tensor& k, const Tensor& v,
                 DecodeAttentionWorkspace& ws, Tensor& out, const Config& cfg,
                 int split_size) {
  for (int i = 0; i < cfg.warmup; ++i) {
    fn(q, k, v, ws.partial_max(), ws.partial_sum(), ws.partial_acc(), out,
       cfg.B, cfg.cache_len, cfg.max_seq_len, cfg.QH, cfg.KVH, cfg.D, split_size);
  }
  CHECK_CUDA(cudaDeviceSynchronize());
  cudaEvent_t start, stop;
  CHECK_CUDA(cudaEventCreate(&start));
  CHECK_CUDA(cudaEventCreate(&stop));
  CHECK_CUDA(cudaEventRecord(start));
  for (int i = 0; i < cfg.iters; ++i) {
    fn(q, k, v, ws.partial_max(), ws.partial_sum(), ws.partial_acc(), out,
       cfg.B, cfg.cache_len, cfg.max_seq_len, cfg.QH, cfg.KVH, cfg.D, split_size);
  }
  CHECK_CUDA(cudaEventRecord(stop));
  CHECK_CUDA(cudaEventSynchronize(stop));
  float ms = 0.0f;
  CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
  CHECK_CUDA(cudaEventDestroy(start));
  CHECK_CUDA(cudaEventDestroy(stop));
  return ms * 1000.0f / static_cast<float>(cfg.iters);
}

float time_dispatch(DispatchFn fn, const Tensor& q, const Tensor& k, const Tensor& v,
                    DecodeAttentionWorkspace& ws, Tensor& out, const Config& cfg) {
  DecodeAttentionWorkspaceView view{ws.scores(), ws.probs(), ws.partial_max(), ws.partial_sum(), ws.partial_acc()};
  for (int i = 0; i < cfg.warmup; ++i) {
    fn(q, k, v, view, out, cfg.B, cfg.cache_len, cfg.max_seq_len, cfg.QH, cfg.KVH, cfg.D);
  }
  CHECK_CUDA(cudaDeviceSynchronize());
  cudaEvent_t start, stop;
  CHECK_CUDA(cudaEventCreate(&start));
  CHECK_CUDA(cudaEventCreate(&stop));
  CHECK_CUDA(cudaEventRecord(start));
  for (int i = 0; i < cfg.iters; ++i) {
    fn(q, k, v, view, out, cfg.B, cfg.cache_len, cfg.max_seq_len, cfg.QH, cfg.KVH, cfg.D);
  }
  CHECK_CUDA(cudaEventRecord(stop));
  CHECK_CUDA(cudaEventSynchronize(stop));
  float ms = 0.0f;
  CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
  CHECK_CUDA(cudaEventDestroy(start));
  CHECK_CUDA(cudaEventDestroy(stop));
  return ms * 1000.0f / static_cast<float>(cfg.iters);
}

Result unsupported(const std::string& name, int split_size = 0, int num_splits = 0) {
  Result r;
  r.kernel = name;
  r.split_size = split_size;
  r.num_splits = num_splits;
  r.supported = false;
  return r;
}

int ceil_div(int a, int b) {
  return (a + b - 1) / b;
}

void print_result(const Config& cfg, const Result& r) {
  if (cfg.csv) {
    std::cout << cfg.B << "," << cfg.cache_len << "," << cfg.max_seq_len << ","
              << cfg.QH << "," << cfg.KVH << "," << (cfg.QH / cfg.KVH) << ","
              << cfg.D << "," << r.kernel << "," << r.split_size << "," << r.num_splits << ",";
    if (!r.supported) {
      std::cout << "N/A,N/A,N/A,false\n";
    } else {
      std::cout << std::fixed << std::setprecision(6) << r.avg_us << ","
                << std::scientific << std::setprecision(6) << r.max_abs_error << ","
                << std::fixed << std::setprecision(3) << r.speedup_vs_three_stage << ",true\n";
    }
    return;
  }
  if (!r.supported) {
    std::cout << std::left << std::setw(20) << r.kernel
              << " split_size=" << r.split_size
              << " num_splits=" << r.num_splits
              << " avg_us=N/A max_abs_error=N/A speedup_vs_three_stage=N/A\n";
  } else {
    std::cout << std::left << std::setw(20) << r.kernel
              << " split_size=" << r.split_size
              << " num_splits=" << r.num_splits
              << " avg_us=" << std::fixed << std::setprecision(6) << r.avg_us
              << " max_abs_error=" << std::scientific << std::setprecision(6) << r.max_abs_error
              << " speedup_vs_three_stage=" << std::fixed << std::setprecision(3)
              << r.speedup_vs_three_stage << "x\n";
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    CHECK_CUDA(cudaSetDevice(0));
    Config cfg = parse_args(argc, argv);
    const size_t q_numel = static_cast<size_t>(cfg.B) * cfg.QH * cfg.D;
    const size_t cache_numel = static_cast<size_t>(cfg.B) * cfg.KVH * cfg.max_seq_len * cfg.D;

    if (!cfg.csv) {
      std::cout << "Decode attention benchmark config: B=" << cfg.B
                << " cache_len=" << cfg.cache_len
                << " max_seq_len=" << cfg.max_seq_len
                << " q_heads=" << cfg.QH
                << " kv_heads=" << cfg.KVH
                << " group_size=" << (cfg.QH / cfg.KVH)
                << " D=" << cfg.D << "\n";
    }

    const int min_split_size = *std::min_element(cfg.split_sizes.begin(), cfg.split_sizes.end());
    DecodeAttentionWorkspace workspace(
        cfg.B, cfg.QH, cfg.max_seq_len, cfg.D, min_split_size, DeviceType::CUDA);
    Tensor q({cfg.B, cfg.QH, cfg.D}, DeviceType::CUDA);
    Tensor k({cfg.B, cfg.KVH, cfg.max_seq_len, cfg.D}, DeviceType::CUDA);
    Tensor v({cfg.B, cfg.KVH, cfg.max_seq_len, cfg.D}, DeviceType::CUDA);
    Tensor ref({cfg.B, cfg.QH * cfg.D}, DeviceType::CUDA);
    Tensor out({cfg.B, cfg.QH * cfg.D}, DeviceType::CUDA);

    q.from_host(random_vec(q_numel, 1));
    k.from_host(random_vec(cache_numel, 2));
    v.from_host(random_vec(cache_numel, 3));
    workspace.scores().fill(0.0f);
    workspace.probs().fill(0.0f);

    gqa_decode_attention_three_stage_cuda_forward_out(
        q, k, v, workspace.scores(), workspace.probs(), ref,
        cfg.B, cfg.cache_len, cfg.max_seq_len, cfg.QH, cfg.KVH, cfg.D);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> ref_host = ref.to_host();

    std::vector<float> samples;
    samples.reserve(cfg.repeat);
    for (int r = 0; r < cfg.repeat; ++r) {
      samples.push_back(time_three(gqa_decode_attention_three_stage_cuda_forward_out,
          q, k, v, workspace.scores(), workspace.probs(), out, cfg));
    }
    const float three_us = median(samples);
    Result three{"three_stage", 0, 0, true, three_us, max_abs_diff(ref_host, out.to_host()), 1.0f};
    print_result(cfg, three);

    if (cfg.D == 64 || cfg.D == 128) {
      samples.clear();
      for (int r = 0; r < cfg.repeat; ++r) {
        samples.push_back(time_fused(gqa_decode_attention_fused_subgroup_cuda_forward_out,
            q, k, v, out, cfg));
      }
      const float fused_us = median(samples);
      Result fused{"fused_subgroup", 0, 0, true, fused_us,
                   max_abs_diff(ref_host, out.to_host()), three_us / fused_us};
      print_result(cfg, fused);
    } else {
      print_result(cfg, unsupported("fused_subgroup"));
    }

    for (int split_size : cfg.split_sizes) {
      const int num_splits = ceil_div(cfg.cache_len, split_size);
      const std::string name = "split_kv_" + std::to_string(split_size);
      if ((cfg.D == 64 || cfg.D == 128) && num_splits <= workspace.max_num_splits()) {
        samples.clear();
        for (int r = 0; r < cfg.repeat; ++r) {
          samples.push_back(time_split(gqa_decode_attention_split_kv_cuda_forward_out,
              q, k, v, workspace, out, cfg, split_size));
        }
        const float split_us = median(samples);
        Result split{name, split_size, num_splits, true, split_us,
                     max_abs_diff(ref_host, out.to_host()), three_us / split_us};
        print_result(cfg, split);
      } else {
        print_result(cfg, unsupported(name, split_size, num_splits));
      }
    }

    samples.clear();
    for (int r = 0; r < cfg.repeat; ++r) {
      samples.push_back(time_dispatch(gqa_decode_attention_dispatch_cuda_forward_out,
          q, k, v, workspace, out, cfg));
    }
    const float default_us = median(samples);
    Result def{"default_dispatch", 0, 0, true, default_us,
               max_abs_diff(ref_host, out.to_host()), three_us / default_us};
    print_result(cfg, def);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    usage(argv[0]);
    return 1;
  }
}
