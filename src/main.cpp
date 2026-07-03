#include "transformer_block.h"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#define CHECK_CUDA(call) do { cudaError_t e = (call); if (e != cudaSuccess) { std::cerr << cudaGetErrorString(e) << "\n"; std::exit(1); } } while (0)

std::vector<float> random_vec(size_t n, float scale, int seed_offset) {
  std::mt19937 gen(1234 + seed_offset + (int)n);
  std::uniform_real_distribution<float> dist(-scale, scale);
  std::vector<float> v(n);
  for (auto& x : v) x = dist(gen);
  return v;
}

void write_bin(const std::string& path, const std::vector<float>& v) {
  std::ofstream f(path, std::ios::binary);
  f.write(reinterpret_cast<const char*>(v.data()), (std::streamsize)(v.size() * sizeof(float)));
}

void dump_tensor(const std::string& path, const Tensor& t) {
  write_bin(path, t.to_host());
}

int main() {
  CHECK_CUDA(cudaSetDevice(2));
  TransformerBlockConfig cfg;
  const int rows = cfg.batch * cfg.seq_len;

  TransformerBlockWeights w;
  w.rms1.resize(cfg.hidden);
  w.rms2.resize(cfg.hidden);
  for (int i = 0; i < cfg.hidden; ++i) {
    w.rms1[i] = 1.0f + 0.01f * std::sin((float)i);
    w.rms2[i] = 1.0f + 0.01f * std::cos((float)i);
  }
  w.wqkv = random_vec((size_t)cfg.hidden * 3 * cfg.hidden, 0.02f, 1);
  w.wo = random_vec((size_t)cfg.hidden * cfg.hidden, 0.02f, 2);
  w.wgate = random_vec((size_t)cfg.hidden * cfg.intermediate, 0.02f, 3);
  w.wup = random_vec((size_t)cfg.hidden * cfg.intermediate, 0.02f, 4);
  w.wdown = random_vec((size_t)cfg.intermediate * cfg.hidden, 0.02f, 5);

  std::vector<float> x_host = random_vec((size_t)rows * cfg.hidden, 0.2f, 6);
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
  dump_tensor("artifacts/attn_cuda.bin", out.attn);
  dump_tensor("artifacts/mlp_cuda.bin", out.mlp);
  dump_tensor("artifacts/block_cuda.bin", out.y);

  std::ofstream meta("artifacts/meta.json");
  meta << "{\n  \"B\": " << cfg.batch << ", \"T\": " << cfg.seq_len << ", \"H\": " << cfg.hidden
       << ", \"heads\": " << cfg.num_heads << ", \"I\": " << cfg.intermediate << ", \"eps\": " << cfg.eps << "\n}\n";
  std::cout << "wrote artifacts under artifacts/\n";
  return 0;
}
