#include "ops.h"

#include <cuda_runtime.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#define CHECK_CUDA(call) do { cudaError_t e=(call); if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); } while(0)
namespace fs = std::filesystem;

int parse_int(const char* s) { return std::stoi(std::string(s)); }

void write_bin(const fs::path& p, const std::vector<float>& v) {
  fs::create_directories(p.parent_path());
  std::ofstream f(p, std::ios::binary);
  f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size()*sizeof(float)));
}

std::vector<float> make_vec(size_t n, int seed) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  std::vector<float> v(n);
  for (float& x : v) x = dist(gen);
  return v;
}

int main(int argc, char** argv) {
  if (argc != 9) {
    std::cerr << "usage: rope_style_dump STYLE D ROTARY OFFSET B T QH KVH\n";
    return 2;
  }
  const std::string style_s = argv[1];
  const int D = parse_int(argv[2]);
  const int rotary_dim = parse_int(argv[3]);
  const int offset = parse_int(argv[4]);
  const int B = parse_int(argv[5]);
  const int T = parse_int(argv[6]);
  const int QH = parse_int(argv[7]);
  const int KVH = parse_int(argv[8]);
  RopeStyle style = style_s == "llama_half_split" ? RopeStyle::LlamaHalfSplit : RopeStyle::AdjacentPairs;
  const int pairs = rotary_dim / 2;
  const int max_seq = offset + T + 1;

  std::vector<float> qh = make_vec(static_cast<size_t>(B)*QH*T*D, 123);
  std::vector<float> kh = make_vec(static_cast<size_t>(B)*KVH*T*D, 456);
  std::vector<float> cosh(static_cast<size_t>(max_seq)*pairs);
  std::vector<float> sinh(static_cast<size_t>(max_seq)*pairs);
  for (int pos=0; pos<max_seq; ++pos) {
    for (int p=0; p<pairs; ++p) {
      float inv = std::pow(10000.0f, -2.0f * static_cast<float>(p) / static_cast<float>(rotary_dim));
      float a = static_cast<float>(pos) * inv;
      cosh[static_cast<size_t>(pos)*pairs+p] = std::cos(a);
      sinh[static_cast<size_t>(pos)*pairs+p] = std::sin(a);
    }
  }
  Tensor q({B,QH,T,D}, DeviceType::CUDA), k({B,KVH,T,D}, DeviceType::CUDA);
  Tensor cos_t({max_seq,pairs}, DeviceType::CUDA), sin_t({max_seq,pairs}, DeviceType::CUDA);
  q.from_host(qh); k.from_host(kh); cos_t.from_host(cosh); sin_t.from_host(sinh);
  rope_qk_cuda_inplace(q,k,cos_t,sin_t,B,T,QH,KVH,D,rotary_dim,offset,style);
  CHECK_CUDA(cudaDeviceSynchronize());
  const fs::path root = "/tmp/mini_llama_rope_style";
  fs::remove_all(root); fs::create_directories(root);
  write_bin(root/"q_input.bin", qh); write_bin(root/"k_input.bin", kh);
  write_bin(root/"cos.bin", cosh); write_bin(root/"sin.bin", sinh);
  write_bin(root/"q_cuda.bin", q.to_host()); write_bin(root/"k_cuda.bin", k.to_host());
  std::ofstream meta(root/"meta.cfg");
  meta << "style=" << style_s << "\nD=" << D << "\nrotary_dim=" << rotary_dim
       << "\noffset=" << offset << "\nB=" << B << "\nT=" << T
       << "\nQH=" << QH << "\nKVH=" << KVH << "\nmax_seq=" << max_seq << "\n";
  return 0;
}
