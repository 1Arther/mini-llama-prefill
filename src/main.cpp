#include "transformer_block.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

/**
 * @brief 本文件独立使用的 CUDA 错误检查宏。
 *
 * 后续建议统一删掉这一份，
 * 改为：
 *
 * #include "cuda_utils.cuh"
 *
 * 然后直接使用 CHECK_CUDA。
 */
#define CHECK_CUDA(call)                                                     \
  do {                                                                       \
    cudaError_t e = (call);                                                  \
    if (e != cudaSuccess) {                                                  \
      std::cerr << cudaGetErrorString(e) << "\n";                            \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)

/**
 * @brief 生成可复现的随机 float 向量。
 *
 * 所有权重、输入都来自固定 seed，
 * 因此每次运行会得到完全一致的数据。
 *
 * 这对 CUDA / PyTorch 数值对齐很重要。
 *
 * @param n 元素数量。
 * @param scale 均匀分布范围为 [-scale, scale]。
 * @param seed_offset 不同权重使用不同偏移，避免生成完全相同的数据。
 */
std::vector<float> random_vec(
    size_t n,
    float scale,
    int seed_offset) {

  std::mt19937 gen(1234 + seed_offset + static_cast<int>(n));

  std::uniform_real_distribution<float> dist(-scale, scale);

  std::vector<float> v(n);

  for (auto& x : v) {
    x = dist(gen);
  }

  return v;
}

/**
 * @brief 将 float vector 写入裸二进制文件。
 *
 * 文件不携带 shape 信息，
 * shape 单独写在 artifacts/meta.json。
 *
 * Python 侧用 torch.from_file 读取。
 */
void write_bin(
    const std::string& path,
    const std::vector<float>& v) {

  std::ofstream f(path, std::ios::binary);

  f.write(
      reinterpret_cast<const char*>(v.data()),
      static_cast<std::streamsize>(
          v.size() * sizeof(float)));
}

/**
 * @brief 将 GPU Tensor 拷回 CPU 后保存为 .bin。
 *
 * 用于保存 CUDA 计算的 checkpoint，
 * 再交给 PyTorch 对齐脚本比较误差。
 */
void dump_tensor(
    const std::string& path,
    const Tensor& t) {

  write_bin(path, t.to_host());
}

int main() {
  /**
   * 当前程序内看到的 GPU 编号。
   *
   * 推荐运行时使用：
   *
   * CUDA_VISIBLE_DEVICES=2 ./build/block_prefill
   *
   * 此时物理 GPU 2 会映射为逻辑 GPU 0，
   * 所以这里固定 cudaSetDevice(0) 是正确的。
   */
  CHECK_CUDA(cudaSetDevice(0));

  // 创建一个小型 LLaMA-style Transformer Block 配置。
  TransformerBlockConfig cfg;

  // 输入二维矩阵的行数：
  //
  // [B, T, H] 会在 GEMM 中展平为 [B*T, H]。
  const int rows = cfg.batch * cfg.seq_len;

  TransformerBlockWeights w;

  /**
   * RMSNorm 权重不是随机小值，
   * 而是围绕 1.0 微小扰动。
   *
   * 这样更接近真实 RMSNorm scale 参数。
   */
  w.rms1.resize(cfg.hidden);
  w.rms2.resize(cfg.hidden);

  for (int i = 0; i < cfg.hidden; ++i) {
    w.rms1[i] = 1.0f + 0.01f * std::sin(static_cast<float>(i));
    w.rms2[i] = 1.0f + 0.01f * std::cos(static_cast<float>(i));
  }

  /**
   * QKV projection：
   *
   * [H, 3H]
   */
  w.wqkv = random_vec(
      static_cast<size_t>(cfg.hidden) * 3 * cfg.hidden,
      0.02f,
      1);

  /**
   * Attention output projection：
   *
   * [H, H]
   */
  w.wo = random_vec(
      static_cast<size_t>(cfg.hidden) * cfg.hidden,
      0.02f,
      2);

  /**
   * SwiGLU gate/up projection：
   *
   * [H, I]
   */
  w.wgate = random_vec(
      static_cast<size_t>(cfg.hidden) * cfg.intermediate,
      0.02f,
      3);

  w.wup = random_vec(
      static_cast<size_t>(cfg.hidden) * cfg.intermediate,
      0.02f,
      4);

  /**
   * MLP down projection：
   *
   * [I, H]
   */
  w.wdown = random_vec(
      static_cast<size_t>(cfg.intermediate) * cfg.hidden,
      0.02f,
      5);

  /**
   * 输入 x：
   *
   * 原始语义：
   *   [B, T, H]
   *
   * 当前在 C++ 中存为：
   *   [B*T, H]
   */
  std::vector<float> x_host = random_vec(
      static_cast<size_t>(rows) * cfg.hidden,
      0.2f,
      6);

  Tensor x({rows, cfg.hidden}, DeviceType::CUDA);
  x.from_host(x_host);

  // 构造单层 Transformer Block。
  TransformerBlockLayer block(cfg, w);

  /**
   * 执行带 checkpoint 的 forward。
   *
   * 会得到：
   *
   * qkv
   * attention output
   * mlp output
   * final block output
   */
  TransformerBlockOutput out =
      block.forward_with_checkpoints(std::move(x));

  // 确保所有 GPU kernel 都执行完成。
  CHECK_CUDA(cudaDeviceSynchronize());

  // 保存所有输入、权重、CUDA checkpoint。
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

  /**
   * 保存 shape 元信息。
   *
   * Python 对齐脚本根据该文件恢复所有 .bin 的 shape。
   */
  std::ofstream meta("artifacts/meta.json");

  meta
      << "{\n"
      << "  \"B\": " << cfg.batch
      << ", \"T\": " << cfg.seq_len
      << ", \"H\": " << cfg.hidden
      << ", \"heads\": " << cfg.num_heads
      << ", \"I\": " << cfg.intermediate
      << ", \"eps\": " << cfg.eps
      << "\n}\n";

  std::cout << "wrote artifacts under artifacts/\n";

  return 0;
}