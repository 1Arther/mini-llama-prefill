#include "kv_cache.h"
#include "transformer_block.h"

#include <cuda_runtime.h>

#include <functional>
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

namespace {

TransformerBlockConfig make_config() {
  TransformerBlockConfig cfg;
  cfg.batch = 1;
  cfg.seq_len = 4;
  cfg.hidden = 64;
  cfg.num_q_heads = 4;
  cfg.num_kv_heads = 2;
  cfg.intermediate = 128;
  cfg.max_seq_len = 8;
  cfg.rotary_dim = 0;
  return cfg;
}

TransformerBlockWeights make_weights(const TransformerBlockConfig& cfg) {
  const int D = cfg.hidden / cfg.num_q_heads;
  const int qkv_width = cfg.hidden + 2 * cfg.num_kv_heads * D;

  TransformerBlockWeights w;
  w.rms1.assign(cfg.hidden, 1.0f);
  w.rms2.assign(cfg.hidden, 1.0f);
  w.wqkv.assign(static_cast<size_t>(cfg.hidden) * qkv_width, 0.001f);
  w.wo.assign(static_cast<size_t>(cfg.hidden) * cfg.hidden, 0.001f);
  w.wgate.assign(static_cast<size_t>(cfg.hidden) * cfg.intermediate, 0.001f);
  w.wup.assign(static_cast<size_t>(cfg.hidden) * cfg.intermediate, 0.001f);
  w.wdown.assign(static_cast<size_t>(cfg.intermediate) * cfg.hidden, 0.001f);
  return w;
}

Tensor make_input(int rows, int hidden, float value) {
  Tensor x({rows, hidden}, DeviceType::CUDA);
  x.from_host(std::vector<float>(static_cast<size_t>(rows) * hidden, value));
  return x;
}

bool expect_throw(const std::string& name, const std::function<void()>& fn) {
  try {
    fn();
  } catch (const std::exception& e) {
    std::cout << "[PASS] " << name << ": " << e.what() << "\n";
    return true;
  }
  std::cerr << "[FAIL] " << name << ": expected exception\n";
  return false;
}

}  // namespace

int main() {
  try {
    CHECK_CUDA(cudaSetDevice(0));

    const TransformerBlockConfig cfg = make_config();
    const TransformerBlockWeights w = make_weights(cfg);
    const int D = cfg.hidden / cfg.num_q_heads;

    bool ok = true;

    ok &= expect_throw("empty cache forward_decode", [&]() {
      TransformerBlockLayer block(cfg, w);
      KVCache cache(cfg.batch, cfg.num_kv_heads, cfg.max_seq_len, D, cfg.device);
      Tensor x = make_input(cfg.batch, cfg.hidden, 0.1f);
      (void)block.forward_decode(std::move(x), cache);
    });

    ok &= expect_throw("prefill cache kv head mismatch", [&]() {
      TransformerBlockLayer block(cfg, w);
      KVCache bad_cache(cfg.batch, cfg.num_kv_heads + 1, cfg.max_seq_len, D, cfg.device);
      Tensor x = make_input(cfg.batch * cfg.seq_len, cfg.hidden, 0.2f);
      (void)block.forward_prefill(std::move(x), &bad_cache);
    });

    ok &= expect_throw("decode input shape mismatch", [&]() {
      TransformerBlockLayer block(cfg, w);
      KVCache cache(cfg.batch, cfg.num_kv_heads, cfg.max_seq_len, D, cfg.device);

      Tensor prefill_x = make_input(cfg.batch * cfg.seq_len, cfg.hidden, 0.3f);
      (void)block.forward_prefill(std::move(prefill_x), &cache);
      CHECK_CUDA(cudaDeviceSynchronize());

      // Decode 只接受 [B, H]，这里故意传入 [B + 1, H]。
      Tensor bad_decode_x = make_input(cfg.batch + 1, cfg.hidden, 0.4f);
      (void)block.forward_decode(std::move(bad_decode_x), cache);
    });

    CHECK_CUDA(cudaDeviceSynchronize());
    return ok ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << "unexpected error: " << e.what() << "\n";
    return 1;
  }
}
