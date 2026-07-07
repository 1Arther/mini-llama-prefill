#include "ops.h"
#include "cuda_utils.cuh"

#include <cstdint>
#include <utility>

namespace {

// Scalar fallback 使用的 block 大小。
constexpr int kScalarThreads = 256;

// NVIDIA GPU 一个 warp 固定为 32 threads。
constexpr int kWarpSize = 32;

/**
 * @brief 通用 float4 layout kernel 的 launch 配置。
 *
 * threads_per_row:
 *   一条 head row 使用多少线程。
 *
 * rows_per_block:
 *   一个 CUDA block 同时处理多少条 head row。
 *
 * block 形状：
 *
 * dim3 block(threads_per_row, rows_per_block)
 *
 * threadIdx.x:
 *   当前 head row 内负责第几个 float4。
 *
 * threadIdx.y:
 *   当前 block 内负责第几条 head row。
 */
struct LayoutLaunchConfig {
  int threads_per_row;
  int rows_per_block;
};

/**
 * @brief 根据 head_dim 自动选择 float4 layout kernel 配置。
 *
 * D4 = head_dim / 4，表示一条 head row 有多少个 float4。
 *
 * 例如：
 *
 * D=256 -> D4=64：
 * 一个 row 用 32 threads，每个 thread 搬两个 float4。
 * 一个 block 同时处理 8 条 row。
 *
 * D=128 -> D4=32：
 * 一个 row 用 32 threads，每个 thread 搬一个 float4。
 * 一个 block 同时处理 4 条 row。
 *
 * D=64 -> D4=16：
 * 一个 row 用 16 threads。
 * 一个 block 同时处理 8 条 row。
 *
 * D=32 -> D4=8：
 * 一个 row 用 8 threads。
 * 一个 block 同时处理 16 条 row。
 *
 * D=16 -> D4=4：
 * 一个 row 用 4 threads。
 * 一个 block 同时处理 32 条 row。
 *
 * D<16：
 * row 太短，继续走 scalar fallback。
 */
inline LayoutLaunchConfig select_layout_config(int head_dim) {
  const int d4 = head_dim / 4;

  if (d4 >= 64) {
    // D >= 256
    return {kWarpSize, 8};
  }

  if (d4 >= 32) {
    // D >= 128
    return {kWarpSize, 4};
  }

  if (d4 >= 16) {
    // D >= 64
    return {16, 8};
  }

  if (d4 >= 8) {
    // D >= 32
    return {8, 16};
  }

  if (d4 >= 4) {
    // D >= 16
    return {4, 32};
  }

  return {0, 0};
}

/**
 * @brief 检查指针是否满足 float4 的 16-byte 对齐要求。
 *
 * cudaMalloc 返回的基础地址通常天然对齐。
 *
 * 但后续若 Tensor 支持 view、slice 或 offset，
 * 新指针可能不再满足 16-byte 对齐，因此保留检查。
 */
inline bool is_aligned_16(const void* ptr) {
  return (reinterpret_cast<std::uintptr_t>(ptr) & 0xF) == 0;
}

// ============================================================
// Scalar fallback kernel
// ============================================================

/**
 * @brief 原始 scalar QKV layout transform。
 *
 * packed 输入的逻辑 shape：
 *
 * [B, T, 3 * Hn, D]
 *
 * packed head 顺序：
 *
 * [Q0, ..., Q(Hn-1),
 *  K0, ..., K(Hn-1),
 *  V0, ..., V(Hn-1)]
 *
 * 输出：
 *
 * Q: [B, Hn, T, D]
 * K: [B, Hn, T, D]
 * V: [B, Hn, T, D]
 *
 * 一个 thread 负责同一位置的：
 *
 * Q[b,h,t,d]
 * K[b,h,t,d]
 * V[b,h,t,d]
 */
__global__ void layout_scalar_kernel(
    const float* __restrict__ packed,
    float* __restrict__ q,
    float* __restrict__ k,
    float* __restrict__ v,
    int B,
    int T,
    int Hn,
    int D) {

  // Q/K/V 任意一个输出 tensor 的元素总数。
  const long long total =
      static_cast<long long>(B) * T * Hn * D;

  // 当前 thread 对应的全局元素编号。
  const long long idx =
      static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;

  if (idx >= total) {
    return;
  }

  /**
   * 将 idx 还原为：
   *
   * [B, T, Hn, D]
   *
   * 即：
   *
   * idx -> b / t / h / d
   */
  const int d = static_cast<int>(idx % D);
  const int h = static_cast<int>((idx / D) % Hn);
  const int t = static_cast<int>((idx / (D * Hn)) % T);
  const int b = static_cast<int>(idx / (D * Hn * T));

  /**
   * packed 输入：
   *
   * [B, T, 3 * Hn, D]
   *
   * 当前 h 对应 Q head。
   */
  const long long packed_base =
      (((static_cast<long long>(b) * T + t) * (3 * Hn) + h) * D + d);

  /**
   * Q / K / V 输出：
   *
   * [B, Hn, T, D]
   */
  const long long out_idx =
      (((static_cast<long long>(b) * Hn + h) * T + t) * D + d);

  // Q 位于 packed 的第 0 个 Hn 区间。
  q[out_idx] = packed[packed_base];

  // K 位于 packed 的第 1 个 Hn 区间。
  k[out_idx] = packed[packed_base + Hn * D];

  // V 位于 packed 的第 2 个 Hn 区间。
  v[out_idx] = packed[packed_base + 2 * Hn * D];
}

// ============================================================
// Generic float4 multi-row layout kernel
// ============================================================

/**
 * @brief 通用 float4 + multi-row QKV layout transform。
 *
 * 输入：
 *
 * packed:
 * [B, T, 3 * Hn, D]
 *
 * 输出：
 *
 * Q / K / V:
 * [B, Hn, T, D]
 *
 * 从 float4 视角看：
 *
 * packed:
 * [B, T, 3 * Hn, D4]
 *
 * Q / K / V:
 * [B, Hn, T, D4]
 *
 * 其中：
 *
 * D4 = D / 4
 *
 * ------------------------------------------------------------
 *
 * grid.x:
 *
 * token 下标 t，范围 [0, T)
 *
 * grid.y:
 *
 * 第几个 head-row group。
 *
 * ------------------------------------------------------------
 *
 * block.x:
 *
 * 当前 head row 内第几个 float4。
 *
 * block.y:
 *
 * 当前 block 内第几条 head row。
 *
 * ------------------------------------------------------------
 *
 * 一条 head row 是：
 *
 * [b, t, packed_head, :]
 *
 * 注意：
 *
 * global_head_row 只代表压平后的 [b, packed_head]。
 * token t 单独由 blockIdx.x 指定。
 */
__global__ void layout_kernel(
    const float* __restrict__ packed,
    float* __restrict__ q,
    float* __restrict__ k,
    float* __restrict__ v,
    int B,
    int T,
    int Hn,
    int D) {

  // 当前 block 负责第几个 token。
  const int t = blockIdx.x;

  /**
   * 当前 head row 内第几个 float4。
   *
   * 范围：
   *
   * [0, blockDim.x)
   *
   * 例如 D=128：
   *
   * blockDim.x = 32
   * lane 0 -> float4[0]
   * lane 1 -> float4[1]
   * ...
   * lane 31 -> float4[31]
   */
  const int d4_lane = threadIdx.x;

  /**
   * 当前 block 内第几条 head row。
   *
   * 范围：
   *
   * [0, blockDim.y)
   *
   * 注意：
   *
   * 当 block.x=32 时，一条 row 对应一个物理 warp。
   *
   * 当 block.x=16、8、4 时，
   * 一个物理 warp 会包含多条 logical head row，
   * 因此这里不能再叫 warp_in_block。
   */
  const int row_in_block = threadIdx.y;

  /**
   * MHA packed head 总数：
   *
   * Q heads + K heads + V heads
   *
   * = Hn + Hn + Hn
   * = 3 * Hn
   */
  const int packed_heads = 3 * Hn;

  /**
   * 每个 block.y 代表一个 head-row group。
   *
   * 每个 group 中包含 blockDim.y 条 row。
   *
   * 因此：
   *
   * global_head_row =
   *     group id * rows per group + row id in group
   *
   * 它是压平后的：
   *
   * [b, packed_head]
   *
   * 不包含 token t。
   */
  const int global_head_row =
      blockIdx.y * blockDim.y + row_in_block;

  /**
   * 将 global_head_row 拆回：
   *
   * b:
   *   当前 batch 编号。
   *
   * packed_head:
   *   Q / K / V 的总 head 编号。
   */
  const int b = global_head_row / packed_heads;
  const int packed_head = global_head_row % packed_heads;

  // 最后一个 block group 可能没有填满所有 row。
  if (b >= B || t >= T) {
    return;
  }

  // 当前 head 内的 float4 数量。
  const int D4 = D / 4;

  const float4* packed4 =
      reinterpret_cast<const float4*>(packed);

  float4* output_ptr = nullptr;
  long long output_base = 0;

  /**
   * packed_head 的区间：
   *
   * [0, Hn)      -> Q
   * [Hn, 2 * Hn) -> K
   * [2Hn, 3Hn)   -> V
   */
  if (packed_head < Hn) {
    const int q_head = packed_head;

    output_ptr = reinterpret_cast<float4*>(q);

    /**
     * Q 输出：
     *
     * [B, Hn, T, D4]
     */
    output_base =
        (((static_cast<long long>(b) * Hn + q_head) * T + t) * D4);

  } else if (packed_head < 2 * Hn) {
    const int k_head = packed_head - Hn;

    output_ptr = reinterpret_cast<float4*>(k);

    /**
     * K 输出：
     *
     * [B, Hn, T, D4]
     */
    output_base =
        (((static_cast<long long>(b) * Hn + k_head) * T + t) * D4);

  } else {
    const int v_head = packed_head - 2 * Hn;

    output_ptr = reinterpret_cast<float4*>(v);

    /**
     * V 输出：
     *
     * [B, Hn, T, D4]
     */
    output_base =
        (((static_cast<long long>(b) * Hn + v_head) * T + t) * D4);
  }

  /**
   * packed 输入：
   *
   * [B, T, 3 * Hn, D4]
   */
  const long long input_base =
      (((static_cast<long long>(b) * T + t) * packed_heads + packed_head) *
       D4);

  /**
   * 每个 thread 按 blockDim.x 间隔搬运 float4。
   *
   * D=256:
   *
   * D4=64
   * blockDim.x=32
   *
   * 每个 thread 搬两个 float4：
   *
   * d4 = threadIdx.x
   * d4 = threadIdx.x + 32
   *
   * D=128:
   *
   * D4=32
   * blockDim.x=32
   *
   * 每个 thread 正好搬一个 float4。
   *
   * D=64:
   *
   * D4=16
   * blockDim.x=16
   *
   * 每个 thread 正好搬一个 float4。
   */
  for (int d4 = d4_lane; d4 < D4; d4 += blockDim.x) {
    output_ptr[output_base + d4] =
        packed4[input_base + d4];
  }
}

}  // namespace

/**
 * @brief QKV layout transform host wrapper。
 *
 * 输入 Tensor 存储 shape：
 *
 * packed_qkv:
 * [B * T, 3 * hidden]
 *
 * 逻辑 shape：
 *
 * [B, T, 3 * Hn, D]
 *
 * 其中：
 *
 * hidden = Hn * D
 *
 * 输出：
 *
 * Q / K / V:
 * [B, Hn, T, D]
 */
QKV attn_layout_transform_cuda_forward(
    const Tensor& packed_qkv,
    int B,
    int T,
    int num_heads,
    int head_dim) {

  assert_cuda_tensor(packed_qkv);

  Tensor q({B, num_heads, T, head_dim}, DeviceType::CUDA);
  Tensor k({B, num_heads, T, head_dim}, DeviceType::CUDA);
  Tensor v({B, num_heads, T, head_dim}, DeviceType::CUDA);

  /**
   * float4 路径要求：
   *
   * 1. head_dim 能被 4 整除；
   * 2. 所有起始指针满足 16-byte 对齐。
   */
  const bool can_use_float4 =
      head_dim % 4 == 0 &&
      is_aligned_16(packed_qkv.data()) &&
      is_aligned_16(q.data()) &&
      is_aligned_16(k.data()) &&
      is_aligned_16(v.data());

  /**
   * 根据 head_dim 选择：
   *
   * D=256 -> [32, 8]
   * D=128 -> [32, 4]
   * D=64  -> [16, 8]
   * D=32  -> [8, 16]
   * D=16  -> [4, 32]
   */
  const LayoutLaunchConfig config =
      can_use_float4
          ? select_layout_config(head_dim)
          : LayoutLaunchConfig{0, 0};

  const bool can_use_vectorized_layout =
      config.threads_per_row > 0;

  if (can_use_vectorized_layout) {
    const int packed_heads = 3 * num_heads;

    /**
     * 总 head row 数：
     *
     * B * packed_heads
     *
     * 一个 block 同时处理 config.rows_per_block 条 row。
     */
    const int head_row_groups =
        (B * packed_heads + config.rows_per_block - 1) /
        config.rows_per_block;

    /**
     * block.x:
     *   当前 row 内负责多少个 float4。
     *
     * block.y:
     *   当前 block 同时处理多少条 head row。
     */
    const dim3 block(
        config.threads_per_row,
        config.rows_per_block);

    /**
     * grid.x:
     *   token 维度 T。
     *
     * grid.y:
     *   head-row group 数。
     */
    const dim3 grid(
        T,
        head_row_groups);

    layout_kernel<<<grid, block>>>(
        packed_qkv.data(),
        q.data(),
        k.data(),
        v.data(),
        B,
        T,
        num_heads,
        head_dim);

  } else {
    /**
     * scalar fallback。
     *
     * 例如 D=8、D=4 等很小 head_dim。
     */
    const long long n =
        static_cast<long long>(B) *
        T *
        num_heads *
        head_dim;

    const int blocks =
        static_cast<int>(
            (n + kScalarThreads - 1) / kScalarThreads);

    layout_scalar_kernel<<<blocks, kScalarThreads>>>(
        packed_qkv.data(),
        q.data(),
        k.data(),
        v.data(),
        B,
        T,
        num_heads,
        head_dim);
  }

  CHECK_CUDA(cudaGetLastError());

  return QKV{
      std::move(q),
      std::move(k),
      std::move(v)};
}