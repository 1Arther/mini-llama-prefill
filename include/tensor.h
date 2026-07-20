#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <library_types.h>

enum class DType {
    Float32,
    BFloat16
};

std::size_t dtype_size(DType dtype);
const char* dtype_name(DType dtype);
cudaDataType_t to_cuda_data_type(DType dtype);
DType parse_dtype(const std::string& value);

/**
 * @brief Tensor 所在设备类型。
 *
 * 当前只支持：
 *
 * CPU  : 普通 host memory
 * CUDA : GPU global memory
 *
 * 后续可以扩展：
 *
 * PINNED_CPU
 * CUDA_MANAGED
 * CPU_FP16
 * CUDA_FP16
 */
enum class DeviceType {
    CPU = 0,
    CUDA = 1
};

/**
 * @brief 简化版 Tensor。
 *
 * 当前 Tensor 的特点：
 *
 * - 数据类型固定为 float
 * - 支持 CPU / CUDA 内存
 * - 支持多维 shape
 * - 禁止拷贝
 * - 支持 move
 * - 自动申请和释放内存
 *
 * 例如：
 *
 * Tensor x({1, 16, 64}, DeviceType::CUDA);
 *
 * 表示一个位于 GPU 上、
 * shape 为 [1, 16, 64] 的 float Tensor。
 */
class Tensor {
public:
    /**
     * @brief 默认构造一个空 Tensor。
     *
     * 通常用于：
     *
     * Tensor x;
     * x = some_function();
     *
     * 默认状态下 data_ 为 nullptr，numel_ 为 0。
     */
    Tensor();

    /**
     * @brief 创建一个指定 shape 和 device 的 Tensor。
     *
     * 构造时会立即分配对应设备内存。
     *
     * @param shape Tensor 形状，例如 {B, T, H}。
     * @param device CPU 或 CUDA。
     */
    Tensor(
        const std::vector<int>& shape,
        DeviceType device,
        DType dtype = DType::Float32);

    /**
     * @brief 析构函数。
     *
     * 自动释放 Tensor 持有的内存：
     *
     * CPU  -> delete[] / free
     * CUDA -> cudaFree
     */
    ~Tensor();

    // 禁止拷贝构造。
    //
    // 不能写：
    //
    // Tensor b = a;
    //
    // 因为 Tensor 独占 data_ 指针，
    // 默认浅拷贝会导致两个对象重复释放同一块内存。
    Tensor(const Tensor&) = delete;

    // 禁止拷贝赋值。
    Tensor& operator=(const Tensor&) = delete;

    /**
     * @brief 移动构造。
     *
     * 可以安全转移 Tensor 的所有权：
     *
     * Tensor b = std::move(a);
     *
     * 转移后：
     *
     * b 持有原本 a 的 data_
     * a 变为空 Tensor
     */
    Tensor(Tensor&& other) noexcept;

    /**
     * @brief 移动赋值。
     *
     * 例如：
     *
     * output = std::move(temp);
     *
     * output 会先释放自身旧内存，
     * 再接管 temp 的内存。
     */
    Tensor& operator=(Tensor&& other) noexcept;

    /**
     * @brief 获取可写数据指针。
     *
     * 对于 CUDA Tensor，返回的是 device pointer。
     * 对于 CPU Tensor，返回的是 host pointer。
     *
     * @return float 数据地址。
     */
    float* data();

    /**
     * @brief 获取只读数据指针。
     *
     * @return const float 数据地址。
     */
    const float* data() const;

    /** @brief 未解释类型的存储地址，供显式 dtype dispatch 的 CUDA wrapper 使用。 */
    void* raw_data();
    const void* raw_data() const;

    /**
     * @brief 获取 Tensor shape。
     *
     * 例如 Tensor({2, 3, 4}) 返回：
     *
     * {2, 3, 4}
     */
    const std::vector<int>& shape() const;

    /**
     * @brief 获取元素总数。
     *
     * 对于 shape = [B, T, H]：
     *
     * numel = B * T * H
     *
     * @return Tensor 元素数量。
     */
    size_t numel() const;

    /** @brief Tensor 实际占用的字节数。 */
    size_t nbytes() const;

    DType dtype() const;

    /**
     * @brief 获取 Tensor 所在设备。
     *
     * @return DeviceType::CPU 或 DeviceType::CUDA。
     */
    DeviceType device() const;

    /**
     * @brief 从 host vector 拷贝数据到 Tensor。
     *
     * 如果当前 Tensor 在 CUDA：
     *
     * host_data -> cudaMemcpy -> GPU memory
     *
     * 如果当前 Tensor 在 CPU：
     *
     * host_data -> memcpy -> CPU memory
     *
     * host_data.size() 必须等于 numel()。
     *
     * @param host_data CPU 端 float 数据。
     */
    void from_host(const std::vector<float>& host_data);

    /** @brief 按原始 runtime dtype 拷贝，字节数必须严格等于 nbytes()。 */
    void from_host_bytes(const void* host_data, size_t bytes);

    /**
     * @brief 将 Tensor 数据拷回 host。
     *
     * 常用于：
     *
     * - 数值正确性对齐
     * - 打印结果
     * - 保存 checkpoint
     *
     * @return CPU 端 float vector。
     */
    std::vector<float> to_host() const;

    std::vector<std::uint8_t> to_host_bytes() const;

    /**
     * @brief 将所有元素设置为相同值。
     *
     * 常见用途：
     *
     * tensor.fill(0.0f);
     *
     * 对 CUDA Tensor 可以内部使用 cudaMemset，
     * 或 launch 一个 fill kernel。
     *
     * @param value 待填充的值。
     */
    void fill(float value);

    /**
     * @brief 打印 Tensor shape。
     *
     * 例如：
     *
     * Tensor shape: [1, 16, 64]
     */
    void print_shape() const;

private:
    /**
     * @brief 根据 shape_、device_ 申请内存。
     *
     * 由构造函数调用。
     */
    void allocate();

    /**
     * @brief 释放当前持有的内存。
     *
     * 由析构函数、移动赋值等调用。
     */
    void release();

    /**
     * @brief 根据 shape 计算元素总数。
     *
     * 例如：
     *
     * {2, 3, 4} -> 24
     *
     * @param shape Tensor 维度。
     * @return 元素总数。
     */
    static size_t calc_numel(const std::vector<int>& shape);

    /**
     * @brief 实际数据地址。
     *
     * 对 CPU Tensor 是 host pointer。
     * 对 CUDA Tensor 是 device pointer。
     */
    void* data_;

    /**
     * @brief Tensor 形状。
     *
     * 例如：
     *
     * [B, T, H]
     * [M, K]
     * [num_heads, seq_len, head_dim]
     */
    std::vector<int> shape_;

    /**
     * @brief Tensor 元素总数。
     *
     * 等于 shape_ 所有维度的乘积。
     */
    size_t numel_;

    DType dtype_;

    /**
     * @brief Tensor 所在设备。
     */
    DeviceType device_;
};

/**
 * @brief 进程启动以来 Tensor 缓存分配器实际调用 cudaMalloc 的次数。
 *
 * 生成器在预热后读取前后差值，用来确认正式 Prefill/Decode 循环没有触发
 * 新的系统级显存分配。缓存命中不会增加该计数。
 */
size_t cuda_tensor_system_allocation_count();

/** @brief 进程启动以来 Tensor 缓存分配器实际调用 cudaFree 的次数。 */
size_t cuda_tensor_system_free_count();
