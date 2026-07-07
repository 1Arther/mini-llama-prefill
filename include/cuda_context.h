#pragma once
// #pragma once：保证当前头文件在一次编译过程中只会被包含一次，
// 避免重复定义 CudaContext、CUBLAS_CHECK 等符号。

#include <cublas_v2.h>
// cuBLAS 的核心头文件。
// 其中包含 cublasHandle_t、cublasCreate、cublasSgemm、cublasDestroy 等接口。

#include <stdexcept>
#include <string>

/**
 * @brief 检查 cuBLAS API 的返回状态。
 *
 * CUDA Runtime API 通常返回 cudaError_t，
 * cuBLAS API 则返回 cublasStatus_t。
 *
 * 例如：
 *   CUBLAS_CHECK(cublasCreate(&handle_));
 *
 * 如果 cublasCreate 失败，会抛出异常，终止当前计算流程，
 * 并给出具体出错位置和 cuBLAS 错误码。
 *
 * @param status cuBLAS 函数返回的状态码。
 * @param expr   被执行的 cuBLAS 表达式字符串，例如 "cublasCreate(&handle_)"。
 * @param file   调用该宏的源文件名。
 * @param line   调用该宏的行号。
 */
inline void cublas_check(
    cublasStatus_t status,
    const char* expr,
    const char* file,
    int line) {

    // 只有返回值不是成功状态时才报错。
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(
            // cuBLAS 没有像 cudaGetErrorString 那样方便的官方字符串接口，
            // 因此这里先输出整数错误码。
            std::string("cuBLAS error code ") +
            std::to_string(static_cast<int>(status)) +

            // 输出错误发生的源文件和行号，方便定位。
            " at " + file + ":" + std::to_string(line) +

            // 输出具体执行失败的 API 调用。
            " for " + expr);
    }
}

/**
 * @brief cuBLAS 错误检查宏。
 *
 * 用法：
 *   CUBLAS_CHECK(cublasCreate(&handle_));
 *   CUBLAS_CHECK(cublasSgemm(...));
 *
 * 宏会自动把：
 * - 函数调用文本
 * - 当前文件
 * - 当前行号
 *
 * 传给 cublas_check。
 */
#define CUBLAS_CHECK(call) \
    cublas_check((call), #call, __FILE__, __LINE__)

/**
 * @brief CUDA 运行时上下文。
 *
 * 当前版本主要负责维护一个长期存在的 cuBLAS handle。
 *
 * 之前如果每次 GEMM 都执行：
 *
 *   cublasCreate(...)
 *   cublasSgemm(...)
 *   cublasDestroy(...)
 *
 * 会产生不必要的额外开销。
 *
 * 使用 CudaContext 后：
 *
 *   程序第一次调用 GEMM
 *      -> 创建一次 cuBLAS handle
 *
 *   后续所有 GEMM
 *      -> 复用同一个 handle
 *
 *   程序退出
 *      -> 自动销毁 handle
 *
 * 当前设计适合：
 * - 单进程
 * - 单 GPU
 * - 单 host 线程
 *
 * 后续如果支持多 GPU、多 stream、多线程，
 * 可以扩展为每张 GPU 一个 CudaContext。
 */
class CudaContext {
public:
    /**
     * @brief 获取全局唯一的 CUDA 上下文实例。
     *
     * 使用 Meyers Singleton：
     *
     * static CudaContext context;
     *
     * C++11 起，局部 static 对象初始化是线程安全的。
     *
     * @return 全局唯一的 CudaContext 实例。
     */
    static CudaContext& instance();

    // 禁止拷贝构造。
    // 因为 cuBLAS handle 是资源句柄，不能让多个对象重复管理它。
    CudaContext(const CudaContext&) = delete;

    // 禁止拷贝赋值。
    CudaContext& operator=(const CudaContext&) = delete;

    /**
     * @brief 获取当前复用的 cuBLAS handle。
     *
     * noexcept 表示该函数不会抛出异常。
     * const 表示该函数不会修改 CudaContext 自身状态。
     *
     * @return cuBLAS handle，可直接传给 cublasSgemm 等函数。
     */
    [[nodiscard]] cublasHandle_t cublas_handle() const noexcept {
        return handle_;
    }

private:
    /**
     * @brief 私有构造函数。
     *
     * 外部不能直接：
     *
     *   CudaContext ctx;
     *
     * 只能通过：
     *
     *   CudaContext::instance();
     *
     * 获取唯一实例。
     */
    CudaContext();

    /**
     * @brief 私有析构函数。
     *
     * 程序退出时，局部 static 的 context 会自动析构，
     * 其中会执行 cublasDestroy(handle_)。
     */
    ~CudaContext();

    /**
     * @brief cuBLAS 上下文句柄。
     *
     * 它内部保存 cuBLAS 的运行时状态，例如：
     * - 当前 stream
     * - math mode
     * - GEMM 相关配置
     *
     * 初始化前为 nullptr。
     */
    cublasHandle_t handle_ = nullptr;
};