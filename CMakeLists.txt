cmake_minimum_required(VERSION 3.20)
project(mini_llama_prefill LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 120)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3")

find_package(CUDAToolkit REQUIRED)

add_library(mini_llama_core
  src/tensor.cpp
  src/network.cpp
  src/cuda_context.cpp
  src/transformer_block.cpp
  src/gemm_cuda.cu
  src/residual_add_cuda.cu
  src/rmsnorm_cuda.cu
  src/attn_layout_transform_cuda.cu
  src/rope_cuda.cu
  src/attention_cuda.cu
  src/swiglu_cuda.cu
)

target_include_directories(mini_llama_core PUBLIC include)
target_link_libraries(mini_llama_core PUBLIC CUDA::cudart CUDA::cublas)

add_executable(block_prefill src/main.cpp)
target_link_libraries(block_prefill PRIVATE mini_llama_core)
