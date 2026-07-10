cmake_minimum_required(VERSION 3.20)
project(mini_llama_prefill LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 86)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3")

find_package(CUDAToolkit REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)

enable_testing()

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

add_executable(attention_bench benchmarks/attention_bench.cu)
target_link_libraries(attention_bench PRIVATE mini_llama_core)

add_test(
  NAME block_correctness_smoke
  COMMAND ${Python3_EXECUTABLE}
          ${CMAKE_SOURCE_DIR}/tests/run_block_correctness.py
          $<TARGET_FILE:block_prefill>
          --smoke
)

add_test(
  NAME block_correctness_all_shapes
  COMMAND ${Python3_EXECUTABLE}
          ${CMAKE_SOURCE_DIR}/tests/run_block_correctness.py
          $<TARGET_FILE:block_prefill>
          --all
)
