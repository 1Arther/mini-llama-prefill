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
  src/kv_cache.cpp
  src/decode_attention_workspace.cpp
  src/model_bundle.cpp
  src/llama_model_bundle.cpp
  src/rope_cache.cpp
  src/llama_kv_cache.cpp
  src/llama_model.cpp
  src/llama_causal_lm.cpp
  src/gemm_cuda.cu
  src/embedding_cuda.cu
  src/argmax_cuda.cu
  src/residual_add_cuda.cu
  src/rmsnorm_cuda.cu
  src/attn_layout_transform_cuda.cu
  src/rope_cuda.cu
  src/kv_cache_cuda.cu
  src/gqa_decode_attention_cuda.cu
  src/attention_cuda.cu
  src/swiglu_cuda.cu
)

target_include_directories(mini_llama_core PUBLIC include)
target_link_libraries(mini_llama_core PUBLIC CUDA::cudart CUDA::cublas)

add_executable(block_prefill src/main.cpp)
target_link_libraries(block_prefill PRIVATE mini_llama_core)

add_executable(block_prefill_decode src/decode_main.cpp)
target_link_libraries(block_prefill_decode PRIVATE mini_llama_core)

add_executable(attention_bench benchmarks/attention_bench.cu)
target_link_libraries(attention_bench PRIVATE mini_llama_core)

add_executable(decode_attention_bench benchmarks/decode_attention_bench.cu)
target_link_libraries(decode_attention_bench PRIVATE mini_llama_core)

add_executable(gemm_bench benchmarks/gemm_bench.cu)
target_link_libraries(gemm_bench PRIVATE mini_llama_core)

add_executable(decode_error_cases tests/decode_error_cases.cpp)
target_link_libraries(decode_error_cases PRIVATE mini_llama_core)

add_executable(rope_style_dump tests/rope_style_dump.cpp)
target_link_libraries(rope_style_dump PRIVATE mini_llama_core)

add_executable(real_llama_layer src/real_llama_main.cpp)
target_link_libraries(real_llama_layer PRIVATE mini_llama_core)

add_executable(llama_generate src/llama_generate_main.cpp)
target_link_libraries(llama_generate PRIVATE mini_llama_core)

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

add_test(
  NAME decode_correctness_smoke
  COMMAND ${Python3_EXECUTABLE}
          ${CMAKE_SOURCE_DIR}/tests/run_decode_correctness.py
          $<TARGET_FILE:block_prefill_decode>
          --smoke
)

add_test(
  NAME decode_correctness_all
  COMMAND ${Python3_EXECUTABLE}
          ${CMAKE_SOURCE_DIR}/tests/run_decode_correctness.py
          $<TARGET_FILE:block_prefill_decode>
          --all
)

add_test(
  NAME decode_error_cases
  COMMAND $<TARGET_FILE:decode_error_cases>
)

add_test(
  NAME rope_style_correctness
  COMMAND ${Python3_EXECUTABLE}
          ${CMAKE_SOURCE_DIR}/tests/run_rope_style_correctness.py
          $<TARGET_FILE:rope_style_dump>
)


add_test(
  NAME split_kv_correctness_smoke
  COMMAND ${Python3_EXECUTABLE}
          ${CMAKE_SOURCE_DIR}/tests/run_split_kv_correctness.py
          $<TARGET_FILE:decode_attention_bench>
          --smoke
)

add_test(
  NAME bf16_gemm_correctness
  COMMAND ${Python3_EXECUTABLE}
          ${CMAKE_SOURCE_DIR}/tests/run_gemm_correctness.py
          $<TARGET_FILE:gemm_bench>
)

add_test(
  NAME split_kv_correctness_all
  COMMAND ${Python3_EXECUTABLE}
          ${CMAKE_SOURCE_DIR}/tests/run_split_kv_correctness.py
          $<TARGET_FILE:decode_attention_bench>
          --all
          --warmup 1
          --iters 3
)
set_tests_properties(split_kv_correctness_all PROPERTIES TIMEOUT 600)

# 真实模型不属于普通构建依赖。只有调用者显式提供模型与 bundle 时才注册。
set(REAL_LLAMA_MODEL_DIR "" CACHE STRING "Hugging Face model id/path for full correctness")
set(REAL_LLAMA_BUNDLE_DIR "" CACHE PATH "Exported full LLaMA bundle directory")
if(REAL_LLAMA_MODEL_DIR AND REAL_LLAMA_BUNDLE_DIR)
  add_test(
    NAME full_llama_correctness
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_SOURCE_DIR}/tests/run_full_model_correctness.py
            --model ${REAL_LLAMA_MODEL_DIR}
            --bundle ${REAL_LLAMA_BUNDLE_DIR}
            --binary $<TARGET_FILE:llama_generate>
            --max-new-tokens 2
            --output ${CMAKE_BINARY_DIR}/full_llama_correctness_artifacts
  )
  set_tests_properties(full_llama_correctness PROPERTIES TIMEOUT 1800)
endif()
