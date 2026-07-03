#pragma once
#include "tensor.h"

struct QKV { Tensor q; Tensor k; Tensor v; };
struct AddRmsNormResult { Tensor norm; Tensor residual; };

Tensor residual_add_cuda_forward(const Tensor& a, const Tensor& b);
Tensor rmsnorm_cuda_forward(const Tensor& input, const Tensor& weight, float eps);
AddRmsNormResult add_rmsnorm_fused_cuda_forward(const Tensor& input, const Tensor& residual, const Tensor& weight, float eps);
Tensor gemm_cuda_forward(const Tensor& a, const Tensor& b);
QKV attn_layout_transform_cuda_forward(const Tensor& packed_qkv, int B, int T, int num_heads, int head_dim);
void rope_qk_cuda_inplace(Tensor& q, Tensor& k, int B, int T, int num_heads, int head_dim);
Tensor flash_attention_prefill_cuda_forward(const Tensor& q, const Tensor& k, const Tensor& v, int B, int T, int num_heads, int head_dim);
Tensor swiglu_cuda_forward(const Tensor& gate, const Tensor& up);
