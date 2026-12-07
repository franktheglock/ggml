#pragma once
#include "common.cuh"

// Scoped 1-slot quantized activation cache (lives inside one graph eval, invalidated on any
// overlapping write). Avoids re-quantizing identical activations shared by Q, K, and V projections.
struct ggml_cuda_sd_qgemm_x_cache_guard {
    ggml_backend_cuda_context & ctx;
    ggml_cuda_pool_alloc<int8_t> x_i8;
    ggml_cuda_pool_alloc<float>  x_sc;
    const void * x_ptr   = nullptr;
    size_t       x_bytes = 0;
    int          N       = 0;
    int          K       = 0;
    int          mode    = 0;
    bool         enabled = false;

    ggml_cuda_sd_qgemm_x_cache_guard(ggml_backend_cuda_context & ctx, bool enable);
    ~ggml_cuda_sd_qgemm_x_cache_guard();
    void invalidate_if_overlaps(const void * ptr, size_t nbytes);
    void invalidate_all();
};

// Standard Q4_K/Q6_K INT8 Tensor-Core GEMM (+ optional out_scale).
bool ggml_cuda_sd_qgemm_try(ggml_backend_cuda_context & ctx,
                            const ggml_tensor * src0,
                            const ggml_tensor * src1,
                            ggml_tensor * dst,
                            float out_scale = 1.0f);

// Fused Q4_K/Q6_K GEMM + GATED_RESIDUAL [+ optional LN_MODULATE].
bool ggml_cuda_sd_qgemm_gated_res_try(ggml_backend_cuda_context & ctx,
                                      const ggml_tensor * w,
                                      const ggml_tensor * x_in,
                                      ggml_tensor * mm_tmp,
                                      ggml_tensor * gr_node,
                                      ggml_tensor * ln_node,
                                      float out_scale = 1.0f);

// Fused Mega-MLP: gate_up(Q4_K/Q6_K) -> SwiGLU -> quant_i8 -> mlp_out(Q4_K/Q6_K)
// [+ optional GATED_RESIDUAL [+ optional LN_MODULATE]].
bool ggml_cuda_sd_qgemm_swiglu_mlp_try(ggml_backend_cuda_context & ctx,
                                       const ggml_tensor * w_gate_up,
                                       const ggml_tensor * x_in,
                                       ggml_tensor * gate_up_tmp,
                                       const ggml_tensor * w_out,
                                       ggml_tensor * mlp_out_node,
                                       ggml_tensor * gr_node,
                                       ggml_tensor * ln_node,
                                       bool gate_first);

// Fused Q4_K/Q6_K GEMM + per-head RMSNorm + RoPE [+ optional prefix_k concat on dim 1].
bool ggml_cuda_sd_qgemm_rms_rope_try(ggml_backend_cuda_context & ctx,
                                     const ggml_tensor * w,
                                     const ggml_tensor * x_in,
                                     ggml_tensor * mm_tmp,
                                     const ggml_tensor * rope_node,
                                     const ggml_tensor * prefix_k,
                                     ggml_tensor * out_node);

// Fused Q4_K/Q6_K GEMM + optional prefix_v concat(dim 2) + permute(0,2,1,3) + cont + F16 cast.
bool ggml_cuda_sd_qgemm_v_prep_f16_try(ggml_backend_cuda_context & ctx,
                                       const ggml_tensor * w,
                                       const ggml_tensor * x_in,
                                       ggml_tensor * mm_tmp,
                                       const ggml_tensor * prefix_v,
                                       int64_t head_dim,
                                       int64_t n_head,
                                       ggml_tensor * out_f16_node);

// Standalone F32 V-prep: optional prefix_v concat(dim 2) + permute(0,2,1,3) + cont + F16 cast.
void ggml_cuda_sd_v_prep_f16(ggml_backend_cuda_context & ctx,
                             const ggml_tensor * prefix_v,
                             const ggml_tensor * v_f32,
                             ggml_tensor * out_f16_node);

// Standalone F32 GATED_RESIDUAL + LN_MODULATE (2 outputs).
void ggml_cuda_sd_gated_res_ln_mod(ggml_backend_cuda_context & ctx,
                                   ggml_tensor * gr_node,
                                   ggml_tensor * ln_node);
