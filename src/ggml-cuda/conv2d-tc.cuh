#pragma once
#include "common.cuh"

// Returns false when the tensor-core path does not apply; the caller then uses the generic kernels.
bool ggml_cuda_conv2d_tc(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                         const float * bias = nullptr, const float * residual = nullptr,
                         float * out_override = nullptr);

bool ggml_cuda_conv2d_tc_up2x_supported(int device, const ggml_tensor * op);
void ggml_cuda_conv2d_tc_up2x(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
