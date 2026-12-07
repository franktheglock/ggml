#pragma once
#include "common.cuh"

void ggml_cuda_sd_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_sd_fused_supported(int device, const ggml_tensor * op);
