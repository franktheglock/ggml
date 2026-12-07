// On-the-fly Q4_K / Q6_K -> INT8 Tensor-Core GEMM and fused DiT megakernels via cuBLAS INT8->INT32.
//
// Each 256-element superblock is processed by a single 32-lane warp holding 8 elements per lane
// (l*4+{0..3} and 128+l*4+{0..3}), enabling coalesced uint32/float4 loads, zero-sync warp-level
// 256-point bent-sequence Walsh-Hadamard transforms, and coalesced int32 packed int8 stores.
#include "sd-qgemm.cuh"

#include <cstdint>
#include <cstdlib>

namespace {

// 0 = off, 1 = raw INT8, 2 = bent8 warp FWHT-256 (default).
static int sd_qgemm_mode() {
    static const int mode = [] {
        const char * env = getenv("GGML_CUDA_SD_INT8_GEMM");
        return env != nullptr ? atoi(env) : 2;
    }();
    return mode;
}

thread_local ggml_cuda_sd_qgemm_x_cache_guard * g_x_cache = nullptr;

// Exact 8-bit Maiorana-McFarland bent sequence: flat Walsh spectrum (|H[k]| = 16 for all k),
// eliminating both DC spikes (e.g. post-SiLU) and channel outliers in 2 instructions.
__device__ __forceinline__ float bent8_sign(int idx8) {
    return (__popc((idx8 & 15) & (idx8 >> 4)) & 1) ? -1.0f : 1.0f;
}

// In-register 8-pt + warp 32-pt = exact 256-pt Hadamard (zero sync, zero smem). Scale = sqrt(256) = 16.
__device__ __forceinline__ void warp_fwht256(float (&v)[8], int lane) {
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        v[p] *= bent8_sign((lane << 3) | p);
    }
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float a = v[i], b = v[i + 1];
        v[i] = a + b;
        v[i + 1] = a - b;
    }
#pragma unroll
    for (int i = 0; i < 8; i += 4) {
        const float a0 = v[i], b0 = v[i + 2], a1 = v[i + 1], b1 = v[i + 3];
        v[i] = a0 + b0;
        v[i + 2] = a0 - b0;
        v[i + 1] = a1 + b1;
        v[i + 3] = a1 - b1;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = v[i], b = v[i + 4];
        v[i] = a + b;
        v[i + 4] = a - b;
    }
#pragma unroll
    for (int stride = 1; stride < 32; stride <<= 1) {
        const bool hi = (lane & stride) != 0;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const float other = __shfl_xor_sync(0xffffffff, v[p], stride);
            v[p]              = hi ? (other - v[p]) : (v[p] + other);
        }
    }
}

__device__ __forceinline__ uint32_t pack_i8x4(float v0, float v1, float v2, float v3, float inv_s) {
    const uint32_t b0 = (uint8_t) (int8_t) __float2int_rn(v0 * inv_s);
    const uint32_t b1 = (uint8_t) (int8_t) __float2int_rn(v1 * inv_s);
    const uint32_t b2 = (uint8_t) (int8_t) __float2int_rn(v2 * inv_s);
    const uint32_t b3 = (uint8_t) (int8_t) __float2int_rn(v3 * inv_s);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ float block_reduce_max256(float amax, float * s_max) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
    }
    if (lane == 0) {
        s_max[warp] = amax;
    }
    __syncthreads();
    if (warp == 0) {
        float mx = lane < 8 ? s_max[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
        }
        if (lane == 0) {
            s_max[0] = mx;
        }
    }
    __syncthreads();
    return s_max[0];
}

__device__ __forceinline__ float block_reduce_sum256(float v, float * red) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, o);
    }
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    __syncthreads();
    if (lane == 0) {
        red[warp] = v;
    }
    __syncthreads();
    float t = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        t += red[i];
    }
    return t;
}

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j] >> 6) << 4);
    }
}

__device__ __forceinline__ void dequant_q4k_lane8(const block_q4_K & blk, int lane, float (&v)[8]) {
    const float d    = __low2float(blk.dm);
    const float dmin = __high2float(blk.dm);
    const int   j0   = lane >> 3;
    const int   c0   = j0 >> 1;
    const int   hi0  = j0 & 1;
    const int   off  = (lane & 7) * 4;

    uint8_t sc0, mn0, sc1, mn1;
    get_scale_min_k4(j0,     blk.scales, sc0, mn0);
    get_scale_min_k4(j0 + 4, blk.scales, sc1, mn1);
    const float s0 = d * (float) sc0, m0 = dmin * (float) mn0;
    const float s1 = d * (float) sc1, m1 = dmin * (float) mn1;

    uint32_t q0, q1;
    memcpy(&q0, blk.qs + c0 * 32 + off, 4);
    memcpy(&q1, blk.qs + (c0 + 2) * 32 + off, 4);
    const int sh = hi0 * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i]     = s0 * (float) ((q0 >> (8 * i + sh)) & 0xF) - m0;
        v[i + 4] = s1 * (float) ((q1 >> (8 * i + sh)) & 0xF) - m1;
    }
}

__device__ __forceinline__ void dequant_q6k_lane8(const block_q6_K & blk, int lane, float (&v)[8]) {
    const float d     = __half2float(blk.d);
    const int   q_idx = lane >> 3;
    const int   off   = (lane & 7) * 4;
    const int   ql_o  = 32 * (q_idx & 1) + off;
    const int   ql_sh = (q_idx >= 2) ? 4 : 0;
    const int   qh_sh = 2 * q_idx;

    const float s0 = d * (float) blk.scales[lane >> 2];
    const float s1 = d * (float) blk.scales[8 + (lane >> 2)];

    uint32_t ql0, qh0, ql1, qh1;
    memcpy(&ql0, blk.ql + ql_o, 4);
    memcpy(&qh0, blk.qh + off, 4);
    memcpy(&ql1, blk.ql + 64 + ql_o, 4);
    memcpy(&qh1, blk.qh + 32 + off, 4);

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int n0 = ((ql0 >> (8 * i + ql_sh)) & 0xF) | (((qh0 >> (8 * i + qh_sh)) & 3) << 4);
        const int n1 = ((ql1 >> (8 * i + ql_sh)) & 0xF) | (((qh1 >> (8 * i + qh_sh)) & 3) << 4);
        v[i]         = s0 * (float) (n0 - 32);
        v[i + 4]     = s1 * (float) (n1 - 32);
    }
}

template <int MODE>
__device__ __forceinline__ float mode_scale_inv() {
    return MODE == 1 ? 1.0f : (1.0f / 16.0f);
}

template <typename BlockT, int MODE, int SB_PER_WARP>
__global__ void __launch_bounds__(256)
    dequant_qk_to_i8_fast_kernel(const BlockT * __restrict__ W, int8_t * __restrict__ W_i8,
                                 float * __restrict__ W_scale, const int K) {
    const int m    = blockIdx.x;
    const int n_sb = K >> 8;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    __shared__ float s_max[8];
    const BlockT * row = W + (int64_t) m * n_sb;
    float vals[SB_PER_WARP][8];
    float amax = 0.0f;

#pragma unroll
    for (int s = 0; s < SB_PER_WARP; ++s) {
        const int sb = s * 8 + warp;
        if constexpr (std::is_same<BlockT, block_q4_K>::value) {
            dequant_q4k_lane8(row[sb], lane, vals[s]);
        } else {
            dequant_q6k_lane8(row[sb], lane, vals[s]);
        }
        if constexpr (MODE != 1) {
            warp_fwht256(vals[s], lane);
        }
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            amax = fmaxf(amax, fabsf(vals[s][p]));
        }
    }

    const float mx    = block_reduce_max256(amax, s_max);
    const float inv_s = mx > 0.0f ? 127.0f / mx : 0.0f;
    if (threadIdx.x == 0) {
        W_scale[m] = (mx / 127.0f) * mode_scale_inv<MODE>();
    }

    uint32_t * out32 = (uint32_t *) (W_i8 + (int64_t) m * K);
#pragma unroll
    for (int s = 0; s < SB_PER_WARP; ++s) {
        const int sb                = s * 8 + warp;
        out32[sb * 64 + lane]       = pack_i8x4(vals[s][0], vals[s][1], vals[s][2], vals[s][3], inv_s);
        out32[sb * 64 + 32 + lane]  = pack_i8x4(vals[s][4], vals[s][5], vals[s][6], vals[s][7], inv_s);
    }
}

template <int MODE, int SB_PER_WARP>
__global__ void __launch_bounds__(256)
    quant_x_to_i8_fast_kernel(const float * __restrict__ X, int8_t * __restrict__ X_i8,
                              float * __restrict__ X_scale, const int K) {
    const int n    = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    __shared__ float s_max[8];
    const float4 * row4 = (const float4 *) (X + (int64_t) n * K);
    float vals[SB_PER_WARP][8];
    float amax = 0.0f;

#pragma unroll
    for (int s = 0; s < SB_PER_WARP; ++s) {
        const int    sb = s * 8 + warp;
        const float4 a  = row4[sb * 64 + lane];
        const float4 b  = row4[sb * 64 + 32 + lane];
        vals[s][0] = a.x; vals[s][1] = a.y; vals[s][2] = a.z; vals[s][3] = a.w;
        vals[s][4] = b.x; vals[s][5] = b.y; vals[s][6] = b.z; vals[s][7] = b.w;
        if constexpr (MODE != 1) {
            warp_fwht256(vals[s], lane);
        }
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            amax = fmaxf(amax, fabsf(vals[s][p]));
        }
    }

    const float mx    = block_reduce_max256(amax, s_max);
    const float inv_s = mx > 0.0f ? 127.0f / mx : 0.0f;
    if (threadIdx.x == 0) {
        X_scale[n] = (mx / 127.0f) * mode_scale_inv<MODE>();
    }

    uint32_t * out32 = (uint32_t *) (X_i8 + (int64_t) n * K);
#pragma unroll
    for (int s = 0; s < SB_PER_WARP; ++s) {
        const int sb                = s * 8 + warp;
        out32[sb * 64 + lane]       = pack_i8x4(vals[s][0], vals[s][1], vals[s][2], vals[s][3], inv_s);
        out32[sb * 64 + 32 + lane]  = pack_i8x4(vals[s][4], vals[s][5], vals[s][6], vals[s][7], inv_s);
    }
}

template <typename BlockT, int MODE>
__global__ void __launch_bounds__(256)
    dequant_qk_to_i8_gen_kernel(const BlockT * __restrict__ W, int8_t * __restrict__ W_i8,
                                float * __restrict__ W_scale, const int K) {
    const int m    = blockIdx.x;
    const int n_sb = K >> 8;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    __shared__ float s_max[8];
    const BlockT * row = W + (int64_t) m * n_sb;
    float amax = 0.0f;

    for (int sb = warp; sb < n_sb; sb += 8) {
        float v[8];
        if constexpr (std::is_same<BlockT, block_q4_K>::value) {
            dequant_q4k_lane8(row[sb], lane, v);
        } else {
            dequant_q6k_lane8(row[sb], lane, v);
        }
        if constexpr (MODE != 1) {
            warp_fwht256(v, lane);
        }
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            amax = fmaxf(amax, fabsf(v[p]));
        }
    }
    const float mx    = block_reduce_max256(amax, s_max);
    const float inv_s = mx > 0.0f ? 127.0f / mx : 0.0f;
    if (threadIdx.x == 0) {
        W_scale[m] = (mx / 127.0f) * mode_scale_inv<MODE>();
    }
    uint32_t * out32 = (uint32_t *) (W_i8 + (int64_t) m * K);
    for (int sb = warp; sb < n_sb; sb += 8) {
        float v[8];
        if constexpr (std::is_same<BlockT, block_q4_K>::value) {
            dequant_q4k_lane8(row[sb], lane, v);
        } else {
            dequant_q6k_lane8(row[sb], lane, v);
        }
        if constexpr (MODE != 1) {
            warp_fwht256(v, lane);
        }
        out32[sb * 64 + lane]      = pack_i8x4(v[0], v[1], v[2], v[3], inv_s);
        out32[sb * 64 + 32 + lane] = pack_i8x4(v[4], v[5], v[6], v[7], inv_s);
    }
}

template <int MODE>
__global__ void __launch_bounds__(256)
    quant_x_to_i8_gen_kernel(const float * __restrict__ X, int8_t * __restrict__ X_i8,
                             float * __restrict__ X_scale, const int K) {
    const int n    = blockIdx.x;
    const int n_sb = K >> 8;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    __shared__ float s_max[8];
    const float4 * row4 = (const float4 *) (X + (int64_t) n * K);
    float amax = 0.0f;

    for (int sb = warp; sb < n_sb; sb += 8) {
        const float4 a = row4[sb * 64 + lane];
        const float4 b = row4[sb * 64 + 32 + lane];
        float v[8]     = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
        if constexpr (MODE != 1) {
            warp_fwht256(v, lane);
        }
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            amax = fmaxf(amax, fabsf(v[p]));
        }
    }
    const float mx    = block_reduce_max256(amax, s_max);
    const float inv_s = mx > 0.0f ? 127.0f / mx : 0.0f;
    if (threadIdx.x == 0) {
        X_scale[n] = (mx / 127.0f) * mode_scale_inv<MODE>();
    }
    uint32_t * out32 = (uint32_t *) (X_i8 + (int64_t) n * K);
    for (int sb = warp; sb < n_sb; sb += 8) {
        const float4 a = row4[sb * 64 + lane];
        const float4 b = row4[sb * 64 + 32 + lane];
        float v[8]     = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
        if constexpr (MODE != 1) {
            warp_fwht256(v, lane);
        }
        out32[sb * 64 + lane]      = pack_i8x4(v[0], v[1], v[2], v[3], inv_s);
        out32[sb * 64 + 32 + lane] = pack_i8x4(v[4], v[5], v[6], v[7], inv_s);
    }
}

__global__ void dequant_i32_epilogue_kernel(const int32_t * __restrict__ C_in, float * __restrict__ C_out,
                                            const float * __restrict__ W_scale, const float * __restrict__ X_scale,
                                            const int M, const int N, const float out_scale) {
    const int64_t idx   = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) * 4;
    const int64_t total = (int64_t) M * N;
    if (idx >= total) {
        return;
    }
    const int    n  = (int) (idx / M);
    const int    m  = (int) (idx - (int64_t) n * M);
    const float  xs = X_scale[n] * out_scale;
    const float4 ws = *(const float4 *) (W_scale + m);
    const int4   ci = *(const int4 *) (C_in + idx);
    float4       cf;
    cf.x = (float) ci.x * ws.x * xs;
    cf.y = (float) ci.y * ws.y * xs;
    cf.z = (float) ci.z * ws.z * xs;
    cf.w = (float) ci.w * ws.w * xs;
    *(float4 *) (C_out + idx) = cf;
}

// Mega-MLP bridge: reads gate_up INT32 [2*I, N], dequantizes, computes silu(gate)*up,
// applies optional warp FWHT-256, and writes INT8 [I, N_pad] + H_scale [N] in one pass.
__device__ __forceinline__ float silu_mul(float g, float u) {
    return (g / (1.0f + __expf(-g))) * u;
}

template <int MODE, int SB_PER_WARP>
__global__ void __launch_bounds__(256)
    i32_swiglu_to_i8_fast_kernel(const int32_t * __restrict__ C_i32, const float * __restrict__ W_scale,
                                 const float * __restrict__ X_scale, int8_t * __restrict__ H_i8,
                                 float * __restrict__ H_scale, const int I, const bool gate_first) {
    const int   n    = blockIdx.x;
    const int   warp = threadIdx.x >> 5;
    const int   lane = threadIdx.x & 31;
    const float xs   = X_scale[n];

    const int4 *   row_g = (const int4 *) (C_i32 + (int64_t) n * (2 * I) + (gate_first ? 0 : I));
    const int4 *   row_u = (const int4 *) (C_i32 + (int64_t) n * (2 * I) + (gate_first ? I : 0));
    const float4 * ws_g  = (const float4 *) (W_scale + (gate_first ? 0 : I));
    const float4 * ws_u  = (const float4 *) (W_scale + (gate_first ? I : 0));

    __shared__ float s_max[8];
    float vals[SB_PER_WARP][8];
    float amax = 0.0f;

#pragma unroll
    for (int s = 0; s < SB_PER_WARP; ++s) {
        const int sb = s * 8 + warp;
        const int o0 = sb * 64 + lane;
        const int o1 = o0 + 32;

        const int4   gi0 = row_g[o0], ui0 = row_u[o0];
        const float4 wg0 = ws_g[o0],  wu0 = ws_u[o0];
        vals[s][0] = silu_mul((float) gi0.x * wg0.x * xs, (float) ui0.x * wu0.x * xs);
        vals[s][1] = silu_mul((float) gi0.y * wg0.y * xs, (float) ui0.y * wu0.y * xs);
        vals[s][2] = silu_mul((float) gi0.z * wg0.z * xs, (float) ui0.z * wu0.z * xs);
        vals[s][3] = silu_mul((float) gi0.w * wg0.w * xs, (float) ui0.w * wu0.w * xs);

        const int4   gi1 = row_g[o1], ui1 = row_u[o1];
        const float4 wg1 = ws_g[o1],  wu1 = ws_u[o1];
        vals[s][4] = silu_mul((float) gi1.x * wg1.x * xs, (float) ui1.x * wu1.x * xs);
        vals[s][5] = silu_mul((float) gi1.y * wg1.y * xs, (float) ui1.y * wu1.y * xs);
        vals[s][6] = silu_mul((float) gi1.z * wg1.z * xs, (float) ui1.z * wu1.z * xs);
        vals[s][7] = silu_mul((float) gi1.w * wg1.w * xs, (float) ui1.w * wu1.w * xs);

        if constexpr (MODE != 1) {
            warp_fwht256(vals[s], lane);
        }
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            amax = fmaxf(amax, fabsf(vals[s][p]));
        }
    }

    const float mx    = block_reduce_max256(amax, s_max);
    const float inv_s = mx > 0.0f ? 127.0f / mx : 0.0f;
    if (threadIdx.x == 0) {
        H_scale[n] = (mx / 127.0f) * mode_scale_inv<MODE>();
    }

    uint32_t * out32 = (uint32_t *) (H_i8 + (int64_t) n * I);
#pragma unroll
    for (int s = 0; s < SB_PER_WARP; ++s) {
        const int sb                = s * 8 + warp;
        out32[sb * 64 + lane]       = pack_i8x4(vals[s][0], vals[s][1], vals[s][2], vals[s][3], inv_s);
        out32[sb * 64 + 32 + lane]  = pack_i8x4(vals[s][4], vals[s][5], vals[s][6], vals[s][7], inv_s);
    }
}

template <int MODE>
__global__ void __launch_bounds__(256)
    i32_swiglu_to_i8_gen_kernel(const int32_t * __restrict__ C_i32, const float * __restrict__ W_scale,
                                const float * __restrict__ X_scale, int8_t * __restrict__ H_i8,
                                float * __restrict__ H_scale, const int I, const bool gate_first) {
    const int   n    = blockIdx.x;
    const int   n_sb = I >> 8;
    const int   warp = threadIdx.x >> 5;
    const int   lane = threadIdx.x & 31;
    const float xs   = X_scale[n];

    const int4 *   row_g = (const int4 *) (C_i32 + (int64_t) n * (2 * I) + (gate_first ? 0 : I));
    const int4 *   row_u = (const int4 *) (C_i32 + (int64_t) n * (2 * I) + (gate_first ? I : 0));
    const float4 * ws_g  = (const float4 *) (W_scale + (gate_first ? 0 : I));
    const float4 * ws_u  = (const float4 *) (W_scale + (gate_first ? I : 0));

    __shared__ float s_max[8];
    float amax = 0.0f;

    auto compute_sb = [&](int sb, float (&v)[8]) {
        const int o0 = sb * 64 + lane, o1 = o0 + 32;
        const int4   gi0 = row_g[o0], ui0 = row_u[o0];
        const float4 wg0 = ws_g[o0],  wu0 = ws_u[o0];
        v[0] = silu_mul((float) gi0.x * wg0.x * xs, (float) ui0.x * wu0.x * xs);
        v[1] = silu_mul((float) gi0.y * wg0.y * xs, (float) ui0.y * wu0.y * xs);
        v[2] = silu_mul((float) gi0.z * wg0.z * xs, (float) ui0.z * wu0.z * xs);
        v[3] = silu_mul((float) gi0.w * wg0.w * xs, (float) ui0.w * wu0.w * xs);
        const int4   gi1 = row_g[o1], ui1 = row_u[o1];
        const float4 wg1 = ws_g[o1],  wu1 = ws_u[o1];
        v[4] = silu_mul((float) gi1.x * wg1.x * xs, (float) ui1.x * wu1.x * xs);
        v[5] = silu_mul((float) gi1.y * wg1.y * xs, (float) ui1.y * wu1.y * xs);
        v[6] = silu_mul((float) gi1.z * wg1.z * xs, (float) ui1.z * wu1.z * xs);
        v[7] = silu_mul((float) gi1.w * wg1.w * xs, (float) ui1.w * wu1.w * xs);
        if constexpr (MODE != 1) {
            warp_fwht256(v, lane);
        }
    };

    for (int sb = warp; sb < n_sb; sb += 8) {
        float v[8];
        compute_sb(sb, v);
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            amax = fmaxf(amax, fabsf(v[p]));
        }
    }
    const float mx    = block_reduce_max256(amax, s_max);
    const float inv_s = mx > 0.0f ? 127.0f / mx : 0.0f;
    if (threadIdx.x == 0) {
        H_scale[n] = (mx / 127.0f) * mode_scale_inv<MODE>();
    }
    uint32_t * out32 = (uint32_t *) (H_i8 + (int64_t) n * I);
    for (int sb = warp; sb < n_sb; sb += 8) {
        float v[8];
        compute_sb(sb, v);
        out32[sb * 64 + lane]      = pack_i8x4(v[0], v[1], v[2], v[3], inv_s);
        out32[sb * 64 + 32 + lane] = pack_i8x4(v[4], v[5], v[6], v[7], inv_s);
    }
}

// Fused (optional INT32 dequant +) GATED_RESIDUAL + optional LN_MODULATE.
// One block of 256 threads per token; vectorized float4/int4 loads/stores keep the row in registers.
template <bool FROM_I32, bool WITH_LN, int V4PT>
__global__ void __launch_bounds__(256)
    gated_res_ln_mod_kernel(const float * __restrict__ x,
                            const void * __restrict__ h_src,
                            const float * __restrict__ W_scale,
                            const float * __restrict__ X_scale,
                            const float out_scale,
                            const float * __restrict__ p_gate,
                            const int pg_prefix, const int64_t pg_nb1, const int64_t pg_nb2,
                            const float * __restrict__ p_mod,
                            const int pm_prefix, const int64_t pm_nb1, const int64_t pm_nb2,
                            const float eps,
                            float * __restrict__ y_res,
                            float * __restrict__ y_ln,
                            const int D, const int T) {
    __shared__ float red[8];
    const int     t   = blockIdx.x;
    const int     b   = blockIdx.y;
    const int     tok = b * T + t;
    const int64_t row = (int64_t) tok * D;
    const int     D4  = D >> 2;

    const float * pg = p_gate + b * pg_nb2 + (t < pg_prefix ? pg_nb1 : 0);
    const float * pm = WITH_LN ? (p_mod + b * pm_nb2 + (t < pm_prefix ? pm_nb1 : 0)) : nullptr;
    const float   xs = FROM_I32 ? (X_scale[tok] * out_scale) : 1.0f;

    const float4 * x4  = (const float4 *) (x + row);
    float4 *       yr4 = (float4 *) (y_res + row);

    float4 v[V4PT];
    float  sum = 0.0f;

#pragma unroll
    for (int i = 0; i < V4PT; ++i) {
        const int d4 = threadIdx.x + i * 256;
        if (d4 < D4) {
            const float4 xv = x4[d4];
            float4 hv;
            if constexpr (FROM_I32) {
                const int4   ci = ((const int4 *) ((const int32_t *) h_src + row))[d4];
                const float4 ws = ((const float4 *) W_scale)[d4];
                hv.x = (float) ci.x * ws.x * xs;
                hv.y = (float) ci.y * ws.y * xs;
                hv.z = (float) ci.z * ws.z * xs;
                hv.w = (float) ci.w * ws.w * xs;
            } else {
                hv = ((const float4 *) ((const float *) h_src + row))[d4];
            }
            const int d0 = d4 * 4;
            float4 o;
            o.x = xv.x + hv.x * tanhf(pg[d0 + 0]);
            o.y = xv.y + hv.y * tanhf(pg[d0 + 1]);
            o.z = xv.z + hv.z * tanhf(pg[d0 + 2]);
            o.w = xv.w + hv.w * tanhf(pg[d0 + 3]);
            yr4[d4] = o;
            v[i]    = o;
            if constexpr (WITH_LN) {
                sum += o.x + o.y + o.z + o.w;
            }
        } else {
            v[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    if constexpr (WITH_LN) {
        const float mean = block_reduce_sum256(sum, red) / D;
        float       var  = 0.0f;
#pragma unroll
        for (int i = 0; i < V4PT; ++i) {
            const int d4 = threadIdx.x + i * 256;
            if (d4 < D4) {
                const float c0 = v[i].x - mean;
                const float c1 = v[i].y - mean;
                const float c2 = v[i].z - mean;
                const float c3 = v[i].w - mean;
                var += c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3;
            }
        }
        const float inv = rsqrtf(block_reduce_sum256(var, red) / D + eps);
        float4 *    yl4 = (float4 *) (y_ln + row);
#pragma unroll
        for (int i = 0; i < V4PT; ++i) {
            const int d4 = threadIdx.x + i * 256;
            if (d4 < D4) {
                const int d0 = d4 * 4;
                float4 o;
                o.x = (v[i].x - mean) * inv * (1.0f + pm[d0 + 0]);
                o.y = (v[i].y - mean) * inv * (1.0f + pm[d0 + 1]);
                o.z = (v[i].z - mean) * inv * (1.0f + pm[d0 + 2]);
                o.w = (v[i].w - mean) * inv * (1.0f + pm[d0 + 3]);
                yl4[d4] = o;
            }
        }
    }
}

// Fused INT32 dequant + per-head RMSNorm + interleaved RoPE (+ optional prefix_k concat on dim 1).
// Warps iterate (b, l_cur, h) so C_i32 reads are sequential across warps and pe[l_cur] hits L1.
__global__ void i32_rms_rope_concat_kernel(const int32_t * __restrict__ C_i32,
                                           const float * __restrict__ W_scale,
                                           const float * __restrict__ X_scale,
                                           const float * __restrict__ w_norm,
                                           const float * __restrict__ pe,
                                           const float * __restrict__ prefix_k,
                                           float * __restrict__ y,
                                           const int H, const int L_pre, const int L,
                                           const int64_t cur_rows, const int64_t total_rows,
                                           const float eps) {
    constexpr int D    = 128;
    const int64_t r    = (int64_t) blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    const int     lane = threadIdx.x & 31;
    if (r >= total_rows) {
        return;
    }
    const int L_tot = L_pre + L;
    if (r >= cur_rows) {
        const int64_t rp = r - cur_rows;
        const int     l  = int(rp % L_pre);
        const int64_t bh = rp / L_pre;
        ((float4 *) (y + (bh * L_tot + l) * D))[lane] = ((const float4 *) (prefix_k + rp * D))[lane];
        return;
    }

    const int     h     = int(r % H);
    const int64_t tok   = r / H;
    const int     l_cur = int(tok % L);
    const int64_t b     = tok / L;

    const int4   ci = ((const int4 *) (C_i32 + r * D))[lane];
    const float4 ws = ((const float4 *) (W_scale + h * D))[lane];
    const float  xs = X_scale[tok];

    float4 v;
    v.x = (float) ci.x * ws.x * xs;
    v.y = (float) ci.y * ws.y * xs;
    v.z = (float) ci.z * ws.z * xs;
    v.w = (float) ci.w * ws.w * xs;

    float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ss += __shfl_xor_sync(0xffffffff, ss, o);
    }
    const float inv = rsqrtf(ss / D + eps);
    v.x *= inv;
    v.y *= inv;
    v.z *= inv;
    v.w *= inv;
    if (w_norm != nullptr) {
        const float4 g = ((const float4 *) w_norm)[lane];
        v.x *= g.x;
        v.y *= g.y;
        v.z *= g.z;
        v.w *= g.w;
    }
    const float4 * pp = (const float4 *) (pe + ((int64_t) l_cur * (D / 2) + 2 * lane) * 4);
    const float4   p0 = pp[0];
    const float4   p1 = pp[1];
    float4         o;
    o.x = p0.x * v.x + p0.y * v.y;
    o.y = p0.z * v.x + p0.w * v.y;
    o.z = p1.x * v.z + p1.y * v.w;
    o.w = p1.z * v.z + p1.w * v.w;
    ((float4 *) (y + ((b * H + h) * L_tot + L_pre + l_cur) * D))[lane] = o;
}

// Fused (INT32 dequant or F32) + optional prefix_v concat(dim 2) + permute(0,2,1,3) + F16 cast.
// Warps iterate (b, l_cur, h) so source reads are sequential across warps.
template <bool FROM_I32>
__global__ void v_prep_f16_kernel(const void * __restrict__ v_src,
                                  const float * __restrict__ W_scale,
                                  const float * __restrict__ X_scale,
                                  const float * __restrict__ prefix_v,
                                  half * __restrict__ y_f16,
                                  const int D, const int H, const int L_pre, const int L,
                                  const int64_t cur_rows, const int64_t total_rows) {
    const int64_t r    = (int64_t) blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    const int     lane = threadIdx.x & 31;
    if (r >= total_rows) {
        return;
    }
    const int L_tot = L_pre + L;
    const int D4    = D >> 2;

    if (r >= cur_rows) {
        const int64_t rp    = r - cur_rows;
        const int     h     = int(rp % H);
        const int64_t tok_p = rp / H;
        const int     l     = int(tok_p % L_pre);
        const int64_t b     = tok_p / L_pre;
        const float4 * src_row = (const float4 *) (prefix_v + rp * D);
        uint2 *        dst_row = (uint2 *) (y_f16 + ((b * H + h) * L_tot + l) * D);
        for (int d4 = lane; d4 < D4; d4 += 32) {
            const float4 v     = src_row[d4];
            half2        h2[2] = { __floats2half2_rn(v.x, v.y), __floats2half2_rn(v.z, v.w) };
            dst_row[d4]        = *(uint2 *) h2;
        }
        return;
    }

    const int     h     = int(r % H);
    const int64_t tok   = r / H;
    const int     l_cur = int(tok % L);
    const int64_t b     = tok / L;
    uint2 * dst_row     = (uint2 *) (y_f16 + ((b * H + h) * L_tot + L_pre + l_cur) * D);

    if constexpr (FROM_I32) {
        const int4 *   src_row = (const int4 *) ((const int32_t *) v_src + r * D);
        const float4 * ws_row  = (const float4 *) (W_scale + h * D);
        const float    xs      = X_scale[tok];
        for (int d4 = lane; d4 < D4; d4 += 32) {
            const int4   ci    = src_row[d4];
            const float4 ws    = ws_row[d4];
            half2        h2[2] = {
                __floats2half2_rn((float) ci.x * ws.x * xs, (float) ci.y * ws.y * xs),
                __floats2half2_rn((float) ci.z * ws.z * xs, (float) ci.w * ws.w * xs)
            };
            dst_row[d4] = *(uint2 *) h2;
        }
    } else {
        const float4 * src_row = (const float4 *) ((const float *) v_src + r * D);
        for (int d4 = lane; d4 < D4; d4 += 32) {
            const float4 v     = src_row[d4];
            half2        h2[2] = { __floats2half2_rn(v.x, v.y), __floats2half2_rn(v.z, v.w) };
            dst_row[d4]        = *(uint2 *) h2;
        }
    }
}

template <typename BlockT, int MODE>
static void launch_dequant_qk(const void * W, int8_t * W_i8, float * W_scale, int M, int K, cudaStream_t st) {
    if (K == 4096) {
        dequant_qk_to_i8_fast_kernel<BlockT, MODE, 2><<<M, 256, 0, st>>>((const BlockT *) W, W_i8, W_scale, K);
    } else if (K == 12288) {
        dequant_qk_to_i8_fast_kernel<BlockT, MODE, 6><<<M, 256, 0, st>>>((const BlockT *) W, W_i8, W_scale, K);
    } else {
        dequant_qk_to_i8_gen_kernel<BlockT, MODE><<<M, 256, 0, st>>>((const BlockT *) W, W_i8, W_scale, K);
    }
}

template <int MODE>
static void launch_quant_x(const float * X, int8_t * X_i8, float * X_scale, int N, int K, cudaStream_t st) {
    if (K == 4096) {
        quant_x_to_i8_fast_kernel<MODE, 2><<<N, 256, 0, st>>>(X, X_i8, X_scale, K);
    } else if (K == 12288) {
        quant_x_to_i8_fast_kernel<MODE, 6><<<N, 256, 0, st>>>(X, X_i8, X_scale, K);
    } else {
        quant_x_to_i8_gen_kernel<MODE><<<N, 256, 0, st>>>(X, X_i8, X_scale, K);
    }
}

static bool qgemm_shape_supported(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x,
                                  int & M_out, int & N_out, int & K_out, int & mode_out) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(ctx, w, x, M_out, N_out, K_out, mode_out);
    return false;
#else
    const int mode = sd_qgemm_mode();
    if (mode <= 0) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    if ((w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q6_K) || x->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(w) || !ggml_is_contiguous(x) || w->ne[2] != 1 || w->ne[3] != 1) {
        return false;
    }
    const int64_t K = w->ne[0];
    const int64_t M = w->ne[1];
    const int64_t N = x->ne[1] * x->ne[2] * x->ne[3];
    if (x->ne[0] != K || K < 1024 || M < 1024 || N < 256 || (K % 256) != 0 || (M % 4) != 0) {
        return false;
    }
    if (M > INT32_MAX || N > INT32_MAX - 4 || K > INT32_MAX || ((uintptr_t) x->data % 16) != 0) {
        return false;
    }
    M_out    = int(M);
    N_out    = int(N);
    K_out    = int(K);
    mode_out = (mode == 1) ? 1 : 2;
    return true;
#endif
}

// Quantizes X (using the 1-slot per-graph cache when eligible) and runs W_i8^T * X_i8 -> C_i32.
// Strictly LIFO pool allocation order: caller's x_sc_tmp (if needed) -> local x_i8_tmp -> local w_i8.
static void run_qgemm_to_i32(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const void * x_ptr,
                             int M, int N, int K, int mode, int32_t * c_i32,
                             float * w_sc_out, float *& x_sc_out,
                             ggml_cuda_pool_alloc<float> & x_sc_tmp,
                             const int8_t * prequant_x_i8 = nullptr, float * prequant_x_sc = nullptr) {
    const int    N_pad = GGML_PAD(N, 4);
    cudaStream_t st    = ctx.stream();

    ggml_cuda_pool_alloc<int8_t> x_i8_tmp(ctx.pool());
    const int8_t * x_i8_ptr = prequant_x_i8;
    if (prequant_x_i8 != nullptr) {
        x_sc_out = prequant_x_sc;
    } else {
        auto * cache = g_x_cache;
        const size_t need_x_bytes = (size_t) N_pad * K;
        const bool   can_cache    = cache != nullptr && cache->enabled && need_x_bytes <= 32 * 1024 * 1024;
        if (can_cache && cache->x_ptr == x_ptr && cache->N == N && cache->K == K && cache->mode == mode) {
            x_i8_ptr = cache->x_i8.get();
            x_sc_out = cache->x_sc.get();
        } else {
            int8_t * dst_xi8 = nullptr;
            float *  dst_xsc = nullptr;
            if (can_cache && need_x_bytes <= cache->x_i8.actual_size &&
                (size_t) N * sizeof(float) <= cache->x_sc.actual_size) {
                dst_xi8        = cache->x_i8.get();
                dst_xsc        = cache->x_sc.get();
                cache->x_ptr   = x_ptr;
                cache->x_bytes = (size_t) N * K * sizeof(float);
                cache->N       = N;
                cache->K       = K;
                cache->mode    = mode;
            } else {
                dst_xsc = x_sc_tmp.alloc((size_t) N);
                dst_xi8 = x_i8_tmp.alloc(need_x_bytes);
            }
            if (N_pad > N) {
                CUDA_CHECK(cudaMemsetAsync(dst_xi8 + (size_t) N * K, 0, (size_t) (N_pad - N) * K, st));
            }
            if (mode == 1) {
                launch_quant_x<1>((const float *) x_ptr, dst_xi8, dst_xsc, N, K, st);
            } else {
                launch_quant_x<2>((const float *) x_ptr, dst_xi8, dst_xsc, N, K, st);
            }
            x_i8_ptr = dst_xi8;
            x_sc_out = dst_xsc;
        }
    }

    ggml_cuda_pool_alloc<int8_t> w_i8(ctx.pool(), (size_t) M * K);
    if (w->type == GGML_TYPE_Q4_K) {
        if (mode == 1) {
            launch_dequant_qk<block_q4_K, 1>(w->data, w_i8.get(), w_sc_out, M, K, st);
        } else {
            launch_dequant_qk<block_q4_K, 2>(w->data, w_i8.get(), w_sc_out, M, K, st);
        }
    } else {
        if (mode == 1) {
            launch_dequant_qk<block_q6_K, 1>(w->data, w_i8.get(), w_sc_out, M, K, st);
        } else {
            launch_dequant_qk<block_q6_K, 2>(w->data, w_i8.get(), w_sc_out, M, K, st);
        }
    }

    const int32_t alpha = 1;
    const int32_t beta  = 0;
    CUBLAS_CHECK(cublasSetStream(ctx.cublas_handle(), st));
    CUBLAS_CHECK(cublasGemmEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                              M, N_pad, K,
                              &alpha,
                              w_i8.get(), CUDA_R_8I, K,
                              x_i8_ptr,   CUDA_R_8I, K,
                              &beta,
                              c_i32,      CUDA_R_32I, M,
                              CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

template <bool FROM_I32>
static void launch_gated_res_ln_mod(const float * x, const void * h_src,
                                    const float * w_sc, const float * x_sc, float out_scale,
                                    ggml_tensor * gr_node, ggml_tensor * ln_node, cudaStream_t st) {
    const ggml_tensor * pg_t   = gr_node->src[1];
    const int           D      = int(gr_node->ne[0]);
    const int           T      = int(gr_node->ne[1]);
    const int           B      = int(gr_node->ne[2] * gr_node->ne[3]);
    const int           pg_pre = ggml_get_op_params_i32(gr_node, 2);
    const int64_t       pg_nb1 = pg_t->nb[1] / sizeof(float);
    const int64_t       pg_nb2 = pg_t->ne[2] == 1 ? 0 : pg_t->nb[2] / sizeof(float);

    const float * pm_d   = nullptr;
    int           pm_pre = 0;
    int64_t       pm_nb1 = 0, pm_nb2 = 0;
    float         eps    = 1e-6f;
    float *       y_ln   = nullptr;
    if (ln_node != nullptr) {
        const ggml_tensor * pm_t = ln_node->src[1];
        pm_d   = (const float *) pm_t->data;
        eps    = ggml_get_op_params_f32(ln_node, 1);
        pm_pre = ggml_get_op_params_i32(ln_node, 2);
        pm_nb1 = pm_t->nb[1] / sizeof(float);
        pm_nb2 = pm_t->ne[2] == 1 ? 0 : pm_t->nb[2] / sizeof(float);
        y_ln   = (float *) ln_node->data;
    }

    const dim3 grid(T, B);
    const int  v4pt = ((D >> 2) + 255) / 256;
    auto go = [&](auto kernel) {
        kernel<<<grid, 256, 0, st>>>(
            x, h_src, w_sc, x_sc, out_scale,
            (const float *) pg_t->data, pg_pre, pg_nb1, pg_nb2,
            pm_d, pm_pre, pm_nb1, pm_nb2, eps,
            (float *) gr_node->data, y_ln, D, T);
    };
    if (ln_node != nullptr) {
        if (v4pt <= 2) {
            go(gated_res_ln_mod_kernel<FROM_I32, true, 2>);
        } else {
            go(gated_res_ln_mod_kernel<FROM_I32, true, 4>);
        }
    } else {
        if (v4pt <= 2) {
            go(gated_res_ln_mod_kernel<FROM_I32, false, 2>);
        } else {
            go(gated_res_ln_mod_kernel<FROM_I32, false, 4>);
        }
    }
}

}  // namespace

ggml_cuda_sd_qgemm_x_cache_guard::ggml_cuda_sd_qgemm_x_cache_guard(ggml_backend_cuda_context & ctx_, bool enable)
    : ctx(ctx_), x_i8(ctx_.pool()), x_sc(ctx_.pool()), enabled(false) {
    if (enable && sd_qgemm_mode() > 0) {
        const int cc = ggml_cuda_info().devices[ctx_.device].cc;
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE) {
            // Allocate once at the bottom of the LIFO pool stack so per-op pool allocs stay strictly nested.
            x_i8.alloc(32 * 1024 * 1024);
            x_sc.alloc(16384);
            enabled   = true;
            g_x_cache = this;
        }
    }
}

ggml_cuda_sd_qgemm_x_cache_guard::~ggml_cuda_sd_qgemm_x_cache_guard() {
    if (g_x_cache == this) {
        g_x_cache = nullptr;
    }
}

void ggml_cuda_sd_qgemm_x_cache_guard::invalidate_if_overlaps(const void * ptr, size_t nbytes) {
    if (!enabled || x_ptr == nullptr || ptr == nullptr || nbytes == 0) {
        return;
    }
    const uintptr_t a0 = (uintptr_t) x_ptr;
    const uintptr_t a1 = a0 + x_bytes;
    const uintptr_t b0 = (uintptr_t) ptr;
    const uintptr_t b1 = b0 + nbytes;
    if (b0 < a1 && a0 < b1) {
        x_ptr = nullptr;
    }
}

void ggml_cuda_sd_qgemm_x_cache_guard::invalidate_all() {
    x_ptr = nullptr;
}

bool ggml_cuda_sd_qgemm_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                            ggml_tensor * dst, float out_scale) {
    int M, N, K, mode;
    if (!qgemm_shape_supported(ctx, src0, src1, M, N, K, mode)) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
        dst->ne[0] != M || dst->ne[1] * dst->ne[2] * dst->ne[3] != N || ((uintptr_t) dst->data % 16) != 0) {
        return false;
    }

    const int    N_pad   = GGML_PAD(N, 4);
    const bool   inplace = (N == N_pad);
    cudaStream_t st      = ctx.stream();

    ggml_cuda_pool_alloc<float>   w_sc(ctx.pool(), (size_t) M);
    ggml_cuda_pool_alloc<int32_t> c_tmp(ctx.pool());
    ggml_cuda_pool_alloc<float>   x_sc_tmp(ctx.pool());
    int32_t * c_i32 = inplace ? (int32_t *) dst->data : c_tmp.alloc((size_t) M * N_pad);
    float *   x_sc  = nullptr;

    run_qgemm_to_i32(ctx, src0, src1->data, M, N, K, mode, c_i32, w_sc.get(), x_sc, x_sc_tmp);

    const int64_t n4 = ((int64_t) M * N) / 4;
    dequant_i32_epilogue_kernel<<<unsigned((n4 + 255) / 256), 256, 0, st>>>(
        c_i32, (float *) dst->data, w_sc.get(), x_sc, M, N, out_scale);
    return true;
}

bool ggml_cuda_sd_qgemm_gated_res_try(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x_in,
                                      ggml_tensor * mm_tmp, ggml_tensor * gr_node, ggml_tensor * ln_node,
                                      float out_scale) {
    int M, N, K, mode;
    if (!qgemm_shape_supported(ctx, w, x_in, M, N, K, mode)) {
        return false;
    }
    if (M > 4096 || (M % 4) != 0 || gr_node->ne[0] != M ||
        gr_node->ne[1] * gr_node->ne[2] * gr_node->ne[3] != N) {
        return false;
    }
    const ggml_tensor * res_x = gr_node->src[0];
    if (((uintptr_t) res_x->data % 16) != 0 || ((uintptr_t) gr_node->data % 16) != 0 ||
        (ln_node != nullptr && ((uintptr_t) ln_node->data % 16) != 0)) {
        return false;
    }

    const int    N_pad = GGML_PAD(N, 4);
    cudaStream_t st    = ctx.stream();

    ggml_cuda_pool_alloc<float>   w_sc(ctx.pool(), (size_t) M);
    ggml_cuda_pool_alloc<int32_t> c_tmp(ctx.pool());
    ggml_cuda_pool_alloc<float>   x_sc_tmp(ctx.pool());
    const bool reuse_mm = (N == N_pad) && mm_tmp != nullptr && mm_tmp->data != nullptr &&
                          ((uintptr_t) mm_tmp->data % 16) == 0 && mm_tmp->data != res_x->data &&
                          mm_tmp->data != x_in->data;
    int32_t * c_i32 = reuse_mm ? (int32_t *) mm_tmp->data : c_tmp.alloc((size_t) M * N_pad);
    float *   x_sc  = nullptr;

    run_qgemm_to_i32(ctx, w, x_in->data, M, N, K, mode, c_i32, w_sc.get(), x_sc, x_sc_tmp);
    launch_gated_res_ln_mod<true>((const float *) res_x->data, c_i32, w_sc.get(), x_sc, out_scale, gr_node, ln_node, st);
    return true;
}

bool ggml_cuda_sd_qgemm_swiglu_mlp_try(ggml_backend_cuda_context & ctx,
                                       const ggml_tensor * w_gate_up, const ggml_tensor * x_in,
                                       ggml_tensor * gate_up_tmp,
                                       const ggml_tensor * w_out, ggml_tensor * mlp_out_node,
                                       ggml_tensor * gr_node, ggml_tensor * ln_node, bool gate_first) {
    int M_gu, N, K_in, mode;
    if (!qgemm_shape_supported(ctx, w_gate_up, x_in, M_gu, N, K_in, mode)) {
        return false;
    }
    if ((M_gu % 512) != 0) {
        return false;
    }
    const int I = M_gu / 2;
    if ((w_out->type != GGML_TYPE_Q4_K && w_out->type != GGML_TYPE_Q6_K) ||
        !ggml_is_contiguous(w_out) || w_out->ne[2] != 1 || w_out->ne[3] != 1 || w_out->ne[0] != I) {
        return false;
    }
    const int M_out = int(w_out->ne[1]);
    if (M_out < 1024 || (M_out % 4) != 0 || mlp_out_node->ne[0] != M_out ||
        mlp_out_node->ne[1] * mlp_out_node->ne[2] * mlp_out_node->ne[3] != N) {
        return false;
    }
    if (gr_node != nullptr && (M_out > 4096 || ((uintptr_t) gr_node->src[0]->data % 16) != 0 ||
                               ((uintptr_t) gr_node->data % 16) != 0 ||
                               (ln_node != nullptr && ((uintptr_t) ln_node->data % 16) != 0))) {
        return false;
    }
    if (gr_node == nullptr && ((uintptr_t) mlp_out_node->data % 16) != 0) {
        return false;
    }

    const int    N_pad = GGML_PAD(N, 4);
    cudaStream_t st    = ctx.stream();

    // 1) gate_up GEMM -> C_i32_gu [2*I, N_pad]
    ggml_cuda_pool_alloc<int8_t> h_i8(ctx.pool(), (size_t) N_pad * I);
    ggml_cuda_pool_alloc<float>  h_sc(ctx.pool(), (size_t) N);
    {
        ggml_cuda_pool_alloc<float>   w_gu_sc(ctx.pool(), (size_t) M_gu);
        ggml_cuda_pool_alloc<int32_t> c_gu_tmp(ctx.pool());
        ggml_cuda_pool_alloc<float>   x_sc_tmp(ctx.pool());
        const bool reuse_gu = (N == N_pad) && gate_up_tmp != nullptr && gate_up_tmp->data != nullptr &&
                              ((uintptr_t) gate_up_tmp->data % 16) == 0 && gate_up_tmp->data != x_in->data;
        int32_t * c_gu_i32 = reuse_gu ? (int32_t *) gate_up_tmp->data : c_gu_tmp.alloc((size_t) M_gu * N_pad);
        float *   x_sc     = nullptr;

        run_qgemm_to_i32(ctx, w_gate_up, x_in->data, M_gu, N, K_in, mode, c_gu_i32, w_gu_sc.get(), x_sc, x_sc_tmp);

        // 2) Fused C_i32_gu -> SwiGLU -> bent8-FWHT256 -> (h_i8, h_sc)
        if (N_pad > N) {
            CUDA_CHECK(cudaMemsetAsync(h_i8.get() + (size_t) N * I, 0, (size_t) (N_pad - N) * I, st));
        }
        if (I == 12288) {
            if (mode == 1) {
                i32_swiglu_to_i8_fast_kernel<1, 6><<<N, 256, 0, st>>>(c_gu_i32, w_gu_sc.get(), x_sc, h_i8.get(), h_sc.get(), I, gate_first);
            } else {
                i32_swiglu_to_i8_fast_kernel<2, 6><<<N, 256, 0, st>>>(c_gu_i32, w_gu_sc.get(), x_sc, h_i8.get(), h_sc.get(), I, gate_first);
            }
        } else if (I == 4096) {
            if (mode == 1) {
                i32_swiglu_to_i8_fast_kernel<1, 2><<<N, 256, 0, st>>>(c_gu_i32, w_gu_sc.get(), x_sc, h_i8.get(), h_sc.get(), I, gate_first);
            } else {
                i32_swiglu_to_i8_fast_kernel<2, 2><<<N, 256, 0, st>>>(c_gu_i32, w_gu_sc.get(), x_sc, h_i8.get(), h_sc.get(), I, gate_first);
            }
        } else {
            if (mode == 1) {
                i32_swiglu_to_i8_gen_kernel<1><<<N, 256, 0, st>>>(c_gu_i32, w_gu_sc.get(), x_sc, h_i8.get(), h_sc.get(), I, gate_first);
            } else {
                i32_swiglu_to_i8_gen_kernel<2><<<N, 256, 0, st>>>(c_gu_i32, w_gu_sc.get(), x_sc, h_i8.get(), h_sc.get(), I, gate_first);
            }
        }
    }

    // 3) mlp_out GEMM using prequantized (h_i8, h_sc) -> C_i32_out -> epilogue or gated_res [+ ln_mod]
    ggml_cuda_pool_alloc<float>   w_out_sc(ctx.pool(), (size_t) M_out);
    ggml_cuda_pool_alloc<int32_t> c_out_tmp(ctx.pool());
    ggml_cuda_pool_alloc<float>   dummy_xsc(ctx.pool());
    const bool reuse_out = (N == N_pad) && ((uintptr_t) mlp_out_node->data % 16) == 0 &&
                           (gr_node == nullptr || mlp_out_node->data != gr_node->src[0]->data);
    int32_t * c_out_i32 = reuse_out ? (int32_t *) mlp_out_node->data : c_out_tmp.alloc((size_t) M_out * N_pad);
    float *   h_sc_used = nullptr;

    run_qgemm_to_i32(ctx, w_out, nullptr, M_out, N, I, mode, c_out_i32, w_out_sc.get(), h_sc_used,
                     dummy_xsc, h_i8.get(), h_sc.get());

    if (gr_node != nullptr) {
        launch_gated_res_ln_mod<true>((const float *) gr_node->src[0]->data, c_out_i32,
                                      w_out_sc.get(), h_sc_used, 1.0f, gr_node, ln_node, st);
    } else {
        const int64_t n4 = ((int64_t) M_out * N) / 4;
        dequant_i32_epilogue_kernel<<<unsigned((n4 + 255) / 256), 256, 0, st>>>(
            c_out_i32, (float *) mlp_out_node->data, w_out_sc.get(), h_sc_used, M_out, N, 1.0f);
    }
    return true;
}

bool ggml_cuda_sd_qgemm_rms_rope_try(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x_in,
                                     ggml_tensor * mm_tmp, const ggml_tensor * rope_node,
                                     const ggml_tensor * prefix_k, ggml_tensor * out_node) {
    int M, N, K, mode;
    if (!qgemm_shape_supported(ctx, w, x_in, M, N, K, mode)) {
        return false;
    }
    const ggml_tensor * r_src = rope_node->src[0];
    if (r_src->ne[0] != 128 || r_src->ne[1] * 128 != M || r_src->ne[2] * r_src->ne[3] != N) {
        return false;
    }
    const int H     = int(r_src->ne[1]);
    const int L     = int(r_src->ne[2]);
    const int B     = int(r_src->ne[3]);
    const int L_pre = prefix_k ? int(prefix_k->ne[1]) : 0;
    if (prefix_k != nullptr && (prefix_k->type != GGML_TYPE_F32 || !ggml_is_contiguous(prefix_k) ||
                                prefix_k->ne[0] != 128 || prefix_k->ne[2] * prefix_k->ne[3] != H * B ||
                                ((uintptr_t) prefix_k->data % 16) != 0)) {
        return false;
    }
    if (out_node->type != GGML_TYPE_F32 || !ggml_is_contiguous(out_node) || ((uintptr_t) out_node->data % 16) != 0) {
        return false;
    }

    const int    N_pad = GGML_PAD(N, 4);
    cudaStream_t st    = ctx.stream();

    ggml_cuda_pool_alloc<float>   w_sc(ctx.pool(), (size_t) M);
    ggml_cuda_pool_alloc<int32_t> c_tmp(ctx.pool());
    ggml_cuda_pool_alloc<float>   x_sc_tmp(ctx.pool());
    const bool reuse_mm = (N == N_pad) && mm_tmp != nullptr && mm_tmp->data != nullptr &&
                          ((uintptr_t) mm_tmp->data % 16) == 0 && mm_tmp->data != x_in->data &&
                          mm_tmp->data != out_node->data &&
                          (prefix_k == nullptr || mm_tmp->data != prefix_k->data);
    int32_t * c_i32 = reuse_mm ? (int32_t *) mm_tmp->data : c_tmp.alloc((size_t) M * N_pad);
    float *   x_sc  = nullptr;

    run_qgemm_to_i32(ctx, w, x_in->data, M, N, K, mode, c_i32, w_sc.get(), x_sc, x_sc_tmp);

    const ggml_tensor * pe       = rope_node->src[1];
    const ggml_tensor * w_norm   = rope_node->src[2];
    const int64_t       cur_rows = (int64_t) B * L * H;
    const int64_t       rows     = (int64_t) B * H * (L_pre + L);
    i32_rms_rope_concat_kernel<<<unsigned((rows + 7) / 8), 256, 0, st>>>(
        c_i32, w_sc.get(), x_sc,
        w_norm ? (const float *) w_norm->data : nullptr,
        (const float *) pe->data,
        prefix_k ? (const float *) prefix_k->data : nullptr,
        (float *) out_node->data,
        H, L_pre, L, cur_rows, rows, ggml_get_op_params_f32(rope_node, 1));
    return true;
}

bool ggml_cuda_sd_qgemm_v_prep_f16_try(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x_in,
                                       ggml_tensor * mm_tmp, const ggml_tensor * prefix_v,
                                       int64_t head_dim, int64_t n_head, ggml_tensor * out_f16_node) {
    int M, N, K, mode;
    if (!qgemm_shape_supported(ctx, w, x_in, M, N, K, mode)) {
        return false;
    }
    if ((head_dim % 4) != 0 || head_dim * n_head != M) {
        return false;
    }
    const int D     = int(head_dim);
    const int H     = int(n_head);
    const int B     = int(out_f16_node->ne[3]);
    const int L_pre = prefix_v ? int(prefix_v->ne[2]) : 0;
    const int L     = N / B;
    if (L * B != N || out_f16_node->type != GGML_TYPE_F16 || !ggml_is_contiguous(out_f16_node) ||
        out_f16_node->ne[0] != D || out_f16_node->ne[1] != L_pre + L || out_f16_node->ne[2] != H) {
        return false;
    }
    if (prefix_v != nullptr && (prefix_v->type != GGML_TYPE_F32 || !ggml_is_contiguous(prefix_v) ||
                                prefix_v->ne[0] != D || prefix_v->ne[1] != H || prefix_v->ne[3] != B ||
                                ((uintptr_t) prefix_v->data % 16) != 0)) {
        return false;
    }

    const int    N_pad = GGML_PAD(N, 4);
    cudaStream_t st    = ctx.stream();

    ggml_cuda_pool_alloc<float>   w_sc(ctx.pool(), (size_t) M);
    ggml_cuda_pool_alloc<int32_t> c_tmp(ctx.pool());
    ggml_cuda_pool_alloc<float>   x_sc_tmp(ctx.pool());
    const bool reuse_mm = (N == N_pad) && mm_tmp != nullptr && mm_tmp->data != nullptr &&
                          ((uintptr_t) mm_tmp->data % 16) == 0 && mm_tmp->data != x_in->data &&
                          mm_tmp->data != out_f16_node->data &&
                          (prefix_v == nullptr || mm_tmp->data != prefix_v->data);
    int32_t * c_i32 = reuse_mm ? (int32_t *) mm_tmp->data : c_tmp.alloc((size_t) M * N_pad);
    float *   x_sc  = nullptr;

    run_qgemm_to_i32(ctx, w, x_in->data, M, N, K, mode, c_i32, w_sc.get(), x_sc, x_sc_tmp);

    const int64_t cur_rows = (int64_t) B * L * H;
    const int64_t rows     = (int64_t) B * H * (L_pre + L);
    v_prep_f16_kernel<true><<<unsigned((rows + 7) / 8), 256, 0, st>>>(
        c_i32, w_sc.get(), x_sc,
        prefix_v ? (const float *) prefix_v->data : nullptr,
        (half *) out_f16_node->data,
        D, H, L_pre, L, cur_rows, rows);
    return true;
}

void ggml_cuda_sd_v_prep_f16(ggml_backend_cuda_context & ctx, const ggml_tensor * prefix_v,
                             const ggml_tensor * v_f32, ggml_tensor * out_f16_node) {
    const int     D        = int(v_f32->ne[0]);
    const int     H        = int(v_f32->ne[1]);
    const int     L        = int(v_f32->ne[2]);
    const int     B        = int(v_f32->ne[3]);
    const int     L_pre    = prefix_v ? int(prefix_v->ne[2]) : 0;
    const int64_t cur_rows = (int64_t) B * L * H;
    const int64_t rows     = (int64_t) B * H * (L_pre + L);
    v_prep_f16_kernel<false><<<unsigned((rows + 7) / 8), 256, 0, ctx.stream()>>>(
        v_f32->data, nullptr, nullptr,
        prefix_v ? (const float *) prefix_v->data : nullptr,
        (half *) out_f16_node->data,
        D, H, L_pre, L, cur_rows, rows);
}

void ggml_cuda_sd_gated_res_ln_mod(ggml_backend_cuda_context & ctx, ggml_tensor * gr_node, ggml_tensor * ln_node) {
    launch_gated_res_ln_mod<false>((const float *) gr_node->src[0]->data, gr_node->src[2]->data,
                                   nullptr, nullptr, 1.0f, gr_node, ln_node, ctx.stream());
}
