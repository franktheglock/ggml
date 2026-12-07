#include "sd-fused.cuh"
#include "conv2d-tc.cuh"

namespace {

template <typename T> __device__ __forceinline__ float to_f32(T v);
template <> __device__ __forceinline__ float to_f32<float>(float v) { return v; }
template <> __device__ __forceinline__ float to_f32<half>(half v) { return __half2float(v); }

template <typename T> __device__ __forceinline__ T from_f32(float v);
template <> __device__ __forceinline__ float from_f32<float>(float v) { return v; }
template <> __device__ __forceinline__ half from_f32<half>(float v) { return __float2half(v); }

constexpr int CN_PX = 32;  // pixels per block (one warp-row, coalesced)
constexpr int CN_CG = 8;   // channel groups per block

// Channel-dim RMSNorm in the native [S, C] layout (S = W*H*T contiguous), so no
// permute/cont round trips are needed. Each block owns 32 pixels; 8 thread rows
// stride over channels and reduce through shared memory.
template <typename Ti, typename To, bool silu>
__global__ void __launch_bounds__(CN_PX * CN_CG)
    chan_rms_norm_kernel(const Ti * __restrict__ x, const float * __restrict__ gamma, To * __restrict__ y,
                         const int64_t S, const int C, const float eps) {
    __shared__ float part[CN_CG][CN_PX];
    const int64_t s     = (int64_t) blockIdx.x * CN_PX + threadIdx.x;
    const bool    valid = s < S;
    const int64_t batch = (int64_t) blockIdx.y * C * S;

    float sum = 0.0f;
    if (valid) {
        for (int c = threadIdx.y; c < C; c += CN_CG) {
            const float v = to_f32(x[batch + c * S + s]);
            sum += v * v;
        }
    }
    part[threadIdx.y][threadIdx.x] = sum;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int i = 0; i < CN_CG; ++i) {
        tot += part[i][threadIdx.x];
    }
    const float inv = rsqrtf(tot / C + eps);
    if (!valid) {
        return;
    }
    for (int c = threadIdx.y; c < C; c += CN_CG) {
        float v = to_f32(x[batch + c * S + s]) * inv * gamma[c];
        if constexpr (silu) {
            v = v / (1.0f + __expf(-v));
        }
        y[batch + c * S + s] = from_f32<To>(v);
    }
}

template <typename Ti, typename To>
void launch_chan_rms_norm(const Ti * x, const float * gamma, To * y, int64_t S, int C, int B, float eps, bool silu,
                          cudaStream_t st) {
    const dim3 grid(unsigned((S + CN_PX - 1) / CN_PX), unsigned(B));
    const dim3 block(CN_PX, CN_CG);
    if (silu) {
        chan_rms_norm_kernel<Ti, To, true><<<grid, block, 0, st>>>(x, gamma, y, S, C, eps);
    } else {
        chan_rms_norm_kernel<Ti, To, false><<<grid, block, 0, st>>>(x, gamma, y, S, C, eps);
    }
}

template <typename Ti>
void chan_rms_norm(const ggml_tensor * dst, const Ti * x, const float * gamma, int64_t S, int C, int B, float eps,
                   bool silu, cudaStream_t st) {
    if (dst->type == GGML_TYPE_F16) {
        launch_chan_rms_norm<Ti, half>(x, gamma, (half *) dst->data, S, C, B, eps, silu, st);
    } else {
        launch_chan_rms_norm<Ti, float>(x, gamma, (float *) dst->data, S, C, B, eps, silu, st);
    }
}

constexpr int LN_THREADS = 256;

__device__ __forceinline__ float block_sum(float v, float * red) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, o);
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __syncthreads();
    if (lane == 0) {
        red[warp] = v;
    }
    __syncthreads();
    float t = 0.0f;
#pragma unroll
    for (int i = 0; i < LN_THREADS / 32; ++i) {
        t += red[i];
    }
    return t;
}

// One block per token; the row stays in registers between the mean, variance and output passes.
template <int VPT>
__global__ void __launch_bounds__(LN_THREADS)
    ln_modulate_kernel(const float * __restrict__ x, const float * __restrict__ p, float * __restrict__ y,
                       const int D, const int T, const int prefix, const int64_t p_nb1, const int64_t p_nb2,
                       const float eps) {
    __shared__ float red[LN_THREADS / 32];
    const int     t   = blockIdx.x;
    const int     b   = blockIdx.y;
    const int64_t row = ((int64_t) b * T + t) * D;
    const float * mod = p + b * p_nb2 + (t < prefix ? p_nb1 : 0);

    float v[VPT];
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < VPT; ++i) {
        const int d = threadIdx.x + i * LN_THREADS;
        v[i]        = d < D ? x[row + d] : 0.0f;
        sum += v[i];
    }
    const float mean = block_sum(sum, red) / D;
    float       var  = 0.0f;
#pragma unroll
    for (int i = 0; i < VPT; ++i) {
        const int d = threadIdx.x + i * LN_THREADS;
        const float c = d < D ? v[i] - mean : 0.0f;
        var += c * c;
    }
    const float inv = rsqrtf(block_sum(var, red) / D + eps);
#pragma unroll
    for (int i = 0; i < VPT; ++i) {
        const int d = threadIdx.x + i * LN_THREADS;
        if (d < D) {
            y[row + d] = (v[i] - mean) * inv * (1.0f + mod[d]);
        }
    }
}

__global__ void gated_residual_kernel(const float * __restrict__ x, const float * __restrict__ h,
                                      const float * __restrict__ p, float * __restrict__ y, const int D, const int T,
                                      const int prefix, const int64_t p_nb1, const int64_t p_nb2, const int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const int     d  = int(i % D);
    const int64_t bt = i / D;
    const int     t  = int(bt % T);
    const int     b  = int(bt / T);
    const float   g  = p[b * p_nb2 + (t < prefix ? p_nb1 : 0) + d];
    y[i]             = x[i] + h[i] * tanhf(g);
}

// One warp per (head, token) row of D = 128: each lane owns two adjacent (x[2i], x[2i+1]) pairs.
__global__ void rms_rope_kernel(const float * __restrict__ x, const float * __restrict__ w,
                                const float * __restrict__ pe, float * __restrict__ y, const int H, const int L,
                                const int64_t rows, const float eps) {
    constexpr int D    = 128;
    const int64_t r    = (int64_t) blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    const int     lane = threadIdx.x & 31;
    if (r >= rows) {
        return;
    }
    // x row r = (n, l, h) in [D, H, L, N]; output row = (n*H + h, l) in [D, L, H*N]
    const int     h = int(r % H);
    const int64_t nl = r / H;
    const int     l = int(nl % L);
    const int64_t n = nl / L;

    float4 v  = ((const float4 *) (x + r * D))[lane];
    float  ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ss += __shfl_xor_sync(0xffffffff, ss, o);
    }
    const float inv = rsqrtf(ss / D + eps);
    v.x *= inv;
    v.y *= inv;
    v.z *= inv;
    v.w *= inv;
    if (w != nullptr) {
        const float4 g = ((const float4 *) w)[lane];
        v.x *= g.x;
        v.y *= g.y;
        v.z *= g.z;
        v.w *= g.w;
    }
    // pairs i = 2*lane and 2*lane+1; pe[l][i] = {{c00, c01}, {c10, c11}} -> 8 floats for both pairs
    const float4 * pp = (const float4 *) (pe + ((int64_t) l * (D / 2) + 2 * lane) * 4);
    const float4   p0 = pp[0];
    const float4   p1 = pp[1];
    float4         o;
    o.x = p0.x * v.x + p0.y * v.y;
    o.y = p0.z * v.x + p0.w * v.y;
    o.z = p1.x * v.z + p1.y * v.w;
    o.w = p1.z * v.z + p1.w * v.w;
    ((float4 *) (y + ((n * H + h) * L + l) * D))[lane] = o;
}

__global__ void dup_up_3d_kernel(const float * __restrict__ x, const float * __restrict__ add_src,
                                 float * __restrict__ y, const int W, const int H, const int T,
                                 const int W_out, const int H_out, const int T_out, const int factor_t,
                                 const int factor_s, const int t_off, const int repeats, const int64_t n) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    int64_t   tmp    = idx;
    const int ox     = int(tmp % W_out);
    tmp /= W_out;
    const int oy     = int(tmp % H_out);
    tmp /= H_out;
    const int ot_out = int(tmp % T_out);
    const int oc     = int(tmp / T_out);

    const int ot     = ot_out + t_off;
    const int it     = ot / factor_t;
    const int st     = ot - it * factor_t;
    const int iy     = oy / factor_s;
    const int sh     = oy - iy * factor_s;
    const int ix     = ox / factor_s;
    const int sw     = ox - ix * factor_s;
    const int flat_c = ((oc * factor_t + st) * factor_s + sh) * factor_s + sw;
    const int ic     = flat_c / repeats;
    const float v    = x[(((int64_t) ic * T + it) * H + iy) * W + ix];
    y[idx]           = add_src ? (add_src[idx] + v) : v;
}

}  // namespace

bool ggml_cuda_sd_fused_supported(int device, const ggml_tensor * op) {
    switch ((ggml_sd_fused_op) ggml_get_op_params_i32(op, 0)) {
        case GGML_SD_FUSED_CHAN_RMS_NORM:
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) &&
                   op->src[1]->type == GGML_TYPE_F32 &&
                   (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16);
        case GGML_SD_FUSED_LN_MODULATE:
            return op->src[0]->ne[0] <= 16 * LN_THREADS;
        case GGML_SD_FUSED_GATED_RESIDUAL:
            return true;
        case GGML_SD_FUSED_RMS_ROPE:
            return op->src[0]->ne[0] == 128;
        case GGML_SD_FUSED_DUP_UP_3D:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) &&
                   (op->src[1] == nullptr || (op->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[1])));
        case GGML_SD_FUSED_CONV2D_UP2X:
            return ggml_cuda_conv2d_tc_up2x_supported(device, op);
    }
    return false;
}

void ggml_cuda_sd_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    cudaStream_t st = ctx.stream();
    switch ((ggml_sd_fused_op) ggml_get_op_params_i32(dst, 0)) {
        case GGML_SD_FUSED_CHAN_RMS_NORM: {
            const ggml_tensor * x     = dst->src[0];
            const float *       gamma = (const float *) dst->src[1]->data;
            const float         eps   = ggml_get_op_params_f32(dst, 1);
            const bool          silu  = ggml_get_op_params_i32(dst, 2) != 0;
            // ne[3] holds N*C for these VAE graphs; gamma length tells C, the remainder is batch.
            const int     C = int(ggml_nelements(dst->src[1]));
            const int64_t S = x->ne[0] * x->ne[1] * x->ne[2];
            const int     B = int(x->ne[3] / C);
            if (x->type == GGML_TYPE_F16) {
                chan_rms_norm<half>(dst, (const half *) x->data, gamma, S, C, B, eps, silu, st);
            } else {
                chan_rms_norm<float>(dst, (const float *) x->data, gamma, S, C, B, eps, silu, st);
            }
        } break;
        case GGML_SD_FUSED_LN_MODULATE:
        case GGML_SD_FUSED_GATED_RESIDUAL: {
            const ggml_tensor * x      = dst->src[0];
            const ggml_tensor * p      = dst->src[1];
            const int           D      = int(x->ne[0]);
            const int           T      = int(x->ne[1]);
            const int           B      = int(x->ne[2] * x->ne[3]);
            const int           prefix = ggml_get_op_params_i32(dst, 2);
            const int64_t       p_nb1  = p->nb[1] / sizeof(float);
            const int64_t       p_nb2  = p->ne[2] == 1 ? 0 : p->nb[2] / sizeof(float);
            const float *       pd     = (const float *) p->data;
            if (ggml_get_op_params_i32(dst, 0) == GGML_SD_FUSED_LN_MODULATE) {
                const float eps = ggml_get_op_params_f32(dst, 1);
                const dim3  grid(T, B);
                const int   vpt = (D + LN_THREADS - 1) / LN_THREADS;
                auto launch = [&](auto kernel) {
                    kernel<<<grid, LN_THREADS, 0, st>>>((const float *) x->data, pd, (float *) dst->data, D, T, prefix,
                                                        p_nb1, p_nb2, eps);
                };
                if (vpt <= 4) {
                    launch(ln_modulate_kernel<4>);
                } else if (vpt <= 8) {
                    launch(ln_modulate_kernel<8>);
                } else {
                    launch(ln_modulate_kernel<16>);
                }
            } else {
                const int64_t n = ggml_nelements(x);
                gated_residual_kernel<<<unsigned((n + 255) / 256), 256, 0, st>>>(
                    (const float *) x->data, (const float *) dst->src[2]->data, pd, (float *) dst->data, D, T, prefix,
                    p_nb1, p_nb2, n);
            }
        } break;
        case GGML_SD_FUSED_RMS_ROPE: {
            const ggml_tensor * x    = dst->src[0];
            const ggml_tensor * w    = dst->src[2];
            const int64_t       rows = x->ne[1] * x->ne[2] * x->ne[3];
            rms_rope_kernel<<<unsigned((rows + 7) / 8), 256, 0, st>>>(
                (const float *) x->data, w ? (const float *) w->data : nullptr, (const float *) dst->src[1]->data,
                (float *) dst->data, int(x->ne[1]), int(x->ne[2]), rows, ggml_get_op_params_f32(dst, 1));
        } break;
        case GGML_SD_FUSED_DUP_UP_3D: {
            const ggml_tensor * x           = dst->src[0];
            const ggml_tensor * add_src     = dst->src[1];
            const int           factor_t    = ggml_get_op_params_i32(dst, 1);
            const int           factor_s    = ggml_get_op_params_i32(dst, 2);
            const bool          first_chunk = ggml_get_op_params_i32(dst, 3) != 0;
            const int           t_off       = first_chunk ? (factor_t - 1) : 0;
            const int           repeats     = int((dst->ne[3] * factor_t * factor_s * factor_s) / x->ne[3]);
            const int64_t       n           = ggml_nelements(dst);
            dup_up_3d_kernel<<<unsigned((n + 255) / 256), 256, 0, st>>>(
                (const float *) x->data, add_src ? (const float *) add_src->data : nullptr, (float *) dst->data,
                int(x->ne[0]), int(x->ne[1]), int(x->ne[2]), int(dst->ne[0]), int(dst->ne[1]), int(dst->ne[2]),
                factor_t, factor_s, t_off, repeats, n);
        } break;
        case GGML_SD_FUSED_CONV2D_UP2X:
            ggml_cuda_conv2d_tc_up2x(ctx, dst);
            break;
        default:
            GGML_ABORT("unknown sd fused op");
    }
}
