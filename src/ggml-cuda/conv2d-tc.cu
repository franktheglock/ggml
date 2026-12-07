// Tensor-core implicit-GEMM conv2d for Ampere+ (sm_80).
//
// C[oc, p] = sum_k W[oc, k] * X[k, p], k = (ci, ky, kx), p = (oy, ox).
// Differences from the generic implicit GEMM in conv2d.cu:
//   * 128x128x32 (8 warps, F32 acc) and 144x128x32 (12 warps, F16 acc) block tiles
//   * double-buffered: weights via cp.async, activations prefetched into registers
//   * reads F32 or F16 activations directly and applies zero padding while gathering,
//     so no padded/converted copy of the input is staged in the memory pool
//   * fuses bias and residual addition directly in the epilogue
//   * exact 4-phase 2x2 algebraic fold for nearest-2x upsample + 3x3 stride-1 pad-1 conv2d
#include "conv2d-tc.cuh"

#include <cstdint>
#include <cstdlib>

namespace {

constexpr int TC_BM      = 128;
constexpr int TC_BN      = 128;
constexpr int TC_BK      = 32;
constexpr int TC_THREADS = 256;
constexpr int TC_AS      = TC_BK + 8;  // A smem row stride (halves): 80 B, ldmatrix conflict-free
constexpr int TC_BS      = TC_BN + 8;  // B smem row stride (halves): 272 B, ldmatrix conflict-free

struct conv_tc_params {
    int IW, IH, OW, OH;
    int KW, KH;
    int SX, SY, PX, PY, DX, DY;
    int IC, OC;
    int K;  // IC * KH * KW
    int N;  // OH * OW
};

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#    define CONV_TC_AVAILABLE
#endif

#ifdef CONV_TC_AVAILABLE
__device__ __forceinline__ uint32_t smem_u32(const void * p) {
    return (uint32_t) __cvta_generic_to_shared(p);
}

__device__ __forceinline__ void cp_async16_zfill(uint32_t dst, const void * src, bool valid) {
    const int n = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(n));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::);
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void mma_f32(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_f16(uint32_t (&d)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <typename T> __device__ __forceinline__ half load_act(const T * p);
template <> __device__ __forceinline__ half load_act<float>(const float * p) { return __float2half(__ldg(p)); }
template <> __device__ __forceinline__ half load_act<half>(const half * p) { return __ldg(p); }

template <typename T> __device__ __forceinline__ half load_act_scaled(const T * p, float scale);
template <> __device__ __forceinline__ half load_act_scaled<float>(const float * p, float scale) {
    return __float2half(__ldg(p) * scale);
}
template <> __device__ __forceinline__ half load_act_scaled<half>(const half * p, float scale) {
    return __float2half(__half2float(__ldg(p)) * scale);
}
#endif  // CONV_TC_AVAILABLE

// KH_/KW_ > 0 are compile-time kernel sizes (3x3 and 1x1 fast paths); 0 = read from params.
template <typename T, int KH_, int KW_, bool f16_acc>
__global__ void __launch_bounds__(TC_THREADS)
    conv2d_tc_kernel(const T * __restrict__ x, const half * __restrict__ w, const float * __restrict__ bias,
                     const float * __restrict__ residual, float * __restrict__ y, const conv_tc_params P) {
#ifdef CONV_TC_AVAILABLE
    __shared__ __align__(16) half a_s[2][TC_BM][TC_AS];
    __shared__ __align__(16) half b_s[2][TC_BK][TC_BS];

    const int KH = KH_ > 0 ? KH_ : P.KH;
    const int KW = KW_ > 0 ? KW_ : P.KW;
    const int KK = KH * KW;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm   = (warp >> 2) * 64;  // warp row offset in block tile (oc)
    const int wn   = (warp & 3) * 32;   // warp col offset in block tile (pixels)

    const int m0 = blockIdx.y * TC_BM;
    const int n0 = blockIdx.x * TC_BN;
    const int bz = blockIdx.z;

    const T *     xb = x + (int64_t) bz * P.IC * P.IH * P.IW;
    const float * rb = residual ? residual + (int64_t) bz * P.OC * P.N : nullptr;
    float *       yb = y + (int64_t) bz * P.OC * P.N;

    // B gather assignment: 4 consecutive pixels x 4 K rows (rows kr, kr+8, kr+16, kr+24).
    const int bn = (tid & 31) * 4;
    const int kr = tid >> 5;
    int       iy0[4], ix0[4];
    bool      pv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int p = n0 + bn + j;
        pv[j]       = p < P.N;
        const int oy = pv[j] ? p / P.OW : 0;
        const int ox = pv[j] ? p - oy * P.OW : 0;
        iy0[j]       = oy * P.SY - P.PY;
        ix0[j]       = ox * P.SX - P.PX;
    }

    // A (weights) assignment: two 16-byte chunks per thread.
    const half * wrow[2];
    int          a_row[2], a_col[2];
    bool         a_ok[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int c = tid + i * TC_THREADS;  // 0..511
        a_row[i]    = c >> 2;                // 0..127
        a_col[i]    = (c & 3) * 8;           // 0,8,16,24
        a_ok[i]     = m0 + a_row[i] < P.OC;
        wrow[i]     = w + (int64_t) (a_ok[i] ? m0 + a_row[i] : 0) * P.K;
    }

    auto load_a = [&](int stage, int k0) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int  k  = k0 + a_col[i];
            const bool ok = a_ok[i] && k < P.K;  // K % 8 == 0, so a chunk is all-in or all-out
            cp_async16_zfill(smem_u32(&a_s[stage][a_row[i]][a_col[i]]), ok ? wrow[i] + k : w, ok);
        }
    };

    half breg[4][4];
    auto load_b = [&](int k0) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int  k   = k0 + kr + 8 * r;
            const bool kok = k < P.K;
            const int  ci  = kok ? k / KK : 0;
            const int  rem = k - ci * KK;
            const int  ky  = rem / KW;
            const int  kx  = rem - ky * KW;
            const T *  xc  = xb + (int64_t) ci * P.IH * P.IW;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int iy = iy0[j] + ky * P.DY;
                const int ix = ix0[j] + kx * P.DX;
                const bool ok = kok && pv[j] && (unsigned) iy < (unsigned) P.IH && (unsigned) ix < (unsigned) P.IW;
                breg[r][j]    = ok ? load_act<T>(xc + iy * P.IW + ix) : __float2half(0.0f);
            }
        }
    };
    auto store_b = [&](int stage) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            half2 v[2] = { __halves2half2(breg[r][0], breg[r][1]), __halves2half2(breg[r][2], breg[r][3]) };
            *(uint2 *) &b_s[stage][kr + 8 * r][bn] = *(uint2 *) v;
        }
    };

    float acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int l = 0; l < 4; ++l) acc[i][j][l] = 0.0f;

    const int tiles = (P.K + TC_BK - 1) / TC_BK;

    load_a(0, 0);
    cp_async_commit();
    load_b(0);
    store_b(0);
    cp_async_wait_all();
    __syncthreads();

    const int a_lrow = lane & 15;
    const int a_lcol = (lane >> 4) * 8;
    const int b_lrow = lane & 15;
    const int b_lcol = (lane >> 4) * 8;

    for (int t = 0; t < tiles; ++t) {
        const int stage = t & 1;
        if (t + 1 < tiles) {
            load_a(stage ^ 1, (t + 1) * TC_BK);
            cp_async_commit();
            load_b((t + 1) * TC_BK);
        }

        [[maybe_unused]] uint32_t hacc[4][4][2];
        if constexpr (f16_acc) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) hacc[i][j][0] = hacc[i][j][1] = 0u;
        }

#pragma unroll
        for (int kk = 0; kk < TC_BK; kk += 16) {
            uint32_t af[4][4];
            uint32_t bf[2][4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                ldmatrix_x4(af[i], smem_u32(&a_s[stage][wm + 16 * i + a_lrow][kk + a_lcol]));
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                ldmatrix_x4_trans(bf[j], smem_u32(&b_s[stage][kk + b_lrow][wn + 16 * j + b_lcol]));
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t b0 = bf[j >> 1][(j & 1) * 2 + 0];
                    const uint32_t b1 = bf[j >> 1][(j & 1) * 2 + 1];
                    if constexpr (f16_acc) {
                        mma_f16(hacc[i][j], af[i], b0, b1);
                    } else {
                        mma_f32(acc[i][j], af[i], b0, b1);
                    }
                }
            }
        }

        if constexpr (f16_acc) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 lo = __half22float2(*(half2 *) &hacc[i][j][0]);
                    const float2 hi = __half22float2(*(half2 *) &hacc[i][j][1]);
                    acc[i][j][0] += lo.x;
                    acc[i][j][1] += lo.y;
                    acc[i][j][2] += hi.x;
                    acc[i][j][3] += hi.y;
                }
        }

        if (t + 1 < tiles) {
            store_b(stage ^ 1);
            cp_async_wait_all();
        }
        __syncthreads();
    }

    const int  g    = lane >> 2;
    const int  q    = lane & 3;
    const bool even = (P.N & 1) == 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int oc = m0 + wm + 16 * i + g + 8 * h;
            if (oc >= P.OC) {
                continue;
            }
            const float   bv   = bias ? bias[oc] : 0.0f;
            float *       row  = yb + (int64_t) oc * P.N;
            const float * rrow = rb ? rb + (int64_t) oc * P.N : nullptr;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int p  = n0 + wn + 8 * j + 2 * q;
                float     v0 = acc[i][j][2 * h + 0] + bv;
                float     v1 = acc[i][j][2 * h + 1] + bv;
                if (even && p < P.N) {
                    if (rrow) {
                        const float2 rv = *(const float2 *) &rrow[p];
                        v0 += rv.x;
                        v1 += rv.y;
                    }
                    *(float2 *) &row[p] = make_float2(v0, v1);
                } else {
                    if (p < P.N) {
                        row[p] = v0 + (rrow ? rrow[p] : 0.0f);
                    }
                    if (p + 1 < P.N) {
                        row[p + 1] = v1 + (rrow ? rrow[p + 1] : 0.0f);
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, w, bias, residual, y, P);
    NO_DEVICE_CODE;
#endif  // CONV_TC_AVAILABLE
}

// 144x128x32 (3x4 warps = 384 threads, pure F16 acc): matches channel multiples of 144 with
// zero wasted M-tiles, ~75 regs, and 40 KB static shared memory (2 CTAs/SM = 24 warps/SM on sm_86).
template <typename T>
__global__ void __launch_bounds__(384, 2)
    conv2d_tc_144x128_3x3_f16_kernel(const T * __restrict__ x, const half * __restrict__ w,
                                     const float * __restrict__ bias, const float * __restrict__ residual,
                                     float * __restrict__ y, const conv_tc_params P) {
#ifdef CONV_TC_AVAILABLE
    constexpr int BM       = 144;
    constexpr int BN       = 128;
    constexpr int BK       = 32;
    constexpr int AS       = BK + 8;
    constexpr int BS       = BN + 8;
    constexpr int NTHREADS = 384;
    constexpr int MT       = 3;  // 48 / 16
    constexpr int NT       = 4;  // 32 / 8

    __shared__ __align__(16) half a_s[2][BM][AS];
    __shared__ __align__(16) half b_s[2][BK][BS];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm   = (warp >> 2) * 48;
    const int wn   = (warp & 3) * 32;

    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * BN;
    const int bz = blockIdx.z;

    const T *     xb = x + (int64_t) bz * P.IC * P.IH * P.IW;
    const float * rb = residual ? residual + (int64_t) bz * P.OC * P.N : nullptr;
    float *       yb = y + (int64_t) bz * P.OC * P.N;

    // 32 pixel-groups of 4 pixels x 12 K rows/pass -> 3 passes cover BK = 32.
    const int bn = (tid & 31) * 4;
    const int kr = tid >> 5;
    int       iy0[4], ix0[4];
    bool      pv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int p = n0 + bn + j;
        pv[j]       = p < P.N;
        const int oy = pv[j] ? p / P.OW : 0;
        const int ox = pv[j] ? p - oy * P.OW : 0;
        iy0[j]       = oy - P.PY;
        ix0[j]       = ox - P.PX;
    }

    auto load_a = [&](int stage, int k0) {
#pragma unroll
        for (int c = tid; c < BM * 4; c += NTHREADS) {
            const int  ar = c >> 2;
            const int  ac = (c & 3) * 8;
            const int  k  = k0 + ac;
            const bool ok = (m0 + ar < P.OC) && (k < P.K);
            cp_async16_zfill(smem_u32(&a_s[stage][ar][ac]), ok ? (w + (int64_t) (m0 + ar) * P.K + k) : w, ok);
        }
    };

    half breg[3][4];
    auto load_b = [&](int k0) {
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            const int bk = kr + 12 * r;
            if (bk >= BK) {
                continue;
            }
            const int  k   = k0 + bk;
            const bool kok = k < P.K;
            const int  ci  = kok ? k / 9 : 0;
            const int  rem = k - ci * 9;
            const int  ky  = rem / 3;
            const int  kx  = rem - ky * 3;
            const T *  xc  = xb + (int64_t) ci * P.IH * P.IW;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int  iy = iy0[j] + ky;
                const int  ix = ix0[j] + kx;
                const bool ok = kok && pv[j] && (unsigned) iy < (unsigned) P.IH && (unsigned) ix < (unsigned) P.IW;
                breg[r][j]    = ok ? load_act<T>(xc + iy * P.IW + ix) : __float2half(0.0f);
            }
        }
    };
    auto store_b = [&](int stage) {
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            const int bk = kr + 12 * r;
            if (bk < BK) {
                half2 v[2] = { __halves2half2(breg[r][0], breg[r][1]), __halves2half2(breg[r][2], breg[r][3]) };
                *(uint2 *) &b_s[stage][bk][bn] = *(uint2 *) v;
            }
        }
    };

    uint32_t hacc[MT][NT][2];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j) hacc[i][j][0] = hacc[i][j][1] = 0u;

    const int tiles = (P.K + BK - 1) / BK;
    load_a(0, 0);
    cp_async_commit();
    load_b(0);
    store_b(0);
    cp_async_wait_all();
    __syncthreads();

    const int a_lrow = lane & 15;
    const int a_lcol = (lane >> 4) * 8;
    const int b_lrow = lane & 15;
    const int b_lcol = (lane >> 4) * 8;

    for (int t = 0; t < tiles; ++t) {
        const int stage = t & 1;
        if (t + 1 < tiles) {
            load_a(stage ^ 1, (t + 1) * BK);
            cp_async_commit();
            load_b((t + 1) * BK);
        }
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t af[MT][4];
            uint32_t bf[2][4];
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                ldmatrix_x4(af[i], smem_u32(&a_s[stage][wm + 16 * i + a_lrow][kk + a_lcol]));
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                ldmatrix_x4_trans(bf[j], smem_u32(&b_s[stage][kk + b_lrow][wn + 16 * j + b_lcol]));
            }
#pragma unroll
            for (int i = 0; i < MT; ++i) {
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    mma_f16(hacc[i][j], af[i], bf[j >> 1][(j & 1) * 2 + 0], bf[j >> 1][(j & 1) * 2 + 1]);
                }
            }
        }
        if (t + 1 < tiles) {
            store_b(stage ^ 1);
            cp_async_wait_all();
        }
        __syncthreads();
    }

    const int  g    = lane >> 2;
    const int  q    = lane & 3;
    const bool even = (P.N & 1) == 0;
#pragma unroll
    for (int i = 0; i < MT; ++i) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int oc = m0 + wm + 16 * i + g + 8 * h;
            if (oc >= P.OC) {
                continue;
            }
            const float   bv   = bias ? bias[oc] : 0.0f;
            float *       row  = yb + (int64_t) oc * P.N;
            const float * rrow = rb ? rb + (int64_t) oc * P.N : nullptr;
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const int    p  = n0 + wn + 8 * j + 2 * q;
                const float2 fv = __half22float2(*(half2 *) &hacc[i][j][h]);
                float        v0 = fv.x + bv;
                float        v1 = fv.y + bv;
                if (even && p < P.N) {
                    if (rrow) {
                        const float2 rv = *(const float2 *) &rrow[p];
                        v0 += rv.x;
                        v1 += rv.y;
                    }
                    *(float2 *) &row[p] = make_float2(v0, v1);
                } else {
                    if (p < P.N) {
                        row[p] = v0 + (rrow ? rrow[p] : 0.0f);
                    }
                    if (p + 1 < P.N) {
                        row[p + 1] = v1 + (rrow ? rrow[p + 1] : 0.0f);
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, w, bias, residual, y, P);
    NO_DEVICE_CODE;
#endif  // CONV_TC_AVAILABLE
}

// Nearest-2x spatial upsample followed by 3x3 stride-1 pad-1 conv2d is algebraically identical
// (including zero-padded outer borders) to four phase-specific 2x2 convolutions at input resolution,
// cutting MACs by 2.25x (4*4 vs 4*9 per input pixel).
__global__ void fold_up2x_weights_kernel(const half * __restrict__ w3, half * __restrict__ w4,
                                         const int OC, const int IC) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t tot = (int64_t) OC * IC;
    if (idx >= tot) {
        return;
    }
    const half * s = w3 + idx * 9;
    const float  w00 = __half2float(s[0]), w01 = __half2float(s[1]), w02 = __half2float(s[2]);
    const float  w10 = __half2float(s[3]), w11 = __half2float(s[4]), w12 = __half2float(s[5]);
    const float  w20 = __half2float(s[6]), w21 = __half2float(s[7]), w22 = __half2float(s[8]);

    auto store4 = [&](int phase, float a, float b, float c, float d) {
        half2 h[2] = { __floats2half2_rn(a, b), __floats2half2_rn(c, d) };
        *(uint2 *) (w4 + ((int64_t) phase * tot + idx) * 4) = *(uint2 *) h;
    };
    // phase = dy*2 + dx: dy=0 reads (y-1, y), dy=1 reads (y, y+1); same for dx.
    store4(0, w00, w01 + w02, w10 + w20, w11 + w12 + w21 + w22);
    store4(1, w00 + w01, w02, w10 + w11 + w20 + w21, w12 + w22);
    store4(2, w00 + w10, w01 + w02 + w11 + w12, w20, w21 + w22);
    store4(3, w00 + w01 + w10 + w11, w02 + w12, w20 + w21, w22);
}

template <typename T, int BM, int BN, int WMW, int WNW, bool F16_ACC>
__global__ void __launch_bounds__(WMW * WNW * 32, 2)
    conv2d_tc_up2x_kernel(const T * __restrict__ x, const half * __restrict__ w4,
                          const float * __restrict__ bias, float * __restrict__ y,
                          const conv_tc_params P, const float in_scale, const float out_scale) {
#ifdef CONV_TC_AVAILABLE
    constexpr int BK         = 32;
    constexpr int AS         = BK + 8;
    constexpr int BS         = BN + 8;
    constexpr int NTHREADS   = WMW * WNW * 32;
    constexpr int WM         = BM / WMW;
    constexpr int WN         = BN / WNW;
    constexpr int MT         = WM / 16;
    constexpr int NT         = WN / 8;
    constexpr int PGROUPS    = BN / 4;
    constexpr int K_PER_PASS = NTHREADS / PGROUPS;
    constexpr int B_R_ITERS  = (BK + K_PER_PASS - 1) / K_PER_PASS;

    __shared__ __align__(16) half a_s[2][BM][AS];
    __shared__ __align__(16) half b_s[2][BK][BS];

    const int tid   = threadIdx.x;
    const int lane  = tid & 31;
    const int warp  = tid >> 5;
    const int wm    = (warp / WNW) * WM;
    const int wn    = (warp % WNW) * WN;
    const int m0    = blockIdx.y * BM;
    const int n0    = blockIdx.x * BN;
    const int bz    = blockIdx.z >> 2;
    const int phase = blockIdx.z & 3;
    const int dy    = phase >> 1;
    const int dx    = phase & 1;

    const T *    xb = x + (int64_t) bz * P.IC * P.IH * P.IW;
    const half * wp = w4 + (int64_t) phase * P.OC * P.K;
    float *      yb = y + (int64_t) bz * P.OC * (4 * P.N);

    const int bn = (tid % PGROUPS) * 4;
    const int kr = tid / PGROUPS;
    const int py = dy == 0 ? 1 : 0;
    const int px = dx == 0 ? 1 : 0;
    int       iy0[4], ix0[4];
    bool      pv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int p = n0 + bn + j;
        pv[j]       = p < P.N;
        const int oy = pv[j] ? p / P.IW : 0;
        const int ox = pv[j] ? p - oy * P.IW : 0;
        iy0[j]       = oy - py;
        ix0[j]       = ox - px;
    }

    auto load_a = [&](int stage, int k0) {
#pragma unroll
        for (int c = tid; c < BM * 4; c += NTHREADS) {
            const int  ar = c >> 2;
            const int  ac = (c & 3) * 8;
            const int  k  = k0 + ac;
            const bool ok = (m0 + ar < P.OC) && (k < P.K);
            cp_async16_zfill(smem_u32(&a_s[stage][ar][ac]), ok ? (wp + (int64_t) (m0 + ar) * P.K + k) : wp, ok);
        }
    };

    half breg[B_R_ITERS][4];
    auto load_b = [&](int k0) {
#pragma unroll
        for (int r = 0; r < B_R_ITERS; ++r) {
            const int bk = kr + K_PER_PASS * r;
            if (bk >= BK) {
                continue;
            }
            const int  k   = k0 + bk;
            const bool kok = k < P.K;
            const int  ci  = k >> 2;
            const int  ky  = (k >> 1) & 1;
            const int  kx  = k & 1;
            const T *  xc  = xb + (int64_t) ci * P.IH * P.IW;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int  iy = iy0[j] + ky;
                const int  ix = ix0[j] + kx;
                const bool ok = kok && pv[j] && (unsigned) iy < (unsigned) P.IH && (unsigned) ix < (unsigned) P.IW;
                breg[r][j]    = ok ? load_act_scaled<T>(xc + iy * P.IW + ix, in_scale) : __float2half(0.0f);
            }
        }
    };
    auto store_b = [&](int stage) {
#pragma unroll
        for (int r = 0; r < B_R_ITERS; ++r) {
            const int bk = kr + K_PER_PASS * r;
            if (bk < BK) {
                half2 v[2] = { __halves2half2(breg[r][0], breg[r][1]), __halves2half2(breg[r][2], breg[r][3]) };
                *(uint2 *) &b_s[stage][bk][bn] = *(uint2 *) v;
            }
        }
    };

    [[maybe_unused]] float    acc[MT][NT][4];
    [[maybe_unused]] uint32_t hacc[MT][NT][2];
    if constexpr (F16_ACC) {
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int j = 0; j < NT; ++j) hacc[i][j][0] = hacc[i][j][1] = 0u;
    } else {
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int j = 0; j < NT; ++j)
#pragma unroll
                for (int l = 0; l < 4; ++l) acc[i][j][l] = 0.0f;
    }

    const int tiles = (P.K + BK - 1) / BK;
    load_a(0, 0);
    cp_async_commit();
    load_b(0);
    store_b(0);
    cp_async_wait_all();
    __syncthreads();

    const int a_lrow = lane & 15;
    const int a_lcol = (lane >> 4) * 8;
    const int b_lrow = lane & 15;
    const int b_lcol = (lane >> 4) * 8;

    for (int t = 0; t < tiles; ++t) {
        const int stage = t & 1;
        if (t + 1 < tiles) {
            load_a(stage ^ 1, (t + 1) * BK);
            cp_async_commit();
            load_b((t + 1) * BK);
        }
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t af[MT][4];
            uint32_t bf[NT / 2][4];
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                ldmatrix_x4(af[i], smem_u32(&a_s[stage][wm + 16 * i + a_lrow][kk + a_lcol]));
            }
#pragma unroll
            for (int j = 0; j < NT / 2; ++j) {
                ldmatrix_x4_trans(bf[j], smem_u32(&b_s[stage][kk + b_lrow][wn + 16 * j + b_lcol]));
            }
#pragma unroll
            for (int i = 0; i < MT; ++i) {
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    const uint32_t b0 = bf[j >> 1][(j & 1) * 2 + 0];
                    const uint32_t b1 = bf[j >> 1][(j & 1) * 2 + 1];
                    if constexpr (F16_ACC) {
                        mma_f16(hacc[i][j], af[i], b0, b1);
                    } else {
                        mma_f32(acc[i][j], af[i], b0, b1);
                    }
                }
            }
        }
        if (t + 1 < tiles) {
            store_b(stage ^ 1);
            cp_async_wait_all();
        }
        __syncthreads();
    }

    const int g  = lane >> 2;
    const int q  = lane & 3;
    const int OW = 2 * P.IW;
#pragma unroll
    for (int i = 0; i < MT; ++i) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int oc = m0 + wm + 16 * i + g + 8 * h;
            if (oc >= P.OC) {
                continue;
            }
            const float bv  = bias ? bias[oc] : 0.0f;
            float *     row = yb + (int64_t) oc * (4 * P.N);
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const int p = n0 + wn + 8 * j + 2 * q;
                float     v0, v1;
                if constexpr (F16_ACC) {
                    const float2 fv = __half22float2(*(half2 *) &hacc[i][j][h]);
                    v0              = fv.x * out_scale + bv;
                    v1              = fv.y * out_scale + bv;
                } else {
                    v0 = acc[i][j][2 * h + 0] * out_scale + bv;
                    v1 = acc[i][j][2 * h + 1] * out_scale + bv;
                }
                if (p < P.N) {
                    const int oy0                             = p / P.IW;
                    const int ox0                             = p - oy0 * P.IW;
                    row[(2 * oy0 + dy) * OW + (2 * ox0 + dx)] = v0;
                }
                if (p + 1 < P.N) {
                    const int oy1                             = (p + 1) / P.IW;
                    const int ox1                             = (p + 1) - oy1 * P.IW;
                    row[(2 * oy1 + dy) * OW + (2 * ox1 + dx)] = v1;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, w4, bias, y, P, in_scale, out_scale);
    NO_DEVICE_CODE;
#endif  // CONV_TC_AVAILABLE
}

// 0 = force F32 acc everywhere, 1 (default) = pure F16 acc on 144x128 fast paths, 2 = F16 acc on 128x128 too.
int conv_f16_acc_mode() {
    static const int mode = [] {
        const char * env = getenv("GGML_CUDA_CONV_F16_ACC");
        return env != nullptr ? atoi(env) : 1;
    }();
    return mode;
}

template <typename T, bool f16_acc>
void launch_tc(const T * x, const half * w, const float * bias, const float * residual, float * y,
               const conv_tc_params & P, int B, cudaStream_t st) {
    const dim3 grid((P.N + TC_BN - 1) / TC_BN, (P.OC + TC_BM - 1) / TC_BM, B);
    const dim3 block(TC_THREADS);
    if (P.KH == 3 && P.KW == 3) {
        conv2d_tc_kernel<T, 3, 3, f16_acc><<<grid, block, 0, st>>>(x, w, bias, residual, y, P);
    } else if (P.KH == 1 && P.KW == 1) {
        conv2d_tc_kernel<T, 1, 1, f16_acc><<<grid, block, 0, st>>>(x, w, bias, residual, y, P);
    } else {
        conv2d_tc_kernel<T, 0, 0, f16_acc><<<grid, block, 0, st>>>(x, w, bias, residual, y, P);
    }
}

template <typename T>
void launch_tc_dispatch(const T * x, const half * w, const float * bias, const float * residual, float * y,
                        const conv_tc_params & P, int B, cudaStream_t st) {
    const int mode = conv_f16_acc_mode();
    if (mode >= 1 && P.KH == 3 && P.KW == 3 && P.SX == 1 && P.SY == 1 && P.DX == 1 && P.DY == 1 &&
        P.OC % 144 == 0 && P.N >= 4096) {
        const dim3 grid((P.N + 127) / 128, P.OC / 144, B);
        conv2d_tc_144x128_3x3_f16_kernel<T><<<grid, 384, 0, st>>>(x, w, bias, residual, y, P);
        return;
    }
    if (mode >= 2) {
        launch_tc<T, true>(x, w, bias, residual, y, P, B, st);
    } else {
        launch_tc<T, false>(x, w, bias, residual, y, P, B, st);
    }
}

template <typename T>
void launch_up2x(const T * x, const half * w4, const float * bias, float * y, const conv_tc_params & P, int B,
                 float in_scale, float out_scale, cudaStream_t st) {
    if (conv_f16_acc_mode() >= 1 && P.OC % 144 == 0) {
        const dim3 grid((P.N + 127) / 128, P.OC / 144, 4 * B);
        conv2d_tc_up2x_kernel<T, 144, 128, 3, 4, true><<<grid, 384, 0, st>>>(
            x, w4, bias, y, P, in_scale, out_scale);
    } else {
        const dim3 grid((P.N + 127) / 128, (P.OC + 127) / 128, 4 * B);
        conv2d_tc_up2x_kernel<T, 128, 128, 2, 4, false><<<grid, 256, 0, st>>>(
            x, w4, bias, y, P, in_scale, out_scale);
    }
}

}  // namespace

bool ggml_cuda_conv2d_tc(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const float * bias,
                         const float * residual, float * out_override) {
    const ggml_tensor * kernel = dst->src[0];
    const ggml_tensor * input  = dst->src[1];

    static const bool disabled = [] {
        const char * env = getenv("GGML_CUDA_CONV_TC");
        return env != nullptr && atoi(env) == 0;
    }();
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (disabled && dst->src[1]->type == GGML_TYPE_F32) {
        return false;
    }
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    if (kernel->type != GGML_TYPE_F16 || dst->type != GGML_TYPE_F32 ||
        (input->type != GGML_TYPE_F32 && input->type != GGML_TYPE_F16) || !ggml_is_contiguous(kernel) ||
        !ggml_is_contiguous(input) || !ggml_is_contiguous(dst)) {
        return false;
    }

    const int32_t * p = (const int32_t *) dst->op_params;
    conv_tc_params  P;
    P.SX = p[0];
    P.SY = p[1];
    P.PX = p[2];
    P.PY = p[3];
    P.DX = p[4];
    P.DY = p[5];
    if (p[6] != 0 || P.SX <= 0 || P.SY <= 0 || P.PX < 0 || P.PY < 0 || P.DX <= 0 || P.DY <= 0) {
        return false;
    }

    const int64_t IW = input->ne[0], IH = input->ne[1], IC = input->ne[2], B = input->ne[3];
    const int64_t KW = kernel->ne[0], KH = kernel->ne[1], OC = kernel->ne[3];
    const int64_t OW = dst->ne[0], OH = dst->ne[1];
    const int64_t K = IC * KH * KW, N = OW * OH;

    // Needs 16-byte weight rows; large enough maps to fill the GPU (small ones keep the split-K path).
    if (K % 8 != 0 || (uintptr_t) kernel->data % 16 != 0 || B > 65535 || (OC + TC_BM - 1) / TC_BM > 65535) {
        return false;
    }
    const int64_t blocks = ((N + TC_BN - 1) / TC_BN) * ((OC + TC_BM - 1) / TC_BM) * B;
    // F16 activations have no other CUDA path, so they take this kernel even when it underfills the GPU.
    if (input->type == GGML_TYPE_F32 && blocks < 2 * ggml_cuda_info().devices[ctx.device].nsm) {
        return false;
    }
    if (IC * IH * IW > INT32_MAX || OC * N > INT32_MAX || K > INT32_MAX) {
        return false;
    }

    P.IW = int(IW);
    P.IH = int(IH);
    P.OW = int(OW);
    P.OH = int(OH);
    P.KW = int(KW);
    P.KH = int(KH);
    P.IC = int(IC);
    P.OC = int(OC);
    P.K  = int(K);
    P.N  = int(N);

    cudaStream_t st = ctx.stream();
    const half * w  = (const half *) kernel->data;
    float *      y  = out_override ? out_override : (float *) dst->data;
    if (input->type == GGML_TYPE_F16) {
        launch_tc_dispatch<half>((const half *) input->data, w, bias, residual, y, P, int(B), st);
    } else {
        launch_tc_dispatch<float>((const float *) input->data, w, bias, residual, y, P, int(B), st);
    }
    return true;
}

bool ggml_cuda_conv2d_tc_up2x_supported(int device, const ggml_tensor * op) {
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    const ggml_tensor * w = op->src[0];
    const ggml_tensor * x = op->src[1];
    const ggml_tensor * b = op->src[2];
    if (w->type != GGML_TYPE_F16 || op->type != GGML_TYPE_F32 ||
        (x->type != GGML_TYPE_F32 && x->type != GGML_TYPE_F16) || !ggml_is_contiguous(w) ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(op)) {
        return false;
    }
    if (b != nullptr && (b->type != GGML_TYPE_F32 || !ggml_is_contiguous(b))) {
        return false;
    }
    const int64_t IW = x->ne[0], IH = x->ne[1], IC = x->ne[2], B = x->ne[3], OC = w->ne[3];
    // K_eff = 4 * IC must be a multiple of 8 (IC even) for 16-byte cp.async weight rows.
    return w->ne[0] == 3 && w->ne[1] == 3 && (IC % 2 == 0) && B * 4 <= 65535 &&
           IC * IH * IW <= INT32_MAX && OC * 4 * IW * IH <= INT32_MAX && IC * 4 <= INT32_MAX;
}

void ggml_cuda_conv2d_tc_up2x(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * w = dst->src[0];
    const ggml_tensor * x = dst->src[1];
    const ggml_tensor * b = dst->src[2];

    const int IW = int(x->ne[0]), IH = int(x->ne[1]), IC = int(x->ne[2]), B = int(x->ne[3]);
    const int OC = int(w->ne[3]);
    const float in_scale  = ggml_get_op_params_f32(dst, 1);
    const float out_scale = 1.0f / in_scale;

    cudaStream_t st = ctx.stream();
    ggml_cuda_pool_alloc<half> w4_alloc(ctx.pool(), (size_t) 4 * OC * IC * 4);
    const int64_t pairs = (int64_t) OC * IC;
    fold_up2x_weights_kernel<<<unsigned((pairs + 255) / 256), 256, 0, st>>>(
        (const half *) w->data, w4_alloc.get(), OC, IC);

    conv_tc_params P{};
    P.IW = IW;
    P.IH = IH;
    P.OW = IW * 2;
    P.OH = IH * 2;
    P.KW = 2;
    P.KH = 2;
    P.IC = IC;
    P.OC = OC;
    P.K  = IC * 4;
    P.N  = IW * IH;

    const float * bias = b ? (const float *) b->data : nullptr;
    float *       y    = (float *) dst->data;
    if (x->type == GGML_TYPE_F16) {
        launch_up2x<half>((const half *) x->data, w4_alloc.get(), bias, y, P, B, in_scale, out_scale, st);
    } else {
        launch_up2x<float>((const float *) x->data, w4_alloc.get(), bias, y, P, B, in_scale, out_scale, st);
    }
}
