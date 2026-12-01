// LFM3's CUDA kernels: Liquid 7-tap conv, vision tower, sm_72 GQA attention, fused W8A8 ops, and DSpark drafter.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <stdint.h>

#include "liquid_conv.cuh"
#include "paged_attn.cuh"

namespace tf_lfm3_i8 {

using namespace nvcuda;

__device__ __forceinline__ int8_t quant_sym_i8(float v, float inv_scale) {
    int q = __float2int_rn(v * inv_scale);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return static_cast<int8_t>(q);
}

__device__ __forceinline__ uint32_t pack4_i8(int8_t a, int8_t b, int8_t c, int8_t d) {
    return (static_cast<uint32_t>(static_cast<uint8_t>(a))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
}

__device__ __forceinline__ uint2 pack8_i8(const float* f, float inv_scale) {
    const uint32_t p0 = pack4_i8(quant_sym_i8(f[0], inv_scale), quant_sym_i8(f[1], inv_scale),
                                 quant_sym_i8(f[2], inv_scale), quant_sym_i8(f[3], inv_scale));
    const uint32_t p1 = pack4_i8(quant_sym_i8(f[4], inv_scale), quant_sym_i8(f[5], inv_scale),
                                 quant_sym_i8(f[6], inv_scale), quant_sym_i8(f[7], inv_scale));
    return make_uint2(p0, p1);
}

__device__ __forceinline__ int32_t warp_sum_i32(int32_t v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

template <int M_VAL>
__device__ __forceinline__ void gemv_i8_m24_impl(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ out,
    int8_t* sx,
    int N, int K
) {
    constexpr int CHUNK_K = 2048;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n = static_cast<int>(blockIdx.x) * 8 + warp;

    float xs[M_VAL];
#pragma unroll
    for (int m = 0; m < M_VAL; ++m) xs[m] = __ldg(x_scale + m);

    int32_t acc[M_VAL];
#pragma unroll
    for (int m = 0; m < M_VAL; ++m) acc[m] = 0;

    for (int k0 = 0; k0 < K; k0 += CHUNK_K) {
        const int cur_k = (K - k0 < CHUNK_K) ? (K - k0) : CHUNK_K;
        const int cur_k16 = cur_k >> 4;
#pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            for (int i = tid; i < cur_k16; i += 256) {
                *reinterpret_cast<int4*>(sx + m * CHUNK_K + i * 16) =
                    __ldg(reinterpret_cast<const int4*>(x_i8 + static_cast<size_t>(m) * K + k0 + i * 16));
            }
        }
        __syncthreads();

        if (n < N) {
            const int8_t* w_row = w_i8 + static_cast<size_t>(n) * K + k0;
            for (int kl = lane * 16; kl < cur_k; kl += 32 * 16) {
                const int4 wv = __ldg(reinterpret_cast<const int4*>(w_row + kl));
#pragma unroll
                for (int m = 0; m < M_VAL; ++m) {
                    const int4 xv = *reinterpret_cast<const int4*>(sx + m * CHUNK_K + kl);
                    acc[m] = __dp4a(xv.x, wv.x, acc[m]);
                    acc[m] = __dp4a(xv.y, wv.y, acc[m]);
                    acc[m] = __dp4a(xv.z, wv.z, acc[m]);
                    acc[m] = __dp4a(xv.w, wv.w, acc[m]);
                }
            }
        }
        __syncthreads();
    }

    if (n >= N) return;
#pragma unroll
    for (int m = 0; m < M_VAL; ++m) acc[m] = warp_sum_i32(acc[m]);
    if (lane == 0) {
        const float ws = __ldg(w_scale + n);
#pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            out[static_cast<size_t>(m) * N + n] = __float2bfloat16_rn(static_cast<float>(acc[m]) * xs[m] * ws);
        }
    }
}

template <int BM, int BN, int WM, int WN>
__device__ __forceinline__ void dense_gemm_i8_db_impl(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K
) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 720
    constexpr int BK = 64;
    constexpr int LDX = 80;
    constexpr int LDW = 80;
    constexpr int MT = BM / (WM * 16);
    constexpr int NT = BN / (WN * 16);
    constexpr int X_U4 = (BM * BK) / (16 * 128);
    constexpr int W_U4 = (BN * BK) / (16 * 128);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp / WN;
    const int wn = warp % WN;
    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const int m0 = static_cast<int>(blockIdx.y) * BM;
    if (m0 >= M || n0 >= N) return;

    __shared__ union {
        struct {
            __align__(16) int8_t sx[2][BM * LDX];
            __align__(16) int8_t sw[2][BN * LDW];
        } tile;
        __align__(16) int32_t sc[4][256];
    } smem;

    __shared__ float s_x_sc[BM];
    __shared__ float s_w_sc[BN];
    for (int i = tid; i < BM; i += 128) s_x_sc[i] = (m0 + i < M) ? __ldg(x_scale + m0 + i) : 0.0f;
    for (int i = tid; i < BN; i += 128) s_w_sc[i] = (n0 + i < N) ? __ldg(w_scale + n0 + i) : 0.0f;

    wmma::fragment<wmma::accumulator, 16, 16, 16, int32_t> fc[MT][NT];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j) wmma::fill_fragment(fc[i][j], 0);

    const bool aligned_k16 = ((K & 15) == 0);
    auto load_tile = [&](int buf, int k0) {
        if (aligned_k16 && k0 + BK <= K) {
            for (int c = tid; c < (BM * BK) / 16; c += 128) {
                const int r = c >> 2;
                const int k16 = (c & 3) << 4;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (m0 + r < M) v = __ldg(reinterpret_cast<const uint4*>(x_i8 + static_cast<size_t>(m0 + r) * K + k0 + k16));
                *reinterpret_cast<uint4*>(&smem.tile.sx[buf][r * LDX + k16]) = v;
            }
            for (int c = tid; c < (BN * BK) / 16; c += 128) {
                const int r = c >> 2;
                const int k16 = (c & 3) << 4;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (n0 + r < N) v = __ldg(reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(n0 + r) * K + k0 + k16));
                *reinterpret_cast<uint4*>(&smem.tile.sw[buf][r * LDW + k16]) = v;
            }
        } else {
            for (int c = tid; c < BM * BK; c += 128) {
                const int r = c / BK, k_loc = c % BK;
                smem.tile.sx[buf][r * LDX + k_loc] =
                    (m0 + r < M && k0 + k_loc < K) ? __ldg(x_i8 + static_cast<size_t>(m0 + r) * K + k0 + k_loc) : 0;
            }
            for (int c = tid; c < BN * BK; c += 128) {
                const int r = c / BK, k_loc = c % BK;
                smem.tile.sw[buf][r * LDW + k_loc] =
                    (n0 + r < N && k0 + k_loc < K) ? __ldg(w_i8 + static_cast<size_t>(n0 + r) * K + k0 + k_loc) : 0;
            }
        }
    };

    if (K > 0) load_tile(0, 0);
    __syncthreads();

    int buf = 0;
    const bool use_db = aligned_k16 && ((K & 63) == 0);
    for (int k0 = 0; k0 < K; k0 += BK) {
        const int next_k = k0 + BK;
        uint4 rx[X_U4 > 0 ? X_U4 : 1];
        uint4 rw[W_U4];
        if (use_db && next_k < K) {
            if constexpr (X_U4 > 0) {
#pragma unroll
                for (int u = 0; u < X_U4; ++u) {
                    const int c = tid + u * 128;
                    const int r = c >> 2;
                    const int k16 = (c & 3) << 4;
                    rx[u] = (m0 + r < M) ? __ldg(reinterpret_cast<const uint4*>(x_i8 + static_cast<size_t>(m0 + r) * K + next_k + k16))
                                         : make_uint4(0, 0, 0, 0);
                }
            } else {
                if (tid < (BM * BK) / 16) {
                    const int r = tid >> 2;
                    const int k16 = (tid & 3) << 4;
                    rx[0] = (m0 + r < M) ? __ldg(reinterpret_cast<const uint4*>(x_i8 + static_cast<size_t>(m0 + r) * K + next_k + k16))
                                         : make_uint4(0, 0, 0, 0);
                }
            }
#pragma unroll
            for (int u = 0; u < W_U4; ++u) {
                const int c = tid + u * 128;
                const int r = c >> 2;
                const int k16 = (c & 3) << 4;
                rw[u] = (n0 + r < N) ? __ldg(reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(n0 + r) * K + next_k + k16))
                                     : make_uint4(0, 0, 0, 0);
            }
        }

#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major> fa[MT];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::col_major> fb[NT];
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                wmma::load_matrix_sync(fa[i], reinterpret_cast<const signed char*>(&smem.tile.sx[buf][(wm * MT + i) * 16 * LDX + ks]), LDX);
            }
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                wmma::load_matrix_sync(fb[j], reinterpret_cast<const signed char*>(&smem.tile.sw[buf][(wn * NT + j) * 16 * LDW + ks]), LDW);
            }
#pragma unroll
            for (int i = 0; i < MT; ++i) {
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    wmma::mma_sync(fc[i][j], fa[i], fb[j], fc[i][j]);
                }
            }
        }

        if (next_k < K) {
            const int nbuf = buf ^ 1;
            if (use_db) {
                if constexpr (X_U4 > 0) {
#pragma unroll
                    for (int u = 0; u < X_U4; ++u) {
                        const int c = tid + u * 128;
                        const int r = c >> 2;
                        const int k16 = (c & 3) << 4;
                        *reinterpret_cast<uint4*>(&smem.tile.sx[nbuf][r * LDX + k16]) = rx[u];
                    }
                } else {
                    if (tid < (BM * BK) / 16) {
                        const int r = tid >> 2;
                        const int k16 = (tid & 3) << 4;
                        *reinterpret_cast<uint4*>(&smem.tile.sx[nbuf][r * LDX + k16]) = rx[0];
                    }
                }
#pragma unroll
                for (int u = 0; u < W_U4; ++u) {
                    const int c = tid + u * 128;
                    const int r = c >> 2;
                    const int k16 = (c & 3) << 4;
                    *reinterpret_cast<uint4*>(&smem.tile.sw[nbuf][r * LDW + k16]) = rw[u];
                }
            } else {
                load_tile(nbuf, next_k);
            }
            __syncthreads();
            buf = nbuf;
        }
    }
    __syncthreads();

#pragma unroll
    for (int i = 0; i < MT; ++i) {
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            wmma::store_matrix_sync(smem.sc[warp], fc[i][j], 16, wmma::mem_row_major);
            __syncwarp();
            const int tile_m0 = (wm * MT + i) * 16;
            const int tile_n0 = (wn * NT + j) * 16;
            for (int idx = lane; idx < 256; idx += 32) {
                const int ml = idx >> 4, nl = idx & 15;
                const int gm = m0 + tile_m0 + ml;
                const int gn = n0 + tile_n0 + nl;
                if (gm < M && gn < N) {
                    const float val = static_cast<float>(smem.sc[warp][idx]) * s_x_sc[tile_m0 + ml] * s_w_sc[tile_n0 + nl];
                    out[static_cast<size_t>(gm) * N + gn] = __float2bfloat16_rn(val);
                }
            }
            __syncwarp();
        }
    }
#endif
}

}  // namespace tf_lfm3_i8

extern "C" __global__ void __launch_bounds__(tf_liquid::NT) tf_liquid_conv_7(const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ Wc,
                                                                            const __nv_bfloat16* __restrict__ STATE, const int* __restrict__ SLOT,
                                                                            const int* __restrict__ OFF, __nv_bfloat16* __restrict__ Y,
                                                                            __nv_bfloat16* __restrict__ SNAP, int SNAP0, int D, long long SS) {
    tf_liquid::liquid_conv<7, 0>(P, Wc, STATE, SLOT, OFF, Y, SNAP, SNAP0, D, SS);
}

extern "C" __global__ void __launch_bounds__(tf_liquid::NT) tf_liquid_commit_7(__nv_bfloat16* __restrict__ STATE, const __nv_bfloat16* __restrict__ SNAP,
                                                                              const int* __restrict__ SLOT, const int* __restrict__ ROW, int D,
                                                                              long long state_stride, long long snap_stride, long long SS) {
    tf_liquid::liquid_commit<7, 0>(STATE, SNAP, SLOT, ROW, D, state_stride, snap_stride, SS);
}

// ============================================================================
// Fused Activation + Dynamic INT8 Quantization Kernels (D <= 2048 & F <= 8192)
// ============================================================================

// Fuses branch RMSNorm (if r && post_w), residual add into h, tap capture, output RMSNorm, opt BF16 out, and INT8 quant.
extern "C" __global__ void __launch_bounds__(256)
tf_lfm3_add_rms_quant_i8(
    const __nv_bfloat16* __restrict__ r,
    __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ post_w,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out_bf16,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    __nv_bfloat16* __restrict__ tap_dst,
    int tap_stride_elems,
    int tap_col_off,
    int rows, int D, float eps
) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int chunks = D >> 3;
    const bool live = tid < chunks;
    const int64_t at = static_cast<int64_t>(row) * D;
    __shared__ float s_red[8];

    float v[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (r != nullptr) {
        const uint4 rv = live ? __ldg(reinterpret_cast<const uint4*>(r + at) + tid) : make_uint4(0, 0, 0, 0);
        tf_common::unpack8(rv, v);
        if (post_w != nullptr) {
            float ss_r = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) ss_r = __fmaf_rn(v[i], v[i], ss_r);
            const float inv_r = tf_common::rms_scale(tf_common::block_sum_tree(ss_r, s_red, 8), D, eps);
            float wv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            if (live) tf_common::unpack8(__ldg(reinterpret_cast<const uint4*>(post_w) + tid), wv);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                v[i] = live ? tf_glue::rbf(__fmul_rn(wv[i], tf_glue::rbf(__fmul_rn(v[i], inv_r)))) : 0.0f;
            }
        }
        if (h != nullptr) {
            float hv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            if (live) tf_common::unpack8(__ldg(reinterpret_cast<const uint4*>(h + at) + tid), hv);
#pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = __fadd_rn(hv[i], v[i]);
            const uint4 hp = tf_common::pack8(v);
            if (live) {
                reinterpret_cast<uint4*>(h + at)[tid] = hp;
                if (tap_dst != nullptr) {
                    reinterpret_cast<uint4*>(tap_dst + static_cast<int64_t>(row) * tap_stride_elems + tap_col_off)[tid] = hp;
                }
            }
            tf_common::unpack8(hp, v);
        } else if (tap_dst != nullptr && live) {
            const uint4 hp = tf_common::pack8(v);
            reinterpret_cast<uint4*>(tap_dst + static_cast<int64_t>(row) * tap_stride_elems + tap_col_off)[tid] = hp;
        }
    } else {
        const uint4 hp = live ? __ldg(reinterpret_cast<const uint4*>(h + at) + tid) : make_uint4(0, 0, 0, 0);
        if (live && tap_dst != nullptr) {
            reinterpret_cast<uint4*>(tap_dst + static_cast<int64_t>(row) * tap_stride_elems + tap_col_off)[tid] = hp;
        }
        tf_common::unpack8(hp, v);
    }

    float ss_h = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss_h = __fmaf_rn(v[i], v[i], ss_h);
    const float inv_h = tf_common::rms_scale(tf_common::block_sum_tree(ss_h, s_red, 8), D, eps);

    float nw[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (live) tf_common::unpack8(__ldg(reinterpret_cast<const uint4*>(norm_w) + tid), nw);
    float o[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        o[i] = live ? __fmul_rn(nw[i], tf_glue::rbf(__fmul_rn(v[i], inv_h))) : 0.0f;
    }
    const uint4 yp = tf_common::pack8(o);
    if (live && out_bf16 != nullptr) reinterpret_cast<uint4*>(out_bf16 + at)[tid] = yp;

    if (out_i8 != nullptr) {
        tf_common::unpack8(yp, o);
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(o[i]));
        amax = tf_common::block_max_tree(amax, s_red, 8);
        const float sc = (amax > 1e-30f) ? (amax / 127.0f) : 1.0f;
        const float inv_sc = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
        if (tid == 0) out_scale[row] = sc;
        if (live) reinterpret_cast<uint2*>(out_i8 + at)[tid] = tf_lfm3_i8::pack8_i8(o, inv_sc);
    }
}

extern "C" __global__ void __launch_bounds__(256)
tf_lfm3_tap_copy(const __nv_bfloat16* __restrict__ h, __nv_bfloat16* __restrict__ tap_dst,
                 int rows, int D, int n_taps, int slot) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int chunks = D >> 3;
    if (tid < chunks) {
        reinterpret_cast<uint4*>(tap_dst + (static_cast<int64_t>(row) * n_taps + slot) * D)[tid] =
            __ldg(reinterpret_cast<const uint4*>(h + static_cast<int64_t>(row) * D) + tid);
    }
}

// Fuses SiLU * up + dynamic INT8 quant (F <= 8192, F % 8 == 0).
extern "C" __global__ void __launch_bounds__(256)
tf_lfm3_silu_mul_quant_i8(
    const __nv_bfloat16* __restrict__ gate_up,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    int rows, int F
) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int chunks = F >> 3;
    const int64_t row_base = static_cast<int64_t>(row) * 2 * F;
    __shared__ __nv_bfloat16 sm_y[8192];
    __shared__ float s_red[8];

    float amax = 0.0f;
    for (int c = tid; c < chunks; c += 256) {
        const uint4 g4 = __ldg(reinterpret_cast<const uint4*>(gate_up + row_base) + c);
        const uint4 u4 = __ldg(reinterpret_cast<const uint4*>(gate_up + row_base + F) + c);
        float gf[8], uf[8], yf[8];
        tf_common::unpack8(g4, gf);
        tf_common::unpack8(u4, uf);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float s = tf_glue::rbf(tf_glue::tf_silu(gf[i]));
            yf[i] = __fmul_rn(s, uf[i]);
        }
        const uint4 yp = tf_common::pack8(yf);
        reinterpret_cast<uint4*>(sm_y)[c] = yp;
        tf_common::unpack8(yp, yf);
#pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(yf[i]));
    }

    amax = tf_common::block_max_tree(amax, s_red, 8);
    const float sc = (amax > 1e-30f) ? (amax / 127.0f) : 1.0f;
    const float inv_sc = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
    if (tid == 0) out_scale[row] = sc;

    for (int c = tid; c < chunks; c += 256) {
        const uint4 yp = reinterpret_cast<const uint4*>(sm_y)[c];
        float yf[8];
        tf_common::unpack8(yp, yf);
        reinterpret_cast<uint2*>(out_i8 + static_cast<int64_t>(row) * F)[c] = tf_lfm3_i8::pack8_i8(yf, inv_sc);
    }
}

// Fuses attention sigmoid head-gate (H * D == 2048) + dynamic INT8 quant.
extern "C" __global__ void __launch_bounds__(256)
tf_lfm3_head_gate_quant_i8(
    const __nv_bfloat16* __restrict__ att,
    const __nv_bfloat16* __restrict__ gate,
    int gate_ld,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    int rows, int H, int D
) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int width = H * D;
    const int chunks = width >> 3;
    const bool live = tid < chunks;
    const int64_t at = static_cast<int64_t>(row) * width;
    __shared__ float s_red[8];

    float yf[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (live) {
        const int head = (tid * 8) / D;
        const float g_bf = tf_glue::rbf(tf_glue::tf_sigmoid(tf_glue::bf(__ldg(gate + static_cast<int64_t>(row) * gate_ld + head))));
        tf_common::unpack8(__ldg(reinterpret_cast<const uint4*>(att + at) + tid), yf);
#pragma unroll
        for (int i = 0; i < 8; ++i) yf[i] = __fmul_rn(yf[i], g_bf);
    }
    const uint4 yp = tf_common::pack8(yf);
    tf_common::unpack8(yp, yf);
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(yf[i]));
    amax = tf_common::block_max_tree(amax, s_red, 8);
    const float sc = (amax > 1e-30f) ? (amax / 127.0f) : 1.0f;
    const float inv_sc = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
    if (tid == 0) out_scale[row] = sc;
    if (live) reinterpret_cast<uint2*>(out_i8 + at)[tid] = tf_lfm3_i8::pack8_i8(yf, inv_sc);
}

// Fuses 7-tap Liquid short conv + SNAP + dynamic INT8 quant (D == 2048).
extern "C" __global__ void __launch_bounds__(256)
tf_lfm3_conv_7_quant_i8(
    const __nv_bfloat16* __restrict__ P,
    const __nv_bfloat16* __restrict__ Wc,
    const __nv_bfloat16* __restrict__ STATE,
    const int* __restrict__ SLOT,
    const int* __restrict__ OFF,
    __nv_bfloat16* __restrict__ SNAP,
    int SNAP0,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    int D, long long SS
) {
    constexpr int TAPS = 7;
    constexpr int S = TAPS - 1;
    const int64_t r = blockIdx.x;
    const int64_t D3 = 3 * static_cast<int64_t>(D);
    const int tid = threadIdx.x;
    const int o = OFF[r];
    const __nv_bfloat16* st = STATE + SLOT[r] * SS;

    __shared__ __nv_bfloat16 sm_y[2048];
    __shared__ float s_red[8];
    float amax = 0.0f;

    for (int c = tid; c < D; c += 256) {
        __nv_bfloat16 bx[TAPS];
#pragma unroll
        for (int j = 0; j < TAPS; ++j) {
            const int back = S - j;
            if (o >= back) {
                const int64_t src = r - back;
                const float v = __fmul_rn(tf_glue::bf(P[src * D3 + c]), tf_glue::bf(P[src * D3 + 2 * D + c]));
                bx[j] = __float2bfloat16_rn(v);
            } else {
                bx[j] = st[static_cast<int64_t>(S - back + o) * D + c];
            }
        }
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < TAPS; ++j) {
            acc = __fadd_rn(acc, __fmul_rn(tf_glue::bf(Wc[c * TAPS + j]), tf_glue::bf(bx[j])));
        }
        const __nv_bfloat16 y_bf = __float2bfloat16_rn(__fmul_rn(tf_glue::bf(P[r * D3 + D + c]), tf_glue::rbf(acc)));
        sm_y[c] = y_bf;
        amax = fmaxf(amax, fabsf(tf_glue::bf(y_bf)));
        if (SNAP != nullptr && r >= SNAP0) {
#pragma unroll
            for (int j = 1; j < TAPS; ++j) {
                SNAP[((r - SNAP0) * S + (j - 1)) * D + c] = bx[j];
            }
        }
    }

    amax = tf_common::block_max_tree(amax, s_red, 8);
    const float sc = (amax > 1e-30f) ? (amax / 127.0f) : 1.0f;
    const float inv_sc = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
    if (tid == 0) out_scale[r] = sc;

    const int chunks = D >> 3;
    for (int ch = tid; ch < chunks; ch += 256) {
        float yf[8];
        tf_common::unpack8(reinterpret_cast<const uint4*>(sm_y)[ch], yf);
        reinterpret_cast<uint2*>(out_i8 + r * D)[ch] = tf_lfm3_i8::pack8_i8(yf, inv_sc);
    }
}

// ============================================================================
// Optimized W8A8 INT8 GEMV (M=1 dual-row & M=2..4 chunked) and DB IMMA.8816 GEMM
// ============================================================================

extern "C" __global__ void __launch_bounds__(256)
tf_lfm3_gemv_i8_m1(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ out,
    int N, int K
) {
    __shared__ __align__(16) int8_t sx[8192];
    const int tid = threadIdx.x;
    const int tot16 = K >> 4;
    for (int i = tid; i < tot16; i += 256) {
        *reinterpret_cast<int4*>(sx + i * 16) = __ldg(reinterpret_cast<const int4*>(x_i8) + i);
    }
    __syncthreads();

    const int hw = tid >> 4;
    const int hl = tid & 15;
    const unsigned hmask = (hw & 1) ? 0xffff0000u : 0x0000ffffu;
    const int n0 = static_cast<int>(blockIdx.x) * 32 + hw * 2;
    const int n1 = n0 + 1;
    if (n0 >= N) return;

    const int8_t* w0 = w_i8 + static_cast<size_t>(n0) * K;
    const int8_t* w1 = (n1 < N) ? (w_i8 + static_cast<size_t>(n1) * K) : w0;
    int32_t acc0 = 0;
    int32_t acc1 = 0;

    for (int k = hl * 16; k < K; k += 256) {
        const int4 xv = *reinterpret_cast<const int4*>(sx + k);
        const int4 wv0 = __ldg(reinterpret_cast<const int4*>(w0 + k));
        acc0 = __dp4a(xv.x, wv0.x, acc0);
        acc0 = __dp4a(xv.y, wv0.y, acc0);
        acc0 = __dp4a(xv.z, wv0.z, acc0);
        acc0 = __dp4a(xv.w, wv0.w, acc0);
        if (n1 < N) {
            const int4 wv1 = __ldg(reinterpret_cast<const int4*>(w1 + k));
            acc1 = __dp4a(xv.x, wv1.x, acc1);
            acc1 = __dp4a(xv.y, wv1.y, acc1);
            acc1 = __dp4a(xv.z, wv1.z, acc1);
            acc1 = __dp4a(xv.w, wv1.w, acc1);
        }
    }

#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        acc0 += __shfl_xor_sync(hmask, acc0, off);
        acc1 += __shfl_xor_sync(hmask, acc1, off);
    }
    if (hl == 0) {
        const float xs = __ldg(x_scale);
        out[n0] = __float2bfloat16_rn(static_cast<float>(acc0) * xs * __ldg(w_scale + n0));
        if (n1 < N) {
            out[n1] = __float2bfloat16_rn(static_cast<float>(acc1) * xs * __ldg(w_scale + n1));
        }
    }
}

extern "C" __global__ void __launch_bounds__(256)
tf_lfm3_gemv_i8_m24(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K
) {
    __shared__ __align__(16) int8_t sx[4 * 2048];
    if (M == 2) tf_lfm3_i8::gemv_i8_m24_impl<2>(x_i8, x_scale, w_i8, w_scale, out, sx, N, K);
    else if (M == 3) tf_lfm3_i8::gemv_i8_m24_impl<3>(x_i8, x_scale, w_i8, w_scale, out, sx, N, K);
    else tf_lfm3_i8::gemv_i8_m24_impl<4>(x_i8, x_scale, w_i8, w_scale, out, sx, N, K);
}

extern "C" __global__ void __launch_bounds__(128)
tf_lfm3_gemm_i8_m16_db(
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int8_t* __restrict__ w_i8, const float* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ out, int M, int N, int K
) {
    tf_lfm3_i8::dense_gemm_i8_db_impl<16, 64, 1, 4>(x_i8, x_scale, w_i8, w_scale, out, M, N, K);
}

extern "C" __global__ void __launch_bounds__(128)
tf_lfm3_gemm_i8_m64_db(
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int8_t* __restrict__ w_i8, const float* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ out, int M, int N, int K
) {
    tf_lfm3_i8::dense_gemm_i8_db_impl<64, 64, 2, 2>(x_i8, x_scale, w_i8, w_scale, out, M, N, K);
}

// ============================================================================
// LFM3 Vision Tower + Multimodal Projector kernels (width=1024, head_dim=64)
// ============================================================================
namespace tf_lfm3v {

constexpr int W = 1024;

__device__ __forceinline__ uint2 place(unsigned int row, unsigned int gw) {
    return make_uint2(((row >> 2) % (gw >> 1)) * 2u + (row & 1u), (row / (2u * gw)) * 2u + ((row >> 1) & 1u));
}

__device__ __forceinline__ unsigned int merge_index(unsigned int y, unsigned int x, unsigned int gw) {
    return ((y >> 1) * (gw >> 1) + (x >> 1)) * 4u + ((y & 1u) << 1) + (x & 1u);
}

__device__ __forceinline__ float erf_approx(float value) {
    const float a = fabsf(value);
    const float t = 1.0f / (1.0f + 0.3275911f * a);
    const float p = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    const float r = 1.0f - p * tf_glue::tf_exp(-a * a);
    return value < 0.0f ? -r : r;
}

}  // namespace tf_lfm3v

extern "C" __global__ void __launch_bounds__(256)
tf_lfm3v_rms(const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ W, __nv_bfloat16* __restrict__ Y, int rows) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int64_t base = static_cast<int64_t>(row) * tf_lfm3v::W;
    float v[4];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float f = tf_glue::bf(X[base + tid + 256 * j]);
        v[j] = f;
        ss = __fadd_rn(ss, __fmul_rn(f, f));
    }
    __shared__ float red[8];
    const float total = tf_common::block_sum_tree(ss, red, 8);
    const float inv = tf_common::rms_scale(total, tf_lfm3v::W, 1e-5f);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = tid + 256 * j;
        Y[base + col] = __float2bfloat16_rn(__fmul_rn(tf_glue::rbf(__fmul_rn(v[j], inv)), tf_glue::bf(W[col])));
    }
}

extern "C" __global__ void __launch_bounds__(256)
tf_lfm3v_add(const __nv_bfloat16* __restrict__ branch, __nv_bfloat16* __restrict__ resid, int count) {
    const int i = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    if (i < count) {
        resid[i] = __float2bfloat16_rn(__fadd_rn(tf_glue::bf(resid[i]), tf_glue::bf(branch[i])));
    }
}

extern "C" __global__ void __launch_bounds__(256)
tf_lfm3v_conv3x3(const __nv_bfloat16* __restrict__ bcx, const __nv_bfloat16* __restrict__ weights,
                 __nv_bfloat16* __restrict__ y, unsigned int gh, unsigned int gw) {
    const unsigned int channel = static_cast<unsigned int>(blockIdx.x) * 256u + threadIdx.x;
    const unsigned int row = static_cast<unsigned int>(blockIdx.y);
    if (channel >= tf_lfm3v::W) return;
    const uint2 pos = tf_lfm3v::place(row, gw);
    float acc = 0.0f;
#pragma unroll
    for (int dy = -1; dy <= 1; ++dy) {
#pragma unroll
        for (int dx = -1; dx <= 1; ++dx) {
            const int sy = static_cast<int>(pos.y) + dy;
            const int sx = static_cast<int>(pos.x) + dx;
            float bx = 0.0f;
            if (sy >= 0 && sx >= 0 && sy < static_cast<int>(gh) && sx < static_cast<int>(gw)) {
                const int64_t src = static_cast<int64_t>(tf_lfm3v::merge_index(static_cast<unsigned int>(sy), static_cast<unsigned int>(sx), gw)) * 3 * tf_lfm3v::W + channel;
                bx = tf_glue::rbf(__fmul_rn(tf_glue::bf(bcx[src]), tf_glue::bf(bcx[src + 2 * tf_lfm3v::W])));
            }
            acc = __fadd_rn(acc, __fmul_rn(bx, tf_glue::bf(weights[static_cast<int64_t>(channel) * 9 + (dy + 1) * 3 + (dx + 1)])));
        }
    }
    const float conv = tf_glue::rbf(acc);
    y[static_cast<int64_t>(row) * tf_lfm3v::W + channel] = __float2bfloat16_rn(__fmul_rn(conv, tf_glue::bf(bcx[static_cast<int64_t>(row) * 3 * tf_lfm3v::W + tf_lfm3v::W + channel])));
}

extern "C" __global__ void __launch_bounds__(32)
tf_lfm3v_qk_axial_rope(__nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k,
                       const __nv_bfloat16* __restrict__ qn, const __nv_bfloat16* __restrict__ kn,
                       unsigned int gw) {
    const unsigned int head = blockIdx.x;
    const unsigned int row = blockIdx.y;
    const unsigned int lane = threadIdx.x;
    const bool is_q = head < 16u;
    __nv_bfloat16* src = is_q ? (q + (static_cast<int64_t>(row) * 16 + head) * 64) : (k + (static_cast<int64_t>(row) * 8 + (head - 16u)) * 64);
    const __nv_bfloat16* gain = is_q ? qn : kn;
    const float a = tf_glue::bf(src[lane]);
    const float b = tf_glue::bf(src[lane + 32]);
    const float ss = tf_glue::warp_sum(__fadd_rn(__fmul_rn(a, a), __fmul_rn(b, b)));
    const float inv = tf_common::rms_scale(ss, 64, 1e-5f);
    const float na = tf_glue::bf(__float2bfloat16_rn(__fmul_rn(tf_glue::rbf(__fmul_rn(a, inv)), tf_glue::bf(gain[lane]))));
    const float nb = tf_glue::bf(__float2bfloat16_rn(__fmul_rn(tf_glue::rbf(__fmul_rn(b, inv)), tf_glue::bf(gain[lane + 32]))));
    const uint2 pos = tf_lfm3v::place(row, gw);
    const float coord = static_cast<float>(lane < 16u ? pos.y : pos.x);
    const float angle = coord * exp2f(-static_cast<float>(lane & 15u) * (19.931568569324174f / 16.0f));
    float sn, cs;
    sincosf(angle, &sn, &cs);
    src[lane] = __float2bfloat16_rn(__fsub_rn(__fmul_rn(na, cs), __fmul_rn(nb, sn)));
    src[lane + 32] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(nb, cs), __fmul_rn(na, sn)));
}

// GQA-shared Vision Attention: grid=(8 kv_heads, ceil(patches/4)), block=256 (8 warps = 4 patches x 2 Q heads).
extern "C" __global__ void __launch_bounds__(256)
tf_lfm3v_attention(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                   const __nv_bfloat16* __restrict__ v, __nv_bfloat16* __restrict__ y,
                   unsigned int patches) {
    constexpr int TILE_KV = 32;
    const unsigned int kh = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const unsigned int q_local = static_cast<unsigned int>(warp >> 1);
    const unsigned int head = kh * 2u + static_cast<unsigned int>(warp & 1);
    const unsigned int q_row = blockIdx.y * 4u + q_local;

    __shared__ __nv_bfloat16 sm_k[TILE_KV][64];
    __shared__ __nv_bfloat16 sm_v[TILE_KV][64];

    float qa = 0.0f, qb = 0.0f;
    if (q_row < patches) {
        const int64_t qi = (static_cast<int64_t>(q_row) * 16 + head) * 64 + lane;
        qa = tf_glue::bf(q[qi]);
        qb = tf_glue::bf(q[qi + 32]);
    }

    float maximum = -INFINITY;
    float total = 0.0f;
    float ya = 0.0f, yb = 0.0f;

    for (unsigned int kb = 0; kb < patches; kb += TILE_KV) {
        const int r = tid >> 3;
        const int c8 = (tid & 7) << 3;
        const unsigned int gkey = kb + static_cast<unsigned int>(r);
        uint4 kv_v = make_uint4(0, 0, 0, 0);
        uint4 vv_v = make_uint4(0, 0, 0, 0);
        if (gkey < patches) {
            const int64_t ki = (static_cast<int64_t>(gkey) * 8 + kh) * 64 + c8;
            kv_v = __ldg(reinterpret_cast<const uint4*>(k + ki));
            vv_v = __ldg(reinterpret_cast<const uint4*>(v + ki));
        }
        *reinterpret_cast<uint4*>(&sm_k[r][c8]) = kv_v;
        *reinterpret_cast<uint4*>(&sm_v[r][c8]) = vv_v;
        __syncthreads();

        if (q_row < patches) {
            const int k_end = static_cast<int>((patches - kb < TILE_KV) ? (patches - kb) : TILE_KV);
            for (int r_kv = 0; r_kv < k_end; ++r_kv) {
                const float ka = tf_glue::bf(sm_k[r_kv][lane]);
                const float kb_v = tf_glue::bf(sm_k[r_kv][lane + 32]);
                const float dot = tf_glue::warp_sum(__fmaf_rn(qa, ka, __fmul_rn(qb, kb_v)));
                const float score = dot * 0.125f;
                const float next = fmaxf(maximum, score);
                const float alpha = (maximum == -INFINITY) ? 0.0f : __expf(maximum - next);
                const float prob = __expf(score - next);
                total = total * alpha + prob;
                ya = ya * alpha + prob * tf_glue::bf(sm_v[r_kv][lane]);
                yb = yb * alpha + prob * tf_glue::bf(sm_v[r_kv][lane + 32]);
                maximum = next;
            }
        }
        __syncthreads();
    }

    if (q_row < patches) {
        const float inv_l = (total > 0.0f) ? (1.0f / total) : 0.0f;
        const int64_t oi = (static_cast<int64_t>(q_row) * 16 + head) * 64 + lane;
        y[oi] = __float2bfloat16_rn(ya * inv_l);
        y[oi + 32] = __float2bfloat16_rn(yb * inv_l);
    }
}

extern "C" __global__ void __launch_bounds__(256)
tf_lfm3v_layer_norm(const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ W,
                    const __nv_bfloat16* __restrict__ B, __nv_bfloat16* __restrict__ Y, int rows) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int64_t base = static_cast<int64_t>(row) * tf_lfm3v::W;
    float v[4];
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = tf_glue::bf(X[base + tid + 256 * j]);
        sum = __fadd_rn(sum, v[j]);
    }
    __shared__ float red[8];
    const float mean = tf_common::block_sum_tree(sum, red, 8) / static_cast<float>(tf_lfm3v::W);
    float sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = __fsub_rn(v[j], mean);
        sq = __fadd_rn(sq, __fmul_rn(v[j], v[j]));
    }
    const float inv = tf_common::rms_scale(tf_common::block_sum_tree(sq, red, 8), tf_lfm3v::W, 1e-6f);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = tid + 256 * j;
        Y[base + col] = __float2bfloat16_rn(__fmaf_rn(__fmul_rn(v[j], inv), tf_glue::bf(W[col]), tf_glue::bf(B[col])));
    }
}

// Fuses vision projector LayerNorm (W=1024, eps=1e-6) + dynamic INT8 quant.
extern "C" __global__ void __launch_bounds__(256)
tf_lfm3v_layer_norm_quant_i8(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ B,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    int rows
) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int64_t base = static_cast<int64_t>(row) * tf_lfm3v::W;
    __shared__ float red[8];
    __shared__ __nv_bfloat16 sm_y[1024];

    float v[4];
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = tf_glue::bf(__ldg(X + base + tid + 256 * j));
        sum = __fadd_rn(sum, v[j]);
    }
    const float mean = tf_common::block_sum_tree(sum, red, 8) / static_cast<float>(tf_lfm3v::W);
    float sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = __fsub_rn(v[j], mean);
        sq = __fadd_rn(sq, __fmul_rn(v[j], v[j]));
    }
    const float inv = tf_common::rms_scale(tf_common::block_sum_tree(sq, red, 8), tf_lfm3v::W, 1e-6f);
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = tid + 256 * j;
        const __nv_bfloat16 yb = __float2bfloat16_rn(__fmaf_rn(__fmul_rn(v[j], inv), tf_glue::bf(__ldg(W + col)), tf_glue::bf(__ldg(B + col))));
        sm_y[col] = yb;
        amax = fmaxf(amax, fabsf(tf_glue::bf(yb)));
    }
    amax = tf_common::block_max_tree(amax, red, 8);
    const float sc = (amax > 1e-30f) ? (amax / 127.0f) : 1.0f;
    const float inv_sc = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
    if (tid == 0) out_scale[row] = sc;
    if (tid < 128) {
        float yf[8];
        tf_common::unpack8(reinterpret_cast<const uint4*>(sm_y)[tid], yf);
        reinterpret_cast<uint2*>(out_i8 + base)[tid] = tf_lfm3_i8::pack8_i8(yf, inv_sc);
    }
}

extern "C" __global__ void __launch_bounds__(256)
tf_lfm3v_bias_gelu(__nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ bias, int rows, int cols) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    const int64_t total = static_cast<int64_t>(rows) * cols;
    if (idx >= total) return;
    const int col = static_cast<int>(idx % cols);
    const float v = __fadd_rn(tf_glue::bf(X[idx]), tf_glue::bf(bias[col]));
    const float out = 0.5f * v * (1.0f + tf_lfm3v::erf_approx(v * 0.70710678118654752f));
    X[idx] = __float2bfloat16_rn(out);
}

// Fuses bias + erf GELU + dynamic INT8 quant (cols <= 4096, cols % 8 == 0).
extern "C" __global__ void __launch_bounds__(256)
tf_lfm3v_bias_gelu_quant_i8(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ bias,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    int rows, int cols
) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int chunks = cols >> 3;
    const int64_t base = static_cast<int64_t>(row) * cols;
    __shared__ __nv_bfloat16 sm_y[4096];
    __shared__ float red[8];

    float amax = 0.0f;
    for (int c = tid; c < chunks; c += 256) {
        float xf[8], bf[8], yf[8];
        tf_common::unpack8(__ldg(reinterpret_cast<const uint4*>(X + base) + c), xf);
        tf_common::unpack8(__ldg(reinterpret_cast<const uint4*>(bias) + c), bf);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = __fadd_rn(xf[i], bf[i]);
            yf[i] = 0.5f * v * (1.0f + tf_lfm3v::erf_approx(v * 0.70710678118654752f));
        }
        const uint4 yp = tf_common::pack8(yf);
        reinterpret_cast<uint4*>(sm_y)[c] = yp;
        tf_common::unpack8(yp, yf);
#pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(yf[i]));
    }
    amax = tf_common::block_max_tree(amax, red, 8);
    const float sc = (amax > 1e-30f) ? (amax / 127.0f) : 1.0f;
    const float inv_sc = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
    if (tid == 0) out_scale[row] = sc;
    for (int c = tid; c < chunks; c += 256) {
        float yf[8];
        tf_common::unpack8(reinterpret_cast<const uint4*>(sm_y)[c], yf);
        reinterpret_cast<uint2*>(out_i8 + base)[c] = tf_lfm3_i8::pack8_i8(yf, inv_sc);
    }
}

extern "C" __global__ void __launch_bounds__(256)
tf_lfm3v_bias_add(__nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ bias, int rows, int cols) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    const int64_t total = static_cast<int64_t>(rows) * cols;
    if (idx >= total) return;
    const int col = static_cast<int>(idx % cols);
    X[idx] = __float2bfloat16_rn(__fadd_rn(tf_glue::bf(X[idx]), tf_glue::bf(bias[col])));
}

// Fuses vision 3x3 depthwise gated conv + dynamic INT8 quant (W=1024): grid=(patches, 1, 1), block=256.
extern "C" __global__ void __launch_bounds__(256)
tf_lfm3v_conv3x3_quant_i8(
    const __nv_bfloat16* __restrict__ bcx,
    const __nv_bfloat16* __restrict__ weights,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    unsigned int gh, unsigned int gw
) {
    const unsigned int row = static_cast<unsigned int>(blockIdx.x);
    const int tid = threadIdx.x;
    const uint2 pos = tf_lfm3v::place(row, gw);
    __shared__ __nv_bfloat16 sm_y[1024];
    __shared__ float s_red[8];

    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned int channel = static_cast<unsigned int>(tid + 256 * j);
        float acc = 0.0f;
#pragma unroll
        for (int dy = -1; dy <= 1; ++dy) {
#pragma unroll
            for (int dx = -1; dx <= 1; ++dx) {
                const int sy = static_cast<int>(pos.y) + dy;
                const int sx = static_cast<int>(pos.x) + dx;
                float bx = 0.0f;
                if (sy >= 0 && sx >= 0 && sy < static_cast<int>(gh) && sx < static_cast<int>(gw)) {
                    const int64_t src = static_cast<int64_t>(tf_lfm3v::merge_index(static_cast<unsigned int>(sy), static_cast<unsigned int>(sx), gw)) * 3 * tf_lfm3v::W + channel;
                    bx = tf_glue::rbf(__fmul_rn(tf_glue::bf(__ldg(bcx + src)), tf_glue::bf(__ldg(bcx + src + 2 * tf_lfm3v::W))));
                }
                acc = __fadd_rn(acc, __fmul_rn(bx, tf_glue::bf(__ldg(weights + static_cast<int64_t>(channel) * 9 + (dy + 1) * 3 + (dx + 1)))));
            }
        }
        const float conv = tf_glue::rbf(acc);
        const __nv_bfloat16 y_bf = __float2bfloat16_rn(__fmul_rn(conv, tf_glue::bf(__ldg(bcx + static_cast<int64_t>(row) * 3 * tf_lfm3v::W + tf_lfm3v::W + channel))));
        sm_y[channel] = y_bf;
        amax = fmaxf(amax, fabsf(tf_glue::bf(y_bf)));
    }

    amax = tf_common::block_max_tree(amax, s_red, 8);
    const float sc = (amax > 1e-30f) ? (amax / 127.0f) : 1.0f;
    const float inv_sc = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
    if (tid == 0) out_scale[row] = sc;
    if (tid < 128) {
        float yf[8];
        tf_common::unpack8(reinterpret_cast<const uint4*>(sm_y)[tid], yf);
        reinterpret_cast<uint2*>(out_i8 + static_cast<int64_t>(row) * tf_lfm3v::W)[tid] = tf_lfm3_i8::pack8_i8(yf, inv_sc);
    }
}

// In-place Q/K head RMSNorm + axial RoPE directly on packed QKV [patches, 2048] (Q[0..1024), K[1024..1536), V[1536..2048)).
extern "C" __global__ void __launch_bounds__(32)
tf_lfm3v_qk_axial_rope_packed(
    __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ qn,
    const __nv_bfloat16* __restrict__ kn,
    unsigned int gw
) {
    const unsigned int head = blockIdx.x;
    const unsigned int row = blockIdx.y;
    const unsigned int lane = threadIdx.x;
    const bool is_q = head < 16u;
    const int64_t row_off = static_cast<int64_t>(row) * 2048;
    __nv_bfloat16* src = qkv + row_off + (is_q ? (head * 64u) : (1024u + (head - 16u) * 64u));
    const __nv_bfloat16* gain = is_q ? qn : kn;
    const float a = tf_glue::bf(src[lane]);
    const float b = tf_glue::bf(src[lane + 32]);
    const float ss = tf_glue::warp_sum(__fadd_rn(__fmul_rn(a, a), __fmul_rn(b, b)));
    const float inv = tf_common::rms_scale(ss, 64, 1e-5f);
    const float na = tf_glue::bf(__float2bfloat16_rn(__fmul_rn(tf_glue::rbf(__fmul_rn(a, inv)), tf_glue::bf(gain[lane]))));
    const float nb = tf_glue::bf(__float2bfloat16_rn(__fmul_rn(tf_glue::rbf(__fmul_rn(b, inv)), tf_glue::bf(gain[lane + 32]))));
    const uint2 pos = tf_lfm3v::place(row, gw);
    const float coord = static_cast<float>(lane < 16u ? pos.y : pos.x);
    const float angle = coord * exp2f(-static_cast<float>(lane & 15u) * (19.931568569324174f / 16.0f));
    float sn, cs;
    sincosf(angle, &sn, &cs);
    src[lane] = __float2bfloat16_rn(__fsub_rn(__fmul_rn(na, cs), __fmul_rn(nb, sn)));
    src[lane + 32] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(nb, cs), __fmul_rn(na, sn)));
}

// GQA-shared Vision Attention from packed QKV [patches, 2048]: grid=(8 kv_heads, ceil(patches/4)), block=256.
extern "C" __global__ void __launch_bounds__(256)
tf_lfm3v_attention_packed(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ y,
    unsigned int patches
) {
    constexpr int TILE_KV = 32;
    const unsigned int kh = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const unsigned int q_local = static_cast<unsigned int>(warp >> 1);
    const unsigned int head = kh * 2u + static_cast<unsigned int>(warp & 1);
    const unsigned int q_row = blockIdx.y * 4u + q_local;

    __shared__ __nv_bfloat16 sm_k[TILE_KV][64];
    __shared__ __nv_bfloat16 sm_v[TILE_KV][64];

    float qa = 0.0f, qb = 0.0f;
    if (q_row < patches) {
        const int64_t qi = static_cast<int64_t>(q_row) * 2048 + head * 64u + lane;
        qa = tf_glue::bf(qkv[qi]);
        qb = tf_glue::bf(qkv[qi + 32]);
    }

    float maximum = -INFINITY;
    float total = 0.0f;
    float ya = 0.0f, yb = 0.0f;

    for (unsigned int kb = 0; kb < patches; kb += TILE_KV) {
        const int r = tid >> 3;
        const int c8 = (tid & 7) << 3;
        const unsigned int gkey = kb + static_cast<unsigned int>(r);
        uint4 kv_v = make_uint4(0, 0, 0, 0);
        uint4 vv_v = make_uint4(0, 0, 0, 0);
        if (gkey < patches) {
            const int64_t row_base = static_cast<int64_t>(gkey) * 2048 + 1024 + kh * 64u + c8;
            kv_v = __ldg(reinterpret_cast<const uint4*>(qkv + row_base));
            vv_v = __ldg(reinterpret_cast<const uint4*>(qkv + row_base + 512));
        }
        *reinterpret_cast<uint4*>(&sm_k[r][c8]) = kv_v;
        *reinterpret_cast<uint4*>(&sm_v[r][c8]) = vv_v;
        __syncthreads();

        if (q_row < patches) {
            const int k_end = static_cast<int>((patches - kb < TILE_KV) ? (patches - kb) : TILE_KV);
            for (int r_kv = 0; r_kv < k_end; ++r_kv) {
                const float ka = tf_glue::bf(sm_k[r_kv][lane]);
                const float kb_v = tf_glue::bf(sm_k[r_kv][lane + 32]);
                const float dot = tf_glue::warp_sum(__fmaf_rn(qa, ka, __fmul_rn(qb, kb_v)));
                const float score = dot * 0.125f;
                const float next = fmaxf(maximum, score);
                const float alpha = (maximum == -INFINITY) ? 0.0f : __expf(maximum - next);
                const float prob = __expf(score - next);
                total = total * alpha + prob;
                ya = ya * alpha + prob * tf_glue::bf(sm_v[r_kv][lane]);
                yb = yb * alpha + prob * tf_glue::bf(sm_v[r_kv][lane + 32]);
                maximum = next;
            }
        }
        __syncthreads();
    }

    if (q_row < patches) {
        const float inv_l = (total > 0.0f) ? (1.0f / total) : 0.0f;
        const int64_t oi = (static_cast<int64_t>(q_row) * 16 + head) * 64 + lane;
        y[oi] = __float2bfloat16_rn(ya * inv_l);
        y[oi + 32] = __float2bfloat16_rn(yb * inv_l);
    }
}

// Fuses optional residual (H + R) + per-patch LayerNorm(1024, eps=1e-6) + 2x2 merge (4 patches -> 4096) + per-token INT8 quant.
// grid=(tokens, 1, 1), block=256.
extern "C" __global__ void __launch_bounds__(256)
tf_lfm3v_layer_norm_merge4_quant_i8(
    const __nv_bfloat16* __restrict__ H,
    const __nv_bfloat16* __restrict__ R,
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ B,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    int tokens
) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= tokens) return;
    const int tid = threadIdx.x;
    __shared__ float red[8];
    __shared__ __nv_bfloat16 sm_y[4096];

    float amax = 0.0f;
    for (int sub = 0; sub < 4; ++sub) {
        const int64_t p_base = (static_cast<int64_t>(tok) * 4 + sub) * tf_lfm3v::W;
        float v[4];
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = tid + 256 * j;
            float val = tf_glue::bf(__ldg(H + p_base + col));
            if (R != nullptr) {
                val = tf_glue::bf(__float2bfloat16_rn(__fadd_rn(val, tf_glue::bf(__ldg(R + p_base + col)))));
            }
            v[j] = val;
            sum = __fadd_rn(sum, val);
        }
        const float mean = tf_common::block_sum_tree(sum, red, 8) / static_cast<float>(tf_lfm3v::W);
        float sq = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] = __fsub_rn(v[j], mean);
            sq = __fadd_rn(sq, __fmul_rn(v[j], v[j]));
        }
        const float inv = tf_common::rms_scale(tf_common::block_sum_tree(sq, red, 8), tf_lfm3v::W, 1e-6f);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = tid + 256 * j;
            const __nv_bfloat16 yb = __float2bfloat16_rn(__fmaf_rn(__fmul_rn(v[j], inv), tf_glue::bf(__ldg(W + col)), tf_glue::bf(__ldg(B + col))));
            sm_y[sub * 1024 + col] = yb;
            amax = fmaxf(amax, fabsf(tf_glue::bf(yb)));
        }
        __syncthreads();
    }

    amax = tf_common::block_max_tree(amax, red, 8);
    const float sc = (amax > 1e-30f) ? (amax / 127.0f) : 1.0f;
    const float inv_sc = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
    if (tid == 0) out_scale[tok] = sc;
    const int64_t dst_base = static_cast<int64_t>(tok) * 4096;
    for (int c = tid; c < 512; c += 256) {
        float yf[8];
        tf_common::unpack8(reinterpret_cast<const uint4*>(sm_y)[c], yf);
        reinterpret_cast<uint2*>(out_i8 + dst_base)[c] = tf_lfm3_i8::pack8_i8(yf, inv_sc);
    }
}

// ============================================================================
// LFM3 sm_72 GQA-Shared Causal Paged Full-Attention & Sliding-Window Attention
// (H=16, HK=4, D=128, PAGE=512, KVD=512)
// ============================================================================
namespace tf_lfm3_attn {

__device__ __forceinline__ int64_t paged_kv_offset(const int* __restrict__ pt, long long ps, int k, int kh) {
    const int pg = k >> 9;
    const int in_pg = k & 511;
    const int64_t pg_base = pt ? static_cast<int64_t>(pt[pg]) * ps : static_cast<int64_t>(pg) * 512 * 512;
    return pg_base + static_cast<int64_t>(in_pg) * 512 + static_cast<int64_t>(kh) * 128;
}

__device__ __forceinline__ void load_bf4(const __nv_bfloat16* ptr, float (&dst)[4]) {
    const uint2 u = *reinterpret_cast<const uint2*>(ptr);
    const __nv_bfloat162 h0 = *reinterpret_cast<const __nv_bfloat162*>(&u.x);
    const __nv_bfloat162 h1 = *reinterpret_cast<const __nv_bfloat162*>(&u.y);
    const float2 f0 = __bfloat1622float2(h0);
    const float2 f1 = __bfloat1622float2(h1);
    dst[0] = f0.x;
    dst[1] = f0.y;
    dst[2] = f1.x;
    dst[3] = f1.y;
}

}  // namespace tf_lfm3_attn

// GQA-shared full-attention causal paged prefill: grid=(4 kv_heads, ceil(rows/2)), block=256, TILE_KV=32 (16 KiB SMEM).
extern "C" __global__ void __launch_bounds__(256)
tf_lfm3_full_prefill_sm72(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kc,
                          const __nv_bfloat16* __restrict__ vc, __nv_bfloat16* __restrict__ out,
                          int p0, int rows, float scale, const int* __restrict__ pt, long long ps) {
    constexpr int TILE_KV = 32;
    const int kh = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q_local = warp >> 2;
    const int head = kh * 4 + (warp & 3);
    const int q_row = static_cast<int>(blockIdx.y) * 2 + q_local;

    __shared__ __nv_bfloat16 sm_k[TILE_KV][128];
    __shared__ __nv_bfloat16 sm_v[TILE_KV][128];

    float qf[4] = {0.f, 0.f, 0.f, 0.f};
    if (q_row < rows) {
        const int64_t qi = (static_cast<int64_t>(q_row) * 16 + head) * 128 + lane * 4;
        tf_lfm3_attn::load_bf4(q + qi, qf);
    }

    float m = -INFINITY;
    float l = 0.0f;
    float of[4] = {0.f, 0.f, 0.f, 0.f};

    const int block_last_row = min(rows - 1, static_cast<int>(blockIdx.y) * 2 + 1);
    const int max_key = p0 + block_last_row + 1;
    const int q_pos = p0 + q_row;

    for (int kb = 0; kb < max_key; kb += TILE_KV) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = tid + u * 256;
            const int r = idx >> 4;
            const int c8 = (idx & 15) << 3;
            const int gkey = kb + r;
            uint4 kv_v = make_uint4(0, 0, 0, 0);
            uint4 vv_v = make_uint4(0, 0, 0, 0);
            if (gkey < max_key) {
                const int64_t off = tf_lfm3_attn::paged_kv_offset(pt, ps, gkey, kh) + c8;
                kv_v = __ldg(reinterpret_cast<const uint4*>(kc + off));
                vv_v = __ldg(reinterpret_cast<const uint4*>(vc + off));
            }
            *reinterpret_cast<uint4*>(&sm_k[r][c8]) = kv_v;
            *reinterpret_cast<uint4*>(&sm_v[r][c8]) = vv_v;
        }
        __syncthreads();

        if (q_row < rows) {
            const int r_end = min(TILE_KV, q_pos - kb + 1);
            for (int r = 0; r < r_end; ++r) {
                float kf[4], vf[4];
                tf_lfm3_attn::load_bf4(&sm_k[r][lane * 4], kf);
                tf_lfm3_attn::load_bf4(&sm_v[r][lane * 4], vf);
                float dot = __fmul_rn(qf[0], kf[0]);
                dot = __fmaf_rn(qf[1], kf[1], dot);
                dot = __fmaf_rn(qf[2], kf[2], dot);
                dot = __fmaf_rn(qf[3], kf[3], dot);
                dot = tf_glue::warp_sum(dot) * scale;
                const float next = fmaxf(m, dot);
                const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - next);
                const float prob = __expf(dot - next);
                l = l * alpha + prob;
#pragma unroll
                for (int j = 0; j < 4; ++j) of[j] = of[j] * alpha + prob * vf[j];
                m = next;
            }
        }
        __syncthreads();
    }

    if (q_row < rows) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        const int64_t oi = (static_cast<int64_t>(q_row) * 16 + head) * 128 + lane * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) out[oi + j] = __float2bfloat16_rn(of[j] * inv_l);
    }
}

namespace tf_lfm3_kv_i8 {

// Row layout: [512 int8 (4 heads * 128 dims) | 4 float head scales (16 bytes)] = 528 bytes (16B aligned).
constexpr int64_t ROW_BYTES = 528;

__device__ __forceinline__ int64_t key_byte_at(const int* __restrict__ pt, long long ps_bytes, int pos) {
    const int pg = pos >> 9;
    const int in_pg = pos & 511;
    const int64_t pg_base = pt ? static_cast<int64_t>(pt[pg]) * ps_bytes : static_cast<int64_t>(pg) * 512LL * ROW_BYTES;
    return pg_base + static_cast<int64_t>(in_pg) * ROW_BYTES;
}

__device__ __forceinline__ void unpack_i8x4(int32_t packed, float (&dst)[4]) {
    dst[0] = static_cast<float>(static_cast<int8_t>(packed & 0xff));
    dst[1] = static_cast<float>(static_cast<int8_t>((packed >> 8) & 0xff));
    dst[2] = static_cast<float>(static_cast<int8_t>((packed >> 16) & 0xff));
    dst[3] = static_cast<float>(static_cast<int8_t>((packed >> 24) & 0xff));
}

}  // namespace tf_lfm3_kv_i8

// Paged INT8 KV write over up to 8 stream segments: grid=(rows, 8, 1), block=32 (head g<4: K[g], g>=4: V[g-4]).
extern "C" __global__ void __launch_bounds__(32)
tf_lfm3_kv_write_i8_segs(
    const AttnSegs sg,
    const __nv_bfloat16* __restrict__ kv_in,
    int rows
) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    const int g = static_cast<int>(blockIdx.y);
    const bool is_v = g >= 4;
    const int kh = g & 3;
    const int lane = threadIdx.x;
    const int seg = seg_of(sg, r);
    const int pos = sg.META[seg][0] + (r - sg.ROW0[seg]);
    const int64_t dst_row = tf_lfm3_kv_i8::key_byte_at(sg.PT[seg], sg.PS, pos);
    uint8_t* dst = reinterpret_cast<uint8_t*>(is_v ? sg.VC[seg] : sg.KC[seg]) + dst_row;
    const __nv_bfloat16* src = kv_in + static_cast<int64_t>(r) * 1024 + (is_v ? 512 : 0) + kh * 128 + lane * 4;
    float xf[4];
    tf_lfm3_attn::load_bf4(src, xf);
    float amax = fmaxf(fmaxf(fabsf(xf[0]), fabsf(xf[1])), fmaxf(fabsf(xf[2]), fabsf(xf[3])));
    amax = tf_common::warp_max(amax);
    const float sc = (amax > 1e-30f) ? (amax / 127.0f) : 1.0f;
    const float inv_sc = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
    const uint32_t packed = tf_lfm3_i8::pack4_i8(
        tf_lfm3_i8::quant_sym_i8(xf[0], inv_sc),
        tf_lfm3_i8::quant_sym_i8(xf[1], inv_sc),
        tf_lfm3_i8::quant_sym_i8(xf[2], inv_sc),
        tf_lfm3_i8::quant_sym_i8(xf[3], inv_sc));
    reinterpret_cast<uint32_t*>(dst + kh * 128)[lane] = packed;
    if (lane == 0) reinterpret_cast<float*>(dst + 512)[kh] = sc;
}

// GQA-shared causal paged full-attention prefill reading INT8 KV cache: grid=(4 kv_heads, ceil(rows/2)), block=256, TILE_KV=32 (8.25 KiB SMEM).
extern "C" __global__ void __launch_bounds__(256)
tf_lfm3_full_prefill_i8_sm72(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ kc,
    const uint8_t* __restrict__ vc,
    __nv_bfloat16* __restrict__ out,
    int p0, int rows, float scale,
    const int* __restrict__ pt, long long ps_bytes
) {
    constexpr int TILE_KV = 32;
    const int kh = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q_local = warp >> 2;
    const int head = kh * 4 + (warp & 3);
    const int q_row = static_cast<int>(blockIdx.y) * 2 + q_local;

    __shared__ int8_t sm_k[TILE_KV][128];
    __shared__ int8_t sm_v[TILE_KV][128];
    __shared__ float sm_ks[TILE_KV];
    __shared__ float sm_vs[TILE_KV];

    float qf[4] = {0.f, 0.f, 0.f, 0.f};
    if (q_row < rows) {
        const int64_t qi = (static_cast<int64_t>(q_row) * 16 + head) * 128 + lane * 4;
        tf_lfm3_attn::load_bf4(q + qi, qf);
    }

    float m = -INFINITY;
    float l = 0.0f;
    float of[4] = {0.f, 0.f, 0.f, 0.f};

    const int block_last_row = min(rows - 1, static_cast<int>(blockIdx.y) * 2 + 1);
    const int max_key = p0 + block_last_row + 1;
    const int q_pos = p0 + q_row;

    for (int kb = 0; kb < max_key; kb += TILE_KV) {
        const int r = tid >> 3;
        const int c16 = (tid & 7) << 4;
        const int gkey = kb + r;
        int4 kv_v = make_int4(0, 0, 0, 0);
        int4 vv_v = make_int4(0, 0, 0, 0);
        if (gkey < max_key) {
            const int64_t row_off = tf_lfm3_kv_i8::key_byte_at(pt, ps_bytes, gkey);
            kv_v = __ldg(reinterpret_cast<const int4*>(kc + row_off + kh * 128 + c16));
            vv_v = __ldg(reinterpret_cast<const int4*>(vc + row_off + kh * 128 + c16));
            if (c16 == 0) {
                sm_ks[r] = __ldg(reinterpret_cast<const float*>(kc + row_off + 512) + kh);
                sm_vs[r] = __ldg(reinterpret_cast<const float*>(vc + row_off + 512) + kh);
            }
        } else if (c16 == 0) {
            sm_ks[r] = 0.0f;
            sm_vs[r] = 0.0f;
        }
        *reinterpret_cast<int4*>(&sm_k[r][c16]) = kv_v;
        *reinterpret_cast<int4*>(&sm_v[r][c16]) = vv_v;
        __syncthreads();

        if (q_row < rows) {
            const int r_end = min(TILE_KV, q_pos - kb + 1);
            for (int ri = 0; ri < r_end; ++ri) {
                float kf[4], vf[4];
                tf_lfm3_kv_i8::unpack_i8x4(*reinterpret_cast<const int32_t*>(&sm_k[ri][lane * 4]), kf);
                tf_lfm3_kv_i8::unpack_i8x4(*reinterpret_cast<const int32_t*>(&sm_v[ri][lane * 4]), vf);
                float dot = __fmul_rn(qf[0], kf[0]);
                dot = __fmaf_rn(qf[1], kf[1], dot);
                dot = __fmaf_rn(qf[2], kf[2], dot);
                dot = __fmaf_rn(qf[3], kf[3], dot);
                dot = tf_glue::warp_sum(dot) * (scale * sm_ks[ri]);
                const float next = fmaxf(m, dot);
                const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - next);
                const float prob = __expf(dot - next);
                l = l * alpha + prob;
                const float pv_s = prob * sm_vs[ri];
#pragma unroll
                for (int j = 0; j < 4; ++j) of[j] = __fmaf_rn(of[j], alpha, pv_s * vf[j]);
                m = next;
            }
        }
        __syncthreads();
    }

    if (q_row < rows) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        const int64_t oi = (static_cast<int64_t>(q_row) * 16 + head) * 128 + lane * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) out[oi + j] = __float2bfloat16_rn(of[j] * inv_l);
    }
}

namespace tf_lfm3_wmma {

using namespace nvcuda;

__device__ __forceinline__ __half2 bf2_to_h2(uint32_t u) {
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&u);
    const float2 f = __bfloat1622float2(b);
    return __floats2half2_rn(f.x, f.y);
}

__device__ __forceinline__ uint4 bf8_to_h8(uint4 u) {
    const __half2 h0 = bf2_to_h2(u.x);
    const __half2 h1 = bf2_to_h2(u.y);
    const __half2 h2 = bf2_to_h2(u.z);
    const __half2 h3 = bf2_to_h2(u.w);
    return make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                      *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
}

__device__ __forceinline__ uint4 i8x8_to_h8(uint2 u) {
    const int8_t b0 = static_cast<int8_t>(u.x & 0xff);
    const int8_t b1 = static_cast<int8_t>((u.x >> 8) & 0xff);
    const int8_t b2 = static_cast<int8_t>((u.x >> 16) & 0xff);
    const int8_t b3 = static_cast<int8_t>((u.x >> 24) & 0xff);
    const int8_t b4 = static_cast<int8_t>(u.y & 0xff);
    const int8_t b5 = static_cast<int8_t>((u.y >> 8) & 0xff);
    const int8_t b6 = static_cast<int8_t>((u.y >> 16) & 0xff);
    const int8_t b7 = static_cast<int8_t>((u.y >> 24) & 0xff);
    const __half2 h0 = __halves2half2(__int2half_rn(b0), __int2half_rn(b1));
    const __half2 h1 = __halves2half2(__int2half_rn(b2), __int2half_rn(b3));
    const __half2 h2 = __halves2half2(__int2half_rn(b4), __int2half_rn(b5));
    const __half2 h3 = __halves2half2(__int2half_rn(b6), __int2half_rn(b7));
    return make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                      *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
}

__device__ __forceinline__ uint4 i8x8_to_h8_scaled(uint2 u, float vs) {
    const float b0 = static_cast<float>(static_cast<int8_t>(u.x & 0xff)) * vs;
    const float b1 = static_cast<float>(static_cast<int8_t>((u.x >> 8) & 0xff)) * vs;
    const float b2 = static_cast<float>(static_cast<int8_t>((u.x >> 16) & 0xff)) * vs;
    const float b3 = static_cast<float>(static_cast<int8_t>((u.x >> 24) & 0xff)) * vs;
    const float b4 = static_cast<float>(static_cast<int8_t>(u.y & 0xff)) * vs;
    const float b5 = static_cast<float>(static_cast<int8_t>((u.y >> 8) & 0xff)) * vs;
    const float b6 = static_cast<float>(static_cast<int8_t>((u.y >> 16) & 0xff)) * vs;
    const float b7 = static_cast<float>(static_cast<int8_t>((u.y >> 24) & 0xff)) * vs;
    const __half2 h0 = __floats2half2_rn(b0, b1);
    const __half2 h1 = __floats2half2_rn(b2, b3);
    const __half2 h2 = __floats2half2_rn(b4, b5);
    const __half2 h3 = __floats2half2_rn(b6, b7);
    return make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                      *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
}

template <bool KV_I8>
__device__ __forceinline__ void full_prefill_wmma_impl(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ kc_raw,
    const void* __restrict__ vc_raw,
    __nv_bfloat16* __restrict__ out,
    int p0, int rows, float scale,
    const int* __restrict__ pt, long long ps
) {
    constexpr int BM = 16;
    constexpr int BN = 32;
    constexpr int LD = 136;

    const int kh = static_cast<int>(blockIdx.x);
    const int q0 = static_cast<int>(blockIdx.y) * BM;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int head = kh * 4 + warp;

    __shared__ __align__(16) __half sm_q[4][BM][LD];
    __shared__ __align__(16) __half sm_k[BN][LD];
    __shared__ __align__(16) __half sm_v[BN][LD];
    __shared__ __align__(16) union {
        float s[BM][BN];
        struct {
            __half p[BM][BN];
            float tmp[BM][16];
        } pv;
    } sm_sp[4];
    __shared__ float sm_ks[BN];
    __shared__ float sm_m[4][BM];
    __shared__ float sm_l[4][BM];
    __shared__ float sm_alpha[4][BM];

#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int idx = tid + u * 128;
        const int g = idx >> 8;
        const int qr = (idx >> 4) & 15;
        const int c8 = (idx & 15) << 3;
        uint4 qv = make_uint4(0, 0, 0, 0);
        if (q0 + qr < rows) {
            const int64_t qi = (static_cast<int64_t>(q0 + qr) * 16 + kh * 4 + g) * 128 + c8;
            qv = __ldg(reinterpret_cast<const uint4*>(q + qi));
        }
        *reinterpret_cast<uint4*>(&sm_q[g][qr][c8]) = bf8_to_h8(qv);
    }
    if (lane < BM) {
        sm_m[warp][lane] = -INFINITY;
        sm_l[warp][lane] = 0.0f;
        sm_alpha[warp][lane] = 1.0f;
    }
    __syncthreads();

    float o_acc[8][8];
#pragma unroll
    for (int d0 = 0; d0 < 8; ++d0) {
#pragma unroll
        for (int k = 0; k < 8; ++k) o_acc[d0][k] = 0.0f;
    }

    const int block_last_row = min(rows - 1, q0 + BM - 1);
    const int max_key = p0 + block_last_row + 1;

    for (int kb = 0; kb < max_key; kb += BN) {
        if constexpr (KV_I8) {
            const uint8_t* kc_i8 = reinterpret_cast<const uint8_t*>(kc_raw);
            const uint8_t* vc_i8 = reinterpret_cast<const uint8_t*>(vc_raw);
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int idx = tid + u * 128;
                const int r = idx >> 3;
                const int c16 = (idx & 7) << 4;
                const int gkey = kb + r;
                int4 kv_v = make_int4(0, 0, 0, 0);
                int4 vv_v = make_int4(0, 0, 0, 0);
                float vs = 0.0f;
                if (gkey < max_key) {
                    const int64_t row_off = tf_lfm3_kv_i8::key_byte_at(pt, ps, gkey);
                    kv_v = __ldg(reinterpret_cast<const int4*>(kc_i8 + row_off + kh * 128 + c16));
                    vv_v = __ldg(reinterpret_cast<const int4*>(vc_i8 + row_off + kh * 128 + c16));
                    vs = __ldg(reinterpret_cast<const float*>(vc_i8 + row_off + 512) + kh);
                    if (c16 == 0) {
                        sm_ks[r] = __ldg(reinterpret_cast<const float*>(kc_i8 + row_off + 512) + kh);
                    }
                } else if (c16 == 0) {
                    sm_ks[r] = 0.0f;
                }
                *reinterpret_cast<uint4*>(&sm_k[r][c16]) = i8x8_to_h8(make_uint2(static_cast<uint32_t>(kv_v.x), static_cast<uint32_t>(kv_v.y)));
                *reinterpret_cast<uint4*>(&sm_k[r][c16 + 8]) = i8x8_to_h8(make_uint2(static_cast<uint32_t>(kv_v.z), static_cast<uint32_t>(kv_v.w)));
                *reinterpret_cast<uint4*>(&sm_v[r][c16]) = i8x8_to_h8_scaled(make_uint2(static_cast<uint32_t>(vv_v.x), static_cast<uint32_t>(vv_v.y)), vs);
                *reinterpret_cast<uint4*>(&sm_v[r][c16 + 8]) = i8x8_to_h8_scaled(make_uint2(static_cast<uint32_t>(vv_v.z), static_cast<uint32_t>(vv_v.w)), vs);
            }
        } else {
            const __nv_bfloat16* kc = reinterpret_cast<const __nv_bfloat16*>(kc_raw);
            const __nv_bfloat16* vc = reinterpret_cast<const __nv_bfloat16*>(vc_raw);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int idx = tid + u * 128;
                const int r = idx >> 4;
                const int c8 = (idx & 15) << 3;
                const int gkey = kb + r;
                uint4 kv_v = make_uint4(0, 0, 0, 0);
                uint4 vv_v = make_uint4(0, 0, 0, 0);
                if (gkey < max_key) {
                    const int64_t off = tf_lfm3_attn::paged_kv_offset(pt, ps, gkey, kh) + c8;
                    kv_v = __ldg(reinterpret_cast<const uint4*>(kc + off));
                    vv_v = __ldg(reinterpret_cast<const uint4*>(vc + off));
                }
                *reinterpret_cast<uint4*>(&sm_k[r][c8]) = bf8_to_h8(kv_v);
                *reinterpret_cast<uint4*>(&sm_v[r][c8]) = bf8_to_h8(vv_v);
            }
        }
        __syncthreads();

        // Stage 1: Q[16, 128] @ K[32, 128]^T -> sm_sp[warp].s[16][32] via HMMA.884
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> fs[2];
        wmma::fill_fragment(fs[0], 0.0f);
        wmma::fill_fragment(fs[1], 0.0f);
#pragma unroll
        for (int dk = 0; dk < 128; dk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fq;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fk0, fk1;
            wmma::load_matrix_sync(fq, &sm_q[warp][0][dk], LD);
            wmma::load_matrix_sync(fk0, &sm_k[0][dk], LD);
            wmma::load_matrix_sync(fk1, &sm_k[16][dk], LD);
            wmma::mma_sync(fs[0], fq, fk0, fs[0]);
            wmma::mma_sync(fs[1], fq, fk1, fs[1]);
        }
        wmma::store_matrix_sync(&sm_sp[warp].s[0][0], fs[0], BN, wmma::mem_row_major);
        wmma::store_matrix_sync(&sm_sp[warp].s[0][16], fs[1], BN, wmma::mem_row_major);
        __syncwarp();

        // Stage 2: Causal online softmax per row over 32 keys (lane = key 0..31)
        const float ks_scale = KV_I8 ? (scale * sm_ks[lane]) : scale;
        __half p_reg[BM];
#pragma unroll
        for (int r = 0; r < BM; ++r) {
            const int gkey = kb + lane;
            const bool valid = (q0 + r < rows) && (gkey < max_key) && (gkey <= p0 + q0 + r);
            const float s_val = valid ? (sm_sp[warp].s[r][lane] * ks_scale) : -INFINITY;
            const float tile_m = tf_common::warp_max(s_val);
            const float m_prev = sm_m[warp][r];
            const float m_next = (tile_m > m_prev) ? tile_m : m_prev;
            const float alpha = (m_prev == -INFINITY) ? 0.0f : __expf(m_prev - m_next);
            const float prob = (s_val == -INFINITY) ? 0.0f : __expf(s_val - m_next);
            const float p_sum = tf_glue::warp_sum(prob);
            if (lane == 0) {
                sm_m[warp][r] = m_next;
                sm_l[warp][r] = sm_l[warp][r] * alpha + p_sum;
                sm_alpha[warp][r] = alpha;
            }
            p_reg[r] = __float2half_rn(prob);
        }
        __syncwarp();
#pragma unroll
        for (int r = 0; r < BM; ++r) sm_sp[warp].pv.p[r][lane] = p_reg[r];
        __syncwarp();

        // Stage 3: P[16, 32] @ V[32, 128] -> sm_sp[warp].pv.tmp[16][16] per 16-col head-dim slice
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fp0, fp1;
        wmma::load_matrix_sync(fp0, &sm_sp[warp].pv.p[0][0], BN);
        wmma::load_matrix_sync(fp1, &sm_sp[warp].pv.p[0][16], BN);
#pragma unroll
        for (int d0 = 0; d0 < 8; ++d0) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> fo;
            wmma::fill_fragment(fo, 0.0f);
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fv0, fv1;
            wmma::load_matrix_sync(fv0, &sm_v[0][d0 * 16], LD);
            wmma::load_matrix_sync(fv1, &sm_v[16][d0 * 16], LD);
            wmma::mma_sync(fo, fp0, fv0, fo);
            wmma::mma_sync(fo, fp1, fv1, fo);
            wmma::store_matrix_sync(&sm_sp[warp].pv.tmp[0][0], fo, 16, wmma::mem_row_major);
            __syncwarp();
            const int c = lane & 15;
            const int r0 = lane >> 4;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int r = k * 2 + r0;
                o_acc[d0][k] = __fmaf_rn(o_acc[d0][k], sm_alpha[warp][r], sm_sp[warp].pv.tmp[r][c]);
            }
            __syncwarp();
        }
        __syncthreads();
    }

    const int c = lane & 15;
    const int r0 = lane >> 4;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int r = k * 2 + r0;
        if (q0 + r < rows) {
            const float inv_l = (sm_l[warp][r] > 0.0f) ? (1.0f / sm_l[warp][r]) : 0.0f;
            const int64_t row_base = (static_cast<int64_t>(q0 + r) * 16 + head) * 128 + c;
#pragma unroll
            for (int d0 = 0; d0 < 8; ++d0) {
                out[row_base + d0 * 16] = __float2bfloat16_rn(o_acc[d0][k] * inv_l);
            }
        }
    }
}

}  // namespace tf_lfm3_wmma

// WMMA (HMMA.884) paged BF16 full-attention prefill: grid=(4 kv_heads, ceil(rows/16), 1), block=128.
extern "C" __global__ void __launch_bounds__(128)
tf_lfm3_full_prefill_wmma_sm72(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ kc,
    const __nv_bfloat16* __restrict__ vc,
    __nv_bfloat16* __restrict__ out,
    int p0, int rows, float scale,
    const int* __restrict__ pt, long long ps
) {
    tf_lfm3_wmma::full_prefill_wmma_impl<false>(q, kc, vc, out, p0, rows, scale, pt, ps);
}

// WMMA (HMMA.884) paged INT8 KV full-attention prefill: grid=(4 kv_heads, ceil(rows/16), 1), block=128.
extern "C" __global__ void __launch_bounds__(128)
tf_lfm3_full_prefill_i8_wmma_sm72(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ kc,
    const uint8_t* __restrict__ vc,
    __nv_bfloat16* __restrict__ out,
    int p0, int rows, float scale,
    const int* __restrict__ pt, long long ps_bytes
) {
    tf_lfm3_wmma::full_prefill_wmma_impl<true>(q, kc, vc, out, p0, rows, scale, pt, ps_bytes);
}

// Paged INT8 full-attention decode split-K chunk kernel: grid=(rows, 4 kv_heads, n_splits), block=128 (4 warps = 4 Q heads of kh).
// When n_splits == 1 and out != nullptr, writes directly to out and skips merge.
extern "C" __global__ void __launch_bounds__(128)
tf_lfm3_full_decode_i8_chunk(
    const AttnSegs sg,
    const __nv_bfloat16* __restrict__ q,
    float* __restrict__ po,
    float* __restrict__ pm,
    float* __restrict__ pl,
    __nv_bfloat16* __restrict__ out,
    int n_splits, float scale
) {
    constexpr int TILE_KV = 32;
    const int r = static_cast<int>(blockIdx.x);
    const int kh = static_cast<int>(blockIdx.y);
    const int sp = static_cast<int>(blockIdx.z);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int head = kh * 4 + warp;

    const int seg = seg_of(sg, r);
    const int* pt = sg.PT[seg];
    const uint8_t* kc = reinterpret_cast<const uint8_t*>(sg.KC[seg]);
    const uint8_t* vc = reinterpret_cast<const uint8_t*>(sg.VC[seg]);
    const int limit = sg.META[seg][0] + (r - sg.ROW0[seg]) + 1;
    const int total_tiles = (limit + (TILE_KV - 1)) >> 5;

    __shared__ int8_t sm_k[TILE_KV][128];
    __shared__ int8_t sm_v[TILE_KV][128];
    __shared__ float sm_ks[TILE_KV];
    __shared__ float sm_vs[TILE_KV];

    float m = -INFINITY;
    float l = 0.0f;
    float of[4] = {0.f, 0.f, 0.f, 0.f};

    if (sp < total_tiles) {
        float qf[4];
        const int64_t qi = (static_cast<int64_t>(r) * 16 + head) * 128 + lane * 4;
        tf_lfm3_attn::load_bf4(q + qi, qf);

        for (int t_idx = sp; t_idx < total_tiles; t_idx += n_splits) {
            const int kb = t_idx << 5;
            const int pg = kb >> 9;
            const int pg_off = kb & 511;
            const int64_t pg_base = pt ? static_cast<int64_t>(pt[pg]) * sg.PS : static_cast<int64_t>(pg) * 512LL * tf_lfm3_kv_i8::ROW_BYTES;

#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int idx = tid + u * 128;
                const int kr = idx >> 3;
                const int c16 = (idx & 7) << 4;
                const int gkey = kb + kr;
                int4 kv_v = make_int4(0, 0, 0, 0);
                int4 vv_v = make_int4(0, 0, 0, 0);
                if (gkey < limit) {
                    const int64_t row_off = pg_base + static_cast<int64_t>(pg_off + kr) * tf_lfm3_kv_i8::ROW_BYTES;
                    kv_v = __ldg(reinterpret_cast<const int4*>(kc + row_off + kh * 128 + c16));
                    vv_v = __ldg(reinterpret_cast<const int4*>(vc + row_off + kh * 128 + c16));
                    if (c16 == 0) {
                        sm_ks[kr] = __ldg(reinterpret_cast<const float*>(kc + row_off + 512) + kh);
                        sm_vs[kr] = __ldg(reinterpret_cast<const float*>(vc + row_off + 512) + kh);
                    }
                } else if (c16 == 0) {
                    sm_ks[kr] = 0.0f;
                    sm_vs[kr] = 0.0f;
                }
                *reinterpret_cast<int4*>(&sm_k[kr][c16]) = kv_v;
                *reinterpret_cast<int4*>(&sm_v[kr][c16]) = vv_v;
            }
            __syncthreads();

            const int r_end = min(TILE_KV, limit - kb);
            for (int ri = 0; ri < r_end; ++ri) {
                float kf[4], vf[4];
                tf_lfm3_kv_i8::unpack_i8x4(*reinterpret_cast<const int32_t*>(&sm_k[ri][lane * 4]), kf);
                tf_lfm3_kv_i8::unpack_i8x4(*reinterpret_cast<const int32_t*>(&sm_v[ri][lane * 4]), vf);
                float dot = __fmul_rn(qf[0], kf[0]);
                dot = __fmaf_rn(qf[1], kf[1], dot);
                dot = __fmaf_rn(qf[2], kf[2], dot);
                dot = __fmaf_rn(qf[3], kf[3], dot);
                dot = tf_glue::warp_sum(dot) * (scale * sm_ks[ri]);
                const float next = fmaxf(m, dot);
                const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - next);
                const float prob = __expf(dot - next);
                l = l * alpha + prob;
                const float pv_s = prob * sm_vs[ri];
#pragma unroll
                for (int j = 0; j < 4; ++j) of[j] = __fmaf_rn(of[j], alpha, pv_s * vf[j]);
                m = next;
            }
            __syncthreads();
        }
    }

    if (n_splits == 1 && out != nullptr) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        const int64_t oi = (static_cast<int64_t>(r) * 16 + head) * 128 + lane * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) out[oi + j] = __float2bfloat16_rn(of[j] * inv_l);
        return;
    }

    const int64_t midx = (static_cast<int64_t>(r) * n_splits + sp) * 16 + head;
    if (lane == 0) {
        pm[midx] = m;
        pl[midx] = l;
    }
    const int64_t o_base = midx * 128 + lane * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) po[o_base + j] = of[j];
}

// Merge INT8 decode split-K partials: grid=(rows, 16 query_heads, 1), block=128 (1 thread per head dim).
extern "C" __global__ void __launch_bounds__(128)
tf_lfm3_full_decode_i8_merge(
    const float* __restrict__ po,
    const float* __restrict__ pm,
    const float* __restrict__ pl,
    __nv_bfloat16* __restrict__ out,
    int n_splits
) {
    const int r = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int d = threadIdx.x;

    float m = -INFINITY;
    float l = 0.0f;
    float of = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const int64_t midx = (static_cast<int64_t>(r) * n_splits + sp) * 16 + head;
        const float mp = pm[midx];
        if (mp == -INFINITY) continue;
        const float lp = pl[midx];
        const float vp = po[midx * 128 + d];
        const float next = fmaxf(m, mp);
        const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - next);
        const float beta = __expf(mp - next);
        l = l * alpha + lp * beta;
        of = __fmaf_rn(of, alpha, vp * beta);
        m = next;
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    out[(static_cast<int64_t>(r) * 16 + head) * 128 + d] = __float2bfloat16_rn(of * inv_l);
}

// GQA-shared sliding-window causal prefill: grid=(4 kv_heads, ceil(rows/2)), block=256, TILE_KV=32 (16 KiB SMEM).
extern "C" __global__ void __launch_bounds__(256)
tf_lfm3_sliding_prefill_sm72(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kc,
                             const __nv_bfloat16* __restrict__ vc, __nv_bfloat16* __restrict__ out,
                             int p0, int rows, int win, int ring, float scale) {
    constexpr int TILE_KV = 32;
    const int kh = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q_local = warp >> 2;
    const int head = kh * 4 + (warp & 3);
    const int q_row = static_cast<int>(blockIdx.y) * 2 + q_local;

    __shared__ __nv_bfloat16 sm_k[TILE_KV][128];
    __shared__ __nv_bfloat16 sm_v[TILE_KV][128];

    float qf[4] = {0.f, 0.f, 0.f, 0.f};
    if (q_row < rows) {
        const int64_t qi = (static_cast<int64_t>(q_row) * 16 + head) * 128 + lane * 4;
        tf_lfm3_attn::load_bf4(q + qi, qf);
    }

    float m = -INFINITY;
    float l = 0.0f;
    float of[4] = {0.f, 0.f, 0.f, 0.f};

    const int block_first_pos = p0 + static_cast<int>(blockIdx.y) * 2;
    const int block_last_row = min(rows - 1, static_cast<int>(blockIdx.y) * 2 + 1);
    const int kb_start = max(0, block_first_pos - win + 1);
    const int max_key = p0 + block_last_row + 1;
    const int q_pos = p0 + q_row;
    const int q_lo = max(0, q_pos - win + 1);

    for (int kb = kb_start; kb < max_key; kb += TILE_KV) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = tid + u * 256;
            const int r = idx >> 4;
            const int c8 = (idx & 15) << 3;
            const int gkey = kb + r;
            uint4 kv_v = make_uint4(0, 0, 0, 0);
            uint4 vv_v = make_uint4(0, 0, 0, 0);
            if (gkey < max_key) {
                const int64_t off = (static_cast<int64_t>(gkey % ring) * 4 + kh) * 128 + c8;
                kv_v = __ldg(reinterpret_cast<const uint4*>(kc + off));
                vv_v = __ldg(reinterpret_cast<const uint4*>(vc + off));
            }
            *reinterpret_cast<uint4*>(&sm_k[r][c8]) = kv_v;
            *reinterpret_cast<uint4*>(&sm_v[r][c8]) = vv_v;
        }
        __syncthreads();

        if (q_row < rows) {
            const int r_end = min(TILE_KV, q_pos - kb + 1);
            for (int r = 0; r < r_end; ++r) {
                if (kb + r < q_lo) continue;
                float kf[4], vf[4];
                tf_lfm3_attn::load_bf4(&sm_k[r][lane * 4], kf);
                tf_lfm3_attn::load_bf4(&sm_v[r][lane * 4], vf);
                float dot = __fmul_rn(qf[0], kf[0]);
                dot = __fmaf_rn(qf[1], kf[1], dot);
                dot = __fmaf_rn(qf[2], kf[2], dot);
                dot = __fmaf_rn(qf[3], kf[3], dot);
                dot = tf_glue::warp_sum(dot) * scale;
                const float next = fmaxf(m, dot);
                const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - next);
                const float prob = __expf(dot - next);
                l = l * alpha + prob;
#pragma unroll
                for (int j = 0; j < 4; ++j) of[j] = of[j] * alpha + prob * vf[j];
                m = next;
            }
        }
        __syncthreads();
    }

    if (q_row < rows) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        const int64_t oi = (static_cast<int64_t>(q_row) * 16 + head) * 128 + lane * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) out[oi + j] = __float2bfloat16_rn(of[j] * inv_l);
    }
}

// GQA-shared sliding-window decode: grid=(rows, 4 kv_heads), block=128 (4 warps = all 4 Q heads of kh), TILE_KV=32.
extern "C" __global__ void __launch_bounds__(128)
tf_lfm3_sliding_decode_sm72(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kc,
                            const __nv_bfloat16* __restrict__ vc, __nv_bfloat16* __restrict__ out,
                            const int* __restrict__ pos_arr, const int* __restrict__ slot_arr,
                            int win, int ring, float scale) {
    constexpr int TILE_KV = 32;
    const int row = static_cast<int>(blockIdx.x);
    const int kh = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int head = kh * 4 + warp;

    const int p = pos_arr[row];
    const int64_t base = (slot_arr ? static_cast<int64_t>(slot_arr[row]) : 0) * ring;
    const int k_lo = (win > 0 && p >= win) ? (p - win + 1) : 0;

    __shared__ __nv_bfloat16 sm_k[TILE_KV][128];
    __shared__ __nv_bfloat16 sm_v[TILE_KV][128];

    float qf[4];
    const int64_t qi = (static_cast<int64_t>(row) * 16 + head) * 128 + lane * 4;
    tf_lfm3_attn::load_bf4(q + qi, qf);

    float m = -INFINITY;
    float l = 0.0f;
    float of[4] = {0.f, 0.f, 0.f, 0.f};

    for (int kb = k_lo; kb <= p; kb += TILE_KV) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx = tid + u * 128;
            const int r = idx >> 4;
            const int c8 = (idx & 15) << 3;
            const int gkey = kb + r;
            uint4 kv_v = make_uint4(0, 0, 0, 0);
            uint4 vv_v = make_uint4(0, 0, 0, 0);
            if (gkey <= p) {
                const int64_t off = ((base + (gkey % ring)) * 4 + kh) * 128 + c8;
                kv_v = __ldg(reinterpret_cast<const uint4*>(kc + off));
                vv_v = __ldg(reinterpret_cast<const uint4*>(vc + off));
            }
            *reinterpret_cast<uint4*>(&sm_k[r][c8]) = kv_v;
            *reinterpret_cast<uint4*>(&sm_v[r][c8]) = vv_v;
        }
        __syncthreads();

        const int r_end = min(TILE_KV, p - kb + 1);
        for (int r = 0; r < r_end; ++r) {
            float kf[4], vf[4];
            tf_lfm3_attn::load_bf4(&sm_k[r][lane * 4], kf);
            tf_lfm3_attn::load_bf4(&sm_v[r][lane * 4], vf);
            float dot = __fmul_rn(qf[0], kf[0]);
            dot = __fmaf_rn(qf[1], kf[1], dot);
            dot = __fmaf_rn(qf[2], kf[2], dot);
            dot = __fmaf_rn(qf[3], kf[3], dot);
            dot = tf_glue::warp_sum(dot) * scale;
            const float next = fmaxf(m, dot);
            const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - next);
            const float prob = __expf(dot - next);
            l = l * alpha + prob;
#pragma unroll
            for (int j = 0; j < 4; ++j) of[j] = of[j] * alpha + prob * vf[j];
            m = next;
        }
        __syncthreads();
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) out[qi + j] = __float2bfloat16_rn(of[j] * inv_l);
}

// ============================================================================
// LFM3 DSpark Drafter Kernels (H=16, HK=4, D=128, markov_rank=256, vocab=32k)
// ============================================================================

// Write absorbed normed+roped K and V [rows, 2 * 512] into committed sliding ring or linear cache.
extern "C" __global__ void __launch_bounds__(64)
tf_lfm3_dspark_kv_write(
    const __nv_bfloat16* __restrict__ kv_in,
    __nv_bfloat16* __restrict__ kc,
    __nv_bfloat16* __restrict__ vc,
    int start_pos, int rows, int ring_len
) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int p = start_pos + r;
    const int dst_pos = (ring_len > 0) ? (p % ring_len) : p;
    const int64_t src_k = static_cast<int64_t>(r) * 1024 + tid * 8;
    const int64_t dst_off = static_cast<int64_t>(dst_pos) * 512 + tid * 8;
    *reinterpret_cast<uint4*>(kc + dst_off) = __ldg(reinterpret_cast<const uint4*>(kv_in + src_k));
    *reinterpret_cast<uint4*>(vc + dst_off) = __ldg(reinterpret_cast<const uint4*>(kv_in + src_k + 512));
}

// GQA-shared DSpark block attention over committed base context [k_lo, anchor_pos) + own block [0, blk_end).
// grid=(4 kv_heads, block_size), block=128 (4 warps = all 4 Q heads of kh), TILE_KV=32.
extern "C" __global__ void __launch_bounds__(128)
tf_lfm3_dspark_attn_sm72(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ kc_base,
    const __nv_bfloat16* __restrict__ vc_base,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    __nv_bfloat16* __restrict__ out,
    int blk_kv_stride,
    int anchor_pos, int block_size, int win, int ring_len, int is_causal, float scale
) {
    constexpr int TILE_KV = 32;
    const int kh = static_cast<int>(blockIdx.x);
    const int q_row = static_cast<int>(blockIdx.y);
    if (q_row >= block_size) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int head = kh * 4 + warp;

    __shared__ __nv_bfloat16 sm_k[TILE_KV][128];
    __shared__ __nv_bfloat16 sm_v[TILE_KV][128];

    float qf[4];
    const int64_t qi = (static_cast<int64_t>(q_row) * 16 + head) * 128 + lane * 4;
    tf_lfm3_attn::load_bf4(q + qi, qf);

    float m = -INFINITY;
    float l = 0.0f;
    float of[4] = {0.f, 0.f, 0.f, 0.f};

    const int q_pos = anchor_pos + q_row;
    const int k_lo = (win > 0 && q_pos >= win) ? (q_pos - win + 1) : 0;

    for (int kb = k_lo; kb < anchor_pos; kb += TILE_KV) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx = tid + u * 128;
            const int r = idx >> 4;
            const int c8 = (idx & 15) << 3;
            const int gkey = kb + r;
            uint4 kv_v = make_uint4(0, 0, 0, 0);
            uint4 vv_v = make_uint4(0, 0, 0, 0);
            if (gkey < anchor_pos) {
                const int k_slot = (ring_len > 0) ? (gkey % ring_len) : gkey;
                const int64_t off = (static_cast<int64_t>(k_slot) * 4 + kh) * 128 + c8;
                kv_v = __ldg(reinterpret_cast<const uint4*>(kc_base + off));
                vv_v = __ldg(reinterpret_cast<const uint4*>(vc_base + off));
            }
            *reinterpret_cast<uint4*>(&sm_k[r][c8]) = kv_v;
            *reinterpret_cast<uint4*>(&sm_v[r][c8]) = vv_v;
        }
        __syncthreads();

        const int r_end = min(TILE_KV, anchor_pos - kb);
        for (int r = 0; r < r_end; ++r) {
            float kf[4], vf[4];
            tf_lfm3_attn::load_bf4(&sm_k[r][lane * 4], kf);
            tf_lfm3_attn::load_bf4(&sm_v[r][lane * 4], vf);
            float dot = __fmul_rn(qf[0], kf[0]);
            dot = __fmaf_rn(qf[1], kf[1], dot);
            dot = __fmaf_rn(qf[2], kf[2], dot);
            dot = __fmaf_rn(qf[3], kf[3], dot);
            dot = tf_glue::warp_sum(dot) * scale;
            const float next = fmaxf(m, dot);
            const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - next);
            const float prob = __expf(dot - next);
            l = l * alpha + prob;
#pragma unroll
            for (int j = 0; j < 4; ++j) of[j] = of[j] * alpha + prob * vf[j];
            m = next;
        }
        __syncthreads();
    }

    const int blk_end = is_causal ? (q_row + 1) : block_size;
    for (int jb = 0; jb < blk_end; jb += TILE_KV) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx = tid + u * 128;
            const int r = idx >> 4;
            const int c8 = (idx & 15) << 3;
            const int gj = jb + r;
            uint4 kv_v = make_uint4(0, 0, 0, 0);
            uint4 vv_v = make_uint4(0, 0, 0, 0);
            if (gj < blk_end) {
                const int64_t b_base = static_cast<int64_t>(gj) * blk_kv_stride + kh * 128 + c8;
                kv_v = __ldg(reinterpret_cast<const uint4*>(k_blk + b_base));
                vv_v = __ldg(reinterpret_cast<const uint4*>(v_blk + b_base));
            }
            *reinterpret_cast<uint4*>(&sm_k[r][c8]) = kv_v;
            *reinterpret_cast<uint4*>(&sm_v[r][c8]) = vv_v;
        }
        __syncthreads();

        const int r_end = min(TILE_KV, blk_end - jb);
        for (int r = 0; r < r_end; ++r) {
            float kf[4], vf[4];
            tf_lfm3_attn::load_bf4(&sm_k[r][lane * 4], kf);
            tf_lfm3_attn::load_bf4(&sm_v[r][lane * 4], vf);
            float dot = __fmul_rn(qf[0], kf[0]);
            dot = __fmaf_rn(qf[1], kf[1], dot);
            dot = __fmaf_rn(qf[2], kf[2], dot);
            dot = __fmaf_rn(qf[3], kf[3], dot);
            dot = tf_glue::warp_sum(dot) * scale;
            const float next = fmaxf(m, dot);
            const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - next);
            const float prob = __expf(dot - next);
            l = l * alpha + prob;
#pragma unroll
            for (int j = 0; j < 4; ++j) of[j] = of[j] * alpha + prob * vf[j];
            m = next;
        }
        __syncthreads();
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) out[qi + j] = __float2bfloat16_rn(of[j] * inv_l);
}

// Write absorbed DSpark Layer 3 KV [rows, 2 * 512] into linear INT8 cache (528 B/row): grid=(rows, 8, 1), block=32.
extern "C" __global__ void __launch_bounds__(32)
tf_lfm3_dspark_kv_write_i8(
    const __nv_bfloat16* __restrict__ kv_in,
    uint8_t* __restrict__ kc,
    uint8_t* __restrict__ vc,
    int start_pos, int rows
) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    const int g = static_cast<int>(blockIdx.y);
    const bool is_v = g >= 4;
    const int kh = g & 3;
    const int lane = threadIdx.x;
    const int64_t dst_row = static_cast<int64_t>(start_pos + r) * tf_lfm3_kv_i8::ROW_BYTES;
    uint8_t* dst = (is_v ? vc : kc) + dst_row;
    const __nv_bfloat16* src = kv_in + static_cast<int64_t>(r) * 1024 + (is_v ? 512 : 0) + kh * 128 + lane * 4;
    float xf[4];
    tf_lfm3_attn::load_bf4(src, xf);
    float amax = fmaxf(fmaxf(fabsf(xf[0]), fabsf(xf[1])), fmaxf(fabsf(xf[2]), fabsf(xf[3])));
    amax = tf_common::warp_max(amax);
    const float sc = (amax > 1e-30f) ? (amax / 127.0f) : 1.0f;
    const float inv_sc = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
    const uint32_t packed = tf_lfm3_i8::pack4_i8(
        tf_lfm3_i8::quant_sym_i8(xf[0], inv_sc),
        tf_lfm3_i8::quant_sym_i8(xf[1], inv_sc),
        tf_lfm3_i8::quant_sym_i8(xf[2], inv_sc),
        tf_lfm3_i8::quant_sym_i8(xf[3], inv_sc));
    reinterpret_cast<uint32_t*>(dst + kh * 128)[lane] = packed;
    if (lane == 0) reinterpret_cast<float*>(dst + 512)[kh] = sc;
}

template <bool KV_I8>
__device__ __forceinline__ void dspark_attn_batched_impl(
    const __nv_bfloat16* __restrict__ q,
    const uint64_t* __restrict__ kc_ptrs,
    const uint64_t* __restrict__ vc_ptrs,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    __nv_bfloat16* __restrict__ out,
    const int* __restrict__ anchor_pos_arr,
    const int* __restrict__ start_pos_arr,
    int blk_kv_stride,
    int block_size, int win, int ring_len, int is_causal, float scale
) {
    constexpr int TILE_KV = 32;
    const int kh = static_cast<int>(blockIdx.x);
    const int q_row = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    if (q_row >= block_size) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int head = kh * 4 + warp;

    const int row_global = b * block_size + q_row;
    const int anchor_pos = anchor_pos_arr[b];
    const int base_start = start_pos_arr ? start_pos_arr[b] : 0;
    const uint64_t kc_raw = kc_ptrs[b];
    const uint64_t vc_raw = vc_ptrs[b];

    float qf[4];
    const int64_t qi = (static_cast<int64_t>(row_global) * 16 + head) * 128 + lane * 4;
    tf_lfm3_attn::load_bf4(q + qi, qf);

    float m = -INFINITY;
    float l = 0.0f;
    float of[4] = {0.f, 0.f, 0.f, 0.f};

    const int q_pos = anchor_pos + q_row;
    const int raw_lo = (win > 0 && q_pos >= win) ? (q_pos - win + 1) : 0;
    const int k_lo = (raw_lo > base_start) ? raw_lo : base_start;

    if constexpr (KV_I8) {
        __shared__ int8_t sm_k[TILE_KV][128];
        __shared__ int8_t sm_v[TILE_KV][128];
        __shared__ float sm_ks[TILE_KV];
        __shared__ float sm_vs[TILE_KV];
        const uint8_t* kc_i8 = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(kc_raw));
        const uint8_t* vc_i8 = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(vc_raw));

        for (int kb = k_lo; kb < anchor_pos; kb += TILE_KV) {
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int idx = tid + u * 128;
                const int r = idx >> 3;
                const int c16 = (idx & 7) << 4;
                const int gkey = kb + r;
                int4 kv_v = make_int4(0, 0, 0, 0);
                int4 vv_v = make_int4(0, 0, 0, 0);
                if (gkey < anchor_pos) {
                    const int64_t row_off = static_cast<int64_t>(gkey) * tf_lfm3_kv_i8::ROW_BYTES;
                    kv_v = __ldg(reinterpret_cast<const int4*>(kc_i8 + row_off + kh * 128 + c16));
                    vv_v = __ldg(reinterpret_cast<const int4*>(vc_i8 + row_off + kh * 128 + c16));
                    if (c16 == 0) {
                        sm_ks[r] = __ldg(reinterpret_cast<const float*>(kc_i8 + row_off + 512) + kh);
                        sm_vs[r] = __ldg(reinterpret_cast<const float*>(vc_i8 + row_off + 512) + kh);
                    }
                } else if (c16 == 0) {
                    sm_ks[r] = 0.0f;
                    sm_vs[r] = 0.0f;
                }
                *reinterpret_cast<int4*>(&sm_k[r][c16]) = kv_v;
                *reinterpret_cast<int4*>(&sm_v[r][c16]) = vv_v;
            }
            __syncthreads();

            const int r_end = min(TILE_KV, anchor_pos - kb);
            for (int r = 0; r < r_end; ++r) {
                float kf[4], vf[4];
                tf_lfm3_kv_i8::unpack_i8x4(*reinterpret_cast<const int32_t*>(&sm_k[r][lane * 4]), kf);
                tf_lfm3_kv_i8::unpack_i8x4(*reinterpret_cast<const int32_t*>(&sm_v[r][lane * 4]), vf);
                float dot = __fmul_rn(qf[0], kf[0]);
                dot = __fmaf_rn(qf[1], kf[1], dot);
                dot = __fmaf_rn(qf[2], kf[2], dot);
                dot = __fmaf_rn(qf[3], kf[3], dot);
                dot = tf_glue::warp_sum(dot) * (scale * sm_ks[r]);
                const float next = fmaxf(m, dot);
                const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - next);
                const float prob = __expf(dot - next);
                l = l * alpha + prob;
                const float pv_s = prob * sm_vs[r];
#pragma unroll
                for (int j = 0; j < 4; ++j) of[j] = __fmaf_rn(of[j], alpha, pv_s * vf[j]);
                m = next;
            }
            __syncthreads();
        }
    } else {
        __shared__ __nv_bfloat16 sm_k[TILE_KV][128];
        __shared__ __nv_bfloat16 sm_v[TILE_KV][128];
        const __nv_bfloat16* kc_base = reinterpret_cast<const __nv_bfloat16*>(static_cast<uintptr_t>(kc_raw));
        const __nv_bfloat16* vc_base = reinterpret_cast<const __nv_bfloat16*>(static_cast<uintptr_t>(vc_raw));

        for (int kb = k_lo; kb < anchor_pos; kb += TILE_KV) {
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int idx = tid + u * 128;
                const int r = idx >> 4;
                const int c8 = (idx & 15) << 3;
                const int gkey = kb + r;
                uint4 kv_v = make_uint4(0, 0, 0, 0);
                uint4 vv_v = make_uint4(0, 0, 0, 0);
                if (gkey < anchor_pos) {
                    const int k_slot = (ring_len > 0) ? (gkey % ring_len) : gkey;
                    const int64_t off = (static_cast<int64_t>(k_slot) * 4 + kh) * 128 + c8;
                    kv_v = __ldg(reinterpret_cast<const uint4*>(kc_base + off));
                    vv_v = __ldg(reinterpret_cast<const uint4*>(vc_base + off));
                }
                *reinterpret_cast<uint4*>(&sm_k[r][c8]) = kv_v;
                *reinterpret_cast<uint4*>(&sm_v[r][c8]) = vv_v;
            }
            __syncthreads();

            const int r_end = min(TILE_KV, anchor_pos - kb);
            for (int r = 0; r < r_end; ++r) {
                float kf[4], vf[4];
                tf_lfm3_attn::load_bf4(&sm_k[r][lane * 4], kf);
                tf_lfm3_attn::load_bf4(&sm_v[r][lane * 4], vf);
                float dot = __fmul_rn(qf[0], kf[0]);
                dot = __fmaf_rn(qf[1], kf[1], dot);
                dot = __fmaf_rn(qf[2], kf[2], dot);
                dot = __fmaf_rn(qf[3], kf[3], dot);
                dot = tf_glue::warp_sum(dot) * scale;
                const float next = fmaxf(m, dot);
                const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - next);
                const float prob = __expf(dot - next);
                l = l * alpha + prob;
#pragma unroll
                for (int j = 0; j < 4; ++j) of[j] = of[j] * alpha + prob * vf[j];
                m = next;
            }
            __syncthreads();
        }
    }

    __shared__ __nv_bfloat16 sm_bk[TILE_KV][128];
    __shared__ __nv_bfloat16 sm_bv[TILE_KV][128];
    const int blk_end = is_causal ? (q_row + 1) : block_size;
    for (int jb = 0; jb < blk_end; jb += TILE_KV) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx = tid + u * 128;
            const int r = idx >> 4;
            const int c8 = (idx & 15) << 3;
            const int gj = jb + r;
            uint4 kv_v = make_uint4(0, 0, 0, 0);
            uint4 vv_v = make_uint4(0, 0, 0, 0);
            if (gj < blk_end) {
                const int64_t b_base = (static_cast<int64_t>(b) * block_size + gj) * blk_kv_stride + kh * 128 + c8;
                kv_v = __ldg(reinterpret_cast<const uint4*>(k_blk + b_base));
                vv_v = __ldg(reinterpret_cast<const uint4*>(v_blk + b_base));
            }
            *reinterpret_cast<uint4*>(&sm_bk[r][c8]) = kv_v;
            *reinterpret_cast<uint4*>(&sm_bv[r][c8]) = vv_v;
        }
        __syncthreads();

        const int r_end = min(TILE_KV, blk_end - jb);
        for (int r = 0; r < r_end; ++r) {
            float kf[4], vf[4];
            tf_lfm3_attn::load_bf4(&sm_bk[r][lane * 4], kf);
            tf_lfm3_attn::load_bf4(&sm_bv[r][lane * 4], vf);
            float dot = __fmul_rn(qf[0], kf[0]);
            dot = __fmaf_rn(qf[1], kf[1], dot);
            dot = __fmaf_rn(qf[2], kf[2], dot);
            dot = __fmaf_rn(qf[3], kf[3], dot);
            dot = tf_glue::warp_sum(dot) * scale;
            const float next = fmaxf(m, dot);
            const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - next);
            const float prob = __expf(dot - next);
            l = l * alpha + prob;
#pragma unroll
            for (int j = 0; j < 4; ++j) of[j] = of[j] * alpha + prob * vf[j];
            m = next;
        }
        __syncthreads();
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) out[qi + j] = __float2bfloat16_rn(of[j] * inv_l);
}

// Batched DSpark block attention over BF16 committed contexts: grid=(4 kv_heads, block_size, n_streams), block=128.
extern "C" __global__ void __launch_bounds__(128)
tf_lfm3_dspark_attn_batched_sm72(
    const __nv_bfloat16* __restrict__ q,
    const uint64_t* __restrict__ kc_ptrs,
    const uint64_t* __restrict__ vc_ptrs,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    __nv_bfloat16* __restrict__ out,
    const int* __restrict__ anchor_pos_arr,
    const int* __restrict__ start_pos_arr,
    int blk_kv_stride,
    int block_size, int win, int ring_len, int is_causal, float scale
) {
    dspark_attn_batched_impl<false>(q, kc_ptrs, vc_ptrs, k_blk, v_blk, out, anchor_pos_arr, start_pos_arr,
                                    blk_kv_stride, block_size, win, ring_len, is_causal, scale);
}

// Batched DSpark block attention over INT8 committed Layer 3 contexts: grid=(4 kv_heads, block_size, n_streams), block=128.
extern "C" __global__ void __launch_bounds__(128)
tf_lfm3_dspark_attn_batched_i8_sm72(
    const __nv_bfloat16* __restrict__ q,
    const uint64_t* __restrict__ kc_ptrs,
    const uint64_t* __restrict__ vc_ptrs,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    __nv_bfloat16* __restrict__ out,
    const int* __restrict__ anchor_pos_arr,
    const int* __restrict__ start_pos_arr,
    int blk_kv_stride,
    int block_size, int win, int ring_len, int is_causal, float scale
) {
    dspark_attn_batched_impl<true>(q, kc_ptrs, vc_ptrs, k_blk, v_blk, out, anchor_pos_arr, start_pos_arr,
                                   blk_kv_stride, block_size, win, ring_len, is_causal, scale);
}

// Stage 1 (W8A8 INT8 Markov bias + partial argmax): grid=(128, n_streams, 1), block=256.
extern "C" __global__ void __launch_bounds__(256)
tf_lfm3_dspark_markov_score_i8(
    const __nv_bfloat16* __restrict__ base_logits,
    const int8_t* __restrict__ w2_i8,
    const float* __restrict__ w2_scale,
    const __nv_bfloat16* __restrict__ w1_bf16,
    const int* __restrict__ walk_ids,
    int step, int vocab, int rank,
    float* __restrict__ part_val,
    int* __restrict__ part_id,
    int block_size, int walk_stride
) {
    const int tid = threadIdx.x;
    const int b = static_cast<int>(blockIdx.y);
    const int prev_tok = walk_ids[static_cast<int64_t>(b) * walk_stride + step];
    const __nv_bfloat16* prev_row = w1_bf16 + static_cast<int64_t>(prev_tok) * rank;

    __shared__ float s_red[8];
    __shared__ int8_t s_prev[256];
    const float pv = (tid < rank) ? tf_glue::bf(__ldg(prev_row + tid)) : 0.0f;
    const float amax = tf_common::block_max_tree(fabsf(pv), s_red, 8);
    const float p_scale = (amax > 1e-30f) ? (amax / 127.0f) : 1.0f;
    const float p_inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
    if (tid < rank) s_prev[tid] = tf_lfm3_i8::quant_sym_i8(pv, p_inv);
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps_grid = static_cast<int>(gridDim.x) * 8;
    const int w_global = static_cast<int>(blockIdx.x) * 8 + warp;

    const int2 xv = (lane * 8 < rank) ? *reinterpret_cast<const int2*>(s_prev + lane * 8) : make_int2(0, 0);
    const __nv_bfloat16* step_logits = base_logits + (static_cast<int64_t>(b) * block_size + step) * vocab;

    float best_v = -INFINITY;
    int best_i = 0;

    for (int v = w_global; v < vocab; v += n_warps_grid) {
        int32_t acc = 0;
        if (lane * 8 < rank) {
            const int2 wv = __ldg(reinterpret_cast<const int2*>(w2_i8 + static_cast<int64_t>(v) * rank + lane * 8));
            acc = __dp4a(xv.x, wv.x, 0);
            acc = __dp4a(xv.y, wv.y, acc);
        }
        acc = tf_lfm3_i8::warp_sum_i32(acc);
        if (lane == 0) {
            const float score = tf_glue::bf(__ldg(step_logits + v)) + static_cast<float>(acc) * p_scale * __ldg(w2_scale + v);
            if (score > best_v) {
                best_v = score;
                best_i = v;
            }
        }
    }

    __shared__ float s_bval[8];
    __shared__ int s_bid[8];
    if (lane == 0) {
        s_bval[warp] = best_v;
        s_bid[warp] = best_i;
    }
    __syncthreads();

    if (tid == 0) {
        float bv = -INFINITY;
        int bi = 0;
        for (int w = 0; w < 8; ++w) {
            if (s_bval[w] > bv) {
                bv = s_bval[w];
                bi = s_bid[w];
            }
        }
        const int64_t out_idx = static_cast<int64_t>(b) * gridDim.x + blockIdx.x;
        part_val[out_idx] = bv;
        part_id[out_idx] = bi;
    }
}

// Stage 1 (BF16 reference Markov bias + partial argmax): grid=(128, n_streams, 1), block=256.
extern "C" __global__ void __launch_bounds__(256)
tf_lfm3_dspark_markov_score_bf16(
    const __nv_bfloat16* __restrict__ base_logits,
    const __nv_bfloat16* __restrict__ w2_bf16,
    const __nv_bfloat16* __restrict__ w1_bf16,
    const int* __restrict__ walk_ids,
    int step, int vocab, int rank,
    float* __restrict__ part_val,
    int* __restrict__ part_id,
    int block_size, int walk_stride
) {
    const int tid = threadIdx.x;
    const int b = static_cast<int>(blockIdx.y);
    const int prev_tok = walk_ids[static_cast<int64_t>(b) * walk_stride + step];
    const __nv_bfloat16* prev_row = w1_bf16 + static_cast<int64_t>(prev_tok) * rank;

    __shared__ float s_prev[256];
    if (tid < rank) s_prev[tid] = tf_glue::bf(__ldg(prev_row + tid));
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps_grid = static_cast<int>(gridDim.x) * 8;
    const int w_global = static_cast<int>(blockIdx.x) * 8 + warp;
    const __nv_bfloat16* step_logits = base_logits + (static_cast<int64_t>(b) * block_size + step) * vocab;

    float best_v = -INFINITY;
    int best_i = 0;

    for (int v = w_global; v < vocab; v += n_warps_grid) {
        float dot = 0.0f;
        const __nv_bfloat16* wr = w2_bf16 + static_cast<int64_t>(v) * rank;
        for (int r = lane; r < rank; r += 32) {
            dot = __fmaf_rn(tf_glue::bf(__ldg(wr + r)), s_prev[r], dot);
        }
        dot = tf_glue::warp_sum(dot);
        if (lane == 0) {
            const float score = tf_glue::bf(__ldg(step_logits + v)) + dot;
            if (score > best_v) {
                best_v = score;
                best_i = v;
            }
        }
    }

    __shared__ float s_bval[8];
    __shared__ int s_bid[8];
    if (lane == 0) {
        s_bval[warp] = best_v;
        s_bid[warp] = best_i;
    }
    __syncthreads();

    if (tid == 0) {
        float bv = -INFINITY;
        int bi = 0;
        for (int w = 0; w < 8; ++w) {
            if (s_bval[w] > bv) {
                bv = s_bval[w];
                bi = s_bid[w];
            }
        }
        const int64_t out_idx = static_cast<int64_t>(b) * gridDim.x + blockIdx.x;
        part_val[out_idx] = bv;
        part_id[out_idx] = bi;
    }
}

// Stage 2: reduce partial argmax across n_streams, apply d2t delta into walk_ids[b*walk_stride + step+1], compute confidence_head prob.
// grid=(n_streams, 1, 1), block=128.
extern "C" __global__ void __launch_bounds__(128)
tf_lfm3_dspark_markov_finish(
    const float* __restrict__ part_val,
    const int* __restrict__ part_id,
    int n_parts,
    const int* __restrict__ d2t,
    const __nv_bfloat16* __restrict__ h_out_row,
    const __nv_bfloat16* __restrict__ w1_bf16,
    const __nv_bfloat16* __restrict__ conf_w,
    float conf_b,
    int* __restrict__ walk_ids,
    float* __restrict__ out_probs,
    int step, int hidden, int rank,
    int block_size, int walk_stride, int prob_stride
) {
    const int tid = threadIdx.x;
    const int b = static_cast<int>(blockIdx.x);
    int* my_walk = walk_ids + static_cast<int64_t>(b) * walk_stride;
    const float* my_pval = part_val + static_cast<int64_t>(b) * n_parts;
    const int* my_pid = part_id + static_cast<int64_t>(b) * n_parts;
    const __nv_bfloat16* my_h = h_out_row + (static_cast<int64_t>(b) * block_size + step) * hidden;
    float* my_probs = (out_probs != nullptr) ? (out_probs + static_cast<int64_t>(b) * prob_stride) : nullptr;

    float c_logit = 0.0f;
    if (conf_w != nullptr && my_probs != nullptr) {
        const int prev_tok = my_walk[step];
        const __nv_bfloat16* prev_row = w1_bf16 + static_cast<int64_t>(prev_tok) * rank;

        float c_acc = 0.0f;
        for (int i = tid; i < hidden; i += 128) {
            c_acc = __fmaf_rn(tf_glue::bf(__ldg(my_h + i)), tf_glue::bf(__ldg(conf_w + i)), c_acc);
        }
        for (int i = tid; i < rank; i += 128) {
            c_acc = __fmaf_rn(tf_glue::bf(__ldg(prev_row + i)), tf_glue::bf(__ldg(conf_w + hidden + i)), c_acc);
        }
        __shared__ float s_red[4];
        c_logit = tf_common::block_sum_tree(c_acc, s_red, 4) + conf_b;
    }

    if (tid == 0) {
        float bv = -INFINITY;
        int bi = 0;
        for (int p = 0; p < n_parts; ++p) {
            if (my_pval[p] > bv) {
                bv = my_pval[p];
                bi = my_pid[p];
            }
        }
        my_walk[step + 1] = bi + d2t[bi];
        if (conf_w != nullptr && my_probs != nullptr) {
            my_probs[step] = tf_glue::tf_sigmoid(c_logit);
        }
    }
}
