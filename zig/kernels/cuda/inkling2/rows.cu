// Inkling 2's prompt-row kernels: the router's row dots in tiles (tf_ink2_rowdot's bits), the dense GEMM's epilogue.
#include <cuda_bf16.h>

#include <cstdint>

#include "exl3_candidate.cuh"

namespace ink2r {

constexpr int kRows = 32, kOuts = 16, kCols = 128;

__device__ __forceinline__ float bf(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }
__device__ __forceinline__ uint16_t tobf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }

}  // namespace ink2r

// sigmoid?(x[row] . W[j]) in fp32: lane l sums columns l, l + 32, ... then the xor tree, as tf_ink2_rowdot; C % 128 = 0
#define TF_INK2_ROWDOT_TILES(NAME, OUT, STORE)                                                                         \
extern "C" __global__ void __launch_bounds__(256) NAME(const uint16_t* __restrict__ x, const uint16_t* __restrict__ W, \
                                                      OUT* __restrict__ out, int rows, int J, int C, int act) {        \
    using namespace ink2r;                                                                                             \
    __shared__ float xs[kRows][kCols];                                                                                 \
    __shared__ float ws[kOuts][kCols];                                                                                 \
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;                                                        \
    const int r0 = blockIdx.x * kRows, j0 = blockIdx.y * kOuts;                                                        \
    float acc[4][kOuts];                                                                                               \
_Pragma("unroll")                                                                                                      \
    for (int i = 0; i < 4; ++i)                                                                                        \
_Pragma("unroll")                                                                                                      \
        for (int j = 0; j < kOuts; ++j) acc[i][j] = 0.0f;                                                              \
    for (int c0 = 0; c0 < C; c0 += kCols) {                                                                            \
        __syncthreads();                                                                                               \
        for (int e = threadIdx.x; e < (kRows + kOuts) * kCols / 8; e += 256) {                                         \
            const int r = e / (kCols / 8), c = (e % (kCols / 8)) * 8;                                                  \
            const bool wrow = r >= kRows;                                                                              \
            const int src = wrow ? j0 + r - kRows : r0 + r;                                                            \
            uint4 v = make_uint4(0, 0, 0, 0);                                                                          \
            if (src < (wrow ? J : rows))                                                                               \
                v = *reinterpret_cast<const uint4*>((wrow ? W : x) + static_cast<size_t>(src) * C + c0 + c);           \
            float* d = wrow ? &ws[r - kRows][c] : &xs[r][c];                                                           \
            const uint32_t u[4] = {v.x, v.y, v.z, v.w};                                                                \
            for (int k = 0; k < 4; ++k) {                                                                              \
                d[2 * k] = ink2r::bf(static_cast<uint16_t>(u[k] & 0xffffu));                                           \
                d[2 * k + 1] = ink2r::bf(static_cast<uint16_t>(u[k] >> 16));                                           \
            }                                                                                                          \
        }                                                                                                              \
        __syncthreads();                                                                                               \
        for (int m = 0; m < kCols / 32; ++m) {                                                                         \
            const int c = m * 32 + lane;                                                                               \
            float xv[4], wv[kOuts];                                                                                    \
_Pragma("unroll")                                                                                                      \
            for (int i = 0; i < 4; ++i) xv[i] = xs[warp * 4 + i][c];                                                   \
_Pragma("unroll")                                                                                                      \
            for (int j = 0; j < kOuts; ++j) wv[j] = ws[j][c];                                                          \
_Pragma("unroll")                                                                                                      \
            for (int i = 0; i < 4; ++i)                                                                                \
_Pragma("unroll")                                                                                                      \
                for (int j = 0; j < kOuts; ++j) acc[i][j] += xv[i] * wv[j];                                            \
        }                                                                                                              \
    }                                                                                                                  \
_Pragma("unroll")                                                                                                      \
    for (int i = 0; i < 4; ++i) {                                                                                      \
        const int row = r0 + warp * 4 + i;                                                                             \
_Pragma("unroll")                                                                                                      \
        for (int j = 0; j < kOuts; ++j) {                                                                              \
            float s = acc[i][j];                                                                                       \
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);                                  \
            if (lane != 0 || row >= rows || j0 + j >= J) continue;                                                     \
            out[static_cast<size_t>(row) * J + j0 + j] = STORE(act == 1 ? 1.0f / (1.0f + expf(-s)) : s);               \
        }                                                                                                              \
    }                                                                                                                  \
}

// fp32 out, or rounded once to bf16 at the store (tf_ink2_rowdot with out_bf16).
TF_INK2_ROWDOT_TILES(tf_ink2_rowdot_tiles, float, )
TF_INK2_ROWDOT_TILES(tf_ink2_rowdot_tiles_bf16, uint16_t, ink2r::tobf)

#include "rowdot_stage.cuh"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
#include <cuda_fp16.h>
#include <mma.h>
#endif

// Fetch the next encoded K128 tile before computing the current tile; keep the baseline arithmetic.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_rowdot_tiles_bf16_staged(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ W,
    uint16_t* __restrict__ out, int rows, int J, int C, int act) {
    using namespace ink2r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    using namespace nvcuda;
    constexpr int LD = 72;
    __shared__ union {
        struct {
            __align__(16) __half xs[32 * LD];
            __align__(16) __half ws[16 * LD];
        } tile;
        __align__(16) float sc[8][256];
    } smem;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int r0 = blockIdx.x * 32, j0 = blockIdx.y * 16;
    const int row_half = warp >> 2;
    const int k_slice = (warp & 3) * 16;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
    wmma::fill_fragment(fc, 0.0f);

    for (int c0 = 0; c0 < C; c0 += 64) {
        for (int e = tid; e < 32 * 8; e += 256) {
            const int r = e >> 3, c8 = (e & 7) << 3;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (r0 + r < rows && c0 + c8 < C) v = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(r0 + r) * C + c0 + c8));
            const uint32_t* u = reinterpret_cast<const uint32_t*>(&v);
            __half2* dst = reinterpret_cast<__half2*>(&smem.tile.xs[r * LD + c8]);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                dst[k] = __floats2half2_rn(ink2r::bf(static_cast<uint16_t>(u[k] & 0xffffu)),
                                           ink2r::bf(static_cast<uint16_t>(u[k] >> 16)));
            }
        }
        if (tid < 16 * 8) {
            const int r = tid >> 3, c8 = (tid & 7) << 3;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (j0 + r < J && c0 + c8 < C) v = __ldg(reinterpret_cast<const uint4*>(W + static_cast<size_t>(j0 + r) * C + c0 + c8));
            const uint32_t* u = reinterpret_cast<const uint32_t*>(&v);
            __half2* dst = reinterpret_cast<__half2*>(&smem.tile.ws[r * LD + c8]);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                dst[k] = __floats2half2_rn(ink2r::bf(static_cast<uint16_t>(u[k] & 0xffffu)),
                                           ink2r::bf(static_cast<uint16_t>(u[k] >> 16)));
            }
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
        wmma::load_matrix_sync(fa, &smem.tile.xs[(row_half * 16) * LD + k_slice], LD);
        wmma::load_matrix_sync(fb, &smem.tile.ws[k_slice], LD);
        wmma::mma_sync(fc, fa, fb, fc);
        __syncthreads();
    }
    wmma::store_matrix_sync(smem.sc[warp], fc, 16, wmma::mem_row_major);
    __syncthreads();
    for (int h = 0; h < 2; ++h) {
        const int lr = tid >> 4, lj = tid & 15;
        const int row = r0 + h * 16 + lr, j = j0 + lj;
        if (row < rows && j < J) {
            const int b = h * 4;
            float s = smem.sc[b + 0][tid] + smem.sc[b + 1][tid] + smem.sc[b + 2][tid] + smem.sc[b + 3][tid];
            out[static_cast<size_t>(row) * J + j] = ink2r::tobf(act == 1 ? 1.0f / (1.0f + expf(-s)) : s);
        }
    }
    return;
#else
    __shared__ float xs[kRows][kCols];
    __shared__ float ws[kOuts][kCols];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int r0 = blockIdx.x * kRows, j0 = blockIdx.y * kOuts;
    float acc[4][kOuts];
_Pragma("unroll")
    for (int i = 0; i < 4; ++i)
_Pragma("unroll")
        for (int j = 0; j < kOuts; ++j) acc[i][j] = 0.0f;
    uint4 next[ink2_stage::pieces];
#pragma unroll
    for (int slot = 0; slot < ink2_stage::pieces; ++slot)
        next[slot] = ink2_stage::load<uint4>(x, W, rows, J, C, r0, j0, 0, threadIdx.x, slot);
    for (int c0 = 0; c0 < C; c0 += kCols) {
        __syncthreads();
#pragma unroll
        for (int slot = 0; slot < ink2_stage::pieces; ++slot) {
            const ink2_stage::Piece p = ink2_stage::piece(threadIdx.x, slot);
            float* d = p.row >= kRows ? &ws[p.row - kRows][p.column] : &xs[p.row][p.column];
            const uint4 v = next[slot];
            const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                d[2 * k] = ink2r::bf(static_cast<uint16_t>(u[k] & 0xffffu));
                d[2 * k + 1] = ink2r::bf(static_cast<uint16_t>(u[k] >> 16));
            }
        }
        __syncthreads();
#pragma unroll
        for (int slot = 0; slot < ink2_stage::pieces; ++slot)
            next[slot] = ink2_stage::load<uint4>(x, W, rows, J, C, r0, j0, c0 + kCols, threadIdx.x, slot);
        for (int m = 0; m < kCols / 32; ++m) {
            const int c = m * 32 + lane;
            float xv[4], wv[kOuts];
_Pragma("unroll")
            for (int i = 0; i < 4; ++i) xv[i] = xs[warp * 4 + i][c];
_Pragma("unroll")
            for (int j = 0; j < kOuts; ++j) wv[j] = ws[j][c];
_Pragma("unroll")
            for (int i = 0; i < 4; ++i)
_Pragma("unroll")
                for (int j = 0; j < kOuts; ++j) acc[i][j] += xv[i] * wv[j];
        }
    }
_Pragma("unroll")
    for (int i = 0; i < 4; ++i) {
        const int row = r0 + warp * 4 + i;
_Pragma("unroll")
        for (int j = 0; j < kOuts; ++j) {
            float s = acc[i][j];
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane != 0 || row >= rows || j0 + j >= J) continue;
            out[static_cast<size_t>(row) * J + j0 + j] = ink2r::tobf(act == 1 ? 1.0f / (1.0f + expf(-s)) : s);
        }
    }
#endif
}

// A warp a (row, 128-column block) of a prompt GEMM's fp32 sums: transform, svh, 2^-3 (tf_exl3_prompt_job's tail).
extern "C" __global__ void __launch_bounds__(32) tf_ink2_prompt_tail(const float* __restrict__ z, const __half* svh,
                                                                     unsigned n, uint8_t* y, unsigned y_f32) {
    const unsigned lane = threadIdx.x, row = blockIdx.y, ob = blockIdx.x;
    float v[4];
    for (int q = 0; q < 4; ++q) v[q] = z[static_cast<uint64_t>(row) * n + ob * 128 + lane + 32 * q];
    tf_exl3_fwht(v, lane);
    for (int q = 0; q < 4; ++q) {
        const unsigned c = ob * 128 + lane + 32 * q;
        tf_exl3_store(y, static_cast<uint64_t>(row) * n + c, __fmul_rn(v[q], __fmul_rn(__half2float(svh[c]), 0.125f)), y_f32);
    }
}
