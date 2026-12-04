// Inkling 2 Mini: raw block residuals, two-bank messages, rank-64 gates and three-input QKV projection.
#include <cstdint>
#include <cuda_bf16.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
#include <cuda_fp16.h>
#include <mma.h>
#endif

namespace ink2l {

constexpr int kRank = 64;
constexpr int kMaxBlocks = 8;
constexpr int kMaxQueries = 3;

__device__ __forceinline__ float bf(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }
__device__ __forceinline__ uint16_t tobf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
__device__ __forceinline__ float bfr(float f) { return bf(tobf(f)); }

__device__ __forceinline__ float warpSum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Every call has the same reduction tree: lanes' strided chains, each warp's butterfly, then warp 0 over partials.
template <int N>
__device__ __forceinline__ void blockSums(float (&v)[N], float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    for (int i = 0; i < N; ++i) v[i] = warpSum(v[i]);
    __syncthreads();
    if (lane == 0)
        for (int i = 0; i < N; ++i) sh[i * 32 + w] = v[i];
    __syncthreads();
    for (int i = 0; i < N; ++i) {
        const float t = lane < nw ? sh[i * 32 + lane] : 0.0f;
        v[i] = __shfl_sync(0xffffffffu, warpSum(t), 0);
    }
}

// A14(a): Mini's queried residual and message dot products scale after the dot, by binary32(1 / 48).
__device__ __forceinline__ float queryScale(int c) {
    return c == 2304 ? 1.0f / 48.0f : rsqrtf(static_cast<float>(c));
}

__device__ __forceinline__ void softmax2(float l0, float l1, float* w) {
    const float m = fmaxf(l0, l1);
    const float e0 = expf(l0 - m), e1 = expf(l1 - m);
    const float d = __fadd_rn(e0, e1);
    w[0] = __fdiv_rn(e0, d);
    w[1] = __fdiv_rn(e1, d);
}

struct ArArgs {
    const uint16_t* blocks[kMaxBlocks];  // bf16 [rows, C], one completed state a pointer
    const void* partial;                 // the final source, BF16 or FP32 according to partial_bf16
    const float* query;                  // fp32 [nq, C]
    float* out;                          // fp32 [nq, rows, C], deliberately neither normalized nor rounded
    int n_blocks, partial_bf16, nq, rows, C;
    float eps;
};

// The AR half of Small's residual mix, without its fused RMSNorm. Needed before Mini's controller, not just after it.
__device__ void ar(const ArArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    if (a.n_blocks <= kMaxBlocks && (a.C & 7) == 0 && a.C <= 4096 && a.nq <= kMaxQueries) {
        __shared__ float sh[4 * 32];
        __shared__ float wts[kMaxQueries][kMaxBlocks + 1];
        __shared__ float rr[kMaxBlocks + 1];
        const size_t row = blockIdx.x;
        const int C = a.C, n = a.n_blocks + 1;
        const int n_vec = C >> 3;
        const bool act = (threadIdx.x < n_vec);
        const int c8 = static_cast<int>(threadIdx.x) << 3;
        auto unpack8 = [](uint4 v, float (&out)[8]) {
            out[0] = bf(static_cast<uint16_t>(v.x & 0xffffu));
            out[1] = bf(static_cast<uint16_t>(v.x >> 16));
            out[2] = bf(static_cast<uint16_t>(v.y & 0xffffu));
            out[3] = bf(static_cast<uint16_t>(v.y >> 16));
            out[4] = bf(static_cast<uint16_t>(v.z & 0xffffu));
            out[5] = bf(static_cast<uint16_t>(v.z >> 16));
            out[6] = bf(static_cast<uint16_t>(v.w & 0xffffu));
            out[7] = bf(static_cast<uint16_t>(v.w >> 16));
        };
        uint4 x_blk[kMaxBlocks];
        uint4 x_pbf = make_uint4(0, 0, 0, 0);
        float x_pf[8] = {};
        for (int j = 0; j < n; ++j) {
            float xf[8];
            float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (act) {
                if (j < a.n_blocks) {
                    x_blk[j] = __ldg(reinterpret_cast<const uint4*>(a.blocks[j] + row * C + c8));
                    unpack8(x_blk[j], xf);
                } else if (a.partial_bf16) {
                    x_pbf = __ldg(reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(a.partial) + row * C + c8));
                    unpack8(x_pbf, xf);
                } else {
                    const float4 p0 = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(a.partial) + row * C + c8));
                    const float4 p1 = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(a.partial) + row * C + c8 + 4));
                    xf[0] = x_pf[0] = p0.x; xf[1] = x_pf[1] = p0.y; xf[2] = x_pf[2] = p0.z; xf[3] = x_pf[3] = p0.w;
                    xf[4] = x_pf[4] = p1.x; xf[5] = x_pf[5] = p1.y; xf[6] = x_pf[6] = p1.z; xf[7] = x_pf[7] = p1.w;
                }
                float s0 = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) s0 = __fmaf_rn(xf[i], xf[i], s0);
                v[0] = s0;
                for (int q = 0; q < a.nq; ++q) {
                    const float* qrow = a.query + static_cast<size_t>(q) * C + c8;
                    const float4 q0 = __ldg(reinterpret_cast<const float4*>(qrow));
                    const float4 q1 = __ldg(reinterpret_cast<const float4*>(qrow + 4));
                    v[1 + q] = __fmaf_rn(q1.w, xf[7], __fmaf_rn(q1.z, xf[6], __fmaf_rn(q1.y, xf[5], __fmaf_rn(q1.x, xf[4],
                               __fmaf_rn(q0.w, xf[3], __fmaf_rn(q0.z, xf[2], __fmaf_rn(q0.y, xf[1], __fmul_rn(q0.x, xf[0]))))))));
                }
            }
            blockSums<4>(v, sh);
            if (threadIdx.x == 0) {
                const float r = rsqrtf(__fadd_rn(__fdiv_rn(v[0], static_cast<float>(C)), a.eps));
                const float qs = queryScale(C);
                rr[j] = r;
                for (int q = 0; q < a.nq; ++q) wts[q][j] = __fmul_rn(__fmul_rn(v[1 + q], r), qs);
            }
        }
        __syncthreads();
        if (threadIdx.x < a.nq) {
            float* l = wts[threadIdx.x];
            float m = -INFINITY, d = 0.0f;
            for (int j = 0; j < n; ++j) m = fmaxf(m, l[j]);
            for (int j = 0; j < n; ++j) d = __fadd_rn(d, expf(l[j] - m));
            for (int j = 0; j < n; ++j) l[j] = __fdiv_rn(expf(l[j] - m), d);
        }
        __syncthreads();
        if (act) {
            for (int q = 0; q < a.nq; ++q) {
                float h[8] = {};
                for (int j = 0; j < n; ++j) {
                    const float w = wts[q][j];
                    const float r = rr[j];
                    float xf[8];
                    if (j < a.n_blocks) {
                        unpack8(x_blk[j], xf);
                    } else if (a.partial_bf16) {
                        unpack8(x_pbf, xf);
                    } else {
#pragma unroll
                        for (int i = 0; i < 8; ++i) xf[i] = x_pf[i];
                    }
#pragma unroll
                    for (int i = 0; i < 8; ++i) h[i] = __fmaf_rn(w, __fmul_rn(xf[i], r), h[i]);
                }
                float* out = a.out + (static_cast<size_t>(q) * a.rows + row) * C + c8;
                *reinterpret_cast<float4*>(out) = make_float4(h[0], h[1], h[2], h[3]);
                *reinterpret_cast<float4*>(out + 4) = make_float4(h[4], h[5], h[6], h[7]);
            }
        }
        return;
    }
#endif
    __shared__ float sh[32 * (1 + kMaxQueries)];
    __shared__ float wts[kMaxQueries][kMaxBlocks + 1];
    __shared__ float rr[kMaxBlocks + 1];
    const size_t row = blockIdx.x;
    const int n = a.n_blocks + 1;
    auto entry = [&](int j, int c) -> float {
        if (j < a.n_blocks) return bf(a.blocks[j][row * a.C + c]);
        return a.partial_bf16 ? bf(static_cast<const uint16_t*>(a.partial)[row * a.C + c])
                              : static_cast<const float*>(a.partial)[row * a.C + c];
    };
    for (int j = 0; j < n; ++j) {
        float ss[1] = {0.0f};
        for (int c = threadIdx.x; c < a.C; c += blockDim.x) {
            const float x = entry(j, c);
            ss[0] = __fmaf_rn(x, x, ss[0]);
        }
        blockSums<1>(ss, sh);
        if (threadIdx.x == 0) rr[j] = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], static_cast<float>(a.C)), a.eps));
    }
    __syncthreads();
    for (int j = 0; j < n; ++j) {
        float dots[kMaxQueries] = {0.0f, 0.0f, 0.0f};
        for (int c = threadIdx.x; c < a.C; c += blockDim.x) {
            const float normalized = __fmul_rn(entry(j, c), rr[j]);
            for (int q = 0; q < a.nq; ++q)
                dots[q] = __fmaf_rn(a.query[static_cast<size_t>(q) * a.C + c], normalized, dots[q]);
        }
        blockSums<kMaxQueries>(dots, sh);
        if (threadIdx.x == 0)
            for (int q = 0; q < a.nq; ++q) wts[q][j] = __fmul_rn(dots[q], queryScale(a.C));
    }
    __syncthreads();
    if (threadIdx.x < a.nq) {
        float* l = wts[threadIdx.x];
        float m = -INFINITY, d = 0.0f;
        for (int j = 0; j < n; ++j) m = fmaxf(m, l[j]);
        for (int j = 0; j < n; ++j) d = __fadd_rn(d, expf(l[j] - m));
        for (int j = 0; j < n; ++j) l[j] = __fdiv_rn(expf(l[j] - m), d);
    }
    __syncthreads();
    for (int q = 0; q < a.nq; ++q) {
        float* out = a.out + (static_cast<size_t>(q) * a.rows + row) * a.C;
        for (int c = threadIdx.x; c < a.C; c += blockDim.x) {
            float h = 0.0f;
            for (int j = 0; j < n; ++j) {
                const float z = __fmul_rn(entry(j, c), rr[j]);
                h = __fmaf_rn(wts[q][j], z, h);
            }
            out[c] = h;
        }
    }
}

}  // namespace ink2l

extern "C" __global__ void __launch_bounds__(512) tf_ink2_loop_ar(const ink2l::ArArgs a) {
    ink2l::ar(a);
}

namespace ink2l {

// One block handles one token and role, sharing each bank's normalization across all 12 core queries.
__device__ void messages(const uint16_t* __restrict__ bank0, const uint16_t* __restrict__ bank1,
                          const float* __restrict__ qm, const float* __restrict__ qkv,
                          float* __restrict__ out, int rows, int core_layers, int c, float eps) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    if ((c & 7) == 0 && c <= 4096) {
        __shared__ float sh[2 * 32];
        __shared__ float inv[2], w[2];
        const size_t row = blockIdx.x;
        const int role = blockIdx.y;
        const uint16_t* banks[2] = {bank0 + row * c, bank1 + row * c};
        const float* role_queries = role == 0 || role == 3 ? qm : qkv;
        const int odd = role == 3 || role == 2;
        uint4 b0_v[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
        uint4 b1_v[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
        float ss[2] = {0.0f, 0.0f};
        auto unpack8 = [](uint4 v, float (&out8)[8]) {
            out8[0] = bf(static_cast<uint16_t>(v.x & 0xffffu));
            out8[1] = bf(static_cast<uint16_t>(v.x >> 16));
            out8[2] = bf(static_cast<uint16_t>(v.y & 0xffffu));
            out8[3] = bf(static_cast<uint16_t>(v.y >> 16));
            out8[4] = bf(static_cast<uint16_t>(v.z & 0xffffu));
            out8[5] = bf(static_cast<uint16_t>(v.z >> 16));
            out8[6] = bf(static_cast<uint16_t>(v.w & 0xffffu));
            out8[7] = bf(static_cast<uint16_t>(v.w >> 16));
        };
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int c8 = (it * blockDim.x + threadIdx.x) << 3;
            if (c8 < c) {
                b0_v[it] = __ldg(reinterpret_cast<const uint4*>(banks[0] + c8));
                b1_v[it] = __ldg(reinterpret_cast<const uint4*>(banks[1] + c8));
                float f0[8], f1[8];
                unpack8(b0_v[it], f0);
                unpack8(b1_v[it], f1);
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    ss[0] = __fmaf_rn(f0[u], f0[u], ss[0]);
                    ss[1] = __fmaf_rn(f1[u], f1[u], ss[1]);
                }
            }
        }
        blockSums<2>(ss, sh);
        if (threadIdx.x == 0) {
            inv[0] = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], static_cast<float>(c)), eps));
            inv[1] = rsqrtf(__fadd_rn(__fdiv_rn(ss[1], static_cast<float>(c)), eps));
        }
        __syncthreads();
        for (int j = 0; j < core_layers; ++j) {
            const float* query = role_queries + static_cast<size_t>(2 * j + odd) * c;
            float dots[2] = {0.0f, 0.0f};
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int c8 = (it * blockDim.x + threadIdx.x) << 3;
                if (c8 < c) {
                    float f0[8], f1[8];
                    unpack8(b0_v[it], f0);
                    unpack8(b1_v[it], f1);
                    const float4 q0 = __ldg(reinterpret_cast<const float4*>(query + c8));
                    const float4 q1 = __ldg(reinterpret_cast<const float4*>(query + c8 + 4));
                    const float qs[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        dots[0] = __fmaf_rn(qs[u], __fmul_rn(f0[u], inv[0]), dots[0]);
                        dots[1] = __fmaf_rn(qs[u], __fmul_rn(f1[u], inv[1]), dots[1]);
                    }
                }
            }
            blockSums<2>(dots, sh);
            if (threadIdx.x == 0) softmax2(__fmul_rn(dots[0], queryScale(c)), __fmul_rn(dots[1], queryScale(c)), w);
            __syncthreads();
            float* dst = out + ((static_cast<size_t>(j) * 4 + role) * rows + row) * static_cast<size_t>(c);
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int c8 = (it * blockDim.x + threadIdx.x) << 3;
                if (c8 < c) {
                    float f0[8], f1[8], o[8];
                    unpack8(b0_v[it], f0);
                    unpack8(b1_v[it], f1);
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const float b0n = __fmul_rn(f0[u], inv[0]);
                        const float b1n = __fmul_rn(f1[u], inv[1]);
                        o[u] = __fadd_rn(__fmul_rn(w[0], b0n), __fmul_rn(w[1], b1n));
                    }
                    *reinterpret_cast<float4*>(dst + c8) = make_float4(o[0], o[1], o[2], o[3]);
                    *reinterpret_cast<float4*>(dst + c8 + 4) = make_float4(o[4], o[5], o[6], o[7]);
                }
            }
        }
        return;
    }
#endif
    __shared__ float sh[2 * 32];
    __shared__ float inv[2], w[2];
    const size_t row = blockIdx.x;
    const int role = blockIdx.y;  // q, k, v, mlp
    const uint16_t* banks[2] = {bank0 + row * c, bank1 + row * c};
    const float* role_queries = role == 0 || role == 3 ? qm : qkv;
    const int odd = role == 3 || role == 2;
    float ss[2] = {0.0f, 0.0f};
    for (int i = threadIdx.x; i < c; i += blockDim.x) {
        const float x0 = bf(banks[0][i]), x1 = bf(banks[1][i]);
        ss[0] = __fmaf_rn(x0, x0, ss[0]);
        ss[1] = __fmaf_rn(x1, x1, ss[1]);
    }
    blockSums<2>(ss, sh);
    if (threadIdx.x == 0) {
        inv[0] = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], static_cast<float>(c)), eps));
        inv[1] = rsqrtf(__fadd_rn(__fdiv_rn(ss[1], static_cast<float>(c)), eps));
    }
    __syncthreads();
    for (int j = 0; j < core_layers; ++j) {
        const float* query = role_queries + static_cast<size_t>(2 * j + odd) * c;
        float dots[2] = {0.0f, 0.0f};
        for (int i = threadIdx.x; i < c; i += blockDim.x) {
            const float q = query[i];
            const float b0 = __fmul_rn(bf(banks[0][i]), inv[0]);
            const float b1 = __fmul_rn(bf(banks[1][i]), inv[1]);
            dots[0] = __fmaf_rn(q, b0, dots[0]);
            dots[1] = __fmaf_rn(q, b1, dots[1]);
        }
        blockSums<2>(dots, sh);
        if (threadIdx.x == 0)
            softmax2(__fmul_rn(dots[0], queryScale(c)), __fmul_rn(dots[1], queryScale(c)), w);
        __syncthreads();
        // Plane-major [core][role][rows][c]: the gates read each role's rows as one contiguous plane.
        float* dst = out + ((static_cast<size_t>(j) * 4 + role) * rows + row) * static_cast<size_t>(c);
        for (int i = threadIdx.x; i < c; i += blockDim.x) {
            const float b0 = __fmul_rn(bf(banks[0][i]), inv[0]);
            const float b1 = __fmul_rn(bf(banks[1][i]), inv[1]);
            const float m0 = __fmul_rn(w[0], b0), m1 = __fmul_rn(w[1], b1);
            dst[i] = __fadd_rn(m0, m1);
        }
    }
}

// One gate a block: the frozen baseline the down/up halves are gated bit-equal against in the contract (not served).
__device__ void gate(const float* __restrict__ h, const float* __restrict__ m,
                                            const uint16_t* __restrict__ down, const uint16_t* __restrict__ forget,
                                            const uint16_t* __restrict__ gain, float* __restrict__ out,
                                            int c, float eps) {
    __shared__ float sh[2 * 32];
    __shared__ float inv_h, inv_m;
    __shared__ uint16_t zeta[kRank];
    const size_t row = blockIdx.x;
    const float* hr = h + row * c;
    const float* mr = m + row * c;
    float ss[2] = {0.0f, 0.0f};
    for (int i = threadIdx.x; i < c; i += blockDim.x) {
        ss[0] = __fmaf_rn(hr[i], hr[i], ss[0]);
        ss[1] = __fmaf_rn(mr[i], mr[i], ss[1]);
    }
    blockSums<2>(ss, sh);
    if (threadIdx.x == 0) {
        inv_h = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], static_cast<float>(c)), eps));
        inv_m = rsqrtf(__fadd_rn(__fdiv_rn(ss[1], static_cast<float>(c)), eps));
    }
    __syncthreads();
    // Pair ranks to reuse each normalized input, but keep every dot's 256-thread chains and two-level reduction tree.
    for (int r = 0; r < kRank; r += 2) {
        float acc[2] = {0.0f, 0.0f};
        const uint16_t* d0 = down + static_cast<size_t>(r) * (2 * c);
        const uint16_t* d1 = d0 + 2 * c;
        for (int i = threadIdx.x; i < 2 * c; i += blockDim.x) {
            const bool message = i >= c;
            const float x = message ? mr[i - c] : hr[i];
            const float n = bfr(__fmul_rn(x, message ? inv_m : inv_h));
            acc[0] = __fmaf_rn(bf(d0[i]), n, acc[0]);
            acc[1] = __fmaf_rn(bf(d1[i]), n, acc[1]);
        }
        blockSums<2>(acc, sh);
        if (threadIdx.x == 0) {
            zeta[r] = tobf(acc[0]);
            zeta[r + 1] = tobf(acc[1]);
        }
    }
    __syncthreads();
    float* dst = out + row * c;
    for (int i = threadIdx.x; i < c; i += blockDim.x) {
        const uint16_t* f = forget + static_cast<size_t>(i) * kRank;
        const uint16_t* g = gain + static_cast<size_t>(i) * kRank;
        float sf = 0.0f, sg = 0.0f;
        for (int r = 0; r < kRank; ++r) {
            const float z = bf(zeta[r]);
            sf = __fmaf_rn(bf(f[r]), z, sf);
            sg = __fmaf_rn(bf(g[r]), z, sg);
        }
        const float fg = tanhf(sf), gg = tanhf(sg);
        // The reference's four FP32 rounding steps, kept explicit so contraction cannot erase any of them.
        const float keep = __fsub_rn(1.0f, fg);
        const float old = __fmul_rn(keep, hr[i]);
        const float added = __fmul_rn(gg, mr[i]);
        dst[i] = __fadd_rn(old, added);
    }
}

// A gate's down half, a block a row and rank pair: the one-block kernel's 256-thread chains and tree, so zeta is equal.
__device__ void gateDown(const float* __restrict__ h, const float* __restrict__ m, const uint16_t* __restrict__ down,
                         uint16_t* __restrict__ zeta, int c, float eps) {
    __shared__ float sh[2 * 32];
    __shared__ float inv_h, inv_m;
    const size_t row = blockIdx.x;
    const int r = 2 * static_cast<int>(blockIdx.y);
    const float* hr = h + row * c;
    const float* mr = m + row * c;
    float ss[2] = {0.0f, 0.0f};
    for (int i = threadIdx.x; i < c; i += blockDim.x) {
        ss[0] = __fmaf_rn(hr[i], hr[i], ss[0]);
        ss[1] = __fmaf_rn(mr[i], mr[i], ss[1]);
    }
    blockSums<2>(ss, sh);
    if (threadIdx.x == 0) {
        inv_h = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], static_cast<float>(c)), eps));
        inv_m = rsqrtf(__fadd_rn(__fdiv_rn(ss[1], static_cast<float>(c)), eps));
    }
    __syncthreads();
    float acc[2] = {0.0f, 0.0f};
    const uint16_t* d0 = down + static_cast<size_t>(r) * (2 * c);
    const uint16_t* d1 = d0 + 2 * c;
    for (int i = threadIdx.x; i < 2 * c; i += blockDim.x) {
        const bool message = i >= c;
        const float x = message ? mr[i - c] : hr[i];
        const float n = bfr(__fmul_rn(x, message ? inv_m : inv_h));
        acc[0] = __fmaf_rn(bf(d0[i]), n, acc[0]);
        acc[1] = __fmaf_rn(bf(d1[i]), n, acc[1]);
    }
    blockSums<2>(acc, sh);
    if (threadIdx.x == 0) {
        zeta[row * kRank + r] = tobf(acc[0]);
        zeta[row * kRank + r + 1] = tobf(acc[1]);
    }
}

// A prompt gate reuses one normalized BF16 row across rank groups while keeping the 256-thread sums.
__device__ __forceinline__ void gateDownPrompt(const float* __restrict__ h, const float* __restrict__ m,
                                               const uint16_t* __restrict__ down, uint16_t* __restrict__ zeta,
                                               int c, float eps) {
    constexpr int kMaxC = 2304, kGroup = 8;
    __shared__ uint16_t normalized[2 * kMaxC];
    __shared__ float sh[kGroup * 32], inv_h, inv_m;
    const size_t row = blockIdx.x;
    const float *hr = h + row * c, *mr = m + row * c;
    float ss[2] = {0.0f, 0.0f};
    for (int i = threadIdx.x; i < c; i += blockDim.x) {
        ss[0] = __fmaf_rn(hr[i], hr[i], ss[0]);
        ss[1] = __fmaf_rn(mr[i], mr[i], ss[1]);
    }
    blockSums<2>(ss, sh);
    if (threadIdx.x == 0) {
        inv_h = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], static_cast<float>(c)), eps));
        inv_m = rsqrtf(__fadd_rn(__fdiv_rn(ss[1], static_cast<float>(c)), eps));
    }
    __syncthreads();
    for (int i = threadIdx.x; i < c; i += blockDim.x) {
        normalized[i] = tobf(__fmul_rn(hr[i], inv_h));
        normalized[c + i] = tobf(__fmul_rn(mr[i], inv_m));
    }
    __syncthreads();
    for (int r = 0; r < kRank; r += kGroup) {
        float acc[kGroup] = {};
        const uint16_t* d = down + static_cast<size_t>(r) * (2 * c);
        for (int i = threadIdx.x; i < 2 * c; i += blockDim.x) {
            const float n = bf(normalized[i]);
#pragma unroll
            for (int j = 0; j < kGroup; ++j) acc[j] = __fmaf_rn(bf(d[j * (2 * c) + i]), n, acc[j]);
        }
        blockSums<kGroup>(acc, sh);
        if (threadIdx.x == 0)
            for (int j = 0; j < kGroup; ++j) zeta[row * kRank + r + j] = tobf(acc[j]);
    }
}

// A gate's up half: a thread an output column, forget/gain FP32 through tanh (A7(a)), the same ascending rank chains.
__device__ void gateUp(const float* h, const float* __restrict__ m, const uint16_t* __restrict__ zeta,
                       const uint16_t* __restrict__ forget, const uint16_t* __restrict__ gain, float* out, int c) {
    __shared__ float z[kRank];
    const size_t row = blockIdx.x;
    if (threadIdx.x < kRank) z[threadIdx.x] = bf(zeta[row * kRank + threadIdx.x]);
    __syncthreads();
    const int i = static_cast<int>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (i >= c) return;
    const uint4* f = reinterpret_cast<const uint4*>(forget + static_cast<size_t>(i) * kRank);
    const uint4* g = reinterpret_cast<const uint4*>(gain + static_cast<size_t>(i) * kRank);
    float sf = 0.0f, sg = 0.0f;
#pragma unroll
    for (int q = 0; q < kRank / 8; ++q) {
        const uint4 fq = __ldg(f + q), gq = __ldg(g + q);
        const uint32_t fw[4] = {fq.x, fq.y, fq.z, fq.w}, gw[4] = {gq.x, gq.y, gq.z, gq.w};
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float zr = z[8 * q + t];
            const uint16_t fb = static_cast<uint16_t>(fw[t >> 1] >> (16 * (t & 1)));
            const uint16_t gb = static_cast<uint16_t>(gw[t >> 1] >> (16 * (t & 1)));
            sf = __fmaf_rn(bf(fb), zr, sf);
            sg = __fmaf_rn(bf(gb), zr, sg);
        }
    }
    const float fg = tanhf(sf), gg = tanhf(sg);
    // The reference's four FP32 rounding steps, kept explicit so contraction cannot erase any of them.
    const float keep = __fsub_rn(1.0f, fg);
    const float old = __fmul_rn(keep, h[row * c + i]);
    const float added = __fmul_rn(gg, m[row * c + i]);
    out[row * c + i] = __fadd_rn(old, added);
}

}  // namespace ink2l

extern "C" __global__ void __launch_bounds__(256)
    tf_ink2_loop_messages(const uint16_t* __restrict__ bank0, const uint16_t* __restrict__ bank1,
                          const float* __restrict__ qm, const float* __restrict__ qkv, float* __restrict__ out,
                          int rows, int core_layers, int c, float eps) {
    ink2l::messages(bank0, bank1, qm, qkv, out, rows, core_layers, c, eps);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_ink2_loop_gate(const float* __restrict__ h, const float* __restrict__ m, const uint16_t* __restrict__ down,
                      const uint16_t* __restrict__ forget, const uint16_t* __restrict__ gain, float* __restrict__ out,
                      int rows, int c, float eps) {
    (void)rows;
    ink2l::gate(h, m, down, forget, gain, out, c, eps);
}

// Gate down: grid (rows, 32 rank pairs). Gate up: grid (rows, c / 64); it may write `out` in place of h.
extern "C" __global__ void __launch_bounds__(256)
    tf_ink2_loop_gate_down(const float* __restrict__ h, const float* __restrict__ m, const uint16_t* __restrict__ down,
                           uint16_t* __restrict__ zeta, int c, float eps) {
    ink2l::gateDown(h, m, down, zeta, c, eps);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_ink2_loop_gate_down_prompt(const float* __restrict__ h, const float* __restrict__ m,
                                  const uint16_t* __restrict__ down, uint16_t* __restrict__ zeta, int c, float eps) {
    ink2l::gateDownPrompt(h, m, down, zeta, c, eps);
}

extern "C" __global__ void __launch_bounds__(64)
    tf_ink2_loop_gate_up(const float* h, const float* __restrict__ m, const uint16_t* __restrict__ zeta,
                         const uint16_t* __restrict__ forget, const uint16_t* __restrict__ gain, float* out, int c) {
    ink2l::gateUp(h, m, zeta, forget, gain, out, c);
}

// A message site's gates, one launch a half: role z has its own state, message, weights, zeta and output.
struct GateRoles {
    const float* h[3];
    const float* m[3];
    const uint16_t* down[3];
    uint16_t* zeta[3];
    const uint16_t* forget[3];
    const uint16_t* gain[3];
    float* out[3];
    int c;
    float eps;
};

extern "C" __global__ void __launch_bounds__(256) tf_ink2_loop_gate_down_roles(const GateRoles r) {
    const int z = blockIdx.z;
    ink2l::gateDown(r.h[z], r.m[z], r.down[z], r.zeta[z], r.c, r.eps);
}

extern "C" __global__ void __launch_bounds__(256) tf_ink2_loop_gate_down_prompt_roles(const GateRoles r) {
    ink2l::gateDownPrompt(r.h[blockIdx.z], r.m[blockIdx.z], r.down[blockIdx.z], r.zeta[blockIdx.z], r.c, r.eps);
}

extern "C" __global__ void __launch_bounds__(64) tf_ink2_loop_gate_up_roles(const GateRoles r) {
    const int z = blockIdx.z;
    ink2l::gateUp(r.h[z], r.m[z], r.zeta[z], r.forget[z], r.gain[z], r.out[z], r.c);
}

// Mini QKV launch uses three independently normalized inputs; other kernels and cache/partial layouts are unchanged.
extern "C" __global__ void __launch_bounds__(256)
    tf_ink2_loop_project_qkv(const uint16_t* __restrict__ uq, const uint16_t* __restrict__ uk,
                             const uint16_t* __restrict__ uv, const uint16_t* __restrict__ wq,
                             const uint16_t* __restrict__ wk, const uint16_t* __restrict__ wv,
                             uint16_t* __restrict__ raw_q, uint16_t* __restrict__ raw_k,
                             uint16_t* __restrict__ raw_v, int rows, int c, int q_width, int kv_width) {
    constexpr int kRows = 16, kOutputs = 16, kSlice = 32;
    __shared__ uint16_t sx[kRows * kSlice], sw[kOutputs * kSlice];
    const int role = blockIdx.z;  // q=0, k=1, v=2
    const int width = role == 0 ? q_width : kv_width;
    const int row0 = static_cast<int>(blockIdx.x) * kRows;
    const int j0 = static_cast<int>(blockIdx.y) * kOutputs;
    if (j0 >= width) return;
    const uint16_t* x = role == 0 ? uq : role == 1 ? uk : uv;
    const uint16_t* w = role == 0 ? wq : role == 1 ? wk : wv;
    const int tr = threadIdx.x / kOutputs, tj = threadIdx.x % kOutputs;
    const int row = row0 + tr, j = j0 + tj;
    float sum = 0.0f;
    // A block reuses each normalized tile for 16 outputs and each weight tile for 16 prompt rows.
    for (int k0 = 0; k0 < c; k0 += kSlice) {
        for (int e = threadIdx.x; e < kRows * kSlice; e += blockDim.x) {
            const int r = e / kSlice, k = k0 + e % kSlice;
            sx[e] = row0 + r < rows && k < c ? x[static_cast<size_t>(row0 + r) * c + k] : 0;
            sw[e] = j0 + r < width && k < c ? w[static_cast<size_t>(j0 + r) * c + k] : 0;
        }
        __syncthreads();
        for (int k = 0; k < kSlice && k0 + k < c; ++k)
            sum = __fmaf_rn(ink2l::bf(sx[tr * kSlice + k]), ink2l::bf(sw[tj * kSlice + k]), sum);
        __syncthreads();
    }
    uint16_t* out = role == 0 ? raw_q : role == 1 ? raw_k : raw_v;
    if (row < rows && j < width) out[static_cast<size_t>(row) * width + j] = ink2l::tobf(sum);
}

namespace ink2l {

// Decode QKV, rows <= R, c % 64 == 0: a warp stages 32 weight rows in 64-column tiles, a thread sums one row in order.
template <int R>
__device__ __forceinline__ void qkvRows(const uint16_t* __restrict__ uq, const uint16_t* __restrict__ uk,
                                        const uint16_t* __restrict__ uv, const uint16_t* __restrict__ wq,
                                        const uint16_t* __restrict__ wk, const uint16_t* __restrict__ wv,
                                        uint16_t* __restrict__ raw_q, uint16_t* __restrict__ raw_k,
                                        uint16_t* __restrict__ raw_v, int rows, int c, int q_width, int kv_width) {
    constexpr int kStride = 72;  // 64 columns + 8: a thread's 16-byte row reads fall in distinct banks
    __shared__ __align__(16) uint16_t ws[32 * kStride];
    __shared__ __align__(16) uint16_t xs[R * 64];
    const int role = blockIdx.y;  // q=0, k=1, v=2
    const int width = role == 0 ? q_width : kv_width;
    const int j0 = static_cast<int>(blockIdx.x) * 32;
    if (j0 >= width) return;
    const int lane = threadIdx.x;
    const uint16_t* x = role == 0 ? uq : role == 1 ? uk : uv;
    const uint16_t* w = role == 0 ? wq : role == 1 ? wk : wv;
    float sum[R];
#pragma unroll
    for (int r = 0; r < R; ++r) sum[r] = 0.0f;
    // Lane l loads 16 bytes e = l + 32 i of the tile: row e / 8, columns 8 (e % 8) on.
    uint4 next[8];
    auto load = [&](int k0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = lane + 32 * i, row = j0 + (e >> 3);
            next[i] = row < width ? __ldg(reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * c + k0) + (e & 7))
                                  : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    load(0);
    for (int k0 = 0; k0 < c; k0 += 64) {
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = lane + 32 * i;
            *reinterpret_cast<uint4*>(&ws[(e >> 3) * kStride + 8 * (e & 7)]) = next[i];
        }
        for (int e = lane; e < rows * 8; e += 32)
            *reinterpret_cast<uint4*>(&xs[8 * e]) =
                __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(e >> 3) * c + k0) + (e & 7));
        __syncwarp();
        if (k0 + 64 < c) load(k0 + 64);
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const uint4 wv8 = *reinterpret_cast<const uint4*>(&ws[lane * kStride + 8 * m]);
            const uint32_t ww[4] = {wv8.x, wv8.y, wv8.z, wv8.w};
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (r >= rows) break;
                const uint4 xv8 = *reinterpret_cast<const uint4*>(&xs[r * 64 + 8 * m]);
                const uint32_t xx[4] = {xv8.x, xv8.y, xv8.z, xv8.w};
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const float xf = bf(static_cast<uint16_t>(xx[t >> 1] >> (16 * (t & 1))));
                    const float wf = bf(static_cast<uint16_t>(ww[t >> 1] >> (16 * (t & 1))));
                    sum[r] = __fmaf_rn(xf, wf, sum[r]);
                }
            }
        }
    }
    const int j = j0 + lane;
    if (j >= width) return;
    uint16_t* out = role == 0 ? raw_q : role == 1 ? raw_k : raw_v;
#pragma unroll
    for (int r = 0; r < R; ++r)
        if (r < rows) out[static_cast<size_t>(r) * width + j] = tobf(sum[r]);
}

}  // namespace ink2l

#define TF_INK2_QKV_ROWS(NAME, R)                                                                                    \
    extern "C" __global__ void __launch_bounds__(32)                                                                 \
        NAME(const uint16_t* __restrict__ uq, const uint16_t* __restrict__ uk, const uint16_t* __restrict__ uv,     \
             const uint16_t* __restrict__ wq, const uint16_t* __restrict__ wk, const uint16_t* __restrict__ wv,     \
             uint16_t* __restrict__ raw_q, uint16_t* __restrict__ raw_k, uint16_t* __restrict__ raw_v, int rows,     \
             int c, int q_width, int kv_width) {                                                                     \
        ink2l::qkvRows<R>(uq, uk, uv, wq, wk, wv, raw_q, raw_k, raw_v, rows, c, q_width, kv_width);                 \
    }
// Names spelled out for the kernel_symbols test: tf_ink2_loop_qkv_rows1 tf_ink2_loop_qkv_rows4 tf_ink2_loop_qkv_rows16
TF_INK2_QKV_ROWS(tf_ink2_loop_qkv_rows1, 1)
TF_INK2_QKV_ROWS(tf_ink2_loop_qkv_rows4, 4)
TF_INK2_QKV_ROWS(tf_ink2_loop_qkv_rows16, 16)

// Prompt QKV, rows > 128, c % 32 == 0: 128x64 tiles, a thread 8 rows x 4 outputs, each one fmaf chain over k in order
extern "C" __global__ void __launch_bounds__(256)
    tf_ink2_loop_project_qkv_prompt(const uint16_t* __restrict__ uq, const uint16_t* __restrict__ uk,
                                    const uint16_t* __restrict__ uv, const uint16_t* __restrict__ wq,
                                    const uint16_t* __restrict__ wk, const uint16_t* __restrict__ wv,
                                    uint16_t* __restrict__ raw_q, uint16_t* __restrict__ raw_k,
                                    uint16_t* __restrict__ raw_v, int rows, int c, int q_width, int kv_width) {
    constexpr int kRows = 128, kOuts = 64, kSlice = 32;
    __shared__ __align__(16) float xs[kSlice][kRows];
    __shared__ __align__(16) float ws[kSlice][kOuts];
    const int role = blockIdx.z;  // q=0, k=1, v=2
    const int width = role == 0 ? q_width : kv_width;
    const int row0 = static_cast<int>(blockIdx.x) * kRows;
    const int j0 = static_cast<int>(blockIdx.y) * kOuts;
    if (j0 >= width) return;
    const uint16_t* x = role == 0 ? uq : role == 1 ? uk : uv;
    const uint16_t* w = role == 0 ? wq : role == 1 ? wk : wv;
    const int t = threadIdx.x, tj = t % 16, tr = t / 16;
    // staging: x as 512 16-byte pieces (2 a thread), w as 256 (1 a thread); a row's 32 columns are 4 pieces
    uint4 px[2], pw;
    auto fetch = [&](int k0) {
        for (int i = 0; i < 2; ++i) {
            const int e = t + 256 * i, r = row0 + e / 4;
            px[i] = r < rows ? __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(r) * c + k0) + e % 4)
                             : make_uint4(0, 0, 0, 0);
        }
        const int j = j0 + t / 4;
        pw = j < width ? __ldg(reinterpret_cast<const uint4*>(w + static_cast<size_t>(j) * c + k0) + t % 4)
                       : make_uint4(0, 0, 0, 0);
    };
    auto put = [](auto& tile, int k, int r, uint4 v) {  // 8 bf16 columns k..k+7 of tile row r, widened
        const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int q = 0; q < 8; ++q) tile[k + q][r] = ink2l::bf(static_cast<uint16_t>(u[q >> 1] >> (16 * (q & 1))));
    };
    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    fetch(0);
    for (int k0 = 0; k0 < c; k0 += kSlice) {
        __syncthreads();
        for (int i = 0; i < 2; ++i) {
            const int e = t + 256 * i;
            put(xs, 8 * (e % 4), e / 4, px[i]);
        }
        put(ws, 8 * (t % 4), t / 4, pw);
        __syncthreads();
        if (k0 + kSlice < c) fetch(k0 + kSlice);
#pragma unroll 8
        for (int k = 0; k < kSlice; ++k) {
            const float4 a0 = *reinterpret_cast<const float4*>(&xs[k][8 * tr]);
            const float4 a1 = *reinterpret_cast<const float4*>(&xs[k][8 * tr + 4]);
            const float4 b = *reinterpret_cast<const float4*>(&ws[k][4 * tj]);
            const float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = __fmaf_rn(a[i], bv[j], acc[i][j]);
        }
    }
    uint16_t* out = role == 0 ? raw_q : role == 1 ? raw_k : raw_v;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = row0 + 8 * tr + i;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = j0 + 4 * tj + j;
            if (row < rows && col < width) out[static_cast<size_t>(row) * width + col] = ink2l::tobf(acc[i][j]);
        }
    }
}

// Global dynamic taps: dot in FP32, store as BF16, and widen to FP32 before the convolution.
extern "C" __global__ void __launch_bounds__(256)
    tf_ink2_loop_round_bf16(const float* __restrict__ in, float* __restrict__ out, long long n) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = ink2l::bf(ink2l::tobf(in[i]));
}

// sm_72 Tensor Core gate (HMMA.884) + vectorized decode gate.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
namespace ink2l_tc {

__device__ __forceinline__ __half2 bf2_to_h2(uint32_t packed_bf16) {
    const float f0 = ink2l::bf(static_cast<uint16_t>(packed_bf16 & 0xffffu));
    const float f1 = ink2l::bf(static_cast<uint16_t>(packed_bf16 >> 16));
    return __floats2half2_rn(f0, f1);
}

}  // namespace ink2l_tc
#endif

extern "C" __global__ void __launch_bounds__(256)
    tf_ink2_loop_gate_norm_sm72(const float* __restrict__ h, const float* __restrict__ m,
                                 uint16_t* __restrict__ hm_norm_h16, int rows, int c, float eps) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    using namespace ink2l;
    __shared__ float sh[2 * 32];
    __shared__ float inv_h, inv_m;
    const size_t row = blockIdx.x;
    if (row >= static_cast<size_t>(rows)) return;
    const float* hr = h + row * c;
    const float* mr = m + row * c;
    float ss[2] = {0.0f, 0.0f};
    if ((c & 3) == 0) {
        const float4* h4 = reinterpret_cast<const float4*>(hr);
        const float4* m4 = reinterpret_cast<const float4*>(mr);
        for (int i4 = threadIdx.x; i4 < (c >> 2); i4 += blockDim.x) {
            const float4 hv = __ldg(h4 + i4);
            const float4 mv = __ldg(m4 + i4);
            ss[0] += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
            ss[1] += mv.x * mv.x + mv.y * mv.y + mv.z * mv.z + mv.w * mv.w;
        }
    } else {
        for (int i = threadIdx.x; i < c; i += blockDim.x) {
            ss[0] += hr[i] * hr[i];
            ss[1] += mr[i] * mr[i];
        }
    }
    blockSums<2>(ss, sh);
    if (threadIdx.x == 0) {
        inv_h = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], static_cast<float>(c)), eps));
        inv_m = rsqrtf(__fadd_rn(__fdiv_rn(ss[1], static_cast<float>(c)), eps));
    }
    __syncthreads();
    __half* dst = reinterpret_cast<__half*>(hm_norm_h16) + row * (2 * c);
    if ((c & 3) == 0) {
        const float4* h4 = reinterpret_cast<const float4*>(hr);
        const float4* m4 = reinterpret_cast<const float4*>(mr);
        __half2* dh2 = reinterpret_cast<__half2*>(dst);
        __half2* dm2 = reinterpret_cast<__half2*>(dst + c);
        for (int i4 = threadIdx.x; i4 < (c >> 2); i4 += blockDim.x) {
            const float4 hv = __ldg(h4 + i4);
            const float4 mv = __ldg(m4 + i4);
            dh2[2 * i4 + 0] = __floats2half2_rn(bfr(hv.x * inv_h), bfr(hv.y * inv_h));
            dh2[2 * i4 + 1] = __floats2half2_rn(bfr(hv.z * inv_h), bfr(hv.w * inv_h));
            dm2[2 * i4 + 0] = __floats2half2_rn(bfr(mv.x * inv_m), bfr(mv.y * inv_m));
            dm2[2 * i4 + 1] = __floats2half2_rn(bfr(mv.z * inv_m), bfr(mv.w * inv_m));
        }
    } else {
        for (int i = threadIdx.x; i < c; i += blockDim.x) {
            dst[i] = __float2half_rn(bfr(hr[i] * inv_h));
            dst[c + i] = __float2half_rn(bfr(mr[i] * inv_m));
        }
    }
#else
    (void)h; (void)m; (void)hm_norm_h16; (void)rows; (void)c; (void)eps;
#endif
}

extern "C" __global__ void __launch_bounds__(128)
    tf_ink2_loop_gate_down_tc_sm72(const uint16_t* __restrict__ hm_norm_h16,
                                    const uint16_t* __restrict__ down_bf16,
                                    uint16_t* __restrict__ zeta_bf16, int rows, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    using namespace nvcuda;
    constexpr int BM = 64, BN = 64, BK = 64, LD = 72;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1, wn = warp & 1;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    if (m0 >= rows) return;
    const int K = 2 * c;

    __shared__ union {
        struct {
            __align__(16) __half sx[BM * LD];
            __align__(16) __half sw[BN * LD];
        } tile;
        __align__(16) float sc[4][256];
    } smem;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(fc[i][j], 0.0f);

    const __half* hm = reinterpret_cast<const __half*>(hm_norm_h16);
    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int e = tid; e < (BM * BK) / 8; e += 128) {
            const int r = e >> 3, c8 = (e & 7) << 3;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (m0 + r < rows && k0 + c8 < K) {
                v = __ldg(reinterpret_cast<const uint4*>(hm + static_cast<size_t>(m0 + r) * K + k0 + c8));
            }
            *reinterpret_cast<uint4*>(&smem.tile.sx[r * LD + c8]) = v;
        }
        for (int e = tid; e < (BN * BK) / 8; e += 128) {
            const int r = e >> 3, c8 = (e & 7) << 3;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (k0 + c8 < K) {
                v = __ldg(reinterpret_cast<const uint4*>(down_bf16 + static_cast<size_t>(r) * K + k0 + c8));
            }
            __half2* dst = reinterpret_cast<__half2*>(&smem.tile.sw[r * LD + c8]);
            dst[0] = ink2l_tc::bf2_to_h2(v.x);
            dst[1] = ink2l_tc::bf2_to_h2(v.y);
            dst[2] = ink2l_tc::bf2_to_h2(v.z);
            dst[3] = ink2l_tc::bf2_to_h2(v.w);
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(fa[i], &smem.tile.sx[(wm * 32 + i * 16) * LD + ks], LD);
#pragma unroll
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(fb[j], &smem.tile.sw[(wn * 32 + j * 16) * LD + ks], LD);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) wmma::mma_sync(fc[i][j], fa[i], fb[j], fc[i][j]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            wmma::store_matrix_sync(smem.sc[warp], fc[i][j], 16, wmma::mem_row_major);
            __syncwarp();
            const int r_base = m0 + wm * 32 + i * 16;
            const int c_base = wn * 32 + j * 16;
            for (int idx = lane; idx < 256; idx += 32) {
                const int ml = idx >> 4, nl = idx & 15;
                if (r_base + ml < rows) {
                    zeta_bf16[static_cast<size_t>(r_base + ml) * 64 + c_base + nl] = ink2l::tobf(smem.sc[warp][idx]);
                }
            }
            __syncwarp();
        }
    }
#else
    (void)hm_norm_h16; (void)down_bf16; (void)zeta_bf16; (void)rows; (void)c;
#endif
}

extern "C" __global__ void __launch_bounds__(128)
    tf_ink2_loop_gate_up_tc_sm72(const float* __restrict__ h, const float* __restrict__ m,
                                  const uint16_t* __restrict__ zeta_bf16,
                                  const uint16_t* __restrict__ forget_bf16,
                                  const uint16_t* __restrict__ gain_bf16,
                                  float* __restrict__ out, int rows, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    using namespace nvcuda;
    constexpr int BM = 64, BN = 64, BK = 64, LD = 72;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1, wn = warp & 1;
    const int m0 = static_cast<int>(blockIdx.y) * BM;
    const int n0 = static_cast<int>(blockIdx.x) * BN;
    if (m0 >= rows || n0 >= c) return;

    __shared__ union {
        struct {
            __align__(16) __half sz[BM * LD];
            __align__(16) __half sf[BN * LD];
            __align__(16) __half sg[BN * LD];
        } tile;
        struct {
            __align__(16) float scf[4][256];
            __align__(16) float scg[4][256];
        } epi;
    } smem;

    for (int e = tid; e < (BM * BK) / 8; e += 128) {
        const int r = e >> 3, c8 = (e & 7) << 3;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (m0 + r < rows) v = __ldg(reinterpret_cast<const uint4*>(zeta_bf16 + static_cast<size_t>(m0 + r) * 64 + c8));
        __half2* dst = reinterpret_cast<__half2*>(&smem.tile.sz[r * LD + c8]);
        dst[0] = ink2l_tc::bf2_to_h2(v.x);
        dst[1] = ink2l_tc::bf2_to_h2(v.y);
        dst[2] = ink2l_tc::bf2_to_h2(v.z);
        dst[3] = ink2l_tc::bf2_to_h2(v.w);
    }
    for (int e = tid; e < (BN * BK) / 8; e += 128) {
        const int r = e >> 3, c8 = (e & 7) << 3;
        uint4 vf = make_uint4(0, 0, 0, 0), vg = make_uint4(0, 0, 0, 0);
        if (n0 + r < c) {
            vf = __ldg(reinterpret_cast<const uint4*>(forget_bf16 + static_cast<size_t>(n0 + r) * 64 + c8));
            vg = __ldg(reinterpret_cast<const uint4*>(gain_bf16 + static_cast<size_t>(n0 + r) * 64 + c8));
        }
        __half2* df = reinterpret_cast<__half2*>(&smem.tile.sf[r * LD + c8]);
        __half2* dg = reinterpret_cast<__half2*>(&smem.tile.sg[r * LD + c8]);
        df[0] = ink2l_tc::bf2_to_h2(vf.x); df[1] = ink2l_tc::bf2_to_h2(vf.y); df[2] = ink2l_tc::bf2_to_h2(vf.z); df[3] = ink2l_tc::bf2_to_h2(vf.w);
        dg[0] = ink2l_tc::bf2_to_h2(vg.x); dg[1] = ink2l_tc::bf2_to_h2(vg.y); dg[2] = ink2l_tc::bf2_to_h2(vg.z); dg[3] = ink2l_tc::bf2_to_h2(vg.w);
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fcf[2][2], fcg[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            wmma::fill_fragment(fcf[i][j], 0.0f);
            wmma::fill_fragment(fcg[i][j], 0.0f);
        }

#pragma unroll
    for (int ks = 0; ks < 64; ks += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[2];
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fbf[2], fbg[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(fa[i], &smem.tile.sz[(wm * 32 + i * 16) * LD + ks], LD);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            wmma::load_matrix_sync(fbf[j], &smem.tile.sf[(wn * 32 + j * 16) * LD + ks], LD);
            wmma::load_matrix_sync(fbg[j], &smem.tile.sg[(wn * 32 + j * 16) * LD + ks], LD);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                wmma::mma_sync(fcf[i][j], fa[i], fbf[j], fcf[i][j]);
                wmma::mma_sync(fcg[i][j], fa[i], fbg[j], fcg[i][j]);
            }
    }
    __syncthreads();

#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            wmma::store_matrix_sync(smem.epi.scf[warp], fcf[i][j], 16, wmma::mem_row_major);
            wmma::store_matrix_sync(smem.epi.scg[warp], fcg[i][j], 16, wmma::mem_row_major);
            __syncwarp();
            const int r_base = m0 + wm * 32 + i * 16;
            const int c_base = n0 + wn * 32 + j * 16;
            for (int idx = lane; idx < 256; idx += 32) {
                const int ml = idx >> 4, nl = idx & 15;
                const int gm = r_base + ml, gn = c_base + nl;
                if (gm < rows && gn < c) {
                    const float fg = tanhf(smem.epi.scf[warp][idx]);
                    const float gg = tanhf(smem.epi.scg[warp][idx]);
                    const size_t at = static_cast<size_t>(gm) * c + gn;
                    const float keep = __fsub_rn(1.0f, fg);
                    out[at] = __fadd_rn(__fmul_rn(keep, h[at]), __fmul_rn(gg, m[at]));
                }
            }
            __syncwarp();
        }
    }
#else
    (void)h; (void)m; (void)zeta_bf16; (void)forget_bf16; (void)gain_bf16; (void)out; (void)rows; (void)c;
#endif
}

extern "C" __global__ void __launch_bounds__(256)
    tf_ink2_loop_gate_down_decode_sm72(const uint16_t* __restrict__ hm_norm_h16,
                                        const uint16_t* __restrict__ down_bf16,
                                        uint16_t* __restrict__ zeta_bf16, int rows, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int r = static_cast<int>(blockIdx.x) * 8 + warp;
    if (r >= 64) return;
    const int K = 2 * c;
    const __half* hm = reinterpret_cast<const __half*>(hm_norm_h16);
    const uint16_t* wr = down_bf16 + static_cast<size_t>(r) * K;
    float s[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if ((K & 7) == 0) {
        for (int k8 = lane * 8; k8 < K; k8 += 32 * 8) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wr + k8));
            const __half2 wh[4] = {
                ink2l_tc::bf2_to_h2(wv.x),
                ink2l_tc::bf2_to_h2(wv.y),
                ink2l_tc::bf2_to_h2(wv.z),
                ink2l_tc::bf2_to_h2(wv.w),
            };
            for (int row = 0; row < rows; ++row) {
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(hm + static_cast<size_t>(row) * K + k8));
                const __half2* xh = reinterpret_cast<const __half2*>(&xv);
                __half2 acc2 = __hmul2(xh[0], wh[0]);
                acc2 = __hfma2(xh[1], wh[1], acc2);
                acc2 = __hfma2(xh[2], wh[2], acc2);
                acc2 = __hfma2(xh[3], wh[3], acc2);
                const float2 f2 = __half22float2(acc2);
                s[row] += f2.x + f2.y;
            }
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            const float w = ink2l::bf(__ldg(wr + k));
            for (int row = 0; row < rows; ++row) s[row] += __half2float(__ldg(hm + static_cast<size_t>(row) * K + k)) * w;
        }
    }
    for (int row = 0; row < rows; ++row) {
        const float tot = ink2l::warpSum(s[row]);
        if (lane == 0) zeta_bf16[static_cast<size_t>(row) * 64 + r] = ink2l::tobf(tot);
    }
#else
    (void)hm_norm_h16; (void)down_bf16; (void)zeta_bf16; (void)rows; (void)c;
#endif
}

// Coalesced multi-row decode gateUp (1..8 rows): 1 warp per output column, shared weight read across rows.
extern "C" __global__ void __launch_bounds__(256)
    tf_ink2_loop_gate_up_decode_sm72(const float* __restrict__ h, const float* __restrict__ m,
                                      const uint16_t* __restrict__ zeta_bf16,
                                      const uint16_t* __restrict__ forget_bf16,
                                      const uint16_t* __restrict__ gain_bf16, float* out, int rows, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    using namespace ink2l;
    __shared__ float s_z[8][kRank];
    const int tid = threadIdx.x;
    for (int idx = tid; idx < rows * kRank; idx += blockDim.x) {
        s_z[idx >> 6][idx & 63] = bf(zeta_bf16[idx]);
    }
    __syncthreads();

    const int warp = tid >> 5, lane = tid & 31;
    const int i = static_cast<int>(blockIdx.x) * 8 + warp;
    if (i >= c) return;

    const uint32_t fq = __ldg(reinterpret_cast<const uint32_t*>(forget_bf16 + static_cast<size_t>(i) * kRank) + lane);
    const uint32_t gq = __ldg(reinterpret_cast<const uint32_t*>(gain_bf16 + static_cast<size_t>(i) * kRank) + lane);
    const float f0 = bf(static_cast<uint16_t>(fq & 0xffffu));
    const float f1 = bf(static_cast<uint16_t>(fq >> 16));
    const float g0 = bf(static_cast<uint16_t>(gq & 0xffffu));
    const float g1 = bf(static_cast<uint16_t>(gq >> 16));

    for (int row = 0; row < rows; ++row) {
        const float z0 = s_z[row][2 * lane];
        const float z1 = s_z[row][2 * lane + 1];
        const float sf = warpSum(__fmaf_rn(f1, z1, __fmul_rn(f0, z0)));
        const float sg = warpSum(__fmaf_rn(g1, z1, __fmul_rn(g0, z0)));
        if (lane == 0) {
            const float fg = tanhf(sf), gg = tanhf(sg);
            const size_t at = static_cast<size_t>(row) * c + i;
            const float keep = __fsub_rn(1.0f, fg);
            const float old = __fmul_rn(keep, h[at]);
            const float added = __fmul_rn(gg, m[at]);
            out[at] = __fadd_rn(old, added);
        }
    }
#else
    (void)h; (void)m; (void)zeta_bf16; (void)forget_bf16; (void)gain_bf16; (void)out; (void)rows; (void)c;
#endif
}
