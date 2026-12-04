// Inkling 2's DSpark drafter: tap mix, q/k norm + RoPE into the draft caches, block attention, the Markov head.
#include <cstdint>
#include <cuda_bf16.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
#include <cuda_fp16.h>
#endif

#include "common/dspark_pick.cuh"
#include "common/reduce.cuh"

namespace ink2d {

constexpr int kD = 128;
constexpr int kMaxQ = 48;
constexpr int kKT = 32;
constexpr int kChunk = 1024;
constexpr int kMaxRows = 8;

__device__ __forceinline__ float bf(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }

__device__ __forceinline__ uint16_t tobf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }

__device__ __forceinline__ float bfr(float f) { return bf(tobf(f)); }

// One sum over the block in a fixed order: warp shuffles, then warp 0 over the warps' partials.
__device__ __forceinline__ float blockSum(float v, float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = tf_common::warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    const float t = lane < nw ? sh[lane] : 0.0f;
    return __shfl_sync(0xffffffffu, tf_common::warp_sum(t), 0);
}

}  // namespace ink2d

// out[row] = RMSNorm(sum_t alpha[t] * taps[row][t]) * w, the mix in fp32 in tap order (vLLM's mix_rmsnorm).
extern "C" __global__ void __launch_bounds__(512) tf_ink2_dsp_mix(const uint16_t* __restrict__ taps, const float* __restrict__ alpha,
                                                                  const uint16_t* __restrict__ w, uint16_t* __restrict__ out,
                                                                  int taps_n, int C, float eps) {
    using namespace ink2d;
    __shared__ float sh[32];
    const size_t row = blockIdx.x;
    const uint16_t* x = taps + row * taps_n * C;
    if ((C & 7) == 0 && C <= static_cast<int>(blockDim.x) * 8) {
        const int c8 = threadIdx.x * 8;
        float m[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float ss = 0.0f;
        if (c8 < C) {
            for (int t = 0; t < taps_n; ++t) {
                const float at = __ldg(alpha + t);
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(t) * C + c8));
                const uint32_t xu[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    m[2 * q] += bf(static_cast<uint16_t>(xu[q] & 0xffffu)) * at;
                    m[2 * q + 1] += bf(static_cast<uint16_t>(xu[q] >> 16)) * at;
                }
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) ss += m[k] * m[k];
        }
        const float r = rsqrtf(blockSum(ss, sh) / C + eps);
        if (c8 < C) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w + c8));
            const uint32_t wu[4] = {wv.x, wv.y, wv.z, wv.w};
            uint32_t out_u[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint16_t y0 = tobf(m[2 * q] * r * bf(static_cast<uint16_t>(wu[q] & 0xffffu)));
                const uint16_t y1 = tobf(m[2 * q + 1] * r * bf(static_cast<uint16_t>(wu[q] >> 16)));
                out_u[q] = static_cast<uint32_t>(y0) | (static_cast<uint32_t>(y1) << 16);
            }
            *reinterpret_cast<uint4*>(out + row * C + c8) = make_uint4(out_u[0], out_u[1], out_u[2], out_u[3]);
        }
        return;
    }
    float ss = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float m = 0.0f;
        for (int t = 0; t < taps_n; ++t) m += bf(x[t * C + c]) * alpha[t];
        ss += m * m;
    }
    const float r = rsqrtf(blockSum(ss, sh) / C + eps);
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float m = 0.0f;
        for (int t = 0; t < taps_n; ++t) m += bf(x[t * C + c]) * alpha[t];
        out[row * C + c] = tobf(m * r * bf(w[c]));
    }
}

// Unlike core's add-norms: resid stays bf16 (+= fp32 partials in rank order); out = RMSNorm of the unrounded sum * w.
extern "C" __global__ void __launch_bounds__(512) tf_ink2_dsp_addnorm(uint16_t* __restrict__ resid, const float* __restrict__ parts,
                                                                      int nparts, long long part_stride, const uint16_t* __restrict__ w,
                                                                      uint16_t* __restrict__ out, int C, float eps) {
    using namespace ink2d;
    __shared__ float sh[32];
    const size_t row = blockIdx.x;
    if ((C & 7) == 0 && C <= static_cast<int>(blockDim.x) * 8) {
        const int c8 = threadIdx.x * 8;
        float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float ss = 0.0f;
        if (c8 < C) {
            const uint4 rv = *reinterpret_cast<const uint4*>(resid + row * C + c8);
            const uint32_t ru[4] = {rv.x, rv.y, rv.z, rv.w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                v[2 * q] = bf(static_cast<uint16_t>(ru[q] & 0xffffu));
                v[2 * q + 1] = bf(static_cast<uint16_t>(ru[q] >> 16));
            }
            if ((part_stride & 3) == 0) {
                for (int p = 0; p < nparts; ++p) {
                    const float4 p0 = __ldg(reinterpret_cast<const float4*>(parts + p * part_stride + row * C + c8));
                    const float4 p1 = __ldg(reinterpret_cast<const float4*>(parts + p * part_stride + row * C + c8 + 4));
                    v[0] += p0.x; v[1] += p0.y; v[2] += p0.z; v[3] += p0.w;
                    v[4] += p1.x; v[5] += p1.y; v[6] += p1.z; v[7] += p1.w;
                }
            } else {
                for (int k = 0; k < 8; ++k) {
                    float s = 0.0f;
                    for (int p = 0; p < nparts; ++p) s += __ldg(parts + p * part_stride + row * C + c8 + k);
                    v[k] += s;
                }
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) ss += v[k] * v[k];
        }
        const float r = rsqrtf(blockSum(ss, sh) / C + eps);
        if (c8 < C) {
            if (nparts > 0) {
                uint32_t res_u[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    res_u[q] = static_cast<uint32_t>(tobf(v[2 * q])) | (static_cast<uint32_t>(tobf(v[2 * q + 1])) << 16);
                }
                *reinterpret_cast<uint4*>(resid + row * C + c8) = make_uint4(res_u[0], res_u[1], res_u[2], res_u[3]);
            }
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w + c8));
            const uint32_t wu[4] = {wv.x, wv.y, wv.z, wv.w};
            uint32_t out_u[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint16_t y0 = tobf(v[2 * q] * r * bf(static_cast<uint16_t>(wu[q] & 0xffffu)));
                const uint16_t y1 = tobf(v[2 * q + 1] * r * bf(static_cast<uint16_t>(wu[q] >> 16)));
                out_u[q] = static_cast<uint32_t>(y0) | (static_cast<uint32_t>(y1) << 16);
            }
            *reinterpret_cast<uint4*>(out + row * C + c8) = make_uint4(out_u[0], out_u[1], out_u[2], out_u[3]);
        }
        return;
    }
    float ss = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float s = 0.0f;
        for (int p = 0; p < nparts; ++p) s += parts[p * part_stride + row * C + c];
        const float v = bf(resid[row * C + c]) + s;
        ss += v * v;
    }
    const float r = rsqrtf(blockSum(ss, sh) / C + eps);
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float s = 0.0f;
        for (int p = 0; p < nparts; ++p) s += parts[p * part_stride + row * C + c];
        const float v = bf(resid[row * C + c]) + s;
        if (nparts > 0) resid[row * C + c] = tobf(v);
        out[row * C + c] = tobf(v * r * bf(w[c]));
    }
}

struct QkArgs {
    const uint16_t* x;  // bf16 [rows][ld]: q heads, then key heads, then value heads (128 wide each)
    const uint16_t* qw;
    const uint16_t* kw;
    uint16_t* q;   // bf16 [rows][hq][128]
    uint16_t* kc;  // bf16 [ring][hk][128]
    uint16_t* vc;
    long long ld;
    int hq, hk, ring, pos0;
    float eps, theta;
};

// Per (row, head): RMSNorm * weight rounded to bf16, then neox RoPE at pos0 + row; key and value heads to the caches.
extern "C" __global__ void __launch_bounds__(64) tf_ink2_dsp_qk(QkArgs a) {
    using namespace ink2d;
    __shared__ float sh[32];
    const int row = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    const bool isq = h < a.hq;
    const uint16_t* x = a.x + row * a.ld + static_cast<long long>(h) * kD;
    const float x0 = bf(x[i]), x1 = bf(x[i + 64]);
    const float inv = 1.0f / sqrtf(blockSum(x0 * x0 + x1 * x1, sh) / kD + a.eps);
    const uint16_t* w = isq ? a.qw : a.kw;
    const float y0 = bfr(x0 * inv * bf(w[i])), y1 = bfr(x1 * inv * bf(w[i + 64]));
    const int pos = a.pos0 + row;
    const float f = static_cast<float>(pos) * (1.0f / powf(a.theta, static_cast<float>(2 * i) / kD));
    const float co = cosf(f), si = sinf(f);
    const uint16_t o0 = tobf(y0 * co - y1 * si), o1 = tobf(y1 * co + y0 * si);
    if (isq) {
        uint16_t* q = a.q + (static_cast<size_t>(row) * a.hq + h) * kD;
        q[i] = o0;
        q[i + 64] = o1;
        return;
    }
    const int j = h - a.hq;
    const size_t at = (static_cast<size_t>(pos % a.ring) * a.hk + j) * kD;
    a.kc[at + i] = o0;
    a.kc[at + i + 64] = o1;
    const uint16_t* v = a.x + row * a.ld + static_cast<long long>(a.hq + a.hk + j) * kD;
    a.vc[at + i] = v[i];
    a.vc[at + i + 64] = v[i + 64];
}

struct AttnArgs {
    const uint16_t* q;  // bf16 [T][hq][128]
    const uint16_t* kc;  // bf16 [ring][hk][128]
    const uint16_t* vc;
    float* po;   // fp32 [chunks][T * hq][128]: unnormalised sums
    float* pml;  // fp32 [chunks][T * hq][2]: max, total
    int T, hq, hk, ring, lo, hi, c0;
    float scale;
};

// A block's rows against keys [lo, hi], unmasked (the block sees itself whole); a 1,024-key chunk and key head a block.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_dsp_attn(AttnArgs a) {
    using namespace ink2d;
    __shared__ float sq[kMaxQ][kD];
    __shared__ uint16_t sk[kKT][kD + 8];
    __shared__ uint16_t sv[kKT][kD];
    __shared__ float sp[kMaxQ][kKT];
    __shared__ float sm[kMaxQ], sl[kMaxQ], sa[kMaxQ];
    const int j = blockIdx.y, c = a.c0 + blockIdx.x, tid = threadIdx.x;
    const int g = a.hq / a.hk, nq = a.T * g, nqt = a.T * a.hq;
    const int k0 = max(a.lo, c * kChunk), k1 = min(a.hi + 1, (c + 1) * kChunk);
    for (int idx = tid; idx < nq * kD; idx += blockDim.x) {
        const int qi = idx / kD, d = idx % kD;
        sq[qi][d] = bf(a.q[(static_cast<size_t>(qi / g) * a.hq + j * g + qi % g) * kD + d]);
    }
    for (int qi = tid; qi < nq; qi += blockDim.x) {
        sm[qi] = -INFINITY;
        sl[qi] = 0.0f;
    }
    const int d = tid & (kD - 1), half = tid >> 7;
    float o[kMaxQ / 2];
    for (int r = 0; r < kMaxQ / 2; ++r) o[r] = 0.0f;
    __syncthreads();
    for (int kt = k0; kt < k1; kt += kKT) {
        const int nk = min(kKT, k1 - kt);
        for (int idx = tid; idx < nk * kD; idx += blockDim.x) {
            const int kk = idx / kD, dd = idx % kD;
            const size_t at = (static_cast<size_t>((kt + kk) % a.ring) * a.hk + j) * kD + dd;
            sk[kk][dd] = a.kc[at];
            sv[kk][dd] = a.vc[at];
        }
        __syncthreads();
        for (int idx = tid; idx < nq * kKT; idx += blockDim.x) {
            const int qi = idx / kKT, kk = idx % kKT;
            float s = -INFINITY;
            if (kk < nk) {
                s = 0.0f;
                for (int dd = 0; dd < kD; ++dd) s += sq[qi][dd] * bf(sk[kk][dd]);
                s *= a.scale;
            }
            sp[qi][kk] = s;
        }
        __syncthreads();
        for (int qi = tid; qi < nq; qi += blockDim.x) {
            float mx = sm[qi];
            for (int kk = 0; kk < nk; ++kk) mx = fmaxf(mx, sp[qi][kk]);
            const float al = expf(sm[qi] - mx);
            float sum = 0.0f;
            for (int kk = 0; kk < nk; ++kk) {
                const float p = expf(sp[qi][kk] - mx);
                sp[qi][kk] = p;
                sum += p;
            }
            sl[qi] = sl[qi] * al + sum;
            sm[qi] = mx;
            sa[qi] = al;
        }
        __syncthreads();
        for (int r = 0; r < kMaxQ / 2; ++r) {
            const int qi = half * (kMaxQ / 2) + r;
            if (qi >= nq) break;
            float acc = o[r] * sa[qi];
            for (int kk = 0; kk < nk; ++kk) acc += sp[qi][kk] * bf(sv[kk][d]);
            o[r] = acc;
        }
        __syncthreads();
    }
    for (int r = 0; r < kMaxQ / 2; ++r) {
        const int qi = half * (kMaxQ / 2) + r;
        if (qi >= nq) break;
        const size_t rh = static_cast<size_t>(blockIdx.x) * nqt + (qi / g) * a.hq + j * g + qi % g;
        a.po[rh * kD + d] = o[r];
        if (d == 0) {
            a.pml[rh * 2] = sm[qi];
            a.pml[rh * 2 + 1] = sl[qi];
        }
    }
}

// Each (row, head)'s chunks folded in order: out bf16 [T][hq][128].
extern "C" __global__ void __launch_bounds__(128) tf_ink2_dsp_merge(const float* __restrict__ po, const float* __restrict__ pml,
                                                                    int chunks, int nqt, uint16_t* __restrict__ out) {
    using namespace ink2d;
    const size_t rh = blockIdx.x;
    const int d = threadIdx.x;
    float mx = -INFINITY;
    for (int c = 0; c < chunks; ++c) mx = fmaxf(mx, pml[(c * nqt + rh) * 2]);
    float l = 0.0f, acc = 0.0f;
    for (int c = 0; c < chunks; ++c) {
        const float m = pml[(c * nqt + rh) * 2];
        const float wt = m == -INFINITY ? 0.0f : expf(m - mx);
        l += pml[(c * nqt + rh) * 2 + 1] * wt;
        acc += po[(c * nqt + rh) * kD + d] * wt;
    }
    out[rh * kD + d] = tobf(acc / l);
}

// The Markov head's context: out fp32 [rows][3R] = bias + rnn_proj[:, 2R:] . [hidden_row, f_rnn], a warp an output.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_dsp_ctx(const uint16_t* __restrict__ hidden, const uint16_t* __restrict__ frnn,
                                                                  const uint16_t* __restrict__ W, const uint16_t* __restrict__ bias,
                                                                  float* __restrict__ out, int rows, int C, int R) {
    using namespace ink2d;
    const int o = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (o >= 3 * R) return;
    const uint16_t* w = W + static_cast<size_t>(o) * (2 * R + 2 * C) + 2 * R;
    float acc[kMaxRows];
    for (int r = 0; r < kMaxRows; ++r) acc[r] = 0.0f;
    for (int k = lane; k < 2 * C; k += 32) {
        const float wk = bf(w[k]);
        if (k < C) {
            for (int r = 0; r < kMaxRows; ++r)
                if (r < rows) acc[r] += wk * bf(hidden[static_cast<size_t>(r) * C + k]);
        } else {
            const float f = wk * bf(frnn[k - C]);
            for (int r = 0; r < kMaxRows; ++r) acc[r] += f;
        }
    }
    for (int r = 0; r < kMaxRows; ++r) {
        const float s = tf_common::warp_sum(acc[r]);
        if (lane == 0 && r < rows) out[static_cast<size_t>(r) * 3 * R + o] = s + bf(bias[o]);
    }
}

// One recurrence step (one block, R threads): raw = ctx + rnn_proj[:, :2R] . [state, w1[prev]]; gated as the bf16 ops.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_dsp_rnn(const float* __restrict__ ctx, const uint16_t* __restrict__ W,
                                                                  const uint16_t* __restrict__ w1, const int* __restrict__ walk, int j,
                                                                  uint16_t* __restrict__ state, uint16_t* __restrict__ latent, int R, int C) {
    using namespace ink2d;
    __shared__ float in[512];
    __shared__ float raw[768];
    const int c = threadIdx.x, lane = c & 31, wp = c >> 5, nw = blockDim.x >> 5;
    const size_t prev = static_cast<size_t>(walk[j]);
    in[c] = bf(state[c]);
    in[R + c] = bf(w1[prev * R + c]);
    __syncthreads();
    const int ld = 2 * R + 2 * C;
    for (int o = wp; o < 3 * R; o += nw) {
        float s = 0.0f;
        for (int k = lane; k < 2 * R; k += 32) s += bf(W[static_cast<size_t>(o) * ld + k]) * in[k];
        s = tf_common::warp_sum(s);
        if (lane == 0) raw[o] = s + ctx[o];
    }
    __syncthreads();
    const float gate = bfr(1.0f / (1.0f + expf(-bfr(raw[c]))));
    const float cand = bfr(tanhf(bfr(raw[R + c])));
    const float keep = bfr(gate * in[c]);
    const float upd = bfr(bfr(1.0f - gate) * cand);
    state[c] = tobf(keep + upd);
    latent[c] = tobf(tanhf(bfr(raw[2 * R + c])));
}

// A step's logits over this rank's vocabulary: softcap(bf16(base + bf16(fold_bias + fold . latent))), -inf past valid.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_dsp_vocab(const uint16_t* __restrict__ base, const uint16_t* __restrict__ latent,
                                                                    const uint16_t* __restrict__ fold, const uint16_t* __restrict__ fbias,
                                                                    float cap, int valid, int nv, float* __restrict__ out) {
    using namespace ink2d;
    const int v = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (v >= nv) return;
    const uint16_t* f = fold + static_cast<size_t>(v) * 256;
    float s = 0.0f;
    for (int k = lane; k < 256; k += 32) s += bf(latent[k]) * bf(f[k]);
    s = tf_common::warp_sum(s);
    if (lane != 0) return;
    const float b = bfr(s + bf(fbias[v]));
    const float x = bfr(bf(base[v]) + b);
    out[v] = v < valid ? bfr(tanhf(x / cap) * cap) : -INFINITY;
}

// tf_ink2_dsp_vocab for `rows` streams at once (base rows base_ld apart): each fold row read once, sums as its order.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_dsp_vocab_rows(const uint16_t* __restrict__ base, long long base_ld,
                                                                         const uint16_t* __restrict__ latent,
                                                                         const uint16_t* __restrict__ fold,
                                                                         const uint16_t* __restrict__ fbias, float cap, int valid,
                                                                         int nv, int rows, float* __restrict__ out) {
    using namespace ink2d;
    const int v = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (v >= nv) return;
    const uint16_t* f = fold + static_cast<size_t>(v) * 256;
    float w[8];
    for (int q = 0; q < 8; ++q) w[q] = bf(f[lane + 32 * q]);
    const float fb = bf(fbias[v]);
    for (int r = 0; r < rows; ++r) {
        const uint16_t* lt = latent + static_cast<size_t>(r) * 256;
        float s = 0.0f;
        for (int q = 0; q < 8; ++q) s += bf(lt[lane + 32 * q]) * w[q];
        s = tf_common::warp_sum(s);
        if (lane == 0) {
            const float b = bfr(s + fb);
            const float x = bfr(bf(base[r * base_ld + v]) + b);
            out[static_cast<size_t>(r) * nv + v] = v < valid ? bfr(tanhf(x / cap) * cap) : -INFINITY;
        }
    }
}

// tf_ink2_dsp_pick_merge for `rows` streams, a block a stream: rank q's pick of row r at (q * rows + r) * 16 bytes.
extern "C" __global__ void tf_ink2_dsp_pick_rows(const unsigned char* __restrict__ picks, int world, int rows,
                                                 int* __restrict__ walk, int T, int j) {
    const int r = blockIdx.x;
    tf_common::dspark_pick<0x7fffffff>(picks + (size_t)r * 16, world, rows * 16, walk + (size_t)r * T, j);
}

// The ranks' (value, id) picks to walk[j + 1]: MiniMax M3's merge, with 0x7fffffff when no value beats -Inf.
extern "C" __global__ void tf_ink2_dsp_pick_merge(const unsigned char* __restrict__ picks, int world, int stride,
                                                  int* __restrict__ walk, int j) {
    tf_common::dspark_pick<0x7fffffff>(picks, world, stride, walk, j);
}

// Mini-only bridge: copy a target visit row into its interleaved four-tap block.
extern "C" __global__ void tf_ink2_mini_tap(const uint16_t* src, uint16_t* taps, int rows, int channel, int width) {
    const int row = blockIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows && col < width) taps[(static_cast<size_t>(row) * 4 + channel) * width + col] =
        src[static_cast<size_t>(row) * width + col];
}

// Mini's hidden_out cannot use DSpark's vocabulary fold: its output goes through the target unembedding.
extern "C" __global__ void tf_ink2_mini_hidden(const uint16_t* y, long long ystride,
                                               const uint16_t* latent, const uint16_t* w,
                                               const uint16_t* bias, uint16_t* out, int width, int rank) {
    const int stream = blockIdx.y;
    if ((rank & 7) == 0 && rank <= 256) {
        __shared__ float s_lat[256];
        for (int r = threadIdx.x; r < rank; r += blockDim.x) {
            s_lat[r] = ink2d::bf(__ldg(latent + static_cast<size_t>(stream) * rank + r));
        }
        __syncthreads();
        for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < width; c += gridDim.x * blockDim.x) {
            float v = ink2d::bf(__ldg(y + static_cast<size_t>(stream) * ystride + c)) + ink2d::bf(__ldg(bias + c));
            const uint16_t* wr = w + static_cast<size_t>(c) * rank;
            for (int r = 0; r < rank; r += 8) {
                const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wr + r));
                const uint32_t wu[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    v += ink2d::bf(static_cast<uint16_t>(wu[q] & 0xffffu)) * s_lat[r + 2 * q];
                    v += ink2d::bf(static_cast<uint16_t>(wu[q] >> 16)) * s_lat[r + 2 * q + 1];
                }
            }
            out[static_cast<size_t>(stream) * width + c] = ink2d::tobf(v);
        }
        return;
    }
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < width; c += gridDim.x * blockDim.x) {
        float v = ink2d::bf(y[static_cast<size_t>(stream) * ystride + c]) + ink2d::bf(bias[c]);
        for (int r = 0; r < rank; ++r)
            v += ink2d::bf(w[static_cast<size_t>(c) * rank + r]) *
                 ink2d::bf(latent[static_cast<size_t>(stream) * rank + r]);
        out[static_cast<size_t>(stream) * width + c] = ink2d::tobf(v);
    }
}

#include "inkling2/dspark_many.cuh"

// Transpose BF16 [rows, cols] -> [cols, rows] once at DSpark factored head setup.
extern "C" __global__ void tf_ink2_dsp_transpose_bf16(const uint16_t* __restrict__ in, uint16_t* __restrict__ out,
                                                      int rows, int cols) {
    __shared__ uint16_t tile[32][33];
    const int x = static_cast<int>(blockIdx.x) * 32 + threadIdx.x;
    const int y0 = static_cast<int>(blockIdx.y) * 32;
    for (int dy = threadIdx.y; dy < 32; dy += blockDim.y) {
        const int y = y0 + dy;
        tile[dy][threadIdx.x] = (y < rows && x < cols) ? __ldg(in + static_cast<size_t>(y) * cols + x) : 0;
    }
    __syncthreads();
    const int tx = static_cast<int>(blockIdx.y) * 32 + threadIdx.x;
    const int ty0 = static_cast<int>(blockIdx.x) * 32;
    for (int dy = threadIdx.y; dy < 32; dy += blockDim.y) {
        const int ty = ty0 + dy;
        if (ty < cols && tx < rows) out[static_cast<size_t>(ty) * rows + tx] = tile[threadIdx.x][dy];
    }
}

// Transpose + row-quantize BF16 Phi^T [rank, valid] (rank=256) into INT8 [valid, rank] + FP32 scale [valid].
extern "C" __global__ void __launch_bounds__(256)
tf_ink2_dsp_transpose_quant_phi_i8(const uint16_t* __restrict__ phi_t, int8_t* __restrict__ phi_i8,
                                   float* __restrict__ phi_sc, int valid, int rank) {
    using namespace ink2d;
    __shared__ float s_phi[256][33];
    const int v0 = static_cast<int>(blockIdx.x) * 32;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;

    for (int r = warp; r < rank; r += 8) {
        const int v = v0 + lane;
        s_phi[r][lane] = (v < valid) ? bf(__ldg(phi_t + static_cast<size_t>(r) * valid + v)) : 0.0f;
    }
    __syncthreads();

    for (int v_loc = warp; v_loc < 32; v_loc += 8) {
        const int v = v0 + v_loc;
        if (v >= valid) break;
        float vals[8];
        float amax = 0.0f;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const float x = s_phi[q * 32 + lane][v_loc];
            vals[q] = x;
            amax = fmaxf(amax, fabsf(x));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float sc = (amax > 1e-30f) ? (amax / 127.0f) : 1.0f;
        const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
        if (lane == 0) phi_sc[v] = sc;
        int8_t* dst = phi_i8 + static_cast<size_t>(v) * rank;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            int iv = __float2int_rn(vals[q] * inv);
            iv = max(-127, min(127, iv));
            dst[q * 32 + lane] = static_cast<int8_t>(iv);
        }
    }
}

namespace ink2d {
__device__ __forceinline__ void online_softmax_step(float logit, int idx, float& m, int& bi, float& sum_exp) {
    if (ink2m::better(logit, idx, m, bi)) {
        const float scale_old = (bi == 0x7fffffff || m == -INFINITY) ? 0.0f : expf(m - logit);
        sum_exp = (logit == -INFINITY) ? 0.0f : (sum_exp * scale_old + 1.0f);
        m = logit;
        bi = idx;
    } else if (logit > -INFINITY) {
        sum_exp += expf(logit - m);
    }
}

__device__ __forceinline__ void online_softmax_merge(float om, int oi, float osum, float& m, int& bi, float& sum_exp) {
    if (om == -INFINITY && oi == 0x7fffffff) return;
    if (ink2m::better(om, oi, m, bi)) {
        const float scale_old = (bi == 0x7fffffff || m == -INFINITY) ? 0.0f : expf(m - om);
        sum_exp = (om == -INFINITY) ? 0.0f : (sum_exp * scale_old + osum);
        m = om;
        bi = oi;
    } else if (om > -INFINITY) {
        sum_exp += osum * expf(om - m);
    }
}
}  // namespace ink2d

// Fused DSpark factored logits + softcap + greedy argmax + exact softmax sum_exp partial reduction (zero logits DRAM).
extern "C" __global__ void __launch_bounds__(256)
tf_ink2_dsp_final_logits_i8_stage1(const uint16_t* __restrict__ base, const int8_t* __restrict__ phi_i8,
                                   const float* __restrict__ phi_sc, const float* __restrict__ beta,
                                   const uint16_t* __restrict__ latent, float cap, int valid,
                                   long long base_ld, int blocks_v, float4* __restrict__ partials) {
    using namespace ink2d;
    __shared__ float s_lat_f[256];
    __shared__ int32_t s_lat_i8[64];
    __shared__ float s_lat_sc;
    __shared__ float s_m[16];
    __shared__ int s_bi[16];
    __shared__ float s_sum[16];
    __shared__ float s_wm[8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int stream = static_cast<int>(blockIdx.y);

    const float lf = bf(__ldg(latent + static_cast<size_t>(stream) * 256 + tid));
    s_lat_f[tid] = lf;
    float amax = fabsf(lf);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if (lane == 0) s_wm[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float bm = (lane < 8) ? s_wm[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, o));
        if (lane == 0) s_lat_sc = (bm > 1e-30f) ? (bm / 127.0f) : 1.0f;
        s_wm[0] = (bm > 1e-30f) ? (127.0f / bm) : 0.0f;
    }
    __syncthreads();
    const float lat_inv = s_wm[0];
    const float lat_sc = s_lat_sc;
    if (tid < 64) {
        const float x0 = s_lat_f[tid * 4 + 0];
        const float x1 = s_lat_f[tid * 4 + 1];
        const float x2 = s_lat_f[tid * 4 + 2];
        const float x3 = s_lat_f[tid * 4 + 3];
        auto q8 = [&](float v) -> uint32_t {
            int iv = __float2int_rn(v * lat_inv);
            iv = max(-127, min(127, iv));
            return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(iv)));
        };
        s_lat_i8[tid] = static_cast<int32_t>(q8(x0) | (q8(x1) << 8) | (q8(x2) << 16) | (q8(x3) << 24));
    }
    __syncthreads();

    const int hg = tid >> 4;
    const int hl = tid & 15;
    const unsigned hmask = (hg & 1) ? 0xffff0000u : 0x0000ffffu;
    const int4 lv = *reinterpret_cast<const int4*>(&s_lat_i8[hl * 4]);
    const uint16_t* base_row = base + static_cast<size_t>(stream) * base_ld;

    float hm = -INFINITY;
    int hbi = 0x7fffffff;
    float hsum = 0.0f;

    const int stride_v = blocks_v * 16;
    for (int v = static_cast<int>(blockIdx.x) * 16 + hg; v < valid; v += stride_v) {
        const int4 pv = __ldg(reinterpret_cast<const int4*>(phi_i8 + static_cast<size_t>(v) * 256 + hl * 16));
        int32_t acc = __dp4a(lv.x, pv.x, 0);
        acc = __dp4a(lv.y, pv.y, acc);
        acc = __dp4a(lv.z, pv.z, acc);
        acc = __dp4a(lv.w, pv.w, acc);
        acc += __shfl_xor_sync(hmask, acc, 8);
        acc += __shfl_xor_sync(hmask, acc, 4);
        acc += __shfl_xor_sync(hmask, acc, 2);
        acc += __shfl_xor_sync(hmask, acc, 1);
        if (hl == 0) {
            const float dot = static_cast<float>(acc) * lat_sc * __ldg(phi_sc + v);
            const float raw = bf(__ldg(base_row + v)) + __ldg(beta + v) + dot;
            const float logit = (cap > 0.0f) ? (tanhf(raw / cap) * cap) : raw;
            online_softmax_step(logit, v, hm, hbi, hsum);
        }
    }
    if (hl == 0) {
        s_m[hg] = hm;
        s_bi[hg] = hbi;
        s_sum[hg] = hsum;
    }
    __syncthreads();

    if (tid < 16) {
        float fm = s_m[tid];
        int fbi = s_bi[tid];
        float fsum = s_sum[tid];
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            const float om = __shfl_xor_sync(0x0000ffffu, fm, o);
            const int oi = __shfl_xor_sync(0x0000ffffu, fbi, o);
            const float osum = __shfl_xor_sync(0x0000ffffu, fsum, o);
            if (tid < o) online_softmax_merge(om, oi, osum, fm, fbi, fsum);
        }
        if (tid == 0) {
            partials[static_cast<size_t>(stream) * blocks_v + blockIdx.x] =
                make_float4(fm, __int_as_float(fbi), fsum, 0.0f);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256)
tf_ink2_dsp_final_logits_i8_stage2(const float4* __restrict__ partials, int blocks_v,
                                   int* __restrict__ walk, float* __restrict__ probs,
                                   int T, int step) {
    using namespace ink2d;
    __shared__ float s_m[8];
    __shared__ int s_bi[8];
    __shared__ float s_sum[8];
    const int stream = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;

    float fm = -INFINITY;
    int fbi = 0x7fffffff;
    float fsum = 0.0f;
    for (int i = tid; i < blocks_v; i += blockDim.x) {
        const float4 p = partials[static_cast<size_t>(stream) * blocks_v + i];
        online_softmax_merge(p.x, __float_as_int(p.y), p.z, fm, fbi, fsum);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, fm, o);
        const int oi = __shfl_xor_sync(0xffffffffu, fbi, o);
        const float osum = __shfl_xor_sync(0xffffffffu, fsum, o);
        if (lane < o) online_softmax_merge(om, oi, osum, fm, fbi, fsum);
    }
    if (lane == 0) {
        s_m[warp] = fm;
        s_bi[warp] = fbi;
        s_sum[warp] = fsum;
    }
    __syncthreads();
    if (tid < 8) {
        fm = s_m[tid];
        fbi = s_bi[tid];
        fsum = s_sum[tid];
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float om = __shfl_xor_sync(0x000000ffu, fm, o);
            const int oi = __shfl_xor_sync(0x000000ffu, fbi, o);
            const float osum = __shfl_xor_sync(0x000000ffu, fsum, o);
            if (tid < o) online_softmax_merge(om, oi, osum, fm, fbi, fsum);
        }
        if (tid == 0) {
            walk[static_cast<size_t>(stream) * T + step + 1] = (fbi == 0x7fffffff) ? 0 : fbi;
            probs[static_cast<size_t>(stream) * T + step] = (fsum > 0.0f) ? __fdividef(1.0f, fsum) : 0.0f;
        }
    }
}
