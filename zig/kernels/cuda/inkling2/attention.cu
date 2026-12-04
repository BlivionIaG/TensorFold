// Inkling 2 attention: q/k/v/rel preparation, the relative-bias table, chunked tensor-core attention and the merge.
#include <cstdint>
#include <cuda_bf16.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
#include <cuda_fp16.h>
#include <mma.h>
#endif

#include "common/qmm_frag.cuh"

namespace ink2 {

constexpr int kDim = 128;
constexpr int kRel = 16;
constexpr int kExtent = 1024;
constexpr int kKeys = 64;
constexpr int kPad = kDim + 8;
constexpr float kLog2e = 1.4426950408889634f;

// One stream's rows in a call: rows row0..row0+n-1 sit at positions p0..p0+n-1; `off` is its cache's element offset.
struct Seg {
    int row0;
    int n;
    int p0;
    int pad;
    long long off;
};

__device__ __forceinline__ float bf(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }

__device__ __forceinline__ uint16_t tobf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }

__device__ __forceinline__ uint32_t pack(uint16_t lo, uint16_t hi) {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ uint32_t pack_i8x4(float a0, float a1, float a2, float a3, float inv) {
    const uint32_t b0 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(a0 * inv)))));
    const uint32_t b1 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(a1 * inv)))));
    const uint32_t b2 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(a2 * inv)))));
    const uint32_t b3 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(a3 * inv)))));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ size_t kvI8ScaleOffset(int kv_heads, int ring) {
    return (static_cast<size_t>(kv_heads) * ring * kDim + 255u) & ~size_t(255u);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
__device__ __forceinline__ void store_i8x8_to_h2(uint2 vv, __half2 v_sc_h2, __half2* dst) {
    const uint32_t lo = vv.x, hi = vv.y;
    dst[0] = __hmul2(__halves2half2(__int2half_rn(static_cast<int32_t>(lo << 24) >> 24),
                                     __int2half_rn(static_cast<int32_t>(lo << 16) >> 24)), v_sc_h2);
    dst[1] = __hmul2(__halves2half2(__int2half_rn(static_cast<int32_t>(lo << 8) >> 24),
                                     __int2half_rn(static_cast<int32_t>(lo) >> 24)), v_sc_h2);
    dst[2] = __hmul2(__halves2half2(__int2half_rn(static_cast<int32_t>(hi << 24) >> 24),
                                     __int2half_rn(static_cast<int32_t>(hi << 16) >> 24)), v_sc_h2);
    dst[3] = __hmul2(__halves2half2(__int2half_rn(static_cast<int32_t>(hi << 8) >> 24),
                                     __int2half_rn(static_cast<int32_t>(hi) >> 24)), v_sc_h2);
}
#endif

__device__ __forceinline__ float pack_to_i8_f(uint32_t w, int idx) {
    return static_cast<float>(static_cast<int32_t>(w << (24 - 8 * idx)) >> 24);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
struct alignas(16) AttnSmem72 {
    int8_t kh[kKeys * 144];     // 9,216 B (aliased by P __half[4][16 * 72] during P*V)
    float k_scale[kKeys];       // 256 B
    __half vh[kKeys * kPad];    // 17,408 B
    float ws[4 * 16 * 68];      // 17,408 B
};
#endif

__device__ __forceinline__ float warpSum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// L2 clip of one head vector held 4 values a lane: scale down to `thr` when longer, as Inkling2L2Clip.
__device__ __forceinline__ void clip(float* x, float thr) {
    const float norm = sqrtf(warpSum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]));
    const float f = fminf(thr / (norm + 1e-6f), 1.0f);
    for (int i = 0; i < 4; ++i) x[i] *= f;
}

// Per row and head: q = clip(q * q_scale) (* tau), rel = clip(rel * rel_scale) (* tau), k = clip(k), v = rms(v).
template <int KV_MODE>
__device__ __forceinline__ void prepRow(const uint16_t* __restrict__ q_raw, const uint16_t* __restrict__ k_raw,
                                        const uint16_t* __restrict__ v_raw, const uint16_t* __restrict__ rel_raw,
                                        const uint16_t* __restrict__ q_scale, const uint16_t* __restrict__ rel_scale,
                                        const int* __restrict__ rpos, const int* __restrict__ rseg,
                                        const Seg* __restrict__ segs, uint16_t* __restrict__ q_out,
                                        uint16_t* __restrict__ rel_out, uint16_t* __restrict__ kc,
                                        uint16_t* __restrict__ vc, int heads, int kv_heads, int ring, int global,
                                        float qk_clip, float rel_clip, float floor_pos, float alpha, float eps) {

    const int row = blockIdx.x, y = blockIdx.y, lane = threadIdx.x;
    const int pos = rpos[row];
    const float tau = global ? 1.0f + alpha * logf(fmaxf(static_cast<float>(pos + 1) / floor_pos, 1.0f)) : 1.0f;
    float x[4];
    if (y < heads) {
        const uint16_t* src = q_raw + (static_cast<size_t>(row) * heads + y) * kDim;
        for (int i = 0; i < 4; ++i) x[i] = bf(src[lane * 4 + i]) * bf(q_scale[y * kDim + lane * 4 + i]);
        clip(x, qk_clip);
        uint16_t* dst = q_out + (static_cast<size_t>(row) * heads + y) * kDim;
        for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = global ? tobf(bf(tobf(x[i])) * tau) : tobf(x[i]);
        float r = lane < kRel ? bf(rel_raw[(static_cast<size_t>(row) * heads + y) * kRel + lane]) *
                                    bf(rel_scale[y * kRel + lane])
                              : 0.0f;
        const float norm = sqrtf(warpSum(r * r));
        r *= fminf(rel_clip / (norm + 1e-6f), 1.0f);
        if (lane < kRel) {
            const uint16_t v = global ? tobf(bf(tobf(r)) * tau) : tobf(r);
            rel_out[(static_cast<size_t>(row) * heads + y) * kRel + lane] = v;
        }
        return;
    }
    const bool key = y < heads + kv_heads;
    const int h = key ? y - heads : y - heads - kv_heads;
    const uint16_t* src = (key ? k_raw : v_raw) + (static_cast<size_t>(row) * kv_heads + h) * kDim;
    for (int i = 0; i < 4; ++i) x[i] = bf(src[lane * 4 + i]);
    if (key) {
        clip(x, qk_clip);
    } else {
        const float r = rsqrtf(warpSum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]) / kDim + eps);
        for (int i = 0; i < 4; ++i) x[i] *= r;
    }
    const Seg s = segs[rseg[row]];
    const bool write_i8 = (key && KV_MODE != 0) || (!key && KV_MODE == 1);
    if (write_i8) {
        float am = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        const float inv = (am > 0.0f) ? __fdividef(127.0f, am) : 0.0f;
        const uint32_t packed = pack_i8x4(x[0], x[1], x[2], x[3], inv);
        uint8_t* stream_b = reinterpret_cast<uint8_t*>(key ? kc : vc) + static_cast<size_t>(s.off) * sizeof(uint16_t);
        const size_t tok_slot = static_cast<size_t>(h) * ring + (pos % ring);
        *reinterpret_cast<uint32_t*>(stream_b + tok_slot * kDim + lane * 4) = packed;
        if (lane == 0) {
            reinterpret_cast<float*>(stream_b + kvI8ScaleOffset(kv_heads, ring))[tok_slot] =
                (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        }
    } else {
        uint16_t* dst = (key ? kc : vc) + s.off + (static_cast<size_t>(h) * ring + pos % ring) * kDim;
        for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = tobf(x[i]);
    }
}

}  // namespace ink2

using ink2::Seg;

#define TF_INK2_PREP_ARGS                                                                                          \
    const uint16_t *__restrict__ q_raw, const uint16_t *__restrict__ k_raw, const uint16_t *__restrict__ v_raw,    \
        const uint16_t *__restrict__ rel_raw, const uint16_t *__restrict__ q_scale,                                \
        const uint16_t *__restrict__ rel_scale, const int *__restrict__ rpos, const int *__restrict__ rseg,        \
        const Seg *__restrict__ segs, uint16_t *__restrict__ q_out, uint16_t *__restrict__ rel_out,                \
        uint16_t *__restrict__ kc, uint16_t *__restrict__ vc, int heads, int kv_heads, int ring, int global,       \
        float qk_clip, float rel_clip, float floor_pos, float alpha, float eps
#define TF_INK2_PREP_PASS                                                                                          \
    q_raw, k_raw, v_raw, rel_raw, q_scale, rel_scale, rpos, rseg, segs, q_out, rel_out, kc, vc, heads, kv_heads,   \
        ring, global, qk_clip, rel_clip, floor_pos, alpha, eps

extern "C" __global__ void tf_ink2_prep(TF_INK2_PREP_ARGS) {
    ink2::prepRow<0>(TF_INK2_PREP_PASS);
}

extern "C" __global__ void tf_ink2_prep_kv_i8(TF_INK2_PREP_ARGS, int kv_mode) {
    if (kv_mode == 1) {
        ink2::prepRow<1>(TF_INK2_PREP_PASS);
    } else if (kv_mode == 2) {
        ink2::prepRow<2>(TF_INK2_PREP_PASS);
    } else {
        ink2::prepRow<0>(TF_INK2_PREP_PASS);
    }
}

// tab[row, head, d] = bf16(rel[row, head, :] . proj[:, d]) for d < 1024, fp32 sums in tap order (rel_logits_proj).
extern "C" __global__ void tf_ink2_rel_table(const uint16_t* __restrict__ rel, const uint16_t* __restrict__ proj,
                                             uint16_t* __restrict__ tab) {
    using namespace ink2;
    const size_t rh = blockIdx.x;
    float r[kRel];
    for (int j = 0; j < kRel; ++j) r[j] = bf(rel[rh * kRel + j]);
    for (int d = threadIdx.x; d < kExtent; d += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < kRel; ++j) acc += r[j] * bf(proj[j * kExtent + d]);
        tab[rh * kExtent + d] = tobf(acc);
    }
}

extern "C" __global__ void __launch_bounds__(128)
tf_ink2_rel_table_tc_sm72(const uint16_t* __restrict__ rel, const uint16_t* __restrict__ proj,
                          uint16_t* __restrict__ tab, int M) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    using namespace ink2;
    using namespace nvcuda;
    constexpr int BM = 64, BN = 64, K = 16, LDR = 24, LDB = 72;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 1, wn = warp & 1;
    const int m0 = static_cast<int>(blockIdx.y) * BM;
    const int n0 = static_cast<int>(blockIdx.x) * BN;
    if (m0 >= M || n0 >= kExtent) return;

    __shared__ union {
        struct {
            __align__(16) __half r[BM * LDR];
            __align__(16) __half b[K * LDB];
        } tile;
        __align__(16) float sc[4][256];
    } smem;

    // Load rel[m0..m0+63, 0..15] into smem.tile.r (64 * 2 uint4s = 128 uint4 loads = 1/thread)
    {
        const int r_loc = tid >> 1, k8 = (tid & 1) << 3;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (m0 + r_loc < M) v = __ldg(reinterpret_cast<const uint4*>(rel + static_cast<size_t>(m0 + r_loc) * K + k8));
        __half2* dst = reinterpret_cast<__half2*>(&smem.tile.r[r_loc * LDR + k8]);
        const uint32_t* vu = reinterpret_cast<const uint32_t*>(&v);
        for (int i = 0; i < 4; ++i) dst[i] = __floats2half2_rn(bf(vu[i] & 0xffffu), bf(vu[i] >> 16));
    }
    // Load proj[0..15, n0..n0+63] into smem.tile.b (16 * 8 = 128 uint4 loads = 1/thread)
    {
        const int k_loc = tid >> 3, n8 = (tid & 7) << 3;
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(proj + static_cast<size_t>(k_loc) * kExtent + n0 + n8));
        __half2* dst = reinterpret_cast<__half2*>(&smem.tile.b[k_loc * LDB + n8]);
        const uint32_t* vu = reinterpret_cast<const uint32_t*>(&v);
        for (int i = 0; i < 4; ++i) dst[i] = __floats2half2_rn(bf(vu[i] & 0xffffu), bf(vu[i] >> 16));
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[2];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb[2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        wmma::load_matrix_sync(fa[i], &smem.tile.r[(wm * 32 + i * 16) * LDR], LDR);
        wmma::load_matrix_sync(fb[i], &smem.tile.b[wn * 32 + i * 16], LDB);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            wmma::fill_fragment(fc[i][j], 0.0f);
            wmma::mma_sync(fc[i][j], fa[i], fb[j], fc[i][j]);
        }
    __syncthreads();

#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            wmma::store_matrix_sync(smem.sc[warp], fc[i][j], 16, wmma::mem_row_major);
            __syncwarp();
            const int gm0 = m0 + wm * 32 + i * 16;
            const int gn0 = n0 + wn * 32 + j * 16;
            for (int idx = lane; idx < 256; idx += 32) {
                const int gm = gm0 + (idx >> 4);
                const int gn = gn0 + (idx & 15);
                if (gm < M) tab[static_cast<size_t>(gm) * kExtent + gn] = tobf(smem.sc[warp][idx]);
            }
            __syncwarp();
        }
#else
    (void)rel; (void)proj; (void)tab; (void)M;
#endif
}

namespace ink2 {

// A global chunk's keys fold in sub-chunks of kSub, in a block each (split) or in order in the chunk's: same bits.
constexpr int kSub = 1024;

// A part (m, l) into a running (mm, ll); a, b scale old and new sums (explicit roundings: both kernels fold alike).
__device__ __forceinline__ void fold(float& mm, float& ll, float m, float l, float& a, float& b) {
    const float mn = fmaxf(mm, m);
    a = exp2f(mm - mn);
    b = exp2f(m - mn);
    ll = __fadd_rn(__fmul_rn(ll, a), __fmul_rn(l, b));
    mm = mn;
}

__device__ __forceinline__ float scaled(float o, float a, float p, float b) {
    return __fadd_rn(__fmul_rn(o, a), __fmul_rn(p, b));
}

// 64 (row, head) pairs of a key head over a block's keys (FOLD: a global chunk, split: a sub-chunk, else a chunk).
template <bool FOLD, bool I8_K = false>
__device__ __forceinline__ void attnTile(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc,
                                         const uint16_t* __restrict__ vc, const uint16_t* __restrict__ tab,
                                         const Seg* __restrict__ segs, const int2* __restrict__ tiles,
                                         float* __restrict__ part_o, float2* __restrict__ part_ml, int heads,
                                         int kv_heads, int ring, int window, int chunk, int c0, int chunks,
                                         float scale, int split, int kv_mode, uint16_t* ks, uint16_t* vs) {
    const int2 tile = tiles[blockIdx.x];
    const Seg s = segs[tile.x];
    const int group = heads / kv_heads;
    const int total = s.n * group;
    const int m0 = tile.y;
    const int m_last = min(m0 + 63, total - 1);
    const int tile_hi = s.p0 + m_last / group;
    const int tile_lo = window > 0 ? max(0, s.p0 + m0 / group - window + 1) : 0;
    const int subs = chunk / kSub;
    const int kvh = blockIdx.y;
    // sliding layers count chunks from the tile's first key and store them from each row's first chunk
    int c, sub = 0;
    if (split) {
        c = c0 + static_cast<int>(blockIdx.z) / subs;
        sub = static_cast<int>(blockIdx.z) % subs;
    } else {
        c = (window > 0 ? tile_lo / chunk : c0) + static_cast<int>(blockIdx.z);
    }
    const int b_lo = c * chunk + sub * kSub, b_hi = b_lo + (split ? kSub : chunk) - 1;
    if (b_lo > tile_hi || b_hi < tile_lo) return;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    const uint8_t* kc_stream = reinterpret_cast<const uint8_t*>(kc) + static_cast<size_t>(s.off) * sizeof(uint16_t);
    const int8_t* k_i8_base = reinterpret_cast<const int8_t*>(kc_stream) + static_cast<size_t>(kvh) * ring * kDim;
    const float* k_sc_base = reinterpret_cast<const float*>(kc_stream + kvI8ScaleOffset(kv_heads, ring)) + static_cast<size_t>(kvh) * ring;
    const uint8_t* vc_stream = reinterpret_cast<const uint8_t*>(vc) + static_cast<size_t>(s.off) * sizeof(uint16_t);
    const int8_t* v_i8_base = reinterpret_cast<const int8_t*>(vc_stream) + static_cast<size_t>(kvh) * ring * kDim;
    const float* v_sc_base = reinterpret_cast<const float*>(vc_stream + kvI8ScaleOffset(kv_heads, ring)) + static_cast<size_t>(kvh) * ring;

    if (s.n == 1 && group <= 8) {
        const int pos0 = s.p0;
        const int lo0 = window > 0 ? max(0, pos0 - window + 1) : 0;
        if (c < lo0 / chunk || c > pos0 / chunk || b_lo > pos0) return;
        const int tid = threadIdx.x;
        const int sg = tid >> 4, cg = tid & 15;
        const size_t prow_base = static_cast<size_t>(s.row0) * heads + kvh * group;
        const size_t head_base = s.off + static_cast<size_t>(kvh) * ring * kDim;
        float qf[8][8];
        float ao[8][8];
        float m_loc[8], l_loc[8];
        float M_d[8], L_d[8], O_d[8];
        for (int h = 0; h < group; ++h) {
            const uint4 qv = *reinterpret_cast<const uint4*>(q + (prow_base + h) * kDim + cg * 8);
            const uint32_t* qu = reinterpret_cast<const uint32_t*>(&qv);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                qf[h][2 * k] = bf(static_cast<uint16_t>(qu[k] & 0xffffu));
                qf[h][2 * k + 1] = bf(static_cast<uint16_t>(qu[k] >> 16));
            }
            M_d[h] = -INFINITY;
            L_d[h] = 0.0f;
            O_d[h] = 0.0f;
        }
        float* sm_o = reinterpret_cast<float*>(ks);
        __shared__ float sm_ml[8][2];
        const int step = FOLD ? kSub : b_hi - b_lo + 1;
        for (int s_lo = b_lo; s_lo <= b_hi && s_lo <= tile_hi; s_lo += step) {
            const int s_hi = s_lo + step - 1;
            const int k_lo = max(s_lo, tile_lo), k_hi = min(s_hi, tile_hi);
            for (int h = 0; h < group; ++h) {
                m_loc[h] = -INFINITY;
                l_loc[h] = 0.0f;
                for (int u = 0; u < 8; ++u) ao[h][u] = 0.0f;
            }
            for (int k_base = k_lo; k_base <= k_hi; k_base += 8) {
                const int kp = k_base + sg;
                const bool kp_ok = (kp <= k_hi);
                const unsigned hmask = (sg & 1) ? 0xffff0000u : 0x0000ffffu;
                float kf[8] = {};
                if (kp_ok) {
                    const size_t k_tok = static_cast<size_t>(kp % ring);
                    if constexpr (I8_K) {
                        const uint2 kv = __ldg(reinterpret_cast<const uint2*>(k_i8_base + k_tok * kDim + cg * 8));
                        const float k_sc = __ldg(k_sc_base + k_tok);
                        for (int idx = 0; idx < 4; ++idx) {
                            kf[idx] = pack_to_i8_f(kv.x, idx) * k_sc;
                            kf[4 + idx] = pack_to_i8_f(kv.y, idx) * k_sc;
                        }
                    } else {
                        const size_t at = head_base + k_tok * kDim + cg * 8;
                        const uint4 kv = __ldg(reinterpret_cast<const uint4*>(kc + at));
                        const uint32_t* ku = reinterpret_cast<const uint32_t*>(&kv);
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            kf[2 * k] = bf(static_cast<uint16_t>(ku[k] & 0xffffu));
                            kf[2 * k + 1] = bf(static_cast<uint16_t>(ku[k] >> 16));
                        }
                    }
                }
                const int dist = pos0 - kp;
                float a_arr[8], p_arr[8];
                for (int h = 0; h < group; ++h) {
                    float d = 0.0f;
#pragma unroll
                    for (int u = 0; u < 8; ++u) d += qf[h][u] * kf[u];
                    d += __shfl_xor_sync(hmask, d, 8);
                    d += __shfl_xor_sync(hmask, d, 4);
                    d += __shfl_xor_sync(hmask, d, 2);
                    d += __shfl_xor_sync(hmask, d, 1);
                    const bool live = (kp_ok && kp >= lo0 && kp <= pos0 && kp >= s_lo && kp <= s_hi);
                    const float bias = (live && dist < kExtent) ? bf(__ldg(tab + (prow_base + h) * kExtent + dist)) : 0.0f;
                    const float sc_h = live ? (d * scale + bias) * kLog2e : -INFINITY;
                    const float mn = fmaxf(m_loc[h], sc_h);
                    const float mu = (mn == -INFINITY) ? 0.0f : mn;
                    const float alpha = exp2f(m_loc[h] - mu);
                    const float p_h = exp2f(sc_h - mu);
                    m_loc[h] = mn;
                    l_loc[h] = l_loc[h] * alpha + p_h;
                    a_arr[h] = alpha;
                    p_arr[h] = p_h;
                }
                float vf[8] = {};
                if (kp_ok) {
                    const size_t k_tok = static_cast<size_t>(kp % ring);
                    if (kv_mode == 1) {
                        const uint2 vv = __ldg(reinterpret_cast<const uint2*>(v_i8_base + k_tok * kDim + cg * 8));
                        const float v_sc = __ldg(v_sc_base + k_tok);
                        for (int idx = 0; idx < 4; ++idx) {
                            vf[idx] = pack_to_i8_f(vv.x, idx) * v_sc;
                            vf[4 + idx] = pack_to_i8_f(vv.y, idx) * v_sc;
                        }
                    } else {
                        const size_t at = head_base + k_tok * kDim + cg * 8;
                        const uint4 vv = __ldg(reinterpret_cast<const uint4*>(vc + at));
                        const uint32_t* vu = reinterpret_cast<const uint32_t*>(&vv);
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            vf[2 * k] = bf(static_cast<uint16_t>(vu[k] & 0xffffu));
                            vf[2 * k + 1] = bf(static_cast<uint16_t>(vu[k] >> 16));
                        }
                    }
                }
                for (int h = 0; h < group; ++h) {
#pragma unroll
                    for (int u = 0; u < 8; ++u) ao[h][u] = ao[h][u] * a_arr[h] + p_arr[h] * vf[u];
                }
            }
            for (int h = 0; h < group; ++h) {
                __syncthreads();
                if (cg == 0) {
                    sm_ml[sg][0] = m_loc[h];
                    sm_ml[sg][1] = l_loc[h];
                }
                *reinterpret_cast<float4*>(&sm_o[sg * 128 + cg * 8 + 0]) = make_float4(ao[h][0], ao[h][1], ao[h][2], ao[h][3]);
                *reinterpret_cast<float4*>(&sm_o[sg * 128 + cg * 8 + 4]) = make_float4(ao[h][4], ao[h][5], ao[h][6], ao[h][7]);
                __syncthreads();
                float mh = -INFINITY, lh = 0.0f, oh = 0.0f;
#pragma unroll
                for (int sgi = 0; sgi < 8; ++sgi) {
                    float a, b;
                    fold(mh, lh, sm_ml[sgi][0], sm_ml[sgi][1], a, b);
                    oh = scaled(oh, a, sm_o[sgi * 128 + tid], b);
                }
                if (FOLD) {
                    if (s_lo <= pos0) {
                        float a, b;
                        fold(M_d[h], L_d[h], mh, lh, a, b);
                        O_d[h] = scaled(O_d[h], a, oh, b);
                    }
                } else {
                    const size_t at_h = split ? (prow_base + h) * chunks + (c - c0) * subs + sub
                                              : (prow_base + h) * chunks + (c - (window > 0 ? lo0 / chunk : c0));
                    if (tid == 0) part_ml[at_h] = make_float2(mh, lh);
                    part_o[at_h * kDim + tid] = oh;
                }
            }
        }
        if (FOLD) {
            for (int h = 0; h < group; ++h) {
                const size_t at_h = (prow_base + h) * chunks + (c - c0);
                if (tid == 0) part_ml[at_h] = make_float2(M_d[h], L_d[h]);
                part_o[at_h * kDim + tid] = O_d[h];
            }
        }
        return;
    }

    // sm_72 zero-spill FlashAttention-2: INT8 IMMA.8816 for Q*K^T and FP16 HMMA.884 for P*V.
    {
        using namespace nvcuda;
        AttnSmem72& sm = *reinterpret_cast<AttnSmem72*>(ks);
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        const bool busy = m0 + warp * 16 < total;
        const int r = lane >> 1;
        const int half_col = lane & 1;
        const int mr_r = m0 + warp * 16 + r;
        const bool ok_r = mr_r < total;
        const int lr_r = ok_r ? mr_r / group : 0;
        const int pos_r = ok_r ? s.p0 + lr_r : -1;
        const int lo_r = window > 0 ? max(0, pos_r - window + 1) : 0;
        const size_t prow_r = static_cast<size_t>(s.row0 + lr_r) * heads + kvh * group + (ok_r ? mr_r % group : 0);

        float* ws_f = sm.ws + warp * (16 * 68);
        int* ws_i32 = reinterpret_cast<int*>(ws_f);
        __half* ws_h = reinterpret_cast<__half*>(sm.kh) + warp * (16 * 72);

        // Quantize warp's 16 Q rows into private ws scratch -> IMMA matrix_a fragments (32 regs).
        wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major> fq[8];
        signed char* q_i8 = reinterpret_cast<signed char*>(ws_f);
        float* q_sc_sm = reinterpret_cast<float*>(q_i8 + 16 * 144);
        const int q_grp16 = lane >> 4, q_l16 = lane & 15;
        const unsigned q_hmask = q_grp16 ? 0xffff0000u : 0x0000ffffu;
        for (int i = 0; i < 8; ++i) {
            const int row = i * 2 + q_grp16;
            const int c8 = q_l16 * 8;
            const int mr_l = m0 + warp * 16 + row;
            const bool ok_l = mr_l < total;
            const int lr_l = ok_l ? mr_l / group : 0;
            const size_t pr_l = static_cast<size_t>(s.row0 + lr_l) * heads + kvh * group + (ok_l ? mr_l % group : 0);
            const uint4 v = ok_l ? __ldg(reinterpret_cast<const uint4*>(q + pr_l * kDim + c8)) : make_uint4(0, 0, 0, 0);
            const uint32_t* u = reinterpret_cast<const uint32_t*>(&v);
            float xf[8], am = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                xf[2 * k] = bf(static_cast<uint16_t>(u[k] & 0xffffu));
                xf[2 * k + 1] = bf(static_cast<uint16_t>(u[k] >> 16));
                am = fmaxf(am, fmaxf(fabsf(xf[2 * k]), fabsf(xf[2 * k + 1])));
            }
            am = fmaxf(am, __shfl_xor_sync(q_hmask, am, 8));
            am = fmaxf(am, __shfl_xor_sync(q_hmask, am, 4));
            am = fmaxf(am, __shfl_xor_sync(q_hmask, am, 2));
            am = fmaxf(am, __shfl_xor_sync(q_hmask, am, 1));
            const float inv = (am > 0.0f) ? __fdividef(127.0f, am) : 0.0f;
            const uint32_t p0 = pack_i8x4(xf[0], xf[1], xf[2], xf[3], inv);
            const uint32_t p1 = pack_i8x4(xf[4], xf[5], xf[6], xf[7], inv);
            *reinterpret_cast<uint2*>(q_i8 + row * 144 + c8) = make_uint2(p0, p1);
            if (q_l16 == 0) q_sc_sm[row] = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        }
        __syncwarp();
        for (int k = 0; k < 8; ++k) wmma::load_matrix_sync(fq[k], q_i8 + k * 16, 144);
        const float q_sc_r = q_sc_sm[r];
        __syncwarp();

        float M_r = -INFINITY, L_r = 0.0f;
        bool wrote_o = false;
        float acc_r[64];
        float m_r = -INFINITY, l_r = 0.0f;
        const size_t head_base = s.off + static_cast<size_t>(kvh) * ring * kDim;
        const int step = FOLD ? kSub : b_hi - b_lo + 1;
        const int k_grp16 = threadIdx.x >> 4, k_l16 = threadIdx.x & 15;
        const unsigned k_hmask = (k_grp16 & 1) ? 0xffff0000u : 0x0000ffffu;

        for (int s_lo = b_lo; s_lo <= b_hi && s_lo <= tile_hi; s_lo += step) {
            const int s_hi = s_lo + step - 1;
            m_r = -INFINITY;
            l_r = 0.0f;
            for (int u = 0; u < 64; ++u) acc_r[u] = 0.0f;
            const int k_lo = max(s_lo, tile_lo), k_hi = min(s_hi, tile_hi);
            for (int kt = k_lo & ~(kKeys - 1); kt <= k_hi; kt += kKeys) {
                __syncthreads();
                const size_t slot0 = static_cast<size_t>(kt % ring);
                for (int iter = 0; iter < 8; ++iter) {
                    const int key = iter * 8 + k_grp16;
                    const int col = k_l16 * 8;
                    const int kp = kt + key;
                    const bool in = (kp >= k_lo && kp <= k_hi);
                    const size_t k_slot = (static_cast<size_t>(ring) >= kKeys)
                        ? ((slot0 + key < static_cast<size_t>(ring)) ? (slot0 + key) : (slot0 + key - ring))
                        : static_cast<size_t>(kp % ring);
                    if constexpr (I8_K) {
                        const uint2 kv = in ? __ldg(reinterpret_cast<const uint2*>(k_i8_base + k_slot * kDim + col)) : make_uint2(0, 0);
                        *reinterpret_cast<uint2*>(sm.kh + key * 144 + col) = kv;
                        if (k_l16 == 0) sm.k_scale[key] = in ? __ldg(k_sc_base + k_slot) : 0.0f;
                    } else {
                        const uint4 kv = in ? __ldg(reinterpret_cast<const uint4*>(kc + head_base + k_slot * kDim + col)) : make_uint4(0, 0, 0, 0);
                        const uint32_t* ku = reinterpret_cast<const uint32_t*>(&kv);
                        float kf[8], am = 0.0f;
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            kf[2 * k] = bf(static_cast<uint16_t>(ku[k] & 0xffffu));
                            kf[2 * k + 1] = bf(static_cast<uint16_t>(ku[k] >> 16));
                            am = fmaxf(am, fmaxf(fabsf(kf[2 * k]), fabsf(kf[2 * k + 1])));
                        }
                        am = fmaxf(am, __shfl_xor_sync(k_hmask, am, 8));
                        am = fmaxf(am, __shfl_xor_sync(k_hmask, am, 4));
                        am = fmaxf(am, __shfl_xor_sync(k_hmask, am, 2));
                        am = fmaxf(am, __shfl_xor_sync(k_hmask, am, 1));
                        const float inv = (am > 0.0f) ? __fdividef(127.0f, am) : 0.0f;
                        const uint32_t p0 = pack_i8x4(kf[0], kf[1], kf[2], kf[3], inv);
                        const uint32_t p1 = pack_i8x4(kf[4], kf[5], kf[6], kf[7], inv);
                        *reinterpret_cast<uint2*>(sm.kh + key * 144 + col) = make_uint2(p0, p1);
                        if (k_l16 == 0) sm.k_scale[key] = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
                    }
                    __half2* vd = reinterpret_cast<__half2*>(sm.vh + key * kPad + col);
                    if (kv_mode == 1) {
                        const uint2 vv = in ? __ldg(reinterpret_cast<const uint2*>(v_i8_base + k_slot * kDim + col)) : make_uint2(0, 0);
                        const float v_sc = in ? __ldg(v_sc_base + k_slot) : 0.0f;
                        store_i8x8_to_h2(vv, __half2half2(__float2half_rn(v_sc)), vd);
                    } else {
                        const uint4 vv = in ? __ldg(reinterpret_cast<const uint4*>(vc + head_base + k_slot * kDim + col)) : make_uint4(0, 0, 0, 0);
                        const uint32_t* vu = reinterpret_cast<const uint32_t*>(&vv);
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            vd[k] = __floats2half2_rn(bf(static_cast<uint16_t>(vu[k] & 0xffffu)), bf(static_cast<uint16_t>(vu[k] >> 16)));
                        }
                    }
                }
                __syncthreads();

                if (busy) {
                    for (int j = 0; j < 4; ++j) {
                        wmma::fragment<wmma::accumulator, 16, 16, 16, int> fsc;
                        wmma::fill_fragment(fsc, 0);
                        for (int k = 0; k < 8; ++k) {
                            wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::col_major> fk;
                            wmma::load_matrix_sync(fk, sm.kh + (j * 16) * 144 + k * 16, 144);
                            wmma::mma_sync(fsc, fq[k], fk, fsc);
                        }
                        wmma::store_matrix_sync(ws_i32 + j * 16, fsc, 68, wmma::mem_row_major);
                    }
                    __syncwarp();
                }
                __syncthreads(); // all warps finished reading sm.kh before ws_h aliases sm.kh

                if (busy) {
                    float mx = -INFINITY;
                    for (int c_i = 0; c_i < 32; ++c_i) {
                        const int c_idx = half_col * 32 + c_i;
                        const int kp = kt + c_idx;
                        const float raw = static_cast<float>(ws_i32[r * 68 + c_idx]) * (q_sc_r * sm.k_scale[c_idx]);
                        const bool live = ok_r && kp >= lo_r && kp <= pos_r && kp >= s_lo && kp <= s_hi;
                        const int d = pos_r - kp;
                        const float bias = (live && d < kExtent) ? bf(__ldg(tab + prow_r * kExtent + d)) : 0.0f;
                        const float val = live ? (raw * scale + bias) * kLog2e : -INFINITY;
                        ws_f[r * 68 + c_idx] = val;
                        mx = fmaxf(mx, val);
                    }
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                    const float mn = fmaxf(m_r, mx);
                    const float mu = (mn == -INFINITY) ? 0.0f : mn;
                    const float alpha = exp2f(m_r - mu);
                    m_r = mn;
                    float ls = 0.0f;
                    for (int c_i = 0; c_i < 32; ++c_i) {
                        const int c_idx = half_col * 32 + c_i;
                        const float pv = exp2f(ws_f[r * 68 + c_idx] - mu);
                        ls += pv;
                        ws_h[r * 72 + c_idx] = __float2half_rn(pv);
                    }
                    ls += __shfl_xor_sync(0xffffffffu, ls, 1);
                    l_r = l_r * alpha + ls;
                    __syncwarp();

                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fp[4];
                    for (int k = 0; k < 4; ++k) wmma::load_matrix_sync(fp[k], ws_h + k * 16, 72);
                    __syncwarp();

                    for (int nh = 0; nh < 2; ++nh) {
                        for (int nc = 0; nc < 4; ++nc) {
                            wmma::fragment<wmma::accumulator, 16, 16, 16, float> fo;
                            wmma::fill_fragment(fo, 0.0f);
                            for (int k = 0; k < 4; ++k) {
                                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fv;
                                wmma::load_matrix_sync(fv, sm.vh + (k * 16) * kPad + (nh * 64 + nc * 16), kPad);
                                wmma::mma_sync(fo, fp[k], fv, fo);
                            }
                            wmma::store_matrix_sync(ws_f + nc * 16, fo, 68, wmma::mem_row_major);
                        }
                        __syncwarp();
                        for (int c_i = 0; c_i < 32; ++c_i) {
                            acc_r[nh * 32 + c_i] = acc_r[nh * 32 + c_i] * alpha + ws_f[r * 68 + half_col * 32 + c_i];
                        }
                        __syncwarp();
                    }
                }
            }
            if (FOLD && busy && ok_r && c >= lo_r / chunk && c <= pos_r / chunk && s_lo <= pos_r) {
                const size_t at = prow_r * chunks + (c - c0);
                if (!wrote_o) {
                    M_r = m_r;
                    L_r = l_r;
                    for (int nh = 0; nh < 2; ++nh) {
                        float* dst = part_o + at * kDim + nh * 64 + half_col * 32;
                        for (int c_i = 0; c_i < 32; ++c_i) dst[c_i] = acc_r[nh * 32 + c_i];
                    }
                    wrote_o = true;
                } else {
                    float a, b;
                    fold(M_r, L_r, m_r, l_r, a, b);
                    for (int nh = 0; nh < 2; ++nh) {
                        float* dst = part_o + at * kDim + nh * 64 + half_col * 32;
                        for (int c_i = 0; c_i < 32; ++c_i) dst[c_i] = scaled(dst[c_i], a, acc_r[nh * 32 + c_i], b);
                    }
                }
            }
        }
        if (busy && ok_r && c >= lo_r / chunk && c <= pos_r / chunk && b_lo <= pos_r) {
            if constexpr (FOLD) {
                const size_t at = prow_r * chunks + (c - c0);
                if (half_col == 0) part_ml[at] = make_float2(M_r, L_r);
            } else {
                const size_t at = split ? prow_r * chunks + (c - c0) * subs + sub
                                        : prow_r * chunks + (c - (window > 0 ? lo_r / chunk : c0));
                if (half_col == 0) part_ml[at] = make_float2(m_r, l_r);
                for (int nh = 0; nh < 2; ++nh) {
                    float* dst = part_o + at * kDim + nh * 64 + half_col * 32;
                    for (int c_i = 0; c_i < 32; ++c_i) dst[c_i] = acc_r[nh * 32 + c_i];
                }
            }
        }
        return;
    }
#endif
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const bool busy = m0 + warp * 16 < total;  // a warp past the tile's pairs only loads keys
    int mr[2], pos[2], lo[2];
    bool ok[2];
    size_t prow[2];
    uint32_t qa[8][4];
    for (int i = 0; i < 2; ++i) {
        mr[i] = m0 + warp * 16 + g + i * 8;
        ok[i] = mr[i] < total;
        const int lr = ok[i] ? mr[i] / group : 0;
        pos[i] = ok[i] ? s.p0 + lr : -1;
        lo[i] = window > 0 ? max(0, pos[i] - window + 1) : 0;
        prow[i] = static_cast<size_t>(s.row0 + lr) * heads + kvh * group + (ok[i] ? mr[i] % group : 0);
    }
    for (int k = 0; k < 8; ++k) {
        for (int i = 0; i < 2; ++i) {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(q + prow[i] * kDim + 16 * k + 2 * t);
            qa[k][i] = ok[i] ? src[0] : 0u;
            qa[k][i + 2] = ok[i] ? src[4] : 0u;
        }
    }
    float acc[16][4];
    float m[2], l[2];
    float O[FOLD ? 16 : 1][4];
    float M[2] = {-INFINITY, -INFINITY}, L[2] = {0.0f, 0.0f};
    if (FOLD)
        for (int n = 0; n < 16; ++n) O[n][0] = O[n][1] = O[n][2] = O[n][3] = 0.0f;
    const size_t head_base = s.off + static_cast<size_t>(kvh) * ring * kDim;
    const int step = FOLD ? kSub : b_hi - b_lo + 1;
    for (int s_lo = b_lo; s_lo <= b_hi && s_lo <= tile_hi; s_lo += step) {
        const int s_hi = s_lo + step - 1;
        for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
        m[0] = m[1] = -INFINITY;
        l[0] = l[1] = 0.0f;
        const int k_lo = max(s_lo, tile_lo), k_hi = min(s_hi, tile_hi);
        for (int kt = k_lo & ~(kKeys - 1); kt <= k_hi; kt += kKeys) {
            __syncthreads();
            const size_t slot0 = static_cast<size_t>(kt % ring);
            for (int e = threadIdx.x; e < kKeys * (kDim / 8); e += 128) {
                const int key = e >> 4, col = (e & 15) * 8;
                const int kp = kt + key;
                uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
                if (kp >= k_lo && kp <= k_hi) {
                    const size_t at = head_base + (slot0 + key) * kDim + col;
                    kv = *reinterpret_cast<const uint4*>(kc + at);
                    vv = *reinterpret_cast<const uint4*>(vc + at);
                }
                *reinterpret_cast<uint4*>(ks + key * kPad + col) = kv;
                *reinterpret_cast<uint4*>(vs + key * kPad + col) = vv;
            }
            __syncthreads();
            if (!busy) continue;
            float sc[8][4];
            for (int j = 0; j < 8; ++j) {
                sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
                const uint16_t* krow = ks + (8 * j + g) * kPad + 2 * t;
                for (int k = 0; k < 8; ++k) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(krow + 16 * k);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(krow + 16 * k + 8);
                    qmm_frag::mma(sc[j], qa[k][0], qa[k][1], qa[k][2], qa[k][3], b0, b1);
                }
            }
            float mx[2] = {-INFINITY, -INFINITY};
            for (int j = 0; j < 8; ++j) {
                for (int e = 0; e < 4; ++e) {
                    const int i = e >> 1;
                    const int kp = kt + 8 * j + 2 * t + (e & 1);
                    const bool live = ok[i] && kp >= lo[i] && kp <= pos[i] && kp >= s_lo && kp <= s_hi;
                    const int d = pos[i] - kp;
                    const float bias = live && d < kExtent ? bf(tab[prow[i] * kExtent + d]) : 0.0f;
                    sc[j][e] = live ? (sc[j][e] * scale + bias) * kLog2e : -INFINITY;
                    mx[i] = fmaxf(mx[i], sc[j][e]);
                }
            }
            float alpha[2], mu[2];
            for (int i = 0; i < 2; ++i) {
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 1));
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 2));
                const float mn = fmaxf(m[i], mx[i]);
                mu[i] = mn == -INFINITY ? 0.0f : mn;
                alpha[i] = exp2f(m[i] - mu[i]);
                m[i] = mn;
                l[i] *= alpha[i];
            }
            uint16_t p[8][4];
            for (int j = 0; j < 8; ++j) {
                for (int e = 0; e < 4; ++e) {
                    const int i = e >> 1;
                    p[j][e] = tobf(exp2f(sc[j][e] - mu[i]));
                    l[i] += bf(p[j][e]);
                }
            }
            for (int n = 0; n < 16; ++n) {
                acc[n][0] *= alpha[0];
                acc[n][1] *= alpha[0];
                acc[n][2] *= alpha[1];
                acc[n][3] *= alpha[1];
            }
            for (int u = 0; u < 4; ++u) {
                const uint32_t a0 = pack(p[2 * u][0], p[2 * u][1]), a1 = pack(p[2 * u][2], p[2 * u][3]);
                const uint32_t a2 = pack(p[2 * u + 1][0], p[2 * u + 1][1]);
                const uint32_t a3 = pack(p[2 * u + 1][2], p[2 * u + 1][3]);
                const uint16_t* v0 = vs + (16 * u + 2 * t) * kPad + g;
                for (int n = 0; n < 16; ++n) {
                    const uint16_t* vp = v0 + 8 * n;
                    const uint32_t b0 = pack(vp[0], vp[kPad]);
                    const uint32_t b1 = pack(vp[8 * kPad], vp[9 * kPad]);
                    qmm_frag::mma(acc[n], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        for (int i = 0; i < 2; ++i) {
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        }
        if (FOLD) {
            for (int i = 0; i < 2; ++i) {
                if (!ok[i] || s_lo > pos[i]) continue;  // the merge folds a row's sub-chunks up to its own
                float a, b;
                fold(M[i], L[i], m[i], l[i], a, b);
                for (int n = 0; n < 16; ++n) {
                    O[n][2 * i] = scaled(O[n][2 * i], a, acc[n][2 * i], b);
                    O[n][2 * i + 1] = scaled(O[n][2 * i + 1], a, acc[n][2 * i + 1], b);
                }
            }
        }
    }
    for (int i = 0; i < 2; ++i) {
        // a chunk outside the row's keys stores nothing: its slot is a neighbour (row, head)'s (kernels.partialSlot)
        if (!ok[i] || c < lo[i] / chunk || c > pos[i] / chunk || b_lo > pos[i]) continue;
        const size_t at = split ? prow[i] * chunks + (c - c0) * subs + sub
                                : prow[i] * chunks + (c - (window > 0 ? lo[i] / chunk : c0));
        if (t == 0) part_ml[at] = FOLD ? make_float2(M[i], L[i]) : make_float2(m[i], l[i]);
        float* o = part_o + at * kDim + 2 * t;
        for (int n = 0; n < 16; ++n) {
            const float x = FOLD ? O[FOLD ? n : 0][2 * i] : acc[n][2 * i];
            const float y = FOLD ? O[FOLD ? n : 0][2 * i + 1] : acc[n][2 * i + 1];
            *reinterpret_cast<float2*>(o + 8 * n) = make_float2(x, y);
        }
    }
}

}  // namespace ink2

// Sliding layers (a chunk a block) and split global calls (a sub-chunk a block, `chunks` partials a row and head).
extern "C" __global__ void __launch_bounds__(128)
    tf_ink2_attn(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
                 const uint16_t* __restrict__ tab, const Seg* __restrict__ segs, const int2* __restrict__ tiles,
                 float* __restrict__ part_o, float2* __restrict__ part_ml, int heads, int kv_heads, int ring,
                 int window, int chunk, int c0, int chunks, float scale, int split) {
    using namespace ink2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    __shared__ AttnSmem72 sm;
    uint16_t* ks = reinterpret_cast<uint16_t*>(&sm);
    uint16_t* vs = reinterpret_cast<uint16_t*>(sm.vh);
#else
    __shared__ __align__(16) uint16_t ks[kKeys * kPad];
    __shared__ __align__(16) uint16_t vs[kKeys * kPad];
#endif
    attnTile<false, false>(q, kc, vc, tab, segs, tiles, part_o, part_ml, heads, kv_heads, ring, window, chunk, c0, chunks,
                           scale, split, 0, ks, vs);
}

// Global layers a chunk a block, its sub-chunks folded in order (prompt calls: no partial a sub-chunk).
extern "C" __global__ void __launch_bounds__(128)
    tf_ink2_attn_fold(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc,
                      const uint16_t* __restrict__ vc, const uint16_t* __restrict__ tab, const Seg* __restrict__ segs,
                      const int2* __restrict__ tiles, float* __restrict__ part_o, float2* __restrict__ part_ml,
                      int heads, int kv_heads, int ring, int chunk, int c0, int chunks, float scale) {
    using namespace ink2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    __shared__ AttnSmem72 sm;
    uint16_t* ks = reinterpret_cast<uint16_t*>(&sm);
    uint16_t* vs = reinterpret_cast<uint16_t*>(sm.vh);
#else
    __shared__ __align__(16) uint16_t ks[kKeys * kPad];
    __shared__ __align__(16) uint16_t vs[kKeys * kPad];
#endif
    attnTile<true, false>(q, kc, vc, tab, segs, tiles, part_o, part_ml, heads, kv_heads, ring, 0, chunk, c0, chunks, scale,
                          0, 0, ks, vs);
}

extern "C" __global__ void __launch_bounds__(128)
    tf_ink2_attn_kv_i8(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
                       const uint16_t* __restrict__ tab, const Seg* __restrict__ segs, const int2* __restrict__ tiles,
                       float* __restrict__ part_o, float2* __restrict__ part_ml, int heads, int kv_heads, int ring,
                       int window, int chunk, int c0, int chunks, float scale, int split, int kv_mode) {
    using namespace ink2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    __shared__ AttnSmem72 sm;
    uint16_t* ks = reinterpret_cast<uint16_t*>(&sm);
    uint16_t* vs = reinterpret_cast<uint16_t*>(sm.vh);
#else
    __shared__ __align__(16) uint16_t ks[kKeys * kPad];
    __shared__ __align__(16) uint16_t vs[kKeys * kPad];
#endif
    if (kv_mode == 0) {
        attnTile<false, false>(q, kc, vc, tab, segs, tiles, part_o, part_ml, heads, kv_heads, ring, window, chunk, c0, chunks,
                               scale, split, 0, ks, vs);
    } else {
        attnTile<false, true>(q, kc, vc, tab, segs, tiles, part_o, part_ml, heads, kv_heads, ring, window, chunk, c0, chunks,
                              scale, split, kv_mode, ks, vs);
    }
}

extern "C" __global__ void __launch_bounds__(128)
    tf_ink2_attn_fold_kv_i8(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc,
                            const uint16_t* __restrict__ vc, const uint16_t* __restrict__ tab, const Seg* __restrict__ segs,
                            const int2* __restrict__ tiles, float* __restrict__ part_o, float2* __restrict__ part_ml,
                            int heads, int kv_heads, int ring, int chunk, int c0, int chunks, float scale, int kv_mode) {
    using namespace ink2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    __shared__ AttnSmem72 sm;
    uint16_t* ks = reinterpret_cast<uint16_t*>(&sm);
    uint16_t* vs = reinterpret_cast<uint16_t*>(sm.vh);
#else
    __shared__ __align__(16) uint16_t ks[kKeys * kPad];
    __shared__ __align__(16) uint16_t vs[kKeys * kPad];
#endif
    if (kv_mode == 0) {
        attnTile<true, false>(q, kc, vc, tab, segs, tiles, part_o, part_ml, heads, kv_heads, ring, 0, chunk, c0, chunks,
                              scale, 0, 0, ks, vs);
    } else {
        attnTile<true, true>(q, kc, vc, tab, segs, tiles, part_o, part_ml, heads, kv_heads, ring, 0, chunk, c0, chunks,
                             scale, 0, kv_mode, ks, vs);
    }
}

// Single-pass fused sliding-window FA2 for prefill (sm_72): INT8 IMMA Q*K^T, optional INT8 IMMA P*V, fused sink+gate.
extern "C" __global__ void __launch_bounds__(128)
tf_ink2_attn_sliding_fused_sm72(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc,
                                const uint16_t* __restrict__ vc, const uint16_t* __restrict__ tab,
                                const Seg* __restrict__ segs, const int2* __restrict__ tiles,
                                const uint16_t* __restrict__ sink, const uint16_t* __restrict__ gate,
                                uint16_t* __restrict__ out, int heads, int kv_heads, int ring,
                                int window, float scale, int kv_mode, int pv_i8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    using namespace ink2;
    using namespace nvcuda;
    const int2 tile = tiles[blockIdx.x];
    const Seg s = segs[tile.x];
    const int group = heads / kv_heads;
    const int total = s.n * group;
    const int m0 = tile.y;
    if (m0 >= total) return;
    const int m_last = min(m0 + 63, total - 1);
    const int tile_hi = s.p0 + m_last / group;
    const int tile_lo = max(0, s.p0 + m0 / group - window + 1);
    const int kvh = blockIdx.y;

    __shared__ AttnSmem72 sm;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int w0 = m0 + warp * 16;
    const bool busy = w0 < total;
    const int w_last_pair = min(w0 + 15, total - 1);
    const int w_lo = busy ? max(0, s.p0 + w0 / group - window + 1) : 1;
    const int w_hi = busy ? (s.p0 + w_last_pair / group) : -1;

    const int r = lane >> 1;
    const int half_col = lane & 1;
    const int mr_r = w0 + r;
    const bool ok_r = mr_r < total;
    const int lr_r = ok_r ? mr_r / group : 0;
    const int pos_r = ok_r ? s.p0 + lr_r : -1;
    const int lo_r = max(0, pos_r - window + 1);
    const size_t prow_r = static_cast<size_t>(s.row0 + lr_r) * heads + kvh * group + (ok_r ? mr_r % group : 0);

    float* ws_f = sm.ws + warp * (16 * 68);
    int* ws_i32 = reinterpret_cast<int*>(ws_f);
    __half* ws_h = reinterpret_cast<__half*>(sm.kh) + warp * (16 * 72);
    signed char* ws_p_i8 = reinterpret_cast<signed char*>(sm.kh) + warp * (16 * 80);
    int8_t* vh_i8 = reinterpret_cast<int8_t*>(sm.vh);
    float* v_scale_sm = reinterpret_cast<float*>(vh_i8 + kKeys * 144);

    wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major> fq[8];
    signed char* q_i8 = reinterpret_cast<signed char*>(ws_f);
    float* q_sc_sm = reinterpret_cast<float*>(q_i8 + 16 * 144);
    const int q_grp16 = lane >> 4, q_l16 = lane & 15;
    const unsigned q_hmask = q_grp16 ? 0xffff0000u : 0x0000ffffu;
    for (int i = 0; i < 8; ++i) {
        const int row = i * 2 + q_grp16;
        const int c8 = q_l16 * 8;
        const int mr_l = w0 + row;
        const bool ok_l = mr_l < total;
        const int lr_l = ok_l ? mr_l / group : 0;
        const size_t pr_l = static_cast<size_t>(s.row0 + lr_l) * heads + kvh * group + (ok_l ? mr_l % group : 0);
        const uint4 v = ok_l ? __ldg(reinterpret_cast<const uint4*>(q + pr_l * kDim + c8)) : make_uint4(0, 0, 0, 0);
        const uint32_t* u = reinterpret_cast<const uint32_t*>(&v);
        float xf[8], am = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            xf[2 * k] = bf(static_cast<uint16_t>(u[k] & 0xffffu));
            xf[2 * k + 1] = bf(static_cast<uint16_t>(u[k] >> 16));
            am = fmaxf(am, fmaxf(fabsf(xf[2 * k]), fabsf(xf[2 * k + 1])));
        }
        am = fmaxf(am, __shfl_xor_sync(q_hmask, am, 8));
        am = fmaxf(am, __shfl_xor_sync(q_hmask, am, 4));
        am = fmaxf(am, __shfl_xor_sync(q_hmask, am, 2));
        am = fmaxf(am, __shfl_xor_sync(q_hmask, am, 1));
        const float inv = (am > 0.0f) ? __fdividef(127.0f, am) : 0.0f;
        const uint32_t p0 = pack_i8x4(xf[0], xf[1], xf[2], xf[3], inv);
        const uint32_t p1 = pack_i8x4(xf[4], xf[5], xf[6], xf[7], inv);
        *reinterpret_cast<uint2*>(q_i8 + row * 144 + c8) = make_uint2(p0, p1);
        if (q_l16 == 0) q_sc_sm[row] = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
    }
    __syncwarp();
    for (int k = 0; k < 8; ++k) wmma::load_matrix_sync(fq[k], q_i8 + k * 16, 144);
    const float q_sc_r = q_sc_sm[r];
    __syncwarp();

    float acc_r[64];
    for (int u = 0; u < 64; ++u) acc_r[u] = 0.0f;
    float m_r = -INFINITY, l_r = 0.0f;

    const size_t head_base = s.off + static_cast<size_t>(kvh) * ring * kDim;
    const uint8_t* kc_stream = reinterpret_cast<const uint8_t*>(kc) + static_cast<size_t>(s.off) * sizeof(uint16_t);
    const int8_t* k_i8_base = reinterpret_cast<const int8_t*>(kc_stream) + static_cast<size_t>(kvh) * ring * kDim;
    const float* k_sc_base = reinterpret_cast<const float*>(kc_stream + kvI8ScaleOffset(kv_heads, ring)) + static_cast<size_t>(kvh) * ring;
    const uint8_t* vc_stream = reinterpret_cast<const uint8_t*>(vc) + static_cast<size_t>(s.off) * sizeof(uint16_t);
    const int8_t* v_i8_base = reinterpret_cast<const int8_t*>(vc_stream) + static_cast<size_t>(kvh) * ring * kDim;
    const float* v_sc_base = reinterpret_cast<const float*>(vc_stream + kvI8ScaleOffset(kv_heads, ring)) + static_cast<size_t>(kvh) * ring;

    const int k_grp16 = threadIdx.x >> 4, k_l16 = threadIdx.x & 15;
    const unsigned k_hmask = (k_grp16 & 1) ? 0xffff0000u : 0x0000ffffu;
    const bool k_i8 = (kv_mode != 0);
    const bool v_i8 = (kv_mode == 1);
    const bool use_pv_i8 = (v_i8 && pv_i8 != 0);

    for (int kt = tile_lo & ~(kKeys - 1); kt <= tile_hi; kt += kKeys) {
        __syncthreads();
        const size_t slot0 = static_cast<size_t>(kt % ring);
        for (int iter = 0; iter < 8; ++iter) {
            const int key = iter * 8 + k_grp16;
            const int col = k_l16 * 8;
            const int kp = kt + key;
            const bool in = (kp >= tile_lo && kp <= tile_hi);
            const size_t k_slot = (static_cast<size_t>(ring) >= kKeys)
                ? ((slot0 + key < static_cast<size_t>(ring)) ? (slot0 + key) : (slot0 + key - ring))
                : static_cast<size_t>(kp % ring);
            if (k_i8) {
                const uint2 kv = in ? __ldg(reinterpret_cast<const uint2*>(k_i8_base + k_slot * kDim + col)) : make_uint2(0, 0);
                *reinterpret_cast<uint2*>(sm.kh + key * 144 + col) = kv;
                if (k_l16 == 0) sm.k_scale[key] = in ? __ldg(k_sc_base + k_slot) : 0.0f;
            } else {
                const uint4 kv = in ? __ldg(reinterpret_cast<const uint4*>(kc + head_base + k_slot * kDim + col)) : make_uint4(0, 0, 0, 0);
                const uint32_t* ku = reinterpret_cast<const uint32_t*>(&kv);
                float kf[8], am = 0.0f;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    kf[2 * k] = bf(static_cast<uint16_t>(ku[k] & 0xffffu));
                    kf[2 * k + 1] = bf(static_cast<uint16_t>(ku[k] >> 16));
                    am = fmaxf(am, fmaxf(fabsf(kf[2 * k]), fabsf(kf[2 * k + 1])));
                }
                am = fmaxf(am, __shfl_xor_sync(k_hmask, am, 8));
                am = fmaxf(am, __shfl_xor_sync(k_hmask, am, 4));
                am = fmaxf(am, __shfl_xor_sync(k_hmask, am, 2));
                am = fmaxf(am, __shfl_xor_sync(k_hmask, am, 1));
                const float inv = (am > 0.0f) ? __fdividef(127.0f, am) : 0.0f;
                const uint32_t p0 = pack_i8x4(kf[0], kf[1], kf[2], kf[3], inv);
                const uint32_t p1 = pack_i8x4(kf[4], kf[5], kf[6], kf[7], inv);
                *reinterpret_cast<uint2*>(sm.kh + key * 144 + col) = make_uint2(p0, p1);
                if (k_l16 == 0) sm.k_scale[key] = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
            }
            if (use_pv_i8) {
                const uint2 vv = in ? __ldg(reinterpret_cast<const uint2*>(v_i8_base + k_slot * kDim + col)) : make_uint2(0, 0);
                *reinterpret_cast<uint2*>(vh_i8 + key * 144 + col) = vv;
                if (k_l16 == 0) v_scale_sm[key] = in ? __ldg(v_sc_base + k_slot) : 0.0f;
            } else {
                __half2* vd = reinterpret_cast<__half2*>(sm.vh + key * kPad + col);
                if (v_i8) {
                    const uint2 vv = in ? __ldg(reinterpret_cast<const uint2*>(v_i8_base + k_slot * kDim + col)) : make_uint2(0, 0);
                    const float v_sc = in ? __ldg(v_sc_base + k_slot) : 0.0f;
                    store_i8x8_to_h2(vv, __half2half2(__float2half_rn(v_sc)), vd);
                } else {
                    const uint4 vv = in ? __ldg(reinterpret_cast<const uint4*>(vc + head_base + k_slot * kDim + col)) : make_uint4(0, 0, 0, 0);
                    const uint32_t* vu = reinterpret_cast<const uint32_t*>(&vv);
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        vd[k] = __floats2half2_rn(bf(static_cast<uint16_t>(vu[k] & 0xffffu)), bf(static_cast<uint16_t>(vu[k] >> 16)));
                    }
                }
            }
        }
        __syncthreads();

        const bool warp_live = (busy && kt <= w_hi && kt + kKeys - 1 >= w_lo);
        if (warp_live) {
            for (int j = 0; j < 4; ++j) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, int> fsc;
                wmma::fill_fragment(fsc, 0);
                for (int k = 0; k < 8; ++k) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::col_major> fk;
                    wmma::load_matrix_sync(fk, sm.kh + (j * 16) * 144 + k * 16, 144);
                    wmma::mma_sync(fsc, fq[k], fk, fsc);
                }
                wmma::store_matrix_sync(ws_i32 + j * 16, fsc, 68, wmma::mem_row_major);
            }
            __syncwarp();
        }
        __syncthreads(); // all warps finished reading sm.kh before ws_h / ws_p_i8 aliases sm.kh

        if (warp_live) {
            float mx = -INFINITY;
            for (int c_i = 0; c_i < 32; ++c_i) {
                const int c_idx = half_col * 32 + c_i;
                const int kp = kt + c_idx;
                const float raw = static_cast<float>(ws_i32[r * 68 + c_idx]) * (q_sc_r * sm.k_scale[c_idx]);
                const bool live = ok_r && kp >= lo_r && kp <= pos_r;
                const int d = pos_r - kp;
                const float bias = (live && d < kExtent) ? bf(__ldg(tab + prow_r * kExtent + d)) : 0.0f;
                const float val = live ? (raw * scale + bias) * kLog2e : -INFINITY;
                ws_f[r * 68 + c_idx] = val;
                mx = fmaxf(mx, val);
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            const float mn = fmaxf(m_r, mx);
            const float mu = (mn == -INFINITY) ? 0.0f : mn;
            const float alpha = exp2f(m_r - mu);
            m_r = mn;

            if (use_pv_i8) {
                float ls = 0.0f, pmx = 0.0f;
                for (int c_i = 0; c_i < 32; ++c_i) {
                    const int c_idx = half_col * 32 + c_i;
                    const float pv = exp2f(ws_f[r * 68 + c_idx] - mu);
                    ls += pv;
                    const float p_tv = pv * v_scale_sm[c_idx];
                    ws_f[r * 68 + c_idx] = p_tv;
                    pmx = fmaxf(pmx, p_tv);
                }
                ls += __shfl_xor_sync(0xffffffffu, ls, 1);
                pmx = fmaxf(pmx, __shfl_xor_sync(0xffffffffu, pmx, 1));
                l_r = l_r * alpha + ls;
                const float p_inv = (pmx > 0.0f) ? __fdividef(127.0f, pmx) : 0.0f;
                const float p_sc = (pmx > 0.0f) ? (pmx * (1.0f / 127.0f)) : 0.0f;
                for (int c_i = 0; c_i < 32; c_i += 4) {
                    *reinterpret_cast<uint32_t*>(ws_p_i8 + r * 80 + half_col * 32 + c_i) =
                        pack_i8x4(ws_f[r * 68 + half_col * 32 + c_i],
                                  ws_f[r * 68 + half_col * 32 + c_i + 1],
                                  ws_f[r * 68 + half_col * 32 + c_i + 2],
                                  ws_f[r * 68 + half_col * 32 + c_i + 3], p_inv);
                }
                __syncwarp();
                wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major> fp[4];
                for (int k = 0; k < 4; ++k) wmma::load_matrix_sync(fp[k], ws_p_i8 + k * 16, 80);
                __syncwarp();
                for (int nh = 0; nh < 2; ++nh) {
                    for (int nc = 0; nc < 4; ++nc) {
                        wmma::fragment<wmma::accumulator, 16, 16, 16, int> fo;
                        wmma::fill_fragment(fo, 0);
                        for (int k = 0; k < 4; ++k) {
                            wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::row_major> fv;
                            wmma::load_matrix_sync(fv, vh_i8 + (k * 16) * 144 + (nh * 64 + nc * 16), 144);
                            wmma::mma_sync(fo, fp[k], fv, fo);
                        }
                        wmma::store_matrix_sync(ws_i32 + nc * 16, fo, 68, wmma::mem_row_major);
                    }
                    __syncwarp();
                    for (int c_i = 0; c_i < 32; ++c_i) {
                        acc_r[nh * 32 + c_i] = acc_r[nh * 32 + c_i] * alpha + static_cast<float>(ws_i32[r * 68 + half_col * 32 + c_i]) * p_sc;
                    }
                    __syncwarp();
                }
            } else {
                float ls = 0.0f;
                for (int c_i = 0; c_i < 32; ++c_i) {
                    const int c_idx = half_col * 32 + c_i;
                    const float pv = exp2f(ws_f[r * 68 + c_idx] - mu);
                    ls += pv;
                    ws_h[r * 72 + c_idx] = __float2half_rn(pv);
                }
                ls += __shfl_xor_sync(0xffffffffu, ls, 1);
                l_r = l_r * alpha + ls;
                __syncwarp();

                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fp[4];
                for (int k = 0; k < 4; ++k) wmma::load_matrix_sync(fp[k], ws_h + k * 16, 72);
                __syncwarp();

                for (int nh = 0; nh < 2; ++nh) {
                    for (int nc = 0; nc < 4; ++nc) {
                        wmma::fragment<wmma::accumulator, 16, 16, 16, float> fo;
                        wmma::fill_fragment(fo, 0.0f);
                        for (int k = 0; k < 4; ++k) {
                            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fv;
                            wmma::load_matrix_sync(fv, sm.vh + (k * 16) * kPad + (nh * 64 + nc * 16), kPad);
                            wmma::mma_sync(fo, fp[k], fv, fo);
                        }
                        wmma::store_matrix_sync(ws_f + nc * 16, fo, 68, wmma::mem_row_major);
                    }
                    __syncwarp();
                    for (int c_i = 0; c_i < 32; ++c_i) {
                        acc_r[nh * 32 + c_i] = acc_r[nh * 32 + c_i] * alpha + ws_f[r * 68 + half_col * 32 + c_i];
                    }
                    __syncwarp();
                }
            }
        }
    }

    if (busy && ok_r) {
        const float sk = bf(__ldg(sink + prow_r)) * kLog2e;
        const float mf = fmaxf(m_r, sk);
        const float a = exp2f(m_r - mf);
        const float inv_l = 1.0f / (l_r * a + exp2f(sk - mf));
        for (int nh = 0; nh < 2; ++nh) {
            for (int c_i = 0; c_i < 32; ++c_i) {
                const int col = nh * 64 + half_col * 32 + c_i;
                const float y = (acc_r[nh * 32 + c_i] * a) * inv_l;
                const float gv = bf(__ldg(gate + prow_r * kDim + col));
                out[prow_r * kDim + col] = tobf(y * (1.0f / (1.0f + expf(-gv))));
            }
        }
    }
#else
    (void)q; (void)kc; (void)vc; (void)tab; (void)segs; (void)tiles;
    (void)sink; (void)gate; (void)out; (void)heads; (void)kv_heads; (void)ring;
    (void)window; (void)scale; (void)kv_mode; (void)pv_i8;
#endif
}

// Per (row, head): its chunks folded in order (subs > 1: each from its sub-chunks first), the sink, then the gate.
extern "C" __global__ void tf_ink2_merge(const float* __restrict__ part_o, const float2* __restrict__ part_ml,
                                         const uint16_t* __restrict__ sink, const uint16_t* __restrict__ gate,
                                         const int* __restrict__ rpos, uint16_t* __restrict__ out, int heads,
                                         int window, int chunk, int c0, int chunks, int subs) {
    using namespace ink2;
    const size_t rh = blockIdx.x;
    const int row = static_cast<int>(rh / heads), d = threadIdx.x;
    const int pos = rpos[row];
    const int lo = window > 0 ? max(0, pos - window + 1) : 0;
    const int sub_len = chunk / subs;
    float mm = -INFINITY, ll = 0.0f, o = 0.0f;
    for (int c = lo / chunk; c <= pos / chunk; ++c) {
        float2 ml;
        float po;
        if (subs > 1) {
            float M = -INFINITY, L = 0.0f, O = 0.0f;
            const int last = min(subs - 1, (pos - c * chunk) / sub_len);
            for (int u = 0; u <= last; ++u) {
                const size_t at = rh * chunks + (c - c0) * subs + u;
                const float2 sm = part_ml[at];
                float a, b;
                fold(M, L, sm.x, sm.y, a, b);
                O = scaled(O, a, part_o[at * kDim + d], b);
            }
            ml = make_float2(M, L);
            po = O;
        } else {
            const size_t at = rh * chunks + (c - (window > 0 ? lo / chunk : c0));
            ml = part_ml[at];
            po = part_o[at * kDim + d];
        }
        const float mn = fmaxf(mm, ml.x);
        const float a = exp2f(mm - mn), b = exp2f(ml.x - mn);
        ll = ll * a + ml.y * b;
        o = o * a + po * b;
        mm = mn;
    }
    const float sk = bf(sink[rh]) * kLog2e;
    const float mf = fmaxf(mm, sk);
    const float a = exp2f(mm - mf);
    const float y = o * a / (ll * a + exp2f(sk - mf));
    const float gv = bf(gate[rh * kDim + d]);
    out[rh * kDim + d] = tobf(y * (1.0f / (1.0f + expf(-gv))));
}

// Lean sm_72 Flash-Decoding kernel (s.n == 1, G <= 4): 0 local stack, ~4 KB SMEM, high occupancy.
template <int G>
__device__ __forceinline__ void attnDecodeSm72Impl(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc,
                                                   const uint16_t* __restrict__ vc, const uint16_t* __restrict__ tab,
                                                   const Seg* __restrict__ segs, float* __restrict__ part_o,
                                                   float2* __restrict__ part_ml, int heads, int kv_heads, int ring,
                                                   int window, int chunk, int c0, int chunks, float scale, int split,
                                                   int fold_mode) {
    using namespace ink2;
    const Seg s = segs[0];
    const int kvh = blockIdx.y;
    const int subs = chunk / kSub;
    int c, sub = 0;
    if (split) {
        c = c0 + static_cast<int>(blockIdx.z) / subs;
        sub = static_cast<int>(blockIdx.z) % subs;
    } else {
        const int pos_t = s.p0;
        const int lo_t = window > 0 ? max(0, pos_t - window + 1) : 0;
        c = (window > 0 ? lo_t / chunk : c0) + static_cast<int>(blockIdx.z);
    }
    const int b_lo = c * chunk + sub * kSub, b_hi = b_lo + (split ? kSub : chunk) - 1;
    const int pos0 = s.p0;
    const int lo0 = window > 0 ? max(0, pos0 - window + 1) : 0;
    if (c < lo0 / chunk || c > pos0 / chunk || b_lo > pos0) return;

    const int tid = threadIdx.x;
    const int sg = tid >> 4, cg = tid & 15;
    const unsigned hmask = (sg & 1) ? 0xffff0000u : 0x0000ffffu;
    const size_t prow_base = static_cast<size_t>(s.row0) * heads + kvh * G;
    const size_t head_base = s.off + static_cast<size_t>(kvh) * ring * kDim;

    float qf[G][8];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const uint4 qv = __ldg(reinterpret_cast<const uint4*>(q + (prow_base + h) * kDim + cg * 8));
        const uint32_t* qu = reinterpret_cast<const uint32_t*>(&qv);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            qf[h][2 * k] = bf(static_cast<uint16_t>(qu[k] & 0xffffu));
            qf[h][2 * k + 1] = bf(static_cast<uint16_t>(qu[k] >> 16));
        }
    }

    float M_d[G], L_d[G], O_d[G];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        M_d[h] = -INFINITY;
        L_d[h] = 0.0f;
        O_d[h] = 0.0f;
    }

    __shared__ __align__(16) float sm_o[8][128];
    __shared__ float sm_ml[8][2];

    const int step = fold_mode ? kSub : (b_hi - b_lo + 1);
    const int tile_lo = lo0, tile_hi = pos0;
    for (int s_lo = b_lo; s_lo <= b_hi && s_lo <= tile_hi; s_lo += step) {
        const int s_hi = s_lo + step - 1;
        const int k_lo = max(s_lo, tile_lo), k_hi = min(s_hi, tile_hi);
        float m_loc[G], l_loc[G], ao[G][8];
#pragma unroll
        for (int h = 0; h < G; ++h) {
            m_loc[h] = -INFINITY;
            l_loc[h] = 0.0f;
#pragma unroll
            for (int u = 0; u < 8; ++u) ao[h][u] = 0.0f;
        }

        for (int k_base = k_lo; k_base <= k_hi; k_base += 8) {
            const int kp = k_base + sg;
            const bool kp_ok = (kp <= k_hi);
            float kf[8] = {};
            const size_t at_kv = kp_ok ? (head_base + static_cast<size_t>(kp % ring) * kDim + cg * 8) : head_base;
            if (kp_ok) {
                const uint4 kv = __ldg(reinterpret_cast<const uint4*>(kc + at_kv));
                const uint32_t* ku = reinterpret_cast<const uint32_t*>(&kv);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    kf[2 * k] = bf(static_cast<uint16_t>(ku[k] & 0xffffu));
                    kf[2 * k + 1] = bf(static_cast<uint16_t>(ku[k] >> 16));
                }
            }
            const int dist = pos0 - kp;
            const bool live = (kp_ok && kp >= lo0 && kp <= pos0 && kp >= s_lo && kp <= s_hi);
            float al_arr[G], p_arr[G];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                float d = 0.0f;
#pragma unroll
                for (int u = 0; u < 8; ++u) d += qf[h][u] * kf[u];
                d += __shfl_xor_sync(hmask, d, 8);
                d += __shfl_xor_sync(hmask, d, 4);
                d += __shfl_xor_sync(hmask, d, 2);
                d += __shfl_xor_sync(hmask, d, 1);
                const float bias = (live && dist < kExtent) ? bf(__ldg(tab + (prow_base + h) * kExtent + dist)) : 0.0f;
                const float sc_h = live ? (d * scale + bias) * kLog2e : -INFINITY;
                const float mn = fmaxf(m_loc[h], sc_h);
                const float mu = (mn == -INFINITY) ? 0.0f : mn;
                al_arr[h] = exp2f(m_loc[h] - mu);
                p_arr[h] = exp2f(sc_h - mu);
                m_loc[h] = mn;
                l_loc[h] = l_loc[h] * al_arr[h] + p_arr[h];
            }

            float vf[8] = {};
            if (kp_ok) {
                const uint4 vv = __ldg(reinterpret_cast<const uint4*>(vc + at_kv));
                const uint32_t* vu = reinterpret_cast<const uint32_t*>(&vv);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    vf[2 * k] = bf(static_cast<uint16_t>(vu[k] & 0xffffu));
                    vf[2 * k + 1] = bf(static_cast<uint16_t>(vu[k] >> 16));
                }
            }
#pragma unroll
            for (int h = 0; h < G; ++h) {
#pragma unroll
                for (int u = 0; u < 8; ++u) ao[h][u] = ao[h][u] * al_arr[h] + p_arr[h] * vf[u];
            }
        }

#pragma unroll
        for (int h = 0; h < G; ++h) {
            __syncthreads();
            if (cg == 0) {
                sm_ml[sg][0] = m_loc[h];
                sm_ml[sg][1] = l_loc[h];
            }
            *reinterpret_cast<float4*>(&sm_o[sg][cg * 8 + 0]) = make_float4(ao[h][0], ao[h][1], ao[h][2], ao[h][3]);
            *reinterpret_cast<float4*>(&sm_o[sg][cg * 8 + 4]) = make_float4(ao[h][4], ao[h][5], ao[h][6], ao[h][7]);
            __syncthreads();
            float mf = -INFINITY, lf = 0.0f, of = 0.0f;
#pragma unroll
            for (int sgi = 0; sgi < 8; ++sgi) {
                float a, b;
                fold(mf, lf, sm_ml[sgi][0], sm_ml[sgi][1], a, b);
                of = scaled(of, a, sm_o[sgi][tid], b);
            }
            if (fold_mode) {
                if (s_lo <= pos0) {
                    float a, b;
                    fold(M_d[h], L_d[h], mf, lf, a, b);
                    O_d[h] = scaled(O_d[h], a, of, b);
                }
            } else {
                const size_t at_h = split ? (prow_base + h) * chunks + (c - c0) * subs + sub
                                          : (prow_base + h) * chunks + (c - (window > 0 ? lo0 / chunk : c0));
                if (tid == 0) part_ml[at_h] = make_float2(mf, lf);
                part_o[at_h * kDim + tid] = of;
            }
        }
    }
    if (fold_mode) {
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const size_t at_h = (prow_base + h) * chunks + (c - c0);
            if (tid == 0) part_ml[at_h] = make_float2(M_d[h], L_d[h]);
            part_o[at_h * kDim + tid] = O_d[h];
        }
    }
}

// Dedicated sm_72 G=3 Flash-Decoding kernel: half2 Q*K / __dp4a Q*K (INT8 KV) and incremental ring slot wrap-around.
template <int KV_MODE = 0>
__device__ __forceinline__ void attnDecodeSm72G3Impl(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc,
                                                     const uint16_t* __restrict__ vc, const uint16_t* __restrict__ tab,
                                                     const Seg* __restrict__ segs, float* __restrict__ part_o,
                                                     float2* __restrict__ part_ml, int heads, int kv_heads, int ring,
                                                     int window, int chunk, int c0, int chunks, float scale, int split,
                                                     int fold_mode) {
    using namespace ink2;
    (void)kv_heads;
    const Seg s = segs[0];
    const int row = static_cast<int>(blockIdx.x);
    if (row >= s.n) return;
    const int kvh = blockIdx.y;
    const int subs = chunk / kSub;
    int c, sub = 0;
    const int pos0 = s.p0 + row;
    const int lo0 = window > 0 ? max(0, pos0 - window + 1) : 0;
    if (split) {
        c = c0 + static_cast<int>(blockIdx.z) / subs;
        sub = static_cast<int>(blockIdx.z) % subs;
    } else {
        c = (window > 0 ? lo0 / chunk : c0) + static_cast<int>(blockIdx.z);
    }
    const int b_lo = c * chunk + sub * kSub, b_hi = b_lo + (split ? kSub : chunk) - 1;
    if (c < lo0 / chunk || c > pos0 / chunk || b_lo > pos0) return;

    const int tid = threadIdx.x;
    const int sg = tid >> 4, cg = tid & 15;
    const unsigned hmask = (sg & 1) ? 0xffff0000u : 0x0000ffffu;
    const size_t prow_base = static_cast<size_t>(s.row0 + row) * heads + kvh * 3;
    const size_t head_base = s.off + static_cast<size_t>(kvh) * ring * kDim;
    const uint8_t* kc_stream = reinterpret_cast<const uint8_t*>(kc) + static_cast<size_t>(s.off) * sizeof(uint16_t);
    const int8_t* k_i8_base = reinterpret_cast<const int8_t*>(kc_stream) + static_cast<size_t>(kvh) * ring * kDim;
    const float* k_sc_base = reinterpret_cast<const float*>(kc_stream + kvI8ScaleOffset(kv_heads, ring)) + static_cast<size_t>(kvh) * ring;
    const uint8_t* vc_stream = reinterpret_cast<const uint8_t*>(vc) + static_cast<size_t>(s.off) * sizeof(uint16_t);
    const int8_t* v_i8_base = reinterpret_cast<const int8_t*>(vc_stream) + static_cast<size_t>(kvh) * ring * kDim;
    const float* v_sc_base = reinterpret_cast<const float*>(vc_stream + kvI8ScaleOffset(kv_heads, ring)) + static_cast<size_t>(kvh) * ring;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    uint32_t q_i8_0[3] = {}, q_i8_1[3] = {};
    float q_sc[3] = {};
    __half2 qh[3][4];
    if constexpr (KV_MODE != 0) {
#pragma unroll
        for (int h = 0; h < 3; ++h) {
            const uint4 qv = __ldg(reinterpret_cast<const uint4*>(q + (prow_base + h) * kDim + cg * 8));
            const uint32_t* qu = reinterpret_cast<const uint32_t*>(&qv);
            float xf[8], am = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                xf[2 * k] = bf(static_cast<uint16_t>(qu[k] & 0xffffu));
                xf[2 * k + 1] = bf(static_cast<uint16_t>(qu[k] >> 16));
                am = fmaxf(am, fmaxf(fabsf(xf[2 * k]), fabsf(xf[2 * k + 1])));
            }
            am = fmaxf(am, __shfl_xor_sync(hmask, am, 8));
            am = fmaxf(am, __shfl_xor_sync(hmask, am, 4));
            am = fmaxf(am, __shfl_xor_sync(hmask, am, 2));
            am = fmaxf(am, __shfl_xor_sync(hmask, am, 1));
            const float inv = (am > 0.0f) ? __fdividef(127.0f, am) : 0.0f;
            q_i8_0[h] = pack_i8x4(xf[0], xf[1], xf[2], xf[3], inv);
            q_i8_1[h] = pack_i8x4(xf[4], xf[5], xf[6], xf[7], inv);
            q_sc[h] = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        }
    } else {
#pragma unroll
        for (int h = 0; h < 3; ++h) {
            const uint4 qv = __ldg(reinterpret_cast<const uint4*>(q + (prow_base + h) * kDim + cg * 8));
            const uint32_t* qu = reinterpret_cast<const uint32_t*>(&qv);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t pk = qu[k];
                qh[h][k] = __halves2half2(__float2half_rn(bf(static_cast<uint16_t>(pk & 0xffffu))),
                                          __float2half_rn(bf(static_cast<uint16_t>(pk >> 16))));
            }
        }
    }
#else
    float qf[3][8];
#pragma unroll
    for (int h = 0; h < 3; ++h) {
        const uint4 qv = __ldg(reinterpret_cast<const uint4*>(q + (prow_base + h) * kDim + cg * 8));
        const uint32_t* qu = reinterpret_cast<const uint32_t*>(&qv);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            qf[h][2 * k] = bf(static_cast<uint16_t>(qu[k] & 0xffffu));
            qf[h][2 * k + 1] = bf(static_cast<uint16_t>(qu[k] >> 16));
        }
    }
#endif

    float M_d0 = -INFINITY, M_d1 = -INFINITY, M_d2 = -INFINITY;
    float L_d0 = 0.0f, L_d1 = 0.0f, L_d2 = 0.0f;
    float O_d0 = 0.0f, O_d1 = 0.0f, O_d2 = 0.0f;

    __shared__ __align__(16) float sm_o[8][128];
    __shared__ float sm_ml[8][2];

    const int step = fold_mode ? kSub : (b_hi - b_lo + 1);
    const int tile_lo = lo0, tile_hi = pos0;
    for (int s_lo = b_lo; s_lo <= b_hi && s_lo <= tile_hi; s_lo += step) {
        const int s_hi = s_lo + step - 1;
        const int k_lo = max(s_lo, tile_lo), k_hi = min(s_hi, tile_hi);
        float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY;
        float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f;
        float ao00 = 0.0f, ao01 = 0.0f, ao02 = 0.0f, ao03 = 0.0f, ao04 = 0.0f, ao05 = 0.0f, ao06 = 0.0f, ao07 = 0.0f;
        float ao10 = 0.0f, ao11 = 0.0f, ao12 = 0.0f, ao13 = 0.0f, ao14 = 0.0f, ao15 = 0.0f, ao16 = 0.0f, ao17 = 0.0f;
        float ao20 = 0.0f, ao21 = 0.0f, ao22 = 0.0f, ao23 = 0.0f, ao24 = 0.0f, ao25 = 0.0f, ao26 = 0.0f, ao27 = 0.0f;

        int slot = (ring >= 8 && k_lo <= k_hi) ? ((k_lo + sg) % ring) : 0;
        for (int k_base = k_lo; k_base <= k_hi; k_base += 8) {
            const int kp = k_base + sg;
            const bool kp_ok = (kp <= k_hi);
            const size_t cur_slot = (ring >= 8) ? static_cast<size_t>(slot) : static_cast<size_t>(kp % ring);
            const size_t at_kv = kp_ok ? (head_base + cur_slot * kDim + cg * 8) : head_base;

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
            if (kp_ok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
                if constexpr (KV_MODE != 0) {
                    const uint2 kv = __ldg(reinterpret_cast<const uint2*>(k_i8_base + cur_slot * kDim + cg * 8));
                    const float k_sc = __ldg(k_sc_base + cur_slot);
                    int32_t id0 = __dp4a(static_cast<int>(q_i8_0[0]), static_cast<int>(kv.x), 0);
                    id0 = __dp4a(static_cast<int>(q_i8_1[0]), static_cast<int>(kv.y), id0);
                    int32_t id1 = __dp4a(static_cast<int>(q_i8_0[1]), static_cast<int>(kv.x), 0);
                    id1 = __dp4a(static_cast<int>(q_i8_1[1]), static_cast<int>(kv.y), id1);
                    int32_t id2 = __dp4a(static_cast<int>(q_i8_0[2]), static_cast<int>(kv.x), 0);
                    id2 = __dp4a(static_cast<int>(q_i8_1[2]), static_cast<int>(kv.y), id2);
                    d0 = static_cast<float>(id0) * (q_sc[0] * k_sc);
                    d1 = static_cast<float>(id1) * (q_sc[1] * k_sc);
                    d2 = static_cast<float>(id2) * (q_sc[2] * k_sc);
                } else {
                    const uint4 kv = __ldg(reinterpret_cast<const uint4*>(kc + at_kv));
                    const uint32_t* ku = reinterpret_cast<const uint32_t*>(&kv);
                    __half2 kh[4];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t pk = ku[k];
                        kh[k] = __halves2half2(__float2half_rn(bf(static_cast<uint16_t>(pk & 0xffffu))),
                                               __float2half_rn(bf(static_cast<uint16_t>(pk >> 16))));
                    }
                    __half2 acc0 = __hmul2(qh[0][0], kh[0]);
                    __half2 acc1 = __hmul2(qh[1][0], kh[0]);
                    __half2 acc2 = __hmul2(qh[2][0], kh[0]);
#pragma unroll
                    for (int k = 1; k < 4; ++k) {
                        acc0 = __hfma2(qh[0][k], kh[k], acc0);
                        acc1 = __hfma2(qh[1][k], kh[k], acc1);
                        acc2 = __hfma2(qh[2][k], kh[k], acc2);
                    }
                    d0 = __half2float(__low2half(acc0)) + __half2float(__high2half(acc0));
                    d1 = __half2float(__low2half(acc1)) + __half2float(__high2half(acc1));
                    d2 = __half2float(__low2half(acc2)) + __half2float(__high2half(acc2));
                }
#else
                const uint4 kv = __ldg(reinterpret_cast<const uint4*>(kc + at_kv));
                const uint32_t* ku = reinterpret_cast<const uint32_t*>(&kv);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float kf0 = bf(static_cast<uint16_t>(ku[k] & 0xffffu));
                    const float kf1 = bf(static_cast<uint16_t>(ku[k] >> 16));
                    d0 += qf[0][2 * k] * kf0 + qf[0][2 * k + 1] * kf1;
                    d1 += qf[1][2 * k] * kf0 + qf[1][2 * k + 1] * kf1;
                    d2 += qf[2][2 * k] * kf0 + qf[2][2 * k + 1] * kf1;
                }
#endif
            }
            d0 += __shfl_xor_sync(hmask, d0, 8);
            d0 += __shfl_xor_sync(hmask, d0, 4);
            d0 += __shfl_xor_sync(hmask, d0, 2);
            d0 += __shfl_xor_sync(hmask, d0, 1);

            d1 += __shfl_xor_sync(hmask, d1, 8);
            d1 += __shfl_xor_sync(hmask, d1, 4);
            d1 += __shfl_xor_sync(hmask, d1, 2);
            d1 += __shfl_xor_sync(hmask, d1, 1);

            d2 += __shfl_xor_sync(hmask, d2, 8);
            d2 += __shfl_xor_sync(hmask, d2, 4);
            d2 += __shfl_xor_sync(hmask, d2, 2);
            d2 += __shfl_xor_sync(hmask, d2, 1);

            const int dist = pos0 - kp;
            const bool live = (kp_ok && kp >= lo0 && kp <= pos0 && kp >= s_lo && kp <= s_hi);
            const bool has_bias = (live && dist < kExtent);
            const float b0 = has_bias ? bf(__ldg(tab + (prow_base + 0) * kExtent + dist)) : 0.0f;
            const float b1 = has_bias ? bf(__ldg(tab + (prow_base + 1) * kExtent + dist)) : 0.0f;
            const float b2 = has_bias ? bf(__ldg(tab + (prow_base + 2) * kExtent + dist)) : 0.0f;

            const float s0 = live ? (d0 * scale + b0) * kLog2e : -INFINITY;
            const float s1 = live ? (d1 * scale + b1) * kLog2e : -INFINITY;
            const float s2 = live ? (d2 * scale + b2) * kLog2e : -INFINITY;

            const float mn0 = fmaxf(m0, s0), mu0 = (mn0 == -INFINITY) ? 0.0f : mn0;
            const float al0 = exp2f(m0 - mu0), p0 = exp2f(s0 - mu0);
            m0 = mn0; l0 = l0 * al0 + p0;

            const float mn1 = fmaxf(m1, s1), mu1 = (mn1 == -INFINITY) ? 0.0f : mn1;
            const float al1 = exp2f(m1 - mu1), p1 = exp2f(s1 - mu1);
            m1 = mn1; l1 = l1 * al1 + p1;

            const float mn2 = fmaxf(m2, s2), mu2 = (mn2 == -INFINITY) ? 0.0f : mn2;
            const float al2 = exp2f(m2 - mu2), p2 = exp2f(s2 - mu2);
            m2 = mn2; l2 = l2 * al2 + p2;

            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f, v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
            float pv0 = p0, pv1 = p1, pv2 = p2;
            if (kp_ok) {
                if constexpr (KV_MODE == 1) {
                    const uint2 vv = __ldg(reinterpret_cast<const uint2*>(v_i8_base + cur_slot * kDim + cg * 8));
                    const float v_sc = __ldg(v_sc_base + cur_slot);
                    pv0 *= v_sc;
                    pv1 *= v_sc;
                    pv2 *= v_sc;
                    v0 = pack_to_i8_f(vv.x, 0);
                    v1 = pack_to_i8_f(vv.x, 1);
                    v2 = pack_to_i8_f(vv.x, 2);
                    v3 = pack_to_i8_f(vv.x, 3);
                    v4 = pack_to_i8_f(vv.y, 0);
                    v5 = pack_to_i8_f(vv.y, 1);
                    v6 = pack_to_i8_f(vv.y, 2);
                    v7 = pack_to_i8_f(vv.y, 3);
                } else {
                    const uint4 vv = __ldg(reinterpret_cast<const uint4*>(vc + at_kv));
                    v0 = bf(static_cast<uint16_t>(vv.x & 0xffffu));
                    v1 = bf(static_cast<uint16_t>(vv.x >> 16));
                    v2 = bf(static_cast<uint16_t>(vv.y & 0xffffu));
                    v3 = bf(static_cast<uint16_t>(vv.y >> 16));
                    v4 = bf(static_cast<uint16_t>(vv.z & 0xffffu));
                    v5 = bf(static_cast<uint16_t>(vv.z >> 16));
                    v6 = bf(static_cast<uint16_t>(vv.w & 0xffffu));
                    v7 = bf(static_cast<uint16_t>(vv.w >> 16));
                }
            }
            ao00 = ao00 * al0 + pv0 * v0; ao01 = ao01 * al0 + pv0 * v1;
            ao02 = ao02 * al0 + pv0 * v2; ao03 = ao03 * al0 + pv0 * v3;
            ao04 = ao04 * al0 + pv0 * v4; ao05 = ao05 * al0 + pv0 * v5;
            ao06 = ao06 * al0 + pv0 * v6; ao07 = ao07 * al0 + pv0 * v7;

            ao10 = ao10 * al1 + pv1 * v0; ao11 = ao11 * al1 + pv1 * v1;
            ao12 = ao12 * al1 + pv1 * v2; ao13 = ao13 * al1 + pv1 * v3;
            ao14 = ao14 * al1 + pv1 * v4; ao15 = ao15 * al1 + pv1 * v5;
            ao16 = ao16 * al1 + pv1 * v6; ao17 = ao17 * al1 + pv1 * v7;

            ao20 = ao20 * al2 + pv2 * v0; ao21 = ao21 * al2 + pv2 * v1;
            ao22 = ao22 * al2 + pv2 * v2; ao23 = ao23 * al2 + pv2 * v3;
            ao24 = ao24 * al2 + pv2 * v4; ao25 = ao25 * al2 + pv2 * v5;
            ao26 = ao26 * al2 + pv2 * v6; ao27 = ao27 * al2 + pv2 * v7;

            if (ring >= 8) {
                slot += 8;
                if (slot >= ring) slot -= ring;
            }
        }

        const float mh[3] = {m0, m1, m2};
        const float lh[3] = {l0, l1, l2};
        const float4 aoh0[3] = {
            make_float4(ao00, ao01, ao02, ao03),
            make_float4(ao10, ao11, ao12, ao13),
            make_float4(ao20, ao21, ao22, ao23),
        };
        const float4 aoh1[3] = {
            make_float4(ao04, ao05, ao06, ao07),
            make_float4(ao14, ao15, ao16, ao17),
            make_float4(ao24, ao25, ao26, ao27),
        };
        float* Md[3] = {&M_d0, &M_d1, &M_d2};
        float* Ld[3] = {&L_d0, &L_d1, &L_d2};
        float* Od[3] = {&O_d0, &O_d1, &O_d2};

#pragma unroll
        for (int h = 0; h < 3; ++h) {
            __syncthreads();
            if (cg == 0) {
                sm_ml[sg][0] = mh[h];
                sm_ml[sg][1] = lh[h];
            }
            *reinterpret_cast<float4*>(&sm_o[sg][cg * 8 + 0]) = aoh0[h];
            *reinterpret_cast<float4*>(&sm_o[sg][cg * 8 + 4]) = aoh1[h];
            __syncthreads();
            float mf = -INFINITY, lf = 0.0f, of = 0.0f;
#pragma unroll
            for (int sgi = 0; sgi < 8; ++sgi) {
                float a, b;
                fold(mf, lf, sm_ml[sgi][0], sm_ml[sgi][1], a, b);
                of = scaled(of, a, sm_o[sgi][tid], b);
            }
            if (fold_mode) {
                if (s_lo <= pos0) {
                    float a, b;
                    fold(*Md[h], *Ld[h], mf, lf, a, b);
                    *Od[h] = scaled(*Od[h], a, of, b);
                }
            } else {
                const size_t at_h = split ? (prow_base + h) * chunks + (c - c0) * subs + sub
                                          : (prow_base + h) * chunks + (c - (window > 0 ? lo0 / chunk : c0));
                if (tid == 0) part_ml[at_h] = make_float2(mf, lf);
                part_o[at_h * kDim + tid] = of;
            }
        }
    }
    if (fold_mode) {
        const float Md[3] = {M_d0, M_d1, M_d2};
        const float Ld[3] = {L_d0, L_d1, L_d2};
        const float Od[3] = {O_d0, O_d1, O_d2};
#pragma unroll
        for (int h = 0; h < 3; ++h) {
            const size_t at_h = (prow_base + h) * chunks + (c - c0);
            if (tid == 0) part_ml[at_h] = make_float2(Md[h], Ld[h]);
            part_o[at_h * kDim + tid] = Od[h];
        }
    }
}

extern "C" __global__ void __launch_bounds__(128)
tf_ink2_attn_decode_sm72_g3(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc,
                            const uint16_t* __restrict__ vc, const uint16_t* __restrict__ tab,
                            const Seg* __restrict__ segs, float* __restrict__ part_o,
                            float2* __restrict__ part_ml, int heads, int kv_heads, int ring,
                            int window, int chunk, int c0, int chunks, float scale, int split,
                            int fold_mode) {
    attnDecodeSm72G3Impl<0>(q, kc, vc, tab, segs, part_o, part_ml, heads, kv_heads, ring, window, chunk, c0, chunks, scale, split, fold_mode);
}

// Lean 16-lane/key (8 dims/lane) sm_72 INT8-KV Flash-Decoding for G=3: optional fused sink+gate & dynamic sub_len.
namespace ink2 {
template <bool FUSED_SLIDING>
__device__ __forceinline__ void attnDecodeSm72G3I8Impl(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
    const uint16_t* __restrict__ tab, const Seg* __restrict__ segs, float* __restrict__ part_o,
    float2* __restrict__ part_ml, const uint16_t* __restrict__ sink, const uint16_t* __restrict__ gate,
    uint16_t* __restrict__ out, int heads, int kv_heads, int ring, int window, int chunk, int c0,
    int chunks, float scale, int split, int fold_mode, int kv_mode, int sub_len
) {
    const Seg s = segs[0];
    const int row = static_cast<int>(blockIdx.x);
    if (row >= s.n) return;
    const int kvh = blockIdx.y;
    const int pos0 = s.p0 + row;
    const int lo0 = window > 0 ? max(0, pos0 - window + 1) : 0;

    int b_lo, b_hi, c = 0, sub = 0, subs = 1;
    if constexpr (FUSED_SLIDING) {
        b_lo = lo0;
        b_hi = pos0;
    } else {
        subs = chunk / sub_len;
        if (split) {
            c = c0 + static_cast<int>(blockIdx.z) / subs;
            sub = static_cast<int>(blockIdx.z) % subs;
        } else {
            c = (window > 0 ? lo0 / chunk : c0) + static_cast<int>(blockIdx.z);
        }
        b_lo = c * chunk + sub * sub_len;
        b_hi = b_lo + (split ? sub_len : chunk) - 1;
        if (c < lo0 / chunk || c > pos0 / chunk || b_lo > pos0) return;
    }

    const int tid = threadIdx.x;
    const int sg = tid >> 4, cg = tid & 15; // 8 keys/step, 16 lanes/key (8 dims/lane)
    const unsigned qmask = (sg & 1) ? 0xffff0000u : 0x0000ffffu;
    const size_t prow_base = static_cast<size_t>(s.row0 + row) * heads + kvh * 3;
    const size_t head_base = s.off + static_cast<size_t>(kvh) * ring * kDim;
    const uint8_t* kc_stream = reinterpret_cast<const uint8_t*>(kc) + static_cast<size_t>(s.off) * sizeof(uint16_t);
    const int8_t* k_i8_base = reinterpret_cast<const int8_t*>(kc_stream) + static_cast<size_t>(kvh) * ring * kDim;
    const float* k_sc_base = reinterpret_cast<const float*>(kc_stream + kvI8ScaleOffset(kv_heads, ring)) + static_cast<size_t>(kvh) * ring;
    const uint8_t* vc_stream = reinterpret_cast<const uint8_t*>(vc) + static_cast<size_t>(s.off) * sizeof(uint16_t);
    const int8_t* v_i8_base = reinterpret_cast<const int8_t*>(vc_stream) + static_cast<size_t>(kvh) * ring * kDim;
    const float* v_sc_base = reinterpret_cast<const float*>(vc_stream + kvI8ScaleOffset(kv_heads, ring)) + static_cast<size_t>(kvh) * ring;
    const bool v_i8 = (kv_mode == 1);

    uint2 q_i8[3];
    float q_sc[3];
#pragma unroll
    for (int h = 0; h < 3; ++h) {
        const uint4 qv = __ldg(reinterpret_cast<const uint4*>(q + (prow_base + h) * kDim + cg * 8));
        const uint32_t qu[4] = {qv.x, qv.y, qv.z, qv.w};
        float xf[8], am = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            xf[2 * k] = bf(static_cast<uint16_t>(qu[k] & 0xffffu));
            xf[2 * k + 1] = bf(static_cast<uint16_t>(qu[k] >> 16));
            am = fmaxf(am, fmaxf(fabsf(xf[2 * k]), fabsf(xf[2 * k + 1])));
        }
        am = fmaxf(am, __shfl_xor_sync(qmask, am, 8));
        am = fmaxf(am, __shfl_xor_sync(qmask, am, 4));
        am = fmaxf(am, __shfl_xor_sync(qmask, am, 2));
        am = fmaxf(am, __shfl_xor_sync(qmask, am, 1));
        const float inv = (am > 0.0f) ? __fdividef(127.0f, am) : 0.0f;
        q_i8[h] = make_uint2(
            pack_i8x4(xf[0], xf[1], xf[2], xf[3], inv),
            pack_i8x4(xf[4], xf[5], xf[6], xf[7], inv)
        );
        q_sc[h] = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
    }

    float M_d0 = -INFINITY, M_d1 = -INFINITY, M_d2 = -INFINITY;
    float L_d0 = 0.0f, L_d1 = 0.0f, L_d2 = 0.0f;
    float O_d0 = 0.0f, O_d1 = 0.0f, O_d2 = 0.0f;

    __shared__ __align__(16) float sm_o[8][128];
    __shared__ float sm_ml[8][2];

    const int step = (!FUSED_SLIDING && fold_mode) ? sub_len : (b_hi - b_lo + 1);
    const int tile_lo = lo0, tile_hi = pos0;
    for (int s_lo = b_lo; s_lo <= b_hi && s_lo <= tile_hi; s_lo += step) {
        const int s_hi = s_lo + step - 1;
        const int k_lo = max(s_lo, tile_lo), k_hi = min(s_hi, tile_hi);
        float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY;
        float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f;
        float ao0[8] = {}, ao1[8] = {}, ao2[8] = {};

        int slot = (ring >= 8 && k_lo <= k_hi) ? ((k_lo + sg) % ring) : 0;
        for (int k_base = k_lo; k_base <= k_hi; k_base += 8) {
            const int kp = k_base + sg;
            const bool kp_ok = (kp <= k_hi);
            const size_t cur_slot = (ring >= 8) ? static_cast<size_t>(slot) : static_cast<size_t>(kp % ring);

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
            if (kp_ok) {
                const uint2 kv = __ldg(reinterpret_cast<const uint2*>(k_i8_base + cur_slot * kDim + cg * 8));
                const float k_sc = __ldg(k_sc_base + cur_slot);
                int32_t id0 = __dp4a(static_cast<int>(q_i8[0].x), static_cast<int>(kv.x), 0);
                id0 = __dp4a(static_cast<int>(q_i8[0].y), static_cast<int>(kv.y), id0);
                int32_t id1 = __dp4a(static_cast<int>(q_i8[1].x), static_cast<int>(kv.x), 0);
                id1 = __dp4a(static_cast<int>(q_i8[1].y), static_cast<int>(kv.y), id1);
                int32_t id2 = __dp4a(static_cast<int>(q_i8[2].x), static_cast<int>(kv.x), 0);
                id2 = __dp4a(static_cast<int>(q_i8[2].y), static_cast<int>(kv.y), id2);
                d0 = static_cast<float>(id0) * (q_sc[0] * k_sc);
                d1 = static_cast<float>(id1) * (q_sc[1] * k_sc);
                d2 = static_cast<float>(id2) * (q_sc[2] * k_sc);
            }
            d0 += __shfl_xor_sync(qmask, d0, 8); d0 += __shfl_xor_sync(qmask, d0, 4); d0 += __shfl_xor_sync(qmask, d0, 2); d0 += __shfl_xor_sync(qmask, d0, 1);
            d1 += __shfl_xor_sync(qmask, d1, 8); d1 += __shfl_xor_sync(qmask, d1, 4); d1 += __shfl_xor_sync(qmask, d1, 2); d1 += __shfl_xor_sync(qmask, d1, 1);
            d2 += __shfl_xor_sync(qmask, d2, 8); d2 += __shfl_xor_sync(qmask, d2, 4); d2 += __shfl_xor_sync(qmask, d2, 2); d2 += __shfl_xor_sync(qmask, d2, 1);

            const int dist = pos0 - kp;
            const bool live = (kp_ok && kp >= lo0 && kp <= pos0 && kp >= s_lo && kp <= s_hi);
            const bool has_bias = (live && dist < kExtent);
            const float b0 = has_bias ? bf(__ldg(tab + (prow_base + 0) * kExtent + dist)) : 0.0f;
            const float b1 = has_bias ? bf(__ldg(tab + (prow_base + 1) * kExtent + dist)) : 0.0f;
            const float b2 = has_bias ? bf(__ldg(tab + (prow_base + 2) * kExtent + dist)) : 0.0f;

            const float s0 = live ? (d0 * scale + b0) * kLog2e : -INFINITY;
            const float s1 = live ? (d1 * scale + b1) * kLog2e : -INFINITY;
            const float s2 = live ? (d2 * scale + b2) * kLog2e : -INFINITY;

            const float mn0 = fmaxf(m0, s0), mu0 = (mn0 == -INFINITY) ? 0.0f : mn0;
            const float al0 = exp2f(m0 - mu0), p0 = exp2f(s0 - mu0);
            m0 = mn0; l0 = l0 * al0 + p0;

            const float mn1 = fmaxf(m1, s1), mu1 = (mn1 == -INFINITY) ? 0.0f : mn1;
            const float al1 = exp2f(m1 - mu1), p1 = exp2f(s1 - mu1);
            m1 = mn1; l1 = l1 * al1 + p1;

            const float mn2 = fmaxf(m2, s2), mu2 = (mn2 == -INFINITY) ? 0.0f : mn2;
            const float al2 = exp2f(m2 - mu2), p2 = exp2f(s2 - mu2);
            m2 = mn2; l2 = l2 * al2 + p2;

            float vf[8] = {};
            float pv0 = p0, pv1 = p1, pv2 = p2;
            if (kp_ok) {
                if (v_i8) {
                    const uint2 vv = __ldg(reinterpret_cast<const uint2*>(v_i8_base + cur_slot * kDim + cg * 8));
                    const float v_sc = __ldg(v_sc_base + cur_slot);
                    pv0 *= v_sc; pv1 *= v_sc; pv2 *= v_sc;
                    const uint32_t vw[2] = {vv.x, vv.y};
#pragma unroll
                    for (int w = 0; w < 2; ++w) {
#pragma unroll
                        for (int b = 0; b < 4; ++b) vf[w * 4 + b] = pack_to_i8_f(vw[w], b);
                    }
                } else {
                    const uint4 vv = __ldg(reinterpret_cast<const uint4*>(vc + head_base + cur_slot * kDim + cg * 8));
                    const uint32_t vu[4] = {vv.x, vv.y, vv.z, vv.w};
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        vf[2 * k] = bf(static_cast<uint16_t>(vu[k] & 0xffffu));
                        vf[2 * k + 1] = bf(static_cast<uint16_t>(vu[k] >> 16));
                    }
                }
            }
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                ao0[u] = ao0[u] * al0 + pv0 * vf[u];
                ao1[u] = ao1[u] * al1 + pv1 * vf[u];
                ao2[u] = ao2[u] * al2 + pv2 * vf[u];
            }
            if (ring >= 8) {
                slot += 8;
                if (slot >= ring) slot -= ring;
            }
        }

        const float mh[3] = {m0, m1, m2};
        const float lh[3] = {l0, l1, l2};
        float* aoh[3] = {ao0, ao1, ao2};
        float* Md[3] = {&M_d0, &M_d1, &M_d2};
        float* Ld[3] = {&L_d0, &L_d1, &L_d2};
        float* Od[3] = {&O_d0, &O_d1, &O_d2};

#pragma unroll
        for (int h = 0; h < 3; ++h) {
            __syncthreads();
            if (cg == 0) {
                sm_ml[sg][0] = mh[h];
                sm_ml[sg][1] = lh[h];
            }
            *reinterpret_cast<float4*>(&sm_o[sg][cg * 8 + 0]) = make_float4(aoh[h][0], aoh[h][1], aoh[h][2], aoh[h][3]);
            *reinterpret_cast<float4*>(&sm_o[sg][cg * 8 + 4]) = make_float4(aoh[h][4], aoh[h][5], aoh[h][6], aoh[h][7]);
            __syncthreads();
            float mf = -INFINITY, lf = 0.0f, of = 0.0f;
#pragma unroll
            for (int sgi = 0; sgi < 8; ++sgi) {
                float a, b;
                fold(mf, lf, sm_ml[sgi][0], sm_ml[sgi][1], a, b);
                of = scaled(of, a, sm_o[sgi][tid], b);
            }
            if constexpr (FUSED_SLIDING) {
                const float sk = bf(__ldg(sink + prow_base + h)) * kLog2e;
                const float m_fin = fmaxf(mf, sk);
                const float a_fin = exp2f(mf - m_fin);
                const float y = (of * a_fin) / (lf * a_fin + exp2f(sk - m_fin));
                const float gv = bf(__ldg(gate + (prow_base + h) * kDim + tid));
                out[(prow_base + h) * kDim + tid] = tobf(y * (1.0f / (1.0f + expf(-gv))));
            } else if (fold_mode) {
                if (s_lo <= pos0) {
                    float a, b;
                    fold(*Md[h], *Ld[h], mf, lf, a, b);
                    *Od[h] = scaled(*Od[h], a, of, b);
                }
            } else {
                const size_t at_h = split ? (prow_base + h) * chunks + (c - c0) * subs + sub
                                          : (prow_base + h) * chunks + (c - (window > 0 ? lo0 / chunk : c0));
                if (tid == 0) part_ml[at_h] = make_float2(mf, lf);
                part_o[at_h * kDim + tid] = of;
            }
        }
    }
    if constexpr (!FUSED_SLIDING) {
        if (fold_mode) {
            const float Md[3] = {M_d0, M_d1, M_d2};
            const float Ld[3] = {L_d0, L_d1, L_d2};
            const float Od[3] = {O_d0, O_d1, O_d2};
#pragma unroll
            for (int h = 0; h < 3; ++h) {
                const size_t at_h = (prow_base + h) * chunks + (c - c0);
                if (tid == 0) part_ml[at_h] = make_float2(Md[h], Ld[h]);
                part_o[at_h * kDim + tid] = Od[h];
            }
        }
    }
}
} // namespace ink2

extern "C" __global__ void __launch_bounds__(128)
tf_ink2_attn_decode_sm72_g3_kv_i8(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc,
                                  const uint16_t* __restrict__ vc, const uint16_t* __restrict__ tab,
                                  const Seg* __restrict__ segs, float* __restrict__ part_o,
                                  float2* __restrict__ part_ml, int heads, int kv_heads, int ring,
                                  int window, int chunk, int c0, int chunks, float scale, int split,
                                  int fold_mode, int kv_mode) {
    if (kv_mode == 1) {
        attnDecodeSm72G3Impl<1>(q, kc, vc, tab, segs, part_o, part_ml, heads, kv_heads, ring, window, chunk, c0, chunks, scale, split, fold_mode);
    } else if (kv_mode == 2) {
        attnDecodeSm72G3Impl<2>(q, kc, vc, tab, segs, part_o, part_ml, heads, kv_heads, ring, window, chunk, c0, chunks, scale, split, fold_mode);
    } else {
        attnDecodeSm72G3Impl<0>(q, kc, vc, tab, segs, part_o, part_ml, heads, kv_heads, ring, window, chunk, c0, chunks, scale, split, fold_mode);
    }
}

extern "C" __global__ void __launch_bounds__(128)
tf_ink2_attn_decode_sm72_g3_sliding_fused_i8(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc,
                                             const uint16_t* __restrict__ vc, const uint16_t* __restrict__ tab,
                                             const Seg* __restrict__ segs, const uint16_t* __restrict__ sink,
                                             const uint16_t* __restrict__ gate, uint16_t* __restrict__ out,
                                             int heads, int kv_heads, int ring, int window, float scale, int kv_mode) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    ink2::attnDecodeSm72G3I8Impl<true>(q, kc, vc, tab, segs, nullptr, nullptr, sink, gate, out, heads, kv_heads, ring, window, 0, 0, 1, scale, 0, 0, kv_mode, 0);
#else
    (void)q; (void)kc; (void)vc; (void)tab; (void)segs; (void)sink; (void)gate; (void)out;
    (void)heads; (void)kv_heads; (void)ring; (void)window; (void)scale; (void)kv_mode;
#endif
}

extern "C" __global__ void __launch_bounds__(128)
tf_ink2_attn_decode_sm72_g3_global_i8(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc,
                                      const uint16_t* __restrict__ vc, const uint16_t* __restrict__ tab,
                                      const Seg* __restrict__ segs, float* __restrict__ part_o,
                                      float2* __restrict__ part_ml, int heads, int kv_heads, int ring,
                                      int window, int chunk, int c0, int chunks, float scale, int split,
                                      int fold_mode, int kv_mode, int sub_len) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    ink2::attnDecodeSm72G3I8Impl<false>(q, kc, vc, tab, segs, part_o, part_ml, nullptr, nullptr, nullptr, heads, kv_heads, ring, window, chunk, c0, chunks, scale, split, fold_mode, kv_mode, sub_len);
#else
    attnDecodeSm72G3Impl<0>(q, kc, vc, tab, segs, part_o, part_ml, heads, kv_heads, ring, window, chunk, c0, chunks, scale, split, fold_mode);
    (void)kv_mode; (void)sub_len;
#endif
}

extern "C" __global__ void __launch_bounds__(128)
tf_ink2_attn_decode_sm72(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc,
                         const uint16_t* __restrict__ vc, const uint16_t* __restrict__ tab,
                         const Seg* __restrict__ segs, float* __restrict__ part_o,
                         float2* __restrict__ part_ml, int heads, int kv_heads, int ring,
                         int window, int chunk, int c0, int chunks, float scale, int split,
                         int fold_mode) {
    const int group = heads / kv_heads;
    if (group == 3) {
        attnDecodeSm72Impl<3>(q, kc, vc, tab, segs, part_o, part_ml, heads, kv_heads, ring, window, chunk, c0, chunks, scale, split, fold_mode);
    } else if (group == 4) {
        attnDecodeSm72Impl<4>(q, kc, vc, tab, segs, part_o, part_ml, heads, kv_heads, ring, window, chunk, c0, chunks, scale, split, fold_mode);
    }
}
