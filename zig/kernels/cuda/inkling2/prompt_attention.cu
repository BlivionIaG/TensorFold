// Inkling 2 global-layer prompt attention: 128 (row, head) pairs share each K/V tile, with the split path's bits.
#include <cstdint>
#include <cuda_bf16.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
#include <cuda_fp16.h>
#include <mma.h>
#endif

#include "common/qmm_frag.cuh"

namespace ink2p {

constexpr int kDim = 128;
constexpr int kExtent = 1024;
constexpr int kKeys = 64;
constexpr int kSub = 1024;
constexpr int kWarps = 8;
constexpr int kPairs = kWarps * 16;
constexpr int kThreads = kWarps * 32;
constexpr int kStages = 3;
constexpr int kTile = kKeys * kDim;  // halves in a K or V tile: [key][128], 16-byte pieces swizzled by key
constexpr int kStage = 2 * kTile;    // a stage: its K tile, then its V tile
constexpr float kLog2e = 1.4426950408889634f;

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

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
struct alignas(16) PromptSmem72 {
    int8_t kh[kKeys * 144];         // 9,216 B
    float k_scale[kKeys];           // 256 B
    __half vh[kKeys * (kDim + 8)];  // 17,408 B
    float ws[kWarps * 16 * 68];     // 34,816 B
    __half ws_h[kWarps * 16 * 72];  // 18,432 B -> total 80,128 B <= 98,304 B (0 aliasing!)
};
#endif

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

// The half offset of a tile's 16-byte piece `c` (dims 8c..8c+7) of key `key`: pieces XOR-swizzled by key & 7.
__device__ __forceinline__ int piece(int key, int c) { return key * kDim + ((c ^ (key & 7)) << 3); }

// The K/V tile load: keys kt..kt+63 of a key head into the stage's bf16 tiles, zeros outside [k_lo, k_hi] (async).
__device__ __forceinline__ void loadTile(uint16_t* ks, uint16_t* vs, const uint16_t* __restrict__ kc,
                                         const uint16_t* __restrict__ vc, size_t head_base, int ring, int kt,
                                         int k_lo, int k_hi) {
    const size_t slot0 = static_cast<size_t>(kt % ring);
    for (int e = threadIdx.x; e < kKeys * (kDim / 8); e += kThreads) {
        const int key = e >> 4, col = (e & 15) * 8;
        const int kp = kt + key;
        const bool in = kp >= k_lo && kp <= k_hi;
        const size_t at = in ? head_base + (slot0 + key) * kDim + col : head_base;
        tf_common::cp16z(ks + piece(key, e & 15), kc + at, in);
        tf_common::cp16z(vs + piece(key, e & 15), vc + at, in);
    }
    tf_common::cp_commit();
}

// A block's prompt pairs (tile of kPairs pairs, key head, chunk).
template <bool I8_K = false>
__device__ __forceinline__ void promptTile(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc,
                                           const uint16_t* __restrict__ vc, const uint16_t* __restrict__ tab,
                                           const Seg* __restrict__ segs, float* __restrict__ part_o,
                                           float2* __restrict__ part_ml, int heads, int kv_heads, int ring,
                                           int chunk, int c0, int chunks, float scale, int kv_mode, int pv_i8,
                                           uint16_t* smem) {
    const Seg s = segs[0];
    const int group = heads / kv_heads;
    const int total = s.n * group;
    const int m0 = static_cast<int>(blockIdx.x) * kPairs;
    if (m0 >= total) return;
    const int tile_hi = s.p0 + min(m0 + kPairs - 1, total - 1) / group;
    const int kvh = blockIdx.y;
    const int c = c0 + static_cast<int>(blockIdx.z);
    const int b_lo = c * chunk, b_hi = b_lo + chunk - 1;
    if (b_lo > tile_hi) return;
    const int k_hi = min(b_hi, tile_hi);
    const int n_tiles = (k_hi - b_lo) / kKeys + 1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 720
    // sm_72 zero-spill FlashAttention-2: INT8 IMMA.8816 for Q*K^T and FP16 HMMA.884 for P*V.
    {
        using namespace nvcuda;
        constexpr int kPad = kDim + 8;
        PromptSmem72& sm = *reinterpret_cast<PromptSmem72*>(smem);
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        const int w0 = m0 + warp * 16;
        const bool busy = w0 < total;
        const bool full = w0 + 15 < total;
        const int w_first = s.p0 + w0 / group;
        const int r = lane >> 1;
        const int half_col = lane & 1;
        const int mr_r = w0 + r;
        const bool ok_r = mr_r < total;
        const int lr_r = ok_r ? mr_r / group : 0;
        const int pos_r = ok_r ? s.p0 + lr_r : -1;
        const size_t prow_r = static_cast<size_t>(s.row0 + lr_r) * heads + kvh * group + (ok_r ? mr_r % group : 0);

        float* ws_f = sm.ws + warp * (16 * 68);
        int* ws_i32 = reinterpret_cast<int*>(ws_f);
        __half* ws_h = sm.ws_h + warp * (16 * 72);
        signed char* ws_p_i8 = reinterpret_cast<signed char*>(sm.ws_h + warp * (16 * 72));
        int8_t* vh_i8 = reinterpret_cast<int8_t*>(sm.vh);
        float* v_scale_sm = reinterpret_cast<float*>(vh_i8 + kKeys * 144);
        const bool v_i8 = (kv_mode == 1);
        const bool use_pv_i8 = (I8_K && v_i8 && pv_i8 != 0);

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

        float M_r = -INFINITY, L_r = 0.0f;
        bool wrote_o = false;
        float acc_r[64];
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

        for (int it = 0; it < n_tiles; ++it) {
            const int kt = b_lo + it * kKeys;
            const int s_lo = b_lo + (it / (kSub / kKeys)) * kSub, s_hi = s_lo + kSub - 1;
            if (it % (kSub / kKeys) == 0) {
                for (int u = 0; u < 64; ++u) acc_r[u] = 0.0f;
                m_r = -INFINITY;
                l_r = 0.0f;
            }
            __syncthreads();
            const size_t slot0 = static_cast<size_t>(kt % ring);
            for (int iter = 0; iter < 4; ++iter) {
                const int key = iter * 16 + k_grp16;
                const int col = k_l16 * 8;
                const int kp = kt + key;
                const bool in = (kp >= b_lo && kp <= k_hi);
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
                if (use_pv_i8) {
                    const uint2 vv = in ? __ldg(reinterpret_cast<const uint2*>(v_i8_base + k_slot * kDim + col)) : make_uint2(0, 0);
                    *reinterpret_cast<uint2*>(vh_i8 + key * 144 + col) = vv;
                    if (k_l16 == 0) v_scale_sm[key] = in ? __ldg(v_sc_base + k_slot) : 0.0f;
                } else {
                    __half2* vd = reinterpret_cast<__half2*>(sm.vh + key * (kDim + 8) + col);
                    if (I8_K && v_i8) {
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

            if (busy && kt <= s.p0 + min(w0 + 15, total - 1) / group) {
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

                float mx = -INFINITY;
                if (full && kt + kKeys - 1 + kExtent <= w_first) {
                    for (int c_i = 0; c_i < 32; ++c_i) {
                        const int c_idx = half_col * 32 + c_i;
                        const float raw = static_cast<float>(ws_i32[r * 68 + c_idx]) * (q_sc_r * sm.k_scale[c_idx]);
                        const float val = (raw * scale) * kLog2e;
                        ws_f[r * 68 + c_idx] = val;
                        mx = fmaxf(mx, val);
                    }
                } else {
                    for (int c_i = 0; c_i < 32; ++c_i) {
                        const int c_idx = half_col * 32 + c_i;
                        const int kp = kt + c_idx;
                        const float raw = static_cast<float>(ws_i32[r * 68 + c_idx]) * (q_sc_r * sm.k_scale[c_idx]);
                        const bool live = ok_r && kp <= pos_r && kp >= s_lo && kp <= s_hi;
                        const int d = pos_r - kp;
                        const float bias = (live && d < kExtent) ? bf(__ldg(tab + prow_r * kExtent + d)) : 0.0f;
                        const float val = live ? (raw * scale + bias) * kLog2e : -INFINITY;
                        ws_f[r * 68 + c_idx] = val;
                        mx = fmaxf(mx, val);
                    }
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
            if (busy && (it % (kSub / kKeys) == kSub / kKeys - 1 || it == n_tiles - 1)) {
                if (ok_r && s_lo <= pos_r) {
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
        }
        if (busy && ok_r && b_lo <= pos_r) {
            const size_t at = prow_r * chunks + (c - c0);
            if (half_col == 0) part_ml[at] = make_float2(M_r, L_r);
        }
        return;
    }
#endif
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int w0 = m0 + warp * 16;
    const bool busy = w0 < total;
    const bool full = w0 + 15 < total;
    const int w_first = s.p0 + w0 / group, w_last = s.p0 + min(w0 + 15, total - 1) / group;
    int pos[2];
    bool ok[2];
    size_t prow[2];
    uint32_t qa[8][4];
    for (int i = 0; i < 2; ++i) {
        const int mr = w0 + g + i * 8;
        ok[i] = mr < total;
        const int lr = ok[i] ? mr / group : 0;
        pos[i] = ok[i] ? s.p0 + lr : -1;
        prow[i] = static_cast<size_t>(s.row0 + lr) * heads + kvh * group + (ok[i] ? mr % group : 0);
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
    float O[16][4];
    float M[2] = {-INFINITY, -INFINITY}, L[2] = {0.0f, 0.0f};
    for (int n = 0; n < 16; ++n) O[n][0] = O[n][1] = O[n][2] = O[n][3] = 0.0f;
    const size_t head_base = s.off + static_cast<size_t>(kvh) * ring * kDim;
    // ldmatrix lanes: K rows 8j + (lane & 7), pieces 2k + lane / 8; V rows 16u + lane % 16, pieces n + lane / 16
    const int k_row = lane & 7, k_pc = lane >> 3;
    const int v_row = lane & 15, v_pc = lane >> 4;
    const uint16_t* k16 = kc;
    const uint16_t* v16 = vc;
    for (int st = 0; st < kStages - 1; ++st) {
        if (st < n_tiles) loadTile(smem + st * kStage, smem + st * kStage + kTile, k16, v16, head_base, ring,
                                   b_lo + st * kKeys, b_lo, k_hi);
        else tf_common::cp_commit();
    }
    for (int it = 0; it < n_tiles; ++it) {
        const int kt = b_lo + it * kKeys;
        const int s_lo = b_lo + (it / (kSub / kKeys)) * kSub, s_hi = s_lo + kSub - 1;
        if (it % (kSub / kKeys) == 0) {
            for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
            m[0] = m[1] = -INFINITY;
            l[0] = l[1] = 0.0f;
        }
        tf_common::cp_wait<kStages - 2>();
        __syncthreads();  // tile `it` is in; every warp is past tile it-1, whose stage the next load takes
        if (it + kStages - 1 < n_tiles) {
            uint16_t* nx = smem + ((it + kStages - 1) % kStages) * kStage;
            loadTile(nx, nx + kTile, k16, v16, head_base, ring, kt + (kStages - 1) * kKeys, b_lo, k_hi);
        } else {
            tf_common::cp_commit();
        }
        const uint16_t* ks = smem + (it % kStages) * kStage;
        const uint16_t* vs = ks + kTile;
        if (busy && kt <= w_last) {  // a tile past all of a warp's rows is an exact no-op
            float sc[8][4];
            for (int j = 0; j < 8; ++j) {
                sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
                for (int k = 0; k < 8; k += 2) {
                    uint32_t b[4];
                    qmm_frag::ldmatrix4(b, tf_common::smem(ks + piece(8 * j + k_row, 2 * k + k_pc)));
                    qmm_frag::mma(sc[j], qa[k][0], qa[k][1], qa[k][2], qa[k][3], b[0], b[1]);
                    qmm_frag::mma(sc[j], qa[k + 1][0], qa[k + 1][1], qa[k + 1][2], qa[k + 1][3], b[2], b[3]);
                }
            }
            float mx[2] = {-INFINITY, -INFINITY};
            if (full && kt + kKeys - 1 + kExtent <= w_first) {  // every key live, every bias 0
                for (int j = 0; j < 8; ++j) {
                    for (int e = 0; e < 4; ++e) {
                        const int i = e >> 1;
                        const float bias = 0.0f;
                        sc[j][e] = (sc[j][e] * scale + bias) * kLog2e;
                        mx[i] = fmaxf(mx[i], sc[j][e]);
                    }
                }
            } else {
                for (int j = 0; j < 8; ++j) {
                    for (int e = 0; e < 4; ++e) {
                        const int i = e >> 1;
                        const int kp = kt + 8 * j + 2 * t + (e & 1);
                        const bool live = ok[i] && kp <= pos[i] && kp >= s_lo && kp <= s_hi;
                        const int d = pos[i] - kp;
                        const float bias = live && d < kExtent ? bf(tab[prow[i] * kExtent + d]) : 0.0f;
                        sc[j][e] = live ? (sc[j][e] * scale + bias) * kLog2e : -INFINITY;
                        mx[i] = fmaxf(mx[i], sc[j][e]);
                    }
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
            uint32_t pk[8][2];  // P as the A fragments: pk[j][i] packs keys 8j+2t, +1 of row g + 8i
            for (int j = 0; j < 8; ++j) {
                uint16_t p[4];
                for (int e = 0; e < 4; ++e) {
                    const int i = e >> 1;
                    p[e] = tobf(exp2f(sc[j][e] - mu[i]));
                    l[i] += bf(p[e]);
                }
                pk[j][0] = pack(p[0], p[1]);
                pk[j][1] = pack(p[2], p[3]);
            }
            for (int n = 0; n < 16; ++n) {
                acc[n][0] *= alpha[0];
                acc[n][1] *= alpha[0];
                acc[n][2] *= alpha[1];
                acc[n][3] *= alpha[1];
            }
            for (int u = 0; u < 4; ++u) {
                const uint32_t a0 = pk[2 * u][0], a1 = pk[2 * u][1], a2 = pk[2 * u + 1][0], a3 = pk[2 * u + 1][1];
                for (int n = 0; n < 16; n += 2) {
                    uint32_t b[4];
                    qmm_frag::ldmatrix4t(b, tf_common::smem(vs + piece(16 * u + v_row, n + v_pc)));
                    qmm_frag::mma(acc[n], a0, a1, a2, a3, b[0], b[1]);
                    qmm_frag::mma(acc[n + 1], a0, a1, a2, a3, b[2], b[3]);
                }
            }
        }
        if (busy && (it % (kSub / kKeys) == kSub / kKeys - 1 || it == n_tiles - 1)) {
            for (int i = 0; i < 2; ++i) {
                l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
                l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
            }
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
        if (!ok[i] || b_lo > pos[i]) continue;  // the merge reads chunks up to the row's own
        const size_t at = prow[i] * chunks + (c - c0);
        if (t == 0) part_ml[at] = make_float2(M[i], L[i]);
        float* o = part_o + at * kDim + 2 * t;
        for (int n = 0; n < 16; ++n) *reinterpret_cast<float2*>(o + 8 * n) = make_float2(O[n][2 * i], O[n][2 * i + 1]);
    }
}

}  // namespace ink2p

#define TF_INK2_PROMPT_ARGS                                                                                       \
    const uint16_t *__restrict__ q, const uint16_t *__restrict__ kc, const uint16_t *__restrict__ vc,             \
        const uint16_t *__restrict__ tab, const ink2p::Seg *__restrict__ segs, float *__restrict__ part_o,      \
        float2 *__restrict__ part_ml, int heads, int kv_heads, int ring, int chunk, int c0, int chunks, float scale

// One stream's prompt rows on a global layer with bf16 caches.
extern "C" __global__ void __launch_bounds__(ink2p::kThreads, 1) tf_ink2_attn_prompt(TF_INK2_PROMPT_ARGS) {
    extern __shared__ __align__(16) uint16_t smem[];
    ink2p::promptTile<false>(q, kc, vc, tab, segs, part_o, part_ml, heads, kv_heads, ring, chunk, c0, chunks, scale, 0, 0, smem);
}

// One stream's prompt rows on a global layer with INT8 KV caches (kv_mode 1: INT8 K+V, 2: INT8 K + BF16 V; pv_i8: IMMA P*V).
extern "C" __global__ void __launch_bounds__(ink2p::kThreads, 1) tf_ink2_attn_prompt_kv_i8(TF_INK2_PROMPT_ARGS, int kv_mode, int pv_i8) {
    extern __shared__ __align__(16) uint16_t smem[];
    if (kv_mode == 0) {
        ink2p::promptTile<false>(q, kc, vc, tab, segs, part_o, part_ml, heads, kv_heads, ring, chunk, c0, chunks, scale, 0, 0, smem);
    } else {
        ink2p::promptTile<true>(q, kc, vc, tab, segs, part_o, part_ml, heads, kv_heads, ring, chunk, c0, chunks, scale, kv_mode, pv_i8, smem);
    }
}
