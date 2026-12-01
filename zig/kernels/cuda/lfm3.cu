// LFM3's CUDA glue: Liquid's 7-tap short conv and its commit (liquid_conv.cuh); everything else is shared.

#include "liquid_conv.cuh"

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

// 256 threads/block over width=1024: y = bf16(bf16(x * inv_rms) * w).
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

// Residual add in-place: resid[i] = bf16(resid[i] + branch[i]).
extern "C" __global__ void __launch_bounds__(256)
tf_lfm3v_add(const __nv_bfloat16* __restrict__ branch, __nv_bfloat16* __restrict__ resid, int count) {
    const int i = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    if (i < count) {
        resid[i] = __float2bfloat16_rn(__fadd_rn(tf_glue::bf(resid[i]), tf_glue::bf(branch[i])));
    }
}

// 2D depthwise 3x3 spatial gated conv in merge order: bcx [P, 3*1024], weights [1024, 9], y [P, 1024].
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

// Q/K RMSNorm (head_dim=64, eps=1e-5) + 2D Axial RoPE (theta=1e6): grid=(24, patches), block=32.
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

// Tiled SMEM Flash-style Non-Causal GQA Attention: 16 Q heads, 8 KV heads, head_dim=64, scale=0.125.
// 4 warps/block (128 threads), 1 warp per Q row, collaborative TILE_KV=32 K/V SMEM load.
extern "C" __global__ void __launch_bounds__(128)
tf_lfm3v_attention(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                   const __nv_bfloat16* __restrict__ v, __nv_bfloat16* __restrict__ y,
                   unsigned int patches) {
    constexpr int TILE_KV = 32;
    const unsigned int head = blockIdx.x;
    const unsigned int kh = head >> 1;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const unsigned int q_row = blockIdx.y * 4u + static_cast<unsigned int>(warp);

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
        // 128 threads load up to 32 rows x 64 bf16 = 256 uint4s (2 per thread) for K and V.
        for (int idx = tid; idx < TILE_KV * 8; idx += 128) {
            const int r = idx >> 3;
            const int c8 = (idx & 7) << 3;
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
        }
        __syncthreads();

        if (q_row < patches) {
            const int k_end = static_cast<int>((patches - kb < TILE_KV) ? (patches - kb) : TILE_KV);
            for (int r = 0; r < k_end; ++r) {
                const float ka = tf_glue::bf(sm_k[r][lane]);
                const float kb_v = tf_glue::bf(sm_k[r][lane + 32]);
                const float dot = tf_glue::warp_sum(__fmaf_rn(qa, ka, __fmul_rn(qb, kb_v)));
                const float score = dot * 0.125f;
                const float next = fmaxf(maximum, score);
                const float alpha = (maximum == -INFINITY) ? 0.0f : expf(maximum - next);
                const float prob = expf(score - next);
                total = total * alpha + prob;
                ya = ya * alpha + prob * tf_glue::bf(sm_v[r][lane]);
                yb = yb * alpha + prob * tf_glue::bf(sm_v[r][lane + 32]);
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

// Per-patch LayerNorm over width=1024 (eps=1e-6): y = bf16((x - mean) * inv * w + b).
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

// In-place bias + exact erf GELU on [rows, cols].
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

// In-place bias add on [rows, cols].
extern "C" __global__ void __launch_bounds__(256)
tf_lfm3v_bias_add(__nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ bias, int rows, int cols) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    const int64_t total = static_cast<int64_t>(rows) * cols;
    if (idx >= total) return;
    const int col = static_cast<int>(idx % cols);
    X[idx] = __float2bfloat16_rn(__fadd_rn(tf_glue::bf(X[idx]), tf_glue::bf(bias[col])));
}

// ============================================================================
// LFM3 sm_72 Causal Paged Full-Attention Prefill & Sliding-Window Attention
// (H=16, HK=4, D=128, PAGE=512, KVD=512)
// ============================================================================
namespace tf_lfm3_attn {

__device__ __forceinline__ int64_t paged_kv_offset(const int* __restrict__ pt, long long ps, int k, int kh) {
    const int pg = k >> 9; // / 512
    const int in_pg = k & 511;
    const int64_t pg_base = pt ? static_cast<int64_t>(pt[pg]) * ps : static_cast<int64_t>(pg) * 512 * 512;
    return pg_base + static_cast<int64_t>(in_pg) * 512 + static_cast<int64_t>(kh) * 128;
}

__device__ __forceinline__ uint4 pack4_bf(const float (&v)[4]) {
    uint4 out;
    __nv_bfloat162 h0 = __floats2bfloat162_rn(v[0], v[1]);
    __nv_bfloat162 h1 = __floats2bfloat162_rn(v[2], v[3]);
    out.x = *reinterpret_cast<const uint32_t*>(&h0);
    out.y = *reinterpret_cast<const uint32_t*>(&h1);
    return out;
}

}  // namespace tf_lfm3_attn

// Full-attention causal paged prefill: H=16, HK=4, D=128, 4 warps/CTA, TILE_KV=16 (8 KiB SMEM).
extern "C" __global__ void __launch_bounds__(128)
tf_lfm3_full_prefill_sm72(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kc,
                          const __nv_bfloat16* __restrict__ vc, __nv_bfloat16* __restrict__ out,
                          int p0, int rows, float scale, const int* __restrict__ pt, long long ps) {
    constexpr int TILE_KV = 16;
    const int head = static_cast<int>(blockIdx.x);
    const int kh = head >> 2;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q_row = static_cast<int>(blockIdx.y) * 4 + warp;

    __shared__ __nv_bfloat16 sm_k[TILE_KV][128];
    __shared__ __nv_bfloat16 sm_v[TILE_KV][128];

    float qf[4] = {0.f, 0.f, 0.f, 0.f};
    if (q_row < rows) {
        const int64_t qi = (static_cast<int64_t>(q_row) * 16 + head) * 128 + lane * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) qf[j] = tf_glue::bf(q[qi + j]);
    }

    float m = -INFINITY;
    float l = 0.0f;
    float of[4] = {0.f, 0.f, 0.f, 0.f};

    const int block_last_row = min(rows - 1, static_cast<int>(blockIdx.y) * 4 + 3);
    const int max_key = p0 + block_last_row + 1;
    const int q_pos = p0 + q_row;

    for (int kb = 0; kb < max_key; kb += TILE_KV) {
        for (int idx = tid; idx < TILE_KV * 16; idx += 128) {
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
                const __nv_bfloat16* kr = &sm_k[r][lane * 4];
                const __nv_bfloat16* vr = &sm_v[r][lane * 4];
                float dot = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) dot = __fmaf_rn(qf[j], tf_glue::bf(kr[j]), dot);
                dot = tf_glue::warp_sum(dot) * scale;
                const float next = fmaxf(m, dot);
                const float alpha = (m == -INFINITY) ? 0.0f : expf(m - next);
                const float prob = expf(dot - next);
                l = l * alpha + prob;
#pragma unroll
                for (int j = 0; j < 4; ++j) of[j] = of[j] * alpha + prob * tf_glue::bf(vr[j]);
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

// Sliding-window causal prefill over slot ring [ring, 4, 128]: H=16, HK=4, D=128, TILE_KV=16.
extern "C" __global__ void __launch_bounds__(128)
tf_lfm3_sliding_prefill_sm72(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kc,
                             const __nv_bfloat16* __restrict__ vc, __nv_bfloat16* __restrict__ out,
                             int p0, int rows, int win, int ring, float scale) {
    constexpr int TILE_KV = 16;
    const int head = static_cast<int>(blockIdx.x);
    const int kh = head >> 2;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q_row = static_cast<int>(blockIdx.y) * 4 + warp;

    __shared__ __nv_bfloat16 sm_k[TILE_KV][128];
    __shared__ __nv_bfloat16 sm_v[TILE_KV][128];

    float qf[4] = {0.f, 0.f, 0.f, 0.f};
    if (q_row < rows) {
        const int64_t qi = (static_cast<int64_t>(q_row) * 16 + head) * 128 + lane * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) qf[j] = tf_glue::bf(q[qi + j]);
    }

    float m = -INFINITY;
    float l = 0.0f;
    float of[4] = {0.f, 0.f, 0.f, 0.f};

    const int block_first_pos = p0 + static_cast<int>(blockIdx.y) * 4;
    const int block_last_row = min(rows - 1, static_cast<int>(blockIdx.y) * 4 + 3);
    const int kb_start = max(0, block_first_pos - win + 1);
    const int max_key = p0 + block_last_row + 1;
    const int q_pos = p0 + q_row;
    const int q_lo = max(0, q_pos - win + 1);

    for (int kb = kb_start; kb < max_key; kb += TILE_KV) {
        for (int idx = tid; idx < TILE_KV * 16; idx += 128) {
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
                const __nv_bfloat16* kr = &sm_k[r][lane * 4];
                const __nv_bfloat16* vr = &sm_v[r][lane * 4];
                float dot = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) dot = __fmaf_rn(qf[j], tf_glue::bf(kr[j]), dot);
                dot = tf_glue::warp_sum(dot) * scale;
                const float next = fmaxf(m, dot);
                const float alpha = (m == -INFINITY) ? 0.0f : expf(m - next);
                const float prob = expf(dot - next);
                l = l * alpha + prob;
#pragma unroll
                for (int j = 0; j < 4; ++j) of[j] = of[j] * alpha + prob * tf_glue::bf(vr[j]);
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

// Sliding-window decode over multi-slot rings [slots, ring, 4, 128]: grid=(rows, 16), block=128 (4 warps split keys).
extern "C" __global__ void __launch_bounds__(128)
tf_lfm3_sliding_decode_sm72(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kc,
                            const __nv_bfloat16* __restrict__ vc, __nv_bfloat16* __restrict__ out,
                            const int* __restrict__ pos_arr, const int* __restrict__ slot_arr,
                            int win, int ring, float scale) {
    const int row = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int kh = head >> 2;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int p = pos_arr[row];
    const int64_t base = (slot_arr ? static_cast<int64_t>(slot_arr[row]) : 0) * ring;
    const int k_lo = (win > 0 && p >= win) ? (p - win + 1) : 0;

    float qf[4];
    const int64_t qi = (static_cast<int64_t>(row) * 16 + head) * 128 + lane * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) qf[j] = tf_glue::bf(q[qi + j]);

    float m = -INFINITY;
    float l = 0.0f;
    float of[4] = {0.f, 0.f, 0.f, 0.f};

    for (int k = k_lo + warp; k <= p; k += 4) {
        const int64_t off = ((base + (k % ring)) * 4 + kh) * 128 + lane * 4;
        float dot = 0.0f;
        float kf[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            kf[j] = tf_glue::bf(kc[off + j]);
            dot = __fmaf_rn(qf[j], kf[j], dot);
        }
        dot = tf_glue::warp_sum(dot) * scale;
        const float next = fmaxf(m, dot);
        const float alpha = (m == -INFINITY) ? 0.0f : expf(m - next);
        const float prob = expf(dot - next);
        l = l * alpha + prob;
#pragma unroll
        for (int j = 0; j < 4; ++j) of[j] = of[j] * alpha + prob * tf_glue::bf(vc[off + j]);
        m = next;
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o[4][32][4];
    if (lane == 0) {
        sm_m[warp] = m;
        sm_l[warp] = l;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) sm_o[warp][lane][j] = of[j];
    __syncthreads();

    if (warp == 0) {
        float m_tot = -INFINITY;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sm_l[w] > 0.0f) m_tot = fmaxf(m_tot, sm_m[w]);
        }
        float l_tot = 0.0f;
        float o_tot[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sm_l[w] > 0.0f) {
                const float sw = expf(sm_m[w] - m_tot);
                l_tot += sm_l[w] * sw;
#pragma unroll
                for (int j = 0; j < 4; ++j) o_tot[j] += sm_o[w][lane][j] * sw;
            }
        }
        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) out[qi + j] = __float2bfloat16_rn(o_tot[j] * inv_l);
    }
}
