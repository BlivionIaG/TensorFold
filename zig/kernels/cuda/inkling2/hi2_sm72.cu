// HI2 v4.1 MoE and Inkling 2 Mini dense kernels for Volta GV11B (sm_72) and Ampere+ (sm_80+).
// Prefill (rows >= 5): INT8 Tensor Core (IMMA.8816) and FP16 Tensor Core (HMMA.884).
// Decode  (rows <= 4): INT8 __dp4a (IDP.4A) and FP16 vectorized __hfma2 GEMV.
#include <cuda_fp16.h>
#include <mma.h>
#include <stdint.h>

namespace hi2 {

using namespace nvcuda;

constexpr float kHadScale128 = 0.08838834764831845f; // 1 / sqrt(128)
constexpr uint32_t kColSeed = 0x12345678u;
constexpr uint32_t kHashMul = 2654435761u;

struct Hi2Stack {
    const int32_t* codes;
    const int32_t* code_off;
    const int32_t* part_off;
    const uint8_t* row_nbits;
    const __half* row_scale;
    const __half* col_scale;
    const __half* cb3_f16;
    const __half* cb4_f16;
    const int8_t* cb3_i8;
    const int8_t* cb4_i8;
    const float* cb3_scale;
    const float* cb4_scale;
    uint32_t n_experts;
    uint32_t n_parts;
    uint32_t n_rows;
    uint32_t k;
};

__device__ __forceinline__ float bf_to_f32(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounded = u + 0x7fffu + lsb;
    return static_cast<uint16_t>(rounded >> 16);
}

__device__ __forceinline__ __half2 bf2_to_h2(uint32_t bf2_bits) {
    float f0 = bf_to_f32(static_cast<uint16_t>(bf2_bits & 0xffffu));
    float f1 = bf_to_f32(static_cast<uint16_t>(bf2_bits >> 16));
    return __floats2half2_rn(f0, f1);
}

__device__ __forceinline__ float rademacher_sgn(uint32_t idx) {
    uint32_t h = (kColSeed ^ idx) * kHashMul;
    return (h >> 31) ? -1.0f : 1.0f;
}

// Orthonormal 1D FWHT-128 across 32 lanes, 4 contiguous columns per lane (4*lane + 0..3).
__device__ __forceinline__ void fwht128_4(float (&v)[4], uint32_t lane) {
    {
        float a0 = v[0] + v[1], a1 = v[0] - v[1];
        float a2 = v[2] + v[3], a3 = v[2] - v[3];
        v[0] = a0; v[1] = a1; v[2] = a2; v[3] = a3;
    }
    {
        float b0 = v[0] + v[2], b1 = v[1] + v[3];
        float b2 = v[0] - v[2], b3 = v[1] - v[3];
        v[0] = b0; v[1] = b1; v[2] = b2; v[3] = b3;
    }
#pragma unroll
    for (uint32_t mask = 1u; mask < 32u; mask <<= 1) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            float other = __shfl_xor_sync(0xffffffffu, v[q], mask);
            v[q] = (lane & mask) ? (other - v[q]) : (v[q] + other);
        }
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        v[q] *= kHadScale128;
    }
}

// Inkling 2 softcapped SwiGLU: matches modelopt.cu:act() and tfq3_common.cuh:tfq3_glu_softcap().
__device__ __forceinline__ float glu_softcap(float g, float u, float gate_cap, float up_cap) {
    float raw = bf_to_f32(f32_to_bf(g));
    float gc = gate_cap * tanhf(raw / gate_cap);
    float uc = up_cap * tanhf(bf_to_f32(f32_to_bf(u)) / up_cap);
    float sig = 1.0f / (1.0f + expf(-raw));
    return bf_to_f32(f32_to_bf((gc * sig) * uc));
}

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

__device__ __forceinline__ float block_reduce_max(float v, float* smem_warp) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    if (lane == 0) smem_warp[warp] = v;
    __syncthreads();
    float out = (lane < nwarps) ? smem_warp[lane] : 0.0f;
    if (warp == 0) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            out = fmaxf(out, __shfl_xor_sync(0xffffffffu, out, off));
        }
        if (lane == 0) smem_warp[0] = out;
    }
    __syncthreads();
    return smem_warp[0];
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ int32_t warp_reduce_sum_i32(int32_t v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// Unpack 32 weights from a 4-bit row (4 words) into SMEM as packed uint32_t (4 x int8_t) via register PRMT.
__device__ __forceinline__ void unpack_4bit_32(
    const int32_t* __restrict__ words4,
    const int8_t* __restrict__ cb4,
    int8_t* __restrict__ dst32
) {
    const uint4 w4 = __ldg(reinterpret_cast<const uint4*>(words4));
    const uint32_t a0 = pack4_i8(cb4[0], cb4[1], cb4[2], cb4[3]);
    const uint32_t a1 = pack4_i8(cb4[4], cb4[5], cb4[6], cb4[7]);
    const uint32_t b0 = pack4_i8(cb4[8], cb4[9], cb4[10], cb4[11]);
    const uint32_t b1 = pack4_i8(cb4[12], cb4[13], cb4[14], cb4[15]);
    auto dec = [&](uint32_t n4) {
        const uint32_t sel_idx = (n4 & 7u) | (n4 & 0x70u) | (n4 & 0x700u) | (n4 & 0x7000u);
        const uint32_t va = __byte_perm(a0, a1, sel_idx);
        const uint32_t vb = __byte_perm(b0, b1, sel_idx);
        const uint32_t sel_m = ((n4 >> 3) & 1u) | (((n4 >> 7) & 1u) << 4) | (((n4 >> 11) & 1u) << 8) | (((n4 >> 15) & 1u) << 12);
        const uint32_t mask = __byte_perm(0x0000ff00u, 0u, sel_m);
        return (va & ~mask) | (vb & mask);
    };
    *reinterpret_cast<uint4*>(dst32 + 0) = make_uint4(dec(w4.x), dec(w4.x >> 16), dec(w4.y), dec(w4.y >> 16));
    *reinterpret_cast<uint4*>(dst32 + 16) = make_uint4(dec(w4.z), dec(w4.z >> 16), dec(w4.w), dec(w4.w >> 16));
}

// Unpack 32 weights from a 4-bit row (4 words) into SMEM as packed __half2.
__device__ __forceinline__ void unpack_4bit_32(
    const int32_t* __restrict__ words4,
    const __half* __restrict__ cb4,
    __half* __restrict__ dst32
) {
    const uint4 w4 = __ldg(reinterpret_cast<const uint4*>(words4));
    const uint32_t ws[4] = {w4.x, w4.y, w4.z, w4.w};
    __half2* out2 = reinterpret_cast<__half2*>(dst32);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t w = ws[j];
        out2[4 * j + 0] = __halves2half2(cb4[(w >> 0) & 15u], cb4[(w >> 4) & 15u]);
        out2[4 * j + 1] = __halves2half2(cb4[(w >> 8) & 15u], cb4[(w >> 12) & 15u]);
        out2[4 * j + 2] = __halves2half2(cb4[(w >> 16) & 15u], cb4[(w >> 20) & 15u]);
        out2[4 * j + 3] = __halves2half2(cb4[(w >> 24) & 15u], cb4[(w >> 28) & 15u]);
    }
}

// Unpack 32 weights from a 3-bit row (3 words: w0=mag0..15, w1=mag16..31, w2=signs) into SMEM (int8_t).
__device__ __forceinline__ uint32_t decode4_3bit_prmt(uint32_t m8, uint32_t s4, uint32_t c_lo, uint32_t c_hi) {
    const uint32_t sel = (m8 & 3u) | ((m8 & 0x0Cu) << 2) | ((m8 & 0x30u) << 4) | ((m8 & 0xC0u) << 6) |
                         ((s4 & 1u) << 2) | ((s4 & 2u) << 5) | ((s4 & 4u) << 8) | ((s4 & 8u) << 11);
    return __byte_perm(c_lo, c_hi, sel);
}

__device__ __forceinline__ void make_cb3_prmt(const int8_t* cb3, uint32_t& c_lo, uint32_t& c_hi) {
    c_lo = pack4_i8(cb3[4], cb3[5], cb3[6], cb3[7]);
    c_hi = pack4_i8(cb3[3], cb3[2], cb3[1], cb3[0]);
}

__device__ __forceinline__ uint32_t decode4_4bit_prmt(uint32_t n4, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    const uint32_t sel_idx = (n4 & 7u) | ((n4 & 0x70u)) | ((n4 & 0x700u)) | ((n4 & 0x7000u));
    const uint32_t va = __byte_perm(a0, a1, sel_idx);
    const uint32_t vb = __byte_perm(b0, b1, sel_idx);
    const uint32_t sel_m = ((n4 >> 3) & 1u) | (((n4 >> 7) & 1u) << 4) | (((n4 >> 11) & 1u) << 8) | (((n4 >> 15) & 1u) << 12);
    const uint32_t mask = __byte_perm(0x0000ff00u, 0u, sel_m);
    return (va & ~mask) | (vb & mask);
}

__device__ __forceinline__ void make_cb4_prmt(const int8_t* cb4, uint32_t& a0, uint32_t& a1, uint32_t& b0, uint32_t& b1) {
    a0 = pack4_i8(cb4[0], cb4[1], cb4[2], cb4[3]);
    a1 = pack4_i8(cb4[4], cb4[5], cb4[6], cb4[7]);
    b0 = pack4_i8(cb4[8], cb4[9], cb4[10], cb4[11]);
    b1 = pack4_i8(cb4[12], cb4[13], cb4[14], cb4[15]);
}

__device__ __forceinline__ void unpack_3bit_32(
    const int32_t* __restrict__ row_codes,
    int32_t g,
    int32_t ng,
    const int8_t* __restrict__ cb3,
    int8_t* __restrict__ dst32
) {
    const int32_t gb = g & ~15;
    const int32_t cur_g = (ng - gb < 16) ? (ng - gb) : 16;
    const int32_t gl = g & 15;
    const int32_t* grp = row_codes + gb * 3;
    const uint32_t w0 = static_cast<uint32_t>(__ldg(grp + gl));
    const uint32_t w1 = static_cast<uint32_t>(__ldg(grp + cur_g + gl));
    const uint32_t w2 = static_cast<uint32_t>(__ldg(grp + 2 * cur_g + gl));
    uint32_t c_lo, c_hi;
    make_cb3_prmt(cb3, c_lo, c_hi);
    uint32_t* out32 = reinterpret_cast<uint32_t*>(dst32);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int c0 = s * 4;
        out32[s] = decode4_3bit_prmt(w0 >> (2 * c0), w2 >> c0, c_lo, c_hi);
        out32[4 + s] = decode4_3bit_prmt(w1 >> (2 * c0), w2 >> (16 + c0), c_lo, c_hi);
    }
}

// Unpack 32 weights from a 3-bit SOA-16 row into SMEM (__half2).
__device__ __forceinline__ void unpack_3bit_32(
    const int32_t* __restrict__ row_codes,
    int32_t g,
    int32_t ng,
    const __half* __restrict__ cb3,
    __half* __restrict__ dst32
) {
    const int32_t gb = g & ~15;
    const int32_t cur_g = (ng - gb < 16) ? (ng - gb) : 16;
    const int32_t gl = g & 15;
    const int32_t* grp = row_codes + gb * 3;
    const uint32_t w0 = static_cast<uint32_t>(__ldg(grp + gl));
    const uint32_t w1 = static_cast<uint32_t>(__ldg(grp + cur_g + gl));
    const uint32_t w2 = static_cast<uint32_t>(__ldg(grp + 2 * cur_g + gl));
    __half2* out2 = reinterpret_cast<__half2*>(dst32);
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        const int c0 = 2 * h;
        const uint32_t s0 = (w2 >> (c0 + 0)) & 1u, m0 = (w0 >> (2 * c0)) & 3u;
        const uint32_t s1 = (w2 >> (c0 + 1)) & 1u, m1 = (w0 >> (2 * (c0 + 1))) & 3u;
        out2[h] = __halves2half2(cb3[s0 ? (3u - m0) : (4u + m0)], cb3[s1 ? (3u - m1) : (4u + m1)]);
        const uint32_t t0 = (w2 >> (16 + c0 + 0)) & 1u, n0 = (w1 >> (2 * c0)) & 3u;
        const uint32_t t1 = (w2 >> (16 + c0 + 1)) & 1u, n1 = (w1 >> (2 * (c0 + 1))) & 3u;
        out2[8 + h] = __halves2half2(cb3[t0 ? (3u - n0) : (4u + n0)], cb3[t1 ? (3u - n1) : (4u + n1)]);
    }
}

// ============================================================================
// 0. Load-time In-Place 3-bit SOA-16 Weight Repacking
// ============================================================================
extern "C" __global__ void __launch_bounds__(64)
tf_ink2_hi2_repack_3bit(hi2::Hi2Stack st) {
    const uint32_t row = static_cast<uint32_t>(blockIdx.x);
    const uint32_t total_rows = st.n_experts * st.n_parts * st.n_rows;
    if (row >= total_rows) return;
    if (st.row_nbits[row] != 3) return;
    int32_t* wptr = const_cast<int32_t*>(st.codes) + st.code_off[row];
    const int32_t ng = static_cast<int32_t>(st.k) >> 5;
    __shared__ int32_t tmp[48];
    const int tid = threadIdx.x;
    for (int32_t gb = 0; gb < ng; gb += 16) {
        const int32_t cur_g = (ng - gb < 16) ? (ng - gb) : 16;
        const int32_t cur_w = cur_g * 3;
        if (tid < cur_w) tmp[tid] = wptr[gb * 3 + tid];
        __syncthreads();
        if (tid < cur_g) {
            wptr[gb * 3 + 0 * cur_g + tid] = tmp[3 * tid + 0];
            wptr[gb * 3 + 1 * cur_g + tid] = tmp[3 * tid + 1];
            wptr[gb * 3 + 2 * cur_g + tid] = tmp[3 * tid + 2];
        }
        __syncthreads();
    }
}

// ============================================================================
// 1. MoE Plan Kernel
// ============================================================================
constexpr int kMaxPlanExperts = 1024;

__device__ __forceinline__ void block_prefix_sum_up_to_1024(
    const int32_t* in, int32_t* out, int32_t n, int32_t* warp_totals, int32_t* out_total
) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int32_t v0 = (4 * tid + 0 < n) ? in[4 * tid + 0] : 0;
    int32_t v1 = (4 * tid + 1 < n) ? in[4 * tid + 1] : 0;
    int32_t v2 = (4 * tid + 2 < n) ? in[4 * tid + 2] : 0;
    int32_t v3 = (4 * tid + 3 < n) ? in[4 * tid + 3] : 0;
    int32_t s0 = 0;
    int32_t s1 = v0;
    int32_t s2 = s1 + v1;
    int32_t s3 = s2 + v2;
    int32_t tsum = s3 + v3;
    int32_t winc = tsum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int32_t x = __shfl_up_sync(0xffffffffu, winc, off);
        if (lane >= off) winc += x;
    }
    int32_t t_base = winc - tsum;
    if (lane == 31) warp_totals[warp] = winc;
    __syncthreads();
    if (warp == 0) {
        int32_t wt = (lane < 8) ? warp_totals[lane] : 0;
        int32_t wscan = wt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int32_t x = __shfl_up_sync(0xffffffffu, wscan, off);
            if (lane >= off) wscan += x;
        }
        if (lane < 8) warp_totals[lane] = wscan - wt;
        if (lane == 7 && out_total) *out_total = wscan;
    }
    __syncthreads();
    int32_t base = warp_totals[warp] + t_base;
    if (4 * tid + 0 < n) out[4 * tid + 0] = base + s0;
    if (4 * tid + 1 < n) out[4 * tid + 1] = base + s1;
    if (4 * tid + 2 < n) out[4 * tid + 2] = base + s2;
    if (4 * tid + 3 < n) out[4 * tid + 3] = base + s3;
}

} // namespace hi2

extern "C" __global__ void __launch_bounds__(256)
tf_ink2_hi2_moe_plan(
    const int32_t* __restrict__ pick,
    int32_t* __restrict__ expert_counts,
    int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ members,
    int32_t* __restrict__ items,
    int32_t* __restrict__ item_count,
    int32_t rows, int32_t topk, int32_t experts, int32_t tile
) {
    using namespace hi2;
    __shared__ int32_t s_counts[kMaxPlanExperts];
    __shared__ int32_t s_off[kMaxPlanExperts];
    __shared__ int32_t s_write[kMaxPlanExperts];
    __shared__ int32_t s_ntiles[kMaxPlanExperts];
    __shared__ int32_t s_it_off[kMaxPlanExperts];
    __shared__ int32_t s_warp[32];
    __shared__ int32_t s_total;
    __shared__ int32_t s_it_total;

    const int tid = threadIdx.x;
    const int pairs = rows * topk;
    for (int e = tid; e < experts; e += blockDim.x) {
        s_counts[e] = 0;
    }
    __syncthreads();

    for (int p = tid; p < pairs; p += blockDim.x) {
        int32_t e = pick[p];
        if (e >= 0 && e < experts) {
            atomicAdd(&s_counts[e], 1);
        }
    }
    __syncthreads();

    block_prefix_sum_up_to_1024(s_counts, s_off, experts, s_warp, &s_total);
    __syncthreads();

    for (int e = tid; e < experts; e += blockDim.x) {
        expert_counts[e] = s_counts[e];
        expert_offsets[e] = s_off[e];
        s_write[e] = s_off[e];
        s_ntiles[e] = (s_counts[e] + tile - 1) / tile;
    }
    if (tid == 0) expert_offsets[experts] = s_total;
    __syncthreads();

    for (int p = tid; p < pairs; p += blockDim.x) {
        int32_t e = pick[p];
        if (e >= 0 && e < experts) {
            int32_t pos = atomicAdd(&s_write[e], 1);
            members[pos] = p;
        }
    }
    block_prefix_sum_up_to_1024(s_ntiles, s_it_off, experts, s_warp, &s_it_total);
    __syncthreads();

    if (tid == 0) *item_count = s_it_total;
    for (int e = tid; e < experts; e += blockDim.x) {
        int32_t cnt = s_counts[e];
        int32_t first = s_off[e];
        int32_t base_it = s_it_off[e];
        int32_t nt = s_ntiles[e];
        for (int t = 0; t < nt; ++t) {
            int32_t rem = cnt - t * tile;
            items[3 * (base_it + t) + 0] = e;
            items[3 * (base_it + t) + 1] = first + t * tile;
            items[3 * (base_it + t) + 2] = rem < tile ? rem : tile;
        }
    }
}

// ============================================================================
// 2. MoE Input Prep: (x / col_scale[e]) -> Rademacher -> FWHT-128 -> i8/f16
// ============================================================================
extern "C" __global__ void __launch_bounds__(256)
tf_ink2_hi2_moe_prep_i8(
    const uint16_t* __restrict__ x_bf16,
    const __half* __restrict__ col_scale,
    const int32_t* __restrict__ pick,
    int8_t* __restrict__ x_rot_i8,
    float* __restrict__ x_rot_scale,
    int32_t pairs, int32_t topk, int32_t experts, int32_t K, int32_t x_per_pair
) {
    using namespace hi2;
    extern __shared__ float smem_x[];
    __shared__ float s_warp[32];

    const int p = blockIdx.x;
    if (p >= pairs) return;
    const int32_t e = pick[p];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (e < 0 || e >= experts) {
        if (tid == 0) x_rot_scale[p] = 1.0f;
        for (int c4 = tid * 4; c4 < K; c4 += blockDim.x * 4) {
            *reinterpret_cast<uint32_t*>(x_rot_i8 + static_cast<size_t>(p) * K + c4) = 0u;
        }
        return;
    }

    const int x_row = x_per_pair ? p : (p / topk);
    const uint16_t* x_ptr = x_bf16 + static_cast<size_t>(x_row) * K;
    const __half* cs_ptr = col_scale + static_cast<size_t>(e) * K;

    float amax = 0.0f;
    if (K <= 3072) {
        float v_reg[3][4];
#pragma unroll
        for (int step = 0; step < 3; ++step) {
            const int idx = (warp + step * 8) * 128 + lane * 4;
            if (idx < K) {
                const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x_ptr + idx));
                const uint2 cv = __ldg(reinterpret_cast<const uint2*>(cs_ptr + idx));
                const uint16_t x16[4] = {
                    static_cast<uint16_t>(xv.x & 0xffffu), static_cast<uint16_t>(xv.x >> 16),
                    static_cast<uint16_t>(xv.y & 0xffffu), static_cast<uint16_t>(xv.y >> 16)
                };
                const __half* c16 = reinterpret_cast<const __half*>(&cv);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float xf = bf_to_f32(x16[q]);
                    float cf = __half2float(c16[q]);
                    v_reg[step][q] = (xf * __frcp_rn(cf)) * rademacher_sgn(static_cast<uint32_t>(idx + q));
                }
                fwht128_4(v_reg[step], static_cast<uint32_t>(lane));
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    amax = fmaxf(amax, fabsf(v_reg[step][q]));
                }
            }
        }
        amax = block_reduce_max(amax, s_warp);
        const float scale = (amax > 1e-30f) ? (amax / 127.0f) : 1.0f;
        const float inv_scale = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
        if (tid == 0) x_rot_scale[p] = scale;

        int8_t* dst = x_rot_i8 + static_cast<size_t>(p) * K;
#pragma unroll
        for (int step = 0; step < 3; ++step) {
            const int idx = (warp + step * 8) * 128 + lane * 4;
            if (idx < K) {
                uint32_t packed = pack4_i8(
                    quant_sym_i8(v_reg[step][0], inv_scale),
                    quant_sym_i8(v_reg[step][1], inv_scale),
                    quant_sym_i8(v_reg[step][2], inv_scale),
                    quant_sym_i8(v_reg[step][3], inv_scale)
                );
                *reinterpret_cast<uint32_t*>(dst + idx) = packed;
            }
        }
        return;
    }

    for (int c0 = warp * 128; c0 < K; c0 += 8 * 128) {
        const int idx = c0 + lane * 4;
        const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x_ptr + idx));
        const uint2 cv = __ldg(reinterpret_cast<const uint2*>(cs_ptr + idx));
        const uint16_t x16[4] = {
            static_cast<uint16_t>(xv.x & 0xffffu), static_cast<uint16_t>(xv.x >> 16),
            static_cast<uint16_t>(xv.y & 0xffffu), static_cast<uint16_t>(xv.y >> 16)
        };
        const __half* c16 = reinterpret_cast<const __half*>(&cv);
        float v[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            float xf = bf_to_f32(x16[q]);
            float cf = __half2float(c16[q]);
            v[q] = (xf * __frcp_rn(cf)) * rademacher_sgn(static_cast<uint32_t>(idx + q));
        }
        fwht128_4(v, static_cast<uint32_t>(lane));
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            amax = fmaxf(amax, fabsf(v[q]));
        }
        *reinterpret_cast<float4*>(smem_x + idx) = make_float4(v[0], v[1], v[2], v[3]);
    }
    __syncthreads();

    amax = block_reduce_max(amax, s_warp);
    const float scale = (amax > 1e-30f) ? (amax / 127.0f) : 1.0f;
    const float inv_scale = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
    if (tid == 0) x_rot_scale[p] = scale;

    int8_t* dst = x_rot_i8 + static_cast<size_t>(p) * K;
    for (int c4 = tid * 4; c4 < K; c4 += blockDim.x * 4) {
        const float4 fv = *reinterpret_cast<const float4*>(smem_x + c4);
        uint32_t packed = pack4_i8(
            quant_sym_i8(fv.x, inv_scale),
            quant_sym_i8(fv.y, inv_scale),
            quant_sym_i8(fv.z, inv_scale),
            quant_sym_i8(fv.w, inv_scale)
        );
        *reinterpret_cast<uint32_t*>(dst + c4) = packed;
    }
}

extern "C" __global__ void __launch_bounds__(256)
tf_ink2_hi2_moe_prep_f16(
    const uint16_t* __restrict__ x_bf16,
    const __half* __restrict__ col_scale,
    const int32_t* __restrict__ pick,
    __half* __restrict__ x_rot_f16,
    int32_t pairs, int32_t topk, int32_t experts, int32_t K, int32_t x_per_pair
) {
    using namespace hi2;
    const int p = blockIdx.x;
    if (p >= pairs) return;
    const int32_t e = pick[p];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __half* dst = x_rot_f16 + static_cast<size_t>(p) * K;
    if (e < 0 || e >= experts) {
        for (int c4 = tid * 4; c4 < K; c4 += blockDim.x * 4) {
            *reinterpret_cast<uint2*>(dst + c4) = make_uint2(0u, 0u);
        }
        return;
    }

    const int x_row = x_per_pair ? p : (p / topk);
    const uint16_t* x_ptr = x_bf16 + static_cast<size_t>(x_row) * K;
    const __half* cs_ptr = col_scale + static_cast<size_t>(e) * K;

    for (int c0 = warp * 128; c0 < K; c0 += 8 * 128) {
        const int idx = c0 + lane * 4;
        const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x_ptr + idx));
        const uint2 cv = __ldg(reinterpret_cast<const uint2*>(cs_ptr + idx));
        const uint16_t x16[4] = {
            static_cast<uint16_t>(xv.x & 0xffffu), static_cast<uint16_t>(xv.x >> 16),
            static_cast<uint16_t>(xv.y & 0xffffu), static_cast<uint16_t>(xv.y >> 16)
        };
        const __half* c16 = reinterpret_cast<const __half*>(&cv);
        float v[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            float xf = bf_to_f32(x16[q]);
            float cf = __half2float(c16[q]);
            v[q] = (xf / cf) * rademacher_sgn(static_cast<uint32_t>(idx + q));
        }
        fwht128_4(v, static_cast<uint32_t>(lane));
        __half2 h0 = __floats2half2_rn(v[0], v[1]);
        __half2 h1 = __floats2half2_rn(v[2], v[3]);
        uint2 packed;
        packed.x = *reinterpret_cast<const uint32_t*>(&h0);
        packed.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(dst + idx) = packed;
    }
}

// ============================================================================
// 3. MoE Decode Kernels (rows <= 4): IDP.4A (INT8) & __hfma2 (FP16)
// ============================================================================
namespace hi2 {

template <bool FUSED_GU>
__device__ __forceinline__ void moe_decode_i8_impl(
    Hi2Stack st,
    const int8_t* __restrict__ x_rot_i8,
    const float* __restrict__ x_rot_scale,
    const int32_t* __restrict__ items,
    const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members,
    uint16_t* __restrict__ out_bf16,
    int32_t N, float gate_cap, float up_cap
) {
    extern __shared__ unsigned char dyn_smem[];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int it = blockIdx.y;
    if (it >= __ldg(item_count)) return;

    const int32_t e = __ldg(items + 3 * it + 0);
    const int32_t first = __ldg(items + 3 * it + 1);
    const int32_t cnt = __ldg(items + 3 * it + 2);
    const int32_t n = static_cast<int32_t>(blockIdx.x) * 8 + warp;
    const int32_t K = static_cast<int32_t>(st.k);

    int8_t* sx = reinterpret_cast<int8_t*>(dyn_smem);

    __shared__ int8_t s_cb3[2][8];
    __shared__ int8_t s_cb4[2][16];
    __shared__ float s_cb3_sc[2];
    __shared__ float s_cb4_sc[2];
    if (tid < 8) {
        const int32_t p0 = FUSED_GU ? (2 * e) : e;
        s_cb3[0][tid] = st.cb3_i8[p0 * 8 + tid];
        if constexpr (FUSED_GU) s_cb3[1][tid] = st.cb3_i8[(p0 + 1) * 8 + tid];
    }
    if (tid < 16) {
        const int32_t p0 = FUSED_GU ? (2 * e) : e;
        s_cb4[0][tid] = st.cb4_i8[p0 * 16 + tid];
        if constexpr (FUSED_GU) s_cb4[1][tid] = st.cb4_i8[(p0 + 1) * 16 + tid];
    }
    if (tid == 0) {
        const int32_t p0 = FUSED_GU ? (2 * e) : e;
        s_cb3_sc[0] = st.cb3_scale[p0];
        s_cb4_sc[0] = st.cb4_scale[p0];
        if constexpr (FUSED_GU) {
            s_cb3_sc[1] = st.cb3_scale[p0 + 1];
            s_cb4_sc[1] = st.cb4_scale[p0 + 1];
        }
    }

    auto dot_part = [&](int p_idx, int32_t m_cur, int32_t (&acc)[4]) {
        acc[0] = acc[1] = acc[2] = acc[3] = 0;
        if (n >= N) return;
        const int32_t part = FUSED_GU ? (2 * e + p_idx) : e;
        const int32_t row = __ldg(st.part_off + part) + n;
        const uint8_t nbits = __ldg(st.row_nbits + row);
        const int32_t off = __ldg(st.code_off + row);
        const int32_t* wptr = st.codes + off;

        if (nbits == 4) {
            const int32_t nw = K >> 3;
            for (int wb = 0; wb < nw; wb += 32) {
                if (wb + lane < nw) {
                    const uint32_t word = static_cast<uint32_t>(__ldg(wptr + wb + lane));
                    const int8_t* cb = s_cb4[p_idx];
                    uint32_t p_lo = pack4_i8(cb[(word >> 0) & 15u], cb[(word >> 4) & 15u],
                                             cb[(word >> 8) & 15u], cb[(word >> 12) & 15u]);
                    uint32_t p_hi = pack4_i8(cb[(word >> 16) & 15u], cb[(word >> 20) & 15u],
                                             cb[(word >> 24) & 15u], cb[(word >> 28) & 15u]);
                    const int k_base = (wb + lane) * 8;
                    for (int m = 0; m < m_cur; ++m) {
                        const int2 xv = *reinterpret_cast<const int2*>(sx + m * K + k_base);
                        acc[m] = __dp4a(xv.x, static_cast<int32_t>(p_lo), acc[m]);
                        acc[m] = __dp4a(xv.y, static_cast<int32_t>(p_hi), acc[m]);
                    }
                }
            }
        } else {
            const int32_t ng = K >> 5;
            uint32_t c_lo, c_hi;
            make_cb3_prmt(s_cb3[p_idx], c_lo, c_hi);
            for (int gb = 0; gb < ng; gb += 32) {
                const int g = gb + lane;
                if (g < ng) {
                    const int gb16 = g & ~15;
                    const int cur_g = (ng - gb16 < 16) ? (ng - gb16) : 16;
                    const int gl = g & 15;
                    const int32_t* grp = wptr + gb16 * 3;
                    const uint32_t w0 = static_cast<uint32_t>(__ldg(grp + gl));
                    const uint32_t w1 = static_cast<uint32_t>(__ldg(grp + cur_g + gl));
                    const uint32_t w2 = static_cast<uint32_t>(__ldg(grp + 2 * cur_g + gl));
                    const int k_base = g * 32;
                    uint32_t pw[8];
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const int c0 = s * 4;
                        pw[s] = decode4_3bit_prmt(w0 >> (2 * c0), w2 >> c0, c_lo, c_hi);
                        pw[4 + s] = decode4_3bit_prmt(w1 >> (2 * c0), w2 >> (16 + c0), c_lo, c_hi);
                    }
                    for (int m = 0; m < m_cur; ++m) {
                        const int4 xv0 = *reinterpret_cast<const int4*>(sx + m * K + k_base);
                        const int4 xv1 = *reinterpret_cast<const int4*>(sx + m * K + k_base + 16);
                        acc[m] = __dp4a(xv0.x, static_cast<int32_t>(pw[0]), acc[m]);
                        acc[m] = __dp4a(xv0.y, static_cast<int32_t>(pw[1]), acc[m]);
                        acc[m] = __dp4a(xv0.z, static_cast<int32_t>(pw[2]), acc[m]);
                        acc[m] = __dp4a(xv0.w, static_cast<int32_t>(pw[3]), acc[m]);
                        acc[m] = __dp4a(xv1.x, static_cast<int32_t>(pw[4]), acc[m]);
                        acc[m] = __dp4a(xv1.y, static_cast<int32_t>(pw[5]), acc[m]);
                        acc[m] = __dp4a(xv1.z, static_cast<int32_t>(pw[6]), acc[m]);
                        acc[m] = __dp4a(xv1.w, static_cast<int32_t>(pw[7]), acc[m]);
                    }
                }
            }
        }
        for (int m = 0; m < m_cur; ++m) acc[m] = warp_reduce_sum_i32(acc[m]);
    };

    for (int m0 = 0; m0 < cnt; m0 += 4) {
        const int m_cur = (cnt - m0 < 4) ? (cnt - m0) : 4;
        __shared__ int32_t s_mem[4];
        __shared__ float s_xsc[4];
        if (tid < m_cur) {
            int32_t p = __ldg(members + first + m0 + tid);
            s_mem[tid] = p;
            s_xsc[tid] = __ldg(x_rot_scale + p);
        }
        __syncthreads();
        for (int m = 0; m < m_cur; ++m) {
            const int8_t* src = x_rot_i8 + static_cast<size_t>(s_mem[m]) * K;
            for (int k4 = tid * 4; k4 < K; k4 += blockDim.x * 4) {
                *reinterpret_cast<uint32_t*>(sx + m * K + k4) = __ldg(reinterpret_cast<const uint32_t*>(src + k4));
            }
        }
        __syncthreads();

        int32_t acc_g[4], acc_u[4];
        dot_part(0, m_cur, acc_g);
        if constexpr (FUSED_GU) dot_part(1, m_cur, acc_u);

        if (lane == 0 && n < N) {
            const int32_t p0 = FUSED_GU ? (2 * e) : e;
            const int32_t r0 = __ldg(st.part_off + p0) + n;
            const float rs0 = __half2float(__ldg(st.row_scale + r0));
            const float cbs0 = (__ldg(st.row_nbits + r0) == 3) ? s_cb3_sc[0] : s_cb4_sc[0];
            if constexpr (FUSED_GU) {
                const int32_t r1 = __ldg(st.part_off + p0 + 1) + n;
                const float rs1 = __half2float(__ldg(st.row_scale + r1));
                const float cbs1 = (__ldg(st.row_nbits + r1) == 3) ? s_cb3_sc[1] : s_cb4_sc[1];
                for (int m = 0; m < m_cur; ++m) {
                    float g = static_cast<float>(acc_g[m]) * s_xsc[m] * rs0 * cbs0;
                    float u = static_cast<float>(acc_u[m]) * s_xsc[m] * rs1 * cbs1;
                    out_bf16[static_cast<size_t>(s_mem[m]) * N + n] = f32_to_bf(glu_softcap(g, u, gate_cap, up_cap));
                }
            } else {
                for (int m = 0; m < m_cur; ++m) {
                    float d = static_cast<float>(acc_g[m]) * s_xsc[m] * rs0 * cbs0;
                    out_bf16[static_cast<size_t>(s_mem[m]) * N + n] = f32_to_bf(d);
                }
            }
        }
        __syncthreads();
    }
}

template <bool FUSED_GU>
__device__ __forceinline__ void moe_decode_f16_impl(
    Hi2Stack st,
    const __half* __restrict__ x_rot_f16,
    const int32_t* __restrict__ items,
    const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members,
    uint16_t* __restrict__ out_bf16,
    int32_t N, float gate_cap, float up_cap
) {
    extern __shared__ unsigned char dyn_smem[];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int it = blockIdx.y;
    if (it >= __ldg(item_count)) return;

    const int32_t e = __ldg(items + 3 * it + 0);
    const int32_t first = __ldg(items + 3 * it + 1);
    const int32_t cnt = __ldg(items + 3 * it + 2);
    const int32_t n = static_cast<int32_t>(blockIdx.x) * 8 + warp;
    const int32_t K = static_cast<int32_t>(st.k);

    __half* sx = reinterpret_cast<__half*>(dyn_smem);

    __shared__ __half s_cb3[2][8];
    __shared__ __half s_cb4[2][16];
    if (tid < 8) {
        const int32_t p0 = FUSED_GU ? (2 * e) : e;
        s_cb3[0][tid] = st.cb3_f16[p0 * 8 + tid];
        if constexpr (FUSED_GU) s_cb3[1][tid] = st.cb3_f16[(p0 + 1) * 8 + tid];
    }
    if (tid < 16) {
        const int32_t p0 = FUSED_GU ? (2 * e) : e;
        s_cb4[0][tid] = st.cb4_f16[p0 * 16 + tid];
        if constexpr (FUSED_GU) s_cb4[1][tid] = st.cb4_f16[(p0 + 1) * 16 + tid];
    }

    auto dot_part = [&](int p_idx, int32_t m_cur, float (&acc)[4]) {
        acc[0] = acc[1] = acc[2] = acc[3] = 0.0f;
        if (n >= N) return;
        const int32_t part = FUSED_GU ? (2 * e + p_idx) : e;
        const int32_t row = __ldg(st.part_off + part) + n;
        const uint8_t nbits = __ldg(st.row_nbits + row);
        const int32_t off = __ldg(st.code_off + row);
        const int32_t* wptr = st.codes + off;

        if (nbits == 4) {
            const int32_t nw = K >> 3;
            const __half* cb = s_cb4[p_idx];
            for (int wb = 0; wb < nw; wb += 32) {
                if (wb + lane < nw) {
                    const uint32_t word = static_cast<uint32_t>(__ldg(wptr + wb + lane));
                    __half2 wh[4];
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        wh[h] = __halves2half2(cb[(word >> (8 * h)) & 15u], cb[(word >> (8 * h + 4)) & 15u]);
                    }
                    const int k_base = (wb + lane) * 8;
                    for (int m = 0; m < m_cur; ++m) {
                        const uint4 xv = *reinterpret_cast<const uint4*>(sx + m * K + k_base);
                        const __half2* xh = reinterpret_cast<const __half2*>(&xv);
                        __half2 s = __hmul2(xh[0], wh[0]);
                        s = __hfma2(xh[1], wh[1], s);
                        s = __hfma2(xh[2], wh[2], s);
                        s = __hfma2(xh[3], wh[3], s);
                        float2 sf = __half22float2(s);
                        acc[m] += sf.x + sf.y;
                    }
                }
            }
        } else {
            const int32_t ng = K >> 5;
            const __half* cb = s_cb3[p_idx];
            for (int gb = 0; gb < ng; gb += 32) {
                const int g = gb + lane;
                if (g < ng) {
                    const int gb16 = g & ~15;
                    const int cur_g = (ng - gb16 < 16) ? (ng - gb16) : 16;
                    const int gl = g & 15;
                    const int32_t* grp = wptr + gb16 * 3;
                    const uint32_t w0 = static_cast<uint32_t>(__ldg(grp + gl));
                    const uint32_t w1 = static_cast<uint32_t>(__ldg(grp + cur_g + gl));
                    const uint32_t w2 = static_cast<uint32_t>(__ldg(grp + 2 * cur_g + gl));
                    const int k_base = g * 32;
                    __half2 wh[16];
#pragma unroll
                    for (int h = 0; h < 8; ++h) {
                        int c0 = 2 * h;
                        uint32_t s0 = (w2 >> (c0 + 0)) & 1u, m0 = (w0 >> (2 * c0)) & 3u;
                        uint32_t s1 = (w2 >> (c0 + 1)) & 1u, m1 = (w0 >> (2 * (c0 + 1))) & 3u;
                        wh[h] = __halves2half2(cb[s0 ? (3u - m0) : (4u + m0)], cb[s1 ? (3u - m1) : (4u + m1)]);
                        uint32_t t0 = (w2 >> (16 + c0 + 0)) & 1u, n0 = (w1 >> (2 * c0)) & 3u;
                        uint32_t t1 = (w2 >> (16 + c0 + 1)) & 1u, n1 = (w1 >> (2 * (c0 + 1))) & 3u;
                        wh[8 + h] = __halves2half2(cb[t0 ? (3u - n0) : (4u + n0)], cb[t1 ? (3u - n1) : (4u + n1)]);
                    }
                    for (int m = 0; m < m_cur; ++m) {
                        __half2 s0 = __float2half2_rn(0.0f), s1 = __float2half2_rn(0.0f);
                        const __half2* xh = reinterpret_cast<const __half2*>(sx + m * K + k_base);
#pragma unroll
                        for (int h = 0; h < 8; ++h) {
                            s0 = __hfma2(xh[h], wh[h], s0);
                            s1 = __hfma2(xh[8 + h], wh[8 + h], s1);
                        }
                        __half2 sum = __hadd2(s0, s1);
                        float2 sf = __half22float2(sum);
                        acc[m] += sf.x + sf.y;
                    }
                }
            }
        }
        for (int m = 0; m < m_cur; ++m) acc[m] = warp_reduce_sum(acc[m]);
    };

    for (int m0 = 0; m0 < cnt; m0 += 4) {
        const int m_cur = (cnt - m0 < 4) ? (cnt - m0) : 4;
        __shared__ int32_t s_mem[4];
        if (tid < m_cur) s_mem[tid] = __ldg(members + first + m0 + tid);
        __syncthreads();
        for (int m = 0; m < m_cur; ++m) {
            const __half* src = x_rot_f16 + static_cast<size_t>(s_mem[m]) * K;
            for (int k8 = tid * 8; k8 < K; k8 += blockDim.x * 8) {
                *reinterpret_cast<uint4*>(sx + m * K + k8) = __ldg(reinterpret_cast<const uint4*>(src + k8));
            }
        }
        __syncthreads();

        float acc_g[4], acc_u[4];
        dot_part(0, m_cur, acc_g);
        if constexpr (FUSED_GU) dot_part(1, m_cur, acc_u);

        if (lane == 0 && n < N) {
            const int32_t p0 = FUSED_GU ? (2 * e) : e;
            const int32_t r0 = __ldg(st.part_off + p0) + n;
            const float rs0 = __half2float(__ldg(st.row_scale + r0));
            if constexpr (FUSED_GU) {
                const int32_t r1 = __ldg(st.part_off + p0 + 1) + n;
                const float rs1 = __half2float(__ldg(st.row_scale + r1));
                for (int m = 0; m < m_cur; ++m) {
                    float g = acc_g[m] * rs0;
                    float u = acc_u[m] * rs1;
                    out_bf16[static_cast<size_t>(s_mem[m]) * N + n] = f32_to_bf(glu_softcap(g, u, gate_cap, up_cap));
                }
            } else {
                for (int m = 0; m < m_cur; ++m) {
                    out_bf16[static_cast<size_t>(s_mem[m]) * N + n] = f32_to_bf(acc_g[m] * rs0);
                }
            }
        }
        __syncthreads();
    }
}

} // namespace hi2

extern "C" __global__ void __launch_bounds__(256)
tf_ink2_hi2_moe_gu_decode_i8(
    hi2::Hi2Stack st, const int8_t* __restrict__ x_rot_i8, const float* __restrict__ x_rot_scale,
    const int32_t* __restrict__ items, const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members, uint16_t* __restrict__ out_bf16,
    int32_t N, float gate_cap, float up_cap
) {
    hi2::moe_decode_i8_impl<true>(st, x_rot_i8, x_rot_scale, items, item_count, members, out_bf16, N, gate_cap, up_cap);
}

extern "C" __global__ void __launch_bounds__(256)
tf_ink2_hi2_moe_down_decode_i8(
    hi2::Hi2Stack st, const int8_t* __restrict__ x_rot_i8, const float* __restrict__ x_rot_scale,
    const int32_t* __restrict__ items, const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members, uint16_t* __restrict__ out_bf16,
    int32_t N
) {
    hi2::moe_decode_i8_impl<false>(st, x_rot_i8, x_rot_scale, items, item_count, members, out_bf16, N, 0.0f, 0.0f);
}

extern "C" __global__ void __launch_bounds__(256)
tf_ink2_hi2_moe_gu_decode_f16(
    hi2::Hi2Stack st, const __half* __restrict__ x_rot_f16,
    const int32_t* __restrict__ items, const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members, uint16_t* __restrict__ out_bf16,
    int32_t N, float gate_cap, float up_cap
) {
    hi2::moe_decode_f16_impl<true>(st, x_rot_f16, items, item_count, members, out_bf16, N, gate_cap, up_cap);
}

extern "C" __global__ void __launch_bounds__(256)
tf_ink2_hi2_moe_down_decode_f16(
    hi2::Hi2Stack st, const __half* __restrict__ x_rot_f16,
    const int32_t* __restrict__ items, const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members, uint16_t* __restrict__ out_bf16,
    int32_t N
) {
    hi2::moe_decode_f16_impl<false>(st, x_rot_f16, items, item_count, members, out_bf16, N, 0.0f, 0.0f);
}

// High-bandwidth M=1 decode INT8 kernel: 16 threads/row (16 rows/CTA), branchless PRMT cb3 & cb4.
namespace hi2 {
template <bool FUSED_GU>
__device__ __forceinline__ void moe_decode_i8_m1_impl(
    Hi2Stack st,
    const int8_t* __restrict__ x_rot_i8,
    const float* __restrict__ x_rot_scale,
    const int32_t* __restrict__ items,
    const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members,
    uint16_t* __restrict__ out_bf16,
    int32_t N, float gate_cap, float up_cap
) {
    extern __shared__ unsigned char dyn_smem[];
    const int tid = threadIdx.x;
    const int hg = tid >> 4;
    const int hl = tid & 15;
    const unsigned hmask = (hg & 1) ? 0xffff0000u : 0x0000ffffu;
    const int it = blockIdx.y;
    if (it >= __ldg(item_count)) return;

    const int32_t e = __ldg(items + 3 * it + 0);
    const int32_t first = __ldg(items + 3 * it + 1);
    const int32_t cnt = __ldg(items + 3 * it + 2);
    const int32_t n = static_cast<int32_t>(blockIdx.x) * 16 + hg;
    const int32_t K = static_cast<int32_t>(st.k);

    int8_t* sx = reinterpret_cast<int8_t*>(dyn_smem);

    __shared__ int8_t s_cb3[2][8];
    __shared__ int8_t s_cb4[2][16];
    __shared__ float s_cb3_sc[2];
    __shared__ float s_cb4_sc[2];
    if (tid < 8) {
        const int32_t p0 = FUSED_GU ? (2 * e) : e;
        s_cb3[0][tid] = st.cb3_i8[p0 * 8 + tid];
        if constexpr (FUSED_GU) s_cb3[1][tid] = st.cb3_i8[(p0 + 1) * 8 + tid];
    }
    if (tid < 16) {
        const int32_t p0 = FUSED_GU ? (2 * e) : e;
        s_cb4[0][tid] = st.cb4_i8[p0 * 16 + tid];
        if constexpr (FUSED_GU) s_cb4[1][tid] = st.cb4_i8[(p0 + 1) * 16 + tid];
    }
    if (tid == 0) {
        const int32_t p0 = FUSED_GU ? (2 * e) : e;
        s_cb3_sc[0] = st.cb3_scale[p0];
        s_cb4_sc[0] = st.cb4_scale[p0];
        if constexpr (FUSED_GU) {
            s_cb3_sc[1] = st.cb3_scale[p0 + 1];
            s_cb4_sc[1] = st.cb4_scale[p0 + 1];
        }
    }

    auto dot_part = [&](int p_idx) -> int32_t {
        if (n >= N) return 0;
        const int32_t part = FUSED_GU ? (2 * e + p_idx) : e;
        const int32_t row = __ldg(st.part_off + part) + n;
        const uint8_t nbits = __ldg(st.row_nbits + row);
        const int32_t off = __ldg(st.code_off + row);
        const int32_t* wptr = st.codes + off;
        int32_t acc = 0;

        if (nbits == 4) {
            uint32_t a0, a1, b0, b1;
            make_cb4_prmt(s_cb4[p_idx], a0, a1, b0, b1);
            const int32_t nw = K >> 3;
            const bool aligned8 = ((reinterpret_cast<uintptr_t>(wptr) & 7u) == 0);
            for (int wb = 0; wb < nw; wb += 32) {
                const int w_idx0 = wb + hl * 2;
                if (w_idx0 + 1 < nw && aligned8) {
                    const uint2 wd = __ldg(reinterpret_cast<const uint2*>(wptr + w_idx0));
                    const uint32_t p0_lo = decode4_4bit_prmt(wd.x, a0, a1, b0, b1);
                    const uint32_t p0_hi = decode4_4bit_prmt(wd.x >> 16, a0, a1, b0, b1);
                    const uint32_t p1_lo = decode4_4bit_prmt(wd.y, a0, a1, b0, b1);
                    const uint32_t p1_hi = decode4_4bit_prmt(wd.y >> 16, a0, a1, b0, b1);
                    const int4 xv = *reinterpret_cast<const int4*>(sx + w_idx0 * 8);
                    acc = __dp4a(xv.x, static_cast<int32_t>(p0_lo), acc);
                    acc = __dp4a(xv.y, static_cast<int32_t>(p0_hi), acc);
                    acc = __dp4a(xv.z, static_cast<int32_t>(p1_lo), acc);
                    acc = __dp4a(xv.w, static_cast<int32_t>(p1_hi), acc);
                } else if (w_idx0 < nw) {
                    const uint32_t wd0 = static_cast<uint32_t>(__ldg(wptr + w_idx0));
                    const uint32_t p0_lo = decode4_4bit_prmt(wd0, a0, a1, b0, b1);
                    const uint32_t p0_hi = decode4_4bit_prmt(wd0 >> 16, a0, a1, b0, b1);
                    const int k_base = w_idx0 * 8;
                    const int2 xv0 = *reinterpret_cast<const int2*>(sx + k_base);
                    acc = __dp4a(xv0.x, static_cast<int32_t>(p0_lo), acc);
                    acc = __dp4a(xv0.y, static_cast<int32_t>(p0_hi), acc);
                    if (w_idx0 + 1 < nw) {
                        const uint32_t wd1 = static_cast<uint32_t>(__ldg(wptr + w_idx0 + 1));
                        const uint32_t p1_lo = decode4_4bit_prmt(wd1, a0, a1, b0, b1);
                        const uint32_t p1_hi = decode4_4bit_prmt(wd1 >> 16, a0, a1, b0, b1);
                        const int2 xv1 = *reinterpret_cast<const int2*>(sx + k_base + 8);
                        acc = __dp4a(xv1.x, static_cast<int32_t>(p1_lo), acc);
                        acc = __dp4a(xv1.y, static_cast<int32_t>(p1_hi), acc);
                    }
                }
            }
        } else {
            const int32_t ng = K >> 5;
            uint32_t c_lo, c_hi;
            make_cb3_prmt(s_cb3[p_idx], c_lo, c_hi);
            for (int gb = 0; gb < ng; gb += 16) {
                const int cur_g = (ng - gb < 16) ? (ng - gb) : 16;
                if (hl < cur_g) {
                    const int32_t* grp = wptr + gb * 3;
                    const uint32_t w0 = static_cast<uint32_t>(__ldg(grp + hl));
                    const uint32_t w1 = static_cast<uint32_t>(__ldg(grp + cur_g + hl));
                    const uint32_t w2 = static_cast<uint32_t>(__ldg(grp + 2 * cur_g + hl));
                    const int k_base = (gb + hl) * 32;
                    const int4 xv0 = *reinterpret_cast<const int4*>(sx + k_base);
                    const int4 xv1 = *reinterpret_cast<const int4*>(sx + k_base + 16);
                    acc = __dp4a(xv0.x, static_cast<int32_t>(decode4_3bit_prmt(w0 >> 0, w2 >> 0, c_lo, c_hi)), acc);
                    acc = __dp4a(xv0.y, static_cast<int32_t>(decode4_3bit_prmt(w0 >> 8, w2 >> 4, c_lo, c_hi)), acc);
                    acc = __dp4a(xv0.z, static_cast<int32_t>(decode4_3bit_prmt(w0 >> 16, w2 >> 8, c_lo, c_hi)), acc);
                    acc = __dp4a(xv0.w, static_cast<int32_t>(decode4_3bit_prmt(w0 >> 24, w2 >> 12, c_lo, c_hi)), acc);
                    acc = __dp4a(xv1.x, static_cast<int32_t>(decode4_3bit_prmt(w1 >> 0, w2 >> 16, c_lo, c_hi)), acc);
                    acc = __dp4a(xv1.y, static_cast<int32_t>(decode4_3bit_prmt(w1 >> 8, w2 >> 20, c_lo, c_hi)), acc);
                    acc = __dp4a(xv1.z, static_cast<int32_t>(decode4_3bit_prmt(w1 >> 16, w2 >> 24, c_lo, c_hi)), acc);
                    acc = __dp4a(xv1.w, static_cast<int32_t>(decode4_3bit_prmt(w1 >> 24, w2 >> 28, c_lo, c_hi)), acc);
                }
            }
        }
        acc += __shfl_xor_sync(hmask, acc, 8);
        acc += __shfl_xor_sync(hmask, acc, 4);
        acc += __shfl_xor_sync(hmask, acc, 2);
        acc += __shfl_xor_sync(hmask, acc, 1);
        return acc;
    };

    for (int m = 0; m < cnt; ++m) {
        __shared__ int32_t s_p;
        __shared__ float s_xsc;
        if (tid == 0) {
            s_p = __ldg(members + first + m);
            s_xsc = __ldg(x_rot_scale + s_p);
        }
        __syncthreads();
        const int8_t* src = x_rot_i8 + static_cast<size_t>(s_p) * K;
        for (int k16 = tid * 16; k16 < K; k16 += 256 * 16) {
            *reinterpret_cast<uint4*>(sx + k16) = __ldg(reinterpret_cast<const uint4*>(src + k16));
        }
        __syncthreads();

        const int32_t acc_g = dot_part(0);
        int32_t acc_u = 0;
        if constexpr (FUSED_GU) acc_u = dot_part(1);

        if (hl == 0 && n < N) {
            const int32_t p0 = FUSED_GU ? (2 * e) : e;
            const int32_t r0 = __ldg(st.part_off + p0) + n;
            const float rs0 = __half2float(__ldg(st.row_scale + r0));
            const float cbs0 = (__ldg(st.row_nbits + r0) == 3) ? s_cb3_sc[0] : s_cb4_sc[0];
            if constexpr (FUSED_GU) {
                const int32_t r1 = __ldg(st.part_off + p0 + 1) + n;
                const float rs1 = __half2float(__ldg(st.row_scale + r1));
                const float cbs1 = (__ldg(st.row_nbits + r1) == 3) ? s_cb3_sc[1] : s_cb4_sc[1];
                const float g = static_cast<float>(acc_g) * s_xsc * rs0 * cbs0;
                const float u = static_cast<float>(acc_u) * s_xsc * rs1 * cbs1;
                out_bf16[static_cast<size_t>(s_p) * N + n] = f32_to_bf(glu_softcap(g, u, gate_cap, up_cap));
            } else {
                const float d = static_cast<float>(acc_g) * s_xsc * rs0 * cbs0;
                out_bf16[static_cast<size_t>(s_p) * N + n] = f32_to_bf(d);
            }
        }
        __syncthreads();
    }
}
} // namespace hi2

extern "C" __global__ void __launch_bounds__(256, 4)
tf_ink2_hi2_moe_gu_decode_i8_m1(
    hi2::Hi2Stack st, const int8_t* __restrict__ x_rot_i8, const float* __restrict__ x_rot_scale,
    const int32_t* __restrict__ items, const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members, uint16_t* __restrict__ out_bf16,
    int32_t N, float gate_cap, float up_cap
) {
    hi2::moe_decode_i8_m1_impl<true>(st, x_rot_i8, x_rot_scale, items, item_count, members, out_bf16, N, gate_cap, up_cap);
}

extern "C" __global__ void __launch_bounds__(256, 4)
tf_ink2_hi2_moe_down_decode_i8_m1(
    hi2::Hi2Stack st, const int8_t* __restrict__ x_rot_i8, const float* __restrict__ x_rot_scale,
    const int32_t* __restrict__ items, const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members, uint16_t* __restrict__ out_bf16,
    int32_t N
) {
    hi2::moe_decode_i8_m1_impl<false>(st, x_rot_i8, x_rot_scale, items, item_count, members, out_bf16, N, 0.0f, 0.0f);
}

// High-bandwidth M<=4 batched decode INT8 kernel: 16 threads/row (16 rows/CTA), branchless PRMT cb3 & cb4.
namespace hi2 {
template <bool FUSED_GU>
__device__ __forceinline__ void moe_decode_i8_m4_impl(
    Hi2Stack st,
    const int8_t* __restrict__ x_rot_i8,
    const float* __restrict__ x_rot_scale,
    const int32_t* __restrict__ items,
    const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members,
    uint16_t* __restrict__ out_bf16,
    int32_t N, float gate_cap, float up_cap
) {
    extern __shared__ unsigned char dyn_smem[];
    const int tid = threadIdx.x;
    const int hg = tid >> 4;
    const int hl = tid & 15;
    const unsigned hmask = (hg & 1) ? 0xffff0000u : 0x0000ffffu;
    const int it = blockIdx.y;
    if (it >= __ldg(item_count)) return;

    const int32_t e = __ldg(items + 3 * it + 0);
    const int32_t first = __ldg(items + 3 * it + 1);
    const int32_t cnt = __ldg(items + 3 * it + 2);
    const int32_t n = static_cast<int32_t>(blockIdx.x) * 16 + hg;
    const int32_t K = static_cast<int32_t>(st.k);

    int8_t* sx = reinterpret_cast<int8_t*>(dyn_smem);

    __shared__ int8_t s_cb3[2][8];
    __shared__ int8_t s_cb4[2][16];
    __shared__ float s_cb3_sc[2];
    __shared__ float s_cb4_sc[2];
    if (tid < 8) {
        const int32_t p0 = FUSED_GU ? (2 * e) : e;
        s_cb3[0][tid] = st.cb3_i8[p0 * 8 + tid];
        if constexpr (FUSED_GU) s_cb3[1][tid] = st.cb3_i8[(p0 + 1) * 8 + tid];
    }
    if (tid < 16) {
        const int32_t p0 = FUSED_GU ? (2 * e) : e;
        s_cb4[0][tid] = st.cb4_i8[p0 * 16 + tid];
        if constexpr (FUSED_GU) s_cb4[1][tid] = st.cb4_i8[(p0 + 1) * 16 + tid];
    }
    if (tid == 0) {
        const int32_t p0 = FUSED_GU ? (2 * e) : e;
        s_cb3_sc[0] = st.cb3_scale[p0];
        s_cb4_sc[0] = st.cb4_scale[p0];
        if constexpr (FUSED_GU) {
            s_cb3_sc[1] = st.cb3_scale[p0 + 1];
            s_cb4_sc[1] = st.cb4_scale[p0 + 1];
        }
    }

    auto dot_part = [&](int p_idx, int32_t m_cur, int32_t (&acc)[4]) {
        acc[0] = acc[1] = acc[2] = acc[3] = 0;
        if (n >= N) return;
        const int32_t part = FUSED_GU ? (2 * e + p_idx) : e;
        const int32_t row = __ldg(st.part_off + part) + n;
        const uint8_t nbits = __ldg(st.row_nbits + row);
        const int32_t off = __ldg(st.code_off + row);
        const int32_t* wptr = st.codes + off;

        if (nbits == 4) {
            uint32_t a0, a1, b0, b1;
            make_cb4_prmt(s_cb4[p_idx], a0, a1, b0, b1);
            const int32_t nw = K >> 3;
            for (int wb = 0; wb < nw; wb += 32) {
                const int w_idx0 = wb + hl * 2;
                if (w_idx0 + 1 < nw) {
                    const uint2 wd = __ldg(reinterpret_cast<const uint2*>(wptr + w_idx0));
                    const uint32_t p0_lo = decode4_4bit_prmt(wd.x, a0, a1, b0, b1);
                    const uint32_t p0_hi = decode4_4bit_prmt(wd.x >> 16, a0, a1, b0, b1);
                    const uint32_t p1_lo = decode4_4bit_prmt(wd.y, a0, a1, b0, b1);
                    const uint32_t p1_hi = decode4_4bit_prmt(wd.y >> 16, a0, a1, b0, b1);
                    const int k_base = w_idx0 * 8;
                    if (m_cur == 1) {
                        const int4 xv = *reinterpret_cast<const int4*>(sx + k_base);
                        acc[0] = __dp4a(xv.x, static_cast<int32_t>(p0_lo), acc[0]);
                        acc[0] = __dp4a(xv.y, static_cast<int32_t>(p0_hi), acc[0]);
                        acc[0] = __dp4a(xv.z, static_cast<int32_t>(p1_lo), acc[0]);
                        acc[0] = __dp4a(xv.w, static_cast<int32_t>(p1_hi), acc[0]);
                    } else {
#pragma unroll
                        for (int m = 0; m < 4; ++m) {
                            if (m < m_cur) {
                                const int4 xv = *reinterpret_cast<const int4*>(sx + m * K + k_base);
                                acc[m] = __dp4a(xv.x, static_cast<int32_t>(p0_lo), acc[m]);
                                acc[m] = __dp4a(xv.y, static_cast<int32_t>(p0_hi), acc[m]);
                                acc[m] = __dp4a(xv.z, static_cast<int32_t>(p1_lo), acc[m]);
                                acc[m] = __dp4a(xv.w, static_cast<int32_t>(p1_hi), acc[m]);
                            }
                        }
                    }
                }
            }
        } else {
            const int32_t ng = K >> 5;
            uint32_t c_lo, c_hi;
            make_cb3_prmt(s_cb3[p_idx], c_lo, c_hi);
            for (int gb = 0; gb < ng; gb += 16) {
                const int cur_g = (ng - gb < 16) ? (ng - gb) : 16;
                if (hl < cur_g) {
                    const int32_t* grp = wptr + gb * 3;
                    const uint32_t w0 = static_cast<uint32_t>(__ldg(grp + hl));
                    const uint32_t w1 = static_cast<uint32_t>(__ldg(grp + cur_g + hl));
                    const uint32_t w2 = static_cast<uint32_t>(__ldg(grp + 2 * cur_g + hl));
                    const int k_base = (gb + hl) * 32;
                    if (m_cur == 1) {
                        const int4 xv0 = *reinterpret_cast<const int4*>(sx + k_base);
                        const int4 xv1 = *reinterpret_cast<const int4*>(sx + k_base + 16);
                        acc[0] = __dp4a(xv0.x, static_cast<int32_t>(decode4_3bit_prmt(w0 >> 0, w2 >> 0, c_lo, c_hi)), acc[0]);
                        acc[0] = __dp4a(xv0.y, static_cast<int32_t>(decode4_3bit_prmt(w0 >> 8, w2 >> 4, c_lo, c_hi)), acc[0]);
                        acc[0] = __dp4a(xv0.z, static_cast<int32_t>(decode4_3bit_prmt(w0 >> 16, w2 >> 8, c_lo, c_hi)), acc[0]);
                        acc[0] = __dp4a(xv0.w, static_cast<int32_t>(decode4_3bit_prmt(w0 >> 24, w2 >> 12, c_lo, c_hi)), acc[0]);
                        acc[0] = __dp4a(xv1.x, static_cast<int32_t>(decode4_3bit_prmt(w1 >> 0, w2 >> 16, c_lo, c_hi)), acc[0]);
                        acc[0] = __dp4a(xv1.y, static_cast<int32_t>(decode4_3bit_prmt(w1 >> 8, w2 >> 20, c_lo, c_hi)), acc[0]);
                        acc[0] = __dp4a(xv1.z, static_cast<int32_t>(decode4_3bit_prmt(w1 >> 16, w2 >> 24, c_lo, c_hi)), acc[0]);
                        acc[0] = __dp4a(xv1.w, static_cast<int32_t>(decode4_3bit_prmt(w1 >> 24, w2 >> 28, c_lo, c_hi)), acc[0]);
                    } else {
                        const int32_t q0 = static_cast<int32_t>(decode4_3bit_prmt(w0 >> 0, w2 >> 0, c_lo, c_hi));
                        const int32_t q1 = static_cast<int32_t>(decode4_3bit_prmt(w0 >> 8, w2 >> 4, c_lo, c_hi));
                        const int32_t q2 = static_cast<int32_t>(decode4_3bit_prmt(w0 >> 16, w2 >> 8, c_lo, c_hi));
                        const int32_t q3 = static_cast<int32_t>(decode4_3bit_prmt(w0 >> 24, w2 >> 12, c_lo, c_hi));
#pragma unroll
                        for (int m = 0; m < 4; ++m) {
                            if (m < m_cur) {
                                const int4 xv0 = *reinterpret_cast<const int4*>(sx + m * K + k_base);
                                acc[m] = __dp4a(xv0.x, q0, acc[m]);
                                acc[m] = __dp4a(xv0.y, q1, acc[m]);
                                acc[m] = __dp4a(xv0.z, q2, acc[m]);
                                acc[m] = __dp4a(xv0.w, q3, acc[m]);
                            }
                        }
                        const int32_t q4 = static_cast<int32_t>(decode4_3bit_prmt(w1 >> 0, w2 >> 16, c_lo, c_hi));
                        const int32_t q5 = static_cast<int32_t>(decode4_3bit_prmt(w1 >> 8, w2 >> 20, c_lo, c_hi));
                        const int32_t q6 = static_cast<int32_t>(decode4_3bit_prmt(w1 >> 16, w2 >> 24, c_lo, c_hi));
                        const int32_t q7 = static_cast<int32_t>(decode4_3bit_prmt(w1 >> 24, w2 >> 28, c_lo, c_hi));
#pragma unroll
                        for (int m = 0; m < 4; ++m) {
                            if (m < m_cur) {
                                const int4 xv1 = *reinterpret_cast<const int4*>(sx + m * K + k_base + 16);
                                acc[m] = __dp4a(xv1.x, q4, acc[m]);
                                acc[m] = __dp4a(xv1.y, q5, acc[m]);
                                acc[m] = __dp4a(xv1.z, q6, acc[m]);
                                acc[m] = __dp4a(xv1.w, q7, acc[m]);
                            }
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < m_cur) {
                acc[m] += __shfl_xor_sync(hmask, acc[m], 8);
                acc[m] += __shfl_xor_sync(hmask, acc[m], 4);
                acc[m] += __shfl_xor_sync(hmask, acc[m], 2);
                acc[m] += __shfl_xor_sync(hmask, acc[m], 1);
            }
        }
    };

    for (int m0 = 0; m0 < cnt; m0 += 4) {
        const int m_cur = (cnt - m0 < 4) ? (cnt - m0) : 4;
        __shared__ int32_t s_mem[4];
        __shared__ float s_xsc[4];
        if (tid < m_cur) {
            const int32_t p = __ldg(members + first + m0 + tid);
            s_mem[tid] = p;
            s_xsc[tid] = __ldg(x_rot_scale + p);
        }
        __syncthreads();
        for (int m = 0; m < m_cur; ++m) {
            const int8_t* src = x_rot_i8 + static_cast<size_t>(s_mem[m]) * K;
            for (int k16 = tid * 16; k16 < K; k16 += 256 * 16) {
                *reinterpret_cast<uint4*>(sx + m * K + k16) = __ldg(reinterpret_cast<const uint4*>(src + k16));
            }
        }
        __syncthreads();

        int32_t acc_g[4], acc_u[4];
        dot_part(0, m_cur, acc_g);
        if constexpr (FUSED_GU) dot_part(1, m_cur, acc_u);

        if (hl == 0 && n < N) {
            const int32_t p0 = FUSED_GU ? (2 * e) : e;
            const int32_t r0 = __ldg(st.part_off + p0) + n;
            const float rs0 = __half2float(__ldg(st.row_scale + r0));
            const float cbs0 = (__ldg(st.row_nbits + r0) == 3) ? s_cb3_sc[0] : s_cb4_sc[0];
            if constexpr (FUSED_GU) {
                const int32_t r1 = __ldg(st.part_off + p0 + 1) + n;
                const float rs1 = __half2float(__ldg(st.row_scale + r1));
                const float cbs1 = (__ldg(st.row_nbits + r1) == 3) ? s_cb3_sc[1] : s_cb4_sc[1];
                for (int m = 0; m < m_cur; ++m) {
                    const float g = static_cast<float>(acc_g[m]) * s_xsc[m] * rs0 * cbs0;
                    const float u = static_cast<float>(acc_u[m]) * s_xsc[m] * rs1 * cbs1;
                    out_bf16[static_cast<size_t>(s_mem[m]) * N + n] = f32_to_bf(glu_softcap(g, u, gate_cap, up_cap));
                }
            } else {
                for (int m = 0; m < m_cur; ++m) {
                    const float d = static_cast<float>(acc_g[m]) * s_xsc[m] * rs0 * cbs0;
                    out_bf16[static_cast<size_t>(s_mem[m]) * N + n] = f32_to_bf(d);
                }
            }
        }
        __syncthreads();
    }
}
} // namespace hi2

extern "C" __global__ void __launch_bounds__(256, 4)
tf_ink2_hi2_moe_gu_decode_i8_m4(
    hi2::Hi2Stack st, const int8_t* __restrict__ x_rot_i8, const float* __restrict__ x_rot_scale,
    const int32_t* __restrict__ items, const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members, uint16_t* __restrict__ out_bf16,
    int32_t N, float gate_cap, float up_cap
) {
    hi2::moe_decode_i8_m4_impl<true>(st, x_rot_i8, x_rot_scale, items, item_count, members, out_bf16, N, gate_cap, up_cap);
}

extern "C" __global__ void __launch_bounds__(256, 4)
tf_ink2_hi2_moe_down_decode_i8_m4(
    hi2::Hi2Stack st, const int8_t* __restrict__ x_rot_i8, const float* __restrict__ x_rot_scale,
    const int32_t* __restrict__ items, const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members, uint16_t* __restrict__ out_bf16,
    int32_t N
) {
    hi2::moe_decode_i8_m4_impl<false>(st, x_rot_i8, x_rot_scale, items, item_count, members, out_bf16, N, 0.0f, 0.0f);
}

// ============================================================================
// 4. MoE Prefill Kernels (rows >= 5): IMMA.8816 (INT8) & HMMA.884 (FP16)
// ============================================================================
namespace hi2 {

template <bool FUSED_GU>
__device__ __forceinline__ void moe_prefill_i8_impl(
    Hi2Stack st,
    const int8_t* __restrict__ x_rot_i8,
    const float* __restrict__ x_rot_scale,
    const int32_t* __restrict__ items,
    const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members,
    uint16_t* __restrict__ out_bf16,
    int32_t N, float gate_cap, float up_cap
) {
    constexpr int BM = 16;
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int LDX = 80;
    constexpr int LDW = 80;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int it = blockIdx.y;
    if (it >= __ldg(item_count)) return;

    const int32_t e = __ldg(items + 3 * it + 0);
    const int32_t first = __ldg(items + 3 * it + 1);
    const int32_t cnt = __ldg(items + 3 * it + 2);
    const int32_t n0 = static_cast<int32_t>(blockIdx.x) * BN;
    const int32_t K = static_cast<int32_t>(st.k);

    __shared__ union {
        struct {
            __align__(16) int8_t sx[BM * LDX];
            __align__(16) int8_t sw0[BN * LDW];
            __align__(16) int8_t sw1[FUSED_GU ? (BN * LDW) : 16];
        } tile;
        struct {
            __align__(16) int32_t sc0[8][256];
            __align__(16) int32_t sc1[FUSED_GU ? 8 : 1][256];
        } epi;
    } smem;

    __shared__ int32_t s_members[BM];
    __shared__ float s_x_scale[BM];
    __shared__ float s_row_scale[2][BN];
    __shared__ uint8_t s_row_nbits[2][BN];
    __shared__ int32_t s_code_off[2][BN];
    __shared__ int8_t s_cb3[2][8];
    __shared__ int8_t s_cb4[2][16];
    __shared__ float s_cb3_sc[2];
    __shared__ float s_cb4_sc[2];

    if (tid < cnt) {
        int32_t p = __ldg(members + first + tid);
        s_members[tid] = p;
        s_x_scale[tid] = __ldg(x_rot_scale + p);
    }
    const int32_t part0 = FUSED_GU ? (2 * e) : e;
    const int32_t base0 = __ldg(st.part_off + part0);
    const int32_t base1 = FUSED_GU ? __ldg(st.part_off + part0 + 1) : 0;

    if (tid < BN) {
        const int32_t n = n0 + tid;
        if (n < N) {
            const int32_t r0 = base0 + n;
            s_row_scale[0][tid] = __half2float(__ldg(st.row_scale + r0));
            s_row_nbits[0][tid] = __ldg(st.row_nbits + r0);
            s_code_off[0][tid] = __ldg(st.code_off + r0);
            if constexpr (FUSED_GU) {
                const int32_t r1 = base1 + n;
                s_row_scale[1][tid] = __half2float(__ldg(st.row_scale + r1));
                s_row_nbits[1][tid] = __ldg(st.row_nbits + r1);
                s_code_off[1][tid] = __ldg(st.code_off + r1);
            }
        } else {
            s_row_scale[0][tid] = 0.0f;
            s_row_nbits[0][tid] = 4;
            s_code_off[0][tid] = 0;
            if constexpr (FUSED_GU) {
                s_row_scale[1][tid] = 0.0f;
                s_row_nbits[1][tid] = 4;
                s_code_off[1][tid] = 0;
            }
        }
    }
    if (tid < 8) {
        s_cb3[0][tid] = st.cb3_i8[part0 * 8 + tid];
        if constexpr (FUSED_GU) s_cb3[1][tid] = st.cb3_i8[(part0 + 1) * 8 + tid];
    }
    if (tid < 16) {
        s_cb4[0][tid] = st.cb4_i8[part0 * 16 + tid];
        if constexpr (FUSED_GU) s_cb4[1][tid] = st.cb4_i8[(part0 + 1) * 16 + tid];
    }
    if (tid == 0) {
        s_cb3_sc[0] = st.cb3_scale[part0];
        s_cb4_sc[0] = st.cb4_scale[part0];
        if constexpr (FUSED_GU) {
            s_cb3_sc[1] = st.cb3_scale[part0 + 1];
            s_cb4_sc[1] = st.cb4_scale[part0 + 1];
        }
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, int32_t> fc0;
    wmma::fragment<wmma::accumulator, 16, 16, 16, int32_t> fc1;
    wmma::fill_fragment(fc0, 0);
    if constexpr (FUSED_GU) wmma::fill_fragment(fc1, 0);

    for (int k0 = 0; k0 < K; k0 += BK) {
        if (tid < 64) {
            const int r = tid >> 2;
            const int c16 = (tid & 3) << 4;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (r < cnt) {
                v = __ldg(reinterpret_cast<const uint4*>(x_rot_i8 + static_cast<size_t>(s_members[r]) * K + k0 + c16));
            }
            *reinterpret_cast<uint4*>(&smem.tile.sx[r * LDX + c16]) = v;
        }

        {
            const int r_loc = tid >> 1;
            const int h = tid & 1;
            int8_t* dst0 = &smem.tile.sw0[r_loc * LDW + h * 32];
            if (n0 + r_loc < N) {
                const int32_t off = s_code_off[0][r_loc];
                if (s_row_nbits[0][r_loc] == 4) {
                    unpack_4bit_32(st.codes + off + (k0 >> 3) + h * 4, s_cb4[0], dst0);
                } else {
                    unpack_3bit_32(st.codes + off, (k0 >> 5) + h, K >> 5, s_cb3[0], dst0);
                }
            } else {
                *reinterpret_cast<uint4*>(dst0 + 0) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(dst0 + 16) = make_uint4(0, 0, 0, 0);
            }
            if constexpr (FUSED_GU) {
                int8_t* dst1 = &smem.tile.sw1[r_loc * LDW + h * 32];
                if (n0 + r_loc < N) {
                    const int32_t off = s_code_off[1][r_loc];
                    if (s_row_nbits[1][r_loc] == 4) {
                        unpack_4bit_32(st.codes + off + (k0 >> 3) + h * 4, s_cb4[1], dst1);
                    } else {
                        unpack_3bit_32(st.codes + off, (k0 >> 5) + h, K >> 5, s_cb3[1], dst1);
                    }
                } else {
                    *reinterpret_cast<uint4*>(dst1 + 0) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(dst1 + 16) = make_uint4(0, 0, 0, 0);
                }
            }
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::col_major> fb0;
            wmma::load_matrix_sync(fa, reinterpret_cast<const signed char*>(&smem.tile.sx[ks]), LDX);
            wmma::load_matrix_sync(fb0, reinterpret_cast<const signed char*>(&smem.tile.sw0[(warp * 16) * LDW + ks]), LDW);
            wmma::mma_sync(fc0, fa, fb0, fc0);
            if constexpr (FUSED_GU) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::col_major> fb1;
                wmma::load_matrix_sync(fb1, reinterpret_cast<const signed char*>(&smem.tile.sw1[(warp * 16) * LDW + ks]), LDW);
                wmma::mma_sync(fc1, fa, fb1, fc1);
            }
        }
        __syncthreads();
    }

    wmma::store_matrix_sync(smem.epi.sc0[warp], fc0, 16, wmma::mem_row_major);
    if constexpr (FUSED_GU) {
        wmma::store_matrix_sync(smem.epi.sc1[warp], fc1, 16, wmma::mem_row_major);
    }
    __syncwarp();

    for (int idx = lane; idx < 256; idx += 32) {
        const int m = idx >> 4;
        const int nw = idx & 15;
        const int n_loc = warp * 16 + nw;
        const int n = n0 + n_loc;
        if (m < cnt && n < N) {
            const float cbs0 = (s_row_nbits[0][n_loc] == 3) ? s_cb3_sc[0] : s_cb4_sc[0];
            const float g = static_cast<float>(smem.epi.sc0[warp][idx]) * s_x_scale[m] * s_row_scale[0][n_loc] * cbs0;
            if constexpr (FUSED_GU) {
                const float cbs1 = (s_row_nbits[1][n_loc] == 3) ? s_cb3_sc[1] : s_cb4_sc[1];
                const float u = static_cast<float>(smem.epi.sc1[warp][idx]) * s_x_scale[m] * s_row_scale[1][n_loc] * cbs1;
                out_bf16[static_cast<size_t>(s_members[m]) * N + n] = f32_to_bf(glu_softcap(g, u, gate_cap, up_cap));
            } else {
                out_bf16[static_cast<size_t>(s_members[m]) * N + n] = f32_to_bf(g);
            }
        }
    }
}

template <bool FUSED_GU>
__device__ __forceinline__ void moe_prefill_f16_impl(
    Hi2Stack st,
    const __half* __restrict__ x_rot_f16,
    const int32_t* __restrict__ items,
    const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members,
    uint16_t* __restrict__ out_bf16,
    int32_t N, float gate_cap, float up_cap
) {
    constexpr int BM = 16;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int LDX = 72;
    constexpr int LDW = 72;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int it = blockIdx.y;
    if (it >= __ldg(item_count)) return;

    const int32_t e = __ldg(items + 3 * it + 0);
    const int32_t first = __ldg(items + 3 * it + 1);
    const int32_t cnt = __ldg(items + 3 * it + 2);
    const int32_t n0 = static_cast<int32_t>(blockIdx.x) * BN;
    const int32_t K = static_cast<int32_t>(st.k);

    __shared__ union {
        struct {
            __align__(16) __half sx[BM * LDX];
            __align__(16) __half sw[BN * LDW];
        } tile;
        struct {
            __align__(16) float sc0[4][256];
            __align__(16) float sc1[FUSED_GU ? 4 : 1][256];
        } epi;
    } smem;

    __shared__ int32_t s_members[BM];
    __shared__ float s_row_scale[2][BN];
    __shared__ uint8_t s_row_nbits[2][BN];
    __shared__ int32_t s_code_off[2][BN];
    __shared__ __half s_cb3[2][8];
    __shared__ __half s_cb4[2][16];

    if (tid < cnt) s_members[tid] = __ldg(members + first + tid);
    const int32_t part0 = FUSED_GU ? (2 * e) : e;
    const int32_t base0 = __ldg(st.part_off + part0);
    const int32_t base1 = FUSED_GU ? __ldg(st.part_off + part0 + 1) : 0;

    if (tid < BN) {
        const int32_t n = n0 + tid;
        if (n < N) {
            const int32_t r0 = base0 + n;
            s_row_scale[0][tid] = __half2float(__ldg(st.row_scale + r0));
            s_row_nbits[0][tid] = __ldg(st.row_nbits + r0);
            s_code_off[0][tid] = __ldg(st.code_off + r0);
            if constexpr (FUSED_GU) {
                const int32_t r1 = base1 + n;
                s_row_scale[1][tid] = __half2float(__ldg(st.row_scale + r1));
                s_row_nbits[1][tid] = __ldg(st.row_nbits + r1);
                s_code_off[1][tid] = __ldg(st.code_off + r1);
            }
        } else {
            s_row_scale[0][tid] = 0.0f;
            s_row_nbits[0][tid] = 4;
            s_code_off[0][tid] = 0;
            if constexpr (FUSED_GU) {
                s_row_scale[1][tid] = 0.0f;
                s_row_nbits[1][tid] = 4;
                s_code_off[1][tid] = 0;
            }
        }
    }
    if (tid < 8) {
        s_cb3[0][tid] = st.cb3_f16[part0 * 8 + tid];
        if constexpr (FUSED_GU) s_cb3[1][tid] = st.cb3_f16[(part0 + 1) * 8 + tid];
    }
    if (tid < 16) {
        s_cb4[0][tid] = st.cb4_f16[part0 * 16 + tid];
        if constexpr (FUSED_GU) s_cb4[1][tid] = st.cb4_f16[(part0 + 1) * 16 + tid];
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc0;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc1;
    wmma::fill_fragment(fc0, 0.0f);
    if constexpr (FUSED_GU) wmma::fill_fragment(fc1, 0.0f);

    for (int k0 = 0; k0 < K; k0 += BK) {
        {
            const int r = tid >> 3;
            const int c8 = (tid & 7) << 3;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (r < cnt) {
                v = __ldg(reinterpret_cast<const uint4*>(x_rot_f16 + static_cast<size_t>(s_members[r]) * K + k0 + c8));
            }
            *reinterpret_cast<uint4*>(&smem.tile.sx[r * LDX + c8]) = v;
        }

        {
            const int r_loc = tid >> 1;
            const int h = tid & 1;
            __half* dst = &smem.tile.sw[r_loc * LDW + h * 32];
            if (n0 + r_loc < N) {
                const int32_t off = s_code_off[0][r_loc];
                if (s_row_nbits[0][r_loc] == 4) {
                    unpack_4bit_32(st.codes + off + (k0 >> 3) + h * 4, s_cb4[0], dst);
                } else {
                    unpack_3bit_32(st.codes + off, (k0 >> 5) + h, K >> 5, s_cb3[0], dst);
                }
            } else {
                *reinterpret_cast<uint4*>(dst + 0) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(dst + 8) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(dst + 16) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(dst + 24) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb;
            wmma::load_matrix_sync(fa, &smem.tile.sx[ks], LDX);
            wmma::load_matrix_sync(fb, &smem.tile.sw[(warp * 16) * LDW + ks], LDW);
            wmma::mma_sync(fc0, fa, fb, fc0);
        }
        __syncthreads();

        if constexpr (FUSED_GU) {
            const int r_loc = tid >> 1;
            const int h = tid & 1;
            __half* dst = &smem.tile.sw[r_loc * LDW + h * 32];
            if (n0 + r_loc < N) {
                const int32_t off = s_code_off[1][r_loc];
                if (s_row_nbits[1][r_loc] == 4) {
                    unpack_4bit_32(st.codes + off + (k0 >> 3) + h * 4, s_cb4[1], dst);
                } else {
                    unpack_3bit_32(st.codes + off, (k0 >> 5) + h, K >> 5, s_cb3[1], dst);
                }
            } else {
                *reinterpret_cast<uint4*>(dst + 0) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(dst + 8) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(dst + 16) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(dst + 24) = make_uint4(0, 0, 0, 0);
            }
            __syncthreads();

#pragma unroll
            for (int ks = 0; ks < BK; ks += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb;
                wmma::load_matrix_sync(fa, &smem.tile.sx[ks], LDX);
                wmma::load_matrix_sync(fb, &smem.tile.sw[(warp * 16) * LDW + ks], LDW);
                wmma::mma_sync(fc1, fa, fb, fc1);
            }
            __syncthreads();
        }
    }

    wmma::store_matrix_sync(smem.epi.sc0[warp], fc0, 16, wmma::mem_row_major);
    if constexpr (FUSED_GU) {
        wmma::store_matrix_sync(smem.epi.sc1[warp], fc1, 16, wmma::mem_row_major);
    }
    __syncwarp();

    for (int idx = lane; idx < 256; idx += 32) {
        const int m = idx >> 4;
        const int nw = idx & 15;
        const int n_loc = warp * 16 + nw;
        const int n = n0 + n_loc;
        if (m < cnt && n < N) {
            const float g = smem.epi.sc0[warp][idx] * s_row_scale[0][n_loc];
            if constexpr (FUSED_GU) {
                const float u = smem.epi.sc1[warp][idx] * s_row_scale[1][n_loc];
                out_bf16[static_cast<size_t>(s_members[m]) * N + n] = f32_to_bf(glu_softcap(g, u, gate_cap, up_cap));
            } else {
                out_bf16[static_cast<size_t>(s_members[m]) * N + n] = f32_to_bf(g);
            }
        }
    }
}

// BM=64, BN=64, BK=64 MoE prefill (2x2 WMMA tiles/warp, 128 threads = 4 warps) -> 4x weight reuse on pp1024+.
template <bool FUSED_GU>
__device__ __forceinline__ void moe_prefill_i8_m64_impl(
    Hi2Stack st,
    const int8_t* __restrict__ x_rot_i8,
    const float* __restrict__ x_rot_scale,
    const int32_t* __restrict__ items,
    const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members,
    uint16_t* __restrict__ out_bf16,
    int32_t N, float gate_cap, float up_cap
) {
    constexpr int BM = 64, BN = 64, BK = 64, LDX = 80, LDW = 80;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 1, wn = warp & 1;
    const int it = blockIdx.y;
    if (it >= __ldg(item_count)) return;

    const int32_t e = __ldg(items + 3 * it + 0);
    const int32_t first = __ldg(items + 3 * it + 1);
    const int32_t cnt = __ldg(items + 3 * it + 2);
    const int32_t n0 = static_cast<int32_t>(blockIdx.x) * BN;
    const int32_t K = static_cast<int32_t>(st.k);

    __shared__ union {
        struct {
            __align__(16) int8_t sx[BM * LDX];
            __align__(16) int8_t sw0[BN * LDW];
            __align__(16) int8_t sw1[FUSED_GU ? (BN * LDW) : 16];
        } tile;
        struct {
            __align__(16) int32_t sc0[4][256];
            __align__(16) int32_t sc1[FUSED_GU ? 4 : 1][256];
        } epi;
    } smem;

    __shared__ int32_t s_members[BM];
    __shared__ float s_x_scale[BM];
    __shared__ float s_row_scale[2][BN];
    __shared__ uint8_t s_row_nbits[2][BN];
    __shared__ int32_t s_code_off[2][BN];
    __shared__ int8_t s_cb3[2][8];
    __shared__ int8_t s_cb4[2][16];
    __shared__ float s_cb3_sc[2];
    __shared__ float s_cb4_sc[2];

    if (tid < cnt) {
        int32_t p = __ldg(members + first + tid);
        s_members[tid] = p;
        s_x_scale[tid] = __ldg(x_rot_scale + p);
    }
    const int32_t part0 = FUSED_GU ? (2 * e) : e;
    const int32_t base0 = __ldg(st.part_off + part0);
    const int32_t base1 = FUSED_GU ? __ldg(st.part_off + part0 + 1) : 0;

    if (tid < BN) {
        const int32_t n = n0 + tid;
        if (n < N) {
            const int32_t r0 = base0 + n;
            s_row_scale[0][tid] = __half2float(__ldg(st.row_scale + r0));
            s_row_nbits[0][tid] = __ldg(st.row_nbits + r0);
            s_code_off[0][tid] = __ldg(st.code_off + r0);
            if constexpr (FUSED_GU) {
                const int32_t r1 = base1 + n;
                s_row_scale[1][tid] = __half2float(__ldg(st.row_scale + r1));
                s_row_nbits[1][tid] = __ldg(st.row_nbits + r1);
                s_code_off[1][tid] = __ldg(st.code_off + r1);
            }
        } else {
            s_row_scale[0][tid] = 0.0f; s_row_nbits[0][tid] = 4; s_code_off[0][tid] = 0;
            if constexpr (FUSED_GU) { s_row_scale[1][tid] = 0.0f; s_row_nbits[1][tid] = 4; s_code_off[1][tid] = 0; }
        }
    }
    if (tid < 8) {
        s_cb3[0][tid] = st.cb3_i8[part0 * 8 + tid];
        if constexpr (FUSED_GU) s_cb3[1][tid] = st.cb3_i8[(part0 + 1) * 8 + tid];
    }
    if (tid < 16) {
        s_cb4[0][tid] = st.cb4_i8[part0 * 16 + tid];
        if constexpr (FUSED_GU) s_cb4[1][tid] = st.cb4_i8[(part0 + 1) * 16 + tid];
    }
    if (tid == 0) {
        s_cb3_sc[0] = st.cb3_scale[part0]; s_cb4_sc[0] = st.cb4_scale[part0];
        if constexpr (FUSED_GU) { s_cb3_sc[1] = st.cb3_scale[part0 + 1]; s_cb4_sc[1] = st.cb4_scale[part0 + 1]; }
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, int32_t> fc0[2][2], fc1[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            wmma::fill_fragment(fc0[i][j], 0);
            if constexpr (FUSED_GU) wmma::fill_fragment(fc1[i][j], 0);
        }

    const bool active_wm = (wm * 32 < cnt);
    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int c = tid; c < (BM * BK) / 16; c += 128) {
            const int r = c >> 2, c16 = (c & 3) << 4;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (r < cnt) v = __ldg(reinterpret_cast<const uint4*>(x_rot_i8 + static_cast<size_t>(s_members[r]) * K + k0 + c16));
            *reinterpret_cast<uint4*>(&smem.tile.sx[r * LDX + c16]) = v;
        }
        {
            const int r_loc = tid >> 1, h = tid & 1;
            int8_t* dst0 = &smem.tile.sw0[r_loc * LDW + h * 32];
            if (n0 + r_loc < N) {
                const int32_t off = s_code_off[0][r_loc];
                if (s_row_nbits[0][r_loc] == 4) unpack_4bit_32(st.codes + off + (k0 >> 3) + h * 4, s_cb4[0], dst0);
                else unpack_3bit_32(st.codes + off, (k0 >> 5) + h, K >> 5, s_cb3[0], dst0);
            } else {
                *reinterpret_cast<uint4*>(dst0 + 0) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(dst0 + 16) = make_uint4(0, 0, 0, 0);
            }
            if constexpr (FUSED_GU) {
                int8_t* dst1 = &smem.tile.sw1[r_loc * LDW + h * 32];
                if (n0 + r_loc < N) {
                    const int32_t off = s_code_off[1][r_loc];
                    if (s_row_nbits[1][r_loc] == 4) unpack_4bit_32(st.codes + off + (k0 >> 3) + h * 4, s_cb4[1], dst1);
                    else unpack_3bit_32(st.codes + off, (k0 >> 5) + h, K >> 5, s_cb3[1], dst1);
                } else {
                    *reinterpret_cast<uint4*>(dst1 + 0) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(dst1 + 16) = make_uint4(0, 0, 0, 0);
                }
            }
        }
        __syncthreads();

        if (active_wm) {
#pragma unroll
            for (int ks = 0; ks < BK; ks += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major> fa[2];
                wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::col_major> fb0[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(fa[i], reinterpret_cast<const signed char*>(&smem.tile.sx[(wm * 32 + i * 16) * LDX + ks]), LDX);
#pragma unroll
                for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(fb0[j], reinterpret_cast<const signed char*>(&smem.tile.sw0[(wn * 32 + j * 16) * LDW + ks]), LDW);
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int j = 0; j < 2; ++j) wmma::mma_sync(fc0[i][j], fa[i], fb0[j], fc0[i][j]);
                if constexpr (FUSED_GU) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::col_major> fb1[2];
#pragma unroll
                    for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(fb1[j], reinterpret_cast<const signed char*>(&smem.tile.sw1[(wn * 32 + j * 16) * LDW + ks]), LDW);
#pragma unroll
                    for (int i = 0; i < 2; ++i)
#pragma unroll
                        for (int j = 0; j < 2; ++j) wmma::mma_sync(fc1[i][j], fa[i], fb1[j], fc1[i][j]);
                }
            }
        }
        __syncthreads();
    }

    if (active_wm) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                wmma::store_matrix_sync(smem.epi.sc0[warp], fc0[i][j], 16, wmma::mem_row_major);
                if constexpr (FUSED_GU) wmma::store_matrix_sync(smem.epi.sc1[warp], fc1[i][j], 16, wmma::mem_row_major);
                __syncwarp();
                const int tm = wm * 32 + i * 16, tn = wn * 32 + j * 16;
                for (int idx = lane; idx < 256; idx += 32) {
                    const int m = tm + (idx >> 4), n_loc = tn + (idx & 15);
                    const int n = n0 + n_loc;
                    if (m < cnt && n < N) {
                        const float cbs0 = (s_row_nbits[0][n_loc] == 3) ? s_cb3_sc[0] : s_cb4_sc[0];
                        const float g = static_cast<float>(smem.epi.sc0[warp][idx]) * s_x_scale[m] * s_row_scale[0][n_loc] * cbs0;
                        if constexpr (FUSED_GU) {
                            const float cbs1 = (s_row_nbits[1][n_loc] == 3) ? s_cb3_sc[1] : s_cb4_sc[1];
                            const float u = static_cast<float>(smem.epi.sc1[warp][idx]) * s_x_scale[m] * s_row_scale[1][n_loc] * cbs1;
                            out_bf16[static_cast<size_t>(s_members[m]) * N + n] = f32_to_bf(glu_softcap(g, u, gate_cap, up_cap));
                        } else {
                            out_bf16[static_cast<size_t>(s_members[m]) * N + n] = f32_to_bf(g);
                        }
                    }
                }
                __syncwarp();
            }
        }
    }
}

template <bool FUSED_GU>
__device__ __forceinline__ void moe_prefill_f16_m64_impl(
    Hi2Stack st,
    const __half* __restrict__ x_rot_f16,
    const int32_t* __restrict__ items,
    const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members,
    uint16_t* __restrict__ out_bf16,
    int32_t N, float gate_cap, float up_cap
) {
    constexpr int BM = 64, BN = 64, BK = 64, LDX = 72, LDW = 72;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 1, wn = warp & 1;
    const int it = blockIdx.y;
    if (it >= __ldg(item_count)) return;

    const int32_t e = __ldg(items + 3 * it + 0);
    const int32_t first = __ldg(items + 3 * it + 1);
    const int32_t cnt = __ldg(items + 3 * it + 2);
    const int32_t n0 = static_cast<int32_t>(blockIdx.x) * BN;
    const int32_t K = static_cast<int32_t>(st.k);

    __shared__ union {
        struct {
            __align__(16) __half sx[BM * LDX];
            __align__(16) __half sw0[BN * LDW];
            __align__(16) __half sw1[FUSED_GU ? (BN * LDW) : 16];
        } tile;
        struct {
            __align__(16) float sc0[4][256];
            __align__(16) float sc1[FUSED_GU ? 4 : 1][256];
        } epi;
    } smem;

    __shared__ int32_t s_members[BM];
    __shared__ float s_row_scale[2][BN];
    __shared__ uint8_t s_row_nbits[2][BN];
    __shared__ int32_t s_code_off[2][BN];
    __shared__ __half s_cb3[2][8];
    __shared__ __half s_cb4[2][16];

    if (tid < cnt) s_members[tid] = __ldg(members + first + tid);
    const int32_t part0 = FUSED_GU ? (2 * e) : e;
    const int32_t base0 = __ldg(st.part_off + part0);
    const int32_t base1 = FUSED_GU ? __ldg(st.part_off + part0 + 1) : 0;

    if (tid < BN) {
        const int32_t n = n0 + tid;
        if (n < N) {
            const int32_t r0 = base0 + n;
            s_row_scale[0][tid] = __half2float(__ldg(st.row_scale + r0));
            s_row_nbits[0][tid] = __ldg(st.row_nbits + r0);
            s_code_off[0][tid] = __ldg(st.code_off + r0);
            if constexpr (FUSED_GU) {
                const int32_t r1 = base1 + n;
                s_row_scale[1][tid] = __half2float(__ldg(st.row_scale + r1));
                s_row_nbits[1][tid] = __ldg(st.row_nbits + r1);
                s_code_off[1][tid] = __ldg(st.code_off + r1);
            }
        } else {
            s_row_scale[0][tid] = 0.0f; s_row_nbits[0][tid] = 4; s_code_off[0][tid] = 0;
            if constexpr (FUSED_GU) { s_row_scale[1][tid] = 0.0f; s_row_nbits[1][tid] = 4; s_code_off[1][tid] = 0; }
        }
    }
    if (tid < 8) {
        s_cb3[0][tid] = st.cb3_f16[part0 * 8 + tid];
        if constexpr (FUSED_GU) s_cb3[1][tid] = st.cb3_f16[(part0 + 1) * 8 + tid];
    }
    if (tid < 16) {
        s_cb4[0][tid] = st.cb4_f16[part0 * 16 + tid];
        if constexpr (FUSED_GU) s_cb4[1][tid] = st.cb4_f16[(part0 + 1) * 16 + tid];
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc0[2][2], fc1[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            wmma::fill_fragment(fc0[i][j], 0.0f);
            if constexpr (FUSED_GU) wmma::fill_fragment(fc1[i][j], 0.0f);
        }

    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int c = tid; c < (BM * BK) / 8; c += 128) {
            const int r = c >> 3, c8 = (c & 7) << 3;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (r < cnt) v = __ldg(reinterpret_cast<const uint4*>(x_rot_f16 + static_cast<size_t>(s_members[r]) * K + k0 + c8));
            *reinterpret_cast<uint4*>(&smem.tile.sx[r * LDX + c8]) = v;
        }
        {
            const int r_loc = tid >> 1, h = tid & 1;
            __half* dst0 = &smem.tile.sw0[r_loc * LDW + h * 32];
            if (n0 + r_loc < N) {
                const int32_t off = s_code_off[0][r_loc];
                if (s_row_nbits[0][r_loc] == 4) unpack_4bit_32(st.codes + off + (k0 >> 3) + h * 4, s_cb4[0], dst0);
                else unpack_3bit_32(st.codes + off, (k0 >> 5) + h, K >> 5, s_cb3[0], dst0);
            } else {
                *reinterpret_cast<uint4*>(dst0 + 0) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(dst0 + 8) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(dst0 + 16) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(dst0 + 24) = make_uint4(0, 0, 0, 0);
            }
            if constexpr (FUSED_GU) {
                __half* dst1 = &smem.tile.sw1[r_loc * LDW + h * 32];
                if (n0 + r_loc < N) {
                    const int32_t off = s_code_off[1][r_loc];
                    if (s_row_nbits[1][r_loc] == 4) unpack_4bit_32(st.codes + off + (k0 >> 3) + h * 4, s_cb4[1], dst1);
                    else unpack_3bit_32(st.codes + off, (k0 >> 5) + h, K >> 5, s_cb3[1], dst1);
                } else {
                    *reinterpret_cast<uint4*>(dst1 + 0) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(dst1 + 8) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(dst1 + 16) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(dst1 + 24) = make_uint4(0, 0, 0, 0);
                }
            }
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb0[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(fa[i], &smem.tile.sx[(wm * 32 + i * 16) * LDX + ks], LDX);
#pragma unroll
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(fb0[j], &smem.tile.sw0[(wn * 32 + j * 16) * LDW + ks], LDW);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) wmma::mma_sync(fc0[i][j], fa[i], fb0[j], fc0[i][j]);
            if constexpr (FUSED_GU) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb1[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(fb1[j], &smem.tile.sw1[(wn * 32 + j * 16) * LDW + ks], LDW);
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int j = 0; j < 2; ++j) wmma::mma_sync(fc1[i][j], fa[i], fb1[j], fc1[i][j]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            wmma::store_matrix_sync(smem.epi.sc0[warp], fc0[i][j], 16, wmma::mem_row_major);
            if constexpr (FUSED_GU) wmma::store_matrix_sync(smem.epi.sc1[warp], fc1[i][j], 16, wmma::mem_row_major);
            __syncwarp();
            const int tm = wm * 32 + i * 16, tn = wn * 32 + j * 16;
            for (int idx = lane; idx < 256; idx += 32) {
                const int m = tm + (idx >> 4), n_loc = tn + (idx & 15);
                const int n = n0 + n_loc;
                if (m < cnt && n < N) {
                    const float g = smem.epi.sc0[warp][idx] * s_row_scale[0][n_loc];
                    if constexpr (FUSED_GU) {
                        const float u = smem.epi.sc1[warp][idx] * s_row_scale[1][n_loc];
                        out_bf16[static_cast<size_t>(s_members[m]) * N + n] = f32_to_bf(glu_softcap(g, u, gate_cap, up_cap));
                    } else {
                        out_bf16[static_cast<size_t>(s_members[m]) * N + n] = f32_to_bf(g);
                    }
                }
            }
            __syncwarp();
        }
    }
}

} // namespace hi2

extern "C" __global__ void __launch_bounds__(128)
tf_ink2_hi2_moe_gu_prefill_i8_m64(
    hi2::Hi2Stack st, const int8_t* __restrict__ x_rot_i8, const float* __restrict__ x_rot_scale,
    const int32_t* __restrict__ items, const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members, uint16_t* __restrict__ out_bf16,
    int32_t N, float gate_cap, float up_cap
) {
    hi2::moe_prefill_i8_m64_impl<true>(st, x_rot_i8, x_rot_scale, items, item_count, members, out_bf16, N, gate_cap, up_cap);
}

extern "C" __global__ void __launch_bounds__(128)
tf_ink2_hi2_moe_down_prefill_i8_m64(
    hi2::Hi2Stack st, const int8_t* __restrict__ x_rot_i8, const float* __restrict__ x_rot_scale,
    const int32_t* __restrict__ items, const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members, uint16_t* __restrict__ out_bf16,
    int32_t N
) {
    hi2::moe_prefill_i8_m64_impl<false>(st, x_rot_i8, x_rot_scale, items, item_count, members, out_bf16, N, 0.0f, 0.0f);
}

extern "C" __global__ void __launch_bounds__(128)
tf_ink2_hi2_moe_gu_prefill_f16_m64(
    hi2::Hi2Stack st, const __half* __restrict__ x_rot_f16,
    const int32_t* __restrict__ items, const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members, uint16_t* __restrict__ out_bf16,
    int32_t N, float gate_cap, float up_cap
) {
    hi2::moe_prefill_f16_m64_impl<true>(st, x_rot_f16, items, item_count, members, out_bf16, N, gate_cap, up_cap);
}

extern "C" __global__ void __launch_bounds__(128)
tf_ink2_hi2_moe_down_prefill_f16_m64(
    hi2::Hi2Stack st, const __half* __restrict__ x_rot_f16,
    const int32_t* __restrict__ items, const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members, uint16_t* __restrict__ out_bf16,
    int32_t N
) {
    hi2::moe_prefill_f16_m64_impl<false>(st, x_rot_f16, items, item_count, members, out_bf16, N, 0.0f, 0.0f);
}

extern "C" __global__ void __launch_bounds__(256)
tf_ink2_hi2_moe_gu_prefill_i8(
    hi2::Hi2Stack st, const int8_t* __restrict__ x_rot_i8, const float* __restrict__ x_rot_scale,
    const int32_t* __restrict__ items, const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members, uint16_t* __restrict__ out_bf16,
    int32_t N, float gate_cap, float up_cap
) {
    hi2::moe_prefill_i8_impl<true>(st, x_rot_i8, x_rot_scale, items, item_count, members, out_bf16, N, gate_cap, up_cap);
}

extern "C" __global__ void __launch_bounds__(256)
tf_ink2_hi2_moe_down_prefill_i8(
    hi2::Hi2Stack st, const int8_t* __restrict__ x_rot_i8, const float* __restrict__ x_rot_scale,
    const int32_t* __restrict__ items, const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members, uint16_t* __restrict__ out_bf16,
    int32_t N
) {
    hi2::moe_prefill_i8_impl<false>(st, x_rot_i8, x_rot_scale, items, item_count, members, out_bf16, N, 0.0f, 0.0f);
}

extern "C" __global__ void __launch_bounds__(128)
tf_ink2_hi2_moe_gu_prefill_f16(
    hi2::Hi2Stack st, const __half* __restrict__ x_rot_f16,
    const int32_t* __restrict__ items, const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members, uint16_t* __restrict__ out_bf16,
    int32_t N, float gate_cap, float up_cap
) {
    hi2::moe_prefill_f16_impl<true>(st, x_rot_f16, items, item_count, members, out_bf16, N, gate_cap, up_cap);
}

extern "C" __global__ void __launch_bounds__(128)
tf_ink2_hi2_moe_down_prefill_f16(
    hi2::Hi2Stack st, const __half* __restrict__ x_rot_f16,
    const int32_t* __restrict__ items, const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members, uint16_t* __restrict__ out_bf16,
    int32_t N
) {
    hi2::moe_prefill_f16_impl<false>(st, x_rot_f16, items, item_count, members, out_bf16, N, 0.0f, 0.0f);
}

// ============================================================================
// 5. MoE Weighted Combine (ascending expert ID order, matching modelopt.cu)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256)
tf_ink2_hi2_moe_combine(
    const int32_t* __restrict__ pick,
    const float* __restrict__ wts,
    const uint16_t* __restrict__ down_bf16,
    uint16_t* __restrict__ out_bf16,
    int32_t rows, int32_t hidden, int32_t topk, int32_t experts
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total_elems = static_cast<size_t>(rows) * hidden;
    if (i >= total_elems) return;

    const int32_t r = static_cast<int32_t>(i / hidden);
    const int32_t h = static_cast<int32_t>(i - static_cast<size_t>(r) * hidden);
    float total = 0.0f;
    uint32_t seen = 0u;
    for (int n = 0; n < topk; ++n) {
        int best = -1;
        int32_t best_id = 0;
        for (int s = 0; s < topk; ++s) {
            if (seen & (1u << s)) continue;
            const int32_t e = __ldg(pick + static_cast<size_t>(r) * topk + s);
            if (e < 0 || e >= experts) continue;
            if (best < 0 || e < best_id) {
                best = s;
                best_id = e;
            }
        }
        if (best < 0) break;
        seen |= (1u << best);
        const size_t pair = static_cast<size_t>(r) * topk + best;
        const float term = __fmul_rn(__ldg(wts + pair), hi2::bf_to_f32(__ldg(down_bf16 + pair * hidden + h)));
        total = __fadd_rn(total, term);
    }
    out_bf16[i] = hi2::f32_to_bf(total);
}

// Fused MoE combine + short causal conv (mode 2, static taps) directly into next[rows, hidden].
extern "C" __global__ void __launch_bounds__(128)
tf_ink2_hi2_moe_combine_conv(
    const int32_t* __restrict__ pick,
    const float* __restrict__ wts,
    const uint16_t* __restrict__ down_bf16,
    float* __restrict__ state,
    const uint16_t* __restrict__ conv_w,
    const float* __restrict__ resid,
    uint16_t* __restrict__ out_bf16,
    float* __restrict__ hist,
    int32_t rows, int32_t hidden, int32_t topk, int32_t experts
) {
    const int32_t c = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= hidden) return;

    float h0 = state[static_cast<size_t>(0) * hidden + c];
    float h1 = state[static_cast<size_t>(1) * hidden + c];
    float h2 = state[static_cast<size_t>(2) * hidden + c];

    const uint16_t* w = conv_w + static_cast<size_t>(c) * 4;
    const float w0 = hi2::bf_to_f32(__ldg(w + 0));
    const float w1 = hi2::bf_to_f32(__ldg(w + 1));
    const float w2 = hi2::bf_to_f32(__ldg(w + 2));
    const float w3 = hi2::bf_to_f32(__ldg(w + 3));

    for (int32_t r = 0; r < rows; ++r) {
        float total = 0.0f;
        uint32_t seen = 0u;
        for (int n = 0; n < topk; ++n) {
            int best = -1;
            int32_t best_id = 0;
            for (int s = 0; s < topk; ++s) {
                if (seen & (1u << s)) continue;
                const int32_t e = __ldg(pick + static_cast<size_t>(r) * topk + s);
                if (e < 0 || e >= experts) continue;
                if (best < 0 || e < best_id) {
                    best = s;
                    best_id = e;
                }
            }
            if (best < 0) break;
            seen |= (1u << best);
            const size_t pair = static_cast<size_t>(r) * topk + best;
            const float term = __fmul_rn(__ldg(wts + pair), hi2::bf_to_f32(__ldg(down_bf16 + pair * hidden + c)));
            total = __fadd_rn(total, term);
        }
        const float x = hi2::bf_to_f32(hi2::f32_to_bf(total));
        const size_t at = static_cast<size_t>(r) * hidden + c;
        if (hist) hist[at] = x;
        float y = w0 * h0 + w1 * h1;
        y += w2 * h2;
        y += w3 * x;
        y = (y + x) / 2.2360679774997896f;
        out_bf16[at] = hi2::f32_to_bf(resid[at] + hi2::bf_to_f32(hi2::f32_to_bf(y)));
        h0 = h1;
        h1 = h2;
        h2 = x;
    }
    state[static_cast<size_t>(0) * hidden + c] = h0;
    state[static_cast<size_t>(1) * hidden + c] = h1;
    state[static_cast<size_t>(2) * hidden + c] = h2;
}

// ============================================================================
// 6. Dense BF16 -> INT8 Quantization (used for both weights and activations)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256)
tf_ink2_hi2_quantize_bf16_to_i8(
    const uint16_t* __restrict__ src_bf16,
    int8_t* __restrict__ dst_i8,
    float* __restrict__ scale_f32,
    int32_t rows, int32_t cols
) {
    using namespace hi2;
    __shared__ float s_warp[32];
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const uint16_t* row_in = src_bf16 + static_cast<size_t>(r) * cols;
    int8_t* row_out = dst_i8 + static_cast<size_t>(r) * cols;

    float amax = 0.0f;
    if ((cols & 7) == 0) {
        for (int c8 = tid * 8; c8 < cols; c8 += blockDim.x * 8) {
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(row_in + c8));
            const uint32_t us[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                amax = fmaxf(amax, fabsf(bf_to_f32(static_cast<uint16_t>(us[k] & 0xffffu))));
                amax = fmaxf(amax, fabsf(bf_to_f32(static_cast<uint16_t>(us[k] >> 16))));
            }
        }
    } else {
        for (int c = tid; c < cols; c += blockDim.x) {
            amax = fmaxf(amax, fabsf(bf_to_f32(__ldg(row_in + c))));
        }
    }
    amax = block_reduce_max(amax, s_warp);
    const float scale = (amax > 1e-30f) ? (amax / 127.0f) : 1.0f;
    const float inv_scale = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
    if (tid == 0) scale_f32[r] = scale;

    if ((cols & 7) == 0) {
        for (int c8 = tid * 8; c8 < cols; c8 += blockDim.x * 8) {
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(row_in + c8));
            const uint32_t us[4] = {v.x, v.y, v.z, v.w};
            uint32_t p0 = pack4_i8(
                quant_sym_i8(bf_to_f32(static_cast<uint16_t>(us[0] & 0xffffu)), inv_scale),
                quant_sym_i8(bf_to_f32(static_cast<uint16_t>(us[0] >> 16)), inv_scale),
                quant_sym_i8(bf_to_f32(static_cast<uint16_t>(us[1] & 0xffffu)), inv_scale),
                quant_sym_i8(bf_to_f32(static_cast<uint16_t>(us[1] >> 16)), inv_scale)
            );
            uint32_t p1 = pack4_i8(
                quant_sym_i8(bf_to_f32(static_cast<uint16_t>(us[2] & 0xffffu)), inv_scale),
                quant_sym_i8(bf_to_f32(static_cast<uint16_t>(us[2] >> 16)), inv_scale),
                quant_sym_i8(bf_to_f32(static_cast<uint16_t>(us[3] & 0xffffu)), inv_scale),
                quant_sym_i8(bf_to_f32(static_cast<uint16_t>(us[3] >> 16)), inv_scale)
            );
            *reinterpret_cast<uint2*>(row_out + c8) = make_uint2(p0, p1);
        }
    } else {
        for (int c = tid; c < cols; c += blockDim.x) {
            row_out[c] = quant_sym_i8(bf_to_f32(__ldg(row_in + c)), inv_scale);
        }
    }
}

// ============================================================================
// 7. Dense GEMV Decode (rows <= 4): IDP.4A (INT8) & __hfma2 (FP16)
// ============================================================================
namespace hi2 {

__device__ __forceinline__ void store_dense_elem(void* out, size_t idx, float val, int out_bf16, int sigmoid) {
    if (sigmoid) val = 1.0f / (1.0f + expf(-val));
    if (out_bf16) {
        static_cast<uint16_t*>(out)[idx] = f32_to_bf(val);
    } else {
        static_cast<float*>(out)[idx] = val;
    }
}

template <bool HAS_CAP>
__device__ __forceinline__ void store_dense_elem_opt(void* out, size_t idx, float val, int out_bf16, int sigmoid, float logit_cap) {
    if constexpr (HAS_CAP) {
        const float r = bf_to_f32(f32_to_bf(val));
        static_cast<float*>(out)[idx] = tanhf(r / logit_cap) * logit_cap;
    } else {
        store_dense_elem(out, idx, val, out_bf16, sigmoid);
    }
}

template <bool HAS_CAP>
__device__ __forceinline__ void dense_gemv_i8_impl(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ w_scale,
    void* __restrict__ out,
    int32_t M, int32_t N, int32_t K, int32_t out_bf16, int32_t sigmoid, float logit_cap
) {
    extern __shared__ __align__(16) int8_t sx[];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n = static_cast<int>(blockIdx.x) * 8 + warp;

    const bool cached_x = (M <= 8 && (K & 15) == 0 && M * K <= 24576);
    if (cached_x) {
        const int tot = M * K;
        for (int k16 = tid * 16; k16 < tot; k16 += 256 * 16) {
            *reinterpret_cast<int4*>(sx + k16) = __ldg(reinterpret_cast<const int4*>(x_i8 + k16));
        }
        __syncthreads();
    }
    if (n >= N) return;

    const int8_t* w_row = w_i8 + static_cast<size_t>(n) * K;
    int32_t acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    if (cached_x) {
        if (M == 1) {
            int32_t a0 = 0;
            for (int k = lane * 16; k < K; k += 32 * 16) {
                const int4 wv = __ldg(reinterpret_cast<const int4*>(w_row + k));
                const int4 xv = *reinterpret_cast<const int4*>(sx + k);
                a0 = __dp4a(xv.x, wv.x, a0);
                a0 = __dp4a(xv.y, wv.y, a0);
                a0 = __dp4a(xv.z, wv.z, a0);
                a0 = __dp4a(xv.w, wv.w, a0);
            }
            acc[0] = a0;
        } else {
            for (int k = lane * 16; k < K; k += 32 * 16) {
                const int4 wv = __ldg(reinterpret_cast<const int4*>(w_row + k));
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (m < M) {
                        const int4 xv = *reinterpret_cast<const int4*>(sx + static_cast<size_t>(m) * K + k);
                        acc[m] = __dp4a(xv.x, wv.x, acc[m]);
                        acc[m] = __dp4a(xv.y, wv.y, acc[m]);
                        acc[m] = __dp4a(xv.z, wv.z, acc[m]);
                        acc[m] = __dp4a(xv.w, wv.w, acc[m]);
                    }
                }
            }
        }
    } else if ((K & 15) == 0) {
        for (int k = lane * 16; k < K; k += 32 * 16) {
            const int4 wv = __ldg(reinterpret_cast<const int4*>(w_row + k));
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < M) {
                    const int4 xv = __ldg(reinterpret_cast<const int4*>(x_i8 + static_cast<size_t>(m) * K + k));
                    acc[m] = __dp4a(xv.x, wv.x, acc[m]);
                    acc[m] = __dp4a(xv.y, wv.y, acc[m]);
                    acc[m] = __dp4a(xv.z, wv.z, acc[m]);
                    acc[m] = __dp4a(xv.w, wv.w, acc[m]);
                }
            }
        }
    } else if ((K & 3) == 0) {
        for (int k = lane * 4; k < K; k += 32 * 4) {
            const int32_t wv = __ldg(reinterpret_cast<const int32_t*>(w_row + k));
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < M) {
                    const int32_t xv = __ldg(reinterpret_cast<const int32_t*>(x_i8 + static_cast<size_t>(m) * K + k));
                    acc[m] = __dp4a(xv, wv, acc[m]);
                }
            }
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            const int32_t wv = static_cast<int32_t>(__ldg(w_row + k));
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < M) {
                    acc[m] += static_cast<int32_t>(__ldg(x_i8 + static_cast<size_t>(m) * K + k)) * wv;
                }
            }
        }
    }

#pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < M) acc[m] = warp_reduce_sum_i32(acc[m]);
    }
    if (lane == 0) {
        const float ws = __ldg(w_scale + n);
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < M) {
                float val = static_cast<float>(acc[m]) * __ldg(x_scale + m) * ws;
                store_dense_elem_opt<HAS_CAP>(out, static_cast<size_t>(m) * N + n, val, out_bf16, sigmoid, logit_cap);
            }
        }
    }
}

template <bool HAS_CAP>
__device__ __forceinline__ void dense_gemv_i4_g64_asym_impl(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    const uint32_t* __restrict__ w_i4,
    const __half2* __restrict__ sz_f16,
    void* __restrict__ out,
    int32_t M, int32_t N, int32_t K, int32_t out_bf16, int32_t sigmoid, float logit_cap
) {
    extern __shared__ __align__(16) int8_t sx[];
    __shared__ int32_t s_xsum[8][64];
    const int tid = threadIdx.x;
    const int32_t ng = K >> 6;
    const int tot = M * K;
    for (int k16 = tid * 16; k16 < tot; k16 += 256 * 16) {
        *reinterpret_cast<int4*>(sx + k16) = __ldg(reinterpret_cast<const int4*>(x_i8 + k16));
    }
    __syncthreads();
    const int tot_mg = M * ng;
    for (int idx = tid; idx < tot_mg; idx += 256) {
        const int m = idx / ng;
        const int g = idx - m * ng;
        const int4* xp = reinterpret_cast<const int4*>(sx + static_cast<size_t>(m) * K + g * 64);
        int32_t s = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int4 v = xp[i];
            s = __dp4a(v.x, 0x01010101, s);
            s = __dp4a(v.y, 0x01010101, s);
            s = __dp4a(v.z, 0x01010101, s);
            s = __dp4a(v.w, 0x01010101, s);
        }
        s_xsum[m][g] = s;
    }
    __syncthreads();

    const int hg = tid >> 4;
    const int hl = tid & 15;
    const unsigned hmask = (hg & 1) ? 0xffff0000u : 0x0000ffffu;
    const int32_t n = static_cast<int32_t>(blockIdx.x) * 16 + hg;
    if (n >= N) return;

    const uint32_t* w_row = w_i4 + static_cast<size_t>(n) * (K >> 3);
    const __half2* sz_row = sz_f16 + static_cast<size_t>(n) * ng;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int32_t g2 = 0; g2 < ng; g2 += 2) {
        const int32_t g = g2 + (hl >> 3);
        const int32_t wi = hl & 7;
        if (g < ng) {
            const uint32_t wd = __ldg(w_row + g * 8 + wi);
            const int32_t q_lo = static_cast<int32_t>(wd & 0x0f0f0f0fu);
            const int32_t q_hi = static_cast<int32_t>((wd >> 4) & 0x0f0f0f0fu);
            const __half2 sz = __ldg(sz_row + g);
            const float sc = __low2float(sz);
            const float zp = __high2float(sz);
            const int col = g * 64 + wi * 8;
            if (M == 1) {
                const int2 xv = *reinterpret_cast<const int2*>(sx + col);
                int32_t d = __dp4a(xv.x, q_lo, 0);
                d = __dp4a(xv.y, q_hi, d);
                acc[0] += static_cast<float>(d) * sc;
                if (wi == 0) acc[0] += static_cast<float>(s_xsum[0][g]) * zp;
            } else {
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (m < M) {
                        const int2 xv = *reinterpret_cast<const int2*>(sx + static_cast<size_t>(m) * K + col);
                        int32_t d = __dp4a(xv.x, q_lo, 0);
                        d = __dp4a(xv.y, q_hi, d);
                        acc[m] += static_cast<float>(d) * sc;
                        if (wi == 0) acc[m] += static_cast<float>(s_xsum[m][g]) * zp;
                    }
                }
            }
        }
    }

#pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < M) {
            float s = acc[m];
            s += __shfl_xor_sync(hmask, s, 8);
            s += __shfl_xor_sync(hmask, s, 4);
            s += __shfl_xor_sync(hmask, s, 2);
            s += __shfl_xor_sync(hmask, s, 1);
            if (hl == 0) {
                store_dense_elem_opt<HAS_CAP>(out, static_cast<size_t>(m) * N + n, s * __ldg(x_scale + m), out_bf16, sigmoid, logit_cap);
            }
        }
    }
}

} // namespace hi2

extern "C" __global__ void __launch_bounds__(256)
tf_ink2_hi2_quantize_bf16_to_i4_g128(
    const uint16_t* __restrict__ w_bf16,
    uint8_t* __restrict__ w_i4,
    __half* __restrict__ w_scale,
    int32_t N, int32_t K
) {
    using namespace hi2;
    const int32_t n = static_cast<int32_t>(blockIdx.x);
    if (n >= N) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int32_t ng = K >> 7;
    const uint16_t* row_in = w_bf16 + static_cast<size_t>(n) * K;
    uint8_t* row_out = w_i4 + static_cast<size_t>(n) * (K >> 1);
    for (int32_t g = warp; g < ng; g += 8) {
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(row_in + g * 128 + lane * 4));
        const float xf[4] = {
            bf_to_f32(static_cast<uint16_t>(v.x & 0xffffu)),
            bf_to_f32(static_cast<uint16_t>(v.x >> 16)),
            bf_to_f32(static_cast<uint16_t>(v.y & 0xffffu)),
            bf_to_f32(static_cast<uint16_t>(v.y >> 16)),
        };
        float am = fmaxf(fmaxf(fabsf(xf[0]), fabsf(xf[1])), fmaxf(fabsf(xf[2]), fabsf(xf[3])));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        const float sc = (am > 1e-30f) ? (am / 7.0f) : 1.0f;
        const float inv = (am > 1e-30f) ? (7.0f / am) : 0.0f;
        if (lane == 0) w_scale[static_cast<size_t>(n) * ng + g] = __float2half_rn(sc);
        auto q4 = [&](float x) -> uint32_t {
            int q = __float2int_rn(x * inv);
            if (q > 7) q = 7;
            if (q < -7) q = -7;
            return static_cast<uint32_t>(q + 8);
        };
        const uint32_t p0 = q4(xf[0]) | (q4(xf[1]) << 4);
        const uint32_t p1 = q4(xf[2]) | (q4(xf[3]) << 4);
        reinterpret_cast<uint16_t*>(row_out + g * 64)[lane] = static_cast<uint16_t>(p0 | (p1 << 8));
    }
}

extern "C" __global__ void __launch_bounds__(256)
tf_ink2_hi2_dense_gemv_i4_g128(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    const uint8_t* __restrict__ w_i4,
    const __half* __restrict__ w_scale,
    float* __restrict__ out,
    int32_t M, int32_t N, int32_t K
) {
    using namespace hi2;
    extern __shared__ __align__(16) int8_t sx[];
    const int tid = threadIdx.x;
    const int hg = tid >> 4;
    const int hl = tid & 15;
    const unsigned hmask = (hg & 1) ? 0xffff0000u : 0x0000ffffu;
    const int32_t n = static_cast<int32_t>(blockIdx.x) * 16 + hg;
    const bool cached_x = (M <= 4 && (K & 15) == 0 && M * K <= 24576);
    if (cached_x) {
        const int tot = M * K;
        for (int k16 = tid * 16; k16 < tot; k16 += 256 * 16) {
            *reinterpret_cast<int4*>(sx + k16) = __ldg(reinterpret_cast<const int4*>(x_i8 + k16));
        }
        __syncthreads();
    }
    if (n >= N) return;

    const int32_t ng = K >> 7;
    const uint8_t* w_row = w_i4 + static_cast<size_t>(n) * (K >> 1);
    const __half* ws_row = w_scale + static_cast<size_t>(n) * ng;
    constexpr uint32_t kA0 = 0xfbfaf9f8u; // -8, -7, -6, -5
    constexpr uint32_t kA1 = 0xfffefdfcu; // -4, -3, -2, -1
    constexpr uint32_t kB0 = 0x03020100u; //  0,  1,  2,  3
    constexpr uint32_t kB1 = 0x07060504u; //  4,  5,  6,  7

    float acc_f[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int32_t g = 0; g < ng; ++g) {
        const uint32_t wd = __ldg(reinterpret_cast<const uint32_t*>(w_row + g * 64) + hl);
        const uint32_t p_lo = decode4_4bit_prmt(wd, kA0, kA1, kB0, kB1);
        const uint32_t p_hi = decode4_4bit_prmt(wd >> 16, kA0, kA1, kB0, kB1);
        const float gs = __half2float(__ldg(ws_row + g));
        const int col = g * 128 + hl * 8;
        if (cached_x) {
            if (M == 1) {
                const int2 xv = *reinterpret_cast<const int2*>(sx + col);
                int32_t gacc = __dp4a(xv.x, static_cast<int32_t>(p_lo), 0);
                gacc = __dp4a(xv.y, static_cast<int32_t>(p_hi), gacc);
                acc_f[0] += static_cast<float>(gacc) * gs;
            } else {
                for (int m = 0; m < M; ++m) {
                    const int2 xv = *reinterpret_cast<const int2*>(sx + static_cast<size_t>(m) * K + col);
                    int32_t gacc = __dp4a(xv.x, static_cast<int32_t>(p_lo), 0);
                    gacc = __dp4a(xv.y, static_cast<int32_t>(p_hi), gacc);
                    acc_f[m] += static_cast<float>(gacc) * gs;
                }
            }
        } else {
            for (int m = 0; m < M; ++m) {
                const int2 xv = __ldg(reinterpret_cast<const int2*>(x_i8 + static_cast<size_t>(m) * K + col));
                int32_t gacc = __dp4a(xv.x, static_cast<int32_t>(p_lo), 0);
                gacc = __dp4a(xv.y, static_cast<int32_t>(p_hi), gacc);
                acc_f[m] += static_cast<float>(gacc) * gs;
            }
        }
    }
    for (int m = 0; m < M; ++m) {
        float s = acc_f[m];
        s += __shfl_xor_sync(hmask, s, 8);
        s += __shfl_xor_sync(hmask, s, 4);
        s += __shfl_xor_sync(hmask, s, 2);
        s += __shfl_xor_sync(hmask, s, 1);
        if (hl == 0) out[static_cast<size_t>(m) * N + n] = s * __ldg(x_scale + m);
    }
}

extern "C" __global__ void __launch_bounds__(256)
tf_ink2_hi2_dense_gemv_i8(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ w_scale,
    void* __restrict__ out,
    int32_t M, int32_t N, int32_t K, int32_t out_bf16, int32_t sigmoid
) {
    hi2::dense_gemv_i8_impl<false>(x_i8, x_scale, w_i8, w_scale, out, M, N, K, out_bf16, sigmoid, 0.0f);
}

extern "C" __global__ void __launch_bounds__(256)
tf_ink2_hi2_dense_gemv_i8_cap(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ w_scale,
    void* __restrict__ out,
    int32_t M, int32_t N, int32_t K, float logit_cap
) {
    hi2::dense_gemv_i8_impl<true>(x_i8, x_scale, w_i8, w_scale, out, M, N, K, 0, 0, logit_cap);
}

namespace hi2 {
struct MultiDenseArgs {
    const int8_t* w[5];
    const float* w_scale[5];
    uint16_t* out[5];
    int32_t N[5];
    int32_t cum_blocks[6];
    int32_t x_row[5];
    int32_t n_mats;
    int32_t K;
    int32_t rows;
};
} // namespace hi2

extern "C" __global__ void __launch_bounds__(256)
tf_ink2_hi2_dense_gemv_i8_multi(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    hi2::MultiDenseArgs args
) {
    using namespace hi2;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int blk = static_cast<int>(blockIdx.x);
    extern __shared__ __align__(16) int8_t sx[];
    __shared__ struct {
        const int8_t* w;
        const float* w_scale;
        uint16_t* out;
        int32_t N;
        int32_t blk0;
        int32_t xr;
        int32_t valid;
    } sm;
    if (tid == 0) {
        int m_id = 0;
        while (m_id < args.n_mats && blk >= args.cum_blocks[m_id + 1]) ++m_id;
        sm.valid = (m_id < args.n_mats) ? 1 : 0;
        if (sm.valid) {
            sm.w = args.w[m_id];
            sm.w_scale = args.w_scale[m_id];
            sm.out = args.out[m_id];
            sm.N = args.N[m_id];
            sm.blk0 = args.cum_blocks[m_id];
            sm.xr = args.x_row[m_id];
        }
    }
    __syncthreads();
    if (!sm.valid) return;

    const int K = args.K;
    const int M = args.rows;
    const int xr = sm.xr;
    const int8_t* xr_i8 = x_i8 + static_cast<size_t>(xr) * K;
    const int tot = M * K;
    for (int k16 = tid * 16; k16 < tot; k16 += 256 * 16) {
        *reinterpret_cast<int4*>(sx + k16) = __ldg(reinterpret_cast<const int4*>(xr_i8 + k16));
    }
    __syncthreads();

    const int n = (blk - sm.blk0) * 8 + warp;
    if (n >= sm.N) return;

    const int8_t* w_row = sm.w + static_cast<size_t>(n) * K;
    if (M == 1) {
        int32_t acc = 0;
        for (int k = lane * 16; k < K; k += 32 * 16) {
            const int4 wv = __ldg(reinterpret_cast<const int4*>(w_row + k));
            const int4 xv = *reinterpret_cast<const int4*>(sx + k);
            acc = __dp4a(xv.x, wv.x, acc);
            acc = __dp4a(xv.y, wv.y, acc);
            acc = __dp4a(xv.z, wv.z, acc);
            acc = __dp4a(xv.w, wv.w, acc);
        }
        acc = warp_reduce_sum_i32(acc);
        if (lane == 0) {
            const float val = static_cast<float>(acc) * __ldg(x_scale + xr) * __ldg(sm.w_scale + n);
            sm.out[n] = f32_to_bf(val);
        }
        return;
    }

    int32_t acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int k = lane * 16; k < K; k += 32 * 16) {
        const int4 wv = __ldg(reinterpret_cast<const int4*>(w_row + k));
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < M) {
                const int4 xv = *reinterpret_cast<const int4*>(sx + static_cast<size_t>(m) * K + k);
                acc[m] = __dp4a(xv.x, wv.x, acc[m]);
                acc[m] = __dp4a(xv.y, wv.y, acc[m]);
                acc[m] = __dp4a(xv.z, wv.z, acc[m]);
                acc[m] = __dp4a(xv.w, wv.w, acc[m]);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < M) acc[m] = warp_reduce_sum_i32(acc[m]);
    }
    if (lane == 0) {
        const float ws = __ldg(sm.w_scale + n);
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < M) {
                const float val = static_cast<float>(acc[m]) * __ldg(x_scale + xr + m) * ws;
                sm.out[static_cast<size_t>(m) * sm.N + n] = f32_to_bf(val);
            }
        }
    }
}

// ============================================================================
// 7b. Asymmetric g64 Interleaved-Nibble INT4 Dense Quantization & GEMV (M<=8)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256)
tf_ink2_hi2_quantize_bf16_to_i4_g64_asym(
    const uint16_t* __restrict__ w_bf16,
    uint32_t* __restrict__ w_i4,
    __half2* __restrict__ sz_f16,
    int32_t N, int32_t K
) {
    using namespace hi2;
    const int32_t n = static_cast<int32_t>(blockIdx.x);
    if (n >= N) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t ng = K >> 6;
    const uint16_t* row_in = w_bf16 + static_cast<size_t>(n) * K;
    uint32_t* row_out = w_i4 + static_cast<size_t>(n) * (K >> 3);
    __half2* row_sz = sz_f16 + static_cast<size_t>(n) * ng;
    __shared__ uint8_t s_q[8][64];

    for (int32_t g = warp; g < ng; g += 8) {
        const uint32_t v = __ldg(reinterpret_cast<const uint32_t*>(row_in + g * 64 + lane * 2));
        const float f0 = bf_to_f32(static_cast<uint16_t>(v & 0xffffu));
        const float f1 = bf_to_f32(static_cast<uint16_t>(v >> 16));
        float wmin = fminf(f0, f1);
        float wmax = fmaxf(f0, f1);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            wmin = fminf(wmin, __shfl_xor_sync(0xffffffffu, wmin, o));
            wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, o));
        }
        const float span = wmax - wmin;
        const __half2 sz = __floats2half2_rn((span > 1e-30f) ? (span / 15.0f) : 0.0f, wmin);
        if (lane == 0) row_sz[g] = sz;
        const float q_scale = __low2float(sz);
        const float q_zero = __high2float(sz);
        const float inv = (q_scale > 1e-30f) ? (1.0f / q_scale) : 0.0f;
        auto q4 = [&](float x) -> uint8_t {
            int q = __float2int_rn((x - q_zero) * inv);
            if (q < 0) q = 0;
            if (q > 15) q = 15;
            return static_cast<uint8_t>(q);
        };
        s_q[warp][lane * 2 + 0] = q4(f0);
        s_q[warp][lane * 2 + 1] = q4(f1);
        __syncwarp();
        if (lane < 8) {
            const int b = lane * 8;
            const uint32_t b0 = static_cast<uint32_t>(s_q[warp][b + 0]) | (static_cast<uint32_t>(s_q[warp][b + 4]) << 4);
            const uint32_t b1 = static_cast<uint32_t>(s_q[warp][b + 1]) | (static_cast<uint32_t>(s_q[warp][b + 5]) << 4);
            const uint32_t b2 = static_cast<uint32_t>(s_q[warp][b + 2]) | (static_cast<uint32_t>(s_q[warp][b + 6]) << 4);
            const uint32_t b3 = static_cast<uint32_t>(s_q[warp][b + 3]) | (static_cast<uint32_t>(s_q[warp][b + 7]) << 4);
            row_out[g * 8 + lane] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        __syncwarp();
    }
}

extern "C" __global__ void __launch_bounds__(256)
tf_ink2_hi2_dense_gemv_i4_g64_asym(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    const uint32_t* __restrict__ w_i4,
    const __half2* __restrict__ sz_f16,
    void* __restrict__ out,
    int32_t M, int32_t N, int32_t K, int32_t out_bf16, int32_t sigmoid
) {
    hi2::dense_gemv_i4_g64_asym_impl<false>(x_i8, x_scale, w_i4, sz_f16, out, M, N, K, out_bf16, sigmoid, 0.0f);
}

extern "C" __global__ void __launch_bounds__(256)
tf_ink2_hi2_dense_gemv_i4_g64_asym_cap(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    const uint32_t* __restrict__ w_i4,
    const __half2* __restrict__ sz_f16,
    void* __restrict__ out,
    int32_t M, int32_t N, int32_t K, float logit_cap
) {
    hi2::dense_gemv_i4_g64_asym_impl<true>(x_i8, x_scale, w_i4, sz_f16, out, M, N, K, 0, 0, logit_cap);
}

extern "C" __global__ void __launch_bounds__(256)
tf_ink2_hi2_dense_gemv_i4_g64_asym_multi(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    hi2::MultiDenseArgs args
) {
    using namespace hi2;
    const int tid = threadIdx.x;
    const int blk = static_cast<int>(blockIdx.x);
    extern __shared__ __align__(16) int8_t sx[];
    __shared__ int32_t s_xsum[8][64];
    __shared__ struct {
        const uint32_t* w;
        const __half2* sz;
        uint16_t* out;
        int32_t N;
        int32_t blk0;
        int32_t xr;
        int32_t valid;
    } sm;
    if (tid == 0) {
        int m_id = 0;
        while (m_id < args.n_mats && blk >= args.cum_blocks[m_id + 1]) ++m_id;
        sm.valid = (m_id < args.n_mats) ? 1 : 0;
        if (sm.valid) {
            sm.w = reinterpret_cast<const uint32_t*>(args.w[m_id]);
            sm.sz = reinterpret_cast<const __half2*>(args.w_scale[m_id]);
            sm.out = args.out[m_id];
            sm.N = args.N[m_id];
            sm.blk0 = args.cum_blocks[m_id];
            sm.xr = args.x_row[m_id];
        }
    }
    __syncthreads();
    if (!sm.valid) return;

    const int K = args.K;
    const int M = args.rows;
    const int xr = sm.xr;
    const int32_t ng = K >> 6;
    const int8_t* xr_i8 = x_i8 + static_cast<size_t>(xr) * K;
    const int tot = M * K;
    for (int k16 = tid * 16; k16 < tot; k16 += 256 * 16) {
        *reinterpret_cast<int4*>(sx + k16) = __ldg(reinterpret_cast<const int4*>(xr_i8 + k16));
    }
    __syncthreads();
    const int tot_mg = M * ng;
    for (int idx = tid; idx < tot_mg; idx += 256) {
        const int m = idx / ng;
        const int g = idx - m * ng;
        const int4* xp = reinterpret_cast<const int4*>(sx + static_cast<size_t>(m) * K + g * 64);
        int32_t s = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int4 v = xp[i];
            s = __dp4a(v.x, 0x01010101, s);
            s = __dp4a(v.y, 0x01010101, s);
            s = __dp4a(v.z, 0x01010101, s);
            s = __dp4a(v.w, 0x01010101, s);
        }
        s_xsum[m][g] = s;
    }
    __syncthreads();

    const int hg = tid >> 4;
    const int hl = tid & 15;
    const unsigned hmask = (hg & 1) ? 0xffff0000u : 0x0000ffffu;
    const int32_t n = (blk - sm.blk0) * 16 + hg;
    if (n >= sm.N) return;

    const uint32_t* w_row = sm.w + static_cast<size_t>(n) * (K >> 3);
    const __half2* sz_row = sm.sz + static_cast<size_t>(n) * ng;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int32_t g2 = 0; g2 < ng; g2 += 2) {
        const int32_t g = g2 + (hl >> 3);
        const int32_t wi = hl & 7;
        if (g < ng) {
            const uint32_t wd = __ldg(w_row + g * 8 + wi);
            const int32_t q_lo = static_cast<int32_t>(wd & 0x0f0f0f0fu);
            const int32_t q_hi = static_cast<int32_t>((wd >> 4) & 0x0f0f0f0fu);
            const __half2 sz = __ldg(sz_row + g);
            const float sc = __low2float(sz);
            const float zp = __high2float(sz);
            const int col = g * 64 + wi * 8;
            if (M == 1) {
                const int2 xv = *reinterpret_cast<const int2*>(sx + col);
                int32_t d = __dp4a(xv.x, q_lo, 0);
                d = __dp4a(xv.y, q_hi, d);
                acc[0] += static_cast<float>(d) * sc;
                if (wi == 0) acc[0] += static_cast<float>(s_xsum[0][g]) * zp;
            } else {
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (m < M) {
                        const int2 xv = *reinterpret_cast<const int2*>(sx + static_cast<size_t>(m) * K + col);
                        int32_t d = __dp4a(xv.x, q_lo, 0);
                        d = __dp4a(xv.y, q_hi, d);
                        acc[m] += static_cast<float>(d) * sc;
                        if (wi == 0) acc[m] += static_cast<float>(s_xsum[m][g]) * zp;
                    }
                }
            }
        }
    }

#pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < M) {
            float s = acc[m];
            s += __shfl_xor_sync(hmask, s, 8);
            s += __shfl_xor_sync(hmask, s, 4);
            s += __shfl_xor_sync(hmask, s, 2);
            s += __shfl_xor_sync(hmask, s, 1);
            if (hl == 0) {
                sm.out[static_cast<size_t>(m) * sm.N + n] = f32_to_bf(s * __ldg(x_scale + xr + m));
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256)
tf_ink2_hi2_dense_gemv_f16(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ w_bf16,
    void* __restrict__ out,
    int32_t M, int32_t N, int32_t K, int32_t out_bf16, int32_t sigmoid
) {
    using namespace hi2;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n = static_cast<int>(blockIdx.x) * 8 + warp;
    if (n >= N) return;

    const uint16_t* w_row = w_bf16 + static_cast<size_t>(n) * K;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if ((K & 7) == 0) {
        for (int k = lane * 8; k < K; k += 32 * 8) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_row + k));
            const __half2 wh[4] = {bf2_to_h2(wv.x), bf2_to_h2(wv.y), bf2_to_h2(wv.z), bf2_to_h2(wv.w)};
            for (int m = 0; m < M; ++m) {
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(m) * K + k));
                __half2 s = __hmul2(bf2_to_h2(xv.x), wh[0]);
                s = __hfma2(bf2_to_h2(xv.y), wh[1], s);
                s = __hfma2(bf2_to_h2(xv.z), wh[2], s);
                s = __hfma2(bf2_to_h2(xv.w), wh[3], s);
                const float2 sf = __half22float2(s);
                acc[m] += sf.x + sf.y;
            }
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            const float wf = bf_to_f32(__ldg(w_row + k));
            for (int m = 0; m < M; ++m) {
                acc[m] += bf_to_f32(__ldg(x_bf16 + static_cast<size_t>(m) * K + k)) * wf;
            }
        }
    }

    for (int m = 0; m < M; ++m) acc[m] = warp_reduce_sum(acc[m]);
    if (lane == 0) {
        for (int m = 0; m < M; ++m) {
            store_dense_elem(out, static_cast<size_t>(m) * N + n, acc[m], out_bf16, sigmoid);
        }
    }
}

// High-occupancy SMEM-cached pure-FP32 BF16 router GEMV for decode/verify rows <= 8 (4 warps/CTA).
extern "C" __global__ void __launch_bounds__(128)
tf_ink2_hi2_router_bf16(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ w_bf16,
    void* __restrict__ out,
    int32_t M, int32_t N, int32_t K, int32_t out_bf16, int32_t sigmoid
) {
    using namespace hi2;
    extern __shared__ __align__(16) uint16_t sx_bf[];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tot8 = (M * K) >> 3;
    for (int idx = tid; idx < tot8; idx += 128) {
        *reinterpret_cast<uint4*>(sx_bf + idx * 8) = __ldg(reinterpret_cast<const uint4*>(x_bf16 + idx * 8));
    }
    __syncthreads();

    const int n = static_cast<int>(blockIdx.x) * 4 + warp;
    if (n >= N) return;

    const uint16_t* w_row = w_bf16 + static_cast<size_t>(n) * K;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = lane * 8; k < K; k += 32 * 8) {
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_row + k));
        const uint32_t wu[4] = {wv.x, wv.y, wv.z, wv.w};
        float wf[8];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            wf[2 * q] = bf_to_f32(static_cast<uint16_t>(wu[q] & 0xffffu));
            wf[2 * q + 1] = bf_to_f32(static_cast<uint16_t>(wu[q] >> 16));
        }
        if (M == 1) {
            const uint4 xv = *reinterpret_cast<const uint4*>(sx_bf + k);
            const uint32_t xu[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                acc[0] = __fmaf_rn(bf_to_f32(static_cast<uint16_t>(xu[q] & 0xffffu)), wf[2 * q], acc[0]);
                acc[0] = __fmaf_rn(bf_to_f32(static_cast<uint16_t>(xu[q] >> 16)), wf[2 * q + 1], acc[0]);
            }
        } else {
            for (int m = 0; m < M; ++m) {
                const uint4 xv = *reinterpret_cast<const uint4*>(sx_bf + static_cast<size_t>(m) * K + k);
                const uint32_t xu[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    acc[m] = __fmaf_rn(bf_to_f32(static_cast<uint16_t>(xu[q] & 0xffffu)), wf[2 * q], acc[m]);
                    acc[m] = __fmaf_rn(bf_to_f32(static_cast<uint16_t>(xu[q] >> 16)), wf[2 * q + 1], acc[m]);
                }
            }
        }
    }
    for (int m = 0; m < M; ++m) acc[m] = warp_reduce_sum(acc[m]);
    if (lane == 0) {
        for (int m = 0; m < M; ++m) {
            store_dense_elem(out, static_cast<size_t>(m) * N + n, acc[m], out_bf16, sigmoid);
        }
    }
}

// ============================================================================
// 8. Dense GEMM Prefill (rows >= 5): IMMA.8816 (INT8) & HMMA.884 (FP16)
// ============================================================================
namespace hi2 {

template <int BM, int BN, int WM, int WN>
__device__ __forceinline__ void dense_gemm_i8_impl(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ w_scale,
    void* __restrict__ out,
    int32_t M, int32_t N, int32_t K, int32_t out_bf16, int32_t sigmoid
) {
    constexpr int BK = 64;
    constexpr int LDX = 80;
    constexpr int LDW = 80;
    constexpr int MT = BM / (WM * 16);
    constexpr int NT = BN / (WN * 16);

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
            __align__(16) int8_t sx[BM * LDX];
            __align__(16) int8_t sw[BN * LDW];
        } tile;
        __align__(16) int32_t sc[4][256];
    } smem;

    __shared__ float s_x_sc[BM];
    __shared__ float s_w_sc[BN];
    for (int i = tid; i < BM; i += 128) s_x_sc[i] = (m0 + i < M) ? __ldg(x_scale + m0 + i) : 0.0f;
    for (int i = tid; i < BN; i += 128) s_w_sc[i] = (n0 + i < N) ? __ldg(w_scale + n0 + i) : 0.0f;
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, int32_t> fc[MT][NT];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j) wmma::fill_fragment(fc[i][j], 0);

    const bool aligned_k16 = ((K & 15) == 0);
    for (int k0 = 0; k0 < K; k0 += BK) {
        if (aligned_k16 && k0 + BK <= K) {
            for (int c = tid; c < (BM * BK) / 16; c += 128) {
                const int r = c >> 2;
                const int k16 = (c & 3) << 4;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (m0 + r < M) v = __ldg(reinterpret_cast<const uint4*>(x_i8 + static_cast<size_t>(m0 + r) * K + k0 + k16));
                *reinterpret_cast<uint4*>(&smem.tile.sx[r * LDX + k16]) = v;
            }
            for (int c = tid; c < (BN * BK) / 16; c += 128) {
                const int r = c >> 2;
                const int k16 = (c & 3) << 4;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (n0 + r < N) v = __ldg(reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(n0 + r) * K + k0 + k16));
                *reinterpret_cast<uint4*>(&smem.tile.sw[r * LDW + k16]) = v;
            }
        } else {
            for (int c = tid; c < BM * BK; c += 128) {
                const int r = c / BK, k_loc = c % BK;
                smem.tile.sx[r * LDX + k_loc] = (m0 + r < M && k0 + k_loc < K) ? __ldg(x_i8 + static_cast<size_t>(m0 + r) * K + k0 + k_loc) : 0;
            }
            for (int c = tid; c < BN * BK; c += 128) {
                const int r = c / BK, k_loc = c % BK;
                smem.tile.sw[r * LDW + k_loc] = (n0 + r < N && k0 + k_loc < K) ? __ldg(w_i8 + static_cast<size_t>(n0 + r) * K + k0 + k_loc) : 0;
            }
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major> fa[MT];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::col_major> fb[NT];
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                wmma::load_matrix_sync(fa[i], reinterpret_cast<const signed char*>(&smem.tile.sx[(wm * MT + i) * 16 * LDX + ks]), LDX);
            }
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                wmma::load_matrix_sync(fb[j], reinterpret_cast<const signed char*>(&smem.tile.sw[(wn * NT + j) * 16 * LDW + ks]), LDW);
            }
#pragma unroll
            for (int i = 0; i < MT; ++i) {
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    wmma::mma_sync(fc[i][j], fa[i], fb[j], fc[i][j]);
                }
            }
        }
        __syncthreads();
    }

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
                    store_dense_elem(out, static_cast<size_t>(gm) * N + gn, val, out_bf16, sigmoid);
                }
            }
            __syncwarp();
        }
    }
}

template <int BM, int BN, int WM, int WN>
__device__ __forceinline__ void dense_gemm_f16_impl(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ w_bf16,
    void* __restrict__ out,
    int32_t M, int32_t N, int32_t K, int32_t out_bf16, int32_t sigmoid
) {
    constexpr int BK = 64;
    constexpr int LDX = 72;
    constexpr int LDW = 72;
    constexpr int MT = BM / (WM * 16);
    constexpr int NT = BN / (WN * 16);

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
            __align__(16) __half sx[BM * LDX];
            __align__(16) __half sw[BN * LDW];
        } tile;
        __align__(16) float sc[4][256];
    } smem;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc[MT][NT];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j) wmma::fill_fragment(fc[i][j], 0.0f);

    const bool aligned_k8 = ((K & 7) == 0);
    for (int k0 = 0; k0 < K; k0 += BK) {
        if (aligned_k8 && k0 + BK <= K) {
            for (int c = tid; c < (BM * BK) / 8; c += 128) {
                const int r = c >> 3;
                const int k8 = (c & 7) << 3;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (m0 + r < M) v = __ldg(reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(m0 + r) * K + k0 + k8));
                __half2* dst = reinterpret_cast<__half2*>(&smem.tile.sx[r * LDX + k8]);
                dst[0] = bf2_to_h2(v.x); dst[1] = bf2_to_h2(v.y); dst[2] = bf2_to_h2(v.z); dst[3] = bf2_to_h2(v.w);
            }
            for (int c = tid; c < (BN * BK) / 8; c += 128) {
                const int r = c >> 3;
                const int k8 = (c & 7) << 3;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (n0 + r < N) v = __ldg(reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(n0 + r) * K + k0 + k8));
                __half2* dst = reinterpret_cast<__half2*>(&smem.tile.sw[r * LDW + k8]);
                dst[0] = bf2_to_h2(v.x); dst[1] = bf2_to_h2(v.y); dst[2] = bf2_to_h2(v.z); dst[3] = bf2_to_h2(v.w);
            }
        } else {
            for (int c = tid; c < BM * BK; c += 128) {
                const int r = c / BK, k_loc = c % BK;
                float val = (m0 + r < M && k0 + k_loc < K) ? bf_to_f32(__ldg(x_bf16 + static_cast<size_t>(m0 + r) * K + k0 + k_loc)) : 0.0f;
                smem.tile.sx[r * LDX + k_loc] = __float2half_rn(val);
            }
            for (int c = tid; c < BN * BK; c += 128) {
                const int r = c / BK, k_loc = c % BK;
                float val = (n0 + r < N && k0 + k_loc < K) ? bf_to_f32(__ldg(w_bf16 + static_cast<size_t>(n0 + r) * K + k0 + k_loc)) : 0.0f;
                smem.tile.sw[r * LDW + k_loc] = __float2half_rn(val);
            }
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa[MT];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb[NT];
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                wmma::load_matrix_sync(fa[i], &smem.tile.sx[(wm * MT + i) * 16 * LDX + ks], LDX);
            }
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                wmma::load_matrix_sync(fb[j], &smem.tile.sw[(wn * NT + j) * 16 * LDW + ks], LDW);
            }
#pragma unroll
            for (int i = 0; i < MT; ++i) {
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    wmma::mma_sync(fc[i][j], fa[i], fb[j], fc[i][j]);
                }
            }
        }
        __syncthreads();
    }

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
                    store_dense_elem(out, static_cast<size_t>(gm) * N + gn, smem.sc[warp][idx], out_bf16, sigmoid);
                }
            }
            __syncwarp();
        }
    }
}

} // namespace hi2

extern "C" __global__ void __launch_bounds__(128)
tf_ink2_hi2_dense_gemm_i8_m16(
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int8_t* __restrict__ w_i8, const float* __restrict__ w_scale,
    void* __restrict__ out, int32_t M, int32_t N, int32_t K, int32_t out_bf16, int32_t sigmoid
) {
    hi2::dense_gemm_i8_impl<16, 64, 1, 4>(x_i8, x_scale, w_i8, w_scale, out, M, N, K, out_bf16, sigmoid);
}

extern "C" __global__ void __launch_bounds__(128)
tf_ink2_hi2_dense_gemm_i8_m64(
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int8_t* __restrict__ w_i8, const float* __restrict__ w_scale,
    void* __restrict__ out, int32_t M, int32_t N, int32_t K, int32_t out_bf16, int32_t sigmoid
) {
    hi2::dense_gemm_i8_impl<64, 64, 2, 2>(x_i8, x_scale, w_i8, w_scale, out, M, N, K, out_bf16, sigmoid);
}

extern "C" __global__ void __launch_bounds__(128)
tf_ink2_hi2_dense_gemm_f16_m16(
    const uint16_t* __restrict__ x_bf16, const uint16_t* __restrict__ w_bf16,
    void* __restrict__ out, int32_t M, int32_t N, int32_t K, int32_t out_bf16, int32_t sigmoid
) {
    hi2::dense_gemm_f16_impl<16, 64, 1, 4>(x_bf16, w_bf16, out, M, N, K, out_bf16, sigmoid);
}

extern "C" __global__ void __launch_bounds__(128)
tf_ink2_hi2_dense_gemm_f16_m64(
    const uint16_t* __restrict__ x_bf16, const uint16_t* __restrict__ w_bf16,
    void* __restrict__ out, int32_t M, int32_t N, int32_t K, int32_t out_bf16, int32_t sigmoid
) {
    hi2::dense_gemm_f16_impl<64, 64, 2, 2>(x_bf16, w_bf16, out, M, N, K, out_bf16, sigmoid);
}
