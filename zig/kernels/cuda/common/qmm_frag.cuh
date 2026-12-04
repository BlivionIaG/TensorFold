// Shared device primitives: cp.async, ldmatrix (x2, x4, x4 .trans), bf16 mma, int4 and e2m1 pair decoding, swizzle.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include "fp_pairs.cuh"
#include "cp_async.cuh"

namespace qmm_frag {

namespace detail {

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
__device__ __forceinline__ int lane_id() {
    int l;
    asm("mov.u32 %0, %laneid;" : "=r"(l));
    return l;
}

__device__ __forceinline__ void unpack_bf16x2(uint32_t v, float& lo, float& hi) {
    lo = __uint_as_float((v & 0xFFFFu) << 16);
    hi = __uint_as_float(v & 0xFFFF0000u);
}

__device__ __forceinline__ void unpack_f16x2(uint32_t v, float& lo, float& hi) {
    const __half2 h = *reinterpret_cast<const __half2*>(&v);
    const float2 f = __half22float2(h);
    lo = f.x;
    hi = f.y;
}

template <bool IS_F16>
__device__ __forceinline__ void mma_m16n8k16_emul(
    float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    const int lane = lane_id();
    const int g = lane >> 2;
    const int t = lane & 3;
    const int a_base = g << 2;
    const int b_col0 = t << 3;
    const int b_col1 = b_col0 + 4;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int alane = a_base + u;
        const uint32_t ra0 = __shfl_sync(0xffffffffu, a0, alane);
        const uint32_t ra1 = __shfl_sync(0xffffffffu, a1, alane);
        const uint32_t ra2 = __shfl_sync(0xffffffffu, a2, alane);
        const uint32_t ra3 = __shfl_sync(0xffffffffu, a3, alane);

        const uint32_t rb0_0 = __shfl_sync(0xffffffffu, b0, b_col0 + u);
        const uint32_t rb1_0 = __shfl_sync(0xffffffffu, b1, b_col0 + u);
        const uint32_t rb0_1 = __shfl_sync(0xffffffffu, b0, b_col1 + u);
        const uint32_t rb1_1 = __shfl_sync(0xffffffffu, b1, b_col1 + u);

        float a0_lo, a0_hi, a1_lo, a1_hi, a2_lo, a2_hi, a3_lo, a3_hi;
        float b00_lo, b00_hi, b10_lo, b10_hi, b01_lo, b01_hi, b11_lo, b11_hi;
        if constexpr (IS_F16) {
            unpack_f16x2(ra0, a0_lo, a0_hi);
            unpack_f16x2(ra1, a1_lo, a1_hi);
            unpack_f16x2(ra2, a2_lo, a2_hi);
            unpack_f16x2(ra3, a3_lo, a3_hi);
            unpack_f16x2(rb0_0, b00_lo, b00_hi);
            unpack_f16x2(rb1_0, b10_lo, b10_hi);
            unpack_f16x2(rb0_1, b01_lo, b01_hi);
            unpack_f16x2(rb1_1, b11_lo, b11_hi);
        } else {
            unpack_bf16x2(ra0, a0_lo, a0_hi);
            unpack_bf16x2(ra1, a1_lo, a1_hi);
            unpack_bf16x2(ra2, a2_lo, a2_hi);
            unpack_bf16x2(ra3, a3_lo, a3_hi);
            unpack_bf16x2(rb0_0, b00_lo, b00_hi);
            unpack_bf16x2(rb1_0, b10_lo, b10_hi);
            unpack_bf16x2(rb0_1, b01_lo, b01_hi);
            unpack_bf16x2(rb1_1, b11_lo, b11_hi);
        }
        d[0] += a0_lo * b00_lo + a0_hi * b00_hi + a2_lo * b10_lo + a2_hi * b10_hi;
        d[1] += a0_lo * b01_lo + a0_hi * b01_hi + a2_lo * b11_lo + a2_hi * b11_hi;
        d[2] += a1_lo * b00_lo + a1_hi * b00_hi + a3_lo * b10_lo + a3_hi * b10_hi;
        d[3] += a1_lo * b01_lo + a1_hi * b01_hi + a3_lo * b11_lo + a3_hi * b11_hi;
    }
}
#endif

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 750
__device__ __forceinline__ uint32_t ld_shared_u32(unsigned a) {
    uint32_t v;
    asm("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(a));
    return v;
}

__device__ __forceinline__ uint16_t ld_shared_u16(unsigned a) {
    uint16_t v;
    asm("ld.shared.u16 %0, [%1];\n" : "=h"(v) : "r"(a));
    return v;
}

template <int N>
__device__ __forceinline__ void ldmatrix_n(uint32_t* r, unsigned a) {
    const int lane = lane_id();
    const unsigned g = static_cast<unsigned>(lane >> 2);
    const unsigned t = static_cast<unsigned>(lane & 3);
#pragma unroll
    for (int m = 0; m < N; ++m) {
        const unsigned base = __shfl_sync(0xffffffffu, a, 8 * m + static_cast<int>(g));
        r[m] = ld_shared_u32(base + 4u * t);
    }
}

__device__ __forceinline__ void ldmatrix4t_emul(uint32_t* r, unsigned a) {
    const int lane = lane_id();
    const unsigned g = static_cast<unsigned>(lane >> 2);
    const unsigned t = static_cast<unsigned>(lane & 3);
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const unsigned a0 = __shfl_sync(0xffffffffu, a, 8 * m + 2 * static_cast<int>(t));
        const unsigned a1 = __shfl_sync(0xffffffffu, a, 8 * m + 2 * static_cast<int>(t) + 1);
        const uint32_t lo = ld_shared_u16(a0 + 2u * g);
        const uint32_t hi = ld_shared_u16(a1 + 2u * g);
        r[m] = lo | (hi << 16);
    }
}
#endif

__device__ __forceinline__ uint32_t sub_128_bf16x2(uint32_t t) {
    uint32_t r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm("sub.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(t), "r"(0x43004300u));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(t), "r"(0x3F803F80u), "r"(0xC300C300u));
#else
    const float lo = __uint_as_float((t & 0xFFFFu) << 16) - 128.0f;
    const float hi = __uint_as_float(t & 0xFFFF0000u) - 128.0f;
    r = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(lo))) |
        (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(hi))) << 16);
#endif
    return r;
}

}  // namespace detail

template <int GS, int BM, int BN, int WM, int WN, int STAGES>
struct LaneTile {
    static constexpr int THREADS = WM * WN * 32;
    static constexpr int MT = BM / WM / 16;               // m16 tiles a warp
    static constexpr int NT = BN / WN / 8;                // n8 tiles a warp
    static constexpr int ROW = GS * 2;                    // bytes of one input row a group
    static constexpr int CHUNKS = ROW / 16;
    static constexpr int X = BM * ROW;                    // stage bytes: inputs,
    static constexpr int W = BN * GS / 2;                 // weights,
    static constexpr int S = BN * 2;                      // scales, biases (bf16),
    static constexpr int XS = BM * 4;                     // and input sums (fp32)
    static constexpr int STAGE = X + W + 2 * S + XS;
    static constexpr int PARTIALS = MT * NT * 4 * THREADS * 4;   // a K slice's partial, parked for the cluster sum
    static constexpr int SMEM = STAGES * STAGE > PARTIALS ? STAGES * STAGE : PARTIALS;
};

using tf_common::smem;

using tf_common::cp16;

using tf_common::cp16z;

using tf_common::cp8;

using tf_common::cp4;

using tf_common::ld_nc;

__device__ __forceinline__ void commit() { tf_common::cp_commit(); }

template <int N>
__device__ __forceinline__ void wait() { tf_common::cp_wait<N>(); }

__device__ __forceinline__ void ldmatrix4(uint32_t (&r)[4], const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem(p)));
#else
    detail::ldmatrix_n<4>(r, smem(p));
#endif
}

__device__ __forceinline__ void ldmatrix2(uint32_t (&r)[2], const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(smem(p)));
#else
    detail::ldmatrix_n<2>(r, smem(p));
#endif
}

__device__ __forceinline__ void ldmatrix4t(uint32_t (&r)[4], const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem(p)));
#else
    detail::ldmatrix4t_emul(r, smem(p));
#endif
}

__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    detail::mma_m16n8k16_emul<false>(d, a[0], a[1], a[2], a[3], b0, b1);
#endif
}

__device__ __forceinline__ void mma0(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const float z = 0.0f;
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%10, %10, %10, %10};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(z));
#else
    d[0] = d[1] = d[2] = d[3] = 0.0f;
    detail::mma_m16n8k16_emul<false>(d, a[0], a[1], a[2], a[3], b0, b1);
#endif
}

__device__ __forceinline__ uint32_t pair(uint32_t w, int s) {
    return detail::sub_128_bf16x2(((w >> s) & 0x000F000Fu) | 0x43004300u);
}

using tf_common::fp4pair;

__device__ __forceinline__ void grid_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void grid_launch() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

__device__ __forceinline__ int2 tile_of(int b, int M, int N, int BM, int BN, int group) {
    const int rows_t = (M + BM - 1) / BM, cols_t = (N + BN - 1) / BN, band = group * cols_t;
    const int first = b / band * group, in_band = b % band, height = min(group, rows_t - first);
    return make_int2((first + in_band % height) * BM, in_band / height * BN);
}

template <int CHUNKS>
__device__ __forceinline__ int swz(int r, int c) { return c ^ (r % CHUNKS); }

__device__ __forceinline__ void ldmatrix4(uint32_t* r, unsigned a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
#else
  detail::ldmatrix_n<4>(r, a);
#endif
}

__device__ __forceinline__ void ldmatrix2(uint32_t* r, unsigned a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(a));
#else
  detail::ldmatrix_n<2>(r, a);
#endif
}

__device__ __forceinline__ void ldmatrix4t(uint32_t* r, unsigned a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
#else
  detail::ldmatrix4t_emul(r, a);
#endif
}

__device__ __forceinline__ void mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    detail::mma_m16n8k16_emul<false>(d, a0, a1, a2, a3, b0, b1);
#endif
}

__device__ __forceinline__ void mma0(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const float z = 0.0f;
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%10, %10, %10, %10};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(z));
#else
    d[0] = d[1] = d[2] = d[3] = 0.0f;
    detail::mma_m16n8k16_emul<false>(d, a0, a1, a2, a3, b0, b1);
#endif
}

__device__ __forceinline__ void mma_v(float* c, const uint32_t* a, const uint32_t* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
  detail::mma_m16n8k16_emul<false>(c, a[0], a[1], a[2], a[3], b[0], b[1]);
#endif
}

__device__ __forceinline__ void mma_f16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  detail::mma_m16n8k16_emul<true>(d, a[0], a[1], a[2], a[3], b0, b1);
#endif
}

__device__ __forceinline__ void mma_f16_v(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    detail::mma_m16n8k16_emul<true>(d, a[0], a[1], a[2], a[3], b[0], b[1]);
#endif
}

__device__ __forceinline__ uint32_t pairm(uint32_t w, int s, uint32_t mask) {
    return detail::sub_128_bf16x2(((w >> s) & mask) | 0x43004300u);
}

} // namespace qmm_frag
