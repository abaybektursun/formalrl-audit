// G8 arena staging: rn_1_8_7(alpha_k * B_k) -> bf16 words (integer RNE, double rounding for float64 products,
// NaN -> 0x7FC0; never the hardware bf16 convert) into a 64-byte-aligned CSR arena.  Deterministic.
#pragma once
#include "core.hpp"

namespace g8 {

// ---- arena staging ------------------------------------------------------------------------------------------
static inline uint16_t bf16_rn(float x) {
    u32 u;
    std::memcpy(&u, &x, 4);
    const u32 r = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;     // integer RNE; never the hw bf16 convert (DAZ)
    return (u & 0x7FFFFFFFu) > 0x7F800000u ? (uint16_t)0x7FC0 : (uint16_t)r;   // integer NaN test
}
static void stage_seg(const void* src, int mode, double alpha, i64 j0, i64 j1, uint16_t* dst) {
    if (mode == 0) {
        const float* s = (const float*)src;
        const float a = (float)alpha;                     // exact: the wrapper passes a float32 value
        for (i64 j = j0; j < j1; ++j) dst[j] = bf16_rn(s[j] * a);
    } else if (mode == 1) {
        const float* s = (const float*)src;
        for (i64 j = j0; j < j1; ++j) dst[j] = bf16_rn((float)((double)s[j] * alpha));
    } else {
        const double* s = (const double*)src;
        for (i64 j = j0; j < j1; ++j) dst[j] = bf16_rn((float)(s[j] * alpha));
    }
}
static int arena_stage(int64_t K, const void* const* srcs, const int32_t* modes, const int64_t* n, const double* alphas,
                   const int64_t* arena_off, uint16_t* arena, int nthreads) {
    if (K < 0 || (K > 0 && (!srcs || !modes || !n || !alphas || !arena_off || !arena))) return E_BADARG;
    if (K == 0) return 0;
    for (int64_t k = 0; k < K; ++k)
        if (n[k] < 0 || arena_off[k] + n[k] > arena_off[k + 1] || modes[k] < 0 || modes[k] > 2) return E_BADARG;
    const int64_t total = arena_off[K] - arena_off[0];
    int P = nthreads > 0 ? nthreads : omp_get_max_threads();
    const int64_t pcap = (total + (1 << 16) - 1) >> 16;   // >= 64K elements per thread
    if (P > pcap) P = (int)std::max<int64_t>(1, pcap);
    #pragma omp parallel num_threads(P)
    {
        const int t = omp_get_thread_num(), T = omp_get_num_threads();
        const int64_t lines = (total + 31) / 32;               // split on 64-byte lines: no shared output line
        int64_t p0 = arena_off[0] + std::min(total, (lines * t / T) * 32);
        const int64_t p1 = arena_off[0] + std::min(total, (lines * (t + 1) / T) * 32);
        int64_t k = std::upper_bound(arena_off, arena_off + K + 1, p0) - arena_off - 1;
        while (p0 < p1 && k < K) {
            const int64_t base = arena_off[k], e = std::min(p1, arena_off[k + 1]);
            const int64_t j0 = p0 - base, jv = std::min(e - base, n[k]);
            if (j0 < jv) stage_seg(srcs[k], modes[k], alphas[k], j0, jv, arena + base);
            const int64_t z0 = std::max(j0, n[k]);
            if (base + z0 < e) std::memset(arena + base + z0, 0, sizeof(uint16_t) * (size_t)(e - base - z0));
            p0 = e;
            ++k;
        }
    }
    return 0;
}
}  // namespace g8
