// C5: transposed (adjoint) fused block-E2M1 kernel  Xbar = Zbar . What, scale-before-round (THM-C2 Theorem II.3a).
// Build: g++ -O3 -march=native -fopenmp -std=c++17 -ffp-contract=off -shared -fPIC c5_fused_e2m1_adjoint.cpp -o libc5.so
//
// Storage (identical to benchmarks/c2_fused/fused_kernel.cpp): What = Sc (.) C is M x dp, dp % 16 == 0 (zero-padded):
//   codes : M * dp/2 bytes; column 2k in the LOW nibble, 2k+1 in the HIGH nibble; value = LUT[code]
//   sc16  : M * dp/16 uint16 = top 16 bits of the binary32 scale (scales are (1,8,7) numbers)
// Sample-vectorised activations (as the forward kernel): zt[j*np + i] = Zbar[i, j]  (M x np, np % 16 == 0),
//   output xbt[k*np + i] = Xbar[i, k]  (dp x np).
//
// FIXED SUMMATION ORDER (every entry point is bit-identical to it, independent of tiles and thread count):
//   for each (k, i):  acc = accumulate ? xbt[k,i] : +0
//                     for j = 0, 1, ..., M-1:  p   = rn187( fl32( zt[j,i] * scale[j, k/16] ) )   one (1,8,7) rounding
//                                              acc = fma( code[j,k], p, acc )                       product is exact
//   rn187 = round-to-nearest-even to 8 significant bits: (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000 (THM-C2 L0.1).
// Dense mode (materialised baseline, THM-C2 II.3b): same order with p = zt[j,i] (caller pre-rounds) and W[j,k].
// Tiling: (BLOCK_M samples) x (BLOCK_N output features) x (BLOCK_K reduction rows); K-tiles run in ascending order and
// carry the accumulator, threads own disjoint column tiles -> no reduction across threads, order is tile-independent.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <omp.h>

#if defined(__AVX512F__) && !defined(C5_NO_AVX512)
#include <immintrin.h>
#define C5_AVX512 1
#else
#define C5_AVX512 0
#endif

namespace {
constexpr int BLOCK_M = 64;    // samples (rows of Xbar) per tile  = 4 vectors of 16
constexpr int BLOCK_N = 64;    // output features (cols of Xbar) per tile = 4 scale blocks
constexpr int BLOCK_K = 256;   // reduction rows j of What per tile
constexpr int BB = BLOCK_N / 16;
// per-tile working set: staged decoded codes + scales, packed codes, Zbar tile, accumulator tile
constexpr size_t TILE_BYTES = size_t(BLOCK_K) * BLOCK_N * 4 + size_t(BLOCK_K) * BB * 4 + size_t(BLOCK_K) * BLOCK_N / 2 +
                              size_t(BLOCK_K) * BLOCK_M * 4 + size_t(BLOCK_N) * BLOCK_M * 4;
static_assert(TILE_BYTES <= 192 * 1024, "per-tile SRAM budget 192 KiB");
static_assert(BLOCK_M % 16 == 0 && BLOCK_N % 16 == 0, "tiles are whole vectors / whole scale blocks");

const float LUT[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, 0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

inline float scale_f32(uint16_t s16) {
    uint32_t u = uint32_t(s16) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline float rn187(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    std::memcpy(&x, &u, 4);
    return x;
}
inline unsigned nibble(const uint8_t* row, int c) { return (row[c >> 1] >> ((c & 1) * 4)) & 15u; }

#if C5_AVX512
using vec = __m512;
inline vec vload(const float* p) { return _mm512_loadu_ps(p); }
inline void vstore(float* p, vec v) { _mm512_storeu_ps(p, v); }
inline vec vzero() { return _mm512_setzero_ps(); }
inline vec vset1(float x) { return _mm512_set1_ps(x); }
inline vec vfma(vec a, vec b, vec c) { return _mm512_fmadd_ps(a, b, c); }
inline vec vmul(vec a, vec b) { return _mm512_mul_ps(a, b); }
inline vec vrn187(vec x) {
    const __m512i u = _mm512_castps_si512(x);
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    const __m512i r = _mm512_add_epi32(_mm512_add_epi32(u, _mm512_set1_epi32(0x7FFF)), lsb);
    return _mm512_castsi512_ps(_mm512_and_si512(r, _mm512_set1_epi32(int(0xFFFF0000u))));
}
inline void decode16(const uint8_t* p8, float* out) {  // 8 bytes of nibbles -> 16 floats (register LUT, as in C2)
    const __m512 lut = _mm512_loadu_ps(LUT);
    const __m128i b = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p8)), m = _mm_set1_epi8(0x0f);
    const __m128i nib = _mm_unpacklo_epi8(_mm_and_si128(b, m), _mm_and_si128(_mm_srli_epi16(b, 4), m));
    _mm512_storeu_ps(out, _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(nib), lut));
}
#else  // portable 16-lane vector, identical IEEE operations (std::fma is correctly rounded)
struct vec { float v[16]; };
inline vec vload(const float* p) { vec r; std::memcpy(r.v, p, 64); return r; }
inline void vstore(float* p, const vec& a) { std::memcpy(p, a.v, 64); }
inline vec vzero() { vec r{}; return r; }
inline vec vset1(float x) { vec r; for (int l = 0; l < 16; ++l) r.v[l] = x; return r; }
inline vec vfma(const vec& a, const vec& b, const vec& c) { vec r; for (int l = 0; l < 16; ++l) r.v[l] = std::fma(a.v[l], b.v[l], c.v[l]); return r; }
inline vec vmul(const vec& a, const vec& b) { vec r; for (int l = 0; l < 16; ++l) r.v[l] = a.v[l] * b.v[l]; return r; }
inline vec vrn187(const vec& a) { vec r; for (int l = 0; l < 16; ++l) r.v[l] = rn187(a.v[l]); return r; }
inline void decode16(const uint8_t* p8, float* out) { for (int l = 0; l < 16; ++l) out[l] = LUT[nibble(p8, l)]; }
#endif

struct Scratch {  // thread-private staging buffers (the "SRAM" of one tile)
    float* w = nullptr;
    float* s = nullptr;
    Scratch() {
        w = static_cast<float*>(std::aligned_alloc(64, size_t(BLOCK_K) * BLOCK_N * 4));
        s = static_cast<float*>(std::aligned_alloc(64, ((size_t(BLOCK_K) * BB * 4 + 63) / 64) * 64));
        if (!w || !s) std::abort();
    }
    ~Scratch() { std::free(w); std::free(s); }
};

// One (BLOCK_M x 16) output strip of column block b over reduction rows [k0, k0+kk): 16 accumulators (one per
// output feature l of the block), each sample vector P = rn187(z * s) is shared by the 16 FMAs of the block.
template <bool FUSED>
inline void strip(const float* w, const float* s, const float* z, float* out, size_t np, int kk, bool zero) {
    vec acc[16];
    for (int l = 0; l < 16; ++l) acc[l] = zero ? vzero() : vload(out + l * np);
    for (int jj = 0; jj < kk; ++jj) {
        vec p = vload(z + jj * np);
        if (FUSED) p = vrn187(vmul(p, vset1(s[jj * BB])));  // compile-time branch
        const float* wj = w + size_t(jj) * BLOCK_N;
        for (int l = 0; l < 16; ++l) acc[l] = vfma(vset1(wj[l]), p, acc[l]);
    }
    for (int l = 0; l < 16; ++l) vstore(out + l * np, acc[l]);
}

template <bool FUSED>
void adjoint_tiles(const uint8_t* codes, const uint16_t* sc, const float* W, const float* zt, float* xbt, int M, int dp,
                   int np_, int accumulate) {
    const int nb = dp / 16, ntile = (nb + BB - 1) / BB;
    const size_t cb = size_t(dp) / 2, np = size_t(np_);
#pragma omp parallel
    {
        Scratch sr;
#pragma omp for schedule(static)
        for (int t = 0; t < ntile; ++t) {                       // column tile: blocks [b0, b1)
            const int b0 = t * BB, b1 = std::min(nb, b0 + BB);
            for (int k0 = 0; k0 < M; k0 += BLOCK_K) {            // ascending K tiles (fixed order)
                const int kk = std::min(BLOCK_K, M - k0);
                for (int jj = 0; jj < kk; ++jj)                  // stage the BLOCK_K x BLOCK_N weight tile
                    for (int b = b0; b < b1; ++b) {
                        float* w = sr.w + size_t(jj) * BLOCK_N + 16 * (b - b0);
                        const size_t j = size_t(k0 + jj);
                        if (FUSED) {
                            decode16(codes + j * cb + 8 * size_t(b), w);
                            sr.s[jj * BB + (b - b0)] = scale_f32(sc[j * nb + b]);
                        } else {
                            std::memcpy(w, W + j * dp + 16 * size_t(b), 64);
                        }
                    }
                const bool zero = (k0 == 0) && !accumulate;
                for (size_t m0 = 0; m0 < np; m0 += BLOCK_M)      // sample tiles
                    for (int b = b0; b < b1; ++b)
                        for (size_t i = m0; i < std::min(np, m0 + BLOCK_M); i += 16)
                            strip<FUSED>(sr.w + 16 * (b - b0), sr.s + (b - b0), zt + size_t(k0) * np + i,
                                         xbt + size_t(16 * b) * np + i, np, kk, zero);
            }
        }
    }
}
}  // namespace

extern "C" {
int c5_simd_width() { return C5_AVX512 ? 16 : 0; }
long c5_tile_bytes() { return long(TILE_BYTES); }
void c5_block_sizes(int* out) { out[0] = BLOCK_M; out[1] = BLOCK_N; out[2] = BLOCK_K; }

void c5_fused_adjoint(const uint8_t* codes, const uint16_t* sc16, const float* zt, float* xbt, int M, int dp, int np,
                      int accumulate) {
    adjoint_tiles<true>(codes, sc16, nullptr, zt, xbt, M, dp, np, accumulate);
}
// Materialised baseline: W row-major M x dp (W187 = c5_materialise), zt already (1,8,7)-rounded by the caller.
void c5_dense_adjoint(const float* W, const float* zt, float* xbt, int M, int dp, int np, int accumulate) {
    adjoint_tiles<false>(nullptr, nullptr, W, zt, xbt, M, dp, np, accumulate);
}
// Scalar reference: the fixed order written out literally (single thread, no tiling, no SIMD).
void c5_fused_adjoint_scalar(const uint8_t* codes, const uint16_t* sc16, const float* zt, float* xbt, int M, int dp,
                             int np_, int accumulate) {
    const size_t cb = size_t(dp) / 2, np = size_t(np_), nb = size_t(dp) / 16;
    for (int k = 0; k < dp; ++k)
        for (size_t i = 0; i < np; ++i) {
            float acc = accumulate ? xbt[k * np + i] : 0.f;
            for (int j = 0; j < M; ++j) {
                const float p = rn187(zt[j * np + i] * scale_f32(sc16[j * nb + k / 16]));
                acc = std::fma(LUT[nibble(codes + j * cb, k)], p, acc);
            }
            xbt[k * np + i] = acc;
        }
}
// W[j, k] = rn187(scale[j, k/16] * code[j, k])  (exact product, one rounding: the materialised W187 of THM-C2 II.3b).
void c5_materialise(const uint8_t* codes, const uint16_t* sc16, float* W, int M, int dp) {
    const size_t cb = size_t(dp) / 2, nb = size_t(dp) / 16;
#pragma omp parallel for schedule(static)
    for (int j = 0; j < M; ++j)
        for (size_t b = 0; b < nb; ++b) {
            alignas(64) float c[16];
            decode16(codes + j * cb + 8 * b, c);
            vstore(W + j * size_t(dp) + 16 * b, vrn187(vmul(vload(c), vset1(scale_f32(sc16[j * nb + b])))));
        }
}
// Thin fixed-order product for the low-rank cotangents: out[c*np+i] (+)= sum_{k=0..K-1 ascending} L[k*ldl+c]*R[k*np+i].
// The caller passes (1,8,7) operands, so every product is exact and fma == add of the product.
//   P^T = B^T Zbar^T: L = rn(B) (M x s), K = M;   Xbar_lr^T = A^T P^T: L = rn(A) (s x dp), R = rn(P^T), K = s.
void c5_thin(const float* L, int ldl, const float* R, float* out, int K, int ncols, int np_, int accumulate) {
    const size_t np = size_t(np_);
#pragma omp parallel for schedule(static)
    for (int c = 0; c < ncols; ++c) {
        float* o = out + size_t(c) * np;
        if (!accumulate) std::fill(o, o + np, 0.f);
        for (int k = 0; k < K; ++k) {
            const float l = L[size_t(k) * ldl + c];
            const float* r = R + size_t(k) * np;
#pragma omp simd
            for (size_t i = 0; i < np; ++i) o[i] = std::fma(l, r[i], o[i]);
        }
    }
}
}  // extern "C"
