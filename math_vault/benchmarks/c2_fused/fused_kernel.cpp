// C2 fused block-E2M1 contraction kernel, dense float32 baseline, low-rank add-on, micro-benchmark.
//
// Build (executable):   g++ -O3 -march=native -fopenmp -std=c++17 fused_kernel.cpp -o fused_kernel
// Build (shared, for the ctypes verification in verify_kernel.py):
//                       g++ -O3 -march=native -fopenmp -std=c++17 -shared -fPIC -DC2_NO_MAIN fused_kernel.cpp -o libc2fused.so
//
// Storage format of one frozen matrix What (M x d, d % 16 == 0):
//   codes    : M * d/2 bytes, two 4-bit codes per byte; column 2k in the LOW nibble, column 2k+1 in the HIGH nibble.
//              code = sign<<3 | e<<1 | m  ->  value = (-1)^sign * {0, .5, 1, 1.5, 2, 3, 4, 6}[e<<1|m]   (code 8 decodes to +0)
//   scales16 : M * d/16 uint16, the top 16 bits of the binary32 scale (a (1,8,7) number has zero low 16 bits),
//              one per (row, block of 16 input columns).           => 4 + 16/16 = 5 bits per weight.
//
// Activation layout ("sample-vectorised"): xt[c * n_pad + i] = x_i[c], n_pad % 16 == 0 (pad with zeros);
// output z[m * n_pad + i].
//
// FIXED SUMMATION ORDER (every implementation in this file produces bit-identical results to it,
// independent of tiling, row unrolling and thread count):
//   fused:  z = z_init;  for b = 0..d/16-1:  p = +0;  for j = 0..15:  p = fma(c[m,16b+j], x[16b+j], p);
//                                            z = fma(scale[m,b], p, z)
//   dense:  z = z_init;  for c = 0..cols-1:  z = fma(W[m,c], x[c], z)
// All arithmetic is IEEE binary32 with a correctly rounded FMA.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <omp.h>

#if defined(__AVX512F__) && !defined(C2_NO_AVX512)
#include <immintrin.h>
#define C2_AVX512 1
#else
#define C2_AVX512 0
#endif

namespace {

const float C2_LUT[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, 0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

inline float scale_f32(uint16_t s16) {
    uint32_t u = static_cast<uint32_t>(s16) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// 64-byte aligned scratch buffer (512-bit loads from unaligned storage split cache lines).
struct AlignedBuf {
    float* p = nullptr;
    size_t n = 0;
    AlignedBuf() = default;
    explicit AlignedBuf(size_t count) { reserve(count); }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
    ~AlignedBuf() { std::free(p); }
    float* reserve(size_t count) {
        if (count > n) {
            std::free(p);
            n = count;
            p = static_cast<float*>(std::aligned_alloc(64, ((n * sizeof(float) + 63) / 64) * 64));
            if (!p) std::abort();
        }
        return p;
    }
};

inline unsigned nibble(const uint8_t* row_codes, int c) { return (row_codes[c >> 1] >> ((c & 1) * 4)) & 15u; }

// Row range of thread `tid` out of `nt`, boundaries on multiples of 8 rows.
inline void row_range(int M, int nt, int tid, int& lo, int& hi) {
    int per = ((M + nt - 1) / nt + 7) & ~7;
    lo = std::min(M, tid * per);
    hi = (tid == nt - 1) ? M : std::min(M, (tid + 1) * per);
}

#if C2_AVX512
inline __m512 lut512() {
    return _mm512_setr_ps(0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, 0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f);
}

// 8 bytes of nibble-packed codes -> 16 floats in column order (register-level dequantisation, no table in memory).
inline __m512 decode16(const uint8_t* p8, __m512 lut) {
    const __m128i b = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p8));
    const __m128i mask = _mm_set1_epi8(0x0f);
    const __m128i lo = _mm_and_si128(b, mask);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4), mask);
    const __m128i nib = _mm_unpacklo_epi8(lo, hi);
    return _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(nib), lut);
}

constexpr int PF_ROWS = 6;  // software prefetch distance in row groups (weights are walked with a row stride)

// Activation addressing used by the block kernels: column c, sample i of the current tile lives at
//   x[(c - xc0) * xs + i]            (either a window into xt, or a packed, contiguous copy of the tile chunk).
struct XView {
    const float* x;
    size_t xs;
    int xc0;
    const float* col(int c) const { return x + static_cast<size_t>(c - xc0) * xs; }
};

// One (row group, sample tile, column chunk) of the fused contraction. V = sample vectors of 16, R = rows.
template <int V, int R>
inline __attribute__((always_inline)) void fused_blk(const uint8_t* codes, const uint16_t* sc, XView xv, float* z, int d,
                                                     size_t zs, size_t zo, int m0, int m_end, int b0, int b1,
                                                     bool zero_init, __m512 lut) {
    const int nb = d / 16;
    const size_t cb = static_cast<size_t>(d) / 2;
    if (m0 + PF_ROWS * R < m_end) {
        for (int r = 0; r < R; ++r) {
            const size_t mp = static_cast<size_t>(m0 + PF_ROWS * R + r);
            _mm_prefetch(reinterpret_cast<const char*>(codes + mp * cb + 8 * static_cast<size_t>(b0)), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(sc + mp * nb + b0), _MM_HINT_T0);
        }
    }
    __m512 zr[R][V];
    for (int r = 0; r < R; ++r)
        for (int v = 0; v < V; ++v)
            zr[r][v] = zero_init ? _mm512_setzero_ps() : _mm512_loadu_ps(z + static_cast<size_t>(m0 + r) * zs + zo + 16 * v);
    for (int b = b0; b < b1; ++b) {
        alignas(64) float w[R][16];
        for (int r = 0; r < R; ++r)
            _mm512_store_ps(w[r], decode16(codes + static_cast<size_t>(m0 + r) * cb + 8 * static_cast<size_t>(b), lut));
        __m512 p[R][V];
        for (int r = 0; r < R; ++r)
            for (int v = 0; v < V; ++v) p[r][v] = _mm512_setzero_ps();
        const float* xb = xv.col(16 * b);
        for (int j = 0; j < 16; ++j) {
            __m512 x[V];
            for (int v = 0; v < V; ++v) x[v] = _mm512_loadu_ps(xb + static_cast<size_t>(j) * xv.xs + 16 * v);
            for (int r = 0; r < R; ++r) {
                const __m512 wv = _mm512_set1_ps(w[r][j]);
                for (int v = 0; v < V; ++v) p[r][v] = _mm512_fmadd_ps(wv, x[v], p[r][v]);
            }
        }
        for (int r = 0; r < R; ++r) {
            const __m512 sv = _mm512_set1_ps(scale_f32(sc[static_cast<size_t>(m0 + r) * nb + b]));
            for (int v = 0; v < V; ++v) zr[r][v] = _mm512_fmadd_ps(sv, p[r][v], zr[r][v]);  // scale in the accumulator
        }
    }
    for (int r = 0; r < R; ++r)
        for (int v = 0; v < V; ++v) _mm512_storeu_ps(z + static_cast<size_t>(m0 + r) * zs + zo + 16 * v, zr[r][v]);
}

// One (row group, sample tile, column chunk) of the dense contraction.
template <int V, int R>
inline __attribute__((always_inline)) void dense_blk(const float* W, size_t ldw, XView xv, float* z, size_t zs, size_t zo,
                                                     int m0, int m_end, int c0, int c1, bool zero_init) {
    if (m0 + PF_ROWS * R < m_end) {
        const int lines = std::min(8, (c1 - c0 + 15) / 16);
        for (int r = 0; r < R; ++r) {
            const float* wp = W + static_cast<size_t>(m0 + PF_ROWS * R + r) * ldw + c0;
            for (int l = 0; l < lines; ++l) _mm_prefetch(reinterpret_cast<const char*>(wp + 16 * l), _MM_HINT_T0);
        }
    }
    __m512 zr[R][V];
    for (int r = 0; r < R; ++r)
        for (int v = 0; v < V; ++v)
            zr[r][v] = zero_init ? _mm512_setzero_ps() : _mm512_loadu_ps(z + static_cast<size_t>(m0 + r) * zs + zo + 16 * v);
    for (int c = c0; c < c1; ++c) {
        const float* xc = xv.col(c);
        __m512 x[V];
        for (int v = 0; v < V; ++v) x[v] = _mm512_loadu_ps(xc + 16 * v);
        for (int r = 0; r < R; ++r) {
            const __m512 wv = _mm512_set1_ps(W[static_cast<size_t>(m0 + r) * ldw + c]);
            for (int v = 0; v < V; ++v) zr[r][v] = _mm512_fmadd_ps(wv, x[v], zr[r][v]);
        }
    }
    for (int r = 0; r < R; ++r)
        for (int v = 0; v < V; ++v) _mm512_storeu_ps(z + static_cast<size_t>(m0 + r) * zs + zo + 16 * v, zr[r][v]);
}

// Tile shape: V sample vectors per tile (V <= 4), R rows per group with V*R = C2_CHAINS independent FMA chains;
// column chunk of 16*CB columns chosen so that the activation chunk (16*CB cols x 16*V samples x 4 B) is
// C2_CHUNK KiB (L1-resident).  When the batch has more than one tile the chunk is packed into a contiguous
// thread-private buffer (GEMM-style packing; avoids the 4 KiB-aliasing stride of the [d][n] activation layout).
#ifndef C2_CHAINS
#define C2_CHAINS 16
#endif
#ifndef C2_CHUNK
#define C2_CHUNK 32
#endif
constexpr int VMAX = 4;
constexpr int CHUNK_BLOCKS_TIMES_V = C2_CHUNK;
inline int pick_V(size_t rem_vectors) { return rem_vectors >= 4 ? 4 : rem_vectors >= 2 ? 2 : 1; }

inline XView make_view(const float* xt, size_t n_pad, size_t t0, int c0, int c1, size_t tw, bool pack, float* xp) {
    if (!pack) return XView{xt + static_cast<size_t>(c0) * n_pad + t0, n_pad, c0};
    for (int c = c0; c < c1; ++c)
        std::memcpy(xp + static_cast<size_t>(c - c0) * tw, xt + static_cast<size_t>(c) * n_pad + t0, tw * sizeof(float));
    return XView{xp, tw, c0};
}

template <int V, int R>
inline void fused_rows_vr(const uint8_t* codes, const uint16_t* sc, XView xv, float* z, int d, size_t zs, size_t zo, int lo,
                          int hi, int b0, int b1, bool zi, __m512 lut) {
    int m = lo;
    for (; m + R <= hi; m += R) fused_blk<V, R>(codes, sc, xv, z, d, zs, zo, m, hi, b0, b1, zi, lut);
    for (; m < hi; ++m) fused_blk<V, 1>(codes, sc, xv, z, d, zs, zo, m, hi, b0, b1, zi, lut);
}

template <int V, int R>
inline void dense_rows_vr(const float* W, size_t ldw, XView xv, float* z, size_t zs, size_t zo, int lo, int hi, int c0,
                          int c1, bool zi) {
    int m = lo;
    for (; m + R <= hi; m += R) dense_blk<V, R>(W, ldw, xv, z, zs, zo, m, hi, c0, c1, zi);
    for (; m < hi; ++m) dense_blk<V, 1>(W, ldw, xv, z, zs, zo, m, hi, c0, c1, zi);
}

inline void fused_rows(int V, const uint8_t* codes, const uint16_t* sc, XView xv, float* z, int d, size_t zs, size_t zo,
                       int lo, int hi, int b0, int b1, bool zi, __m512 lut) {
    if (V == 4) fused_rows_vr<4, C2_CHAINS / 4>(codes, sc, xv, z, d, zs, zo, lo, hi, b0, b1, zi, lut);
    else if (V == 2) fused_rows_vr<2, C2_CHAINS / 2>(codes, sc, xv, z, d, zs, zo, lo, hi, b0, b1, zi, lut);
    else fused_rows_vr<1, C2_CHAINS>(codes, sc, xv, z, d, zs, zo, lo, hi, b0, b1, zi, lut);
}

inline void dense_rows(int V, const float* W, size_t ldw, XView xv, float* z, size_t zs, size_t zo, int lo, int hi, int c0,
                       int c1, bool zi) {
    // at most 8 concurrent weight-row streams: with d = 1024 floats the rows are exactly 4 KiB apart and alias in L1
    if (V == 4) dense_rows_vr<4, C2_CHAINS / 4>(W, ldw, xv, z, zs, zo, lo, hi, c0, c1, zi);
    else if (V == 2) dense_rows_vr<2, (C2_CHAINS / 2 > 8 ? 8 : C2_CHAINS / 2)>(W, ldw, xv, z, zs, zo, lo, hi, c0, c1, zi);
    else dense_rows_vr<1, (C2_CHAINS > 8 ? 8 : C2_CHAINS)>(W, ldw, xv, z, zs, zo, lo, hi, c0, c1, zi);
}

inline float* pack_buffer() {
    static thread_local AlignedBuf buf;
    return buf.reserve(static_cast<size_t>(16 * CHUNK_BLOCKS_TIMES_V) * 16 + 64);  // (16*CB cols) x (16*V samples) floats
}

void fused_forward_simd(const uint8_t* codes, const uint16_t* sc, const float* xt, float* z, int M, int d, int n_pad,
                        int accumulate) {
    const int nb = d / 16;
    const size_t nv = static_cast<size_t>(n_pad) / 16, np = static_cast<size_t>(n_pad);
#pragma omp parallel
    {
        const __m512 lut = lut512();
        float* xp = pack_buffer();
        int lo, hi;
        row_range(M, omp_get_num_threads(), omp_get_thread_num(), lo, hi);
        for (size_t v0 = 0; v0 < nv;) {
            const int V = pick_V(nv - v0);
            const int CB = CHUNK_BLOCKS_TIMES_V / V;
            const size_t t0 = 16 * v0, tw = 16 * static_cast<size_t>(V);
            const bool pack = (tw != np);
            for (int b0 = 0; b0 < nb; b0 += CB) {
                const int b1 = std::min(nb, b0 + CB);
                const XView xv = make_view(xt, np, t0, 16 * b0, 16 * b1, tw, pack, xp);
                fused_rows(V, codes, sc, xv, z, d, np, t0, lo, hi, b0, b1, (b0 == 0) && !accumulate, lut);
            }
            v0 += V;
        }
    }
}

void dense_forward_simd(const float* W, size_t ldw, const float* xt, float* z, int M, int cols, int n_pad, int accumulate) {
    const size_t nv = static_cast<size_t>(n_pad) / 16, np = static_cast<size_t>(n_pad);
#pragma omp parallel
    {
        float* xp = pack_buffer();
        int lo, hi;
        row_range(M, omp_get_num_threads(), omp_get_thread_num(), lo, hi);
        for (size_t v0 = 0; v0 < nv;) {
            const int V = pick_V(nv - v0);
            const int CC = 16 * (CHUNK_BLOCKS_TIMES_V / V);
            const size_t t0 = 16 * v0, tw = 16 * static_cast<size_t>(V);
            const bool pack = (tw != np);
            for (int c0 = 0; c0 < cols; c0 += CC) {
                const int c1 = std::min(cols, c0 + CC);
                const XView xv = make_view(xt, np, t0, c0, c1, tw, pack, xp);
                dense_rows(V, W, ldw, xv, z, np, t0, lo, hi, c0, c1, (c0 == 0) && !accumulate);
            }
            v0 += V;
        }
    }
}

// Fully fused operator  z = What x + Bs (A x)  in ONE pass over the activations: while a sample tile's activation
// chunk is cache-resident it feeds both the code contraction and the s thin rows of A; the tile's T = A x (s x 16V,
// thread-private) is then folded into the still-warm z tile.  Per (row, sample) summation order: frozen blocks
// ascending, then k = 0..s-1 -- bit-identical to c2_fused_forward followed by c2_lowrank_add.
void fused_lowrank_forward_simd(const uint8_t* codes, const uint16_t* sc, const float* A, const float* Bs, const float* xt,
                                float* z, int M, int d, int s, int n_pad) {
    const int nb = d / 16;
    const size_t nv = static_cast<size_t>(n_pad) / 16, np = static_cast<size_t>(n_pad);
#pragma omp parallel
    {
        const __m512 lut = lut512();
        float* xp = pack_buffer();
        int lo, hi;
        row_range(M, omp_get_num_threads(), omp_get_thread_num(), lo, hi);
        AlignedBuf ttbuf(static_cast<size_t>(std::max(s, 1)) * 16 * VMAX + 16);
        float* tt = ttbuf.p;
        for (size_t v0 = 0; v0 < nv;) {
            const int V = pick_V(nv - v0);
            const int CB = CHUNK_BLOCKS_TIMES_V / V;
            const size_t t0 = 16 * v0, tw = 16 * static_cast<size_t>(V);
            const bool pack = (tw != np);
            for (int b0 = 0; b0 < nb; b0 += CB) {
                const int b1 = std::min(nb, b0 + CB);
                const XView xv = make_view(xt, np, t0, 16 * b0, 16 * b1, tw, pack, xp);
                fused_rows(V, codes, sc, xv, z, d, np, t0, lo, hi, b0, b1, b0 == 0, lut);
                dense_rows(V, A, static_cast<size_t>(d), xv, tt, tw, 0, 0, s, 16 * b0, 16 * b1, b0 == 0);
            }
            dense_rows(V, Bs, static_cast<size_t>(s), XView{tt, tw, 0}, z, np, t0, lo, hi, 0, s, false);
            v0 += V;
        }
    }
}
#endif  // C2_AVX512

// Portable implementations in the same fixed summation order (used when AVX-512 is unavailable; the compiler
// vectorises the sample loop).  std::fma is correctly rounded, so results are bit-identical to the SIMD path.
[[maybe_unused]] void fused_forward_generic(const uint8_t* codes, const uint16_t* sc, const float* xt, float* z, int M, int d, int n_pad,
                           int accumulate) {
    const int nb = d / 16;
    const size_t cb = static_cast<size_t>(d) / 2;
    const size_t np = static_cast<size_t>(n_pad);
#pragma omp parallel
    {
        std::vector<float> pbuf(np);
        float* p = pbuf.data();
#pragma omp for schedule(static)
        for (int m = 0; m < M; ++m) {
            float* zr = z + static_cast<size_t>(m) * np;
            if (!accumulate) std::fill(zr, zr + np, 0.f);
            for (int b = 0; b < nb; ++b) {
                std::fill(p, p + np, 0.f);
                for (int j = 0; j < 16; ++j) {
                    const float w = C2_LUT[nibble(codes + static_cast<size_t>(m) * cb, 16 * b + j)];
                    const float* x = xt + static_cast<size_t>(16 * b + j) * np;
#pragma omp simd
                    for (size_t i = 0; i < np; ++i) p[i] = std::fma(w, x[i], p[i]);
                }
                const float s = scale_f32(sc[static_cast<size_t>(m) * nb + b]);
#pragma omp simd
                for (size_t i = 0; i < np; ++i) zr[i] = std::fma(s, p[i], zr[i]);
            }
        }
    }
}

[[maybe_unused]] void dense_forward_generic(const float* W, size_t ldw, const float* xt, float* z, int M, int cols, int n_pad, int accumulate) {
    const size_t np = static_cast<size_t>(n_pad);
#pragma omp parallel for schedule(static)
    for (int m = 0; m < M; ++m) {
        float* zr = z + static_cast<size_t>(m) * np;
        if (!accumulate) std::fill(zr, zr + np, 0.f);
        for (int c = 0; c < cols; ++c) {
            const float w = W[static_cast<size_t>(m) * ldw + c];
            const float* x = xt + static_cast<size_t>(c) * np;
#pragma omp simd
            for (size_t i = 0; i < np; ++i) zr[i] = std::fma(w, x[i], zr[i]);
        }
    }
}

}  // namespace

extern "C" {

int c2_simd_width() { return C2_AVX512 ? 16 : 0; }

// (i) fused kernel: z (+)= What x for a batch; block partial sums scaled in the accumulator.
void c2_fused_forward(const uint8_t* codes, const uint16_t* scales16, const float* xt, float* z, int M, int d, int n_pad,
                      int accumulate) {
#if C2_AVX512
    fused_forward_simd(codes, scales16, xt, z, M, d, n_pad, accumulate);
#else
    fused_forward_generic(codes, scales16, xt, z, M, d, n_pad, accumulate);
#endif
}

// (ii) dense float32 baseline: z (+)= W x, W row-major M x cols with leading dimension ldw.
void c2_dense_forward(const float* W, int ldw, const float* xt, float* z, int M, int cols, int n_pad, int accumulate) {
#if C2_AVX512
    dense_forward_simd(W, static_cast<size_t>(ldw), xt, z, M, cols, n_pad, accumulate);
#else
    dense_forward_generic(W, static_cast<size_t>(ldw), xt, z, M, cols, n_pad, accumulate);
#endif
}

// Plain scalar references in the fixed summation order (single thread, std::fmaf, no tiling).
void c2_fused_forward_scalar(const uint8_t* codes, const uint16_t* scales16, const float* xt, float* z, int M, int d,
                             int n_pad, int accumulate) {
    const int nb = d / 16;
    const size_t cb = static_cast<size_t>(d) / 2, np = static_cast<size_t>(n_pad);
    for (int m = 0; m < M; ++m)
        for (size_t i = 0; i < np; ++i) {
            float acc = accumulate ? z[m * np + i] : 0.f;
            for (int b = 0; b < nb; ++b) {
                float p = 0.f;
                for (int j = 0; j < 16; ++j)
                    p = std::fmaf(C2_LUT[nibble(codes + m * cb, 16 * b + j)], xt[static_cast<size_t>(16 * b + j) * np + i], p);
                acc = std::fmaf(scale_f32(scales16[static_cast<size_t>(m) * nb + b]), p, acc);
            }
            z[m * np + i] = acc;
        }
}

void c2_dense_forward_scalar(const float* W, int ldw, const float* xt, float* z, int M, int cols, int n_pad, int accumulate) {
    const size_t np = static_cast<size_t>(n_pad);
    for (int m = 0; m < M; ++m)
        for (size_t i = 0; i < np; ++i) {
            float acc = accumulate ? z[m * np + i] : 0.f;
            for (int c = 0; c < cols; ++c) acc = std::fmaf(W[static_cast<size_t>(m) * ldw + c], xt[static_cast<size_t>(c) * np + i], acc);
            z[m * np + i] = acc;
        }
}

// Strategy (M): materialise W = dequant(codes, scales) [+ alpha * B A] as dense float32 (s = 0: dequantise only).
// code*scale is exact in binary32 (2-bit times 8-bit significand); the merge is  W = fma(fl(alpha*B[m,k]), A[k,c], W),
// k ascending.
void c2_materialise(const uint8_t* codes, const uint16_t* scales16, const float* B, const float* A, float alpha, float* W,
                    int M, int d, int s) {
    const int nb = d / 16;
    const size_t cb = static_cast<size_t>(d) / 2;
#if C2_AVX512
    // Cache-blocked merge: A is re-laid out strip-major once ([strip of 128 columns][k][128], sequential), the rows are
    // processed in blocks of C2_MAT_ROWS (the W block stays in L2 while its strips are written), and the 8 output
    // vectors of a (row, strip) are held in registers: 8 independent FMA chains over k = 0..s-1.
    constexpr int RB = 32;
    const int nstrips = (nb + 7) / 8;
    AlignedBuf apack_buf(static_cast<size_t>(std::max(s, 1)) * 128 * nstrips);
    float* const apack = apack_buf.p;
    for (int st = 0; st < nstrips; ++st)
        for (int k = 0; k < s; ++k)
            std::memcpy(apack + (static_cast<size_t>(st) * s + k) * 128, A + static_cast<size_t>(k) * d + 128 * st,
                        static_cast<size_t>(16 * std::min(8, nb - 8 * st)) * sizeof(float));
#pragma omp parallel
    {
        const __m512 lut = lut512();
        int lo, hi;
        row_range(M, omp_get_num_threads(), omp_get_thread_num(), lo, hi);
        std::vector<float> bsblk(static_cast<size_t>(RB) * std::max(s, 1));
        for (int mb = lo; mb < hi; mb += RB) {
            const int me = std::min(hi, mb + RB);
            for (int m = mb; m < me; ++m)  // fl(alpha * B[m,k]) once per row; broadcast from memory afterwards
                for (int k = 0; k < s; ++k) bsblk[static_cast<size_t>(m - mb) * s + k] = alpha * B[static_cast<size_t>(m) * s + k];
            for (int st = 0; st < nstrips; ++st) {
                const int b0 = 8 * st, nvb = std::min(8, nb - b0);
                const float* as = apack + static_cast<size_t>(st) * s * 128;
                for (int m = mb; m < me; ++m) {
                    const uint8_t* cr = codes + static_cast<size_t>(m) * cb + 8 * static_cast<size_t>(b0);
                    const uint16_t* sr = scales16 + static_cast<size_t>(m) * nb + b0;
                    float* wr = W + static_cast<size_t>(m) * d + 16 * b0;
                    const float* bsr = bsblk.data() + static_cast<size_t>(m - mb) * s;
                    if (nvb == 8) {  // constant trip counts: the 8 accumulators stay in registers
                        __m512 w[8];
                        for (int v = 0; v < 8; ++v)
                            w[v] = _mm512_mul_ps(decode16(cr + 8 * v, lut), _mm512_set1_ps(scale_f32(sr[v])));
                        for (int k = 0; k < s; ++k) {
                            const __m512 bk = _mm512_set1_ps(bsr[k]);
                            const float* ar = as + static_cast<size_t>(k) * 128;
                            for (int v = 0; v < 8; ++v) w[v] = _mm512_fmadd_ps(bk, _mm512_loadu_ps(ar + 16 * v), w[v]);
                        }
                        for (int v = 0; v < 8; ++v) _mm512_storeu_ps(wr + 16 * v, w[v]);
                    } else {
                        for (int v = 0; v < nvb; ++v) {
                            __m512 w = _mm512_mul_ps(decode16(cr + 8 * v, lut), _mm512_set1_ps(scale_f32(sr[v])));
                            for (int k = 0; k < s; ++k)
                                w = _mm512_fmadd_ps(_mm512_set1_ps(bsr[k]),
                                                    _mm512_loadu_ps(as + static_cast<size_t>(k) * 128 + 16 * v), w);
                            _mm512_storeu_ps(wr + 16 * v, w);
                        }
                    }
                }
            }
        }
    }
#else
#pragma omp parallel for schedule(static)
    for (int m = 0; m < M; ++m) {
        float* wr = W + static_cast<size_t>(m) * d;
        for (int b = 0; b < nb; ++b) {
            const float sc = scale_f32(scales16[static_cast<size_t>(m) * nb + b]);
            for (int j = 0; j < 16; ++j) wr[16 * b + j] = C2_LUT[nibble(codes + m * cb, 16 * b + j)] * sc;
        }
        for (int k = 0; k < s; ++k) {
            const float bk = alpha * B[static_cast<size_t>(m) * s + k];
            const float* ar = A + static_cast<size_t>(k) * d;
#pragma omp simd
            for (int c = 0; c < d; ++c) wr[c] = std::fma(bk, ar[c], wr[c]);
        }
    }
#endif
}

// (iii) low-rank add-on (thin path):  tt = A xt  (s x n_pad),  z += Bs tt  with Bs = alpha*B (M x s, alpha pre-folded).
void c2_lowrank_add(const float* A, const float* Bs, const float* xt, float* tt, float* z, int M, int d, int s, int n_pad) {
    c2_dense_forward(A, d, xt, tt, s, d, n_pad, 0);
    c2_dense_forward(Bs, s, tt, z, M, s, n_pad, 1);
}

// (i)+(iii) integrated: z = What x + Bs (A x), one pass over the activations (see fused_lowrank_forward_simd).
void c2_fused_lowrank_forward(const uint8_t* codes, const uint16_t* scales16, const float* A, const float* Bs,
                              const float* xt, float* tt, float* z, int M, int d, int s, int n_pad) {
#if C2_AVX512
    (void)tt;
    fused_lowrank_forward_simd(codes, scales16, A, Bs, xt, z, M, d, s, n_pad);
#else
    c2_fused_forward(codes, scales16, xt, z, M, d, n_pad, 0);
    c2_lowrank_add(A, Bs, xt, tt, z, M, d, s, n_pad);
#endif
}

void c2_set_threads(int t) { omp_set_num_threads(t); }

}  // extern "C"

#ifndef C2_NO_MAIN
namespace {

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
    uint64_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    float uni() { return static_cast<float>(next() >> 40) * (2.0f / 16777216.0f) - 1.0f; }
};

template <class T>
T* alloc(size_t n) {
    void* p = std::aligned_alloc(64, ((n * sizeof(T) + 63) / 64) * 64);
    if (!p) {
        std::fprintf(stderr, "allocation of %zu bytes failed\n", n * sizeof(T));
        std::exit(2);
    }
    return static_cast<T*>(p);
}

void fill_codes(uint8_t* codes, size_t nbytes, Rng& rng) {
    static const uint8_t valid[15] = {0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15};
    for (size_t i = 0; i < nbytes; ++i) {
        const uint64_t r = rng.next();
        codes[i] = static_cast<uint8_t>(valid[(r >> 20) % 15] | (valid[(r >> 40) % 15] << 4));
    }
}

void fill_scales(uint16_t* sc, size_t n, Rng& rng) {
    for (size_t i = 0; i < n; ++i) {
        float f = 0.02f * (1.5f + 0.5f * rng.uni());
        uint32_t u;
        std::memcpy(&u, &f, 4);
        sc[i] = static_cast<uint16_t>(u >> 16);
    }
}

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int selftest() {
    int fails = 0;
    const int Ms[] = {19, 64}, ds[] = {64, 1024}, ns[] = {16, 48, 208};
    for (int threads = 1; threads <= 2; ++threads) {
        omp_set_num_threads(threads);
        for (int M : Ms)
            for (int d : ds)
                for (int n : ns) {
                    Rng rng(1000 * M + d + n);
                    const int nb = d / 16, s = 8;
                    std::vector<uint8_t> codes(static_cast<size_t>(M) * d / 2);
                    std::vector<uint16_t> sc(static_cast<size_t>(M) * nb);
                    fill_codes(codes.data(), codes.size(), rng);
                    fill_scales(sc.data(), sc.size(), rng);
                    std::vector<float> xt(static_cast<size_t>(d) * n), z1(static_cast<size_t>(M) * n), z2(z1.size()),
                        W(static_cast<size_t>(M) * d), A(static_cast<size_t>(s) * d), B(static_cast<size_t>(M) * s);
                    for (auto& v : xt) v = rng.uni();
                    for (auto& v : A) v = rng.uni();
                    for (auto& v : B) v = rng.uni();
                    for (int acc = 0; acc <= 1; ++acc) {
                        for (size_t i = 0; i < z1.size(); ++i) z1[i] = z2[i] = 0.25f * static_cast<float>(i % 7);
                        c2_fused_forward(codes.data(), sc.data(), xt.data(), z1.data(), M, d, n, acc);
                        c2_fused_forward_scalar(codes.data(), sc.data(), xt.data(), z2.data(), M, d, n, acc);
                        if (std::memcmp(z1.data(), z2.data(), z1.size() * 4) != 0) ++fails;
                        if (!acc) {  // integrated fused+low-rank == fused followed by the low-rank add-on, bit for bit
                            std::vector<float> tt(static_cast<size_t>(s) * n), Bsv(B);
                            for (auto& v : Bsv) v *= 0.0625f;
                            c2_lowrank_add(A.data(), Bsv.data(), xt.data(), tt.data(), z1.data(), M, d, s, n);
                            c2_fused_lowrank_forward(codes.data(), sc.data(), A.data(), Bsv.data(), xt.data(), tt.data(),
                                                     z2.data(), M, d, s, n);
                            if (std::memcmp(z1.data(), z2.data(), z1.size() * 4) != 0) ++fails;
                        }
                        c2_materialise(codes.data(), sc.data(), B.data(), A.data(), 0.0625f, W.data(), M, d, s);
                        for (size_t i = 0; i < z1.size(); ++i) z1[i] = z2[i] = 0.25f * static_cast<float>(i % 7);
                        c2_dense_forward(W.data(), d, xt.data(), z1.data(), M, d, n, acc);
                        c2_dense_forward_scalar(W.data(), d, xt.data(), z2.data(), M, d, n, acc);
                        if (std::memcmp(z1.data(), z2.data(), z1.size() * 4) != 0) ++fails;
                    }
                }
    }
    std::printf("{\"selftest\": \"%s\", \"simd_width\": %d, \"mismatching_cases\": %d}\n", fails ? "FAIL" : "PASS",
                c2_simd_width(), fails);
    return fails ? 1 : 0;
}

// bench <Eb> <s> <reps> <log2_macs_per_rep> <max_threads>
int bench(int argc, char** argv) {
    const int Eb = argc > 2 ? std::atoi(argv[2]) : 1;
    const int s = argc > 3 ? std::atoi(argv[3]) : 8;
    const int reps = argc > 4 ? std::atoi(argv[4]) : 5;
    const int log2macs = argc > 5 ? std::atoi(argv[5]) : 31;
    const int max_threads = std::min(2, argc > 6 ? std::atoi(argv[6]) : 2);  // hard cap: shared 2-core budget
    const int M = 1024, d = 1024, nb = d / 16;
    const size_t Md = static_cast<size_t>(M) * d;
    const float alpha = 0.0625f;

    Rng rng(42);
    uint8_t* codes = alloc<uint8_t>(static_cast<size_t>(Eb) * Md / 2);
    uint16_t* sc = alloc<uint16_t>(static_cast<size_t>(Eb) * M * nb);
    float* Wbank = alloc<float>(static_cast<size_t>(Eb) * Md);
    float* Wscr = alloc<float>(Md);
    float* A = alloc<float>(static_cast<size_t>(s) * d);
    float* B = alloc<float>(static_cast<size_t>(M) * s);
    float* Bs = alloc<float>(static_cast<size_t>(M) * s);
    fill_codes(codes, static_cast<size_t>(Eb) * Md / 2, rng);
    fill_scales(sc, static_cast<size_t>(Eb) * M * nb, rng);
    for (size_t i = 0; i < static_cast<size_t>(s) * d; ++i) A[i] = rng.uni();
    for (size_t i = 0; i < static_cast<size_t>(M) * s; ++i) {
        B[i] = 0.05f * rng.uni();
        Bs[i] = alpha * B[i];
    }
    omp_set_num_threads(max_threads);
    for (int e = 0; e < Eb; ++e)  // pre-materialised (dequantised-only) dense bank; also first-touches the pages
        c2_materialise(codes + e * (Md / 2), sc + static_cast<size_t>(e) * M * nb, nullptr, nullptr, 0.f, Wbank + e * Md, M, d, 0);

    const int ns[] = {16, 64, 256, 1024};
    const double target = std::ldexp(1.0, log2macs);
    double sink = 0.0;
    for (int T = 1; T <= max_threads; ++T) {
        omp_set_num_threads(T);
        for (int n : ns) {
            float* xt = alloc<float>(static_cast<size_t>(d) * n);
            float* z = alloc<float>(static_cast<size_t>(M) * n);
            float* tt = alloc<float>(static_cast<size_t>(s) * n);
            for (size_t i = 0; i < static_cast<size_t>(d) * n; ++i) xt[i] = rng.uni();
            std::memset(z, 0, static_cast<size_t>(M) * n * 4);
            const double macs_per_op = static_cast<double>(Md) * n;
            const int ops = static_cast<int>(std::max(2.0, std::min(256.0, std::round(target / macs_per_op))));
            const int stride = std::max(1, Eb / ops);
            std::vector<double> t_fused(reps), t_dense_bank(reps), t_mat(reps), t_dq(reps), t_dense_hot(reps), t_lr(reps),
                t_flr(reps);
            // warm-up (thread pool, page touches)
            c2_fused_forward(codes, sc, xt, z, M, d, n, 0);
            c2_dense_forward(Wbank, d, xt, z, M, d, n, 0);
            for (int rep = 0; rep < reps; ++rep) {
                double t0, acc;
                // (i) fused kernel on the code bank
                t0 = now();
                for (int o = 0; o < ops; ++o) {
                    const size_t e = static_cast<size_t>((o * stride + rep) % Eb);
                    c2_fused_forward(codes + e * (Md / 2), sc + e * M * nb, xt, z, M, d, n, 0);
                }
                t_fused[rep] = (now() - t0) / ops;
                sink += z[0] + z[static_cast<size_t>(M) * n - 1];
                // (ii) dense baseline on the pre-materialised float32 bank
                t0 = now();
                for (int o = 0; o < ops; ++o) {
                    const size_t e = static_cast<size_t>((o * stride + rep) % Eb);
                    c2_dense_forward(Wbank + e * Md, d, xt, z, M, d, n, 0);
                }
                t_dense_bank[rep] = (now() - t0) / ops;
                sink += z[0] + z[static_cast<size_t>(M) * n - 1];
                // strategy (M): materialise merged weight into a scratch buffer, then dense on the scratch
                acc = 0.0;
                double accd = 0.0;
                for (int o = 0; o < ops; ++o) {
                    const size_t e = static_cast<size_t>((o * stride + rep) % Eb);
                    t0 = now();
                    c2_materialise(codes + e * (Md / 2), sc + e * M * nb, B, A, alpha, Wscr, M, d, s);
                    const double t1 = now();
                    c2_dense_forward(Wscr, d, xt, z, M, d, n, 0);
                    const double t2 = now();
                    acc += t1 - t0;
                    accd += t2 - t1;
                }
                t_mat[rep] = acc / ops;
                t_dense_hot[rep] = accd / ops;
                sink += z[0] + z[static_cast<size_t>(M) * n - 1];
                // dequantise-only materialisation
                t0 = now();
                for (int o = 0; o < ops; ++o) {
                    const size_t e = static_cast<size_t>((o * stride + rep) % Eb);
                    c2_materialise(codes + e * (Md / 2), sc + e * M * nb, nullptr, nullptr, 0.f, Wscr, M, d, 0);
                }
                t_dq[rep] = (now() - t0) / ops;
                sink += Wscr[17];
                // (iii) low-rank add-on
                t0 = now();
                for (int o = 0; o < ops; ++o) c2_lowrank_add(A, Bs, xt, tt, z, M, d, s, n);
                t_lr[rep] = (now() - t0) / ops;
                sink += z[1];
                // (i)+(iii) integrated fused + low-rank, one pass over the activations
                t0 = now();
                for (int o = 0; o < ops; ++o) {
                    const size_t e = static_cast<size_t>((o * stride + rep) % Eb);
                    c2_fused_lowrank_forward(codes + e * (Md / 2), sc + e * M * nb, A, Bs, xt, tt, z, M, d, s, n);
                }
                t_flr[rep] = (now() - t0) / ops;
                sink += z[2];
            }
            auto arr = [&](const char* name, const std::vector<double>& v, bool last) {
                std::printf("\"%s\": [", name);
                for (size_t i = 0; i < v.size(); ++i) std::printf("%s%.6e", i ? ", " : "", v[i]);
                std::printf("]%s", last ? "" : ", ");
            };
            std::printf("{\"threads\": %d, \"Eb\": %d, \"s\": %d, \"n\": %d, \"M\": %d, \"d\": %d, \"ops_per_rep\": %d, \"reps\": %d, ",
                        T, Eb, s, n, M, d, ops, reps);
            arr("t_fused", t_fused, false);
            arr("t_dense_bank", t_dense_bank, false);
            arr("t_materialise_merged", t_mat, false);
            arr("t_dequant_only", t_dq, false);
            arr("t_dense_scratch", t_dense_hot, false);
            arr("t_lowrank", t_lr, false);
            arr("t_fused_lowrank_integrated", t_flr, true);
            std::printf("}\n");
            std::fflush(stdout);
            std::free(xt);
            std::free(z);
            std::free(tt);
        }
    }
    std::fprintf(stderr, "sink=%g\n", sink);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "selftest";
    if (mode == "selftest") return selftest();
    if (mode == "bench") return bench(argc, argv);
    std::fprintf(stderr, "usage: %s selftest | bench <Eb> <s> <reps> <log2_macs_per_rep> <max_threads<=2>\n", argv[0]);
    return 2;
}
#endif
