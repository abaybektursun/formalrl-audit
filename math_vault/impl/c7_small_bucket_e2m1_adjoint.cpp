// C7: small-bucket (N_r <= 16) register paths + single-read fused recompute/X_bar stream for block-E2M1 weights.
// Build: g++ -O3 -march=native -fopenmp -std=c++17 -ffp-contract=off -shared -fPIC c7_small_bucket_e2m1_adjoint.cpp
// Storage, layouts of codes/sc16 and the FIXED SUMMATION ORDERS are those of THM-C5 (adjoint) and THM-C2 (forward):
//   adjoint  Xbar[i,k] = fma(c[M-1,k], p[M-1], ... fma(c[0,k], p[0], init)),  p[j] = rn187(fl32(Zbar[i,j] * s[j,k/16]))
//   forward  Z[i,m]: z = 0; for b: p = 0; for j < 16: p = fma(c[m,16b+j], x[i,16b+j], p); z = fma(s[m,b], p, z)
// Every kernel below performs exactly these IEEE operations per output (only lane assignment and tiling differ), so
// results are bit-identical to c5_fused_adjoint / c2_fused_forward (THM-C7 Thm 1).  Activations are sample-major:
// xs[i*dp + k], small-path cotangent zt[j*16 + i] (C5 layout with np = 16), outputs xbar[i*dp + k].
#include "c5_fused_e2m1_adjoint.cpp"  // LUT, scale_f32, vrn187: the identical rounding functions
#include <array>
#include <cmath>
#include <utility>
#include <vector>

namespace c7k {  // named: C5's anonymous-namespace BLOCK_* are shadowed, its LUT / vrn187 are reused
#if C5_AVX512
constexpr int BLOCK_M = 16;    // bucket rows per tile (the small path; larger buckets are chunked by 16)
constexpr int BLOCK_N = 256;   // output features per column tile = 16 scale blocks = 128 B of codes per row
constexpr int BLOCK_K = 128;   // reduction rows per K tile = one C1 gate|up panel (64 gate + 64 up rows)
constexpr int NBT = BLOCK_N / 16;
constexpr int PF_ROWS = 32, PF_LINES = 2;  // prefetch distances: adjoint rows (16..48 equal), forward 64 B lines
// adjoint tile: codes + scales + Zbar rows + staged P + Xbar tile; forward tile: 16 code lines + transposed scales + X
constexpr size_t TILE_ADJ = size_t(BLOCK_K) * (NBT * 8 + NBT * 2 + 64 + 64) + size_t(BLOCK_M) * BLOCK_N * 4;
constexpr size_t TILE_FWD = 16 * 64 + 2 * 8 * 64 + size_t(BLOCK_M) * 128 * 4 + size_t(BLOCK_M) * BLOCK_K * 4;
static_assert(TILE_ADJ <= 192 * 1024 && TILE_FWD <= 192 * 1024, "per-tile SRAM budget 192 KiB");
static_assert(BLOCK_N % 16 == 0 && BLOCK_K % 16 == 0, "whole scale blocks / whole 16-row groups");

// Permuted-lane decode: 8 code bytes broadcast to every qword, lane l keeps nibble c(l) = 8(l&1) + (l>>1) in its low
// 4 bits (variable shift), vpermps reads only those bits.  2 ALU uops per 16 weights; lanes are un-permuted at store.
alignas(64) const int SHV[16] = {0, 0, 4, 4, 8, 8, 12, 12, 16, 16, 20, 20, 24, 24, 28, 28};
alignas(64) const int COF[16] = {0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15};   // lane l -> column
alignas(64) const int CINV[16] = {0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15};  // column -> lane
inline __m512 dec_p(const uint8_t* p8, __m512 lut, __m512i shv) {
    long long q;
    std::memcpy(&q, p8, 8);
    return _mm512_permutexvar_ps(_mm512_srlv_epi32(_mm512_set1_epi64(q), shv), lut);
}
// rn187 with 4 uops: u + 0x7FFF, +1 under the mask "bit 16 set", clear the low 16 bits.  The same integer function as
// C5's vrn187 (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000, hence the same bits.
inline __m512 rn187_4(__m512 x) {
    const __m512i u = _mm512_castps_si512(x);
    const __mmask16 odd = _mm512_test_epi32_mask(u, _mm512_set1_epi32(0x10000));
    __m512i r = _mm512_add_epi32(u, _mm512_set1_epi32(0x7FFF));
    r = _mm512_mask_add_epi32(r, odd, r, _mm512_set1_epi32(1));
    return _mm512_castsi512_ps(_mm512_and_si512(r, _mm512_set1_epi32(int(0xFFFF0000u))));
}
constexpr int bb_of(int nr) { int b = 1; while (b * 2 * nr <= 16) b *= 2; return b; }        // adjoint blocks / pass
constexpr int bf_of(int nr) { int b = 1; while (b * nr < 8 && b < 8) b *= 2; return b; }     // forward blocks in flight

// ---- (i) adjoint strip: NR samples x BB blocks over rows [j0, j1).  P lanes l = i*BB + b hold rn187(z[i] s[b]); the
// whole K tile of P is staged first (8 KiB, L1), so the broadcast loads never wait on store forwarding.
template <int NR, int BB>
void strip(const uint8_t* codes, const uint16_t* sc, const float* zt, float* xs, int j0, int j1, int b0, size_t cb,
           size_t nb, size_t ldx, bool zero, bool pf) {
    const __m512 lut = _mm512_loadu_ps(LUT);
    const __m512i shv = _mm512_load_si512(SHV);
    alignas(64) int zi_[16], si_[16];
    for (int l = 0; l < 16; ++l) zi_[l] = l < NR * BB ? l / BB : 0, si_[l] = l % BB;
    const __m512i zi = _mm512_load_si512(zi_), si = _mm512_load_si512(si_);
    alignas(64) float pb[BLOCK_K][16];
    for (int j = j0; j < j1; ++j) {                                          // P pre-pass (shape-static, no branches)
        __m512 z = _mm512_loadu_ps(zt + size_t(j - j0) * 16), s;
        if constexpr (BB == 1) {                                             // lanes = samples: no permutes
            s = _mm512_set1_ps(scale_f32(sc[j * nb + b0]));
        } else {
            const __m256i s16 = _mm256_maskz_loadu_epi16(__mmask16((1u << BB) - 1u), sc + j * nb + b0);
            s = _mm512_permutexvar_ps(si, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(s16), 16)));
            z = _mm512_permutexvar_ps(zi, z);
        }
        _mm512_store_ps(pb[j - j0], rn187_4(_mm512_mul_ps(z, s)));
    }
    __m512 acc[NR][BB];
    for (int i = 0; i < NR; ++i)
        for (int b = 0; b < BB; ++b)
            acc[i][b] = zero ? _mm512_setzero_ps()
                             : _mm512_permutexvar_ps(_mm512_load_si512(COF), _mm512_loadu_ps(xs + i * ldx + 16 * (b0 + b)));
    for (int j = j0; j < j1; ++j) {
        const uint8_t* cr = codes + size_t(j) * cb + 8 * size_t(b0);
        if (pf)                                         // first sweep of the tile: both code lines PF_ROWS rows ahead
            _mm_prefetch(reinterpret_cast<const char*>(cr + PF_ROWS * cb), _MM_HINT_T1),
            _mm_prefetch(reinterpret_cast<const char*>(cr + PF_ROWS * cb + 64), _MM_HINT_T1);
        for (int b = 0; b < BB; ++b) {
            const __m512 w = dec_p(cr + 8 * b, lut, shv);
            for (int i = 0; i < NR; ++i) acc[i][b] = _mm512_fmadd_ps(w, _mm512_set1_ps(pb[j - j0][i * BB + b]), acc[i][b]);
        }
    }
    for (int i = 0; i < NR; ++i)
        for (int b = 0; b < BB; ++b)
            _mm512_storeu_ps(xs + i * ldx + 16 * (b0 + b), _mm512_permutexvar_ps(_mm512_load_si512(CINV), acc[i][b]));
}
template <int NR, int BB>
void adj_blocks(const uint8_t* c, const uint16_t* s, const float* z, float* x, int j0, int j1, int b, int be, size_t cb,
                size_t nb, size_t ldx, bool zero, int bpf) {
    for (; b + BB <= be; b += BB) strip<NR, BB>(c, s, z, x, j0, j1, b, cb, nb, ldx, zero, b == bpf);
    if constexpr (BB > 1) adj_blocks<NR, BB / 2>(c, s, z, x, j0, j1, b, be, cb, nb, ldx, zero, bpf);
}

// ---- forward: 16 rows (lanes) x NR samples.  A 16 x 64 B code tile is transposed in registers (16x16 dwords), so
// column j of block b across the 16 rows is one shift + vpermps away; the C2 chain order per (row, sample) is kept.
inline void tr16(__m512i r[16]) {  // out r[s] = dword column CT(s) of the 16 input rows, CT = swap bits 0,1 of s
    __m512i t[16];
    for (int i = 0; i < 16; i += 2) t[i] = _mm512_unpacklo_epi32(r[i], r[i + 1]), t[i + 1] = _mm512_unpackhi_epi32(r[i], r[i + 1]);
    for (int i = 0; i < 16; i += 4)
        for (int k = 0; k < 2; ++k) r[i + k] = _mm512_unpacklo_epi64(t[i + k], t[i + k + 2]), r[i + k + 2] = _mm512_unpackhi_epi64(t[i + k], t[i + k + 2]);
    for (int i = 0; i < 16; i += 8)
        for (int k = 0; k < 4; ++k) t[i + k] = _mm512_shuffle_i32x4(r[i + k], r[i + k + 4], 0x88), t[i + k + 4] = _mm512_shuffle_i32x4(r[i + k], r[i + k + 4], 0xDD);
    for (int k = 0; k < 8; ++k) r[k] = _mm512_shuffle_i32x4(t[k], t[k + 8], 0x88), r[k + 8] = _mm512_shuffle_i32x4(t[k], t[k + 8], 0xDD);
}
inline int CT(int s) { return (s & ~3) | ((s & 1) << 1) | ((s >> 1) & 1); }

template <int NR, int BF>
void fwd_blocks(const __m512i* T, const float (*st)[16], const float* xc, size_t ldx, int b, int be, __m512* z) {
    const __m512 lut = _mm512_loadu_ps(LUT);
    for (; b + BF <= be; b += BF) {
        __m512 p[BF][NR];
        for (int f = 0; f < BF; ++f)
            for (int i = 0; i < NR; ++i) p[f][i] = _mm512_setzero_ps();
#pragma GCC unroll 16
        for (int j = 0; j < 16; ++j)
            for (int f = 0; f < BF; ++f) {
                const __m512i t = _mm512_load_si512(T + CT(2 * (b + f) + (j >> 3)));
                const __m512 c = _mm512_permutexvar_ps(_mm512_srli_epi32(t, 4 * (j & 7)), lut);
                for (int i = 0; i < NR; ++i)
                    p[f][i] = _mm512_fmadd_ps(c, _mm512_set1_ps(xc[i * ldx + 16 * (b + f) + j]), p[f][i]);
            }
        for (int f = 0; f < BF; ++f)                                        // scale in the accumulator, b ascending
            for (int i = 0; i < NR; ++i) z[i] = _mm512_fmadd_ps(_mm512_load_ps(st[b + f]), p[f][i], z[i]);
    }
    if constexpr (BF > 1) fwd_blocks<NR, BF / 2>(T, st, xc, ldx, b, be, z);
}
// z^T for rows [m0, m0 + mr) (mr <= 16) of all samples i < NR: zo[i*ldz + r] = Z[i, m0 + r]
template <int NR>
void fwd16(const uint8_t* codes, const uint16_t* sc, const float* xs, size_t ldx, size_t cb, int nb, int m0, int mr,
           float* zo, size_t ldz) {
    __m512 z[NR];
    for (int i = 0; i < NR; ++i) z[i] = _mm512_setzero_ps();
    alignas(64) __m512i T[16];
    alignas(64) float st[8][16];
    for (int q = 0; 8 * q < nb; ++q) {                                   // one 64 B code line (8 blocks) per row
        const int nbl = std::min(8, nb - 8 * q);
        const __mmask64 lm = nbl == 8 ? ~0ull : (1ull << (8 * nbl)) - 1;
        for (int r = 0; r < 16; ++r) {
            const uint8_t* row = codes + size_t(m0 + std::min(r, mr - 1)) * cb + 64 * size_t(q);
            _mm_prefetch(reinterpret_cast<const char*>(row + 64 * PF_LINES), _MM_HINT_T1);    // shape-only, never faults
            T[r] = r < mr ? _mm512_maskz_loadu_epi8(lm, row) : _mm512_setzero_si512();
        }
        tr16(T);
        for (int bb = 0; bb < 8; ++bb)
            for (int r = 0; r < 16; ++r) st[bb][r] = (r < mr && bb < nbl) ? scale_f32(sc[size_t(m0 + r) * nb + 8 * q + bb]) : 0.f;
        fwd_blocks<NR, bf_of(NR)>(T, st, xs + 128 * size_t(q), ldx, 0, nbl, z);
    }
    for (int i = 0; i < NR; ++i) _mm512_mask_storeu_ps(zo + i * ldz, __mmask16((1u << mr) - 1u), z[i]);
}

using AdjFn = void (*)(const uint8_t*, const uint16_t*, const float*, float*, int, int, int, int, size_t, size_t, size_t, bool);
using FwdFn = void (*)(const uint8_t*, const uint16_t*, const float*, size_t, size_t, int, int, int, float*, size_t);
template <int NR>
void adj_tile(const uint8_t* c, const uint16_t* s, const float* z, float* x, int j0, int j1, int b0, int b1, size_t cb,
              size_t nb, size_t ldx, bool zero) {
    adj_blocks<NR, bb_of(NR)>(c, s, z, x, j0, j1, b0, b1, cb, nb, ldx, zero, b0);
}
template <size_t... I> constexpr std::array<AdjFn, 16> adj_tab(std::index_sequence<I...>) { return {{&adj_tile<int(I) + 1>...}}; }
template <size_t... I> constexpr std::array<FwdFn, 16> fwd_tab(std::index_sequence<I...>) { return {{&fwd16<int(I) + 1>...}}; }
constexpr std::array<AdjFn, 16> ADJ = adj_tab(std::make_index_sequence<16>{});
constexpr std::array<FwdFn, 16> FWD = fwd_tab(std::make_index_sequence<16>{});

// C1 SiLU-gated epilogue in binary32 (same operation order as impl/c1_packed_gated_bilinear.py, engine mode)
inline void silu_epi(float zg, float zu, float hb, float beta, float& dzg, float& dzu, float& h) {
    const float v = beta * zg, e = std::exp(-std::fabs(v));
    const float sg = (v >= 0.f ? 1.f : e) / (1.f + e);              // operand select (blend), not a branch
    const float f = zg * sg, df = sg * (1.f + v * (1.f - sg));
    h = f * zu, dzg = hb * df * zu, dzu = hb * f;
}
#endif

extern "C" {  // C linkage inside c7k: unmangled symbols
int c7_simd_width() { return C5_AVX512 ? 16 : 0; }
void c7_block_sizes(long* o) {
#if C5_AVX512
    o[0] = BLOCK_M, o[1] = BLOCK_N, o[2] = BLOCK_K, o[3] = long(TILE_ADJ), o[4] = long(TILE_FWD);
#endif
}
#if C5_AVX512
// (i) Xbar[0:n] (+)= Zbar What for n <= 16 rows; zt = (M x 16) C5 layout, xs = (n x dp) sample-major.
void c7_small_adjoint(const uint8_t* codes, const uint16_t* sc16, const float* zt, float* xs, int M, int dp, int n,
                      int accumulate) {
    const int nb = dp / 16, nt = (nb + NBT - 1) / NBT;
    const AdjFn f = ADJ[n - 1];
#pragma omp parallel for schedule(static)
    for (int t = 0; t < nt; ++t)
        for (int k0 = 0; k0 < M; k0 += BLOCK_K)
            f(codes, sc16, zt + size_t(k0) * 16, xs, k0, std::min(M, k0 + BLOCK_K), t * NBT, std::min(nb, (t + 1) * NBT),
              size_t(dp) / 2, size_t(nb), size_t(dp), k0 == 0 && !accumulate);
}
// small-n forward in the C2 fixed order: zs[i*M + m] = Z[i, m] (no bias), n <= 16.
void c7_small_forward(const uint8_t* codes, const uint16_t* sc16, const float* xs, float* zs, int M, int dp, int n) {
#pragma omp parallel for schedule(static)
    for (int m0 = 0; m0 < M; m0 += 16)
        FWD[n - 1](codes, sc16, xs, size_t(dp), size_t(dp) / 2, dp / 16, m0, std::min(16, M - m0), zs + m0, size_t(M));
}
void c7_silu_epilogue(const float* zg, const float* zu, const float* hb, float beta, float* dzg, float* dzu, float* h,
                      long cnt) {
    for (long t = 0; t < cnt; ++t) silu_epi(zg[t], zu[t], hb[t], beta, dzg[t], dzu[t], h[t]);
}
// (ii) single-read fused backward of a C1 gate|up bucket.  Packed rows in C1 panel order: panel p = [G rows 64p..;
// U rows 64p..] (2 wd rows, wd = min(64, Mf - 64p)).  Per panel (codes L2-resident between the two uses):
//   Z = rows . x + bias (forward recompute) -> SiLU epilogue with hb = w (.) (Ybar D) -> Zbar, H -> Xbar += Zbar . rows.
// xs (n x dp), bias (2Mf), hb (n x Mf); outputs zbar (n x 2Mf, packed order), h (n x Mf), z (n x 2Mf, may be null),
// xbar (n x dp, accumulate).  n is processed in chunks of BLOCK_M samples.
void c7_fused_backward(const uint8_t* codes, const uint16_t* sc16, const float* bias, const float* xs, const float* hb,
                       int n, int Mf, int dp, float beta, float* zbar, float* h, float* z, float* xbar, int accumulate) {
    const int nb = dp / 16, nt = (nb + NBT - 1) / NBT, M2 = 2 * Mf, nch = (n + BLOCK_M - 1) / BLOCK_M;
    const size_t cb = size_t(dp) / 2;
    std::vector<float> zp(size_t(n) * BLOCK_K), zbt(size_t(nch) * BLOCK_K * 16);
#pragma omp parallel
    for (int j0 = 0; j0 < M2; j0 += BLOCK_K) {
        const int wd = std::min(BLOCK_K / 2, Mf - j0 / 2), rows = 2 * wd;
#pragma omp for schedule(static) collapse(2)
        for (int ch = 0; ch < nch; ++ch)                                     // forward recompute of the panel rows
            for (int g = 0; g < BLOCK_K / 16; ++g)
                if (16 * g < rows)
                    FWD[std::min(BLOCK_M, n - ch * BLOCK_M) - 1](codes, sc16, xs + size_t(ch) * BLOCK_M * dp, size_t(dp),
                                                                cb, nb, j0 + 16 * g, std::min(16, rows - 16 * g),
                                                                zp.data() + size_t(ch) * BLOCK_M * BLOCK_K + 16 * g, BLOCK_K);
#pragma omp for schedule(static)
        for (int i = 0; i < n; ++i)                                          // epilogue (O(n * rows), off the weight path)
            for (int jj = 0; jj < wd; ++jj) {
                const float zg = zp[size_t(i) * BLOCK_K + jj] + bias[j0 + jj], zu = zp[size_t(i) * BLOCK_K + wd + jj] + bias[j0 + wd + jj];
                float dzg, dzu, hv;
                silu_epi(zg, zu, hb[size_t(i) * Mf + j0 / 2 + jj], beta, dzg, dzu, hv);
                float* zt = zbt.data() + (size_t(i / BLOCK_M) * BLOCK_K) * 16 + i % BLOCK_M;
                zt[jj * 16] = dzg, zt[(wd + jj) * 16] = dzu;
                zbar[size_t(i) * M2 + j0 + jj] = dzg, zbar[size_t(i) * M2 + j0 + wd + jj] = dzu, h[size_t(i) * Mf + j0 / 2 + jj] = hv;
                if (z) z[size_t(i) * M2 + j0 + jj] = zg, z[size_t(i) * M2 + j0 + wd + jj] = zu;
            }
#pragma omp for schedule(static) collapse(2)
        for (int ch = 0; ch < nch; ++ch)                                     // adjoint of the same (L2-resident) rows
            for (int t = 0; t < nt; ++t)
                ADJ[std::min(BLOCK_M, n - ch * BLOCK_M) - 1](codes, sc16, zbt.data() + size_t(ch) * BLOCK_K * 16,
                                                             xbar + size_t(ch) * BLOCK_M * dp, j0, j0 + rows, t * NBT,
                                                             std::min(nb, (t + 1) * NBT), cb, size_t(nb), size_t(dp),
                                                             j0 == 0 && !accumulate);
    }
}
#endif
}  // extern "C"
}  // namespace c7k
