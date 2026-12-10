#define main g2_bfd_main
#include "../g2_bfd/bfd.cpp"
#undef main
#include "../../impl/g8/machine.hpp"
#include "../../impl/g4_fast_machine.hpp"
static void custom(int k, i32 N, i32 C, u64 seed, std::vector<i32>& w) {
    Rng g(seed * 7777 + k * 31 + N);
    w.resize(N);
    for (i32 i = 0; i < N; ++i) {
        double u = g.unif();
        i32 v;
        switch (k) {
            case 0: v = C / 2 + 1 + (i32)(u * (C - C / 2)); break;        // uniform (C/2, C]
            case 1: v = 1 + (i32)(u * (3 * C / 4)); break;                 // uniform 1..3C/4
            case 2: v = C / 3 + (i32)(u * (C - C / 3 + 1)); break;         // uniform C/3..C
            case 3: v = 1 + (i32)(C * std::exp(-6.0 * u)); break;          // log-uniform-ish
            case 6: v = (u < 0.5) ? C / 2 + 1 + (i32)(g.unif() * (C / 2)) : 1 + (i32)(g.unif() * (C / 8)); break;  // mix 50% big
            case 7: v = 1 + (i32)(u * (5 * C / 8)); break;                 // uniform 1..5C/8
            case 8: v = (u < 0.45) ? C / 2 + 1 + (i32)(g.unif() * (C / 2)) : C / 4 + (i32)(g.unif() * (C / 4)); break;  // big + mid
            case 4: v = (u < 0.3) ? C / 2 + 1 + (i32)(g.unif() * (C / 2)) : 1 + (i32)(g.unif() * (C / 8)); break;  // mix 30% big
            default: { double z = 0; for (int j = 0; j < 12; ++j) z += g.unif(); v = (i32)(C * 0.3 * std::exp((z - 6) * 0.8)); }  // lognormal
        }
        w[i] = std::min(std::max(v, 1), C);
    }
}
int main(int argc, char** argv) {
    std::vector<i32> w;
    const char* CN[] = {"unif_C2_C", "unif_1_3C4", "unif_C3_C", "logunif", "mix30big", "lognormal", "mix50big", "unif_1_5C8", "big_mid"};
    for (i32 C : {4096, 32768, 65536, 131072}) for (i32 N : {100000, 1000000}) for (u64 seed : {2ull, 3ull}) for (int d = 0; d < 17; ++d) {
        if (d < 8) generate(d, N, C, seed, w); else custom(d - 8, N, C, seed, w);
        std::vector<i32> h((size_t)C + 1, 0);
        for (i32 x : w) ++h[x];
        g8::Machine M; g4::Machine G;
        i64 big = 0, mid = 0;
        for (i32 v = C; v >= 1; --v) if (h[v]) { M.dw.push_back(v); M.dn.push_back(h[v]); if (2 * (i64)v > C) big += h[v]; else if (4 * (i64)v > C) mid += h[v]; }
        G.dw = M.dw; G.dn = M.dn;
        double b8 = 1e9, b4 = 1e9;
        for (int r = 0; r < 15; ++r) {   // best of 15, interleaved
            M.begin(C); double t0 = g8::now(); M.run_core(C); double t1 = g8::now(); b8 = std::min(b8, t1 - t0);
            G.begin(C); t0 = g8::now(); G.run_core(C); t1 = g8::now(); b4 = std::min(b4, t1 - t0);
        }
        const bool p4 = g4::prefer_g4(G.dw, G.dn, C); const double ta = p4 ? b4 : b8, best = std::min(b4, b8);
        printf("choice=%s auto_over_best=%.3f auto_speedup_vs_g8=%.3f %s C=%d N=%d seed=%llu D=%zu T=%d fmid=%.3f fbig=%.3f DoverC=%.3f g8=%.4f g4=%.4f ratio=%.3f\n", p4 ? "g4" : "g8", ta / best, b8 / ta, d < 8 ? DIST_NAMES[d] : CN[d - 8], C, N,
               (unsigned long long)seed, M.dw.size(), G.T, (double)mid / N, (double)big / N, (double)M.dw.size() / C, b8 * 1e3, b4 * 1e3, b8 / b4);
        fflush(stdout);
    }
}
