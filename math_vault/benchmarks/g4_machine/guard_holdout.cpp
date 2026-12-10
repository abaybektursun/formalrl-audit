#define main g2_bfd_main
#include "../g2_bfd/bfd.cpp"
#undef main
#include "../../impl/g8/machine.hpp"
#include "../../impl/g4_fast_machine.hpp"
static void custom(int k, i32 N, i32 C, u64 seed, std::vector<i32>& w) {
    Rng g(seed * 99991 + k * 17 + N);
    w.resize(N);
    for (i32 i = 0; i < N; ++i) {
        const double u = g.unif(), u2 = g.unif();
        i32 v;
        if (k == 0) v = 1 + (i32)(u * (7 * (i64)C / 8));                                  // uniform 1..7C/8
        else if (k == 1) v = u < 0.4 ? C / 2 + 1 + (i32)(u2 * (C / 2)) : 1 + (i32)(u2 * (C / 2));   // 40% big + 1..C/2
        else if (k == 2) { const int m = (int)(u * 3); v = (i32)(C * (0.125 + 0.25 * m) + (u2 - 0.5) * C / 16); }   // trimodal
        else v = 1 + (i32)(C * std::pow(u, 0.7));                                           // skewed to big
        w[i] = std::min(std::max(v, 1), C);
    }
}
int main() {
    std::vector<i32> w;
    const char* CN[] = {"unif_1_7C8", "big40_1_C2", "trimodal", "pow07"};
    for (i32 C : {8192, 32768, 100000}) for (i32 N : {300000, 2000000}) for (u64 seed : {4ull, 5ull}) for (int d = 0; d < 12; ++d) {
        if (d < 8) generate(d, N, C, seed, w); else custom(d - 8, N, C, seed, w);
        std::vector<i32> h((size_t)C + 1, 0);
        for (i32 x : w) ++h[x];
        g8::Machine M; g4::Machine G;
        for (i32 v = C; v >= 1; --v) if (h[v]) { M.dw.push_back(v); M.dn.push_back(h[v]); }
        G.dw = M.dw; G.dn = M.dn;
        double b8 = 1e9, b4 = 1e9;
        for (int r = 0; r < 21; ++r) {   // best of 21, interleaved
            M.begin(C); double t0 = g8::now(); M.run_core(C); double t1 = g8::now(); b8 = std::min(b8, t1 - t0);
            G.begin(C); t0 = g8::now(); G.run_core(C); t1 = g8::now(); b4 = std::min(b4, t1 - t0);
        }
        const bool p4 = g4::prefer_g4(G.dw, G.dn, C);
        const double ta = p4 ? b4 : b8, best = std::min(b4, b8);
        printf("%s C=%d N=%d seed=%llu D=%zu choice=%s g8=%.4f g4=%.4f auto_over_best=%.3f auto_speedup_vs_g8=%.3f\n", d < 8 ? DIST_NAMES[d] : CN[d - 8], C, N,
               (unsigned long long)seed, M.dw.size(), p4 ? "g4" : "g8", b8 * 1e3, b4 * 1e3, ta / best, b8 / ta);
    }
}
