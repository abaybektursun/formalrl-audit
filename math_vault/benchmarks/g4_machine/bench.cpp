// G4 benchmark: single-threaded machine time of G8 (pairing heap / slices / adaptive) vs G4 on the 7 G2 generators,
// the guarded "auto" choice (g4::prefer_g4 on the histogram, timed together with the chosen machine), a record-for-record
// identity check on every row, and G8 end-to-end pack() totals (for the projection).
//   bench <N list> <C> <reps> <threads for pack>        -> one JSON object per line
#define main g2_bfd_main
#include "../g2_bfd/bfd.cpp"
#undef main
#include "../../impl/g8_csr_is_bfd.cpp"
#include "../../impl/g4_fast_machine.hpp"

static bool same(const g8::Machine& A, const g4::Machine& B) {
    if ((size_t)B.T != A.rec.size()) return false;
    for (size_t i = 0; i < A.rec.size(); ++i) {
        const g8::Record& a = A.rec[i]; const g4::Record& b = B.rec[i];
        if (a.w != b.w || a.off != b.off || a.lo != b.lo || a.hi != b.hi || a.q != b.q || a.base != b.base) return false;
    }
    for (size_t s = 0; s <= A.dw.size(); ++s) if (A.run_rec[s] != B.run_rec[s]) return false;
    return true;
}

int main(int argc, char** argv) {
    auto Ns = parse_list(argv[1]);
    const i32 C = (i32)std::atoi(argv[2]);
    const int reps = std::atoi(argv[3]), P = argc > 4 ? std::atoi(argv[4]) : 2;
    std::vector<i32> w, b;
    std::vector<i64> off;
    void* ws = g8_ws_new();
    for (i64 N64 : Ns) for (int d = 0; d < 7; ++d) {
        const i32 N = (i32)N64;
        generate(d, N, C, 1, w);                       // same seed as benchmarks/g8_csr_bfd
        std::vector<i32> h((size_t)C + 1, 0);
        for (i32 x : w) ++h[x];
        g8::Machine M; g4::Machine G;
        for (i32 v = C; v >= 1; --v) if (h[v]) { M.dw.push_back(v); M.dn.push_back(h[v]); }
        G.dw = M.dw; G.dn = M.dn;
        double best[5] = {1e9, 1e9, 1e9, 1e9, 1e9};
        i32 nb[5] = {0, 0, 0, 0, 0};
        bool p4 = true;
        bool ok = true;
        for (int r = 0; r < reps; ++r) for (int m = 0; m < 5; ++m) {   // interleaved: shared-box drift hits all alike
            double t0, t1;
            if (m < 3) {
                g8::DEBUG_MACHINE = m == 0 ? 1 : (m == 1 ? 3 : 0);       // heap, slices, adaptive (G8 default)
                M.begin(C); t0 = g8::now(); nb[m] = M.run_core(C); t1 = g8::now();
                g8::DEBUG_MACHINE = 0;
                if (r == 0) { G.begin(C); G.run_core(C); ok = ok && same(M, G); }
            } else if (m == 3) { G.begin(C); t0 = g8::now(); nb[m] = G.run_core(C); t1 = g8::now(); }
            else {                                                        // auto: guard + chosen machine
                G.begin(C); M.begin(C);
                t0 = g8::now();
                p4 = g4::prefer_g4(G.dw, G.dn, C);
                nb[m] = p4 ? G.run_core(C) : M.run_core(C);
                t1 = g8::now();
            }
            best[m] = std::min(best[m], t1 - t0);
        }
        ok = ok && nb[0] == nb[3] && nb[1] == nb[3] && nb[2] == nb[3] && nb[4] == nb[3];
        off.assign((size_t)N + 1, 0);                  // G8 end-to-end pack (dense path), P threads
        for (i32 i = 0; i < N; ++i) off[i + 1] = off[i] + w[i];
        b.assign(N, -1);
        double tp = 1e9, tm = 0;
        for (int r = 0; r < reps; ++r) {
            i64 st[12];
            const double t0 = g8::now();
            g8_bfd_csr(ws, off.data(), 1, N, C, b.data(), nullptr, 0, P, 0, st);
            const double t = g8::now() - t0;
            if (t < tp) { tp = t; tm = st[6] * 1e-9; }
        }
        std::printf("{\"N\":%d,\"C\":%d,\"dist\":\"%s\",\"D\":%zu,\"T\":%d,\"nbins\":%d,\"g8_heap_ms\":%.4f,"
                    "\"g8_slices_ms\":%.4f,\"g8_adaptive_ms\":%.4f,\"g4_ms\":%.4f,\"auto_choice\":\"%s\",\"auto_ms\":%.4f,\"pack_threads\":%d,"
                    "\"g8_pack_ms\":%.4f,\"g8_pack_machine_ms\":%.4f,\"identical\":%s,\"load1\":%.2f}\n",
                    N, C, DIST_NAMES[d], M.dw.size(), p4 ? G.T : (int)M.rec.size(), nb[3], best[0] * 1e3, best[1] * 1e3, best[2] * 1e3,
                    best[3] * 1e3, p4 ? "g4" : "g8", best[4] * 1e3, P, tp * 1e3, tm * 1e3, ok ? "true" : "false", loadavg_1m());
        std::fflush(stdout);
        if (!ok) return 1;
    }
    g8_ws_free(ws);
    return 0;
}
