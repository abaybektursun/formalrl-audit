// G4 C API (ctypes surface of impl/g4_fast_bfd.py).  Build: g++ -O3 -march=native -std=c++17 -fopenmp -shared -fPIC
// -I impl.  It includes the G8 machine (impl/g8/machine.hpp, read-only) for machine="auto"/"g8" and parity tests.
#include "g4_fast_machine.hpp"
#include "g8/machine.hpp"

struct G4Ctx { g4::Machine g4m; g8::Machine g8m; int used = 1; };   // used: 1 = G4 machine, 2 = G8 default

extern "C" {
void* g4_new() { return new G4Ctx(); }
void g4_free(void* p) { delete (G4Ctx*)p; }

// hist[0..C] (hist[0] ignored) -> records; machine 0 = auto (g4::prefer_g4 guard), 1 = G4, 2 = G8 default (adaptive).
// Returns T (>= 0) or -3 on bad arguments; *nbins = bin count.  Fetch the records with g4_copy_records.
int64_t g4_run_hist(void* p, const int64_t* hist, int64_t C, int64_t* nbins, int machine) {
    if (!p || C < 1 || C > (1 << 26) || machine < 0 || machine > 2) return -3;
    G4Ctx& X = *(G4Ctx*)p;
    std::vector<int32_t>& dw = X.g4m.dw;
    std::vector<int32_t>& dn = X.g4m.dn;
    dw.clear(); dn.clear();
    for (int64_t v = C; v >= 1; --v) {
        if (hist[v] < 0 || hist[v] > 0x7FFFFFFE) return -3;
        if (hist[v]) { dw.push_back((int32_t)v); dn.push_back((int32_t)hist[v]); }
    }
    X.used = machine ? machine : (g4::prefer_g4(dw, dn, (int32_t)C) ? 1 : 2);
    if (X.used == 1) { X.g4m.begin((int32_t)C); *nbins = X.g4m.run_core((int32_t)C); return X.g4m.T; }
    X.g8m.dw = dw; X.g8m.dn = dn;
    X.g8m.begin((int32_t)C);
    *nbins = X.g8m.run_core((int32_t)C);
    return (int64_t)X.g8m.rec.size();
}
int g4_last_machine(void* p) { return ((G4Ctx*)p)->used; }
static const g4::Record* recs(G4Ctx& X, int64_t& T) {           // g8::Record has the same layout (6 x int32)
    static_assert(sizeof(g4::Record) == sizeof(g8::Record), "record layout");
    if (X.used == 1) { T = X.g4m.T; return X.g4m.rec.data(); }
    T = (int64_t)X.g8m.rec.size();
    return reinterpret_cast<const g4::Record*>(X.g8m.rec.data());
}
void g4_copy_records(void* p, int32_t* out) {      // T x 6: w, off, lo, hi, q, base
    int64_t T;
    const g4::Record* R = recs(*(G4Ctx*)p, T);
    for (int64_t i = 0; i < T; ++i) {
        int32_t* o = out + 6 * (size_t)i;
        o[0] = R[i].w; o[1] = R[i].off; o[2] = R[i].lo; o[3] = R[i].hi; o[4] = R[i].q; o[5] = R[i].base;
    }
}
// Full BFD: w[0..N) in {1..C} -> bins (REF-BFD, bit-exact).  Counting sort + machine + record expansion.
int64_t g4_bfd(void* p, const int32_t* w, int64_t N, int64_t C, int32_t* bins, int machine) {
    if (!p || C < 1 || C > (1 << 26) || N < 0 || N > 0x7FFFFFFE) return -3;
    for (int64_t i = 0; i < N; ++i) if (w[i] < 1 || w[i] > C) return -2;
    std::vector<int64_t> hist((size_t)C + 1, 0), start((size_t)C + 2, 0);
    for (int64_t i = 0; i < N; ++i) ++hist[w[i]];
    int64_t nb = 0;
    const int64_t T = g4_run_hist(p, hist.data(), C, &nb, machine);
    if (T < 0) return T;
    int64_t acc = 0;
    for (int64_t v = C; v >= 1; --v) { start[v] = acc; acc += hist[v]; }
    std::vector<int32_t> order((size_t)N);
    for (int64_t i = 0; i < N; ++i) order[start[w[i]]++] = (int32_t)i;   // stable: (w desc, i asc)
    int64_t TT;
    const g4::Record* RR = recs(*(G4Ctx*)p, TT);
    for (int64_t t = 0; t < TT; ++t) {
        const g4::Record& R = RR[t];
        int32_t pos = R.off;
        for (int32_t b = R.lo; b < R.hi; ++b)
            for (int32_t j = 0; j < R.q; ++j) bins[order[pos++]] = b;
    }
    return nb;
}
// G8 machine records (mode: 0 adaptive, 1 heap, 3 segments) for parity tests; same layout as g4_copy_records.
int64_t g4_oracle_g8(const int64_t* hist, int64_t C, int mode, int32_t* out, int64_t cap, int64_t* nbins) {
    static g8::Machine M;
    M.dw.clear(); M.dn.clear();
    for (int64_t v = C; v >= 1; --v) if (hist[v]) { M.dw.push_back((int32_t)v); M.dn.push_back((int32_t)hist[v]); }
    g8::DEBUG_MACHINE = mode;
    M.begin((int32_t)C);
    *nbins = M.run_core((int32_t)C);
    g8::DEBUG_MACHINE = 0;
    const int64_t T = (int64_t)M.rec.size();
    for (int64_t i = 0; i < T && i < cap; ++i) {
        const g8::Record& R = M.rec[i];
        int32_t* o = out + 6 * i;
        o[0] = R.w; o[1] = R.off; o[2] = R.lo; o[3] = R.hi; o[4] = R.q; o[5] = R.base;
    }
    return T;
}
}
