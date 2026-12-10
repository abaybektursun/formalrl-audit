// G10 -- bit-exact CSR Best-Fit-Decreasing with PIPELINED expansion (THM-G10).  Same contract as G8's g8_bfd_csr.
//
// Build: g++ -O3 -march=native -std=c++17 -fopenmp -fno-fast-math -ffp-contract=off -shared -fPIC -I impl
//            -x c++ impl/g10_pipelined_bfd.hpp -o libg10.so     (impl/g10_pipelined_bfd.py does this on first use)
// Reuses read-only: impl/g8/ (small path, cursors, G8 machine) and impl/g4_fast_machine.hpp (G4 machine + guard).
//
// Pipeline (dense path; guard: K >= 8 threads, D >= PIPE_MIN_D distinct weights, N <= 2^21):
//   1. per-chunk weight histograms h_c (chunk 0 = machine thread, small), barrier;
//   2. parallel over v: rk_c[v] = sum_{c' < c} h_c'[v] (rank of chunk c's first item in run v), H[v]; barrier;
//   3. thread 0 builds the runs, picks the machine (g4::prefer_g4 guard), publishes ready (release), runs it;
//      the machine release-publishes `done` = number of finished runs (every 128 runs, G4/G8);
//   4. workers meanwhile counting-sort their chunk by weight (descending, index ascending inside a weight), then
//      walk the runs in order; for run s of weight v they acquire done > s and expand their v-items at once:
//      item number j of the segment has global rank rk_c[v] + j in run s, so its bin is read off run s's records.
//   5. thread 0 expands its own (small) chunk after the machine.
// Every bin written is a function of (records of run s, rank) only, both final at publication: output is
// identical to serial expansion for every thread count and every interleaving (THM-G10).
#ifndef G10_PIPELINED_BFD_HPP
#define G10_PIPELINED_BFD_HPP
#include "g8/pack.cpp"
#include "g4_fast_machine.hpp"
#include <time.h>

namespace g10 {
using g8::i32; using g8::i64; using g8::u32; using g8::u64; using g8::now;
typedef g8::Record Record;
static_assert(sizeof(g4::Record) == sizeof(g8::Record), "record layout");
static i64 PIPE_MIN_D = 12288;         // guard: pipelined iff K >= 8, D >= PIPE_MIN_D, N <= 2^21 (g10_pipeline/RESULTS.md)
static int SPIN_ROUNDS = 8;
static int CHUNK0_DIV = 4;             // K >= 4: chunk 0 (machine thread) holds N / (CHUNK0_DIV K) items; 0 -> none            // pause rounds (32 x pause) before each sched_yield while waiting

struct WS {
    g8::WS small;                      // G8 small path (N <= C) workspace
    g4::Machine m4;
    g8::Machine m8;
    std::vector<i32> cs, rk, ps, H, srt;   // per chunk: counts, ranks, sort cursors; run sizes; sorted indices
    std::vector<g8::Cursor> cur;       // direct path: per-weight cursors
    alignas(64) std::atomic<int> ready{0};
    char pad_[60];
    const Record* rec = nullptr; const i32* rr = nullptr; const i32* dw = nullptr; std::atomic<i32>* done = nullptr;
    i32 D = 0; int used = 0; bool pipe = false;
    double t[3] = {0, 0, 0};
};

static inline void backoff(int& spins) {      // polite wait: pauses, then sched_yield (or 20 us naps if SPIN_ROUNDS < 0)
    if (SPIN_ROUNDS < 0) { timespec ts{0, 20000}; nanosleep(&ts, nullptr); return; }
    if (++spins > SPIN_ROUNDS) sched_yield(); else for (int z = 0; z < 32; ++z) _mm_pause();
}
static inline void wait_runs(const std::atomic<i32>* done, i32& seen, i32 need) {   // acquire: runs < need final
    int spins = 0;
    while (seen < need) { seen = done->load(std::memory_order_acquire); if (seen < need) backoff(spins); }
}
static inline size_t find_rec(const Record* rec, const i32* rr, size_t s, i32 target) {
    size_t lo = (size_t)rr[s], hi = (size_t)rr[s + 1];
    while (hi - lo > 1) { const size_t mid = (lo + hi) / 2; if (rec[mid].off <= target) lo = mid; else hi = mid; }
    return lo;
}
// Items idx[0..n) are the run-s items of global ranks rank, rank+1, ... (weight w): write their bins.
template <bool INB>
static inline void expand_seg(const Record* rec, const i32* rr, size_t s, i32 rank, i32 w, const i32* idx, i32 n,
                              i32* bin, i32* ib) {
    const i32 target = rec[rr[s]].off + rank;
    size_t k = find_rec(rec, rr, s, target);
    u32 pos = (u32)(target - rec[k].off);
    for (i32 j = 0; j < n; ++k, pos = 0) {
        const Record& R = rec[k];
        const i32 take = (i32)std::min<u32>((u32)((R.hi - R.lo) * R.q) - pos, (u32)(n - j));
        const i32* x = idx + j;
        if (R.q == 1) {
            for (i32 t = 0; t < take; ++t) { bin[x[t]] = R.lo + (i32)pos + t; if (INB) ib[x[t]] = R.base; }
        } else {
            i32 b = R.lo + (i32)(pos / (u32)R.q), r = (i32)(pos % (u32)R.q);
            for (i32 t = 0; t < take; ++t) {
                bin[x[t]] = b;
                if (INB) ib[x[t]] = R.base + r * w;
                if (++r == R.q) { r = 0; ++b; }
            }
        }
        j += take;
    }
}

template <typename T, bool INB>
static i64 pack_dense(WS& ws, const T* off, i32 N, i32 C, int oversize, i32* bin, i32* ib, int P, int mode,
                      int machine) {
    const size_t W = (size_t)C + 2;
    ws.H.resize(W);
    ws.cs.resize(W * (size_t)P);
    ws.rk.resize(W * (size_t)P);
    ws.ps.resize(W * (size_t)P);
    ws.ready.store(0, std::memory_order_relaxed);
    int bad_neg = 0, bad_over = 0;
    i32 nb = 0, D = 0;
    double t0 = now(), t1 = 0, t2 = 0;
    #pragma omp parallel num_threads(P)
    {
        const int c = omp_get_thread_num(), K = omp_get_num_threads();
        auto bnd = [&](int x) -> i32 {        // chunk 0 (machine thread) gets N/3, N/6, N/(4K) for K = 2, 3, >= 4
            if (x == 0) return 0;
            if (x >= K) return N;
            const i64 n0 = K == 1 ? N : K == 2 ? (i64)N / 3 : K == 3 ? (i64)N / 6 : CHUNK0_DIV ? (i64)N / (CHUNK0_DIV * K) : 0;
            return (i32)(n0 + ((i64)N - n0) * (x - 1) / (K - 1));
        };
        const i32 a = bnd(c), b = bnd(c + 1);
        i32* h = ws.cs.data() + W * (size_t)c;
        i32* rk = ws.rk.data() + W * (size_t)c;
        std::memset(h, 0, sizeof(i32) * W);
        int neg = 0, over = 0;
        for (i32 i = a; i < b; ++i) {
            const i64 d = (i64)off[i + 1] - (i64)off[i];
            if ((u64)d <= (u64)C) ++h[d]; else { neg |= d < 0; over |= d > C; }
        }
        if (neg) {
            #pragma omp atomic write
            bad_neg = 1;
        }
        if (over) {
            #pragma omp atomic write
            bad_over = 1;
        }
        #pragma omp barrier
        const bool ok = !bad_neg && (!bad_over || oversize);   // stable after the barrier
        if (ok && c == 0) {                   // ---- machine thread: runs (sum of the chunk histograms), machine
            t1 = now();
            i32* H = ws.H.data();
            std::memcpy(H, h, sizeof(i32) * W);
            for (int cc = 1; cc < K; ++cc) { const i32* hc = ws.cs.data() + W * (size_t)cc; for (size_t v = 0; v < W; ++v) H[v] += hc[v]; }
            g4::Machine& m4 = ws.m4;
            m4.dw.clear(); m4.dn.clear();
            for (i32 v = C; v >= 1; --v) if (H[v]) { m4.dw.push_back(v); m4.dn.push_back(H[v]); }
            D = (i32)m4.dw.size();
            ws.pipe = mode == 3 || (mode == 0 && K >= 8 && D >= PIPE_MIN_D && N <= (1 << 21));
            ws.used = machine ? machine : (g4::prefer_g4(m4.dw, m4.dn, C) ? 1 : 2);
            if (ws.used == 1) {
                m4.begin(C);
                ws.rec = reinterpret_cast<const Record*>(m4.rec.data()); ws.rr = m4.run_rec.data(); ws.done = &m4.done;
            } else {
                ws.m8.dw.assign(m4.dw.begin(), m4.dw.end()); ws.m8.dn.assign(m4.dn.begin(), m4.dn.end());
                ws.m8.begin(C);
                ws.rec = ws.m8.rec.data(); ws.rr = ws.m8.run_rec.data(); ws.done = &ws.m8.done;
            }
            ws.dw = m4.dw.data(); ws.D = D;
            ws.ready.store(1, std::memory_order_release);
            nb = ws.used == 1 ? m4.run_core(C) : ws.m8.run_core(C);
            t2 = now();
        }
        if (ok) {                             // ranks: rk_c[v] = sum_{c' < c} h_c'[v] (histograms are read-only now)
            std::memset(rk, 0, sizeof(i32) * W);
            for (int cc = 0; cc < c; ++cc) { const i32* hc = ws.cs.data() + W * (size_t)cc; for (size_t v = 0; v < W; ++v) rk[v] += hc[v]; }
            int spins = 0;
            while (ws.ready.load(std::memory_order_acquire) == 0) backoff(spins);
        }
        if (ok && ws.pipe) {                  // ---- chunk sort (overlaps the machine), then run-ordered expansion
            i32* srt = ws.srt.data() + a;
            i32* ps = ws.ps.data() + W * (size_t)c;
            ps[C + 1] = 0;
            for (i32 v = C, acc = 0; v >= 1; --v) { ps[v] = acc; acc += h[v]; }
            for (i32 i = a; i < b; ++i) {
                const i64 d = (i64)off[i + 1] - (i64)off[i];
                if (__builtin_expect((u64)(d - 1) < (u64)C, 1)) srt[ps[d]++] = i;
                else { bin[i] = d == 0 ? -1 : -2; if (INB) ib[i] = -1; }
            }
            // now v's segment is srt[ps[v+1], ps[v])
            const i32 D = ws.D;
            const Record* rec = ws.rec;
            const i32* rr = ws.rr;
            const i32* dw = ws.dw;
            i32 seen = 0;
            for (i32 s = 0; s < D; ++s) {
                const i32 v = dw[s], e = ps[v], s0 = ps[v + 1];
                if (e == s0) continue;
                wait_runs(ws.done, seen, s + 1);
                expand_seg<INB>(rec, rr, (size_t)s, rk[v], v, srt + s0, e - s0, bin, ib);
            }
        } else if (ok) {                      // ---- direct (G8 style): wait for the machine, cursors, index order
            const i32 D = ws.D;
            i32 seen = 0;
            wait_runs(ws.done, seen, D);
            const Record* rec = ws.rec;
            g8::Cursor* cur = ws.cur.data() + W * (size_t)c;
            for (i32 s = 0; s < D; ++s) {
                const i32 v = ws.dw[s];
                if (!h[v]) continue;
                const i32 target = rec[ws.rr[s]].off + rk[v];
                const size_t k = find_rec(rec, ws.rr, (size_t)s, target);
                cur[v] = g8::cursor_at(rec[k], (i32)k, (u32)(target - rec[k].off));
            }
            for (i32 i = a; i < b; ++i) {
                const i64 d = (i64)off[i + 1] - (i64)off[i];
                if (__builtin_expect((u64)(d - 1) < (u64)C, 1)) g8::cursor_step<INB>(cur[d], rec, (i32)d, bin + i, ib + i);
                else { bin[i] = d == 0 ? -1 : -2; if (INB) ib[i] = -1; }
            }
        }
    }
    ws.t[0] = t1 - t0; ws.t[1] = t2 - t1; ws.t[2] = now() - t2;
    if (bad_neg) return g8::E_NONMONO;
    if (bad_over && !oversize) return g8::E_OVERSIZE;
    return nb;
}

// mode: 0 auto (small path iff N <= C, else the guard above), 1 small, 2 direct, 3 pipelined.
// machine: 0 auto (g4::prefer_g4), 1 G4, 2 G8.  stats (int64[10]): T, D, nbins, path (1 small, 2 direct,
// 3 pipelined), threads, t_hist_ns, t_machine_ns, t_after_machine_ns, machine used.
template <typename T>
static i64 pack(WS& ws, const T* off, i64 N, i64 C, i32* bin, i32* ib, int oversize, int nthreads, int mode,
                int machine, i64* stats) {
    if (N < 0 || N > 0x7FFFFFFE || C < 1 || C > (1 << 26) || !bin || (N > 0 && !off) || mode < 0 || mode > 3 ||
        machine < 0 || machine > 2) return g8::E_BADARG;
    if (stats) for (int j = 0; j < 10; ++j) stats[j] = 0;
    if (N == 0) return 0;
    int P = nthreads > 0 ? nthreads : omp_get_max_threads();
    const i64 pcap = (N + g8::MIN_ITEMS_PER_THREAD - 1) / g8::MIN_ITEMS_PER_THREAD;
    if (nthreads <= 0 && P > pcap) P = (int)pcap;     // auto mode only: explicit thread counts are honoured
    if (P < 1) P = 1;
    const bool small = mode == 1 || (mode == 0 && N <= C);
    if (small) {
        const i64 r = g8::pack(ws.small, off, N, C, bin, ib, oversize, 1, 1, nullptr);
        if (stats) { stats[0] = (i64)ws.small.M.rec.size(); stats[1] = (i64)ws.small.M.dw.size(); stats[2] = r;
                     stats[3] = 1; stats[4] = 1; for (int j = 0; j < 3; ++j) stats[5 + j] = (i64)(ws.small.t[j] * 1e9);
                     stats[8] = 2; }
        return r;
    }
    const size_t W = (size_t)C + 2;
    if (ws.srt.size() < (size_t)N) ws.srt.resize((size_t)N);
    if (ws.cur.size() < W * (size_t)P) ws.cur.resize(W * (size_t)P);
    const i64 r = ib ? pack_dense<T, true>(ws, off, (i32)N, (i32)C, oversize, bin, ib, P, mode, machine)
                     : pack_dense<T, false>(ws, off, (i32)N, (i32)C, oversize, bin, ib, P, mode, machine);
    if (stats) {
        stats[0] = ws.used == 1 ? (i64)ws.m4.T : (i64)ws.m8.rec.size(); stats[1] = ws.D; stats[2] = r;
        stats[3] = ws.pipe ? 3 : 2; stats[4] = P;
        for (int j = 0; j < 3; ++j) stats[5 + j] = (i64)(ws.t[j] * 1e9);
        stats[8] = ws.used;
    }
    return r;
}
}  // namespace g10

extern "C" {
void* g10_ws_new() { return new g10::WS(); }
void g10_ws_free(void* p) { delete (g10::WS*)p; }
void g10_set_guard(int64_t pipe_min_d, int spin_rounds, int chunk0_div) {
    g10::PIPE_MIN_D = pipe_min_d; g10::SPIN_ROUNDS = spin_rounds; g10::CHUNK0_DIV = chunk0_div;
}
// offsets: N+1 entries (int64 if off_is_i64 else int32); inbin may be NULL; stats NULL or int64[10].
// Returns the bin count (>= 0) or -1 non-monotone / -2 oversize / -3 bad argument (nothing useful written).
int64_t g10_bfd_csr(void* ws, const void* offsets, int off_is_i64, int64_t N, int64_t C, int32_t* bin,
                    int32_t* inbin, int oversize, int nthreads, int mode, int machine, int64_t* stats) {
    if (!ws) return g8::E_BADARG;
    g10::WS& W = *(g10::WS*)ws;
    return off_is_i64 ? g10::pack(W, (const int64_t*)offsets, N, C, bin, inbin, oversize, nthreads, mode, machine, stats)
                      : g10::pack(W, (const int32_t*)offsets, N, C, bin, inbin, oversize, nthreads, mode, machine, stats);
}
}
#endif  // G10_PIPELINED_BFD_HPP
