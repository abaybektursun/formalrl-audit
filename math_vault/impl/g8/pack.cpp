// G8 CSR packing: per-weight record cursors, workspace, small path (radix sort), dense path (parallel histogram,
// machine overlapped with cursor setup, parallel expansion) and the dispatcher.
#pragma once
#include "machine.hpp"

namespace g8 {

// Per-weight record cursor: pos = items of record `k` already placed; floor(pos/q) = (pos*m) >> 63 exactly.
struct Cursor { u32 pos, cnt; i32 lo, k, q, base; u64 m; };
static inline u64 magic63(u32 q) { return q == 1 ? (1ull << 63) : ((1ull << 63) - 1) / q + 1; }
static inline Cursor cursor_at(const Record& R, i32 k, u32 pos) {
    return Cursor{pos, (u32)((R.hi - R.lo) * R.q), R.lo, k, R.q, R.base, magic63((u32)R.q)};
}
template <bool INB>
static inline void cursor_step(Cursor& c, const Record* rec, i32 w, i32* b, i32* ib) {
    u32 pos = c.pos;
    if (__builtin_expect(pos == c.cnt, 0)) {
        const Record& R = rec[++c.k];
        c.lo = R.lo; c.cnt = (u32)((R.hi - R.lo) * R.q); c.q = R.q; c.base = R.base; c.m = magic63((u32)R.q);
        pos = 0;
    }
    c.pos = pos + 1;
    const u32 j = (u32)(((unsigned __int128)pos * c.m) >> 63);
    *b = c.lo + (i32)j;
    if (INB) *ib = c.base + (i32)(pos - j * (u32)c.q) * w;
}

struct WS {
    std::vector<i32> hist, tab;
    std::vector<Cursor> cur;
    std::vector<u64> keys, tmp;
    Machine M;
    double t[4] = {0, 0, 0, 0};
};

// ---- small path: no O(C) work per call (the bucket array is persistent and cleaned lazily) -------------------
template <typename T, bool INB>
static i64 pack_small(WS& ws, const T* off, i32 N, i32 C, int oversize, i32* bin, i32* ib) {
    i32 nvalid = 0;
    int neg = 0, over = 0;
    for (i32 i = 0; i < N; ++i) {
        const i64 d = (i64)off[i + 1] - (i64)off[i];
        neg |= d < 0; over |= d > C;
        nvalid += (d >= 1 && d <= C);
    }
    if (neg) return E_NONMONO;
    if (over && !oversize) return E_OVERSIZE;
    const double t0 = now();
    ws.keys.resize((size_t)nvalid); ws.tmp.resize((size_t)nvalid);
    u64* a = ws.keys.data();
    u64* b = ws.tmp.data();
    i32 n = 0;
    for (i32 i = 0; i < N; ++i) {
        const i64 d = (i64)off[i + 1] - (i64)off[i];
        if (d >= 1 && d <= C) a[n++] = ((u64)(u32)(C - d) << 32) | (u32)i;
        else { bin[i] = d == 0 ? -1 : -2; if (INB) ib[i] = -1; }
    }
    for (int sh = 32; sh < 64 && ((u64)(u32)C >> (sh - 32)) != 0; sh += 8) {    // stable LSD radix, key C - w
        u32 cnt[257] = {0};
        for (i32 i = 0; i < n; ++i) ++cnt[((a[i] >> sh) & 255) + 1];
        for (int d = 0; d < 256; ++d) cnt[d + 1] += cnt[d];
        for (i32 i = 0; i < n; ++i) b[cnt[(a[i] >> sh) & 255]++] = a[i];
        std::swap(a, b);
    }
    Machine& M = ws.M;
    M.dw.clear(); M.dn.clear();
    for (i32 p = 0; p < n;) {
        const u64 hk = a[p] >> 32;
        i32 e = p + 1;
        while (e < n && (a[e] >> 32) == hk) ++e;
        M.dw.push_back(C - (i32)hk); M.dn.push_back(e - p);
        p = e;
    }
    const double t1 = now();
    M.begin(C);
    const i32 nb = M.run_core(C);
    const double t2 = now();
    for (const Record& R : M.rec) {
        i32 pp = R.off;
        for (i32 bb = R.lo; bb < R.hi; ++bb)
            for (i32 j = 0; j < R.q; ++j, ++pp) {
                const u32 idx = (u32)a[pp];
                bin[idx] = bb;
                if (INB) ib[idx] = R.base + j * R.w;
            }
    }
    ws.t[0] = t1 - t0; ws.t[1] = t2 - t1; ws.t[2] = now() - t2;
    return nb;
}

// ---- dense path: parallel histogram + rank tables, sequential machine, parallel cursor expansion ------------
template <typename T, bool INB>
static i64 pack_dense(WS& ws, const T* off, i32 N, i32 C, int oversize, i32* bin, i32* ib, int P) {
    const size_t W = (size_t)C + 1;
    ws.hist.resize(W);
    ws.tab.resize(W * (size_t)P);
    if (ws.cur.size() < W * (size_t)P) ws.cur.resize(W * (size_t)P);
    i32* hist = ws.hist.data();
    i32* tab = ws.tab.data();
    Machine& M = ws.M;
    int bad_neg = 0, bad_over = 0;
    i32 nb = 0;
    double t0 = now(), t1 = 0, t2 = 0;
    #pragma omp parallel num_threads(P)
    {
        const int c = omp_get_thread_num();
        const int K = omp_get_num_threads();             // == P unless the runtime refuses threads; then K < P
        // K >= 4: chunk 0 (thread 0 also runs the machine) gets 1/(4K) of the items, chunks 1..K-1 the rest
        auto bnd = [&](int x) -> i32 {
            if (K < 4) return (i32)((i64)N * x / K);      // 2-3 threads: equal chunks
            if (x == 0) return 0;
            const i64 n0 = (i64)N / (4 * K);
            return (i32)(n0 + ((i64)N - n0) * (x - 1) / (K - 1));
        };
        const i32 a = bnd(c), b = bnd(c + 1);
        i32* h = tab + W * (size_t)c;
        std::memset(h, 0, sizeof(i32) * W);
        int neg = 0, over = 0;
        for (i32 i = a; i < b; ++i) {
            const i64 d = (i64)off[i + 1] - (i64)off[i];
            if ((u64)d <= (u64)C) ++h[d];
            else { neg |= d < 0; over |= d > C; }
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
        #pragma omp for schedule(static)
        for (i32 v = 0; v <= C; ++v) {                    // h_c[v] <- rank of chunk c's first item of weight v
            i32 tot = 0;
            for (int cc = 0; cc < K; ++cc) {
                i32* hc = tab + W * (size_t)cc;
                const i32 x = hc[v];
                hc[v] = x ? tot : -1;
                tot += x;
            }
            hist[v] = tot;
        }
        const bool ok = !bad_neg && (!bad_over || oversize);   // stable after the barrier above
        #pragma omp single
        if (ok) {
            t1 = now();
            M.dw.clear(); M.dn.clear();
            for (i32 v = C; v >= 1; --v) if (hist[v]) { M.dw.push_back(v); M.dn.push_back(hist[v]); }
            M.begin(C);
        }
        // (barrier) Thread 0 runs the machine; the others set up their cursors run by run, trailing the machine's
        // published progress (overlap), then expand their own chunk.
        if (ok) {
            if (c == 0) { nb = M.run_core(C); t2 = now(); }
            Cursor* cur = ws.cur.data() + W * (size_t)c;
            const size_t D = M.dw.size();
            {
                const i32* hc = h;
                // raw pointers only: the vector headers in M are written by the machine thread (false sharing)
                const Record* rec = M.rec.data();          // capacity fixed by begin(): never reallocated
                const i32* rr = M.run_rec.data();
                const i32* dw = M.dw.data();
                i32 seen = 0, spins = 0;
                const i32 LAG = G8_LAG;
                for (size_t s = 0; s < D; ++s) {
                    const i32 v = dw[s];
                    if (hc[v] < 0) continue;
                    // trail the machine by >= 1024 runs (or wait for the end): never touch lines it is writing
                    while (seen <= (i32)s + LAG && seen < (i32)D) {
                        seen = M.done.load(std::memory_order_acquire);
                        if (seen <= (i32)s + LAG && seen < (i32)D) {   // yield: never starve the machine thread
                            if (++spins > 64) sched_yield(); else for (int z = 0; z < 32; ++z) _mm_pause();
                        }
                    }
                    const i32 target = rec[rr[s]].off + hc[v];
                    size_t lo = (size_t)rr[s], hi = (size_t)rr[s + 1];
                    while (hi - lo > 1) { const size_t mid = (lo + hi) / 2; if (rec[mid].off <= target) lo = mid; else hi = mid; }
                    cur[v] = cursor_at(rec[lo], (i32)lo, (u32)(target - rec[lo].off));
                }
                for (i32 i = a; i < b; ++i) {
                    const i64 d = (i64)off[i + 1] - (i64)off[i];
                    if (__builtin_expect((u64)(d - 1) < (u64)C, 1)) cursor_step<INB>(cur[d], rec, (i32)d, bin + i, ib + i);
                    else { bin[i] = d == 0 ? -1 : -2; if (INB) ib[i] = -1; }
                }
            }
        }
    }
    ws.t[0] = t1 - t0; ws.t[1] = t2 - t1; ws.t[2] = now() - t2;
    if (bad_neg) return E_NONMONO;
    if (bad_over && !oversize) return E_OVERSIZE;
    return nb;
}

template <typename T>
static i64 pack(WS& ws, const T* off, i64 N, i64 C, i32* bin, i32* ib, int oversize, int nthreads, int path,
                i64* stats) {
    if (N < 0 || N > 0x7FFFFFFE || C < 1 || C > (1 << 26) || !bin || (N > 0 && !off)) return E_BADARG;
    if (N == 0) { if (stats) { for (int j = 0; j < 12; ++j) stats[j] = 0; } return 0; }
    int P = nthreads > 0 ? nthreads : omp_get_max_threads();
    const i64 pcap = (N + MIN_ITEMS_PER_THREAD - 1) / MIN_ITEMS_PER_THREAD;
    if (nthreads <= 0 && P > pcap) P = (int)pcap;    // auto mode only: explicit thread counts are honoured
    if (P < 1) P = 1;
    const bool small = path == 1 || (path == 0 && SMALL_FACTOR * N <= C);
    i64 r;
    if (small) r = ib ? pack_small<T, true>(ws, off, (i32)N, (i32)C, oversize, bin, ib)
                      : pack_small<T, false>(ws, off, (i32)N, (i32)C, oversize, bin, ib);
    else r = ib ? pack_dense<T, true>(ws, off, (i32)N, (i32)C, oversize, bin, ib, P)
                : pack_dense<T, false>(ws, off, (i32)N, (i32)C, oversize, bin, ib, P);
    if (stats) {   // T, D, nbins, path(1 small / 2 dense), threads, t_sort_hist_ns, t_machine_ns, t_expand_ns
        stats[0] = (i64)ws.M.rec.size(); stats[1] = (i64)ws.M.dw.size(); stats[2] = r;
        stats[3] = small ? 1 : 2; stats[4] = small ? 1 : P;
        for (int j = 0; j < 3; ++j) stats[5 + j] = (i64)(ws.t[j] * 1e9);
    }
    return r;
}
}  // namespace g8
