// G4 -- phase-split IS-BFD interval state machine (stack + filling buckets), bit-exact with THM-G2 / G8.
//
// Same contract as g8::Machine: set dw (distinct weights, descending) and dn (multiplicities), call begin(C),
// then run_core(C) -> bin count; records rec[0..T) are identical to G8's (and to verify/g2_bfd_ref.py's
// interval_sweep_records).  Record layout = g8::Record: positions off..off+(hi-lo)q-1 -> bin lo+(p-off)/q.
//
// Structure (notes/coord-4/g4_notes.md).  A full visit in run w moves an interval to residual r mod w < w and all
// later runs have weight < w, while bucket r is only read by runs with weight <= r.  So every bucket is first
// FILLED (by full-visit batches, never read) and then DRAINED (read; it then only receives single split pieces
// whose key is below everything still unread).  Hence:
//   * filling buckets r < w: unsorted lists of lo-sorted batches in an append-only log, nothing ordered;
//   * all readable intervals: ONE stack sorted by (r, lo), minimum on top.  When the weight drops from w' to w,
//     the filling buckets in [w, w') are sorted once (impl/g4_fast_sort.hpp: shape-adaptive merge/radix) and
//     pushed on top; a run pops in exactly REF-BFD's visiting order (residual asc, bin asc), and the at most one
//     split piece per run (residual in [w, r)) is pushed back on top, which keeps the stack sorted.
// No successor query, no heap: a full visit is one pop, one record write, one log append.
#pragma once
#include <atomic>
#include "g4_fast_sort.hpp"

namespace g4 {
typedef int64_t i64;

struct Record { i32 w, off, lo, hi, q, base; };   // = g8::Record; base = C - residual before the visit

static inline u64 pk(i32 lo, i32 hi) { return ((u64)(u32)lo << 32) | (u32)hi; }   // u64 order = lo order
static inline i32 plo(u64 x) { return (i32)(x >> 32); }
static inline i32 phi(u64 x) { return (i32)(u32)x; }

// Zero-regression guard (benchmarks/g4_machine/RESULTS.md, "auto"): both machines are exact; G8's default machine is
// faster only (a) for tiny D at large C (G4 scans an O(C/64) bitmap; microseconds) and (b) on dense histograms
// (D >= 0.45 min(C, N)) with
// items in all three ranges (<= C/4, (C/4, C/2], > C/2) whose small-item volume roughly equals the free space of the
// big-item bins (rho in [0.8, 1.2], uniform-1..C-like): the balanced fill leaves many near-empty bins whose residuals
// r mod w reach the same small buckets one interval per run.  All features are read off the histogram.
static inline bool prefer_g4(const std::vector<i32>& dw, const std::vector<i32>& dn, i32 C) {
    const i64 D = (i64)dw.size();
    if (256 * D < C) return false;
    i64 n = 0, big = 0, mid = 0, free_big = 0, vol_small = 0;
    for (size_t s = 0; s < dw.size(); ++s) {
        const i64 v = dw[s], k = dn[s];
        n += k;
        if (2 * v > C) { big += k; free_big += k * (C - v); }
        else { vol_small += k * v; if (4 * v > C) mid += k; }
    }
    const i64 small = n - big - mid;
    const bool balanced = 10 * vol_small >= 8 * free_big && 10 * vol_small <= 12 * free_big;
    return !(20 * D >= 9 * std::min<i64>(C, n) && 100 * mid >= 15 * n && 100 * small >= 15 * n && balanced);
}

struct Machine {
    std::vector<i32> dw, dn, run_rec;         // input runs; run_rec[s] = first record of run s
    std::vector<Record> rec;                  // rec[0..T): capacity = THM-G2 bound, so it never moves mid-run
    i32 T = 0;
    alignas(64) std::atomic<i32> done{0};     // runs whose records are final (release-published every 128 runs)
    char pad_[60];
    // Filling bucket: <= 3 inline intervals (read by the sequential transition scan: no extra cache miss), then a
    // list of lo-sorted batches of the append-only log.
    struct Bk { u64 v[3]; i32 head, n; };
    struct Bt { i32 s, e, nx; };              // batch = log[s, e), lo ascending; nx = older batch
    std::vector<Bk> bk_;
    std::vector<u64> bits;                    // flat bitmap of non-empty filling buckets
    std::vector<Bt> bt_;
    std::vector<i32> gr_, gs_;                // stack groups: residual, first slot
    std::vector<u64> log_, st_, ta_, tb_;     // batch log; draining stack (packed lo|hi); merge temps
    std::vector<Run> runs;
    i32 prepared_C = -1;
    Record* R = nullptr; u64 *L = nullptr, *S = nullptr; Bk* bk = nullptr; Bt* bt = nullptr;   // run-time raw state
    i32 *gr = nullptr, *gs = nullptr; i32 nl = 0, nbat = 0, sp = 0, ng = 0;
    static constexpr Bk EMPTY = Bk{{0, 0, 0}, -1, 0};

    void prepare(i32 C) {
        if (prepared_C != C) { bk_.assign((size_t)C + 1, EMPTY); bits.assign(((size_t)C >> 6) + 2, 0); prepared_C = C; }
        bk = bk_.data();
    }
    void begin(i32 C) {
        const size_t D = dw.size();
        i64 nv = 0;
        for (size_t s = 0; s < D; ++s) nv += dn[s];
        int Lg = 1;
        while ((1ll << Lg) <= (i64)C) ++Lg;
        const size_t tb = (size_t)std::min<i64>(nv, (i64)D * (2 * Lg + 1)) + 4;   // THM-G2 claim 3
        R = grow(rec, tb);
        L = grow(log_, tb + 2 * D + 4);       // full visits + f-pieces + new-bin intervals
        bt = grow(bt_, tb + 2 * D + 4);
        S = grow(st_, 2 * D + 8);             // alive intervals <= 2D (THM-G2 Lemma 2)
        gr = grow(gr_, 2 * D + 8); gs = grow(gs_, 2 * D + 8);
        run_rec.assign(D + 1, 0);
        T = 0;
        done.store(0, std::memory_order_relaxed);
    }
    inline void emit(i32 w, i32& off, i32 lo, i32 hi, i32 q, i32 base) {
        R[T++] = Record{w, off, lo, hi, q, base};
        off += (hi - lo) * q;
    }
    inline void add_batch(i32 r, i32 a, i32 e) {   // log[a, e) (lo ascending, e = nl) joins filling bucket r
        Bk& b = bk[r];
        const i32 c = e - a;
        if (b.n == 0 && b.head < 0) bits[(size_t)r >> 6] |= 1ull << (r & 63);
        if (b.head < 0 && b.n + c <= 3) {          // inline; the log slots are reclaimed
            for (i32 j = 0; j < c; ++j) b.v[b.n + j] = L[a + j];
            b.n += c; nl = a;
            return;
        }
        if (b.head >= 0 && bt[b.head].e == a && L[a - 1] < L[a]) { bt[b.head].e = e; return; }   // extends newest batch
        bt[nbat] = Bt{a, e, b.head}; b.head = nbat++;
    }
    inline void push_one(i32 r, u64 v) { gr[ng] = r; gs[ng++] = sp; S[sp++] = v; }
    inline void transition(i32 r) {                // filling bucket r -> top of the stack, lo descending
        Bk& b = bk[r];
        gr[ng] = r; gs[ng++] = sp;
        u64* o = S + sp;
        const i32 ni = b.n;
        if (ni > 1) {                              // sort the inline intervals ascending (<= 3)
            u64* v = b.v;
            if (v[1] < v[0]) std::swap(v[0], v[1]);
            if (ni == 3) { if (v[2] < v[1]) std::swap(v[1], v[2]); if (v[1] < v[0]) std::swap(v[0], v[1]); }
        }
        if (b.head < 0) { for (i32 j = ni - 1; j >= 0; --j) *o++ = b.v[j]; }   // inline only
        else {
            runs.clear();
            i32 m = ni;
            if (ni) runs.push_back(Run{b.v, ni});
            for (i32 h = b.head; h >= 0; h = bt[h].nx) { runs.push_back(Run{L + bt[h].s, bt[h].e - bt[h].s}); m += bt[h].e - bt[h].s; }
            o = sort_runs(runs.data(), runs.size(), (size_t)m, o, ta_, tb_);
        }
        b = EMPTY;
        sp = (i32)(o - S);
    }
    inline void new_bins(i32 C, i32 w, i32 rem, i32 wmin, i32& nb, i32& off) {   // stack is empty here
        const i32 q = C / w, rm = C - q * w, f = rem / q, k = rem - f * q;
        if (f) {
            emit(w, off, nb, nb + f, q, 0);
            if (rm >= wmin) { L[nl++] = pk(nb, nb + f); add_batch(rm, nl - 1, nl); }
            nb += f;
        }
        if (k) { emit(w, off, nb, nb + 1, k, 0); push_one(C - k * w, pk(nb, nb + 1)); nb += 1; }
    }
    i32 run_core(i32 C) {                          // call begin(C) first
        const size_t D = dw.size();
        prepare(C);
        nl = 0; nbat = 0; sp = 0; ng = 0;
        const i32 wmin = D ? dw[D - 1] : 1;
        i32 nb = 0, off = 0, prev = C + 1;
        for (size_t s = 0; s < D; ++s) {
            const i32 w = dw[s];
            i32 rem = dn[s];
            for (i32 wi = (prev - 1) >> 6; wi >= (w >> 6); --wi) {     // filling buckets in [w, prev): descending
                u64 m = bits[wi];
                if (!m) continue;
                const i32 lo_b = (w >> 6) == wi ? (w & 63) : 0;
                m &= ~0ull << lo_b;                                 // keep bits >= w (bits >= prev are clear)
                while (m) {
                    const int b = 63 - __builtin_clzll(m);
                    m ^= 1ull << b;
                    bits[wi] ^= 1ull << b;
                    transition(wi * 64 + b);
                }
            }
            prev = w;
            while (ng > 0) {                       // pop in (residual, lo) order
                const i32 r = gr[ng - 1], g0 = gs[ng - 1];
                const i32 q = r < 2 * w ? 1 : r / w, rm = r - q * w, base = C - r, n0 = nl;
                i32 pr = -1, plo_ = 0;            // partial-bin piece (residual, bin), if the run split a bin
                while (sp > g0) {
                    const u64 v = S[sp - 1];
                    const i32 lo = plo(v), hi = phi(v);
                    const i64 cap = (i64)(hi - lo) * q;
                    if (cap > rem) {               // run ends inside this interval: <= 3 pieces
                        const i32 f = rem / q, k = rem - f * q, mid = lo + f + (k ? 1 : 0);
                        if (f) { emit(w, off, lo, lo + f, q, base); L[nl++] = pk(lo, lo + f); }
                        if (k) { emit(w, off, lo + f, lo + f + 1, k, base); pr = r - k * w; plo_ = lo + f; }
                        if (mid < hi) S[sp - 1] = pk(mid, hi); else --sp;
                        rem = 0;
                        break;
                    }
                    emit(w, off, lo, hi, q, base);
                    rem -= (i32)cap;
                    L[nl++] = v;
                    --sp;
                    if (rem == 0) break;
                }
                if (nl > n0) { if (rm >= wmin) add_batch(rm, n0, nl); else nl = n0; }
                if (sp == g0) --ng;
                if (pr >= 0) push_one(pr, pk(plo_, plo_ + 1));   // key (r - k w, .) < every unread key
                if (rem == 0) break;
            }
            if (rem > 0) new_bins(C, w, rem, wmin, nb, off);
            run_rec[s + 1] = T;                    // published together with the run's records
            if (((s + 1) & 127) == 0 || s + 1 == D) done.store((i32)s + 1, std::memory_order_release);
        }
        for (i32 wi = 0; wi <= ((prev - 1) >> 6) && prev > 0; ++wi)    // reset leftover filling buckets
            for (u64 m = bits[wi]; m; m &= m - 1) bk[wi * 64 + __builtin_ctzll(m)] = EMPTY;
        std::fill(bits.begin(), bits.begin() + (((size_t)std::max(prev, 1) - 1) >> 6) + 1, 0ull);
        return nb;
    }
};
}  // namespace g4
