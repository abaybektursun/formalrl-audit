// G8 core: types, constants, records, 64-ary successor bitmap and the interval state machine (declaration +
// inline helpers).  Out-of-line machine methods: machine.hpp.  Unity build: impl/g8_csr_is_bfd.cpp.
#pragma once
#include <algorithm>
#include <atomic>
#include <immintrin.h>
#include <sched.h>
#include <cstdint>
#include <cstring>
#include <vector>
#include <omp.h>

namespace g8 {
typedef int32_t i32;
typedef int64_t i64;
typedef uint32_t u32;
typedef uint64_t u64;

enum { E_NONMONO = -1, E_OVERSIZE = -2, E_BADARG = -3 };
static const i64 SMALL_FACTOR = 1;          // small path iff SMALL_FACTOR * N <= C           (bench: RESULTS.md s.5)
static const i64 MIN_ITEMS_PER_THREAD = 32768;  // auto thread cap: threads <= ceil(N / this)  (bench: section 4)
static inline double now() { return omp_get_wtime(); }
#ifndef G8_LAG
#define G8_LAG 1024                // cursor setup trails the machine by this many runs (bench: RESULTS.md s.3)
#endif
static int DEBUG_MACHINE = 0;   // tests: 1 heap only; 2 seg from run 0, hands over to heap mid-way; 3 seg only; 4 heap->seg mid-way

struct Record { i32 w, off, lo, hi, q, base; };  // positions off..off+(hi-lo)q-1 -> bin lo+(p-off)/q; base = C - r

// Hierarchical 64-ary bitmap: set / clear / smallest set index >= i.
struct Succ64 {
    int levels = 0;
    std::vector<u64> lv[6];
    void init(i64 n) {
        levels = 0;
        i64 m = n;
        do { m = (m + 63) / 64; lv[levels].assign((size_t)m + 1, 0); ++levels; } while (m > 1);
    }
    inline void set(i64 i) {
        for (int l = 0; l < levels; ++l) {
            u64& wd = lv[l][(size_t)(i >> 6)];
            const u64 old = wd;
            wd = old | (1ull << (i & 63));
            if (old) return;
            i >>= 6;
        }
    }
    inline void clear(i64 i) {
        for (int l = 0; l < levels; ++l) {
            u64& wd = lv[l][(size_t)(i >> 6)];
            wd &= ~(1ull << (i & 63));
            if (wd) return;
            i >>= 6;
        }
    }
    inline i64 next(i64 i) const {
        int l = 0;
        for (;;) {
            const i64 wi = i >> 6;
            if (wi >= (i64)lv[l].size()) return -1;
            const u64 m = lv[l][(size_t)wi] >> (i & 63);
            if (m) { i += __builtin_ctzll(m); break; }
            if (++l == levels) return -1;
            i = wi + 1;
        }
        while (l > 0) { --l; i = (i << 6) + __builtin_ctzll(lv[l][(size_t)i]); }
        return i;
    }
};

// Interval state machine (THM-G2 Lemma 2): bucket r = bin intervals [lo, hi) whose bins all have residual r, as a
// pairing heap keyed by lo (heap machine) or lo-sorted slices (segment machine); Succ64 marks non-empty buckets.
struct Machine {
    struct Node { i32 lo, hi, child, sib; };
    std::vector<i32> head, dw, dn, run_rec;
    std::vector<Node> pool;
    std::vector<i32> free_nodes;
    std::vector<Record> rec;
    Succ64 succ;
    i32 prepared_C = -1;
    alignas(64) std::atomic<i32> done{0};   // runs whose records are final (release-published every 128 runs)
    char pad_[60];
    struct Iv { i32 lo, hi; };
    std::vector<Iv> iv;                     // segment machine: append-only interval store
    std::vector<i32> sg_s, sg_e, sg_nx;     // segment = sorted-by-lo slice iv[s, e) of one bucket; nx = list link
    i64 heap_fallbacks = 0;
    inline i32 link(i32 a, i32 b) {
        Node* P = pool.data();
        if (P[b].lo < P[a].lo) std::swap(a, b);
        P[b].sib = P[a].child;
        P[a].child = b;
        return a;
    }
    inline i32 pop_min(i32 root) {
        Node* P = pool.data();
        i32 c = P[root].child;
        if (c < 0) return -1;
        if (P[c].sib < 0) return c;
        i32 list = -1;
        while (c >= 0) {
            i32 a = c;
            const i32 b = P[a].sib;
            if (b < 0) { P[a].sib = list; list = a; break; }
            c = P[b].sib;
            a = link(a, b);
            P[a].sib = list;
            list = a;
        }
        i32 res = list;
        list = P[res].sib;
        while (list >= 0) { const i32 nx = P[list].sib; res = link(res, list); list = nx; }
        return res;
    }
    inline i32 new_node(i32 lo, i32 hi) {
        i32 id;
        if (!free_nodes.empty()) { id = free_nodes.back(); free_nodes.pop_back(); }
        else { id = (i32)pool.size(); pool.push_back(Node()); }
        pool[id].lo = lo; pool[id].hi = hi;
        return id;
    }
    inline void put(i32 r, i32 id) {
        pool[id].child = -1;
        const i32 h = head[r];
        if (h < 0) { head[r] = id; succ.set(r); } else head[r] = link(h, id);
    }
    inline void emit(i32 w, i32& off, i32 lo, i32 hi, i32 q, i32 base) {
        rec.push_back(Record{w, off, lo, hi, q, base});
        off += (hi - lo) * q;
    }
    void prepare(i32 C) {
        if (prepared_C != C) { head.assign((size_t)C + 1, -1); succ.init((i64)C + 1); prepared_C = C; }
    }
    // Segment machine: bucket r = list of lo-sorted slices of `iv`.  A visit merges the bucket's slices (if > 1)
    // into one, then drains it front to back; the fully served prefix moves to bucket r mod w as ONE slice (O(1)),
    // so a full visit costs a sequential read + a record write instead of a heap pop + push.
    inline void push_seg(i64 r, i32 a, i32 e) {
        const i32 g = (i32)sg_s.size();
        sg_s.push_back(a); sg_e.push_back(e); sg_nx.push_back(head[r]);
        if (head[r] < 0) succ.set(r);
        head[r] = g;
    }
    inline void add_iv(i64 r, i32 lo, i32 hi) {
        const i32 g = head[r], n = (i32)iv.size();
        iv.push_back(Iv{lo, hi});
        if (g >= 0 && sg_e[g] == n && iv[n - 1].lo < lo) ++sg_e[g];   // extends a slice ending at the store's end
        else push_seg(r, n, n + 1);
    }
    i32 merge(i64 r);                                    // machine.hpp
    bool drain_multi(i64 r, i32 w, i32 q, i32 rm, i32 base, i32 wmin, i32& rem, i32& off);
    bool run_seg(i32 C, size_t& s, i32& nb, i32& off);  // false: merge budget exceeded -> heap
    void to_heap();                                      // segment state -> pairing heaps
    inline void new_bins(i32 C, i32 w, i32 rem, i32 wmin, i32& nb, i32& off, bool seg) {
        const i32 q = C / w, rm = C - q * w, f = rem / q, k = rem - f * q;
        if (f) {
            emit(w, off, nb, nb + f, q, 0);
            if (rm >= wmin) { if (seg) add_iv(rm, nb, nb + f); else put(rm, new_node(nb, nb + f)); }
            nb += f;
        }
        if (k) {
            emit(w, off, nb, nb + 1, k, 0);
            if (C - k * w >= wmin) { if (seg) add_iv(C - k * w, nb, nb + 1); else put(C - k * w, new_node(nb, nb + 1)); }
            nb += 1;
        }
    }
    void to_seg();                                       // pairing heaps -> one slice per bucket
    void run_heap(i32 C, size_t& s, i32& nb, i32& off, bool sw);
    // dw (descending) / dn set by the caller.  Fills rec / run_rec, returns the bin count.  rec never reallocates
    // during a run (capacity reserved from THM-G2 claim 3), so expanders may read published runs concurrently.
    void begin(i32 C) {                                  // reserve so that rec / run_rec never move during a run
        const size_t D = dw.size();
        i64 nv = 0;
        for (size_t s = 0; s < D; ++s) nv += dn[s];
        int L = 1;
        while ((1ll << L) <= (i64)C) ++L;
        rec.clear();
        rec.reserve((size_t)std::min<i64>(nv, (i64)D * (2 * L + 1)) + 2);
        run_rec.assign(D + 1, 0);
        done.store(0, std::memory_order_relaxed);
    }
    i32 run_core(i32 C, int use_heap = 0) {             // call begin(C) first
        const size_t D = dw.size();
        prepare(C);
        pool.clear(); pool.reserve(2 * D + 2); free_nodes.clear();
        iv.clear(); sg_s.clear(); sg_e.clear(); sg_nx.clear();
        size_t s = 0;
        i32 nb = 0, off = 0;
        const int dm = use_heap ? 1 : DEBUG_MACHINE;
        if (dm != 2 && dm != 3) run_heap(C, s, nb, off, dm != 1);      // adaptive: heap until the first dense sweep
        if (s < D) {
            if (dm != 2 && dm != 3) to_seg();
            if (!run_seg(C, s, nb, off)) run_heap(C, s, nb, off, false);
        }
        for (i64 r = succ.next(0); r >= 0; r = succ.next(r + 1)) { head[r] = -1; succ.clear(r); }
        return nb;
    }
    inline size_t find_record(size_t s, i32 p) const {          // record of run s containing sorted position p
        size_t lo = (size_t)run_rec[s], hi = (size_t)run_rec[s + 1];
        while (hi - lo > 1) { const size_t mid = (lo + hi) / 2; if (rec[mid].off <= p) lo = mid; else hi = mid; }
        return lo;
    }
};
}  // namespace g8
