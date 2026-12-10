// G2 — bit-exact Best-Fit-Decreasing (BFD) with integer weights in {1..C}.
//
// Reference semantics (REF-BFD, notes/coord-4/SPEC.md): items sorted by (weight desc, original index asc);
// each item goes to the bin of minimum residual >= w, ties to the smallest bin index, else a new bin.
//
// Variants (all must produce the identical bin[] array):
//   ref_set       std::set<pair<residual,bin>> ...................................... baseline 1
//   ref_segtree   segment tree over residual values 0..C + per-residual min-heap of bins  baseline 2
//   is_seq        IS-BFD (algorithm A1): counting sort, interval state machine, expansion
//   is_par        IS-BFD with OpenMP: parallel stable counting sort + parallel expansion
//   is_small      IS-BFD with no per-call O(C) term: LSD radix sort + lazily cleaned bucket machine (small-N guard)
//   is_auto       is_small if 4 N < C else is_seq
//   is_sparse     IS-BFD on a std::map keyed by (residual, lo): no O(C) memory at all
//   is_fused      IS-BFD without the order[] permutation: histogram pass + per-weight record cursors
//   is_fused_par  OpenMP version of is_fused
//
// Driver modes: fuzz (all variants vs a literal REF-BFD), grid (timings, one JSON line per row),
// small (small-N table), dump / file (exchange instances with the Python reference verify/g2_bfd_ref.py).
//
// Build: g++ -O3 -march=native -std=c++17 -fopenmp bfd.cpp -o bfd      (see build.sh)

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>
#include <omp.h>

typedef int32_t i32;
typedef int64_t i64;
typedef uint32_t u32;
typedef uint64_t u64;
typedef uint8_t u8;

static inline double now() { return omp_get_wtime(); }

// ------------------------------------------------------------------------------------------------
// sorting: order[p] = original index of the item at sorted position p, key (weight desc, index asc)
// ------------------------------------------------------------------------------------------------
// Stable counting sort, O(N + C).  hist and start have C+2 entries.  hist[v] = multiplicity of v.
static void counting_sort_desc(const i32* w, i32 N, i32 C, i32* hist, i32* start, i32* order) {
    std::memset(hist, 0, sizeof(i32) * (size_t)(C + 2));
    for (i32 i = 0; i < N; ++i) ++hist[w[i]];
    i32 run = 0;
    for (i32 v = C; v >= 1; --v) { start[v] = run; run += hist[v]; }
    for (i32 i = 0; i < N; ++i) order[start[w[i]]++] = i;
}

// Comparison sort, O(N log N), no O(C) term.  keys[p] = (C - w) << 32 | index, ascending.
static void comparison_sort_desc(const i32* w, i32 N, i32 C, std::vector<u64>& keys) {
    keys.resize((size_t)N);
    for (i32 i = 0; i < N; ++i) keys[i] = ((u64)(u32)(C - w[i]) << 32) | (u32)i;
    std::sort(keys.begin(), keys.end());
}

// LSD radix sort (base 256) of the same packed keys: O(N * ceil(bits(C)/8) + 256), no O(C) term, stable.
static void radix_sort_desc(const i32* w, i32 N, i32 C, std::vector<u64>& keys, std::vector<u64>& tmp) {
    keys.resize((size_t)N);
    tmp.resize((size_t)N);
    for (i32 i = 0; i < N; ++i) keys[i] = ((u64)(u32)(C - w[i]) << 32) | (u32)i;
    u64* a = keys.data();
    u64* b = tmp.data();
    int passes = 0;
    for (int shift = 32; shift < 64 && ((u64)(u32)C >> (shift - 32)) != 0; shift += 8) {
        u32 cnt[257] = {0};
        for (i32 i = 0; i < N; ++i) ++cnt[((a[i] >> shift) & 255) + 1];
        for (int d = 0; d < 256; ++d) cnt[d + 1] += cnt[d];
        for (i32 i = 0; i < N; ++i) b[cnt[(a[i] >> shift) & 255]++] = a[i];
        std::swap(a, b);
        ++passes;
    }
    if (passes & 1) keys.swap(tmp);
}

// ------------------------------------------------------------------------------------------------
// baseline 1: std::set<pair<residual, bin>>
// ------------------------------------------------------------------------------------------------
struct RefSetWS {
    std::vector<i32> hist, start, order;
    std::vector<u64> keys, tmp;
    double t_sort = 0, t_pack = 0;
};

// sort_mode: 0 = counting sort, 1 = std::sort, 2 = LSD radix sort
static i32 ref_set(const i32* w, i32 N, i32 C, i32* bin, RefSetWS& ws, int sort_mode) {
    double t0 = now();
    ws.order.resize((size_t)N);
    i32* order = ws.order.data();
    if (sort_mode) {
        if (sort_mode == 1) comparison_sort_desc(w, N, C, ws.keys);
        else radix_sort_desc(w, N, C, ws.keys, ws.tmp);
        for (i32 p = 0; p < N; ++p) order[p] = (i32)(u32)ws.keys[p];
    } else {
        ws.hist.resize((size_t)C + 2);
        ws.start.resize((size_t)C + 2);
        counting_sort_desc(w, N, C, ws.hist.data(), ws.start.data(), order);
    }
    double t1 = now();
    i32 nb = 0;
    {
        const i32 wmin = N ? w[order[N - 1]] : 1;       // bins with residual < wmin can never be used again
        std::set<std::pair<i32, i32>> S;                // (residual, bin)
        for (i32 p = 0; p < N; ++p) {
            const i32 i = order[p], wi = w[i];
            auto it = S.lower_bound(std::make_pair(wi, (i32)-1));
            i32 b;
            if (it == S.end()) {
                b = nb++;
                if (C - wi >= wmin) S.emplace(C - wi, b);
            } else {
                const i32 r = it->first - wi;
                b = it->second;
                if (r >= wmin) {                        // re-key the node in place (no malloc/free)
                    auto nh = S.extract(it);
                    nh.value() = std::make_pair(r, b);
                    S.insert(std::move(nh));
                } else {
                    S.erase(it);
                }
            }
            bin[i] = b;
        }
    }                                                   // set destruction is part of the timed cost
    double t2 = now();
    ws.t_sort = t1 - t0;
    ws.t_pack = t2 - t1;
    return nb;
}

// ------------------------------------------------------------------------------------------------
// baseline 2: segment tree over residual values + per-residual min-heap of bin indices
// ------------------------------------------------------------------------------------------------
struct SegWS {
    std::vector<i32> hist, start, order;
    std::vector<u8> tree;                    // tree[node] = 1 iff some residual below node has a bin
    std::vector<std::vector<i32>> heaps;     // heaps[r] = min-heap of the bins with residual r
    std::vector<i32> touched;
    double t_sort = 0, t_pack = 0;
};

static i32 ref_segtree(const i32* w, i32 N, i32 C, i32* bin, SegWS& ws) {
    double t0 = now();
    ws.order.resize((size_t)N);
    ws.hist.resize((size_t)C + 2);
    ws.start.resize((size_t)C + 2);
    i32* order = ws.order.data();
    counting_sort_desc(w, N, C, ws.hist.data(), ws.start.data(), order);
    double t1 = now();
    i32 size = 1;
    while (size < C + 1) size <<= 1;
    ws.tree.assign((size_t)2 * size, 0);
    if ((i32)ws.heaps.size() != C + 1) ws.heaps.assign((size_t)C + 1, std::vector<i32>());
    ws.touched.clear();
    u8* t = ws.tree.data();
    std::vector<i32>* heaps = ws.heaps.data();
    const i32 wmin = N ? w[order[N - 1]] : 1;
    i32 nb = 0;
    for (i32 p = 0; p < N; ++p) {
        const i32 i = order[p], wi = w[i];
        // smallest residual r >= wi with a bin: leftmost non-empty leaf in [wi, size)
        i32 r = -1;
        {
            i32 n = wi + size;
            if (t[n]) {
                r = wi;
            } else {
                bool found = false;
                while (n > 1) {
                    if (!(n & 1) && t[n + 1]) { ++n; found = true; break; }
                    n >>= 1;
                }
                if (found) {
                    while (n < size) { n <<= 1; if (!t[n]) ++n; }
                    r = n - size;
                }
            }
        }
        i32 b;
        if (r < 0) {
            b = nb++;
            r = C;
        } else {
            std::vector<i32>& h = heaps[r];
            std::pop_heap(h.begin(), h.end(), std::greater<i32>());
            b = h.back();
            h.pop_back();
            if (h.empty()) {
                i32 n = r + size;
                t[n] = 0;
                for (n >>= 1; n >= 1; n >>= 1) {
                    if (t[2 * n] | t[2 * n + 1]) break;
                    t[n] = 0;
                }
            }
        }
        r -= wi;
        if (r >= wmin) {
            std::vector<i32>& h = heaps[r];
            if (h.empty()) {
                ws.touched.push_back(r);
                for (i32 n = r + size; n >= 1 && !t[n]; n >>= 1) t[n] = 1;
            }
            h.push_back(b);
            std::push_heap(h.begin(), h.end(), std::greater<i32>());
        }
        bin[i] = b;
    }
    for (i32 r : ws.touched) heaps[r].clear();          // restore the "all heaps empty" invariant
    double t2 = now();
    ws.t_sort = t1 - t0;
    ws.t_pack = t2 - t1;
    return nb;
}

// ------------------------------------------------------------------------------------------------
// IS-BFD: records, successor structure, interval state machine
// ------------------------------------------------------------------------------------------------
struct Record { i32 w, off, lo, hi, q; };   // sorted positions off .. off+(hi-lo)*q-1 -> bin lo + (p-off)/q

struct Counters {
    i64 T = 0, D = 0, nbins = 0;
    i64 full_visits = 0, splits = 0, new_intervals = 0, succ_queries = 0, bucket_visits = 0;
    i64 heap_links = 0, max_alive = 0, max_new_per_sweep = 0;
};

// Hierarchical 64-ary bitmap over [0, n): set / clear / "smallest set index >= i" in O(log_64 n).
struct Succ64 {
    int levels = 0;
    std::vector<u64> lv[8];
    void init(i64 n) {
        levels = 0;
        i64 m = n;
        do {
            m = (m + 63) / 64;
            lv[levels].assign((size_t)m + 1, 0);        // one zero pad word
            ++levels;
        } while (m > 1);
    }
    size_t bytes() const {
        size_t b = 0;
        for (int l = 0; l < levels; ++l) b += lv[l].size() * 8;
        return b;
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
    inline i64 next(i64 i) const {                      // smallest set index >= i, or -1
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

// Interval state machine (A1 step ii).  Bucket r = pairing heap (keyed by lo) of intervals [lo,hi) of
// consecutive bin indices whose bins all have residual r; Succ64 marks the non-empty buckets.
struct ISMachine {
    struct Node { i32 lo, hi, child, sib; };
    std::vector<i32> head;                  // head[r] = root node of bucket r, or -1
    Succ64 succ;
    std::vector<Node> pool;
    std::vector<i32> free_nodes;
    std::vector<i32> dw, dn;                // distinct weights (descending) and their multiplicities
    std::vector<i32> run_rec;               // records of run s (weight dw[s]) are rec[run_rec[s] .. run_rec[s+1])
    std::vector<Record> rec;
    Counters ct;
    i64 alive = 0;

    inline i32 link(i32 a, i32 b) {
        Node* P = pool.data();
        if (P[b].lo < P[a].lo) std::swap(a, b);
        P[b].sib = P[a].child;
        P[a].child = b;
        ++ct.heap_links;
        return a;
    }
    inline i32 pop_min(i32 root) {          // returns the new root (or -1) after removing `root`
        Node* P = pool.data();
        i32 c = P[root].child;
        if (c < 0) return -1;
        if (P[c].sib < 0) return c;
        i32 list = -1;                      // pass 1: pair siblings left to right
        while (c >= 0) {
            i32 a = c;
            const i32 b = P[a].sib;
            if (b < 0) { P[a].sib = list; list = a; break; }
            c = P[b].sib;
            a = link(a, b);
            P[a].sib = list;
            list = a;
        }
        i32 res = list;                     // pass 2: meld right to left
        list = P[res].sib;
        while (list >= 0) {
            const i32 nx = P[list].sib;
            res = link(res, list);
            list = nx;
        }
        return res;
    }
    inline i32 new_node(i32 lo, i32 hi) {
        i32 id;
        if (!free_nodes.empty()) { id = free_nodes.back(); free_nodes.pop_back(); }
        else { id = (i32)pool.size(); pool.push_back(Node()); }
        pool[id].lo = lo;
        pool[id].hi = hi;
        ++alive;
        if (alive > ct.max_alive) ct.max_alive = alive;
        return id;
    }
    inline void put(i32 r, i32 id) {        // insert node id into bucket r
        pool[id].child = -1;
        const i32 h = head[r];
        if (h < 0) { head[r] = id; succ.set(r); }
        else head[r] = link(h, id);
    }
    inline void drop(i32 id) { free_nodes.push_back(id); --alive; }

    size_t state_bytes() const {
        return head.capacity() * sizeof(i32) + succ.bytes() + pool.capacity() * sizeof(Node) +
               free_nodes.capacity() * sizeof(i32) +
               (dw.capacity() + dn.capacity() + run_rec.capacity()) * sizeof(i32);
    }

    i32 prepared_C = -1;                    // head[] is all -1 and succ all zero for this C between runs

    // hist[v] = multiplicity of weight v (v = 1..C).  Fills rec, returns the number of bins.  O(C + T log T).
    i32 run(const i32* hist, i32 C) {
        dw.clear();
        dn.clear();
        for (i32 v = C; v >= 1; --v)
            if (hist[v]) { dw.push_back(v); dn.push_back(hist[v]); }
        return run_core(C);
    }

    // Same, with the distinct weights (descending) and multiplicities already in dw / dn.
    // O(T log T + D) per call once the O(C) workspace exists: the bucket array is cleaned lazily.
    i32 run_core(i32 C) {
        ct = Counters();
        alive = 0;
        const size_t D = dw.size();
        if (prepared_C != C) {
            head.assign((size_t)C + 1, -1);
            succ.init((i64)C + 1);
            prepared_C = C;
        }
        pool.clear();
        pool.reserve(2 * D + 2);
        free_nodes.clear();
        rec.clear();
        run_rec.resize(D + 1);
        const i32 wmin = D ? dw[D - 1] : 1;             // residuals < wmin are dead: not stored
        i32 nb = 0, off = 0;
        for (size_t s = 0; s < D; ++s) {
            const i32 w = dw[s];
            i32 rem = dn[s];
            i64 newiv = 0;
            run_rec[s] = (i32)rec.size();
            ++ct.succ_queries;
            i64 r = succ.next(w);
            while (r >= 0) {                            // existing bins, residual ascending
                ++ct.bucket_visits;
                const i32 q = (i32)(r / w), rm = (i32)(r - (i64)q * w);
                i32 h = head[r];
                for (;;) {                              // intervals of this bucket, lo ascending
                    const i32 lo = pool[h].lo, hi = pool[h].hi;
                    const i64 cap = (i64)(hi - lo) * q;
                    if (cap <= rem) {                   // full visit: interval moves to bucket r mod w
                        rec.push_back(Record{w, off, lo, hi, q});
                        off += (i32)cap;
                        rem -= (i32)cap;
                        ++ct.full_visits;
                        const i32 nh = pop_min(h);
                        if (rm >= wmin) put(rm, h); else drop(h);
                        h = nh;
                        if (h < 0 || rem == 0) break;
                    } else {                            // run ends inside this interval: split
                        const i32 f = rem / q, k = rem - f * q;
                        if (f) {
                            rec.push_back(Record{w, off, lo, lo + f, q});
                            off += f * q;
                            ++newiv;
                            if (rm >= wmin) put(rm, new_node(lo, lo + f));
                        }
                        if (k) {
                            rec.push_back(Record{w, off, lo + f, lo + f + 1, k});
                            off += k;
                            ++newiv;
                            put((i32)(r - (i64)k * w), new_node(lo + f, lo + f + 1));   // residual >= w
                        }
                        const i32 mid = lo + f + (k ? 1 : 0);
                        if (mid < hi) {
                            pool[h].lo = mid;           // untouched suffix: still the minimum of bucket r
                        } else {
                            const i32 nh = pop_min(h);
                            drop(h);
                            h = nh;
                            --newiv;
                        }
                        rem = 0;
                        ++ct.splits;
                        break;
                    }
                }
                head[r] = h;
                if (h < 0) succ.clear(r);
                if (rem == 0) break;
                ++ct.succ_queries;
                r = succ.next(r + 1);
            }
            if (rem > 0) {                              // open new bins
                const i32 q = C / w, rm = C - q * w;
                const i32 f = rem / q, k = rem - f * q;
                if (f) {
                    rec.push_back(Record{w, off, nb, nb + f, q});
                    off += f * q;
                    ++newiv;
                    if (rm >= wmin) put(rm, new_node(nb, nb + f));
                    nb += f;
                }
                if (k) {
                    rec.push_back(Record{w, off, nb, nb + 1, k});
                    off += k;
                    ++newiv;
                    if (C - k * w >= wmin) put(C - k * w, new_node(nb, nb + 1));
                    nb += 1;
                }
            }
            ct.new_intervals += newiv;
            if (newiv > ct.max_new_per_sweep) ct.max_new_per_sweep = newiv;
        }
        run_rec[D] = (i32)rec.size();
        ct.T = (i64)rec.size();
        ct.D = (i64)D;
        ct.nbins = nb;
        // restore the clean state: O(#non-empty buckets) when few are left, else one O(C) refill
        if (alive * 16 > (i64)C) {
            std::fill(head.begin(), head.end(), -1);
            succ.init((i64)C + 1);
        } else {
            for (i64 r = succ.next(0); r >= 0; r = succ.next(r + 1)) { head[r] = -1; succ.clear(r); }
        }
        return nb;
    }
    // index of the record of run s that contains sorted position p
    inline size_t find_record(size_t s, i32 p) const {
        size_t lo = (size_t)run_rec[s], hi = (size_t)run_rec[s + 1];
        while (hi - lo > 1) {
            const size_t mid = (lo + hi) / 2;
            if (rec[mid].off <= p) lo = mid; else hi = mid;
        }
        return lo;
    }
};

// Expansion (A1 step iii) of sorted positions [p0, p1), starting inside record ri.
static inline void expand_range(const Record* rec, size_t ri, i32 p0, i32 p1, const i32* order, i32* bin) {
    i32 p = p0;
    while (p < p1) {
        const Record& R = rec[ri++];
        const i32 q = R.q;
        const i32 d = p - R.off;                        // 0 except possibly for the first record
        i32 b = R.lo + d / q;
        i32 j = d % q;
        const i32 endp = std::min(p1, R.off + (R.hi - R.lo) * q);
        if (q == 1) {
            for (; p < endp; ++p, ++b) bin[order[p]] = b;
        } else {
            while (p < endp) {
                const i32 e = std::min(endp, p + (q - j));
                for (; p < e; ++p) bin[order[p]] = b;
                ++b;
                j = 0;
            }
        }
    }
}

struct ISWS {
    std::vector<i32> hist, start, order;
    std::vector<i32> chunk_tab;             // is_par / is_fused_par: per-chunk (C+2)-entry tables
    ISMachine M;
    double t_sort = 0, t_sm = 0, t_expand = 0;
    size_t workspace_bytes = 0;
    int threads_actual = 1;
};

// ---- is_seq: algorithm A1 ------------------------------------------------------------------------
static i32 is_seq(const i32* w, i32 N, i32 C, i32* bin, ISWS& ws) {
    double t0 = now();
    ws.hist.resize((size_t)C + 2);
    ws.start.resize((size_t)C + 2);
    ws.order.resize((size_t)N);
    counting_sort_desc(w, N, C, ws.hist.data(), ws.start.data(), ws.order.data());
    double t1 = now();
    const i32 nb = ws.M.run(ws.hist.data(), C);
    double t2 = now();
    expand_range(ws.M.rec.data(), 0, 0, N, ws.order.data(), bin);
    double t3 = now();
    ws.t_sort = t1 - t0;
    ws.t_sm = t2 - t1;
    ws.t_expand = t3 - t2;
    ws.workspace_bytes = (ws.hist.size() + ws.start.size() + ws.order.size()) * sizeof(i32) +
                         ws.M.state_bytes() + ws.M.rec.capacity() * sizeof(Record);
    return nb;
}

// ---- is_par: A1 with OpenMP ----------------------------------------------------------------------
// Parallel stable counting sort (per-chunk histograms + prefix offsets; chunk c = index range
// [N c / K, N (c+1) / K), so chunk order == index order == stability), sequential state machine
// (overlapped with the scatter pass: it needs only the merged histogram), parallel expansion.
static i32 is_par(const i32* w, i32 N, i32 C, i32* bin, ISWS& ws, int P) {
    double t0 = now();
    const int K = P;
    const size_t W = (size_t)C + 2;
    ws.hist.resize(W);
    ws.start.resize(W);
    ws.order.resize((size_t)N);
    ws.chunk_tab.resize(W * (size_t)K);
    i32* hist = ws.hist.data();
    i32* start = ws.start.data();
    i32* order = ws.order.data();
    i32* tab = ws.chunk_tab.data();
    #pragma omp parallel for num_threads(P) schedule(static, 1)
    for (int c = 0; c < K; ++c) {
        i32* h = tab + W * (size_t)c;
        std::memset(h, 0, sizeof(i32) * W);
        const i32 a = (i32)((i64)N * c / K), b = (i32)((i64)N * (c + 1) / K);
        for (i32 i = a; i < b; ++i) ++h[w[i]];
    }
    // merge: hist[v] = sum_c h_c[v];  h_c[v] <- sum_{c' < c} h_c'[v]  (rank of chunk c's first item of v)
    #pragma omp parallel for num_threads(P) schedule(static)
    for (i32 v = 0; v <= C; ++v) {
        i32 tot = 0;
        for (int c = 0; c < K; ++c) {
            i32* h = tab + W * (size_t)c;
            const i32 x = h[v];
            h[v] = tot;
            tot += x;
        }
        hist[v] = tot;
    }
    i32 run = 0;
    for (i32 v = C; v >= 1; --v) { start[v] = run; run += hist[v]; }
    double t1 = now();
    double t_sm = 0;
    i32 nb = 0;
    #pragma omp parallel num_threads(P)
    {
        #pragma omp single nowait
        {
            ws.threads_actual = omp_get_num_threads();
            const double s0 = now();
            nb = ws.M.run(hist, C);
            t_sm = now() - s0;
        }
        #pragma omp for schedule(dynamic, 1) nowait
        for (int c = 0; c < K; ++c) {
            i32* h = tab + W * (size_t)c;
            for (i32 v = 1; v <= C; ++v) h[v] += start[v];
            const i32 a = (i32)((i64)N * c / K), b = (i32)((i64)N * (c + 1) / K);
            for (i32 i = a; i < b; ++i) order[h[w[i]]++] = i;
        }
    }
    double t2 = now();
    // Expansion, partitioned by ORIGINAL-INDEX chunk (not by sorted position): after the scatter, the items
    // of chunk c inside the run of weight v are the sorted positions [end of chunk c-1, end of chunk c) =
    // [tab_{c-1}[v], tab_c[v]).  Thread c therefore writes only bin[i] with i in its own index range, so
    // threads never share an output cache line (a record may still be split across threads).
    const Record* rec = ws.M.rec.data();
    const ISMachine& M = ws.M;
    const size_t D = M.dw.size();
    #pragma omp parallel for num_threads(P) schedule(static, 1)
    for (int c = 0; c < K; ++c) {
        const i32* hc = tab + W * (size_t)c;
        const i32* hp = c ? tab + W * (size_t)(c - 1) : start;
        for (size_t s = 0; s < D; ++s) {
            const i32 v = M.dw[s];
            const i32 x0 = hp[v], x1 = hc[v];
            if (x0 < x1) expand_range(rec, M.find_record(s, x0), x0, x1, order, bin);
        }
    }
    double t3 = now();
    ws.t_sort = t1 - t0;                    // histograms + offsets
    ws.t_sm = t_sm;                         // (runs concurrently with the scatter)
    ws.t_expand = t3 - t2;
    (void)t2;
    ws.workspace_bytes = (ws.hist.size() + ws.start.size() + ws.order.size() + ws.chunk_tab.size()) * sizeof(i32) +
                         ws.M.state_bytes() + ws.M.rec.capacity() * sizeof(Record);
    return nb;
}

// ---- is_fused: no order[] permutation --------------------------------------------------------------
// Pass 1: histogram.  State machine.  Pass 2: for i = 0..N-1 (index order) the item is the next item of
// its run, so a per-weight cursor into that run's records yields its bin.  Sequential reads of w[],
// sequential writes of bin[], random access only to the (C+1)-entry cursor table.
// Cursor of one run: `pos` = number of items of the current record already placed, cnt = its item count,
// m = ceil(2^63 / q), so that floor(pos / q) == (pos * m) >> 63 exactly for pos, q < 2^31.
struct Cursor { u32 pos, cnt; i32 lo, rec; u64 m; };
static inline u64 magic63(u32 q) { return q == 1 ? (1ull << 63) : ((1ull << 63) - 1) / q + 1; }
static inline Cursor cursor_at(const Record& R, i32 k, u32 pos) {
    return Cursor{pos, (u32)((R.hi - R.lo) * R.q), R.lo, k, magic63((u32)R.q)};
}
static inline i32 cursor_step(Cursor& c, const Record* rec) {
    u32 pos = c.pos;
    if (__builtin_expect(pos == c.cnt, 0)) {             // current record exhausted: load the next one
        const Record& R = rec[++c.rec];
        c.lo = R.lo;
        c.cnt = (u32)((R.hi - R.lo) * R.q);
        c.m = magic63((u32)R.q);
        pos = 0;
    }
    c.pos = pos + 1;
    return c.lo + (i32)(((unsigned __int128)pos * c.m) >> 63);
}

struct FusedWS {
    std::vector<i32> hist, chunk_tab;
    std::vector<Cursor> cur;
    ISMachine M;
    double t_sort = 0, t_sm = 0, t_expand = 0;
    size_t workspace_bytes = 0;
};

static i32 is_fused(const i32* w, i32 N, i32 C, i32* bin, FusedWS& ws) {
    double t0 = now();
    ws.hist.resize((size_t)C + 2);
    i32* hist = ws.hist.data();
    std::memset(hist, 0, sizeof(i32) * ((size_t)C + 2));
    for (i32 i = 0; i < N; ++i) ++hist[w[i]];
    double t1 = now();
    const i32 nb = ws.M.run(hist, C);
    double t2 = now();
    ws.cur.resize((size_t)C + 1);
    Cursor* cur = ws.cur.data();
    const Record* rec = ws.M.rec.data();
    const size_t D = ws.M.dw.size();
    for (size_t r = 0; r < D; ++r) {
        const i32 k = ws.M.run_rec[r];
        cur[ws.M.dw[r]] = cursor_at(rec[k], k, 0);
    }
    for (i32 i = 0; i < N; ++i) bin[i] = cursor_step(cur[w[i]], rec);
    double t3 = now();
    ws.t_sort = t1 - t0;
    ws.t_sm = t2 - t1;
    ws.t_expand = t3 - t2;
    ws.workspace_bytes = ws.hist.size() * sizeof(i32) + ws.cur.size() * sizeof(Cursor) + ws.M.state_bytes() +
                         ws.M.rec.capacity() * sizeof(Record);
    return nb;
}

static i32 is_fused_par(const i32* w, i32 N, i32 C, i32* bin, FusedWS& ws, int P) {
    double t0 = now();
    const int K = P;
    const size_t W = (size_t)C + 2;
    ws.hist.resize(W);
    ws.chunk_tab.resize(W * (size_t)K);
    ws.cur.resize(((size_t)C + 1) * (size_t)K);
    i32* hist = ws.hist.data();
    i32* tab = ws.chunk_tab.data();
    #pragma omp parallel for num_threads(P) schedule(static, 1)
    for (int c = 0; c < K; ++c) {
        i32* h = tab + W * (size_t)c;
        std::memset(h, 0, sizeof(i32) * W);
        const i32 a = (i32)((i64)N * c / K), b = (i32)((i64)N * (c + 1) / K);
        for (i32 i = a; i < b; ++i) ++h[w[i]];
    }
    // h_c[v] <- rank (within the run of v) of chunk c's first item of weight v, or -1 if chunk c has none
    #pragma omp parallel for num_threads(P) schedule(static)
    for (i32 v = 0; v <= C; ++v) {
        i32 tot = 0;
        for (int c = 0; c < K; ++c) {
            i32* h = tab + W * (size_t)c;
            const i32 x = h[v];
            h[v] = x ? tot : -1;
            tot += x;
        }
        hist[v] = tot;
    }
    double t1 = now();
    const i32 nb = ws.M.run(hist, C);
    double t2 = now();
    const Record* rec = ws.M.rec.data();
    const ISMachine& M = ws.M;
    const size_t D = M.dw.size();
    #pragma omp parallel for num_threads(P) schedule(static, 1)
    for (int c = 0; c < K; ++c) {
        const i32* h = tab + W * (size_t)c;
        Cursor* cur = ws.cur.data() + ((size_t)C + 1) * (size_t)c;
        for (size_t s = 0; s < D; ++s) {                // cursors of the runs this chunk touches
            const i32 v = M.dw[s];
            if (h[v] < 0) continue;
            const i32 target = rec[M.run_rec[s]].off + h[v];   // sorted position of the chunk's first item of v
            const size_t k = M.find_record(s, target);
            cur[v] = cursor_at(rec[k], (i32)k, (u32)(target - rec[k].off));
        }
        const i32 a = (i32)((i64)N * c / K), b = (i32)((i64)N * (c + 1) / K);
        for (i32 i = a; i < b; ++i) bin[i] = cursor_step(cur[w[i]], rec);
    }
    double t3 = now();
    ws.t_sort = t1 - t0;
    ws.t_sm = t2 - t1;
    ws.t_expand = t3 - t2;
    ws.workspace_bytes = (ws.hist.size() + ws.chunk_tab.size()) * sizeof(i32) +
                         ws.cur.size() * sizeof(Cursor) + ws.M.state_bytes() + ws.M.rec.capacity() * sizeof(Record);
    return nb;
}

// ---- is_sparse: IS-BFD with no O(C) state at all ---------------------------------------------------
// Comparison sort of packed keys; buckets live in one ordered map keyed by (residual, lo) -> hi.
// O(N log N + T log T) time, O(N + T) space, independent of C.
struct SparseWS {
    std::vector<u64> keys;
    std::vector<Record> rec;
    Counters ct;
    size_t workspace_bytes = 0;
};

static i32 is_sparse(const i32* w, i32 N, i32 C, i32* bin, SparseWS& ws) {
    comparison_sort_desc(w, N, C, ws.keys);
    const u64* keys = ws.keys.data();
    ws.rec.clear();
    ws.ct = Counters();
    std::map<u64, i32> M;                               // (residual << 32 | lo) -> hi
    const i32 wmin = N ? C - (i32)(keys[N - 1] >> 32) : 1;
    i32 nb = 0, off = 0;
    size_t max_alive = 0;
    i32 p = 0;
    while (p < N) {
        const i32 w0 = C - (i32)(keys[p] >> 32);
        i32 e = p + 1;
        while (e < N && (keys[e] >> 32) == (keys[p] >> 32)) ++e;
        i32 rem = e - p;
        p = e;
        ++ws.ct.D;
        auto it = M.lower_bound((u64)(u32)w0 << 32);
        while (rem > 0 && it != M.end()) {
            const i32 r = (i32)(it->first >> 32), lo = (i32)(u32)it->first, hi = it->second;
            const i32 q = r / w0, rm = r - q * w0;
            const i64 cap = (i64)(hi - lo) * q;
            if (cap <= rem) {
                ws.rec.push_back(Record{w0, off, lo, hi, q});
                off += (i32)cap;
                rem -= (i32)cap;
                auto nx = std::next(it);
                if (rm >= wmin) {                       // re-key in place: (rm, lo) sorts before `nx`
                    auto nh = M.extract(it);
                    nh.key() = ((u64)(u32)rm << 32) | (u32)lo;
                    M.insert(std::move(nh));
                } else {
                    M.erase(it);
                }
                it = nx;
            } else {
                const i32 f = rem / q, k = rem - f * q;
                const i32 mid = lo + f + (k ? 1 : 0);
                if (mid < hi) {                         // suffix keeps residual r; its key grows but stays in place
                    auto nh = M.extract(it);
                    nh.key() = ((u64)(u32)r << 32) | (u32)mid;
                    M.insert(std::move(nh));
                } else {
                    M.erase(it);
                }
                if (f) {
                    ws.rec.push_back(Record{w0, off, lo, lo + f, q});
                    off += f * q;
                    if (rm >= wmin) M.emplace(((u64)(u32)rm << 32) | (u32)lo, lo + f);
                }
                if (k) {
                    ws.rec.push_back(Record{w0, off, lo + f, lo + f + 1, k});
                    off += k;
                    M.emplace(((u64)(u32)(r - k * w0) << 32) | (u32)(lo + f), lo + f + 1);
                }
                rem = 0;
            }
        }
        if (rem > 0) {
            const i32 q = C / w0, rm = C - q * w0;
            const i32 f = rem / q, k = rem - f * q;
            if (f) {
                ws.rec.push_back(Record{w0, off, nb, nb + f, q});
                off += f * q;
                if (rm >= wmin) M.emplace(((u64)(u32)rm << 32) | (u32)nb, nb + f);
                nb += f;
            }
            if (k) {
                ws.rec.push_back(Record{w0, off, nb, nb + 1, k});
                off += k;
                if (C - k * w0 >= wmin) M.emplace(((u64)(u32)(C - k * w0) << 32) | (u32)nb, nb + 1);
                nb += 1;
            }
        }
        if (M.size() > max_alive) max_alive = M.size();
    }
    // expansion straight from the sorted keys (low 32 bits = original index)
    for (const Record& R : ws.rec) {
        i32 pp = R.off;
        for (i32 b = R.lo; b < R.hi; ++b)
            for (i32 j = 0; j < R.q; ++j) bin[(u32)keys[pp++]] = b;
    }
    ws.ct.T = (i64)ws.rec.size();
    ws.ct.nbins = nb;
    ws.ct.max_alive = (i64)max_alive;
    ws.workspace_bytes = ws.keys.size() * 8 + ws.rec.size() * sizeof(Record) + max_alive * 48;
    return nb;
}

// ---- is_small: IS-BFD with no per-call O(C) term, on the dense bucket machine ----------------------
// LSD radix sort (2 byte passes for C < 65536) instead of the C-way counting sort; the runs are read off
// the sorted keys; the machine's bucket array is persistent and cleaned lazily.  Per call
// O(N ceil(log_256 C) + T log T); the O(C) workspace is initialised once.
struct SmallWS {
    std::vector<u64> keys, tmp;
    ISMachine M;
    size_t workspace_bytes = 0;
};

static i32 is_small(const i32* w, i32 N, i32 C, i32* bin, SmallWS& ws) {
    if (N < 64) comparison_sort_desc(w, N, C, ws.keys);  // below ~64 items the 2 x 256 radix counters dominate
    else radix_sort_desc(w, N, C, ws.keys, ws.tmp);
    const u64* keys = ws.keys.data();
    ISMachine& M = ws.M;
    M.dw.clear();
    M.dn.clear();
    for (i32 p = 0; p < N;) {
        const u64 hi = keys[p] >> 32;
        i32 e = p + 1;
        while (e < N && (keys[e] >> 32) == hi) ++e;
        M.dw.push_back(C - (i32)hi);
        M.dn.push_back(e - p);
        p = e;
    }
    const i32 nb = M.run_core(C);
    for (const Record& R : M.rec) {
        i32 pp = R.off;
        for (i32 b = R.lo; b < R.hi; ++b)
            for (i32 j = 0; j < R.q; ++j) bin[(u32)keys[pp++]] = b;
    }
    ws.workspace_bytes = (ws.keys.size() + ws.tmp.size()) * 8 + M.state_bytes() + M.rec.capacity() * sizeof(Record);
    return nb;
}

// crossover guard: use the C-independent path when N is small relative to C
static int GUARD_C_OVER_N = 4;
static i32 is_auto(const i32* w, i32 N, i32 C, i32* bin, ISWS& ws, SmallWS& sws) {
    if ((i64)N * GUARD_C_OVER_N < (i64)C) return is_small(w, N, C, bin, sws);
    return is_seq(w, N, C, bin, ws);
}

// literal REF-BFD, O(N * nbins): ground truth for the built-in fuzzer
static i32 bfd_naive(const i32* w, i32 N, i32 C, i32* bin) {
    std::vector<i32> ord((size_t)N);
    for (i32 i = 0; i < N; ++i) ord[i] = i;
    std::stable_sort(ord.begin(), ord.end(), [&](i32 a, i32 b) { return w[a] > w[b]; });
    std::vector<i32> res;
    for (i32 p = 0; p < N; ++p) {
        const i32 i = ord[p];
        i32 best = -1;
        for (i32 b = 0; b < (i32)res.size(); ++b)
            if (res[b] >= w[i] && (best < 0 || res[b] < res[best])) best = b;
        if (best < 0) { res.push_back(C); best = (i32)res.size() - 1; }
        res[best] -= w[i];
        bin[i] = best;
    }
    return (i32)res.size();
}

// ------------------------------------------------------------------------------------------------
// instance generators (deterministic)
// ------------------------------------------------------------------------------------------------
struct Rng {
    u64 s[4];
    explicit Rng(u64 seed) {
        for (int i = 0; i < 4; ++i) {
            seed += 0x9E3779B97F4A7C15ull;
            u64 z = seed;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
            s[i] = z ^ (z >> 31);
        }
    }
    static inline u64 rotl(u64 x, int k) { return (x << k) | (x >> (64 - k)); }
    inline u64 next() {                                 // xoshiro256**
        const u64 r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45);
        return r;
    }
    inline u32 below(u32 n) { return (u32)(((next() >> 32) * (u64)n) >> 32); }
    inline double unif() { return (double)(next() >> 11) * (1.0 / 9007199254740992.0); }
};

static const char* DIST_NAMES[] = {"uniform_1_C", "uniform_1_C2", "uniform_C4_C2", "few50", "zipf",
                                   "adv_dense", "adv_chain", "cubic"};
static const int NUM_DIST = 8;

static void shuffle(std::vector<i32>& a, Rng& g) {
    for (size_t i = a.size(); i > 1; --i) std::swap(a[i - 1], a[g.below((u32)i)]);
}

// adv_dense ("top half + binary chain"): N/8 items uniform in (C/2, C] (each opens its own bin, residual
// r0 = C - w < C/2), then for s = floor(log2(C/2))-1 .. 0 exactly as many items of weight 2^s as there are
// bins whose residual has bit s set, so every chain sweep visits every interval that still has that bit:
// each interval is visited popcount(r0) times.  Padded / trimmed with weight 1 to exactly N items.
static void gen_adv_dense(std::vector<i32>& w, i32 N, i32 C, Rng& g) {
    w.clear();
    const i32 half = C / 2;
    int top = 0;
    while ((1 << (top + 1)) <= half) ++top;             // 2^top <= C/2
    i32 ntop = std::max<i32>(1, N / (top / 2 + 1));
    if (C < 4) ntop = N;
    std::vector<i64> need;
    for (;;) {
        w.clear();
        need.assign((size_t)top + 1, 0);
        Rng g2 = g;
        for (i32 i = 0; i < ntop; ++i) {
            const i32 wi = half + 1 + (i32)g2.below((u32)(C - half));
            w.push_back(wi);
            const i32 r0 = C - wi;
            for (int s = 0; s < top; ++s) need[s] += (r0 >> s) & 1;
        }
        i64 tot = ntop;
        for (int s = 1; s < top; ++s) tot += need[s];   // weight 1 (s = 0) absorbs the slack
        if (tot <= N || ntop == 1) { g = g2; break; }
        ntop = (i32)((i64)ntop * 95 / 100);
        if (ntop < 1) ntop = 1;
    }
    for (int s = top - 1; s >= 1; --s)
        for (i64 j = 0; j < need[s] && (i32)w.size() < N; ++j) w.push_back(1 << s);
    while ((i32)w.size() < N) w.push_back(1);
    w.resize((size_t)N);
    shuffle(w, g);
}

// adv_chain ("reservoir ones-chain", ratio-maximising family for C = 2^k): weight C/2+1 opens R bins of
// residual C/2-1 (all ones); then weights C/4, C/8, .., 1; the sweep of weight 2^j fills every bin outside
// the reservoir and ends inside the reservoir with WIDTH full bins plus one partial bin (2 new intervals).
// Multiplicities are obtained by running the state machine incrementally on the histogram built so far.
static void gen_adv_chain(std::vector<i32>& w, i32 N, i32 C, Rng& g) {
    int k = 0;
    while ((1 << (k + 1)) <= C) ++k;                    // 2^k <= C
    std::vector<i32> hist((size_t)C + 2, 0);
    std::vector<i32> ws_list;
    const i32 w1 = C / 2 + 1;
    i64 width = std::max<i64>(1, (i64)N / (4 * (i64)C));   // chain total is about 1.5 * (width + 1) * C items
    // chain multiplicities do not depend on R as long as the reservoir is never exhausted: build with a
    // huge reservoir first, then set R = N - (chain total).
    auto build = [&](i64 R, std::vector<std::pair<i32, i64>>& out) {
        out.clear();
        out.push_back(std::make_pair(w1, R));
        // simulate intervals explicitly: vector of (residual, lo, hi)
        struct Iv { i64 r, lo, hi; };
        std::vector<Iv> iv;
        iv.push_back(Iv{(i64)C - w1, 0, R});            // q = 1 for w1 > C/2
        for (int j = k - 2; j >= 0; --j) {
            const i64 wj = 1ll << j;
            if (wj >= w1) continue;
            std::sort(iv.begin(), iv.end(), [](const Iv& a, const Iv& b) { return a.r != b.r ? a.r < b.r : a.lo < b.lo; });
            // reservoir = last interval with residual >= wj in visiting order
            int last = -1;
            for (int t = 0; t < (int)iv.size(); ++t) if (iv[t].r >= wj) last = t;
            if (last < 0) break;
            i64 n = 0;
            std::vector<Iv> add;
            for (int t = 0; t < (int)iv.size(); ++t) {
                if (iv[t].r < wj) continue;
                const i64 q = iv[t].r / wj;
                if (t != last) { n += (iv[t].hi - iv[t].lo) * q; iv[t].r %= wj; continue; }
                const i64 len = iv[t].hi - iv[t].lo;
                i64 f = std::min<i64>(width, len - 2);
                if (f < 0) f = 0;
                const i64 kk = (q > 1 && len - f >= 2) ? 1 : 0;
                n += f * q + kk;
                if (f) add.push_back(Iv{iv[t].r % wj, iv[t].lo, iv[t].lo + f});
                if (kk) add.push_back(Iv{iv[t].r - kk * wj, iv[t].lo + f, iv[t].lo + f + 1});
                iv[t].lo += f + kk;
            }
            for (auto& a : add) iv.push_back(a);
            if (n > 0) out.push_back(std::make_pair((i32)wj, n));
        }
    };
    std::vector<std::pair<i32, i64>> fam;
    i64 R = 0;
    for (;;) {
        build((i64)1 << 40, fam);
        i64 chain = 0;
        for (size_t t = 1; t < fam.size(); ++t) chain += fam[t].second;
        R = (i64)N - chain;
        // the reservoir must survive the whole chain: it loses width + 1 bins per sweep
        if (R >= (width + 1) * (i64)(k + 1) + 4 || width == 1) break;
        width = std::max<i64>(1, width / 2);
    }
    if (R < 4) R = std::max<i64>(4, N / 2);             // N too small even for width 1: truncated chain
    build(R, fam);
    w.clear();
    for (auto& pr : fam)
        for (i64 j = 0; j < pr.second && (i32)w.size() < N; ++j) w.push_back(pr.first);
    while ((i32)w.size() < N) w.push_back(1);
    shuffle(w, g);
}

static void generate(int dist, i32 N, i32 C, u64 seed, std::vector<i32>& w) {
    Rng g(seed * 1000003ull + (u64)dist * 7919ull + (u64)N * 31ull + (u64)C);
    w.resize((size_t)N);
    switch (dist) {
        case 0:
            for (i32 i = 0; i < N; ++i) w[i] = 1 + (i32)g.below((u32)C);
            break;
        case 1: {
            const i32 hi = std::max(1, C / 2);
            for (i32 i = 0; i < N; ++i) w[i] = 1 + (i32)g.below((u32)hi);
            break;
        }
        case 2: {
            const i32 lo = std::max(1, C / 4), hi = std::max(lo, C / 2);
            for (i32 i = 0; i < N; ++i) w[i] = lo + (i32)g.below((u32)(hi - lo + 1));
            break;
        }
        case 3: {                                       // 50 random distinct sizes
            const i32 d = std::min(50, C);
            std::vector<i32> all((size_t)C);
            for (i32 v = 0; v < C; ++v) all[v] = v + 1;
            for (i32 j = 0; j < d; ++j) std::swap(all[j], all[j + g.below((u32)(C - j))]);
            for (i32 i = 0; i < N; ++i) w[i] = all[g.below((u32)d)];
            break;
        }
        case 4: {                                       // Zipf(s = 1) on {1..C}: P(w = v) ~ 1/v
            std::vector<double> cdf((size_t)C + 1, 0.0);
            for (i32 v = 1; v <= C; ++v) cdf[v] = cdf[v - 1] + 1.0 / v;
            const double tot = cdf[C];
            for (i32 i = 0; i < N; ++i) {
                const double u = g.unif() * tot;
                i32 v = (i32)(std::lower_bound(cdf.begin() + 1, cdf.end(), u) - cdf.begin());
                w[i] = std::min(std::max(v, 1), C);
            }
            break;
        }
        case 5:
            gen_adv_dense(w, N, C, g);
            break;
        case 6:
            gen_adv_chain(w, N, C, g);
            break;
        case 7:                                         // skewed: w = floor(C u^3) + 1
            for (i32 i = 0; i < N; ++i) {
                const double u = g.unif();
                w[i] = std::min(C, (i32)(C * u * u * u) + 1);
            }
            break;
        default:
            std::fprintf(stderr, "unknown distribution %d\n", dist);
            std::exit(2);
    }
}

static u64 fnv1a(const i32* a, size_t n) {
    u64 h = 1469598103934665603ull;
    const unsigned char* p = (const unsigned char*)a;
    for (size_t i = 0; i < n * sizeof(i32); ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

struct Spread { double mn = -1, md = -1, mx = -1; };

// run f `reps` times; minimum, median and maximum wall time
template <class F>
static Spread timed(int reps, F&& f) {
    std::vector<double> t;
    for (int r = 0; r < reps; ++r) {
        const double t0 = now();
        f();
        t.push_back(now() - t0);
    }
    std::sort(t.begin(), t.end());
    Spread s;
    s.mn = t.front();
    s.md = t[t.size() / 2];
    s.mx = t.back();
    return s;
}
template <class F>
static double best_of(int reps, F&& f) { return timed(reps, f).mn; }

static double loadavg_1m() {
    double x = -1;
    FILE* f = std::fopen("/proc/loadavg", "r");
    if (f) { if (std::fscanf(f, "%lf", &x) != 1) x = -1; std::fclose(f); }
    return x;
}

// Thread policy.  The environment default is OMP_NUM_THREADS (2 on the benchmark box).  Only the is_par timing
// rows are allowed to exceed it (explicit num_threads in the driver); is_fused_par and the fuzzer stay within
// these caps unless the caller raises them on the command line.
static int FUSED_PAR_MAX_THREADS = 2;

// ------------------------------------------------------------------------------------------------
// driver modes
// ------------------------------------------------------------------------------------------------
static int mode_fuzz(i64 iters, u64 seed, int max_threads) {
    Rng g(seed);
    RefSetWS rs;
    SegWS sg;
    ISWS is;
    FusedWS fs;
    SparseWS sp;
    SmallWS sm;
    std::vector<i32> w, b0, b1;
    i64 checked = 0, maxT = 0;
    i32 Cblock = 1;
    for (i64 it = 0; it < iters; ++it) {
        // C is kept for blocks of 16 instances so that the machines' lazily-cleaned persistent state is exercised
        if (it % 16 == 0) Cblock = 1 + (i32)g.below(40);
        i32 C = Cblock, N = 1 + (i32)g.below(60);
        const int kind = (int)(it % 9);
        if (kind == 7) { C = 1 + (i32)g.below(3000); N = 1 + (i32)g.below(400); }
        if (kind == 8) { C = 1 << (1 + g.below(10)); N = 1 + (i32)g.below(300); }
        w.resize((size_t)N);
        for (i32 i = 0; i < N; ++i) {
            switch (kind) {
                case 0: case 7: w[i] = 1 + (i32)g.below((u32)C); break;
                case 1: w[i] = C; break;
                case 2: w[i] = 1 + (i32)g.below((u32)std::max(1, C / 3)); break;
                case 3: w[i] = (g.below(3) == 0) ? C : 1 + (i32)g.below((u32)C); break;
                case 4: w[i] = std::max(1, std::min(C, C / 2 + (i32)g.below(5) - 2)); break;
                case 5: w[i] = 1 + (i32)((g.below((u32)C) * (u64)g.below((u32)C)) / (u64)C); break;
                case 6: w[i] = (i == 0) ? 1 + (i32)g.below((u32)C) : w[0]; break;
                default: { int j = (int)g.below(12); i32 v = 1 << j; w[i] = v <= C ? v : C; break; }
            }
        }
        b0.assign((size_t)N, -1);
        b1.assign((size_t)N, -2);
        const i32 n0 = bfd_naive(w.data(), N, C, b0.data());
        auto chk = [&](const char* name, i32 nb) {
            if (nb != n0 || std::memcmp(b0.data(), b1.data(), sizeof(i32) * (size_t)N) != 0) {
                std::printf("COUNTEREXAMPLE variant=%s C=%d N=%d nbins_ref=%d nbins=%d w=[", name, C, N, n0, nb);
                for (i32 i = 0; i < N; ++i) std::printf("%d%s", w[i], i + 1 < N ? "," : "");
                std::printf("]\n");
                std::exit(1);
            }
            std::fill(b1.begin(), b1.end(), -2);
        };
        chk("ref_set", ref_set(w.data(), N, C, b1.data(), rs, 0));
        chk("ref_set_cmp", ref_set(w.data(), N, C, b1.data(), rs, 1));
        chk("ref_set_radix", ref_set(w.data(), N, C, b1.data(), rs, 2));
        chk("is_small", is_small(w.data(), N, C, b1.data(), sm));
        chk("is_auto", is_auto(w.data(), N, C, b1.data(), is, sm));
        chk("ref_segtree", ref_segtree(w.data(), N, C, b1.data(), sg));
        chk("is_seq", is_seq(w.data(), N, C, b1.data(), is));
        if (is.M.ct.max_new_per_sweep > 2) { std::printf("L2 VIOLATION: %lld new intervals in one sweep\n", (long long)is.M.ct.max_new_per_sweep); return 1; }
        {
            int cl = 0;
            while ((1ll << cl) < (i64)C + 1) ++cl;
            const i64 bound = std::min<i64>(N, 2 * is.M.ct.D * (cl + 1));
            if (is.M.ct.T > bound) { std::printf("L3 VIOLATION: T=%lld bound=%lld\n", (long long)is.M.ct.T, (long long)bound); return 1; }
        }
        maxT = std::max(maxT, is.M.ct.T);
        chk("is_sparse", is_sparse(w.data(), N, C, b1.data(), sp));
        chk("is_fused", is_fused(w.data(), N, C, b1.data(), fs));
        const int P = 1 + (int)(it % max_threads);
        chk("is_par", is_par(w.data(), N, C, b1.data(), is, P));
        chk("is_fused_par", is_fused_par(w.data(), N, C, b1.data(), fs, P));
        ++checked;
    }
    std::printf("{\"mode\":\"fuzz\",\"instances\":%lld,\"variants_per_instance\":11,\"max_threads\":%d,"
                "\"all_identical\":true,\"max_T\":%lld}\n", (long long)checked, max_threads, (long long)maxT);
    return 0;
}

static bool read_i32_file(const char* path, std::vector<i32>& v) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    v.resize((size_t)sz / 4);
    size_t got = std::fread(v.data(), 4, v.size(), f);
    std::fclose(f);
    return got == v.size();
}
static bool write_i32_file(const char* path, const std::vector<i32>& v) {
    FILE* f = std::fopen(path, "wb");
    if (!f) return false;
    size_t put = std::fwrite(v.data(), 4, v.size(), f);
    std::fclose(f);
    return put == v.size();
}

// run every variant on one instance `reps` times, verify identity, print one JSON line per thread count.
// t_<variant> = best (minimum) time, t_<variant>_med / _max = median / maximum of the same repetitions.
static int bench_instance(const char* dist_name, const std::vector<i32>& w, i32 C, const std::vector<int>& threads,
                          int reps, bool run_ref_set, FILE* out, std::vector<i32>* bins_out = nullptr,
                          bool par_only = false) {
    // par_only: the sequential variants are run once, untimed (reference bins + counters only; their time
    // fields are -1), and only the is_par rows are timed.  Used for the rows above the environment's
    // default thread count so that nothing but is_par runs there.
    const i32 N = (i32)w.size();
    const int reps_seq = par_only ? 1 : reps;
    if (par_only) run_ref_set = false;
    std::vector<i32> b_ref((size_t)N), b((size_t)N);
    RefSetWS rs;
    SegWS sg;
    ISWS is;
    FusedWS fs;
    bool identical = true;
    auto same = [&](const char* name) {
        if (std::memcmp(b_ref.data(), b.data(), sizeof(i32) * (size_t)N) != 0) {
            identical = false;
            std::fprintf(stderr, "MISMATCH %s dist=%s N=%d C=%d\n", name, dist_name, N, C);
        }
        std::fill(b.begin(), b.end(), -1);
    };
    const double load0 = loadavg_1m();
    // sequential reference: ref_segtree defines b_ref (ref_set is checked against it when run)
    i32 nb_seg = 0;
    double seg_sort = 1e300, seg_pack = 1e300;
    Spread t_seg = timed(reps_seq, [&] {
        nb_seg = ref_segtree(w.data(), N, C, b_ref.data(), sg);
        seg_sort = std::min(seg_sort, sg.t_sort);
        seg_pack = std::min(seg_pack, sg.t_pack);
    });
    Spread t_set;
    double set_sort = -1, set_pack = -1;
    i32 nb_set = nb_seg;
    if (run_ref_set) {
        set_sort = set_pack = 1e300;
        t_set = timed(reps, [&] {
            nb_set = ref_set(w.data(), N, C, b.data(), rs, 0);
            set_sort = std::min(set_sort, rs.t_sort);
            set_pack = std::min(set_pack, rs.t_pack);
        });
        same("ref_set");
    }
    i32 nb_is = 0;
    double is_sort = 1e300, is_sm = 1e300, is_exp = 1e300;
    Spread t_is = timed(reps_seq, [&] {
        nb_is = is_seq(w.data(), N, C, b.data(), is);
        is_sort = std::min(is_sort, is.t_sort);
        is_sm = std::min(is_sm, is.t_sm);
        is_exp = std::min(is_exp, is.t_expand);
    });
    const size_t is_ws = is.workspace_bytes;
    same("is_seq");
    const Counters ct = is.M.ct;
    i32 nb_fu = 0;
    double fu_h = 1e300, fu_sm = 1e300, fu_exp = 1e300;
    Spread t_fu = timed(reps_seq, [&] {
        nb_fu = is_fused(w.data(), N, C, b.data(), fs);
        fu_h = std::min(fu_h, fs.t_sort);
        fu_sm = std::min(fu_sm, fs.t_sm);
        fu_exp = std::min(fu_exp, fs.t_expand);
    });
    const size_t fu_ws = fs.workspace_bytes;
    same("is_fused");
    if (nb_is != nb_seg || nb_fu != nb_seg || nb_set != nb_seg) { identical = false; std::fprintf(stderr, "NBINS MISMATCH\n"); }
    if (par_only) {
        t_seg = t_is = t_fu = Spread();
        seg_sort = seg_pack = is_sort = is_sm = is_exp = fu_h = fu_sm = fu_exp = -1;
    }
    int cl = 0;
    while ((1ll << cl) < (i64)C + 1) ++cl;
    const double log2c = std::log2((double)C + 1.0);
    const u64 hash = fnv1a(b_ref.data(), (size_t)N);
    const char* env_threads = std::getenv("OMP_NUM_THREADS");
    const char* env_policy = std::getenv("OMP_WAIT_POLICY");
    for (int P : threads) {
        i32 nb_p = 0, nb_fp = nb_seg;
        double par_hist = 1e300, par_sm = 1e300, par_exp = 1e300;
        const double load_p = loadavg_1m();
        const Spread t_par = timed(reps, [&] {
            nb_p = is_par(w.data(), N, C, b.data(), is, P);
            par_hist = std::min(par_hist, is.t_sort);
            par_sm = std::min(par_sm, is.t_sm);
            par_exp = std::min(par_exp, is.t_expand);
        });
        const size_t par_ws = is.workspace_bytes;
        const int threads_actual = is.threads_actual;
        same("is_par");
        Spread t_fpar;
        size_t fpar_ws = 0;
        if (P <= FUSED_PAR_MAX_THREADS && !par_only) {
            t_fpar = timed(reps, [&] { nb_fp = is_fused_par(w.data(), N, C, b.data(), fs, P); });
            fpar_ws = fs.workspace_bytes;
            same("is_fused_par");
        }
        if (nb_p != nb_seg || nb_fp != nb_seg) { identical = false; std::fprintf(stderr, "NBINS MISMATCH (par)\n"); }
        std::fprintf(out,
            "{\"mode\":\"grid\",\"dist\":\"%s\",\"N\":%d,\"C\":%d,\"threads\":%d,\"threads_actual\":%d,"
            "\"omp_num_threads_env\":\"%s\",\"omp_wait_policy\":\"%s\",\"loadavg_1m_seq\":%.2f,\"loadavg_1m_par\":%.2f,"
            "\"identical\":%s,\"hash\":\"%016" PRIx64 "\","
            "\"nbins\":%d,\"D\":%lld,\"T_records\":%lld,\"T_over_D\":%.4f,\"T_over_Dlog2C1\":%.5f,\"T_bound_L3\":%lld,"
            "\"full_visits\":%lld,\"splits\":%lld,\"new_intervals\":%lld,\"succ_queries\":%lld,\"bucket_visits\":%lld,"
            "\"heap_links\":%lld,\"max_alive_intervals\":%lld,"
            "\"t_ref_set\":%.6f,\"t_ref_set_med\":%.6f,\"t_ref_set_max\":%.6f,\"t_ref_set_sort\":%.6f,\"t_ref_set_pack\":%.6f,"
            "\"t_ref_segtree\":%.6f,\"t_ref_segtree_med\":%.6f,\"t_ref_segtree_max\":%.6f,"
            "\"t_ref_segtree_sort\":%.6f,\"t_ref_segtree_pack\":%.6f,"
            "\"t_is_seq\":%.6f,\"t_is_seq_med\":%.6f,\"t_is_seq_max\":%.6f,"
            "\"t_is_seq_sort\":%.6f,\"t_is_seq_sm\":%.6f,\"t_is_seq_expand\":%.6f,"
            "\"t_is_par\":%.6f,\"t_is_par_med\":%.6f,\"t_is_par_max\":%.6f,"
            "\"t_is_par_hist\":%.6f,\"t_is_par_sm\":%.6f,\"t_is_par_expand\":%.6f,"
            "\"t_is_fused\":%.6f,\"t_is_fused_med\":%.6f,\"t_is_fused_max\":%.6f,"
            "\"t_is_fused_hist\":%.6f,\"t_is_fused_sm\":%.6f,\"t_is_fused_expand\":%.6f,"
            "\"t_is_fused_par\":%.6f,\"t_is_fused_par_med\":%.6f,\"t_is_fused_par_max\":%.6f,"
            "\"ws_is_seq\":%zu,\"ws_is_par\":%zu,\"ws_is_fused\":%zu,\"ws_is_fused_par\":%zu,\"reps\":%d,\"par_only\":%s}\n",
            dist_name, N, C, P, threads_actual, env_threads ? env_threads : "unset", env_policy ? env_policy : "default",
            load0, load_p, identical ? "true" : "false", hash, nb_seg, (long long)ct.D, (long long)ct.T,
            ct.D ? (double)ct.T / ct.D : 0.0, ct.D ? (double)ct.T / (ct.D * log2c) : 0.0,
            (long long)std::min<i64>(N, 2 * ct.D * (cl + 1)),
            (long long)ct.full_visits, (long long)ct.splits, (long long)ct.new_intervals, (long long)ct.succ_queries,
            (long long)ct.bucket_visits, (long long)ct.heap_links, (long long)ct.max_alive,
            t_set.mn, t_set.md, t_set.mx, set_sort, set_pack,
            t_seg.mn, t_seg.md, t_seg.mx, seg_sort, seg_pack,
            t_is.mn, t_is.md, t_is.mx, is_sort, is_sm, is_exp,
            t_par.mn, t_par.md, t_par.mx, par_hist, par_sm, par_exp,
            t_fu.mn, t_fu.md, t_fu.mx, fu_h, fu_sm, fu_exp,
            t_fpar.mn, t_fpar.md, t_fpar.mx,
            is_ws, par_ws, fu_ws, fpar_ws, reps, par_only ? "true" : "false");
        std::fflush(out);
    }
    if (bins_out) *bins_out = b_ref;
    return identical ? 0 : 1;
}

// small-N table: single thread, microsecond scale, many repetitions (minimum and median reported)
static int mode_small(FILE* out, int dist, i32 C, const std::vector<i32>& Ns, int reps) {
    int bad = 0;
    for (i32 N : Ns) {
        std::vector<i32> w;
        generate(dist, N, C, 12345, w);
        std::vector<i32> b_ref((size_t)N), b((size_t)N);
        RefSetWS rs, rs2, rs3;
        SegWS sg;
        ISWS is;
        FusedWS fs;
        SparseWS sp;
        SmallWS sm;
        i32 nb0 = 0, nb = 0;
        bool identical = true;
        auto same = [&](const char* name) {
            if (nb != nb0 || std::memcmp(b_ref.data(), b.data(), sizeof(i32) * (size_t)N) != 0) {
                identical = false;
                std::fprintf(stderr, "MISMATCH %s small N=%d\n", name, N);
            }
            std::fill(b.begin(), b.end(), -1);
        };
        const double load = loadavg_1m();
        const Spread t_set_cmp = timed(reps, [&] { nb0 = ref_set(w.data(), N, C, b_ref.data(), rs, 1); });
        const Spread t_set_cnt = timed(reps, [&] { nb = ref_set(w.data(), N, C, b.data(), rs2, 0); });
        same("ref_set_counting");
        const Spread t_set_rdx = timed(reps, [&] { nb = ref_set(w.data(), N, C, b.data(), rs3, 2); });
        same("ref_set_radix");
        const Spread t_seg = timed(reps, [&] { nb = ref_segtree(w.data(), N, C, b.data(), sg); });
        same("ref_segtree");
        const Spread t_is = timed(reps, [&] { nb = is_seq(w.data(), N, C, b.data(), is); });
        same("is_seq");
        const Counters ct = is.M.ct;
        const size_t ws_is = is.workspace_bytes;
        const Spread t_fu = timed(reps, [&] { nb = is_fused(w.data(), N, C, b.data(), fs); });
        same("is_fused");
        const size_t ws_fu = fs.workspace_bytes;
        const Spread t_sp = timed(reps, [&] { nb = is_sparse(w.data(), N, C, b.data(), sp); });
        same("is_sparse");
        const size_t ws_sp = sp.workspace_bytes;
        const Spread t_sm = timed(reps, [&] { nb = is_small(w.data(), N, C, b.data(), sm); });
        same("is_small");
        const size_t ws_sm = sm.workspace_bytes;
        const Spread t_auto = timed(reps, [&] { nb = is_auto(w.data(), N, C, b.data(), is, sm); });
        same("is_auto");
        // cold calls: a fresh workspace every time (allocation + one-time O(C) initialisation included)
        const double t_sm_cold = best_of(std::max(20, reps / 8), [&] { SmallWS c; nb = is_small(w.data(), N, C, b.data(), c); });
        same("is_small_cold");
        const double t_is_cold = best_of(std::max(20, reps / 8), [&] { ISWS c; nb = is_seq(w.data(), N, C, b.data(), c); });
        same("is_seq_cold");
        const double t_set_cold = best_of(std::max(20, reps / 8), [&] { RefSetWS c; nb = ref_set(w.data(), N, C, b.data(), c, 2); });
        same("ref_set_radix_cold");
        std::fprintf(out,
            "{\"mode\":\"small\",\"dist\":\"%s\",\"N\":%d,\"C\":%d,\"threads\":1,\"loadavg_1m\":%.2f,\"identical\":%s,\"nbins\":%d,"
            "\"D\":%lld,\"T_records\":%lld,"
            "\"us_ref_set_stdsort\":%.2f,\"us_ref_set_countingsort\":%.2f,\"us_ref_set_radixsort\":%.2f,\"us_ref_segtree\":%.2f,"
            "\"us_is_seq_dense\":%.2f,\"us_is_fused\":%.2f,\"us_is_sparse_map\":%.2f,\"us_is_small\":%.2f,\"us_is_auto\":%.2f,"
            "\"us_ref_set_stdsort_med\":%.2f,\"us_ref_set_countingsort_med\":%.2f,\"us_ref_set_radixsort_med\":%.2f,"
            "\"us_ref_segtree_med\":%.2f,\"us_is_seq_dense_med\":%.2f,\"us_is_fused_med\":%.2f,\"us_is_sparse_map_med\":%.2f,"
            "\"us_is_small_med\":%.2f,\"us_is_auto_med\":%.2f,\"guard_C_over_N\":%d,"
            "\"us_is_small_cold\":%.2f,\"us_is_seq_dense_cold\":%.2f,\"us_ref_set_radixsort_cold\":%.2f,"
            "\"succ_queries\":%lld,\"bucket_visits\":%lld,\"heap_links\":%lld,\"full_visits\":%lld,\"splits\":%lld,"
            "\"max_alive_intervals\":%lld,"
            "\"ws_is_seq\":%zu,\"ws_is_fused\":%zu,\"ws_is_sparse\":%zu,\"ws_is_small\":%zu,\"reps\":%d}\n",
            DIST_NAMES[dist], N, C, load, identical ? "true" : "false", nb0, (long long)ct.D, (long long)ct.T,
            t_set_cmp.mn * 1e6, t_set_cnt.mn * 1e6, t_set_rdx.mn * 1e6, t_seg.mn * 1e6, t_is.mn * 1e6, t_fu.mn * 1e6,
            t_sp.mn * 1e6, t_sm.mn * 1e6, t_auto.mn * 1e6,
            t_set_cmp.md * 1e6, t_set_cnt.md * 1e6, t_set_rdx.md * 1e6, t_seg.md * 1e6, t_is.md * 1e6, t_fu.md * 1e6,
            t_sp.md * 1e6, t_sm.md * 1e6, t_auto.md * 1e6, GUARD_C_OVER_N,
            t_sm_cold * 1e6, t_is_cold * 1e6, t_set_cold * 1e6,
            (long long)ct.succ_queries, (long long)ct.bucket_visits, (long long)ct.heap_links,
            (long long)ct.full_visits, (long long)ct.splits, (long long)ct.max_alive,
            ws_is, ws_fu, ws_sp, ws_sm, reps);
        std::fflush(out);
        if (!identical) bad = 1;
    }
    return bad;
}

static std::vector<i64> parse_list(const char* s) {
    std::vector<i64> v;
    const char* p = s;
    while (*p) {
        char* e;
        double x = std::strtod(p, &e);
        if (e == p) break;
        v.push_back((i64)x);
        p = (*e == ',') ? e + 1 : e;
    }
    return v;
}

static int dist_id(const char* name) {
    for (int d = 0; d < NUM_DIST; ++d)
        if (!std::strcmp(name, DIST_NAMES[d])) return d;
    std::fprintf(stderr, "unknown distribution '%s'\n", name);
    std::exit(2);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
            "usage:\n"
            "  bfd fuzz <iters> <seed> [max_threads=2]\n"
            "  bfd grid <out.jsonl|-> <Ns> <Cs> <dists|all> <threads> <reps> [max_N_for_ref_set] [fused_par_max_threads=2] [par_only=0]\n"
            "  bfd small <out.jsonl|-> <dist> <C> <Ns> <reps> [guard_C_over_N]\n"
            "  bfd dump <dist> <N> <C> <seed> <prefix>          (writes prefix.w.i32, prefix.bin.i32)\n"
            "  bfd file <weights.i32> <C> <bins_out.i32>        (pack a weights file, all variants checked)\n"
            "Thread counts are set explicitly per row (num_threads); only is_par rows go above fused_par_max_threads.\n");
        return 2;
    }
    const std::string mode = argv[1];
    if (mode == "fuzz") return mode_fuzz(std::atoll(argv[2]), (u64)std::atoll(argv[3]), argc > 4 ? std::max(1, std::atoi(argv[4])) : 2);
    if (mode == "grid") {
        FILE* out = std::strcmp(argv[2], "-") ? std::fopen(argv[2], "a") : stdout;
        const std::vector<i64> Ns = parse_list(argv[3]), Cs = parse_list(argv[4]), th = parse_list(argv[6]);
        std::vector<int> dists;
        if (!std::strcmp(argv[5], "all")) { for (int d = 0; d < 7; ++d) dists.push_back(d); }
        else {
            std::string s = argv[5];
            size_t a = 0;
            while (a <= s.size()) {
                size_t e = s.find(',', a);
                if (e == std::string::npos) e = s.size();
                if (e > a) dists.push_back(dist_id(s.substr(a, e - a).c_str()));
                a = e + 1;
            }
        }
        const int reps = std::atoi(argv[7]);
        const i64 max_set = argc > 8 ? (i64)std::atof(argv[8]) : (i64)1 << 40;
        if (argc > 9) FUSED_PAR_MAX_THREADS = std::atoi(argv[9]);
        const bool par_only = argc > 10 && std::atoi(argv[10]) != 0;
        std::vector<int> threads(th.begin(), th.end());
        int bad = 0;
        for (i64 C : Cs)
            for (i64 N : Ns)
                for (int d : dists) {
                    std::vector<i32> w;
                    generate(d, (i32)N, (i32)C, 12345, w);
                    bad |= bench_instance(DIST_NAMES[d], w, (i32)C, threads, reps, N <= max_set, out, nullptr, par_only);
                }
        if (out != stdout) std::fclose(out);
        return bad;
    }
    if (mode == "small") {
        FILE* out = std::strcmp(argv[2], "-") ? std::fopen(argv[2], "a") : stdout;
        const int d = dist_id(argv[3]);
        const i32 C = std::atoi(argv[4]);
        const std::vector<i64> Ns64 = parse_list(argv[5]);
        std::vector<i32> Ns(Ns64.begin(), Ns64.end());
        const int reps = std::atoi(argv[6]);
        if (argc > 7) GUARD_C_OVER_N = std::atoi(argv[7]);
        const int bad = mode_small(out, d, C, Ns, reps);
        if (out != stdout) std::fclose(out);
        return bad;
    }
    if (mode == "dump") {
        const int d = dist_id(argv[2]);
        const i32 N = (i32)std::atof(argv[3]), C = std::atoi(argv[4]);
        const u64 seed = (u64)std::atoll(argv[5]);
        std::vector<i32> w, bins;
        generate(d, N, C, seed, w);
        const std::string prefix = argv[6];
        if (!write_i32_file((prefix + ".w.i32").c_str(), w)) return 3;
        const int bad = bench_instance(DIST_NAMES[d], w, C, std::vector<int>{2}, 1, true, stdout, &bins);
        if (!write_i32_file((prefix + ".bin.i32").c_str(), bins)) return 3;
        return bad;
    }
    if (mode == "file") {
        std::vector<i32> w, bins;
        if (!read_i32_file(argv[2], w)) return 3;
        const i32 C = std::atoi(argv[3]);
        const int bad = bench_instance("file", w, C, std::vector<int>{1, 2}, 1, true, stdout, &bins);
        if (!write_i32_file(argv[4], bins)) return 3;
        return bad;
    }
    std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
    return 2;
}
