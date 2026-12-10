// G4 sorting kernels for the phase-split machine (impl/g4_fast_machine.hpp).  Intervals are packed u64 = lo<<32|hi,
// so u64 order is lo order (intervals are disjoint, lo values distinct).  All merges are branchless (cmov).
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

namespace g4 {
typedef int32_t i32;
typedef uint32_t u32;
typedef uint64_t u64;

template <class T> static inline T* grow(std::vector<T>& v, size_t n) { if (v.size() < n) v.resize(n); return v.data(); }
struct Run { const u64* p; i32 n; };          // lo-ascending run

static inline u64* merge_up(const u64* a, const u64* ae, const u64* b, const u64* be, u64* o) {
    while (a < ae && b < be) { const u64 x = *a, y = *b; const bool t = y < x; *o++ = t ? y : x; a += !t; b += t; }
    while (a < ae) *o++ = *a++;
    while (b < be) *o++ = *b++;
    return o;
}
static inline u64* merge_down(const Run& A, const Run& B, u64* o) {      // two ascending runs -> descending at o
    const u64 *a0 = A.p, *a = A.p + A.n, *b0 = B.p, *b = B.p + B.n;
    while (a > a0 && b > b0) { const u64 x = a[-1], y = b[-1]; const bool t = x > y; *o++ = t ? x : y; a -= t; b -= !t; }
    while (a > a0) *o++ = *--a;
    while (b > b0) *o++ = *--b;
    return o;
}
static inline void insertion_up(u64* a, size_t m) {
    for (size_t i = 1; i < m; ++i) {
        const u64 v = a[i];
        size_t j = i;
        while (j > 0 && a[j - 1] > v) { a[j] = a[j - 1]; --j; }
        a[j] = v;
    }
}
// Stable LSD radix sort of x[0..m) on lo (11-bit digits, only the digits that occur); y = scratch.  Returns the
// buffer holding the result (x or y).
static inline u64* radix_up(u64* x, u64* y, size_t m) {
    u64 orall = 0;
    for (size_t i = 0; i < m; ++i) orall |= x[i];
    for (int sh = 32; sh < 64 && (orall >> sh) != 0; sh += 11) {
        u32 cnt[2049] = {0};
        for (size_t i = 0; i < m; ++i) ++cnt[((x[i] >> sh) & 2047) + 1];
        for (int d = 0; d < 2048; ++d) cnt[d + 1] += cnt[d];
        for (size_t i = 0; i < m; ++i) y[cnt[(x[i] >> sh) & 2047]++] = x[i];
        std::swap(x, y);
    }
    return x;
}
// Sort an unordered bag in place-ish: returns a pointer to m ascending values (x or y).
static inline u64* sort_bag(u64* x, u64* y, size_t m) {
    if (m <= 32) { insertion_up(x, m); return x; }
    return radix_up(x, y, m);
}

// k >= 1 ascending runs, m intervals in total -> written descending at o; returns the new end.  Shape-adaptive:
// 1-2 runs: copy / one merge;  m <= 32: insertion sort;  k <= 48: Huffman-ordered merges (always the two
// shortest runs: O(m) for geometric run sizes as in adv_dense, O(m log k) worst);  else radix sort.
static inline u64* sort_runs(Run* rs, size_t k, size_t m, u64* o, std::vector<u64>& ta, std::vector<u64>& tb) {
    if (k == 1) { for (i32 j = rs[0].n - 1; j >= 0; --j) *o++ = rs[0].p[j]; return o; }
    if (k == 2) return merge_down(rs[0], rs[1], o);
    if (m <= 32 || k > 48) {
        u64* x = grow(ta, m);
        u64* e = x;
        for (size_t i = 0; i < k; ++i) e = std::copy(rs[i].p, rs[i].p + rs[i].n, e);
        x = sort_bag(x, grow(tb, m), m);
        for (size_t i = m; i > 0; --i) *o++ = x[i - 1];
        return o;
    }
    int lg = 1;
    while ((1ull << lg) < k) ++lg;
    u64* x = grow(ta, m * (size_t)(lg + 2));          // Huffman total <= m (log2 k + 1)
    while (k > 2) {                                     // merge the two shortest runs
        size_t a = 0, b = 1;
        if (rs[b].n < rs[a].n) std::swap(a, b);
        for (size_t i = 2; i < k; ++i)
            if (rs[i].n < rs[a].n) { b = a; a = i; } else if (rs[i].n < rs[b].n) b = i;
        u64* const x0 = x;
        x = merge_up(rs[a].p, rs[a].p + rs[a].n, rs[b].p, rs[b].p + rs[b].n, x);
        rs[a] = Run{x0, (i32)(x - x0)};
        rs[b] = rs[--k];
    }
    return merge_down(rs[0], rs[1], o);
}
}  // namespace g4
