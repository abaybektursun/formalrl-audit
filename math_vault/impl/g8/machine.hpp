// G8 interval state machines (THM-G2 Lemma 2): segment machine (lo-sorted slices of an append-only store),
// pairing-heap machine (G2), and the conversions between them.  Included after core.hpp.
#pragma once
#include "core.hpp"

namespace g8 {
inline i32 Machine::merge(i64 r) {                                   // all slices of bucket r -> one new sorted slice
    i32 m = 0, k = 0;
    for (i32 g = head[r]; g >= 0; g = sg_nx[g]) { m += sg_e[g] - sg_s[g]; ++k; }
    const size_t base = iv.size();
    iv.resize(base + (size_t)m);
    Iv* out = iv.data() + base;
    auto lt = [](const Iv& x, const Iv& y) { return x.lo < y.lo; };
    const i32 g0 = head[r];
    if (k == 2) {
        const i32 g1 = sg_nx[g0];
        std::merge(iv.data() + sg_s[g0], iv.data() + sg_e[g0], iv.data() + sg_s[g1], iv.data() + sg_e[g1], out, lt);
    } else {
        Iv* o = out;
        for (i32 g = g0; g >= 0; g = sg_nx[g]) o = std::copy(iv.data() + sg_s[g], iv.data() + sg_e[g], o);
        std::sort(out, out + m, lt);
    }
    const i32 g = (i32)sg_s.size();
    sg_s.push_back((i32)base); sg_e.push_back((i32)base + m); sg_nx.push_back(-1);
    head[r] = g;
    return g;
}

// Bucket r holds 2..8 slices: serve intervals in lo order by picking the minimum slice head; served intervals
// are copied (in order) into one new slice for bucket rm.  Returns true when the run ended in this bucket.
inline bool Machine::drain_multi(i64 r, i32 w, i32 q, i32 rm, i32 base, i32 wmin, i32& rem, i32& off) {
    i32 g[8], k = 0;
    for (i32 h = head[r]; h >= 0; h = sg_nx[h]) g[k++] = h;
    const i32 o0 = (i32)iv.size();
    bool split = false;
    for (;;) {
        i32 t = -1, best = 0;
        for (i32 u = 0; u < k; ++u)
            if (sg_s[g[u]] < sg_e[g[u]] && (t < 0 || iv[sg_s[g[u]]].lo < best)) { t = u; best = iv[sg_s[g[u]]].lo; }
        if (t < 0) break;
        const Iv v = iv[sg_s[g[t]]];
        const i64 cap = (i64)(v.hi - v.lo) * q;
        if (cap > rem) {
            const i32 f = rem / q, kk = rem - f * q, mid = v.lo + f + (kk ? 1 : 0);
            if ((i32)iv.size() > o0 && rm >= wmin) push_seg(rm, o0, (i32)iv.size());
            if (f) { emit(w, off, v.lo, v.lo + f, q, base); if (rm >= wmin) add_iv(rm, v.lo, v.lo + f); }
            if (kk) { emit(w, off, v.lo + f, v.lo + f + 1, kk, base); add_iv(r - (i64)kk * w, v.lo + f, v.lo + f + 1); }
            if (mid < v.hi) iv[sg_s[g[t]]].lo = mid; else ++sg_s[g[t]];
            rem = 0;
            split = true;
            break;
        }
        emit(w, off, v.lo, v.hi, q, base);
        rem -= (i32)cap;
        ++sg_s[g[t]];
        if (rm >= wmin) iv.push_back(v);
        if (rem == 0) break;
    }
    if (!split && (i32)iv.size() > o0 && rm >= wmin) push_seg(rm, o0, (i32)iv.size());
    i32 h = -1;                                       // relink the non-empty slices of bucket r
    for (i32 u = k - 1; u >= 0; --u) if (sg_s[g[u]] < sg_e[g[u]]) { sg_nx[g[u]] = h; h = g[u]; }
    head[r] = h;
    if (h < 0) succ.clear(r);
    return rem == 0;
}

inline bool Machine::run_seg(i32 C, size_t& s, i32& nb, i32& off) {  // false: merge budget exceeded, state handed to the heap
    const size_t D = dw.size();
    const i32 wmin = D ? dw[D - 1] : 1;
    i64 work = 0;
    for (; s < D; ++s) {
        if (work > 4 * (i64)(rec.size() + D) + 65536 || (DEBUG_MACHINE == 2 && 2 * s >= D && s)) { to_heap(); return false; }
        const i32 w = dw[s];
        i32 rem = dn[s];
        i64 r = succ.next(w);
        while (r >= 0) {
            const i32 q = (i32)(r / w), rm = (i32)(r - (i64)q * w), base = C - (i32)r;
            i32 g = head[r];
            if (sg_nx[g] >= 0) {
                int k = 0;
                for (i32 h = g; h >= 0 && k <= 8; h = sg_nx[h]) ++k;
                if (k <= 8) {                       // 2..8 slices: k-way drain, untouched remainders stay put
                    if (drain_multi(r, w, q, rm, base, wmin, rem, off)) break;
                    r = succ.next(r + 1);
                    continue;
                }
                g = merge(r);
                work += sg_e[g] - sg_s[g];
            }
            const i32 j0 = sg_s[g], e = sg_e[g];
            i32 j = j0;
            bool split = false;
            for (; j < e; ++j) {
                const Iv v = iv[j];
                const i64 cap = (i64)(v.hi - v.lo) * q;
                if (cap > rem) { split = true; break; }
                emit(w, off, v.lo, v.hi, q, base);
                rem -= (i32)cap;
                if (rem == 0) { ++j; break; }
            }
            if (j > j0 && rm >= wmin) push_seg(rm, j0, j);
            if (split) {
                const Iv v = iv[j];
                const i32 f = rem / q, k = rem - f * q, mid = v.lo + f + (k ? 1 : 0);
                if (f) { emit(w, off, v.lo, v.lo + f, q, base); if (rm >= wmin) add_iv(rm, v.lo, v.lo + f); }
                if (k) { emit(w, off, v.lo + f, v.lo + f + 1, k, base); add_iv(r - (i64)k * w, v.lo + f, v.lo + f + 1); }
                if (mid < v.hi) iv[j].lo = mid; else ++j;
                rem = 0;
            }
            sg_s[g] = j;
            if (j == e) { head[r] = -1; succ.clear(r); }
            if (rem == 0) break;
            r = succ.next(r + 1);
        }
        if (rem > 0) new_bins(C, w, rem, wmin, nb, off, true);
        run_rec[s + 1] = (i32)rec.size();               // published together with the run's records
        if (((s + 1) & 127) == 0 || s + 1 == D) done.store((i32)s + 1, std::memory_order_release);
    }
    return true;
}

inline void Machine::to_heap() {                                     // convert the segment state into pairing heaps
    pool.clear(); free_nodes.clear();
    ++heap_fallbacks;
    for (i64 r = succ.next(0); r >= 0; r = succ.next(r + 1)) {
        const i32 g0 = head[r];
        head[r] = -1;
        for (i32 g = g0; g >= 0; g = sg_nx[g])
            for (i32 j = sg_s[g]; j < sg_e[g]; ++j) put((i32)r, new_node(iv[j].lo, iv[j].hi));
    }
}

inline void Machine::to_seg() {                                      // convert pairing heaps into one sorted slice per bucket
    for (i64 r = succ.next(0); r >= 0; r = succ.next(r + 1)) {
        const i32 a = (i32)iv.size();
        for (i32 h = head[r]; h >= 0; h = pop_min(h)) iv.push_back(Iv{pool[h].lo, pool[h].hi});
        head[r] = -1;
        push_seg(r, a, (i32)iv.size());
    }
}

// Pairing-heap machine (G2), continues from run s.  With `sw`, returns early (s = next run) after a run that
// emitted >= 64 records: dense sweeps are where the segment machine wins (RESULTS.md section 3).
inline void Machine::run_heap(i32 C, size_t& s, i32& nb, i32& off, bool sw) {
    const size_t D = dw.size();
    const i32 wmin = D ? dw[D - 1] : 1;
    for (; s < D; ++s) {
        if (sw && s && (rec.size() - (size_t)run_rec[s - 1] >= 64 || (DEBUG_MACHINE == 4 && 2 * s >= D))) return;
        const i32 w = dw[s];
        i32 rem = dn[s];
        i64 r = succ.next(w);
        while (r >= 0) {
            const i32 q = (i32)(r / w), rm = (i32)(r - (i64)q * w), base = C - (i32)r;
            i32 h = head[r];
            for (;;) {
                const i32 lo = pool[h].lo, hi = pool[h].hi;
                const i64 cap = (i64)(hi - lo) * q;
                if (cap <= rem) {                                   // full visit
                    emit(w, off, lo, hi, q, base);
                    rem -= (i32)cap;
                    const i32 nh = pop_min(h);
                    if (rm >= wmin) put(rm, h); else free_nodes.push_back(h);
                    h = nh;
                    if (h < 0 || rem == 0) break;
                } else {                                            // run ends inside: split
                    const i32 f = rem / q, k = rem - f * q;
                    if (f) { emit(w, off, lo, lo + f, q, base); if (rm >= wmin) put(rm, new_node(lo, lo + f)); }
                    if (k) { emit(w, off, lo + f, lo + f + 1, k, base); put((i32)(r - (i64)k * w), new_node(lo + f, lo + f + 1)); }
                    const i32 mid = lo + f + (k ? 1 : 0);
                    if (mid < hi) pool[h].lo = mid;
                    else { const i32 nh = pop_min(h); free_nodes.push_back(h); h = nh; }
                    rem = 0;
                    break;
                }
            }
            head[r] = h;
            if (h < 0) succ.clear(r);
            if (rem == 0) break;
            r = succ.next(r + 1);
        }
        if (rem > 0) new_bins(C, w, rem, wmin, nb, off, false);
        run_rec[s + 1] = (i32)rec.size();               // published together with the run's records
        if (((s + 1) & 127) == 0 || s + 1 == D) done.store((i32)s + 1, std::memory_order_release);
    }
}

}  // namespace g8
