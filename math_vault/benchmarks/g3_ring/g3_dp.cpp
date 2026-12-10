// G3 ring scheduling: exact DP kernel (k in {2,3}; variants V and F; primary and lexicographic).
// Bit-exact twin of verify/g3_ring_ref.py::solve_dp (same operation order; build with
// -ffp-contract=off and WITHOUT -ffast-math).  Single-threaded.
//
// Discrete state: (b, e) = last chunk (b, e].  Tuples per state:
//   k = 2 : A = max(G_i, W_{i-1})                                   -> front size 1 (scalar DP)
//   k = 3 : (a, P, A), a = start of chunk i-1 (larger is better), P = max(G_i, W_{i-2}) <= A
//           a = IRR (and P := A) when no third chunk can ever be co-alive with chunks i-1, i.
//   lex   : additionally (dP, dA) = the same quantities of the barrier "d-recurrence".
// Transition to chunk (e, e2]:
//   W  = max(A, theta) + omega(b,e)
//   G' = (fit3 ? P : fit2 ? A : W) + gamma(e,e2)
//   A' = max(G', W),  P' = max(G', A),  a' = b
// Dominance x <= y :  A_x<=A_y, P_x<=P_y, (a_y==IRR or a_x>=a_y) [, dA, dP].
#include <cstdint>
#include <climits>
#include <cmath>
#include <limits>
#include <vector>

namespace {
struct Tup {
    double P, A, dP, dA;
    int32_t a, start;
    int64_t parent;
};
const int32_t IRR = INT32_MAX;

inline bool dom(const Tup& x, const Tup& y, bool lex) {
    if (x.A > y.A || x.P > y.P) return false;
    if (!(y.a == IRR || x.a >= y.a)) return false;
    if (lex && (x.dA > y.dA || x.dP > y.dP)) return false;
    return true;
}
}  // namespace

extern "C" int g3_dp(int T, const int64_t* S, double ag, double bg, double aw, double bw, double theta,
                     int k, int64_t M, int variantF, int lex_, double C_prune, double rel_tol,
                     double* out_C, double* out_D, int32_t* out_cuts, int32_t* out_ncuts,
                     int64_t* stats) {
    const bool lex = lex_ != 0, isF = variantF != 0;
    const double NEG = -std::numeric_limits<double>::infinity();
    const double INF = std::numeric_limits<double>::infinity();
    if (k != 2 && k != 3) return -2;
    auto cap_ok = [&](int64_t B) { return isF ? (B * (int64_t)k <= M) : (B <= M); };
    // hi[b] = largest e with cap_ok(S[e]-S[b])
    std::vector<int32_t> hi(T + 1);
    {
        int e = 0;
        for (int b = 0; b <= T; ++b) {
            if (e < b) e = b;
            while (e < T && cap_ok(S[e + 1] - S[b])) ++e;
            hi[b] = e;
        }
    }
    std::vector<int64_t> offS(T + 2, 0);
    for (int b = 0; b <= T; ++b) offS[b + 1] = offS[b] + (hi[b] - b);
    const int64_t nstates = offS[T + 1];
    std::vector<int64_t> fstart(nstates, 0);
    std::vector<int32_t> fcnt(nstates, 0);
    std::vector<Tup> pool;
    pool.reserve((size_t)nstates + 16);
    int maxw = 0;
    for (int b = 0; b < T; ++b) if (hi[b] - b > maxw) maxw = hi[b] - b;
    std::vector<std::vector<Tup>> tmp(maxw + 1);
    int64_t n_trans = 0, n_cmp = 0, n_pruned = 0, max_front = 0, n_nonempty = 0;
    const double prune_thr = (C_prune < INF) ? C_prune * (1.0 + (rel_tol > 5e-10 ? 2.0 * rel_tol : 1e-9)) + 1e-300 : INF;
    const int64_t Stot = S[T];
    const double last_om_lb = aw + bw * (double)(S[T] - S[T - 1]);

    auto consider = [&](std::vector<Tup>& fr, const Tup& nt, int b, int e, int e2) {
        // nt is a tuple for state (e, e2) created from a source ending at e (chunk (b,e])
        if (prune_thr < INF) {
            double om2 = aw + bw * (double)(S[e2] - S[e]);
            double lb1 = (nt.A >= theta ? nt.A : theta) + om2;
            double lb2 = nt.P;
            if (e2 < T) {
                lb1 += aw + bw * (double)(Stot - S[e2]);
                lb2 += ag * (double)(T - e2) + bg * (double)(Stot - S[e2]) + last_om_lb;
            } else {
                lb2 = lb1;
            }
            if (lb1 > prune_thr || lb2 > prune_thr) { ++n_pruned; return; }
        }
        for (const Tup& x : fr) { ++n_cmp; if (dom(x, nt, lex)) return; }
        size_t w = 0;
        for (size_t r = 0; r < fr.size(); ++r) {
            ++n_cmp;
            if (!dom(nt, fr[r], lex)) { if (w != r) fr[w] = fr[r]; ++w; }
        }
        fr.resize(w);
        fr.push_back(nt);
        (void)b;
    };
    auto freeze = [&](int e) {
        for (int e2 = e + 1; e2 <= hi[e]; ++e2) {
            std::vector<Tup>& fr = tmp[e2 - e - 1];
            int64_t id = offS[e] + (e2 - e - 1);
            fstart[id] = (int64_t)pool.size();
            fcnt[id] = (int32_t)fr.size();
            if (!fr.empty()) ++n_nonempty;
            if ((int64_t)fr.size() > max_front) max_front = (int64_t)fr.size();
            pool.insert(pool.end(), fr.begin(), fr.end());
            fr.clear();
        }
    };

    // origin -> first chunk (0, e2]
    for (int e2 = 1; e2 <= hi[0]; ++e2) {
        double gam = ag * (double)e2 + bg * (double)(S[e2] - S[0]);
        double G = 0.0 + gam;
        Tup nt;
        nt.A = G; nt.P = G; nt.dA = NEG; nt.dP = NEG; nt.start = 0; nt.parent = -1;
        bool irr = (k == 2) || e2 == T || (!isF && S[e2 + 1] - S[0] > M);
        nt.a = irr ? IRR : 0;
        ++n_trans;
        consider(tmp[e2 - 1], nt, 0, 0, e2);
    }
    freeze(0);

    for (int e = 1; e < T; ++e) {
        if (hi[e] == e) { freeze(e); continue; }
        for (int b = e - 1; b >= 0; --b) {
            if (hi[b] < e) break;                // S positive increasing => smaller b also fail
            int64_t id = offS[b] + (e - b - 1);
            int32_t cnt = fcnt[id];
            if (!cnt) continue;
            const double om = aw + bw * (double)(S[e] - S[b]);
            for (int32_t q = 0; q < cnt; ++q) {
                const int64_t tix = fstart[id] + q;
                const Tup t = pool[tix];
                const double W = (t.A >= theta ? t.A : theta) + om;
                const double dW = lex ? ((t.dA >= 0.0 ? t.dA : 0.0) + om) : NEG;
                for (int e2 = e + 1; e2 <= hi[e]; ++e2) {
                    const double gam = ag * (double)(e2 - e) + bg * (double)(S[e2] - S[e]);
                    const bool fit3 = (k == 3) && t.a != IRR && (isF || S[e2] - S[t.a] <= M);
                    const bool fit2 = isF ? true : (S[e2] - S[b] <= M);
                    const double G2 = (fit3 ? t.P : (fit2 ? t.A : W)) + gam;
                    Tup nt;
                    nt.A = G2 >= W ? G2 : W;
                    const bool irr = (k == 2) || e2 == T || (!isF && S[e2 + 1] - S[b] > M);
                    nt.P = irr ? nt.A : (G2 >= t.A ? G2 : t.A);
                    nt.a = irr ? IRR : (isF ? 0 : b);
                    if (lex) {
                        const double dG2 = (fit3 ? t.dP : (fit2 ? t.dA : dW)) + gam;
                        nt.dA = dG2 >= dW ? dG2 : dW;
                        nt.dP = irr ? nt.dA : (dG2 >= t.dA ? dG2 : t.dA);
                    } else {
                        nt.dA = NEG; nt.dP = NEG;
                    }
                    nt.start = e;
                    nt.parent = tix;
                    ++n_trans;
                    consider(tmp[e2 - e - 1], nt, b, e, e2);
                }
            }
        }
        freeze(e);
    }

    // primary optimum, then (lex) min barrier tail D among final tuples with C <= C*(1+rel_tol)
    double bestC = INF, bestD = INF, selC = INF;
    int64_t best = -1;
    for (int pass = 0; pass < 2; ++pass) {
        const double thr = bestC * (1.0 + rel_tol);
        for (int b = T - 1; b >= 0; --b) {
            if (hi[b] < T) break;
            int64_t id = offS[b] + (T - b - 1);
            const double om = aw + bw * (double)(S[T] - S[b]);
            for (int32_t q = 0; q < fcnt[id]; ++q) {
                const Tup& t = pool[fstart[id] + q];
                double C = (t.A >= theta ? t.A : theta) + om;
                double D = lex ? ((t.dA >= 0.0 ? t.dA : 0.0) + om) : 0.0;
                if (pass == 0) { if (C < bestC) bestC = C; }
                else if (C <= thr && (D < bestD || (D == bestD && C < selC))) { bestD = D; selC = C; best = fstart[id] + q; }
            }
        }
    }
    stats[0] = n_nonempty;
    stats[1] = n_trans;
    stats[2] = n_cmp;
    stats[3] = max_front;
    stats[4] = (int64_t)pool.size();
    stats[5] = (int64_t)(pool.capacity() * sizeof(Tup) + nstates * (sizeof(int64_t) + sizeof(int32_t)) +
                         (T + 2) * (sizeof(int64_t) + sizeof(int32_t)));
    stats[6] = n_pruned;
    stats[7] = nstates;
    *out_C = bestC;
    *out_D = bestD;
    *out_ncuts = 0;
    if (best < 0) return 1;      // infeasible
    int nc = 0;
    for (int64_t t = best; t >= 0; t = pool[t].parent)
        if (pool[t].start > 0) out_cuts[nc++] = pool[t].start;
    for (int i = 0; i < nc / 2; ++i) { int32_t x = out_cuts[i]; out_cuts[i] = out_cuts[nc - 1 - i]; out_cuts[nc - 1 - i] = x; }
    *out_ncuts = nc;
    return 0;
}
