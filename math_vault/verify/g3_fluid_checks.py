"""G3 fluid closed forms -- exact-arithmetic check functions (coord-4).

Statements and proofs: notes/coord-4/g3_fluid_closed_form.md (numbering "Thm n" below refers to it).

Every check compares the float module ``g3_fluid_ref`` against an independent implementation of the
closed forms in exact rational arithmetic (``fractions.Fraction``), whose optimality is certified per
instance by an exact LP dual certificate (weak duality, Thm 1/2), and against ``spec_recurrence`` evaluated
in exact arithmetic.  Derivatives are checked exactly with forward-mode dual numbers over Fraction.
Each ``check_*`` returns a dict of statistics and raises AssertionError on the first failure.
``run_all(n)`` runs everything; the defaults keep the whole suite well under 5 s.
No side effects at import.
"""
import math
import os
import random
import sys
from fractions import Fraction as Fr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g3_fluid_ref as g  # noqa: E402

__all__ = ["exact_fixed_K", "exact_Kstar", "exact_opt", "dual_bound", "rand_instance",
           "check_fixed_K", "check_Kstar", "check_barrier_tq", "check_pareto", "check_sensitivities",
           "check_lp", "check_edges", "check_lambert", "check_k2_arena", "run_all"]


# --------------------------------------------------------------------------- dual numbers over Fraction
class _D:
    """Forward-mode dual number v + d*eps (eps^2 = 0); comparisons use the value only."""
    __slots__ = ("v", "d")

    def __init__(self, v, d=0):
        self.v, self.d = v, d

    @staticmethod
    def _c(o):
        return o if isinstance(o, _D) else _D(o, 0)

    def __add__(self, o):
        o = _D._c(o)
        return _D(self.v + o.v, self.d + o.d)

    __radd__ = __add__

    def __sub__(self, o):
        o = _D._c(o)
        return _D(self.v - o.v, self.d - o.d)

    def __rsub__(self, o):
        return _D._c(o) - self

    def __mul__(self, o):
        o = _D._c(o)
        return _D(self.v * o.v, self.d * o.v + self.v * o.d)

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = _D._c(o)
        return _D(self.v / o.v, (self.d * o.v - self.v * o.d) / (o.v * o.v))

    def __rtruediv__(self, o):
        return _D._c(o) / self

    def __neg__(self):
        return _D(-self.v, -self.d)

    def __pow__(self, n):
        out = _D(1, 0)
        for _ in range(n):
            out = out * self
        return out

    def __lt__(self, o):
        return self.v < _D._c(o).v

    def __le__(self, o):
        return self.v <= _D._c(o).v

    def __gt__(self, o):
        return self.v > _D._c(o).v

    def __ge__(self, o):
        return self.v >= _D._c(o).v

    def __eq__(self, o):
        return self.v == _D._c(o).v

    __hash__ = None


def _v(x):
    return x.v if isinstance(x, _D) else x


# --------------------------------------------------------------------------- exact closed forms
def _tables(rho, n):
    """sig[m] = sigma_m = sum_{j<m} rho^j, Sg[m] = Sigma_m = sum_{j=1}^{m-1} sigma_j, m = 0..n."""
    sig, p = [0], 1
    for _ in range(n):
        sig.append(sig[-1] + p)
        p = p * rho
    Sg = [0] * (n + 1)
    for m in range(2, n + 1):
        Sg[m] = Sg[m - 1] + sig[m - 1]
    return sig, Sg


def exact_fixed_K(S, K, bg, aw, bw, L=None):
    """Exact optimum of the fixed-K fluid problem (Thm 1 no cap, Thm 2 cap).

    Returns dict(c, B, regime, lo, hi): c = c_K = min_B max_i h_i(B), B an optimiser (unique if
    regime != 'degenerate'), [lo, hi] the support of the optimal dual weights lambda."""
    a, rho = aw / bg, bw / bg
    if L is not None and K * L < S:
        return dict(c=None, B=None, regime="infeasible", lo=None, hi=None)
    sig, Sg = _tables(rho, K + 1)

    def ramp(x, i):                        # chunk i (1-based) of the no-idle ramp started at x
        return rho ** (i - 1) * x + a * sig[i - 1]

    z = [a * sig[j] if L is None else min(L, a * sig[j]) for j in range(K)]     # zero-start capped ramp
    if S <= sum(z):                         # Phi_K >= S: c_K = 0, attained only with B_1 = 0
        B, left = [], S
        for zi in z:
            b = min(zi, left)
            B.append(b)
            left = left - b
        return dict(c=0 * S, B=B, regime="degenerate", lo=1, hi=1)
    if L is None or a + rho * L >= L:       # case A: rho >= 1 or L <= B*  -> capped ramp
        for n in range(K if L is None else 1, K + 1):
            B1 = (S - a * Sg[n] - (K - n) * (0 if L is None else L)) / sig[n]
            if B1 <= 0:
                continue
            if L is not None and (B1 > L or ramp(B1, n) > L or (n < K and ramp(B1, n + 1) < L)):
                continue
            B = [ramp(B1, i) for i in range(1, n + 1)] + [L] * (K - n)
            return dict(c=bg * B1, B=B, regime="ramp", lo=1, hi=n)
        raise AssertionError("case A: no regime found (contradicts Thm 2)")
    B1 = (S - a * Sg[K]) / sig[K]           # case B: rho < 1 and L > B*
    if B1 <= L:
        return dict(c=bg * B1, B=[ramp(B1, i) for i in range(1, K + 1)], regime="ramp", lo=1, hi=K)
    d = (bg - bw) * L - aw
    for q in range(1, K):
        m = K - q
        bq = (S - q * L - a * Sg[m]) / sig[m]
        if rho * L + a < bq <= L:
            B = [L] * q + [ramp(bq, i) for i in range(1, m + 1)]
            return dict(c=q * d + bg * bq, B=B, regime="headcap", lo=q + 1, hi=K)
    raise AssertionError("case B: no regime found (contradicts Thm 2)")


def _h(B, bg, aw, bw):
    P, h = 0, []
    for i, b in enumerate(B, start=1):
        h.append(bg * (P + b) - bw * P - (i - 1) * aw)
        P = P + b
    return h


def _lam(K, bw, bg, lo, hi):
    rho = bw / bg
    m = hi - lo + 1
    sm = sum(rho ** j for j in range(m))
    return [0 * rho if not lo <= i <= hi else rho ** (hi - i) / sm for i in range(1, K + 1)], sm


def dual_bound(S, K, bg, aw, bw, L, lam):
    """Weak-duality lower bound D(lambda) = min_{B in box, sum B = S} sum_i lambda_i h_i(B) (exact)."""
    Lam = [0] * (K + 2)
    for i in range(K, 0, -1):
        Lam[i] = Lam[i + 1] + lam[i - 1]
    kap = [bg * Lam[j] - bw * Lam[j + 1] for j in range(1, K + 1)]
    const = -aw * sum(lam[i - 1] * (i - 1) for i in range(1, K + 1))
    if L is None:
        return min(kap) * S + const
    left, val = S, 0
    for kj in sorted(kap):                  # fractional knapsack: cheapest coefficients first
        t = min(L, left)
        val, left = val + kj * t, left - t
    assert left == 0
    return val + const


def exact_Kstar(S, bg, aw, bw, L=None, Kmax=100000):
    """K* = max{K >= 1 : Phi_K < S}, Phi_K = sum_{j<K} min(L, a sigma_j) (Thm 3)."""
    a, rho = aw / bg, bw / bg
    K, Phi, sigK, pw = 1, 0, 1, rho                 # Phi = Phi_1 = 0, sigK = sigma_1
    while K < Kmax:
        nxt = Phi + (a * sigK if L is None else min(L, a * sigK))      # Phi_{K+1}
        if not nxt < S:
            return K
        K, Phi, sigK, pw = K + 1, nxt, sigK + pw, pw * rho
    raise AssertionError("Kmax reached")


def exact_opt(S, bg, aw, bw, r=0, L=None):
    """Exact C*(r) = beta_w S + min_K [K alpha_w + max(r, c_K)] by enumeration of K in [K_min, K*+1]
    (Thm 3/4); ties -> fewer chunks.  Returns dict(C, K, c, sol, mode, Kstar, table)."""
    Ks = exact_Kstar(S, bg, aw, bw, L)
    Kmin = 1 if L is None else max(1, math.ceil(_v(S) / _v(L)))
    table, best = {}, None
    for K in range(Kmin, Ks + 2):
        sol = exact_fixed_K(S, K, bg, aw, bw, L)
        c = sol["c"]
        C = bw * S + K * aw + (r if r > c else c)
        table[K] = (C, c, sol)
        if best is None or C < best[0]:
            best = (C, K, c, sol)
    C, K, c, sol = best
    return dict(C=C, K=K, c=c, sol=sol, mode="barrier" if r > c else "path", Kstar=Ks, table=table)


# --------------------------------------------------------------------------- random instances
def rand_instance(rng, cap=None, rho_kind=None, smax=20):
    """Random exact instance (S, b_g, alpha_w, beta_w, L); rho in (0,1), {1} or (1,4]."""
    bg = Fr(rng.randint(1, 30), rng.randint(1, 10))
    rk = rng.randrange(3) if rho_kind is None else rho_kind
    rho = [Fr(rng.randint(1, 19), 20), Fr(1), Fr(rng.randint(21, 80), 20)][rk]
    aw = Fr(rng.randint(1, 30), rng.randint(1, 10))
    a = aw / bg
    S = a * Fr(rng.randint(1, 20 * smax), 20)
    capm = rng.randrange(2) if cap is None else cap
    L = None
    if capm:
        if rho < 1 and rng.random() < 0.4:                     # force L > B*  (case B, head-cap)
            L = a / (1 - rho) * Fr(rng.randint(21, 80), 20)
            S = L * Fr(rng.randint(12, 80), 10)
        else:
            L = S / Fr(rng.randint(11, 100), 10)
    return S, bg, aw, rho * bg, L


def _rel(x, y):
    return abs(float(x) - float(y)) / max(1e-300, abs(float(y)))


def _f(x):
    return None if x is None else float(x)


# --------------------------------------------------------------------------- checks
def check_fixed_K(n=40, seed=1):
    """Thm 1/2: exact optimiser + exact dual certificate + exact spec recurrence; module idle_budget."""
    rng, st = random.Random(seed), dict(n=0, ramp=0, headcap=0, degenerate=0, max_rel_module=0.0)
    while st["n"] < n:
        S, bg, aw, bw, L = rand_instance(rng)
        Ks = exact_Kstar(S, bg, aw, bw, L)
        Kmin = 1 if L is None else max(1, math.ceil(S / L))
        K = rng.randint(Kmin, Ks + 2) if rng.random() < 0.5 else min(Ks + 2, Kmin + rng.randint(0, 2))
        sol = exact_fixed_K(S, K, bg, aw, bw, L)
        c, B = sol["c"], sol["B"]
        assert sum(B) == S and min(B) >= 0 and (L is None or max(B) <= L)
        h = _h(B, bg, aw, bw)
        assert max(h) == c, "primal value"
        if sol["regime"] == "degenerate":
            lam = [Fr(1)] + [Fr(0)] * (K - 1)
            assert K > Ks and c == 0
        else:
            lam, _ = _lam(K, bw, bg, sol["lo"], sol["hi"])
            assert K <= Ks and c > 0 and min(B) > 0
            assert all(h[i - 1] == c for i in range(sol["lo"], sol["hi"] + 1)), "no idle on the support"
        assert sum(lam) == 1 and min(lam) >= 0
        assert dual_bound(S, K, bg, aw, bw, L, lam) == c, "dual certificate"
        W = g.spec_recurrence(B, bg, aw, bw, 0)[1][-1]
        assert W == K * aw + bw * S + c, "spec recurrence (exact)"
        cm, Bm, info = g.idle_budget(float(S), K, float(bg), float(aw), float(bw), _f(L))
        if sol["regime"] == "degenerate":
            assert cm <= 1e-12 * float(bg * S)        # exact ties S = Phi_K may come back as a ~0 'ramp'
        else:
            assert info["regime"] == sol["regime"], (info, sol["regime"])
            e = max(_rel(cm, c), max(abs(float(x) - float(y)) for x, y in zip(Bm, B)) / float(S))
            assert e < 1e-10, e
            st["max_rel_module"] = max(st["max_rel_module"], e)
            if L is None:
                e2 = max(abs(float(x) - float(y)) for x, y in zip(g.no_idle_chunks(float(S), K, float(bg),
                                                                                 float(aw), float(bw)), B))
                assert e2 < 1e-10 * float(S)
        st[sol["regime"]] += 1
        st["n"] += 1
    return st


def check_Kstar(n=25, seed=2):
    """Thm 3: K* optimal and unique; c_K > alpha_w <=> K < K*; prepend inequality; C bracket; module."""
    rng, st = random.Random(seed), dict(n=0, maxK=0)
    while st["n"] < n:
        S, bg, aw, bw, L = rand_instance(rng)
        opt = exact_opt(S, bg, aw, bw, 0, L)
        Ks, tab = opt["Kstar"], opt["table"]
        assert opt["K"] == Ks, "argmin = K*"
        assert all(tab[K][0] > opt["C"] for K in tab if K < Ks), "strictly worse below K*"
        assert all(tab[K][0] >= opt["C"] for K in tab if K > Ks)
        for K in tab:
            assert (tab[K][1] > aw) == (K < Ks), "c_K > alpha_w iff K < K*"
            if K + 1 in tab:
                assert tab[K + 1][1] <= max(0, tab[K][1] - aw), "prepend inequality"
        assert bw * S + Ks * aw < opt["C"] <= bw * S + (Ks + 1) * aw, "bracket"
        assert g._Kstar(float(S), float(bg), float(aw), float(bw), _f(L)) == Ks
        assert g.optimal_K(float(S), float(bg), float(aw), float(bw), 0.0, _f(L)) == Ks
        assert _rel(g.cmax_fluid(float(S), float(bg), float(aw), float(bw), 0.0, _f(L)), opt["C"]) < 1e-11
        st["maxK"] = max(st["maxK"], Ks)
        st["n"] += 1
    return st


def _tq_exact(S, bg, aw, bw, tau, L):
    opt = exact_opt(S, bg, aw, bw, tau, L)
    Kopt = min(K for K, v in opt["table"].items() if v[0] == opt["C"])       # fewest optimal chunks
    return opt, opt["C"] - tau - bw * S - Kopt * aw


def check_barrier_tq(n=25, seed=3):
    """Thm 4/5: C*(r) two-candidate rule; t_q* formula; t_q* <= alpha_w; module optimal_schedule/tq_star."""
    rng, st = random.Random(seed), dict(n=0, path=0, barrier=0, tq_pos=0)
    while st["n"] < n:
        S, bg, aw, bw, L = rand_instance(rng)
        tau = bg * S * Fr(rng.randint(0, 120), 100) * [Fr(1, 20), Fr(3, 10), Fr(1)][rng.randrange(3)]
        opt, tq = _tq_exact(S, bg, aw, bw, tau, L)
        tq = max(tq, 0)
        Cr = opt["C"]
        assert exact_opt(S, bg, aw, bw, tau + tq, L)["C"] == Cr
        assert exact_opt(S, bg, aw, bw, tau + tq + Fr(1, 10 ** 9) * bg * S, L)["C"] > Cr
        assert tq <= aw, "t_q* <= alpha_w"
        sel = opt["sol"]
        W = g.spec_recurrence(sel["B"], bg, aw, bw, tau + tq)[1][-1] if sel["regime"] != "degenerate" else None
        if W is not None:
            assert W == Cr
        ms = g.optimal_schedule(float(S), float(bg), float(aw), float(bw), float(tau), _f(L))
        assert _rel(ms["C"], Cr) < 1e-11
        tm = g.tq_star(float(S), float(bg), float(aw), float(bw), float(tau), _f(L))
        assert abs(tm["t_q"] - float(tq)) < 1e-10 * float(Cr), (tm, float(tq))
        st[opt["mode"]] += 1
        st["tq_pos"] += tq > 0
        st["n"] += 1
    return st


def check_pareto(n=25, seed=4):
    """Thm 7: Pareto front of (C_max, downtime) = brute-force front over K; module pareto_points (fixed)."""
    rng, st = random.Random(seed), dict(n=0, with_barrier_point=0)
    while st["n"] < n:
        S, bg, aw, bw, L = rand_instance(rng)
        tau = bg * S * Fr(rng.randint(0, 100), 100) * [Fr(1, 20), Fr(3, 10), Fr(1)][rng.randrange(3)]
        opt = exact_opt(S, bg, aw, bw, tau, L)
        pts = {K: (v[0], tau + K * aw + bw * S) for K, v in opt["table"].items()}
        for K in range(max(pts) + 1, max(pts) + 4):
            pts[K] = (K * aw + bw * S + tau, tau + K * aw + bw * S)
        front = sorted(K for K, (C, D) in pts.items()
                       if not any(C2 <= C and D2 <= D and (C2 < C or D2 < D) for C2, D2 in pts.values()))
        mod = g.pareto_points(float(S), float(bg), float(aw), float(bw), float(tau), _f(L))
        assert sorted(p["K"] for p in mod) == front, (front, [p["K"] for p in mod])
        for p in mod:
            assert _rel(p["C"], pts[p["K"]][0]) < 1e-11 and _rel(p["Dn"], pts[p["K"]][1]) < 1e-11
        st["with_barrier_point"] += any(p["t_q"] == 0.0 and opt["table"].get(p["K"], (0, 1))[1] < tau
                                        for p in mod)
        st["n"] += 1
    return st


_NAMES = ("S", "b_g", "alpha_w", "beta_w", "tau", "L")


def _strict(S, bg, aw, bw, r, L, opt):
    """Validity conditions of Thm 6 (all strict): unique optimal K, r != c_K, interior regime."""
    vals = sorted(v[0] for v in opt["table"].values())
    if len(vals) > 1 and vals[1] == vals[0]:
        return False
    if r == opt["c"] or (L is not None and opt["K"] * L == S):     # S = K L: K_min jumps, C* jumps
        return False
    if opt["mode"] == "barrier":
        return True
    sol = opt["sol"]
    if sol["regime"] == "degenerate":
        return False
    if L is None:
        return True
    a, rho = aw / bg, bw / bg
    if a + rho * L == L or opt["K"] * L == S:
        return False
    B, K = sol["B"], opt["K"]
    if sol["regime"] == "ramp":
        nn = sol["hi"]
        nxt = rho * B[nn - 1] + a
        return B[nn - 1] < L and (nn == K or nxt > L)
    q = sol["lo"] - 1
    return rho * L + a < B[q] < L


def check_sensitivities(n=20, seed=5):
    """Thm 6 (envelope): exact dual-number derivative of C* == exact envelope formula == module."""
    rng, st = random.Random(seed), dict(n=0, skipped=0, path=0, barrier=0, max_rel_module=0.0)
    while st["n"] < n:
        S, bg, aw, bw, L = rand_instance(rng)
        r = bg * S * Fr(rng.randint(0, 100), 100) * [Fr(0), Fr(1, 20), Fr(1, 2)][rng.randrange(3)]
        opt = exact_opt(S, bg, aw, bw, r, L)
        if not _strict(S, bg, aw, bw, r, L, opt):
            st["skipped"] += 1
            continue
        x0 = [S, bg, aw, bw, r, L]
        K = opt["K"]
        # exact envelope formula
        if opt["mode"] == "barrier":
            env = dict(S=bw, b_g=0, alpha_w=K, beta_w=S, tau=1, L=0)
        else:
            sol = opt["sol"]
            lo, hi = sol["lo"], sol["hi"]
            lam, sm = _lam(K, bw, bg, lo, hi)
            P = [0]
            for b in sol["B"]:
                P.append(P[-1] + b)
            mu = bg / sm
            Lam = [0] * (K + 2)
            for i in range(K, 0, -1):
                Lam[i] = Lam[i + 1] + lam[i - 1]
            nu = [max(0, mu - (bg * Lam[j] - bw * Lam[j + 1])) for j in range(1, K + 1)]
            env = dict(S=bw + mu, b_g=sum(lam[i - 1] * P[i] for i in range(1, K + 1)),
                       alpha_w=sum(lam[i - 1] * (K - i + 1) for i in range(1, K + 1)),
                       beta_w=sum(lam[i - 1] * (S - P[i - 1]) for i in range(1, K + 1)), tau=0,
                       L=-sum(nu) if L is not None else 0)
        ms = g.sensitivities(float(S), float(bg), float(aw), float(bw), float(r), _f(L))
        for j, name in enumerate(_NAMES):
            if name == "L" and L is None:
                continue
            xs = [_D(x, 1 if k == j else 0) if x is not None else None for k, x in enumerate(x0)]
            Cd = exact_opt(xs[0], xs[1], xs[2], xs[3], xs[4], xs[5])["C"]
            assert Cd.v == opt["C"] and Cd.d == env[name], (name, Cd.d, env[name])
            h = Fr(1, 10 ** 30) * (x0[j] if x0[j] != 0 else 1)
            xp = list(x0)
            xp[j] = x0[j] + h
            dq = (exact_opt(*xp)["C"] - opt["C"]) / h
            assert abs(dq - env[name]) <= Fr(1, 10 ** 20) * (1 + abs(env[name])), (name, float(dq))
            e = abs(ms[name] - float(env[name])) / (1 + abs(float(env[name])))
            assert e < 1e-9, (name, ms[name], float(env[name]))
            st["max_rel_module"] = max(st["max_rel_module"], e)
        st[opt["mode"]] += 1
        st["n"] += 1
    return st


def check_lp(n=6, seed=6):
    """Independent LP (numeric_opt, HiGHS) per K and overall vs exact values."""
    rng, st = random.Random(seed), dict(n=0, nK=0, max_rel=0.0)
    while st["n"] < n:
        S, bg, aw, bw, L = rand_instance(rng, smax=8)
        r = bg * S * Fr(rng.randint(0, 100), 100) * [Fr(0), Fr(1, 20), Fr(1, 2)][rng.randrange(3)]
        opt = exact_opt(S, bg, aw, bw, r, L)
        Ks = list(opt["table"]) + [max(opt["table"]) + 1]
        C, K, B, tab = g.numeric_opt(float(S), float(bg), float(aw), float(bw), float(r), _f(L), Ks=Ks)
        for KK, CK in tab.items():
            ex = opt["table"][KK][0] if KK in opt["table"] else bw * S + KK * aw + r
            e = _rel(CK, ex)
            assert e < 1e-7, (KK, CK, float(ex))
            st["max_rel"] = max(st["max_rel"], e)
            st["nK"] += 1
        assert _rel(C, opt["C"]) < 1e-7
        st["n"] += 1
    return st


def check_edges():
    """alpha_w = 0 (Prop 0), rho = 1 and rho > 1, cap binding from chunk 1, S tiny (K* = 1), r large."""
    st = {}
    # alpha_w = 0: fixed-K closed form holds, C(K) strictly decreasing to max(b_g S, beta_w S + r); module raises
    for rho in (Fr(1, 2), Fr(1), Fr(3)):
        S, bg, bw, r = Fr(7), Fr(3, 2), rho * Fr(3, 2), Fr(1, 3)
        prev = None
        for K in range(1, 30):
            sol = exact_fixed_K(S, K, bg, Fr(0), bw)
            sig = sum(rho ** j for j in range(K))
            assert sol["c"] == bg * S / sig and sol["regime"] == "ramp"
            assert g.spec_recurrence(sol["B"], bg, 0, bw, 0)[1][-1] == bw * S + sol["c"]
            CK = bw * S + max(r, sol["c"])
            lim = max(bg * S, bw * S + r)
            assert CK > lim or (CK == lim and r > bg * S * max(0, 1 - rho))
            assert prev is None or CK <= prev
            prev = CK
        try:
            g._Kstar(float(S), float(bg), 0.0, float(bw))
            raise AssertionError("alpha_w = 0 must raise")
        except ValueError:
            pass
    st["alpha_w0"] = "ok"
    # cap binding from the first chunk: S = K L exactly and rho*L + a >= L -> all chunks at the cap
    for rho in (Fr(1, 2), Fr(1), Fr(2)):
        bg, aw = Fr(2), Fr(1)
        bw, a = rho * bg, aw / bg
        L = a / 2                                    # L < a <= a/(1-rho): case A
        for K in (1, 3, 7):
            sol = exact_fixed_K(K * L, K, bg, aw, bw, L)
            assert sol["B"] == [L] * K and sol["c"] == bg * L and sol["hi"] == 1
            opt = exact_opt(K * L, bg, aw, bw, 0, L)
            assert opt["K"] == K                     # K_min = K* = K (Phi_K = (K-1)L < S = K L)
            assert _rel(g.cmax_fluid(float(K * L), float(bg), float(aw), float(bw), 0.0, float(L)), opt["C"]) < 1e-12
    st["cap_first"] = "ok"
    # S tiny: K* = 1 iff S <= a (no cap)
    for rho in (Fr(1, 3), Fr(1), Fr(5, 2)):
        bg, aw = Fr(3), Fr(2)
        a = aw / bg
        for S in (a / 1000, a / 2, a):
            assert exact_Kstar(S, bg, aw, rho * bg) == 1
            assert g._Kstar(float(S), float(bg), float(aw), float(rho * bg)) == 1
            assert _rel(g.cmax_fluid(float(S), float(bg), float(aw), float(rho * bg)), aw + (bg + rho * bg) * S) < 1e-14
        assert exact_Kstar(a * Fr(1001, 1000), bg, aw, rho * bg) == 2
    st["S_tiny"] = "ok"
    # r large: barrier mode at K_min, C* = r + K_min alpha_w + beta_w S, t_q* = 0
    for L in (None, Fr(3, 2)):
        S, bg, aw, bw = Fr(10), Fr(1), Fr(1, 2), Fr(1, 3)
        r = 1000 * bg * S
        opt = exact_opt(S, bg, aw, bw, r, L)
        Kmin = 1 if L is None else math.ceil(S / L)
        assert opt["K"] == Kmin and opt["mode"] == "barrier" and opt["C"] == r + Kmin * aw + bw * S
        tm = g.tq_star(float(S), float(bg), float(aw), float(bw), float(r), _f(L))
        assert tm["t_q"] == 0.0 and tm["K"] == Kmin
    st["r_large"] = "ok"
    return st


def check_lambert(n=60, seed=8):
    """Thm 8: K* = ceil(x) - 1, x the Lambert-W root of a Sigma(x) = S (no cap)."""
    rng, st = random.Random(seed), dict(n=0, skipped=0)
    while st["n"] < n:
        S, bg, aw, bw, _ = rand_instance(rng, cap=0, smax=200)
        x = float(g.lambert_K(float(S), float(bg), float(aw), float(bw)))
        if abs(x - round(x)) < 1e-9:
            st["skipped"] += 1
            continue
        assert math.ceil(x) - 1 == exact_Kstar(S, bg, aw, bw), (x, exact_Kstar(S, bg, aw, bw))
        st["n"] += 1
    return st


def check_k2_arena(n=25, seed=9):
    """Thm 9: the k = inf optimal schedule runs unchanged under the k = 2 arena with byte cap
    M = max_i (B_i + B_{i+1}) whenever condition (ii) holds; exact arithmetic."""
    rng, st = random.Random(seed), dict(n=0, cond_ii_fail=0, changed_when_fail=0)
    while st["n"] < n:
        S, bg, aw, bw, L = rand_instance(rng)
        r = bg * S * Fr(rng.randint(0, 100), 100) * [Fr(0), Fr(1, 20), Fr(1, 2)][rng.randrange(3)]
        opt = exact_opt(S, bg, aw, bw, r, L)
        B = opt["sol"]["B"]
        if opt["sol"]["regime"] == "degenerate":
            continue
        K = len(B)
        M = max([B[0]] + [B[i] + B[i + 1] for i in range(K - 1)])
        a, rho = aw / bg, bw / bg
        h = _h(B, bg, aw, bw)
        lag = [False] + [h[i] < max([r] + h[:i]) for i in range(1, K)]      # wire lags gather at chunk i+1
        cond = all(B[i + 1] <= a + rho * B[i] for i in range(1, K - 1) if lag[i])
        W2 = g.spec_recurrence(B, bg, aw, bw, r, k=2, M=M)[1][-1]
        if cond:
            assert W2 == opt["C"], "k = 2 transparency"
        else:
            st["cond_ii_fail"] += 1
            st["changed_when_fail"] += W2 != opt["C"]
        st["n"] += 1
    return st


def run_all(n=None):
    """Run every check; n scales the random sample sizes (None: defaults, < 5 s total)."""
    s = 1 if n is None else n
    out = dict(fixed_K=check_fixed_K(40 * s), Kstar=check_Kstar(25 * s), barrier_tq=check_barrier_tq(25 * s),
               pareto=check_pareto(25 * s), sens=check_sensitivities(20 * s), lp=check_lp(6 * s),
               edges=check_edges(), lambert=check_lambert(60 * s), k2=check_k2_arena(25 * s))
    return out


if __name__ == "__main__":
    import time
    t0 = time.time()
    for k, v in run_all(int(sys.argv[1]) if len(sys.argv) > 1 else None).items():
        print(k, v)
    print("time %.2fs" % (time.time() - t0))
