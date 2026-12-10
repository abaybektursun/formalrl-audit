# KILL-G9-1 — the near-tight band discards the optimum when μ and the gap are not computed consistently

**Statement attacked (G9-1).** "Restricting the exact 3-D DP to states with `f_i(P) + h_i(P) ≤ φ* + q·gap` never
discards the optimum."

**What survives.** With `f, h, φ*` all evaluated at the same `μ = p/q ≥ 0` (not necessarily `μ*`) and
`gap ≥ UB − L(μ)`, `UB ≥ OPT`, `L(μ) = (φ(μ) − p·E_max)/q`, every state of every optimal plan is kept:
`q·OPT + p·E* ≤ q·UB + p·E_max = φ(μ) + q·(UB − L(μ))`. Fuzzed on 808 random instances (`N ≤ 5`, `K ≤ 3`, random
memory limits; `scratch/coord-4/w3-hunter/g9_search.py`), including the consistent stale-`μ` band: 0 failures.

**False variants (counterexamples).** One instance, `N = 2`, no memory limit (`a = 0`, `M = ∞`), choices per stage
`A = (m 1, t 0, e e_i)` and `B = (m 0, t t_i, e 0)` with `e = (2, 3)`, `t = (3, 4)`, `E_max = 3`. Plans
`(T, E)`: AA (0, 5), AB (4, 2), BA (3, 3), BB (7, 0). `OPT = 3` (BA, `E* = E_max`), `μ* = 4/3`, `L(μ*) = 8/3`,
genuine gap `1/3`. State `(i, P)` = (stage, memory before it); BA visits `(0,0), (1,0)`.
1. **Wrong `μ` (stale Newton iterate) with the gap of the best bound.** `μ' = 1`: `φ(1) = 5`; band
   `f + h ≤ φ(1) + (UB − L(μ*)) = 5 + 1/3` keeps only AA's states `{(0,0), (1,1)}`. BA is gone; the band DP
   returns AB with cost 4. (Consistent gap at `μ' = 1` is `UB − L(1) = 3 − 2 = 1`, which keeps BA.)
2. **Gap estimate below the true gap.** Any `gap < OPT − L(μ*) = 1/3` at `μ*` drops `(1, 0)` (`f + h = 7 > 20/3 + gap`).
   The natural trap: subtracting the *grid-rounded* bound `lb_c = γ⌈L/γ⌉` (what G6 uses for certification, `γ = 1`,
   `lb_c = 3`) from an upper bound that happens to be optimal (`UB = 3`, e.g. from a heuristic) gives `gap = 0`: the
   band shrinks to the tight subgraph and the "exact" closure returns 4, worse than the UB it started from.

```python
from fractions import Fraction as Fr
INF = float("inf")
e, t, Emax, N = [2, 3], [3, 4], 3, 2
ch = lambda i: [(1, 0, e[i]), (0, t[i], 0)]                 # (m, t, e) for A, B at stage i

def tables(mu):
    f = [{0: Fr(0)}]                                       # f[i][P]: min sum (t + mu e) of a prefix reaching P before stage i
    for i in range(N):
        g = {}
        for P, v in f[-1].items():
            for m, tt, ee in ch(i): g[P + m] = min(g.get(P + m, INF), v + tt + mu * ee)
        f.append(g)
    h = [None] * N + [{P: Fr(0) for P in f[N]}]            # h[i][P]: min cost-to-go from P before stage i
    for i in range(N - 1, -1, -1):
        h[i] = {P: min(ch(i)[k][1] + mu * ch(i)[k][2] + h[i + 1][P + ch(i)[k][0]] for k in range(2)) for P in f[i]}
    return f, h, min(f[N].values())

def band(mu, gap):
    f, h, phi = tables(mu)
    return {(i, P) for i in range(N) for P in f[i] if f[i][P] + h[i][P] <= phi + gap}

def band_dp(B):                                            # exact 3-D search restricted to the band
    best = INF
    for y in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        P, T, E, ok = 0, 0, 0, True
        for i, k in enumerate(y):
            ok &= (i, P) in B; m, tt, ee = ch(i)[k]; P, T, E = P + m, T + tt, E + ee
        if ok and E <= Emax: best = min(best, T)
    return best

L = lambda mu: tables(mu)[2] - mu * Emax
mu_s = Fr(4, 3)
assert L(mu_s) == Fr(8, 3) and all(L(mu_s) >= L(Fr(k, 12)) for k in range(0, 48))   # mu* = 4/3 maximises L
OPT, BA = 3, {(0, 0), (1, 0)}
assert BA <= band(mu_s, OPT - L(mu_s)) and band_dp(band(mu_s, OPT - L(mu_s))) == OPT  # consistent band: exact
assert BA <= band(Fr(1), OPT - L(Fr(1)))                                           # consistent stale mu: exact
assert not BA <= band(Fr(1), OPT - L(mu_s)) and band_dp(band(Fr(1), OPT - L(mu_s))) == 4   # variant 1 fails
lb_c = -(-L(mu_s).numerator // L(mu_s).denominator)                                # grid-ceiled bound = 3
assert not BA <= band(mu_s, OPT - lb_c) and band_dp(band(mu_s, OPT - lb_c)) == 4   # variant 2 fails
print("KILL-G9-1 reproduced")
```

**What is true instead.** The band is safe iff `f`, `h`, `φ` and the gap refer to the same multiplier and the gap is
measured against the *raw* dual value at that multiplier: `gap := UB − (φ(μ) − p·E_max)/q` with `UB` the cost of a
feasible plan, never against `lb_c` or against `L(μ*)` when the tables were built at another `μ`. With non-dyadic
data, add the rounding slack `2(N+2)u·φ` to the right-hand side (the optimum sits exactly on the band boundary when
`UB = OPT` and `E* = E_max`).
