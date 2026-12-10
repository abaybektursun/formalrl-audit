# KILL-E5: cross-fitted plug-ins of the gradient-optimal shrinkage coefficient do not dominate constant LOO when N1 > 0, the pooled energy-weighted mean can be worse than LOO, and EWS v2 / v2.1 / v2.2 lose at B >= 32

*Status:* written by the coord-3 adversarial counterexample hunter `cx3` (`math-swarm-3-stochastic-dynamical`, wave 3), 2026-12-03.
The reproduction script below exits 0 in about 15 s. Source: `scratch/coord-3/wave3/cx/kill_scripts/kill_e5.py`. Search and
Monte Carlo scripts: `scratch/coord-3/wave3/cx/k1_*.py`.

*Model.* THM-E1 Part A §0: tabular softmax, B contexts with disjoint parameter blocks, G i.i.d. samples per context, and
`ghat_q = (1/G) sum_g (R_g - b_g) S_g`. The baseline is `b_g = a_q + c_q LOO_g`, where `(a_q, c_q)` is computed from the
**other** contexts only, so the estimator is exactly unbiased (E1 Cor 1.3). Cross-context covariances vanish for disjoint
blocks (E1 Thm 3.3), so

    Risk := sum_q G E|ghat_q - mu_q|^2 = sum_q E r_q(a_q, c_q),
    r_q(a, c) = V* + eps [(a + c p - b*)^2 + c^2 sig2/(G-1)] + c^2 |mu|^2/(G-1)      (E1 Thm 3.1; re-checked by brute force, 7.7e-15).

The worlds are the E1 root-stop world (type A: success short; type B: success long; `W = |S|^2` deterministic given `R`) and
the PART_E5 no-endogeneity context `u2(L, depth, nsucc)`. Shrinkage weight: `lam = 1 - c`.

## False statements
1. **(K1, E5)** "A cross-fitted plug-in estimate of the gradient-optimal coefficient `lam_grad = N1/Q` (E1 Thm 3.4) weakly
   dominates constant LOO whenever the oracle `N1 > 0`."
2. "The cross-fitted energy-weighted pooled mean (`c = 0`, `a_q = sum_{q'!=q} W R / sum_{q'!=q} W`, E1 §3.8) is never worse than LOO."
   E1 §3.8 already reports a loss on mixed A/B endogeneity. Below it also fails under **sign-consistent** endogeneity (all
   contexts type A), with interior success rates.
3. **(PART_E5 claim 9 / GAP-E5-1, numerical claim)** "EWS v2 (`b = LOO + lam(t - LOO)`, cross-fitted energy-weighted LS slope
   `lam`, CI guard, `B >= 32`, per-sample energy-outlier fallback `R_OUT = 4`) is never worse than constant LOO at `B >= 32`."
4. **(impl/e5 EWS v2.1)** "v2 plus the all-equal-peers gate is never worse than LOO at `B >= 32`." v2.1 was added at
   03:30 in response to (D). It sets `lam_{q,g} = min(lam_v2, lam_ext_s)` when the `G - 1` peers of a sample are all equal.
5. **(e5 reference EWS v2.2)** "v2.1 plus the peer-plausibility gate is never worse than LOO at `B >= 32`." For a mixed-peer
   sample, v2.2 keeps the v2 coefficient only if `(t - LOO)(ew - LOO) > 0`, where `ew` is the peers' energy-weighted mean reward,
   or if `|t - LOO| <= 2 sqrt(LOO(1-LOO)/(G-1))`.

## Counterexamples (exact unless marked)

**(A) Population plug-in, no estimation noise at all.** `G = 4`, three type-A contexts `p = (1/20, 19/20, 19/20)`, `f = 1`.
Context `q` uses `lam_q = clip(N1/Q)` computed **exactly** (population moments) on the other two contexts, and the random
cross-fitted grand mean as its target.

| quantity | value |
|---|---|
| oracle `N1` (all three contexts) | 0.1471 > 0 |
| constant LOO | 0.34378 |
| oracle fixed `lam_grad = N1/Q` (Thm 3.4) | 0.32730 (−4.79 %) |
| **population cross-fitted plug-in**, `lam_q = (0.665, 0.104, 0.104)` | **0.84367 (+145.41 %)** |

Grid search (`k1_search_pop*.py`, Fractions; `p` on a 1/20 or 1/10 grid, types A/B, `f in {1,2}`, `B in {3,4,5}`,
`G in {4,8,16}`): the population plug-in is worse than LOO in 524–5318 of the configurations with `N1 > 0` per `(G, f, B)` cell.
The worst excess is +138 % to +460 %. All-type-A priors alone give 100–570 losses per cell (worst +138 % to +155 %).
A single type-A outlier `p = 1/20` among `B - 1` contexts at `p = 19/20` keeps losing up to `B = 379` at `G = 4`, and up to
the search limit `B = 399` at `G = 8` and `G = 16` (still +1.5 % and +2.0 % there). It is +82 % at `B = 10`, +43 % at `B = 20` and +17 % at `B = 50`. With 1/10 or more outliers the plug-in wins from `B = 20` on.

**(B) Empirical plug-in (what can be computed).** Forward energies `W` are known per sample. `phat = k/G`,
`eps_hat = mean W`, `b*_hat = sum WR / sum W`, unbiased `sig2_hat`, `|mu|^2` dropped (conservative, PART_E5 Thm E5.4) or oracle.
Exact enumeration of the other contexts' counts:

| instance | `N1` | LOO | empirical cross-fitted plug-in |
|---|---|---|---|
| `G = 16`, all type A `p = (1/20, 19/20, 19/20)`, `|mu|^2` dropped | 0.1218 | 0.31842 | 0.34739 (**+9.10 %**) |
| `G = 8`, types A/B/A `p = (1/20, 13/20, 19/20)`, `|mu|^2` dropped | 0.1060 | 0.40281 | 0.83298 (**+106.79 %**) |
| `G = 8`, all type A `p = (1/20, 19/20, 19/20)`, `|mu|^2` oracle | 0.1290 | 0.32566 | 0.92478 (**+183.97 %**) |

On the all-type-A grid at `G = 4`, the `|mu|^2`-dropped plug-in never lost (0/165 at `B = 3`, 0/495 at `B = 4`). That is the survival
pattern that PART_E5's conservativeness argument predicts. It does lose at `G = 8` (3/1279) and `G = 16` (6/195, worst +9.1 %).

**(C) Pooled energy-weighted mean, sign-consistent endogeneity.** `G = 4`, all type A, `p = (1/20, 19/20, 19/20)`:
**0.96981 vs LOO 0.34378 (+182.10 %)**. It also loses at `B = 4` (+69.9 %), at `B = 5` (+10.9 %), and at `G = 8` (+103.9 %).

**(D) EWS v2 at `B >= 32`, including every `N = 1024` shape, with no energy outlier.** `B - 1` near-solved contexts
`u2(L = 6, depth = 6, nsucc = 63)` (`p = 63/64`, `W = 3`, `b* = p`) plus **one always-failing context with the same energy**
`W = 3`, so the `R_OUT` fallback cannot fire.

| `G`, `B` | v2 / LOO, RB-MC (PART_E5 `_e5_aggregate`) | v2 / LOO, independent re-implementation | **exact certified lower bound** |
|---|---|---|---|
| 16, 64 | 1.864 | 1.859 ± 0.007 | **>= 1.737** |
| 8, 128 | 1.358 | 1.355 ± 0.003 | **>= 1.274** |
| 16, 128 | 1.428 | — | — |

The certificate is exact rational arithmetic. Every affine LOO-type baseline has risk `>= V*` in each typical context
(E1 Thm 2.1). The dead context's risk is `eps_d E[(lam t)^2]`, and it is bounded below by enumerating the count histograms
of the typical contexts with all counts `>= G - 2` (mass 0.891 / 0.975). The CI guard is evaluated exactly as
`N > 0 and N^2 > z^2 n var` with `z = 329/200`.

The same family at other sizes (RB-MC) gives:
- `p = 15/16`, `W = 2`, `B = 32`: 1.16 / 1.34 / 1.41 at `G = 4/8/16`.
- Dead context at energy 3.99x (still below `R_OUT`): 1.85x (`G = 16, B = 64, p = 15/16`), 4.48x (`p = 63/64`),
  2.61x (`G = 8, B = 128`), 1.60x (`G = 4, B = 256`).
- Two dead contexts: 1.00–1.03.

**(E) EWS v2.1: a nearly-dead context.** Same family, but the extra context is `u2(6, 6, nsucc)` with `p = nsucc/64 > 0` and the
same energy `W = 3`. With `p = 1/8` and `G = 16`, the peers are mixed with probability `1 - (7/8)^15 = 0.865`, so the gate does not fire.
RB-MC uses exact conditional risks (PART_E5 Prop E5.10) with `(lam_v2, t, lam_ext_1, lam_ext_2, outlier)` taken from impl/e5's own
functions (`k1_v21_attack*.py`, M = 60, SE <= 0.03):

| `G`, `B` | v2.1/LOO at `p` = 0 (dead) / 1/64 / 4/64 / 8/64 / 16/64, same energy | hard context at 3.99x energy (below `R_OUT`), `p` = 4/8/16 over 64 |
|---|---|---|
| 16, 64 | 0.992 / 1.168 / 1.446 / **1.513** / 1.381 | 2.554 / **2.617** / 2.085 |
| 8, 128 | 0.951 / 0.989 / 1.072 / **1.121** / 1.105 | 1.446 / **1.605** / 1.538 |
| 4, 256 | 0.794 / 0.801 / 0.815 / 0.829 / 0.835 | 0.973 / 1.023 / **1.042** |

Exact certificate (script, part E) for `G = 16, B = 64, p = 1/8`: **v2.1 risk >= 1.413 x LOO** (LOO 3.38584, lower bound
4.78325). For mixed peers v2.1 uses `lam_v2`, which is a function of the other contexts only. The bound keeps only those samples,
uses `V*` as the floor of every other term, and evaluates the CI guard exactly.

**(F) EWS v2.2: a weakly endogenous mid-`p` context.** The victim is `rootfill(p, f)`, a realisable tabular model. The root has
two actions (success with probability `p`), and both paths continue with `f` uniform binary filler steps. Then
`e1 = 2(1-p)^2 + f/2 > e0 = 2p^2 + f/2` for `p < 1/2`. The peers' energy-weighted mean is therefore above `LOO` for every mixed `K`,
and with `t ~ 0.98 > LOO` the direction test **passes**. v2.2 equals v2 on all mixed-peer samples and shrinks toward `t`, far past
`b*`. RB-MC with e5's own `_e5_aggregate` (`'ews22'`, M = 200, `k1_v22_attack*.py`), batch = `(B-1) x u2(6,6,63)` plus one victim:

| `G`, `B` | `f = 6` (victim `W` = 4.3 / 3.1): `p` = 0.2 / 0.1 | `f = 18` (`eps ~ 9.2 < 4 wbar = 12`): `p` = 0.1 / 0.15 |
|---|---|---|
| 16, 64 | **1.403** / 1.472 | **2.250** / 2.250 |
| 8, 128 | 1.116 / 1.103 | 1.416 / **1.504** |
| 16, 32 | 1.681 / **1.830** | — |
| 4, 256 | 0.845 / 0.835 | 0.964 / 0.998 |

Exact certificate (script, part F) for `G = 16, B = 64, p = 1/5, f = 6`: **v2.2 risk >= 1.318 x LOO** (LOO 3.69174, lower bound 4.86536).
The root score alone creates the energy tilt, so in a real network every context with `p < 1/2` passes the direction test whenever `t > LOO`.

## Mechanisms
1. **Cross-fitting cannot see the context's own harm (A, D).** `lam_grad = N1/Q` is good on aggregate because one common
   coefficient averages the gain of typical contexts against the loss of atypical ones. A leave-one-context-out estimate removes
   exactly the atypical context from its own fit. The rest then looks homogeneous and asks for strong shrinkage (`lam ~ 0.67`
   in (A), `lam ~ 1` and `t ~ 0.98` in (D)), and the atypical context pays `lam^2 Q_q - 2 lam N1_q` with `N1_q <= 0`.
   (D) is PART_E5 Prop E5.11 for a **reward** outlier of typical energy, which a per-sample energy test cannot detect.
   An exact-equality peer test (v2.1) catches only the boundary case `p = 0`. One success among the peers re-enables the full
   shrinkage, so the loss reappears continuously in `p` (E). A sign test on the peers' energy tilt (v2.2) checks the direction of `t`, not its distance, so
   it does not stop shrinkage that overshoots `b*` by a wide margin (F). A safeguard has to bound the magnitude of `t - LOO`
   with peer information, e.g. clip `t` to `LOO +- c se_peers`.
   Its excess `eps_d E[lam^2 t^2] ~ 0.9 eps_d` beats the largest possible total gain of the others,
   `sum (eps sig2 + |mu|^2)/(G-1)`, which is tiny when `p` is near 1.
2. **Ratio-estimator small-sample bias (C).** In type A the population target `b* = E[RW]/E[W]` is dominated by rare,
   high-energy failures. With 8 samples from `p = 19/20` contexts, all are successes with probability 0.66, and then
   `sum WR / sum W = 1`, while the outlier context's `b* = 0.045`.
3. **Plug-in noise (B)** adds `Q E(lamhat - lam*)^2` and couples the coefficient with its target.

## What survives
* E1 Thm 3.4: the **oracle** fixed coefficient beats LOO iff `0 < 1 - c < 2 N1/Q` (all instances above agree).
* PART_E5 Thm E5.6 is untouched. It averages over **i.i.d.** contexts, where `lamhat_q` is independent of context `q`'s law.
  The counterexamples use fixed heterogeneous contexts, which is the conditional risk of an actual batch.
* With a constant fraction (>= 10 %) of outlier contexts the population plug-in wins from `B ~ 20` on. Two dead contexts nearly
  cancel (D) because each enters the other's fit.
* v2.1 does fix the exactly dead context: 0.992x at `G = 16, B = 64` and 0.951x at `G = 8, B = 128`, against 1.86x and 1.35x for v2.
* Constant LOO, the E9 default (`stein = False`), is unaffected.

## Follow-ups (appended suggestions for `FRONTIER_QUEUE.md`, not registered)
1. A **reward-spread fallback**: `lam_{q,g} = 0` when the other `G - 1` rewards of context `q` are all equal and lie on the far
   side of `t` (still LOO-measurable, hence exactly unbiased). Does it remove (D) without losing the type-A gains?
2. An exact **minimax-regret** characterisation over fixed (not i.i.d.) contexts: is there any cross-fitted rule with
   `sup_config Risk(rule)/Risk(LOO) <= 1` at fixed `B`? Prop E5.11 together with (D) suggests no for every context-level rule.
3. A **within-context** shrinkage coefficient that sees the own context's `LOO_g` spread: a fast-rate bound conditional on the configuration.

## Reproduction (self-contained; exit 0)
```python
"""KILL-E5: cross-fitted plug-in estimates of the gradient-optimal shrinkage coefficient lam_grad = N1/Q do NOT weakly
dominate constant LOO when the oracle N1 > 0; the cross-fitted pooled energy-weighted mean is not 'never worse than
LOO'; and the guarded EWS v2 rule (PART_E5: B >= 32, CI guard, energy-outlier fallback) loses to LOO at B >= 32.

Model (THM-E1 Part A Sec. 0): tabular softmax, disjoint parameter blocks per context (cross-context covariances vanish,
THM-E1 Thm 3.3), G i.i.d. samples per context, ghat_q = (1/G) sum_g (R_g - b_g) S_g, b_g = a_q + c_q LOO_g with (a_q, c_q)
computed from the OTHER contexts only (exactly unbiased).  Risk = sum_q G E|ghat_q - mu_q|^2 = sum_q E r_q(a_q, c_q),
    r_q(a, c) = V* + eps [(a + c p - b*)^2 + c^2 sig2/(G-1)] + c^2 |mu|^2/(G-1)          (THM-E1 Thm 3.1)
which is re-verified here by brute-force enumeration of the tabular root-stop model.  Everything is exact (Fractions)
except the brute-force check (binary64, 1e-12).
"""
import itertools
from fractions import Fraction as F
from math import comb
import numpy as np

# ---------------------------------------------------------------------------------------------- moments
def momA(p, f=1):
    """Root-stop world, type A (R = 1{STOP at root}; success L = 1, failure L = 1 + 2f); W deterministic given R."""
    p, f = F(p), F(f)
    e1, e0 = F(3, 2) * (1 - p) ** 2, F(1, 2) + F(3, 2) * p * p + f
    eps = p * e1 + (1 - p) * e0
    return dict(p=p, e1=e1, e0=e0, eps=eps, bstar=p * e1 / eps, sig2=p * (1 - p), mu2=F(3, 2) * p * p * (1 - p) ** 2,
                Vstar=p * (1 - p) * e0 * e1 / eps - F(3, 2) * p * p * (1 - p) ** 2)

def momB(p, f=1):
    a = momA(1 - F(p), f)
    return dict(p=F(p), e1=a['e0'], e0=a['e1'], eps=a['eps'], bstar=1 - a['bstar'], sig2=a['sig2'], mu2=a['mu2'], Vstar=a['Vstar'])

def mom(kind, p, f=1):
    return momA(p, f) if kind == 'A' else momB(p, f)

def r_q(G, mo, a, c):
    return mo['Vstar'] + mo['eps'] * ((a + c * mo['p'] - mo['bstar']) ** 2 + c * c * mo['sig2'] / (G - 1)) + c * c * mo['mu2'] / (G - 1)

def r_q_random_target(G, mo, m, vm, c):
    """E over a random target mhat (mean m, variance vm) of r_q((1-c) mhat, c) for a fixed c."""
    return mo['Vstar'] + mo['eps'] * (((1 - c) * m + c * mo['p'] - mo['bstar']) ** 2 + (1 - c) ** 2 * vm + c * c * mo['sig2'] / (G - 1)) + c * c * mo['mu2'] / (G - 1)

def N1_Q(G, moms):
    """THM-E1 Thm 3.4 (disjoint blocks): Risk(c) = Risk(1) + (1-c)[(1-c) Q - 2 N1], target = cross-fitted grand mean."""
    B = len(moms); N1 = Q = F(0)
    for q, mo in enumerate(moms):
        oth = [moms[r] for r in range(B) if r != q]
        m = sum(o['p'] for o in oth) / (B - 1); vm = sum(o['sig2'] for o in oth) / ((B - 1) ** 2 * G)
        N1 += mo['eps'] * (mo['sig2'] / (G - 1) - (mo['p'] - mo['bstar']) * (m - mo['p'])) + mo['mu2'] / (G - 1)
        Q += mo['eps'] * ((m - mo['p']) ** 2 + vm + mo['sig2'] / (G - 1)) + mo['mu2'] / (G - 1)
    return N1, Q

def risk_fixed_c(G, moms, c):
    B = len(moms)
    return sum(r_q_random_target(G, mo, sum(o['p'] for o in moms[:q] + moms[q + 1:]) / (B - 1),
                                 sum(o['sig2'] for o in moms[:q] + moms[q + 1:]) / ((B - 1) ** 2 * G), c) for q, mo in enumerate(moms))

def risk_loo(G, moms):
    return sum(r_q(G, mo, 0, 1) for mo in moms)

clip01 = lambda x: min(max(x, F(0)), F(1))

def binom_pmf(n, p):
    return [comb(n, k) * F(p) ** k * (1 - F(p)) ** (n - k) for k in range(n + 1)]

def risk_rule(G, moms, rule):
    """Exact sum_q E[r_q(rule(q, other counts))] by enumeration of the other contexts' success counts."""
    B = len(moms); tot = F(0)
    for q, mo in enumerate(moms):
        oth = [r for r in range(B) if r != q]
        pms = [binom_pmf(G, moms[r]['p']) for r in oth]
        for ks in itertools.product(range(G + 1), repeat=B - 1):
            w = F(1)
            for i, k in enumerate(ks):
                w *= pms[i][k]
            if w:
                a, c = rule(q, oth, ks)
                tot += w * r_q(G, mo, a, c)
    return tot

# ------------------------------------------------------------- (0) brute-force check of r_q on the tabular model
def check_rq_bruteforce(G=3, s=F(1, 3)):
    hist = [()] + [(a,) for a in (0, 1)] + [(a, b) for a in (0, 1) for b in (0, 1)]
    hidx = {h: i for i, h in enumerate(hist)}
    P = np.array([[(1 - s) / 2, (1 - s) / 2, s]] + [[0.5, 0.5, 0.0]] * 6, float)
    trajs = [[((), 2)]] + [[((), a), ((a,), b), ((a, b), c)] for a in (0, 1) for b in (0, 1) for c in (0, 1)]
    prob = np.array([np.prod([P[hidx[h], z] for h, z in tr]) for tr in trajs])
    Sv = np.zeros((len(trajs), 21))
    for i, tr in enumerate(trajs):
        for h, z in tr:
            Sv[i, 3 * hidx[h]:3 * hidx[h] + 3] -= P[hidx[h]]
            Sv[i, 3 * hidx[h] + z] += 1
    R = np.array([1.0] + [0.0] * 8)                     # type A: success iff STOP at the root
    mu = (prob * R) @ Sv
    mo = momA(s, 1)
    worst = 0.0
    for a, c in ((0.0, 1.0), (0.3, 0.5), (0.1, 0.0), (-0.2, 1.7)):
        tot = 0.0
        for tup in itertools.product(range(len(trajs)), repeat=G):
            w = np.prod(prob[list(tup)]); Rt = R[list(tup)]
            b = a + c * (Rt.sum() - Rt) / (G - 1)
            gh = ((Rt - b)[:, None] * Sv[list(tup)]).sum(0) / G
            tot += w * np.sum((gh - mu) ** 2)
        worst = max(worst, abs(G * tot - float(r_q(G, mo, F(a), F(c)))))
    assert worst < 1e-12, worst
    return worst

print("(0) Thm 3.1 risk formula vs brute force (root-stop tabular model, G = 3): max |diff| = %.1e" % check_rq_bruteforce())

# ------------------------------------------------- (A) population leave-one-context-out plug-in of lam_grad = N1/Q
G = 4
moms = [momA(F(1, 20)), momA(F(19, 20)), momA(F(19, 20))]          # all type A: sign-consistent endogeneity
n1, Q = N1_Q(G, moms)
loo = risk_loo(G, moms)
orc = risk_fixed_c(G, moms, 1 - n1 / Q)
tot = F(0); lams = []
for q, mo in enumerate(moms):
    oth = moms[:q] + moms[q + 1:]
    a, b = N1_Q(G, oth)
    lam = clip01(a / b); lams.append(lam)
    tot += r_q_random_target(G, mo, sum(o['p'] for o in oth) / 2, sum(o['sig2'] for o in oth) / (4 * G), 1 - lam)
assert n1 > 0 and orc < loo and tot > loo
print("(A) G=4, type A p=(1/20,19/20,19/20): N1 = %.4f > 0; LOO %.5f; oracle fixed lam_grad %.5f (%+.2f%%); "
      "POPULATION cross-fitted plug-in %.5f (%+.2f%%), lam_q = %s" % (n1, loo, orc, 100 * (orc / loo - 1), tot,
                                                                     100 * (tot / loo - 1), [round(float(l), 3) for l in lams]))

# ------------------------------------- (B) empirical forward-energy plug-in (what a practitioner can compute)
def emp_plugin_rule(G, moms, mu2_mode):
    def rule(q, oth, ks):
        em = []
        for r, k in zip(oth, ks):
            mo = moms[r]; ph = F(k, G); sw = k * mo['e1'] + (G - k) * mo['e0']      # W known from the forward pass
            em.append(dict(p=ph, eps=sw / G, bstar=k * mo['e1'] / sw, sig2=ph * (1 - ph) * G / (G - 1),
                           mu2=F(0) if mu2_mode == 'zero' else mo['mu2']))
        a, b = N1_Q(G, em)
        lam = clip01(a / b) if b > 0 else F(0)
        return lam * F(sum(ks), G * len(ks)), 1 - lam
    return rule

for (G, cfg, mode) in ((16, [('A', F(1, 20)), ('A', F(19, 20)), ('A', F(19, 20))], 'zero'),
                       (8, [('A', F(1, 20)), ('B', F(13, 20)), ('A', F(19, 20))], 'zero'),
                       (8, [('A', F(1, 20)), ('A', F(19, 20)), ('A', F(19, 20))], 'true')):
    moms = [mom(k, p) for k, p in cfg]
    n1, Q = N1_Q(G, moms)
    loo = risk_loo(G, moms); emp = risk_rule(G, moms, emp_plugin_rule(G, moms, mode))
    assert n1 > 0 and emp > loo
    print("(B) G=%d, %s, |mu|^2 %s: N1 = %.4f > 0; LOO %.5f; empirical cross-fitted plug-in %.5f (%+.2f%%)"
          % (G, [(k, str(p)) for k, p in cfg], 'dropped' if mode == 'zero' else 'oracle', n1, loo, emp, 100 * (emp / loo - 1)))

# ------------------------------------------------------- (C) cross-fitted pooled energy-weighted mean (c = 0)
G = 4
moms = [momA(F(1, 20)), momA(F(19, 20)), momA(F(19, 20))]
def pew_rule(q, oth, ks):
    num = sum(k * moms[r]['e1'] for r, k in zip(oth, ks)); den = sum(k * moms[r]['e1'] + (G - k) * moms[r]['e0'] for r, k in zip(oth, ks))
    return num / den, F(0)
pew = risk_rule(G, moms, pew_rule); loo = risk_loo(G, moms)
assert pew > loo
print("(C) G=4, type A p=(1/20,19/20,19/20): pooled energy-weighted mean %.5f vs LOO %.5f (%+.2f%%)" % (pew, loo, 100 * (pew / loo - 1)))

# ---------------------------------- (D) EWS v2 (PART_E5 Sec. 1) at B >= 32: exact lower-bound certificate
Z = F(329, 200); N_MIN = 31; R_OUT = 4

def u2_moms(depth, nsucc):
    """No-endogeneity context: L = depth uniform binary tokens, R = 1{first depth bits < nsucc}; |S|^2 = L/2 pathwise."""
    def V(pre):
        k = len(pre); lo = (int("".join(map(str, pre)), 2) << (depth - k)) if k else 0
        return F(max(0, min(lo + (1 << (depth - k)), nsucc) - lo), 1 << (depth - k))
    mu2 = sum(F(1, 4 ** k) * F(1, 4) * (V(h + (a,)) - V(h)) ** 2 for k in range(depth) for h in itertools.product((0, 1), repeat=k) for a in (0, 1))
    p, e = F(nsucc, 2 ** depth), F(depth, 2)
    return dict(p=p, e1=e, e0=e, eps=e, bstar=p, sig2=p * (1 - p), mu2=mu2, Vstar=e * p * (1 - p) - mu2)

def ctx_stats(G, k, e):
    """The 11 EWS statistics [cnt, s0, s1, s2, s3, al, be, al^2, al be, be^2, ng] of a context with k successes, W = e."""
    l1, l0 = F(k - 1, G - 1), F(k, G - 1)                    # LOO of a success / of a failure
    al = k * e * (1 - l1) - (G - k) * e * l0
    be = k * e * (1 - l1) * l1 - (G - k) * e * l0 * l0
    return [F(1), G * e, k * e, k * e * l1 + (G - k) * e * l0, k * e * l1 ** 2 + (G - k) * e * l0 ** 2, al, be, al * al, al * be, be * be, F(G)]

def ews_rule(E):
    cnt, s0, s1, s2, s3, al, be, al2, ab, be2, ng = E
    if cnt < N_MIN or s0 <= 0:
        return F(0), F(0), F(0)
    t = s1 / s0; N = t * al - be; Q = t * t * s0 - 2 * t * s2 + s3; m = max(cnt, F(2))
    var = max(t * t * al2 - 2 * t * ab + be2 - N * N / m, F(0)) / (m - 1)
    ok = Q > 0 and N > 0 and N * N > Z * Z * m * var           # N > z sqrt(m var), exactly
    return (clip01(N / Q) if ok else F(0)), t, s0 / ng

def v2_certificate(G, B, depth, nsucc, kmin):
    typ = u2_moms(depth, nsucc); e = typ['eps']; ed = e                 # dead context: R = 0, SAME energy
    pk = binom_pmf(G, typ['p'])
    tab = {k: ctx_stats(G, k, e) for k in range(kmin, G + 1)}
    cats = list(range(kmin, G + 1)); n = B - 1
    lb = F(0); mass = F(0)
    for comp in itertools.product(range(n + 1), repeat=len(cats) - 1):     # histograms of the n typical contexts
        if sum(comp) > n:
            continue
        counts = list(comp) + [n - sum(comp)]
        w = F(1); rem = n
        for c, k in zip(counts, cats):
            w *= comb(rem, c) * pk[k] ** c; rem -= c
        E = [sum(c * tab[k][j] for c, k in zip(counts, cats)) for j in range(11)]
        lam, t, wbar = ews_rule(E)
        if ed > R_OUT * wbar:                                              # v2 fallback (does not fire: ed = wbar)
            lam = F(0)
        lb += w * ed * (lam * t) ** 2                                      # dead-context risk eps_d (lam t)^2
        mass += w
    loo = n * r_q(G, typ, 0, 1)                                            # dead context: LOO risk exactly 0
    floor_typ = n * typ['Vstar']                                           # every affine LOO-type baseline >= V*
    return loo, floor_typ + lb, mass, typ

for (G, B, kmin) in ((16, 64, 14), (8, 128, 6)):
    loo, lower, mass, typ = v2_certificate(G, B, 6, 63, kmin)
    assert lower > loo
    print("(D) EWS v2, G=%d, B=%d: %d contexts u2(p=63/64, W=3) + 1 always-failing context (W=3, no energy outlier): "
          "LOO risk %.5f < certified lower bound on v2 risk %.5f (ratio >= %.3f; histogram mass used %.3f)"
          % (G, B, B - 1, loo, lower, lower / loo, mass))

# ------------------------- (E) EWS v2.1 (all-equal-peers gate, impl/e5): a NEARLY-dead context, exact certificate
# The gate only changes the coefficient of samples whose G-1 peers are all equal (K = 0 or K = G-1 successes among them).
# For mixed peers (1 <= K <= G-2) v2.1 uses the v2 coefficient lam_v2, computed from the other contexts only (above).
# Lower bound: typical contexts >= V*; hard context >= V*_h + eps_h sum_{K=1}^{G-2} Bin(G-1,p)(K) E[(f(K) - b*)^2],
# f(K) = LOO(K) + lam_v2 (t - LOO(K)) (the K = 0, G-1 terms and the coupling term (G-1)|mu|^2 E(...)^2 >= 0 are dropped).
def v21_certificate(G, B, depth, nsucc_typ, nsucc_hard, kmin):
    typ, hard = u2_moms(depth, nsucc_typ), u2_moms(depth, nsucc_hard)
    e = typ['eps']; pk = binom_pmf(G, typ['p']); ph = binom_pmf(G - 1, hard['p'])
    tab = {k: ctx_stats(G, k, e) for k in range(kmin, G + 1)}
    cats = list(range(kmin, G + 1)); n = B - 1
    lb = F(0)
    for comp in itertools.product(range(n + 1), repeat=len(cats) - 1):
        if sum(comp) > n:
            continue
        counts = list(comp) + [n - sum(comp)]
        w = F(1); rem = n
        for c, k in zip(counts, cats):
            w *= comb(rem, c) * pk[k] ** c; rem -= c
        E = [sum(c * tab[k][j] for c, k in zip(counts, cats)) for j in range(11)]
        lam, t, wbar = ews_rule(E)
        if hard['eps'] > R_OUT * wbar:
            lam = F(0)
        lb += w * hard['eps'] * sum(ph[K] * (F(K, G - 1) + lam * (t - F(K, G - 1)) - hard['bstar']) ** 2 for K in range(1, G - 1))
    loo = n * r_q(G, typ, 0, 1) + r_q(G, hard, 0, 1)
    return loo, n * typ['Vstar'] + hard['Vstar'] + lb

loo, lower = v21_certificate(16, 64, 6, 63, 8, 14)
assert lower > loo
print("(E) EWS v2.1, G=16, B=64: 63 contexts p=63/64 + 1 context p=1/8 (all W=3): LOO risk %.5f < certified lower bound "
      "on v2.1 risk %.5f (ratio >= %.3f)" % (loo, lower, lower / loo))

# ------- (F) EWS v2.2 (e5 reference: v2.1 + peer-plausibility gate): a weakly endogenous mid-p context, exact certificate
# v2.2 keeps the v2 coefficient for a mixed-peer sample iff (t - LOO)(ew - LOO) > 0, ew = energy-weighted mean reward of
# the peers, or (t - LOO)^2 <= 4 LOO (1 - LOO)/(G - 1).  Victim: root with 2 actions (success w.p. p), then f uniform binary
# filler steps on both paths (realisable tabular model): e1 = 2(1-p)^2 + f/2 > e0 = 2p^2 + f/2 for p < 1/2, so ew > LOO
# for every mixed K, and t ~ 0.98 > LOO: the gate ALLOWS the full v2 shrinkage toward t, far past b*.
def rootfill_moms(p, f):
    p, f = F(p), F(f)
    e1, e0 = 2 * (1 - p) ** 2 + f / 2, 2 * p * p + f / 2
    eps = p * e1 + (1 - p) * e0; bstar = p * e1 / eps; mu2 = 2 * p * p * (1 - p) ** 2
    return dict(p=p, e1=e1, e0=e0, eps=eps, bstar=bstar, sig2=p * (1 - p), mu2=mu2,
                Vstar=p * (1 - bstar) ** 2 * e1 + (1 - p) * bstar ** 2 * e0 - mu2)

def v22_certificate(G, B, depth, nsucc_typ, victim, kmin):
    typ = u2_moms(depth, nsucc_typ); e = typ['eps']; pk = binom_pmf(G, typ['p']); ph = binom_pmf(G - 1, victim['p'])
    tab = {k: ctx_stats(G, k, e) for k in range(kmin, G + 1)}
    cats = list(range(kmin, G + 1)); n = B - 1; lb = F(0); allowed_all = True
    for comp in itertools.product(range(n + 1), repeat=len(cats) - 1):
        if sum(comp) > n:
            continue
        counts = list(comp) + [n - sum(comp)]
        w = F(1); rem = n
        for c, k in zip(counts, cats):
            w *= comb(rem, c) * pk[k] ** c; rem -= c
        E = [sum(c * tab[k][j] for c, k in zip(counts, cats)) for j in range(11)]
        lam, t, wbar = ews_rule(E)
        assert victim['e1'] <= R_OUT * wbar and victim['e0'] <= R_OUT * wbar        # energy fallback never fires
        for K in range(1, G - 1):                                                      # mixed peers only
            ell = F(K, G - 1); ew = K * victim['e1'] / (K * victim['e1'] + (G - 1 - K) * victim['e0'])
            allow = (t - ell) * (ew - ell) > 0 or (t - ell) ** 2 <= 4 * ell * (1 - ell) / (G - 1)
            allowed_all &= allow or lam == 0
            if allow:
                lb += w * ph[K] * victim['eps'] * (ell + lam * (t - ell) - victim['bstar']) ** 2
    loo = n * r_q(G, typ, 0, 1) + r_q(G, victim, 0, 1)
    return loo, n * typ['Vstar'] + victim['Vstar'] + lb

victim = rootfill_moms(F(1, 5), 6)
loo, lower = v22_certificate(16, 64, 6, 63, victim, 14)
assert lower > loo
print("(F) EWS v2.2, G=16, B=64: 63 contexts p=63/64 (W=3) + 1 root-filler context p=1/5, f=6 (W = 4.28 / 3.08, b* = %.3f): "
      "LOO risk %.5f < certified lower bound on v2.2 risk %.5f (ratio >= %.3f)" % (victim['bstar'], loo, lower, lower / loo))
print("KILL-E5 reproduced: all assertions hold.")
```
