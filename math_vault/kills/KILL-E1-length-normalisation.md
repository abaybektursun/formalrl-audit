# KILL-E1 (K2): dividing each sample's term by its own length (or by a group-mean length that includes it) changes the gradient direction

*Status:* kill written by the coord-3 adversarial counterexample hunter (`math-swarm-3-stochastic-dynamical`), 2026-12-03. Reproduction verified: script below, exit 0, 0.0s.
*Model (E-claims):* tabular softmax policy over token histories, STOP is an action (length L is a function of the trajectory), reward R(tau) in [0,1], per-step score s_t, S = sum_t s_t, G i.i.d. samples per context; all expectations below are exhaustive enumerations in `fractions.Fraction` arithmetic (no Monte Carlo).

## False statement
"Normalising the centred score term of sample g by `1/L_g`, or by the group mean length `Lbar = (1/G) sum_g' L_g'`
(which includes sample g), only rescales the estimator; the expected direction is still grad J."

## Exact laws
With the LOO-mean baseline `b_g`:

    own length :  E[(1/G) sum_g (R_g - b_g) S_g / L_g]      = grad E[R/L] - J * grad E[1/L]   (lead's prediction, exact)
    LOO length :  E[(1/G) sum_g (R_g - b_g) S_g / D_{-g}]  = E[1/D_{-g}] * grad J           (exact positive scalar)
    inclusive  :  E[(1/G) sum_g (R_g - b_g) S_g / Lbar]     = no closed form; not parallel to grad J

Both lead formulas were confirmed exactly on 48 random tabular models (`scratch/coord-3/cx/k2_length_normalisation.py`);
`own` and `inclusive` were non-parallel to grad J in 45/48 (the other 3 have grad J = 0).

## Counterexample (exact)
One token + STOP, the same stop probability at every step, last step always ends, reward a function of length.

**Instance 2:** `Lmax = 4`, `P(stop) = 1/4`, `R(L) = (0, 1/2, 1, 1/4)`, `J = 87/256`.

| estimator (G = 2) | tabular cos(E[est], grad J) | shared stop-logit: `<E[est], grad J>` |
|---|---|---|
| own length `1/L_g` | 0.916799 | **-32535/134217728** |
| inclusive mean `1/Lbar` | 0.985554 | **-15279/293601280** |
| LOO mean `1/D_{-g}` | 1 (exactly `127/256 * grad J`) | +1143/134217728 |

(G = 3: own -32535/134217728, inclusive -28171449/826781204480, LOO +434475/60129542144.)
With one shared stop logit (the geometric-stopping policy) the expected update of both seductive normalisations has the
**opposite sign** of dJ/dtheta. **Instance 1** (`Lmax = 3`, `P(stop) = 1/2`, `R(L) = (1/2, 1, 2/5)`) is the smallest
sign flip for the own-length variant: `dJ/dtheta_stop = 1/40`, `E[est] = -1/120`.

## Attack log / what survived
* Tabular models: the direction is wrong but I could not make the inner product negative for a single context
  (118,497 random models: min cos 0.82 (own) / 0.89 (inclusive); 400,000 random length-bandits with extreme
  probabilities: min cos 0.42). So "tabular + single context => still an ascent direction" is OPEN, not refuted.
* General lemma used for the shared-parameter flips: if a tabular field F is not a non-negative multiple of grad J at theta,
  some one-parameter log-linear sub-model through theta has `<F, grad J> < 0`.
* The LOO-denominator variant is exactly unbiased up to the context weight `w_q = E[1/D_{q,-g}]`; across contexts these
  weights differ (they depend on `E[L | x_q]`, hence on `p_q` under length-reward endogeneity), so the pooled estimator is
  a positively re-weighted sum of per-context gradients, not grad J.

## Reproduction (self-contained; source copy `scratch/coord-3/cx/kill_scripts/kill_k2.py`)
```python
from fractions import Fraction as Fr
from itertools import product


def build(K, Lmax, P, R):
    """Tabular softmax policy: at history h (tuple of tokens) the actions are tokens 0..K-1 and STOP = K with
    probabilities P[h] (softmax of free logits theta[h, .]).  A trajectory ends at STOP or at length Lmax.
    Score of action a at h w.r.t. theta[h, b] is 1{a=b} - P[h][b].  Returns the list of all trajectories."""
    out = []

    def rec(h, pr, steps):
        for a in range(K + 1):
            tau, q, st = h + (a,), pr * P[h][a], steps + [(h, a)]
            if q == 0:
                continue
            if a == K or len(tau) == Lmax:
                s = [{(hh, b): (1 if b == aa else 0) - P[hh][b] for b in range(K + 1)} for hh, aa in st]
                out.append(dict(tau=tau, p=q, L=len(tau), R=R(tau), s=s, hist=[hh for hh, aa in st]))
            else:
                rec(tau, q, st)
    rec((), Fr(1), [])
    return out


def vadd(acc, c, vec):
    for k, v in vec.items():
        acc[k] = acc.get(k, 0) + c * v


def dot(a, b):
    return sum(a.get(k, 0) * b.get(k, 0) for k in set(a) | set(b))


def grad(T, f):
    """exact gradient of E[f(tau)] w.r.t. all logits:  E[f(tau) S(tau)]."""
    acc = {}
    for t in T:
        for sd in t['s']:
            vadd(acc, t['p'] * f(t), sd)
    return acc


def expect(T, G, weights):
    """exact E[(1/G) sum_g sum_t w_{g,t} s_{g,t}] by enumerating ALL G-tuples of trajectories.
    weights(tup) -> list over g of a scalar (same weight for every step) or a per-step list."""
    acc = {}
    for tup in product(T, repeat=G):
        pr = Fr(1)
        for t in tup:
            pr *= t['p']
        w = weights(tup)
        for g, t in enumerate(tup):
            for i, sd in enumerate(t['s']):
                vadd(acc, pr * (w[g][i] if isinstance(w[g], list) else w[g]) / G, sd)
    return acc


def show(v):
    return {f"{'root' if not h else ''.join(map(str, h))}:{a}": str(x) for (h, a), x in sorted(v.items()) if x != 0}

# ------------------------------------------------------------------------------------------------------------
# KILL K2: length normalisation of the score estimator (single context, LOO-mean baseline b_g = mean_{g'!=g} R_g')
#   own  : (1/G) sum_g (R_g - b_g) S_g / L_g
#   incl : (1/G) sum_g (R_g - b_g) S_g / Lbar,   Lbar = mean length of ALL G samples (including g)
#   loo  : (1/G) sum_g (R_g - b_g) S_g / D_{-g}, D_{-g} = mean length of the OTHER G-1 samples   (the surviving fix)
# Instances: one token + STOP, the same stop probability at every step (the last step always ends), R = R(L).
# 'shared' = the same two logits (continue, stop) used at every step:  d/d(shared) = sum of the per-history blocks.
# ------------------------------------------------------------------------------------------------------------
def loo(tup, g):
    return sum(t['R'] for i, t in enumerate(tup) if i != g) / (len(tup) - 1)


def w_own(tup):
    return [(t['R'] - loo(tup, g)) / t['L'] for g, t in enumerate(tup)]


def w_incl(tup):
    Lbar = Fr(sum(t['L'] for t in tup), len(tup))
    return [(t['R'] - loo(tup, g)) / Lbar for g, t in enumerate(tup)]


def w_loo(tup):
    return [(t['R'] - loo(tup, g)) / Fr(sum(s['L'] for i, s in enumerate(tup) if i != g), len(tup) - 1) for g, t in enumerate(tup)]


def shared(v):       # (d/d continue-logit, d/d stop-logit) when all steps share the two logits
    return [sum(x for (h, a), x in v.items() if a == b) for b in (0, 1)]


def run(title, Lmax, stop, RL):
    P = {(0,) * i: [1 - stop, stop] for i in range(Lmax - 1)}
    P[(0,) * (Lmax - 1)] = [Fr(1), Fr(0)]            # last step always ends the trajectory
    T = build(1, Lmax, P, lambda tau: RL[len(tau) - 1])
    print("=" * 100); print(title)
    gJ = grad(T, lambda t: t['R'])
    J = sum(t['p'] * t['R'] for t in T)
    print("J =", J, "  grad J (tabular) =", show(gJ), "  grad J (shared logits) =", [str(x) for x in shared(gJ)])
    for G in (2, 3):
        print(f"G = {G}")
        for name, w in (("own ", w_own), ("incl", w_incl), ("loo ", w_loo)):
            E = expect(T, G, w)
            c = float(dot(E, gJ)) / float(dot(E, E) * dot(gJ, gJ)) ** 0.5
            sE, sJ = shared(E), shared(gJ)
            print(f"   {name}: E[est] (tabular) = {show(E)}")
            print(f"         cos(E[est], grad J) tabular = {c:.6f};   shared: E[est] = {[str(x) for x in sE]},"
                  f" <E[est], grad J>_shared = {sE[0] * sJ[0] + sE[1] * sJ[1]}")
        # lead's formulas
        pred_own = grad(T, lambda t: (t['R'] - J) / t['L'])        # = grad E[R/L] - J grad E[1/L]
        E = expect(T, G, w_own)
        print("   lead's formula  E[own] = grad E[R/L] - J grad E[1/L]  exact:", all(E.get(k, 0) == pred_own.get(k, 0) for k in set(E) | set(pred_own)))
        wD = Fr(0)
        for tup in product(T, repeat=G - 1):
            pr = Fr(1)
            for t in tup:
                pr *= t['p']
            wD += pr * (G - 1) / sum(t['L'] for t in tup)
        E = expect(T, G, w_loo)
        print("   lead's formula  E[loo] = E[1/D_{-g}] grad J  exact:", all(E.get(k, 0) == wD * gJ.get(k, 0) for k in set(E) | set(gJ)), "  E[1/D_{-g}] =", wD)


run("Instance 1: Lmax = 3, P(stop) = 1/2, R(L) = (1/2, 1, 2/5)", 3, Fr(1, 2), [Fr(1, 2), Fr(1), Fr(2, 5)])
run("Instance 2: Lmax = 4, P(stop) = 1/4, R(L) = (0, 1/2, 1, 1/4)", 4, Fr(1, 4), [Fr(0), Fr(1, 2), Fr(1), Fr(1, 4)])
```
Output:
```
====================================================================================================
Instance 1: Lmax = 3, P(stop) = 1/2, R(L) = (1/2, 1, 2/5)
J = 3/5   grad J (tabular) = {'root:0': '1/20', 'root:1': '-1/20', '0:0': '-3/40', '0:1': '3/40'}   grad J (shared logits) = ['-1/40', '1/40']
G = 2
   own : E[est] (tabular) = {'root:0': '1/24', 'root:1': '-1/24', '0:0': '-1/30', '0:1': '1/30'}
         cos(E[est], grad J) tabular = 0.952926;   shared: E[est] = ['1/120', '-1/120'], <E[est], grad J>_shared = -1/2400
   incl: E[est] (tabular) = {'root:0': '17/480', 'root:1': '-17/480', '0:0': '-187/4800', '0:1': '187/4800'}
         cos(E[est], grad J) tabular = 0.988799;   shared: E[est] = ['-17/4800', '17/4800'], <E[est], grad J>_shared = 17/96000
   loo : E[est] (tabular) = {'root:0': '17/480', 'root:1': '-17/480', '0:0': '-17/320', '0:1': '17/320'}
         cos(E[est], grad J) tabular = 1.000000;   shared: E[est] = ['-17/960', '17/960'], <E[est], grad J>_shared = 17/19200
   lead's formula  E[own] = grad E[R/L] - J grad E[1/L]  exact: True
   lead's formula  E[loo] = E[1/D_{-g}] grad J  exact: True   E[1/D_{-g}] = 17/24
G = 3
   own : E[est] (tabular) = {'root:0': '1/24', 'root:1': '-1/24', '0:0': '-1/30', '0:1': '1/30'}
         cos(E[est], grad J) tabular = 0.952926;   shared: E[est] = ['1/120', '-1/120'], <E[est], grad J>_shared = -1/2400
   incl: E[est] (tabular) = {'root:0': '761/22400', 'root:1': '-761/22400', '0:0': '-519/12800', '0:1': '519/12800'}
         cos(E[est], grad J) tabular = 0.994021;   shared: E[est] = ['-589/89600', '589/89600'], <E[est], grad J>_shared = 589/1792000
   loo : E[est] (tabular) = {'root:0': '103/3200', 'root:1': '-103/3200', '0:0': '-309/6400', '0:1': '309/6400'}
         cos(E[est], grad J) tabular = 1.000000;   shared: E[est] = ['-103/6400', '103/6400'], <E[est], grad J>_shared = 103/128000
   lead's formula  E[own] = grad E[R/L] - J grad E[1/L]  exact: True
   lead's formula  E[loo] = E[1/D_{-g}] grad J  exact: True   E[1/D_{-g}] = 103/160
====================================================================================================
Instance 2: Lmax = 4, P(stop) = 1/4, R(L) = (0, 1/2, 1, 1/4)
J = 87/256   grad J (tabular) = {'root:0': '87/1024', 'root:1': '-87/1024', '0:0': '-9/1024', '0:1': '9/1024', '00:0': '-81/1024', '00:1': '81/1024'}   grad J (shared logits) = ['-3/1024', '3/1024']
G = 2
   own : E[est] (tabular) = {'root:0': '19095/262144', 'root:1': '-19095/262144', '0:0': '-1545/262144', '0:1': '1545/262144', '00:0': '-6705/262144', '00:1': '6705/262144'}
         cos(E[est], grad J) tabular = 0.916799;   shared: E[est] = ['10845/262144', '-10845/262144'], <E[est], grad J>_shared = -32535/134217728
   incl: E[est] (tabular) = {'root:0': '7/160', 'root:1': '-7/160', '0:0': '-123/20480', '0:1': '123/20480', '00:0': '-16551/573440', '00:1': '16551/573440'}
         cos(E[est], grad J) tabular = 0.985554;   shared: E[est] = ['5093/573440', '-5093/573440'], <E[est], grad J>_shared = -15279/293601280
   loo : E[est] (tabular) = {'root:0': '11049/262144', 'root:1': '-11049/262144', '0:0': '-1143/262144', '0:1': '1143/262144', '00:0': '-10287/262144', '00:1': '10287/262144'}
         cos(E[est], grad J) tabular = 1.000000;   shared: E[est] = ['-381/262144', '381/262144'], <E[est], grad J>_shared = 1143/134217728
   lead's formula  E[own] = grad E[R/L] - J grad E[1/L]  exact: True
   lead's formula  E[loo] = E[1/D_{-g}] grad J  exact: True   E[1/D_{-g}] = 127/256
G = 3
   own : E[est] (tabular) = {'root:0': '19095/262144', 'root:1': '-19095/262144', '0:0': '-1545/262144', '0:1': '1545/262144', '00:0': '-6705/262144', '00:1': '6705/262144'}
         cos(E[est], grad J) tabular = 0.916799;   shared: E[est] = ['10845/262144', '-10845/262144'], <E[est], grad J>_shared = -32535/134217728
   incl: E[est] (tabular) = {'root:0': '728127/18350080', 'root:1': '-728127/18350080', '0:0': '-343467/73400320', '0:1': '343467/73400320', '00:0': '-47128419/1614807040', '00:1': '47128419/1614807040'}
         cos(E[est], grad J) tabular = 0.993199;   shared: E[est] = ['9390483/1614807040', '-9390483/1614807040'], <E[est], grad J>_shared = -28171449/826781204480
   loo : E[est] (tabular) = {'root:0': '4199925/117440512', 'root:1': '-4199925/117440512', '0:0': '-434475/117440512', '0:1': '434475/117440512', '00:0': '-3910275/117440512', '00:1': '3910275/117440512'}
         cos(E[est], grad J) tabular = 1.000000;   shared: E[est] = ['-144825/117440512', '144825/117440512'], <E[est], grad J>_shared = 434475/60129542144
   lead's formula  E[own] = grad E[R/L] - J grad E[1/L]  exact: True
   lead's formula  E[loo] = E[1/D_{-g}] grad J  exact: True   E[1/D_{-g}] = 48275/114688
```
