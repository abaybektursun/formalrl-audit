# KILL-E1 (K1): a leave-one-out length-regression baseline evaluated at the sample's OWN length is biased

*Status:* kill written by the coord-3 adversarial counterexample hunter (`math-swarm-3-stochastic-dynamical`), 2026-12-03. Reproduction verified: script below, exit 0, 0.1s.
*Model (E-claims):* tabular softmax policy over token histories, STOP is an action (length L is a function of the trajectory), reward R(tau) in [0,1], per-step score s_t, S = sum_t s_t, G i.i.d. samples per context; all expectations below are exhaustive enumerations in `fractions.Fraction` arithmetic (no Monte Carlo).

## False statement
"Fit `R ~ a + beta L` on the other G-1 samples of the context and use `b_g = ahat_{-g} + betahat_{-g} L_g` as the
baseline of sample g. Because the coefficients do not depend on sample g, `(1/G) sum_g (R_g - b_g) S_g` is an unbiased
estimator of grad J."

## Why it is false (exact law)
The coefficients are independent of tau_g but `L_g` is not, and `E[L S] = grad E[L] != 0`:

    E[ghat] = grad J - E[betahat_{-g}] * grad E[L]        (lead's prediction; confirmed exactly, see below)

i.e. the estimator follows the gradient of the *residual* objective `E[R] - betabar E[L]` with `betabar = E[betahat]` frozen.

## Counterexamples (all numbers exact)
**Instance A (signal annihilation).** One token + STOP, `Lmax = 2`, `P(stop at step 1) = 1/2`, `R = 1{L=1} = 2 - L`.
Whenever the other samples have two distinct lengths the fit is perfect, `b_g = R_g`, and the sample contributes exactly 0:

| G | E[betahat] | grad J (root logits cont, stop) | E[ghat] | ratio |
|---|---|---|---|---|
| 3 | -1/2 | (-1/4, 1/4) | (-1/8, 1/8) | 1/2 |
| 4 | -3/4 | (-1/4, 1/4) | (-1/16, 1/16) | 1/4 |

In general `E[ghat] = 2^(2-G) grad J`: the signal is destroyed exponentially fast in G.

**Instance B (sign flip, tabular).** One token + STOP, `Lmax = 4`, stop hazards `(1/4, 1/32, 1/2)` at steps 1-3,
`R(L) = (1/2, 1, 1/4, 0)`, `G = 4`:
`E[betahat] = -20672241/117440512`, and

    <E[ghat], grad J> = -4499584152813/15762598695796736 ~ -2.8546e-4 < 0     (|grad J|^2 = 7200441/536870912, cos = -0.0699)

so the *expected* update is a descent direction for J even in a tabular softmax model.

## Attack log
* Formula `bias = -E[betahat] grad E[L]` checked exactly on 42 random tabular models (K in {1,2,3} tokens + STOP,
  Lmax in {2,3,4}, G in {3,4}, binary and graded rewards): 0 violations; estimator biased in 41/42, `E[ghat]` not parallel to
  grad J in 40/42 (`scratch/coord-3/cx/k1_length_regression.py`).
* Negative inner products need a search: 21,775 random models gave min cos = 0.447; L-BFGS over model parameters found
  cos < 0 for (K,Lmax,G) = (1,4,4) and (2,3,4) (`k1_opt_search.py`, `k1_grid_search.py`); Instance B is the rationalised optimum.
  None found for G = 3 (min cos 0.42 with Lmax <= 3).

## What is true instead
`b_{g,t}` may depend on `(z_{g,<t}, tau_{-g})` only (claim C1, survived). Length-aware *unbiased* variants evaluate the
fitted line at a prefix-measurable quantity instead of `L_g`: the current step index t, `E_theta[L | z_{g,<t}]`, or use
at-risk-set means (mean reward of the other samples with length >= t).

## Reproduction (self-contained; source copy `scratch/coord-3/cx/kill_scripts/kill_k1.py`)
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
# KILL K1: leave-one-out length-regression baseline evaluated at the sample's OWN length.
#   b_g = ahat_{-g} + betahat_{-g} * L_g,  (ahat, betahat) = OLS fit of R on L over the other G-1 samples
#   (betahat := 0 if the other lengths are all equal).   Estimator: (1/G) sum_g (R_g - b_g) S_g.
# ------------------------------------------------------------------------------------------------------------
def ols(others):
    n = len(others)
    Lb = Fr(sum(t['L'] for t in others), n); Rb = sum(t['R'] for t in others) / n
    sxx = sum((t['L'] - Lb) ** 2 for t in others)
    beta = sum((t['L'] - Lb) * (t['R'] - Rb) for t in others) / sxx if sxx != 0 else Fr(0)
    return Rb - beta * Lb, beta


def weights(tup):
    out = []
    for g, t in enumerate(tup):
        a, beta = ols(tup[:g] + tup[g + 1:])
        out.append(t['R'] - (a + beta * t['L']))
    return out


def report(name, T, G):
    gJ, gL = grad(T, lambda t: t['R']), grad(T, lambda t: Fr(t['L']))
    Eg = expect(T, G, weights)
    Ebeta = Fr(0)
    for tup in product(T, repeat=G - 1):
        pr = Fr(1)
        for t in tup:
            pr *= t['p']
        Ebeta += pr * ols(tup)[1]
    pred = {k: gJ.get(k, 0) - Ebeta * gL.get(k, 0) for k in set(gJ) | set(gL)}
    print(f"{name}, G={G}")
    print("   grad J           =", show(gJ))
    print("   E[estimator]     =", show(Eg))
    print("   E[betahat_{-g}]  =", Ebeta, "  lead's formula  E[ghat] = grad J - E[betahat] grad E[L]  holds exactly:",
          all(Eg.get(k, 0) == pred[k] for k in pred))
    print("   <E[ghat], grad J> =", dot(Eg, gJ), "~", float(dot(Eg, gJ)), "   |grad J|^2 =", dot(gJ, gJ),
          "   cos =", round(float(dot(Eg, gJ)) / float(dot(Eg, Eg) * dot(gJ, gJ)) ** 0.5, 6) if dot(Eg, Eg) != 0 else "n/a (E[ghat] = 0)")


# Instance A: one token + STOP, Lmax = 2, P(stop at step 1) = 1/2, R = 1{L = 1} = 2 - L  (reward is affine in length)
half = Fr(1, 2)
TA = build(1, 2, {(): [half, half], (0,): [half, half]}, lambda tau: Fr(1) if len(tau) == 1 else Fr(0))
report("Instance A (R = 2 - L)", TA, 3)
report("Instance A (R = 2 - L)", TA, 4)

# Instance B: one token + STOP, Lmax = 4, stop hazards (1/4, 1/32, 1/2) at steps 1,2,3 (step 4 always ends the
# trajectory; its action is irrelevant and is given probability (1, 0)),  R(L) = (1/2, 1, 1/4, 0)
haz = [Fr(1, 4), Fr(1, 32), Fr(1, 2)]
P = {(0,) * i: [1 - haz[i], haz[i]] for i in range(3)}
P[(0, 0, 0)] = [Fr(1), Fr(0)]
RL = {1: Fr(1, 2), 2: Fr(1), 3: Fr(1, 4), 4: Fr(0)}
TB = build(1, 4, P, lambda tau: RL[len(tau)])
report("Instance B (sign flip)", TB, 4)
```
Output:
```
Instance A (R = 2 - L), G=3
   grad J           = {'root:0': '-1/4', 'root:1': '1/4'}
   E[estimator]     = {'root:0': '-1/8', 'root:1': '1/8'}
   E[betahat_{-g}]  = -1/2   lead's formula  E[ghat] = grad J - E[betahat] grad E[L]  holds exactly: True
   <E[ghat], grad J> = 1/16 ~ 0.0625    |grad J|^2 = 1/8    cos = 1.0
Instance A (R = 2 - L), G=4
   grad J           = {'root:0': '-1/4', 'root:1': '1/4'}
   E[estimator]     = {'root:0': '-1/16', 'root:1': '1/16'}
   E[betahat_{-g}]  = -3/4   lead's formula  E[ghat] = grad J - E[betahat] grad E[L]  holds exactly: True
   <E[ghat], grad J> = 1/32 ~ 0.03125    |grad J|^2 = 1/8    cos = 1.0
Instance B (sign flip), G=4
   grad J           = {'root:0': '-267/4096', 'root:1': '267/4096', '0:0': '-651/32768', '0:1': '651/32768', '00:0': '-93/2048', '00:1': '93/2048'}
   E[estimator]     = {'root:0': '1897471335/120259084288', 'root:1': '-1897471335/120259084288', '0:0': '-13345888089/962072674304', '0:1': '13345888089/962072674304', '00:0': '-807973491/60129542144', '00:1': '807973491/60129542144'}
   E[betahat_{-g}]  = -20672241/117440512   lead's formula  E[ghat] = grad J - E[betahat] grad E[L]  holds exactly: True
   <E[ghat], grad J> = -4499584152813/15762598695796736 ~ -0.0002854595387252269    |grad J|^2 = 7200441/536870912    cos = -0.069889
```
