# KILL-E2 (K4): inclusive subtree-mean advantages on the merged prefix tree are not unbiased up to a global scalar

*Status:* kill written by the coord-3 adversarial counterexample hunter (`math-swarm-3-stochastic-dynamical`), 2026-12-03. Reproduction verified: script below, exit 0, 0.0s.
*Model (E-claims):* tabular softmax policy over token histories, STOP is an action (length L is a function of the trajectory), reward R(tau) in [0,1], per-step score s_t, S = sum_t s_t, G i.i.d. samples per context; all expectations below are exhaustive enumerations in `fractions.Fraction` arithmetic (no Monte Carlo).

## False statement
"Merge the G i.i.d. trajectories of a context into a prefix tree and use `A_{g,t} = R_g - Vhat(h_{g,t})` (or the temporal
difference `Vhat(child) - Vhat(parent)`), where `Vhat(node)` is the mean reward of ALL samples through the node, including
sample g. The resulting estimator is unbiased for grad J up to a global scalar factor."

## Exact law (lead's prediction, confirmed)
Conditionally on `N_h = n` samples through h, `R_g - Vhat(h) = (1 - 1/n)(R_g - mean of the other n-1)`, and
`N_h - 1 ~ Bin(G-1, pi(h))`, so block by block

    E[estimator]_h = w_G(pi(h)) * (grad J)_h,     w_G(pi) = 1 - (1 - (1-pi)^G) / (G pi)      (w_2(pi) = pi/2).

The MC form and the TD form have the same expectation. Checked exactly on 36 random tabular models, G in {2,3,4}, with
and without zero-probability actions (`scratch/coord-3/cx/k4_inclusive_subtree.py`): 0 deviations from the formula; the
field was parallel to grad J in 1/36.
`w_G(1) = 1 - 1/G` at the root and `w_G(pi) ~ (G-1) pi / 2` for rare histories: deep/rare decisions are under-weighted
by a factor that depends on theta.

## Counterexample (exact, binary reward)
One token + STOP, `Lmax = 3`, `P(stop) = 9/20` at every step, `R = 1{L = 2}`; history probabilities `pi = (1, 11/20)`.

| G | block weights `w_G(pi(h))` (root, depth 1) | tabular cos(E[est], grad J) | shared logits: `<E[est], grad J>` |
|---|---|---|---|
| 2 | 1/2, 11/40 | 0.957316 | **-578259/640000000** |
| 3 | 2/3, 539/1200 | 0.980819 | **-4152357/6400000000** |
| 4 | 3/4, 18051/32000 | 0.989976 | **-170919639/512000000000** |

With the two logits (continue, stop) shared across steps, `grad J = (-99/4000, 99/4000)` but e.g. for G = 2
`E[est] = (5841/320000, -5841/320000)`: the expected update is exactly anti-parallel to the gradient (cos = -1).

## Scope of the damage
* Tabular: `<E[est], grad J> = sum_h w_G(pi(h)) |grad_h J|^2 >= 0`, never negative, but the cosine is not bounded away
  from 0: Kantorovich floor `2 sqrt(w_min w_max)/(w_min + w_max)`, attained up to 1e-5 by an explicit family
  (cos = 0.198, 0.0200, 0.0020 for `P(continue) = 1e-2, 1e-4, 1e-6`; part 3 of `k4_inclusive_subtree.py`).
* Shared parameters: sign flips as above.
* Fix: leave-one-out subtree means (exclude g; fall back to a prefix-independent LOO statistic when the subtree is a
  singleton) are exactly unbiased (claim C1, prefix-matched baseline, 0 violations).

## Reproduction (self-contained; source copy `scratch/coord-3/cx/kill_scripts/kill_k4.py`)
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
# KILL K4: inclusive subtree-mean advantages on the merged prefix tree of G i.i.d. trajectories.
#   MC form: A_{g,t} = R_g - Vhat(h_{g,t});   TD form: A_{g,t} = Vhat(h_{g,t} z_{g,t}) - Vhat(h_{g,t});
#   Vhat(node) = mean reward of ALL samples through that node (including g).   Estimator (1/G) sum_g sum_t A_{g,t} s_{g,t}.
# Exact law (lead's prediction, confirmed):  E[estimator]_block(h) = w_G(pi(h)) * (grad J)_block(h),
#   w_G(pi) = 1 - (1 - (1-pi)^G) / (G pi)      (w_2(pi) = pi/2):  a history-dependent reweighting, NOT a global scalar.
# Instance: one token + STOP, Lmax = 3, P(stop) = 9/20 at every step (last step always ends), R = 1{L = 2} (binary).
# 'shared' = the same two logits (continue, stop) at every step.
# ------------------------------------------------------------------------------------------------------------
s9 = Fr(9, 20)
T = build(1, 3, {(): [1 - s9, s9], (0,): [1 - s9, s9], (0, 0): [Fr(1), Fr(0)]}, lambda tau: Fr(1) if len(tau) == 2 else Fr(0))


def through(tup, node):
    return [t for t in tup if t['tau'][:len(node)] == node]


def vhat(tup, node):
    grp = through(tup, node)
    return sum(t['R'] for t in grp) / len(grp)


def w_mc(tup):
    return [[t['R'] - vhat(tup, h) for h in t['hist']] for t in tup]


def w_td(tup):
    return [[vhat(tup, t['tau'][:i + 1]) - vhat(tup, t['tau'][:i]) for i in range(t['L'])] for t in tup]


def shared(v):
    return [sum(x for (h, a), x in v.items() if a == b) for b in (0, 1)]


gJ = grad(T, lambda t: t['R'])
pi_h = {(): Fr(1), (0,): 1 - s9, (0, 0): (1 - s9) ** 2}
print("grad J (tabular) =", show(gJ))
print("grad J (shared)  =", [str(x) for x in shared(gJ)])
for G in (2, 3, 4):
    Emc, Etd = expect(T, G, w_mc), expect(T, G, w_td)
    wG = {h: 1 - (1 - (1 - p) ** G) / (G * p) for h, p in pi_h.items()}
    pred = {(h, a): wG[h] * x for (h, a), x in gJ.items()}
    ok = all(Emc.get(k, 0) == pred.get(k, 0) == Etd.get(k, 0) for k in set(Emc) | set(pred) | set(Etd))
    sE, sJ = shared(Emc), shared(gJ)
    print(f"G={G}: E[inclusive estimator] (tabular) = {show(Emc)}")
    print(f"      block weights w_G(pi(h)) = {[str(wG[h]) for h in ((), (0,))]};  MC form == TD form == w_G(pi(h)) * grad_h J exactly: {ok}")
    print(f"      tabular cos = {float(dot(Emc, gJ)) / float(dot(Emc, Emc) * dot(gJ, gJ)) ** 0.5:.6f};"
          f"  shared: E[est] = {[str(x) for x in sE]},  <E[est], grad J>_shared = {sE[0] * sJ[0] + sE[1] * sJ[1]}  (< 0)")
```
Output:
```
grad J (tabular) = {'root:0': '891/8000', 'root:1': '-891/8000', '0:0': '-1089/8000', '0:1': '1089/8000'}
grad J (shared)  = ['-99/4000', '99/4000']
G=2: E[inclusive estimator] (tabular) = {'root:0': '891/16000', 'root:1': '-891/16000', '0:0': '-11979/320000', '0:1': '11979/320000'}
      block weights w_G(pi(h)) = ['1/2', '11/40'];  MC form == TD form == w_G(pi(h)) * grad_h J exactly: True
      tabular cos = 0.957316;  shared: E[est] = ['5841/320000', '-5841/320000'],  <E[est], grad J>_shared = -578259/640000000  (< 0)
G=3: E[inclusive estimator] (tabular) = {'root:0': '297/4000', 'root:1': '-297/4000', '0:0': '-195657/3200000', '0:1': '195657/3200000'}
      block weights w_G(pi(h)) = ['2/3', '539/1200'];  MC form == TD form == w_G(pi(h)) * grad_h J exactly: True
      tabular cos = 0.980819;  shared: E[est] = ['41943/3200000', '-41943/3200000'],  <E[est], grad J>_shared = -4152357/6400000000  (< 0)
G=4: E[inclusive estimator] (tabular) = {'root:0': '2673/32000', 'root:1': '-2673/32000', '0:0': '-19657539/256000000', '0:1': '19657539/256000000'}
      block weights w_G(pi(h)) = ['3/4', '18051/32000'];  MC form == TD form == w_G(pi(h)) * grad_h J exactly: True
      tabular cos = 0.989976;  shared: E[est] = ['1726461/256000000', '-1726461/256000000'],  <E[est], grad J>_shared = -170919639/512000000000  (< 0)
```
