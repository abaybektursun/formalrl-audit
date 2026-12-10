# KILL-E2 (K5): equal leaf weights in designed-forking trees are biased for J and for grad J

*Status:* kill written by the coord-3 adversarial counterexample hunter (`math-swarm-3-stochastic-dynamical`), 2026-12-03. Reproduction verified: script below, exit 0, 0.1s.
*Model (E-claims):* tabular softmax policy over token histories, STOP is an action (length L is a function of the trajectory), reward R(tau) in [0,1], per-step score s_t, S = sum_t s_t, G i.i.d. samples per context; all expectations below are exhaustive enumerations in `fractions.Fraction` arithmetic (no Monte Carlo).

## False statement
"In a designed-forking tree (at each visited node h draw `nu(h)` i.i.d. children from `p(.|h)`), weighting every leaf
equally gives unbiased estimates `Jhat = (1/N) sum_leaves R` and `ghat = (1/N) sum_leaves R S_leaf`, also when the number
of children `nu(h)` depends on the history."

## Counterexamples (exact enumeration of every tree outcome)
(a) Tokens A, B (+ STOP, unused at the root), `Lmax = 2`, `P(A) = P(B) = 1/2`, `nu(root) = 2, nu(A) = 2, nu(B) = 1`,
`R = 1{first token = A}`:  `J = 1/2` but `E[leaf-uniform Jhat] = 7/12` (bias +1/12).

(b) Same tree with `nu(A) = 3` and `R = 3/4` after A, `1` after B:  `J = 7/8`, `E[Jhat] = 27/32`;
`grad J = (-1/16, +1/16)` on the root logits (A, B) but `E[leaf-uniform ghat] = (+3/64, -3/64)`:
`<E[ghat], grad J> = -3/512 < 0` in a TABULAR model. Equal leaf weights push toward the heavily forked, worse branch.

(c) **Depth-only forking is not safe either once STOP is an action.** One token + STOP, `Lmax = 2`, `nu = 2` at both
depths (no history dependence at all), `P(stop) = 1/2`, `R = 1{L = 1}`:  `J = 1/2`, `E[Jhat] = 5/12`,
`E[ghat] = (5/6) grad J`. Trajectories that stop early pass through fewer fork points and are under-represented.

## Exact characterisation
A leaf with path tau appears with multiplicity `M(tau) = prod_{t <= L(tau)} nu(h_t)` in expectation. Pooled over many trees
the leaf-uniform estimators converge to the multiplicity-tilted quantities `E[M R]/E[M]` and `E[M R S]/E[M]`
(instance (a): 2/3; a single tree adds a ratio bias on top: 7/12). The unbiased weights are the path weights
`W(leaf) = prod_{ancestors h} 1/nu(h)`:  `sum_leaves W R` and `sum_leaves W R S_leaf` are exactly unbiased for J and grad J.

## Attack log (`scratch/coord-3/cx/k5_leaf_uniform_fork.py`)
14 random models (K in {1,2}, Lmax in {2,3}, random adaptive nu): leaf-uniform biased for J and grad J in 13/14;
path-weighted biased in 0/14. Depth-only nu with a STOP action: leaf-uniform biased in 14/14. Depth-only nu with fixed
length (no early stop): biased in 0/11, the only regime in which the claim holds (N is then deterministic).

## Reproduction (self-contained; source copy `scratch/coord-3/cx/kill_scripts/kill_k5.py`)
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
# KILL K5: designed-forking trees with history-dependent child counts nu(h), every leaf weighted equally.
#   At each visited non-terminal node h draw nu(h) i.i.d. actions from p(.|h) (each draw = its own child node).
#   leaf-uniform :  Jhat = (1/N) sum_leaves R,   ghat = (1/N) sum_leaves R * S_leaf      (N = #leaves, random)
#   path-weighted:  Jhat = sum_leaves W R,       ghat = sum_leaves W R S_leaf,   W = prod_{ancestors h} 1/nu(h)
# Exact enumeration of every tree outcome.
# ------------------------------------------------------------------------------------------------------------
def trees(K, Lmax, P, nu, h=()):
    """yield (list of leaf trajectories, probability) for the random subtree hanging below history h."""
    for acts in product(range(K + 1), repeat=nu(h)):
        pr = Fr(1)
        for a in acts:
            pr *= P[h][a]
        if pr == 0:
            continue
        subs = []
        for a in acts:
            tau = h + (a,)
            subs.append([([tau], Fr(1))] if (a == K or len(tau) == Lmax) else list(trees(K, Lmax, P, nu, tau)))
        for combo in product(*subs):
            leaves, q = [], pr
            for lv, pq in combo:
                leaves += lv; q *= pq
            yield leaves, q


def analyse(title, K, Lmax, P, R, nu):
    T = {t['tau']: t for t in build(K, Lmax, P, R)}
    S = {tau: {} for tau in T}
    for tau, t in T.items():
        for sd in t['s']:
            vadd(S[tau], 1, sd)
    gJ = grad(list(T.values()), lambda t: t['R']); J = sum(t['p'] * t['R'] for t in T.values())
    Ju = Jw = EN = Fr(0); gu, gw = {}, {}
    for leaves, pr in trees(K, Lmax, P, nu):
        N = len(leaves); EN += pr * N
        for tau in leaves:
            W = Fr(1)
            for i in range(len(tau)):
                W /= nu(tau[:i])
            Ju += pr * T[tau]['R'] / N; Jw += pr * W * T[tau]['R']
            vadd(gu, pr * T[tau]['R'] / N, S[tau]); vadd(gw, pr * W * T[tau]['R'], S[tau])
    print(title)
    print(f"   J = {J};   E[leaf-uniform Jhat] = {Ju}  (bias {Ju - J});   E[path-weighted Jhat] = {Jw};   E[#leaves] = {EN}")
    print(f"   grad J               = {show(gJ)}")
    print(f"   E[leaf-uniform ghat] = {show(gu)}")
    print(f"   E[path-weighted ghat] == grad J: {all(gw.get(k, 0) == gJ.get(k, 0) for k in set(gw) | set(gJ))};"
          f"   <E[leaf-uniform ghat], grad J> = {dot(gu, gJ)}   (|grad J|^2 = {dot(gJ, gJ)})")


half, third = Fr(1, 2), Fr(1, 3)
P2 = {(): [half, half, Fr(0)], (0,): [third] * 3, (1,): [third] * 3}      # tokens A=0, B=1, STOP=2; no stop at the root
analyse("(a) nu(root)=2, nu(A)=2, nu(B)=1;  R = 1{first token = A}", 2, 2, P2,
        lambda tau: Fr(1) if tau[0] == 0 else Fr(0), lambda h: {(): 2, (0,): 2, (1,): 1}[h])
analyse("(b) nu(root)=2, nu(A)=3, nu(B)=1;  R = 3/4 if first token = A, 1 if B   (grad J favours B)", 2, 2, P2,
        lambda tau: Fr(3, 4) if tau[0] == 0 else Fr(1), lambda h: {(): 2, (0,): 3, (1,): 1}[h])
analyse("(c) DEPTH-ONLY forking nu = 2 at both depths, but STOP is an action: one token + STOP, P(stop)=1/2, R = 1{L=1}", 1, 2,
        {(): [half, half], (0,): [half, half]}, lambda tau: Fr(1) if len(tau) == 1 else Fr(0), lambda h: 2)
```
Output:
```
(a) nu(root)=2, nu(A)=2, nu(B)=1;  R = 1{first token = A}
   J = 1/2;   E[leaf-uniform Jhat] = 7/12  (bias 1/12);   E[path-weighted Jhat] = 1/2;   E[#leaves] = 3
   grad J               = {'root:0': '1/4', 'root:1': '-1/4'}
   E[leaf-uniform ghat] = {'root:0': '7/24', 'root:1': '-7/24'}
   E[path-weighted ghat] == grad J: True;   <E[leaf-uniform ghat], grad J> = 7/48   (|grad J|^2 = 1/8)
(b) nu(root)=2, nu(A)=3, nu(B)=1;  R = 3/4 if first token = A, 1 if B   (grad J favours B)
   J = 7/8;   E[leaf-uniform Jhat] = 27/32  (bias -1/32);   E[path-weighted Jhat] = 7/8;   E[#leaves] = 4
   grad J               = {'root:0': '-1/16', 'root:1': '1/16'}
   E[leaf-uniform ghat] = {'root:0': '3/64', 'root:1': '-3/64'}
   E[path-weighted ghat] == grad J: True;   <E[leaf-uniform ghat], grad J> = -3/512   (|grad J|^2 = 1/128)
(c) DEPTH-ONLY forking nu = 2 at both depths, but STOP is an action: one token + STOP, P(stop)=1/2, R = 1{L=1}
   J = 1/2;   E[leaf-uniform Jhat] = 5/12  (bias -1/12);   E[path-weighted Jhat] = 1/2;   E[#leaves] = 3
   grad J               = {'root:0': '-1/4', 'root:1': '1/4'}
   E[leaf-uniform ghat] = {'root:0': '-5/24', 'root:1': '5/24'}
   E[path-weighted ghat] == grad J: True;   <E[leaf-uniform ghat], grad J> = 5/48   (|grad J|^2 = 1/8)
```
