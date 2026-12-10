# KILL-E2 (K6): the entropy-modulated advantage field is not a gradient field, not an ascent direction, and has spurious zeros

*Status:* kill written by the coord-3 adversarial counterexample hunter (`math-swarm-3-stochastic-dynamical`), 2026-12-03. Reproduction verified: script below, exit 0, 0.6s.
*Model (E-claims):* tabular softmax policy over token histories, STOP is an action (length L is a function of the trajectory), reward R(tau) in [0,1], per-step score s_t, S = sum_t s_t, G i.i.d. samples per context; all expectations below are exhaustive enumerations in `fractions.Fraction` arithmetic (no Monte Carlo).

## False statements
For `F_alpha(theta) = E[sum_t (A_g + alpha sign(A_g) H_t) s_t]`, `A_g = R_g - LOO mean`, `H_t` = entropy of `p(.|h_t)`:
(1) "F_alpha is the gradient of a scalar objective J~_alpha"; (2) "for alpha > 0 it is an ascent direction for J";
(3) "its zeros are the stationary points of J".

## Structure (exact; binary rewards, tabular softmax, sign(0) = 0)
`E[sign(A_g) | h, z] = kappa_G(J) Q(h,z) - const`, `kappa_G(p) = 2 - p^(G-1) - (1-p)^(G-1)`, hence block by block

    F_alpha,h = (1 + alpha kappa_G(J) H(h)) * (grad J)_h .

Verified exactly on 80 (model, history) blocks, G in {2,3,4} (`scratch/coord-3/cx/k6_entropy_field.py`, part 0).
So F_alpha is a history-reweighted gradient with theta-dependent weights; that is what breaks (1)-(3).

## Counterexamples
**(i-a) Curl, one step, three actions.** `p = (1/2, 3/8, 1/8)`, `R = (1, 0, 0)`, `G = 2`:
`dF_1/dtheta_0 - dF_0/dtheta_1 = (3 log 3 / 128) alpha ~ 0.0257487 alpha != 0`.

**(i-b) Curl, two steps, two actions per step.** `P(continue) = 1/2`, `P(x | continue) = 1/4`, `R = 1{continue, x}`, `G = 2`:
`dF_a0/db0 - dF_b0/da0 = (3 (3 log 3 - 4 log 2) / 256) alpha ~ 0.00613181 alpha != 0`
(`= alpha (H_root - H_node) d^2J/da0 db0`; in general the cross-block curl is
`alpha (H(h) - H(h')) [kappa d_h d_h' J + kappa' d_h J d_h' J]`). No scalar potential exists, already for K = 2.

**(ii) Descent direction, shared parameter, binary reward, alpha > 0.** One shared weight w with
`logit(continue | root) = 2w + c0`, `logit(x | continue) = w + c1`; at `P(continue) = 3/5`, `P(x | continue) = 19/20`,
`R(stop) = 1, R(continue, x) = 1, R(continue, stop) = 0`:  `dJ/dw = 9/2000 > 0` but

    F_alpha(w) = 9/2000 - 0.0104945955729 alpha  (G=2),   -0.0111053810352 alpha (G=3),   -0.0114107737664 alpha (G=4)

so `F_1 = -0.00599, -0.00661, -0.00691 < 0`: the entropy term up-weights the high-entropy root decision, whose gradient
opposes the total.

**(iii) Spurious zero.** Same model: `F_alpha = 0` at `alpha* = 0.428792 (G=2), 0.405209 (G=3), 0.394364 (G=4)` while
`dJ/dw = 9/2000 != 0`.

**(iv) The lead's positive claim fails beyond binary rewards.** TABULAR softmax, `alpha > 0`, three reward values:
`P(continue) = 1/2`, `P(x | continue) = 1/20`, `R(stop) = 1/40`, `R(continue, x) = 1`, `R(continue, stop) = 0`:

    <F_alpha, grad J> = 193/160000 - 0.00161355 alpha (G=2)   -> negative for alpha > 0.7476   (0.4828 for G=3, 0.4183 for G=4)

`sign(A)` rewards the small sure payoff 1/40 (it beats the typical 0) and penalises the jackpot branch that fails 95% of
the time, so the entropy term points against the root-block gradient (`<grad_root J, E_root> = -9/3200`).

## What survives
For BINARY rewards and tabular softmax the block identity above gives: if `1 + alpha kappa_G(J) H(h) > 0` for all h then
`<F_alpha, grad J> = sum_h (1 + alpha kappa H(h)) |grad_h J|^2 >= 0` with equality iff grad J = 0. The lead's positive
claim is CONFIRMED in that scope (and only there). For graded rewards and alpha > 0 the zeros still coincide at interior
tabular points (backward induction over final-step blocks), but ascent fails by (iv). (The zero-set statement for graded rewards is an argument, not machine-checked.)
Convention warning: with `sign(0) := +1` the constant changes to `kappa_G(p) = 2 - 2 (1-p)^(G-1)`.

## Reproduction (self-contained; source copy `scratch/coord-3/cx/kill_scripts/kill_k6.py`)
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
# KILL K6: entropy-modulated field  F_alpha = E[(1/G) sum_g sum_t (A_g + alpha sign(A_g) H_t) s_{g,t}],
#   A_g = R_g - mean_{g'!=g} R_g',  sign(0) = 0,  H_t = entropy (nats) of p(.|h_{g,t}).
# F_alpha = grad J + alpha * sum_h H(h) * E_h,   E_h := E[(1/G) sum_g sum_{t: h_t = h} sign(A_g) s_{g,t}]  (rational).
# ------------------------------------------------------------------------------------------------------------
import sympy as sp

sgn = lambda x: (x > 0) - (x < 0)
rat = lambda x: sp.Rational(x.numerator, x.denominator)


def Hsym(pv):
    return -sum(rat(p) * sp.log(rat(p)) for p in pv if p != 0)


def E_blocks(T, G, hists):
    def adv(tup, g):
        return tup[g]['R'] - sum(t['R'] for i, t in enumerate(tup) if i != g) / (len(tup) - 1)
    return {h: expect(T, G, lambda tup, h=h: [[sgn(adv(tup, g)) if hh == h else 0 for hh in t['hist']] for g, t in enumerate(tup)])
            for h in hists}


al = sp.Symbol('alpha', positive=True)

# (i-a) exact curl, one step, 3 actions, binary reward, G = 2: symbolic field from the 9 ordered pairs --------------
th = sp.symbols('theta0:3')
Z = sum(sp.exp(t) for t in th); p = [sp.exp(t) / Z for t in th]
H = -sum(q * sp.log(q) for q in p); r = [1, 0, 0]
F = [sum(p[i] * p[j] * ((r[i] - r[j]) + al * sgn(r[i] - r[j]) * H) * ((1 if k == i else 0) - p[k]) for i in range(3) for j in range(3))
     for k in range(3)]
pt = {th[0]: sp.log(sp.Rational(1, 2)), th[1]: sp.log(sp.Rational(3, 8)), th[2]: sp.log(sp.Rational(1, 8))}
curl = sp.simplify((sp.diff(F[1], th[0]) - sp.diff(F[0], th[1])).subs(pt))
print("(i-a) one step, p = (1/2, 3/8, 1/8), R = (1, 0, 0), G = 2:  dF_1/dtheta_0 - dF_0/dtheta_1 =",
      sp.nsimplify(sp.expand_log(curl, force=True)), "=", sp.N(curl.subs(al, 1), 15), "* alpha  != 0")

# (i-b) exact curl, two steps with two actions each, binary reward, G = 2 --------------------------------------------
a0, a1, b0, b1 = sp.symbols('a0 a1 b0 b1')         # root logits (continue, stop), node logits (x, stop)
pc = sp.exp(a0) / (sp.exp(a0) + sp.exp(a1)); q = sp.exp(b0) / (sp.exp(b0) + sp.exp(b1))
Hr = -(pc * sp.log(pc) + (1 - pc) * sp.log(1 - pc)); Hn = -(q * sp.log(q) + (1 - q) * sp.log(1 - q))
trj = [(1 - pc, 0, [(Hr, [-pc, pc, 0, 0])]),
       (pc * q, 1, [(Hr, [1 - pc, pc - 1, 0, 0]), (Hn, [0, 0, 1 - q, q - 1])]),
       (pc * (1 - q), 0, [(Hr, [1 - pc, pc - 1, 0, 0]), (Hn, [0, 0, -q, q])])]
F2 = [sum(pi * pj * ((Ri - Rj) + al * sgn(Ri - Rj) * Ht) * s[k] for (pi, Ri, st) in trj for (pj, Rj, _) in trj for (Ht, s) in st)
      for k in range(4)]
pt2 = {a0: 0, a1: 0, b0: sp.log(sp.Rational(1, 4)), b1: sp.log(sp.Rational(3, 4))}
curl2 = sp.simplify((sp.diff(F2[0], b0) - sp.diff(F2[2], a0)).subs(pt2))
print("(i-b) two steps, P(continue)=1/2, P(x|continue)=1/4, R = 1{continue,x}, G = 2:  dF_{a0}/db0 - dF_{b0}/da0 =",
      sp.nsimplify(sp.expand_log(curl2, force=True)), "=", sp.N(curl2.subs(al, 1), 15), "* alpha  != 0")

# (ii)+(iii) shared weight, binary reward: descent direction and a non-stationary zero ---------------------------------
P = {(): [Fr(3, 5), Fr(2, 5)], (0,): [Fr(19, 20), Fr(1, 20)]}
Rb = {(1,): Fr(1), (0, 0): Fr(1), (0, 1): Fr(0)}
T = build(1, 2, P, lambda tau: Rb[tau])
feat = {((), 0): Fr(2), ((0,), 0): Fr(1)}      # logit(continue|root) = 2w + const,  logit(x|continue) = w + const
gJ = grad(T, lambda t: t['R']); dJ = dot(feat, gJ)
print("(ii) shared weight w: logit(continue|root) = 2w + c0, logit(x|continue) = w + c1; at P(continue)=3/5, P(x|continue)=19/20;")
print("     R(stop)=1, R(continue,x)=1, R(continue,stop)=0.   dJ/dw =", dJ)
for G in (2, 3, 4):
    Eb = E_blocks(T, G, [(), (0,)])
    e = sum(rat(dot(feat, Eb[h])) * Hsym(P[h]) for h in Eb)
    J = sum(t['p'] * t['R'] for t in T); kap = 2 - J ** (G - 1) - (1 - J) ** (G - 1)
    ident = all(Eb[h].get(k, 0) == (kap * gJ.get(k, 0) if k[0] == h else 0) for h in Eb for k in set(Eb[h]) | set(gJ))
    print(f"     G={G}: F_alpha(w) = {dJ} + alpha * ({sp.N(e, 12)});  alpha=1: {sp.N(rat(dJ) + e, 12)} < 0 < dJ/dw;"
          f"  (iii) F_alpha = 0 at alpha* = {sp.N(-rat(dJ) / e, 12)};  tabular identity E_h = kappa_G(J) grad_h J: {ident}")

# (iv) TABULAR softmax, alpha > 0, three reward values: F_alpha is a descent direction --------------------------------
P = {(): [Fr(1, 2), Fr(1, 2)], (0,): [Fr(1, 20), Fr(19, 20)]}
Rg = {(1,): Fr(1, 40), (0, 0): Fr(1), (0, 1): Fr(0)}
T = build(1, 2, P, lambda tau: Rg[tau])
gJ = grad(T, lambda t: t['R'])
print("(iv) TABULAR, graded reward: P(continue)=1/2, P(x|continue)=1/20; R(stop)=1/40, R(continue,x)=1, R(continue,stop)=0")
for G in (2, 3, 4):
    Eb = E_blocks(T, G, [(), (0,)])
    c0 = dot(gJ, gJ); c1 = sum(rat(dot(gJ, Eb[h])) * Hsym(P[h]) for h in Eb)
    print(f"     G={G}: <F_alpha, grad J> = {c0} + alpha * ({sp.N(c1, 12)})  -> negative for alpha > {sp.N(-rat(c0) / c1, 8)}"
          f"   [<grad_h J, E_h>: root {dot(gJ, Eb[()])}, node {dot(gJ, Eb[(0,)])}]")
```
Output:
```
(i-a) one step, p = (1/2, 3/8, 1/8), R = (1, 0, 0), G = 2:  dF_1/dtheta_0 - dF_0/dtheta_1 = 3*alpha*log(3)/128 = 0.0257487255156588 * alpha  != 0
(i-b) two steps, P(continue)=1/2, P(x|continue)=1/4, R = 1{continue,x}, G = 2:  dF_{a0}/db0 - dF_{b0}/da0 = 3*alpha*(-4*log(2) + 3*log(3))/256 = 0.00613181418474079 * alpha  != 0
(ii) shared weight w: logit(continue|root) = 2w + c0, logit(x|continue) = w + c1; at P(continue)=3/5, P(x|continue)=19/20;
     R(stop)=1, R(continue,x)=1, R(continue,stop)=0.   dJ/dw = 9/2000
     G=2: F_alpha(w) = 9/2000 + alpha * (-0.0104945955729);  alpha=1: -0.00599459557287 < 0 < dJ/dw;  (iii) F_alpha = 0 at alpha* = 0.428792131031;  tabular identity E_h = kappa_G(J) grad_h J: True
     G=3: F_alpha(w) = 9/2000 + alpha * (-0.0111053810352);  alpha=1: -0.00660538103521 < 0 < dJ/dw;  (iii) F_alpha = 0 at alpha* = 0.405208969034;  tabular identity E_h = kappa_G(J) grad_h J: True
     G=4: F_alpha(w) = 9/2000 + alpha * (-0.0114107737664);  alpha=1: -0.00691077376638 < 0 < dJ/dw;  (iii) F_alpha = 0 at alpha* = 0.394364141480;  tabular identity E_h = kappa_G(J) grad_h J: True
(iv) TABULAR, graded reward: P(continue)=1/2, P(x|continue)=1/20; R(stop)=1/40, R(continue,x)=1, R(continue,stop)=0
     G=2: <F_alpha, grad J> = 193/160000 + alpha * (-0.00161355143198)  -> negative for alpha > 0.74757456   [<grad_h J, E_h>: root -9/3200, node 1083/640000]
     G=3: <F_alpha, grad J> = 193/160000 + alpha * (-0.00249868885518)  -> negative for alpha > 0.48275318   [<grad_h J, E_h>: root -21391/5120000, node 512259/256000000]
     G=4: <F_alpha, grad J> = 193/160000 + alpha * (-0.00288351325555)  -> negative for alpha > 0.41832650   [<grad_h J, E_h>: root -48861/10240000, node 2186577/1024000000]
```
