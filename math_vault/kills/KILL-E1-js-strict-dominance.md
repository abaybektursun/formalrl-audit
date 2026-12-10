# KILL-E1 (K3): cross-context James-Stein / empirical-Bayes shrinkage baselines do not dominate the LOO-mean baseline (not strictly, not weakly, at no B)

*Status:* kill written by the coord-3 adversarial counterexample hunter (`math-swarm-3-stochastic-dynamical`), 2026-12-03. Reproduction verified: script below, exit 0, 19.2s.
*Model (E-claims):* tabular softmax policy over token histories, STOP is an action (length L is a function of the trajectory), reward R(tau) in [0,1], per-step score s_t, S = sum_t s_t, G i.i.d. samples per context; all expectations below are exhaustive enumerations in `fractions.Fraction` arithmetic (no Monte Carlo).

## False statement
"The baseline `b_{q,g} = (1 - chat) mhat + chat * (LOO mean of context q)`, with `(chat, mhat)` estimated from the other
contexts by a James-Stein / empirical-Bayes rule, gives a gradient estimator whose trace-variance is STRICTLY smaller than
with the plain LOO-mean baseline for ALL `(B, G, p_1..p_B, Corr(L,R))`." Also false: the weaker "never worse".

## Setting and exact variance formula
Disjoint (tabular) logits per context, binary rewards, `ghat = (1/B) sum_q (1/G) sum_g (R_qg - b_qg) S_qg`. For any
baseline that is a function `b(k_{-g}; D)` of the other own-context successes and of the other contexts' data D:

    TrCov(ghat_q | D) = T1/G + ((G-1)/G) T2 |mu_q|^2 - |mu_q|^2,
    T1 = sum_r P(R=r) E[|S|^2 | R=r] E_k[(r - b(k))^2],   T2 = sum_{r,r'} eps_r eps_r' E_k[(r - b(r'+k)) (r' - b(r+k))]

(`eps_1 = 1, eps_0 = -1`; k ~ Bin(G-1, p) in T1 and Bin(G-2, p) in T2; derived from `E[S 1{R=1}] = mu = -E[S 1{R=0}]`), and `TrCov(ghat_q) = E_D TrCov(ghat_q | D)` because
the conditional mean is `mu_q` for every D. The implementation (`scratch/coord-3/cx/k3_lib.py`) agrees with a from-scratch
enumeration of the joint law of all B*G trajectories on 20 (model, rule) cases, exactly (`k3_bruteforce_check.py`).

## Counterexamples (exact; 'fair-coin' contexts: one softmax step, two equiprobable actions, reward on m of them, so p = m/2 and b* = p)
Rules: **EB-MoM+** = positive-part method of moments from the other contexts only (`x_j = k_j/G`, `mhat = mean x_j`,
`A = max(0, SS/(n-1) - vbar)`, `chat = A/(A + v_LOO)`, `0/0 := 1`); **JS-Lindley+ (leave-one-sample)** = positive-part
James-Stein toward the grand mean of B coordinates, the own-context LOO mean being one of them (`chat = max(0, 1 - (B-3) v/SS)`).

| instance | TrCov, LOO baseline | TrCov, shrinkage baseline | excess |
|---|---|---|---|
| H0: B=3, G=4, p=(0,0,0) | 0 | 0 (EB-MoM+) | 0: strictness fails |
| H3: B=3, G=4, p=(0,1/2,1) | 1/432 | 146051/16934400 (EB-MoM+) | **+272.6%** |
| H2: B=3, G=4, p=(1/2,0,0) | 1/432 | 43139/16934400 (EB-MoM+) | +10.05% |
| H4: B=4, G=4, p=(1/2,0,0,0) | 1/768 | 6971/5017600 (EB-MoM+) | +6.70% |
| H4: B=4, G=4, p=(1/2,0,0,0) | 1/768 | 45697/31850496 (JS-Lindley+ leave-one-sample) | +10.19% |

**No finite B rescues "never worse".** For `p = (1/2, 0, ..., 0)` and every `B >= 3`: a deterministic context has zero
variance under LOO (`R - b = 0` identically) but sees one stochastic neighbour, so `chat < 1`, `mhat > 0` with positive
probability and its variance becomes positive; the stochastic context sees only zeros and is left unchanged. Hence EB-MoM+
is strictly worse for all `B >= 3` (and JS with constant `n-3` from the other contexts for all `B >= 5`). Exact relative
excess, G = 4 (`k3_exact_headlines.py`): EB-MoM+ +10.0%, +6.7%, +5.0%, +4.0% for B = 3..6; JS-Lindley+ (leave-one-sample)
+10.2%, +19.7%, +27.3% for B = 4, 5, 6 (increasing in B).

## Search summary (`k3_search.py`; exhaustive over multisets of p on a grid; other-context counts enumerated, no sampling)
Family F0 = 50-action uniform bandit (b* = p), G = 4, p in {0, .02, .1, .3, .5, .7, .9, .98, 1}; "worse" = number of
configurations with larger trace-variance than LOO / total; in brackets the worst relative excess.

| rule | B=3 | B=4 | B=5 | B=6 |
|---|---|---|---|---|
| EB-MoM+ (other contexts) | 142/165 (+227%) | 413/495 (+247%) | 1108/1287 (+258%) | 2592/3003 (+264%) |
| JS const (n-3)+ (other contexts) | = LOO | = LOO | 841/1287 (+51%) | 2119/3003 (+117%) |
| heteroscedastic EB+ | 126/165 (+198%) | 384/495 (+198%) | 997/1287 (+198%) | 2281/3003 (+198%) |
| fixed pseudo-count (k0 = 1) | 66/165 (inf) | 191/495 (inf) | 481/1287 (inf) | 1075/3003 (inf) |
| JS-Lindley+ (leave-one-sample) | = LOO | 199/495 (+7.0%) | 420/1287 (+11.6%) | 785/3003 (+14.9%) |

Interior p only ({.02, ..., .98}): EB-MoM+ worse in 67/84, 155/210, 355/462, 696/924, 1239/1716 configurations for
B = 3..7 (worst +151% .. +176% at one outlier among near-deterministic contexts, exact rational instance H7 in
`k3_exact_headlines.py`: B=5, p = (1/50, 49/50 x4): +170.6%); JS-Lindley+ (leave-one-sample) worse in 65/210 .. 151/1716 for
B = 4..7 (worst +4.0% .. +6.8%); with boundary p up to B = 8: worst +19.2% at B = 8 (`k3_search_F0_G4_ownrules.txt`).
Other families (2-action Bernoulli bandit with b* = 1-p; Bernoulli + filler tokens with failures 3x longer; mixed-sign
length-reward endogeneity): broken at every B >= 3 or 4 as well (`k3_search_log.txt`).

## Mechanisms (what actually breaks James-Stein here)
1. **Heteroscedastic binomial noise.** `Var(LOO mean) = p(1-p)/(G-1)` vanishes at p in {0,1}; pooled-variance JS is not
   minimax under unequal variances, and contexts with (near-)deterministic reward can only lose.
2. **Cross-fitting removes the self-protection of JS.** `(chat, mhat)` computed from the other contexts cannot see that
   context q is the outlier, so the outlier is pooled fully (H3, H7). Letting the own LOO mean enter the shrinkage factor
   (still unbiased) reduces the damage (H7: +170.6% -> +1.9%) but does not remove it (+10% .. +27% on p = (1/2, 0, .., 0)).
3. **Wrong target.** The variance-optimal constant is `b* = E[R|S|^2]/E|S|^2`, not `p = E[R]`; with length-reward
   endogeneity `b* != p` and shrinking the LOO mean toward a grand mean of p's can move away from `b*` at first order.

## Reproduction (self-contained brute force over all 2^(B*G) joint outcomes; source copy `scratch/coord-3/cx/kill_scripts/kill_k3.py`)
```python
"""KILL K3 -- cross-context James-Stein / empirical-Bayes shrinkage baselines do NOT dominate the plain LOO-mean
baseline.  Standalone brute force: every joint outcome of all B*G samples is enumerated with Fractions.

Context q ('fair coin'): ONE softmax step with two equiprobable actions (its own two logits); reward 1 on m_q of the
two actions, m_q in {0, 1, 2}  =>  p_q = m_q/2 in {0, 1/2, 1}, E|S|^2 = 1/2, b*_q = E[R|S|^2]/E|S|^2 = p_q.
Estimator: ghat = (1/B) sum_q (1/G) sum_g (R_qg - b_qg) S_qg,
           b_qg = (1 - chat) * mhat + chat * (mean of the other G-1 rewards of context q).
Every rule below uses only data that excludes sample (q,g)  =>  E[ghat] = grad J exactly (asserted).
"""
from fractions import Fraction as Fr
from itertools import product


def stats(xs_var_pairs):
    """xs_var_pairs: list of (x, unbiased estimate of the sampling variance of a (G-1)-sample mean)."""
    n = len(xs_var_pairs)
    m = sum(x for x, _ in xs_var_pairs) / n
    SS = sum((x - m) ** 2 for x, _ in xs_var_pairs)
    v = sum(v for _, v in xs_var_pairs) / n
    return n, m, SS, v


def rule_loo(others, own_k, G):
    return Fr(own_k, G - 1)


def rule_ebmom(others, own_k, G):
    """positive-part method-of-moments EB; (chat, mhat) from the OTHER contexts only (the claim's construction)."""
    n, m, SS, v = stats([(Fr(k, G), Fr(k, G) * (1 - Fr(k, G)) * G / Fr((G - 1) ** 2)) for k in others])
    A = max(Fr(0), SS / (n - 1) - v * Fr(G - 1, G))          # between-context variance, positive part
    c = Fr(1) if A + v == 0 else A / (A + v)                 # 0/0 := no shrinkage
    return (1 - c) * m + c * Fr(own_k, G - 1)


def rule_js_own(others, own_k, G):
    """leave-one-SAMPLE-out positive-part James-Stein/Lindley: the own-context LOO mean is one of the B coordinates."""
    xo = Fr(own_k, G - 1)
    pairs = [(Fr(k, G), Fr(k, G) * (1 - Fr(k, G)) * G / Fr((G - 1) ** 2)) for k in others] + [(xo, xo * (1 - xo) / (G - 2))]
    n, m, SS, v = stats(pairs)
    if n < 4:
        c = Fr(1)
    elif SS == 0:
        c = Fr(1) if v == 0 else Fr(0)
    else:
        c = max(Fr(0), 1 - (n - 3) * v / SS)
    return m + c * (xo - m)


def trace_cov(ms, G, rule):
    """exact Tr Cov(ghat) by enumerating all 2^(B*G) action tuples.  Parameter block of context q: its 2 logits."""
    B = len(ms)
    cache = {}
    mean = [[Fr(0), Fr(0)] for _ in range(B)]
    second = Fr(0)
    pr = Fr(1, 2 ** (B * G))
    for acts in product((0, 1), repeat=B * G):
        A = [acts[q * G:(q + 1) * G] for q in range(B)]
        Rw = [[1 if a < ms[q] else 0 for a in A[q]] for q in range(B)]
        ks = [sum(r) for r in Rw]
        sq = Fr(0)
        for q in range(B):
            others = tuple(sorted(ks[j] for j in range(B) if j != q))
            vec = [Fr(0), Fr(0)]
            for g in range(G):
                key = (others, ks[q] - Rw[q][g])
                if key not in cache:
                    cache[key] = rule(others, key[1], G)
                w = (Rw[q][g] - cache[key]) / (B * G)
                s = (Fr(1, 2), Fr(-1, 2)) if A[q][g] == 0 else (Fr(-1, 2), Fr(1, 2))     # e_a - p
                vec[0] += w * s[0]; vec[1] += w * s[1]
            mean[q][0] += pr * vec[0]; mean[q][1] += pr * vec[1]
            sq += vec[0] ** 2 + vec[1] ** 2
        second += pr * sq
    gradJ = [[Fr(1, B) * Fr(1, 4) * (1 if ms[q] == 1 else 0), -Fr(1, B) * Fr(1, 4) * (1 if ms[q] == 1 else 0)] for q in range(B)]
    assert mean == gradJ, "estimator is biased?!"
    return second - sum(x * x for mq in mean for x in mq)


def compare(label, ms, G, rules):
    loo = trace_cov(ms, G, rule_loo)
    print(f"{label}:  p = {[str(Fr(m, 2)) for m in ms]}, G = {G}")
    print(f"    TrCov with plain LOO-mean baseline      = {loo} ~ {float(loo):.6f}")
    for name, rule in rules:
        v = trace_cov(ms, G, rule)
        rel = "inf" if loo == 0 and v > 0 else ("0" if loo == 0 else f"{float(v / loo - 1):+.2%}")
        print(f"    TrCov with {name:28s} = {v} ~ {float(v):.6f}   (excess over LOO: {v - loo}, relative {rel})")


EB = ("EB-MoM+ (other contexts only)", rule_ebmom)
JS = ("JS-Lindley+ (leave-one-sample)", rule_js_own)
compare("H0  all contexts deterministic (strict dominance impossible: 0 = 0)", [0, 0, 0], 4, [EB])
compare("H3  B=3", [0, 1, 2], 4, [EB])
compare("H2  B=3", [1, 0, 0], 4, [EB])
compare("H4  B=4", [1, 0, 0, 0], 4, [EB, JS])
compare("H4' B=4, G=3", [1, 0, 0, 0], 3, [EB, JS])
```
Output:
```
H0  all contexts deterministic (strict dominance impossible: 0 = 0):  p = ['0', '0', '0'], G = 4
    TrCov with plain LOO-mean baseline      = 0 ~ 0.000000
    TrCov with EB-MoM+ (other contexts only) = 0 ~ 0.000000   (excess over LOO: 0, relative 0)
H3  B=3:  p = ['0', '1/2', '1'], G = 4
    TrCov with plain LOO-mean baseline      = 1/432 ~ 0.002315
    TrCov with EB-MoM+ (other contexts only) = 146051/16934400 ~ 0.008625   (excess over LOO: 35617/5644800, relative +272.58%)
H2  B=3:  p = ['1/2', '0', '0'], G = 4
    TrCov with plain LOO-mean baseline      = 1/432 ~ 0.002315
    TrCov with EB-MoM+ (other contexts only) = 43139/16934400 ~ 0.002547   (excess over LOO: 1313/5644800, relative +10.05%)
H4  B=4:  p = ['1/2', '0', '0', '0'], G = 4
    TrCov with plain LOO-mean baseline      = 1/768 ~ 0.001302
    TrCov with EB-MoM+ (other contexts only) = 6971/5017600 ~ 0.001389   (excess over LOO: 1313/15052800, relative +6.70%)
    TrCov with JS-Lindley+ (leave-one-sample) = 45697/31850496 ~ 0.001435   (excess over LOO: 4225/31850496, relative +10.19%)
H4' B=4, G=3:  p = ['1/2', '0', '0', '0'], G = 3
    TrCov with plain LOO-mean baseline      = 1/384 ~ 0.002604
    TrCov with EB-MoM+ (other contexts only) = 175/62208 ~ 0.002813   (excess over LOO: 13/62208, relative +8.02%)
    TrCov with JS-Lindley+ (leave-one-sample) = 183/65536 ~ 0.002792   (excess over LOO: 37/196608, relative +7.23%)
```
