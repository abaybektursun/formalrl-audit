# KILL-E2 (K7): the surprisal-modulated advantage with `G = 2` is not always an ascent direction

*Status:* kill, registered by coordinator `math-swarm-3-stochastic-dynamical` (problem E2, Part B, Thm B5(e)).
*Reproduction:* self-contained script below (exact enumeration at 80 digits, about 1 s, exit 0, asserts the kill).
*Theorem document:* `theorems/THM-E2-prefix-tree-rb-entropy-field.md`, Part B §6.

## False statement
Interim conjecture (from an earlier random search): for one-step tabular softmax, binary rewards and `G = 2` samples with the
leave-one-out baseline, the surprisal-modulated advantage `A_g + alpha * sign(A_g) * (-log p(z_g))` gives an expected update
`F^S_alpha` with `<F^S_alpha, grad J> >= (1 + alpha ln 2) |grad J|^2` for every `alpha >= 0`; in particular it is always an
ascent direction.

## Counterexample (exact)
`K = 3` arms, `p = (eps, (1-eps)/10, 9(1-eps)/10)`, success probabilities `r = (1, 0, r_3)` with `r_3` chosen so that
`grad J` (logit coordinates) is proportional to `(1, -4, 3)`. At `eps = e^-80` (`r_3 = 7.82e-34`):

| alpha | `<F^S_alpha, grad J> / |grad J|^2` |
|---|---|
| 0 | 1 (unbiased) |
| 1 | -0.759754 |
| 2 | -2.519508 |

So the field is a descent direction for `alpha >= 1`. Mechanism: for `G = 2`, `<F^S, grad J> = |v|^2 + alpha q(v)` with
`v_a = p_a (r_a - J)` and `q(v) = sum_a v_a^2 ell_a - (sum_a ell_a v_a)(sum_a p_a v_a)`, `ell_a = -log p_a`. For `K >= 3`
`q` is unbounded below: the common-mode term `-alpha Cov_p(ell, r) p_a` pushes the dominant common token down hardest.
On this family `q = 58.2464 - 1.3 ln(1/eps) + O(eps ln(1/eps))`.

## What survives
* `K = 2`: `q = X(p) |v|^2` with `X(p) >= ln 2`, so the conjecture holds for two arms (checked on 600 random instances below).
* For a fixed `alpha`, ascent on all instances with `p_min/p_max >= eps` holds iff `1 + alpha lambda_min(K, eps) > 0`; numerical
  values of `lambda_min` are in Part B §6 (open problem E2-F3 in `FRONTIER_QUEUE.md`).

## Reproduction (self-contained; source copy `scratch/coord-3/kills-lead/kill_e2_surprisal_g2.py`)
```python
# KILL: "variant S (surprisal-modulated advantage) with G = 2 is an ascent direction for every alpha >= 0".
# Brute force: one-step tabular softmax bandit, K arms, Bernoulli rewards with success probabilities r_a,
# G = 2 i.i.d. samples, LOO baseline A_g = R_g - R_other, shaped advantage A_g + alpha*sign(A_g)*(-log p(z_g)),
# estimator (1/2) sum_g shaped_g * grad_theta log p(z_g).  Expectation by enumerating every (arm, outcome) pair.
import itertools
import mpmath as mp

mp.mp.dps = 80


def field(p, r, alpha):
    K = len(p)
    F = [mp.mpf(0)] * K
    for a, b in itertools.product(range(K), repeat=2):
        for Ra, Rb in itertools.product((0, 1), repeat=2):
            w = p[a] * p[b] * (r[a] if Ra else 1 - r[a]) * (r[b] if Rb else 1 - r[b])
            if w == 0:
                continue
            for z, Rz, Ro in ((a, Ra, Rb), (b, Rb, Ra)):
                A = Rz - Ro
                shaped = A + alpha * mp.sign(A) * (-mp.log(p[z]))
                for j in range(K):                      # d/d theta_j log p(z) = 1{j=z} - p_j
                    F[j] += w * shaped * ((1 if j == z else 0) - p[j]) / 2
    return F


def grad_J(p, r):
    J = sum(pi * ri for pi, ri in zip(p, r))
    return [pi * (ri - J) for pi, ri in zip(p, r)]


# Counterexample (K = 3): p = (eps, (1-eps)/10, 9(1-eps)/10); r = (1, 0, r3) with r3 chosen so grad J ~ (1, -4, 3)
eps = mp.e ** -80
p = [eps, (1 - eps) / 10, 9 * (1 - eps) / 10]
x = [1 / p[0], -4 / p[1], 3 / p[2]]
r = [(xi - x[1]) / (x[0] - x[1]) for xi in x]
g = grad_J(p, r)
assert abs(g[1] / g[0] + 4) < mp.mpf(10) ** -60 and abs(g[2] / g[0] - 3) < mp.mpf(10) ** -60
for alpha in (0, 1, 2):
    F = field(p, r, mp.mpf(alpha))
    ip = sum(f * gi for f, gi in zip(F, g)) / sum(gi * gi for gi in g)
    print(f"K=3, eps=e^-80, r3={mp.nstr(r[2], 6)}, alpha={alpha}: <F, grad J>/|grad J|^2 = {mp.nstr(ip, 12)}")
    if alpha == 0:
        assert abs(ip - 1) < mp.mpf(10) ** -50          # alpha = 0: the estimator is unbiased
    else:
        assert ip < 0                                   # descent direction: the conjecture is false
assert abs(sum(field(p, r, mp.mpf(1))[j] * g[j] for j in range(3)) / sum(gi * gi for gi in g) + mp.mpf('0.759754')) < 1e-6

# What survives: K = 2 is an ascent direction for every alpha >= 0 (q = X(p)|v|^2 >= ln 2 |v|^2)
import random
random.seed(0)
worst = mp.inf
for _ in range(200):
    p1 = mp.mpf(random.uniform(1e-6, 1 - 1e-6)); pp = [p1, 1 - p1]
    rr = [mp.mpf(random.random()), mp.mpf(random.random())]
    g2 = grad_J(pp, rr)
    if sum(gi * gi for gi in g2) < mp.mpf(10) ** -30:
        continue
    for alpha in (mp.mpf('0.5'), mp.mpf(5), mp.mpf(50)):
        F = field(pp, rr, alpha)
        worst = min(worst, (sum(f * gi for f, gi in zip(F, g2)) / sum(gi * gi for gi in g2) - 1) / alpha)
print("K=2: min over 600 random instances of (<F,grad J>/|grad J|^2 - 1)/alpha =", mp.nstr(worst, 8), ">= ln 2 =", mp.nstr(mp.log(2), 8))
assert worst >= mp.log(2) - mp.mpf(10) ** -40
print("KILL CONFIRMED")
```
