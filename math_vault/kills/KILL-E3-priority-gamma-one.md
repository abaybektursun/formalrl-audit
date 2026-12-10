# KILL-E3 (priority): the replay priority |A|^gamma e^(-lambda k) with gamma = 1 is not MSE-optimal, and fresher is not always better

*Status:* written by the coord-3 adversarial counterexample hunter `cx3` (wave 3), 2026-12-03.
The reproduction script below exits 0 in about 0.1 s. Source: `scratch/coord-3/wave3/cx/kill_scripts/kill_e3_priority.py`.

## False statement
"The priority weight `|A|^gamma e^(-lambda k)` with `gamma = 1` is MSE-optimal", for replay selection. Also its implicit
companion: "fresher entries are always better (`lambda >= 0`, optimal at `lambda = +inf`)". PART_E3 F3 proves that companion
only under a dominance hypothesis. F7 reports `SNR(k) <= 1.01 SNR(0)` numerically on four instances.

## Counterexamples
**(a) Importance-corrected priority sampling (unbiased for every `gamma`).** Draw `tau ~ q`, `q ~ p |A|^gamma`, and use
`X = x(tau) p(tau)/q(tau)` with `x = A S`. Then `TrCov(X) = sum p^2 |x|^2/q - |mu|^2`, and Cauchy–Schwarz gives the minimiser
`q* ~ p |A| |S|`, so `gamma = 1` is optimal **iff** `|S|` is constant on `{A != 0}`. Under length endogeneity it is not.
In the THM-E1 root-stop world `|S|^2` is deterministic given `R`. Values are exact, and the two-class formula is re-verified
against the explicit tabular model to 1e-12:

| world (constant baseline `b = p`) | `gamma = 0` | `gamma = 1` | `gamma = 2` | `gamma*` | optimum `q* ~ p|A||S|` |
|---|---|---|---|---|---|
| type A, `p = 9/10`, `f = 1` | 0.207900 | **0.032076** | 0.013500 | 2.18 | 0.013232 |
| type A, `p = 1/10`, `f = 20` (long failures) | 0.270900 | **0.339876** | 1.660500 | 0.36 | 0.244743 |

`gamma = 1` is beaten by `gamma = 2` by 2.4x in the first world and by `gamma = 0` in the second.

**(b) No importance correction (PER-style).** The priority changes the mean: `E X = E_p[|A|^gamma x]/E_p[|A|^gamma]`. In the first
world, `MSE(gamma = 0) = 0.2079` against `MSE(gamma = 1) = 1.0011`.

**(c) Staleness: stale entries can be strictly better.** Take an exact 3-action bandit with `pi = (0.85, 0.05, 0.10)`,
successes `{a1, a2}`, `theta_old = theta - 0.5 k u` and `u = grad J/|grad J|`. Use success-cache replay with the scaled exact-IS
weight `omega = J_old rho` (PART_E3 T1.4; direction exact, `E X = grad J` asserted).
- The candidate SNR is **1.228 / 1.462 / 1.862** times `SNR(0)` at `k = 1 / 2 / 4`.
- `Phi = (E U.u)^2/E|U|^2` of the full replay-augmented estimator (`G = 2`) **increases monotonically** in `k in {0,1,2,4}` at injection
  scales `a = 1, 2, 4`.

So on this instance freshest-first is the worst choice, and the F3 hypothesis "variance increases with staleness" fails. The
effect on `Phi` is small here (`P0^G` is small). On harder contexts (`J ~ 0.1–0.3`) `Phi` peaks at `k = 0` or `k = 1`.

## Mechanism
The MSE-optimal proposal is proportional to `p |x| = p |A| |S|`, so the score norm matters as much as the advantage. With
endogenous lengths, `|S|^2` is roughly proportional to length and correlates with `R`, and hence with `|A|`. The optimal exponent is
`gamma* = 1 + log(W_1/W_0)/(2 log(|A_1|/|A_0|))`. That is above 1 when large-`|A|` items carry large energy and below 1 otherwise.
For staleness: gradient ascent sharpens `nu_theta = p_theta(.|R>0)` toward the frequent success `a1`, while `q* ~ nu |S|` wants
mass on the rare success `a2`, which has a large score. An older, less sharp policy is therefore a better proposal.

## What survives
* PART_E3 F4: for **binary success caches** the injected advantage is recomputed as the constant `G/n`. The stored `|A|` is then
  independent of the trajectory given its age, so `gamma` only selects ages: `gamma = 1` is not optimal there either.
* PART_E3 F2 (convexity, a hard rule is optimal) and F3 **under its stated hypothesis**. F5 (graded rewards: `|A|^gamma` without
  correction is a power-transformed objective) agrees with (b).
* The correct priority for IS-corrected selection is `|A| |S|`. `|S|^2` is the forward energy
  `W = sum_t (1 - 2 pi_t + |pi_t|^2)` (E1 S.6), so `|A| sqrt(W)` is computable without a backward pass.

## Reproduction (self-contained; exit 0)
```python
"""KILL-E3 (priority): the replay priority |A|^gamma e^(-lambda k) with gamma = 1 is NOT MSE-optimal (and lambda >= 0,
i.e. 'fresher is better', is not optimal either).

(a) Importance-corrected priority sampling (unbiased for every gamma): draw tau from q(tau) ~ p(tau) |A(tau)|^gamma and use
    X = x(tau) p(tau)/q(tau), x = A S (the per-sample policy-gradient term).  TrCov(X) = sum_tau p^2 |x|^2 / q - |mu|^2 is
    minimised by q* ~ p |A| |S| (Cauchy-Schwarz), so gamma = 1 is optimal iff |S| is constant where A != 0.  Exact instances
    in the THM-E1 root-stop world (score energy W = |S|^2 deterministic given R, so the formula is a two-class sum):
    gamma = 2 beats gamma = 1 by 2.4x; in a long-failure world gamma = 0 beats gamma = 1.
(b) Without importance correction (PER-style) the priority changes the mean; gamma = 1 has larger MSE than gamma = 0.
(c) Staleness: success-cache replay with the scaled exact-IS weight (PART_E3 T1.4) on an exact 3-action softmax bandit
    whose policy has been sharpened by gradient ascent: the candidate SNR and the batch Phi INCREASE with staleness k, so
    freshest-first (lambda = +inf) is the worst choice there; the F3 dominance hypothesis fails.
"""
import itertools, math
from fractions import Fraction as F
import numpy as np

def classes_typeA(p, f, b):
    """[(probability, |A|, W)] of the root-stop type-A world (success: L = 1; failure: L = 1 + 2f), constant baseline b."""
    p, f, b = F(p), F(f), F(b)
    e1, e0 = F(3, 2) * (1 - p) ** 2, F(1, 2) + F(3, 2) * p * p + f
    return [(p, abs(1 - b), e1), (1 - p, abs(b), e0)], F(3, 2) * p * p * (1 - p) ** 2 * (1 if b == b else 0)

def mu2_typeA(p, f, b):
    # mu = E[(R - b) S] = E[R S] (E S = 0) = grad J; |grad J|^2 = 1.5 p^2 (1 - p)^2 in the root-stop world
    p = F(p); return F(3, 2) * p * p * (1 - p) ** 2

def trcov_is(cl, mu2, gamma):
    """Exact TrCov of the IS-corrected priority estimator, q ~ p |A|^gamma (integer gamma)."""
    Z = sum(P * A ** gamma for P, A, W in cl)
    return Z * sum(P * A ** (2 - gamma) * W for P, A, W in cl) - mu2

def trcov_opt(cl, mu2):
    return sum(float(P * A) * math.sqrt(W) for P, A, W in cl) ** 2 - float(mu2)

def gamma_opt(cl):
    (P1, A1, W1), (P2, A2, W2) = cl          # q1/q2 = (P1/P2)(A1/A2)^gamma must equal (P1 A1 sqrt W1)/(P2 A2 sqrt W2)
    return 1 + 0.5 * math.log(W1 / W2) / math.log(A1 / A2)

print("(a) importance-corrected priority sampling, TrCov(gamma) (exact):")
for name, (p, f, b) in (("type A, p=9/10, f=1, b=p", (F(9, 10), 1, F(9, 10))), ("type A, p=1/10, f=20, b=p", (F(1, 10), 20, F(1, 10)))):
    cl, _ = classes_typeA(p, f, b); mu2 = mu2_typeA(p, f, b)
    v = {g: trcov_is(cl, mu2, g) for g in (0, 1, 2)}
    vo, go = trcov_opt(cl, mu2), gamma_opt(cl)
    print("    %-28s gamma=0: %.6f  gamma=1: %.6f  gamma=2: %.6f  | gamma* = %.3f, q* ~ p|A||S|: %.6f"
          % (name, v[0], v[1], v[2], go, vo))
    assert min(v[0], v[2]) < v[1] and vo < float(v[1]) and abs(go - 1) > 0.5
cl, _ = classes_typeA(F(9, 10), 1, F(9, 10)); mu2 = mu2_typeA(F(9, 10), 1, F(9, 10))
assert trcov_is(cl, mu2, 1) > F(23, 10) * trcov_is(cl, mu2, 2)
cl, _ = classes_typeA(F(1, 10), 20, F(1, 10)); mu2 = mu2_typeA(F(1, 10), 20, F(1, 10))
assert trcov_is(cl, mu2, 0) < trcov_is(cl, mu2, 1)

# (b) no importance correction: X = x(tau), tau ~ q.  E X = sum q x = E_p[|A|^gamma x]/E_p[|A|^gamma].  In the two-class
#     world E[x | class] = (R - b) E[S | class] with E[S | success] = mu/p, E[S | failure] = -mu/(1-p) (E S = 0, mu = E[R S]).
def mse_noIS(p, f, b, gamma):
    p, b = F(p), F(b)
    e1, e0 = F(3, 2) * (1 - p) ** 2, F(1, 2) + F(3, 2) * p * p + f
    mu2 = mu2_typeA(p, f, b)
    w1, w0 = p * abs(1 - b) ** gamma, (1 - p) * abs(b) ** gamma
    q1, q0 = w1 / (w1 + w0), w0 / (w1 + w0)
    m = q1 * (1 - b) / p + q0 * b / (1 - p)                    # E X = m mu: success (1-b) mu/p, failure (-b)(-mu/(1-p))
    second = q1 * (1 - b) ** 2 * e1 + q0 * b * b * e0          # E|X|^2 = sum_class q (R - b)^2 W
    return second - 2 * m * mu2 + mu2                          # E|X - mu|^2

def bruteforce_check(p=F(9, 10), b=F(9, 10)):
    """Both formulas against the explicit root-stop tabular model (2 tokens + STOP at the root only, L_max = 3, f = 1)."""
    s = float(p)
    hist = [()] + [(x,) for x in (0, 1)] + [(x, y) for x in (0, 1) for y in (0, 1)]
    hidx = {h: i for i, h in enumerate(hist)}
    P = np.array([[(1 - s) / 2, (1 - s) / 2, s]] + [[0.5, 0.5, 0.0]] * 6)
    trajs = [[((), 2)]] + [[((), x), ((x,), y), ((x, y), z)] for x in (0, 1) for y in (0, 1) for z in (0, 1)]
    prob = np.array([np.prod([P[hidx[h], z] for h, z in tr]) for tr in trajs])
    Sv = np.zeros((len(trajs), 21))
    for i, tr in enumerate(trajs):
        for h, z in tr:
            Sv[i, 3 * hidx[h]:3 * hidx[h] + 3] -= P[hidx[h]]; Sv[i, 3 * hidx[h] + z] += 1
    R = np.array([1.0] + [0.0] * 8); x = (R - float(b))[:, None] * Sv; mu = prob @ x
    for gamma in (0, 1, 2):
        q = prob * np.abs(R - float(b)) ** gamma; q /= q.sum()
        tr_is = np.sum(prob ** 2 * np.sum(x * x, 1) / q) - mu @ mu
        mse_no = np.sum(q * np.sum((x - mu) ** 2, 1))
        cl, _ = classes_typeA(p, 1, b)
        assert abs(tr_is - float(trcov_is(cl, mu2_typeA(p, 1, b), gamma))) < 1e-12
        assert abs(mse_no - float(mse_noIS(p, 1, b, gamma))) < 1e-12
    return True

assert bruteforce_check()
print("    (two-class formulas of (a) and (b) re-verified against the explicit tabular root-stop model to 1e-12)")
m0, m1 = mse_noIS(F(9, 10), 1, F(9, 10), 0), mse_noIS(F(9, 10), 1, F(9, 10), 1)
assert m1 > m0
print("(b) no IS correction, type A p=9/10, f=1, b=p: MSE(gamma=0) = %.6f < MSE(gamma=1) = %.6f" % (m0, m1))

# (c) staleness: exact 3-action bandit, successes {a1, a2}, failure a3, theta_old = theta - 0.5 k u, u = grad J/|grad J|
def softmax(t):
    e = np.exp(t - t.max()); return e / e.sum()

def candidate_and_phi(theta, R, G, k, a=1.0, step=0.5):
    pi = softmax(theta); K = len(pi); S = np.eye(K) - pi[None, :]
    g = (pi * R) @ S; u = g / np.linalg.norm(g)
    po = softmax(theta - step * k * u); C = R > 0
    nu = po * C / (po * C).sum()                              # success-cache law nu_old = p_old(. | R > 0)
    # scaled exact-IS weight omega = J_old rho = p_theta/nu_old on C (T1.4): E_c[omega S] = grad J exactly
    EX = sum(nu[c] * (pi[c] / nu[c]) * S[c] for c in range(K) if C[c])
    EX2 = sum(nu[c] * (pi[c] / nu[c]) ** 2 * (S[c] @ S[c]) for c in range(K) if C[c])
    assert np.abs(EX - g).max() < 1e-15
    snr = (EX @ u) ** 2 / EX2
    # full estimator: LOO on D^c; on D = {all G fresh fail}: U_D = a omega A' S' - beta s(a3), A' = G/n, beta = 1/n (m = 1, n = G)
    E1 = np.zeros(K); E2 = 0.0
    for tup in itertools.product(range(K), repeat=G):
        w = np.prod(pi[list(tup)]); Rg = R[list(tup)]
        A = Rg - (Rg.sum() - Rg) / (G - 1)
        gh = (A[:, None] * S[list(tup)]).sum(0) / G
        E1 += w * gh; E2 += w * gh @ gh
    PD = pi[~C].sum() ** G; s3 = S[~C][0]; n = G
    EUD = sum(nu[c] * (a * (pi[c] / nu[c]) * (G / n) * S[c] - s3 / n) for c in range(K) if C[c])
    EUD2 = sum(nu[c] * np.sum((a * (pi[c] / nu[c]) * (G / n) * S[c] - s3 / n) ** 2) for c in range(K) if C[c])
    EU, EU2 = E1 + PD * EUD, E2 + PD * EUD2
    return snr, (EU @ u) ** 2 / EU2

theta = np.log([0.85, 0.05, 0.10]); R = np.array([1.0, 1.0, 0.0])
ks = (0, 1, 2, 4)
snr = [candidate_and_phi(theta, R, 4, k)[0] for k in ks]
print("(c) pi=(0.85,0.05,0.10), successes {a1,a2}: candidate SNR(k)/SNR(0) for k=0,1,2,4:", [round(s / snr[0], 3) for s in snr])
assert all(snr[i + 1] > snr[i] for i in range(len(ks) - 1)) and snr[-1] > 1.8 * snr[0]
for a in (1.0, 2.0, 4.0):
    phis = [candidate_and_phi(theta, R, 2, k, a)[1] for k in ks]
    assert all(phis[i + 1] > phis[i] for i in range(len(ks) - 1))
    print("    G=2, injection scale a=%.0f: Phi(k) for k=0,1,2,4 = %s (increasing: stale entries are strictly better)"
          % (a, [round(x, 5) for x in phis]))
print("KILL-E3-priority reproduced: all assertions hold.")
```
