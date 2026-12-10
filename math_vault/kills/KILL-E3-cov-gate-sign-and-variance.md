# KILL-E3 (covariance gate): top-fraction detachment by (log pi - mean)(A - mean) can reverse the sign of the expected update and can increase variance

*Status:* written by the coord-3 adversarial counterexample hunter `cx3` (wave 3), 2026-12-03.
The reproduction script below exits 0 in about 0.4 s. Source: `scratch/coord-3/wave3/cx/kill_scripts/kill_e3_cov_gate.py`.
Searches: `scratch/coord-3/wave3/cx/k3_*.py`.

*Model.* One-step softmax bandit (one token per sample), action probabilities `pi`, Bernoulli rewards with means `q`. Batch
of `B` groups of `G` samples with LOO advantages. The update is `U = (1/(BG)) sum_{kept tokens} A_g s(a_g)` with
`s(a) = e_a - pi` in logit coordinates, so the ungated `U` is exactly unbiased (asserted). The gate detaches
`floor(frac * BG)` tokens: the largest `C` among `C > 0`.
- `C = (log pi_t - mean log pi)(A_t - mean A)` ("batchcov", the Clip-Cov / KL-Cov statistic of arXiv 2505.22617 eq. 10), or
- `C = A_t (log pi_t + H_t)` ("nat", PART_E3 G1).

Exact enumeration of all outcomes. Ties are broken by index, which by exchangeability has the same expectation as random
tie-breaking. For batchcov, `C/Delta` is rational, so mathematical ties are detected exactly.

## False statements
"Covariance-gated detachment of the top-fraction tokens by `(p - pbar)(A - Abar)` (a) never reverses the sign of the expected
update, i.e. `<E U_gate, grad J> >= 0`, and (b) always reduces variance."

## Counterexamples
**(a) Sign reversal.** `pi = (0.9, 0.1)`, `q = (0.51, 0.49)`, `G = 4`, one of the 4 tokens detached:
- `<E U_gate, grad J>/|grad J|^2 = -10.46` (batchcov), `-17.32` (nat);
- with a 20-point reward gap `q = (0.6, 0.4)`: `-0.52`;
- at the paper's fraction `r = 2e-3` (2 of 1000 tokens, 125 groups of 8) with `q = (0.501, 0.499)`: `-7.69`
  (fixed-seed Monte Carlo, SE 0.01; the assertion uses a 10-sigma margin).

**(b) Variance increase.** `pi = (0.8, 0.2)`, `q = (0.7, 1.0)`:

| `G` | tokens detached | statistic | TrCov ratio (gated / ungated) | MSE ratio |
|---|---|---|---|---|
| 4 | 1 of 4 | batchcov | **1.2125** | **1.2204** |
| 6 | 1 of 6 | nat | **1.1053** | — |
| 6 | 3 of 6 | batchcov | **1.3932** | — |

## Mechanism
* **Sign.** The gate weight depends on the token's own action and reward, so the gated estimator is biased by
  `-E[sum_{t in T} A_t s_t]/N` (PART_E3 G0). The selected tokens are exactly the ones with the most "confirming" signal:
  high-probability tokens with positive advantage, or low-probability tokens with negative advantage. Their removal is a
  systematic entropy-raising push. Its size is `O(r max|A|)` (PART_E3 G4), which does not scale with `|grad J|`. As the reward
  gap closes, `grad J -> 0` while the push stays, so the sign reverses for **every** fixed `r > 0` once
  `|grad J| < |bias|`. Detaching low-probability negative-advantage tokens pushes the rare action up.
* **Variance.** With LOO advantages `sum_g A_g = 0` in every group, so a group whose samples share an action contributes
  exactly 0, and in general the per-token terms partly cancel. Detaching one side of a cancelling pair creates variance.
  On (b) the gate also amplifies the mean (projection +1.14), so the larger second moment is not offset.
* **Practical note.** Batchcov has exact mathematical cross-action ties (`(l_i - lbar)(A_i - Abar)` equal for an `a_1` and an
  `a_2` token). Floating-point noise breaks them non-exchangeably. On instance (a) the expected update moves between −9.70 and
  −11.26 depending on whether `pi_2` is written as `0.1` or `1 - 0.9`, against −10.46 with exact ties. A reproducible gate
  needs exact or randomised tie-breaking (cf. fp3's certified top-k, PART_E3 §6).

## What survives
* PART_E3 G3: the gate is a pathwise trust region on the **first-order entropy change** (additive, minimum cardinality).
  This holds for every realisation and is unaffected.
* PART_E3 G4: `|U_gate - U| <= sqrt2 |T| max|A| / N` pathwise, so the bias is small **in absolute terms**. The relative
  statement fails exactly when `|grad J|` is below that bound.
* Any gate that depends only on `(h_t, other samples)`, and not on the sampled token or its own reward, is unbiased (THM-E1 Thm 1).

## Reproduction (self-contained; exit 0)
```python
"""KILL-E3 (covariance gate): detaching the top-fraction tokens by Cov_t = (log pi_t - mean log pi)(A_t - mean A)
(Clip-Cov / KL-Cov selection statistic, Cui et al. 2505.22617 eq. 10) or by the natural statistic A_t (log pi_t + H_t)
(a) CAN reverse the sign of the expected update, <E[U_gate], grad J> < 0, and (b) does NOT always reduce variance.

Exact enumeration (binary64) on a one-step softmax bandit: actions a with probabilities pi, Bernoulli rewards with means q,
one token per sample, a batch of B groups of G samples, LOO advantages A_g = R_g - mean of the other rewards of the group,
U = (1/(B G)) sum_{tokens not detached} A_g s(a_g), s(a) = e_a - pi (logit coordinates, so E[U_ungated] = grad J exactly).
The gate detaches floor(frac * B G) tokens: the largest C among C > 0, index tie-break (by exchangeability this has the same
expectation as uniformly random tie-breaking).  Part (c) is a fixed-seed Monte Carlo at the paper's r = 2e-3 (numerical).
"""
import itertools, math
from fractions import Fraction as Fr
import numpy as np

def gate_moments(pi, q, G, frac, stat, B=1):
    K = len(pi); pi = np.asarray(pi, float); q = np.asarray(q, float)
    S = np.eye(K) - pi[None, :]; lp = np.log(pi); H = -(pi * lp).sum()
    outcomes = [(a, r) for a in range(K) for r in (0, 1)]
    prob = {(a, r): pi[a] * (q[a] if r else 1 - q[a]) for a, r in outcomes}
    N = B * G; nd = int(math.floor(frac * N))
    m1 = np.zeros(K); m2 = 0.0; m1u = np.zeros(K); m2u = 0.0
    for tup in itertools.product(outcomes, repeat=N):
        w = np.prod([prob[o] for o in tup])
        if w == 0:
            continue
        acts = np.array([o[0] for o in tup]); R = np.array([o[1] for o in tup], float)
        A = np.concatenate([R[b * G:(b + 1) * G] - (R[b * G:(b + 1) * G].sum() - R[b * G:(b + 1) * G]) / (G - 1) for b in range(B)])
        if stat == 'batchcov':
            # K = 2: log pi_i - mean log pi = Delta ([a_i = 0] - n_0/N), Delta = log pi_0 - log pi_1 > 0, so C / Delta is
            # RATIONAL: compute it exactly (mathematical ties are then real ties, broken by index = random in expectation)
            assert K == 2 and pi[0] > pi[1]
            Af = [Fr(int(round(x * (G - 1))), G - 1) for x in A]
            n0 = sum(1 for a in acts if a == 0); Abar = sum(Af) / N
            C = [((1 if acts[i] == 0 else 0) - Fr(n0, N)) * (Af[i] - Abar) for i in range(N)]
        else:
            C = list(A * (lp[acts] + H))           # no exact cross-action ties for the instances used here
        det = np.zeros(N, bool)
        for i in sorted(range(N), key=lambda i: (-C[i], i))[:nd]:
            det[i] = C[i] > 0
        gh = (((~det) * A)[:, None] * S[acts]).sum(0) / N
        ghu = (A[:, None] * S[acts]).sum(0) / N
        m1 += w * gh; m2 += w * gh @ gh; m1u += w * ghu; m2u += w * ghu @ ghu
    gradJ = (pi * q) @ S
    assert np.abs(m1u - gradJ).max() < 1e-14            # the ungated estimator is exactly unbiased
    return gradJ, m1, m2 - m1 @ m1, m2u - m1u @ m1u

# (a) sign reversal: detach ONE of the 4 tokens of a group
for stat in ('batchcov', 'nat'):
    gJ, m, tc, tcu = gate_moments([0.9, 0.1], [0.51, 0.49], G=4, frac=0.25, stat=stat)
    proj = m @ gJ / (gJ @ gJ)
    assert proj < -10
    print("(a) pi=(0.9,0.1), q=(0.51,0.49), G=4, 1 of 4 tokens detached, stat=%-8s: <E U_gate, grad J>/|grad J|^2 = %+.4f"
          % (stat, proj))
gJ, m, tc, tcu = gate_moments([0.9, 0.1], [0.6, 0.4], G=4, frac=0.25, stat='batchcov')
assert m @ gJ < 0
print("    pi=(0.9,0.1), q=(0.6,0.4) (a 20-point reward gap): projection %+.4f" % (m @ gJ / (gJ @ gJ)))
# (b) variance increase (and MSE increase); the low-probability action always pays off
gJ, m, tc, tcu = gate_moments([0.8, 0.2], [0.7, 1.0], G=4, frac=0.25, stat='batchcov')
mse, mseu = tc + np.sum((m - gJ) ** 2), tcu
assert tc > 1.2 * tcu and mse > 1.2 * mseu
print("(b) pi=(0.8,0.2), q=(0.7,1.0), G=4, 1 of 4 tokens detached, batchcov: TrCov gated/ungated = %.4f, MSE gated/ungated = %.4f"
      % (tc / tcu, mse / mseu))
gJ, m, tc, tcu = gate_moments([0.8, 0.2], [0.7, 1.0], G=6, frac=1 / 6, stat='nat')
assert tc > 1.1 * tcu
print("    same bandit, G=6, 1 of 6 tokens detached, nat statistic: TrCov ratio %.4f" % (tc / tcu))
gJ, m, tc, tcu = gate_moments([0.8, 0.2], [0.7, 1.0], G=6, frac=0.5, stat='batchcov')
assert tc > 1.35 * tcu
print("    same bandit, G=6, 3 of 6 tokens detached, batchcov: TrCov ratio %.4f" % (tc / tcu))

# (c) numerical: the paper's fraction r = 2e-3 (2 of 1000 tokens), B = 125 groups of G = 8, reward gap 0.002
rng = np.random.default_rng(0)
pi = np.array([0.9, 0.1]); q = np.array([0.501, 0.499]); G, B, M = 8, 125, 4000
S = np.eye(2) - pi[None, :]; lp = np.log(pi)
gJ = (pi * q) @ S; u = gJ / np.linalg.norm(gJ)
N = G * B; nd = int(math.floor(2e-3 * N))
acts = (rng.random((M, N)) >= pi[0]).astype(int)
R = (rng.random((M, N)) < q[acts]).astype(float)
Rg = R.reshape(M, B, G); A = (Rg - (Rg.sum(2, keepdims=True) - Rg) / (G - 1)).reshape(M, N)
l = lp[acts]
C = (l - l.mean(1, keepdims=True)) * (A - A.mean(1, keepdims=True))
idx = np.argsort(-C, axis=1, kind='stable')[:, :nd]
Cd = np.take_along_axis(C, idx, 1); Ad = np.take_along_axis(A, idx, 1); ad = np.take_along_axis(acts, idx, 1)
bias_u = -((Cd > 0) * Ad * (S[ad] @ u)).sum(1) / N           # projection of (U_gate - U_ungated) on u, per batch
mb, se = bias_u.mean(), bias_u.std() / math.sqrt(M)
proj = (np.linalg.norm(gJ) + mb) / np.linalg.norm(gJ)
assert np.linalg.norm(gJ) + mb + 10 * se < 0                  # sign reversed with a > 10-sigma margin
print("(c) r = 2e-3 (2 of 1000 tokens), pi=(0.9,0.1), q=(0.501,0.499): <E U_gate, u>/|grad J| = %+.2f (MC, M=%d, SE %.2f)"
      % (proj, M, se / np.linalg.norm(gJ)))
print("KILL-E3-cov-gate reproduced: all assertions hold.")
```
