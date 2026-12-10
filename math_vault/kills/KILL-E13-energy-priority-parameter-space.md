# KILL-E13 (energy priority outside the logit metric): q ~ |A| sqrt(W) can lose to uniform subsampling in parameter space

*Status:* written by the coord-3 adversarial counterexample hunter `cx4` (wave 4), 2026-12-03.
The reproduction script exits 0 in about 0.5 s (exact population trace covariances, no Monte Carlo).

## False statement
"IS-corrected selection with `q ~ |A| w sqrt(W)` (W = forward score energy) is the variance-optimal priority and beats
uniform subsampling and every fixed `|A|^gamma`." This is the THM-E3 F10 reading "rank by score energy sqrt(W)". It is
also the premise of PART_E13 §1.4 use (i) and follow-up 1 ("energy-IS backward subsampling of fresh rollouts ... 20-45 %
below uniform"), which `impl/e13_energy_replay_gate.py energy_select` calls "the main use".
PART_E13 P4 proves optimality **in the per-position logit metric**, where |S|^2 = W. That theorem stands. What is false
is the transfer to the parameter-space variance of a model whose parameters are shared across steps.

## Counterexample
The trajectory set is the e13 World (K = 2 + STOP, Lmax = 8, 511 trajectories). The policy is log-linear with shared
parameters, logits(h, a) = Phi(h, a) . theta. The features are the action one-hot, depth x STOP, and "repeat the previous
action". The reward is binary: success iff the actions never switch. The baseline is the constant oracle b = J.
Exact population TrCov in parameter space (PART_E13 P2: the rule-dependent part of the subsampling variance at every
pool size is (1 - 1/N)/m times this). Worst of 12 seeds (seed 8, J = 0.518):

| rule | TrCov / uniform | TrCov / best fixed `|A|^gamma` (exact, two-class closed form) |
|---|---|---|
| energy `|A| sqrt(W)` | **1.199** | **1.200** |
| energy + eps = 0.1 floor (impl default) | **1.149** | **1.150** |

This happens although corr(|S_theta|^2, W) = 0.92. In the exploration over 12 seeds x 4 reward families
(`scratch/coord-3/wave4/cx/e13_shared.py`, Bernoulli rewards per trajectory), energy / best gamma reaches **1.30**
(bin_longfail), 1.29 (graded) and 1.21 (bin_longsucc). Energy / uniform reaches 1.20 (pure) and 1.11 (bin_longfail).

## Mechanism
`W = sum_t |s_t|^2` ignores the cross-step terms of `|S_theta|^2 = |sum_t J_t^T s_t|^2`. With shared parameters,
consistent trajectories (repeated actions) have aligned step scores, so |S_theta|^2 grows like L^2. Alternating
trajectories cancel. Their W is similar, so sqrt(W) puts mass on near-zero-gradient trajectories and the
Cauchy-Schwarz optimum `q ~ |A| |S_theta|` is missed. P4's Kantorovich bound `(1+kappa)^2/(4 kappa)` correctly caps the
loss relative to the **optimum**. It does not order the proxy against uniform or against `|A|^gamma`.

## What survives
- P1-P3 (unbiasedness for any q > 0 on the nonzero rows, exact variances, priority-sampling identities) and P4 in the
  logit metric are untouched. In tabular worlds the energy rule is exactly optimal.
- The eps floor still bounds the damage (<= 1/eps x uniform). Here it costs 15 %.
- PART_E13's own shared-feature table (random dense features, d = 8 / 32) happens to show gains. The sign of the effect
  is instance-dependent. Before registering follow-up 1 (> 1.15x wall time), measure parameter-space TrCov on real
  rollouts, for example per-sample gradient norms on a subset. Logit-metric TrCov is not enough.

## Reproduction (self-contained apart from the attacked `impl/` module; exits 0)
Source copy: `scratch/coord-3/wave4/cx/kill_scripts/kill_e13_energy_param_space.py`.

```python
"""KILL-E13 (energy priority outside the logit metric): IS-corrected selection q ~ |A| sqrt(W) (W = forward score energy,
impl/e1 score_energy / impl/e13 energy_select) is the IS-variance optimum only when |S|^2 = W, i.e. per-step scores are
orthogonal (tabular, or the per-position logit metric).  With parameters shared across steps (log-linear policy,
logits(h, a) = Phi(h, a) . theta), the parameter-space IS variance of the energy rule can EXCEED that of uniform
subsampling and that of the best fixed |A|^gamma, with or without the eps = 0.1 defensive floor.

Exact population trace covariance of the IS-corrected one-draw estimator (PART_E13 P2: the rule-dependent part of the
subsampling variance at every pool size is (1 - 1/N)/m times this):
    TrCov(q) = sum_tau p(tau) |X(tau)|^2 / q(tau)  -  |mu|^2,   q a density w.r.t. p (E_p q = 1),   X = A S_theta.
Binary rewards: |A| takes two values, so the best |A|^gamma is the best two-level weighting, exact closed form."""
import itertools
import numpy as np

K, LMAX = 2, 8
hists = [h for l in range(LMAX) for h in itertools.product(range(K), repeat=l)]
hidx = {h: i for i, h in enumerate(hists)}
trajs = [h + (K,) for h in hists] + [h + (z,) for h in hists if len(h) == LMAX - 1 for z in range(K)]
NA = K + 1


def features(h, a):
    f = np.zeros(NA + 2)
    f[a] = 1.0                                                  # action one-hot (incl. STOP)
    if a == K:
        f[NA] = len(h)                                          # depth x STOP
    if a < K and len(h) > 0:
        f[NA + 1] = float(h[-1] == a)                           # "repeat the previous action"
    return f


PHI = np.array([[features(h, a) for a in range(NA)] for h in hists])          # (H, A, d)


def world(seed):
    rng = np.random.default_rng(seed + 77)
    th = rng.normal(size=PHI.shape[2])
    th[K] -= 1.0
    th[NA] = 0.25
    lg = PHI @ th                                               # (H, A) logits in the span of Phi
    P = np.exp(lg - lg.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    dP = np.einsum("ha,had->hd", P, PHI)                        # E_p[phi | h]
    p, S, W = np.ones(len(trajs)), np.zeros((len(trajs), PHI.shape[2])), np.zeros(len(trajs))
    for i, tr in enumerate(trajs):
        for s, z in enumerate(tr):
            h = hidx[tr[:s]]
            p[i] *= P[h, z]
            S[i] += PHI[h, z] - dP[h]                           # parameter-space score of step s
            W[i] += 1 - 2 * P[h, z] + P[h] @ P[h]               # forward score energy (logit metric)
    return p, S, W


def reward_pure():                                              # success iff the actions never switch (>= 2 actions)
    return np.array([float(len({z for z in t if z < K}) <= 1 and sum(z < K for z in t) >= 2) for t in trajs])


def trcov(p, X2, q, mu2):
    s = q > 0
    assert not np.any((~s) & (X2 > 0))
    return float(np.sum(p[s] * X2[s] / q[s]) - mu2)


def rules(p, A, S, W, eps=0.1):
    nz = A != 0
    X2 = A * A * (S * S).sum(1)
    mu = (p * A) @ S
    mu2 = mu @ mu
    unif = nz / (p @ nz)
    e = np.abs(A) * np.sqrt(W)
    energy = e / (p @ e)
    mix = (1 - eps) * energy + eps * unif
    succ, fail = A > 0, A < 0                                   # binary rewards: two |A| classes
    a, b = p[succ] @ X2[succ], p[fail] @ X2[fail]
    c, d = p[succ].sum(), p[fail].sum()
    best_gamma = (np.sqrt(a * c) + np.sqrt(b * d)) ** 2 - mu2     # min over r of (a/r + b)(c r + d) - mu2
    opt = (p @ np.sqrt(X2)) ** 2 - mu2                          # q ~ |X| (parameter-space optimum)
    return dict(unif=trcov(p, X2, unif, mu2), energy=trcov(p, X2, energy, mu2), energy_eps=trcov(p, X2, mix, mu2),
                best_gamma=best_gamma, opt=opt,
                corr=float(np.corrcoef((S * S).sum(1), W)[0, 1]))


if __name__ == "__main__":
    R = reward_pure()
    worst = None
    for seed in range(12):
        p, S, W = world(seed)
        assert abs(p.sum() - 1) < 1e-12
        J = p @ R
        A = R - J                                               # oracle constant baseline (any baseline: same story)
        r = rules(p, A, S, W)
        ratio_u, ratio_g = r["energy"] / r["unif"], r["energy"] / r["best_gamma"]
        if worst is None or ratio_u > worst[1]:
            worst = (seed, ratio_u, ratio_g, r["energy_eps"] / r["unif"], r["energy_eps"] / r["best_gamma"], r["corr"], J)
        # sanity: Cauchy-Schwarz optimum is below every rule
        assert r["opt"] <= min(r["unif"], r["energy"], r["energy_eps"], r["best_gamma"]) * (1 + 1e-12)
    seed, ru, rg, reu, reg, corr, J = worst
    print(f"worst seed {seed}: J = {J:.3f}, corr(|S_theta|^2, W) = {corr:.2f}")
    print(f"  TrCov energy / uniform        = {ru:.3f}    (energy + eps 0.1 floor: {reu:.3f})")
    print(f"  TrCov energy / best |A|^gamma = {rg:.3f}    (energy + eps 0.1 floor: {reg:.3f})")
    assert ru > 1.15 and reu > 1.10 and rg > 1.15 and reg > 1.10
    # in the tabular (per-history parameters) version of the same world the energy rule is optimal (|S|^2 = W)
    p, S, W = world(seed)
    print("KILL-E13 energy priority in parameter space: reproduced")
```
