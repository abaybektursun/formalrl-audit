# KILL-E5 (K1): context-level cross-fitted shrinkage baselines can lose to constant LOO by an unbounded factor, at any batch size

*Status:* kill, registered by coordinator `math-swarm-3-stochastic-dynamical` (problem E5; THM-E5 Prop E5.11, found by
`e5-theorist`). *Reproduction:* self-contained script below (exact enumeration plus a closed form checked by enumeration,
about 3 s, exit 0, asserts the kill).

## False statement
"A cross-fitted shrinkage baseline `b_{q,g} = a_q + c_q LOO_{q,g}` whose coefficients `(a_q, c_q)` are computed only from the
*other* contexts never loses (materially) to constant leave-one-out once the batch is large." This was the safety claim behind
EWS v1 (rule active for `B >= 64`), and it is implicit in the Zeng et al. plug-in (arXiv 2511.03710) and in James–Stein-type
cross-context baselines.

## Counterexample (exact)
63 ordinary contexts, `G = 4`. Step 1 picks one of two tokens uniformly: token 0 succeeds at once (`L = 1`); token 1 takes two
more uniform steps and fails (`L = 3`). So failures are three times longer and the score energy is `W = |S|^2 = L/2` pathwise.
Add one always-failing context of length `L` (energy `eps = L/2`).

* The always-failing context has LOO risk **exactly 0**: every `R = 0`, so `LOO = 0` and the update is 0.
* Under any rule with `a_q != 0` its update is `-(a_q/G) sum_g S_g`, with `G E|ghat|^2 = a_q^2 eps`. The script checks this
  closed form by exact enumeration.
* `(a_q, c_q)` depends only on the other 63 contexts, so it does not change as `L` grows.

With one fixed realisation of the other contexts:

| rule | `a_q` | lower bound on rule risk / LOO risk at `L = 512` | `L = 2048` | `L = 8192` |
|---|---|---|---|---|
| Zeng et al. plug-in (eqs. 10, 13–16) | 0.198 | 0.64 | **2.55** | **10.2** |
| EWS v1 (THM-E5 §1, CI guard on) | 0.214 | 0.74 | **2.98** | **11.9** |

The lower bound is the outlier's excess alone, divided by the exact LOO risk of the whole batch (15.75); every per-context risk
is non-negative. With Rao–Blackwellisation over the other contexts' data, THM-E5 reports the full ratios: v1 1.64x / 2.12x
and Zeng 3.9x / 5.0x at `L = 2048`, for `G = 4` / `8`.

## Mechanism and why no cross-context guard can fix it
For constant reward `r`, `r_q(a, c) = eps_q (a + c r - r)^2` while `r_q(LOO) = 0`. The law of `(a_q, c_q)` is fixed by the other
contexts and does not depend on `eps_q`, so the excess is linear in `eps_q` and unbounded (THM-E5 Prop E5.11). Three guards
computed from the other contexts were tried, and none can see context `q`:
* a confidence-interval guard;
* a Kish effective-n guard (1.21x);
* leave-two-out cross-validation (1.17x).

## What survives
**EWS v2:** shrinkage is switched off for sample `g` when the mean energy of context `q`'s *other* samples exceeds 4x the other
contexts' mean per-sample energy. This uses `q`'s own other samples, which keeps exact unbiasedness by THM-E1 Cor 1.3, and it
returns plain LOO on the outlier, with excess exactly 0 here. Its per-context excess is bounded and vanishes as the outlier's
energy grows (THM-E5 Prop E5.12). The aggregate no-regression of v2 for `B >= 32` is numerical only (THM-E5 GAP-E5-1).

## Reproduction (self-contained; source copy `scratch/coord-3/kills-lead/kill_e5_context_level.py`)
```python
# KILL: "a cross-fitted shrinkage baseline whose coefficients for context q come only from the OTHER contexts
#        (Zeng et al. plug-in, James-Stein, EWS v1) never loses much to constant LOO once the batch is large (B >= 64)".
# Exact mechanism (THM-E5 Prop E5.11): a context q with constant reward R = 0 has LOO risk exactly 0, while a baseline
# a_q + c_q LOO_g = a_q (LOO = 0 there) adds exactly eps_q a_q^2 / G to the gradient MSE, eps_q = E|S|^2 its score energy.
# (a_q, c_q) is a function of the other contexts only, so no guard computed from them can see eps_q.  v2's per-sample
# fallback (lam_{q,g} = 0 when q's OTHER samples carry > 4x the other contexts' mean energy) uses q's own other samples.
import itertools
import numpy as np

G, B_OTHER = 4, 63
# Ordinary context (type A, consistent model): step 1 picks one of 2 tokens uniformly; token 0 = success, stop (L = 1);
# token 1 = two more uniform 2-token steps, then failure (L = 3).  Position-indexed logits: S in R^6, |S|^2 = L/2
# pathwise, so W = 1/2 for successes and 3/2 for failures (failures 3x longer, energy proportional to length).
OUT = [(1.0, 0.5, np.array([0.5, -0.5, 0, 0, 0, 0]))]                       # (R, prob, S) of the success path
for z2, z3 in itertools.product((0, 1), repeat=2):
    st = lambda z: [0.5, -0.5] if z == 0 else [-0.5, 0.5]
    OUT.append((0.0, 0.125, np.array([-0.5, 0.5] + st(z2) + st(z3))))
rng = np.random.default_rng(1)
idx_o = rng.choice(len(OUT), size=(B_OTHER, G), p=[o[1] for o in OUT])   # one fixed realisation of the other contexts
R_o = np.array([[OUT[i][0] for i in row] for row in idx_o])
W_o = np.array([[float(OUT[i][2] @ OUT[i][2]) for i in row] for row in idx_o])


def zeng_plugin(R_o):
    """Zeng et al. eqs (10), (13)-(16): b = (1 - lam) LOO + lam * mean of the other contexts' means."""
    n = R_o.shape[0] + 1
    ph = R_o.mean(1)
    v, s = np.mean(ph * (1 - ph)) / (G - 1), np.mean((ph - ph.mean()) ** 2)
    lam = (n - 1) / n * v / (v + s)
    return lam * ph.mean(), 1 - lam                                   # (a_q, c_q)


def ews_v1(R_o, W_o, z=1.645):
    """THM-E5 section 1 (EWS v1): t = pooled energy-weighted mean, lam = clipped W-weighted LS slope, CI guard."""
    loo = (R_o.sum(1, keepdims=True) - R_o) / (G - 1)
    t = (W_o * R_o).sum() / W_o.sum()
    X = (W_o * (R_o - loo) * (t - loo)).sum(1)                        # per-context estimating-equation terms
    Q = (W_o * (t - loo) ** 2).sum()
    n = len(X)
    lam = float(np.clip(X.sum() / Q, 0, 1)) if X.sum() > z * np.sqrt(n * X.var(ddof=1)) else 0.0
    return lam * t, 1 - lam


def loo_risk_typeA():
    """Exact G * E|ghat - mu|^2 of one ordinary context under constant LOO: enumeration of all 5^G sample tuples."""
    mu = sum(pr * r * S for r, pr, S in OUT)                                   # = grad J = (1/4, -1/4, 0, 0, 0, 0)
    tot = 0.0
    for tup in itertools.product(range(len(OUT)), repeat=G):
        R = np.array([OUT[i][0] for i in tup])
        pr = np.prod([OUT[i][1] for i in tup])
        loo = (R.sum() - R) / (G - 1)
        g = sum((R[j] - loo[j]) * OUT[i][2] for j, i in enumerate(tup)) / G
        tot += pr * float((g - mu) @ (g - mu))
    return G * tot


def outlier_excess(a, eps):
    """Constant reward 0: ghat = -(1/G) sum_g a S_g, E S = 0, samples independent -> G E|ghat|^2 = a^2 eps."""
    return a * a * eps


# sanity check of outlier_excess by exact enumeration: L-step uniform 2-token chain (|S|^2 = L/2 pathwise), G = 2
for L in (1, 2, 3):
    a, GG, tot = 0.37, 2, 0.0
    paths = list(itertools.product((0, 1), repeat=L))
    for pair in itertools.product(paths, repeat=GG):
        # position-indexed logits (2 per step): score of step t is (1/2, -1/2) or (-1/2, 1/2), so |S|^2 = L/2
        g = sum(-a * np.concatenate([[0.5, -0.5] if z == 0 else [-0.5, 0.5] for z in path]) for path in pair) / GG
        tot += (0.5 ** L) ** GG * float(g @ g)
    assert abs(GG * tot - outlier_excess(a, L / 2)) < 1e-14
print("closed form G E|ghat|^2 = a^2 eps confirmed by exact enumeration (L = 1, 2, 3)")

loo_total = B_OTHER * loo_risk_typeA()                                # LOO risk of the 63 ordinary contexts
print(f"LOO aggregate risk of the 63 ordinary contexts: {loo_total:.4f}")
for name, (a, c) in (("Zeng plug-in", zeng_plugin(R_o)), ("EWS v1", ews_v1(R_o, W_o))):
    assert a > 0.05, (name, a)
    for L in (512, 2048, 8192):
        eps = L / 2                                                    # always-failing context of length L
        exc = outlier_excess(a, eps)
        # the rule's total risk >= its excess on the outlier alone (all per-context risks are >= 0); LOO's is loo_total
        print(f"{name:12s} a_q = {a:.4f}, L = {L:5d}: outlier excess {exc:9.2f}  vs  LOO total {loo_total:.2f}"
              f"  -> rule/LOO >= {exc / loo_total:.2f}")
        if L >= 2048:
            assert exc > loo_total                                     # the rule loses to LOO in aggregate
# v2: the outlier's other samples carry eps/G-per-sample energy L/2 >> 4x the others' mean per-sample energy (~2)
w_other_mean = W_o.mean()
assert 512 / 2 > 4 * w_other_mean                                      # fallback fires -> lam = 0, b = LOO = 0 exactly
print(f"v2 fallback: outlier per-sample energy {512 / 2:.0f} > 4 x {w_other_mean:.2f} -> plain LOO, excess exactly 0")
print("KILL CONFIRMED")
```
