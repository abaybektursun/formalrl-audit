# KILL-E3 (replay): stale-replay injection into all-zero groups is not "unbiased up to O(k * step size)", putting the injected samples in the group baseline does not keep unbiasedness, and with graded rewards the default advantage-only replay can reverse the update

*Status:* written by the coord-3 adversarial counterexample hunter `cx3` (wave 3), 2026-12-03.
The reproduction script below exits 0 in about 3 s. Source: `scratch/coord-3/wave3/cx/kill_scripts/kill_e3_replay.py`.
This independently confirms the refutation in `scratch/coord-3/wave3/e3/PART_E3.md` (T1, T1.3), which predicts every
number here to 1e-13.

*Model.* Tabular softmax over 2 tokens + STOP, `L_max = 3` (15 trajectories), generic logits (seed 11) and a **graded** reward
`R in {0, 1/2, 1}`. One context with `G = 3` fresh samples and the LOO baseline. Degenerate event `D = {R_1 = .. = R_G = 0}`
(`P0 = P(R = 0) = 0.7752`). On `D`, one cached trajectory `tau' ~ c` is injected, where `c = p_old` (unconditional cache) or
`c = p_old(. | R > 0)` (success cache), with `theta_old = theta - k u`. Replay term:
`a A' sum_t clip(rho_t, 0.8, 1.2) s_t(tau')`, with per-token ratios `rho_t = p_theta(z_t|h_t)/p_old(z_t|h_t)` and
`A' = R'` (the LOO mean over the other `G` samples, which are zeros).
Variant N: fresh coefficients stay 0. Variant W: the injected sample enters the fresh samples' LOO baseline, giving the
fresh coefficient `-beta`, `beta = R'/G`.

## False statements
1. "Injecting stale replay samples into an all-zero group with per-token clipped importance ratios is unbiased up to `O(k * step size)`."
2. "Including the injected samples in the group baseline keeps unbiasedness."

## Counterexample (exact enumeration of all fresh triples and cached trajectories)

| cache | variant | `k = 0` | `k = 0.01` | `k = 0.1` |
|---|---|---|---|---|
| `p_old` | N | **0.4659** | 0.4645 | 0.4529 |
| `p_old` | W | **0.5080** | 0.5064 | 0.4922 |
| success | N | **2.0724** | 2.0803 | 2.1548 |
| success | W | **2.2598** | 2.2677 | 2.3421 |

Entries are `|E[U] - grad J| / |grad J|`. At `k = 0` there is no staleness and every per-token ratio is exactly 1, so the clip
is inactive, yet the bias is 47 % to 226 % of `|grad J|`. It does not shrink as `k -> 0`, so it is not `O(k)`.
Closed forms (asserted to 1e-13):
- `E[U] = (1 + P0^G) grad J` for the unconditional cache.
- `E[U] = (1 + P0^G / P(R>0)) grad J` for the success cache.

**Baseline-only injection is also biased.** With the replay score term switched off (`a = 0`, "advantage-only reuse") and the
injected sample used only in the fresh samples' baseline (variant W):
`E[U] = grad J + E[beta] P0^(G-1) grad P_theta(R > 0)` exactly. The relative bias is 0.046 (unconditional) and 0.204 (success
cache). Because the reward is graded, `grad P(R > 0)` is not parallel to `grad J` (cosine 0.9109), so the **direction** changes
too: `cos(E[U], grad J) = 0.99984` and `0.99749`.

**Graded rewards reverse the default replay mode.** The default is advantage-only replay (`a = 0`, variant W; PART_E3 §6).
In a one-step bandit with a safe action (`R = eps`) and a risky action (`R ~ Bern(1/2)`), `pi_s = 0.2`, `G = 4` and a success
cache at `k = 0`, the projection `<E U, grad J>/|grad J|^2` is +0.87, +0.34, **−0.33** and **−5.66** at `eps` = 0.45, 0.49, 0.495
and 0.499. The `JHAT`-capped `beta` gives the same values. With `pi_s = 0.5` it is −0.30 at `eps = 0.499`.
Near `eps = 1/2`, `grad J -> 0` while `E[beta] P0^(G-1) grad P(R>0)` stays fixed and points toward the safe action. For every `G`,
`eps` close enough to 1/2 reverses the sign. At `G = 8` the factor `P0^(G-1)` keeps the projection at or above +0.91 for `eps <= 0.499`.

## Mechanism
The trigger `D` is a function of every fresh sample's **own** reward. (i) On `D` the LOO estimator is identically 0, so
anything injected there adds `P(D) E[injected term]`. That is an `O(1)` term with no staleness factor. It is a difficulty
tilt toward hard contexts, worth `P0^G` (or `P0^G / P(R>0)` for success caches). (ii) A baseline applied only on `D` is
`b_g = beta 1_D`, and `1_D` contains `1{R_g = 0}`. By THM-E1 Thm 1 that baseline is not predictable, and it biases by
`-E[beta] E[1_D S_g] = E[beta] P0^(G-1) grad P(R>0)`. Staleness and ratio clipping only add the `O(k)` token-level term of
PART_E3 T2b on top.

## What survives
* PART_E3 T1/T1.1: with exact sequence IS and **binary** rewards (where `grad P(R>0) = grad J`) the update is a positive multiple of `grad J_q` per context.
  Across contexts it is the exact gradient of `sum_q Phi_q(J_q)` with `Phi_q` increasing and concave. This is direction
  exactness per context, not unbiasedness.
* PART_E3 T1.5 (e3-theorist, after this kill): with a frozen cache the graded advantage-only field is exactly `grad Psi`,
  `Psi = J + (b/G)(1 - P(R=0)^G)`, a pass@G bonus on `R > 0`. Its maximiser loses at most `b/G` in `J` (1/16 at `G = 4`), so the
  damage is bounded in value even where the direction reverses. The push-down is therefore applied only to binary rewards by default.
  Changing the cache law cannot remove the term, because `E[1_D S_g] = P0^(G-1) grad P(R=0)` depends only on the fresh samples.
* An unbiased gated variant needs a gate independent of the fresh samples, e.g. a cross-fitted predicted difficulty, with a
  convex mixture `(1 - w_q) ghat_fresh + w_q ghat_replay`. Its only bias is then the `O(k)` ratio error (T2a/T2b).

## Reproduction (self-contained; exit 0)
```python
"""KILL-E3 (replay): injecting cached (stale or even FRESH) trajectories into all-zero groups is NOT 'unbiased up to
O(k * step)', and putting the injected samples into the group baseline does NOT keep unbiasedness.

Exact enumeration (binary64, no Monte Carlo): tabular softmax over 2 tokens + STOP, L_max = 3 (15 trajectories),
graded reward R in {0, 1/2, 1}; one context, G fresh samples with the LOO baseline; degenerate event D = {all R_g = 0};
on D, m = 1 cached trajectory tau' ~ c is injected (c = p_old or the success cache p_old(. | R > 0), theta_old = theta - k d):
  replay term     a * A' * sum_t clip(rho_t, 1 - eps, 1 + eps) s_t(tau'),  rho_t = p_theta(z_t|h_t)/p_old(z_t|h_t)  (per token)
  A' = R' - (sum of the other G + m - 1 rewards)/(G + m - 1) = R'  (the fresh rewards are 0 on D)
  variant N: fresh samples keep coefficient 0;  variant W: injected samples enter the fresh samples' LOO baseline,
             fresh coefficient -beta, beta = R'/(G + m - 1).
"""
import itertools
import numpy as np

NT, LMAX, STOP = 2, 3, 2
HIST = [h for k in range(LMAX) for h in itertools.product(range(NT), repeat=k)]
HIDX = {h: i for i, h in enumerate(HIST)}
D = 3 * len(HIST)
TRAJ = [tuple(h) + (STOP,) for k in range(LMAX) for h in itertools.product(range(NT), repeat=k)] + \
       [h for h in itertools.product(range(NT), repeat=LMAX)]

def policy(theta):
    lg = theta.reshape(len(HIST), 3)
    P = np.exp(lg - lg.max(1, keepdims=True)); return P / P.sum(1, keepdims=True)

def traj_data(theta):
    P = policy(theta); prob = np.ones(len(TRAJ)); S = np.zeros((len(TRAJ), D)); steps = []
    for i, tr in enumerate(TRAJ):
        st = []
        for t, z in enumerate(tr):
            h = HIDX[tuple(tr[:t])]; prob[i] *= P[h, z]
            s = np.zeros(D); s[3 * h:3 * h + 3] -= P[h]; s[3 * h + z] += 1; S[i] += s; st.append((h, z, s))
        steps.append(st)
    return prob, S, steps, P

def reward(tr):
    if len(tr) == 3 and tr[:2] == (0, 0):
        return 1.0
    if tr == (1, STOP):
        return 0.5
    return 0.0

R = np.array([reward(tr) for tr in TRAJ])
theta = np.random.default_rng(11).standard_normal(D) * 0.7
theta[STOP::3] -= 0.5
prob, S, steps, P = traj_data(theta)
gradJ = (prob * R) @ S
gradP = (prob * (R > 0)) @ S                                    # grad P_theta(R > 0)
P0 = prob[R == 0].sum()
u = gradJ / np.linalg.norm(gradJ)

def expected_update(G, k, cache, variant, a=1.0, eps=0.2):
    """Exact E[U] by enumeration of the fresh G-tuple and of the injected trajectory."""
    th_old = theta - k * u
    p_old, _, _, P_old = traj_data(th_old)
    c = p_old * (R > 0) if cache == 'success' else p_old.copy()
    c = c / c.sum()
    n = G                                                       # G + m - 1 with m = 1
    # replay term expectation (independent of the fresh group by construction)
    rep = np.zeros(D); Ebeta = 0.0
    for j in range(len(TRAJ)):
        if c[j] == 0:
            continue
        term = np.zeros(D)
        for h, z, s in steps[j]:
            rho = P[h, z] / P_old[h, z]
            term += np.clip(rho, 1 - eps, 1 + eps) * s
        rep += c[j] * a * R[j] * term
        Ebeta += c[j] * R[j] / n
    EU = np.zeros(D)
    for tup in itertools.product(range(len(TRAJ)), repeat=G):
        w = np.prod(prob[list(tup)]); Rg = R[list(tup)]
        if Rg.max() == 0:                                       # degenerate group: injection
            EU += w * rep
            if variant == 'W':
                EU += w * (-Ebeta) * S[list(tup)].sum(0) / G
        else:
            A = Rg - (Rg.sum() - Rg) / (G - 1)
            EU += w * (A[:, None] * S[list(tup)]).sum(0) / G
    return EU

G = 3
print("model: P0 = P(R = 0) = %.4f, J = %.4f, P(R > 0) = %.4f, |grad J| = %.4f, cos(grad P(R>0), grad J) = %.4f"
      % (P0, prob @ R, 1 - P0, np.linalg.norm(gradJ), gradP @ gradJ / np.linalg.norm(gradP) / np.linalg.norm(gradJ)))
rows = {}
for cache in ('p_old', 'success'):
    for variant in ('N', 'W'):
        for k in (0.0, 0.01, 0.1):
            EU = expected_update(G, k, cache, variant)
            rel = np.linalg.norm(EU - gradJ) / np.linalg.norm(gradJ)
            cos = EU @ gradJ / np.linalg.norm(EU) / np.linalg.norm(gradJ)
            rows[(cache, variant, k)] = (rel, cos, EU)
            print("cache=%-7s variant=%s k=%-5g: |E[U] - grad J| / |grad J| = %.4f   cos(E[U], grad J) = %.6f" % (cache, variant, k, rel, cos))
# --- assertions: the bias does not vanish at k = 0 (no staleness at all) and is not O(k)
for cache in ('p_old', 'success'):
    for variant in ('N', 'W'):
        r0 = rows[(cache, variant, 0.0)][0]
        assert r0 > 0.05, (cache, variant, r0)
        assert abs(rows[(cache, variant, 0.01)][0] - r0) < 0.05 * r0     # not O(k): unchanged as k -> 0
# --- closed forms at k = 0 (PART_E3 Thm T1): the bias is exactly P0^G * Gamma (+ E[beta] P0^(G-1) grad P(R>0) for W)
EU = rows[('p_old', 'N', 0.0)][2]
assert np.abs(EU - (1 + P0 ** G) * gradJ).max() < 1e-13                  # unconditional fresh cache: (1 + P0^G) grad J
EU = rows[('success', 'N', 0.0)][2]
assert np.abs(EU - (1 + P0 ** G / (1 - P0)) * gradJ).max() < 1e-13       # success cache: (1 + P0^G / P(R>0)) grad J
# --- 'injected samples in the baseline keep unbiasedness': even with NO replay score term (a = 0) the fresh push-down adds
#     E[beta] P0^(G-1) grad P(R > 0), and with graded rewards this is not parallel to grad J
for cache in ('p_old', 'success'):
    EU = expected_update(G, 0.0, cache, 'W', a=0.0)
    c = (prob * (R > 0) if cache == 'success' else prob) ; c = c / c.sum()
    Ebeta = c @ R / G
    assert np.abs(EU - (gradJ + Ebeta * P0 ** (G - 1) * gradP)).max() < 1e-13
    rel = np.linalg.norm(EU - gradJ) / np.linalg.norm(gradJ)
    cos = EU @ gradJ / np.linalg.norm(EU) / np.linalg.norm(gradJ)
    assert rel > 0.02 and cos < 1 - 1e-4
    print("advantage-only (a = 0), cache=%-7s variant W: |E[U] - grad J|/|grad J| = %.4f, cos(E[U], grad J) = %.6f" % (cache, rel, cos))

# ======================== part 2: graded rewards can REVERSE the default advantage-only (a = 0, variant W) replay update
# One-step softmax bandit: action s ('safe', R = eps deterministic) and r ('risky', R ~ Bern(1/2)); success cache at k = 0.
# E[U] = grad J + E[beta] P0^(G-1) grad P(R > 0) (PART_E3 T1, asserted); near eps = 1/2, grad J -> 0 while grad P(R>0) does
# not, and grad P(R>0) points toward the safe action.

def expected_update(pi_s, eps, G, cap=None):
    pi = np.array([pi_s, 1 - pi_s]); S = np.eye(2) - pi[None, :]
    outcomes = [(0, eps, pi_s), (1, 1.0, (1 - pi_s) / 2), (1, 0.0, (1 - pi_s) / 2)]   # (action, reward, prob)
    J = pi_s * eps + (1 - pi_s) / 2
    gradJ = pi_s * eps * S[0] + (1 - pi_s) / 2 * S[1]
    gradP = pi_s * S[0] + (1 - pi_s) / 2 * S[1]                                           # grad P(R > 0)
    # success cache (k = 0): p_theta(. | R > 0); one entry; beta = R'/n, n = G (m = 1), optionally capped by JHAT
    cs = [(eps, pi_s), (1.0, (1 - pi_s) / 2)]
    Z = sum(w for _, w in cs)
    Ebeta = sum(w / Z * (min(r / G, cap) if cap is not None else r / G) for r, w in cs)
    EU = np.zeros(2)
    for tup in itertools.product(outcomes, repeat=G):
        w = np.prod([o[2] for o in tup]); R = np.array([o[1] for o in tup]); a = [o[0] for o in tup]
        if R.max() == 0:
            EU += w * (-Ebeta) * S[a].sum(0) / G                                              # fresh push-down only
        else:
            A = R - (R.sum() - R) / (G - 1)
            EU += w * (A[:, None] * S[a]).sum(0) / G
    P0 = (1 - pi_s) / 2
    assert np.abs(EU - (gradJ + Ebeta * P0 ** (G - 1) * gradP)).max() < 1e-14              # PART_E3 T1
    return EU @ gradJ / (gradJ @ gradJ), J

print("--- graded rewards, DEFAULT advantage-only replay (a = 0, variant W): sign reversal")
for G in (4, 8):
    for pi_s in (0.2, 0.5):
        for eps in (0.45, 0.49, 0.495, 0.499):
            r, J = expected_update(pi_s, eps, G)
            rc, _ = expected_update(pi_s, eps, G, cap=J)
            print(f"G={G} pi_s={pi_s} eps={eps}: <E U, grad J>/|grad J|^2 = {r:+.4f} (JHAT-capped beta: {rc:+.4f})")
r, _ = expected_update(0.2, 0.499, 4)
assert r < -5
r, _ = expected_update(0.5, 0.499, 4)
assert r < 0
print("KILL-E3-replay reproduced: all assertions hold.")
```
