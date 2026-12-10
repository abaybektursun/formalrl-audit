# KILL-E11 (K1): prefix-tree TD with node-level credibility shrinkage is not a no-regression rule for any finite k

*Status:* kill, registered by coordinator `math-swarm-3-stochastic-dynamical` (problem E11; adversary found by `e11-theorist`,
pinned as `test_e11_adversary_certificate`). *Reproduction:* the self-contained script below (exact closed-form risk, about 2 s,
exit 0). The theorist also confirmed it by exhaustive enumeration of all 319,770 8-multisets.

## False statement
"Shrinking each node's LOO-sibling mean toward the within-context pool, `b = Z b_in + (1 - Z) mu_hat` with `Z = n/(n+k)`, keeps
the early-decided gain of tree TD without ever losing to constant LOO." Equivalently: there is a finite default `k` for which
node-credibility tree TD is never worse than LOO.

## Counterexample (exact)
Two tokens plus STOP, `Lmax = 3`, `G = 8`, with the policy logits and reward table found by adversarial search (constants
`_E11_ADV_LG`, `_E11_ADV_R` in the script). Exact gradient MSE relative to constant LOO:

| k | 0 (tree TD) | 2 (default) | 32 |
|---|---|---|---|
| MSE / MSE_LOO (node-local closed form; ancestor fallback in brackets) | 1.9817 (1.993) | **1.2985** (1.3017) | 1.0235 |

Adversarial-search lower bounds for `k = 2` grow with `G`: 1.10 / 1.30 / 1.59 / 1.92 at `G = 4 / 8 / 16 / 32`.

## Mechanism
At the losing histories, the value `V(h)` and the gradient-optimal baseline `b*(h) = E[R |s_t|^2 | h] / E[|s_t|^2 | h]` lie on
opposite sides of `J`. In the instance, `h = (0, 1)` has `V = 0.054`, `b* = 0.803` and `J = 0.502`: a rare high-score-energy
token carries the other reward. Any baseline that estimates `V(h)` therefore moves away from `b*`. This holds for sibling
means, credibility shrinkage and tree TD alike. Keeping the worst case bounded uniformly in `G` needs `k` proportional to `G`,
which removes the gain.

## What survives
* Exact unbiasedness of the whole family in every format (THM-E11 Thm E11.1).
* The exact per-history risk and help/hurt criterion (Thm E11.2, Cor E11.3).
* Batch-level gains in the E9 world: 0.75–0.94x LOO on early-decided rewards and 0.99–1.00x on late-decided ones.
  `impl/e11_tree_td_switch.py` ships with `k = 2`, `G_MIN_CRED = 8` and an explicit "not a no-regression rule" warning.
* Follow-up: a reward-free guard `k(h) = k0 (1 + c CV_e(h)^2)` built on the bound `|b* - V| <= sigma_Q CV_e`.

## Reproduction (self-contained; source `scratch/coord-3/wave4/e11/test_e11_switch.py` plus a main block)
```python
"""E11: node-level BLUP credibility shrinkage of prefix-tree TD -- self-contained exact checks (binary64, < 5 s).

Model: tabular softmax over K tokens + STOP, horizon Lmax, free logits per history (disjoint blocks), G i.i.d. samples,
ghat = (1/G) sum_g sum_t (R_g - b_{g,t}) s_{g,t}.  Rules: b_{g,t} = sum_j W_t[g, j] R_j, W_t[g, g] = 0, rows sum to 1,
W_t a function of (z_{g,<t}, tau_{-g}) only.  Everything is exact enumeration over all G-tuples (no Monte Carlo).
"""
import itertools

import numpy as np
from scipy.stats import binom

INF = float("inf")


# ------------------------------------------------------------------------------------------------ helpers
class _e11_World:
    """Tabular softmax world: trajectories, probabilities, per-step score vectors, history ids."""

    def __init__(self, K=2, Lmax=2, seed=0, scale=1.0, lg=None):
        rng = np.random.default_rng(seed)
        self.K, self.Lmax, self.A = K, Lmax, K + 1
        hists = [h for l in range(Lmax) for h in itertools.product(range(K), repeat=l)]
        self.hidx = {h: i for i, h in enumerate(hists)}
        self.nH, self.d = len(hists), len(hists) * self.A
        lg = scale * rng.standard_normal((self.nH, self.A)) if lg is None else np.asarray(lg, float)
        P = np.exp(lg - lg.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        self.trajs = [h + (K,) for h in hists] + [h + (z,) for h in hists if len(h) == Lmax - 1 for z in range(K)]
        T = self.T = len(self.trajs)
        self.pid, self.p = -np.ones((T, Lmax), np.int64), np.ones(T)
        self.SS = np.zeros((T, Lmax, self.d))
        for i, tr in enumerate(self.trajs):
            for s, z in enumerate(tr):
                h = self.hidx[tr[:s]]
                self.pid[i, s] = h
                self.p[i] *= P[h, z]
                self.SS[i, s, h * self.A:(h + 1) * self.A] -= P[h]
                self.SS[i, s, h * self.A + z] += 1.0
        self.S = self.SS.sum(1)
        self.first = np.array([tr[0] for tr in self.trajs])
        self.last = np.array([tr[-1] for tr in self.trajs])
        self.L = np.array([len(tr) for tr in self.trajs])

    def grad(self, R):
        return (self.p * R) @ self.S


def _e11_node_w(n, m, k):
    """BLUP per-sample weights (in-node, out-node): b = Z b_in + (1-Z) mu, Z = n/(n+k),
    mu = (n(1-Z) b_in + m b_out)/(n(1-Z) + m).  k = 0: sibling mean; k = inf: LOO; n = 0: LOO."""
    n, m = np.asarray(n, float), np.asarray(m, float)
    if k == 0:
        return np.where(n >= 1, 1.0 / np.maximum(n, 1), 0.0), np.where(n >= 1, 0.0, 1.0 / np.maximum(m, 1))
    if k == INF:
        return 1.0 / (n + m), 1.0 / (n + m)
    zb = k / (n + k)
    D = n * zb + m
    return np.where(n >= 1, 1.0 / (n + k) + zb * zb / D, 0.0), zb / D


def _e11_weights(pid, rule, k=0.0, nstar=2):
    """W (n, Lmax, G, G).  rule: 'loo' | 'tree' (LOO-sibling, nearest-shared-ancestor fallback = impl/e9 tree_td) |
    'cred' (BLUP k, ancestor fallback when no other sample shares the history: the E11 rule) | 'credL' (BLUP k,
    node-local: n = 0 -> LOO) | 'switch' (sibling mean iff n >= nstar else carry) | 'xtarget' (see test)."""
    N, G, T = pid.shape
    a = pid >= 0
    E = (pid[:, :, None, :] == pid[:, None, :, :]) & a[:, :, None, :] & a[:, None, :, :]
    E = np.moveaxis(E, 3, 1) & ~np.eye(G, dtype=bool)
    E = E.astype(float)
    n = E.sum(-1, keepdims=True)
    loo = (1.0 - np.eye(G)) / (G - 1)
    W = np.empty_like(E)
    W[:, 0] = loo
    for t in range(1, T):
        e, nt, prev = E[:, t], n[:, t], W[:, t - 1]
        out = (1.0 - np.eye(G)) - e
        if rule == "loo":
            W[:, t] = loo
        elif rule == "tree":
            W[:, t] = np.where(nt >= 1, e / np.maximum(nt, 1), prev)
        elif rule in ("cred", "credL"):
            wi, wo = _e11_node_w(nt, out.sum(-1, keepdims=True), k)
            W[:, t] = e * wi + out * wo
            if rule == "cred":
                W[:, t] = np.where(nt >= 1, W[:, t], prev)
        elif rule == "switch":
            W[:, t] = np.where(nt >= nstar, e / np.maximum(nt, 1), prev)
        else:
            raise ValueError(rule)
    return W


def _e11_tuples(w, G):
    idx = np.array(list(itertools.product(range(w.T), repeat=G)), np.int64)
    return idx, np.prod(w.p[idx], 1)


def _e11_coef(w, idx, W):
    """C (n, d, T): ghat = C @ R for the linear rule W."""
    N, G = idx.shape
    SS = w.SS[idx] * (w.pid[idx] >= 0)[..., None]
    a = (SS.sum(2) - np.einsum("ntgj,ngtd->njd", W, SS)) / G
    C = np.zeros((N, w.d, w.T))
    for j in range(G):
        C[np.arange(N), :, idx[:, j]] += a[:, j]
    return C


def _e11_exact_Q(w, G, rule, **kw):
    """Exact MSE quadratic form: E|ghat - grad J|^2 = R^T Q R for every reward table R."""
    idx, pr = _e11_tuples(w, G)
    C = _e11_coef(w, idx, _e11_weights(w.pid[idx], rule, **kw))
    P = w.p[:, None] * w.S
    return np.einsum("n,ndi,ndj->ij", pr, C, C) - P @ P.T, C, pr


def _e11_closed_risk(w, G, R, k):
    """Thm E11.2: exact per-history risk of the node-local BLUP rule (credL, k) -- O(#histories x G)."""
    J, ER2 = w.p @ R, w.p @ (R * R)
    pi, V, R2, a, cc, kap = (np.zeros(w.nH) for _ in range(6))
    mu = np.zeros((w.nH, w.d))
    for t in range(w.Lmax):
        ok = w.pid[:, t] >= 0
        h, p, r, st = w.pid[ok, t], w.p[ok], R[ok], w.SS[ok, t]
        e = (st ** 2).sum(1)
        for arr, val in ((pi, p), (V, p * r), (R2, p * r * r), (a, p * r * r * e), (cc, p * r * e), (kap, p * e)):
            np.add.at(arr, h, val)
        np.add.at(mu, h, (p * r)[:, None] * st)
    V, R2, a, cc, kap = V / pi, R2 / pi, a / pi, cc / pi, kap / pi
    pi = np.clip(pi, 0, 1)
    mu2 = ((mu / pi[:, None]) ** 2).sum(1)
    q = np.maximum(1 - pi, 1e-300)
    Vb, R2b = np.where(pi < 1, (J - pi * V) / q, 0), np.where(pi < 1, (ER2 - pi * R2) / q, 0)
    s2, s2b = R2 - V ** 2, np.maximum(R2b - Vb ** 2, 0)
    ns = np.arange(G)
    m = G - 1 - ns
    wi, wo = _e11_node_w(ns, m, k)
    beta = ns * wi * V[:, None] + m * wo * Vb[:, None]
    var = ns * wi ** 2 * s2[:, None] + m * wo ** 2 * s2b[:, None]
    D = a[:, None] - 2 * cc[:, None] * beta + kap[:, None] * (beta ** 2 + var)
    diag = pi / G * (binom.pmf(ns, G - 1, pi[:, None]) * D).sum(1)
    pair = (G - 1) / G * pi ** 2 * (binom.pmf(ns[:-1], G - 2, pi[:, None]) * (1 + wi[1:] ** 2)).sum(1) * mu2
    return diag + pair - pi ** 2 * mu2


def _e11_tables(w, rng):
    """Reward tables: early (first token), late (last token + length parity), random real, constant."""
    return {"early": (w.first == 0).astype(float), "late": ((w.last + w.L) % 2 == 0).astype(float),
            "real": rng.random(w.T), "const": np.full(w.T, 0.7)}


# ------------------------------------------------------------------------------------------------ tests
def test_e11_exact_unbiasedness_all_rules():
    """Thm E11.1: every rule (any k, ancestor or LOO fallback, hard switch) is exactly unbiased, < 1e-11 in b64."""
    rng = np.random.default_rng(1)
    for seed, G in ((0, 3), (5, 4)):
        w = _e11_World(2, 2, seed=seed, scale=1.5)
        idx, pr = _e11_tuples(w, G)
        for rule, kw in (("tree", {}), ("cred", dict(k=0.5)), ("cred", dict(k=2.0)), ("cred", dict(k=7.0)),
                         ("credL", dict(k=2.0)), ("switch", dict(nstar=2))):
            C = _e11_coef(w, idx, _e11_weights(w.pid[idx], rule, **kw))
            for R in _e11_tables(w, rng).values():
                bias = np.abs(np.einsum("n,ndi,i->d", pr, C, R) - w.grad(R)).max()
                assert bias < 1e-11, (rule, kw, bias)


def test_e11_nonlinear_root_baseline_keeps_exactness():
    """b = BLUP + (1 - Z)(b_root - LOO) with a nonlinear root baseline b_root = 0.2 + 0.7 LOO^2 (Lemma 0)."""
    w, G, k = _e11_World(2, 2, seed=3, scale=1.2), 3, 2.0
    idx, pr = _e11_tuples(w, G)
    pid = w.pid[idx]
    W = _e11_weights(pid, "cred", k=k)
    a = pid >= 0
    E = (pid[:, :, None, :] == pid[:, None, :, :]) & a[:, :, None, :] & a[:, None, :, :]
    n = (np.moveaxis(E, 3, 1) & ~np.eye(G, dtype=bool)).sum(-1)              # (N, T, G)
    zb = np.ones_like(n, dtype=float)                                      # carried (1 - Z) with ancestor fallback
    for t in range(1, w.Lmax):
        zb[:, t] = np.where(n[:, t] >= 1, k / (n[:, t] + k), zb[:, t - 1])
    zb[:, 0] = 1.0                                                         # root: b = b_root
    for R in _e11_tables(w, np.random.default_rng(0)).values():
        Rs = R[idx]
        loo = (Rs.sum(1, keepdims=True) - Rs) / (G - 1)
        b = np.einsum("ntgj,nj->ntg", W, Rs) + zb * (0.2 + 0.7 * loo ** 2 - loo)[:, None, :]
        A = (Rs[:, None, :] - b) * a.transpose(0, 2, 1)
        gh = np.einsum("ntg,ngtd->nd", A, w.SS[idx]) / G
        assert np.abs(pr @ gh - w.grad(R)).max() < 1e-11


def test_e11_limits_and_shift_invariance():
    """k = 0 is the e9 tree TD (ancestor fallback), k = inf is LOO, m = 0 nodes give LOO, rows sum to 1, and
    constant rewards give the zero update for every k (no KILL-E5-K1 offset)."""
    w, G = _e11_World(2, 3, seed=2), 4
    idx = np.random.default_rng(0).integers(0, w.T, (400, G))
    pid = w.pid[idx]
    assert np.array_equal(_e11_weights(pid, "cred", k=0.0), _e11_weights(pid, "tree"))
    assert np.allclose(_e11_weights(pid, "cred", k=INF), _e11_weights(pid, "loo"), atol=1e-15)
    for k in (0.3, 2.0, 9.0):
        W = _e11_weights(pid, "cred", k=k)
        assert np.allclose(W.sum(-1), 1.0, atol=1e-14) and np.all(np.diagonal(W, 0, 2, 3) == 0)
        wi, wo = _e11_node_w(G - 1, 0, k)
        assert abs(wi - 1 / (G - 1)) < 1e-15
        C = _e11_coef(w, idx, W)
        assert np.abs(C @ np.full(w.T, 0.7)).max() < 1e-13


def test_e11_closed_form_risk_equals_enumeration():
    """Thm E11.2 (node-local rules): the O(H G) closed form equals the brute-force MSE, relative error < 1e-11."""
    rng = np.random.default_rng(4)
    for seed, G, Lmax in ((7, 4, 2), (3, 3, 3), (11, 5, 2)):
        w = _e11_World(2, Lmax, seed=seed)
        R = rng.random(w.T)
        for k in (0.0, 0.5, 2.0, INF):
            Q, _, _ = _e11_exact_Q(w, G, "credL" if k != INF else "loo", k=k) if k != INF else \
                _e11_exact_Q(w, G, "loo")
            ex, cf = R @ Q @ R, _e11_closed_risk(w, G, R, k).sum()
            assert abs(ex - cf) <= 1e-11 * ex, (seed, G, k, ex, cf)


def test_e11_per_history_criterion_is_exact():
    """Cor E11.3: per-history choice between BLUP(k) and LOO, made with the exact r_h, equals the enumerated risk of
    the mixed node-local rule (the decomposition is additive over histories, not a heuristic)."""
    w, G, k = _e11_World(2, 2, seed=8, scale=1.5), 4, 0.5
    R = ((w.last + w.L) % 2 == 0).astype(float)
    r_k, r_l = _e11_closed_risk(w, G, R, k), _e11_closed_risk(w, G, R, INF)
    use = r_k < r_l                                                        # oracle per-history switch
    idx, pr = _e11_tuples(w, G)
    pid = w.pid[idx]
    Wk, Wl = _e11_weights(pid, "credL", k=k), _e11_weights(pid, "loo")
    hist = np.where(pid >= 0, pid, 0).transpose(0, 2, 1)                   # (N, T, G) history of g at step t
    W = np.where(use[hist][..., None], Wk, Wl)
    C = _e11_coef(w, idx, W)
    P = w.p[:, None] * w.S
    mse = R @ (np.einsum("n,ndi,ndj->ij", pr, C, C) - P @ P.T) @ R
    assert abs(mse - np.minimum(r_k, r_l).sum()) < 1e-11 * mse
    assert mse <= min(r_k.sum(), r_l.sum()) + 1e-15


def test_e11_worst_case_certificate_and_attainment():
    """Exact sup over ALL reward tables of MSE(rule)/MSE(LOO) = largest generalised eigenvalue; it exceeds 1 for
    every finite k (no universal no-regression), shrinks as k grows, and the eigenvector table attains it."""
    w, G = _e11_World(2, 2, seed=0, scale=1.0), 4
    Ql, _, _ = _e11_exact_Q(w, G, "loo")
    ev, V = np.linalg.eigh(Ql)
    keep = ev > 1e-12 * ev.max()
    B = V[:, keep] / np.sqrt(ev[keep])
    lam = []
    for k in (0.0, 2.0, 8.0):
        Qk, _, _ = _e11_exact_Q(w, G, "cred", k=k)
        e2, U = np.linalg.eigh(B.T @ Qk @ B)
        R = B @ U[:, -1]
        assert abs((R @ Qk @ R) / (R @ Ql @ R) - e2[-1]) < 1e-9
        lam.append(e2[-1])
    assert lam[0] > lam[1] > lam[2] > 1.0, lam


def test_e11_late_loss_is_cut_not_removed():
    """Honest single-context numbers (exact, G = 4, Lmax = 2, seed 7).  Late-decided table: tree TD +14.2 %, hard switch
    n* = 2 +2.1 %, BLUP k = 2 +0.95 %, k = 4 +0.33 % (BLUP cuts the late loss ~15x but does NOT remove it); early table:
    tree 0.772, BLUP k = 2 0.900."""
    w, G = _e11_World(2, 2, seed=7), 4
    tabs = _e11_tables(w, np.random.default_rng(0))
    Ql, _, _ = _e11_exact_Q(w, G, "loo")
    res = {}
    for name, rule, kw in (("tree", "tree", {}), ("sw2", "switch", dict(nstar=2)), ("cred2", "cred", dict(k=2.0)),
                           ("cred4", "cred", dict(k=4.0))):
        Q, _, _ = _e11_exact_Q(w, G, rule, **kw)
        res[name] = {t: (tabs[t] @ Q @ tabs[t]) / (tabs[t] @ Ql @ tabs[t]) for t in ("early", "late")}
    late = [res[n]["late"] for n in ("tree", "sw2", "cred2", "cred4")]
    assert late[0] > late[1] > late[2] > late[3] > 1.0, late
    for n, e, l in (("tree", 0.7723, 1.1415), ("sw2", 0.9694, 1.0208), ("cred2", 0.9004, 1.0095), ("cred4", 0.9396, 1.0033)):
        assert abs(res[n]["early"] - e) < 1e-4 and abs(res[n]["late"] - l) < 1e-4, (n, res[n])


def test_e11_cross_context_target_reintroduces_k1_offset():
    """Target 2 with a cross-context target t: b = (X_in + k t)/(n + k) is exactly unbiased (t exogenous), but for a
    constant-reward context its update is -(k/(n+k))(t - r) sum s != 0, with MSE growing linearly in the score
    energy (KILL-E5-K1 mechanism); the within-context BLUP pool gives exactly 0."""
    w, G, k, t, r = _e11_World(2, 2, seed=1), 3, 2.0, 0.3, 0.9
    idx, pr = _e11_tuples(w, G)
    pid = w.pid[idx]
    a = pid >= 0
    E = (pid[:, :, None, :] == pid[:, None, :, :]) & a[:, :, None, :] & a[:, None, :, :]
    n = (np.moveaxis(E, 3, 1) & ~np.eye(G, dtype=bool)).sum(-1).astype(float)
    off = np.where(np.arange(w.Lmax)[None, :, None] >= 1, k / (n + k) * (t - r), 0.0) * a.transpose(0, 2, 1)
    gh = -np.einsum("ntg,ngtd->nd", off, w.SS[idx]) / G                    # constant reward r: R_g - b = -(k/(n+k))(t-r)
    mse_x = pr @ (gh ** 2).sum(1)
    assert mse_x > 1e-4
    C = _e11_coef(w, idx, _e11_weights(pid, "cred", k=k))
    assert np.abs(C @ np.full(w.T, r)).max() < 1e-13
    gh2 = 3.0 * gh                                                         # scores x3 (energy x9): excess x9
    assert abs(pr @ (gh2 ** 2).sum(1) - 9 * mse_x) < 1e-12


_E11_ADV_LG = [[2.408721, 2.488287, -1.255804], [-1.187905, 1.874746, -1.465161], [2.709984, -0.932464, -0.142103],
               [-0.877911, 0.373443, 2.892523], [0.579851, 4.37545, 1.279834], [4.926908, -4.847475, 2.633039],
               [-0.347531, -4.409243, 2.550473]]
_E11_ADV_R = [0.480825, 0.812913, 0.176761, 0.8107, 0.843837, 0.145622, 0.178896, 0.666157, 0.671077, 0.84385, 0.0,
              1.0, 0.148676, 0.326782, 0.331438]


def test_e11_adversary_certificate():
    """Worst case (adversarial search, K = 2, Lmax = 3, G = 8): BLUP k = 2 loses 29.85 % to LOO (exact closed form;
    multiset enumeration of all 319770 8-multisets gives 1.2985 node-local, 1.3017 with ancestor fallback), tree TD
    loses 99 %.  Mechanism: at the losing histories V(h) and the gradient-optimal b*(h) = E[R|s_t|^2|h]/E[|s_t|^2|h]
    lie on opposite sides of J, so pulling the baseline toward V moves it away from b*."""
    w, G = _e11_World(2, 3, lg=_E11_ADV_LG), 8
    R = np.array(_E11_ADV_R)
    loo = _e11_closed_risk(w, G, R, INF).sum()
    assert abs(_e11_closed_risk(w, G, R, 2.0).sum() / loo - 1.29847) < 1e-4
    assert _e11_closed_risk(w, G, R, 0.0).sum() / loo > 1.9
    assert _e11_closed_risk(w, G, R, 32.0).sum() / loo < 1.05            # larger k bounds this instance, kills the gain
    J = w.p @ R
    for h in ((0, 1), (1, 0)):                                             # V and b* on opposite sides of J
        i, t = w.hidx[h], len(h)
        on = w.pid[:, t] == i
        e = (w.SS[on, t] ** 2).sum(1)
        V, bstar = (w.p[on] @ R[on]) / w.p[on].sum(), (w.p[on] * e) @ R[on] / (w.p[on] @ e)
        assert (V - J) * (bstar - J) < 0 and abs(V - bstar) > 0.5


if __name__ == "__main__":
    test_e11_adversary_certificate()
    w, G = _e11_World(2, 3, lg=_E11_ADV_LG), 8
    R = np.array(_E11_ADV_R)
    loo = _e11_closed_risk(w, G, R, INF).sum()
    for k in (0.0, 1.0, 2.0, 4.0, 8.0, 32.0):
        print(f"k = {k:5.1f}: MSE / MSE_LOO = {_e11_closed_risk(w, G, R, k).sum() / loo:.4f}")
    print("KILL CONFIRMED: node-credibility tree TD with k = 2 loses 29.85 % to LOO on this exact instance (tree TD: > 90 %)")

```
