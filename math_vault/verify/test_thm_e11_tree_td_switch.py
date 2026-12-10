"""Gate-2 machine verification for THM-E11 — node-credibility shrinkage for prefix-tree TD (impl/e11_tree_td_switch.py).

Merged by coordinator math-swarm-3-stochastic-dynamical from self-contained part files (sources in the PART banners).
Theory part: exact enumeration and closed-form risk (< 1e-11), exact adversary certificate; implementation part: naive
per-step oracle (< 1e-11), enumeration unbiasedness (< 1e-12), bitwise tau_g-freeness in b64/b32/e7/f7, (1,8,7) bound.
Run: pytest -q verify/test_thm_e11_tree_td_switch.py
"""
from __future__ import annotations


# ====================================================================================================
# PART [e11t]  (merged from scratch/coord-3/wave4/e11/test_e11_switch.py)
# ====================================================================================================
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
    ok, pis = pi > 0, np.where(pi > 0, pi, 1.0)                           # pi(h) = 0 histories contribute 0 (cx4)
    V, R2, a, cc, kap = (np.where(ok, x / pis, 0.0) for x in (V, R2, a, cc, kap))
    mu2 = np.where(ok, ((mu / pis[:, None]) ** 2).sum(1), 0.0)
    pi = np.clip(pi, 0, 1)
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


def _e11_plugin_weights(pid, R, k_min):
    """Data-driven per-node credibility from the OTHER samples (nonlinear in R): sig2 = pooled within variance of the
    others around b_in / b_out, tau2 = max(0, (b_in - b_out)^2 - sig2 (1/n + 1/m)), Z = n/(n + max(sig2/tau2, k_min))
    (tau2 = 0 -> LOO), BLUP weights, ancestor fallback."""
    N, G, T = pid.shape
    a = pid >= 0
    E = (pid[:, :, None, :] == pid[:, None, :, :]) & a[:, :, None, :] & a[:, None, :, :]
    E = (np.moveaxis(E, 3, 1) & ~np.eye(G, dtype=bool)).astype(float)
    oth = 1.0 - np.eye(G)
    W = np.empty_like(E)
    W[:, 0] = oth / (G - 1)
    R1, R2 = R[:, None, :], (R * R)[:, None, :]
    for t in range(1, T):
        e = E[:, t]
        out = oth - e
        n, m = e.sum(-1), out.sum(-1)
        S1, S2, O1, O2 = (e * R1).sum(-1), (e * R2).sum(-1), (out * R1).sum(-1), (out * R2).sum(-1)
        bi, bo = S1 / np.maximum(n, 1), O1 / np.maximum(m, 1)
        dfw = np.maximum(n - 1, 0) + np.maximum(m - 1, 0)
        sig2 = np.where(dfw > 0, (np.maximum(S2 - S1 * bi, 0) + np.maximum(O2 - O1 * bo, 0)) / np.maximum(dfw, 1), 0)
        ok = (n >= 1) & (m >= 1)
        tau2 = np.where(ok, np.maximum((bi - bo) ** 2 - sig2 * (1 / np.maximum(n, 1) + 1 / np.maximum(m, 1)), 0), 0)
        kh = np.maximum(np.where(tau2 > 0, sig2 / np.where(tau2 > 0, tau2, 1.0), np.inf), k_min)
        Z = np.where(ok & np.isfinite(kh), n / (n + np.where(np.isfinite(kh), kh, 1.0)), 0.0)
        zb = 1 - Z
        D = n * zb + m
        wi = np.where(n >= 1, Z / np.maximum(n, 1) + zb * zb / np.where(D > 0, D, 1), 0)
        wo = np.where(D > 0, zb / np.where(D > 0, D, 1), 0)
        W[:, t] = np.where((n >= 1)[..., None], e * wi[..., None] + out * wo[..., None], W[:, t - 1])
    return W


def test_e11_reward_reading_plugin_is_exact_but_not_safe():
    """The per-node plug-in k_hat = sig2/tau2 from the OTHER samples' variance decomposition reads rewards (nonlinear)
    but only tau_{-g}: exactly unbiased (< 1e-11).  It is NOT a safe default: on the pinned G = 8 adversary it gives
    1.88x LOO (no floor) / 1.46x (k_hat >= 1) vs 1.30x for fixed k = 2 (exhaustive multiset enumeration, PART_E11
    §6c; too slow to repeat here)."""
    for seed, G in ((0, 3), (6, 4)):
        w = _e11_World(2, 2, seed=seed, scale=1.5)
        idx, pr = _e11_tuples(w, G)
        pid = w.pid[idx]
        SS = w.SS[idx] * (pid >= 0)[..., None]
        for R in _e11_tables(w, np.random.default_rng(seed)).values():
            Rs = R[idx]
            for k_min in (0.0, 1.0):
                b = np.einsum("ntgj,nj->ntg", _e11_plugin_weights(pid, Rs, k_min), Rs)
                gh = np.einsum("ntg,ngtd->nd", (Rs[:, None, :] - b) * (pid >= 0).transpose(0, 2, 1), SS) / G
                assert np.abs(pr @ gh - w.grad(R)).max() < 1e-11


def _e11_cred_weights_kfun(w, idx, kfun):
    """BLUP weights with a per-(sample, step) k = kfun(t, n, same, tok) (ancestor fallback)."""
    pid = w.pid[idx]
    N, G, T = pid.shape
    tokT = -np.ones((w.T, w.Lmax), np.int64)
    for i, tr in enumerate(w.trajs):
        tokT[i, :len(tr)] = tr
    tok = tokT[idx]                                                        # (N, G, Lmax)
    a = pid >= 0
    E = (pid[:, :, None, :] == pid[:, None, :, :]) & a[:, :, None, :] & a[:, None, :, :]
    E = np.moveaxis(E, 3, 1)                                               # (N, T, G, G) incl. self
    oth = 1.0 - np.eye(G)
    W = np.empty(E.shape)
    W[:, 0] = oth / (G - 1)
    for t in range(1, T):
        e = (E[:, t] & ~np.eye(G, dtype=bool)).astype(float)
        out = oth - e
        n, m = e.sum(-1), out.sum(-1)
        k = kfun(t, n, E[:, t], tok[:, :, t])
        zb = k / (n + k)
        D = n * zb + m
        wi = np.where(n >= 1, 1.0 / (n + k) + zb * zb / np.where(D > 0, D, 1), 0)
        wo = np.where(D > 0, zb / np.where(D > 0, D, 1), 0)
        W[:, t] = np.where((n >= 1)[..., None], e * wi[..., None] + out * wo[..., None], W[:, t - 1])
    return W


def test_e11_k_invariant_counts_and_history_depth_ok_radix_structure_biased():
    """cx4's KILL of the over-broad 'structural per-node k' paraphrase (PART_E11 §2/§7), in the per-step form.
    k may depend on cnt(h) = 1 + #others sharing g's history, on the history depth |h| = t (prefix-measurable) and
    on exogenous data: exact.  k = 1 + #distinct next tokens at h among the samples sharing it (= #children of the
    radix node u read by the first token) counts g's OWN current token -> not (z_{g,<t}, tau_{-g})-measurable ->
    biased (cx4, through impl/e11: up to 1.4e-2 relative; also lower-node depth and leaf status)."""
    w, G = _e11_World(2, 2, seed=0, scale=1.5), 4
    idx, pr = _e11_tuples(w, G)
    SS = w.SS[idx] * (w.pid[idx] >= 0)[..., None]
    alive = (w.pid[idx] >= 0).transpose(0, 2, 1)
    R = (w.first == 0).astype(float)
    Rs = R[idx]
    nchild = lambda t, n, same, tok: np.array([[len({tok[i, j] for j in range(G) if same[i, g, j]})
                                                for g in range(G)] for i in range(len(tok))], float)
    rel = {}
    for name, kf in (("counts", lambda t, n, same, tok: 0.5 * (n + 1)),
                     ("history depth", lambda t, n, same, tok: 1.0 + t + 0 * n),
                     ("children (reads own token)", lambda t, n, same, tok: 1.0 + nchild(t, n, same, tok))):
        b = np.einsum("ntgj,nj->ntg", _e11_cred_weights_kfun(w, idx, kf), Rs)
        gh = np.einsum("ntg,ngtd->nd", (Rs[:, None, :] - b) * alive, SS) / G
        rel[name] = np.linalg.norm(pr @ gh - w.grad(R)) / np.linalg.norm(w.grad(R))
    assert rel["counts"] < 1e-11 and rel["history depth"] < 1e-11, rel
    assert rel["children (reads own token)"] > 1e-4, rel


def test_e11_closed_form_with_zero_probability_actions():
    """cx4: exact zero action probabilities create pi(h) = 0 histories; the closed form must give r_h = 0 there (no
    NaN) and still equal the enumeration."""
    lg = np.random.default_rng(5).standard_normal((3, 3))
    lg[0, 1] = -np.inf                                                     # token 1 at the root is impossible
    lg[1, 2] = -np.inf                                                     # STOP impossible after token 0
    w, G = _e11_World(2, 2, lg=lg), 3
    assert (w.p == 0).any()
    R = np.random.default_rng(1).random(w.T)
    for k in (0.0, 2.0):
        Q, _, _ = _e11_exact_Q(w, G, "credL", k=k)
        Ql, _, _ = _e11_exact_Q(w, G, "loo")
        cf, cl = _e11_closed_risk(w, G, R, k), _e11_closed_risk(w, G, R, INF)
        assert np.all(np.isfinite(cf)) and np.all(np.isfinite(cl))
        assert abs(R @ Q @ R - cf.sum()) < 1e-11 * (R @ Q @ R) and abs(R @ Ql @ R - cl.sum()) < 1e-11 * (R @ Ql @ R)


def test_e11_crossfit_k_selection_exclusive_exact_inclusive_biased():
    """F2 (batch k by unbiased risk-difference minimisation): k_hat_q = argmin_k sum_{q' != q} |ghat_{q'}(k)|^2 reads
    other contexts only -> exactly unbiased (joint exact enumeration of two contexts).  Including the context's own
    |ghat_q(k)|^2 in the criterion makes k_hat read tau_q -> biased (4.6e-4 relative here).  (In floating point, form the exclusive sums with
    prefix/suffix scans, not total - own.)"""
    G, grid = 3, (0.5, 2.0, INF)
    w1, w2 = _e11_World(2, 2, seed=11, scale=1.5), _e11_World(2, 2, seed=12, scale=1.5)
    R1, R2 = (w1.first == 0).astype(float), ((w2.last + w2.L) % 2 == 0).astype(float)
    def per_k(w, R):
        idx, pr = _e11_tuples(w, G)
        gs = np.stack([np.einsum("ndi,i->nd", _e11_coef(w, idx, _e11_weights(w.pid[idx], "loo") if k == INF else
                                                  _e11_weights(w.pid[idx], "cred", k=k)), R) for k in grid], 1)
        return gs, (gs ** 2).sum(-1), pr                                    # (n, K, d), (n, K), (n,)
    g1, s1, p1 = per_k(w1, R1)
    _, s2, p2 = per_k(w2, R2)
    excl = np.argmin(s2, 1)                                                 # depends on context 2 only
    E_ex = np.einsum("m,n,nmd->d", p2, p1, g1[:, excl])
    incl = np.argmin(s1[:, None, :] + s2[None, :, :], -1)                  # (n1, n2): reads context 1's own data
    E_in = np.einsum("m,n,nmd->d", p2, p1, np.take_along_axis(g1[:, None, :, :], incl[..., None, None], 2)[:, :, 0])
    gJ = w1.grad(R1)
    assert np.linalg.norm(E_ex - gJ) < 1e-11 * np.linalg.norm(gJ)
    assert np.linalg.norm(E_in - gJ) > 1e-4 * np.linalg.norm(gJ)            # measured 4.6e-4 relative


# ====================================================================================================
# PART [e11i]  (merged from scratch/coord-3/wave4/build/test_impl_e11.py)
# ====================================================================================================
"""Gate-2 tests for impl/e11_tree_td_switch.py against naive binary64 loop oracles and exact enumeration (self-contained
helpers adapted from scratch/coord-3/wave3/e9/test_e9_toolkit.py).  Target < 4 s.
Run: pytest -q scratch/coord-3/wave4/build/test_impl_e11.py
"""

import itertools
import os
import sys

import numpy as np
import pytest


def _impl_dir():
    d = os.path.dirname(os.path.abspath(__file__))
    while d != os.path.dirname(d):
        if os.path.isfile(os.path.join(d, "impl", "e11_tree_td_switch.py")):
            return os.path.join(d, "impl")
        d = os.path.dirname(d)
    raise RuntimeError("impl/ not found")


sys.path.insert(0, _impl_dir())
import e11_tree_td_switch as S  # noqa: E402
import e9_estimator_toolkit as T  # noqa: E402

TOL = 1e-11
STOP = 99
FMTS = ["b64", "b32", "e7", "f7"]


# ----------------------------------------------------------------------------------------------- helpers
def forest(groups):
    """groups: list of (seqs, rewards) -> radix forest in pre-order (parent, seg, leaf, R, tok0, edges)."""
    parent, seg, leaf, R, tok0, edges = [], [], [], [], [], []
    for seqs, rew in groups:
        trie = {"ch": {}, "ids": []}
        base = len(leaf)
        for i, s in enumerate(seqs):
            nd = trie
            for z in s:
                nd = nd["ch"].setdefault(z, {"ch": {}, "ids": []})
            nd["ids"].append(base + i)
        leaf.extend([None] * len(seqs))
        R.extend(rew)
        parent.append(-1), seg.append(0), tok0.append(0), edges.append([])

        def rec(nd, p, depth, hist):
            for z in sorted(nd["ch"]):
                c, chain, h = nd["ch"][z], [(hist, z)], hist + (z,)
                while len(c["ch"]) == 1 and not c["ids"]:
                    (z2, c), = c["ch"].items()
                    chain.append((h, z2))
                    h = h + (z2,)
                v = len(parent)
                parent.append(p), seg.append(len(chain)), tok0.append(depth), edges.append(chain)
                for i in c["ids"]:
                    leaf[i] = v
                rec(c, v, depth + len(chain), h)

        rec(trie, len(parent) - 1, 0, ())
    return np.array(parent), np.array(seg), np.array(leaf), np.array(R, float), np.array(tok0), edges


def rand_groups(rng, B, Gmax=9, real=True):
    groups = []
    for _ in range(B):
        G, K, Lm = int(rng.integers(1, Gmax + 1)), int(rng.integers(2, 4)), int(rng.integers(1, 6))
        seqs = [tuple(rng.integers(0, K, int(rng.integers(0, Lm + 1)))) + (STOP,) for _ in range(G)]
        rew = rng.random(G) if real else (rng.random(G) < 0.5).astype(float)
        groups.append((seqs, list(rew)))
    return groups


def unpack(pairs, tok0, seg, ref):
    pg, pv, Af, Ar = pairs
    mine = [np.full(len(r), np.nan) for r in ref]
    for g, v, a, b in zip(pg, pv, Af, Ar):
        mine[g][tok0[v]] = a
        mine[g][tok0[v] + 1:tok0[v] + seg[v]] = b
    return mine


class Tab:
    """Tabular softmax: tokens 0..K-1, STOP; free logits per history; trajectories end at STOP or L_max."""

    def __init__(self, K=2, Lmax=3, seed=0, scale=1.0):
        rng = np.random.default_rng(seed)
        self.hist = [h for l in range(Lmax) for h in itertools.product(range(K), repeat=l)]
        self.hid = {h: i for i, h in enumerate(self.hist)}
        self.A, self.d = K + 1, len(self.hist) * (K + 1)
        lg = scale * rng.standard_normal((len(self.hist), K + 1))
        self.P = np.exp(lg) / np.exp(lg).sum(1, keepdims=True)
        full = [h + (z,) for h in self.hist if len(h) == Lmax - 1 for z in range(K)]
        self.trajs = [h + (K,) for h in self.hist] + full
        self.p = np.array([np.prod([self.P[self.hid[t[:s]], t[s]] for s in range(len(t))]) for t in self.trajs])
        self.S = np.array([sum(self.s(t[:s], t[s]) for s in range(len(t))) for t in self.trajs])

    def s(self, h, z):
        v = np.zeros(self.d)
        i = self.hid[h]
        v[i * self.A:(i + 1) * self.A] -= self.P[i]
        v[i * self.A + z] += 1.0
        return v


def naive_cred(groups, k, b_root=None, kfun=None):
    """Spec (e11-theorist) by loops, per (sample, step), in the SUM form: t = 0: b0; t >= 1 with n >= 1 others sharing
    z_{g,<t}: zb = k/(n+k), D = n zb + m, b = X_in (1/(n+k) + zb^2/D) + X_out zb/D + zb (b0 - LOO) (k = 0: X_in/n;
    k = inf: b0); nobody shares: carry.  kfun(cnt) gives a per-node k from the node count cnt = n + 1."""
    out, kk = [], 0
    for seqs, rew in groups:
        G = len(seqs)
        for g, s in enumerate(seqs):
            X0 = sum(rew[j] for j in range(G) if j != g)
            loo = X0 / (G - 1) if G > 1 else 0.0
            b0 = b_root[kk + g] if b_root is not None else loo
            row, b = [], b0
            for t in range(len(s)):
                oth = [j for j in range(G) if j != g and len(seqs[j]) > t and seqs[j][:t] == s[:t]]
                if t > 0 and oth:
                    n, m, Xin = len(oth), G - 1 - len(oth), sum(rew[j] for j in oth)
                    kt = kfun(n + 1) if kfun is not None else k
                    if kt == 0:
                        b = Xin / n
                    elif not np.isfinite(kt):
                        b = b0
                    else:
                        zb = kt / (n + kt)
                        D = n * zb + m
                        b = Xin * (1 / (n + kt) + zb * zb / D) + (X0 - Xin) * zb / D + zb * (b0 - loo)
                row.append(rew[g] - b)
            out.append(row)
        kk += G
    return out


def _kfun(c):
    return 0.5 + (c % 3)                                              # structural per-node k (from counts only)


def _knode(par, leaf):
    cnt = np.bincount(leaf, minlength=len(par)).astype(float)
    for v in range(len(par) - 1, -1, -1):
        if par[v] >= 0:
            cnt[par[v]] += cnt[v]
    return _kfun(cnt)


# ----------------------------------------------------------------------------------------------- oracle parity
@pytest.mark.parametrize("k", [0.5, 2.0, 7.0, "node"])
@pytest.mark.parametrize("real", [True, False])
def test_cred_matches_naive_loop_and_node_form(k, real):
    rng = np.random.default_rng(3 + real)
    worst = 0.0
    for trial in range(20):
        groups = rand_groups(rng, int(rng.integers(1, 6)), Gmax=12, real=real)
        par, seg, leaf, R, tok0, _ = forest(groups)
        b_root = rng.random(len(R)) if trial % 2 else None
        kk = _knode(par, leaf) if k == "node" else k
        cf, cr, pairs = S.tree_td_cred(par, leaf, R, kk, b_root, g_min=0)
        ref = naive_cred(groups, k, b_root, _kfun if k == "node" else None)
        worst = max(worst, max((np.abs(m - np.array(r)).max(initial=0.0)
                                for m, r in zip(unpack(pairs, tok0, seg, ref), ref)), default=0.0))
        G = np.concatenate([[len(s)] * len(s) for s, _ in groups])
        pg, pv, Af, Ar = pairs
        worst = max(worst, np.abs(np.bincount(pv, Af / G[pg], len(par)) - cf).max(),
                    np.abs(np.bincount(pv, Ar / G[pg], len(par)) - cr).max())
    assert worst < TOL


def test_k0_bitwise_impl_e9_and_kinf_is_root_baseline():
    """(a) scalar k = 0 and an all-zero per-node k: impl/e9 tree_td bit for bit (pairs and cf; cr where e9's applies);
    (b) k = inf / NaN: A = R - b_root on every token, bitwise (default b_root: LOO)."""
    rng = np.random.default_rng(7)
    groups = rand_groups(rng, 30, real=True)
    par, seg, leaf, R, tok0, _ = forest(groups)
    br = rng.random(len(R))
    for fmt in FMTS:
        for b_root in (None, br):
            ref = T.tree_td(par, leaf, R, b_root, fmt)
            out = S.tree_td_cred(par, leaf, R, 0.0, b_root, fmt, g_min=0)
            assert all(x.tobytes() == y.tobytes() for x, y in zip(ref[:2] + ref[2], out[:2] + out[2]))
            out0 = S.tree_td_cred(par, leaf, R, np.zeros(len(par)), b_root, fmt, g_min=0)
            assert all(x.tobytes() == y.tobytes() for x, y in zip((ref[0],) + ref[2], (out0[0],) + out0[2]))
            cnt1 = np.bincount(leaf, minlength=len(par)) == 1
            assert out0[1][cnt1 & (par >= 0)].tobytes() == ref[1][cnt1 & (par >= 0)].tobytes()
            store, op = S.fmt_ops(fmt)
            pg, pv, bF, bR = T.tree_pairs(par, leaf, R, b_root, fmt)[:4]
            root_b = bF[par[par[pv]] < 0]                              # per-sample root baseline of impl/e9
            b0 = np.zeros(len(R))
            b0[pg[par[par[pv]] < 0]] = root_b
            for kinf in (np.inf, np.nan):
                _, _, (qg, qv, Af, Ar) = S.tree_td_cred(par, leaf, R, kinf, b_root, fmt, g_min=0)
                want = op(store(R)[qg] - b0[qg]).astype(T.DT[fmt])
                assert Af.tobytes() == want.tobytes() and Ar.tobytes() == want.tobytes()
    with pytest.raises(ValueError):
        S.tree_td_cred(par, leaf, R, -1.0)


# ----------------------------------------------------------------------------------------------- exactness
def _enum(m, G, R, multisets):
    """Ordered G-tuples (weight prod p) or multisets (weight multinomial x prod p; the estimator is symmetric in the
    samples, so both give the same expectation)."""
    T = len(m.trajs)
    if multisets:
        tup = list(itertools.combinations_with_replacement(range(T), G))
        fac = [1, 1, 2, 6, 24]
        w = np.array([fac[G] / np.prod([fac[c] for c in np.unique(x, return_counts=True)[1]]) * np.prod(m.p[list(x)])
                      for x in tup])
    else:
        tup = list(itertools.product(range(T), repeat=G))
        w = np.array([np.prod(m.p[list(t)]) for t in tup])
    return tup, w, forest([([m.trajs[i] for i in t], [R[i] for i in t]) for t in tup])


@pytest.mark.parametrize("G", [2, 3])
def test_cred_exactly_unbiased_by_enumeration(G):
    """(c) E[(1/G) sum_pairs Af s(first) + Ar s(rest)] = grad J exactly (G = 2: all ordered tuples; G = 3: all
    multisets), k in {0.5, 2, 7, per-node COUNT-based k[w] = f(cnt[w])}, b_root in {LOO, 0.2 + 0.7 LOO^2}, real R."""
    m = Tab(2, 3, seed=3)
    R = np.random.default_rng(4).random(len(m.trajs))
    gJ = (m.p * R) @ m.S
    tup, wq, (par, seg, leaf, Rf, tok0, edges) = _enum(m, G, R, multisets=G > 2)
    assert abs(wq.sum() - 1) < 1e-12
    SF = np.array([m.s(*e[0]) if e else np.zeros(m.d) for e in edges])            # first-token score of each edge
    SR = np.array([sum((m.s(h, z) for h, z in e[1:]), np.zeros(m.d)) for e in edges])
    Rg = Rf.reshape(-1, G)
    loo = (Rg.sum(1, keepdims=True) - Rg) / (G - 1)
    w = np.repeat(wq, G)
    for k in (0.5, 2.0, 7.0, _knode(par, leaf)):
        for b_root in (None, (0.2 + 0.7 * loo ** 2).ravel()):
            _, _, (pg, pv, Af, Ar) = S.tree_td_cred(par, leaf, Rf, k, b_root, g_min=0)
            Eg = ((w[pg] * Af)[:, None] * SF[pv] + (w[pg] * Ar)[:, None] * SR[pv]).sum(0) / G
            assert np.abs(Eg - gJ).max() < 1e-12


def test_structural_k_breaks_exactness_count_k_does_not():
    """Negative pin (cx4, kills/KILL-E11-structural-k.md): further tokens of the edge u -> v read k[v] of the LOWER
    node, whose token depth / #children depend on g's own continuation.  Exact multiset enumeration (G = 3, real R):
    relative bias 1.7e-15 for k = f(cnt), 2.4e-3 for k = 1 + depth, 7.5e-3 for k = 1 + #children."""
    m = Tab(2, 3, seed=3)
    R = np.random.default_rng(4).random(len(m.trajs))
    gJ = (m.p * R) @ m.S
    tup, wq, (par, seg, leaf, Rf, tok0, edges) = _enum(m, 3, R, multisets=True)
    SF = np.array([m.s(*e[0]) if e else np.zeros(m.d) for e in edges])
    SR = np.array([sum((m.s(h, z) for h, z in e[1:]), np.zeros(m.d)) for e in edges])
    w = np.repeat(wq, 3)
    nch = np.bincount(par[par >= 0], minlength=len(par))
    for k, lo, hi in ((_kfun, 0.0, 1e-12), (1.0 + tok0 + seg, 2e-3, 3e-3), (1.0 + nch, 7e-3, 8e-3)):
        _, _, (pg, pv, Af, Ar) = S.tree_td_cred(par, leaf, Rf, k, g_min=0)
        Eg = ((w[pg] * Af)[:, None] * SF[pv] + (w[pg] * Ar)[:, None] * SR[pv]).sum(0) / 3
        assert lo <= np.linalg.norm(Eg - gJ) / np.linalg.norm(gJ) <= hi


@pytest.mark.parametrize("fmt", FMTS)
def test_baselines_never_read_own_reward(fmt):
    """Changing R_g leaves every baseline of g (first and further tokens) bitwise unchanged, scalar and per-node k."""
    rng = np.random.default_rng(31)
    groups = [g for g in rand_groups(rng, 25, Gmax=9, real=True) if len(g[0]) >= 2]
    par, seg, leaf, R, tok0, _ = forest(groups)
    for k in (2.0, _knode(par, leaf)):
        pg, pv, bF, bR = S.cred_pairs(par, leaf, R, k, fmt=fmt, g_min=0)[:4]
        for g in rng.choice(len(R), 10, replace=False):
            R2 = R.copy()
            R2[g] = rng.random() * 1e3
            _, _, bF2, bR2 = S.cred_pairs(par, leaf, R2, k, fmt=fmt, g_min=0)[:4]
            mine = pg == g
            assert bF[mine].tobytes() == bF2[mine].tobytes() and bR[mine].tobytes() == bR2[mine].tobytes()
            assert np.abs(bF2[~mine] - bF[~mine]).max() > 0


U_FMT = {"b32": (2.0 ** -24, 2.0 ** -24), "e7": (2.0 ** -24, 2.0 ** -8), "f7": (2.0 ** -8, 2.0 ** -8)}  # (u_op, u_s)


@pytest.mark.parametrize("fmt", ["b32", "e7", "f7"])
def test_low_precision_parity_derived_bound(fmt):
    """Reference: binary64 on the SAME stored rewards R~ = store(R) >= 0 and the same b_root >= 0.  V_w, LOO_g are sums
    of nonnegatives through <= k_s = Dmax + 2 ceil(log2 Gmax) + 1 roundings (inside-outside + path, FP-E2 P4), one
    division, one store: rel. err eps1 = (1 + gamma_{k_s})(1 + u_op)(1 + u_s) - 1 (b_root: u_s).  b is a CONVEX mix
    (weights from counts and k, identical in both) stored once: |b^ - b| <= eps2 b, eps2 = (1 + eps1)(1 + u_s) - 1.
    A^ = op(R~ - b^): |A^ - A| <= eps2 b + u_op (|A| + eps2 b).  No fudge factor."""
    u_op, u_s = U_FMT[fmt]
    rng = np.random.default_rng(41)
    groups = rand_groups(rng, 40, Gmax=16, real=True)
    par, seg, leaf, R, tok0, _ = forest(groups)
    store = S.fmt_ops(fmt)[0]
    Rt, br = store(R), store(rng.random(len(R)))
    depth = np.zeros(len(par), int)
    for v in range(len(par)):
        depth[v] = 0 if par[v] < 0 else depth[par[v]] + 1
    ks = int(depth.max()) + 2 * int(np.ceil(np.log2(16))) + 1
    gam = ks * u_op / (1 - ks * u_op)
    e1 = (1 + gam) * (1 + u_op) * (1 + u_s) - 1
    e2 = (1 + e1) * (1 + u_s) - 1
    worst = 0.0
    for k, b_root in ((2.0, None), (0.7, br), (_knode(par, leaf), br)):
        p64, plo = S.cred_pairs(par, leaf, Rt, k, b_root, g_min=0), S.cred_pairs(par, leaf, R, k, b_root, fmt, g_min=0)
        a64 = S.tree_td_cred(par, leaf, Rt, k, b_root, g_min=0)[2]
        alo = S.tree_td_cred(par, leaf, R, k, b_root, fmt, g_min=0)[2]
        for b, bl, A, Al in ((p64[2], plo[2], a64[2], alo[2]), (p64[3], plo[3], a64[3], alo[3])):
            assert np.all(np.abs(bl - b) <= e2 * b + 1e-15)
            Al = np.asarray(Al, np.float64)
            assert np.all(np.abs(Al - A) <= e2 * b + u_op * (np.abs(A) + e2 * b) + 1e-15)
            worst = max(worst, (np.abs(bl - b) / np.maximum(e2 * b, 1e-300)).max())
    assert worst > 0.05                                               # the bound is tight, not vacuous


@pytest.mark.parametrize("fmt", FMTS)
def test_edge_cases_empty_singleton_identical(fmt):
    """Zero-node forest, roots without samples, G = 1 contexts (baseline 0 = impl/e9 fill, A = R), an identical-sequence
    group (one radix node carries the shared chain: cr != 0 for k > 0, = sum of the pair advantages), ragged mix."""
    dt = T.DT[fmt]
    for k in (0.0, 2.0, np.inf):
        for par, leaf in [(np.zeros(0, int), np.zeros(0, int)), (np.array([-1, -1]), np.zeros(0, int))]:
            cf, cr, (pg, pv, Af, Ar) = S.tree_td_cred(par, leaf, np.zeros(0), k, fmt=fmt)
            assert pg.size == 0 and Af.dtype == dt and cf.size == len(par)
        groups = [([(0, 1, STOP)], [0.7]), ([(0, STOP), (1, STOP), (0, 1, STOP)], [0.0, 1.0, 0.5]),
                  ([(1, STOP)], [0.2]),
                  ([(2, 2, 2, STOP)] * 4, [0.0, 1.0, 1.0, 0.0])]
        par, seg, leaf, R, tok0, _ = forest(groups)
        cf, cr, pairs = S.tree_td_cred(par, leaf, R, k, fmt=fmt, g_min=0)
        Af = np.asarray(pairs[2], np.float64)
        single = np.isin(pairs[0], [0, 4])                       # the two G = 1 contexts: A = R exactly
        assert np.array_equal(Af[single], S.fmt_ops(fmt)[0](R)[pairs[0][single]])
        assert np.all(np.isfinite(cf)) and np.all(np.isfinite(cr)) and cf.dtype == dt
        if fmt == "b64":
            ref = naive_cred(groups, k)
            assert max(np.abs(m - np.array(r)).max() for m, r in zip(unpack(pairs, tok0, seg, ref), ref)) < TOL
    groups = [([(0, 0, 0, STOP), (0, 0, 0, STOP), (1, STOP), (1, STOP)], [1.0, 0.0, 1.0, 1.0])]
    par, seg, leaf, R, tok0, _ = forest(groups)
    v = int(np.flatnonzero((par == 0) & (seg == 4))[0])          # shared chain 0,0,0,STOP: 3 unary steps
    assert T.tree_td(par, leaf, R)[1][v] == 0 and abs(S.tree_td_cred(par, leaf, R, 2.0, g_min=0)[1][v]) > 1e-3


@pytest.mark.parametrize("fmt", FMTS)
def test_callable_count_k_equals_count_array(fmt):
    """The safe per-node form: k given as a callable of the node count equals the array k[v] = f(cnt[v]) bitwise
    (kills/KILL-E11-structural-k.md: any other radix-node attribute -- depth, #children, leaf -- breaks exactness)."""
    rng = np.random.default_rng(23)
    par, seg, leaf, R, tok0, _ = forest(rand_groups(rng, 30, Gmax=14, real=True))
    a = S.tree_td_cred(par, leaf, R, _kfun, fmt=fmt, g_min=0)
    b = S.tree_td_cred(par, leaf, R, _knode(par, leaf), fmt=fmt, g_min=0)
    assert all(x.tobytes() == y.tobytes() for x, y in zip(a[:2] + a[2], b[:2] + b[2]))
    with pytest.raises(ValueError):
        S.tree_td_cred(par, leaf, R, lambda c: -c, g_min=0)


def test_g_min_small_groups_are_plain_loo_bitwise():
    """G_MIN_CRED = 8 (default): every token of a group with G < 8 gets the root baseline -- bitwise the k = inf path
    (impl/e9 default LOO, or b_root) -- in every format; groups with G >= 8 are untouched by the guard; for binary R
    the small groups equal impl/e9 advantages (constant LOO) bit for bit (b64 / b32)."""
    rng = np.random.default_rng(17)
    groups = [g for g in rand_groups(rng, 40, Gmax=14, real=True)]
    par, seg, leaf, R, tok0, _ = forest(groups)
    G = np.concatenate([[len(s)] * len(s) for s, _ in groups])
    br = rng.random(len(R))
    for fmt in FMTS:
        for b_root in (None, br):
            _, _, (pg, pv, Af, Ar) = S.tree_td_cred(par, leaf, R, 2.0, b_root, fmt)
            inf = S.tree_td_cred(par, leaf, R, np.inf, b_root, fmt, g_min=0)[2]
            big = S.tree_td_cred(par, leaf, R, 2.0, b_root, fmt, g_min=0)[2]
            small = G[pg] < S.G_MIN_CRED
            assert small.any() and (~small).any()
            for x, a, b in ((Af, inf[2], big[2]), (Ar, inf[3], big[3])):
                assert x[small].tobytes() == a[small].tobytes() and x[~small].tobytes() == b[~small].tobytes()
    Rb = (rng.random(len(R)) < 0.5).astype(float)
    gid = np.repeat(np.arange(len(groups)), [len(s) for s, _ in groups])
    for fmt in ("b64", "b32"):
        _, _, (pg, pv, Af, Ar) = S.tree_td_cred(par, leaf, Rb, 2.0, fmt=fmt)
        loo = T.advantages(Rb, gid, fmt=fmt)
        small = G[pg] < S.G_MIN_CRED
        assert Af[small].tobytes() == loo[pg[small]].tobytes() and Ar[small].tobytes() == loo[pg[small]].tobytes()


_ADV_LG = [[2.408721, 2.488287, -1.255804], [-1.187905, 1.874746, -1.465161], [2.709984, -0.932464, -0.142103],
           [-0.877911, 0.373443, 2.892523], [0.579851, 4.37545, 1.279834], [4.926908, -4.847475, 2.633039],
           [-0.347531, -4.409243, 2.550473]]                    # e11-theorist's adversary (_E11_ADV_LG / _E11_ADV_R)
_ADV_R = [0.480825, 0.812913, 0.176761, 0.8107, 0.843837, 0.145622, 0.178896, 0.666157, 0.671077, 0.84385, 0.0, 1.0,
          0.148676, 0.326782, 0.331438]


def test_worst_case_adversary_pinned():
    """Not a no-regression rule.  e11-theorist's adversary (K = 2, Lmax = 3; 1.2985x LOO at G = 8, closed form), here at
    G = 4 by exact enumeration of all 3060 multisets through THIS impl: MSE / MSE_LOO = 1.0845302 (k = 2), 1.0439641
    (k = 4), 1.5507220 (tree_td, k = 0) -- equal to e11-theorist's independent ordered-tuple quadratic form
    (_e11_exact_Q, rule "cred") to 2e-13."""
    m = Tab(2, 3)
    lg = np.asarray(_ADV_LG)
    m.P = np.exp(lg - lg.max(1, keepdims=True))
    m.P /= m.P.sum(1, keepdims=True)
    m.p = np.array([np.prod([m.P[m.hid[t[:s]], t[s]] for s in range(len(t))]) for t in m.trajs])
    m.S = np.array([sum(m.s(t[:s], t[s]) for s in range(len(t))) for t in m.trajs])
    R, G = np.array(_ADV_R), 4
    ms = list(itertools.combinations_with_replacement(range(len(m.trajs)), G))
    wt = np.array([24.0 / np.prod([np.prod(np.arange(1, c + 1)) for c in np.unique(x, return_counts=True)[1]])
                   * np.prod(m.p[list(x)]) for x in ms])
    par, seg, leaf, Rf, tok0, edges = forest([([m.trajs[i] for i in x], [R[i] for i in x]) for x in ms])
    SF = np.array([m.s(*e[0]) if e else np.zeros(m.d) for e in edges])
    SR = np.array([sum((m.s(h, z) for h, z in e[1:]), np.zeros(m.d)) for e in edges])
    gJ = (m.p * R) @ m.S

    def mse(k):
        _, _, (pg, pv, Af, Ar) = S.tree_td_cred(par, leaf, Rf, k, g_min=0)
        gh = np.zeros((len(ms), m.d))
        np.add.at(gh, pg // G, (Af[:, None] * SF[pv] + Ar[:, None] * SR[pv]) / G)
        return wt @ ((gh - gJ) ** 2).sum(1)

    assert abs(wt.sum() - 1) < 1e-12
    loo = mse(np.inf)
    for k, want in ((2.0, 1.0845301519103387), (4.0, 1.0439641392436982), (0.0, 1.5507220381872768)):
        assert abs(mse(k) / loo - want) < 1e-10
    _, _, (pg, pv, Af, Ar) = S.tree_td_cred(par, leaf, Rf, 2.0)      # default g_min = 8: G = 4 is plain LOO
    assert np.all(Af == Ar) and np.array_equal(Af, S.tree_td_cred(par, leaf, Rf, np.inf, g_min=0)[2][2])
