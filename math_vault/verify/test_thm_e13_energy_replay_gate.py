"""Gate-2 machine verification for THM-E13 — energy-aware IS-corrected selection and bias-budgeted gate (impl/e13).

Merged by coordinator math-swarm-3-stochastic-dynamical from self-contained part files (sources in the PART banners).
Theory part: exact enumeration and closed forms; implementation part: Hansen-Hurwitz over all N^m outcomes, priority-
sampling identities, pathwise gate bound on every enumerated outcome, bit-identical guards at N = 1024..32768.
Run: pytest -q verify/test_thm_e13_energy_replay_gate.py
"""
from __future__ import annotations


# ====================================================================================================
# PART [e13t]  (merged from scratch/coord-3/wave4/e13/test_e13_priority_gate.py)
# ====================================================================================================
"""E13 -- energy-aware IS-corrected replay priority and bias-budgeted entropy gate (PART_E13.md): machine verification.

Self-contained.  Exact enumeration in binary64 (identities < 1e-11) except where a test says MC (fixed seed, z-bounded) or
quadrature.  Target 1: Hansen-Hurwitz / priority-sampling unbiasedness and exact variances, optimality of q ~ |X|,
Kantorovich and defensive-mixture bounds, information bound and log-normal law, pool-average factorisation, tabular
energy = |S|^2.  Target 2: pathwise / expectation / MSE bounds of the budget gate, the exact K = 2 trade-off identity,
the flat-reward impossibility, regression of the cx3 numbers.
"""
import itertools
import math

import numpy as np
from scipy import integrate, optimize


# ================================================================================ target 1 helpers
def _e13_q(A, W, w=None, eps=0.1):
    """Selection law of PART_E13 S1: q = (1-eps) pi/sum pi + eps 1{nz}/Nnz, pi = |A w| sqrt(W) (W NaN -> floor only)."""
    A = np.asarray(A, float)
    X0 = A * (1.0 if w is None else np.asarray(w, float))
    nz = np.isfinite(X0) & (X0 != 0)
    if not nz.any():
        return np.zeros(len(A)), nz
    Wc = np.where(np.isfinite(W), np.maximum(W, 0.0), 0.0)
    pi = np.where(nz, np.abs(X0) * np.sqrt(Wc), 0.0)
    S = pi.sum()
    q = np.where(nz, (1 - eps) * pi / S + eps / nz.sum(), 0.0) if (S > 0 and np.isfinite(S)) else nz / nz.sum()
    return q, nz


def _e13_pool(seed, N=5, d=3, zero=True):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=N)
    if zero:
        A[0] = 0.0
    W = np.exp(rng.normal(size=N))
    w = np.exp(0.5 * rng.normal(size=N))
    dirs = rng.normal(size=(N, d))
    S = dirs / np.linalg.norm(dirs, axis=1, keepdims=True) * np.sqrt(W)[:, None]      # |S_j|^2 = W_j
    return A, W, w, (A * w)[:, None] * S


def _e13_hh_enum(X, q, m):
    """Exact mean and E|est - Xbar|^2 of the HH estimator sum_i X_Ji / (N m q_Ji), J_i iid ~ q (all N^m outcomes)."""
    N = len(q)
    xb = X.mean(0)
    mean, sec = np.zeros(X.shape[1]), 0.0
    for J in itertools.product(np.flatnonzero(q > 0), repeat=m):
        J = np.array(J)
        P = np.prod(q[J])
        est = (X[J] / (N * m * q[J])[:, None]).sum(0)
        mean += P * est
        sec += P * np.sum((est - xb) ** 2)
    return mean, sec


def _e13_M(X2, q):
    """Per-draw second moment (1/N^2) sum |X|^2 / q (q a probability vector on the pool)."""
    s = q > 0
    return np.sum(X2[s] / q[s]) / len(X2) ** 2


def _e13_poisson_binom_tail(p, m):
    """P(at least m successes) for independent Bernoulli(p_i)."""
    f = np.zeros(len(p) + 1)
    f[0] = 1.0
    for pi in p:
        f[1:] = f[1:] * (1 - pi) + f[:-1] * pi
        f[0] *= 1 - pi
    return f[m:].sum()


def _e13_priority_varc(q, j, m):
    """Var(c_j) = E[max(0, tau'_j/q_j - 1)] = (1/q_j) int_{q_j}^inf P(tau'_j > t) dt, tau'_j = m-th largest of the
    other priorities q_i/u_i (P(q_i/u_i > t) = min(1, q_i/t)).  Finite iff m >= 2."""
    others = np.delete(q, j)
    f = lambda t: _e13_poisson_binom_tail(np.minimum(1.0, others / t), m)   # noqa: E731
    brk = sorted(set([q[j]] + [x for x in others if x > q[j]]))
    val = sum(integrate.quad(f, a, b, epsabs=1e-14, epsrel=1e-12)[0] for a, b in zip(brk[:-1], brk[1:]))
    val += integrate.quad(f, brk[-1], np.inf, epsabs=1e-14, epsrel=1e-12)[0]
    return val / q[j]


# --------------------------------------------------------------------------- tabular sequence world
class _e13_World:
    """Tokens 0..K-1 + STOP (= K); ends at STOP or after Lmax tokens.  Tabular logits theta[h, a]."""

    def __init__(self, K=2, Lmax=5, seed=0):
        rng = np.random.default_rng(seed)
        self.K, self.A = K, K + 1
        self.hists = [h for l in range(Lmax) for h in itertools.product(range(K), repeat=l)]
        hidx = {h: i for i, h in enumerate(self.hists)}
        self.H = len(self.hists)
        trajs = []
        for h in self.hists:
            trajs.append(h + (K,))
            if len(h) == Lmax - 1:
                trajs.extend(h + (z,) for z in range(K))
        self.T = len(trajs)
        self.L = np.array([len(t) for t in trajs])
        self.Nm = np.zeros((self.T, self.H * self.A))
        for i, t in enumerate(trajs):
            for j in range(len(t)):
                self.Nm[i, hidx[t[:j]] * self.A + t[j]] = 1.0
        self.visit = self.Nm.reshape(self.T, self.H, self.A).sum(2)
        th = 1.5 * rng.normal(size=(self.H, self.A))
        th[:, K] += -1.0 + 0.25 * np.array([len(h) for h in self.hists])
        self.theta = th.ravel()

    def P(self, th):
        x = th.reshape(self.H, self.A)
        e = np.exp(x - x.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    def traj_p(self, th):
        return np.exp(self.Nm @ np.log(self.P(th)).ravel())

    def scores(self, th):
        return self.Nm - (self.visit[:, :, None] * self.P(th)[None]).reshape(self.T, -1)

    def energy(self, th):
        P = self.P(th)
        return self.Nm @ (1 - 2 * P + (P * P).sum(1, keepdims=True)).ravel()


def _e13_trcov(X2, f, prob, mu2):
    """Population TrCov of the IS-corrected priority estimator with unnormalised priority f (density wrt the pool law)."""
    s = f > 0
    assert not np.any(~s & (X2 > 0))
    return np.sum(prob[s] * X2[s] / f[s]) * np.sum(prob[s] * f[s]) - mu2


def _e13_best_gamma(X2, absA, prob, mu2):
    s = absA > 0
    lg = np.log(absA[s])

    def obj(g):
        return (np.log(np.sum(prob[s] * X2[s] * np.exp(-g * lg))) + np.log(np.sum(prob[s] * np.exp(g * lg))))
    r = optimize.minimize_scalar(obj, bounds=(-6, 8), method="bounded", options={"xatol": 1e-10})
    return math.exp(r.fun) - mu2, r.x


# ================================================================================ target 2 helpers
def _e13_bandit_enum(pi, q, G, B=1):
    """All outcomes of B groups of G one-step samples: (acts, R, A (LOO), P)."""
    K = len(pi)
    single = [(a, r, pi[a] * (q[a] if r else 1 - q[a])) for a in range(K) for r in (0, 1)]
    single = [o for o in single if o[2] > 0]
    idx = np.array(list(itertools.product(range(len(single)), repeat=G * B)))
    acts = np.array([o[0] for o in single])[idx]
    R = np.array([o[1] for o in single], float)[idx]
    P = np.prod(np.array([o[2] for o in single])[idx], 1)
    Rg = R.reshape(-1, B, G)
    A = (Rg - (Rg.sum(2, keepdims=True) - Rg) / (G - 1)).reshape(-1, G * B)
    return acts, R, A, P


def _e13_gate(pi, acts, A, kind, rho=None, frac=None):
    """Detach masks.  kind 'frac': top floor(frac N) by C among C > 0 (e3 cov_gate).  'stat' / 'ratio': budget gate of
    PART_E13 S2 -- longest prefix (key order, stable) of candidates C > 0, cost > 0 with sum cost <= rho |ghat|."""
    pi = np.asarray(pi, float)
    n, N = A.shape
    lp = np.log(pi)
    H = -(pi * lp).sum()
    C = A * (lp[acts] + H)
    cost = np.abs(A) * np.sqrt(1 - 2 * pi[acts] + pi @ pi) / N
    S = np.eye(len(pi))[acts] - pi
    gn = np.linalg.norm((A[..., None] * S).sum(1) / N, axis=1)
    cand = (C > 0) & (cost > 0)
    rows = np.arange(n)[:, None]
    det = np.zeros((n, N), bool)
    if kind == "frac":
        nd = int(math.floor(frac * N))
        o = np.argsort(np.where(C > 0, -C, np.inf), axis=1, kind="stable")[:, :nd]
        det[rows, o] = (C > 0)[rows, o]
        return det, cost, gn
    key = -C if kind == "stat" else -C / np.where(cost > 0, cost, 1.0)
    o = np.argsort(np.where(cand, key, np.inf), axis=1, kind="stable")
    cs = np.cumsum(np.take_along_axis(np.where(cand, cost, np.inf), o, 1), 1)
    ok = cs <= rho * gn[:, None] * (1 + 1e-12)          # exact-arithmetic '<=': lattice ties cost == budget included
    if frac is not None:
        ok &= np.arange(N)[None, :] < int(math.floor(frac * N))
    det[rows, o] = ok
    return det & cand, cost, gn


def _e13_gate_stats(pi, q, G, kind, rho=None, frac=None, B=1):
    pi, q = np.asarray(pi, float), np.asarray(q, float)
    acts, R, A, P = _e13_bandit_enum(pi, q, G, B)
    det, cost, gn = _e13_gate(pi, acts, A, kind, rho, frac)
    N = G * B
    S = np.eye(len(pi))[acts] - pi
    U = (A[..., None] * S).sum(1) / N
    D = ((det * A)[..., None] * S).sum(1) / N
    Ug = U - D
    gJ = pi * (q - pi @ q)
    lp = np.log(pi)
    gH = -pi * (lp + (-(pi * lp).sum()))
    return dict(P=P, U=U, Ug=Ug, D=D, det=det, cost=cost, gn=gn, gJ=gJ, gH=gH, EU=P @ U, EUg=P @ Ug,
                proj=(P @ Ug) @ gJ / (gJ @ gJ) if gJ @ gJ > 0 else np.nan, ben=-(P @ (D @ gH)))


# ================================================================================ target 1 tests
def test_e13_hh_unbiased_exact_variance_and_zero_priority_bias():
    for seed in range(4):
        A, W, w, X = _e13_pool(seed, N=5, d=3)
        q, nz = _e13_q(A, W, w, eps=0.1)
        assert q[0] == 0.0 and abs(q.sum() - 1) < 1e-15 and np.all(q[nz] >= 0.1 / nz.sum() - 1e-17)
        for m in (1, 2, 3):
            mean, sec = _e13_hh_enum(X, q, m)
            xb = X.mean(0)
            assert np.abs(mean - xb).max() < 1e-12                       # exact unbiasedness given the pool
            v = (np.sum(np.sum(X * X, 1)[q > 0] / q[q > 0]) / len(q) ** 2 - xb @ xb) / m
            assert abs(sec - v) < 1e-12 * max(1.0, v)                     # exact Hansen-Hurwitz variance
        # zero priority on an entry with X != 0 (e.g. stored A = 0 but injected A' != 0): bias exactly -X_j/N
        qb = q.copy()
        qb[1] = 0.0
        qb /= qb.sum()
        mean, _ = _e13_hh_enum(X, qb, 2)
        assert np.abs(mean - (X.mean(0) - X[1] / len(q))).max() < 1e-12
    # NaN energy -> floor only (still unbiased); all-zero pool -> empty law
    A, W, w, X = _e13_pool(9, N=4, d=2)
    W[2] = np.nan
    q, nz = _e13_q(A, W, w)
    assert q[2] > 0 and abs(q[2] - 0.1 / nz.sum()) < 1e-15
    mean, _ = _e13_hh_enum(X, q, 2)
    assert np.abs(mean - X.mean(0)).max() < 1e-12
    q0, nz0 = _e13_q(np.zeros(4), W)
    assert not nz0.any() and q0.sum() == 0


def test_e13_priority_sampling_identities_quadrature_and_mc():
    # conditional identities (exact algebra on a grid): E[c|tau'] = 1, E[c^2|tau'] = max(1, tau'/q),
    # E[var_hat|tau'] = (tau'/q - 1)^+ (unbiased variance estimate), pair E[c_i c_j | T] = 1 (zero covariance, m >= 2)
    qs, ts = np.geomspace(1e-3, 1, 23), np.geomspace(1e-4, 10, 31)
    Qg, Tg = np.meshgrid(qs, ts)
    psel = np.minimum(1, Qg / Tg)
    c = np.maximum(1, Tg / Qg)
    assert np.abs(psel * c - 1).max() < 1e-14
    assert np.abs(psel * c * c - np.maximum(1, Tg / Qg)).max() < 1e-12 * np.maximum(1, Tg / Qg).max()
    vh = (Tg / Qg) * np.maximum(Tg / Qg - 1, 0)
    assert np.abs(psel * vh - np.maximum(Tg / Qg - 1, 0)).max() < 1e-10
    pair = np.minimum(1, qs[:, None] / 0.3) * np.maximum(1, 0.3 / qs[:, None]) * np.minimum(1, qs[None] / 0.3) * np.maximum(1, 0.3 / qs[None])
    assert np.abs(pair - 1).max() < 1e-14
    # exact variance by quadrature vs fixed-seed MC; and priority < HH on this pool
    rng = np.random.default_rng(11)
    N, m = 6, 2
    X2 = np.exp(rng.normal(size=N)) * np.abs(rng.normal(size=N))
    q = 0.9 * np.sqrt(X2) / np.sqrt(X2).sum() + 0.1 / N
    varc = np.array([_e13_priority_varc(q, j, m) for j in range(N)])
    reps = 400_000
    u = 1 - rng.random((reps, N))
    Q = q / u
    o = np.argsort(-Q, 1)
    tau = np.take_along_axis(Q, o[:, m:m + 1], 1)
    sel = np.zeros((reps, N), bool)
    np.put_along_axis(sel, o[:, :m], True, 1)
    cc = np.where(sel, np.maximum(1.0, tau / q), 0.0)
    est = (cc * X2).sum(1)                                   # scalar check of exact unbiasedness: E sum c_j x_j = sum x_j
    assert abs(est.mean() - X2.sum()) < 6 * est.std() / math.sqrt(reps)
    for j in range(N):
        e2 = (cc[:, j] - 1) ** 2
        assert abs(e2.mean() - varc[j]) < 6 * e2.std() / math.sqrt(reps)
    hh = (np.sum(X2 / q) - np.sum(X2)) / (m * N ** 2)        # orthogonal X (|Xbar|^2 = sum |X|^2 / N^2)
    ps = np.sum(X2 * varc) / N ** 2
    assert ps > hh                                           # m = 2 < sqrt(N): priority sampling LOSES to HH here
    varc4 = np.array([_e13_priority_varc(q, j, 4) for j in range(N)])
    assert np.sum(X2 * varc4) / N ** 2 < (np.sum(X2 / q) - np.sum(X2)) / (4 * N ** 2)   # m = 4 >= sqrt(6): wins


def test_e13_optimality_kantorovich_and_defensive_bounds():
    rng = np.random.default_rng(3)
    for _ in range(20):
        N = 12
        X2 = np.exp(2 * rng.normal(size=N))
        ax = np.sqrt(X2)
        Mstar = (ax.mean()) ** 2
        assert abs(_e13_M(X2, ax / ax.sum()) - Mstar) < 1e-12 * Mstar
        for _ in range(20):
            qr = rng.dirichlet(np.ones(N))
            assert _e13_M(X2, qr) >= Mstar * (1 - 1e-12)                 # q ~ |X| is optimal
        pi = ax * np.exp(0.7 * rng.normal(size=N))                       # a proxy
        r = ax / pi
        kap = r.max() / r.min()
        assert _e13_M(X2, pi / pi.sum()) <= Mstar * (1 + kap) ** 2 / (4 * kap) * (1 + 1e-12)   # Kantorovich
        for eps in (0.05, 0.1, 0.3):
            qe = (1 - eps) * pi / pi.sum() + eps / N
            assert _e13_M(X2, qe) <= _e13_M(X2, pi / pi.sum()) / (1 - eps) * (1 + 1e-12)
            assert _e13_M(X2, qe) <= _e13_M(X2, np.full(N, 1 / N)) / eps * (1 + 1e-12)
    # Kantorovich equality: two values of r at the extremes with equal mass in the |X| measure
    X2 = np.array([1.0, 1.0])
    pi = np.array([1.0, 4.0])
    kap = 4.0
    assert abs(_e13_M(X2, pi / pi.sum()) / 1.0 - (1 + kap) ** 2 / (4 * kap)) < 1e-12
    # the stale proxy without the IS weight can be arbitrarily bad; eps-mixing caps it at 1/eps x uniform
    for dlt in (1e-1, 1e-2, 1e-3):
        X2 = np.array([dlt ** 2, 1.0])
        prox = np.array([1.0, dlt])
        bad = _e13_M(X2, prox / prox.sum()) / _e13_M(X2, np.sqrt(X2) / np.sqrt(X2).sum())
        assert bad > 0.2 / dlt
        qe = 0.9 * prox / prox.sum() + 0.05
        assert _e13_M(X2, qe) <= _e13_M(X2, np.full(2, 0.5)) / 0.1 * (1 + 1e-12)


def test_e13_information_bound_and_lognormal_law():
    rng = np.random.default_rng(5)
    # items: info class I (what |A|^gamma e^{-lam k} can see) and energy W varying within class
    nI, per = 4, 6
    prob = rng.dirichlet(np.ones(nI * per))
    I = np.repeat(np.arange(nI), per)
    absA = np.array([0.2, 0.5, 0.9, 1.3])[I]
    W = np.exp(rng.normal(size=nI * per))
    X2 = absA ** 2 * W
    EW = np.bincount(I, prob * W) / np.bincount(I, prob)
    MI = (prob @ (absA * np.sqrt(EW[I]))) ** 2
    Mstar = (prob @ np.sqrt(X2)) ** 2
    assert Mstar <= MI
    for _ in range(50):
        f = np.exp(rng.normal(size=nI))[I]                                  # any I-measurable priority
        assert np.sum(prob * X2 / f) * np.sum(prob * f) >= MI * (1 - 1e-12)
    f = (absA * np.sqrt(EW[I]))
    assert abs(np.sum(prob * X2 / f) * np.sum(prob * f) - MI) < 1e-12 * MI
    # log-normal W | I: (E sqrt W)^2 / E W = exp(-s^2/4) -> cut vs any I-measurable rule >= 1 - exp(-s^2/4)
    for s in (0.5, 0.94, 1.2):
        dens = lambda x: math.exp(-x * x / (2 * s * s)) / (s * math.sqrt(2 * math.pi))   # noqa: E731
        e_half = integrate.quad(lambda x: math.exp(x / 2) * dens(x), -40 * s, 40 * s, epsabs=1e-14, epsrel=1e-13)[0]
        e_one = integrate.quad(lambda x: math.exp(x) * dens(x), -40 * s, 40 * s, epsabs=1e-14, epsrel=1e-13)[0]
        assert abs(e_half ** 2 / e_one - math.exp(-s * s / 4)) < 1e-11
    assert abs((1 - math.exp(-0.94 ** 2 / 4)) - 0.198) < 1e-3                 # the 20 % threshold is s ~ 0.94-0.95


def test_e13_pool_average_selection_variance_factorises():
    rng = np.random.default_rng(8)
    s, d = 3, 2
    law = rng.dirichlet(np.ones(s))
    Xs = rng.normal(size=(s, d))
    f = np.exp(rng.normal(size=s))
    mu = law @ Xs
    pop = np.sum(law * np.sum(Xs ** 2, 1) / f) * np.sum(law * f) - mu @ mu
    for N in (2, 3, 4):
        for m in (1, 2):
            tot = 0.0
            for pool in itertools.product(range(s), repeat=N):
                P = np.prod(law[list(pool)])
                X = Xs[list(pool)]
                q = f[list(pool)] / f[list(pool)].sum()
                xb = X.mean(0)
                tot += P * (np.sum(np.sum(X * X, 1) / q) / N ** 2 - xb @ xb) / m
            assert abs(tot - (1 - 1 / N) / m * pop) < 1e-13


def test_e13_tabular_energy_is_score_norm_and_energy_rule_is_optimal():
    cuts = []
    for seed in range(3):
        w = _e13_World(seed=seed)
        th = w.theta
        p, S, W = w.traj_p(th), w.scores(th), w.energy(th)
        assert np.abs(np.sum(S * S, 1) - W).max() < 1e-12                 # |S|^2 = W pathwise (tabular)
        R = np.random.default_rng(100 + seed).random(w.T) * np.exp(-w.L / 4.0)   # graded, length-endogenous
        J = p @ R
        A = R - J
        mu = (p * A) @ S
        X2 = A * A * W
        e = _e13_trcov(X2, np.abs(A) * np.sqrt(W), p, mu @ mu)
        opt = (p @ np.sqrt(X2)) ** 2 - mu @ mu
        assert abs(e - opt) < 1e-12 * opt
        bg, g = _e13_best_gamma(X2, np.abs(A), p, mu @ mu)
        assert e <= bg * (1 + 1e-12)
        cuts.append(1 - e / bg)
    assert min(cuts) > 0.0


def test_e13_success_cache_age_is_ancillary_and_k0_weight_constant():
    w = _e13_World(seed=4)
    th = w.theta
    p, S, W = w.traj_p(th), w.scores(th), w.energy(th)
    R = (np.random.default_rng(7).random(w.T) < 1 / (1 + np.exp(-(2.0 - 0.6 * w.L)))).astype(float)
    C = R > 0
    g = (p * R) @ S
    u = g / np.linalg.norm(g)
    for k in (0, 1, 3):
        pk = w.traj_p(th - 0.4 * k * u)
        Jk = pk @ R
        c = pk * C / Jk
        om = np.where(C, Jk * p / pk, 0.0)
        assert np.abs((c * om) @ S - g).max() < 1e-12                   # E[omega S | k] = grad J for every age
        if k == 0:
            assert np.abs(om[C] - Jk).max() < 1e-15 * 4                  # omega constant: energy oracle = stale energy


# ================================================================================ target 2 tests
CX3 = ((0.9, 0.1), (0.51, 0.49), 4)


def test_e13_budget_gate_cx3_pathwise_expectation_and_mse_bounds():
    pi, q, G = CX3
    f = _e13_gate_stats(pi, q, G, "frac", frac=0.25)
    assert abs(f["proj"] - (-17.3236)) < 1e-4
    # proj is a STEP function of rho with lattice breakpoints at 0.05, 0.1, 0.2, 0.3, 0.45, 0.6, ... (sum cost / |ghat| is
    # rational on this instance); tie-inclusive at a breakpoint.  Robust pins inside the intervals and at the breakpoints:
    exp_proj = {0.05: 0.9730, 0.07: 0.9730, 0.1: 0.2341, 0.15: 0.2341, 0.2: -0.0189, 0.25: -0.0189, 0.5: -0.8092,
                1.0: -11.8528}
    for rho, ref in exp_proj.items():
        for kind in ("stat", "ratio"):
            o = _e13_gate_stats(pi, q, G, kind, rho=rho)
            assert abs(o["proj"] - ref) < 1e-4
            # (P1) pathwise: sum cost <= rho |ghat| and |U_gate - ghat| <= rho |ghat| on every outcome
            used = (o["det"] * o["cost"]).sum(1)
            assert np.all(used <= rho * o["gn"] * (1 + 2e-12))
            assert np.all(np.linalg.norm(o["Ug"] - o["U"], axis=1) <= rho * o["gn"] * (1 + 1e-12) + 1e-300)
            assert np.all((o["Ug"] * o["U"]).sum(1) >= (1 - rho) * o["gn"] ** 2 * (1 - 1e-12) - 1e-300)
            # (P2) <E U_gate, grad J> >= |gJ| (|gJ| - rho E[|ghat| 1{fires}])
            nJ = np.linalg.norm(o["gJ"])
            fire = o["det"].any(1)
            assert o["EUg"] @ o["gJ"] >= nJ * (nJ - rho * (o["P"] @ (o["gn"] * fire))) - 1e-15
            # (P3) sqrt MSE_gate <= sqrt MSE + rho sqrt E|ghat|^2
            mse_g = o["P"] @ np.sum((o["Ug"] - o["gJ"]) ** 2, 1)
            mse = o["P"] @ np.sum((o["U"] - o["gJ"]) ** 2, 1)
            assert math.sqrt(mse_g) <= math.sqrt(mse) + rho * math.sqrt(o["P"] @ o["gn"] ** 2) + 1e-15
    # B = 2 groups (exact): default 'stat' at rho = 0.1
    o = _e13_gate_stats(pi, q, G, "stat", rho=0.1, B=2)
    assert abs(o["proj"] - 0.3861) < 1e-4


def test_e13_k2_exact_tradeoff_identity_and_safe_benefit_cap():
    pi, q, G = CX3
    f = _e13_gate_stats(pi, q, G, "frac", frac=0.25)
    gJ, gH = f["gJ"], f["gH"]
    nJ = np.linalg.norm(gJ)
    hu = -(gH @ gJ) / nJ                                       # <grad H, -u> > 0: entropy points against grad J here
    assert hu > 0
    for kind, rho, frac in (("frac", None, 0.25), ("stat", 0.1, None), ("stat", 0.5, None), ("ratio", 1.0, None),
                            ("stat", 0.2, 0.25)):
        o = _e13_gate_stats(pi, q, G, kind, rho=rho, frac=frac)
        assert abs(o["ben"] - (1 - o["proj"]) * nJ * hu) < 1e-14     # benefit = (1 - proj) |gJ| <grad H, -u>, ANY gate
    cap = nJ * hu / f["ben"]                                   # max benefit of a reversal-free gate / fraction gate's
    assert abs(cap - 0.05463) < 1e-4
    o = _e13_gate_stats(pi, q, G, "stat", rho=0.1)
    assert abs(o["ben"] / f["ben"] - 0.0418) < 1e-4 and o["ben"] / f["ben"] < cap


def test_e13_flat_reward_impossibility_budget_gate_reverses_near_flat():
    pi, G, rho = (0.9, 0.1), 4, 0.1
    flat = _e13_gate_stats(pi, (0.5, 0.5), G, "stat", rho=rho)
    assert np.abs(flat["gJ"]).max() < 1e-16 and np.abs(flat["EU"]).max() < 1e-15
    ED0 = flat["P"] @ flat["D"]
    assert np.linalg.norm(ED0) > 1e-4 and flat["gH"] @ (-ED0) > 0      # nonzero entropy-raising drift at grad J = 0
    # perturb rewards so that grad J is parallel to E D_flat (pi (q - J) proportional to E D_flat): reversal
    sgn = np.sign(ED0[0])
    projs = []
    for dlt in (1e-4, 1e-5, 1e-6):
        o = _e13_gate_stats(pi, (0.5 + sgn * dlt, 0.5 - sgn * dlt), G, "stat", rho=rho)
        assert o["proj"] < 0
        projs.append(o["proj"] * dlt)
    assert abs(projs[2] / projs[1] - 1) < 3e-3 and projs[2] < -1e-3   # proj ~ -c/dlt, c > 0: unbounded reversal as grad J -> 0


def test_e13_budget_gate_random_bandits_sufficient_condition():
    rng = np.random.default_rng(21)
    for it in range(10):
        K = 2 + it % 2
        pi = rng.dirichlet(np.full(K, 0.8))
        pi = np.maximum(pi, 0.03)
        pi /= pi.sum()
        q = np.clip(rng.random(K) if it % 2 else 0.5 + 0.03 * rng.normal(size=K), 0.02, 0.98)
        for rho in (0.05, 0.2, 0.5):
            o = _e13_gate_stats(pi, q, 4, "stat", rho=rho)
            nJ = np.linalg.norm(o["gJ"])
            Eg = o["P"] @ (o["gn"] * o["det"].any(1))
            assert o["EUg"] @ o["gJ"] >= nJ * (nJ - rho * Eg) - 1e-15
            if rho * Eg < nJ:
                assert o["proj"] > 0
            assert np.all(np.linalg.norm(o["Ug"] - o["U"], axis=1) <= rho * o["gn"] * (1 + 1e-12) + 1e-300)


def test_e13_shard_budget_split_keeps_pathwise_guarantee():
    rng = np.random.default_rng(2)
    pi = np.array([0.7, 0.2, 0.1])
    lp = np.log(pi)
    H = -(pi * lp).sum()
    for _ in range(50):
        N = 24
        acts = rng.choice(3, size=N, p=pi)
        A = rng.normal(size=N)
        shard = rng.integers(0, 3, size=N)
        C = A * (lp[acts] + H)
        cost = np.abs(A) * np.sqrt(1 - 2 * pi[acts] + pi @ pi) / N
        S = np.eye(3)[acts] - pi
        g = (A[:, None] * S).sum(0) / N
        B = 0.3 * np.linalg.norm(g)
        det = np.zeros(N, bool)
        for s in range(3):
            idx = np.flatnonzero((shard == s) & (C > 0) & (cost > 0))
            Bs = B * np.sum(shard == s) / N
            idx = idx[np.argsort(-C[idx], kind="stable")]
            det[idx[np.cumsum(cost[idx]) <= Bs]] = True
        assert np.sum(cost[det]) <= B * (1 + 1e-14)
        D = ((det * A)[:, None] * S).sum(0) / N
        assert np.linalg.norm(D) <= 0.3 * np.linalg.norm(g) * (1 + 1e-12)


def test_e13_chi2_form_of_the_is_variance_cut():
    """Tr V_q - Tr V_q* = (mean |X|)^2 chi^2(q* || q) (single HH draw; Katharopoulos-Fleuret eq. 23 is q = uniform)."""
    rng = np.random.default_rng(13)
    for _ in range(50):
        N = int(rng.integers(3, 30))
        X = rng.normal(size=(N, 4)) * np.exp(rng.normal(size=N))[:, None]
        ax = np.linalg.norm(X, axis=1)
        qs = ax / ax.sum()
        q = rng.dirichlet(np.ones(N))
        xb = X.mean(0)
        tv = lambda qq: np.sum(ax ** 2 / qq) / N ** 2 - xb @ xb          # noqa: E731
        chi2 = np.sum(qs ** 2 / q) - 1.0
        assert abs((tv(q) - tv(qs)) - ax.mean() ** 2 * chi2) < 1e-11 * max(1.0, tv(q))


def test_e13_logit_stack_norm_is_not_a_valid_g_norm():
    """P1 needs |ghat| in the metric where the token vectors live.  With shared logits (bandit) the per-position logit-stack
    norm sqrt(sum A^2 W)/N is NOT |ghat|: LOO cancellation inside groups makes |ghat| << proxy.  cx4's construction
    (zero-net groups + one signal group): the proxy budget reverses the realised update; the exact norm never does."""
    pi = np.array([0.7, 0.3])
    lp = np.log(pi)
    H = -(pi * lp).sum()
    Wa = 1 - 2 * pi + pi @ pi
    S = np.eye(2) - pi
    B, G, rho = 1024, 8, 0.02
    acts = np.array([0] * (G * (B - 1)) + [0] * (G - 1) + [1])
    R = np.array(([1.0] * (G // 2) + [0.0] * (G // 2)) * (B - 1) + [1.0] + [0.0] * (G - 1))
    Rg = R.reshape(B, G)
    A = (Rg - (Rg.sum(1, keepdims=True) - Rg) / (G - 1)).ravel()
    N = B * G
    U = (A[:, None] * S[acts]).sum(0) / N
    for gn, ok in ((np.linalg.norm(U), True), (np.sqrt((A * A * Wa[acts]).sum()) / N, False)):
        det, _, _ = _e13_gate(pi, acts[None], A[None], "stat", rho=rho * gn / np.linalg.norm(U))
        Ug = ((np.where(det[0], 0.0, A))[:, None] * S[acts]).sum(0) / N
        r = Ug @ U / (U @ U)
        if ok:
            assert r >= 1 - rho - 1e-12
        else:
            assert r < -1.0 and det.sum() == 1


# ====================================================================================================
# PART [e13i]  (merged from scratch/coord-3/wave4/build/test_impl_e13.py)
# ====================================================================================================
"""Gate-2 tests for impl/e13_energy_replay_gate.py (e13-theorist spec): exact enumeration of the samplers (HH: every
outcome; priority: the exact conditional identity E[c_j | u_{-j}] = 1, integrated exactly over u_j), exact
unbiasedness of backward subsampling on a tabular softmax model, budget-gate oracle by loops, pathwise P1 on every
enumerated bandit outcome, the cx3 pins, fail-closed non-finite energies (cx4), bit-identical guards at N in
{1024 .. 32768}, (1,8,7) storage.  Self-contained (helpers adapted from scratch/coord-3/wave3/e9).  Target < 4 s.
Run: pytest -q scratch/coord-3/wave4/build/test_impl_e13.py
"""

import itertools
import math
import os
import sys

import numpy as np
import pytest


def _impl_dir():
    d = os.path.dirname(os.path.abspath(__file__))
    while d != os.path.dirname(d):
        if os.path.isfile(os.path.join(d, "impl", "e13_energy_replay_gate.py")):
            return os.path.join(d, "impl")
        d = os.path.dirname(d)
    raise RuntimeError("impl/ not found")


sys.path.insert(0, _impl_dir())
import e13_energy_replay_gate as E  # noqa: E402
import e3_stale_replay_cov_gate as E3  # noqa: E402
from e1_unbiased_baselines_shrinkage_tilt import rn_1_8_7  # noqa: E402

TOL = 1e-12


class _Fixed:
    """Stub generator: .random(n) returns the given values (exact integration over the sampler's uniforms)."""

    def __init__(self, x):
        self.x = np.asarray(x, np.float64)

    def random(self, n):
        assert n == self.x.size
        return self.x.copy()


def spec_q(A, W, w, eps):
    """e13-theorist target-1 proposal, by loops (one pool)."""
    X0 = [a * (1.0 if w is None else w[i]) for i, a in enumerate(A)]
    nz = [math.isfinite(x) and x != 0 for x in X0]
    pi = [abs(x) * math.sqrt(max(W[i], 0.0)) if nz[i] and math.isfinite(W[i]) else 0.0 for i, x in enumerate(X0)]
    S, Nnz = sum(pi), sum(nz)
    return np.array([((1 - eps) * pi[i] / S + eps / Nnz) if (S > 0 and nz[i]) else (1 / Nnz if nz[i] else 0.0)
                     for i in range(len(A))]), np.array(X0), np.array(nz)


# ----------------------------------------------------------------------------------------------- energy_select
@pytest.mark.parametrize("N,m,eps,zeros", [(3, 2, 0.1, False), (4, 2, 0.0, False), (4, 3, 0.1, True),
                                           (5, 1, 0.3, True)])
def test_hh_exact_enumeration(N, m, eps, zeros):
    """All N^m outcomes (uniform at the midpoint of each cdf interval, weight = interval length): E[sum mult X] equals
    the pool mean exactly; duplicates merged (unique rows, mult = #draws / (N m q)); impl q equals the spec q; single
    pool = unique(rng.choice(N, m, p=q))."""
    rng = np.random.default_rng(N + 10 * m)
    A, W, w = rng.standard_normal(N), rng.random(N) * 3, rng.random(N) + 0.5
    if zeros:
        A[0], W[1] = 0.0, np.nan                                     # a zero row and a NaN-energy row (eps floor)
    q, X0, nz = spec_q(A, W, w, eps)
    cdf = np.cumsum(q) / q.sum()
    mids = (np.r_[0, cdf[:-1]] + cdf) / 2
    for meth in ("hh", "priority") if m < 2 else ("hh",):
        Eest = 0.0
        for out in itertools.product(range(N), repeat=m):
            if any(q[j] == 0 for j in out):
                continue
            sel, mult, info = E.energy_select(A, W, m, w, eps=eps, method=meth, rng=_Fixed(mids[list(out)]))
            u_, c_ = np.unique(out, return_counts=True)
            assert np.array_equal(sel, u_) and info["method"] == "hh"
            assert np.allclose(mult, c_ / (N * m * q[sel]), rtol=1e-14, atol=0)
            Eest += np.prod(q[list(out)]) * np.sum(mult * X0[sel])
        assert abs(Eest - X0[nz].sum() / N) < TOL
    sel, mult, _ = E.energy_select(A, W, m, w, eps=eps, method="hh", seed=5)
    u_, c_ = np.unique(np.random.default_rng(5).choice(N, m, p=q / q.sum()), return_counts=True)
    assert np.array_equal(sel, u_) and np.allclose(mult, c_ / (N * m * q[sel]), rtol=1e-14, atol=0)


def test_hh_merges_duplicate_draws():
    """HH duplicates are merged: unique ascending rows, mult = (#draws of j) / (N m q_j) summed per row; the estimate
    sum mult X equals the unmerged draw-by-draw estimate (1/m) sum_draws X_j / (N q_j) exactly (same estimator)."""
    rng = np.random.default_rng(8)
    A, W = rng.standard_normal(5), rng.random(5)
    q, X0, nz = spec_q(A, W, None, E.EPS_MIX)
    cdf = np.cumsum(q) / q.sum()
    mids = (np.r_[0, cdf[:-1]] + cdf) / 2
    draws = [2, 0, 2, 2, 4, 0]                                       # 6 draws, rows 2 (x3) and 0 (x2) repeated
    sel, mult, info = E.energy_select(A, W, 6, method="hh", rng=_Fixed(mids[draws]))
    assert sel.tolist() == [0, 2, 4] and info["n_sel"] == 3
    assert np.allclose(mult, np.array([2, 3, 1]) / (5 * 6 * q[[0, 2, 4]]), rtol=1e-15, atol=0)
    assert abs(np.sum(mult * X0[sel]) - np.mean(X0[draws] / (5 * q[draws]))) < 1e-15


@pytest.mark.parametrize("N,m,eps", [(6, 2, 0.1), (9, 3, 0.0), (12, 4, 0.5)])
def test_priority_conditional_identity_exact(N, m, eps):
    """For random u_{-j}: j is selected iff q_j / u_j > tau'_j (m-th largest other priority), and then
    c_j = N mult_j = max(q_j, tau'_j) / q_j constant in u_j; so E[c_j | u_{-j}] = min(1, q_j/tau') c_j = 1 exactly.
    Also var_hat = the DLT formula; Nnz <= m gives the exact pool mean."""
    rng = np.random.default_rng(N)
    for trial in range(15):
        A, W = rng.standard_normal(N), rng.random(N) * 2
        q, X0, nz = spec_q(A, W, None, eps)
        u = 1 - rng.random(N)
        for j in range(N):
            Qo = np.sort(np.delete(q / u, j))[::-1]
            tp = Qo[m - 1]                                           # threshold for j to enter the top m
            thr = q[j] / tp
            for uj, inside in ((min(thr, 1.0) * 0.37, True), (min(thr, 1.0) * 0.91, True), (thr * 1.7, False)):
                if uj > 1 or uj <= 0:
                    continue
                uu = u.copy()
                uu[j] = uj
                sel, mult, info = E.energy_select(A, W, m, eps=eps, method="priority", rng=_Fixed(1 - uu))
                assert sel.size == m and (j in sel) == inside
                if inside:
                    c = N * mult[list(sel).index(j)]
                    assert abs(min(1.0, thr) * c - 1.0) < 1e-12
                    r = info["tau"][0] / q[sel]
                    vh = np.sum(X0[sel] ** 2 * W[sel] * r * np.maximum(r - 1, 0)) / N ** 2
                    assert abs(info["var_hat"] - vh) <= 1e-12 * max(1.0, vh)
    A = np.array([0.0, 1.5, 0.0, -2.0])
    for meth in ("auto", "priority"):
        sel, mult, info = E.energy_select(A, np.ones(4), 2, seed=3, method=meth)
        assert np.array_equal(sel, [1, 3]) and np.all(mult == 0.25) and info["var_hat"] == 0.0
    sel, mult, info = E.energy_select(np.zeros(5), np.ones(5), 2)
    assert sel.size == 0 and info["Nnz"] == 0


class Tab:
    """Tabular softmax: tokens 0..K-1, STOP; free logits per history; trajectories end at STOP or L_max."""

    def __init__(self, K=2, Lmax=3, seed=0):
        rng = np.random.default_rng(seed)
        self.hist = [h for l in range(Lmax) for h in itertools.product(range(K), repeat=l)]
        self.hid = {h: i for i, h in enumerate(self.hist)}
        self.A, self.d = K + 1, len(self.hist) * (K + 1)
        lg = rng.standard_normal((len(self.hist), K + 1))
        self.P = np.exp(lg) / np.exp(lg).sum(1, keepdims=True)
        full = [h + (z,) for h in self.hist if len(h) == Lmax - 1 for z in range(K)]
        self.trajs = [h + (K,) for h in self.hist] + full
        st = [[(self.hid[t[:s]], t[s]) for s in range(len(t))] for t in self.trajs]
        self.p = np.array([np.prod([self.P[h, z] for h, z in x]) for x in st])
        self.S = np.zeros((len(self.trajs), self.d))
        self.W = np.zeros(len(self.trajs))                           # forward score energy (impl/e1 form)
        for i, x in enumerate(st):
            for h, z in x:
                self.S[i, h * self.A:(h + 1) * self.A] -= self.P[h]
                self.S[i, h * self.A + z] += 1.0
                o = np.delete(self.P[h], z)
                self.W[i] += o.sum() ** 2 + (o * o).sum()


def test_backward_subsampling_exactly_unbiased_tabular():
    """Fresh groups of G = 3 from a tabular softmax, LOO advantages, W = score energy (|S|^2 exactly), w = 1; per-group
    HH subsampling m = 2 (gid, two groups per batch): E over all tuples x all draw outcomes of
    (1/B) sum_sel mult A S = grad J exactly."""
    m = Tab(2, 2, seed=3)
    assert np.allclose(m.W, (m.S ** 2).sum(1), atol=1e-12)
    R = (np.random.default_rng(4).random(len(m.trajs)) < 0.5).astype(float)
    R[0] = 0.3
    gJ = (m.p * R) @ m.S
    G, T, Eg = 3, len(m.trajs), np.zeros(m.d)
    for t in itertools.product(range(T), repeat=G):
        t = list(t)
        Rg = R[t]
        A = Rg - (Rg.sum() - Rg) / (G - 1)
        q, X0, nz = spec_q(A, m.W[t], None, E.EPS_MIX)
        if not nz.any():
            continue
        cdf = np.cumsum(q) / q.sum()
        mids = (np.r_[0, cdf[:-1]] + cdf) / 2
        for out in itertools.product(range(G), repeat=2):
            if q[out[0]] == 0 or q[out[1]] == 0:
                continue
            sel, mult, _ = E.energy_select(A, m.W[t], 2, method="hh", rng=_Fixed(mids[list(out)]))
            Eg += np.prod(m.p[t]) * np.prod(q[list(out)]) * ((mult * A[sel])[:, None] * m.S[np.array(t)[sel]]).sum(0)
    assert np.abs(Eg - gJ).max() < 1e-12


def test_grouped_selection_matches_per_pool_calls():
    """gid (ragged, unsorted, G = 1 pools): identical to calling each pool separately with the same uniforms."""
    rng = np.random.default_rng(9)
    n = rng.integers(1, 9, 40)
    gid = rng.permutation(np.repeat(rng.choice(1000, 40, replace=False), n))
    A, W = rng.standard_normal(len(gid)), rng.random(len(gid))
    A[rng.random(len(gid)) < 0.2] = 0.0
    u = rng.random(len(gid))
    sel, mult, info = E.energy_select(A, W, 3, gid=gid, rng=_Fixed(u))
    got = dict(zip(sel.tolist(), mult.tolist()))
    for g in np.unique(gid):
        ix = np.flatnonzero(gid == g)
        s2, m2, _ = E.energy_select(A[ix], W[ix], 3, rng=_Fixed(u[ix]))
        assert all(abs(got[ix[a]] - b) < 1e-15 for a, b in zip(s2, m2)) and np.isin(sel, ix).sum() == s2.size
    sel, mult, info = E.energy_select(A, W, 2, gid=gid, method="hh", seed=1)
    pools = np.unique(gid[A != 0])
    assert info["method"] == "hh" and np.all(np.isin(gid[sel], pools)) and len(np.unique(sel)) == sel.size
    assert np.all(np.bincount(np.searchsorted(pools, gid[sel])) <= 2)


def test_lowprec_storage_unbiased_for_stored_and_target_parity():
    """(1,8,7)-stored A, W, w: the estimator is exactly unbiased for the STORED pool mean (q is only a proposal; the
    product A~ w~ of two 8-bit significands is exact in binary64), and the target moves by <= ((1+u)^2 - 1) mean|X|."""
    rng = np.random.default_rng(12)
    A, W, w = rng.standard_normal(4), rng.random(4) * 2, rng.random(4) + 0.5
    As, Ws, ws = (rn_1_8_7(x).astype(np.float64) for x in (A, W, w))
    q, X0, nz = spec_q(As, Ws, ws, E.EPS_MIX)
    cdf = np.cumsum(q) / q.sum()
    mids = (np.r_[0, cdf[:-1]] + cdf) / 2
    Eest = sum(np.prod(q[list(o)]) * np.sum(r[1] * X0[r[0]]) for o in itertools.product(range(4), repeat=2)
               for r in [E.energy_select(As, Ws, 2, ws, method="hh", rng=_Fixed(mids[list(o)]))])
    assert abs(Eest - X0.mean()) < TOL
    assert abs(X0.mean() - (A * w).mean()) <= ((1 + 2 ** -8) ** 2 - 1) * np.abs(A * w).mean()


# ----------------------------------------------------------------------------------------------- budget gate
def naive_budget(A, lp, H, w, g, rho, order, mask, shard, omega, scale, frac, n_norm):
    """e13-theorist target-2 spec by loops (longest prefix, zero-wire shard budgets, tie tolerance of the lab)."""
    v = [bool(x) for x in mask]
    nvt = sum(v)
    nn = nvt if n_norm is None else n_norm
    det = np.zeros(len(A), bool)
    for s in sorted(set(shard.tolist())):
        idx = [i for i in range(len(A)) if shard[i] == s]
        nvs = sum(v[i] for i in idx)
        Bs = rho * g * nvs / nvt
        cost = {i: abs(A[i]) * math.sqrt(max(w[i], 0.0)) * (1.0 if scale is None else scale[i]) / nn for i in idx}
        C = {i: A[i] * (lp[i] + H[i]) for i in idx if v[i]}
        cand = [i for i in C if C[i] > omega and cost[i] > 0]
        key = {i: C[i] if order == "stat" else C[i] / cost[i] for i in cand}
        cum, n = 0.0, 0
        for i in sorted(cand, key=lambda i: (-key[i], i)):
            cum += cost[i]
            if not cum <= Bs * (1 + 1e-12) or (frac is not None and n >= math.floor(frac * nvs)):
                break
            det[i], n = True, n + 1
    return det


@pytest.mark.parametrize("order,frac,scaled", [("stat", None, False), ("ratio", None, True), ("stat", 0.05, True),
                                               ("ratio", 0.1, False)])
def test_budget_gate_matches_naive(order, frac, scaled):
    rng = np.random.default_rng(5)
    for trial in range(50):
        n = int(rng.integers(1, 60))
        A, lp, H, w = rng.standard_normal(n), -rng.random(n) * 3, rng.random(n) * 2, rng.random(n) * 2
        mask, sh = rng.random(n) < 0.85, rng.integers(0, 3, n)
        if not mask.any():
            continue
        sc = rng.random(n) * 2 if scaled else None
        g, rho, nn = float(rng.random()) * 0.5 + 0.01, float(rng.random()) * 0.5, (None if trial % 2 else 3.0 * n)
        lp2, H2, w2 = np.where(mask, lp, -np.inf), np.where(mask, H, np.nan), np.where(mask, w, np.nan)
        out, det, info = E.budget_gate(A, lp2, H2, w2, g, rho=rho, order=order, mask=mask, shard=sh, tok_scale=sc,
                                       frac_cap=frac, n_norm=nn)
        assert np.array_equal(det, naive_budget(A, lp, H, w, g, rho, order, mask, sh, 0.0, sc, frac, nn))
        assert np.array_equal(out, np.where(det, 0.0, A)) and not det[~mask].any()
        assert info["used"] <= rho * g * (1 + 1e-12) and info["n_detached"] == det.sum()


def test_budget_gate_unbalanced_shards_loop_path():
    """Many tiny shards next to one big shard (the non-padded per-shard cumsum path): same as the loop oracle."""
    rng = np.random.default_rng(3)
    for trial in range(12):
        n = int(rng.integers(50, 300))
        A, lp, H, w = rng.standard_normal(n), -rng.random(n) * 3, rng.random(n) * 2, rng.random(n) * 2
        sh = np.where(rng.random(n) < 0.9, 0, rng.integers(1, 200, n))
        w[rng.random(n) < 0.02] = np.inf                                   # an inf cost stays in its own shard
        det = E.budget_gate(A, lp, H, w, 0.3, rho=0.2, shard=sh, order=("stat", "ratio")[trial % 2])[1]
        assert np.array_equal(det, naive_budget(A, lp, H, w, 0.3, 0.2, ("stat", "ratio")[trial % 2], np.ones(n, bool),
                                                sh, 0.0, None, None, None))


def test_prefix_semantics_and_shard_budgets():
    """A later, cheaper candidate is NOT taken after a misfit; shard budgets B_s = B n_s / n sum to B."""
    A = np.array([1.0, 1.0, 1.0, 1.0])
    lp, H = np.log(np.array([0.5, 0.5, 0.5, 0.5])), np.full(4, 1.0)            # C = A (log .5 + 1) > 0
    w = np.array([0.01, 4.0, 0.0001, 0.0001])                               # costs .1, 2, .01, .01 (x 1/4)
    out, det, info = E.budget_gate(A, lp, H, w, 1.0, rho=0.1, order="stat", n_norm=1.0)
    assert det.tolist() == [True, False, False, False] and info["used"] == pytest.approx(0.1)
    out, det, info = E.budget_gate(A, lp, H, w, 1.0, rho=0.1, order="ratio", n_norm=1.0)
    assert det.tolist() == [False, False, True, True]                        # ratio: cheap first, then 0 misfits
    sh, mask = np.array([0, 0, 1, 1]), np.array([1, 1, 1, 0], bool)
    out, det, info = E.budget_gate(A, lp, H, w, 3.0, rho=0.1, shard=sh, mask=mask, n_norm=1.0)
    assert info["budget"] == pytest.approx(0.3) and det.tolist() == [True, False, True, False]   # B_0 = .2, B_1 = .1


def _gate_moments(pi, qr, G, rho, order, B=1, shards=False):
    """Exact E[U_gate] over all outcomes of B groups of G one-step tokens (shared logits, s = e_a - pi, exact |ghat|).
    shards=False: ONE budget_gate call for all outcomes (outcome o = shard o, tok_scale = 1/(n_out |ghat_o|),
    g_norm = 1, so B_o = rho |ghat_o| exactly as a per-outcome call); shards=True: per-outcome calls, each group
    its own shard."""
    pi, qr = np.asarray(pi), np.asarray(qr)
    K, N = len(pi), G * B
    single = [(a, r, pi[a] * (qr[a] if r else 1 - qr[a])) for a in range(K) for r in (0, 1)]
    idx = np.array(list(itertools.product(range(len(single)), repeat=N)))
    acts, R = np.array([x[0] for x in single])[idx], np.array([x[1] for x in single], float)[idx]
    P = np.prod(np.array([x[2] for x in single])[idx], 1)
    Rg = R.reshape(-1, B, G)
    A = (Rg - (Rg.sum(2, keepdims=True) - Rg) / (G - 1)).reshape(-1, N)
    S = np.eye(K)[acts] - pi
    gh = (A[..., None] * S).sum(1) / N
    gn = np.linalg.norm(gh, axis=1)
    lp, H = np.log(pi), -(pi * np.log(pi)).sum()
    w = (1 - pi[acts]) ** 2 + (pi ** 2).sum() - pi[acts] ** 2           # (sum_{z!=a} p)^2 + sum_{z!=a} p^2
    n_out = len(A)
    if not shards:
        with np.errstate(divide="ignore"):
            sc = np.repeat(1.0 / (n_out * gn), N)
        out = E.budget_gate(A.ravel(), lp[acts].ravel(), np.full(A.size, H), w.ravel(), 1.0, rho=rho, order=order,
                            shard=np.repeat(np.arange(n_out), N), tok_scale=sc, n_norm=N)[0].reshape(-1, N)
    else:
        out = np.array([E.budget_gate(A[i], lp[acts[i]], np.full(N, H), w[i], gn[i], rho=rho, order=order, n_norm=N,
                                      shard=np.repeat(np.arange(B), G))[0] for i in range(n_out)])
    Ug = (out[..., None] * S).sum(1) / N
    worst = np.max(np.linalg.norm(Ug - gh, axis=1) - rho * gn * (1 + 1e-12))
    gJ = pi * (qr - pi @ qr)
    assert np.abs(P @ gh - gJ).max() < 1e-13
    return (P @ Ug) @ gJ / (gJ @ gJ), worst


def test_gate_pathwise_P1_and_cx3_pins():
    """(P1) |U_gate - ghat| <= rho |ghat| on EVERY outcome (shared-logit bandits, exact |ghat|, sharded or not).
    cx3 instance pi = (.9, .1), q = (.51, .49), G = 4, "stat" (fraction gate: -17.32): proj is a step function of rho
    with lattice breakpoints, tie-inclusive: interior points .07 / .15 / .25 / .5 -> .9730 / .2341 / -.0189 / -.8092,
    breakpoints .1 / .2 -> .2341 / -.0189; B = 2 groups, global budget: stat +0.386, ratio +0.305."""
    for rho, want in ((0.07, 0.9730), (0.15, 0.2341), (0.25, -0.0189), (0.5, -0.8092), (0.1, 0.2341), (0.2, -0.0189)):
        p, w0 = _gate_moments((0.9, 0.1), (0.51, 0.49), 4, rho, "stat")
        assert abs(p - want) < 1e-4 and w0 <= 0
    assert abs(_gate_moments((0.9, 0.1), (0.51, 0.49), 4, 0.1, "stat")[0] - 0.23406899499999767) < 1e-12
    for order, want in (("stat", 0.386), ("ratio", 0.305)):
        p2, w2 = _gate_moments((0.9, 0.1), (0.51, 0.49), 4, 0.1, order, B=2)
        assert abs(p2 - want) < 5e-4 and w2 <= 0
    for pi, qr, G, rho, sh in (((0.5, 0.3, 0.2), (0.7, 0.4, 0.1), 3, 0.3, False),
                               ((0.6, 0.4), (0.6, 0.4), 3, 0.15, True)):
        assert _gate_moments(pi, qr, G, rho, "ratio", B=2 if sh else 1, shards=sh)[1] <= 0


def test_gate_fail_closed_on_nonfinite_cx4():
    """cx4 BUG-E13-1 (scaffold): a NaN / +inf energy or scale on a valid token never opens the gate."""
    A = np.array([1.0, 1, 1, 1, -1])
    lp, H = np.log([0.9, 0.9, 0.9, 0.9, 0.05]), np.full(5, 0.4)
    for bad in (np.nan, np.inf):
        W = np.array([0.02, 0.02, 0.02, 0.02, bad])
        out, det, info = E.budget_gate(A, lp, H, W, 0.05, rho=0.1)
        assert info["used"] <= 0.005 * (1 + 1e-12) and det.sum() <= 1 and not det[4]
        Wb = np.array([bad, 0.02, 0.02, 0.02, 0.02])                          # first in key order
        det = E.budget_gate(A, lp, H, Wb, 0.05, rho=0.1)[1]
        assert not det[0] and (det.sum() == 0 if bad == np.inf else det.sum() <= 1)
        det2 = E.budget_gate(A, lp, H, Wb, 0.05, rho=0.1, shard=np.array([0, 1, 1, 1, 1]))[1]
        assert not det2[0] and det2[1:].sum() >= 0                             # other shard unaffected by inf
    for g in (0.0, -1.0, np.nan, np.inf):
        assert E.budget_gate(A, lp, H, np.full(5, .02), g)[0] is A


# ----------------------------------------------------------------------------------------------- guards
@pytest.mark.parametrize("N", [1024, 2048, 4096, 8192, 16384, 32768])
def test_guards_bit_identical_and_production_shapes(N):
    """Gate off / rho <= 0 / g_norm <= 0: coef itself (float32 and (1,8,7)-stored float32); on: dtype kept and kept
    entries bitwise; impl/e3 re-exports are the same objects (graded guard allow_graded=False unchanged);
    energy_select at production shapes (ragged groups of 8 + a tail)."""
    rng = np.random.default_rng(N)
    nt = N + 3                                                        # non-divisible token count
    coef = rn_1_8_7(rng.standard_normal(nt))
    lp, H, w = -rng.random(nt) * 3, rng.random(nt) * 2, rng.random(nt)
    for kw in (dict(on=False), dict(rho=0.0), dict(rho=-1.0)):
        assert E.budget_gate(coef, lp, H, w, 1.0, **kw)[0] is coef
    out, det, info = E.budget_gate(coef, lp, H, w, 1e-3 * nt ** -0.5, rho=0.1, shard=np.arange(nt) % 8)
    assert out.dtype == coef.dtype and out[~det].tobytes() == coef[~det].tobytes() and np.all(out[det] == 0)
    assert E.replay is E3.replay and E.cov_gate is E3.cov_gate and E.seq_logratio is E3.seq_logratio
    gid = np.arange(N) // 8
    A, W = rng.standard_normal(N), rng.random(N)
    sel, mult, info = E.energy_select(A, W, 2, gid=gid)                      # auto: m^2 = 4 < 8 -> HH
    assert sel.size <= 2 * (N // 8) and np.all(mult > 0) and info["method"] == "hh"
    sel, mult, info = E.energy_select(A, W, 3, gid=gid)                      # auto: m^2 = 9 >= 8 -> priority
    assert sel.size == 3 * (N // 8) and info["method"] == "priority"


def test_auto_rule_per_pool():
    """auto: priority iff m >= 2 and m^2 >= N (per pool), else HH; m = 1 -> HH; Nnz <= m -> exact pool mean;
    mixed pools in one call: priority pools consume N uniforms first, then HH draws."""
    rng = np.random.default_rng(21)
    for N, m, want in ((16, 4, "priority"), (17, 4, "hh"), (64, 8, "priority"), (63, 7, "hh"), (5, 1, "hh")):
        assert E.energy_select(rng.standard_normal(N), rng.random(N), m)[2]["method"] == want
    A = np.r_[np.zeros(14), 1.0, -2.0]
    sel, mult, info = E.energy_select(A, np.ones(16), 2)                      # m^2 < N but Nnz = 2 <= m: exact
    assert np.array_equal(sel, [14, 15]) and np.all(mult == 1 / 16) and info["priority_pool"].all()
    gid = np.r_[np.zeros(4, int), np.ones(20, int)]                           # pool 0: 4 <= 9 priority; pool 1: HH
    A, W = rng.standard_normal(24), rng.random(24)
    u = rng.random(24 + 3)
    sel, mult, info = E.energy_select(A, W, 3, gid=gid, rng=_Seq(u))
    assert info["method"] == "mixed" and info["priority_pool"].tolist() == [True, False]
    s0, m0, _ = E.energy_select(A[:4], W[:4], 3, rng=_Fixed(u[:4]))
    s1, m1, _ = E.energy_select(A[4:], W[4:], 3, method="hh", rng=_Fixed(u[24:]))
    assert np.array_equal(sel, np.r_[s0, s1 + 4]) and np.allclose(mult, np.r_[m0, m1], rtol=1e-14, atol=0)


class _Seq:
    """Stub generator returning consecutive slices of a fixed stream."""

    def __init__(self, x):
        self.x, self.i = np.asarray(x, np.float64), 0

    def random(self, n):
        self.i += n
        return self.x[self.i - n:self.i].copy()


def test_empty_inputs():
    e = np.zeros(0)
    for meth in ("priority", "hh"):
        sel, mult, info = E.energy_select(e, e, 2, method=meth)
        assert sel.size == 0 and mult.size == 0
    out, det, info = E.budget_gate(e, e, e, e, 1.0)
    assert out.shape == (0,) and info["n_detached"] == 0
