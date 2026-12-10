"""Gate-2 machine verification for THM-E3 — stale replay into all-zero groups and covariance gates.

Merged by coordinator math-swarm-3-stochastic-dynamical from self-contained part files (sources listed in the
PART banners below; colliding top-level helper names are prefixed with the part tag). Theory part: exact enumeration
on tabular softmax sequence policies, closed forms against quadrature (binary64 < 1e-13); precision part: fp32 /
(1,8,7) / e4m3; implementation part: impl/e3_stale_replay_cov_gate.py against naive loops and exact expectations.
Run: pytest -q verify/test_thm_e3_stale_replay_cov_gate.py
"""
from __future__ import annotations


# ====================================================================================================
# PART [e3t]  (merged from scratch/coord-3/wave3/e3/test_e3_replay.py)
# ====================================================================================================
"""E3 -- staleness-bounded replay into degenerate groups, ratio truncation, priority frontier, covariance gate.

Self-contained machine verification for PART_E3.md (same directory).  Exact enumeration on small tabular-softmax
sequence policies with a stop action (no Monte Carlo for any identity), closed forms checked against quadrature,
binary64 identities to < 1e-11, one (1,8,7) low-mantissa experiment.  Helpers are prefixed `_e3_`, tests `test_e3_`.
Run: pytest -q scratch/coord-3/wave3/e3/test_e3_replay.py
"""

import itertools
import math

import numpy as np
from scipy import integrate
from scipy.stats import norm

_e3_TOL = 1e-12


# ============================================================================================== model
class _e3_Model:
    """Tokens 0..K-1 plus stop (= K).  A trajectory ends at stop or after Lmax tokens.
    logits[h, z] = <F[h, z, :], theta>;  feat=None is the tabular parametrisation (theta = logits).
    Rewards: R[tau] given by `reward` (array over trajectories) or a random binary table."""

    def __init__(self, K=2, Lmax=2, seed=0, feat=None, reward=None, p_succ=0.4):
        rng = np.random.default_rng(seed)
        self.K, self.Lmax, self.A = K, Lmax, K + 1
        self.hists = [h for l in range(Lmax) for h in itertools.product(range(K), repeat=l)]
        self.hidx = {h: i for i, h in enumerate(self.hists)}
        self.H = len(self.hists)
        trajs = []
        for h in self.hists:
            trajs.append(h + (K,))
            if len(h) == Lmax - 1:
                trajs.extend(h + (z,) for z in range(K))
        self.trajs, self.T = trajs, len(trajs)
        # token list per trajectory: (history index, action)
        self.steps = [[(self.hidx[t[:i]], t[i]) for i in range(len(t))] for t in trajs]
        self.pdim = self.H * self.A if feat is None else feat
        self.F = (np.eye(self.pdim).reshape(self.H, self.A, self.pdim) if feat is None
                  else rng.normal(size=(self.H, self.A, feat)))
        if reward is None:
            reward = (rng.random(self.T) < p_succ).astype(float)
            if reward.sum() == 0:
                reward[-1] = 1.0
            if reward.sum() == self.T:
                reward[0] = 0.0
        self.R = np.asarray(reward, dtype=float)
        # occupancy indicator: N[tau, h, z] = 1 if tau takes action z at history h
        N = np.zeros((self.T, self.H, self.A))
        for i, st in enumerate(self.steps):
            for (h, z) in st:
                N[i, h, z] += 1.0
        self.N = N
        self.visit = N.sum(2)                          # visit[tau, h] in {0,1}

    # ---------------------------------------------------------------- policy quantities
    def logits(self, theta):
        return self.F @ theta

    def P(self, theta):
        x = self.logits(theta)
        x = x - x.max(1, keepdims=True) if not np.iscomplexobj(x) else x
        e = np.exp(x)
        return e / e.sum(1, keepdims=True)

    def traj_p(self, theta):
        P = self.P(theta)
        return np.array([np.prod([P[h, z] for (h, z) in st]) for st in self.steps])

    def scores(self, theta):
        """S[tau] = grad_theta log p_theta(tau), shape (T, pdim)."""
        P = self.P(theta)
        step = self.F - np.einsum("hz,hzp->hp", P, self.F)[:, None, :]     # (H, A, pdim)
        return np.einsum("thz,hzp->tp", self.N, step)

    def token_scores(self, theta):
        P = self.P(theta)
        return self.F - np.einsum("hz,hzp->hp", P, self.F)[:, None, :]

    def J(self, theta, R=None):
        R = self.R if R is None else R
        return float(np.real(self.traj_p(theta) @ R))

    def gradJ(self, theta, R=None):
        R = self.R if R is None else R
        return (self.traj_p(theta) * R) @ self.scores(theta)

    def pi_h(self, theta):
        """pi(h) = probability that a trajectory passes through history h."""
        return self.traj_p(theta) @ self.visit

    def Q(self, theta, R=None):
        """Q(h, z) = E[R | h, z] (nan where (h, z) unreachable has prob 0 -> computed as ratio)."""
        R = self.R if R is None else R
        p = self.traj_p(theta)
        num = np.einsum("t,thz->hz", p * R, self.N)
        den = np.einsum("t,thz->hz", p, self.N)
        return num / den


def _e3_complex_grad(f, theta, h=1e-30):
    """Complex-step gradient (exact to rounding for real-analytic f)."""
    g = np.zeros_like(theta, dtype=float)
    for i in range(theta.size):
        e = np.zeros_like(theta, dtype=complex)
        e[i] = 1j * h
        g[i] = np.imag(f(theta.astype(complex) + e)) / h
    return g


# ============================================================================== replay estimator
def _e3_loo(R):
    G = R.shape[-1]
    return (R.sum(-1, keepdims=True) - R) / (G - 1)


def _e3_group_update(Rf, Sf, Rr, Sr, wr, a=1.0, variant="W"):
    """Replay-augmented update of one group (sample level).

    Rf (G,), Sf (G, d): fresh rewards and sequence scores; Rr (m,), Sr (m, d), wr (m,): injected replay
    rewards, scores under the CURRENT policy and (detached) ratio weights.  Non-degenerate group: plain LOO.
    Degenerate group (max Rf == 0): variant "W" (combined-group LOO baseline) or "N" (fresh coefficients 0)."""
    G = Rf.shape[0]
    if Rf.max() > 0 or Rr is None or len(Rr) == 0:
        return ((Rf - _e3_loo(Rf)) / G) @ Sf
    m = Rr.shape[0]
    n = G + m - 1
    beta = Rr.sum() / n                                   # LOO mean seen by every fresh sample
    Ar = Rr - (Rr.sum() - Rr) / n                         # LOO over the other G + m - 1 samples
    out = (a / m) * ((wr * Ar) @ Sr)
    if variant == "W":
        out = out + (-beta / G) * Sf.sum(0)
    return out


def _e3_expect_update(model, theta, G, cache_p, wfun, m=1, a=1.0, variant="W", R=None):
    """Brute-force E[U] and E|U|^2 over all fresh G-tuples and replay m-tuples (cache law cache_p)."""
    R = model.R if R is None else R
    p = model.traj_p(theta)
    S = model.scores(theta)
    w = wfun(np.arange(model.T))
    T = model.T
    EU = np.zeros(model.pdim)
    EU2 = 0.0
    csupp = np.flatnonzero(cache_p > 0)
    rep_tuples = list(itertools.product(csupp, repeat=m))
    rep_prob = np.array([np.prod(cache_p[list(t)]) for t in rep_tuples])
    for tup in itertools.product(range(T), repeat=G):
        idx = list(tup)
        pf = np.prod(p[idx])
        if pf == 0:
            continue
        Rf = R[idx]
        if Rf.max() > 0:
            u = _e3_group_update(Rf, S[idx], None, None, None)
            EU += pf * u
            EU2 += pf * (u @ u)
        else:
            for t, pr in zip(rep_tuples, rep_prob):
                j = list(t)
                u = _e3_group_update(Rf, S[idx], R[j], S[j], w[j], a=a, variant=variant)
                EU += pf * pr * u
                EU2 += pf * pr * (u @ u)
    return EU, EU2


def _e3_stale_model(seed=3, K=2, Lmax=2, k=1.0, step=0.6, reward=None):
    m = _e3_Model(K=K, Lmax=Lmax, seed=seed, reward=reward)
    rng = np.random.default_rng(seed + 100)
    theta = rng.normal(size=m.pdim) * 0.7
    d = m.gradJ(theta)
    d = d / np.linalg.norm(d)
    theta_old = theta - k * step * d
    return m, theta, theta_old


def _e3_bandit2(p1_new, p1_old):
    """Two-armed bandit, tabular logits (2 coordinates), reward on arm 1 only."""
    pn = np.array([1 - p1_new, p1_new])
    po = np.array([1 - p1_old, p1_old])
    S = np.eye(2) - pn[None, :]                          # S[a] = e_a - p
    return pn, po, S


# ================================================================================ log-normal model
def _e3_bs_call(sig, c):
    """E[(rho - c)^+] for log rho ~ N(-sig^2/2, sig^2)  (Black-Scholes call, forward 1, strike c)."""
    if sig == 0:
        return max(0.0, 1.0 - c)
    lc = math.log(c)
    return norm.cdf((-lc + sig * sig / 2) / sig) - c * norm.cdf((-lc - sig * sig / 2) / sig)


def _e3_trunc_moments(sig, c):
    """(E min(rho,c), E min(rho,c)^2) for log rho ~ N(-sig^2/2, sig^2)."""
    lc = math.log(c)
    m1 = norm.cdf((lc - sig * sig / 2) / sig) + c * norm.cdf((-lc - sig * sig / 2) / sig)
    m2 = math.exp(sig * sig) * norm.cdf((lc - 1.5 * sig * sig) / sig) + c * c * norm.cdf((-lc - sig * sig / 2) / sig)
    return m1, m2


def _e3_sigma2_max(c, eps):
    from scipy.optimize import brentq
    s = brentq(lambda s: _e3_bs_call(s, c) - eps, 1e-9, 20.0, xtol=1e-14)
    return s * s


def _e3_kmax(s2_hat, c=2.0, eps=0.05, kcap=8):
    return int(min(kcap, math.floor(_e3_sigma2_max(c, eps) / s2_hat)))


# ===================================================================================== gate helpers
def _e3_entropy(p):
    p = np.asarray(p)
    return -np.sum(p * np.log(p))


def _e3_tok_effects(p, z, A):
    """Exact first-order entropy effects (per unit step) of one token update A * s(h, z) at a history with
    next-token law p.  Returns (natural, vanilla): d/deta H(softmax(theta + eta * A * dir)) at eta = 0 with
    dir = e_z / p_z (per-history Fisher preimage of s) and dir = e_z - p (vanilla logit gradient)."""
    H = _e3_entropy(p)
    ell = np.log(p)
    nat = -A * (ell[z] + H)
    van = -A * (p[z] * (ell[z] + H) - np.sum(p * p * (ell + H)))
    return nat, van


def _e3_select_gate(C, frac_n, omega=0.0):
    """Indices of the top `frac_n` statistics among those > omega (stable tie-break by index)."""
    idx = np.flatnonzero(C > omega)
    if idx.size == 0 or frac_n <= 0:
        return np.array([], dtype=int)
    order = idx[np.argsort(-C[idx], kind="stable")]
    return np.sort(order[:frac_n])


def _e3_budget_gate(C, budget):
    """Smallest set T such that the kept first-order natural entropy decrease sum_{t not in T} C_t <= budget
    (greedy, largest C first; stops early if only C <= 0 remain).  Returns (T, kept sum)."""
    order = np.argsort(-C, kind="stable")
    kept = C.sum()
    T = []
    for i in order:
        if kept <= budget or C[i] <= 0:
            break
        T.append(i)
        kept -= C[i]
    return np.array(sorted(T), dtype=int), kept


# ===================================================================================== cost model
def _e3_cost_model(Ntok, frac_degenerate, m_inject=2, G=8, Lbar=None):
    """Extra work of replay injection per batch of Ntok fresh tokens (G samples per group, mean length Lbar).
    Returns dict: extra forward tokens, extra bytes stored (fp32 old logprob + int32 staleness per entry),
    extra scalar flops for ratios (2 per replay token: subtract, accumulate)."""
    Lbar = Lbar or 256
    groups = Ntok / (G * Lbar)
    rep_tok = groups * frac_degenerate * m_inject * Lbar
    return {"extra_fwd_tokens": rep_tok, "extra_flops_ratio": 2 * rep_tok + 2 * groups * frac_degenerate * m_inject,
            "cache_bytes_per_entry_token": 4, "extra_fwd_ratio": rep_tok / Ntok}


# =================================================================================================
# T1 -- gate algebra: exact expectation, second moment, objective transform
# =================================================================================================
def test_e3_t1_gate_algebra_exact():
    """E[U] = gradJ + a P0^G Gamma_c + E[beta] P0^(G-1) grad P(R>0)  (variant W), brute force vs formula."""
    worst = 0.0
    for seed, reward in [(5, None), (11, None), (7, "graded")]:
        if reward == "graded":
            rr = np.array([0.0, 0.5, 1.0, 0.0, 0.5, 0.0, 1.0])
            mod, th, tho = _e3_stale_model(seed=seed, reward=rr)
        else:
            mod, th, tho = _e3_stale_model(seed=seed)
        R = mod.R
        p, p_old = mod.traj_p(th), mod.traj_p(tho)
        rho = p / p_old
        gJ = mod.gradJ(th)
        pos = (R > 0).astype(float)
        P0 = 1.0 - float(p @ pos)
        g_pos = mod.gradJ(th, R=pos)                       # grad P(R > 0)
        for G, m, cache, variant, a in [(2, 1, "succ", "W", 1.0), (3, 2, "succ", "W", 0.7), (3, 1, "uncond", "W", 1.0),
                                        (2, 2, "uncond", "N", 1.3), (3, 2, "uncond", "W", 1.0)]:
            c = p_old.copy() if cache == "uncond" else p_old * pos / (p_old @ pos)
            EU, _ = _e3_expect_update(mod, th, G, c, lambda i: rho[i], m=m, a=a, variant=variant)
            n = G + m - 1
            # Gamma_c = E[w_j A'_j S'_j] = E_c[rho R S] - (m-1) E_c[R]/n * E_c[rho S]
            Ec_rhoRS = (c * rho * R) @ mod.scores(th)
            Ec_rhoS = (c * rho) @ mod.scores(th)
            Ec_R = float(c @ R)
            Gamma = Ec_rhoRS - (m - 1) * Ec_R / n * Ec_rhoS
            pred = gJ + a * P0 ** G * Gamma
            if variant == "W":
                pred = pred + (m * Ec_R / n) * P0 ** (G - 1) * g_pos
            worst = max(worst, np.abs(EU - pred).max())
            if reward is None:                             # binary: closed-form scalar multiples of grad J
                Jold = float(p_old @ R)
                if cache == "succ":
                    s = 1 + a * P0 ** G * (G / n) / Jold + (m / n) * P0 ** (G - 1) * (variant == "W")
                else:
                    s = 1 + a * P0 ** G + (m * Jold / n) * P0 ** (G - 1) * (variant == "W")
                worst = max(worst, np.abs(EU - s * gJ).max())
    assert worst < 1e-13, worst


def test_e3_t1_second_moment_exact():
    """E|U|^2 = E|g_fresh|^2 + P0^G E[|U_D|^2 | D] with the closed form of the D-part (success cache)."""
    mod, th, tho = _e3_stale_model(seed=5)
    R = mod.R
    p, p_old = mod.traj_p(th), mod.traj_p(tho)
    rho = p / p_old
    S = mod.scores(th)
    J = float(p @ R)
    P0 = 1 - J
    gJ = mod.gradJ(th)
    c = p_old * R / (p_old @ R)
    for G, m, a in [(2, 1, 1.0), (3, 2, 0.8), (2, 2, 1.0)]:
        EU2 = _e3_expect_update(mod, th, G, c, lambda i: rho[i], m=m, a=a)[1]
        # fresh-only second moment (zero on D)
        Ef = 0.0
        for tup in itertools.product(range(mod.T), repeat=G):
            idx = list(tup)
            if R[idx].max() == 0:
                continue
            u = _e3_group_update(R[idx], S[idx], None, None, None)
            Ef += np.prod(p[idx]) * (u @ u)
        n = G + m - 1
        Ap, beta = G / n, m / n
        mu_c = (c * rho) @ S
        m2_c = float(c @ (rho ** 2 * np.sum(S * S, 1)))
        p0 = p * (R == 0) / P0
        mu0 = p0 @ S                                       # = -gradJ / P0
        e0 = float(p0 @ np.sum(S * S, 1))
        rep2 = (a * Ap) ** 2 * (m2_c / m + (1 - 1 / m) * mu_c @ mu_c)
        cross = -2 * a * Ap * beta * (mu_c @ mu0)
        fr2 = beta ** 2 * (e0 / G + (1 - 1 / G) * mu0 @ mu0)
        pred = Ef + P0 ** G * (rep2 + cross + fr2)
        assert abs(EU2 - pred) < 1e-13 * max(1, EU2), (EU2, pred)
        assert np.abs(mu0 + gJ / P0).max() < 1e-14


def test_e3_t1_objective_transform_shared_params():
    """Shared parameters, B contexts: sum_q omega(J_q) grad J_q == grad sum_q Phi_q(J_q) (complex step)."""
    rng = np.random.default_rng(1)
    d = 5
    mods = [_e3_Model(seed=s, feat=d) for s in (21, 22, 23)]
    th = rng.normal(size=d) * 0.5
    G, m, a = 4, 2, 1.0
    n = G + m - 1
    Jold = [0.2, 0.35, 0.5]                              # fixed cache constants per context
    cq = [a * (G / n) / jo for jo in Jold]
    beta = m / n

    def Phi(J, c):
        return J - c * (1 - J) ** (G + 1) / (G + 1) - beta * (1 - J) ** G / G

    def total(t):
        return sum(Phi(mm.traj_p(t) @ mm.R, c) for mm, c in zip(mods, cq))

    field = sum((1 + c * (1 - mm.J(th)) ** G + beta * (1 - mm.J(th)) ** (G - 1)) * mm.gradJ(th)
                for mm, c in zip(mods, cq))
    grad = _e3_complex_grad(total, th)
    assert np.abs(field - grad).max() < 1e-13
    # Phi increasing and concave on [0, 1]
    Js = np.linspace(0, 1, 101)
    for c in cq:
        d1 = 1 + c * (1 - Js) ** G + beta * (1 - Js) ** (G - 1)
        d2 = -c * G * (1 - Js) ** (G - 1) - beta * (G - 1) * (1 - Js) ** (G - 2)
        assert d1.min() >= 1 and d2.max() <= 0


# =================================================================================================
# T2 -- ratio variants: truncated sequence IS (bias formula, TV / chi^2 bounds, tightness), token level
# =================================================================================================
def test_e3_t2_truncation_bias_bounds_and_tightness():
    for seed in (5, 9, 13):
        for k in (0.5, 1.5, 3.0, 6.0):
            mod, th, tho = _e3_stale_model(seed=seed, k=k, Lmax=3)
            R = mod.R
            p, po = mod.traj_p(th), mod.traj_p(tho)
            rho = p / po
            S = mod.scores(th)
            f = (R - 0.3)[:, None] * S                       # constant baseline b = 0.3
            M = np.linalg.norm(f, axis=1).max()
            tv = 0.5 * np.abs(p - po).sum()
            chi2 = float(po @ (rho - 1) ** 2)
            for cb in (1.0, 1.5, 2.0, 4.0):
                w = np.minimum(rho, cb)
                bias = (po * w) @ f - (p @ f)               # E_old[min(rho,c) f] - grad
                exact = -(po * np.maximum(rho - cb, 0)) @ f
                assert np.abs(bias - exact).max() < 1e-14
                ex = float(po @ np.maximum(rho - cb, 0))
                assert np.linalg.norm(bias) <= M * ex + 1e-15
                assert ex <= tv + 1e-15
                if cb > 1:
                    assert ex <= chi2 / (4 * (cb - 1)) + 1e-15
                    m2 = float(po @ w ** 2)
                    assert m2 <= min(cb * float(po @ w), 1 + chi2) + 1e-14
                if rho.max() <= cb:
                    assert np.abs(bias).max() < 1e-15       # truncation never binds -> exactly unbiased
    # vector bound attained exactly: two-armed bandit, reward on arm 1, b = 0, rho > c only on arm 1
    pn, po, S = _e3_bandit2(0.6, 0.2)
    rho = pn / po
    cb = 2.0
    f = np.array([0.0, 1.0])[:, None] * S
    bias = -(po * np.maximum(rho - cb, 0)) @ f
    M = np.linalg.norm(f, axis=1).max()
    assert abs(np.linalg.norm(bias) - M * float(po @ np.maximum(rho - cb, 0))) < 1e-15
    # chi^2 inequality E(rho-c)^+ <= chi2/(4(c-1)) is sharp under E rho = 1: two-point law, ratio -> 1
    for cb in (1.5, 2.0, 5.0):
        eps = 1e-7
        hi = 2 * cb - 1
        lo = (1 - hi * eps) / (1 - eps)
        ex = eps * (hi - cb)
        chi2 = eps * (hi - 1) ** 2 + (1 - eps) * (lo - 1) ** 2
        assert ex / (chi2 / (4 * (cb - 1))) > 1 - 1e-5
    # TV bound sharp as c -> 1
    assert abs(float(po @ np.maximum(rho - 1.0, 0)) - 0.5 * np.abs(pn - po).sum()) < 1e-15


def test_e3_t2_token_level_first_order_vs_sequence():
    """Token-level ratios: E_old[sum_t rho_t R s_t] = sum_h pi_old(h) sum_z grad p_theta(z|h) Q_old(h,z) (exact);
    bias is Theta(k) (first order) while truncated sequence IS is exactly unbiased for small k; PPO-clip formula."""
    mod0 = _e3_Model(seed=8, Lmax=3)
    rng = np.random.default_rng(4)
    th = rng.normal(size=mod0.pdim) * 0.7
    dvec = rng.normal(size=mod0.pdim)
    dvec /= np.linalg.norm(dvec)
    R = mod0.R
    Ptok = mod0.token_scores(th)                           # (H, A, pdim)
    ratios = []
    for k in (1e-3, 2e-3, 4e-3, 0.3, 1.0):
        tho = th - k * dvec
        p, po = mod0.traj_p(th), mod0.traj_p(tho)
        Pn, Po = mod0.P(th), mod0.P(tho)
        rt = Pn / Po                                       # rho(z|h)
        # brute force token-level estimator expectation under p_old
        tok = np.zeros(mod0.pdim)
        for i, st in enumerate(mod0.steps):
            for (h, z) in st:
                tok += po[i] * rt[h, z] * R[i] * Ptok[h, z]
        pi_old = mod0.pi_h(tho)
        Qo = np.nan_to_num(mod0.Q(tho))
        gradp = Pn[:, :, None] * Ptok                      # grad p_theta(z|h) in tabular coords
        formula = np.einsum("h,hz,hzp->p", pi_old, Qo, gradp)
        assert np.abs(tok - formula).max() < 1e-14
        gJ = mod0.gradJ(th)
        bias = tok - gJ
        # tabular bound ||bias|| <= sqrt2 sum_hz |rho(z|h) M_old(h,z) - M_th(h,z)|,  M(h,z) = E[R; (h,z) visited]
        Mo = np.einsum("t,thz->hz", po * R, mod0.N)
        Mt = np.einsum("t,thz->hz", p * R, mod0.N)
        b1 = math.sqrt(2) * np.abs(rt * Mo - Mt).sum()
        tv = 0.5 * np.abs(p - po).sum()
        dev = sum(po[i] * R[i] * sum(abs(rt[h, z] - 1) for (h, z) in st) for i, st in enumerate(mod0.steps))
        b2 = math.sqrt(2) * (dev + 2 * mod0.Lmax * tv)
        nb = np.linalg.norm(bias)
        assert nb <= b1 + 1e-15 <= b2 + 2e-15
        # truncated sequence-level IS at cbar = 2
        rho = p / po
        seq_bias = (po * np.minimum(rho, 2.0) * R) @ mod0.scores(th) - gJ
        if rho.max() <= 2.0:
            assert np.abs(seq_bias).max() < 1e-15
        ratios.append(nb / k)
        # PPO-clip gradient on A = R >= 0: weight rho_t * 1{rho_t <= 1 + eps}
        eps = 0.2
        ppo = np.zeros(mod0.pdim)
        for i, st in enumerate(mod0.steps):
            for (h, z) in st:
                if rt[h, z] <= 1 + eps:
                    ppo += po[i] * rt[h, z] * R[i] * Ptok[h, z]
        keep = (rt <= 1 + eps).astype(float)
        assert np.abs(ppo - np.einsum("h,hz,hzp->p", pi_old, Qo * keep, gradp)).max() < 1e-14
    # first-order: bias/k converges to a nonzero constant as k -> 0
    assert ratios[0] > 1e-3 and abs(ratios[1] / ratios[0] - 1) < 5e-3 and abs(ratios[2] / ratios[0] - 1) < 1e-2


# =================================================================================================
# T3 -- priority / selection frontier
# =================================================================================================
def _e3_phi_set(a, var, S, s0, V0, m):
    """Phi for a deterministic selected set S (signals a, variances var along/around u, E X_j = a_j u)."""
    x = s0 + a[S].sum() / m
    return x * x / (V0 + x * x + var[S].sum() / m ** 2)


def _e3_soft_set_law(w, m):
    """Exact law of the set drawn sequentially without replacement with probabilities proportional to w."""
    law = {}
    n = len(w)
    for perm in itertools.permutations(range(n), m):
        pr, rem = 1.0, w.sum()
        for j in perm:
            pr *= w[j] / rem
            rem -= w[j]
        key = tuple(sorted(perm))
        law[key] = law.get(key, 0.0) + pr
    return law


def _e3_phi_mixture(a, var, law, s0, V0, m):
    Ex, Ex2 = 0.0, 0.0
    for S, pr in law.items():
        S = list(S)
        x = s0 + a[S].sum() / m
        Ex += pr * x
        Ex2 += pr * (x * x + var[S].sum() / m ** 2)
    return Ex * Ex / (V0 + Ex2)


def test_e3_t3_index_scaling_convexity_dominance():
    rng = np.random.default_rng(0)
    from scipy.optimize import minimize_scalar
    # (i) with the injection scale optimised, Phi* depends on (a, m2) only through kappa = m2 / a^2
    for _ in range(20):
        s0, V0 = rng.random(), rng.random() * 3
        S0 = s0 * s0 + V0
        a1 = rng.random() + 0.1
        kap = 1 + rng.random() * 4
        best = []
        for a in (a1, 3 * a1):
            m2 = kap * a * a
            f = lambda al: -(s0 + al * a) ** 2 / (S0 + 2 * s0 * al * a + al * al * m2)
            best.append(-minimize_scalar(f, bounds=(0, 50 / a), method="bounded", options={"xatol": 1e-12}).fun)
        assert abs(best[0] - best[1]) < 1e-9
    # (ii) fixed scale, one injection drawn from q: Phi(q) is convex on the simplex -> a vertex is optimal
    for _ in range(50):
        n = 5
        a = rng.random(n)
        m2 = a * a + rng.random(n)
        s0, V0 = rng.random(), rng.random()
        S0 = s0 * s0 + V0
        phi = lambda q: (s0 + q @ a) ** 2 / (S0 + 2 * s0 * (q @ a) + q @ m2)
        q1, q2 = rng.dirichlet(np.ones(n)), rng.dirichlet(np.ones(n))
        assert phi(0.5 * (q1 + q2)) <= 0.5 * (phi(q1) + phi(q2)) + 1e-15
        assert max(phi(q1), phi(q2)) <= max(phi(np.eye(n)[j]) for j in range(n)) + 1e-15
    # (iii) dominance: a decreasing, var increasing in k -> the m freshest beat every set and every soft rule
    for _ in range(30):
        n, m = 6, int(rng.integers(1, 4))
        a = np.sort(rng.random(n) + 0.2)[::-1]
        var = np.sort(rng.random(n) * 2)
        s0, V0 = rng.random(), rng.random() * 5
        top = _e3_phi_set(a, var, list(range(m)), s0, V0, m)
        for S in itertools.combinations(range(n), m):
            assert _e3_phi_set(a, var, list(S), s0, V0, m) <= top + 1e-15
        ks = np.arange(1, n + 1)
        for lam in (0.0, 0.5, 1.0, 3.0):
            law = _e3_soft_set_law(np.exp(-lam * ks), m)
            assert _e3_phi_mixture(a, var, law, s0, V0, m) <= top + 1e-15


def test_e3_t3_binary_success_cache_priority_irrelevant():
    """Stored advantage A = 1 - LOO(original group) is independent of the stored success trajectory given k."""
    mod, th, tho = _e3_stale_model(seed=9)
    p, R = mod.traj_p(tho), mod.R
    G = 3
    joint = {}
    for tup in itertools.product(range(mod.T), repeat=G):
        if R[tup[0]] != 1:
            continue
        pr = np.prod(p[list(tup)])
        A = 1 - R[list(tup[1:])].mean()
        joint[(tup[0], A)] = joint.get((tup[0], A), 0.0) + pr
    tau_marg, A_marg = {}, {}
    for (t, A), pr in joint.items():
        tau_marg[t] = tau_marg.get(t, 0.0) + pr
        A_marg[A] = A_marg.get(A, 0.0) + pr
    tot = sum(joint.values())
    err = max(abs(pr / tot - tau_marg[t] * A_marg[A] / tot ** 2) for (t, A), pr in joint.items())
    assert err < 1e-15
    # conditional law of the stored trajectory is p_old(. | R = 1) for every advantage value
    c = p * R / (p @ R)
    for A in A_marg:
        cond = np.array([joint.get((t, A), 0.0) for t in range(mod.T)]) / A_marg[A]
        assert np.abs(cond - c).max() < 1e-14


def test_e3_t3_graded_priority_is_power_transform():
    """Graded rewards: selecting cache entries with prob ~ |R - beta|^gamma is the exact gradient of
    E_theta[psi(R)], psi(r) = 1{r>0} |r - beta|^gamma (r - beta), divided by Z * P_old(R>0)."""
    rr = np.array([0.0, 0.25, 1.0, 0.5, 0.0, 0.75, 0.25])
    mod, th, tho = _e3_stale_model(seed=7, reward=rr)
    p, po = mod.traj_p(th), mod.traj_p(tho)
    S = mod.scores(th)
    R = mod.R
    rho = p / po
    Ppos = float(po @ (R > 0))
    c = po * (R > 0) / Ppos
    for beta in (0.1, 0.4):
        for gam in (0.0, 1.0, 2.0):
            wsel = np.abs(R - beta) ** gam
            Z = float(c @ wsel)
            lhs = (c * wsel / Z * rho * (R - beta)) @ S
            psi = (R > 0) * np.abs(R - beta) ** gam * (R - beta)
            rhs = (p * psi) @ S / (Z * Ppos)
            assert np.abs(lhs - rhs).max() < 1e-14
    # psi is non-monotone at 0 whenever beta > 0: psi(0) = 0 > psi(0+) = -beta^(1+gamma)
    assert -(0.4 ** 2) < 0


def test_e3_t3_lognormal_closed_forms_and_kmax_table():
    for sig in (0.05, 0.3, 0.7, 1.5):
        for c in (1.5, 2.0, 5.0):
            mu = -sig * sig / 2
            dens = lambda x: norm.pdf(x, mu, sig)
            q1 = integrate.quad(lambda x: min(math.exp(x), c) * dens(x), mu - 14 * sig, mu + 14 * sig,
                                points=[math.log(c)], epsabs=1e-14, epsrel=1e-13, limit=200)[0]
            q2 = integrate.quad(lambda x: min(math.exp(x), c) ** 2 * dens(x), mu - 14 * sig, mu + 14 * sig,
                                points=[math.log(c)], epsabs=1e-14, epsrel=1e-13, limit=200)[0]
            m1, m2 = _e3_trunc_moments(sig, c)
            assert abs(m1 - q1) < 1e-11 and abs(m2 - q2) < 1e-11
            assert abs((1 - m1) - _e3_bs_call(sig, c)) < 1e-14
    # untruncated SNR = 1 / E rho^2 = exp(-sigma^2): soft priority exp(-lambda k) is proportional to SNR iff lambda = s^2
    for s2 in (0.05, 0.2):
        for k in range(1, 9):
            m1, m2 = _e3_trunc_moments(math.sqrt(s2 * k), 1e12)
            assert abs(m1 * m1 / m2 - math.exp(-s2 * k)) < 1e-12
    # truncated: signal decreasing, variance increasing, SNR decreasing in sigma (grid)
    sig = np.linspace(0.02, 3, 300)
    for c in (1.5, 2.0, 3.0, 5.0):
        mm = np.array([_e3_trunc_moments(s, c) for s in sig])
        snr = mm[:, 0] ** 2 / mm[:, 1]
        assert np.all(np.diff(mm[:, 0]) <= 1e-15) and mm[-1, 0] < mm[0, 0]
        vv = mm[:, 1] - mm[:, 0] ** 2                    # variance rises up to sigma^2 ~ 2.1, then falls
        assert np.all(np.diff(vv[sig <= 1.4]) > 0) and vv[-1] < vv.max()
        assert np.all(np.diff(snr) <= 1e-15) and snr[-1] < snr[0]
    # sigma^2_max table (relative truncation bias = BS call price)
    tab = {(c, e): _e3_sigma2_max(c, e) for c in (1.5, 2.0, 3.0, 5.0) for e in (0.01, 0.05, 0.1)}
    assert abs(tab[(2.0, 0.05)] - 0.3574) < 1e-4 and abs(tab[(2.0, 0.01)] - 0.1638) < 1e-4
    assert abs(tab[(3.0, 0.05)] - 0.6340) < 1e-4 and abs(tab[(1.5, 0.05)] - 0.1901) < 1e-4
    assert _e3_kmax(0.09) == 3 and _e3_kmax(0.05) == 7 and _e3_kmax(0.01) == 8 and _e3_kmax(0.4) == 0
    # soft-vs-hard frontier under the log-normal model (pool k = 1..8, one entry each, cbar = 2)
    ks = np.arange(1, 9)
    for s2 in (0.05, 0.1, 0.2):
        mm = np.array([_e3_trunc_moments(math.sqrt(s2 * k), 2.0) for k in ks])
        a, var = mm[:, 0], mm[:, 1] - mm[:, 0] ** 2 + 0.5 * mm[:, 1]   # + score noise E|Y - u|^2 = 0.5
        for m in (1, 2):
            for s0, V0 in ((0.0, 0.0), (1.0, 20.0)):
                top = _e3_phi_set(a, var, list(range(m)), s0, V0, m)
                for lam in (0.0, 0.5, 1.0, 2.0, 4.0):
                    law = _e3_soft_set_law(np.exp(-lam * ks), m)
                    assert _e3_phi_mixture(a, var, law, s0, V0, m) <= top + 1e-15


def test_e3_t3_exact_tabular_snr_vs_staleness():
    """NUMERICAL (exact enumeration): success cache from theta - k*step*u, u = grad J / |grad J|.
    Exact IS: direction exact for every k; SNR(k) <= 1.01 SNR(0) for all k and strictly smaller at k = 6;
    truncation (cbar = 2) bias obeys the model-free bound."""
    for seed in (5, 9, 13, 21):
        mod = _e3_Model(seed=seed, Lmax=3)
        rng = np.random.default_rng(seed + 100)
        th = rng.normal(size=mod.pdim) * 0.7
        u = mod.gradJ(th)
        u /= np.linalg.norm(u)
        S, R, p = mod.scores(th), mod.R, mod.traj_p(th)
        snr0 = None
        for k in (0, 0.5, 1, 2, 3, 4, 6):
            po = mod.traj_p(th - k * 0.5 * u)
            c = po * R / (po @ R)
            rho = p / po
            mean_ex = (c * rho) @ S
            assert np.abs(mean_ex - mod.gradJ(th) / (po @ R)).max() < 1e-12
            snr = (mean_ex @ u) ** 2 / float(c @ (rho ** 2 * np.sum(S * S, 1)))
            snr0 = snr if snr0 is None else snr0
            assert snr <= 1.01 * snr0
            w = np.minimum(rho, 2.0)
            bias = (c * w) @ S - mean_ex
            M = np.linalg.norm(S[R > 0], axis=1).max()
            assert np.linalg.norm(bias) <= M * float(c @ np.maximum(rho - 2.0, 0)) + 1e-14
        assert snr < snr0


# =================================================================================================
# T4 -- covariance / entropy gate
# =================================================================================================
def _e3_gate_group(mod, theta, idx, stat="nat", frac_n=1):
    """Gated group update (G samples, LOO advantages, top-`frac_n` token detachment within the group).
    Returns (gated update, gated-off part sum kappa*A*s / G)."""
    P = mod.P(theta)
    Hh = -np.sum(P * np.log(P), 1)
    Ptok = mod.token_scores(theta)
    R = mod.R[idx]
    G = len(idx)
    A = R - _e3_loo(R)
    toks = [(g, h, z) for g, i in enumerate(idx) for (h, z) in mod.steps[i]]
    ell = np.array([math.log(P[h, z]) for (_, h, z) in toks])
    At = np.array([A[g] for (g, _, _) in toks])
    if stat == "nat":
        C = At * (ell + np.array([Hh[h] for (_, h, _) in toks]))
    else:                                                     # batch-centred Clip-Cov statistic
        C = (ell - ell.mean()) * (At - At.mean())
    T = set(_e3_select_gate(C, frac_n).tolist())
    U = np.zeros(mod.pdim)
    off = np.zeros(mod.pdim)
    for i, (g, h, z) in enumerate(toks):
        if i in T:
            off += A[g] * Ptok[h, z] / G
        else:
            U += A[g] * Ptok[h, z] / G
    return U, off, toks, T, A


def test_e3_t4_gate_exact_expected_update_not_history_reweighting():
    """Exact expected gated update (tabular coordinates) and exact bias; the gate is NOT a history reweighting."""
    for stat in ("nat", "batchcov"):
        mod = _e3_Model(K=2, Lmax=2, seed=31)
        th = np.random.default_rng(2).normal(size=mod.pdim) * 0.9
        P = mod.P(th)
        pt = mod.traj_p(th)
        G = 3
        EU = np.zeros(mod.pdim)
        Moff = np.zeros((mod.H, mod.A))                       # E[(1/G) sum kappa A 1{(h,z)}]
        Mkeep = np.zeros((mod.H, mod.A))
        for tup in itertools.product(range(mod.T), repeat=G):
            idx = list(tup)
            pr = np.prod(pt[idx])
            U, off, toks, T, A = _e3_gate_group(mod, th, idx, stat=stat)
            EU += pr * U
            for i, (g, h, z) in enumerate(toks):
                (Moff if i in T else Mkeep)[h, z] += pr * A[g] / G
        pi = mod.pi_h(th)
        Phz = pi[:, None] * P
        Kkeep, Koff = Mkeep / Phz, Moff / Phz
        coord = Phz * (Kkeep - np.sum(P * Kkeep, 1, keepdims=True))   # pi(h) p(a|h) (K(h,a) - Kbar(h))
        assert np.abs(EU - coord.reshape(-1)).max() < 1e-14
        gJ = mod.gradJ(th)
        bias = -(Phz * (Koff - np.sum(P * Koff, 1, keepdims=True))).reshape(-1)
        assert np.abs((EU - gJ) - bias).max() < 1e-14
        assert np.linalg.norm(bias) > 1e-3                    # biased on this instance
        # history reweighting would mean EU_h = w(h) g_h block by block; it is not
        cosines = []
        for h in range(mod.H):
            eu, gh = EU.reshape(mod.H, mod.A)[h], gJ.reshape(mod.H, mod.A)[h]
            if np.linalg.norm(gh) > 1e-8 and np.linalg.norm(eu) > 1e-8:
                cosines.append(abs(eu @ gh) / np.linalg.norm(eu) / np.linalg.norm(gh))
        assert min(cosines) < 0.99, cosines


def test_e3_t4_entropy_effects_exact():
    rng = np.random.default_rng(3)
    for K in (3, 10, 50):
        for _ in range(5):
            x = rng.normal(size=K) * 2
            p = np.exp(x - x.max())
            p /= p.sum()
            z = int(rng.integers(K))
            A = rng.normal()
            nat, van = _e3_tok_effects(p, z, A)

            def Hof(eta_dir):
                y = x.astype(complex) + eta_dir
                e = np.exp(y - x.max())
                q = e / e.sum()
                return -np.sum(q * np.log(q))
            ez = np.eye(K)[z]
            dnat = np.imag(Hof(1e-30j * A * ez / p[z])) / 1e-30
            dvan = np.imag(Hof(1e-30j * A * (ez - p))) / 1e-30
            assert abs(dnat - nat) < 1e-12 * max(1, abs(nat)) and abs(dvan - van) < 1e-12 * max(1, abs(van))
            F = np.diag(p) - np.outer(p, p)
            assert np.abs(F @ (ez / p[z]) - (ez - p)).max() < 1e-14          # Fisher preimage of the score
            s2 = np.sum((ez - p) ** 2)
            assert abs(s2 - (1 - 2 * p[z] + np.sum(p * p))) < 1e-14 and s2 <= 2 * (1 - p[z]) ** 2 + 1e-15


def test_e3_t4_gate_pathwise_guarantees():
    rng = np.random.default_rng(4)
    for _ in range(40):
        n, K = 10, 6
        X = rng.normal(size=(n, K)) * 2
        Pm = np.exp(X - X.max(1, keepdims=True))
        Pm /= Pm.sum(1, keepdims=True)
        z = rng.integers(K, size=n)
        A = rng.normal(size=n)
        C = np.array([-_e3_tok_effects(Pm[i], z[i], A[i])[0] for i in range(n)])   # C = A (ell + H)
        dH_all = -C.sum()
        # (1) fraction gate maximises the first-order natural entropy change among all |T| <= f
        for f in (1, 2, 4):
            T = _e3_select_gate(C, f)
            gain = C[T].sum()
            best = max(C[list(S)].sum() for r in range(f + 1) for S in itertools.combinations(range(n), r))
            assert abs(gain - max(best, 0.0)) < 1e-12 and -(C.sum() - gain) >= dH_all - 1e-15
        # (2) detaching every C > 0 makes the kept first-order entropy change >= 0
        T = _e3_select_gate(C, n)
        assert -(C.sum() - C[T].sum()) >= -1e-15
        # (3) budget gate: minimum cardinality subject to kept decrease <= budget
        budget = 0.3 * max(C.sum(), 0.1)
        T, kept = _e3_budget_gate(C, budget)
        assert kept <= budget + 1e-15 or np.all(C[np.setdiff1d(np.arange(n), T)] <= 0)
        if kept <= budget + 1e-15:
            for r in range(len(T)):
                for S in itertools.combinations(range(n), r):
                    assert C.sum() - C[list(S)].sum() > budget - 1e-15
        # (4) bounded change: each token at its own history block -> ||Delta|| <= sum_T |A| ||s|| <= sqrt2 |T| max|A|
        T = _e3_select_gate(C, 3)
        snorm = np.sqrt(1 - 2 * Pm[np.arange(n), z] + np.sum(Pm * Pm, 1))
        D = np.zeros((n, K))
        for i in T:
            D[i] = A[i] * (np.eye(K)[z[i]] - Pm[i])
        assert np.linalg.norm(D) <= np.sum(np.abs(A[T]) * snorm[T]) + 1e-15
        assert np.sum(np.abs(A[T]) * snorm[T]) <= math.sqrt(2) * len(T) * np.abs(A).max() + 1e-15


def test_e3_t4_expected_gate_statistic_is_policy_covariance():
    """E[(1/G) sum_g sum_t A_g (ell_t + H_t) 1{h_t = h}] = pi(h) Cov_{p(.|h)}(log p(.|h), Q(h,.)) (LOO, G = 2, 3)."""
    mod = _e3_Model(K=2, Lmax=3, seed=17)
    th = np.random.default_rng(5).normal(size=mod.pdim)
    P = mod.P(th)
    pt = mod.traj_p(th)
    Hh = -np.sum(P * np.log(P), 1)
    Q = mod.Q(th)
    pi = mod.pi_h(th)
    V = np.sum(P * Q, 1)
    cov = np.sum(P * (np.log(P) + Hh[:, None]) * (Q - V[:, None]), 1)
    for G in (2, 3):
        acc = np.zeros(mod.H)
        for tup in itertools.product(range(mod.T), repeat=G):
            idx = list(tup)
            pr = np.prod(pt[idx])
            A = mod.R[idx] - _e3_loo(mod.R[idx])
            for g, i in enumerate(idx):
                for (h, z) in mod.steps[i]:
                    acc[h] += pr * A[g] * (math.log(P[h, z]) + Hh[h]) / G
        assert np.abs(acc - pi * cov).max() < 1e-14


def test_e3_t4_klcov_penalty_is_zero_on_policy():
    """Token penalties psi(log rho) with psi'(0) = 0 (k2: x^2/2, k3: e^x - 1 - x) have zero gradient at
    theta = theta_old and, away from it, a gradient psi'(log rho) s_t that shrinks |log rho| (proximal)."""
    rng = np.random.default_rng(6)
    K = 7
    x_old = rng.normal(size=K)
    z = 2
    lp = lambda x: x[z] - np.log(np.sum(np.exp(x)))
    for psi in (lambda t: t * t / 2, lambda t: np.exp(t) - 1 - t):
        f = lambda x: psi(lp(x) - lp(x_old.astype(complex)))
        g0 = _e3_complex_grad(f, x_old)
        assert np.abs(g0).max() < 1e-15
        x = x_old + rng.normal(size=K) * 0.3
        g = _e3_complex_grad(f, x)
        lr = float(np.real(lp(x) - lp(x_old)))
        step = x - 1e-4 * g
        assert abs(float(np.real(lp(step) - lp(x_old)))) < abs(lr)


# =================================================================================================
# T5 -- guards: bit-identity, low precision, cost table
# =================================================================================================
def _e3_batch_update(R, S, cache=None, a=1.0, variant="W"):
    """Batch reference: R (B, G), S (B, G, d); cache: dict q -> (Rr, Sr, wr).  Returns the (B, d) group updates.
    Fast path: no degenerate group or no cache entry -> the base LOO computation, untouched."""
    base = np.einsum("bg,bgd->bd", (R - _e3_loo(R)) / R.shape[1], S)
    if not cache:
        return base
    deg = np.flatnonzero(R.max(1) == 0)
    hit = [q for q in deg if q in cache and len(cache[q][0]) > 0]
    if not hit:
        return base
    out = base.copy()
    for q in hit:
        Rr, Sr, wr = cache[q]
        out[q] = _e3_group_update(R[q], S[q], Rr, Sr, wr, a=a, variant=variant)
    return out


def _e3_seq_logratio_fp32(lp_new, lp_old):
    d = lp_new.astype(np.float32) - lp_old.astype(np.float32)
    s = np.float32(0)
    for v in d:
        s = np.float32(s + v)
    return float(s)


def test_e3_guard_bit_identical_and_lowprec():
    rng = np.random.default_rng(7)
    B, G, d = 16, 8, 5
    for N in (1024, 2048, 4096, 8192, 16384, 32768):
        R = (rng.random((B, G)) < 0.5).astype(float)
        R[:, 0] = 1.0                                        # no degenerate group
        S = rng.normal(size=(B, G, d))
        base = np.einsum("bg,bgd->bd", (R - _e3_loo(R)) / G, S)
        cache = {q: (np.ones(2), rng.normal(size=(2, d)), np.ones(2)) for q in range(B)}
        assert _e3_batch_update(R, S, cache).tobytes() == base.tobytes()
        R[3] = 0.0                                           # degenerate but no cache entry
        base = np.einsum("bg,bgd->bd", (R - _e3_loo(R)) / G, S)
        assert _e3_batch_update(R, S, {5: cache[5]}).tobytes() == base.tobytes()
        out = _e3_batch_update(R, S, {3: cache[3]})
        others = np.setdiff1d(np.arange(B), [3])
        assert out[others].tobytes() == base[others].tobytes() and np.abs(out[3] - base[3]).max() > 0
        cm = _e3_cost_model(N, 0.0)
        assert cm["extra_fwd_tokens"] == 0 and cm["extra_flops_ratio"] == 0
    # gate with zero budget is the identity
    C = rng.normal(size=50)
    assert _e3_select_gate(C, 0).size == 0
    # sequence log-ratio: fp32 accumulation within its bound; (1,8,7) log-probs are not acceptable
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "verify"))
    from float_formats import rn_1_8_7
    u = 2.0 ** -24
    for L in (64, 1024, 4096):
        errs_bf = []
        for _ in range(5):
            lo = -rng.exponential(1.0, L)
            ln = lo + rng.normal(0, 0.05, L)
            ex = math.fsum(ln) - math.fsum(lo)
            e32 = abs(_e3_seq_logratio_fp32(ln, lo) - ex)
            Aa = float(np.sum(np.abs(ln) + np.abs(lo)))
            Dd = float(np.sum(np.abs(ln - lo)))
            assert e32 <= u * Aa + (L + 1) * u * (Dd + u * Aa) and e32 < 1e-4
            errs_bf.append(abs(_e3_seq_logratio_fp32(rn_1_8_7(ln).astype(np.float64), rn_1_8_7(lo).astype(np.float64)) - ex))
            assert errs_bf[-1] <= 2.0 ** -8 * Aa + (L + 1) * u * (Dd + 2.0 ** -8 * Aa)
        if L >= 1024:
            assert np.median(errs_bf) > 1e-2                 # > 1 % relative error of the weight
    # log-space truncated weight never overflows
    for ell in (-1e4, 0.0, 0.3, 1e4, np.inf):
        w = math.exp(min(ell, math.log(2.0)))
        assert 0.0 <= w <= 2.0


# =================================================================================================
# Addendum (after lit3): Scarf/Lo tight truncation bound, conditional TV, replacement variant, no-IS corner
# =================================================================================================
def _e3_scarf(c, chi2):
    """sup E[(rho - c)^+] over laws rho >= 0, E rho = 1, Var rho = chi2 (c >= 1)."""
    if chi2 <= 2 * c - 1:
        return 0.5 * (math.sqrt(chi2 + (c - 1) ** 2) - (c - 1))
    return 1.0 - c / (1.0 + chi2)


def test_e3_addendum_scarf_bound_attained_and_lp_sup():
    from scipy.optimize import linprog
    for c in (1.0, 1.5, 2.0, 4.0):
        for chi2 in (0.01, 0.3, 1.0, 2.5, 6.0, 20.0):
            B = _e3_scarf(c, chi2)
            # explicit attaining law
            if chi2 <= 2 * c - 1:
                d = math.sqrt(chi2 + (c - 1) ** 2)
                lo, hi = c - d, c + d
                q = (1 - lo) / (hi - lo)
            else:
                lo, hi, q = 0.0, 1 + chi2, 1 / (1 + chi2)
            assert lo >= -1e-15
            assert abs((1 - q) * lo + q * hi - 1) < 1e-12
            assert abs((1 - q) * (lo - 1) ** 2 + q * (hi - 1) ** 2 - chi2) < 1e-10 * max(1, chi2)
            assert abs(q * max(hi - c, 0) - B) < 1e-12
            # LP over a fine grid (variance <= chi2): nothing beats B
            grid = np.unique(np.concatenate([np.linspace(0, 3 * (1 + chi2) + c, 1500), [lo, hi, c]]))
            res = linprog(-np.maximum(grid - c, 0), A_ub=[(grid - 1) ** 2], b_ub=[chi2],
                          A_eq=[np.ones_like(grid), grid], b_eq=[1, 1], bounds=(0, None), method="highs")
            assert -res.fun <= B + 1e-9 and -res.fun >= B - 1e-6
            if c > 1:
                assert B <= chi2 / (4 * (c - 1)) + 1e-15
            assert B <= math.sqrt(chi2) / 2 + 1e-15
    # on the stale tabular models the realised E(rho - c)^+ respects B(c, chi2)
    for seed in (5, 9):
        for k in (1.0, 3.0, 6.0):
            mod, th, tho = _e3_stale_model(seed=seed, k=k, Lmax=3)
            p, po = mod.traj_p(th), mod.traj_p(tho)
            rho = p / po
            chi2 = float(po @ (rho - 1) ** 2)
            for c in (1.5, 2.0):
                assert float(po @ np.maximum(rho - c, 0)) <= _e3_scarf(c, chi2) + 1e-15


def test_e3_addendum_conditional_tv_amplification():
    """TV(pi(.|C), mu(.|C)) <= min(1, TV(pi, mu) / max(pi(C), mu(C)))."""
    rng = np.random.default_rng(12)
    worst = 0.0
    for _ in range(2000):
        n = int(rng.integers(3, 9))
        pi, mu = rng.dirichlet(np.ones(n) * 0.5), rng.dirichlet(np.ones(n) * 0.5)
        C = rng.random(n) < 0.5
        if not C.any():
            C[0] = True
        P, Q = pi[C].sum(), mu[C].sum()
        tvc = 0.5 * np.abs(pi[C] / P - mu[C] / Q).sum()
        tv = 0.5 * np.abs(pi - mu).sum()
        bound = min(1.0, tv / max(P, Q))
        assert tvc <= bound + 1e-14
        worst = max(worst, tvc / bound if bound > 0 else 0)
    assert worst > 0.99                                       # essentially attained


def test_e3_addendum_replacement_variant_and_corners():
    """Replacement variant (one fresh failure replaced by the replay, group size G, LOO):
    E[U] = (1 + a P0^G/(G J_old) + P0^(G-1)/G) grad J; at k = 0, a = 1: 1 + (1-p)^(G-1)/(G p) (lit3 / arXiv 2610.11128
    with LOO advantages); a = 0 (advantage-only reuse): 1 + (1-p)^(G-1)/G.  No-IS corner:
    E_{nu_old}[S] = grad log J - grad_theta KL(nu_old || nu_theta)."""
    for k in (0.0, 1.0):
        mod, th, tho = _e3_stale_model(seed=5, k=k)
        R = mod.R
        p, po = mod.traj_p(th), mod.traj_p(tho)
        S = mod.scores(th)
        rho = p / po
        c = po * R / (po @ R)
        J, Jold = float(p @ R), float(po @ R)
        gJ = mod.gradJ(th)
        P0 = 1 - J
        for G in (2, 3, 4):
            for a in (1.0, 0.0):
                EU = np.zeros(mod.pdim)
                for tup in itertools.product(range(mod.T), repeat=G):
                    idx = list(tup)
                    pf = np.prod(p[idx])
                    if R[idx].max() > 0:
                        EU += pf * _e3_group_update(R[idx], S[idx], None, None, None)
                        continue
                    kept = idx[:-1]                            # replace the last failure
                    for j in np.flatnonzero(c > 0):
                        u = (a * rho[j] * 1.0 * S[j] - (1.0 / (G - 1)) * S[kept].sum(0)) / G
                        EU += pf * c[j] * u
                pred = (1 + a * P0 ** G / (G * Jold) + P0 ** (G - 1) / G) * gJ
                assert np.abs(EU - pred).max() < 1e-14
                if k == 0 and a == 1.0:
                    assert abs((1 + a * P0 ** G / (G * Jold) + P0 ** (G - 1) / G) - (1 + P0 ** (G - 1) / (G * J))) < 1e-14
    # no-IS corner
    mod, th, tho = _e3_stale_model(seed=9, k=2.0)
    R = mod.R
    po = mod.traj_p(tho)
    nu_old = po * R / (po @ R)
    lhs = nu_old @ mod.scores(th)

    def kl(t):
        pt = mod.traj_p(t)
        nu = pt * R / (pt @ R)
        m = R > 0
        return np.sum(nu_old[m] * (np.log(nu_old[m]) - np.log(nu[m])))
    rhs = mod.gradJ(th) / mod.J(th) - _e3_complex_grad(kl, th)
    assert np.abs(lhs - rhs).max() < 1e-13


def _e3_corner_stats(seed, k, G=3, m=2):
    """Exact (s, Q) of the base LOO estimator and (Pt, Pv) of the degenerate-group term Y for each corner."""
    mod, th, tho = _e3_stale_model(seed=seed, k=k)
    R = mod.R
    p, po = mod.traj_p(th), mod.traj_p(tho)
    rho = p / po
    c = po * R / (po @ R)
    gJ = mod.gradJ(th)
    u = gJ / np.linalg.norm(gJ)
    EUb, EU2b = _e3_expect_update(mod, th, G, c, lambda i: rho[i], m=m, a=0.0, variant="N")   # = base
    out = {"base": (EUb @ u, EU2b)}
    for name, a, wf in (("advonly", 0.0, lambda i: rho[i]), ("IS", 1.0, lambda i: rho[i]),
                        ("trunc2", 1.0, lambda i: np.minimum(rho[i], 2.0)), ("noIS", 1.0, lambda i: np.ones(len(i)))):
        EU, EU2 = _e3_expect_update(mod, th, G, c, wf, m=m, a=a, variant="W")
        out[name] = ((EU - EUb) @ u, EU2 - EU2b, EU, EU2)
    return out, u


def test_e3_addendum_snr_additivity_and_corner_frontier():
    """F0: U = ghat + alpha 1_D Y has max_alpha Phi = s^2/Q + (Pt)^2/(Pv) (disjoint supports => SNRs add).
    Corner frontier (NUMERICAL, exact enumeration): advantage-only reuse is staleness-free; stale exact IS at a = 1
    can fall below no replay; every corner beats no replay once its scale is optimised."""
    from scipy.optimize import minimize_scalar
    tab = {}
    for seed in (5, 13):
        for k in (0.0, 1.0, 3.0):
            st, u = _e3_corner_stats(seed, k)
            s, Q = st["base"]
            for name in ("advonly", "IS", "trunc2", "noIS"):
                Pt, Pv, EU, EU2 = st[name]
                pred = s * s / Q + Pt * Pt / Pv
                f = lambda al: -(s + al * Pt) ** 2 / (Q + al * al * Pv)
                num = -minimize_scalar(f, bounds=(0, 100), method="bounded", options={"xatol": 1e-12}).fun
                assert abs(num - pred) < 1e-9 and pred <= 1 + 1e-12
                assert abs((EU @ u) ** 2 / EU2 - (s + Pt) ** 2 / (Q + Pv)) < 1e-12          # alpha = 1 consistency
                tab[(seed, k, name)] = ((EU @ u) ** 2 / EU2, pred)
            tab[(seed, k, "base")] = (s * s / Q, s * s / Q)
    for seed in (5, 13):
        a0 = tab[(seed, 0.0, "advonly")][0]
        assert all(abs(tab[(seed, k, "advonly")][0] - a0) < 1e-12 for k in (1.0, 3.0))       # no staleness at all
        assert a0 > tab[(seed, 0.0, "base")][0]
        assert tab[(seed, 0.0, "IS")][0] > a0
        for k in (0.0, 1.0, 3.0):
            for name in ("advonly", "IS", "trunc2", "noIS"):
                assert tab[(seed, k, name)][1] > tab[(seed, k, "base")][0]                    # optimised scale never hurts
    assert tab[(5, 3.0, "IS")][0] < tab[(5, 3.0, "base")][0]                                  # stale IS at a = 1 hurts
    assert tab[(13, 3.0, "noIS")][0] < tab[(13, 3.0, "base")][0]                              # no-IS at k = 3 hurts


# =================================================================================================
# Correction after e9-builder's counterexample: success caches need the scaled weight omega = Jhat_old * rho
# =================================================================================================
def _e3_scarf_mean(c, mu, var):
    """sup E[(X - c)^+] over X >= 0 with E X = mu, Var X = var (c >= mu > 0)."""
    if var <= 2 * c * mu - mu * mu:
        return 0.5 * (math.sqrt(var + (c - mu) ** 2) - (c - mu))
    return mu - c * mu * mu / (var + mu * mu)


def test_e3_fix_success_cache_guard_refuted_and_scaled_weight():
    from scipy.optimize import linprog
    from scipy.stats import binom
    # (a) general-mean Scarf bound: attained / never exceeded (LP)
    for c, mu, var in ((2.0, 0.3, 0.05), (2.0, 0.3, 3.0), (1.5, 1.0, 0.4), (2.0, 2.5 / 3, 1.0)):
        B = _e3_scarf_mean(c, mu, var)
        grid = np.unique(np.concatenate([np.linspace(0, 6 * (var + mu * mu) / mu + c, 2000), [c]]))
        res = linprog(-np.maximum(grid - c, 0), A_ub=[(grid - mu) ** 2], b_ub=[var],
                      A_eq=[np.ones_like(grid), grid], b_eq=[1, mu], bounds=(0, None), method="highs")
        assert -res.fun <= B + 1e-9 and -res.fun >= B - 2e-3
    assert abs(_e3_scarf_mean(2.0, 1.0, 0.7) - _e3_scarf(2.0, 0.7)) < 1e-15
    # (b) the variance guard of F6 assumes E_c rho = 1; for a success cache E_c rho = J / J_old (REFUTED as a guard)
    found = False
    for seed in range(12):
        mod = _e3_Model(K=2, Lmax=3, seed=seed, p_succ=0.3)
        th = np.random.default_rng(seed + 100).normal(size=mod.pdim) * 0.9
        R, p = mod.R, mod.traj_p(th)
        gJ = mod.gradJ(th)
        if not 0 < p @ R < 1:
            continue
        u = gJ / np.linalg.norm(gJ)
        S = mod.scores(th)
        for k in (2, 4):
            po = mod.traj_p(th - 0.3 * k * u)
            Jo = po @ R
            c = po * R / Jo
            rho = p / po
            assert abs(c @ rho - (p @ R) / Jo) < 1e-13
            lr = np.log(rho)
            var_old = po @ lr ** 2 - (po @ lr) ** 2
            naive = np.linalg.norm((c * np.maximum(rho - 2, 0)) @ S) / np.linalg.norm((c * rho) @ S)
            if var_old <= 0.3574 and naive > 0.05:
                found = True
            # scaled weight omega = J_old * rho is the exact IS weight from c to p_theta 1_C: mean J <= 1
            om = Jo * rho
            assert abs(c @ om - p @ R) < 1e-13 and np.abs((c * om) @ S - gJ).max() < 1e-13
            mu, var = c @ om, c @ om ** 2 - (c @ om) ** 2
            assert c @ np.maximum(om - 2, 0) <= _e3_scarf_mean(2.0, mu, var) + 1e-15
            # unbiased random scale: Jhat = LOO success rate of an original group of Go (independent of tau given k)
            Go = 8
            js = np.arange(Go)
            pb = binom.pmf(js, Go - 1, Jo)
            mix = sum(q * ((c * (j / (Go - 1)) * rho) @ S) for j, q in zip(js, pb))
            assert np.abs(mix - gJ).max() < 1e-12
    assert found
    # (c) T1.4 field with omega = J_old * rho (success cache, variant W): (1 + a A' P0^G + (m/n) P0^(G-1)) grad J
    mod, th, tho = _e3_stale_model(seed=5, k=2.0)
    R, p, po = mod.R, mod.traj_p(th), mod.traj_p(tho)
    Jo, J = po @ R, p @ R
    c = po * R / Jo
    for G, m, a in ((2, 1, 1.0), (3, 2, 1.0)):
        n = G + m - 1
        EU, _ = _e3_expect_update(mod, th, G, c, lambda i: Jo * p[i] / po[i], m=m, a=a)
        pred = (1 + a * (G / n) * (1 - J) ** G + (m / n) * (1 - J) ** (G - 1)) * mod.gradJ(th)
        assert np.abs(EU - pred).max() < 1e-14


def test_e3_fix_rule_comparison_exact():
    """NUMERICAL (exact closed forms of T1/T1.2, 10 contexts, G = 4, m = 1, step 0.3 k along u):
    naive a = 1 replay has median MSE >= 10x LOO; the scaled rule with the true J_old keeps Phi >= 0.98 Phi_base
    and MSE <= 2.5x LOO for every context and k <= 8; with the unbiased LOO-rate proxy Phi >= 0.98 Phi_base for k <= 2."""
    from scipy.stats import binom
    G, Go, cb = 4, 8, 2.0
    out = {}
    for seed in range(10):
        mod = _e3_Model(K=2, Lmax=2, seed=seed, p_succ=0.3)
        th = np.random.default_rng(seed + 100).normal(size=mod.pdim) * 0.9
        R, p, S = mod.R, mod.traj_p(th), mod.scores(th)
        J = p @ R
        if not 0 < J < 1:
            continue
        gJ = mod.gradJ(th)
        u = gJ / np.linalg.norm(gJ)
        P0 = 1 - J
        Q = 0.0
        for tup in itertools.product(range(mod.T), repeat=G):
            idx = list(tup)
            if R[idx].max() > 0:
                v = _e3_group_update(R[idx], S[idx], None, None, None)
                Q += np.prod(p[idx]) * (v @ v)
        p0 = p * (R == 0) / P0
        mu0, e0 = p0 @ S, p0 @ np.sum(S * S, 1)
        beta = 1.0 / G
        for k in (0, 1, 2, 4, 8):
            po = mod.traj_p(th - 0.3 * k * u)
            Jo = po @ R
            c = po * R / Jo
            rho = p / po
            js = np.arange(Go)
            pb = binom.pmf(js, Go - 1, Jo)
            rules = {"naive": [(np.minimum(rho, cb), 1.0)], "oracle": [(np.minimum(Jo * rho, cb), 1.0)],
                     "loo": [(np.minimum(j / (Go - 1) * rho, cb), q) for j, q in zip(js, pb)]}
            for name, wl in rules.items():
                mu = sum(q * ((c * w) @ S) for w, q in wl)
                m2 = sum(q * (c @ (w ** 2 * np.sum(S * S, 1))) for w, q in wl)
                EU = gJ + P0 ** G * (mu - beta * mu0)
                EU2 = Q + P0 ** G * (m2 - 2 * beta * mu @ mu0 + beta ** 2 * (e0 / G + (1 - 1 / G) * mu0 @ mu0))
                out.setdefault((name, k), []).append((((EU @ u) ** 2 / EU2) / ((gJ @ u) ** 2 / Q),
                                                      (EU2 - 2 * EU @ gJ + gJ @ gJ) / (Q - gJ @ gJ)))
    for k in (1, 2, 4, 8):
        assert np.median([r[1] for r in out[("naive", k)]]) >= 10
    for k in (0, 1, 2, 4, 8):
        assert min(r[0] for r in out[("oracle", k)]) >= 0.98 and max(r[1] for r in out[("oracle", k)]) <= 2.5
    for k in (0, 1, 2):
        assert min(r[0] for r in out[("loo", k)]) >= 0.98


# =================================================================================================
# GAP-R1: corrected staleness guard for success caches; impossibility of a sample-certified guard;
# push-down level for the advantage-only default
# =================================================================================================
def test_e3_gapR1_corrected_guard_and_impossibility():
    S2MAX = 0.3574
    found_naive_fail, worst_new, n_pass = False, 0.0, 0
    for Lmax in (2, 3):
        for seed in range(30):
            mod = _e3_Model(K=2, Lmax=Lmax, seed=seed, p_succ=0.3)
            th = np.random.default_rng(seed + 100).normal(size=mod.pdim) * 0.9
            R, p, S = mod.R, mod.traj_p(th), mod.scores(th)
            if not 0 < p @ R < 1:
                continue
            u = mod.gradJ(th)
            u /= np.linalg.norm(u)
            for k in (1, 2, 3, 4):
                po = mod.traj_p(th - 0.3 * k * u)
                Jo = po @ R
                c = po * R / Jo
                rho = p / po
                m = c > 0
                lr = np.log(rho[m])
                var_old = po @ np.log(rho) ** 2 - (po @ np.log(rho)) ** 2       # the old (behaviour-law) guard statistic
                var_c = c[m] @ lr ** 2 - (c[m] @ lr) ** 2                          # corrected: cache law
                lrc = lr + math.log(Jo / (p @ R))                                  # conditional ratio rho_c = rho J_old / J
                assert abs(var_c - (c[m] @ lrc ** 2 - (c[m] @ lrc) ** 2)) < 1e-12  # scale invariance
                rel = lambda w: np.linalg.norm((c * np.maximum(w - 2.0, 0)) @ S) / np.linalg.norm((c * w) @ S)
                if var_old <= S2MAX and rel(rho) > 0.05:
                    found_naive_fail = True                                         # the counterexample (naive weight)
                if var_c <= S2MAX:
                    n_pass += 1
                    worst_new = max(worst_new, rel(Jo * rho))                       # corrected guard, scaled weight
    assert found_naive_fail and n_pass >= 200 and worst_new <= 0.05
    # impossibility: a conditional law with Var(log rho_c) <= S2MAX whose scaled weight loses 84% of its mass to truncation,
    # while the offending atom is unseen in 32 cache draws with probability > 0.9 (mirrors e9-builder's k = 16 context)
    J, b, q = 0.073, 308.0, 0.003
    a = (1 - q * b) / (1 - q)
    var_log = q * (1 - q) * (math.log(b) - math.log(a)) ** 2
    frac = q * max(J * b - 2.0, 0) / J                                             # E(omega - 2)^+ / E omega, omega = J rho_c
    assert a > 0 and var_log <= S2MAX and frac >= 0.8 and (1 - q) ** 32 > 0.9
    # the exact Scarf certificate (true mean and variance of omega) is not fooled
    mu, var = J, J * J * (q * b * b + (1 - q) * a * a - 1)
    assert _e3_scarf_mean(2.0, mu, var) / mu >= frac - 1e-12


def test_e3_gapR1_advantage_only_pushdown_level():
    """Advantage-only default: Phi(beta) = (s + beta Pt)^2/(Q + beta^2 Pv); beta* = tQ/(sv); Phi(beta) >= Phi_base iff
    beta <= beta_thr = 2 s Q Pt / (s^2 Pv - Q Pt^2) (>= 2 beta*).  Fixed beta = 1/G loses Phi on the hardest context;
    the capped level beta = min(1/G, J) never does (exact, 10 contexts)."""
    G = 4
    losses_fixed, ok_capped = 0, True
    for seed in range(10):
        mod = _e3_Model(K=2, Lmax=2, seed=seed, p_succ=0.3)
        th = np.random.default_rng(seed + 100).normal(size=mod.pdim) * 0.9
        R, p, S = mod.R, mod.traj_p(th), mod.scores(th)
        J = p @ R
        if not 0 < J < 1:
            continue
        gJ = mod.gradJ(th)
        u = gJ / np.linalg.norm(gJ)
        P0 = 1 - J
        Q = 0.0
        for tup in itertools.product(range(mod.T), repeat=G):
            idx = list(tup)
            if R[idx].max() > 0:
                v = _e3_group_update(R[idx], S[idx], None, None, None)
                Q += np.prod(p[idx]) * (v @ v)
        p0 = p * (R == 0) / P0
        mu0, e0 = p0 @ S, p0 @ np.sum(S * S, 1)
        s = gJ @ u
        Pt = P0 ** G * (-mu0 @ u)
        Pv = P0 ** G * (e0 / G + (1 - 1 / G) * mu0 @ mu0)
        phi = lambda b: (s + b * Pt) ** 2 / (Q + b * b * Pv)
        bstar = Pt * Q / (s * Pv)
        den = s * s * Pv - Q * Pt * Pt
        bthr = 2 * s * Q * Pt / den if den > 0 else np.inf
        assert bthr >= 2 * bstar - 1e-12
        for b in (0.5 * bstar, bstar, 1.9 * bstar, 1 / G):
            assert (phi(b) >= phi(0) - 1e-15) == (b <= bthr + 1e-12)
        losses_fixed += phi(1 / G) < phi(0)
        ok_capped &= phi(min(1 / G, J)) >= phi(0)
    assert losses_fixed >= 1 and ok_capped


# =================================================================================================
# cx3 findings (verified here): gate sign reversal / spurious drift at flat rewards; stale entries can be better proposals
# =================================================================================================
def _e3_bandit_gate(pi, q, G=4, stat="nat", n_detach=1):
    """One-step bandit, Bernoulli rewards q[a], LOO advantages, top-n detachment per group. Returns (E U_gate, E U, grad J)."""
    pi, q = np.asarray(pi, float), np.asarray(q, float)
    K = len(pi)
    H = -np.sum(pi * np.log(pi))
    s = np.eye(K) - pi[None, :]
    outs = [(a, r, pi[a] * (q[a] if r else 1 - q[a])) for a in range(K) for r in (0, 1)]
    EU, EU0 = np.zeros(K), np.zeros(K)
    for tup in itertools.product(outs, repeat=G):
        pr = np.prod([o[2] for o in tup])
        a = np.array([o[0] for o in tup])
        R = np.array([o[1] for o in tup], float)
        A = R - (R.sum() - R) / (G - 1)
        ell = np.log(pi[a])
        C = A * (ell + H) if stat == "nat" else (ell - ell.mean()) * (A - A.mean())
        Tset = set(_e3_select_gate(C, n_detach).tolist())
        for g in range(G):
            EU0 += pr * A[g] * s[a[g]] / G
            if g not in Tset:
                EU += pr * A[g] * s[a[g]] / G
    return EU, EU0, pi * (q - pi @ q)


def test_e3_cx3_gate_sign_reversal_flat_reward_drift_and_stale_proposal():
    # (1) sign reversal (cx3): pi = (0.9, 0.1), q = (0.51, 0.49), G = 4, one of 4 tokens detached
    EU, EU0, gJ = _e3_bandit_gate((0.9, 0.1), (0.51, 0.49), stat="nat")
    assert abs(EU0 @ gJ / (gJ @ gJ) - 1) < 1e-12
    assert abs(EU @ gJ / (gJ @ gJ) - (-17.324)) < 1e-3
    # (2) flat rewards: grad J = 0 but the gated update is not 0 -- a reward-independent drift, entropy-increasing
    pi = np.array([0.9, 0.1])
    EU, EU0, gJ = _e3_bandit_gate(pi, (0.5, 0.5), stat="nat")
    gradH = -pi * (np.log(pi) + (-np.sum(pi * np.log(pi))))         # dH/dlogits
    assert np.abs(gJ).max() < 1e-15 and np.abs(EU0).max() < 1e-15
    assert np.linalg.norm(EU) > 1e-3 and gradH @ EU > 0
    # G4 still holds (absolute): |E U - E U0| <= sqrt2 * (1/G) * max|A| per group (one detached token, weight 1/G)
    assert np.linalg.norm(EU - EU0) <= math.sqrt(2) * (1 / 4) * 1.0 + 1e-15
    # (3) stale success caches can be better IS proposals (cx3): 3-action bandit, successes {a1, a2}
    pi0 = np.array([0.85, 0.05, 0.10])
    th = np.log(pi0)
    R = np.array([1.0, 1.0, 0.0])
    sm = lambda t: np.exp(t - t.max()) / np.exp(t - t.max()).sum()
    p = sm(th)
    S = np.eye(3) - p[None, :]
    u = (p * R) @ S
    u /= np.linalg.norm(u)
    snr = []
    for k in (0, 1, 2, 4):
        po = sm(th - 0.5 * k * u)
        Jo = po @ R
        c = po * R / Jo
        w = Jo * p / po
        mean = (c * w) @ S
        snr.append((mean @ u) ** 2 / (c @ (w ** 2 * np.sum(S * S, 1))))
    ratios = np.array(snr[1:]) / snr[0]
    assert np.all(np.abs(ratios - np.array([1.228, 1.462, 1.862])) < 2e-3) and np.all(np.diff(snr) > 0)


def test_e3_cx3_graded_rewards_adv_only_objective_and_reversal():
    """T1.5: with graded rewards the advantage-only push-down (a = 0, variant W, frozen cache) is the exact gradient of
    Psi = J + (b/G) (1 - P(R=0)^G), b = E beta: a pass@G(R>0) bonus.  It can reverse <E U, grad J> (cx3: safe action
    R = eps vs risky Bern(1/2)); the J-suboptimality of the Psi-maximiser is at most b/G."""
    def bandit(eps, pis, G):
        pi = np.array([pis, 1 - pis])
        outs = [(0, eps, pi[0]), (1, 0.0, pi[1] * 0.5), (1, 1.0, pi[1] * 0.5)]
        s = np.eye(2) - pi[None, :]
        cache = [(eps, pi[0]), (1.0, pi[1] * 0.5)]
        Zc = sum(w for _, w in cache)
        EU = np.zeros(2)
        for tup in itertools.product(outs, repeat=G):
            pr = np.prod([o[2] for o in tup])
            R = np.array([o[1] for o in tup])
            Sf = np.array([s[o[0]] for o in tup])
            if R.max() > 0:
                EU += pr * _e3_group_update(R, Sf, None, None, None)
            else:
                for Rr, wc in cache:                                  # one cached success, a = 0 (advantage-only)
                    EU += pr * wc / Zc * _e3_group_update(R, Sf, np.array([Rr]), np.zeros((1, 2)), np.zeros(1), a=0.0)
        rbar, pos = np.array([eps, 0.5]), np.array([1.0, 0.5])
        gJ = pi * (rbar - pi @ rbar)
        b = sum(r * w for r, w in cache) / Zc / G                      # E beta, m = 1, n = G
        return EU, gJ, b, pi
    vals = []
    for eps in (0.45, 0.49, 0.495, 0.499):
        EU, gJ, b, pi = bandit(eps, 0.2, 4)
        vals.append(EU @ gJ / (gJ @ gJ))
        # exact objective: complex-step gradient of Psi(logits) with b frozen
        G = 4
        def Psi(x):
            q = np.exp(x) / np.sum(np.exp(x))
            return q @ np.array([eps, 0.5]) + (b / G) * (1 - (q[1] * 0.5) ** G)
        assert np.abs(EU - _e3_complex_grad(Psi, np.log(pi))).max() < 1e-13
        # J-suboptimality of the Psi-maximiser <= b/G (grid over the simplex)
        grid = np.linspace(0, 1, 20001)
        Jg = grid * eps + (1 - grid) * 0.5
        Pg = Jg + (b / G) * (1 - ((1 - grid) * 0.5) ** G)
        assert Jg.max() - Jg[np.argmax(Pg)] <= b / G + 1e-12
    assert np.allclose(vals, [0.869, 0.336, -0.331, -5.664], atol=1e-3)


# ====================================================================================================
# PART [e3fp]  (merged from scratch/coord-3/wave3/fp/test_fp_e3.py)
# ====================================================================================================
"""FP-E3: importance ratios, clip decisions, per-sequence log-ratio sums, covariance gate (FP_E3.md).

Self-contained. u = 2^-8 for (1,8,7) (unit roundoff, not 2^-7), 2^-24 binary32, 2^-4 E4M3FN (satfinite, max 448).
"""
import os
import sys
from fractions import Fraction as Fr

import numpy as np

_d = os.path.dirname(os.path.abspath(__file__))
while not os.path.exists(os.path.join(_d, "verify", "float_formats.py")):
    _d = os.path.dirname(_d)
sys.path.insert(0, os.path.join(_d, "verify"))
from float_formats import rn_1_8_7, sr_1_8_7  # noqa: E402,F401

_E3FP_EPS = 0.2
_E3FP_LHI, _E3FP_LLO = float(np.log1p(0.2)), float(np.log1p(-0.2))
_E3FP_U32 = 2.0 ** -24


def _e3fp_rn_e4m3(x):
    x = np.asarray(x, dtype=np.float64)
    a = np.abs(x)
    with np.errstate(divide="ignore", invalid="ignore"):
        e = np.maximum(np.floor(np.log2(np.where(a > 0, a, 1.0))), -6.0)
    q = 2.0 ** (e - 3)
    y = np.minimum(np.round(a / q) * q, 448.0)
    return np.copysign(np.where(np.isnan(x), np.nan, y), x)


class _E3fpFmt:
    def __init__(self, name):
        self.name = name
        self.u, self.eta = {"b64": (2.0 ** -53, 2.0 ** -1075), "b32": (2.0 ** -24, 2.0 ** -150),
                            "f7": (2.0 ** -8, 2.0 ** -134), "e4m3": (2.0 ** -4, 2.0 ** -10)}[name]

    def R(self, x):
        if self.name == "f7":
            return rn_1_8_7(np.asarray(x, dtype=np.float32)).astype(np.float64)
        if self.name == "b32":
            return np.asarray(x, dtype=np.float32).astype(np.float64)
        if self.name == "e4m3":
            return _e3fp_rn_e4m3(x)
        return np.asarray(x, dtype=np.float64)

    def op(self, f, *a):
        """one correctly rounded op: f evaluated in binary32 for f7 (FP-E1 Lemma 0.2), binary64 otherwise."""
        if self.name in ("f7", "b32"):
            with np.errstate(all="ignore"):
                return self.R(f(*[np.asarray(v, dtype=np.float32) for v in a]))
        with np.errstate(all="ignore"):
            return self.R(f(*[np.asarray(v, dtype=np.float64) for v in a]))

    def gamma(self, n):
        return n * self.u / (1 - n * self.u) if n * self.u < 1 else float("inf")

    def rsum(self, x):
        x = self.R(x)
        acc = x[..., 0].copy()
        for k in range(1, x.shape[-1]):
            acc = self.op(np.add, acc, x[..., k])
        return acc

    def psum(self, x):
        x = self.R(x)
        while x.shape[-1] > 1:
            n = x.shape[-1]
            h = n // 2
            s = self.op(np.add, x[..., 0:2 * h:2], x[..., 1:2 * h:2])
            x = np.concatenate([s, x[..., 2 * h:]], axis=-1) if n % 2 else s
        return x[..., 0]


_E3FP = {k: _E3fpFmt(k) for k in ("b64", "b32", "f7", "e4m3")}


def _e3fp_tokens(rng, n, V=16, sigma=0.3):
    scale = rng.uniform(0.3, 8.0, size=(n, 1))
    z = rng.standard_normal((n, V)) * scale

    def lsm(z):
        m = z.max(axis=1, keepdims=True)
        return z - m - np.log(np.exp(z - m).sum(axis=1, keepdims=True))
    lo = lsm(z)
    y = (rng.random((n, 1)) < np.exp(lo).cumsum(axis=1)).argmax(axis=1)
    ln = lsm(z + sigma * rng.standard_normal((n, V)))
    i = np.arange(n)
    return ln[i, y], lo[i, y]


def _e3fp_pipelines(F, lpn, lpo):
    """returns {pipeline: (D_hat, E bound)} for P-a, P-b, P-c (Thm 1.1)."""
    an, ao = F.R(lpn), F.R(lpo)
    Da = F.op(np.subtract, an, ao)
    Ea = F.u * np.abs(Da) + F.u * (np.abs(an) + np.abs(ao)) + 3 * F.eta
    n32, o32 = np.float32(lpn), np.float32(lpo)
    d32 = (n32 - o32).astype(np.float64)
    Ec = _E3FP_U32 * (np.abs(d32) + np.abs(n32.astype(np.float64)) + np.abs(o32.astype(np.float64)))
    Db = F.R(d32)
    Eb = F.u * np.abs(Db) + F.eta + Ec
    return {"a": (Da, Ea), "b": (Db, Eb), "c": (d32, Ec)}


def _e3fp_cell(F, l):
    """(y, m-, m+): y = R_F(l), m+- the midpoints to its F neighbours (RN cell of y)."""
    y = float(F.R(l))

    def nb(direction):
        step = max(abs(y), 1e-30) * 2.0 ** -12
        z = y
        while True:
            z += direction * step
            r = float(F.R(z))
            if r != y:
                return r
    return y, (y + nb(-1)) / 2, (y + nb(1)) / 2


# ------------------------------------------------------------------------------------------------ claim 1
def test_e3fp_e4m3_simulator_matches_code_table():
    vals = []
    for c in range(0x7F):                                   # non-negative finite codes
        e, m = c >> 3, c & 7
        vals.append(2.0 ** -6 * m / 8 if e == 0 else 2.0 ** (e - 7) * (1 + m / 8))
    vals = np.array(vals)
    assert vals[-1] == 448.0
    mids = (vals[1:] + vals[:-1]) / 2
    rng = np.random.default_rng(0)
    x = np.concatenate([vals, mids, np.nextafter(mids, 0), np.nextafter(mids, 1e9),
                        rng.uniform(0, 470, 20000), np.exp(rng.uniform(-12, 6, 20000))])
    # brute-force RN-even with satfinite
    a = np.minimum(x, 448.0)
    j = np.clip(np.searchsorted(vals, a), 1, len(vals) - 1)
    lo, hi = vals[j - 1], vals[j]
    pick_hi = (hi - a < a - lo) | ((hi - a == a - lo) & (j % 2 == 0))
    ref = np.where(a == hi, hi, np.where(pick_hi, hi, lo))
    got = _e3fp_rn_e4m3(x)
    assert np.array_equal(got, ref)
    assert np.array_equal(_e3fp_rn_e4m3(-x), -ref)


def test_e3fp_logratio_bounds_thm11_all_formats_and_pipelines():
    rng = np.random.default_rng(1)
    for sigma in (0.1, 1.0):
        lpn, lpo = _e3fp_tokens(rng, 40000, sigma=sigma)
        D = lpn - lpo
        for fn in ("b32", "f7", "e4m3"):
            F = _E3FP[fn]
            for pk, (Dh, E) in _e3fp_pipelines(F, lpn, lpo).items():
                r = np.abs(Dh - D) / E
                assert r.max() <= 1.0, (fn, pk, r.max())
            # (d) ratio value: |log rho_hat - D| <= E_b + u/(1-u) + 4 u32
            Dh, E = _e3fp_pipelines(F, lpn, lpo)["b"]
            rh = F.op(np.exp, Dh)
            ok = rh > 0
            assert np.all(np.abs(np.log(rh[ok]) - D[ok]) <= E[ok] + F.u / (1 - F.u) + 4 * _E3FP_U32)


def _e3fp_b32_range(a, b, max_n=2 ** 17):
    """binary32 numbers in [a, b] (same sign), strided to at most ~max_n values, as float64."""
    sg = 1.0 if a > 0 else -1.0
    lo, hi = sorted([abs(a), abs(b)])
    ia, ib = np.array([np.float32(lo), np.float32(hi)]).view(np.int32)
    stride = max(1, (int(ib) - int(ia)) // max_n)
    return sg * np.arange(ia, ib + 1, stride, dtype=np.int32).view(np.float32).astype(np.float64)


def test_e3fp_flip_set_is_one_sided_interval_thm12():
    """Decision R_F(D) > l (or < l) on binary32 D: the flip set is exactly the part of the rounding cell of
    y = R_F(l) lying on the far side of l (ties at the cell boundary included iff they round to y)."""
    for fn in ("f7", "e4m3"):
        F = _E3FP[fn]
        for l, upper in ((_E3FP_LHI, True), (_E3FP_LLO, False)):
            y, mlo, mhi = _e3fp_cell(F, l)
            w = mhi - mlo
            D = _e3fp_b32_range(mlo - w, mhi + w, max_n=2 ** 18 if fn == "f7" else 2 ** 17)
            D = np.concatenate([D, [mlo, mhi]])                       # boundary ties (binary32 numbers)
            Dh = F.R(D)
            flip = ((Dh > l) != (D > l)) if upper else ((Dh < l) != (D < l))
            far = (D <= l) if y > l else (D > l)
            if not upper:
                far = (D >= l) if y < l else (D < l)
            pred = (Dh == y) & far
            assert np.array_equal(flip, pred), (fn, l)
            fl = D[flip]
            if fl.size:
                assert np.all(fl <= l) or np.all(fl >= l)
                assert fl.max() - fl.min() <= w / 2


def test_e3fp_flip_rate_equals_P_D_in_F_and_bias_is_one_signed():
    rng = np.random.default_rng(2)
    lpn, lpo = _e3fp_tokens(rng, 200000, sigma=0.3)
    D = lpn - lpo
    A = rng.standard_normal(D.size)
    for fn in ("f7", "e4m3"):
        F = _E3FP[fn]
        Dh, _ = _e3fp_pipelines(F, lpn, lpo)["b"]
        yh, ah, bh = _e3fp_cell(F, _E3FP_LHI)
        yl, al, bl = _e3fp_cell(F, _E3FP_LLO)
        inF = (((D > ah) & (D <= _E3FP_LHI)) if yh > _E3FP_LHI else ((D > _E3FP_LHI) & (D < bh))) | \
              (((D >= _E3FP_LLO) & (D < bl)) if yl < _E3FP_LLO else ((D < _E3FP_LLO) & (D > al)))
        flip = ((Dh > _E3FP_LHI) != (D > _E3FP_LHI)) | ((Dh < _E3FP_LLO) != (D < _E3FP_LLO))
        # D32 differs from D by ~1e-7, which can move a token across l only within 1e-6 of it
        near = (np.abs(D - _E3FP_LHI) < 1e-6) | (np.abs(D - _E3FP_LLO) < 1e-6)
        assert np.array_equal(flip & ~near, inF & ~near)
        rho = np.exp(D)
        act = ~((A > 0) & (D > _E3FP_LHI)) & ~((A < 0) & (D < _E3FP_LLO))
        acth = ~((A > 0) & (Dh > _E3FP_LHI)) & ~((A < 0) & (Dh < _E3FP_LLO))
        dc = rho * A * (acth.astype(float) - act)
        # both thresholds round upward in f7 and e4m3 -> every flip contributes with the same sign (negative)
        assert yh > _E3FP_LHI and yl > _E3FP_LLO
        assert np.all(dc <= 0) and dc.sum() < 0


def test_e3fp_midpoint_thresholds_make_decision_exact_cor13():
    for fn in ("f7", "e4m3"):
        F = _E3FP[fn]
        for l, upper in ((_E3FP_LHI, True), (_E3FP_LLO, False)):
            y, mlo, mhi = _e3fp_cell(F, l)
            m = mlo if abs(mlo - l) < abs(mhi - l) else mhi            # nearest rounding midpoint
            w = 2 * (mhi - mlo)
            # binary32 D (pipeline P-b); m and its binary32 neighbours included
            D = _e3fp_b32_range(m - w, m + w)
            m32 = np.float32(m)
            D = np.concatenate([D, [m, float(np.nextafter(m32, np.float32(1))), float(np.nextafter(m32, np.float32(-1)))]])
            Dh = F.R(D)
            if upper:
                bad_mid = (Dh > m) != (D > m)
                bad_naive = (Dh > l) != (D > l)
            else:
                bad_mid = (Dh < m) != (D < m)
                bad_naive = (Dh < l) != (D < l)
            assert not np.any(bad_mid & (D != m)), (fn, l)
            if abs(m - l) > 1e-5:
                assert bad_naive.sum() > 0                            # the plain threshold does flip
    # caveat: rn_1_8_7 double-rounds binary64 input through binary32, so a binary64 D one binary32-ulp below the
    # midpoint lands on the tie and goes to the even neighbour: the guarantee is for binary32 D only.
    m = 186.5 / 1024
    d64 = m + 2.0 ** -40                                              # exact decision: D > m
    assert float(np.float32(d64)) == m                               # first rounding lands on the tie
    assert float(_E3FP["f7"].R(d64)) == 186 / 1024 < m              # tie -> even neighbour below: flipped
    # the effective eps of the f7 midpoints
    assert abs(np.expm1(186.5 / 1024) - 0.199769) < 1e-6 and abs(-np.expm1(-228.5 / 1024) - 0.2000008) < 1e-6


def test_e3fp_failing_inputs_FI1_to_FI4():
    F = _E3FP["f7"]
    T = 1024
    lpo = np.full(T, -1.3)
    lpn = -1.3 + 0.001 * np.where(np.arange(T) % 2 == 0, 1.0, -1.0)
    assert abs((lpn - lpo).sum()) < 1e-9                              # exact Lambda = 0, rho = 1
    Dh = F.op(np.subtract, F.R(lpn), F.R(lpo))                        # FI-1: P-a
    assert set(np.unique(Dh)) == {0.0, -2.0 ** -7}
    assert Dh.sum() == -4.0 and abs(np.exp(Dh.sum()) - 0.0183156) < 1e-6
    d32 = (np.float32(lpn) - np.float32(lpo)).astype(np.float64)      # N4 path
    assert abs(d32.sum()) < 1e-4
    assert F.rsum(lpo) == -512.0                                      # FI-2: N1 stagnation (exact -1331.2)
    # FI-3: decision after rounding
    D = 0.1822
    assert not D > _E3FP_LHI
    assert float(F.R(D)) > _E3FP_LHI                                  # log domain after rounding: clipped
    assert float(F.op(np.exp, F.R(D))) == 1.203125 > 1.2              # ratio domain: clipped
    assert not float(np.float32(D)) > _E3FP_LHI                        # P-c: correct
    assert not float(F.R(D)) > 186.5 / 1024 + 0 or D > 186.5 / 1024   # midpoint threshold: same as exact vs m
    # FI-4: e4m3 saturation
    E = _E3FP["e4m3"]
    assert float(E.op(np.exp, 7.0)) == 448.0 and np.exp(7.0) > 1096
    assert float(E.op(np.exp, -7.0)) == 0.0


def test_e3fp_truncated_is_is_decision_free():
    rng = np.random.default_rng(3)
    lpn, lpo = _e3fp_tokens(rng, 40000, sigma=0.5)
    D = lpn - lpo
    for fn in ("f7", "e4m3", "b32"):
        F = _E3FP[fn]
        for cbar in (1.0, 2.0):
            for pk in ("a", "b"):
                Dh, E = _e3fp_pipelines(F, lpn, lpo)[pk]
                w = np.minimum(np.exp(D), cbar)
                wh = F.op(np.exp, np.minimum(Dh, np.log(cbar)))
                ok = wh > 2.0 ** -9
                lerr = np.abs(np.log(wh[ok]) - np.log(w[ok]))
                assert np.all(lerr <= E[ok] + F.u / (1 - F.u) + 4 * _E3FP_U32 + 1e-15)


def test_e3fp_sequence_sums_thm15():
    rng = np.random.default_rng(4)
    T, B = 4096, 4
    lpn, lpo = _e3fp_tokens(rng, T * B, sigma=0.3)
    lpn, lpo = lpn.reshape(B, T), lpo.reshape(B, T)
    D = lpn - lpo
    Lam = D.sum(axis=1)
    S = np.abs(D).sum(axis=1) + (np.abs(lpn) + np.abs(lpo)).sum(axis=1)
    F, F32 = _E3FP["f7"], _E3FP["b32"]
    d32 = (np.float32(lpn) - np.float32(lpo)).astype(np.float64)
    L32 = F32.psum(d32)                                               # decide on this
    assert np.all(np.abs(L32 - Lam) <= F32.gamma(14) * S)
    L4 = F.R(L32)
    assert np.all(np.abs(L4 - Lam) <= F32.gamma(14) * S + F.u * np.abs(L4) + F.eta)
    N1 = F.op(np.subtract, F.rsum(lpn), F.rsum(lpo))
    N3 = F.psum(F.op(np.subtract, F.R(lpn), F.R(lpo)))
    assert np.max(np.abs(N1 - Lam)) > 100 * np.max(np.abs(L32 - Lam)) + 10
    assert np.max(np.abs(N3 - Lam)) > 1000 * np.max(np.abs(L32 - Lam))


# ------------------------------------------------------------------------------------------------ claim 2
def _e3fp_mean(F, x, mode):
    N = x.size
    if mode == "rec":
        return float(F.op(np.divide, F.rsum(x), float(F.R(N))))
    if mode == "pw":
        return float(F.op(np.divide, F.psum(x), float(F.R(N))))
    S = _E3FP["b32"].psum(x)
    return float(F.R(np.float32(S) / np.float32(N)))


def _e3fp_mean_bound(F, x, mode):
    N, D = x.size, int(np.ceil(np.log2(x.size)))
    M = np.abs(x).sum() / N
    if mode == "rec":
        return F.gamma(N + 1) * M + F.eta
    if mode == "pw":
        return F.gamma(D + 2) * M + F.eta
    return _E3FP["b32"].gamma(D + 1) * M * (1 + F.u) + F.u * abs(x.sum() / N) + F.eta


def _e3fp_scores(F, x, A, mode):
    xs, As = F.R(x), F.R(A)
    xb, Ab = _e3fp_mean(F, xs, mode), _e3fp_mean(F, As, mode)
    a = F.op(np.subtract, xs, xb)
    b = F.op(np.subtract, As, Ab)
    s = F.op(np.multiply, a, b)
    hx = F.u * np.abs(a) + _e3fp_mean_bound(F, xs, mode) + F.eta
    hA = F.u * np.abs(b) + _e3fp_mean_bound(F, As, mode) + F.eta
    E = F.u * np.abs(s) + F.eta + hx * np.abs(b) + (np.abs(a) + hx) * hA
    return s, E, xs, As


def _e3fp_exact_scores(xs, As):
    N = len(xs)
    xf = [Fr(float(v)) for v in xs]
    Af = [Fr(float(v)) for v in As]
    xb, Ab = sum(xf) / N, sum(Af) / N
    return [(xf[i] - xb) * (Af[i] - Ab) for i in range(N)]


def _e3fp_topk(keys, k):
    return set(sorted(range(len(keys)), key=lambda i: (-keys[i], i))[:k])


def _e3fp_certified(s, E, k, exact_fn):
    L, U = s - E, s + E
    Us, Ls = np.sort(U), np.sort(L)
    cin = (s.size - np.searchsorted(Us, L, side="left") - 1) < k
    cout = (s.size - np.searchsorted(Ls, U, side="right")) >= k
    amb = np.nonzero(~cin & ~cout)[0]
    C = set(np.nonzero(cin)[0].tolist())
    ex = exact_fn(amb)
    pick = sorted(amb.tolist(), key=lambda i: (-ex[i], i))[:k - len(C)]
    return C, set(np.nonzero(cout)[0].tolist()), C | set(pick), len(amb)


def _e3fp_pool(rng, S, T, kind="prob"):
    conf = rng.random((S, T)) < 0.7
    p = np.where(conf, 1.0 - np.exp(rng.uniform(-14, -3, (S, T))), rng.uniform(0.01, 0.9, (S, T)))
    A = np.repeat(rng.choice([-1.5, -0.5, 0.5, 1.5], size=(S, 1)), T, axis=1)
    x = p if kind == "prob" else np.log(p)
    return x.ravel(), A.ravel()


def test_e3fp_cov_mean_stagnation_FI5():
    F = _E3FP["f7"]
    x = np.full(4096, 0.9)
    assert _e3fp_mean(F, x, "rec") == 0.0625                          # exact 0.9 (stored 0.8984375)
    assert abs(_e3fp_mean(F, x, "acc32") - 0.8984375) == 0.0
    # selection: A = +-1 per sequence, x varied around 0.9 -> recursive f7 top-k disjoint from exact
    rng = np.random.default_rng(5)
    pos = np.repeat(np.arange(64) % 4 != 0, 64)                       # 3/4 of the sequences have A = +1
    x = np.where(pos, 0.95, 0.6) + 0.02 * rng.random(4096)            # exact mean ~0.86: top-k = A = -1 tokens
    A = np.where(pos, 1.0, -1.0)                                      # f7-rec mean 0.0625: top-k = A = +1 tokens
    s, _, xs, As = _e3fp_scores(F, x, A, "rec")
    k = 41
    ex = _e3fp_exact_scores(xs, As)
    assert len(_e3fp_topk(list(s), k) ^ _e3fp_topk(ex, k)) == 2 * k


def test_e3fp_cov_score_bound_thm21():
    rng = np.random.default_rng(6)
    for kind in ("prob", "logprob"):
        x, A = _e3fp_pool(rng, 32, 64, kind)
        for fn, mode in (("b32", "pw"), ("f7", "pw"), ("f7", "acc32"), ("e4m3", "acc32"), ("b32", "rec")):
            F = _E3FP[fn]
            s, E, xs, As = _e3fp_scores(F, x, A, mode)
            xb, Ab = np.mean(xs), np.mean(As)                        # binary64 ~ exact at this size
            se = (xs - xb) * (As - Ab)
            assert np.all(np.abs(s - se) <= E * (1 + 1e-9) + 1e-15), (kind, fn, mode)


def test_e3fp_certified_topk_equals_exact_thm22():
    rng = np.random.default_rng(7)
    for kind in ("prob", "logprob"):
        x, A = _e3fp_pool(rng, 16, 64, kind)                          # N = 1024
        for fn, mode in (("f7", "acc32"), ("f7", "pw"), ("e4m3", "acc32"), ("b32", "pw")):
            F = _E3FP[fn]
            s, E, xs, As = _e3fp_scores(F, x, A, mode)
            ex = _e3fp_exact_scores(xs, As)
            for kappa in (0.01, 0.1, 0.3):
                k = int(np.ceil(kappa * s.size))
                Tk = _e3fp_topk(ex, k)
                C, X, final, namb = _e3fp_certified(s, E, k, lambda idx: {i: ex[i] for i in idx.tolist()})
                assert C <= Tk and not (X & Tk)
                assert final == Tk, (kind, fn, mode, kappa)
                if fn == "b32":
                    assert namb <= 32


def test_e3fp_tie_block_FI6_positional_bias():
    S, T = 64, 64
    t = np.tile(np.arange(T), S)
    g = np.repeat(np.arange(S), T)
    p = 1 - 2.0 ** -12 * (1 + t / 64)
    A = np.where(g % 2 == 0, 1.0, -1.0)
    k = 64
    s7, _, xs7, _ = _e3fp_scores(_E3FP["f7"], p, A, "acc32")
    assert np.all(xs7 == 1.0) and np.all(s7 == 0.0)                   # every f7 score ties at 0
    s32, _, _, _ = _e3fp_scores(_E3FP["b32"], p, A, "pw")
    T7, T32 = _e3fp_topk(list(s7), k), _e3fp_topk(list(s32), k)
    assert T7 == set(range(64))                                       # chosen by index: all of sequence 0
    assert set(t[list(T32)]) == {0, 63}
    assert len(T7 ^ T32) == 126


def test_e3fp_nat_gate_bound_and_tie_inclusive_overshoot():
    """'nat' statistic C = A (log p + H) (impl/e9 cov_gate, E3 T4): no batch means, so the arithmetic error is relative;
    the computable bound (inputs rounded RN into F) holds.  FI-7: the tie-inclusive rule C >= partition(C)[-k]
    selects the whole tie block at the threshold (more than k tokens); a stable index tie-break returns exactly k."""
    rng = np.random.default_rng(8)
    n, V = 8192, 16
    z = rng.standard_normal((n, V)) * rng.uniform(0.3, 8.0, (n, 1))
    m = z.max(1, keepdims=True)
    lo = z - m - np.log(np.exp(z - m).sum(1, keepdims=True))
    P = np.exp(lo)
    H = -(P * lo).sum(1)
    ell = lo[np.arange(n), (rng.random((n, 1)) < P.cumsum(1)).argmax(1)]
    A = np.repeat(rng.choice([-7 / 8, -1 / 8, 1 / 8, 7 / 8], n // 64), 64)
    C = A * (ell + H)
    for fn in ("b32", "f7", "e4m3"):
        F = _E3FP[fn]
        Ah, lh, Hh = F.R(A), F.R(ell), F.R(H)
        s = F.op(np.add, lh, Hh)
        Ch = F.op(np.multiply, Ah, s)
        eA, el, eH = (F.u * np.abs(v) + F.eta for v in (Ah, lh, Hh))
        E = (F.u * np.abs(Ch) + F.eta + np.abs(Ah) * (F.u * np.abs(s) + F.eta + el + eH)
             + eA * (np.abs(s) * (1 + F.u) + F.eta + el + eH))
        assert np.all(np.abs(Ch - C) <= E), fn
    # FI-7
    Ct = np.array([5.0] + [0.5] * 63 + [0.1] * 64)
    k = 2
    sel = (Ct > 0) & (Ct >= np.partition(Ct, -k)[-k])                  # impl/e9 cov_gate expression
    assert sel.sum() == 64 == 32 * k
    idx = np.flatnonzero(Ct > 0)
    stable = idx[np.argsort(-Ct[idx], kind="stable")][:k]
    assert stable.tolist() == [0, 1]


# ------------------------------------------------------------------------------------------------ answers to e3 (a)-(h)
def _e3fp_lsm32(z32):
    m = z32.max(axis=1, keepdims=True)
    s = (z32 - m).astype(np.float32)
    e = np.exp(s).astype(np.float32)
    S = e.sum(axis=1, keepdims=True, dtype=np.float32)
    return (s - np.log(S).astype(np.float32)).astype(np.float32), s, S


def test_e3fp_logsoftmax_bound_thm61_and_bf16_logit_mismatch():
    """(a) fp32 max-shifted log-softmax from fp32 logits: |lp^ - lp| <= u|lp^| + u|s_y| + rho_S/(1-rho_S) + c_f u log S,
    rho_S = (1+gamma_d)(1+gamma_cf)(1+1.01 u H) - 1, d = ceil(log2 V) + 11 (numpy blocked pairwise depth).
    Logits rounded to bf16 on ONE side shift lp by <= 2 ||dz||_inf exactly (LSE is 1-Lipschitz in sup norm)."""
    rng = np.random.default_rng(10)
    n, V = 600, 4096
    z = (rng.standard_normal((n, V)) * rng.uniform(0.5, 12, (n, 1)) + rng.uniform(-5, 20, (n, 1))).astype(np.float32)
    z64 = z.astype(np.float64)
    m = z64.max(1, keepdims=True)
    S64 = np.exp(z64 - m).sum(1, keepdims=True)
    lp64 = z64 - m - np.log(S64)
    H64 = -(np.exp(lp64) * lp64).sum(1, keepdims=True)
    lp32, s32, S32 = _e3fp_lsm32(z)
    u, cf, d = _E3FP_U32, 4.0, int(np.ceil(np.log2(V))) + 11
    g = lambda k: k * u / (1 - k * u)
    rho = (1 + g(d)) * (1 + g(cf)) * (1 + 1.01 * u * H64) - 1
    E = u * np.abs(lp32) + u * np.abs(s32) + rho / (1 - rho) + cf * u * np.log(S32.astype(np.float64))
    assert np.all(np.abs(lp32 - lp64) <= E)
    zb = rn_1_8_7(z).astype(np.float64)
    mb = zb.max(1, keepdims=True)
    lpb = zb - mb - np.log(np.exp(zb - mb).sum(1, keepdims=True))
    assert np.all(np.abs(lpb - lp64).max(1) <= 2 * np.abs(zb - z64).max(1) + 1e-12)
    assert np.median(np.abs(lpb - lp64)) > 1e-2                     # 1e4 x the fp32 log-softmax error


def test_e3fp_nat_statistic_lse_free_form_FI8():
    """(e) l_y + H = sum_j p_j |s_j| - |s_y| (s = z - max z): no LSE.  Near one-hot with y = argmax it is a sum of
    non-negative terms.  FI-8: l_y and H from two kernels with different LSE summation orders lose 4.7 % at eps = 1e-7."""
    V = 4096
    for eps, bad in ((1e-5, 1e-4), (1e-7, 1e-2)):
        z = np.zeros(V)
        z[0] = np.log((1 - eps) * (V - 1) / eps)
        z[1:] += np.random.default_rng(1).normal(0, 0.3, V - 1)
        z = z.astype(np.float32)
        z64 = z.astype(np.float64)
        lp64 = z64 - z64.max() - np.log(np.exp(z64 - z64.max()).sum())
        C64 = lp64[0] - (np.exp(lp64) * lp64).sum()
        s = (z - z.max()).astype(np.float32)
        e = np.exp(s).astype(np.float32)
        L1 = np.float32(np.log(e.sum(dtype=np.float32)))
        L2 = np.float32(np.log(e[::-1].cumsum(dtype=np.float32)[-1]))
        p = (e / np.float32(np.exp(np.float64(L2)))).astype(np.float32)
        C_sep = float(np.float32(s[0] - L1)) + float(np.float32(L2 - (p * s).sum(dtype=np.float32)))
        C_free = float((p * np.abs(s)).sum(dtype=np.float32) - abs(s[0]))
        assert abs(C_free - C64) / C64 < 1e-6
        assert abs(C_sep - C64) / C64 > bad


def test_e3fp_priority_softmax_all_neg_inf_and_trunc_certificate_logdomain():
    """(3) logits gamma log|A| - lam k with |A| = 0 on every eligible entry: max-shifted softmax returns NaN; guard.
    (d) trunc_excess = mean (e^l - cbar)^+ overflows for l > 88.7 in fp32; the log-domain form
    ln cbar + LSE_j(log expm1(l_j - ln cbar)) - log n is finite and exact to fp32 accuracy."""
    with np.errstate(divide="ignore", invalid="ignore"):
        A = np.zeros(3)
        logit = 1.0 * np.log(np.abs(A)) - 2.0 * np.arange(3)
        q = np.exp(logit - logit.max())
        q = q / q.sum()
    assert np.all(np.isnan(q))
    cbar = np.float32(2.0)
    ell = np.array([90.0, 1.0, 0.5, 0.7], dtype=np.float32)
    with np.errstate(over="ignore"):
        naive = np.mean(np.maximum(np.exp(ell) - cbar, 0))
    assert np.isinf(naive)
    x = (ell - np.float32(np.log(2.0))).astype(np.float64)
    x = x[x > 0]
    lem = np.where(x > 1, x + np.log(-np.expm1(-x)), np.log(np.expm1(np.maximum(x, 1e-300))))
    mx = lem.max()
    log_te = np.log(2.0) + mx + np.log(np.exp(lem - mx).sum()) - np.log(ell.size)
    ref = np.log((np.exp(np.float64(90.0)) - 2 + np.exp(1.0) - 2 + np.exp(np.float64(np.float32(0.7))) - 2) / 4)
    assert abs(log_te - ref) <= 2 * _E3FP_U32 * (90.0 + 1.0)             # = fp32 rounding of l - ln cbar


def test_e3fp_replay_guard_twopass_variance_bound_and_jhat_nan():
    """Replay v3 guard: sample variance of ell over n = 2..32 cached successes, fp32 two-pass.
    Bound (Thm 6.4): |var^ - var| <= gamma_{n+3} var + (1 + gamma_{n+3}) n dm^2/(n-1),  dm = gamma_n mean|x|
    (sum (x - m) = 0 kills the first-order term of the mean error).  omega = exp(min(ell + log JHAT, log 2)):
    JHAT = 0 gives 0, an empty counter JHAT = 0/0 gives NaN (guard)."""
    f32, u = np.float32, _E3FP_U32
    g = lambda k: k * u / (1 - k * u)
    rng = np.random.default_rng(12)
    for n in (2, 4, 8, 32):
        for mu in (0.0, -5.0, 10.0):
            for v in (0.01, 0.3574, 1.43):
                for _ in range(200):
                    x = (mu + np.sqrt(v) * rng.standard_normal(n)).astype(np.float32)
                    m = f32(0)
                    for a in x:
                        m = f32(m + a)
                    m = f32(m / f32(n))
                    S = f32(0)
                    for a in x:
                        dd = f32(a - m)
                        S = f32(S + f32(dd * dd))
                    var_h = float(f32(S / f32(n - 1)))
                    xf = [Fr(float(a)) for a in x]
                    mm = sum(xf) / n
                    var = float(sum((a - mm) ** 2 for a in xf) / (n - 1))
                    dm = g(n) * float(np.mean(np.abs(x.astype(np.float64))))
                    assert abs(var_h - var) <= g(n + 3) * var + (1 + g(n + 3)) * n * dm * dm / (n - 1) + 1e-300
    with np.errstate(divide="ignore", invalid="ignore"):
        J = np.array([0.0, np.nan, 1e-3], dtype=np.float32)
        w = np.exp(np.minimum(np.float32(0.3) + np.log(J), np.float32(np.log(2.0))))
    assert w[0] == 0.0 and np.isnan(w[1]) and abs(w[2] - 1.35e-3) < 1e-5


# ====================================================================================================
# PART [e3i]  (merged from scratch/coord-3/wave3/e9/test_impl_e3.py)
# ====================================================================================================
"""Gate-2 tests for impl/e3_stale_replay_cov_gate.py (final PART_E3 §6 spec): naive binary64 loop oracles (counting,
seeded ties, adv_only R1-beta cap, is_scaled eligibility and cache-law guard, gate), exact expectations by enumeration
(T1.3 advantage-only, T1.4 scaled IS, T2a truncation), the GAP-R1 counterexample (naive guard fails, corrected scaled
rule passes), bit-identical guards at N = 1024 .. 32768, binary32 sequence log-ratio bound and the (1,8,7) prohibition,
exact-count gate on ties.  Self-contained; target < 4 s."""

import itertools
import math
import os
import sys

import numpy as np
import pytest


def _impl_dir():
    d = os.path.dirname(os.path.abspath(__file__))
    while d != os.path.dirname(d):
        if os.path.isfile(os.path.join(d, "impl", "e3_stale_replay_cov_gate.py")):
            return os.path.join(d, "impl")
        d = os.path.dirname(d)
    raise RuntimeError("impl/ not found")


sys.path.insert(0, _impl_dir())
import e3_stale_replay_cov_gate as E3  # noqa: E402
from e1_unbiased_baselines_shrinkage_tilt import rn_1_8_7 as _e3i_rn_1_8_7  # noqa: E402

TOL = 1e-11


def naive_replay(A, R, gid, cg, cR, cell, cage, cjh, mode, k_max, m, a, c, s2max, seed):
    """PART_E3 §6 by explicit loops: freshest-first with the impl's seeded tie keys; adv_only cap; is_scaled guard."""
    tie = np.random.default_rng(seed).random(len(cg))
    A = np.array(A, float)
    sel, wr = [], []
    for q in sorted(set(gid.tolist())):
        idx = [i for i in range(len(R)) if gid[i] == q]
        if max(R[i] for i in idx) != 0:
            continue
        G = len(idx)
        succ = [j for j in range(len(cg)) if cg[j] == q and cR[j] > 0]
        cnt = sorted(succ, key=lambda j: (cage[j], tie[j]))[:m]
        if not cnt:
            continue
        mq, sR = len(cnt), sum(cR[j] for j in cnt)
        n = G + mq - 1
        elig = []
        if mode == "is_scaled" and cjh is not None and cell is not None:
            pool = [j for j in succ if cage[j] <= k_max]
            xs = [cell[j] / math.sqrt(max(cage[j], 1)) for j in pool]
            v = np.var(xs, ddof=1) if len(xs) >= 2 else np.inf
            elig = [j for j in cnt
                    if cage[j] <= k_max and cjh[j] > 0 and (s2max == np.inf or max(cage[j], 1) * v <= s2max)]
        beta = sR / n
        if cjh is not None and not elig and not np.isnan(cjh[cnt[0]]):
            beta = min(beta, cjh[cnt[0]])
        for i in idx:
            A[i] = R[i] - beta
        for j in elig:
            sel.append(j)
            wr.append(a * G / mq * math.exp(min(cell[j] + math.log(cjh[j]), math.log(c))) * (cR[j] - (sR - cR[j]) / n))
    return A, np.array(sel, int), np.array(wr)


def rand_batch(rng, B=30, Gmax=9, p_zero=0.5, nc=80):
    n = rng.integers(1, Gmax + 1, B)
    gid = rng.permutation(np.repeat(rng.choice(1000, B, replace=False), n))
    zero = rng.random(B) < p_zero
    R = (rng.random(len(gid)) < 0.5) * rng.random(len(gid))
    R[zero[np.searchsorted(np.unique(gid), gid)]] = 0.0
    A = R - 0.3
    cg = rng.choice(np.r_[np.unique(gid), [5000, 5001]], nc)
    cR = (rng.random(nc) < 0.7) * rng.random(nc)
    cjh = np.where(rng.random(nc) < 0.1, 0.0, rng.random(nc))
    cjh[rng.random(nc) < 0.1] = np.nan
    return A, R, gid, cg, cR, rng.normal(0, 0.5, nc), rng.integers(0, 7, nc), cjh


@pytest.mark.parametrize("mode,k_max,m,s2max,jh", [("adv_only", 2, 2, 0.3574, True), ("adv_only", 2, 3, 0.3574, False),
                                                  ("is_scaled", 2, 2, 0.3574, True), ("is_scaled", 4, 3, np.inf, True),
                                                  ("is_scaled", 4, 2, 0.05, True), ("is_scaled", 4, 2, 0.3574, False)])
def test_replay_matches_naive_loop(mode, k_max, m, s2max, jh):
    rng = np.random.default_rng(k_max + 10 * m)
    n_inj = 0
    for trial in range(15):
        A, R, gid, cg, cR, cell, cage, cjh = rand_batch(rng)
        cjh = cjh if jh else None
        out, sel, wr, info = E3.replay(A, R, gid, cg, cR, cell, cage, cjh, mode=mode, k_max=k_max, m=m,
                                       sigma2_max=s2max, seed=trial, allow_graded=True)   # oracle has no graded guard
        ref, rsel, rwr = naive_replay(A, R, gid, cg, cR, cell, cage, cjh, mode, k_max, m, 1.0, 2.0, s2max, trial)
        assert np.abs(np.asarray(out) - ref).max() < TOL
        assert np.array_equal(np.sort(sel), np.sort(rsel)) and info["n_inject"] == len(rsel)
        assert np.abs(wr[np.argsort(sel)] - rwr[np.argsort(rsel)]).max(initial=0.0) < TOL
        n_inj += len(rsel)
        if sel.size:
            z = cell[sel] + np.log(cjh[sel])
            ex = np.maximum(np.exp(z) - 2.0, 0.0)
            assert abs(info["trunc_excess"] - ex.mean()) < 1e-12 and info["n_truncated"] == int((ex > 0).sum())
    assert (n_inj > 0) == (mode == "is_scaled" and jh)


def test_soft_selection_seeded_and_eligible_only():
    rng = np.random.default_rng(3)
    A, R, gid, cg, cR, cell, cage, cjh = rand_batch(rng, nc=200)
    kw = dict(mode="is_scaled", select="soft", seed=9, sigma2_max=np.inf, allow_graded=True)
    s1 = E3.replay(A, R, gid, cg, cR, cell, cage, cjh, **kw)[1]
    s2 = E3.replay(A, R, gid, cg, cR, cell, cage, cjh, **kw)[1]
    assert s1.size and np.array_equal(s1, s2) and np.all(cage[s1] <= E3.K_MAX) and np.all(cR[s1] > 0)
    assert np.all(cjh[s1] > 0) and np.unique(cg[s1], return_counts=True)[1].max() <= E3.M_INJECT


@pytest.mark.parametrize("N", [1024, 2048, 4096, 8192, 16384, 32768])
def test_guards_bit_identical(N):
    rng = np.random.default_rng(N)
    G = 8
    gid = np.repeat(np.arange(N // G), G)
    R = (rng.random(N) < 0.5).astype(float)
    R[::G] = 1.0                                                      # no degenerate group
    A = R - 0.25
    cg, cR, ce, ca = np.arange(4), np.ones(4), np.zeros(4), np.ones(4, int)
    for mode in ("adv_only", "is_scaled"):
        assert E3.replay(A, R, gid, cg, cR, ce, ca, np.ones(4), mode=mode)[0] is A
        R2 = R.copy()
        R2[:G] = 0.0                                                  # degenerate, but no cached success for it
        assert E3.replay(A, R2, gid, cg + 7, cR, ce, ca, mode=mode)[0] is A
        assert E3.replay(A, R2, gid, np.zeros(1, int), np.zeros(1), ce[:1], ca[:1], mode=mode)[0] is A
        out, sel, wr, info = E3.replay(A, R2, gid, np.zeros(1, int), np.ones(1), np.zeros(1), np.array([9]), mode=mode)
        assert sel.size == 0 and info["n_adv_only"] == 1 and np.all(out[:G] == -1.0 / G)   # beta = 1/(G + 1 - 1)
        assert out[G:].tobytes() == A[G:].tobytes()
    coef = rng.standard_normal(N)
    assert E3.cov_gate(coef, -rng.random(N), rng.random(N))[0] is coef
    assert E3.replay_cost(N, G, 0.0)["extra_fwd_tokens"] == 0 and E3.replay_cost(N, G, 0.25)["extra_fwd_tokens"] == 0


def _bandit():
    p, p_old, r = np.array([0.3, 0.2, 0.4, 0.1]), np.array([0.2, 0.3, 0.3, 0.2]), np.array([1.0, 1.0, 0.0, 0.0])
    return p, p_old, r, np.eye(4) - p


@pytest.mark.parametrize("G,m,jhat", [(2, 1, None), (3, 2, None), (3, 2, 0.05), (4, 2, np.nan), (2, 2, 0.2)])
def test_exact_expectation_adv_only(G, m, jhat):
    """Default mode: E[U] = (1 + beta P0^(G-1)) grad J, beta = min(m/(G+m-1), JHAT) (T1.3 at a = 0, R1-beta cap)."""
    p, _, r, S = _bandit()
    J = p @ r
    jh = None if jhat is None else np.full(m, jhat)
    EU = np.zeros(4)
    for t in itertools.product(range(4), repeat=G):
        R = r[list(t)]
        A = R - (R.sum() - R) / (G - 1)
        out, sel, wr, _ = E3.replay(A, R, np.zeros(G, int), np.zeros(m, int), np.ones(m), np.zeros(m),
                                    np.arange(m) + 5, jh)
        assert sel.size == 0
        EU += np.prod(p[list(t)]) * (np.asarray(out) @ S[list(t)]) / G
    beta = m / (G + m - 1) if jhat is None or np.isnan(jhat) else min(m / (G + m - 1), jhat)
    assert np.abs(EU - (1 + beta * (1 - J) ** (G - 1)) * p * (r - J)).max() < 1e-15


@pytest.mark.parametrize("G,m,a,cbar,kap", [(2, 1, 1.0, 1e300, 1.0), (3, 2, 0.7, 1e300, 1.0), (3, 2, 1.0, 1e300, 0.6),
                                           (2, 2, 1.0, 1.2, 1.0), (3, 1, 1.0, 1.3, 1.0)])
def test_exact_expectation_is_scaled_T14_T2a(G, m, a, cbar, kap):
    """Opt-in mode, success cache, omega = min(JHAT rho, cbar), JHAT = kap J_old:
    E[U] = grad J + a P0^G (G/n) E_c[min(JHAT rho, cbar) S] + (m/n) P0^(G-1) grad J; untruncated
    = (1 + a (G/n) P0^G kap + (m/n) P0^(G-1)) grad J  (T1.4: bounded scale, no 1/J_old tilt)."""
    p, p_old, r, S = _bandit()
    J, Jo = p @ r, p_old @ r
    gJ = p * (r - J)
    cache = p_old * r / Jo
    jhat = kap * Jo
    EU = np.zeros(4)
    for t in itertools.product(range(4), repeat=G):
        R = r[list(t)]
        A = R - (R.sum() - R) / (G - 1)
        for c in itertools.product([0, 1], repeat=m):
            out, sel, wr, _ = E3.replay(A, R, np.zeros(G, int), np.zeros(m, int), r[list(c)],
                                        np.log(p[list(c)] / p_old[list(c)]), np.ones(m, int), np.full(m, jhat),
                                        mode="is_scaled", a=a, c_bar=cbar, sigma2_max=np.inf)
            assert sel.size == (m if R.max() == 0 else 0)
            EU += np.prod(p[list(t)]) * np.prod(cache[list(c)]) * (out @ S[list(t)] + wr @ S[np.array(c)[sel]]) / G
    n = G + m - 1
    Gam = (G / n) * (cache * np.minimum(jhat * p / p_old, cbar)) @ S
    assert np.abs(EU - (gJ + a * (1 - J) ** G * Gam + (m / n) * (1 - J) ** (G - 1) * gJ)).max() < 1e-14
    if cbar > 1e100:
        assert np.abs(EU - (1 + a * (G / n) * (1 - J) ** G * kap + (m / n) * (1 - J) ** (G - 1)) * gJ).max() < 1e-14


class _Stale:
    """Tabular softmax, 2 tokens + STOP, Lmax 4, deterministic binary reward with longer failures; old policy = logits
    moved back k steps of 0.3 along grad J / |grad J| (the E9 ablation world, self-contained)."""

    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.hist = [h for l in range(4) for h in itertools.product(range(2), repeat=l)]
        hid = {h: i for i, h in enumerate(self.hist)}
        self.trajs = [h + (2,) for h in self.hist] + [h + (z,) for h in self.hist if len(h) == 3 for z in range(2)]
        self.steps = [[(hid[t[:s]], t[s]) for s in range(len(t))] for t in self.trajs]
        self.lg = rng.standard_normal((len(self.hist), 3))
        self.lg[:, 2] += 1.5 * (rng.random() - 0.5)
        L = np.array([len(t) for t in self.trajs])
        self.R = (rng.random(len(L)) < np.clip((0.08 + 0.9 * rng.random()) * (1.6 - 0.35 * (L - 1)), 0, 1)) * 1.0

    def law(self, lg):
        P = np.exp(lg - lg.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        p = np.array([np.prod([P[h, z] for h, z in st]) for st in self.steps])
        S = np.zeros((len(self.trajs), lg.size))
        for i, st in enumerate(self.steps):
            for h, z in st:
                S[i, h * 3:(h + 1) * 3] -= P[h]
                S[i, h * 3 + z] += 1.0
        return p, S


def test_gapR1_naive_guard_fails_scaled_corrected_guard_passes():
    """Reproduces scratch/coord-3/wave3/e9/trunc_check.py: with a success cache, the log-normal behaviour-law guard
    Var_mu(log rho) <= 0.3574 admits contexts whose naive weight min(rho, 2) loses > 25 % (relative truncation bias),
    while the scaled weight omega = J_old rho under the cache-law guard Var_c(ell) <= 0.3574 (PART_E3 §4b) stays
    <= 5 %."""
    worst_naive, worst_scaled, n_pass = 0.0, 0.0, 0
    for seed in range(24):
        w = _Stale(seed)
        p, S = w.law(w.lg)
        gJ = (p * w.R) @ S
        if not 0 < p @ w.R < 1:
            continue
        d = (gJ / np.linalg.norm(gJ)).reshape(w.lg.shape)
        for k in (2, 4):
            po = w.law(w.lg - 0.3 * k * d)[0]
            Jo = po @ w.R
            c = po * w.R / Jo
            lr = np.log(p / po)
            rel = lambda wt: np.linalg.norm((c * np.maximum(wt - 2.0, 0)) @ S) / np.linalg.norm((c * wt) @ S)  # noqa
            if po @ lr ** 2 - (po @ lr) ** 2 <= E3.SIGMA2_MAX:
                worst_naive = max(worst_naive, rel(p / po))
            if c @ lr ** 2 - (c @ lr) ** 2 <= E3.SIGMA2_MAX:
                n_pass += 1
                worst_scaled = max(worst_scaled, rel(Jo * p / po))
    assert worst_naive > 0.25 and n_pass >= 20 and worst_scaled <= 0.05


def test_kmax_guard():
    g = E3.KmaxGuard(k_max=4)
    for _ in range(3):
        k = g.update(dict(n_inject=2, trunc_ratio=0.2))
    assert k == 1 and g.update(dict(n_inject=0, trunc_ratio=9.0)) == 1
    assert E3.KmaxGuard(k_max=4).update(dict(n_inject=1, trunc_ratio=0.01)) == 4


def test_cov_gate_exact_count_on_ties():
    """fp3 failing input for a tie-inclusive selection: C = (5, 0.5 x 63, 0.1 x 64), k = 2 -> exactly 2 tokens."""
    C = np.r_[5.0, np.full(63, 0.5), np.full(64, 0.1)]
    out, det = E3.cov_gate(C, np.zeros(128), np.ones(128), fraction=2 / 128, on=True)
    assert det.sum() == 2 and det[0] and det[1] and not det[2:].any()


def test_seq_logratio_binary32_bound_and_187_prohibition():
    rng = np.random.default_rng(7)
    u = 2.0 ** -24
    for L in (64, 1024, 4096):
        lo = -rng.exponential(1.0, (4, L))
        ln = lo + rng.normal(0, 0.05, (4, L))
        mask = rng.random((4, L)) < 0.9
        ex = np.array([math.fsum(x) for x in (ln - lo) * mask])
        e32 = np.abs(E3.seq_logratio(ln, lo, mask).astype(np.float64) - ex)
        Aa, Dd = np.sum(np.abs(ln) + np.abs(lo), 1), np.sum(np.abs(ln - lo), 1)
        assert np.all(e32 <= u * Aa + (L + 1) * u * (Dd + u * Aa))
        e7 = np.abs(E3.seq_logratio(_e3i_rn_1_8_7(ln), _e3i_rn_1_8_7(lo), mask) - ex)
        if L >= 1024:
            assert np.median(e7) > 1e-2                                # > 1 % weight error: (1,8,7) log-probs forbidden


def _naive_gate(coef, lp, H, mask, frac, omega, stat, shard):
    out, det = coef.copy(), np.zeros(coef.size, bool)
    for s in np.unique(shard):
        idx = [i for i in range(coef.size) if shard[i] == s and mask[i]]
        if stat == "nat":
            C = {i: coef[i] * (lp[i] + H[i]) for i in idx}
        else:
            ml, ma = np.mean([lp[i] for i in idx]), np.mean([coef[i] for i in idx])
            C = {i: (lp[i] - ml) * (coef[i] - ma) for i in idx}
        k = int(math.floor(frac * len(idx)))
        for i in sorted(idx, key=lambda i: (-C[i], i))[:k]:
            if C[i] > omega:
                det[i], out[i] = True, 0.0
    return out, det


@pytest.mark.parametrize("stat,frac,omega,shards",
                         [("nat", 0.05, 0.0, 1), ("nat", 0.2, 0.3, 3), ("batchcov", 0.1, 0.0, 2)])
def test_cov_gate_matches_naive(stat, frac, omega, shards):
    rng = np.random.default_rng(int(frac * 100) + shards)
    n = 997
    coef, lp, H = rng.standard_normal(n), -rng.exponential(1, n), rng.random(n) * 2
    mask, shard = rng.random(n) < 0.9, rng.integers(0, shards, n)
    out, det = E3.cov_gate(coef, lp, H, mask, frac, omega, stat, shard, on=True)
    rout, rdet = _naive_gate(coef, lp, H, mask, frac, omega, stat, shard)
    assert np.array_equal(det, rdet) and np.abs(out - rout).max() < TOL and det.any()


def test_precision_guards_dtype_warning_and_stable_certificate():
    """FP_E3 §6: differing log-prob dtypes warn; huge log-ratios give a finite certificate (stable expm1 form);
    NaN / 0 JHAT never reach omega."""
    with pytest.warns(UserWarning):
        E3.seq_logratio(np.zeros((2, 8), np.float32), np.zeros((2, 8), np.float64))
    R, gid = np.zeros(4), np.zeros(4, int)
    out, sel, wr, info = E3.replay(np.zeros(4), R, gid, np.zeros(4, int), np.ones(4), np.array([1e3, 0.5, 0.1, 0.2]),
                                   np.ones(4, int), np.array([0.5, 0.5, np.nan, 0.0]), mode="is_scaled",
                                   sigma2_max=np.inf, m=4)
    assert sorted(sel.tolist()) == [0, 1] and np.all(np.isfinite(wr)) and np.isfinite(info["trunc_excess"])
    assert info["n_truncated"] == 1 and np.all(wr <= 2.0 * 4 / 4 * 1.0 + 1e-12)


def test_cov_gate_batchcov_ignores_masked_pads_cx3_bug1():
    """cx3 BUG-1: -inf / NaN log-probs at masked (padding) positions must not poison the shard means."""
    coef = np.array([[1., -1, 2, 0], [.5, -2, 1, 0]])
    lp = np.array([[-.1, -2, -.2, -np.inf], [-.3, -1.5, -.1, np.nan]])
    H, mask = np.full((2, 4), .5), np.array([[1, 1, 1, 0]] * 2, bool)
    for stat in ("batchcov", "nat"):
        d_inf = E3.cov_gate(coef, lp, H, mask=mask, fraction=.5, stat=stat, on=True)[1]
        d_zero = E3.cov_gate(coef, np.nan_to_num(lp, neginf=0.0), H, mask=mask, fraction=.5, stat=stat, on=True)[1]
        assert d_inf.sum() == 3 and np.array_equal(d_inf, d_zero)
    assert E3.cov_gate(np.zeros(0), np.zeros(0), np.zeros(0), on=True)[1].shape == (0,)


def test_seq_logratio_ignores_masked_pads_cx3_bug3():
    """cx3 BUG-3: -inf / NaN log-probs at masked pads must not turn ell into NaN; unmasked input is unchanged."""
    import warnings
    lp_new = np.array([[-.1, -.2, -np.inf], [-.3, -.4, np.nan]], np.float32)
    lp_old = np.array([[-.15, -.1, -np.inf], [-.2, -.4, np.nan]], np.float32)
    mask = np.array([[1, 1, 0], [1, 1, 0]], np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ell = E3.seq_logratio(lp_new, lp_old, mask)
    assert np.array_equal(ell, E3.seq_logratio(lp_new[:, :2], lp_old[:, :2])) and np.all(np.isfinite(ell))
    assert abs(float(ell[0]) + 0.05) < 1e-7 and abs(float(ell[1]) + 0.1) < 1e-7


def test_graded_reward_guard_is_a_bitwise_noop_by_default():
    """Lead decision after cx3's kill (KILL-E3-replay-unbiased-up-to-staleness.md part 2; PART_E3 T1.5): with graded
    rewards the advantage-only push optimises J + (b/G)(1 - P(R=0)^G), not J, and can reverse the update.  Default
    (allow_graded=False): replay returns its input unchanged on contexts whose fresh or cached rewards are not in {0,1};
    binary contexts are unaffected; allow_graded=True re-enables the push."""
    G = 4
    A = np.zeros(G)
    R = np.zeros(G)                                            # degenerate fresh group
    gid = np.zeros(G, int)
    for cR, graded in ((np.array([0.5]), True), (np.array([1.0]), False)):
        out, sel, wr, info = E3.replay(A, R, gid, np.zeros(1, int), cR, np.zeros(1), np.zeros(1), np.ones(1))
        if graded:
            assert out is A                                    # bit-identical no-op
        else:
            assert np.abs(out).max() > 0                       # binary: push-down applied
        out2 = E3.replay(A, R, gid, np.zeros(1, int), cR, np.zeros(1), np.zeros(1), np.ones(1), allow_graded=True)[0]
        assert np.abs(out2).max() > 0
