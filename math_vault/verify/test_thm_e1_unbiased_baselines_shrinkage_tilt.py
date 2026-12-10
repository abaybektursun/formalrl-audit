"""Gate-2 machine verification for THM-E1 — E1 (unbiased baselines, exact variance, shrinkage, tilt).

Merged by coordinator math-swarm-3-stochastic-dynamical from self-contained part files (sources listed in the
PART banners below; colliding top-level helper names are prefixed with the part tag). Each part is exact enumeration,
exact rational/SymPy arithmetic, 50-80 digit mpmath, or binary64/binary32/(1,8,7) rounding experiments with asserted
bounds; no Monte Carlo tolerance is used for any identity. Run: pytest -q verify/test_thm_e1_unbiased_baselines_shrinkage_tilt.py
"""
from __future__ import annotations


# ====================================================================================================
# PART [e1c]  (merged from scratch/coord-3/e1/test_e1_core.py)
# ====================================================================================================
"""Machine verification for THM-E1 (unbiased score-function baselines under variable
stopping times, exact variance, cross-context shrinkage, normalisation tilt).

Everything is EXACT ENUMERATION (no Monte Carlo): a tabular softmax sequence model
(2 tokens + STOP, free logits per history, L <= L_max) is enumerated over all
G-tuples (and all B*G-tuples for the multi-context statements).

Self-contained; deterministic; target runtime <= 6 s.  Helpers are prefixed _e1_.
"""
import itertools
from fractions import Fraction
from math import comb, log, sqrt

import numpy as np

TOL_BIAS = 1e-12
TOL_VAR = 1e-11


# =============================================================== model + enumeration
class _e1_Tab:
    """Tabular softmax sequence model.  Actions: tokens 0..n_tok-1 and STOP (= n_tok).
    A trajectory ends at STOP or after L_max actions; L = number of sampled actions."""

    def __init__(self, n_tok, L_max, logits=None, seed=0, scale=1.0):
        self.n_tok, self.L_max, self.nA = n_tok, L_max, n_tok + 1
        self.STOP = n_tok
        self.hist = [h for k in range(L_max) for h in itertools.product(range(n_tok), repeat=k)]
        self.hidx = {h: i for i, h in enumerate(self.hist)}
        self.nH = len(self.hist)
        self.d = self.nH * self.nA
        if logits is None:
            logits = scale * np.random.default_rng(seed).standard_normal((self.nH, self.nA))
        self.set_logits(logits)

    def set_logits(self, logits):
        self.logits = np.asarray(logits, dtype=float).reshape(self.nH, self.nA)
        P = np.exp(self.logits - self.logits.max(axis=1, keepdims=True))
        self.P = P / P.sum(axis=1, keepdims=True)
        trajs = []
        for k in range(self.L_max):
            for h in itertools.product(range(self.n_tok), repeat=k):
                trajs.append([(self.hidx[h[:t]], h[t]) for t in range(k)] + [(self.hidx[h], self.STOP)])
        for h in itertools.product(range(self.n_tok), repeat=self.L_max):
            trajs.append([(self.hidx[h[:t]], h[t]) for t in range(self.L_max)])
        self.trajs, self.n = trajs, len(trajs)
        n = self.n
        self.prob = np.ones(n)
        self.L = np.zeros(n, dtype=int)
        self.sstep = np.zeros((n, self.L_max, self.d))
        self.step_h = -np.ones((n, self.L_max), dtype=int)
        self.step_a = -np.ones((n, self.L_max), dtype=int)
        for i, steps in enumerate(trajs):
            self.L[i] = len(steps)
            for t, (hi, a) in enumerate(steps):
                self.prob[i] *= self.P[hi, a]
                self.sstep[i, t, hi * self.nA:(hi + 1) * self.nA] -= self.P[hi]
                self.sstep[i, t, hi * self.nA + a] += 1.0
                self.step_h[i, t], self.step_a[i, t] = hi, a
        self.S = self.sstep.sum(axis=1)
        self.S2 = (self.S ** 2).sum(axis=1)

    def logprob(self, flat_logits):
        lg = np.asarray(flat_logits, dtype=float).reshape(self.nH, self.nA)
        mx = lg.max(axis=1, keepdims=True)
        lp = lg - mx - np.log(np.exp(lg - mx).sum(axis=1, keepdims=True))
        return np.array([sum(lp[hi, a] for hi, a in steps) for steps in self.trajs])


def _e1_tuples(n, G):
    return np.indices((n,) * G).reshape(G, -1)


def _e1_weights(prob, idx):
    W = np.ones(idx.shape[1])
    for g in range(idx.shape[0]):
        W = W * prob[idx[g]]
    return W


def _e1_moments(model, R, G, bfun, per_step=False, norm=None, full=False):
    """Exact E[ghat], E|ghat|^2 (and E[ghat ghat^T]) for
    ghat = (1/G) sum_g sum_{t<=L_g} (R_g - b_{g,t}) s_{g,t} / norm_g."""
    idx = _e1_tuples(model.n, G)
    W = _e1_weights(model.prob, idx)
    b = bfun(idx)
    nrm = None if norm is None else norm(idx)
    gh = np.zeros((idx.shape[1], model.d))
    for g in range(G):
        if per_step:
            coef = R[idx[g]][:, None] - b[g]
            coef = coef * (np.arange(model.L_max)[None, :] < model.L[idx[g]][:, None])
            if nrm is not None:
                coef = coef / nrm[g][:, None]
            gh += np.einsum('it,itd->id', coef, model.sstep[idx[g]])
        else:
            coef = R[idx[g]] - b[g]
            if nrm is not None:
                coef = coef / nrm[g]
            gh += coef[:, None] * model.S[idx[g]]
    gh /= G
    mean = W @ gh
    second = W @ (gh ** 2).sum(axis=1)
    if full:
        return mean, second, (gh * W[:, None]).T @ gh
    return mean, second


def _e1_basic(model, R):
    pr = model.prob
    p = pr @ R
    mu = (pr * R) @ model.S
    ES2 = pr @ model.S2
    bstar = (pr * R) @ model.S2 / ES2
    return dict(p=p, mu=mu, mu2=mu @ mu, ES2=ES2, bstar=bstar,
                Vstar=pr @ ((R - bstar) ** 2 * model.S2) - mu @ mu,
                sig2=pr @ (R - p) ** 2, EL=pr @ model.L, gradEL=(pr * model.L) @ model.S)


# ------------------------------------------------------------------------ baselines
def _e1_b_const(a):
    return lambda idx: np.full(idx.shape, float(a))


def _e1_b_affine(R, a, gamma):
    def f(idx):
        Rs = R[idx]
        return a + gamma * (Rs.sum(axis=0, keepdims=True) - Rs)
    return f


def _e1_b_loo(R):
    return lambda idx: (R[idx].sum(axis=0, keepdims=True) - R[idx]) / (idx.shape[0] - 1)


def _e1_b_lw(R, L):
    def f(idx):
        LR, Ls = (L * R)[idx], L[idx].astype(float)
        return (LR.sum(0, keepdims=True) - LR) / (Ls.sum(0, keepdims=True) - Ls)
    return f


def _e1_lr_coeffs(R, L, idx):
    """Leave-one-out OLS of R on L over the OTHER samples; slope := 0 when the other
    lengths are all equal (intercept then equals the LOO mean)."""
    n1 = idx.shape[0] - 1
    Rs, Ls = R[idx], L[idx].astype(float)
    sR = Rs.sum(0, keepdims=True) - Rs
    sL = Ls.sum(0, keepdims=True) - Ls
    sLL = (Ls ** 2).sum(0, keepdims=True) - Ls ** 2
    sLR = (Ls * Rs).sum(0, keepdims=True) - Ls * Rs
    den = sLL - sL ** 2 / n1
    num = sLR - sL * sR / n1
    ok = den > 1e-12
    bhat = np.where(ok, num / np.where(ok, den, 1.0), 0.0)
    return sR / n1 - bhat * sL / n1, bhat


def _e1_b_lr(R, L):
    def f(idx):
        ahat, bhat = _e1_lr_coeffs(R, L, idx)
        return ahat + bhat * L[idx]          # evaluated at the sample's OWN length
    return f


def _e1_b_atrisk(R, L, L_max):
    """b_{g,t} = mean of R over other samples with L >= t (LOO mean if there is none)."""
    def f(idx):
        G = idx.shape[0]
        Rs, Ls = R[idx], L[idx]
        loo = (Rs.sum(0, keepdims=True) - Rs) / (G - 1)
        out = np.zeros(idx.shape + (L_max,))
        for t in range(1, L_max + 1):
            alive = (Ls >= t).astype(float)
            num = (alive * Rs).sum(0, keepdims=True) - alive * Rs
            cnt = alive.sum(0, keepdims=True) - alive
            out[:, :, t - 1] = np.where(cnt > 0, num / np.where(cnt > 0, cnt, 1.0), loo)
        return out
    return f


# ---------------------------------------------------------------- shared fixtures
_E1_CACHE = {}


def _e1_generic():
    """Generic model Tab(2,3) (15 trajectories, d = 21) + two reward tables."""
    if 'gen' not in _E1_CACHE:
        m = _e1_Tab(2, 3, seed=1, scale=0.8)
        R_arb = np.random.default_rng(7).random(m.n)
        R_bin = (m.L <= 2).astype(float)
        R_bin[-1] = 1.0                       # binary, Corr(L,R) = -0.78
        _E1_CACHE['gen'] = (m, R_arb, R_bin)
    return _E1_CACHE['gen']


def _e1_rootstop(s, L_max=3):
    """Tab(2,L_max) with STOP allowed only at the root (prob s); uniform tokens elsewhere.
    With R = 1{stop at root}: success L = 1, failure L = L_max (L_max = 3: E[L|R=0] = 3 E[L|R=1]).
    Filler score energy f = (L_max - 1)/2."""
    m = _e1_Tab(2, L_max, seed=0)
    lg = np.zeros((m.nH, m.nA))
    lg[:, m.STOP] = -np.inf
    lg[0] = np.log([(1 - s) / 2, (1 - s) / 2, s])
    m.set_logits(lg)
    return m


def _e1_mom_A(p, f=1.0):
    """Closed-form moments of the root-stop world, type A (R = 1{stop at root});
    e1 / e0 = score energy |S|^2 of a success / failure (deterministic given R)."""
    e1, e0 = 1.5 * (1 - p) ** 2, 0.5 + 1.5 * p * p + f
    ES2 = p * e1 + (1 - p) * e0
    return dict(p=p, e1=e1, e0=e0, ES2=ES2, bstar=p * e1 / ES2, sig2=p * (1 - p),
                mu2=1.5 * p * p * (1 - p) ** 2,
                Vstar=p * (1 - p) * e0 * e1 / ES2 - 1.5 * p * p * (1 - p) ** 2)


def _e1_mom_B(p, f=1.0):
    """Type B = type A with R -> 1 - R (success is the LONG outcome)."""
    a = _e1_mom_A(1 - p, f)
    return dict(p=p, e1=a['e0'], e0=a['e1'], ES2=a['ES2'], bstar=1 - a['bstar'], sig2=a['sig2'],
                mu2=a['mu2'], Vstar=a['Vstar'])


def _e1_binom(n, p):
    return np.array([comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)])


def _e1_risk_fK(G, mom, f):
    """G * TrCov for a LOO baseline b_g = f(K_{-g}) in a two-point world (binomial sums)."""
    return (mom['Vstar'] + mom['ES2'] * (_e1_binom(G - 1, mom['p']) @ (f - mom['bstar']) ** 2)
            + (G - 1) * mom['mu2'] * (_e1_binom(G - 2, mom['p']) @ np.diff(f) ** 2))


def _e1_cond_risk(G, mo, a, c):
    """G * TrCov(ghat_q) for the baseline a + c * LOO-mean with (a, c) fixed (Thm 3.1)."""
    return (mo['Vstar'] + mo['ES2'] * ((a + c * mo['p'] - mo['bstar']) ** 2 + c * c * mo['sig2'] / (G - 1))
            + c * c * mo['mu2'] / (G - 1))


def _e1_N1_Q(G, moms):
    """Coefficients of the exact aggregate quadratic of Theorem 3.4 (context-tabular)."""
    B = len(moms)
    N1 = Q = 0.0
    for q, mo in enumerate(moms):
        oth = [moms[r] for r in range(B) if r != q]
        m_mq = np.mean([o['p'] for o in oth])
        var_m = sum(o['sig2'] for o in oth) / ((B - 1) ** 2 * G)
        N1 += mo['ES2'] * (mo['sig2'] / (G - 1) - (mo['p'] - mo['bstar']) * (m_mq - mo['p'])) + mo['mu2'] / (G - 1)
        Q += mo['ES2'] * ((m_mq - mo['p']) ** 2 + var_m + mo['sig2'] / (G - 1)) + mo['mu2'] / (G - 1)
    return N1, Q


def _e1_agg_fixed_c(G, moms, c):
    """sum_q G*TrCov(ghat_q) for b = (1-c) mhat_{-q} + c * LOO-mean (exact)."""
    B = len(moms)
    tot = 0.0
    for q, mo in enumerate(moms):
        oth = [moms[r] for r in range(B) if r != q]
        m_mq = np.mean([o['p'] for o in oth])
        var_m = sum(o['sig2'] for o in oth) / ((B - 1) ** 2 * G)
        tot += (mo['Vstar'] + mo['ES2'] * (((1 - c) * m_mq + c * mo['p'] - mo['bstar']) ** 2
                                           + (1 - c) ** 2 * var_m + c * c * mo['sig2'] / (G - 1))
                + c * c * mo['mu2'] / (G - 1))
    return tot


def _e1_eb_mom(ks, G):
    """Cross-fitted James-Stein / Beta-Binomial method-of-moments rule: (a, c) from the
    success counts ks of the OTHER contexts.  Baseline = a + c * LOO-mean, c in [0,1]."""
    ph = np.array(ks) / G
    mhat = ph.mean()
    s2 = np.mean(ph * (1 - ph)) * G / (G - 1)
    tau2 = max(0.0, ph.var(ddof=1) - s2 / G) if len(ks) >= 2 else 0.0
    den = tau2 + s2 / (G - 1)
    c = tau2 / den if den > 0 else 1.0
    return (1 - c) * mhat, c


def _e1_agg_rule(G, moms, rule):
    """Exact sum_q E[G*TrCov(ghat_q | rule)] by enumeration of the other contexts' counts."""
    B = len(moms)
    tot = 0.0
    for q, mo in enumerate(moms):
        pms = [_e1_binom(G, moms[r]['p']) for r in range(B) if r != q]
        for ks in itertools.product(range(G + 1), repeat=B - 1):
            w = 1.0
            for i, k in enumerate(ks):
                w *= pms[i][k]
            a, c = rule(ks, G)
            tot += w * _e1_cond_risk(G, mo, a, c)
    return tot


# ======================================================================= harness
def test_e1_harness_score_identity():
    m, _, _ = _e1_generic()
    assert abs(m.prob.sum() - 1) < 1e-14
    assert np.abs(m.prob @ m.S).max() < 1e-14
    lg0, eps = m.logits.ravel().copy(), 1e-6
    J = np.zeros((m.n, m.d))
    for i in range(m.d):
        e = np.zeros(m.d)
        e[i] = eps
        J[:, i] = (m.logprob(lg0 + e) - m.logprob(lg0 - e)) / (2 * eps)
    assert np.abs(J - m.S).max() < 1e-8          # central FD of log p vs analytic score
    # orthogonal history blocks: |S|^2 = sum_t |s_t|^2 for every trajectory
    assert np.abs((m.sstep ** 2).sum(axis=(1, 2)) - m.S2).max() < 1e-13


# ============================================================================ T1
def _e1_beta_tables(model, G, b, idx, W):
    """beta[g][h,a] = E[b_{g,t} | z_{g,<t}=h, z_{g,t}=a] and den[g][h,a] = P(h) p(a|h)."""
    out = np.zeros((G, model.nH, model.nA))
    den = np.zeros((G, model.nH, model.nA))
    for g in range(G):
        for t in range(model.L_max):
            hh, aa = model.step_h[idx[g], t], model.step_a[idx[g], t]
            ok = hh >= 0
            np.add.at(out[g], (hh[ok], aa[ok]), (W * b[g][:, t])[ok])
            np.add.at(den[g], (hh[ok], aa[ok]), W[ok])
    return out / den, den


def test_e1_T1_componentwise_bias_formula():
    """bias_{(h,a)} = -(1/G) P(h) p(a|h) sum_g [beta_g(h,a) - betabar_g(h)]  (=> the 'iff')."""
    m, _, R = _e1_generic()
    mu = _e1_basic(m, R)['mu']
    rng = np.random.default_rng(3)
    for G in (2, 3):
        idx = _e1_tuples(m.n, G)
        W = _e1_weights(m.prob, idx)
        table = rng.standard_normal((G, m.n, m.L_max))     # depends on own FULL trajectory and t
        other = rng.standard_normal((G, m.n))

        def bf(idx, table=table, other=other, G=G):
            out = np.zeros(idx.shape + (m.L_max,))
            for g in range(G):
                out[g] = table[g][idx[g]] * (1.0 + sum(other[g][idx[k]] for k in range(G) if k != g))[:, None]
            return out
        mean, _ = _e1_moments(m, R, G, bf, per_step=True)
        beta, den = _e1_beta_tables(m, G, bf(idx), idx, W)
        betabar = (beta * m.P[None]).sum(axis=2, keepdims=True)
        pred = -(den[0] * (beta - betabar).sum(axis=0)) / G
        assert np.linalg.norm(mean - mu) > 0.1                       # genuinely biased
        assert np.abs((mean - mu) - pred.ravel()).max() < TOL_BIAS   # exact componentwise law


def test_e1_T1_valid_baselines_unbiased():
    m, R_arb, R_bin = _e1_generic()
    for R in (R_arb, R_bin):
        mu = _e1_basic(m, R)['mu']
        for G in (2, 3, 4):
            for bf, ps in [(_e1_b_loo(R), False), (_e1_b_lw(R, m.L), False), (_e1_b_affine(R, 0.3, 0.17), False),
                           (_e1_b_atrisk(R, m.L, m.L_max), True)]:
                mean, _ = _e1_moments(m, R, G, bf, per_step=ps)
                assert np.abs(mean - mu).max() < TOL_BIAS
    # a predictable per-step baseline using own PAST only: b_{g,t} = ahat_{-g} + bhat_{-g} * t
    R = R_bin

    def b_elapsed(idx):
        ahat, bhat = _e1_lr_coeffs(R, m.L, idx)
        return ahat[..., None] + bhat[..., None] * np.arange(1, m.L_max + 1)[None, None, :]
    mean, _ = _e1_moments(m, R, 3, b_elapsed, per_step=True)
    assert np.abs(mean - _e1_basic(m, R)['mu']).max() < TOL_BIAS


def test_e1_T1_cancellation_across_g():
    """b_1 = +L_1, b_2 = -L_2: each g-term is biased, the g-sum is exactly unbiased."""
    m, _, R = _e1_generic()
    mu = _e1_basic(m, R)['mu']
    idx = _e1_tuples(m.n, 2)
    W = _e1_weights(m.prob, idx)
    phi = m.L.astype(float)
    mean, _ = _e1_moments(m, R, 2, lambda idx: np.stack([phi[idx[0]], -phi[idx[1]]]))
    t1 = (W * phi[idx[0]]) @ m.S[idx[0]]
    t2 = (W * -phi[idx[1]]) @ m.S[idx[1]]
    assert np.linalg.norm(t1) > 0.3 and np.linalg.norm(t2) > 0.3
    assert np.abs(mean - mu).max() < TOL_BIAS


def test_e1_T1_inclusive_mean_is_pure_scaling():
    """Inclusive group-mean centring: E = (1 - 1/G) mu (benign, context-independent)."""
    m, _, R = _e1_generic()
    mu = _e1_basic(m, R)['mu']
    for G in (2, 3, 4):
        mean, _ = _e1_moments(m, R, G, lambda idx: np.broadcast_to(R[idx].mean(0, keepdims=True), idx.shape))
        assert np.abs(mean - (1 - 1 / G) * mu).max() < TOL_BIAS


def test_e1_T1_length_regression_loo_bias():
    """E[ghat] - mu = -E[betahat_{-g}] grad E[L]  (own-length regression baseline)."""
    m, R_arb, R_bin = _e1_generic()
    for R in (R_arb, R_bin):
        st = _e1_basic(m, R)
        for G in (3, 4):
            idx = _e1_tuples(m.n, G)
            W = _e1_weights(m.prob, idx)
            _, bhat = _e1_lr_coeffs(R, m.L, idx)
            Eb = W @ bhat[0]
            mean, _ = _e1_moments(m, R, G, _e1_b_lr(R, m.L))
            assert abs(Eb) > 0.05 and np.linalg.norm(mean - st['mu']) > 0.02
            assert np.abs(mean - st['mu'] + Eb * st['gradEL']).max() < TOL_BIAS
    # G = 2: a single other sample => slope 0 => coincides with LOO, unbiased
    mean, _ = _e1_moments(m, R_bin, 2, _e1_b_lr(R_bin, m.L))
    assert np.abs(mean - _e1_basic(m, R_bin)['mu']).max() < TOL_BIAS


def test_e1_T1_general_parametrisation_not_necessary():
    """Two-head parametrisation with theta-independent stop law: the tabular condition
    fails (bias != 0 in logit space) yet the theta-space estimator is exactly unbiased."""
    base = _e1_Tab(2, 3, seed=11, scale=0.9)
    lg = base.logits.copy()
    q_depth = {0: 0.35, 1: 0.55, 2: 0.25}
    for h, i in base.hidx.items():
        tok = lg[i, :2]
        lse = tok.max() + np.log(np.exp(tok - tok.max()).sum())
        lg[i, 2] = np.log(q_depth[len(h)] / (1 - q_depth[len(h)])) + lse
    m = _e1_Tab(2, 3, logits=lg)
    R = (m.L <= 2).astype(float)
    R[-1] = 1.0
    st = _e1_basic(m, R)
    Jm = np.zeros((m.d, m.nH * 2))             # d lambda / d theta, theta = token-head logits
    for h in range(m.nH):
        pi = m.P[h, :2] / m.P[h, :2].sum()
        for a in range(2):
            for a2 in range(2):
                Jm[h * m.nA + a, h * 2 + a2] = (a == a2) - pi[a2]
    assert np.linalg.norm(Jm.T @ st['gradEL']) < 1e-14          # grad_theta E[L] = 0
    mean, _ = _e1_moments(m, R, 3, _e1_b_lr(R, m.L))
    assert np.linalg.norm(mean - st['mu']) > 0.02               # tabular: biased
    assert np.abs(Jm.T @ (mean - st['mu'])).max() < TOL_BIAS    # theta-space: unbiased
    assert np.linalg.norm(Jm.T @ st['mu']) > 0.01               # (and the target is non-trivial)


# ============================================================================ T2
def test_e1_T2_variance_identity_affine_loo():
    m, R_arb, R_bin = _e1_generic()
    for R in (R_arb, R_bin):
        st = _e1_basic(m, R)
        for G in (2, 3, 4):
            for a, gam in [(0.3, 0.17), (0.0, 1.0 / (G - 1)), (-0.2, -0.4), (st['bstar'], 0.0)]:
                mean, sec, full = _e1_moments(m, R, G, _e1_b_affine(R, a, gam), full=True)
                Eb = a + gam * (G - 1) * st['p']
                Vb = gam ** 2 * (G - 1) * st['sig2']
                pred = ((st['Vstar'] + ((Eb - st['bstar']) ** 2 + Vb) * st['ES2']) / G
                        + (G - 1) / G * gam ** 2 * st['mu2'])
                assert abs(sec - st['mu2'] - pred) < TOL_VAR
                # matrix version
                SS = (m.S * m.prob[:, None]).T @ m.S
                RSS = (m.S * (m.prob * R)[:, None]).T @ m.S
                R2SS = (m.S * (m.prob * R * R)[:, None]).T @ m.S
                mumu = np.outer(st['mu'], st['mu'])
                cov_pred = ((R2SS - 2 * Eb * RSS + (Eb ** 2 + Vb) * SS - mumu) / G
                            + (G - 1) / G * gam ** 2 * mumu)
                assert np.abs(full - mumu - cov_pred).max() < TOL_VAR
    # endogeneity penalty of the constant LOO baseline
    st = _e1_basic(m, R_bin)
    for G in (2, 3, 4):
        _, sec = _e1_moments(m, R_bin, G, _e1_b_loo(R_bin))
        pen = (st['p'] - st['bstar']) ** 2 * st['ES2'] / G
        rest = (st['Vstar'] + (st['sig2'] * st['ES2'] + st['mu2']) / (G - 1)) / G
        assert pen * G > 0.025 and abs(sec - st['mu2'] - pen - rest) < TOL_VAR
        assert st['mu2'] <= st['sig2'] * st['ES2']                   # Cauchy-Schwarz used in Prop 2.4


def _e1_coupling_matrix(model, G, bfuns):
    """Psi_{kl} = E[ m_k . m_l ],  m_k = E[b^k_1 S_2 | tau_3..tau_G]  (b^k_1 = f_k(tau_2..tau_G))."""
    idx = _e1_tuples(model.n, G)
    ms = []
    for bf in bfuns:
        b = bf(idx)[0].reshape((model.n,) * G)[0]
        ms.append(np.tensordot(model.prob[:, None] * model.S, b, axes=([0], [0])).reshape(model.d, -1))
    Wr = _e1_weights(model.prob, _e1_tuples(model.n, G - 2)) if G > 2 else np.ones(1)
    K = len(bfuns)
    return np.array([[(ms[k] * ms[l]).sum(axis=0) @ Wr for l in range(K)] for k in range(K)])


def test_e1_T2_general_symmetric_loo_and_dictionary():
    """TrCov = (1/G)[V* + E(b-b*)^2 E|S|^2] + ((G-1)/G) E|m|^2 for ANY symmetric LOO
    baseline, and the quadratic form for dictionary mixtures a + c1*LOO + c2*LW-LOO."""
    m, _, R = _e1_generic()
    st = _e1_basic(m, R)
    for G in (3, 4):
        idx = _e1_tuples(m.n, G)
        W = _e1_weights(m.prob, idx)
        bfs = [_e1_b_const(1.0), _e1_b_loo(R), _e1_b_lw(R, m.L)]
        F = np.stack([bf(idx)[0] for bf in bfs])                   # (3, T)
        Phi, phi = (F * W) @ F.T, F @ W
        Psi = _e1_coupling_matrix(m, G, bfs)
        assert np.abs(Psi[0]).max() < 1e-14                         # constants do not couple
        assert abs(Psi[1, 1] - st['mu2'] / (G - 1) ** 2) < 1e-14    # LOO: gamma^2 |mu|^2
        for w in (np.array([0., 1., 0.]), np.array([0., 0., 1.]), np.array([0.2, 0.5, 0.3]),
                  np.array([-0.1, 1.4, -0.6])):
            def bf(idx, w=w):
                return sum(wk * b(idx) for wk, b in zip(w, bfs))
            mean, sec = _e1_moments(m, R, G, bf)
            pred = ((st['Vstar'] + st['ES2'] * (w @ Phi @ w - 2 * st['bstar'] * (w @ phi) + st['bstar'] ** 2)) / G
                    + (G - 1) / G * (w @ Psi @ w))
            assert np.abs(mean - st['mu']).max() < TOL_BIAS
            assert abs(sec - st['mu2'] - pred) < TOL_VAR
        # every such baseline has TrCov >= V*/G  (oracle constant b* is the floor)
        _, sec_star = _e1_moments(m, R, G, _e1_b_const(st['bstar']))
        assert abs(sec_star - st['mu2'] - st['Vstar'] / G) < TOL_VAR


def test_e1_T2_uniform_weights_optimal_among_linear_loo():
    """Prop 2.4: among b_g = sum_{g'!=g} Gamma_{gg'} R_{g'} with unit row sums, uniform wins,
    and G^2*TrCov = G V* + G (p-b*)^2 E|S|^2 + sig2 E|S|^2 |Gamma|_F^2 + |mu|^2 tr(Gamma^2)."""
    m, _, R = _e1_generic()
    st = _e1_basic(m, R)
    G = 3
    rng = np.random.default_rng(5)
    uni = (np.ones((G, G)) - np.eye(G)) / (G - 1)
    vals = []
    for trial in range(6):
        Gam = uni.copy()
        if trial > 0:
            E = rng.standard_normal((G, G)) * 0.4
            np.fill_diagonal(E, 0.0)
            E -= (E.sum(1, keepdims=True) / (G - 1)) * (1 - np.eye(G))    # zero row sums, zero diag
            Gam = uni + E
        _, sec = _e1_moments(m, R, G, lambda idx, Gam=Gam: Gam @ R[idx])
        pred = (G * st['Vstar'] + G * (st['p'] - st['bstar']) ** 2 * st['ES2']
                + st['sig2'] * st['ES2'] * (Gam ** 2).sum() + st['mu2'] * np.trace(Gam @ Gam)) / G ** 2
        assert abs(sec - st['mu2'] - pred) < TOL_VAR
        vals.append(sec)
    assert all(v > vals[0] + 1e-9 for v in vals[1:])


def test_e1_T2_two_point_closed_forms():
    # (i) proportional score energy e_r = kappa*l_r with l_0 = 3 l_1 (exact rational algebra)
    for p in (Fraction(1, 10), Fraction(1, 2), Fraction(3, 4), Fraction(9, 10)):
        e1, e0 = Fraction(1), Fraction(3)
        ES2 = p * e1 + (1 - p) * e0
        bstar = p * e1 / ES2
        assert bstar == p / (3 - 2 * p)
        assert p - bstar == 2 * p * (1 - p) / (3 - 2 * p)
        assert (p - bstar) ** 2 * ES2 == 4 * p ** 2 * (1 - p) ** 2 / (3 - 2 * p)          # penalty * G
        for G in (4, 8, 16):
            ratio = ((p - bstar) ** 2 * ES2) / (p * (1 - p) * ES2 / (G - 1))               # penalty / noise
            assert ratio == 4 * p * (1 - p) * (G - 1) / (3 - 2 * p) ** 2
            assert ratio <= Fraction(G - 1, 3)                                            # max at p = 3/4
        # V* + |mu|^2 = p(1-p) e0 e1 / E|S|^2
        assert p * (1 - bstar) ** 2 * e1 + (1 - p) * bstar ** 2 * e0 == p * (1 - p) * e0 * e1 / ES2
    assert 4 * Fraction(3, 4) * Fraction(1, 4) * 3 / Fraction(3, 2) ** 2 == Fraction(3, 3)   # G=4, p=3/4
    # (ii) realised root-stop world: closed-form moments, both types
    for L_max in (2, 3, 4, 5):
        f = (L_max - 1) / 2
        for p in (0.2, 1 / 3, 0.83):
            for typ in 'AB':
                if typ == 'A':
                    m = _e1_rootstop(p, L_max)
                    Rt, cf = (m.L == 1).astype(float), _e1_mom_A(p, f)
                else:
                    m = _e1_rootstop(1 - p, L_max)
                    Rt, cf = (m.L > 1).astype(float), _e1_mom_B(p, f)
                st = _e1_basic(m, Rt)
                for k in ('p', 'ES2', 'bstar', 'sig2', 'mu2', 'Vstar'):
                    assert abs(st[k] - cf[k]) < 1e-13
                assert np.abs(m.S2[(Rt == 1) & (m.prob > 0)] - cf['e1']).max() < 1e-13   # energy is a
                assert np.abs(m.S2[(Rt == 0) & (m.prob > 0)] - cf['e0']).max() < 1e-13   # function of R
    # (iii) binomial-sum risk of f(K) baselines == full trajectory enumeration
    p = 0.4
    m = _e1_rootstop(p)
    R = (m.L == 1).astype(float)
    mu2 = _e1_basic(m, R)['mu2']
    for G in (3, 4):
        k = np.arange(G)
        for bf, f in [(_e1_b_loo(R), k / (G - 1)), (_e1_b_lw(R, m.L), k / (k + 3.0 * (G - 1 - k)))]:
            _, sec = _e1_moments(m, R, G, bf)
            assert abs(G * (sec - mu2) - _e1_risk_fK(G, _e1_mom_A(p), f)) < TOL_VAR
    # (iv) in this world the length-weighted LOO beats constant LOO for G in {4,8,16} (table)
    for G in (4, 8, 16):
        k = np.arange(G)
        for p in (0.1, 0.3, 0.5, 0.7, 0.9):
            mo = _e1_mom_A(p)
            assert _e1_risk_fK(G, mo, k / (k + 3.0 * (G - 1 - k))) < _e1_risk_fK(G, mo, k / (G - 1))
    mo = _e1_mom_A(0.5)
    assert abs(_e1_risk_fK(4, mo, np.arange(4) / 3) - 0.3125) < 1e-12
    assert abs(mo['Vstar'] - 0.0625) < 1e-15


def test_e1_T2_lw_loo_inflates_when_reward_uncorrelated_with_length():
    """Reward table projected so that Cov(R,L) = Cov(R,|S|^2) = 0 (b* = p = E[LR]/E[L]):
    the length-weighted LOO is then strictly worse than the constant LOO."""
    m, R_arb, _ = _e1_generic()
    pr = m.prob
    X = np.stack([m.L - pr @ m.L, m.S2 - pr @ m.S2])             # centred constraints
    Gm = (X * pr) @ X.T
    R = R_arb - X.T @ np.linalg.solve(Gm, (X * pr) @ R_arb)       # weighted projection
    R = (R - R.min()) / (R.max() - R.min())                       # affine maps keep Cov = 0
    st = _e1_basic(m, R)
    assert abs(st['bstar'] - st['p']) < 1e-13 and abs(pr @ (m.L * R) / st['EL'] - st['p']) < 1e-13
    for G in (3, 4):
        _, s_loo = _e1_moments(m, R, G, _e1_b_loo(R))
        _, s_lw = _e1_moments(m, R, G, _e1_b_lw(R, m.L))
        assert s_lw > s_loo + 1e-5


# ============================================================================ T3
def test_e1_T3_cstar_and_exact_quadratic_risk():
    m, R_arb, R_bin = _e1_generic()
    for R in (R_arb, R_bin):
        st = _e1_basic(m, R)
        for G in (2, 3):
            for mm in (0.2, 0.9):
                tau2 = st['sig2'] / (G - 1) + st['mu2'] / ((G - 1) * st['ES2'])
                cstar = (mm - st['p']) * (mm - st['bstar']) / ((mm - st['p']) ** 2 + tau2)
                K = (st['ES2'] * ((mm - st['p']) ** 2 + st['sig2'] / (G - 1)) + st['mu2'] / (G - 1)) / G

                def risk(c):
                    _, sec = _e1_moments(m, R, G, _e1_b_affine(R, (1 - c) * mm, c / (G - 1)))
                    return sec - st['mu2']
                r_star = risk(cstar)
                for c in (-0.5, 0.0, 0.3, 1.0, 1.7):
                    assert abs(risk(c) - r_star - K * (c - cstar) ** 2) < TOL_VAR
                    assert abs(G * risk(c) - _e1_cond_risk(G, st, (1 - c) * mm, c)) < TOL_VAR
        # joint optimum over (m, c): m = b*, c = 0, risk V*/G
        assert abs(_e1_cond_risk(3, st, st['bstar'], 0.0) - st['Vstar']) < 1e-15


def _e1_multi_enum(models, Rs, G, rule):
    """All B*G-tuples.  rule(q, Rdata, Ldata) -> (a, c) arrays (must not use context q).
    Baseline b_{q,g} = a_q + c_q * LOO-mean_{q,-g}.  Returns per-context estimator arrays."""
    B, n = len(models), models[0].n
    idx = _e1_tuples(n, B * G)
    W = np.ones(idx.shape[1])
    for q in range(B):
        for g in range(G):
            W = W * models[q].prob[idx[q * G + g]]
    Rdata = np.stack([np.stack([Rs[q][idx[q * G + g]] for g in range(G)]) for q in range(B)])
    Ldata = np.stack([np.stack([models[q].L[idx[q * G + g]] for g in range(G)]) for q in range(B)])
    gh, comps = [], []
    for q in range(B):
        a, c = rule(q, Rdata, Ldata)
        A = np.zeros((idx.shape[1], models[q].d))
        C, D = np.zeros_like(A), np.zeros_like(A)
        for g in range(G):
            Sg = models[q].S[idx[q * G + g]]
            A += Rdata[q][g][:, None] * Sg
            C += ((Rdata[q].sum(0) - Rdata[q][g]) / (G - 1))[:, None] * Sg
            D += Sg
        A, C, D = A / G, C / G, D / G
        gh.append(A - np.asarray(c)[..., None] * C - np.asarray(a)[..., None] * D)
        comps.append((A, C, D, np.asarray(a), np.asarray(c)))
    return gh, W, comps


def _e1_make_contexts(B, seed, identical=False):
    base = _e1_Tab(2, 2, seed=seed, scale=0.7)             # 7 trajectories, d = 9 (shared theta)
    rng = np.random.default_rng(seed + 100)
    models, Rs = [], []
    for q in range(B):
        if identical and q > 0:
            models.append(models[0])
            Rs.append(Rs[0])
            continue
        mq = _e1_Tab(2, 2, logits=base.logits + 0.8 * rng.standard_normal(base.logits.shape))
        models.append(mq)
        Rs.append((rng.random(mq.n) < 0.5).astype(float) if q % 2 == 0 else rng.random(mq.n))
    return models, Rs


def _e1_grand_mean_rule(c):
    def rule(q, Rdata, Ldata):
        others = [r for r in range(Rdata.shape[0]) if r != q]
        mhat = Rdata[others].mean(axis=(0, 1))
        return (1 - c) * mhat, np.full(mhat.shape, c)
    return rule


def _e1_dd_rule(q, Rdata, Ldata, only=None):
    """A non-linear data-driven (chat, mhat) rule computed from other contexts only."""
    others = [r for r in range(Rdata.shape[0]) if r != q] if only is None else [only(q, Rdata.shape[0])]
    mhat = Rdata[others].mean(axis=(0, 1))
    spread = Rdata[others].var(axis=(0, 1))
    chat = 0.2 + 0.7 * spread / (spread + 0.1) + 0.05 * np.sin(3.0 * Ldata[others].sum(axis=(0, 1)))
    return (1 - chat) * mhat, chat


def test_e1_T3_crossfit_unbiased_risk_and_cross_covariance():
    for B, G in [(2, 2), (3, 2)]:
        models, Rs = _e1_make_contexts(B, seed=5)
        sts = [_e1_basic(models[q], Rs[q]) for q in range(B)]
        mus = np.stack([s['mu'] for s in sts])
        # ---- fixed c, cross-fitted grand mean: exact per-context risk and cross-covariance
        for c in ((0.0, 0.4, 1.3) if B == 2 else (0.4,)):
            gh, W, _ = _e1_multi_enum(models, Rs, G, _e1_grand_mean_rule(c))
            for q in range(B):
                assert np.abs(W @ gh[q] - mus[q]).max() < TOL_BIAS
                oth = [r for r in range(B) if r != q]
                m_mq = np.mean([sts[r]['p'] for r in oth])
                var_m = sum(sts[r]['sig2'] for r in oth) / ((B - 1) ** 2 * G)
                s = sts[q]
                pred = (s['Vstar'] + s['ES2'] * (((1 - c) * m_mq + c * s['p'] - s['bstar']) ** 2
                                                 + (1 - c) ** 2 * var_m + c * c * s['sig2'] / (G - 1))
                        + c * c * s['mu2'] / (G - 1)) / G
                assert abs(W @ (gh[q] ** 2).sum(1) - s['mu2'] - pred) < TOL_VAR
                for r in oth:
                    cov = W @ (gh[q] * gh[r]).sum(1) - mus[q] @ mus[r]
                    assert abs(cov - (1 - c) ** 2 * (mus[q] @ mus[r]) / ((B - 1) ** 2 * G ** 2)) < TOL_VAR
        # ---- data-driven (chat, mhat): unbiased; cross-cov = sum_{k,l} E[U^{q->r}_{kl} . U^{r->q}_{lk}]
        gh, W, comps = _e1_multi_enum(models, Rs, G, _e1_dd_rule)
        n, shape = models[0].n, (models[0].n,) * (B * G)

        def cexp(ctx, arr):                    # E[arr | everything except context ctx]
            a = arr.reshape(shape + (arr.shape[1],))
            w = np.ones(shape)
            for g in range(G):
                sl = [None] * (B * G)
                sl[ctx * G + g] = slice(None)
                w = w * models[ctx].prob[tuple(sl)]
            axes = tuple(ctx * G + g for g in range(G))
            return np.broadcast_to((a * w[..., None]).sum(axis=axes, keepdims=True), a.shape).reshape(arr.shape)
        nonzero = 0.0
        for q in range(B):
            assert np.abs(W @ gh[q] - mus[q]).max() < TOL_BIAS
            for r in range(q + 1, B):
                cov = W @ (gh[q] * gh[r]).sum(1) - mus[q] @ mus[r]
                Aq, Cq, Dq, aq, cq = comps[q]
                Ar, Cr, Dr, ar, cr = comps[r]
                Uq = {('C', 'C'): cexp(q, Cq * cr[:, None]), ('C', 'D'): cexp(q, Cq * ar[:, None]),
                      ('D', 'C'): cexp(q, Dq * cr[:, None]), ('D', 'D'): cexp(q, Dq * ar[:, None])}
                Ur = {('C', 'C'): cexp(r, Cr * cq[:, None]), ('C', 'D'): cexp(r, Cr * aq[:, None]),
                      ('D', 'C'): cexp(r, Dr * cq[:, None]), ('D', 'D'): cexp(r, Dr * aq[:, None])}
                tot = sum(W @ (Uq[(k, l)] * Ur[(l, k)]).sum(1) for k in 'CD' for l in 'CD')
                assert abs(cov - tot) < TOL_VAR
                nonzero = max(nonzero, abs(cov))
        assert nonzero > 1e-4                   # shared shrinkage statistics DO correlate contexts
    # ---- one-directional (ring) cross-fitting: exactly zero cross-context covariance
    models, Rs = _e1_make_contexts(3, seed=5)
    mus = np.stack([_e1_basic(models[q], Rs[q])['mu'] for q in range(3)])
    gh, W, _ = _e1_multi_enum(models, Rs, 2, lambda q, Rd, Ld: _e1_dd_rule(q, Rd, Ld, only=lambda q, B: (q + 1) % B))
    for q in range(3):
        assert np.abs(W @ gh[q] - mus[q]).max() < TOL_BIAS
        for r in range(q + 1, 3):
            assert abs(W @ (gh[q] * gh[r]).sum(1) - mus[q] @ mus[r]) < TOL_VAR


def test_e1_T3_fixed_c_dominance_criterion():
    """Risk(c) - Risk(LOO) = (1-c)[(1-c) Q - 2 N1]:  c < 1 beats constant LOO iff 1-c < 2 N1/Q."""
    for G in (4, 8, 16):
        for ps in [(0.5, 0.5), (0.3, 0.5, 0.7), (0.5, 0.9), (0.2, 0.8), (0.5, 0.99), (0.6, 0.95)]:
            moms = [_e1_mom_A(p) for p in ps]
            N1, Q = _e1_N1_Q(G, moms)
            r1 = _e1_agg_fixed_c(G, moms, 1.0)
            assert abs(r1 - sum(_e1_cond_risk(G, mo, 0.0, 1.0) for mo in moms)) < 1e-13
            for c in (-0.3, 0.0, 0.5, 0.9, 1.2):
                d = _e1_agg_fixed_c(G, moms, c) - r1
                assert abs(d - (1 - c) * ((1 - c) * Q - 2 * N1)) < 1e-12
                if c < 1:
                    assert (d < 0) == ((1 - c) < 2 * N1 / Q)
    # homogeneous contexts: every c in [0,1) wins;   heterogeneous + endogenous: every c in [0,1) loses
    N1, Q = _e1_N1_Q(4, [_e1_mom_A(0.5)] * 2)
    assert N1 > 0 and 2 * N1 / Q > 1
    assert abs(_e1_agg_fixed_c(4, [_e1_mom_A(0.5)] * 2, 0.0) - 0.515625) < 1e-12        # vs LOO 0.625
    for G, ps in [(4, (0.5, 0.99)), (8, (0.6, 0.95)), (16, (0.5, 0.9))]:
        moms = [_e1_mom_A(p) for p in ps]
        N1, Q = _e1_N1_Q(G, moms)
        assert N1 < 0
        for c in (0.0, 0.25, 0.5, 0.75, 0.9, 0.99):
            assert _e1_agg_fixed_c(G, moms, c) > _e1_agg_fixed_c(G, moms, 1.0)
    # for EVERY fixed c != 1 some configuration makes it strictly worse than LOO
    for c in (0.0, 0.5, 0.9, 0.99, 0.999):
        eps = (1 - c) / 40
        moms = [_e1_mom_A(eps), _e1_mom_A(1 - eps)]
        assert _e1_agg_fixed_c(4, moms, c) > _e1_agg_fixed_c(4, moms, 1.0)
    for c in (1.001, 1.1, 2.0):
        moms = [_e1_mom_A(0.5)] * 2
        assert _e1_agg_fixed_c(4, moms, c) > _e1_agg_fixed_c(4, moms, 1.0)


def test_e1_T3_exceptional_configuration_loo_is_oracle():
    """Equal mixture of type-A (p = x) and type-B (p = 1-x) root-stop contexts with filler
    energy f and  6(G-2)x^2 - (G-2)(5-2f)x - [(G-1)(f-1) - 1 - 2f] = 0 :
    constant LOO is THE minimiser of the whole (a, c) family (so nothing in it can beat LOO)."""
    found = {}
    for G, f in [(4, 5.0), (8, 2.0), (16, 1.0), (10, 1.0), (12, 1.0)]:
        qa, qb, qc = 6 * (G - 2), -(G - 2) * (5 - 2 * f), -((G - 1) * (f - 1) - 1 - 2 * f)
        disc = qb * qb - 4 * qa * qc
        assert disc >= 0
        for x in {(-qb + sqrt(disc)) / (2 * qa), (-qb - sqrt(disc)) / (2 * qa)}:
            if not 0 < x < 1:
                continue
            found.setdefault((G, f), []).append(x)
            moms = [_e1_mom_A(x, f), _e1_mom_B(1 - x, f)]
            gI = sum(mo['ES2'] * (mo['p'] - mo['bstar']) for mo in moms)
            gII = sum(mo['ES2'] * (mo['p'] * (mo['p'] - mo['bstar']) + mo['sig2'] / (G - 1)) + mo['mu2'] / (G - 1)
                      for mo in moms)
            assert abs(gI) < 1e-13 and abs(gII) < 1e-13                     # conditions (I), (II)
            H, h = np.zeros((2, 2)), np.zeros(2)
            for mo in moms:
                H += mo['ES2'] * np.array([[1, mo['p']], [mo['p'], mo['p'] ** 2 + mo['sig2'] / (G - 1)]])
                H[1, 1] += mo['mu2'] / (G - 1)
                h += mo['ES2'] * mo['bstar'] * np.array([1, mo['p']])
            assert np.linalg.eigvalsh(H).min() > 0.05                      # strictly convex
            assert np.abs(np.linalg.solve(H, h) - np.array([0.0, 1.0])).max() < 1e-11
            base = sum(_e1_cond_risk(G, mo, 0.0, 1.0) for mo in moms)
            for a, c in [(0.05, 1.0), (0.0, 0.9), (0.1, 0.8), (-0.05, 1.1), (0.5, 0.0)]:
                d = np.array([a, c - 1.0])
                assert abs(sum(_e1_cond_risk(G, mo, a, c) for mo in moms) - base - d @ H @ d) < 1e-12
                assert d @ H @ d > 0
    assert abs(found[(8, 2.0)][0] - 1 / 3) < 1e-15 and len(found[(8, 2.0)]) == 1    # G = 8: p_A = 1/3, p_B = 2/3
    assert abs(found[(4, 5.0)][0] - (sqrt(37) - 5) / 12) < 1e-15                   # G = 4
    assert min(abs(x - (7 - sqrt(21)) / 28) for x in found[(16, 1.0)]) < 1e-15     # G = 16
    # with f = 1 (L_max = 3) the symmetric family has no exceptional point for G < 10
    for G in (4, 8):
        assert (G - 2) ** 2 - 8 * (G - 2) < 0
    # every nondegenerate cross-fitted rule is strictly worse there: e.g. the JS rule, G = 8, 2+2 contexts
    x = 1 / 3
    moms = [_e1_mom_A(x, 2.0), _e1_mom_B(1 - x, 2.0)] * 2
    assert _e1_agg_rule(8, moms, _e1_eb_mom) > 1.05 * sum(_e1_cond_risk(8, mo, 0.0, 1.0) for mo in moms)


def test_e1_T3_eb_mom_exact_success_and_failure_instances():
    """Cross-fitted James-Stein rule (data-driven chat in [0,1], grand-mean target), exact
    aggregate risk sum_q G*TrCov in the type-A root-stop world."""
    table = {}
    for G, ps in [(4, (0.5, 0.5, 0.5)), (4, (0.3, 0.5, 0.7)), (4, (0.05, 0.5, 0.95)),
                  (4, (0.6, 0.8, 0.95, 0.95)), (8, (0.5, 0.5, 0.5)), (8, (0.5, 0.7, 0.9))]:
        moms = [_e1_mom_A(p) for p in ps]
        loo = sum(_e1_cond_risk(G, mo, 0.0, 1.0) for mo in moms)
        table[(G, ps)] = (_e1_agg_rule(G, moms, _e1_eb_mom), loo, sum(mo['Vstar'] for mo in moms))
    # homogeneous / mildly heterogeneous: strict improvement over constant LOO
    assert table[(4, (0.5, 0.5, 0.5))][0] < 0.74 * table[(4, (0.5, 0.5, 0.5))][1]
    assert table[(4, (0.3, 0.5, 0.7))][0] < 0.82 * table[(4, (0.3, 0.5, 0.7))][1]
    assert table[(8, (0.5, 0.5, 0.5))][0] < 0.86 * table[(8, (0.5, 0.5, 0.5))][1]
    # heterogeneous + endogenous: strictly WORSE than constant LOO
    assert table[(4, (0.05, 0.5, 0.95))][0] > 1.44 * table[(4, (0.05, 0.5, 0.95))][1]
    assert table[(4, (0.6, 0.8, 0.95, 0.95))][0] > 1.06 * table[(4, (0.6, 0.8, 0.95, 0.95))][1]
    assert table[(8, (0.5, 0.7, 0.9))][0] > 1.10 * table[(8, (0.5, 0.7, 0.9))][1]
    assert abs(table[(4, (0.5, 0.5, 0.5))][1] - 0.9375) < 1e-12
    for v in table.values():                                  # nothing beats the oracle floor
        assert v[0] > v[2] and v[1] > v[2]


def _e1_lr_report(m, R, G, proj=None):
    st = _e1_basic(m, R)
    mean, sec, full = _e1_moments(m, R, G, _e1_b_lr(R, m.L), full=True)
    if proj is None:
        return dict(bias2=(mean - st['mu']) @ (mean - st['mu']), trLR=sec - mean @ mean,
                    floor=st['Vstar'] / G, mu2=st['mu2'])
    P = proj
    S2 = ((m.S @ P) ** 2).sum(1)
    bst = (m.prob * R) @ S2 / (m.prob @ S2)
    mu2 = np.sum((P.T @ st['mu']) ** 2)
    return dict(bias2=np.sum((P.T @ (mean - st['mu'])) ** 2),
                trLR=np.trace(P.T @ full @ P) - np.sum((P.T @ mean) ** 2),
                floor=(m.prob @ ((R - bst) ** 2 * S2) - mu2) / G, mu2=mu2)


def test_e1_T3_length_regression_loo_is_not_dominated():
    """REFUTATION of 'shrinkage strictly dominates length-regression LOO in all regimes'.
    floor = V*/G is the smallest TrCov of ANY unbiased trajectory-level baseline that is a
    function of (tau_{-g}, other contexts, independent randomness)  [Thm 2.2]."""
    base = _e1_Tab(2, 3, seed=1, scale=0.8)
    lg = base.logits.copy()
    lg[:, base.STOP] -= 3.0                    # rare stopping
    m = _e1_Tab(2, 3, logits=lg)
    R = (3.0 - m.L) / 2.0                      # reward affine in length: Corr(L,R) = -1
    _, Vss = _e1_hist_floor(m, R)             # floor of the whole predictable class (Thm 2.5)
    for G, bcrit_min in [(3, 100), (4, 90)]:
        r = _e1_lr_report(m, R, G)
        assert r['trLR'] < Vss / G < r['floor']               # below even the per-history floor
        assert (Vss / G - r['trLR']) / r['bias2'] > (23 if G == 3 else 64)
        assert r['bias2'] > 1e-6                              # LR-LOO IS biased here ...
        assert r['trLR'] < r['floor']                         # ... but has variance below the floor
        bcrit = (r['floor'] - r['trLR']) / r['bias2']
        assert bcrit > bcrit_min
        for B in (1, 8, 64, int(bcrit)):                      # MSE of the B-context average
            assert r['trLR'] / B + r['bias2'] < r['floor'] / B
        Bbig = int(bcrit) + 2
        assert r['trLR'] / Bbig + r['bias2'] > r['floor'] / Bbig   # ... and loses beyond B_crit
    # stationary point of a non-tabular parametrisation: LR-LOO unbiased AND below the floor => all B
    m0, _, _ = _e1_generic()
    R0 = (3.0 - m0.L) / 2.0
    mu = _e1_basic(m0, R0)['mu']
    M = np.random.default_rng(0).standard_normal((m0.d, 4))
    M = M - np.outer(mu, mu @ M) / (mu @ mu)                  # columns orthogonal to mu
    r = _e1_lr_report(m0, R0, 4, proj=M)
    assert r['mu2'] < 1e-28 and r['bias2'] < 1e-28
    assert r['trLR'] < 0.45 * r['floor']                      # G = 4: wins for every B
    r3 = _e1_lr_report(m0, R0, 3, proj=M)
    assert r3['bias2'] < 1e-28 and r3['trLR'] > r3['floor']   # (G = 3: it does not - regime dependent)
    # and the opposite regime exists too (binary reward, generic model): shrinkage floor wins at B = 1
    _, _, R_bin = _e1_generic()
    r = _e1_lr_report(m0, R_bin, 3)
    assert r['trLR'] + r['bias2'] > r['floor']


def test_e1_T3_erm_selection_identity_and_oracle_inequality():
    """Ring cross-fitting + finite-candidate empirical-risk selection, B = 3 identical
    contexts, G = 2, exact enumeration over 7^6 tuples."""
    B, G = 3, 2
    models, Rs = _e1_make_contexts(B, seed=9, identical=True)
    m, R = models[0], Rs[0]
    st = _e1_basic(m, R)
    cands = [(0.0, 1.0), (st['bstar'], 0.0), (0.5, 0.0), (0.25, 0.5), (0.0, 0.0)]
    M = len(cands)
    gh, W, comps = _e1_multi_enum(models, Rs, G, lambda q, Rd, Ld: (np.zeros(Rd.shape[2]), np.ones(Rd.shape[2])))
    # per-context estimator for every candidate, and its squared norm
    est = [[comps[q][0] - c * comps[q][1] - a * comps[q][2] for (a, c) in cands] for q in range(B)]
    sq = [np.stack([(e ** 2).sum(1) for e in est[q]]) for q in range(B)]          # (M, T)
    sel = [np.argmin(sq[(q + 1) % B], axis=0) for q in range(B)]                   # ERM on the next context
    ghat = [np.choose(sel[q][:, None], [e for e in est[q]]) for q in range(B)]
    rho = np.array([W @ sq[0][k] for k in range(M)])                               # rho(w) = E|ghat(w)|^2
    for k, (a, c) in enumerate(cands):
        assert abs(G * (rho[k] - st['mu2']) - _e1_cond_risk(G, st, a, c)) < TOL_VAR
    psel = np.array([W @ (sel[0] == k) for k in range(M)])
    tot = 0.0
    for q in range(B):
        assert np.abs(W @ ghat[q] - st['mu']).max() < TOL_BIAS                     # still exactly unbiased
        e_rho = W @ (ghat[q] ** 2).sum(1)
        assert abs(e_rho - psel @ rho) < TOL_VAR                                   # E rho(what) = sum_w P(what=w) rho(w)
        tot += e_rho - st['mu2']
        for r in range(q + 1, B):
            assert abs(W @ (ghat[q] * ghat[r]).sum(1) - st['mu2']) < TOL_VAR       # zero cross-covariance
    gbar = sum(ghat) / B
    assert abs(W @ ((gbar - st['mu']) ** 2).sum(1) - tot / B ** 2) < TOL_VAR       # exact aggregate identity
    M_rho = max(s.max() for s in sq)
    n_held = 1
    assert psel @ rho <= rho.min() + M_rho * sqrt(log(M) / (2 * n_held))           # oracle inequality (Thm 3.6)
    assert psel @ rho >= rho.min() - 1e-15


def _e1_hist_floor(m, R):
    """c*(h) = E[R |s_t|^2 | h] / E[|s_t|^2 | h]  and
    V** = sum_h P(h) E[(R - c*(h))^2 |s_t|^2 | h] - |mu|^2   (tabular softmax)."""
    e2 = (m.sstep ** 2).sum(axis=2)
    mask = m.step_h >= 0
    hh = m.step_h[mask]
    num, den = np.zeros(m.nH), np.zeros(m.nH)
    np.add.at(num, hh, (m.prob[:, None] * R[:, None] * e2)[mask])
    np.add.at(den, hh, (m.prob[:, None] * e2)[mask])
    cst = num / den
    tot = ((m.prob[:, None] * (R[:, None] - cst[np.maximum(m.step_h, 0)]) ** 2 * e2)[mask]).sum()
    mu = (m.prob * R) @ m.S
    return cst, tot - mu @ mu


def test_e1_T2_per_history_pythagoras_and_floor():
    """Thm 2.5: for per-step baselines c(h_t) (+ anything predictable) in tabular softmax,
    TrCov = (1/G)[sum_h P(h) E[(R - c(h))^2 |s|^2 | h] - |mu|^2], floor V**/G <= V*/G."""
    m, _, R = _e1_generic()
    st = _e1_basic(m, R)
    cst, Vss = _e1_hist_floor(m, R)
    assert Vss < st['Vstar']
    e2 = (m.sstep ** 2).sum(axis=2)
    mask = m.step_h >= 0
    for G in (2, 3):
        for ctab in (cst, np.random.default_rng(1).random(m.nH)):
            def bh(idx, ctab=ctab):
                hh = m.step_h[idx]                               # (G, T, L_max)
                return np.where(hh >= 0, ctab[np.maximum(hh, 0)], 0.0)
            mean, sec = _e1_moments(m, R, G, bh, per_step=True)
            pred = ((m.prob[:, None] * (R[:, None] - ctab[np.maximum(m.step_h, 0)]) ** 2 * e2)[mask]).sum() - st['mu2']
            assert np.abs(mean - st['mu']).max() < TOL_BIAS
            assert abs(sec - st['mu2'] - pred / G) < TOL_VAR
            assert pred >= Vss - 1e-14
        # adding predictable noise from the other samples only increases the risk (Pythagoras)
        def bh2(idx):
            hh = m.step_h[idx]
            loo = (R[idx].sum(0, keepdims=True) - R[idx]) / (idx.shape[0] - 1)
            return np.where(hh >= 0, cst[np.maximum(hh, 0)], 0.0) + 0.3 * (loo[..., None] - st['p'])
        _, sec2 = _e1_moments(m, R, G, bh2, per_step=True)
        assert sec2 - st['mu2'] > Vss / G + 1e-6

        def neg_delta(idx):                                      # Delta' = (1/G) sum delta_{g,t} s_{g,t}
            loo = (R[idx].sum(0, keepdims=True) - R[idx]) / (idx.shape[0] - 1)
            return np.broadcast_to(-0.3 * (loo[..., None] - st['p']), idx.shape + (m.L_max,))
        _, d2 = _e1_moments(m, np.zeros(m.n), G, neg_delta, per_step=True)
        assert abs(sec2 - st['mu2'] - Vss / G - d2) < TOL_VAR      # exact Pythagorean identity


def _e1_b_ew(R, S2):
    """Energy-weighted LOO: sum_{g'!=g} |S_g'|^2 R_g' / sum_{g'!=g} |S_g'|^2  (targets b*)."""
    def f(idx):
        w, wr = S2[idx], (S2 * R)[idx]
        return (wr.sum(0, keepdims=True) - wr) / (w.sum(0, keepdims=True) - w)
    return f


def _e1_pooled_ew_risk(G, mo, oth, ks):
    """Conditional G*TrCov of context mo when its baseline is the pooled energy-weighted
    reward mean of the OTHER contexts (success counts ks) - a constant given those."""
    num = sum(k * o['e1'] for k, o in zip(ks, oth))
    den = sum(k * o['e1'] + (G - k) * o['e0'] for k, o in zip(ks, oth))
    return _e1_cond_risk(G, mo, num / den, 0.0)


def _e1_agg_pooled_ew(G, moms):
    B, tot = len(moms), 0.0
    for q, mo in enumerate(moms):
        oth = [moms[r] for r in range(B) if r != q]
        pms = [_e1_binom(G, o['p']) for o in oth]
        for ks in itertools.product(range(G + 1), repeat=B - 1):
            w = 1.0
            for i, k in enumerate(ks):
                w *= pms[i][k]
            tot += w * _e1_pooled_ew_risk(G, mo, oth, ks)
    return tot


def test_e1_T3_pooled_energy_weighted_baseline():
    """Cross-fitted pooled energy-weighted mean (estimates b*, not p): exactly unbiased,
    beats constant LOO and the JS-to-grand-mean rule whenever endogeneity has one sign,
    and loses when contexts have opposite endogeneity (types A and B mixed)."""
    m, _, R = _e1_generic()
    st = _e1_basic(m, R)
    for G in (2, 3, 4):
        mean, sec = _e1_moments(m, R, G, _e1_b_ew(R, m.S2))
        assert np.abs(mean - st['mu']).max() < TOL_BIAS and sec - st['mu2'] >= st['Vstar'] / G
    wins = {}
    for G, ps in [(4, (0.5, 0.5, 0.5)), (4, (0.3, 0.5, 0.7)), (4, (0.05, 0.5, 0.95)), (4, (0.6, 0.8, 0.95, 0.95)),
                  (8, (0.5, 0.7, 0.9)), (8, (0.2, 0.5, 0.8))]:
        moms = [_e1_mom_A(p) for p in ps]
        loo = sum(_e1_cond_risk(G, mo, 0.0, 1.0) for mo in moms)
        pew = _e1_agg_pooled_ew(G, moms)
        js = _e1_agg_rule(G, moms, _e1_eb_mom)
        assert pew < 0.51 * loo and pew < js and pew > sum(mo['Vstar'] for mo in moms)
        wins[(G, ps)] = (pew, loo)
    assert abs(wins[(4, (0.5, 0.5, 0.5))][0] - 0.24514) < 5e-6
    assert abs(wins[(8, (0.5, 0.7, 0.9))][0] - 0.12416) < 5e-6
    # opposite-sign endogeneity: b*_A = 0.16, b*_B = 0.84 -> pooling the target is harmful
    moms = [_e1_mom_A(0.3), _e1_mom_B(0.7)] * 2
    assert _e1_agg_pooled_ew(4, moms) > 1.05 * sum(_e1_cond_risk(4, mo, 0.0, 1.0) for mo in moms)


# ============================================================================ T4
def _e1_w_excl(G, p, l1=1.0, r=3.0):
    return sum(comb(G - 1, k) * p ** k * (1 - p) ** (G - 1 - k) * (G - 1) / (k * l1 + (G - 1 - k) * r * l1)
               for k in range(G))


def _e1_w_incl(G, p, l1=1.0, r=3.0):
    tot = 0.0
    for k in range(G):
        lam, bk = k * l1 + (G - 1 - k) * r * l1, k / (G - 1)
        tot += comb(G - 1, k) * p ** k * (1 - p) ** (G - 1 - k) * G * ((1 - bk) / (l1 + lam) + bk / (r * l1 + lam))
    return tot


def _e1_D_excl(L):
    def f(idx):
        Ls = L[idx].astype(float)
        return (Ls.sum(0, keepdims=True) - Ls) / (idx.shape[0] - 1)
    return f


def _e1_D_incl(L):
    return lambda idx: np.broadcast_to(L[idx].astype(float).mean(0, keepdims=True), idx.shape)


def test_e1_T4_normalisation_tilt():
    m, _, R = _e1_generic()
    st = _e1_basic(m, R)
    mu, pr = st['mu'], m.prob
    gERL, gE1L = (pr * R / m.L) @ m.S, (pr / m.L) @ m.S
    for G in (2, 3):
        idx = _e1_tuples(m.n, G)
        W = _e1_weights(m.prob, idx)
        # (a) per-sample length normalisation: gradient of a DIFFERENT objective
        mean, _ = _e1_moments(m, R, G, _e1_b_const(0.37), norm=lambda idx: m.L[idx].astype(float))
        assert np.abs(mean - (gERL - 0.37 * gE1L)).max() < TOL_BIAS
        assert mean @ mu / np.linalg.norm(mean) / np.linalg.norm(mu) < 0.95       # direction changed
        # (b) leave-one-out normaliser: exact scalar tilt E[1/D_{-g}] >= 1/E[L]
        mean, _ = _e1_moments(m, R, G, _e1_b_loo(R), norm=_e1_D_excl(m.L))
        w = W @ (1.0 / _e1_D_excl(m.L)(idx)[0])
        assert np.abs(mean - w * mu).max() < TOL_BIAS and w > 1 / st['EL']
        # (d) inclusive normaliser = (G/(G-1)) * exclusive tilt  -  self-inclusion term delta_G
        mean_in, _ = _e1_moments(m, R, G, _e1_b_loo(R), norm=_e1_D_incl(m.L))
        Lam = (m.L[idx].sum(0, keepdims=True) - m.L[idx]).astype(float)

        def self_term(idx, Lam=Lam):
            return Lam * (Lam + m.L[idx]) / (idx.shape[0] * m.L[idx])
        delta, _ = _e1_moments(m, R, G, _e1_b_loo(R), norm=self_term)
        assert np.abs(mean_in - (G / (G - 1) * w * mu - delta)).max() < TOL_BIAS
        wproj = mean_in @ mu / st['mu2']
        assert np.linalg.norm(mean_in - wproj * mu) > 1e-3                         # NOT parallel to mu
    # (c) two-point world: closed-form binomial tilt vs enumeration; Jensen; G -> infinity
    for p in (0.3, 0.8):
        m2 = _e1_rootstop(p)
        R2 = (m2.L == 1).astype(float)
        mu2 = _e1_basic(m2, R2)['mu']
        for G in (2, 3):
            mean, _ = _e1_moments(m2, R2, G, _e1_b_loo(R2), norm=_e1_D_excl(m2.L))
            assert np.abs(mean - _e1_w_excl(G, p) * mu2).max() < TOL_BIAS
            mean, _ = _e1_moments(m2, R2, G, _e1_b_loo(R2), norm=_e1_D_incl(m2.L))
            assert np.abs(mean - _e1_w_incl(G, p) * mu2).max() < TOL_BIAS
    for p in (0.1, 0.5, 0.9):
        lim = 1 / (3 - 2 * p)
        ws = [_e1_w_excl(G, p) for G in (2, 4, 8, 16, 64, 1024)]
        assert all(a > b > lim for a, b in zip(ws, ws[1:]))                        # monotone, above limit
        assert abs(ws[-1] - lim) < 3e-4 and abs(_e1_w_incl(1024, p) - lim) < 1.1e-3
    assert abs(_e1_w_excl(4, 0.5) - 0.5523809523809524) < 1e-15                    # = 58/105
    assert Fraction(58, 105) == sum(Fraction(comb(3, k), 8) * Fraction(3, k + 3 * (3 - k)) for k in range(4))
    # prompt-difficulty tilt: easy prompts (p -> 1) get 3x the weight of hard ones (p -> 0)
    for G in (4, 8, 16):
        assert abs(_e1_w_excl(G, 1.0) / _e1_w_excl(G, 0.0) - 3.0) < 1e-14
        assert abs(_e1_w_incl(G, 0.0) - G / (3 * G - 2)) < 1e-15            # inclusive endpoints
        assert abs(_e1_w_incl(G, 1.0) - G / (G + 2)) < 1e-15
        assert abs(_e1_w_incl(G, 1.0) / _e1_w_incl(G, 0.0) - (3 * G - 2) / (G + 2)) < 1e-14


# =================================================================== complexity model
def _e1_sms_context(R, L, a, c1, c2, cnt):
    """Sum-minus-self computation of b_g = a + c1*LOO_g + c2*LWLOO_g for one context."""
    G = len(R)
    inv = 1.0 / (G - 1)                         # compile-time constant, not counted
    LR = [L[g] * R[g] for g in range(G)]
    cnt['mul'] += G
    sR, sL, sLR = R[0], L[0], LR[0]
    for g in range(1, G):
        sR += R[g]
        sL += L[g]
        sLR += LR[g]
        cnt['add'] += 3
    out = []
    for g in range(G):
        b1 = (sR - R[g]) * inv
        b2 = (sLR - LR[g]) / (sL - L[g])
        out.append(a + c1 * b1 + c2 * b2)
        cnt['add'] += 5
        cnt['mul'] += 3
        cnt['div'] += 1
    return out


def _e1_naive_context(R, L, a, c1, c2, cnt):
    G = len(R)
    inv = 1.0 / (G - 1)
    LR = [L[g] * R[g] for g in range(G)]
    cnt['mul'] += G
    out = []
    for g in range(G):
        oth = [k for k in range(G) if k != g]
        sR, sL, sLR = R[oth[0]], L[oth[0]], LR[oth[0]]
        for k in oth[1:]:
            sR += R[k]
            sL += L[k]
            sLR += LR[k]
            cnt['add'] += 3
        out.append(a + c1 * (sR * inv) + c2 * (sLR / sL))
        cnt['add'] += 2
        cnt['mul'] += 3
        cnt['div'] += 1
    return out


def _e1_complexity_table(shards=8):
    """Exact operation / memory / wire model for computing ALL baselines of N = B*G
    trajectories (b_{q,g} = a_q + c1*LOO + c2*LW-LOO, a_q = c0 * cross-fitted grand mean).

    Per-context sufficient-statistic monoid: (n, sum R, sum L, sum L*R) in N x R^3 under
    componentwise addition (scalar dimension 4; a commutative cancellative monoid, so
    leave-one-out statistics are 'total minus self').  Cross-context monoid: (n, sum R)."""
    out = {'monoid_per_context': ['n', 'sum_R', 'sum_L', 'sum_LR'], 'monoid_dim': 4,
           'monoid_cross_context': ['n', 'sum_R'], 'monoid_cross_dim': 2,
           'crossover_G': 4, 'shards': shards, 'bytes_per_scalar': 8, 'rows': []}
    for N in (1024, 2048, 4096, 8192, 16384, 32768):
        for G in (4, 8, 16):
            B = N // G
            cross = 4 * B - 1                                     # (B-1) adds + per context 1 sub + 2 mul
            sms = {'mul': 4 * N, 'add': 8 * N - 3 * B, 'div': N}
            naive = {'mul': 4 * N, 'add': B * (3 * G * G - 4 * G), 'div': N}
            f_sms = sum(sms.values()) + cross                     # = B(13G+1) - 1
            f_naive = sum(naive.values()) + cross                 # = B(3G^2+G+4) - 1
            guard = min(f_sms, f_naive)
            out['rows'].append({
                'N': N, 'G': G, 'B': B,
                'flops_sum_minus_self': f_sms, 'flops_naive_G2': f_naive, 'flops_guarded': guard,
                'flops_fully_naive_cross': sum(naive.values()) + B * B,
                'speedup': f_naive / f_sms,
                'workspace_bytes_sms': 8 * (G + 3 + B + 1),      # LR products, 3 sums, per-context sum_R, total
                'workspace_bytes_naive': 8 * (G + 3 + B + 1),
                'wire_scalars_cross_shard': 2 * shards * 2,      # up + down sweep of the (n, sum R) monoid
                'wire_scalars_naive_ship_all': 2 * B,            # shipping every context's (n, sum R)
            })
    return out


def test_e1_complexity_model_counts_and_crossover():
    rng = np.random.default_rng(0)
    for G in (2, 3, 4, 5, 8, 16):
        R = [float(x) for x in rng.random(G)]
        L = [float(x) for x in rng.integers(1, 9, G)]
        c1, c2 = {'mul': 0, 'add': 0, 'div': 0}, {'mul': 0, 'add': 0, 'div': 0}
        o1 = _e1_sms_context(R, L, 0.1, 0.6, 0.3, c1)
        o2 = _e1_naive_context(R, L, 0.1, 0.6, 0.3, c2)
        assert max(abs(x - y) for x, y in zip(o1, o2)) < 1e-13
        assert sum(c1.values()) == 13 * G - 3 and c1 == {'mul': 4 * G, 'add': 8 * G - 3, 'div': G}
        assert sum(c2.values()) == 3 * G * G + G
        assert (sum(c1.values()) <= sum(c2.values())) == (G >= 4)      # crossover at G = 4
    tab = _e1_complexity_table()
    assert len(tab['rows']) == 18
    for row in tab['rows']:
        assert row['flops_sum_minus_self'] == row['B'] * (13 * row['G'] + 1) - 1
        assert row['flops_naive_G2'] == row['B'] * (3 * row['G'] ** 2 + row['G'] + 4) - 1
        assert row['flops_guarded'] == row['flops_sum_minus_self'] <= row['flops_naive_G2']   # zero regression
        assert row['wire_scalars_cross_shard'] == 32
    r1024 = {r['G']: r for r in tab['rows'] if r['N'] == 1024}
    assert (r1024[4]['flops_sum_minus_self'], r1024[4]['flops_naive_G2']) == (13567, 14335)
    assert (r1024[8]['flops_sum_minus_self'], r1024[8]['flops_naive_G2']) == (13439, 26111)
    assert (r1024[16]['flops_sum_minus_self'], r1024[16]['flops_naive_G2']) == (13375, 50431)


# ============================================== literature follow-up (W, OPO, Zeng, C2)
def _e1_cprob(model, i, h=1e-30):
    """Complex-step perturbation of logit i (finite logits only): complex trajectory
    probabilities and complex realised score energies W = sum_t (1 - 2 pi_t(z_t) + |pi_t|^2)."""
    lg = model.logits.astype(complex).ravel()
    lg[i] += 1j * h
    e = np.exp(lg.reshape(model.nH, model.nA) - model.logits.max(axis=1, keepdims=True))
    P = e / e.sum(axis=1, keepdims=True)
    P2 = (P ** 2).sum(axis=1)
    prob, W = np.ones(model.n, dtype=complex), np.zeros(model.n, dtype=complex)
    for k, steps in enumerate(model.trajs):
        for hi, a in steps:
            prob[k] *= P[hi, a]
            W[k] += 1 - 2 * P[hi, a] + P2[hi]
    return prob, W


def _e1_grad_cstep(model, fun, h=1e-30):
    """Exact (to rounding) gradient in the logits of fun(prob, W) by complex-step differentiation."""
    return np.array([fun(*_e1_cprob(model, i, h)).imag / h for i in range(model.d)])


def _e1_forward_energy(model):
    """Realised score energy from forward probabilities only (no backward pass)."""
    W = np.zeros(model.n)
    for k, steps in enumerate(model.trajs):
        for hi, a in steps:
            W[k] += 1 - 2 * model.P[hi, a] + (model.P[hi] ** 2).sum()
    return W


def _e1_b_selfincl(R, w):
    """Self-inclusive weighted group baseline bhat = sum_j w_j R_j / sum_j w_j over ALL G samples
    (w = L: OPO eq. 12; w = 1: plain group mean)."""
    def f(idx):
        return np.broadcast_to(((w * R)[idx].sum(0) / w[idx].sum(0))[None, :], idx.shape)
    return f


def _e1_kappa_selfincl(G, p, r=3.0):
    """Two-point world (L = l1 on success, r*l1 on failure): E[ghat] = kappa_G(p) * mu for the
    self-inclusive length-weighted baseline."""
    k = np.arange(G + 1)
    return 1 - _e1_binom(G - 1, p) @ np.diff(k / (k + r * (G - k)))


def test_e1_T2_score_energy_is_forward_computable_and_length_is_an_approximation():
    """b* = E[R W]/E[W], W = sum_t (1 - 2 pi_t(z_t) + |pi_t|^2) = |S|^2 pathwise (tabular softmax);
    E[W] = E[sum_t Gini(h_t)];  b* - E[RL]/E[L] = Cov_L(R, W/L)/E_L[W/L] under the length-biased
    law, so the length proxy (OPO eq. 12 target) is exact iff that covariance vanishes."""
    m, R_arb, R_bin = _e1_generic()
    W = _e1_forward_energy(m)
    assert np.abs(W - m.S2).max() < 1e-13
    gini = np.array([sum(1 - (m.P[hi] ** 2).sum() for hi, _ in steps) for steps in m.trajs])
    assert abs(m.prob @ W - m.prob @ gini) < 1e-13
    gaps = []
    for R in (R_arb, R_bin):
        st = _e1_basic(m, R)
        assert abs(st['bstar'] - (m.prob * R) @ W / (m.prob @ W)) < 1e-14
        bL = m.prob @ (m.L * R) / st['EL']
        pl = m.prob * m.L / st['EL']                       # length-biased law
        om = W / m.L                                       # mean per-step energy of the trajectory
        assert abs((st['bstar'] - bL) - (pl @ (R * om) - (pl @ R) * (pl @ om)) / (pl @ om)) < 1e-14
        gaps.append(st['bstar'] - bL)
    assert abs(gaps[1] - 0.012729) < 1e-6 and abs(gaps[0] - 0.022421) < 1e-6      # proxy is NOT exact
    # equality case: all logits equal -> every step has energy 2/3 -> W = (2/3) L pathwise
    mu_ = _e1_Tab(2, 3, logits=np.zeros((7, 3)))
    assert np.abs(mu_.S2 - 2 * mu_.L / 3).max() < 1e-13
    for R in (R_arb, R_bin):
        assert abs(_e1_basic(mu_, R)['bstar'] - mu_.prob @ (mu_.L * R) / (mu_.prob @ mu_.L)) < 1e-14
    # root-stop world, failures exactly 3x longer: length proxy p/(3-2p) vs exact b* (50% off at p = 1/2)
    mr = _e1_rootstop(0.5)
    R = (mr.L == 1).astype(float)
    st = _e1_basic(mr, R)
    assert abs(mr.prob @ (mr.L * R) / st['EL'] - 0.25) < 1e-14 and abs(st['bstar'] - 1 / 6) < 1e-14


def test_e1_T1_self_inclusive_common_baseline_exact_gradient_identity():
    """Cor 1.6: for a common baseline bhat(tau_1..tau_G) (own sample included)
       E[ghat] = mu - (1/G) grad_theta E_theta[bhat]            (bhat frozen as a function of the tuple)
               = mu - E[ w_g (R_g - bhat_{-g}) S_g / sum_j w_j ]  for bhat = sum w R / sum w.
    w = 1: (1 - 1/G) mu.  w = L (OPO eq. 12): = grad(J - E[bhat_G]/G), direction changes, and
    = mu - grad(b^L)/G - grad(c2)/G^2 + O(G^-3).  w = |S|^2: the scout's formula with the TOTAL
    gradient of b*(theta) is wrong at order 1/G; the frozen-weight gradient is right."""
    m, _, R = _e1_generic()
    st = _e1_basic(m, R)
    for G in (2, 3):
        idx = _e1_tuples(m.n, G)
        Wt = _e1_weights(m.prob, idx)
        for name, w in (('L', m.L.astype(float)), ('S2', m.S2), ('one', np.ones(m.n))):
            mean, _ = _e1_moments(m, R, G, _e1_b_selfincl(R, w))
            rhs = np.zeros(m.d)
            for g in range(G):
                oth = [j for j in range(G) if j != g]
                b_loo = (w * R)[idx[oth]].sum(0) / w[idx[oth]].sum(0)
                rhs -= (Wt * w[idx[g]] * (R[idx[g]] - b_loo) / w[idx].sum(0)) @ m.S[idx[g]] / G
            assert np.abs(mean - st['mu'] - rhs).max() < TOL_BIAS
            phi = (w * R)[idx].sum(0) / w[idx].sum(0)            # frozen function of the tuple

            def e_bhat(prob, _W, phi=phi, idx=idx, G=G):
                wc = np.ones(idx.shape[1], dtype=complex)
                for g in range(G):
                    wc = wc * prob[idx[g]]
                return wc @ phi
            assert np.abs(mean - (st['mu'] - _e1_grad_cstep(m, e_bhat) / G)).max() < TOL_BIAS
            cos = mean @ st['mu'] / np.sqrt((mean @ mean) * st['mu2'])
            if name == 'one':
                assert np.abs(mean - (1 - 1 / G) * st['mu']).max() < TOL_BIAS
            else:
                assert cos < 0.9985 and np.linalg.norm(mean - st['mu']) > 0.06     # a tilt, not a rescaling
    # ---- expansion in 1/G for w = L and failure of the total-gradient formula for w = |S|^2
    ms = _e1_Tab(2, 2, seed=4, scale=0.8)
    Rs = np.array([1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    pr, S, Lf = ms.prob, ms.S, ms.L.astype(float)
    mu = (pr * Rs) @ S
    g = lambda f: (pr * f) @ S                                 # grad E[f] for theta-free f
    EL, EL2 = pr @ Lf, pr @ Lf ** 2
    bL = pr @ (Lf * Rs) / EL
    g_bL = (g(Lf * Rs) - bL * g(Lf)) / EL
    c2 = (bL * EL2 - pr @ (Lf ** 2 * Rs)) / EL ** 2
    g_c2 = (g_bL * EL2 + bL * g(Lf ** 2) - g(Lf ** 2 * Rs)) / EL ** 2 - 2 * c2 * g(Lf) / EL
    for G in (2, 3, 4, 5, 6):
        mean, _ = _e1_moments(ms, Rs, G, _e1_b_selfincl(Rs, Lf))
        res = mean - (mu - g_bL / G)
        assert G * G * np.linalg.norm(res) < 0.05                               # O(G^-2) remainder
        assert G ** 3 * np.linalg.norm(res + g_c2 / G ** 2) < 0.09              # second-order term
    assert abs(G * G * np.linalg.norm(res) / np.linalg.norm(g_c2) - 1) < 0.05   # G = 6
    # (The lead removed an unfinished w = |S|^2 comparison here: its claimed O(G^-2) accuracy of the frozen-weight
    #  formula failed at G = 2 (G^2 * error = 0.367 > 0.25); the exact identity above already covers w = |S|^2.)
    # ---- two-point (root-stop) world: pure rescaling inside a context, p-dependent across contexts
    for G in (2, 3, 4):
        for s in (0.2, 0.5, 0.8):
            mr = _e1_rootstop(s)
            R2 = (mr.L == 1).astype(float)
            mean, _ = _e1_moments(mr, R2, G, _e1_b_selfincl(R2, mr.L.astype(float)))
            assert np.abs(mean - _e1_kappa_selfincl(G, s) * _e1_basic(mr, R2)['mu']).max() < TOL_BIAS
    for G in (4, 8, 16):
        assert abs(_e1_kappa_selfincl(G, 0.0) - (1 - 1 / (3 * G - 2))) < 1e-14
        assert abs(_e1_kappa_selfincl(G, 1.0) - (G - 1) / (G + 2)) < 1e-14
    assert abs(_e1_kappa_selfincl(4, 1.0) / _e1_kappa_selfincl(4, 0.0) - 5 / 9) < 1e-14


def _e1_u2_mom(L, depth, nsucc):
    """Fixed-length context: 2 uniform tokens, exactly L steps (STOP has probability 0); success iff
    the first `depth` tokens, read as a binary number, are < nsucc.  |S|^2 = L/2 pathwise, so
    b* = p (no endogeneity) and eps = L/2.  Moments by enumeration."""
    key = ('u2', L, depth, nsucc)
    if key not in _E1_CACHE:
        m = _e1_Tab(2, L, seed=0)
        lg = np.zeros((m.nH, m.nA))
        lg[:, m.STOP] = -np.inf
        m.set_logits(lg)
        R = np.zeros(m.n)
        for i, s in enumerate(m.trajs):
            if len(s) == L and s[-1][1] != m.STOP:
                R[i] = 1.0 if int("".join(str(a) for _, a in s[:depth]), 2) < nsucc else 0.0
        st = _e1_basic(m, R)
        assert np.abs(m.S2[m.prob > 0] - L / 2).max() < 1e-13 and abs(st['bstar'] - st['p']) < 1e-13
        _E1_CACHE[key] = dict(p=st['p'], e1=L / 2, e0=L / 2, ES2=st['ES2'], bstar=st['bstar'],
                              sig2=st['sig2'], mu2=st['mu2'], Vstar=st['Vstar'])
    return _E1_CACHE[key]


def _e1_zeng_lambda_oracle(G, moms):
    """Zeng et al. (arXiv 2511.03710) Theorem 1 as printed, with batch-level v2, s2:
    lam* = ((n-1)/n) v2/(s2+v2), v2 = mean sigma^2/(m-1), s2 = sample variance of the p_q."""
    B = len(moms)
    v2 = np.mean([mo['sig2'] for mo in moms]) / (G - 1)
    s2 = np.var([mo['p'] for mo in moms], ddof=1)
    return (B - 1) / B * v2 / (s2 + v2), v2, s2


def _e1_zeng_mse_argmin(G, moms, other_means_use):
    """Exact minimiser of the UNWEIGHTED baseline MSE sum_q E(b_{q,g} - p_q)^2 over lam, for
    b = (1-lam) LOO-mean + lam * (mean of the other contexts' means); the other contexts' means
    use `other_means_use` rewards each (G as printed in eq. (10), or G-1 as in their appendix)."""
    B = len(moms)
    num = den = 0.0
    for q, mo in enumerate(moms):
        oth = [moms[r] for r in range(B) if r != q]
        m_mq = np.mean([o['p'] for o in oth])
        var_m = sum(o['sig2'] for o in oth) / ((B - 1) ** 2 * other_means_use)
        num += mo['sig2'] / (G - 1)
        den += mo['sig2'] / (G - 1) + (m_mq - mo['p']) ** 2 + var_m
    return num / den


def _e1_zeng_verbatim(ks, G):
    """Zeng et al. eqs. (10), (13)-(16) verbatim for binary rewards, from the OTHER contexts' success
    counts: vhat = mean_k phat_k(1-phat_k)/(m-1), shat = (1/(n-1)) sum_k (phat_k - mean)^2,
    lamhat = ((n-1)/n) vhat/(vhat+shat) (0/0 -> 0, a case the paper does not address).
    Returns (a, c) with baseline a + c * LOO-mean."""
    n = len(ks) + 1
    ph = np.array(ks) / G
    mbar = ph.mean()
    v = np.mean(ph * (1 - ph)) / (G - 1)
    s = np.mean((ph - mbar) ** 2)
    lam = (n - 1) / n * v / (v + s) if v + s > 0 else 0.0
    return lam * mbar, 1 - lam


def _e1_zeng_verbatim_rule(q, Rdata, Ldata):
    """The same rule, vectorised over all sample tuples, for arbitrary rewards (_e1_multi_enum)."""
    B, G = Rdata.shape[0], Rdata.shape[1]
    oth = [r for r in range(B) if r != q]
    mu_k = Rdata[oth].mean(axis=1)                                       # (B-1, T) full prompt means
    mbar = mu_k.mean(axis=0)
    v = (((Rdata[oth] - mu_k[:, None, :]) ** 2).sum(axis=1) / (G * (G - 1))).mean(axis=0)
    s = ((mu_k - mbar) ** 2).mean(axis=0)
    den = v + s
    lam = np.where(den > 0, (B - 1) / B * v / np.where(den > 0, den, 1.0), 0.0)
    return lam * mbar, 1 - lam


def _e1_lam_c2(G, moms, weighted):
    """Literature-scout conjecture C2: ((B-1)/B) sum e v / sum e (v + (b* - bbar*)^2), with
    v = sigma^2/(G-1) and bbar* the energy-weighted (or plain) mean of the b*_q."""
    B = len(moms)
    e = np.array([mo['ES2'] for mo in moms])
    bq = np.array([mo['bstar'] for mo in moms])
    v = np.array([mo['sig2'] for mo in moms]) / (G - 1)
    bbar = (e * bq).sum() / e.sum() if weighted else bq.mean()
    return (B - 1) / B * (e * v).sum() / (e * (v + (bq - bbar) ** 2)).sum()


def test_e1_T3_zeng_two_level_loo_shrinkage_competitor():
    """Zeng et al. two-level LOO shrinkage b = (1-lam) LOO-mean + lam * mean of other contexts' means
    (= the (a,c) family with c = 1 - lam).  (a) unbiased, conditional-risk identity (their Prop. 1 /
    our Thm 3.2); (b) their lam* minimises the UNWEIGHTED baseline MSE; (c) the gradient-variance
    optimum is lam_grad = N1/Q; (d) exact instances where Zeng's oracle lam* / verbatim plug-in is
    strictly WORSE than constant LOO, with and without endogeneity; (e) scout's C2 formula."""
    # (a) full enumeration, shared parameters, B = 3 contexts, G = 2, mixed binary / continuous rewards
    models, Rs = _e1_make_contexts(3, seed=5)
    sts = [_e1_basic(models[q], Rs[q]) for q in range(3)]
    gh, W, comps = _e1_multi_enum(models, Rs, 2, _e1_zeng_verbatim_rule)
    lam_seen = set()
    for q in range(3):
        a, c = comps[q][3], comps[q][4]
        assert np.abs(W @ gh[q] - sts[q]['mu']).max() < TOL_BIAS
        assert abs(W @ (gh[q] ** 2).sum(1) - sts[q]['mu2'] - W @ _e1_cond_risk(2, sts[q], a, c) / 2) < TOL_VAR
        assert (1 - c).min() >= 0 and (1 - c).max() <= 2 / 3 + 1e-15
        lam_seen.add(round(float((1 - c).max()), 6))
    assert max(lam_seen) > 0.3                                          # the rule is not trivially LOO
    # (b) lam* of their Theorem 1 = exact unweighted-MSE minimiser under the (m-1) reading; under the
    #     printed full-mean reading the exact minimiser is (n-1) v2 / (n (s2+v2) - v2/m)
    for G, ps in [(4, (0.3, 0.5, 0.7)), (8, (0.6, 0.8, 0.9, 0.9)), (16, (0.05, 0.5, 0.95)), (4, (0.5, 0.5))]:
        moms = [_e1_mom_A(p) for p in ps]
        lz, v2, s2 = _e1_zeng_lambda_oracle(G, moms)
        B = len(ps)
        assert abs(lz - _e1_zeng_mse_argmin(G, moms, G - 1)) < 1e-13
        assert abs((B - 1) * v2 / (B * (s2 + v2) - v2 / G) - _e1_zeng_mse_argmin(G, moms, G)) < 1e-13

    def risks(G, moms):
        N1, Q = _e1_N1_Q(G, moms)
        loo = _e1_agg_fixed_c(G, moms, 1.0)
        lz = _e1_zeng_lambda_oracle(G, moms)[0]
        r = lambda lam: loo + lam * (lam * Q - 2 * N1)
        assert abs(r(lz) - _e1_agg_fixed_c(G, moms, 1 - lz)) < 1e-12        # Thm 3.4 with c = 1 - lam
        assert abs(r(N1 / Q) - (loo - N1 * N1 / Q)) < 1e-12 and r(N1 / Q) <= min(loo, r(lz)) + 1e-15
        return dict(loo=loo, N1=N1, Q=Q, lz=lz, zeng=r(lz), lgrad=N1 / Q, grad=r(N1 / Q), r=r)
    # (c)+(d1) endogenous type-A priors: Zeng's oracle coefficient loses to constant LOO
    x = risks(8, [_e1_mom_A(p) for p in (0.6, 0.8, 0.9, 0.9)])
    assert x['zeng'] > x['loo'] > x['grad'] and abs(x['zeng'] - 1.00442) < 5e-6 and abs(x['loo'] - 0.99849) < 5e-6
    x = risks(4, [_e1_mom_A(p) for p in (0.6, 0.8, 0.95, 0.95)])
    assert x['zeng'] > x['loo'] > x['grad'] and abs(x['zeng'] - 0.91615) < 5e-6
    x = risks(4, [_e1_mom_A(p) for p in (0.3, 0.5, 0.7)])                   # ... and wins on others
    assert x['grad'] < x['zeng'] < 0.76 * x['loo'] and abs(x['lz'] - 0.4337) < 1e-4 and abs(x['lgrad'] - 0.6556) < 1e-4
    # exceptional configuration of Thm 3.5: N1 < 0, EVERY lam in (0,1] is worse than LOO
    exc = [_e1_mom_A(1 / 3, 2.0), _e1_mom_B(2 / 3, 2.0)] * 2
    x = risks(8, exc)
    assert x['N1'] < 0 and all(x['r'](lam) > x['loo'] for lam in np.linspace(0.01, 1, 100))
    assert abs(x['loo'] - 32 / 27) < 1e-12 and abs(x['zeng'] - 1.345277) < 5e-6
    assert abs(_e1_agg_rule(8, exc, _e1_zeng_verbatim) - 1.374861) < 5e-6
    # (d2) NO endogeneity (b* = p in every context), heterogeneous score energy: ten short contexts
    #      (L = 1, p = 1/2, eps = 1/2) and two long ones (L = 8, p = 1/8 and 7/8, eps = 4), G = 16
    short, lo, hi = _e1_u2_mom(1, 1, 1), _e1_u2_mom(8, 3, 1), _e1_u2_mom(8, 3, 7)
    assert (short['p'], lo['p'], hi['p'], short['ES2'], lo['ES2']) == (0.5, 0.125, 0.875, 0.5, 4.0)
    moms = [short] * 10 + [lo, hi]
    x = risks(16, moms)
    assert x['zeng'] > 1.026 * x['loo'] and x['grad'] < 0.97 * x['loo']
    assert abs(x['loo'] - 1.056250) < 5e-7 and abs(x['zeng'] - 1.084508) < 5e-7 and abs(x['grad'] - 1.023398) < 5e-7
    assert abs(x['lz'] - 0.340415) < 5e-7 and abs(x['lgrad'] - 0.144007) < 5e-7 and x['lz'] > 2 * x['lgrad']
    c2w = x['r'](_e1_lam_c2(16, moms, True))
    assert c2w < x['loo'] < x['zeng'] and abs(c2w - 1.026125) < 5e-6          # C2 repairs this instance
    x8 = risks(8, [short] * 6 + [lo, hi])
    assert x8['zeng'] > x8['loo'] > x8['grad']
    # verbatim plug-in, exact, no endogeneity, B = 4, G = 8
    moms = [short] * 2 + [_e1_u2_mom(8, 2, 1), _e1_u2_mom(8, 2, 3)]
    loo = _e1_agg_fixed_c(8, moms, 1.0)
    zv = _e1_agg_rule(8, moms, _e1_zeng_verbatim)
    assert zv > 1.01 * loo and abs(zv / loo - 1.0107) < 1e-4
    # (d3) verbatim plug-in on the endogenous type-A priors of Table B
    tab, pooled_ratio = {}, []
    for G, ps in [(4, (0.5, 0.5, 0.5)), (4, (0.3, 0.5, 0.7)), (4, (0.05, 0.5, 0.95)), (4, (0.6, 0.8, 0.95, 0.95)),
                  (8, (0.5, 0.5, 0.5)), (8, (0.2, 0.5, 0.8)), (8, (0.5, 0.7, 0.9))]:
        moms = [_e1_mom_A(p) for p in ps]
        x = risks(G, moms)
        tab[(G, ps)] = (x['loo'], x['zeng'], _e1_agg_rule(G, moms, _e1_zeng_verbatim), x['grad'],
                        _e1_agg_pooled_ew(G, moms))
        assert tab[(G, ps)][4] < min(tab[(G, ps)][:4])             # pooled energy-weighted mean beats all four
        pooled_ratio.append(tab[(G, ps)][4] / min(tab[(G, ps)][:4]))
    assert max(pooled_ratio) < 0.58                                   # measured worst ratio 0.5714
    assert tab[(4, (0.05, 0.5, 0.95))][2] > 1.03 * tab[(4, (0.05, 0.5, 0.95))][0]      # verbatim worse than LOO
    assert tab[(8, (0.5, 0.7, 0.9))][2] > 1.01 * tab[(8, (0.5, 0.7, 0.9))][0]
    assert tab[(4, (0.5, 0.5, 0.5))][2] < 0.75 * tab[(4, (0.5, 0.5, 0.5))][0]          # ... better on others
    assert abs(tab[(4, (0.05, 0.5, 0.95))][2] - 0.54682) < 5e-6 and abs(tab[(8, (0.2, 0.5, 0.8))][2] - 0.64290) < 5e-6
    # (e) C2 is not the exact optimum and does not dominate Zeng's lam*: three no-endogeneity contexts
    moms = [_e1_u2_mom(2, 2, 3), _e1_u2_mom(8, 3, 1), _e1_u2_mom(3, 3, 4)]      # (L,p) = (2,3/4),(8,1/8),(3,1/2)
    x = risks(4, moms)
    for weighted in (True, False):
        lc = _e1_lam_c2(4, moms, weighted)
        assert x['r'](lc) > x['zeng'] > x['grad'] and abs(lc - x['lgrad']) > abs(x['lz'] - x['lgrad'])
    assert abs(x['zeng'] - 1.101209) < 5e-6 and abs(x['r'](_e1_lam_c2(4, moms, True)) - 1.111505) < 5e-6
    hom = [_e1_u2_mom(2, 2, 2)] * 3                                             # homogeneous, constant energy
    x = risks(4, hom)
    assert abs(_e1_lam_c2(4, hom, True) - 2 / 3) < 1e-14 and abs(x['lgrad'] - 0.8) < 1e-12


# ====================================================================================================
# PART [e1fp]  (merged from scratch/coord-3/fp/test_fp_e1.py)
# ====================================================================================================
"""Floating-point bounds for E1 (baselines for score-function estimators): claims P0 (rounding primitives), P1, P2, P3.

Self-contained; every bound asserted here is derived in FP_E1.md.  u = 2^-8 for (1,8,7) (NOT 2^-7), 2^-24, 2^-53.
"""
import os
import sys
from fractions import Fraction as Fr
from math import ceil, comb, log2

import numpy as np
from hypothesis import given, settings, strategies as st

_d = os.path.dirname(os.path.abspath(__file__))
while not os.path.exists(os.path.join(_d, "verify", "float_formats.py")):
    _d = os.path.dirname(_d)
sys.path.insert(0, os.path.join(_d, "verify"))
from float_formats import rn_1_8_7, sr_1_8_7  # noqa: E402

_E1FP_U7 = 2.0 ** -8


class _E1fpFmt:
    """b64 / b32 : IEEE.  f7 : every op is rn_1_8_7(binary32 op) on F_7 operands (correctly rounded, p = 8)."""

    def __init__(self, name):
        self.name = name
        self.u, self.dt, self.p = {"b64": (2.0 ** -53, np.float64, 53), "b32": (2.0 ** -24, np.float32, 24),
                                   "f7": (2.0 ** -8, np.float32, 8)}[name]

    def R(self, x):
        return rn_1_8_7(np.asarray(x, dtype=np.float32)) if self.name == "f7" else np.asarray(x, dtype=self.dt)

    def add(self, a, b):
        return self.R(self.R(a) + self.R(b))

    def sub(self, a, b):
        return self.R(self.R(a) - self.R(b))

    def mul(self, a, b):
        return self.R(self.R(a) * self.R(b))

    def div(self, a, b):
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.R(self.R(a) / self.R(b))

    def gamma(self, n):
        return n * self.u / (1 - n * self.u) if n * self.u < 1 else float("inf")

    def rsum(self, x):                       # recursive summation along axis 1
        acc = self.R(x[:, 0]).copy()
        for k in range(1, x.shape[1]):
            acc = self.add(acc, x[:, k])
        return acc


_E1FP_FMTS = {k: _E1fpFmt(k) for k in ("b64", "b32", "f7")}


def _e1fp_rn7(x):
    return float(rn_1_8_7(np.float32(x)))


class _E1fpEnumRng:
    """returns every 16-bit noise word exactly once along the last axis (exhaustive expectation of sr_1_8_7)."""

    def integers(self, lo, hi, size=None, dtype=np.uint32):
        assert (lo, hi) == (0, 0x10000)
        return np.broadcast_to(np.arange(0x10000, dtype=dtype), size).copy()


def _e1fp_sr_moments(x):
    r = sr_1_8_7(np.full((1, 0x10000), x, dtype=np.float32), _E1fpEnumRng()).astype(np.float64).ravel()
    if not np.all(np.isfinite(r)):
        return None, None, r
    vals, cnt = np.unique(r, return_counts=True)
    m1 = sum(Fr(float(v)) * int(c) for v, c in zip(vals, cnt)) / 65536
    m2 = sum(Fr(float(v)) ** 2 * int(c) for v, c in zip(vals, cnt)) / 65536
    return m1, m2, r


def _e1fp_ref_rn7(x64):
    """independent RN-even to 8 significant bits with binary32 exponent range (float64 arithmetic, exact)."""
    x64 = np.asarray(x64, dtype=np.float64)
    _, e = np.frexp(x64)
    q = np.ldexp(1.0, np.maximum(e, -125) - 8)
    r = np.rint(x64 / q) * q
    return np.where(np.abs(r) >= 2.0 ** 128, np.copysign(np.inf, x64), r)


# ------------------------------------------------------------------------------------------------ P0
def test_e1fp_rn187_true_unit_roundoff_is_2pow_minus_8():
    rng = np.random.default_rng(0)
    his = np.arange(0x10000, dtype=np.uint32)
    lows = np.concatenate([np.array([0, 1, 0x7FFF, 0x8000, 0x8001, 0xFFFF], dtype=np.uint32),
                           rng.integers(0, 0x10000, size=6, dtype=np.uint32)])
    bits = ((his[:, None] << np.uint32(16)) | lows[None, :]).ravel()
    his2 = np.array([0x0000, 0x007F, 0x0080, 0x3F7F, 0x3F80, 0x7F7E, 0x7F7F, 0x8001, 0xBF80, 0xFF7F], dtype=np.uint32)
    bits2 = ((his2[:, None] << np.uint32(16)) | np.arange(0x10000, dtype=np.uint32)[None, :]).ravel()
    x = np.concatenate([bits, bits2]).view(np.float32)
    x = x[np.isfinite(x)]
    got = rn_1_8_7(x).astype(np.float64)
    want = _e1fp_ref_rn7(x.astype(np.float64))
    assert np.array_equal(got, want) and np.array_equal(np.signbit(got), np.signbit(want))
    x64 = x.astype(np.float64)
    nrm = (np.abs(x64) >= 2.0 ** -126) & np.isfinite(got)
    rel = np.abs(got[nrm] - x64[nrm]) / np.abs(x64[nrm])
    # worst case is exactly u/(1+u) with u = 2^-8, attained at 1 + 2^-8 (tie -> even)
    assert rel.max() == _E1FP_U7 / (1 + _E1FP_U7)
    assert _e1fp_rn7(1.0 + 2.0 ** -8) == 1.0
    assert rel.max() > 0.99 * 2.0 ** -8 and rel.max() < 2.0 ** -8 < 2.0 ** -7
    sub = np.abs(x64) < 2.0 ** -126
    assert np.abs(got[sub] - x64[sub]).max() == 2.0 ** -134                    # half the subnormal spacing 2^-133
    # float64 inputs are double rounded (binary64 -> binary32 -> (1,8,7)): not correctly rounded, but still < u
    xd = 1.0 + 2.0 ** -8 + 2.0 ** -30
    assert float(rn_1_8_7(xd)) == 1.0 and float(_e1fp_ref_rn7(xd)) == 1.0 + 2.0 ** -7
    assert _E1FP_U7 / (1 + _E1FP_U7) < abs(1.0 - xd) / xd < _E1FP_U7
    # range: overflow threshold (2 - 2^-8) 2^127, largest finite (2 - 2^-7) 2^127
    thr = np.float32((2 - 2.0 ** -8) * 2.0 ** 127)
    assert np.isinf(rn_1_8_7(thr)) and float(rn_1_8_7(np.nextafter(thr, np.float32(0)))) == (2 - 2.0 ** -7) * 2.0 ** 127
    assert float(np.float32(1e-30) * np.float32(1e-30)) == 0.0 and _e1fp_rn7(1e-30) > 0   # 1e-30 in range, its square is not


def test_e1fp_sr187_exactly_unbiased_on_binary32_inputs():
    # (i) algebra, exhaustively: #noise words producing a carry out of the low 16 bits equals the low word
    #     (carry iff noise >= 65536 - low), checked for 1024 low words (every 64th + offsets) against all noise words
    noise = np.arange(0x10000, dtype=np.uint32)
    lo_chunk = (np.arange(0, 0x10000, 64, dtype=np.uint32) + np.arange(1024, dtype=np.uint32) % 64).astype(np.uint32)
    lo_chunk[:4] = [0, 1, 0x8000, 0xFFFF]
    carries = ((lo_chunk[:, None] + noise[None, :]) >> np.uint32(16)).sum(axis=1)
    assert np.array_equal(carries, lo_chunk)
    # (ii) value is affine in the low word between consecutive F_7 points, for EVERY high word (incl. exponent carry)
    hi = np.arange(0x10000, dtype=np.uint32)
    hi = hi[((hi & 0x7FFF) < 0x7F7F)]                                           # both neighbours finite
    v0 = (hi << np.uint32(16)).view(np.float32).astype(np.float64)
    v1 = ((hi + np.uint32(1)) << np.uint32(16)).view(np.float32).astype(np.float64)
    for lw in (1, 0x4000, 0x8000, 0xFFFF, 54321):
        x = ((hi << np.uint32(16)) | np.uint32(lw)).view(np.float32).astype(np.float64)
        assert np.array_equal(x, v0 + (v1 - v0) * (lw / 65536.0))
    # (iii) brute-force expectation over all 65536 noise words, exact rationals
    pts = [1.0 + 2.0 ** -9, -(1.0 + 2.0 ** -9), float(np.nextafter(np.float32(2.0), np.float32(0))),
           -float(np.nextafter(np.float32(2.0), np.float32(0))), 0.3, -0.7, 3.3 * 2.0 ** -133, -1e-39, 1e-30, -123456.789,
           float(np.float32(3.38e38))]
    for xv in pts:
        x32 = float(np.float32(xv))
        m1, m2, r = _e1fp_sr_moments(x32)
        assert m1 == Fr(x32), xv
        assert np.max(np.abs(r - x32)) < 2.0 ** -7 * abs(x32) or abs(x32) < 2.0 ** -126    # |sr(x)-x| < 2u|x|
        assert m2 - m1 * m1 <= (Fr(_E1FP_U7) * Fr(x32)) ** 2 or abs(x32) < 2.0 ** -126     # Var <= u^2 x^2
    z = sr_1_8_7(np.array([0.0, -0.0], dtype=np.float32), np.random.default_rng(1))
    assert z[0] == 0 and z[1] == 0 and not np.signbit(z[0]) and np.signbit(z[1])
    # (iv) NOT unbiased above the largest finite (1,8,7) number: +inf with positive probability
    _, _, r = _e1fp_sr_moments(float(np.float32(3.3897e38)))
    assert np.isinf(r).any() and np.isfinite(r).any()
    # (v) float64 inputs: bias is exactly fl32(x) - x
    xd = 1.0 + 2.0 ** -8 + 2.0 ** -30
    m1, _, _ = _e1fp_sr_moments(xd)
    assert m1 - Fr(xd) == Fr(float(np.float32(xd))) - Fr(xd) != 0


# ------------------------------------------------------------------------------------------------ P1
def _e1fp_binom(n, th):
    return [Fr(comb(n, k)) * th ** k * (1 - th) ** (n - k) for k in range(n + 1)]


def _e1fp_bernoulli_estimator(G, th, mode):
    """Bernoulli(th) policy, R = x, S = (x-th)/(th(1-th)), true gradient 1.  Exact E[ghat], E[(ghat-ghat_exact)^2]."""
    pm = _e1fp_binom(G, th)
    bh = [Fr(_e1fp_rn7(np.float32(j) / np.float32(G - 1))) for j in range(G)]
    bx = [Fr(j, G - 1) for j in range(G)]
    S1, S0 = 1 / th, -1 / (1 - th)
    mean = Fr(0)
    mse = Fr(0)
    for k in range(G + 1):
        gx = (k * ((1 - bx[k - 1]) if k else 0) * S1 + (G - k) * ((-bx[k]) if k < G else 0) * S0) / G
        A1 = A0 = var = Fr(0)
        if mode == "rn_base":
            A1 = (1 - bh[k - 1]) if k else Fr(0)
            A0 = -bh[k] if k < G else Fr(0)
        elif mode == "rn_adv":
            A1 = Fr(_e1fp_rn7(1.0 - float(bh[k - 1]))) if k else Fr(0)
            A0 = Fr(_e1fp_rn7(-float(bh[k]))) if k < G else Fr(0)
        else:                                               # sr_adv
            if k:
                a = np.float32(1.0) - np.float32(float(bh[k - 1]))
                assert Fr(float(a)) == 1 - bh[k - 1]         # advantage exact in binary32
                A1, m2, _ = _e1fp_sr_moments(float(a))
                var += k * (m2 - A1 * A1) * S1 * S1
            if k < G:
                A0, m2, _ = _e1fp_sr_moments(-float(bh[k]))
                var += (G - k) * (m2 - A0 * A0) * S0 * S0
            var /= G * G
        g = (k * A1 * S1 + (G - k) * A0 * S0) / G
        mean += pm[k] * g
        mse += pm[k] * ((g - gx) ** 2 + var)
    return mean, mse, bh, bx


def test_e1fp_p1_rounded_loo_baseline_exactly_unbiased_rn_advantage_biased_sr_restores():
    worst_rn_adv = 0.0
    for G in (4, 8, 16):
        for th in (Fr(1, 2), Fr(1, 3), Fr(1, 10), Fr(9, 10)):
            mean, _, bh, _ = _e1fp_bernoulli_estimator(G, th, "rn_base")
            assert mean == 1                                          # EXACTLY unbiased despite RN of b_g
            mean, _, _, _ = _e1fp_bernoulli_estimator(G, th, "rn_adv")
            pj = _e1fp_binom(G - 1, th)
            D = [Fr(_e1fp_rn7(1.0 - float(b))) - (1 - b) for b in bh]
            assert mean - 1 == sum(p * d for p, d in zip(pj, D))       # bias = grad(p) * E[D(b)]
            assert max(abs(d) for d in D) <= Fr(_E1FP_U7) / 2          # |D| <= u/2
            worst_rn_adv = max(worst_rn_adv, abs(float(mean - 1)))
            if G <= 8 or th == Fr(1, 2):
                mean, _, _, _ = _e1fp_bernoulli_estimator(G, th, "sr_adv")
                assert mean == 1                                      # SR of the advantage: exactly unbiased
    assert 0.2 * _E1FP_U7 < worst_rn_adv <= 0.5 * _E1FP_U7             # the RN-advantage bias is real: ~0.22 u
    # worst case over all real baselines: D(b) = RN(1-b)+RN(b)-1 in {0, +-u/2}; attained at b = 2^-9
    bs = np.linspace(0.0, 1.0, 400_001)
    Dv = rn_1_8_7(1.0 - bs).astype(np.float64) + rn_1_8_7(bs).astype(np.float64) - 1.0
    assert np.abs(Dv).max() == _E1FP_U7 / 2
    assert _e1fp_rn7(1.0 - 2.0 ** -9) + _e1fp_rn7(2.0 ** -9) - 1.0 == _E1FP_U7 / 2


def test_e1fp_p1_variance_claim_one_over_G_refuted_for_rn_and_proven_bounds_hold():
    viol = {}
    for G in (4, 8, 16, 64):
        for th in (Fr(1, 2), Fr(9, 10)):
            ES2 = 1 / (th * (1 - th))
            _, mse, bh, bx = _e1fp_bernoulli_estimator(G, th, "rn_base")
            emax = max(abs(a - b) for a, b in zip(bh, bx))             # max |fl(b) - b|  (<= u/(1+u) b)
            assert emax <= Fr(_E1FP_U7)
            assert mse <= emax ** 2 * ES2                               # proven (Minkowski) bound, no 1/G
            viol[(G, str(th))] = float(mse / (emax ** 2 * ES2 / G))     # ratio to the CLAIMED 1/G bound
            if G <= 8:
                _, var_sr, _, _ = _e1fp_bernoulli_estimator(G, th, "sr_adv")
                assert var_sr <= Fr(_E1FP_U7) ** 2 * ES2 / G            # SR: additive variance <= u^2 E|A S|^2 / G
    # explicit counterexamples to "added variance <= (rel.err b)^2 E|S|^2 / G" under deterministic RN:
    assert viol[(8, "1/2")] > 1.04 and viol[(16, "1/2")] > 1.1 and viol[(64, "9/10")] > 3.5


def _e1fp_loo_sms(fmt, R):
    gm1 = fmt.R(np.array(R.shape[1] - 1, dtype=fmt.dt))
    return fmt.div(fmt.sub(fmt.rsum(R)[:, None], R), gm1)


def _e1fp_loo_pfx(fmt, R):
    Tn, G = R.shape
    gm1 = fmt.R(np.array(G - 1, dtype=fmt.dt))
    P = np.zeros((Tn, G + 1), dtype=fmt.dt)
    Q = np.zeros((Tn, G + 2), dtype=fmt.dt)
    for j in range(G):
        P[:, j + 1] = fmt.add(P[:, j], R[:, j])
    for j in range(G - 1, -1, -1):
        Q[:, j] = fmt.add(Q[:, j + 1], R[:, j])
    return fmt.div(fmt.add(P[:, :G], Q[:, 1:G + 1]), gm1)


def _e1fp_tree_outside(fmt, X):
    """inside-outside pass over the adjacent-pair summation tree: out[:, g] = fl-sum of X[:, h], h != g. 3G adds."""
    lv = [fmt.R(X)]
    while lv[-1].shape[1] > 1:
        a = lv[-1]
        n = a.shape[1]
        h = n // 2
        s = fmt.add(a[:, 0:2 * h:2], a[:, 1:2 * h:2])
        lv.append(np.concatenate([s, a[:, 2 * h:]], axis=1) if n % 2 else s)
    out = np.zeros((X.shape[0], 1), dtype=fmt.dt)
    for t in range(len(lv) - 2, -1, -1):
        a = lv[t]
        n = a.shape[1]
        h = n // 2
        new = np.empty_like(a)
        new[:, 0:2 * h:2] = fmt.add(out[:, :h], a[:, 1:2 * h:2])
        new[:, 1:2 * h:2] = fmt.add(out[:, :h], a[:, 0:2 * h:2])
        if n % 2:
            new[:, -1] = out[:, -1]
        out = new
    return out


def _e1fp_loo_tree(fmt, R):
    return fmt.div(_e1fp_tree_outside(fmt, R), fmt.R(np.array(R.shape[1] - 1, dtype=fmt.dt)))


def test_e1fp_p1_sum_minus_self_is_not_a_function_of_the_others_real_rewards():
    import itertools
    f7 = _E1FP_FMTS["f7"]
    G, th = 4, Fr(1, 2)
    r0, r1 = Fr(float(f7.R(0.3))), Fr(float(f7.R(1.0)))
    seqs = np.array(list(itertools.product((0, 1), repeat=G)))
    R = np.where(seqs == 1, np.float32(float(r1)), np.float32(float(r0))).astype(np.float32)
    S = {1: 1 / th, 0: -1 / (1 - th)}
    bias = {}
    for nm, fn in (("sms", _e1fp_loo_sms), ("pfx", _e1fp_loo_pfx), ("tree", _e1fp_loo_tree)):
        B = fn(f7, R)
        mean = Fr(0)
        for s, brow in zip(seqs, B):
            k = int(s.sum())
            mean += th ** k * (1 - th) ** (G - k) * sum(((r1 if x else r0) - Fr(float(b))) * S[int(x)] for x, b in zip(s, brow)) / G
        bias[nm] = mean - (r1 - r0)
    assert bias["pfx"] == 0 and bias["tree"] == 0                      # functions of the other samples only
    assert bias["sms"] != 0 and abs(float(bias["sms"] / (r1 - r0))) > 0.3 * _E1FP_U7      # ~0.31 u relative bias
    # structural check: changing R_g never changes the pfx/tree baseline of sample g (bitwise); it does for sms
    rng = np.random.default_rng(3)
    for name in ("f7", "b32", "b64"):
        fmt = _E1FP_FMTS[name]
        Rr = fmt.R(rng.uniform(0, 1, (200, 8))).astype(fmt.dt)
        R2 = Rr.copy()
        R2[:, 3] = fmt.R(rng.uniform(0, 1, 200))
        assert np.array_equal(_e1fp_loo_pfx(fmt, Rr)[:, 3], _e1fp_loo_pfx(fmt, R2)[:, 3])
        assert np.array_equal(_e1fp_loo_tree(fmt, Rr)[:, 3], _e1fp_loo_tree(fmt, R2)[:, 3])
        assert not np.array_equal(_e1fp_loo_sms(fmt, Rr)[:, 3], _e1fp_loo_sms(fmt, R2)[:, 3])


# ------------------------------------------------------------------------------------------------ P2
def _e1fp_check_loo(fmt, R, tol=1.0 + 1e-12):
    """asserts the three proven bounds on every (trial, g); returns max ratios.
    tol only absorbs the binary64 evaluation of the bound itself (the sum-minus-self bound is attained to 1 - O(u))."""
    Tn, G = R.shape
    D = ceil(log2(G))
    g2, gG, gT = fmt.gamma(2), fmt.gamma(G - 1), fmt.gamma(2 * D - 1)
    gm1_exact = float(fmt.R(np.array(G - 1, dtype=fmt.dt))) == G - 1
    B = {"sms": _e1fp_loo_sms(fmt, R), "pfx": _e1fp_loo_pfx(fmt, R), "tree": _e1fp_loo_tree(fmt, R)}
    mx = {"sms": 0.0, "pfx": 0.0, "tree": 0.0}
    for t in range(Tn):
        fr = [Fr(float(v)) for v in R[t]]
        T = sum(fr)
        for g in range(G):
            bx = (T - fr[g]) / (G - 1)
            e = {m: float(abs(Fr(float(B[m][t, g])) - bx)) for m in B}
            bnd = {"sms": g2 * float(bx) + (1 + g2) * gG * float(T) / (G - 1), "pfx": gG * float(bx),
                   "tree": (gT if gm1_exact else fmt.gamma(2 * D)) * float(bx)}
            for m in B:
                if np.isfinite(bnd[m]) and (gm1_exact or m == "tree"):
                    assert e[m] <= bnd[m] * tol, (fmt.name, G, m, t, g, e[m], bnd[m])
                    if bnd[m] > 0:
                        mx[m] = max(mx[m], e[m] / bnd[m])
    return mx


def test_e1fp_p2_loo_bounds_all_formats_and_G():
    rng = np.random.default_rng(11)
    for name, fmt in _E1FP_FMTS.items():
        for G, Tn in ((4, 40), (8, 30), (16, 20), (64, 6), (1024, 1)):
            for kind in ("uniform", "dominant", "stagnate"):
                if kind == "uniform":
                    R = rng.uniform(0, 1, (Tn, G))
                elif kind == "dominant":
                    R = rng.uniform(0, 1, (Tn, G)) * 1e-4
                    R[np.arange(Tn), rng.integers(0, G, Tn)] = 1.0
                else:
                    R = np.full((Tn, G), fmt.u)
                    R[:, 0] = 1.0
                mx = _e1fp_check_loo(fmt, fmt.R(R).astype(fmt.dt))
                if kind == "stagnate" and G <= 16:
                    assert mx["sms"] > 0.85                              # the sum-minus-self bound is attained
    # binary rewards, G <= 2^p: T and T - R_g are exact integers => all three methods agree bitwise, error <= u b
    for name, fmt in _E1FP_FMTS.items():
        for G in (4, 16, 64, 256):
            R = fmt.R((rng.uniform(size=(20, G)) < 0.3).astype(float)).astype(fmt.dt)
            a, b, c = _e1fp_loo_sms(fmt, R), _e1fp_loo_pfx(fmt, R), _e1fp_loo_tree(fmt, R)
            assert np.array_equal(a, b) and np.array_equal(a, c)
            ex = (R.astype(np.float64).sum(axis=1, keepdims=True) - R) / (G - 1)
            assert np.all(np.abs(a.astype(np.float64) - ex) <= fmt.u * ex)


def test_e1fp_p2_failing_inputs_for_sum_minus_self():
    f7, b32 = _E1FP_FMTS["f7"], _E1FP_FMTS["b32"]
    # (1,8,7): recursive running count saturates at 2^8 = 256 -> binary rewards are NOT exact for G = 1024
    ones = np.ones((1, 1024), dtype=np.float32)
    assert float(f7.rsum(ones)[0]) == 256.0 and float(rn_1_8_7(np.float32(1023))) == 1024.0
    b = _e1fp_loo_sms(f7, ones)[0, 0]
    assert abs(float(b) - 1.0) > 0.7                                      # exact LOO mean is 1, computed ~0.249
    assert abs(float(_e1fp_loo_tree(f7, ones)[0, 0]) - 1.0) <= f7.gamma(20)   # inside-outside stays within gamma_{2D}
    # (1,8,7), G = 64: T stagnates at 1 -> 19.5 % relative error (bound gamma_63 = 32.6 %)
    R = np.full((1, 64), _E1FP_U7, dtype=np.float32)
    R[0, 0] = 1.0
    assert float(f7.rsum(R)[0]) == 1.0
    ex = (1 + 62 * _E1FP_U7) / 63
    assert 0.19 < abs(float(_e1fp_loo_sms(f7, R)[0, 1]) - ex) / ex < f7.gamma(63)
    # binary32: one dominant reward: sum-minus-self returns 0 for a baseline that is 2^-25 (100 % relative error)
    R = np.array([[1.0, 2.0 ** -25, 2.0 ** -25, 2.0 ** -25]], dtype=np.float32)
    assert float(_e1fp_loo_sms(b32, R)[0, 0]) == 0.0
    assert float(_e1fp_loo_pfx(b32, R)[0, 0]) == 2.0 ** -25 == float(_e1fp_loo_tree(b32, R)[0, 0])


@settings(max_examples=150, deadline=None, derandomize=True)
@given(st.lists(st.floats(min_value=0.0, max_value=1.0, allow_nan=False, width=32), min_size=3, max_size=24),
       st.sampled_from(["f7", "b32", "b64"]))
def test_e1fp_p2_loo_bounds_hypothesis(rewards, name):
    fmt = _E1FP_FMTS[name]
    R = fmt.R(np.array([rewards])).astype(fmt.dt)
    R = np.where(np.abs(R) < 2.0 ** -100, fmt.dt(0), R)                  # keep clear of the underflow range
    _e1fp_check_loo(fmt, R)


def _e1fp_wloo(fmt, L, R):
    LR = fmt.mul(L, R)
    N, D = fmt.rsum(LR), fmt.rsum(L)
    sms = fmt.div(fmt.sub(N[:, None], LR), fmt.sub(D[:, None], L))
    tree = fmt.div(_e1fp_tree_outside(fmt, LR), _e1fp_tree_outside(fmt, L))
    return sms, tree, D


def test_e1fp_p2_length_weighted_loo():
    rng = np.random.default_rng(5)
    f7, b32 = _E1FP_FMTS["f7"], _E1FP_FMTS["b32"]
    # failing input, (1,8,7): L = (32768,1,1,1): D = fl(32771) = 32768, D - L_0 = 0 -> 0/0
    L = f7.R(np.array([[32768.0, 1.0, 1.0, 1.0]]))
    R = f7.R(np.array([[0.5, 0.25, 0.75, 1.0]]))
    sms, tree, D = _e1fp_wloo(f7, L, R)
    assert float(D[0]) == 32768.0 and not np.isfinite(sms[0, 0])
    assert abs(float(tree[0, 0]) - 2.0 / 3.0) <= f7.gamma(6) * 2.0 / 3.0
    # failing input, binary32: same lengths -> absolute error > 1e-4 (u32 = 6e-8), amplified by L_g / sum_{h != g} L_h
    L = b32.R(np.array([[32768.0, 1.0, 1.0, 1.0]]))
    R = b32.R(np.array([[0.7, 0.1, 0.2, 0.3]]))
    sms, tree, _ = _e1fp_wloo(b32, L, R)
    ex = float(sum(Fr(float(v)) for v in R[0, 1:]) / 3)
    assert abs(float(sms[0, 0]) - ex) > 1e-4 > 1e3 * b32.u and abs(float(tree[0, 0]) - ex) <= b32.gamma(6) * ex
    # bounds: tree (inside-outside) gamma_{4D-2} relative always; sum-minus-self absolute bound when D, D-L_g exact
    for name, fmt in _E1FP_FMTS.items():
        for G, Tn in ((4, 30), (16, 12), (64, 4), (1024, 1)):
            for one_long in (False, True):
                Lr = np.floor(2.0 ** rng.uniform(0, 3 if one_long else 15, (Tn, G)))
                if one_long:
                    Lr[np.arange(Tn), rng.integers(0, G, Tn)] = 2.0 ** 15
                L = fmt.R(Lr).astype(fmt.dt)
                R = fmt.R(rng.uniform(0, 1, (Tn, G))).astype(fmt.dt)
                sms, tree, D = _e1fp_wloo(fmt, L, R)
                Dp = ceil(log2(G))
                gT, g2, gG1 = fmt.gamma(4 * Dp - 2), fmt.gamma(2), fmt.gamma(G + 1)
                for t in range(Tn):
                    Lf = [Fr(float(v)) for v in L[t]]
                    Rf = [Fr(float(v)) for v in R[t]]
                    Nx, Dx = sum(l * r for l, r in zip(Lf, Rf)), sum(Lf)
                    for g in range(0, G, max(1, G // 16)):
                        ng, dg = Nx - Lf[g] * Rf[g], Dx - Lf[g]
                        bx = ng / dg
                        assert abs(Fr(float(tree[t, g])) - bx) <= gT * float(bx)
                        if Fr(float(D[t])) == Dx and Fr(float(fmt.sub(D[t], L[t, g]))) == dg and np.isfinite(gG1):
                            assert abs(Fr(float(sms[t, g])) - bx) <= g2 * float(bx) + (1 + fmt.u) ** 2 * gG1 * float(Nx / dg)


# ------------------------------------------------------------------------------------------------ P3
def _e1fp_shrink_A(fmt, m, b, c):
    return fmt.add(fmt.mul(fmt.sub(fmt.dt(1), c), m), fmt.mul(c, b))


def _e1fp_shrink_B(fmt, m, b, c):
    return fmt.add(m, fmt.mul(c, fmt.sub(b, m)))


def _e1fp_check_shrink(fmt, m, b, c):
    m, b, c = (fmt.R(np.array(v)).astype(fmt.dt)[()] for v in (m, b, c))
    mf, bf, cf = Fr(float(m)), Fr(float(b)), Fr(float(c))
    s = (1 - cf) * mf + cf * bf
    eA = abs(Fr(float(_e1fp_shrink_A(fmt, m, b, c))) - s)
    eB = abs(Fr(float(_e1fp_shrink_B(fmt, m, b, c))) - s)
    assert eA <= fmt.gamma(3) * float(s)                                               # form A: relative gamma_3
    assert eB <= fmt.u * float(s) + fmt.gamma(2) * (1 + fmt.u) * float(cf * abs(bf - mf))   # form B
    return float(eA), float(eB), float(s)


@settings(max_examples=300, deadline=None, derandomize=True)
@given(st.floats(min_value=2.0 ** -20, max_value=1.0, width=32), st.floats(min_value=2.0 ** -20, max_value=1.0, width=32),
       st.floats(min_value=0.0, max_value=1.0, width=32), st.sampled_from(["f7", "b32", "b64"]))
def test_e1fp_p3_shrinkage_bounds_hypothesis(m, b, c, name):
    _e1fp_check_shrink(_E1FP_FMTS[name], m, b, c)


def test_e1fp_p3_shrinkage_which_form():
    rng = np.random.default_rng(9)
    f7 = _E1FP_FMTS["f7"]
    # typical regime b ~ m: form B has the smaller worst-case and mean error
    eA, eB = [], []
    for _ in range(1500):
        m = rng.uniform(0.05, 0.9)
        a, b, s = _e1fp_check_shrink(f7, m, m * (1 + rng.uniform(-0.1, 0.1)), rng.uniform(0, 1))
        eA.append(a / s)
        eB.append(b / s)
    assert max(eB) <= 1.1 * f7.u < max(eA) and np.mean(eB) < np.mean(eA)
    # adversarial regime b << m, c = 1: form B loses all relative accuracy, form A is exact
    m, b, c = 1.0, float(f7.R(1.2e-3)), 1.0
    a, bb, s = _e1fp_check_shrink(f7, m, b, c)
    assert a == 0.0 and bb / s > 0.5
    # exactness properties: B reproduces m when b == m (any c); A reproduces the endpoints c in {0, 1}
    mm = f7.R(rng.uniform(0, 1, 2000))
    cc = f7.R(rng.uniform(0, 1, 2000))
    bb2 = f7.R(rng.uniform(0, 1, 2000))
    assert np.array_equal(_e1fp_shrink_B(f7, mm, mm, cc), mm) and not np.array_equal(_e1fp_shrink_A(f7, mm, mm, cc), mm)
    assert np.array_equal(_e1fp_shrink_A(f7, mm, bb2, np.float32(1)), bb2)
    assert np.array_equal(_e1fp_shrink_A(f7, mm, bb2, np.float32(0)), mm)
    assert not np.array_equal(_e1fp_shrink_B(f7, mm, bb2, np.float32(1)), bb2)
    # neither form is guaranteed to stay inside [min(m,b), max(m,b)]: tie example for B
    b0, m0 = np.float32(0.75 + 2.0 ** -8), np.float32(1.5 * 2.0 ** -8)
    assert float(_e1fp_shrink_B(f7, m0, b0, np.float32(1))) == float(b0) + 2.0 ** -8 > float(b0)


# ====================================================================================================
# PART [e1impl]  (merged from scratch/coord-3/wave3/impl-e1e2/test_impl_e1.py)
# ====================================================================================================
"""Gate-4 tests for impl/e1_unbiased_baselines_shrinkage_tilt.py (THM-E1), importing the module directly.

(1) binary64 vs naive loop oracles (< 1e-11), (2) EXACT unbiasedness by exact enumeration of all G-tuples of
tabular softmax sequence models (helpers copied from verify/test_thm_e1_*), in binary64 AND under (1,8,7) rounding,
(3) (1,8,7) parity with stated bounds, (4) ragged / degenerate inputs.  Target < 5 s.
"""
import itertools
import math
import pathlib
import sys

import numpy as np
import pytest

for _p in pathlib.Path(__file__).resolve().parents:
    if (_p / "impl" / "e1_unbiased_baselines_shrinkage_tilt.py").exists():
        sys.path.insert(0, str(_p / "impl"))
        break
import e1_unbiased_baselines_shrinkage_tilt as e1  # noqa: E402

U7, U32 = 2.0 ** -8, 2.0 ** -24


def gam(n, u=U7):
    return n * u / (1 - n * u)


# ----------------------------------------------------------------- copied from verify (E1 Part A harness)
class Tab:
    """Tabular softmax sequence model: tokens 0..n_tok-1 and STOP (= n_tok); ends at STOP or after L_max actions."""

    def __init__(self, n_tok, L_max, seed=0, scale=1.0, logits=None):
        self.n_tok, self.L_max, self.nA, self.STOP = n_tok, L_max, n_tok + 1, n_tok
        self.hist = [h for k in range(L_max) for h in itertools.product(range(n_tok), repeat=k)]
        self.hidx = {h: i for i, h in enumerate(self.hist)}
        self.nH = len(self.hist)
        self.d = self.nH * self.nA
        lg = scale * np.random.default_rng(seed).standard_normal((self.nH, self.nA)) if logits is None else logits
        self.logits = np.asarray(lg, float)
        P = np.exp(self.logits - self.logits.max(1, keepdims=True))
        self.P = P / P.sum(1, keepdims=True)
        trajs = []
        for k in range(L_max):
            for h in itertools.product(range(n_tok), repeat=k):
                trajs.append([(self.hidx[h[:t]], h[t]) for t in range(k)] + [(self.hidx[h], self.STOP)])
        for h in itertools.product(range(n_tok), repeat=L_max):
            trajs.append([(self.hidx[h[:t]], h[t]) for t in range(L_max)])
        self.trajs, self.n = trajs, len(trajs)
        self.prob, self.L = np.ones(self.n), np.array([len(s) for s in trajs])
        self.sstep = np.zeros((self.n, L_max, self.d))
        for i, steps in enumerate(trajs):
            for t, (hi, a) in enumerate(steps):
                self.prob[i] *= self.P[hi, a]
                self.sstep[i, t, hi * self.nA:(hi + 1) * self.nA] -= self.P[hi]
                self.sstep[i, t, hi * self.nA + a] += 1.0
        self.S = self.sstep.sum(1)
        self.S2 = (self.S ** 2).sum(1)


def tuples(n, G):
    return np.indices((n,) * G).reshape(G, -1)


def moments(m, R, G, b, per_step=False, norm=None):
    """Exact E[ghat], ghat = (1/G) sum_g sum_t (R_g - b_{g,t}) s_{g,t} / norm_g; b: (G, M) or (G, M, L_max)."""
    idx = tuples(m.n, G)
    W = np.prod([m.prob[idx[g]] for g in range(G)], axis=0)
    gh = np.zeros((idx.shape[1], m.d))
    for g in range(G):
        if per_step:
            coef = (R[idx[g]][:, None] - b[g]) * (np.arange(m.L_max)[None, :] < m.L[idx[g]][:, None])
            gh += np.einsum('it,itd->id', coef, m.sstep[idx[g]])
        else:
            coef = (R[idx[g]] - b[g]) / (1.0 if norm is None else norm[g])
            gh += coef[:, None] * m.S[idx[g]]
    return W @ gh / G, W, idx


def flat(m, x, G):
    """All G-tuples as one CSR batch: returns flat data (tuple-major) and offsets."""
    idx = tuples(m.n, G)
    M = idx.shape[1]
    return x[idx.T].ravel(), np.arange(0, M * G + 1, G), M


def mom_A(p, f=1.0):
    e1_, e0 = 1.5 * (1 - p) ** 2, 0.5 + 1.5 * p * p + f
    ES2 = p * e1_ + (1 - p) * e0
    return dict(p=p, ES2=ES2, bstar=p * e1_ / ES2, sig2=p * (1 - p), mu2=1.5 * p * p * (1 - p) ** 2,
                Vstar=p * (1 - p) * e0 * e1_ / ES2 - 1.5 * p * p * (1 - p) ** 2)


def agg_fixed_c(G, moms, c):
    """verify `_e1_agg_fixed_c`: sum_q G TrCov for b = (1-c) mhat_{-q} + c LOO (exact)."""
    B, tot = len(moms), 0.0
    for q, mo in enumerate(moms):
        oth = [moms[r] for r in range(B) if r != q]
        mq, vm = np.mean([o['p'] for o in oth]), sum(o['sig2'] for o in oth) / ((B - 1) ** 2 * G)
        tot += (mo['Vstar'] + mo['ES2'] * (((1 - c) * mq + c * mo['p'] - mo['bstar']) ** 2 + (1 - c) ** 2 * vm
                                           + c * c * mo['sig2'] / (G - 1)) + c * c * mo['mu2'] / (G - 1))
    return tot


_GEN = Tab(2, 3, seed=1, scale=0.8)
_RARB = np.random.default_rng(7).random(_GEN.n)


def naive_loo(x, off):
    out = np.zeros(len(x))
    for q in range(len(off) - 1):
        xq = x[off[q]:off[q + 1]]
        for j in range(len(xq)):
            out[off[q] + j] = math.fsum(np.delete(xq, j))
    return out


# ----------------------------------------------------------------- (1) binary64 oracles + edge cases
def test_loo_family_vs_naive_ragged():
    rng = np.random.default_rng(0)
    off = np.r_[0, np.cumsum([3, 0, 1, 2, 4, 5, 16, 1023, 7])]
    R, L = rng.random(off[-1]), rng.integers(1, 40, off[-1]).astype(float)
    L[off[7]:off[7] + 3] = 0.0                                         # zero weights inside a group
    n = np.repeat(np.diff(off), np.diff(off))
    ref = naive_loo(R, off)
    assert np.abs(e1.loo_sum(R, off) - ref).max() < 1e-11
    b = e1.loo_mean(R, off, fill=-7.0)
    assert np.abs(np.where(n > 1, b - ref / np.maximum(n - 1, 1), b + 7.0)).max() < 1e-11
    lw = e1.weighted_loo(R, L, off, fill=-7.0)
    num, den = naive_loo(L * R, off), naive_loo(L, off)
    assert np.abs(np.where(den > 0, lw - num / np.where(den > 0, den, 1), lw + 7.0)).max() < 1e-11
    # at-risk baseline vs a direct loop
    bar = e1.at_risk_baseline(R, L.astype(int), off)
    for g in list(range(off[7])) + list(range(off[7], off[7] + 6)) + list(range(off[8], off[9])):
        q = np.searchsorted(off, g, side="right") - 1
        oth = [h for h in range(off[q], off[q + 1]) if h != g]
        for t in range(1, bar.shape[1] + 1):
            al = [h for h in oth if L[h] >= t]
            ref_t = np.mean(R[al]) if al else (np.mean(R[oth]) if oth else 0.0)
            assert abs(bar[g, t - 1] - ref_t) < 1e-11
    # guard: direct loop for G <= 3 is bitwise the tree; auto picks sms only where exact (integer data)
    X = rng.random((5, 3))
    assert np.array_equal(e1._direct(X, e1._RD["b64"]), e1._tree(X, e1._RD["b64"]))
    Ri = rng.integers(0, 2, off[-1]).astype(float)
    assert np.array_equal(e1.loo_sum(Ri, off), e1.loo_sum(Ri, off, method="tree"))
    assert e1.loo_flops(3, "direct") < e1.loo_flops(3, "tree") and e1.loo_flops(4, "tree") < e1.loo_flops(4, "direct")


def test_score_energy_equals_score_norm_and_is_cancellation_free():
    m = _GEN
    lg = np.zeros((m.n, m.L_max, m.nA))
    tok = np.zeros((m.n, m.L_max), int)
    for i, steps in enumerate(m.trajs):
        for t, (hi, a) in enumerate(steps):
            lg[i, t], tok[i, t] = m.logits[hi], a
    assert np.abs(e1.score_energy(lg, tok, m.L) - m.S2).max() < 1e-12
    z = np.array([[[0.0, -30.0, -31.0]]])                             # near-deterministic step, token 0 taken
    p = np.exp(z[0, 0] - np.logaddexp.reduce(z[0, 0]))
    ref = (p[1] + p[2]) ** 2 + p[1] ** 2 + p[2] ** 2                   # ~ 2e-26: naive 1 - 2p + |p|^2 gives 0
    assert abs(e1.score_energy(z, [[0]], [1])[0] / ref - 1) < 1e-13


def test_crossfit_rules_vs_naive_and_context_independence():
    rng = np.random.default_rng(3)
    B, G = 6, 5
    off = np.arange(0, B * G + 1, G)
    R, W = rng.random(B * G), rng.random(B * G) + 0.5
    Rq, Wq = R.reshape(B, G), W.reshape(B, G)
    mz, cz = e1.crossfit_coeffs(R, off, "zeng")
    mp_, cp = e1.crossfit_coeffs(R, off, "pooled_ew", W)
    mc, cc = e1.crossfit_coeffs(R, off, 0.3)
    for q in range(B):
        o = [r for r in range(B) if r != q]
        mu = Rq[o].mean(1)                                             # verify `_e1_zeng_verbatim_rule`
        v = (((Rq[o] - mu[:, None]) ** 2).sum(1) / (G * (G - 1))).mean()
        s = ((mu - mu.mean()) ** 2).mean()
        lam = (B - 1) / B * v / (v + s)
        assert abs(mz[q] - mu.mean()) < 1e-12 and abs(cz[q] - (1 - lam)) < 1e-12
        assert abs(mp_[q] - (Wq[o] * Rq[o]).sum() / Wq[o].sum()) < 1e-12 and cp[q] == 0
        assert abs(mc[q] - Rq[o].mean()) < 1e-12 and cc[q] == 0.3
    R2 = R.copy()
    R2[2 * G:3 * G] = rng.random(G) * 1e6                              # change context 2 only (any magnitude)
    for rule in ("zeng", "pooled_ew", 0.3):
        a, b = e1.crossfit_coeffs(R, off, rule, W), e1.crossfit_coeffs(R2, off, rule, W)
        assert a[0][2] == b[0][2] and a[1][2] == b[1][2]               # bitwise: context 2 never read
    md, cd = e1.crossfit_coeffs(R, off, W=W)                           # default rule: plain LOO, bit for bit
    assert np.all(cd == 1.0) and np.array_equal(e1.shrink(e1.loo_mean(R, off), md, cd, off), e1.loo_mean(R, off))
    m1, c1 = e1.crossfit_coeffs(R[:G], off[:2], "zeng")                # B = 1: falls back to plain LOO
    assert m1[0] == 0 and c1[0] == 1
    b = e1.shrink(e1.loo_mean(R, off), mz, cz, off)
    ref = (1 - np.repeat(cz, G)) * np.repeat(mz, G) + np.repeat(cz, G) * e1.loo_mean(R, off)
    assert np.abs(b - ref).max() < 1e-15 and np.abs(e1.shrink(e1.loo_mean(R, off), mz, cz, off, "B") - ref).max() < 1e-15


def test_dominance_criterion_and_zeng_oracle():
    d = e1.dominance(4, *zip(*[(mo['p'], mo['bstar'], mo['ES2'], mo['sig2'], mo['mu2'])
                                for mo in [mom_A(0.5), mom_A(0.5)]]))
    assert abs(d["N1"] - 0.25) < 1e-15 and abs(d["Q"] - 0.390625) < 1e-15 and abs(1 - d["lam_grad"] - 0.36) < 1e-15
    for G, ps in [(4, (0.3, 0.5, 0.7)), (8, (0.6, 0.95)), (16, (0.5, 0.9)), (4, (0.05, 0.5, 0.95))]:
        moms = [mom_A(p) for p in ps]
        d = e1.dominance(G, *zip(*[(mo['p'], mo['bstar'], mo['ES2'], mo['sig2'], mo['mu2']) for mo in moms]))
        r1 = agg_fixed_c(G, moms, 1.0)
        for c in np.linspace(-0.5, 1.5, 21):
            rc = agg_fixed_c(G, moms, c)
            assert abs(rc - r1 - (1 - c) * ((1 - c) * d["Q"] - 2 * d["N1"])) < 1e-12
            if abs(rc - r1) > 1e-12:
                assert bool(d["beats_loo"](c)) == (rc < r1)
        v2, s2 = np.mean([mo['sig2'] for mo in moms]) / (G - 1), np.var(ps, ddof=1)
        assert abs(d["lam_zeng"] - (len(ps) - 1) / len(ps) * v2 / (s2 + v2)) < 1e-15
    moms = [mom_A(p) for p in (0.5, 0.99)]                             # N1 < 0: every c in [0, 1) loses (Thm 3.4)
    d = e1.dominance(4, *zip(*[(mo['p'], mo['bstar'], mo['ES2'], mo['sig2'], mo['mu2']) for mo in moms]))
    assert d["N1"] < 0 and not np.any(d["beats_loo"](np.linspace(0, 0.99, 50)))


def e5_ews_reference(R, W, n_min=31, z=1.645, r_out=4.0):
    """E5 v2 reference, copied from scratch/coord-3/wave3/e5/test_e5_shrinkage.py (_e5_stats_from_samples, _e5_rule,
    _e5_exclusive, _e5_ews_baseline; 11 stats incl. ng), (B, G) batch: per-sample baseline b, lam (B, G), t.
    r_out = None is v1.  The exclusive sums are total-minus-self here (a binary64 reference, not the method)."""
    B, G = R.shape
    loo = (R.sum(1, keepdims=True) - R) / (G - 1)
    d = W * (R - loo)
    al, be = d.sum(1), (d * loo).sum(1)
    st = np.stack([np.ones(B), W.sum(1), (W * R).sum(1), (W * loo).sum(1), (W * loo * loo).sum(1),
                   al, be, al * al, al * be, be * be, np.full(B, G)])
    E = st.sum(1, keepdims=True) - st
    cnt, s0, s1, s2, s3, al, be, al2, ab, be2, ng = E
    active = (cnt >= n_min) & (s0 > 0)
    t = np.where(s0 > 0, s1 / np.where(s0 > 0, s0, 1.0), 0.0)
    N, Q = t * al - be, t * t * s0 - 2 * t * s2 + s3
    n = np.maximum(cnt, 2.0)
    var = np.maximum(t * t * al2 - 2 * t * ab + be2 - N * N / n, 0.0) / (n - 1)
    ok = active & (Q > 0) & (cnt >= 2) & (N > z * np.sqrt(n * var))
    lam = np.broadcast_to(np.where(ok, np.clip(N / np.where(Q > 0, Q, 1.0), 0.0, 1.0), 0.0)[:, None], R.shape)
    if r_out is not None:
        wloo, wbar = (W.sum(1, keepdims=True) - W) / (G - 1), np.where(ng > 0, s0 / np.where(ng > 0, ng, 1), 0.0)
        lam = np.where(wloo > r_out * wbar[:, None], 0.0, lam)
    return loo + lam * (t[:, None] - loo), lam, t


def ews_batch(rng, B, G, binary=True, outliers=0):
    p = rng.beta(0.5, 0.5, B)[:, None]
    R = (rng.random((B, G)) < p).astype(float) if binary else rng.random((B, G))
    W = (1.0 + 2.0 * (R < 0.5)) * rng.gamma(4.0, 1.0, (B, G))     # failures carry more score energy
    W[:outliers] *= 64.0                                               # rare long, high-energy contexts
    return R, W, np.arange(0, B * G + 1, G)


def test_ews_v2_matches_e5_reference():
    """v2 through the e1 wrappers (split=None, c_near=None; v2.2 / v2.1 are tested in test_impl_e5_v2.py)."""
    rng = np.random.default_rng(11)
    seen_out = False
    for B, G, binary, outl in [(80, 8, True, 0), (80, 8, False, 0), (200, 4, True, 0), (3, 8, False, 0),
                               (32, 16, True, 0), (31, 8, True, 0), (64, 8, True, 2), (128, 8, False, 2)]:
        R, W, off = ews_batch(rng, B, G, binary, outl)
        for r_out in (4.0, None):                                      # v2 and v1
            b = e1.ews_baseline(R.ravel(), W.ravel(), off, r_out=r_out, split=None, c_near=None)
            t, lam = e1.ews_coeffs(R.ravel(), W.ravel(), off, r_out=r_out, split=None, c_near=None)
            bref, lref, tref = e5_ews_reference(R, W, r_out=r_out)
            assert np.abs(b - bref.ravel()).max() < 1e-11 and np.abs(lam - lref.ravel()).max() < 1e-11
            assert (lam.max() > 0) == (B >= 32)                        # active iff >= 31 other contexts
        if outl:                                                       # v2 fallback zeroes the outlier contexts only
            t, lam = e1.ews_coeffs(R.ravel(), W.ravel(), off, split=None, c_near=None)
            v1 = e5_ews_reference(R, W, r_out=None)[1]
            assert np.all(lam.reshape(B, G)[:outl] == 0) and np.any(v1[:outl] > 0) and lam[outl * G:].min() > 0
            seen_out = True
        if B < 32:                                                     # lam = 0 reproduces LOO bit for bit (E5 §8)
            assert np.array_equal(e1.ews_baseline(R.ravel(), W.ravel(), off, split=None, c_near=None), e1.loo_mean(R.ravel(), off))
    assert seen_out
    rng2 = np.random.default_rng(100)                                  # near-deterministic contexts: the CI guard
    R = (rng2.random((80, 32)) < np.where(np.arange(80) % 2 == 0, 0.03, 0.97)[:, None]).astype(float)
    W, off = rng2.gamma(4.0, 1.0, (80, 32)), np.arange(0, 80 * 32 + 1, 32)
    lam_ref, lam_raw = e5_ews_reference(R, W)[1], e5_ews_reference(R, W, z=-1e300)[1]
    assert np.all((lam_ref == 0) & (lam_raw > 0))                      # ... binds although N > 0
    assert np.all(e1.ews_coeffs(R.ravel(), W.ravel(), off, split=None, c_near=None)[1] == 0.0)
    # G_q = 1 and empty contexts never enter the sums and get plain LOO / fill (E5 v2)
    R, W, off = ews_batch(rng, 80, 8)
    sizes = [8] * 80 + [1, 0, 1, 1]
    Rx, Wx, offx = np.r_[R.ravel(), rng.random(3)], np.r_[W.ravel(), rng.random(3) + 1], np.r_[0, np.cumsum(sizes)]
    t0, l0 = e1.ews_coeffs(R.ravel(), W.ravel(), off, split=None, c_near=None)
    tx, lx = e1.ews_coeffs(Rx, Wx, offx, split=None, c_near=None)
    assert np.abs(tx[:80] - t0).max() < 1e-12 and np.abs(lx[:640] - l0).max() < 1e-12 and np.all(lx[640:] == 0)
    assert np.all(e1.ews_baseline(Rx, Wx, offx, split=None, c_near=None)[640:] == 0.0)          # fill
    # bitwise: context q's target and sample g's coefficient never read sample g (nor context q for t)
    R2, W2 = R.ravel().copy(), W.ravel().copy()
    R2[5 * 8 + 3], W2[5 * 8 + 3] = 0.123, 1e4                          # sample 3 of context 5
    (ta, la), (tb, lb) = e1.ews_coeffs(R.ravel(), W.ravel(), off, split=None, c_near=None), e1.ews_coeffs(R2, W2, off, split=None, c_near=None)
    assert ta[5] == tb[5] and la[5 * 8 + 3] == lb[5 * 8 + 3]


# ----------------------------------------------------------------- (2) exact unbiasedness, incl. under rounding
@pytest.mark.parametrize("G", [2, 3, 4])
def test_exact_unbiasedness_all_baselines_all_formats(G):
    m, R = _GEN, _RARB
    Rf, off, M = flat(m, R, G)
    Lf = flat(m, m.L.astype(float), G)[0]
    Wf = flat(m, m.S2, G)[0]
    for fmt in ("b64", "b32", "f7", "e7"):
        Rs = e1.fmt_ops(fmt)[0](R)
        mus = (m.prob * Rs) @ m.S
        for b in (e1.loo_mean(Rf, off, fmt=fmt), e1.weighted_loo(Rf, Lf, off, fmt=fmt),
                  e1.weighted_loo(Rf, Wf, off, fmt=fmt)):
            assert np.abs(moments(m, Rs, G, b.reshape(M, G).T)[0] - mus).max() < 1e-12
        bar = e1.at_risk_baseline(Rf, Lf.astype(int), off, fmt=fmt).reshape(M, G, -1).transpose(1, 0, 2)
        assert np.abs(moments(m, Rs, G, bar, per_step=True)[0] - mus).max() < 1e-12
    if G == 4:                                                         # sum-minus-self in (1,8,7): biased (B §2)
        Rs = e1.fmt_ops("f7")[0](R)
        b = e1.loo_mean(Rf, off, fmt="f7", method="sms")
        assert np.abs(moments(m, Rs, G, b.reshape(M, G).T)[0] - (m.prob * Rs) @ m.S).max() > 1e-6


def test_crossfit_shrinkage_exactly_unbiased_by_enumeration():
    B, G = 3, 2
    ms = [Tab(1, 2, seed=s, scale=0.9) for s in (1, 2, 3)]
    Rs = [np.random.default_rng(10 + q).random(ms[q].n) for q in range(B)]
    n = ms[0].n
    idx = tuples(n, B * G)
    W = np.ones(idx.shape[1])
    for q in range(B):
        for g in range(G):
            W *= ms[q].prob[idx[q * G + g]]
    off = np.arange(0, B * G + 1, G)
    for rule in ("ews", "zeng", "pooled_ew", 0.4, "loo"):
        est = [np.zeros((idx.shape[1], ms[q].d)) for q in range(B)]
        for k in range(idx.shape[1]):
            Rf = np.array([Rs[q][idx[q * G + g, k]] for q in range(B) for g in range(G)])
            Wf = np.array([ms[q].S2[idx[q * G + g, k]] for q in range(B) for g in range(G)])
            if rule == "ews":                                          # active at B = 3, no CI guard, tight outlier
                b = e1.ews_baseline(Rf, Wf, off, fmt="f7", n_min=2, z=None, r_out=1.0)
            else:
                b = e1.shrink(e1.loo_mean(Rf, off, fmt="f7"), *e1.crossfit_coeffs(Rf, off, rule, Wf), off, fmt="f7")
            for q in range(B):
                for g in range(G):
                    est[q][k] += (Rf[q * G + g] - b[q * G + g]) * ms[q].S[idx[q * G + g, k]] / G
        for q in range(B):
            assert np.abs(W @ est[q] - (ms[q].prob * Rs[q]) @ ms[q].S).max() < 1e-12


def test_normaliser_tilt_free_vs_biased():
    m, R, G = _GEN, _RARB, 3
    mu = (m.prob * R) @ m.S
    Rf, off, M = flat(m, R, G)
    Lf = flat(m, m.L.astype(float), G)[0]
    b = e1.loo_mean(Rf, off).reshape(M, G).T
    D = e1.length_normaliser(Lf, off).reshape(M, G).T
    Eg, W, _ = moments(m, R, G, b, norm=D)
    assert np.abs(Eg - (W @ (1 / D[0])) * mu).max() < 1e-12            # Thm 4(b): direction kept
    for mode in ("inclusive", "per_sample"):
        with pytest.raises(ValueError):
            e1.length_normaliser(Lf, off, mode)
        Db = e1.length_normaliser(Lf, off, mode, biased=True).reshape(M, G).T
        Eb = moments(m, R, G, b, norm=Db)[0]
        assert Eb @ mu / np.linalg.norm(Eb) / np.linalg.norm(mu) < 0.9999   # tilted direction


# ----------------------------------------------------------------- (3) (1,8,7) parity with stated bounds
@pytest.mark.parametrize("G", [4, 16, 64, 1023, 1024])
def test_f7_parity_inside_outside_bounds(G):
    rng = np.random.default_rng(G)
    B = max(1, 4096 // G)
    off = np.arange(0, B * G + 1, G)
    R = e1.fmt_ops("f7")[0](rng.random(B * G) ** 3)
    L = e1.fmt_ops("f7")[0](rng.integers(1, 2 ** 15, B * G))
    D = math.ceil(math.log2(G))
    ref, rel = e1.loo_mean(R, off), lambda a, r: np.abs(a - r) / np.abs(r)
    assert rel(e1.loo_mean(R, off, fmt="f7"), ref).max() <= gam(2 * D)            # tree 2D-1, fl(G-1) +1
    assert np.linalg.norm(e1.loo_mean(R, off, fmt="f7") - ref) <= gam(2 * D) * np.linalg.norm(ref)
    e7b = U7 * (1 + gam(2 * D, U32)) + gam(2 * D, U32)
    assert rel(e1.loo_mean(R, off, fmt="e7"), ref).max() <= e7b
    assert rel(e1.weighted_loo(R, L, off, fmt="f7"), e1.weighted_loo(R, L, off)).max() <= gam(4 * D - 2)
    m_, c_ = rng.random(B), rng.random(B)
    s = e1.shrink(ref, m_, c_, off)
    sA = e1.shrink(ref, m_, c_, off, "A", "f7")
    m7, c7 = (e1.fmt_ops("f7")[0](np.repeat(x, G)) for x in (m_, c_))
    s7 = (1 - c7) * m7 + c7 * e1.fmt_ops("f7")[0](ref)
    assert np.all(np.abs(sA - s7) <= gam(3) * s7)
    sB = e1.shrink(ref, m_, c_, off, "B", "f7")
    assert np.all(np.abs(sB - s7) <= U7 * s7 + gam(2) * (1 + U7) * c7 * np.abs(e1.fmt_ops("f7")[0](ref) - m7))
    assert np.abs(s - s7).max() < 0.05


def test_f7_sum_minus_self_failing_input_and_degenerate_groups():
    off = np.array([0, 1024])
    ones = np.ones(1024)
    assert abs(e1.loo_mean(ones, off, fmt="f7", method="sms")[0] - 1) > 0.7       # 256 saturation (B §2)
    assert np.all(np.abs(e1.loo_mean(ones, off, fmt="f7") - 1) <= gam(20))
    assert np.all(e1.loo_mean(ones, off) == 1.0)
    off = np.array([0, 0, 1, 1, 4, 5])                                 # empty, G = 1, empty, G = 3, G = 1
    r = np.full(5, 0.3)
    b = e1.loo_mean(r, off, fill=0.5)
    assert b[0] == 0.5 and b[4] == 0.5 and np.all(np.abs(b[1:4] - 0.3) < 1e-16)
    assert np.all(e1.at_risk_baseline(r, np.ones(5, int), off, fill=0.5)[:, 0] == b)   # lengths 1
    assert e1.weighted_loo(r, np.zeros(5), off, fill=9.0).tolist() == [9.0] * 5     # all weights zero
    assert np.all(e1.length_normaliser(np.full(5, 4.0), off) == np.array([1.0, 4, 4, 4, 1]))
    assert e1.loo_mean(np.zeros(0), np.array([0, 0])).shape == (0,)
