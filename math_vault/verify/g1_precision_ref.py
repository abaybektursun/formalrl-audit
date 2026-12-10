"""
Reference implementation for the G1 precision-budget theorem (coord-4, claim T5).

Model.  Chain h_i = f_i(h_{i-1}; W_i), i = 1..N, loss L(h_N).  The forward sweep is exact
(binary64).  Reverse mode at stage i uses a STORED copy  s_i = h_{i-1} + d_i  of the stage input
(d_i = storage rounding error; 0 for 'R' = recompute):

    lam_N = dL/dh_N (exact),
    g_i   = lam_i (x) a_i(s_i)          (weight gradient, an outer product for all kinds here)
    lam_{i-1} = J_i(s_i)^T lam_i        (VJP evaluated at the stored copy)

The gradient vector is  g = (g_1, ..., g_N, lam_0)  (or the tied sum G = sum_i g_i and lam_0).

Kinds
  'tanh_res' : f(h) = h + W tanh(h) (+ b)       a(h) = tanh(h)
  'tanh_mlp' : f(h) = W tanh(h)                 a(h) = tanh(h)
  'quad'     : f(h) = W h + gamma (U h)*(V h)   a(h) = h   (U, V frozen; backward is AFFINE in the
               stored activation -> g~ is multi-affine in (d_1..d_N); gamma = 0 is the linear layer)

Main entry points
  build_chain, forward, backward, grad_diff_sq
  first_order(chain, deltas)        -> sum_i A_i d_i          (tangent-linear of the adjoint sweep)
  colsq(chain)                      -> |A_i e_k|^2 for every stage i and element k
  eps2(chain, assign)               -> per-stage first-order variance  sum_k |A_i e_k|^2 Var(d_ik)
  bias2(chain, assign)              -> leading (second-order) bias of E[g~] - g under SR
  mc(chain, assign, M, seed)        -> Monte-Carlo E|g~ - g|^2 vs sum_i eps_i^2 (vectorised)
  rn_error(chain, assign)           -> deterministic RN error, coherent/incoherent predictions
  coherent_rn_conv_example(...)     -> the cautionary counterexample (kills/KILL-G1-P1-...)
  kappa_sweep(...)

Pure numpy, no side effects on import; everything here runs in well under a second per call at
(N, n) = (12, 64), M = 2000.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field

import numpy as np

try:
    from . import g_storage_formats as sf  # type: ignore
except Exception:  # pragma: no cover
    _here = os.path.dirname(os.path.abspath(__file__))
    if _here not in sys.path:
        sys.path.insert(0, _here)
    import g_storage_formats as sf  # type: ignore


# --------------------------------------------------------------------------------------------
# chain container
# --------------------------------------------------------------------------------------------
@dataclass
class Chain:
    kind: str
    W: list                      # N arrays (n, n); the same object repeated when tied
    h0: np.ndarray
    loss: str = "quad"           # 'quad': L = 0.5 |h_N - y|^2 ; 'lin': L = y . h_N
    y: np.ndarray | None = None
    U: list | None = None
    V: list | None = None
    gamma: float = 0.0
    b: list | None = None        # optional frozen additive bias per stage
    tied: bool = False
    include_input: bool = True   # count lam_0 (input cotangent) as part of the gradient vector
    include_params: bool = True  # count the weight gradients g_1..g_N (or the tied sum)
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def N(self) -> int:
        return len(self.W)

    @property
    def n(self) -> int:
        return self.h0.shape[0]


def _haar(n, rng):
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    return q * np.sign(np.diag(r))


def matrix_with_cond(n, kappa, rng, rms_sv=1.0, graded=False, norm="frob"):
    """n x n matrix with singular values geometric in [smax/kappa, smax] (2-norm condition number
    exactly kappa).  norm='frob': rms singular value = rms_sv (||W||_F^2 = rms_sv^2 n);
    norm='geo': geometric-mean singular value = rms_sv (sigma in rms_sv*[kappa^-1/2, kappa^1/2]);
    norm='max': sigma_max = rms_sv.  Haar singular vectors; graded=True uses W = diag(s) Q
    (row scaling: element magnitudes of W h span a range kappa)."""
    s = np.geomspace(1.0, 1.0 / kappa, n) if kappa > 1 else np.ones(n)
    if norm == "frob":
        s = s * rms_sv * np.sqrt(n / np.sum(s * s))
    elif norm == "geo":
        s = s * rms_sv * np.sqrt(kappa)
    elif norm == "max":
        s = s * rms_sv
    else:
        raise ValueError(norm)
    if graded:
        return s[:, None] * _haar(n, rng)
    return (_haar(n, rng) * s) @ _haar(n, rng).T


def build_chain(N=12, n=64, kind="tanh_res", seed=0, gain=1.0, kappa=None, tied=False,
                loss="quad", gamma=0.25, h0_scale=1.0, inverse_pairs=False, graded=False,
                include_input=True, include_params=True, norm="frob") -> Chain:
    """Random test chain.  kappa=None: W_i Gaussian with std gain/sqrt(n).  Otherwise W_i has
    2-norm condition number exactly kappa (see matrix_with_cond).  inverse_pairs: W_{2m} =
    W_{2m-1}^{-1} (adversarial: each stage ill-conditioned, product benign)."""
    rng = np.random.default_rng(seed)

    def one():
        if kappa is None:
            return rng.standard_normal((n, n)) * (gain / np.sqrt(n))
        return matrix_with_cond(n, kappa, rng, rms_sv=gain, graded=graded, norm=norm)

    if tied:
        w = one()
        W = [w] * N
    else:
        W = []
        for i in range(N):
            if inverse_pairs and i % 2 == 1:
                W.append(np.linalg.inv(W[-1]))
            else:
                W.append(one())
    U = V = None
    if kind == "quad":
        if tied:
            u, v = _haar(n, rng), _haar(n, rng)
            U, V = [u] * N, [v] * N
        else:
            U = [_haar(n, rng) for _ in range(N)]
            V = [_haar(n, rng) for _ in range(N)]
    h0 = rng.standard_normal(n) * h0_scale
    y = rng.standard_normal(n)
    return Chain(kind=kind, W=W, h0=h0, loss=loss, y=y, U=U, V=V,
                 gamma=(gamma if kind == "quad" else 0.0), tied=tied, include_input=include_input,
                 include_params=include_params)


# --------------------------------------------------------------------------------------------
# stage maps (all accept leading batch axes on h / lam)
# --------------------------------------------------------------------------------------------
def _step(c: Chain, i: int, h):
    W = c.W[i - 1]
    if c.kind == "tanh_res":
        inc = np.tanh(h) @ W.T
        if c.b is not None:
            inc = inc + c.b[i - 1]       # added to the increment first: a fixed point stays exact
        return h + inc
    elif c.kind == "tanh_mlp":
        out = np.tanh(h) @ W.T
    elif c.kind == "quad":
        out = h @ W.T
        if c.gamma != 0.0:
            out = out + c.gamma * (h @ c.U[i - 1].T) * (h @ c.V[i - 1].T)
    else:
        raise ValueError(c.kind)
    if c.b is not None:
        out = out + c.b[i - 1]
    return out


def _feat(c: Chain, i: int, h):
    """a_i(h): the weight gradient of stage i is the outer product lam_i (x) a_i(stored)."""
    return h if c.kind == "quad" else np.tanh(h)


def _vjp(c: Chain, i: int, h, lam):
    """J_i(h)^T lam, with J_i evaluated at (stored) h."""
    W = c.W[i - 1]
    if c.kind == "tanh_res":
        t = np.tanh(h)
        return lam + (1.0 - t * t) * (lam @ W)
    if c.kind == "tanh_mlp":
        t = np.tanh(h)
        return (1.0 - t * t) * (lam @ W)
    out = lam @ W
    if c.gamma != 0.0:
        U, V = c.U[i - 1], c.V[i - 1]
        out = out + c.gamma * (((h @ V.T) * lam) @ U + ((h @ U.T) * lam) @ V)
    return out


def _dfeat(c: Chain, i: int, h, dh):
    """Derivative of a_i at h in direction dh."""
    if c.kind == "quad":
        return dh + 0.0 * h
    t = np.tanh(h)
    return (1.0 - t * t) * dh


def _dvjp(c: Chain, i: int, h, lam, dh):
    """H_i(lam) dh = d/dh [ J_i(h)^T lam ] . dh   (lam-weighted Hessian of f_i, symmetric)."""
    W = c.W[i - 1]
    if c.kind in ("tanh_res", "tanh_mlp"):
        t = np.tanh(h)
        return (-2.0 * t * (1.0 - t * t)) * (lam @ W) * dh
    if c.gamma == 0.0:
        return 0.0 * dh
    U, V = c.U[i - 1], c.V[i - 1]
    return c.gamma * (((dh @ V.T) * lam) @ U + ((dh @ U.T) * lam) @ V)


def _d2feat_diag(c: Chain, i: int, h):
    """Elementwise second derivative of a_i (phi'' for tanh kinds, 0 for quad)."""
    if c.kind == "quad":
        return np.zeros_like(h)
    t = np.tanh(h)
    return -2.0 * t * (1.0 - t * t)


def _d2vjp_diag(c: Chain, i: int, h, lam):
    """Vector with entries d^2/dh_k^2 [J_i(h)^T lam]_k  (phi''' (W^T lam) for tanh kinds; the
    second derivative of the VJP w.r.t. a single h_k only touches component k).  0 for quad."""
    if c.kind == "quad":
        return np.zeros_like(h)
    t = np.tanh(h)
    s = 1.0 - t * t
    return (-2.0 * s * (1.0 - 3.0 * t * t)) * (lam @ c.W[i - 1])


# --------------------------------------------------------------------------------------------
# forward / backward
# --------------------------------------------------------------------------------------------
def forward(c: Chain):
    """[h_0, ..., h_N] in binary64 (cached)."""
    if "hs" not in c._cache:
        hs = [c.h0]
        for i in range(1, c.N + 1):
            hs.append(_step(c, i, hs[-1]))
        c._cache["hs"] = hs
    return c._cache["hs"]


def loss_grad(c: Chain, hN):
    return (hN - c.y) if c.loss == "quad" else np.array(c.y, dtype=np.float64)


def backward(c: Chain, stored=None):
    """Reverse sweep.  stored[i-1] is the copy of h_{i-1} used by stage i (None: exact).
    Returns dict(gW=[g_1..g_N] or the tied sum, lam0, lam=[lam_0..lam_N], a=[a_1..a_N])."""
    hs = forward(c)
    if stored is None:
        stored = hs[:-1]
    lam = loss_grad(c, hs[-1])
    lams = [None] * (c.N + 1)
    feats = [None] * (c.N + 1)
    gW = [None] * c.N
    lams[c.N] = lam
    for i in range(c.N, 0, -1):
        a = _feat(c, i, stored[i - 1])
        feats[i] = a
        gW[i - 1] = np.multiply.outer(lam, a)
        lam = _vjp(c, i, stored[i - 1], lam)
        lams[i - 1] = lam
    if c.tied:
        gW = sum(gW)
    return dict(gW=gW, lam0=lam, lam=lams, a=feats)


def exact_backward(c: Chain):
    if "bw" not in c._cache:
        c._cache["bw"] = backward(c, None)
    return c._cache["bw"]


def grad_diff(c: Chain, ga, gb):
    """Structured difference ga - gb of two gradient dicts (gW list or tied array, lam0)."""
    if c.tied:
        return dict(gW=ga["gW"] - gb["gW"], lam0=ga["lam0"] - gb["lam0"])
    return dict(gW=[x - y for x, y in zip(ga["gW"], gb["gW"])], lam0=ga["lam0"] - gb["lam0"])


def grad_sq(c: Chain, g) -> float:
    """Squared 2-norm of a gradient(-difference) dict over all counted components."""
    s = 0.0
    if c.include_params:
        s = float(np.sum(g["gW"] ** 2)) if c.tied else float(sum(np.sum(x * x) for x in g["gW"]))
    if c.include_input:
        s += float(np.sum(g["lam0"] ** 2))
    return s


def grad_dot(c: Chain, ga, gb) -> float:
    s = 0.0
    if c.include_params:
        s = float(np.sum(ga["gW"] * gb["gW"])) if c.tied else \
            float(sum(np.sum(x * y) for x, y in zip(ga["gW"], gb["gW"])))
    if c.include_input:
        s += float(np.sum(ga["lam0"] * gb["lam0"]))
    return s


# --------------------------------------------------------------------------------------------
# first-order operator A_i, its column norms, eps_i^2, second-order bias
# --------------------------------------------------------------------------------------------
def _linear_sweep(c: Chain, seed_da, seed_dlam):
    """Tangent-linear of the adjoint sweep.  seed_da[i-1]: perturbation of a_i; seed_dlam[i-1]:
    perturbation injected into lam_{i-1} at stage i.  Returns the induced gradient perturbation."""
    hs = forward(c)
    ex = exact_backward(c)
    v = np.zeros(c.n)
    dG = [None] * c.N
    for i in range(c.N, 0, -1):
        dG[i - 1] = np.multiply.outer(ex["lam"][i], seed_da[i - 1]) + np.multiply.outer(v, ex["a"][i])
        v = _vjp(c, i, hs[i - 1], v) + seed_dlam[i - 1]
    if c.tied:
        dG = sum(dG)
    return dict(gW=dG, lam0=v)


def first_order(c: Chain, deltas):
    """sum_i A_i d_i for deltas = [d_1..d_N] (d_i perturbs the copy of h_{i-1} used by stage i)."""
    hs = forward(c)
    ex = exact_backward(c)
    da = [_dfeat(c, i, hs[i - 1], deltas[i - 1]) for i in range(1, c.N + 1)]
    dl = [_dvjp(c, i, hs[i - 1], ex["lam"][i], deltas[i - 1]) for i in range(1, c.N + 1)]
    return _linear_sweep(c, da, dl)


def colsq(c: Chain):
    """List over stages i of arrays q_i[k] = |A_i e_k|^2 (squared norm of the gradient change per
    unit perturbation of element k of stage i's stored input).  Cached.
    Untied:  q_i[k] = |lam_i|^2 |a_i'(e_k)|^2 + sum_{j<i} |Phi_{j,i-1}^T H_i e_k|^2 |a_j|^2
                      + [include_input] |Phi_{0,i-1}^T H_i e_k|^2 ."""
    if "colsq" in c._cache:
        return c._cache["colsq"]
    hs = forward(c)
    ex = exact_backward(c)
    lam, a = ex["lam"], ex["a"]
    n = c.n
    eye = np.eye(n)
    out = []
    for i in range(1, c.N + 1):
        da = _dfeat(c, i, hs[i - 1], eye)                 # row k: a_i'(e_k)
        Vm = _dvjp(c, i, hs[i - 1], lam[i], eye)          # row k: H_i e_k
        pw = 1.0 if c.include_params else 0.0
        if not c.tied:
            q = pw * float(lam[i] @ lam[i]) * np.sum(da * da, axis=1)
            for j in range(i - 1, 0, -1):
                q = q + pw * np.sum(Vm * Vm, axis=1) * float(a[j] @ a[j])
                Vm = _vjp(c, j, hs[j - 1], Vm)
        else:
            G = lam[i][None, :, None] * da[:, None, :]
            for j in range(i - 1, 0, -1):
                G = G + Vm[:, :, None] * a[j][None, None, :]
                Vm = _vjp(c, j, hs[j - 1], Vm)
            q = pw * np.sum(G * G, axis=(1, 2))
        if c.include_input:
            q = q + np.sum(Vm * Vm, axis=1)
        out.append(q)
    c._cache["colsq"] = out
    return out


def eps2(c: Chain, assign, model: str = "exact"):
    """Per-stage first-order error variances eps_i^2 = sum_k |A_i e_k|^2 Var(d_ik) under SR.
    model 'exact'   : Var = h_k^2 p_k (1 - p_k)        (exact conditional variance)
          'gap'     : Var = h_k^2 / 6                   (p uniform)
          'rel'     : Var = c_SR(fmt) x_k^2             (Benford significand, msre closed form)
          'frob'    : c_SR(fmt) |A_i|_F^2 mean(x^2)     (no column/magnitude correlation)
          'rn_gap'  : Var = h_k^2 / 12                  (RN with p treated as uniform)"""
    hs = forward(c)
    q = colsq(c)
    out = np.zeros(c.N)
    for i in range(1, c.N + 1):
        ch = assign[i - 1]
        if ch == "R":
            continue
        x = hs[i - 1]
        if model == "exact":
            var = sf.store_variance(x, ch)
        elif model == "gap":
            var = sf.store_gap(x, ch) ** 2 / 6.0
        elif model == "rn_gap":
            var = sf.store_gap(x, ch) ** 2 / 12.0
        elif model in ("rel", "frob"):
            cst = _csr(sf.FORMAT_OF[ch].t)
            var = cst * x * x
            if model == "frob":
                var = np.full_like(x, cst * np.mean(x * x))
        else:
            raise ValueError(model)
        out[i - 1] = float(np.sum(q[i - 1] * var))
    return out


_CSR_CACHE: dict = {}


def _csr(t: int) -> float:
    if t not in _CSR_CACHE:
        _CSR_CACHE[t] = sf.msre_closed_form(t, "benford", "sr")
    return _CSR_CACHE[t]


def bias2(c: Chain, assign):
    """Leading (second-order) bias of E[g~] - g under SR:
    sum_i sum_k (Var(d_ik)/2) d^2 g~ / d d_ik^2, propagated upstream.  Exactly 0 for 'quad'."""
    hs = forward(c)
    ex = exact_backward(c)
    da, dl = [], []
    for i in range(1, c.N + 1):
        var = sf.store_variance(hs[i - 1], assign[i - 1])
        da.append(0.5 * var * _d2feat_diag(c, i, hs[i - 1]))
        dl.append(0.5 * var * _d2vjp_diag(c, i, hs[i - 1], ex["lam"][i]))
    return _linear_sweep(c, da, dl)


def skew_correction(c: Chain, assign):
    """Leading (third-order) correction to the first-order variance law, per stage:
        tau_i = sum_k mu3_ik < A_i e_k , B_ik >,   B_ik = d^2 g~ / d d_ik^2,
    mu3_ik = E[d_ik^3] = sign(x) h^3 p (1-p) (1-2p).  Then
        E|g~ - g|^2 = sum_i eps_i^2 + sum_i tau_i + O(gap^4).
    |sum tau| / sum eps^2 is a computable a-posteriori indicator of how accurate the additive
    first-order law is.  Exactly 0 for 'quad' (multi-affine) chains."""
    hs = forward(c)
    ex = exact_backward(c)
    lam, a = ex["lam"], ex["a"]
    n = c.n
    eye = np.eye(n)
    out = np.zeros(c.N)
    pw = 1.0 if c.include_params else 0.0
    for i in range(1, c.N + 1):
        ch = assign[i - 1]
        if ch == "R":
            continue
        h = hs[i - 1]
        mu3 = sf.store_third_moment(h, ch)
        da = _dfeat(c, i, h, eye)
        Vm = _dvjp(c, i, h, lam[i], eye)
        d2a = np.diag(_d2feat_diag(c, i, h))
        V2 = np.diag(_d2vjp_diag(c, i, h, lam[i]))
        if not c.tied:
            ip = pw * float(lam[i] @ lam[i]) * np.sum(da * d2a, axis=1)
            for j in range(i - 1, 0, -1):
                ip = ip + pw * np.sum(Vm * V2, axis=1) * float(a[j] @ a[j])
                Vm = _vjp(c, j, hs[j - 1], Vm)
                V2 = _vjp(c, j, hs[j - 1], V2)
        else:
            G = lam[i][None, :, None] * da[:, None, :]
            G2 = lam[i][None, :, None] * d2a[:, None, :]
            for j in range(i - 1, 0, -1):
                G = G + Vm[:, :, None] * a[j][None, None, :]
                G2 = G2 + V2[:, :, None] * a[j][None, None, :]
                Vm = _vjp(c, j, hs[j - 1], Vm)
                V2 = _vjp(c, j, hs[j - 1], V2)
            ip = pw * np.sum(G * G2, axis=(1, 2))
        if c.include_input:
            ip = ip + np.sum(Vm * V2, axis=1)
        out[i - 1] = float(np.sum(mu3 * ip))
    return out


# --------------------------------------------------------------------------------------------
# stored copies
# --------------------------------------------------------------------------------------------
def stored_copies(c: Chain, assign, mode="sr", rng=None, batch=None, exact187=False):
    """List [s_1..s_N] of stored stage inputs under the assignment (string/list over 'R','Q','X')."""
    hs = forward(c)
    return [sf.store(hs[i - 1], assign[i - 1], mode=mode, rng=rng, batch=batch, exact187=exact187)
            for i in range(1, c.N + 1)]


def perturbed_gradient(c: Chain, deltas):
    """Gradient computed with stored copies h_{i-1} + d_i (arbitrary user perturbations)."""
    hs = forward(c)
    return backward(c, [hs[i - 1] + deltas[i - 1] for i in range(1, c.N + 1)])


# --------------------------------------------------------------------------------------------
# Monte-Carlo driver (vectorised over draws)
# --------------------------------------------------------------------------------------------
def mc(c: Chain, assign, M=2000, seed=0, chunk=500, exact187=False, want_bias=True):
    """Monte-Carlo estimate of E|g~ - g|^2 under independent SR draws per stage and element.
    Returns dict with:
      pred_stage, pred      : eps_i^2 (exact conditional variances) and their sum
      mse, mse_se           : mean of q_m = |g~_m - g|^2 over M draws and its standard error
      ratio, ratio_se       : mse / pred  and  mse_se / pred
      bias_sq               : |mean_m (g~_m - g)|^2 - mse/M  (noise-debiased squared bias)
      bias_pred_sq          : |bias2|^2  (analytic leading second-order bias)
      bias_cos              : cosine between the MC mean error and the analytic bias
      grad_sq               : |g|^2
    """
    hs = forward(c)
    ex = exact_backward(c)
    lam, a = ex["lam"], ex["a"]
    N, n = c.N, c.n
    rng = np.random.default_rng(seed)
    pred_stage = eps2(c, assign, "exact")
    qs = []
    mean_gW = np.zeros((n, n)) if c.tied else [np.zeros((n, n)) for _ in range(N)]
    mean_l0 = np.zeros(n)
    done = 0
    while done < M:
        m = min(chunk, M - done)
        lam_t = np.broadcast_to(lam[N], (m, n))
        sq = np.zeros(m)
        dG = np.zeros((m, n, n)) if c.tied else None
        for i in range(N, 0, -1):
            ch = assign[i - 1]
            st = sf.store(hs[i - 1], ch, mode="sr", rng=rng, batch=m, exact187=exact187)
            a_t = _feat(c, i, st)
            da = a_t - a[i]
            dl = lam_t - lam[i]
            if c.tied:
                dG += dl[:, :, None] * a_t[:, None, :] + lam[i][None, :, None] * da[:, None, :]
            else:
                # |dl a_t^T + lam_i da^T|_F^2, expanded (no cancellation)
                sq += (np.sum(dl * dl, 1) * np.sum(a_t * a_t, 1)
                       + float(lam[i] @ lam[i]) * np.sum(da * da, 1)
                       + 2.0 * (dl @ lam[i]) * np.sum(a_t * da, 1))
                if want_bias:
                    mean_gW[i - 1] += dl.T @ a_t + np.multiply.outer(lam[i], da.sum(0))
            lam_t = _vjp(c, i, st, lam_t)
        dl0 = lam_t - lam[0]
        if c.tied:
            sq += np.sum(dG * dG, axis=(1, 2))
            mean_gW += dG.sum(0)
        if not c.include_params:
            sq[:] = 0.0
        if c.include_input:
            sq += np.sum(dl0 * dl0, 1)
        mean_l0 += dl0.sum(0)
        qs.append(sq)
        done += m
    q = np.concatenate(qs)
    mse = float(q.mean())
    mse_se = float(q.std(ddof=1) / np.sqrt(M))
    pred = float(pred_stage.sum())
    res = dict(M=M, pred_stage=pred_stage, pred=pred, mse=mse, mse_se=mse_se,
               ratio=mse / pred if pred > 0 else float("nan"),
               ratio_se=mse_se / pred if pred > 0 else float("nan"),
               q_cv=float(q.std(ddof=1) / q.mean()) if mse > 0 else 0.0,
               grad_sq=grad_sq(c, ex))
    if want_bias:
        if c.tied:
            mean = dict(gW=mean_gW / M, lam0=mean_l0 / M)
        else:
            mean = dict(gW=[x / M for x in mean_gW], lam0=mean_l0 / M)
        b = bias2(c, assign)
        msq = grad_sq(c, mean)
        bsq = grad_sq(c, b)
        res.update(bias_sq=msq - mse / M, bias_pred_sq=bsq,
                   bias_cos=(grad_dot(c, mean, b) / np.sqrt(msq * bsq)) if (msq > 0 and bsq > 0) else float("nan"),
                   bias_noise_floor_sq=mse / M)
    return res


def mc_paired(c: Chain, assign, M=2000, seed=0, chunk=200, exact187=False):
    """Paired Monte-Carlo.  For every draw compute, with the SAME rounding errors d,
        D = g~ - g   (actual error),   F = sum_i A_i d_i   (first-order part),   R = D - F.
    Returns
      pred                 : sum_i eps_i^2 (analytic)
      lin_ratio, lin_se    : mean|F|^2 / pred  -- tests the additive-variance identity itself
                             (cross terms between stages/elements vanish; no linearisation error)
      nl_excess, nl_se     : mean(|D|^2 - |F|^2) / mean|F|^2  -- relative error of the first-order
                             law caused by the nonlinear remainder (paired => low noise)
      rem_rel              : mean|R|^2 / mean|F|^2
      cross_rel            : 2 mean<R, F> / mean|F|^2          (nl_excess = rem_rel + cross_rel)
      ratio, ratio_se      : mean|D|^2 / pred"""
    hs = forward(c)
    ex = exact_backward(c)
    lam, a = ex["lam"], ex["a"]
    N, n = c.N, c.n
    rng = np.random.default_rng(seed)
    pred = float(eps2(c, assign, "exact").sum())
    F2, D2, R2 = [], [], []
    done = 0
    while done < M:
        m = min(chunk, M - done)
        lam_t = np.broadcast_to(lam[N], (m, n))
        v = np.zeros((m, n))
        f2 = np.zeros(m)
        d2 = np.zeros(m)
        r2 = np.zeros(m)
        Dt = np.zeros((m, n, n)) if c.tied else None
        Ft = np.zeros((m, n, n)) if c.tied else None
        for i in range(N, 0, -1):
            st = sf.store(hs[i - 1], assign[i - 1], mode="sr", rng=rng, batch=m, exact187=exact187)
            d = st - hs[i - 1]
            a_t = _feat(c, i, st)
            da = a_t - a[i]
            da1 = _dfeat(c, i, hs[i - 1], d)
            dl = lam_t - lam[i]
            if c.include_params:
                Di = dl[:, :, None] * a_t[:, None, :] + lam[i][None, :, None] * da[:, None, :]
                Fi = v[:, :, None] * a[i][None, None, :] + lam[i][None, :, None] * da1[:, None, :]
                if c.tied:
                    Dt += Di
                    Ft += Fi
                else:
                    f2 += np.sum(Fi * Fi, axis=(1, 2))
                    d2 += np.sum(Di * Di, axis=(1, 2))
                    r2 += np.sum((Di - Fi) ** 2, axis=(1, 2))
            lam_t = _vjp(c, i, st, lam_t)
            v = _vjp(c, i, hs[i - 1], v) + _dvjp(c, i, hs[i - 1], lam[i], d)
        if c.tied and c.include_params:
            f2 += np.sum(Ft * Ft, axis=(1, 2))
            d2 += np.sum(Dt * Dt, axis=(1, 2))
            r2 += np.sum((Dt - Ft) ** 2, axis=(1, 2))
        if c.include_input:
            dl0 = lam_t - lam[0]
            f2 += np.sum(v * v, 1)
            d2 += np.sum(dl0 * dl0, 1)
            r2 += np.sum((dl0 - v) ** 2, 1)
        F2.append(f2)
        D2.append(d2)
        R2.append(r2)
        done += m
    F2, D2, R2 = np.concatenate(F2), np.concatenate(D2), np.concatenate(R2)
    mf = float(F2.mean())
    x = D2 - F2
    sq = np.sqrt(M)
    gsq = grad_sq(c, ex)
    nan = float("nan")
    if not (pred > 0.0 and mf > 0.0 and np.isfinite(pred)):
        return dict(M=M, pred=pred, lin_ratio=nan, lin_se=nan, nl_excess=nan, nl_se=nan,
                    rem_rel=nan, cross_rel=nan, ratio=nan, ratio_se=nan, grad_sq=gsq, rel_err=nan,
                    mse=float(D2.mean()))
    return dict(M=M, pred=pred,
                lin_ratio=mf / pred, lin_se=float(F2.std(ddof=1) / sq / pred),
                nl_excess=float(x.mean() / mf), nl_se=float(x.std(ddof=1) / sq / mf),
                rem_rel=float(R2.mean() / mf), cross_rel=float((x.mean() - R2.mean()) / mf),
                ratio=float(D2.mean() / pred), ratio_se=float(D2.std(ddof=1) / sq / pred),
                grad_sq=gsq, rel_err=float(np.sqrt(pred / gsq)) if gsq > 0 else nan,
                mse=float(D2.mean()))


def theta(c: Chain, assign):
    """Validity parameter of the first-order law for the tanh kinds:
        theta = max over stored stages i and elements k of  gap_ik * |phi''(h_k) / phi'(h_k)|
              = max 2 |tanh(h_k)| gap_ik          (<= 2^(1-t) |h|_inf in the normal range)
    i.e. the worst-case relative change of the local slope phi' caused by one grid gap.
    Also returns the largest stored |h|.  ('quad': returns gamma * max gap as a crude analogue.)"""
    hs = forward(c)
    th, hmax = 0.0, 0.0
    for i in range(1, c.N + 1):
        if assign[i - 1] == "R":
            continue
        g = sf.store_gap(hs[i - 1], assign[i - 1])
        if c.kind == "quad":
            th = max(th, float(c.gamma * np.max(g)))
        else:
            th = max(th, float(np.max(2.0 * np.abs(np.tanh(hs[i - 1])) * g)))
        hmax = max(hmax, float(np.max(np.abs(hs[i - 1]))))
    return th, hmax


# --------------------------------------------------------------------------------------------
# deterministic round-to-nearest storage
# --------------------------------------------------------------------------------------------
def rn_error(c: Chain, assign, exact187=False):
    """Actual |g~ - g|^2 with RN storage, next to the predictions:
      actual_sq         : |g~ - g|^2
      first_order_sq    : |sum_i A_i d_i|^2 with the actual RN errors d_i
      sr_pred_sq        : sum_i eps_i^2 with SR variances (what the additive budget assumes)
      rn_random_sq      : sum_i sum_k |A_i e_k|^2 h_k^2 / 12   ("RN errors are uniform noise" model)
      incoherent_sq     : sum_i |A_i d_i|^2   (stage errors added in quadrature)
      coherent_sq       : (sum_i |A_i d_i|)^2 (triangle-inequality worst case)"""
    hs = forward(c)
    ex = exact_backward(c)
    st = stored_copies(c, assign, mode="rn", exact187=exact187)
    gt = backward(c, st)
    diff = grad_diff(c, gt, ex)
    deltas = [st[i] - hs[i] for i in range(c.N)]
    fo = first_order(c, deltas)
    per = []
    zero = [np.zeros(c.n)] * c.N
    for i in range(c.N):
        if assign[i] == "R":
            per.append(0.0)
            continue
        d = list(zero)
        d[i] = deltas[i]
        per.append(np.sqrt(grad_sq(c, first_order(c, d))))
    per = np.array(per)
    return dict(actual_sq=grad_sq(c, diff), first_order_sq=grad_sq(c, fo),
                sr_pred_sq=float(eps2(c, assign, "exact").sum()),
                rn_random_sq=float(eps2(c, assign, "rn_gap").sum()),
                incoherent_sq=float(np.sum(per ** 2)), coherent_sq=float(np.sum(per) ** 2),
                grad_sq=grad_sq(c, ex))


# --------------------------------------------------------------------------------------------
# cautionary counterexample: coherent RN errors (shared conv kernel at a steady state)
# --------------------------------------------------------------------------------------------
def coherent_rn_conv_example(N=12, n=64, c0=1.0 + 2.0 ** -8, choice="X", M=4000, seed=0):
    """Periodic 1-D convolution chain h_i = w_{-1} S^{-1} h + w_0 h + w_{+1} S h with the kernel
    w = (1/4, 1/2, 1/4) shared by all N stages, started at the steady state h_0 = c0 * 1,
    loss L = mean(h_N).  The stage backward is linear in the stored activation:
        lam_{i-1} = W^T lam_i  (independent of the stored copy),   dL/dw_t = sum_i lam_i . S^t s_i
    so g~ - g = sum_i A_i d_i EXACTLY, with (A_i d)_t = (1/n) sum_k d_k for every tap t.
    Returns the exact RN error, the SR prediction sqrt(sum eps_i^2), and an SR Monte-Carlo check."""
    h = np.full(n, c0)
    w = np.array([0.25, 0.5, 0.25])
    shifts = (-1, 0, 1)

    def step(x):
        return sum(wt * np.roll(x, s, axis=-1) for wt, s in zip(w, shifts))

    hs = [h]
    for _ in range(N):
        hs.append(step(hs[-1]))
    assert all(np.array_equal(x, h) for x in hs), "steady state must be exact"
    lam = np.full(n, 1.0 / n)                      # W^T lam = lam (doubly stochastic), all stages

    def grad(stored):                              # stored: list of N arrays (..., n)
        return sum(np.stack([np.sum(lam * np.roll(s, sh, axis=-1), axis=-1) for sh in shifts], -1)
                   for s in stored)

    g = grad(hs[:-1])
    g_rn = grad([sf.store(x, choice, "rn") for x in hs[:-1]])
    err_rn = float(np.linalg.norm(g_rn - g))
    var = sf.store_variance(h, choice)             # per element, same for every stage
    eps2_stage = 3.0 * float(np.sum(lam ** 2 * var))   # 3 taps
    sr_pred = float(np.sqrt(N * eps2_stage))
    d = float(sf.store(h, choice, "rn")[0] - c0)
    res = dict(N=N, n=n, c0=c0, choice=choice, rn_delta=d, sr_sigma=float(np.sqrt(var[0])),
               err_rn=err_rn, sr_pred=sr_pred, factor=err_rn / sr_pred,
               factor_formula=float(np.sqrt(N * n) * abs(d) / np.sqrt(var[0])),
               err_rn_formula=float(np.sqrt(3.0) * N * abs(d)),
               grad_norm=float(np.linalg.norm(g)))
    if M > 0:
        rng = np.random.default_rng(seed)
        g_sr = grad([sf.store(x, choice, "sr", rng, batch=M) for x in hs[:-1]])
        q = np.sum((g_sr - g) ** 2, axis=-1)
        res.update(sr_mc_rms=float(np.sqrt(q.mean())), sr_mc_ratio=float(q.mean() / sr_pred ** 2),
                   sr_mc_ratio_se=float(q.std(ddof=1) / np.sqrt(M) / sr_pred ** 2))
    return res


def fixed_point_chain(N=12, n=64, seed=0, step=None, kind="tanh_res") -> Chain:
    """Weight-tied residual chain h_i = h_{i-1} + W tanh(h_{i-1}) + b sitting exactly at a fixed
    point h* (b := -W tanh(h*)), with W = step * G, G Gaussian/sqrt(n), step default 1/N
    (an explicit-Euler discretisation of an ODE at equilibrium).  Every stage stores the SAME
    activation, so RN storage errors are identical across stages."""
    rng = np.random.default_rng(seed)
    step = (1.0 / N) if step is None else step
    w = rng.standard_normal((n, n)) * (step / np.sqrt(n))
    hstar = rng.standard_normal(n)
    b = -(np.tanh(hstar) @ w.T)
    c = Chain(kind=kind, W=[w] * N, h0=hstar, loss="lin", y=rng.standard_normal(n),
              b=[b] * N, tied=True)
    hs = forward(c)
    assert all(np.array_equal(x, hstar) for x in hs), "not an exact fixed point"
    return c


# --------------------------------------------------------------------------------------------
# sweeps
# --------------------------------------------------------------------------------------------
def scale_test(c: Chain, assign, seed=0, scales=None):
    """Remainder |g~(s d) - g - s A d| for d = one SR draw of the storage errors, s in scales.
    Returns (scales, remainder norms, first-order norms at s=1, fitted log-log slope)."""
    scales = np.array([2.0 ** -k for k in range(0, 9)]) if scales is None else np.asarray(scales)
    hs = forward(c)
    ex = exact_backward(c)
    rng = np.random.default_rng(seed)
    st = stored_copies(c, assign, "sr", rng)
    deltas = [st[i] - hs[i] for i in range(c.N)]
    fo = first_order(c, deltas)
    fo_norm = np.sqrt(grad_sq(c, fo))
    rem = []
    for s in scales:
        gt = perturbed_gradient(c, [s * d for d in deltas])
        diff = grad_diff(c, gt, ex)
        if c.tied:
            r = dict(gW=diff["gW"] - s * fo["gW"], lam0=diff["lam0"] - s * fo["lam0"])
        else:
            r = dict(gW=[x - s * y for x, y in zip(diff["gW"], fo["gW"])], lam0=diff["lam0"] - s * fo["lam0"])
        rem.append(np.sqrt(grad_sq(c, r)))
    rem = np.array(rem)
    ok = rem > 1e-13 * fo_norm
    slope = float(np.polyfit(np.log(scales[ok]), np.log(rem[ok]), 1)[0]) if ok.sum() >= 3 else float("nan")
    return scales, rem, fo_norm, slope


def kappa_sweep(kappas=(1.0, 1e2, 1e4, 1e6, 1e8), kind="tanh_mlp", N=12, n=32, assign=None,
                M=2000, seed=0, **kw):
    """mc() over chains whose W_i have condition number kappa.  Returns list of dict rows."""
    rows = []
    for kappa in kappas:
        c = build_chain(N=N, n=n, kind=kind, seed=seed, kappa=kappa, **kw)
        asg = assign if assign is not None else "Q" * N
        r = mc(c, asg, M=M, seed=seed + 1)
        hs = forward(c)
        condJ = []
        for i in range(1, N + 1):
            J = np.stack([_vjp(c, i, hs[i - 1], e) for e in np.eye(n)], axis=0)  # rows = J^T e_k
            condJ.append(np.linalg.cond(J))
        r.update(kappa=kappa, condJ_median=float(np.median(condJ)), condJ_max=float(np.max(condJ)),
                 rel_err=float(np.sqrt(r["pred"] / r["grad_sq"])))
        rows.append(r)
    return rows


# --------------------------------------------------------------------------------------------
# closed-form column norms for the tanh kinds (statement B1 of the notes) and a fast self-check
# --------------------------------------------------------------------------------------------
def colsq_tanh_closed_form(c: Chain):
    """|A_i e_k|^2 = |lam_i|^2 phi'(h_k)^2 + c_ik^2 (S_{i-1})_kk  for untied tanh chains, with
    c_i = phi''(h_{i-1}) * (W_i^T lam_i),  S_0 = I (if lam_0 is counted, else 0),
    S_j = J_j S_{j-1} J_j^T + |phi(h_{j-1})|^2 I.   O(N n^3); cross-check of colsq()."""
    assert c.kind in ("tanh_res", "tanh_mlp") and not c.tied and c.include_params
    hs = forward(c)
    ex = exact_backward(c)
    n = c.n
    S = np.eye(n) if c.include_input else np.zeros((n, n))
    out = []
    for i in range(1, c.N + 1):
        h = hs[i - 1]
        t = np.tanh(h)
        d1 = 1.0 - t * t
        ci = (-2.0 * t * d1) * (ex["lam"][i] @ c.W[i - 1])
        out.append(float(ex["lam"][i] @ ex["lam"][i]) * d1 * d1 + ci * ci * np.diag(S))
        J = c.W[i - 1] * d1[None, :]
        if c.kind == "tanh_res":
            J = J + np.eye(n)
        S = J @ S @ J.T + float(t @ t) * np.eye(n)
    return out


def selfcheck(M=2000, seed=0, verbose=False):
    """Fast (about 1 s) end-to-end check of the statements in notes/coord-4/g1_precision_budget.md.
    Raises AssertionError on failure; returns the measured numbers."""
    res = {}
    # B1: first-order formula, quadratic remainder
    c = build_chain(N=6, n=32, kind="tanh_res", seed=1)
    _, rem, fo, slope = scale_test(c, "QXRQXR", seed=3)
    res["slope"] = slope
    assert 1.9 < slope < 2.1, slope
    cf = colsq_tanh_closed_form(c)
    res["colsq_closed_form_relerr"] = float(max(np.max(np.abs(a - b) / b) for a, b in zip(cf, colsq(c))))
    assert res["colsq_closed_form_relerr"] < 1e-10
    # B3: additive variance under SR, mixed assignment
    r = mc(c, "QXRQXR", M=M, seed=seed)
    res["ratio_tanh"], res["ratio_tanh_se"] = r["ratio"], r["ratio_se"]
    assert abs(r["ratio"] - 1.0) < 5.0 * r["ratio_se"] + 0.03, (r["ratio"], r["ratio_se"])
    eq, ex_ = eps2(c, "Q" * 6), eps2(c, "X" * 6)
    res["eps2_Q_over_X"] = (eq / ex_).tolist()
    assert np.all((eq / ex_ > 64) & (eq / ex_ < 1024))
    # B2: multi-affine family
    q = build_chain(N=6, n=32, kind="quad", seed=1)
    exq = exact_backward(q)
    rng = np.random.default_rng(seed)
    d = [np.zeros(q.n) for _ in range(q.N)]
    d[2] = rng.standard_normal(q.n)
    base = grad_diff(q, perturbed_gradient(q, d), exq)
    d7 = list(d)
    d7[2] = 7.0 * d[2]
    big = grad_diff(q, perturbed_gradient(q, d7), exq)
    defect = dict(gW=[x - 7.0 * y for x, y in zip(big["gW"], base["gW"])], lam0=big["lam0"] - 7.0 * base["lam0"])
    res["affinity_defect"] = float(np.sqrt(grad_sq(q, defect) / grad_sq(q, big)))
    assert res["affinity_defect"] < 1e-10
    rq = mc(q, "QXRQXR", M=M, seed=seed + 1)
    res["ratio_quad"], res["ratio_quad_se"] = rq["ratio"], rq["ratio_se"]
    assert abs(rq["ratio"] - 1.0) < 5.0 * rq["ratio_se"] + 0.01
    assert rq["bias_sq"] < 10.0 * rq["bias_noise_floor_sq"]
    # B5: coherent RN counterexample, factor sqrt(N n)
    k = coherent_rn_conv_example(N=12, n=64, M=0)
    res["rn_coherent_factor"] = k["factor"]
    assert abs(k["factor"] - np.sqrt(12 * 64)) < 1e-9
    if verbose:
        print(res)
    return res
