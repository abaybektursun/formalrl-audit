"""Adaptive per-degree slice count for the exact-tile fine phase of SVD-free subspace tracking -- drop-in (THM-B12).

    U, V, s, info = topk_subspace_adaptive(G, k)                         # same contract as B10.topk_subspace_cheb
    U, V, s, info = update_subspace_adaptive(G_new, U_prev, V_prev, k)   # same contract as B10.update_subspace_cheb
    S_t = adaptive_slices(fro, s_k, rho, tol, est_t)                     # the rule (per Chebyshev degree)

Engine = THM-B10 (Chebyshev filter, per-degree RR, est, guards, B4 delegation: imported unchanged); only the fine-phase
slice count of the G / G^T products changes.  B10 uses S_tol = choose_slices(||G||_F, s_k, rho, tol) (B4's rule:
floor (S+1) 2^(1-9S) 64 ||G||_F / (s_k (1 - rho)) <= tol) from the first fine degree; B12 uses, at degree t,

    S_t = S_tol                                                      if est_t * r(rho) <= CLAMP * tol   (last degrees)
    S_t = min(S_tol, clip(ceil((1 + log2(c ||G||_F / (s_k est_t (1 - rho)))) / 9), 2, 6))       otherwise

r(rho) = B10.cheb_rate(rho), rho = theta_l^2/theta_k^2 (B4/B10's rho_hat).  S never decreases within a run (B10 logic),
so the products that compute the stopping estimate use S_tol: the est-based certificate is B10's.
Floor (THM-B10): F(S) = delta_A(S)/(1 - rho), delta_A(S) <= (S+1) 2^(1-9S) c_A ||G||_F / s_k; the rule is F(S_t) <=
(64/c) est_t (floor below a fixed fraction theta = 64/c of the running error, B4's calibrated constant 64).
PROVEN (first order, worst-case direction at the damping edge, Fejer weights of THM-B10): noise delta_j injected at
degree j of a cycle reaches the end with relative weight (gamma+1)(d-j) T_j/T_d, so F(S_j) <= theta e_j slows the
cycle contraction from 1/T_d to (1 + 2 theta d^2 (1 - rho)/rho)/T_d; over the remaining q_t degrees the final error
stays <= (1 + kappa0) x noise-free iff theta_t <= kappa0 rho / (2 (1 - rho) q_t^2), i.e. c_t = proven_c(...) =
128 q_t^2 (1 - rho)/(kappa0 rho).  MEASURED: c = 64 (theta = 1) keeps sin-theta and the degree count (<= +1 degree)
of fixed-S B10 on every spectrum tried: THM-B4's products sit <= 0.007 of the L3 bound, a 2^7 slack that covers the
2 q^2/kappa0 factor for q <= 4.  c = 'proven' ships the conservative rule (gain 1.0-1.3x instead of 1.2-1.6x).
Gram products keep >= GRAM_MIN slices (CholeskyQR3 orthogonality; (m+n) l^2, not counted in the G-product GEMMs).
Lock: est >= thr (switch can only be stall-triggered: flat top block / no gap / give-up) -> S_tol, and once the fine
phase runs at S_tol B10's rule from then on -> such runs are bit-identical to B10 (never more GEMMs).
SCOPE (MEASURED).  Never more GEMMs than fixed-S B10 (S only lowered below S_tol; stall-switch / give-up runs are
bit-identical to B10): 180-case adversarial sweep (hunter W4 generator; geo/flat/cliff, gaps 0.5-0.9999, kt 1-1e4,
40% rank-deficient, 35% warm): B10/B12 exact-tile GEMMs min 1.00, median 1.00 (most runs are B4-loop / warm regimes
where the rule cannot act), q90 1.25, max 1.66.  Cold, filtered, certified runs (27): min 1.09, median 1.29, 67% >= 1.25.
Suite (graded top blocks, 300x700): 1.25-1.43x.  Warm starts and B4-loop regimes: 1.00x.  No false certificate, no
certificate lost vs B10; on relgap <= 1e-3 (uncertifiable) runs B12 can end at 1.5-4e-6 vs B10's 0.8-2e-6 (3/180).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b10_chebyshev_subspace_tracking as B10  # noqa: E402
from b4_engine import mm_fine  # noqa: E402  (B4's exact-tile product bit-for-bit, batched over output tiles)
from b4_svdfree_subspace_tracking import MAX_ITER, TK, _block, _mm32, _slices, choose_slices  # noqa: E402

C_ADAPT = 64.0     # floor F(S_t) <= est_t (theta = 1), MEASURED-safe; 'proven' -> proven_c(rho, est, tol)
CLAMP = 4.0        # predicted next est r(rho) est_t <= 4 tol (stop is at tol/4): use S_tol (certificate products)
S_LO, S_HI = 2, 6  # S = 2 = 3 slice-pair GEMMs = the coarse 2-slice cost; S = 6 = B4's cap
GRAM_MIN = 4       # Gram slices >= 4 (B4's default): orthogonality u32-level for CholeskyQR3
KAPPA0 = 0.5       # proven mode: final error <= (1 + KAPPA0) x noise-free


def proven_c(rho, est, tol, kappa0=KAPPA0):
    """c_t = 128 q_t^2 (1 - rho)/(kappa0 rho), q_t = remaining degrees to est <= tol/4 at the Chebyshev rate."""
    r = B10.cheb_rate(rho)
    q = 1.0 + max(0.0, np.ceil(np.log(max(4.0 * est / tol, 1.0)) / np.log(1.0 / max(r, 1e-12))))
    return 128.0 * q * q * (1.0 - rho) / (kappa0 * rho)


def adaptive_slices(fro, s_k, rho, tol, est, c=C_ADAPT):
    """The B12 rule (see module docstring); returns S_t in [S_LO, S_tol]."""
    s_tol = choose_slices(fro, s_k, rho, tol)
    rr = min(max(rho, 1e-3), 1.0 - 1e-6)
    if not np.isfinite(est) or est * B10.cheb_rate(rr) <= CLAMP * tol:
        return s_tol
    cc = proven_c(rr, est, tol) if c == "proven" else float(c)
    need = cc * fro / (max(s_k, 1e-30) * est * (1.0 - rr))
    return int(min(s_tol, np.clip(np.ceil((1.0 + np.log2(max(need, 1.0))) / 9.0), S_LO, S_HI)))


class AdaptiveEngine(B10.Engine):
    """B10's engine with the per-degree slice rule; Gram products keep >= GRAM_MIN slices."""

    def __init__(self, G, ns, fine, c=C_ADAPT):
        super().__init__(G, ns, fine)
        self.c, self.s_hist, self.locked = c, [], False

    def slice_rule(self, s_k, rho, tol, est):
        """est >= thr (only a stall can trigger the coarse -> fine switch there: no-progress / precision-floor bet) or the
        CLAMP degrees -> S_tol and B10's rule from then on (lock).  Called by B10's Chebyshev loop only; a fine phase
        entered inside B4's first iterations (S_tol from B4's rule) is lowered to the adaptive S here."""
        s_tol = choose_slices(self.fro, s_k, rho, tol)
        if not self.locked:
            s = s_tol if est >= self.thr(s_k) else adaptive_slices(self.fro, s_k, rho, tol, est, self.c)
            self.locked = self.fine and s >= s_tol
            if self.fine:
                self.ns = min(self.ns, s)
        s = s_tol if self.locked else s
        self.s_hist.append(s)
        return s

    def gram(self, Q):
        if not self.fine:
            return _mm32(Q.T, Q)
        Qs = _slices(Q, max(self.ns, GRAM_MIN), TK, 1)
        return mm_fine([np.ascontiguousarray(x.T) for x in Qs], Qs, Q.shape[1], Q.shape[1])[0]


def _go(G, V0, k, tol, max_iter, slices, warm, c):
    eng = (lambda G_, ns, fine: AdaptiveEngine(G_, ns, fine, c))
    U, V, s, info = B10._run(G, V0, k, tol, max_iter, slices, warm, eng=eng)
    info["method"] = "adaptive-" + info["method"]
    return U, V, s, info


def topk_subspace_adaptive(G, k, p=None, tol=1e-6, max_iter=MAX_ITER, seed=None, slices=None, c=C_ADAPT):
    """Cold start (B10 contract).  slices=int fixes S (= B10); the shape guard l > m/4 delegates to B4 verbatim."""
    m, n = np.shape(G)
    if slices is not None or not B10.use_filter(m, n, k, p):
        return B10.topk_subspace_cheb(G, k, p=p, tol=tol, max_iter=max_iter, seed=seed, slices=slices)
    return _go(G, _block(n, k, m, p, seed), k, tol, max_iter, None, False, c)


def _update_raw(G_new, U_prev, V_prev, k=None, p=None, tol=1e-6, max_iter=MAX_ITER, seed=None, slices=None,
                c=C_ADAPT):
    k = k or V_prev.shape[1]
    m, n = np.shape(G_new)
    if slices is not None or not B10.use_filter(m, n, k, p):
        return B10._update_raw(G_new, U_prev, V_prev, k, p=p, tol=tol, max_iter=max_iter, seed=seed, slices=slices)
    V0 = _block(n, k, m, p, seed)
    cc = min(V0.shape[1], V_prev.shape[1])
    V0[:, :cc] = V_prev[:, :cc]
    return _go(G_new, V0, k, tol, max_iter, None, True, c)


def update_subspace_adaptive(G_new, U_prev, V_prev, k=None, p=None, tol=1e-6, max_iter=MAX_ITER, seed=None,
                             slices=None, c=C_ADAPT):
    """Warm start (B10 contract, incl. the subspace_probe complement probe at a certified stop).  Degree 0 runs at S = 4
    (no estimate yet), S only grows: gains come from cold runs."""
    return B10.probed_update(lambda G_, U_, V_, k_, **kw: _update_raw(G_, U_, V_, k_, c=c, **kw),
                             lambda G_, k_, **kw: topk_subspace_adaptive(G_, k_, c=c, **kw), G_new, U_prev, V_prev, k,
                             seed=seed, p=p, tol=tol, max_iter=max_iter, slices=slices)
