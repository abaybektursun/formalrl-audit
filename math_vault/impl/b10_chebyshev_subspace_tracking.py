"""Chebyshev-filtered SVD-free top-k singular subspaces of G (m x n) and warm-started tracking -- drop-in (THM-B10).

    U, V, s, info = topk_subspace_cheb(G, k)                       # cold start (same contract as B4.topk_subspace)
    U, V, s, info = update_subspace_cheb(G_new, U_prev, V_prev, k) # warm start (same contract as B4.update_subspace)
    q = degrees_needed(s_k, s_l1, eps0, tol)                       # Chebyshev step guard (B4: iterations_needed)

THM-B4 arithmetic (helpers imported, B4 unchanged; Engine = B4's products bit-for-bit).  New: the right block follows
the Chebyshev recurrence on A = G^T G with damping interval [0, b], b = theta_l^2 (smallest Ritz value):

    X_{j+1} = 2 L(A) X_j - X_{j-1},  L(A) = (2/b) A - I,  X_1 = L(A) X_0        (span X_d = span T_d(L(A)) X_0)

RR at EVERY degree: the pair (X_{j-1}, X_j) is right-multiplied by the same M = D Rx^-1 Xt^T (commutes with the
recurrence): columns stay Ritz-aligned, one degree = one G + one G^T product (= one B4 iteration), est every degree.
Restarts 1, 2, 4, 8, 8, ...  Floor (Fejer identity): noisy-filter floor = plain floor delta/(1 - b/s_k^2) (B4's S rule).
Regime decision (hunter W4): B4's iterations 0..2 run verbatim (b4_engine.b4_loop; B4 stopping there = B4's result);
the filter starts only if rho_hat = theta_l^2/theta_k^2 is in [1e-3, 1 - 1e-6), est_2 > EST_ROOM tol (room above the
floor), the observed plain contraction c = est_2/est_1 exceeds cheb_rate(rho_hat) and > Q_PLAIN = 4 plain iterations are
still predicted; otherwise B4's loop continues = B4's run bit-for-bit (shape guard l > m/4, rank-deficient blocks, cliff
spectra rho_eff << rho_hat, small warm updates, warm runs at the precision floor).  In the filter: a completed fine
cycle no better than plain (est_end > est_start rho_hat^d) hands over to B4's loop (half-step on Z, est carried); stall
exit after 3 fine degrees (Z-side est = one half-step ahead of B4's); no-progress exit (est not halved over a cycle of
>= 4 degrees / 2 fine degrees after a stall switch) -> uncertified.
Warm updates are probed (subspace_probe): a certified stop whose block misses a new top direction is rerun / restarted cold.
Scope (MEASURED, 300x700 cold starts, all G products of both phases): rho_eff = (s_{l+1}/s_k)^2 >= 0.5 -> >= 1.5x;
graded top blocks 0.3-0.5 -> 1.5-2.0x; flat top blocks / rho_eff < 0.3 -> 1.0-1.9x; B4-loop regimes 1.00x.  Warm
updates: >= 1.0x vs the probed B4 entry point (no rho_eff claim).  Exception (sweep): B4's stall rule gives up early
(e_B4 0.6-0.9) while B10 keeps contracting -> B10 costs 2-6x more, ends at e <= 1e-6 in half of those (tied s_k: both
fail).  Gap-based cost model: benchmarks/b10_subspace/cost_table.py.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b4_svdfree_subspace_tracking as B4  # noqa: E402
from b4_engine import Engine, b4_loop, half_right  # noqa: E402,F401  (Engine re-exported for THM-B12)
from subspace_probe import probed_update  # noqa: E402
from b4_svdfree_subspace_tracking import MAX_ITER, _block, _estimate, _mm32, _orth, f32  # noqa: E402

D_SCHED = (1, 2, 4, 8)   # restart lengths (cycle c uses D_SCHED[min(c, 3)]): b from theta_l is poor early on
RHO_FILTER = 1e-3        # filter iff 1e-3 <= rho_hat < 1 - 1e-6 (gain log(1/r)/log(1/rho) >= 1.2); else B4 loop
B_FLOOR = 2.0 ** -20     # b >= 2^-20 theta_k^2 (rank-deficient blocks: theta_l = 0)
FLOOR_STOP = 0.3         # fine & est <= tol & est_t > max(0.3, 2 r_hat) est_{t-1}  ->  at the floor: stop
L_OVER_M_MAX = 0.25      # pair rotation costs 0.3 l/m of the products per degree: delegate to B4 if l > m/4
NOPROG = 0.5             # no-progress exit: est_end > 0.5 est_start over a full cycle of >= 4 degrees
Q_PLAIN = 4              # filter only if > 4 plain iterations are predicted (else B4 loop: Z-side stop costs 1)
PLAIN_ITERS = 3          # B4 iterations 0..2 verbatim before the regime decision (two plain estimates)
EST_ROOM = 4.0           # filter only if est_2 > 4 tol (kill B10-K7): below, est_2/est_1 = 0.8-1.6 is floor noise


def cheb_rate(rho):                                     # asymptotic per-degree contraction, rho = b / s_k^2
    return rho / (1.0 + np.sqrt(max(1.0 - rho, 0.0))) ** 2


def _log_t(j, g):                                       # log T_j(g), g >= 1, overflow-free
    phi = np.arccosh(max(g, 1.0))
    return j * phi + np.log1p(np.exp(-2 * j * phi)) - np.log(2.0)


def degrees_needed(s_k, s_l1, eps0=1.0, tol=1e-6):
    """Filter degrees (= G/G^T product pairs) for eps0 * prod_cycles 1/T_d(gamma) <= tol, gamma = 2 s_k^2/s_l1^2 - 1,
    restart schedule D_SCHED.  Compare B4.iterations_needed(s_k, s_l1, eps0, tol)."""
    rho = (float(s_l1) / float(s_k)) ** 2 if s_k > 0 else 1.0
    if rho >= 1.0:
        return MAX_ITER
    g, need, q, c = 2.0 / rho - 1.0, np.log(max(eps0, tol) / tol), 0, 0
    while need > 0 and q < MAX_ITER:
        d = D_SCHED[min(c, len(D_SCHED) - 1)]
        for j in range(1, d + 1):
            if _log_t(j, g) >= need:
                return q + j
        need, q, c = need - _log_t(d, g), q + d, c + 1
    return min(q, MAX_ITER)


def _info(E, U, S, V, hist, it_c, k, tol, method, **kw):
    est = hist[-1] if hist else float("inf")
    info = dict(method=method, iters=len(hist) + 1, iters_coarse=it_c, slices=E.ns if E.fine else 0, est=est,
                certified=est <= tol, est_hist=hist, sigma=(S / E.sc).astype(f32), U_block=U, V_block=V,
                gemm_flops_187=E.gemm, fine_products=E.pf, coarse_products=E.pc, exact_tile_gemms=E.tiles,
                cycles=[], stalled=False, q_guard=degrees_needed(S[k - 1], S[-1], 1.0, tol))
    return U[:, :k], V[:, :k], (S[:k] / E.sc).astype(f32), dict(info, **kw)


def _cheb(E, X, k, tol, it0, max_iter, s_fixed, hist, it_c):
    """Chebyshev degrees from iteration it0 (right block X); falls back to _b4_loop when rho_hat leaves the range."""
    Xp, b, j, d, cyc, degs, r_hat, h_cyc, h_sw, stalled = None, 1.0, 0, 0, 0, [], 1.0, np.inf, None, False
    for it in range(it0, max_iter):
        fine = E.fine
        cn = np.sqrt(np.sum(X * X, axis=0, dtype=f32))
        D = np.where(cn > 0, np.ldexp(f32(1), -np.frexp(cn)[1]), f32(1)).astype(f32)
        X, Xp = X * D, (None if Xp is None else Xp * D)          # same power-of-2 scaling on the pair
        Q, Rx = _orth(X, E.gram)                        # X = Q Rx
        Uq, R = _orth(E.mm(True, Q)[0], E.gram)         # G Q = Uq R
        W, S, Xt = E.svd(R)
        U, V = _mm32(Uq, W), _mm32(Q, Xt.T)             # G V = U diag(S): Ritz triplets of span(X)
        if Xp is not None:                              # pair rotation: Xp <- Xp Rx^-1 Xt^T (recurrence-invariant)
            try:
                M = np.linalg.solve(Rx, Xt.T.astype(f32)).astype(f32)
                Xp = _mm32(Xp, M) if np.all(np.isfinite(M)) else None
            except np.linalg.LinAlgError:               # rank-deficient X (refilled by _orth): restart the cycle
                Xp = None
            j = j if Xp is not None else d
        Z, Zlo = E.mm(False, U)                         # G^T U = A V diag(S)^-1
        hist.append(_estimate(Z, Zlo, V, S, k))         # residual G^T u_j - s_j v_j (compensated)
        rho = float(min(1.0, (S[-1] / max(S[k - 1], 1e-30)) ** 2))
        stall = len(hist) > 3 and hist[-1] > min(hist[-4:-1]) * (1 + rho) / 2
        floor = (fine and it - it_c >= 2 and hist[-1] <= tol
                 and hist[-1] > max(FLOOR_STOP, 2 * r_hat) * hist[-2])
        stalled = hist[-1] > max(NOPROG * (h_sw if h_sw is not None and it == it_c + 1 else h_cyc), tol) and (
            j >= d >= 4 or (h_sw is not None and it == it_c + 1))   # no halving: full cycle / 2 fine degrees
        if stalled or (fine and (hist[-1] <= tol / 4 or floor or (stall and it - it_c > 2))):
            break
        plain = j >= d >= 2 and fine and it - d >= it_c and hist[-1] > max(tol, h_cyc * rho ** d)   # no better than B4
        if j >= d and (plain or not RHO_FILTER <= rho < 1 - 1e-6) and max_iter - it > 2:
            U, V, S = half_right(E, Z, U)               # B4 state (G^T U = V S) -> B4's loop, est at the next G V
            return _info(E, *b4_loop(E, U, S, V, k, tol, it + 1, max_iter, s_fixed, hist, it_c)[:5], k, tol,
                         "cheb->b4", cycles=degs)
        ns_new = s_fixed or E.slice_rule(float(S[k - 1]), rho, tol, hist[-1])
        thr = E.thr(float(S[k - 1]))
        if not fine and (stall or hist[-1] < thr):
            E.fine, it_c, E.ns = True, it + 1, ns_new                   # coarse -> fine (recurrence continues)
            h_sw = hist[-1] if stall and hist[-1] >= thr else None      # stall switch: bet on a precision floor
        elif fine and ns_new > E.ns:
            E.ns = ns_new
        if j >= d:                                      # restart: new damping interval [0, b] from the Ritz values
            filt = RHO_FILTER <= rho < 1 - 1e-6
            b = max(float(S[-1]) ** 2, B_FLOOR * float(S[k - 1]) ** 2)
            d = D_SCHED[min(cyc, len(D_SCHED) - 1)] if filt else 0
            r_hat = cheb_rate(min(b / max(float(S[k - 1]) ** 2, 1e-30), 1.0)) if filt else rho
            j, Xp, cyc, h_cyc = 0, None, cyc + 1, hist[-1]
            degs.append(d)
        ZS = Z * S[None, :]                 # = A V.  d = 0: plain step; X_1 = L(A) X_0; X_{j+1} = 2 L(A) X_j - X_{j-1}
        Xn = ZS if d == 0 else (ZS * f32(2.0 / b) - V if Xp is None else ZS * f32(4.0 / b) - 2 * V - Xp)
        Xp, X, j = V, Xn, j + 1
    return _info(E, U, S, V, hist, it_c, k, tol, "cheb", cycles=degs, stalled=stalled, damping_b=b / float(E.sc) ** 2)


def _run(G, V0, k, tol, max_iter, s_fixed, warm, eng=Engine, cheb=None):
    """B4's iterations 0 .. PLAIN_ITERS-1 verbatim (b4_loop; B4 stopping there -> B4's result).  Then Chebyshev degrees
    iff rho_hat in [1e-3, 1 - 1e-6) and the observed plain contraction est_t/est_{t-1} exceeds cheb_rate(rho_hat)
    (the filter is predicted faster); else B4's loop continues -> exactly B4's run (cliff spectra, huge gaps, rank-
    deficient blocks: plain steps damp out-of-block directions by rho_eff << rho_hat, the filter only by 1/T_d).
    Hooks: eng (engine class, THM-B12), cheb (filter loop with _cheb's signature, default _cheb; THM-B14)."""
    E = eng(G, s_fixed or 4, warm)
    U, S, V, hist, it_c, done = b4_loop(E, None, None, np.asarray(V0, f32), k, tol, 0, min(PLAIN_ITERS, max_iter),
                                        s_fixed, [], 0)
    rho = float(min(1.0, (S[-1] / max(S[k - 1], 1e-30)) ** 2))
    if not done and len(hist) >= 2 and RHO_FILTER <= rho < 1 - 1e-6 and max_iter > PLAIN_ITERS + 1 and \
            hist[-1] > EST_ROOM * tol:                           # warm floor guard: B4 certifies only if floor <= tol
        c = hist[-1] / max(hist[-2], 1e-300)                     # observed plain contraction per iteration
        q4 = np.log(max(4 * hist[-1] / tol, 1.0)) / np.log(1 / c) if c < 1 else np.inf
        if c > cheb_rate(rho) and q4 > Q_PLAIN:                  # filter faster and > 4 plain iterations to go
            return (cheb or _cheb)(E, V, k, tol, PLAIN_ITERS, max_iter, s_fixed, hist, it_c)
    if not done:
        U, S, V, hist, it_c, done = b4_loop(E, U, S, V, k, tol, PLAIN_ITERS, max_iter, s_fixed, hist, it_c)
    return _info(E, U, S, V, hist, it_c, k, tol, "b4")


def use_filter(m, n, k, p=None):
    """Shape guard: the per-degree pair rotation (12 n l^2) is <= 7.5% of the two products iff l <= m/4."""
    return min(k + (max(B4.P_OVERSAMPLE, k) if p is None else p), m) <= L_OVER_M_MAX * min(m, n)


def _delegate(res):                                     # B4 verbatim (shape guard), B10 info keys added
    res[3].update(method="b4", fine_products=None, coarse_products=None, exact_tile_gemms=None, cycles=[],
                  stalled=False)
    return res


def topk_subspace_cheb(G, k, p=None, tol=1e-6, max_iter=MAX_ITER, seed=None, slices=None):
    """Cold start: Gaussian right sketch with l = k + p columns (default p = max(16, k)), coarse -> fine."""
    m, n = np.shape(G)
    if not use_filter(m, n, k, p):
        return _delegate(B4.topk_subspace(G, k, p=p, tol=tol, max_iter=max_iter, seed=seed, slices=slices))
    return _run(G, _block(n, k, m, p, seed), k, tol, max_iter, slices, False)


def _update_raw(G_new, U_prev, V_prev, k=None, p=None, tol=1e-6, max_iter=MAX_ITER, seed=None, slices=None):
    k = k or V_prev.shape[1]
    m, n = np.shape(G_new)
    if not use_filter(m, n, k, p):
        return _delegate(B4.update_subspace(G_new, U_prev, V_prev, k, p=p, tol=tol, max_iter=max_iter, seed=seed,
                                            slices=slices))
    V0 = _block(n, k, m, p, seed)
    c = min(V0.shape[1], V_prev.shape[1])
    V0[:, :c] = V_prev[:, :c]
    return _run(G_new, V0, k, tol, max_iter, slices, True)


def update_subspace_cheb(G_new, U_prev, V_prev, k=None, p=None, tol=1e-6, max_iter=MAX_ITER, seed=None,
                         slices=None):
    """Warm start (fine phase from degree 0) from the previous right block (pass info['V_block']); as B4, plus the
    subspace_probe complement probe at a certified stop (a missed new top direction -> rerun with the probe directions)."""
    return probed_update(_update_raw, topk_subspace_cheb, G_new, U_prev, V_prev, k, seed=seed, p=p, tol=tol,
                         max_iter=max_iter, slices=slices)
