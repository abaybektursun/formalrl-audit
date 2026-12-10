"""Residual-recurrence Chebyshev filter (R-ChFSI form) for SVD-free top-k subspace tracking -- drop-in (THM-B14).

    U, V, s, info = topk_subspace_res(G, k)                        # cold start (B10.topk_subspace_cheb contract)
    U, V, s, info = update_subspace_res(G_new, U_prev, V_prev, k)  # warm start (complement-probed, as B10)

B10._run via its eng=/cheb= hooks (regime decision = B10's code); B10's degree loop copied + extended; s_res=None = B10.
In a fine-phase cycle only the restart degree (resync + certificate) runs B10's S_tol products; the other degrees use
R = A X - X Lam (A = G^T G, Lam = theta^2 of the previous degree, beta = 4/b; 2/b at degree 1), W = R + E/beta:
  X' = X (beta Lam - 2) - Xp + beta R,  R' = beta G^T(G W) - 2 R - Rp - E Lam,  P' = P (beta Lam - 2) - Pp + beta G W
(2 products at S_RES = 3; E = exact storage error of X'; RR from P = G X; R <- R M + X (Lam M - M S^2), (I - V V^T) R).
THM-B14: an R_0 error e reaches X_d as (T_d(L(lam)) - T_d(L(mu)))/(lam - mu) e = THM-B10's floor |e|/(lam_k - b): the
resync needs S_tol, the floor does not move (kill B14-K1); residual errors cap a cycle at 2 c_S eps_0/(1 - rho).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b10_chebyshev_subspace_tracking as B10  # noqa: E402
from b4_engine import Engine, b4_loop, half_right, mm_fine  # noqa: E402
from subspace_probe import probed_update  # noqa: E402
from b4_svdfree_subspace_tracking import (MAX_ITER, TK, _block, _estimate, _mm32, _orth,  # noqa: E402
                                          _slices, _two_prod, _two_sum, f32)
from b10_chebyshev_subspace_tracking import B_FLOOR, D_SCHED, FLOOR_STOP, NOPROG, RHO_FILTER, cheb_rate  # noqa: E402

S_RES, S_ROT = 3, 4  # residual products: 6 slice-pair GEMMs (B10: S_tol = 4-5 -> 10-15); rotations: exact tiles, S = 4
CLAMP = 0.25         # residual degree with est r_hat <= tol/4 (or a stop rule) -> next degree = full restart (certify)
C_RES, CAP_K, D_RES_MAX, RES_GAIN = 1.0, 4.0, 12, 0.5   # cap calibration, planning margin, max cycle, min gain
OVER_N, OVER_M = 76, 24   # extra rotation work per residual degree beyond a B10 degree: (76 n + 24 m) l^2 FLOPs


def use_residual(m, n, l, s_tol, s_res=S_RES):
    """Residual degrees save B4 units iff 2 products x 2 m n l x (P(S_tol) - P(S_res)) >= (76 n + 24 m) l^2."""
    return 2.0 * (s_tol * (s_tol + 1) - s_res * (s_res + 1)) * m * n >= (OVER_N * n + OVER_M * m) * l


def res_cap(fro, theta_l, rho, s=S_RES):
    """Contamination per unit cycle-start error: 2 c_S/(1 - rho), c_S = C_RES (S+1) 2^(1-9S) ||G||_F/theta_l."""
    return 2.0 * C_RES * (s + 1) * 2.0 ** (1 - 9 * s) * fro / max(theta_l, 1e-30) / max(1.0 - rho, 1e-3)


class ResEngine(Engine):
    """B10's engine + exact-tile products at s slices from the nested prefix of G's split + exact-tile rotations."""
    rtiles, rprod, side = 0, 0, 0.0

    def mm_s(self, left, Q, s):
        m, n, L = self.m, self.n, Q.shape[1]
        if self.Gs is None or len(self.Gs[0]) < s:
            sl = _slices(self.G, max(s, self.ns), TK, TK)
            self.Gs = (sl, [np.ascontiguousarray(x.T) for x in sl])
        self.gemm, self.pf, self.rprod = self.gemm + m * n * L * s * (s + 1.0), self.pf + 1, self.rprod + 1
        self.tiles, self.rtiles = self.tiles + s * (s + 1) // 2, self.rtiles + s * (s + 1) // 2
        return mm_fine(self.Gs[0 if left else 1][:s], _slices(Q, s, TK, 1), m if left else n, L)

    def rot(self, X, M):                                # X M as (stored, exact storage error) from S_ROT exact tiles
        hi, lo = mm_fine(_slices(X, S_ROT, TK, TK), _slices(M, S_ROT, TK, 1), X.shape[0], M.shape[1])
        return hi, -lo


def _est_r(r, V, s, k):
    """B4's first-order sin-theta estimate on a right residual r = G^T U - V S; also returns (I - V V^T) r."""
    C = _mm32(V.T, r)
    out = r - _mm32(V, C)
    d_in = s[None, :k] - s[k:, None]; t_in = np.sum((C[k:, :k] / np.where(d_in > 0, d_in, f32(1e-30))) ** 2)  # noqa
    return float(np.sqrt(t_in + np.sum(np.sum(out[:, :k] ** 2, 0) / np.maximum(s[:k] - s[-1], f32(1e-30)) ** 2))), out


def _xupd(V, Rv, Xp, lam, beta, first, Ev, Ep):
    """X = V (beta lam - 2) + beta Rv - Xp (first: V (beta lam - 1) + beta Rv), error vs exact blocks (TwoSum/Prod)."""
    p, e = _two_prod(np.full_like(lam, beta), lam)
    c, e2 = _two_sum(p, np.full_like(lam, f32(-1) if first else f32(-2)))
    q, e3 = _two_prod(V, np.broadcast_to(c[None, :], V.shape))
    r, e4 = _two_prod(Rv, np.full_like(Rv, beta))
    x, e5 = _two_sum(q, r)
    err = e3 + e4 + e5 + V * (e + e2)[None, :]
    if Xp is not None:
        x, e6 = _two_sum(x, -Xp)
        err = err + e6 + Ep
    return x, (Ev * c[None, :] - err).astype(f32)


def _res_degree(E, X, Xp, D, st, b, s_res, k):
    """One residual degree (module docstring): 2 S_RES products, tracked R / P, RR from P, pair rotation, Lam reset."""
    Rv, Rp, Pv, Pp, lam, Ex, Ev = st
    beta = f32(2.0 / b) if Rp is None else f32(4.0 / b)
    GW = E.mm_s(True, (Rv + Ex / beta).astype(f32), s_res)[0]
    AW = E.mm_s(False, GW, s_res)[0]
    first = Rp is None                                  # X = X_1 = L(A) V_0
    R = AW * beta - (Rv if first else 2 * Rv + Rp)
    P = Pv * (beta * lam - f32(1 if first else 2))[None, :] + GW * beta - (0 if first else Pp)
    R, P, Rv, Pv, Ev = (R - Ex * lam[None, :]) * D, P * D, Rv * D, Pv * D, Ev * D
    Rx = _orth(X, E.gram)[1]                            # X = Q Rx
    Rxi = np.linalg.pinv(Rx).astype(f32)              # breakdown (refilled / singular X) caught below
    Uq, Ry = _orth(_mm32(P, Rxi), E.gram)              # G Q = P Rx^-1 = Uq Ry
    W, S, Xt = E.svd(Ry)
    M = _mm32(Rxi, Xt.T)                                # V = X M
    if not (np.all(np.isfinite(M)) and np.all(np.isfinite(S)) and S[-1] > 0) or \
            np.max(np.abs(_mm32(Rx, Rxi) - np.eye(len(Rx), dtype=f32))) > 1e-3:
        return None
    U, (V, Ev_n), (Xp_n, Ep) = _mm32(Uq, W), E.rot(X, M), E.rot(Xp, M)
    K = (M * (lam[:, None] - (S * S)[None, :])).astype(f32)    # Lam M - M S^2 (entrywise, exact formula)
    Rv_n, Rp_n = (_mm32(np.concatenate(B, 1), np.concatenate([M, K])) for B in ([R, X], [Rv, Xp]))
    E.side += (OVER_N * E.n + OVER_M * E.m) * float(X.shape[1]) ** 2   # rotation work beyond a B10 degree (FLOPs)
    est, rp = _est_r(Rv_n / S[None, :], V, S, k)
    return U, S, V, Xp_n, (rp * S[None, :], Rp_n, U * S[None, :], _mm32(Pv, M), S * S, None, Ev_n), \
        Ep + _mm32(Ev, M), est


def _cheb(E, X, k, tol, it0, max_iter, s_fixed, hist, it_c, s_res):
    """THM-B10's Chebyshev degrees (verbatim decisions) with residual degrees inside fine-phase cycles."""
    Xp, b, j, d, cyc, degs, r_hat, h_cyc, h_sw, stalled = None, 1.0, 0, 0, 0, [], 1.0, np.inf, None, False
    st, kinds, res_on, cyc_res, Z, endg, Ep, d_plan, hfa = None, [], s_res is not None, False, None, False, None, 0, []
    for it in range(it0, max_iter):
        fine, res = E.fine, res_on and E.fine and st is not None and j < d
        cn = np.sqrt(np.sum(X * X, axis=0, dtype=f32))
        D = np.where(cn > 0, np.ldexp(f32(1), -np.frexp(cn)[1]), f32(1)).astype(f32)
        X, Xp = X * D, (None if Xp is None else Xp * D)          # same power-of-2 scaling on the pair
        out = _res_degree(E, X, Xp, D, st, b, s_res, k) if res else None
        res, res_on = (res and out is not None), (res_on and not (res and out is None))   # breakdown -> B10 degree
        after_res = bool(kinds) and kinds[-1] == "r" and not res
        if res:
            (U, S, V, Xp, st, Ep, est), cyc_res, hfa = out, True, []
            hist.append(est)
        else:                                           # THM-B10 degree verbatim (accurate S_tol products)
            Q, Rx = _orth(X, E.gram)
            Uq, R = _orth(E.mm(True, Q)[0], E.gram)
            W, S, Xt = E.svd(R)
            U, V = _mm32(Uq, W), _mm32(Q, Xt.T)
            if Xp is not None:
                try:
                    M = np.linalg.solve(Rx, Xt.T.astype(f32)).astype(f32)
                    Xp = _mm32(Xp, M) if np.all(np.isfinite(M)) else None
                except np.linalg.LinAlgError:
                    Xp = None
                j = j if Xp is not None else d
            (Z, Zlo), st = E.mm(False, U), None
            hist.append(_estimate(Z, Zlo, V, S, k))
            hfa.append(hist[-1])                        # full-degree estimates since the last residual degree
        kinds.append("fr"[res])
        rho = float(min(1.0, (S[-1] / max(S[k - 1], 1e-30)) ** 2))
        stall = len(hist) > 3 and hist[-1] > min(hist[-4:-1]) * (1 + rho) / 2      # B10's rule (tracked: cut only)
        if "r" in kinds and not res:                    # after a residual phase (hunter W5 high-kappa): per cycle, or
            stall = (j >= d and hist[-1] > h_cyc * (1 + rho) / 2) or (    # no new best over 3 full degrees
                len(hfa) > 3 and min(hfa[-3:]) > min(hfa[:-3]) * (1 + rho) / 2)
        floor = fine and it - it_c >= 2 and hist[-1] <= tol and hist[-1] > max(FLOOR_STOP, 2 * r_hat) * hist[-2]
        stalled = hist[-1] > max(NOPROG * (h_sw if h_sw is not None and it == it_c + 1 else h_cyc), tol) and (
            j >= d >= 4 or (h_sw is not None and it == it_c + 1)) and not after_res
        stop = stalled or (fine and (hist[-1] <= tol / 4 or floor or (stall and it - it_c > 2)))
        if res and (stop or hist[-1] * r_hat <= CLAMP * tol):
            d, stop, stalled, endg = j + 1, False, False, True   # tracked est never stops: next = full restart
        elif endg and after_res and not stop:
            res_on = False                              # certifying full degree did not stop: B10 degrees from here
        if stop:
            break
        plain = j >= d >= 2 and fine and it - d >= it_c and hist[-1] > max(tol, h_cyc * rho ** d) and not cyc_res
        if j >= d and (plain or not RHO_FILTER <= rho < 1 - 1e-6) and max_iter - it > 2:
            U, V, S = half_right(E, Z, U)               # B4 state (G^T U = V S) -> B4's loop, est at the next G V
            U, S, V, hist, it_c = b4_loop(E, U, S, V, k, tol, it + 1, max_iter, s_fixed, hist, it_c)[:5]
            return _out(E, U, S, V, hist, it_c, k, tol, "cheb->b4", degs, kinds, False)
        ns_new = s_fixed or E.slice_rule(float(S[k - 1]), rho, tol, hist[-1])
        thr = E.thr(float(S[k - 1]))
        if not fine and (stall or hist[-1] < thr):
            E.fine, it_c, E.ns = True, it + 1, ns_new                   # coarse -> fine (recurrence continues)
            h_sw = hist[-1] if stall and hist[-1] >= thr else None      # stall switch: bet on a precision floor
        elif fine and ns_new > E.ns:
            E.ns = ns_new
        if j >= d:                                      # restart: new damping interval [0, b] from the Ritz values
            if cyc_res and np.log(h_cyc / max(hist[-1], 1e-300)) < RES_GAIN * min(d, d_plan) * np.log(1 / r_hat):
                res_on = False                          # residual cycle under-delivered: B10 from here on
            filt = RHO_FILTER <= rho < 1 - 1e-6
            b = max(float(S[-1]) ** 2, B_FLOOR * float(S[k - 1]) ** 2)
            d = D_SCHED[min(cyc, len(D_SCHED) - 1)] if filt else 0
            r_hat = cheb_rate(min(b / max(float(S[k - 1]) ** 2, 1e-30), 1.0)) if filt else rho
            j, Xp, cyc, h_cyc, cyc_res = 0, None, cyc + 1, hist[-1], False
            degs.append(d)
            e_end = max(tol / 4, hist[-1] * CAP_K * res_cap(E.fro, float(S[-1]), rho, s_res or S_RES))
            d_plan = 1 + int(np.ceil(np.log(max(hist[-1] / e_end, 1.0)) / np.log(1 / max(r_hat, 1e-12))))
            if res_on and fine and filt and d_plan >= 3 and use_residual(E.m, E.n, len(S), E.ns, s_res):
                d = degs[-1] = min(D_RES_MAX, d_plan)   # residual cycle planned to the cap / tol/4 (one resync)
                p, plo = _two_prod(V, S[None, :])       # resync: accurate Ritz residual from the S_tol G^T U
                Rv = (((Z - p) + (Zlo - plo)) * S[None, :]).astype(f32)
                st, Ep = (Rv - _mm32(V, _mm32(V.T, Rv)), None, U * S[None, :], None, S * S, None, 0 * V), None
        if res_on and E.fine and not fine and j < d:
            d = j + 1                                   # just switched: first fine degree = full restart (resync)
        if st is not None:                              # residual-form update with exact storage error (fold)
            Xn, Ex = _xupd(V, st[0], Xp if res else None, st[4], f32((4.0 if res else 2.0) / b), not res, st[6], Ep)
            st = st[:5] + (Ex, st[6])
        else:                                           # THM-B10 update
            ZS = Z * S[None, :]
            Xn = ZS if d == 0 else (ZS * f32(2.0 / b) - V if Xp is None else ZS * f32(4.0 / b) - 2 * V - Xp)
        Xp, X, j = V, Xn, j + 1
    return _out(E, U, S, V, hist, it_c, k, tol, "cheb", degs, kinds, stalled, damping_b=b / float(E.sc) ** 2)


def _keys(E, info, kinds, method):                      # B14 info keys (also on B10._run's plain-B4 exit)
    info.update(certified=bool(info["certified"]) and (not kinds or kinds[-1] == "f" or method != "cheb"),
                kinds="".join(kinds), residual_products=E.rprod, residual_tiles=E.rtiles, full_tiles=E.tiles - E.rtiles,
                side_flops_187=E.side, slice_pair_gemms=E.tiles + 3 * E.pc)
    return info


def _out(E, U, S, V, hist, it_c, k, tol, method, degs, kinds, stalled, **kw):
    U, V, s, info = B10._info(E, U, S, V, hist, it_c, k, tol, method, cycles=degs, stalled=stalled, **kw)
    return U, V, s, _keys(E, info, kinds, method)


def _run(G, V0, k, tol, max_iter, s_fixed, warm, s_res):
    """THM-B10's _run through its eng= / cheb= hooks: B4 iterations 0..2 and the regime decision are B10's own code."""
    box = []
    U, V, s, info = B10._run(G, V0, k, tol, max_iter, s_fixed, warm, eng=lambda *a: box.append(ResEngine(*a)) or box[0],
                             cheb=lambda *a: _cheb(*a, s_res))
    return (U, V, s, info) if "kinds" in info else (U, V, s, _keys(box[0], info, [], "b4"))


def _go(G, k, p, tol, max_iter, seed, slices, s_res, V_prev=None):
    m, n = np.shape(G)
    V0 = _block(n, k, m, p, seed)
    if V_prev is not None:                              # warm: previous right block (+ Gaussian columns), fine phase
        V0[:, :V_prev.shape[1]] = V_prev[:, :V0.shape[1]]
    return _run(G, V0, k, tol, max_iter, slices, V_prev is not None, s_res)


def topk_subspace_res(G, k, p=None, tol=1e-6, max_iter=MAX_ITER, seed=None, slices=None, s_res=S_RES):
    """Cold start (B10 contract; seed=None: OS entropy).  s_res=None -> B10's iteration; l > m/4 -> B4 (as B10)."""
    if not B10.use_filter(*np.shape(G), k, p):
        return B10.topk_subspace_cheb(G, k, p=p, tol=tol, max_iter=max_iter, seed=seed, slices=slices)
    return _go(G, k, p, tol, max_iter, seed, slices, s_res)


def _update_raw(G, U_prev, V_prev, k=None, p=None, tol=1e-6, max_iter=MAX_ITER, seed=None, slices=None, s_res=S_RES):
    k = k or V_prev.shape[1]
    if not B10.use_filter(*np.shape(G), k, p):
        return B10._update_raw(G, U_prev, V_prev, k, p=p, tol=tol, max_iter=max_iter, seed=seed, slices=slices)
    return _go(G, k, p, tol, max_iter, seed, slices, s_res, V_prev)


def update_subspace_res(G_new, U_prev, V_prev, k=None, p=None, tol=1e-6, max_iter=MAX_ITER, seed=None, slices=None,
                        s_res=S_RES):
    """Warm start (B10 contract incl. the subspace_probe complement probe at a certified stop, cold restart on fail)."""
    return probed_update(lambda G_, U_, V_, k_, **kw: _update_raw(G_, U_, V_, k_, s_res=s_res, **kw),
                         lambda G_, k_, **kw: topk_subspace_res(G_, k_, s_res=s_res, **kw), G_new, U_prev, V_prev, k,
                         seed=seed, p=p, tol=tol, max_iter=max_iter, slices=slices)
