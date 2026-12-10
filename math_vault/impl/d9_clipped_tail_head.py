"""D9: clipped student tail inside the fused top-K distillation head (impl/d8 + an in-pass lambda solve).

Teacher wire as in D8 (I, y_I, log Z_q, log Z_tail^q) plus a global teacher softcap tau_q (None: no floor). Cap
c = e^{y_K - log Z_q} (y_K = min finite y_I), floor l = e^{-tau_q - log Z_q}, eps = e^{log Z_tail^q - log Z_q}. The tail target
is q_j = clip(lam p_j, l, c) with sum_tail q_j = eps (THM-D2 Thm 2: the KL-closest consistent teacher tail); loss
sum_c Q_c phi(t_c) over the K slots, the capped and floored tokens and one free aggregate (t_free = -log lam); gradient
(Danskin) S_Q p_j - q_j. Rows whose student-shaped tail (lam = eps / P_T) violates neither cap nor floor are exactly
impl/d8 (bitwise). Pass 1 also keeps the mc largest tail logits, the residual tail sum R and the tail minimum; clipped
rows solve lam on the candidates with a certificate (A < mc capped, no floor), else safeguarded Newton passes over the
staged logits (0 MACs); pass 2 classifies by exact logit thresholds and uses the projected S = 1 - sum(p - q) (ALG-W4).

    loss, gh, gW, gb, rows = clipped_kd(h, W, b, I, yI, logZq, logZtq, tau=30.0, tau_q=None, prec="bf16")
"""
import numpy as np

import d8_topk_distill_head as D8
from d7_fused_head_kernels import BH, BV, BVS_B, BVS_F, STAGE_BUDGET, _cap, _logits, _Prec

MAX_NEWTON = 60


def mc_for(K, BT=None):
    """(row tile, mc): D8's row tile with the largest fitting mc in 128/64/32, else a smaller tile (gW/gb = D8 to rounding)."""
    fits = [(bt, mc) for bt in ((BT,) if BT else (D8.row_tile(K), 32, 16, 8)) for mc in (128, 64, 32)
            if max(sram_bytes(K, bt, mc)[k] for k in ("fwd", "bwd")) <= D8.SRAM_LIMIT]
    return fits[0] if fits else (_ for _ in ()).throw(ValueError("no candidate budget fits"))


def sram_bytes(K, BT, mc):
    """D8 programs + per row: mc candidate values, tail min, R (pass 1); theta_hi, theta_lo, log lam, c (pass 2)."""
    b = D8.sram_bytes(K, BT)
    return dict(fwd=b["fwd"] + BT * (mc + 2) * 4, bwd=b["bwd"] + BT * 16, limit=D8.SRAM_LIMIT, BT=BT, mc=mc)


def _pass1(hT, IT, W, b, tau, P, Z, mc):
    """D8 pass 1 (identical arithmetic) + top-mc tail candidates, residual tail sum R (scale e^{mT}), tail minimum."""
    n, K = IT.shape
    M = W.shape[0]
    m, mT = np.full(n, -np.inf, P.acc), np.full(n, -np.inf, P.acc)
    s, sT, zI, R = np.zeros(n), np.zeros(n), np.zeros((n, K), P.acc), np.zeros(n)
    cand, cmin = np.full((n, mc), -np.inf, P.acc), np.full(n, np.inf, P.acc)
    for v0 in range(0, M, BV):
        for s0 in range(v0, min(v0 + BV, M), BVS_F):
            s1 = min(s0 + BVS_F, v0 + BV, M)
            u = _logits(hT, W, b, s0, s1, P)
            if Z is not None:
                Z[:, s0:s1] = u
            z = _cap(u, tau)[0].astype(P.acc)
            hit = np.arange(s0, s1)[None, :, None] == IT[:, None, :]
            zI += np.where(hit, z[:, :, None], 0).sum(1)
            zt = np.where(hit.any(2), -np.inf, z)
            mT_old = mT.copy()
            for mm, ss, zz in ((m, s, z), (mT, sT, zt)):
                mn = np.maximum(mm, zz.max(1))
                ok = np.isfinite(mn)
                with np.errstate(invalid="ignore"):
                    ss[:] = np.where(ok, ss * np.exp(mm.astype(np.float64) - np.where(ok, mn, 0))
                                     + np.exp(zz - np.where(ok, mn, 0)[:, None]).sum(1, dtype=P.acc), ss)
                mm[:] = mn
            ok = np.isfinite(mT)                                                # candidates: top-mc of (cand U tile tail)
            with np.errstate(invalid="ignore"):
                R = np.where(ok, R * np.exp(mT_old.astype(np.float64) - np.where(ok, mT, 0)), R)
            allv = np.concatenate([cand, zt], 1)
            idx = np.argpartition(-allv, mc - 1, axis=1)[:, :mc]
            keep = np.zeros(allv.shape, bool)
            np.put_along_axis(keep, idx, True, 1)
            R = R + np.exp(np.where(keep, -np.inf, allv) - np.where(ok, mT, 0)[:, None]).sum(1, dtype=P.acc)
            cand = np.take_along_axis(allv, idx, 1)
            cmin = np.minimum(cmin, np.where(hit.any(2), np.inf, z).min(1))
    return m, s, mT, sT, zI, -np.sort(-cand, 1), R, cmin


@np.errstate(divide="ignore", invalid="ignore", over="ignore")
def _qphi(logQ, t):
    """(Q phi(t), P - Q) with P = Q e^t, overflow-free; Q = 0 cells give (0, 0) (callers add P separately)."""
    Q, big = np.exp(logQ), t > 1
    PmQ = np.where(big, np.exp(logQ + t) - Q, Q * np.expm1(np.where(big, 0, t)))
    return np.where(big, PmQ - Q * t, Q * (np.expm1(np.where(big, 0, t)) - t)), PmQ


@np.errstate(divide="ignore", invalid="ignore", over="ignore")
def _solve_candidates(v, R, mT, lse, cmin, lc, ll, le, n_tail):
    """Certified lam on the sorted candidates v (n, mc): A capped (strict value drop, A < mc), no floor binds.
    Returns (ok, log lam, A). log(eps - A c) = log eps + log1p(-A c / eps); free mass from direct suffix sums."""
    n, mc = v.shape
    if mc < 2:                                                                 # K = M - 1: no candidate pattern to scan
        return np.zeros(n, bool), np.zeros(n), np.ones(n, np.int64)
    e = np.exp(v.astype(np.float64) - mT[:, None])
    suf = R[:, None] + np.flip(np.cumsum(np.flip(e, 1), 1), 1)                # suf[:, A] = R + sum_{k >= A} e_k
    A = np.arange(1, mc)[None, :]
    rest = np.log1p(-A * np.exp(lc - le)[:, None])                             # log((eps - A c) / eps)
    L = le[:, None] + rest - (np.log(suf[:, 1:]) + (mT - lse)[:, None])        # log lam_A, A = 1 .. mc - 1
    lp = v.astype(np.float64) - lse[:, None]                                   # log p of the candidates
    cons = (L + lp[:, :-1] >= lc[:, None]) & (L + lp[:, 1:] < lc[:, None]) & np.isfinite(rest)   # => v[A-1] > v[A]
    cons &= A < n_tail[:, None]
    k = np.argmax(cons, 1)
    ok = cons[np.arange(n), k]
    Lk, Ak = L[np.arange(n), k], k + 1
    ok &= (Lk + (cmin - lse) >= ll) | ~np.isfinite(ll)                         # certificate: no floor binds
    return ok, Lk, Ak


@np.errstate(divide="ignore", invalid="ignore", over="ignore")
def _newton(zt, tail, lse, lc, ll, le):
    """Exact lam by safeguarded Newton on the clip pattern (1 staged pass per iteration): log lam, capped, floored, passes."""
    lp = np.where(tail, zt - lse[:, None], np.nan)
    mx = np.nanmax(lp, 1); pT = mx + np.log(np.nansum(np.exp(lp - mx[:, None]), 1))   # log-sums: no underflow
    lo = np.where(np.isfinite(ll), ll - np.nanmax(lp, 1), le - pT)              # G(lo) <= eps
    hi = lc - np.nanmin(lp, 1)                                                  # G(hi) = n c >= eps
    c, l, eps, n = np.exp(lc), np.where(np.isfinite(ll), np.exp(ll), 0), np.exp(le), tail.sum(1)
    allc, allf = n * c <= eps * (1 + 1e-12), n * l >= eps * (1 - 1e-12)        # degenerate: Q is a point (0 passes)
    L, done, passes = np.where(allc, hi, np.where(allf, lo, np.clip(le - pT, lo, hi))), allc | allf, 0
    pat = lambda L: (tail & (L[:, None] + lp >= lc[:, None]),
                     tail & (L[:, None] + lp < lc[:, None]) & (L[:, None] + lp <= ll[:, None]))
    while not done.all() and passes < MAX_NEWTON:
        passes += 1
        cap, flo = pat(L)
        fr, A, B = tail & ~cap & ~flo, cap.sum(1), flo.sum(1)
        mf = np.where(fr.any(1), np.max(np.where(fr, lp, -np.inf), 1), 0)    # free mass e^{lS}, scaled by its own max
        lS = mf + np.log(np.nansum(np.where(fr, np.exp(lp - mf[:, None]), 0), 1))
        G = A * c + B * l + np.exp(L + lS)
        lo, hi = np.where(G <= eps, L, lo), np.where(G > eps, L, hi)
        Ln = np.log(eps - A * c - B * l) - lS
        same = np.isfinite(Ln) & np.all([(x == y).all(1) for x, y in zip(pat(np.where(np.isfinite(Ln), Ln, L)), (cap, flo))], 0)
        inside = np.isfinite(Ln) & (Ln > lo) & (Ln < hi)
        Lnew = np.where(same | inside, Ln, 0.5 * (lo + hi))
        L = np.where(done, L, Lnew)
        done |= same | (hi - lo <= 1e-15 * np.maximum(1, np.abs(hi)))
    if not done.all():                                     # never silently inexact (THM-D9 §7: tau=None, spans >> 60 nats)
        raise RuntimeError(f"D9 Newton fallback did not converge in {MAX_NEWTON} staged passes; use a softcap")
    cap, flo = pat(L)
    return L, cap, flo, passes


def clipped_kd(h, W, b, I, yI, logZq, logZtq, tau=30.0, tau_q=None, prec="fp64", weight=None, stage=None, mc=None):
    """Weighted (default: mean over active rows) clipped-tail KL and gradients (h, W, b); rows['clipped'], ['passes']."""
    P = _Prec(prec)
    N, H = h.shape
    M = W.shape[0]
    I, act = D8._check(I, M)
    K = I.shape[1]
    wt = act / max(1, act.sum()) if weight is None else np.where(act, np.asarray(weight, np.float64), 0.0)
    gh, gW, gb = np.zeros((N, H), P.acc), np.zeros((M, H), P.acc), np.zeros(M, P.acc)
    rows = dict(loss=np.zeros(N), loglam=np.zeros(N), clipped=np.zeros(N, bool), certified=np.zeros(N, bool), passes=0)
    BT, mc0 = mc_for(K)
    mc = min(mc or mc0, max(1, M - K))
    stage = BT * M * 4 <= STAGE_BUDGET if stage is None else stage
    idx = np.flatnonzero(act & (wt != 0))
    for r0 in range(0, idx.size, BT):
        rr = idx[r0:r0 + BT]
        hT, IT, n = h[rr], I[rr], rr.size
        Z = np.empty((n, M), P.acc) if stage else None
        m, s, mT, sT, zI, v, R, cmin = _pass1(hT, IT, W, b, tau, P, Z, mc)
        lse = (m + np.log(s)).astype(P.acc)
        with np.errstate(divide="ignore"):
            lseT = (mT + np.log(sT)).astype(P.acc)
        y, lZ, lZt = (np.asarray(a, P.acc)[rr] for a in (yI, logZq, logZtq))
        loss, cI, SQ, QT, tT = D8._cells(zI, y, lZ, lZt, lse, lseT, P)        # D8 (unclipped) result
        f1 = (QT > 0) & (tT >= -1)
        with np.errstate(invalid="ignore"):
            yK = np.where(np.isfinite(y), y, np.inf).min(1)
            lc, le = (yK - lZ).astype(np.float64), (lZt - lZ).astype(np.float64)
            ll = np.full(n, -np.inf) if tau_q is None else (-tau_q - lZ).astype(np.float64)
            ll = np.where(np.log(M - K) + ll > le - 24 * np.log(2), ll, -np.inf)   # floor only if it can matter (L1 <= 2^-23 eps)
            clip = (QT > 0) & np.isfinite(lseT) & ((lZt + mT - lseT > yK) | (lZt + cmin - lseT < ll + lZ))
        ok, Lc, Ac = _solve_candidates(v, R, mT, lse, cmin, lc, ll, le, np.full(n, M - K))
        cert, tlo = clip & ok, np.full(n, -np.inf)
        L, thi = np.where(cert, Lc, 0.0), np.full(n, np.inf)
        thi = np.where(cert, v[np.arange(n), np.maximum(Ac - 1, 0)], thi)          # capped <=> z >= A-th candidate
        lossC, cIC, sh, np_err = np.zeros(n), np.zeros_like(cI), lse.astype(np.float64) - lZ, np.seterr(all="ignore")
        S9, c_, l_ = SQ.astype(np.float64), np.exp(lc), np.where(np.isfinite(ll), np.exp(ll), 0)
        for sel, (zr, capm, flom, Lr, npass, newton) in _clipped_rows(clip, cert, v, Ac, Lc, Z, hT, W, b, tau, P, IT,
                                                                      lse, lc, ll, le):
            rows["passes"] = max(rows["passes"], npass)
            L[sel] = Lr
            if newton:                                                         # Newton rows: exact value thresholds
                thi[sel] = np.where(capm.any(1), np.where(capm, zr, np.inf).min(1), np.inf)
                tlo[sel] = np.where(flom.any(1), np.where(flom, zr, -np.inf).max(1), -np.inf)
            capT, _ = _qphi(lc[sel, None], (zr - yK[sel, None]) - sh[sel, None])
            floT, _ = _qphi(ll[sel, None], (zr + (np.inf if tau_q is None else tau_q)) - sh[sel, None])
            A_, B_ = capm.sum(1), flom.sum(1)
            lef = le[sel] + np.log1p(-(A_ * np.exp(lc[sel]) + B_ * np.exp(ll[sel])) / np.exp(le[sel]))
            freeT, _ = _qphi(lef, -Lr)
            tI = (zI[sel] - y[sel]) - sh[sel, None]
            termI, PmQI = _qphi(y[sel] - lZ[sel, None], tI)
            pI = np.exp(zI[sel] - lse[sel, None])
            zeroI = ~np.isfinite(y[sel])
            lossC[sel] = (np.where(zeroI, pI, termI).sum(1) + np.where(capm, capT, 0).sum(1)
                          + np.where(flom, floT, 0).sum(1) + np.where(A_ + B_ < M - K, freeT, 0))
            pc, fr = np.exp(zr - lse[sel, None]), ~capm & ~flom                # projection (ALG-W4): S = 1 - sum(p - q)
            Pf = np.where(fr, pc, 0).sum(1, dtype=np.float64) if newton else (R[sel] + np.where(
                fr, np.exp(zr - mT[sel, None]), 0).sum(1, dtype=np.float64)) * np.exp(mT[sel] - lse[sel])
            S9[sel] = 1 - (np.where(zeroI, pI, PmQI).sum(1, dtype=np.float64) + np.where(capm, pc - c_[sel, None], 0).sum(1)
                           + np.where(flom, pc - l_[sel, None], 0).sum(1) - np.expm1(Lr) * Pf)
            cIC[sel] = np.where(zeroI, 0, PmQI) + (S9[sel, None] - 1 + zeroI) * pI
        np.seterr(**np_err)
        rows["loss"][rr] = np.where(clip, lossC, loss)
        rows["loglam"][rr], rows["clipped"][rr], rows["certified"][rr] = L, clip, cert
        cI = np.where(clip[:, None], cIC, cI).astype(P.acc)
        c_, l_, g1 = c_.astype(P.acc), l_.astype(P.acc), L <= 1
        w = wt[rr].astype(P.acc)
        for v0 in range(0, M, BV):                                             # pass 2
            for s0 in range(v0, min(v0 + BV, M), BVS_B):
                s1 = min(s0 + BVS_B, v0 + BV, M)
                z, jac = _cap(Z[:, s0:s1] if stage else _logits(hT, W, b, s0, s1, P), tau)
                hit = np.arange(s0, s1)[None, :, None] == IT[:, None, :]
                with np.errstate(over="ignore", invalid="ignore"):
                    pj = np.exp(z - lse[:, None])
                    t8 = np.where(f1[:, None], pj * ((SQ - 1) - np.expm1(-np.where(f1, tT, 0)))[:, None],
                                  SQ[:, None] * pj - np.where(QT > 0, QT, 0)[:, None] * np.exp(z - lseT[:, None]))
                    free = np.where(g1[:, None], pj * ((S9 - 1) - np.expm1(np.where(g1, L, 0)))[:, None],
                                    S9[:, None] * pj - np.exp(z - lse[:, None] + L[:, None]))
                    t9 = np.where(z >= thi[:, None], S9[:, None] * pj - c_[:, None],
                                  np.where(z <= tlo[:, None], S9[:, None] * pj - l_[:, None], free))
                tail = np.where(clip[:, None], t9.astype(P.acc), t8)
                dz = np.where(hit.any(2), np.where(hit, cI[:, None, :], 0).sum(2), tail) * w[:, None]
                du = (dz if jac is None else dz * jac).astype(P.acc)
                gb[s0:s1] += du.sum(0)
                dq = P.op(du)
                for k0 in range(0, H, BH):
                    gh[rr, k0:k0 + BH] += dq @ P.op(W[s0:s1, k0:k0 + BH])
                    gW[s0:s1, k0:k0 + BH] += dq.T @ P.op(hT[:, k0:k0 + BH])
    return float(np.sum(wt * rows["loss"])), gh, gW, gb, rows


def _clipped_rows(clip, cert, v, Ac, Lc, Z, hT, W, b, tau, P, IT, lse, lc, ll, le):
    """Yields (rows, (logits, capped, floored, log lam, passes, newton)): certified rows from the candidates, else Newton."""
    n, mc = v.shape
    if (clip & cert).any():
        sel = np.flatnonzero(clip & cert)
        capm = np.arange(mc)[None, :] < Ac[sel, None]
        yield sel, (v[sel], capm, np.zeros_like(capm), Lc[sel], 0, False)
    if (clip & ~cert).any():
        sel = np.flatnonzero(clip & ~cert)
        u = Z[sel] if Z is not None else np.concatenate(
            [_logits(hT[sel], W, b, s0, min(s0 + BV, W.shape[0]), P) for s0 in range(0, W.shape[0], BV)], 1)
        zr = _cap(u, tau)[0].astype(P.acc)
        tail = ~(np.arange(W.shape[0])[None, :, None] == IT[sel][:, None, :]).any(2)
        Lr, capm, flom, npass = _newton(np.where(tail, zr, -np.inf).astype(np.float64), tail, lse[sel].astype(np.float64),
                                         lc[sel], ll[sel], le[sel])
        yield sel, (np.where(tail, zr, -np.inf), capm, flom, Lr, npass, True)


def cost(N, M, H, K, train=True, stage=None):
    """MACs = D8 (0 extra); per element +1 compare (candidate filter) +1 min in pass 1, +2 compares/selects in pass 2;
    uncertified rows: 2-8 extra staged passes (0 MACs when staged)."""
    c, (BT, mc) = D8.cost(N, M, H, K, train=train, stage=stage), mc_for(K)
    c.update(extra_macs=0, extra_compares=4 * N * M, row_tile=BT, mc=mc, extra_state_bytes_per_row=(mc + 6) * 4)
    return c
