"""THM-B4 engine shared by THM-B10 / THM-B12 / THM-B14 / the probe -- drop-in helper (B4's arithmetic unchanged).

    E = Engine(G, ns, fine)          # B4's products on the power-of-2 normalised G, bit-identical to B4._run + counters
    U, S, V, hist, it_c, done = b4_loop(E, U, S, V, k, tol, it0, max_iter, s_fixed, hist, it_c)  # B4's loop body
    U, V, S = half_right(E, Z, U)    # B4's G^T half-step (CholQR3 + RR) on Z = G^T U
    hi, lo = mm_fine(As, Bs, rows, cols); W, s, Xt = jacobi_svd(R)   # = B4._mm_fine / B4._jacobi_svd bit-for-bit

A run that only calls b4_loop reproduces B4.topk_subspace / B4.update_subspace bit-for-bit (products, estimates,
decisions, gemm_flops_187).  Tiles, slicing and accumulation: see impl/b4_svdfree_subspace_tracking.py.  mm_fine and
jacobi_svd are the same binary32 operations per entry with less interpreter overhead (1.45x / 1.1-1.7x in numpy).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b4_svdfree_subspace_tracking import (TK, U32, _estimate, _mm32, _orth, _slices, _two_sum,  # noqa: E402
                                          choose_slices, f32, rn_1_8_7)

_SCHED = {}


def mm_fine(As, Bs, rows, cols):
    """B4._mm_fine bit-for-bit, batched over its (TM, TN) output tiles: every 256-long K-tile product of block-fixed-
    point slices is EXACT in binary32 (|sum| <= 2^24 units), so it does not depend on the tiling; the per-entry
    double-float accumulation order (pairs a, b, then K-tiles t) is B4's.  The tile loop nest to port is B4's."""
    s, (Mp, Kp), L = len(As), As[0].shape, Bs[0].shape[1]
    nk = Kp // TK
    h, e = np.zeros((Mp, L), f32), np.zeros((Mp, L), f32)
    for a in range(s):
        At = As[a].reshape(Mp, nk, TK).transpose(1, 0, 2)
        for b in range(s - a):
            C = np.matmul(At, Bs[b].reshape(nk, TK, L))
            for t in range(nk):
                h, err = _two_sum(h, C[t])
                e += err
    hh = h + e
    return hh[:rows, :cols], (e - (hh - h))[:rows, :cols]


def _schedule(ne):                                      # B4 _jacobi_svd's parallel round-robin pairs, precomputed
    if ne not in _SCHED:
        idx, out = np.arange(ne), []
        for _ in range(ne - 1):
            out.append((idx[: ne // 2].copy(), idx[ne // 2:][::-1].copy()))
            idx = np.concatenate((idx[:1], np.roll(idx[1:], 1)))
        _SCHED[ne] = out
    return _SCHED[ne]


def jacobi_svd(B, sweeps=10, tol=f32(U32 / 8)):
    """B4._jacobi_svd bit-for-bit (same pairs, same binary32 operations per entry): pair schedule precomputed, A and X
    rotated as one stacked array (1.1-1.7x faster at l = 32 / 20)."""
    m, n = B.shape
    ne = n + (n % 2)
    M = np.zeros((m + ne, ne), f32)
    M[:m, :n], M[m:] = B, np.eye(ne, dtype=f32)
    A = M[:m]
    for _ in range(sweeps):
        moved = 0
        for p, q in _schedule(ne):
            Ap, Aq = A[:, p], A[:, q]
            a, b, c = (Ap ** 2).sum(0), (Aq ** 2).sum(0), (Ap * Aq).sum(0)
            rot = np.abs(c) > tol * np.sqrt(a * b)
            if rot.any():
                z = (b - a) / (2 * np.where(rot, c, f32(1)))
                t = np.where(z == 0, f32(1), np.sign(z) / (np.abs(z) + np.sqrt(1 + z * z))) * rot
                cs = (1 / np.sqrt(1 + t * t)).astype(f32)
                sn = (cs * t).astype(f32)
                mp, mq = M[:, p], M[:, q]
                M[:, p], M[:, q] = cs * mp - sn * mq, sn * mp + cs * mq
                moved += int(rot.sum())
        if moved == 0:
            break
    s = np.sqrt((A * A).sum(0))
    o = np.argsort(-s)[:n]
    return (A[:, o] / np.where(s[o] > 0, s[o], 1)).astype(f32), s[o].astype(f32), M[m:][:n][:, o].T


class Engine:
    """THM-B4 arithmetic on the power-of-2 normalised G (bit-identical to B4._run's mm/gram) + product counters."""
    def __init__(self, G, ns, fine):
        G = np.asarray(G, f32)
        (self.m, self.n), self.ns, self.fine = G.shape, ns, fine
        self.sc = f32(np.ldexp(1.0, -int(np.frexp(np.abs(G).max())[1]))) if np.any(G) else f32(1)
        self.G = G * self.sc                            # exact power-of-2 normalisation
        gh = rn_1_8_7(self.G)
        gl = rn_1_8_7(self.G - gh)                      # 2-slice split (coarse phase)
        self.co = ((gh, gl), (np.ascontiguousarray(gh.T), np.ascontiguousarray(gl.T)))
        self.fro = float(np.sqrt(np.sum(self.G * self.G, dtype=f32)))
        self.Gs, self.gemm, self.pf, self.pc, self.tiles = None, 0.0, 0, 0, 0

    def mm(self, left, Q):                              # G @ Q (left) or G.T @ Q: (hi, lo)
        m, n, L, ns = self.m, self.n, Q.shape[1], self.ns
        if not self.fine:
            a, b = self.co[0 if left else 1]
            self.gemm, self.pc = self.gemm + 6.0 * m * n * L, self.pc + 1
            return a @ Q + (a @ rn_1_8_7(Q - rn_1_8_7(Q)) + b @ rn_1_8_7(Q)), f32(0)
        if self.Gs is None or len(self.Gs[0]) != ns:
            sl = _slices(self.G, ns, TK, TK)
            self.Gs = (sl, [np.ascontiguousarray(x.T) for x in sl])
        self.gemm += m * n * L * ns * (ns + 1.0)
        self.pf, self.tiles = self.pf + 1, self.tiles + ns * (ns + 1) // 2
        return mm_fine(self.Gs[0 if left else 1], _slices(Q, ns, TK, 1), m if left else n, L)

    def gram(self, Q):                                  # Q^T Q: exact tiles (fine) / binary32-accurate (coarse)
        if not self.fine:
            return _mm32(Q.T, Q)
        Qs = _slices(Q, self.ns, TK, 1)
        return mm_fine([np.ascontiguousarray(x.T) for x in Qs], Qs, Q.shape[1], Q.shape[1])[0]

    def svd(self, R):
        return (jacobi_svd if self.fine else np.linalg.svd)(R)

    def thr(self, s_k):                                 # B4's coarse -> fine threshold 64 2^-16 ||G||_F / s_k
        return 64 * 2.0 ** -16 * self.fro / max(s_k, 1e-30)

    def slice_rule(self, s_k, rho, tol, est):           # fine-phase S for the Chebyshev degrees (hook: THM-B12)
        return choose_slices(self.fro, s_k, rho, tol)


def half_right(E, Z, U):                                # B4's G^T half-step: V R = CholQR3(Z = G^T U), RR
    V, R = _orth(Z, E.gram)
    W, S, Xt = E.svd(R)
    return _mm32(U, Xt.T), _mm32(V, W), S


def b4_loop(E, U, S, V, k, tol, it0, max_iter, s_fixed, hist, it_c):
    """THM-B4 _run's loop body verbatim from iteration it0 with state (U, S, V) (S = None: iteration 0, no estimate):
    same products, estimates, stop / coarse -> fine / slice decisions.  Returns (U, S, V, hist, it_c, done):
    done = B4's stop rule fired (U, S, V are then the triplet the last estimate was computed for)."""
    for it in range(it0, max_iter):
        Y, Ylo = E.mm(True, V)
        if S is not None:
            hist.append(_estimate(Y, Ylo, U, S, k))
            rho = float(min(1.0, (S[-1] / max(S[k - 1], 1e-30)) ** 2))
            stall = len(hist) > 3 and hist[-1] > min(hist[-4:-1]) * (1 + rho) / 2
            if E.fine and (hist[-1] <= tol / 4 or (stall and it - it_c > 3)):
                return U, S, V, hist, it_c, True
            ns_new = s_fixed or choose_slices(E.fro, float(S[k - 1]), rho, tol)
            if not E.fine and (stall or hist[-1] < E.thr(float(S[k - 1]))):
                E.fine, it_c, E.ns = True, it, ns_new
                Y, Ylo = E.mm(True, V)
            elif E.fine and ns_new > E.ns:
                E.ns = ns_new
                Y, Ylo = E.mm(True, V)
        U, R = _orth(Y, E.gram)
        W, _, Xt = E.svd(R)
        U, V = _mm32(U, W), _mm32(V, Xt.T)
        U, V, S = half_right(E, E.mm(False, U)[0], U)
    return U, S, V, hist, it_c, False
