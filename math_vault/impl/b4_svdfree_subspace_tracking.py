"""SVD-free top-k singular subspaces of G (m x n) and warm-started tracking -- drop-in (THM-B4).

    U, V, s, info = topk_subspace(G, k)                       # cold start, Gaussian sketch (fresh OS entropy)
    U, V, s, info = update_subspace(G_new, U_prev, V_prev, k) # warm start after G <- G + dG
    q = iterations_needed(s_k, s_k1, eps0, tol)               # gap guard (subspace iteration rate)

Arithmetic (no binary64 anywhere; G is binary32, every big contraction has (1,8,7) operands):
  coarse  G@V, G.T@U: 2-slice per-entry split hi*hi + hi*lo + lo*hi (3 GEMMs), binary32 acc, err ~2^-16 |G||V|.
  fine    G@V, G.T@U: S-slice block-fixed-point split (unit 2^(e_blk-8-9i) per 256x256 block of G / 256-row block
          of each column of V, U), pairs i+j <= S-1 (S(S+1)/2 GEMMs); every 256-long K-tile product is EXACT in
          binary32 (2^8 * 2^8 * 256 = 2^24), tiles/pairs summed in binary32 double-float: err ~(S+1)2^(1-9S)|G||V|.
  Gram / basis products    : coarse: 3-slice per-entry split (6 GEMMs, = binary32 GEMM); fine Gram: exact tiles.
  small l x l in binary32  : Cholesky + triangular inverse (shifted CholeskyQR3 on power-of-2 column-scaled blocks),
                             RR by sgesdd (coarse) / one-sided Jacobi (fine: relative accuracy on graded R).
info['est']: first-order sin-theta estimate from the compensated residual G V - U S (not a certificate).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b1_noise_penalised_minimax_chains import rn_1_8_7  # noqa: E402  (shared drop-in rounding primitive)

f32, U32 = np.float32, 2.0 ** -24
TM, TN, TK = 128, 64, 256      # SRAM/tile: TM*TK*2 + TK*TN*2 + 3*TM*TN*4 = 196608 B = 192 KiB
P_OVERSAMPLE = 16              # l = k + max(P_OVERSAMPLE, k)
S_MIN, S_MAX, MAX_ITER = 3, 6, 200   # fine-phase slice range (S=4 -> 10 GEMMs per contraction), iteration cap


def iterations_needed(s_k, s_k1, eps0=1.0, tol=1e-6):
    """Worst-case (no oversampling gain) subspace-iteration count: eps0 * (s_k1/s_k)^(2q) <= tol."""
    rho = (float(s_k1) / float(s_k)) ** 2 if s_k > 0 else 1.0
    return MAX_ITER if rho >= 1.0 else min(MAX_ITER, int(np.ceil(np.log(tol / max(eps0, tol)) / np.log(rho))))


def _two_sum(a, b):
    s = a + b
    return s, (a - (s - (s - a))) + (b - (s - a))


def _two_prod(a, b):                                   # Dekker TwoProduct in binary32 (Veltkamp 12+12 split)
    ca, cb, p = f32(4097.0) * a, f32(4097.0) * b, a * b
    ah, bh = ca - (ca - a), cb - (cb - b)
    return p, ((ah * bh - p) + ah * (b - bh) + (a - ah) * bh) + (a - ah) * (b - bh)


def _slices(A, s, br, bc):
    """Block-fixed-point split: entries of slice i in a br x bc block are ints in [-256, 256] times the block unit
    2^(e-8-9i), e = frexp exponent of the block max => exactly (1,8,7); |A - sum| <= 2^(1-9s) blockmax."""
    r, c = A.shape
    P = np.zeros((-(-r // br) * br, -(-c // bc) * bc), f32)
    P[:r, :c] = A
    blk = np.abs(P).reshape(P.shape[0] // br, br, P.shape[1] // bc, bc).max(axis=(1, 3))
    unit = np.ldexp(np.ones_like(blk), np.frexp(blk)[1] - 8).astype(f32)
    unit = np.repeat(np.repeat(unit, br, 0), bc, 1)
    out, R = [], P
    for _ in range(s):
        unit = np.maximum(unit, f32(2.0 ** -126))      # documented underflow guard (blocks < 2^-90 max|G|)
        S = rn_1_8_7(np.rint(R / unit) * unit)         # identity cast: value is (1,8,7)-exact
        out.append(S)
        R = R - S                                      # exact (Sterbenz)
        unit = unit * f32(2.0 ** -9)
    return out


def _mm_fine(As, Bs, rows, cols):
    """sum_{i+j<S} As[i] @ Bs[j], explicit (TM, TN) output tiles; the K-tile loop runs over exact binary32 tile
    products (batched matmul over the tile axis) accumulated in double-float.  Returns (hi, lo)."""
    s, (Mp, Kp), L = len(As), As[0].shape, Bs[0].shape[1]
    nk = Kp // TK
    hi, lo = np.zeros((Mp, L), f32), np.zeros((Mp, L), f32)
    for i0 in range(0, Mp, TM):
        for j0 in range(0, L, TN):
            h = np.zeros((min(TM, Mp - i0), min(TN, L - j0)), f32)
            e = np.zeros_like(h)
            for a in range(s):
                At = As[a][i0:i0 + TM].reshape(-1, nk, TK).transpose(1, 0, 2)
                for b in range(s - a):
                    C = np.matmul(At, Bs[b][:, j0:j0 + TN].reshape(nk, TK, -1))
                    for t in range(nk):
                        h, err = _two_sum(h, C[t])
                        e += err
            hh = h + e
            hi[i0:i0 + TM, j0:j0 + TN], lo[i0:i0 + TM, j0:j0 + TN] = hh, e - (hh - h)
    return hi[:rows, :cols], lo[:rows, :cols]


def _mm32(A, B):
    """Binary32-accurate product from (1,8,7) GEMMs: 3x3 per-entry split, pairs i+j <= 2, binary32 accumulation."""
    a, b = [], []
    for x, o in ((f32(A), a), (f32(B), b)):            # exact 3-slice per-entry split of binary32 operands
        for _ in range(3):
            o.append(rn_1_8_7(x))
            x = x - o[-1]
    out = np.zeros((A.shape[0], B.shape[1]), f32)
    for i, j in ((2, 0), (1, 1), (0, 2), (1, 0), (0, 1), (0, 0)):
        out += np.matmul(a[i], b[j], dtype=f32)
    return out


def _tslices(Q, s):                                     # slices of (Q^T, Q) for the exact-tile Gram
    Qs = _slices(Q, s, TK, 1)
    return [np.ascontiguousarray(x.T) for x in Qs], Qs


def _orth(Y, gram):
    """Shifted CholeskyQR3 on the power-of-2 column-scaled block: Y = Q R, Q^T Q = I + O(u32).  If the block is
    numerically rank deficient (Cholesky fails), null directions are refilled with Gaussian columns and R = Q^T Y."""
    m, l = Y.shape
    d = np.sqrt(np.sum(Y * Y, axis=0, dtype=f32))
    d = np.where(d > 0, np.ldexp(f32(1), np.frexp(d)[1]), f32(1)).astype(f32)
    Q, R = (Y / d).astype(f32), np.eye(l, dtype=f32)
    shift = f32(11 * (m * l + l * (l + 1)) * U32) * np.sum(Q * Q, dtype=f32)
    try:
        for it in range(3):
            W = gram(Q)
            W = (W + W.T) * f32(0.5) + (shift * np.eye(l, dtype=f32) if it == 0 else 0)
            C = np.linalg.cholesky(W.astype(f32)).T
            Q = _mm32(Q, np.linalg.inv(C).astype(f32))
            R = (C @ R).astype(f32)
        return Q, R * d[None, :]
    except np.linalg.LinAlgError:
        lam, Z = np.linalg.eigh(gram((Y / d).astype(f32)))   # binary32 eigh, l x l
        Y2 = _mm32(Y / d, Z)
        bad = lam < 64 * l * U32 * lam.max()
        Y2[:, bad] = np.random.default_rng(l).standard_normal((m, int(bad.sum()))).astype(f32)
        Q = _orth(Y2, gram)[0]
        return Q, _mm32(Q.T, Y)


def _jacobi_svd(B, sweeps=10, tol=f32(U32 / 8)):
    """One-sided (Hestenes) Jacobi in binary32, parallel round-robin order: B = W diag(s) X^T."""
    n = B.shape[1]
    ne = n + (n % 2)
    A, X, idx = np.pad(B, ((0, 0), (0, ne - n))).astype(f32), np.eye(ne, dtype=f32), np.arange(ne)
    for _ in range(sweeps):
        moved = 0
        for _r in range(ne - 1):
            p, q = idx[: ne // 2], idx[ne // 2:][::-1]
            a, b, c = (A[:, p] ** 2).sum(0), (A[:, q] ** 2).sum(0), (A[:, p] * A[:, q]).sum(0)
            rot = np.abs(c) > tol * np.sqrt(a * b)
            if rot.any():
                z = (b - a) / (2 * np.where(rot, c, f32(1)))
                t = np.where(z == 0, f32(1), np.sign(z) / (np.abs(z) + np.sqrt(1 + z * z))) * rot
                cs = (1 / np.sqrt(1 + t * t)).astype(f32)
                sn = (cs * t).astype(f32)
                for M in (A, X):
                    mp, mq = M[:, p].copy(), M[:, q].copy()
                    M[:, p], M[:, q] = cs * mp - sn * mq, sn * mp + cs * mq
                moved += int(rot.sum())
            idx = np.concatenate((idx[:1], np.roll(idx[1:], 1)))
        if moved == 0:
            break
    s = np.sqrt((A * A).sum(0))
    o = np.argsort(-s)[:n]
    return (A[:, o] / np.where(s[o] > 0, s[o], 1)).astype(f32), s[o].astype(f32), X[:n][:, o].T


def _estimate(Y, Ylo, U, s, k):
    """First-order sin-theta estimate from the compensated residual r_j = G v_j - s_j u_j (j <= k)."""
    p, plo = _two_prod(U, s[None, :])
    r = (Y - p) + (Ylo - plo)
    C = _mm32(U.T, r)
    out = r - _mm32(U, C)
    d_in = s[None, :k] - s[k:, None]
    t_in = np.sum((C[k:, :k] / np.where(d_in > 0, d_in, f32(1e-30))) ** 2)
    t_out = np.sum(np.sum(out[:, :k] ** 2, 0) / np.maximum(s[:k] - s[-1], f32(1e-30)) ** 2)
    return float(np.sqrt(t_in + t_out))


def choose_slices(fro, s_k, rho, tol):
    """Fine-phase slice guard: (S+1) 2^(1-9S) * 64 ||G||_F / (s_k (1-rho)) <= tol, clipped to [S_MIN, S_MAX]."""
    need = 64 * fro / max(s_k, 1e-30) / (tol * max(1 - rho, 1e-3))
    return int(np.clip(np.ceil((1 + np.log2(need)) / 9), S_MIN, S_MAX))


def _run(G, V, k, tol, max_iter, s_fixed, warm):
    G = np.asarray(G, f32)
    (m, n), l = G.shape, V.shape[1]
    sc = f32(np.ldexp(1.0, -int(np.frexp(np.abs(G).max())[1]))) if np.any(G) else f32(1)
    G = G * sc                                          # exact power-of-2 normalisation
    gh = rn_1_8_7(G)
    gl = rn_1_8_7(np.asarray(G, np.float32) - gh)      # 2-slice split (coarse phase)
    ght, glt = np.ascontiguousarray(gh.T), np.ascontiguousarray(gl.T)
    fro = float(np.sqrt(np.sum(G * G, dtype=f32)))
    U = S = Gs = None
    fine, ns, hist, gemm, it_c = warm, s_fixed or 4, [], 0.0, 0

    def mm(left, X):                                    # G @ X (left) or G.T @ X: (hi, lo)
        nonlocal Gs, gemm
        if not fine:
            a, b = (gh, gl) if left else (ght, glt)
            gemm += 6.0 * m * n * l
            return a @ X + (a @ rn_1_8_7(X - rn_1_8_7(X)) + b @ rn_1_8_7(X)), f32(0)
        if Gs is None or len(Gs[0]) != ns:
            sl = _slices(G, ns, TK, TK)
            Gs = (sl, [np.ascontiguousarray(x.T) for x in sl])
        gemm += m * n * l * ns * (ns + 1.0)
        return _mm_fine(Gs[0 if left else 1], _slices(X, ns, TK, 1), m if left else n, l)

    for it in range(max_iter):
        Y, Ylo = mm(True, V)
        if S is not None:
            hist.append(_estimate(Y, Ylo, U, S, k))
            rho = float(min(1.0, (S[-1] / max(S[k - 1], 1e-30)) ** 2))
            stall = len(hist) > 3 and hist[-1] > min(hist[-4:-1]) * (1 + rho) / 2
            if fine and (hist[-1] <= tol / 4 or (stall and it - it_c > 3)):
                break
            ns_new = s_fixed or choose_slices(fro, float(S[k - 1]), rho, tol)
            if not fine and (stall or hist[-1] < 64 * 2.0 ** -16 * fro / max(float(S[k - 1]), 1e-30)):
                fine, it_c, ns = True, it, ns_new       # coarse -> fine switch
                Y, Ylo = mm(True, V)
            elif fine and ns_new > ns:
                ns = ns_new
                Y, Ylo = mm(True, V)
        gram = (lambda Q: _mm_fine(*_tslices(Q, ns), l, l)[0]) if fine else (lambda Q: _mm32(Q.T, Q))
        U, R = _orth(Y, gram)                           # Y = U R; RR: R = W diag X^T (U^T G V = R)
        W, _, Xt = (_jacobi_svd if fine else np.linalg.svd)(R)
        U, V = _mm32(U, W), _mm32(V, Xt.T)
        V, R = _orth(mm(False, U)[0], gram)             # G^T U = V R; RR -> G^T U = V diag(S)
        W, S, Xt = (_jacobi_svd if fine else np.linalg.svd)(R)
        V, U = _mm32(V, W), _mm32(U, Xt.T)
    est = hist[-1] if hist else float("inf")           # (U, V, S) returned are the ones est was computed for
    info = dict(iters=len(hist) + 1, iters_coarse=it_c, slices=ns if fine else 0, est=est, certified=est <= tol,
                est_hist=hist, sigma=(S / sc).astype(f32), U_block=U, V_block=V, gemm_flops_187=gemm,
                q_guard=iterations_needed(S[k - 1], S[k], 1.0, tol))
    return U[:, :k], V[:, :k], (S[:k] / sc).astype(f32), info


def _block(n, k, l_max, p, seed):                       # Gaussian n x l, l = k + p (default p = max(16, k))
    return np.random.default_rng(seed).standard_normal((n, min(k + (max(P_OVERSAMPLE, k) if p is None else p),
                                                                l_max))).astype(f32)


def topk_subspace(G, k, p=None, tol=1e-6, max_iter=MAX_ITER, seed=None, slices=None):
    """Cold start: Gaussian right sketch, l = k + p columns (default p = max(16, k)); seed=None: OS entropy."""
    return _run(G, _block(np.shape(G)[1], k, np.shape(G)[0], p, seed), k, tol, max_iter, slices, False)


def update_subspace(G_new, U_prev, V_prev, k=None, p=None, tol=1e-6, max_iter=MAX_ITER, seed=None, slices=None):
    """Warm start (fine phase from iteration 0) from the previous right block; pass info['V_block'] to keep the
    oversampled columns (extra columns are Gaussian).  U_prev is accepted for API symmetry (G V_prev re-derives it).
    UNPROBED (kill B4-K4): certified=True can be false here; use subspace_probe.update_subspace_probed in production."""
    k = k or V_prev.shape[1]
    V0 = _block(np.shape(G_new)[1], k, np.shape(G_new)[0], p, seed)
    c = min(V0.shape[1], V_prev.shape[1])
    V0[:, :c] = V_prev[:, :c]
    return _run(G_new, V0, k, tol, max_iter, slices, True)
