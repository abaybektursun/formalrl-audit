"""
Gate-2 verification for THM-B3 (polar factor under double-sided subspace nulling).

    OMP_NUM_THREADS=1 python -m pytest -q verify/test_thm_b3_polar_double_sided_nulling.py

Part I  (exact algebra, claims T1..T8 of theorems/THM-B3-polar-double-sided-nulling.md): binary64
        identities < 1e-11, 6th-order finite differences < 1e-10, 50-digit mpmath, exact SymPy,
        instrumented GEMM counts = closed-form FLOPs, N = 1024..32768 table consistency.
Part II (finite precision, claims FP1..FP3): the (1,8,7)-operand / binary32-accumulate engine of
        verify/float_formats.py -- reduced-coordinate chains keep the nulling exact and inherit the
        certified B1 orthogonality bound; ambient-coordinate chains repel the nulled directions.

Conventions: G is m x n (m <= n); Uk (m x k), Vk (n x k) orthonormal, k < m;
PU = I - Uk Uk^T, PV = I - Vk Vk^T, Gt = PU G PV, H = Up^T G Vp, Qt = Polar(Gt).
A float64 SVD is used only as an oracle.  TOL = 1e-11 for every identity.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

TOL = 1e-11       # every algebraic identity
FD_TOL = 1e-10    # 6th-order central finite differences, h = 1e-3
FD_H = 1e-3
LEDGER = {}


def amax(a):
    """max |a_ij| (0 for an empty array)."""
    a = np.asarray(a)
    return float(np.abs(a).max()) if a.size else 0.0


def rec(key, err):
    """Record the max error seen for a claim and return it."""
    err = float(err)
    LEDGER[key] = max(LEDGER.get(key, 0.0), err)
    return err


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def orth(rng, n, k):
    q, _ = np.linalg.qr(rng.standard_normal((n, k)))
    return q


def orth_of(M):
    q, _ = np.linalg.qr(M)
    return q


def complement(U):
    n, k = U.shape
    q, _ = np.linalg.qr(U, mode="complete")
    return q[:, k:]


def svd_full(M):
    return np.linalg.svd(M, full_matrices=True)


def polar(M, scale=None):
    """Polar(M) := U_r V_r^T over the nonzero singular values.  Returns (Q, s, r).
    `scale` is the magnitude of the data M was built from (so that a matrix that
    is zero up to rounding is recognised as having rank 0)."""
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    if scale is None:
        scale = s[0] if s.size and s[0] > 0 else 1.0
    r = int((s > 1e-12 * scale).sum())
    return U[:, :r] @ Vt[:r], s, r


def nuc(M):
    return float(np.linalg.svd(M, compute_uv=False).sum())


def psd_sqrt(A):
    w, W = np.linalg.eigh((A + A.T) / 2)
    return (W * np.sqrt(np.clip(w, 0, None))) @ W.T


def with_spectrum(rng, m, n, s):
    A = orth(rng, m, m)
    B = orth(rng, n, m)
    return (A * np.asarray(s)) @ B.T, A, B


class Inst:
    """A nulling instance with all derived objects."""

    def __init__(self, G, Uk, Vk):
        self.G, self.Uk, self.Vk = G, Uk, Vk
        self.m, self.n = G.shape
        self.k = Uk.shape[1]
        self.PU = np.eye(self.m) - Uk @ Uk.T
        self.PV = np.eye(self.n) - Vk @ Vk.T
        self.Up, self.Vp = complement(Uk), complement(Vk)
        self.Gt = self.PU @ G @ self.PV
        self.H = self.Up.T @ G @ self.Vp
        self.scale = np.linalg.norm(G, 2)
        self.Qt, self.sGt, self.rGt = polar(self.Gt, self.scale)
        self.QH, self.sH, self.r = polar(self.H, self.scale)


def generic(rng, m, n, k):
    return Inst(rng.standard_normal((m, n)), orth(rng, m, k), orth(rng, n, k))


def rank_deficient(rng, m, n, k, d=1):
    """H loses rank d: Vk contains d vectors of row(PU G)."""
    G = rng.standard_normal((m, n))
    Uk = orth(rng, m, k)
    Up = complement(Uk)
    bad = G.T @ Up @ rng.standard_normal((m - k, d))
    Vk = orth_of(np.hstack([bad, rng.standard_normal((n, k - d))]))
    return Inst(G, Uk, Vk)


def vk_in_rowspace(rng, m, n, k):
    G = rng.standard_normal((m, n))
    return Inst(G, orth(rng, m, k), orth_of(G.T @ rng.standard_normal((m, k))))


def singular_subspaces(rng, m, n, k, idx_u=None, idx_v=None):
    s = np.sort(rng.uniform(0.3, 2.0, m))[::-1]
    G, A, B = with_spectrum(rng, m, n, s)
    idx_u = list(range(k)) if idx_u is None else idx_u
    idx_v = idx_u if idx_v is None else idx_v
    return Inst(G, A[:, idx_u].copy(), B[:, idx_v].copy()), s, A, B


SHAPES = [(6, 9, 2), (8, 8, 3), (7, 12, 1), (6, 10, 5), (12, 30, 4), (9, 9, 8), (10, 13, 5)]


def all_instances(seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for (m, n, k) in SHAPES:
        out.append(("generic", generic(rng, m, n, k)))
        out.append(("rankdef", rank_deficient(rng, m, n, k, d=1)))
        out.append(("vk_in_row", vk_in_rowspace(rng, m, n, k)))
        out.append(("sing_sub", singular_subspaces(rng, m, n, k)[0]))
    out.append(("rankdef2", rank_deficient(rng, 9, 14, 3, d=2)))
    out.append(("explicit_zero", Inst(np.eye(2, 3), np.eye(2)[:, :1], np.eye(3)[:, 1:2])))
    return out


# --------------------------------------------------------------------------
# T1  reduction      Polar(PU G PV) = Up Polar(H) Vp^T
# --------------------------------------------------------------------------
def test_T1_reduction():
    for name, I in all_instances(1):
        lifted = I.Up @ I.QH @ I.Vp.T
        assert rec("T1 Polar(Gt)=Up Polar(H) Vp^T", amax(I.Qt - lifted)) < TOL, name
        assert I.rGt == I.r
        # compact-SVD lift: the nonzero singular values of Gt and H coincide
        assert rec("T1 sigma(Gt)=sigma(H)", amax(I.sGt[: I.r] - I.sH[: I.r])) < TOL
    # explicit zero example: G = [I2 0] has full row rank yet Gt = 0, Polar = 0
    I = all_instances(1)[-1][1]
    assert I.r == 0 and amax(I.Qt) == 0.0 and np.linalg.matrix_rank(I.G) == 2


def test_T1_ill_conditioned_characterisation():
    """kappa(H) up to 1e8: compare through the well-conditioned characterisation
    (Z partial isometry, Gt Z^T symmetric PSD, ranges match) instead of the
    ill-conditioned value of Polar itself."""
    rng = np.random.default_rng(11)
    for kappa in (1.0, 1e4, 1e8):
        m, n, k = 10, 16, 3
        G, _, _ = with_spectrum(rng, m, n, np.geomspace(1.0, 1.0 / kappa, m))
        I = Inst(G, orth(rng, m, k), orth(rng, n, k))
        Z = I.Up @ I.QH @ I.Vp.T
        assert rec("T1 kappa<=1e8: Z Z^T = PU", amax(Z @ Z.T - I.PU)) < TOL
        P = I.Gt @ Z.T
        assert rec("T1 kappa<=1e8: Gt Z^T symmetric", amax(P - P.T)) < TOL
        assert np.linalg.eigvalsh((P + P.T) / 2).min() > -TOL
        assert rec("T1 kappa<=1e8: Gt = (Gt Z^T) Z", amax(P @ Z - I.Gt)) < TOL


# --------------------------------------------------------------------------
# T2  spectrum, exact nulling, rank formula, sigma_min bound
# --------------------------------------------------------------------------
def test_T2_spectrum_and_rank():
    for name, I in all_instances(2):
        assert rec("T2 Uk^T Qt = 0", amax(I.Uk.T @ I.Qt)) < TOL
        assert rec("T2 Qt Vk = 0", amax(I.Qt @ I.Vk)) < TOL
        s = np.linalg.svd(I.Qt, compute_uv=False)
        target = np.r_[np.ones(I.r), np.zeros(I.m - I.r)]
        assert rec("T2 sigma(Qt) in {1^r,0^(m-r)}", amax(s - target)) < TOL, name
        # rank(H) = rank(PU G) - dim( row(PU G) cap range(Vk) )
        row = np.linalg.svd(I.PU @ I.G, full_matrices=False)[2][: np.linalg.matrix_rank(I.PU @ I.G)].T
        cosines = np.linalg.svd(row.T @ I.Vk, compute_uv=False)
        dim_cap = int((cosines > 1 - 1e-9).sum())
        assert I.r == row.shape[1] - dim_cap, name
        if name == "generic":
            assert I.r == I.m - I.k
        if name == "rankdef":
            assert I.r == I.m - I.k - 1 and np.linalg.matrix_rank(I.G) == I.m
        if name == "rankdef2":
            assert I.r == I.m - I.k - 2
    # at most k of the m-k singular values of H can vanish: rank(H) >= m - 2k
    rng = np.random.default_rng(3)
    for (m, n, k) in [(9, 12, 2), (8, 8, 3), (7, 9, 3)]:
        I = rank_deficient(rng, m, n, k, d=k)
        assert I.r == m - 2 * k and np.linalg.matrix_rank(I.G) == m


def test_T2_sigma_min_bound():
    """sigma_min(H) >= sigma_m(G) * sqrt(1 - ||Q Vk||_2^2),   Q = Polar(G)."""
    rng = np.random.default_rng(4)
    worst = np.inf
    for _ in range(40):
        m, n, k = [(6, 9, 2), (8, 20, 3), (5, 6, 1), (9, 30, 6)][rng.integers(4)]
        I = generic(rng, m, n, k)
        Q, sG, _ = polar(I.G)
        lower = sG[-1] * np.sqrt(max(0.0, 1 - np.linalg.norm(Q @ I.Vk, 2) ** 2))
        worst = min(worst, I.sH[I.m - I.k - 1] - lower)
        assert I.sH[I.m - I.k - 1] >= lower - TOL
    # sharpness: Vk orthogonal to row(G) and Uk = bottom left singular vectors
    s = np.array([3.0, 2.0, 1.5, 1.0, 0.5])
    G, A, B = with_spectrum(rng, 5, 9, s)
    Vk = orth_of((np.eye(9) - B @ B.T) @ rng.standard_normal((9, 2)))
    I = Inst(G, A[:, :2].copy(), Vk)
    Q, sG, _ = polar(G)
    lower = sG[-1] * np.sqrt(1 - np.linalg.norm(Q @ Vk, 2) ** 2)
    assert rec("T2 sigma_min bound attained", abs(I.sH[I.m - I.k - 1] - lower)) < TOL


# --------------------------------------------------------------------------
# T3  variational characterisation and constrained Procrustes
# --------------------------------------------------------------------------
def test_T3_variational():
    rng = np.random.default_rng(5)
    for name, I in all_instances(5):
        p, q = I.m - I.k, I.n - I.k
        best = float(np.sum(I.G * I.Qt))
        assert rec("T3 <G,Qt> = ||Gt||_*", abs(best - nuc(I.Gt)) / max(1.0, nuc(I.Gt))) < TOL, name
        for _ in range(6):  # random feasible contractions never beat it
            Zr = rng.standard_normal((p, q))
            Zr /= np.linalg.norm(Zr, 2) * rng.uniform(1.0, 1.5)
            Qf = I.Up @ Zr @ I.Vp.T
            assert np.sum(I.G * Qf) <= best + TOL
        for _ in range(3):  # extreme feasible points (partial isometries of rank m-k)
            Qf = I.Up @ polar(rng.standard_normal((p, q)))[0] @ I.Vp.T
            assert np.sum(I.G * Qf) <= best + TOL
        # maximiser set  Qt + Up A_perp C B_perp^T Vp^T, ||C|| <= 1
        A, s, Bt = svd_full(I.H)
        Ap, Bp = A[:, I.r:], Bt[I.r:].T
        if I.r < p:
            C = rng.standard_normal((p - I.r, q - I.r))
            C /= np.linalg.norm(C, 2)
            Qalt = I.Qt + I.Up @ Ap @ C @ Bp.T @ I.Vp.T
            assert np.linalg.norm(Qalt, 2) <= 1 + TOL
            assert rec("T3 non-unique maximiser attains", abs(np.sum(I.G * Qalt) - best)) < TOL
            assert np.linalg.norm(Qalt - I.Qt) > 0.5  # genuinely different
        else:
            # uniqueness, quantitatively (quadratic growth):
            #   <G,Qt> - <G,Q> >= (sigma_min(H)/2) ||Q - Qt||_F^2  for every feasible Q
            smin = I.sH[p - 1]
            for _ in range(8):
                Zr = I.QH + rng.uniform(0.01, 1.0) * rng.standard_normal((p, q))
                Zr /= max(1.0, np.linalg.norm(Zr, 2))
                Qf = I.Up @ Zr @ I.Vp.T
                slack = (best - np.sum(I.G * Qf)) - 0.5 * smin * np.linalg.norm(Qf - I.Qt) ** 2
                assert slack >= -TOL * max(1.0, best), name


def test_T3_procrustes():
    rng = np.random.default_rng(6)
    # (a) full row rank H: Qt is THE nearest rank-(m-k) constrained partial isometry
    I = generic(rng, 7, 11, 2)
    p, q = I.m - I.k, I.n - I.k
    d0 = np.linalg.norm(I.G - I.Qt) ** 2
    formula = np.linalg.norm(I.G) ** 2 - 2 * nuc(I.Gt) + p
    assert rec("T3 Procrustes distance formula", abs(d0 - formula) / formula) < TOL
    for _ in range(50):
        W = polar(I.QH + 0.3 * rng.standard_normal((p, q)))[0]
        assert np.linalg.norm(I.G - I.Up @ W @ I.Vp.T) ** 2 >= d0 - TOL
    # (b) REFUTATION of the rank-free version: with a small singular value
    # (sigma < 1/2) dropping that direction is strictly closer.
    s = np.array([2.0, 1.0, 0.2])
    H = with_spectrum(rng, 3, 5, s)[0]
    Uk, Vk = orth(rng, 4, 1), orth(rng, 6, 1)
    Up, Vp = complement(Uk), complement(Vk)
    G = Up @ H @ Vp.T + Uk @ rng.standard_normal((1, 6))
    I = Inst(G, Uk, Vk)
    A, sh, Bt = np.linalg.svd(I.H, full_matrices=False)
    Qtrunc = I.Up @ (A[:, :2] @ Bt[:2]) @ I.Vp.T
    gain = np.linalg.norm(I.G - I.Qt) ** 2 - np.linalg.norm(I.G - Qtrunc) ** 2
    assert rec("T3 truncated polar closer by 1-2*sigma", abs(gain - (1 - 2 * 0.2))) < TOL
    assert gain > 0.5
    # (c) rank-deficient H: nearest rank-(m-k) partial isometries are a continuum
    I = rank_deficient(rng, 6, 9, 2, d=1)
    A, s, Bt = svd_full(I.H)
    Ap, Bp = A[:, I.r:], Bt[I.r:].T
    dists = []
    for _ in range(4):
        C = polar(rng.standard_normal((Ap.shape[1], Bp.shape[1])))[0]
        dists.append(np.linalg.norm(I.G - (I.Qt + I.Up @ Ap @ C @ Bp.T @ I.Vp.T)) ** 2)
    assert rec("T3 rank-def Procrustes continuum", np.ptp(dists)) < TOL
    assert abs(dists[0] - (np.linalg.norm(I.G) ** 2 - 2 * nuc(I.Gt) + I.m - I.k)) < 1e-10


# --------------------------------------------------------------------------
# T4  naive post-projection  N = PU Polar(G) PV
# --------------------------------------------------------------------------
def t4_parts(I):
    Q, sG, rG = polar(I.G)
    assert rG == I.m
    S = psd_sqrt(I.G @ I.G.T)
    N = I.PU @ Q @ I.PV
    C = Q @ I.Vk
    E = I.Up.T @ C
    F = I.Uk.T @ Q @ I.Vp
    D = I.Uk.T @ C
    S11, S12 = I.Up.T @ S @ I.Up, I.Up.T @ S @ I.Uk
    return Q, S, N, C, E, F, D, S11, S12


def test_T4_spectrum_of_naive_projection():
    for name, I in all_instances(7):
        if np.linalg.matrix_rank(I.G) < I.m:
            continue
        Q, S, N, C, E, F, D, S11, S12 = t4_parts(I)
        m, k = I.m, I.k
        p = min(k, m - k)
        sN = np.linalg.svd(N, compute_uv=False)
        ev = np.sort(np.linalg.eigvalsh(I.PU @ (np.eye(m) - C @ C.T) @ I.PU))[::-1]
        assert rec("T4 sigma(N)^2 = eig(PU(I-CC^T)PU)", amax(sN ** 2 - np.clip(ev, 0, None))) < TOL
        sE = np.linalg.svd(E, compute_uv=False)  # p values
        pred = np.sort(np.r_[np.zeros(k), np.ones(m - k - p), 1 - sE ** 2])[::-1]
        assert rec("T4 sigma(N)^2 = {0^k,1^(m-k-p),1-s_j^2}", amax(sN ** 2 - pred)) < TOL, name
        assert int((np.abs(sN - 1) < 1e-9).sum()) >= max(m - 2 * k, 0)
        assert sN.max() <= 1 + TOL
        # cosines: sigma(Q Vk) = cos principal angles between range(Vk) and row(G)
        row = np.linalg.svd(I.G, full_matrices=False)[2].T
        assert rec("T4 sigma(Q Vk) = cos angles(Vk,row G)", amax(
            np.linalg.svd(C, compute_uv=False) - np.linalg.svd(row.T @ I.Vk, compute_uv=False))) < TOL
        # CS factorisation E = (Up^T W) (W^T C), sigma(Up^T W) = sin angles(range Uk, range C)
        if np.linalg.matrix_rank(C) == k:
            W = orth_of(C)
            sinphi = np.linalg.svd(I.Up.T @ W, compute_uv=False)
            cosphi = np.linalg.svd(I.Uk.T @ W, compute_uv=False)
            # CS decomposition: sin^2(phi_j) = 1 - cos^2(phi_j) (k values, padded with zeros)
            sin2 = np.sort(np.r_[sinphi ** 2, np.zeros(max(0, k - len(sinphi)))])
            assert rec("T4 CS: sin^2 + cos^2 = 1", amax(sin2 - np.sort(1 - cosphi ** 2))) < TOL
            cth = np.linalg.svd(C, compute_uv=False)
            # multiplicative bounds  s_j <= sin(phi)_j cos(theta)_1  and  s_j <= sin(phi)_1 cos(theta)_j
            assert np.all(sE <= sinphi[:p] * cth[0] + TOL) and np.all(sE <= sinphi[0] * cth[:p] + TOL)
            if k == 1:
                assert rec("T4 k=1: s = sin(phi) cos(theta)", abs(sE[0] - sinphi[0] * cth[0])) < TOL


def t4_conditions(I):
    Q, S, N, C, E, F, D, S11, S12 = t4_parts(I)
    Pi = E @ E.T
    c1 = amax(Pi @ Pi - Pi)
    c2 = amax(S11 @ Pi - Pi @ S11)
    c3 = amax(S12 @ F)
    # (iii) only needs m x k data:  F F^T = I - D D^T,  so  S12 F = 0  <=>  S12 (I - D D^T) = 0
    k = I.k
    assert rec("T4 F F^T = I - D D^T", amax(F @ F.T - (np.eye(k) - D @ D.T))) < TOL
    assert rec("T4 ||S12 F||_F^2 = tr S12 (I-DD^T) S21",
               abs(np.linalg.norm(S12 @ F) ** 2 - np.trace(S12 @ (np.eye(k) - D @ D.T) @ S12.T))) < TOL
    # ambient form of the same three conditions
    NNt = N @ N.T
    a1 = amax(NNt @ NNt - NNt)
    Sc = I.PU @ S @ I.PU
    a2 = amax(Sc @ NNt - NNt @ Sc)
    a3 = amax(I.Gt - Sc @ N)
    return (c1, c2, c3), (a1, a2, a3), amax(N - I.Qt), amax(E)


def test_T4_necessary_and_sufficient_condition():
    rng = np.random.default_rng(8)
    m, n, k = 8, 13, 2
    # (A) paired singular subspaces: N = Qt, sigma(H) = complementary singular values
    for idx in ([0, 1], [3, 6], [6, 7]):
        I, s, A, B = singular_subspaces(rng, m, n, k, idx_u=idx)
        c, a, d, e = t4_conditions(I)
        assert max(c) < TOL and max(a) < TOL and e < TOL
        assert rec("T4(A) singular subspaces: N = Qt", d) < TOL
        rest = np.sort(np.delete(s, idx))[::-1]
        assert rec("T4(A) sigma(H) = complementary set", amax(I.sH - rest)) < TOL
    # (B) Vk inside row(G), Uk = Polar(G) Vk, generic S (S12 != 0): N = Qt = Q - Uk Vk^T
    G = rng.standard_normal((m, n))
    Vk = orth_of(G.T @ rng.standard_normal((m, k)))
    Q = polar(G)[0]
    I = Inst(G, Q @ Vk, Vk)
    c, a, d, e = t4_conditions(I)
    assert amax(I.Uk.T @ I.Uk - np.eye(k)) < TOL
    assert max(c) < TOL and max(a) < TOL and e < TOL
    assert rec("T4(B) Uk = Q Vk: N = Qt", d) < TOL
    assert rec("T4(B) Qt = Q - Uk Vk^T", amax(I.Qt - (Q - I.Uk @ Vk.T))) < TOL
    assert amax(I.Up.T @ psd_sqrt(G @ G.T) @ I.Uk) > 1e-2  # S12 != 0 indeed
    # same with a general orthogonal D:  Q Vk = Uk D  =>  Qt = N = Q - Uk D Vk^T
    Drot = orth(rng, k, k)
    I = Inst(G, Q @ Vk @ Drot.T, Vk)
    c, a, d, e = t4_conditions(I)
    assert max(c) < TOL and max(a) < TOL and rec("T4(B) general D: N = Qt", d) < TOL
    assert rec("T4(B) general D: Qt = Q - Uk D Vk^T", amax(I.Qt - (Q - I.Uk @ Drot @ Vk.T))) < TOL
    # (C) Vk orthogonal to row(G), Uk left singular subspace: N = Qt
    s = np.sort(rng.uniform(0.3, 2.0, m))[::-1]
    G, A, B = with_spectrum(rng, m, n, s)
    Vk = orth_of((np.eye(n) - B @ B.T) @ rng.standard_normal((n, k)))
    I = Inst(G, A[:, [1, 4]].copy(), Vk)
    c, a, d, e = t4_conditions(I)
    assert max(c) < TOL and max(a) < TOL and rec("T4(C) N = Qt", d) < TOL
    # (D) E = 0 but S12 F != 0 (Vk orthogonal to row(G), Uk generic): N != Qt
    I = Inst(G, orth(rng, m, k), Vk)
    c, a, d, e = t4_conditions(I)
    assert e < TOL and c[0] < TOL and c[1] < TOL and c[2] > 1e-2 and a[2] > 1e-2 and d > 1e-2
    # (E) unpaired singular subspaces (E != 0 with unit singular values): N = Qt, rank m-2k
    I, s, A, B = singular_subspaces(rng, m, n, k, idx_u=[0, 1], idx_v=[2, 3])
    c, a, d, e = t4_conditions(I)
    assert e > 0.5 and max(c) < TOL and max(a) < TOL
    assert rec("T4(E) unpaired singular subspaces: N = Qt", d) < TOL and I.r == m - 2 * k
    # (F) (i) and (iii) hold, (ii) fails: N != Qt
    s = np.array([2.0, 1.7, 0.9, 0.8, 0.6, 0.5, 0.4, 0.3])
    G, A, B = with_spectrum(rng, m, n, s)
    x = (A[:, 1] + A[:, 2]) / np.sqrt(2)
    v = (B[:, 1] + B[:, 2]) / np.sqrt(2)
    I = Inst(G, A[:, :1].copy(), v[:, None])
    c, a, d, e = t4_conditions(I)
    assert c[0] < TOL and c[2] < TOL and c[1] > 1e-2 and a[1] > 1e-2 and d > 1e-2
    # (G) generic: every condition fails and N != Qt
    c, a, d, e = t4_conditions(generic(rng, m, n, k))
    assert d > 1e-3 and c[0] > 1e-6


def test_T4_objective_gap():
    rng = np.random.default_rng(9)
    insts = [I for _, I in all_instances(9) if np.linalg.matrix_rank(I.G) == I.m]
    for I in insts:
        Q, S, N, C, E, F, D, S11, S12 = t4_parts(I)
        gap = float(np.sum(I.G * I.Qt) - np.sum(I.G * N))
        scale = max(1.0, nuc(I.G))
        assert gap >= -TOL * scale
        # exact identity
        ident = nuc(I.Gt) - np.trace(I.PU @ S) + np.sum((I.PU @ C) * (I.G @ I.Vk))
        assert rec("T4 gap identity", abs(gap - ident) / scale) < TOL
        # two-sided sharp bound
        delta = np.linalg.norm(I.Qt - N) ** 2 + np.linalg.norm(I.PU @ C) ** 2 - (I.m - I.k - I.r)
        lo, hi = 0.5 * I.sH[I.r - 1] * delta, 0.5 * I.sH[0] * delta
        assert lo - TOL * scale <= gap <= hi + TOL * scale
        # a-priori bound
        apri = nuc(I.PU @ S @ I.Uk @ I.Uk.T @ Q @ I.PV) + np.sum((I.PU @ C) * (I.G @ I.Vk))
        assert gap <= apri + TOL * scale
    # E = 0 case: exact formula and second-order bound
    m, n, k = 8, 13, 2
    G = rng.standard_normal((m, n))
    row = np.linalg.svd(G, full_matrices=False)[2].T
    Vk = orth_of((np.eye(n) - row @ row.T) @ rng.standard_normal((n, k)))
    I = Inst(G, orth(rng, m, k), Vk)
    Q, S, N, C, E, F, D, S11, S12 = t4_parts(I)
    gap = float(np.sum(I.G * I.Qt) - np.sum(I.G * N))
    exact = np.trace(psd_sqrt(S11 @ S11 + S12 @ F @ F.T @ S12.T)) - np.trace(S11)
    assert rec("T4 gap (E=0) exact formula", abs(gap - exact)) < TOL
    second = 0.5 * np.trace(np.linalg.solve(S11, S12 @ F @ F.T @ S12.T))
    assert 0 < gap <= second + TOL
    # flat spectrum of H: both sides of the two-sided bound coincide with the gap
    for _ in range(4):
        Hflat = 1.7 * polar(rng.standard_normal((m - k, n - k)))[0]
        Uk, Vk2 = orth(rng, m, k), orth(rng, n, k)
        Up, Vp = complement(Uk), complement(Vk2)
        G = Up @ Hflat @ Vp.T + Uk @ rng.standard_normal((k, n)) + Up @ rng.standard_normal((m - k, k)) @ Vk2.T
        I = Inst(G, Uk, Vk2)
        Q, S, N, C, E, F, D, S11, S12 = t4_parts(I)
        gap = float(np.sum(I.G * I.Qt) - np.sum(I.G * N))
        delta = np.linalg.norm(I.Qt - N) ** 2 + np.linalg.norm(I.PU @ C) ** 2
        assert gap > 0.1
        assert rec("T4 two-sided bound tight (flat H)", abs(gap - 0.5 * 1.7 * delta)) < TOL


def test_T4_second_order_accuracy_bound():
    """||Qt - N||_F <= e2 + eta / (lmin(S11) - eta),  e2 = ||E||_2 ||E||_F,
    eta = ||S11||_2 e2 + ||S12 F||_F   (valid when eta < lmin(S11)).
    Near exact singular pairs perturbed by eps this is O(eps^2)."""
    rng = np.random.default_rng(27)
    m, n, k = 12, 30, 3
    sv = np.sort(rng.uniform(0.4, 2.0, m))[::-1]
    G, A, B = with_spectrum(rng, m, n, sv)
    dU, dV = rng.standard_normal((m, k)), rng.standard_normal((n, k))
    prev = None
    used = 0
    for eps in (3e-2, 1e-2, 1e-3, 1e-4):
        I = Inst(G, orth_of(A[:, :k] + eps * dU), orth_of(B[:, :k] + eps * dV))
        Q, S, N, C, E, F, D, S11, S12 = t4_parts(I)
        e2 = np.linalg.norm(E, 2) * np.linalg.norm(E)
        eta = np.linalg.norm(S11, 2) * e2 + np.linalg.norm(S12 @ F)
        lmin = np.linalg.eigvalsh(S11)[0]
        assert lmin >= sv[-1] - TOL                      # lmin(S11) >= sigma_m(G)
        dist = np.linalg.norm(I.Qt - N)
        if eta < lmin:
            used += 1
            assert dist <= e2 + eta / (lmin - eta) + TOL
        if prev is not None and eps <= 1e-3:
            ratio = prev[1] / dist                       # eps shrinks 10x  ->  dist shrinks ~100x
            assert 60 < ratio < 140
        prev = (eps, dist)
    assert used >= 3
    # the bound also covers a slightly misaligned polar-matched pair (Uk ~ Q Vk)
    Q = polar(G)[0]
    Vk = orth_of(G.T @ rng.standard_normal((m, k)))
    for eps in (1e-2, 1e-3):
        I = Inst(G, orth_of(Q @ Vk + eps * dU), Vk)
        Q_, S, N, C, E, F, D, S11, S12 = t4_parts(I)
        e2 = np.linalg.norm(E, 2) * np.linalg.norm(E)
        eta = np.linalg.norm(S11, 2) * e2 + np.linalg.norm(S12 @ F)
        lmin = np.linalg.eigvalsh(S11)[0]
        assert eta < lmin and np.linalg.norm(I.Qt - N) <= e2 + eta / (lmin - eta) + TOL


# --------------------------------------------------------------------------
# T5  odd polynomial invariance, exact zeros, interlacing
# --------------------------------------------------------------------------
def odd_poly(M, coef):
    """p(M) = M * sum_j coef[j] (M^T M)^j."""
    out = np.zeros_like(M)
    term = M.copy()
    for c in coef:
        out = out + c * term
        term = term @ (M.T @ M)
    return out


def test_T5_odd_polynomial_invariance():
    rng = np.random.default_rng(10)
    for name, I in all_instances(10):
        Gs = I.Gt / max(I.sGt[0], 1.0)
        Hs = I.H / max(I.sGt[0], 1.0)
        for deg in (1, 3, 5, 7):
            coef = rng.standard_normal((deg + 1) // 2)
            pG = odd_poly(Gs, coef)
            assert rec("T5 p(Gt) = PU p(Gt) PV", amax(pG - I.PU @ pG @ I.PV)) < TOL
            assert rec("T5 p(Gt) = Up p(H) Vp^T", amax(pG - I.Up @ odd_poly(Hs, coef) @ I.Vp.T)) < TOL
            # zero singular values stay zero: rank never increases
            sp = np.linalg.svd(pG, compute_uv=False)
            assert rec("T5 zeros stay zero", sp[I.r:].max() if I.r < I.m else 0.0) < TOL


NS5 = (15.0 / 8.0, -10.0 / 8.0, 3.0 / 8.0)


def test_T5_chain_converges_to_Qt():
    rng = np.random.default_rng(12)
    m, n, k = 12, 20, 3
    Uk, Vk = orth(rng, m, k), orth(rng, n, k)
    Up, Vp = complement(Uk), complement(Vk)
    H = with_spectrum(rng, m - k, n - k, np.linspace(1.0, 0.25, m - k))[0]
    G = Up @ H @ Vp.T + Uk @ rng.standard_normal((k, n)) + Up @ rng.standard_normal((m - k, k)) @ Vk.T
    I = Inst(G, Uk, Vk)
    X = I.Gt / np.linalg.norm(I.Gt, 2)
    for _ in range(9):
        A = X @ X.T
        X = NS5[0] * X + NS5[1] * A @ X + NS5[2] * A @ A @ X
    assert rec("T5 quintic chain -> Qt", amax(X - I.Qt)) < TOL
    assert rec("T5 chain keeps nulling", max(amax(Uk.T @ X), amax(X @ Vk))) < TOL
    s = np.linalg.svd(X, compute_uv=False)
    assert amax(s[: m - k] - 1) < TOL and s[m - k:].max() < TOL
    # rank-deficient H: the zero stays zero, the rest go to one
    I = rank_deficient(rng, 9, 14, 3, d=2)
    A_, s_, Bt_ = svd_full(I.H)
    snew = np.r_[np.linspace(1.0, 0.3, I.r), np.zeros(I.m - I.k - I.r)]
    Hn = (A_ * snew) @ Bt_[: I.m - I.k]
    I2 = Inst(I.Up @ Hn @ I.Vp.T + I.Uk @ rng.standard_normal((I.k, I.n)), I.Uk, I.Vk)
    X = I2.Gt / np.linalg.norm(I2.Gt, 2)
    for _ in range(9):
        A = X @ X.T
        X = NS5[0] * X + NS5[1] * A @ X + NS5[2] * A @ A @ X
    assert I2.r == I.r
    assert rec("T5 quintic chain -> Qt (rank-def H)", amax(X - I2.Qt)) < TOL


def test_T5_null_space_noise_amplification():
    """Remark T5.4: a perturbation delta in a nulled direction is a genuine tiny
    singular value and is amplified by prod_t a_t (first order)."""
    rng = np.random.default_rng(13)
    I = generic(rng, 8, 12, 2)
    coefs = [(3.4445, -4.7750, 2.0315)] * 3
    delta = 1e-9
    u, v = I.Uk[:, 0], I.Vk[:, 0]
    X = I.Gt / (1.01 * I.sGt[0]) + delta * np.outer(u, v)
    for (a, b, c) in coefs:
        A = X @ X.T
        X = a * X + b * A @ X + c * A @ A @ X
    leak = float(u @ X @ v)
    assert rec("T5 leak = prod(a_t) delta (rel)", abs(leak / (delta * 3.4445 ** 3) - 1)) < 1e-6


def test_T5_interlacing():
    rng = np.random.default_rng(14)
    for name, I in all_instances(14):
        sG = np.r_[np.linalg.svd(I.G, compute_uv=False), np.zeros(2 * I.k + 2)]
        sH = np.linalg.svd(I.H, compute_uv=False)
        for i in range(I.m - I.k):
            assert sG[i] + TOL >= sH[i] >= sG[i + 2 * I.k] - TOL, name
    # sharp lower end: Vk = top-k right, Uk = next-k left singular vectors
    m, n, k = 9, 12, 2
    I, s, A, B = singular_subspaces(rng, m, n, k, idx_u=[2, 3], idx_v=[0, 1])
    want = np.r_[s[2 * k:], np.zeros(k)]
    assert rec("T5 interlacing lower end attained", amax(I.sH - want)) < TOL
    # sharp upper end: bottom pairs removed
    I, s, A, B = singular_subspaces(rng, m, n, k, idx_u=[m - 2, m - 1])
    assert rec("T5 interlacing upper end attained", amax(I.sH - s[: m - k])) < TOL
    # no lower bound through sigma_min(G) alone: G orthonormal rows, sigma_min(H) = 0
    I = Inst(np.eye(4, 6), np.eye(4)[:, :1], np.eye(6)[:, 1:2])
    assert I.sH.min() < TOL and np.linalg.svd(I.G, compute_uv=False).min() == 1.0


# --------------------------------------------------------------------------
# T6  exact Frechet derivative and adjoint of F(G) = Polar(PU G PV)
# --------------------------------------------------------------------------
def sylv(S, R):
    """Solve S X + X S = R for symmetric positive definite S."""
    w, W = np.linalg.eigh(S)
    return W @ ((W.T @ R @ W) / (w[:, None] + w[None, :])) @ W.T


def polar_jvp_reduced(H, dH):
    """dQ_H = Omega Q_H + S^{-1} dH (I - Q_H^T Q_H),  S Omega + Omega S = dH Q^T - Q dH^T."""
    Q = polar(H)[0]
    S = H @ Q.T
    S = (S + S.T) / 2
    Om = sylv(S, dH @ Q.T - Q @ dH.T)
    return Om @ Q + np.linalg.solve(S, dH @ (np.eye(H.shape[1]) - Q.T @ Q))


def polar_vjp_reduced(H, Qbar):
    """Hbar = Y Q_H + S^{-1} Qbar (I - Q_H^T Q_H),  S Y + Y S = Qbar Q^T - Q Qbar^T."""
    Q = polar(H)[0]
    S = H @ Q.T
    S = (S + S.T) / 2
    Y = sylv(S, Qbar @ Q.T - Q @ Qbar.T)
    return Y @ Q + np.linalg.solve(S, Qbar @ (np.eye(H.shape[1]) - Q.T @ Q))


def F_ambient(G, PU, PV):
    return polar(PU @ G @ PV)[0]


def jvp_ambient(G, PU, PV, dG, c=1.0):
    """Ambient-coordinate derivative: uses only Gt, Qt, PU, PV (no Up, Vp)."""
    Gt = PU @ G @ PV
    Qt = polar(Gt)[0]
    St = Gt @ Qt.T
    Sh = (St + St.T) / 2 + c * (np.eye(G.shape[0]) - PU)
    R = PU @ dG @ Qt.T
    Om = sylv(Sh, R - R.T)
    return Om @ Qt + np.linalg.solve(Sh, PU @ dG @ (PV - Qt.T @ Qt))


def vjp_ambient(G, PU, PV, Qbar, c=1.0):
    Gt = PU @ G @ PV
    Qt = polar(Gt)[0]
    St = Gt @ Qt.T
    Sh = (St + St.T) / 2 + c * (np.eye(G.shape[0]) - PU)
    R = PU @ Qbar @ Qt.T
    Y = sylv(Sh, R - R.T)
    return Y @ Qt + np.linalg.solve(Sh, PU @ Qbar @ (PV - Qt.T @ Qt))


def fd6(f, x, d, h):
    """6th-order central difference of t -> f(x + t d) at t = 0."""
    return (45 * (f(x + h * d) - f(x - h * d)) - 9 * (f(x + 2 * h * d) - f(x - 2 * h * d))
            + (f(x + 3 * h * d) - f(x - 3 * h * d))) / (60 * h)


def well_conditioned(rng, m, n, k, lo=0.5):
    Uk, Vk = orth(rng, m, k), orth(rng, n, k)
    Up, Vp = complement(Uk), complement(Vk)
    H = with_spectrum(rng, m - k, n - k, np.linspace(1.0, lo, m - k))[0]
    G = Up @ H @ Vp.T + Uk @ rng.standard_normal((k, n)) + Up @ rng.standard_normal((m - k, k)) @ Vk.T
    return Inst(G, Uk, Vk)


T6_SHAPES = [(6, 9, 2), (8, 8, 3), (7, 12, 1), (6, 10, 5), (9, 9, 8), (10, 13, 5)]


def test_T6_reduced_derivative_and_adjoint():
    rng = np.random.default_rng(15)
    for (m, n, k) in T6_SHAPES:
        I = well_conditioned(rng, m, n, k)
        H = I.H
        p, q = H.shape
        dH, Qbar = rng.standard_normal((p, q)), rng.standard_normal((p, q))
        dQ = polar_jvp_reduced(H, dH)
        Hbar = polar_vjp_reduced(H, Qbar)
        assert rec("T6 reduced dot-product test", abs(np.sum(Qbar * dQ) - np.sum(Hbar * dH))) < TOL
        fd = fd6(lambda M: polar(M)[0], H, dH, FD_H)
        assert rec("T6 reduced JVP vs 6th-order FD", amax(fd - dQ)) < FD_TOL
        # tangency: Q dQ^T + dQ Q^T = 0
        Q = I.QH
        assert rec("T6 dQ Q^T skew", amax(dQ @ Q.T + Q @ dQ.T)) < TOL
        # adjoint against the full Jacobian (FD over a basis) on the smallest case
        if (m, n, k) == (6, 9, 2):
            g = np.zeros((p, q))
            for i in range(p):
                for j in range(q):
                    Eij = np.zeros((p, q))
                    Eij[i, j] = 1.0
                    g[i, j] = np.sum(Qbar * fd6(lambda M: polar(M)[0], H, Eij, FD_H))
            assert rec("T6 reduced VJP vs FD gradient", amax(g - Hbar)) < FD_TOL


def test_T6_ambient_formulas_selfadjoint_and_nulling():
    rng = np.random.default_rng(16)
    for (m, n, k) in T6_SHAPES:
        I = well_conditioned(rng, m, n, k)
        G, PU, PV = I.G, I.PU, I.PV
        dG, Qbar = rng.standard_normal((m, n)), rng.standard_normal((m, n))
        dQ = jvp_ambient(G, PU, PV, dG)
        Gbar = vjp_ambient(G, PU, PV, Qbar)
        # lift of the reduced formulas
        lift = I.Up @ polar_jvp_reduced(I.H, I.Up.T @ dG @ I.Vp) @ I.Vp.T
        assert rec("T6 ambient JVP = lifted reduced JVP", amax(dQ - lift)) < TOL
        liftb = I.Up @ polar_vjp_reduced(I.H, I.Up.T @ Qbar @ I.Vp) @ I.Vp.T
        assert rec("T6 ambient VJP = lifted reduced VJP", amax(Gbar - liftb)) < TOL
        # independence of the shift c in S_hat = S~ + c (I - PU)
        assert rec("T6 shift independence", amax(dQ - jvp_ambient(G, PU, PV, dG, c=7.3))) < TOL
        # dot-product test and FD
        assert rec("T6 ambient dot-product test", abs(np.sum(Qbar * dQ) - np.sum(Gbar * dG))) < TOL
        fd = fd6(lambda M: F_ambient(M, PU, PV), G, dG, FD_H)
        assert rec("T6 ambient JVP vs 6th-order FD", amax(fd - dQ)) < FD_TOL
        fdg = np.sum(Qbar * fd)
        assert rec("T6 ambient VJP vs FD (directional)", abs(fdg - np.sum(Gbar * dG))) < FD_TOL
        # nulling of the cotangent and of the tangent
        assert rec("T6 Gbar = PU Gbar PV", amax(Gbar - PU @ Gbar @ PV)) < TOL
        assert rec("T6 Uk^T Gbar = 0, Gbar Vk = 0",
                   max(amax(I.Uk.T @ Gbar), amax(Gbar @ I.Vk))) < TOL
        assert rec("T6 dQ = PU dQ PV", amax(dQ - PU @ dQ @ PV)) < TOL
        # DF is self-adjoint and blind to the nulled part of the cotangent
        # DF is self-adjoint: <A, DF[B]> = <DF[A], B> for independent A, B computed
        # by the reduced formula on one side and the ambient one on the other
        lhs = np.sum(Qbar * lift)
        rhs = np.sum((I.Up @ polar_jvp_reduced(I.H, I.Up.T @ Qbar @ I.Vp) @ I.Vp.T) * dG)
        assert rec("T6 DF* = DF (self-adjoint)", abs(lhs - rhs)) < TOL
        assert rec("T6 Gbar(Qbar) = Gbar(PU Qbar PV)",
                   amax(Gbar - vjp_ambient(G, PU, PV, PU @ Qbar @ PV))) < TOL


def test_T6_operator_norm_of_derivative():
    """||DF||_{F->F} = 1/sigma_{m-k}(H) if n > m, and 2/(sigma_{p-1}+sigma_p) if n = m."""
    rng = np.random.default_rng(17)
    for (m, n, k) in [(5, 7, 2), (5, 5, 2)]:
        I = well_conditioned(rng, m, n, k, lo=0.2)
        J = np.zeros((m * n, m * n))
        for j in range(m * n):
            Ej = np.zeros(m * n)
            Ej[j] = 1.0
            J[:, j] = jvp_ambient(I.G, I.PU, I.PV, Ej.reshape(m, n)).ravel()
        assert rec("T6 Jacobian symmetric", amax(J - J.T)) < TOL
        sH = I.sH[: m - k]
        want = 1 / sH[-1] if n > m else 2 / (sH[-1] + sH[-2])
        assert rec("T6 ||DF|| formula", abs(np.linalg.norm(J, 2) - want)) < 1e-10
        ev = np.linalg.eigvalsh((J + J.T) / 2)
        assert ev.min() > -1e-10  # Hessian of the convex nuclear norm: PSD
        p, q = m - k, n - k
        assert int((ev > 1e-9).sum()) == p * (p - 1) // 2 + p * (q - p)


def test_T6_boundary_jump():
    """At rank-deficient H the map is discontinuous: jump of spectral norm 1."""
    G = np.array([[1.0, 0, 0], [0, 0, 1.0]])  # full row rank
    Uk, Vk = np.eye(2)[:, :1], np.eye(3)[:, 2:3]
    PU, PV = np.eye(2) - Uk @ Uk.T, np.eye(3) - Vk @ Vk.T
    assert amax(F_ambient(G, PU, PV)) == 0.0
    for t in (1e-3, 1e-9):
        for sgn in (1, -1):
            for d in (np.array([1.0, 0, 0]), np.array([0.6, 0.8, 0])):
                Ft = F_ambient(G + sgn * t * np.outer([0, 1.0], d), PU, PV)
                assert rec("T6 boundary jump", amax(Ft - sgn * np.outer([0, 1.0], d))) < TOL
    # blow-up rate near the boundary: ||DF|| = 1/sigma_min(H)
    for eps in (1e-2, 1e-4):
        Ge = G + eps * np.outer([0, 1.0], [1.0, 0, 0])
        dG = np.outer([0, 1.0], [0, 1.0, 0])
        assert abs(np.linalg.norm(jvp_ambient(Ge, PU, PV, dG)) - 1 / eps) < 1e-6 / eps


# --------------------------------------------------------------------------
# T7  algorithmic adjoint of the quintic chain (GEMM only, counted)
# --------------------------------------------------------------------------
class Counter:
    def __init__(self):
        self.rect = 0
        self.square = 0

    def mm(self, A, B):
        dims = sorted((A.shape[0], A.shape[1], B.shape[1]))
        if A.shape[0] == A.shape[1] == B.shape[1]:
            self.square += 1
        else:
            self.rect += 1
        return A @ B


def chain_forward(G, PU, PV, nu, coefs, cnt=None):
    """X0 = PU G PV / nu;  X_{t+1} = (a I + b A + c A^2) X_t,  A = X_t X_t^T.
    2 rectangular + 1 square product per stage.  Tape: X_t, A_t, M_t."""
    cnt = cnt or Counter()
    m = G.shape[0]
    X = PU @ G @ PV / nu
    tape = []
    for (a, b, c) in coefs:
        A = cnt.mm(X, X.T)                       # R1 (SYRK)
        A2 = cnt.mm(A, A)                        # S1 (SYRK-like)
        M = a * np.eye(m, dtype=X.dtype) + b * A + c * A2
        tape.append((X, A, M))
        X = cnt.mm(M, X)                         # R2
    return X, tape


def chain_backward(tape, coefs, Qbar, PU, PV, nu, cnt=None):
    """Xbar_t = M_t Xbar_{t+1} + K_t X_t,  K_t = b Zs + c (Zs A_t + A_t Zs),
    Zs = Z + Z^T, Z = Xbar_{t+1} X_t^T.  3 rectangular + 1 square per stage."""
    cnt = cnt or Counter()
    R = Qbar
    for (X, A, M), (a, b, c) in zip(reversed(tape), reversed(coefs)):
        Z = cnt.mm(R, X.T)                       # R1 (only Z + Z^T needed: SYR2K)
        Zs = Z + Z.T
        ZA = cnt.mm(Zs, A)                       # S1 (A Zs is its transpose)
        K = b * Zs + c * (ZA + ZA.T)
        R = cnt.mm(M, R) + cnt.mm(K, X)          # R2, R3
    return PU @ R @ PV / nu, R


def chain_jvp(G, PU, PV, nu, coefs, dG, cnt=None):
    """Tangent sweep (3 rectangular + 1 square per stage on top of the primal)."""
    cnt = cnt or Counter()
    m = G.shape[0]
    X = PU @ G @ PV / nu
    dX = PU @ dG @ PV / nu
    for (a, b, c) in coefs:
        A = X @ X.T
        M = a * np.eye(m) + b * A + c * A @ A
        W = cnt.mm(dX, X.T)                      # R
        dA = W + W.T
        dAA = cnt.mm(dA, A)                      # S
        dM = b * dA + c * (dAA + dAA.T)
        dX = cnt.mm(M, dX) + cnt.mm(dM, X)       # R, R
        X = M @ X
    return dX


def gram_forward(G, PU, PV, nu, coefs, cnt=None):
    """Gram-space variant (exact-arithmetic equivalent of the chain):
    A_0 = X_0 X_0^T, M_t = a I + b A_t + c A_t^2, A_{t+1} = (A_t M_t) M_t,
    W_{t+1} = M_t W_t, X_T = W_T X_0.   2 rectangular + (4T-3) square products."""
    cnt = cnt or Counter()
    m = G.shape[0]
    X0 = PU @ G @ PV / nu
    A = cnt.mm(X0, X0.T)                         # R1
    W = None                                     # W_0 = I
    tape = []
    for t, (a, b, c) in enumerate(coefs):
        M = a * np.eye(m) + b * A + c * cnt.mm(A, A)
        tape.append((A, M, W))
        if t < len(coefs) - 1:
            A = cnt.mm(cnt.mm(A, M), M)
        W = M if W is None else cnt.mm(M, W)
    return cnt.mm(W, X0), (X0, W, tape)          # R2


def gram_backward(state, coefs, Qbar, PU, PV, nu, cnt=None):
    """Gram-space adjoint: Xbar_0 = W_T Qbar + K_tot X_0,  K_tot = sum_t W_t K_t W_t,
    driven by Psi_t := Xbar_t X_0^T (m x m):  Z_t = Psi_{t+1} W_t,
    Psi_t = M_t Psi_{t+1} + K_t W_t A_0.   3 rectangular + (6T-5) square products."""
    cnt = cnt or Counter()
    X0, WT, tape = state
    Psi = cnt.mm(Qbar, X0.T)                     # R1: Psi_T = Qbar X0^T
    Ktot = np.zeros_like(WT)
    A0 = tape[0][0]
    for (A, M, W), (a, b, c) in zip(reversed(tape), reversed(coefs)):
        Z = Psi if W is None else cnt.mm(Psi, W)
        Zs = Z + Z.T
        ZA = cnt.mm(Zs, A)
        K = b * Zs + c * (ZA + ZA.T)
        if W is None:                            # stage 0: W_0 = I, Psi_0 not needed
            Ktot = Ktot + K
        else:
            KW = cnt.mm(K, W)
            Ktot = Ktot + cnt.mm(W, KW)
            Psi = cnt.mm(M, Psi) + cnt.mm(KW, A0)
    Xbar0 = cnt.mm(WT, Qbar) + cnt.mm(Ktot, X0)  # R2, R3
    return PU @ Xbar0 @ PV / nu


def gram_tangent_adjoint(state, coefs, Qbar, PU, PV, nu, cnt=None):
    """Same cotangent from a FORWARD tangent sweep in Gram space (self-adjointness):
    K_tot = D w(A_0)[Zs],  Zs = Qbar X_0^T + X_0 Qbar^T,  w(A_0) = W_T."""
    cnt = cnt or Counter()
    X0, WT, tape = state
    Z = cnt.mm(Qbar, X0.T)                       # R1
    dA = Z + Z.T
    dW = None
    T = len(coefs)
    for t, ((A, M, W), (a, b, c)) in enumerate(zip(tape, coefs)):
        dAA = cnt.mm(dA, A)
        dM = b * dA + c * (dAA + dAA.T)
        dW_new = dM if W is None else cnt.mm(dM, W) + cnt.mm(M, dW)
        if t < T - 1:
            dMAM = cnt.mm(dM, cnt.mm(A, M))      # (A M is available from the forward pass;
            cnt.square -= 1                      #  not counted again)
            dA = dMAM + dMAM.T + cnt.mm(cnt.mm(M, dA), M)
        dW = dW_new
    Xbar0 = cnt.mm(WT, Qbar) + cnt.mm(dW, X0)    # R2, R3
    return PU @ Xbar0 @ PV / nu


GENERIC_COEFS = [(1.9, -1.3, 0.35), (1.6, -0.9, 0.2), (2.2, -1.9, 0.6), (1.875, -1.25, 0.375)]


def test_T7_forward_is_spectral_map():
    rng = np.random.default_rng(18)
    for (m, n, k) in T6_SHAPES:
        I = well_conditioned(rng, m, n, k)
        nu = 1.1 * I.sGt[0]
        cnt = Counter()
        XT, tape = chain_forward(I.G, I.PU, I.PV, nu, GENERIC_COEFS, cnt)
        assert (cnt.rect, cnt.square) == (2 * 4, 1 * 4) or m == n  # 2R + 1S per stage
        A, s, Bt = np.linalg.svd(I.H / nu, full_matrices=False)
        for (a, b, c) in GENERIC_COEFS:
            s = a * s + b * s ** 3 + c * s ** 5
        want = I.Up @ (A * s) @ Bt @ I.Vp.T
        assert rec("T7 chain = Up f(Sigma_H) Vp^T", amax(XT - want)) < TOL
        assert rec("T7 X_T nulled", max(amax(I.Uk.T @ XT), amax(XT @ I.Vk))) < TOL


def test_T7_reverse_recursion():
    rng = np.random.default_rng(19)
    for (m, n, k) in T6_SHAPES:
        I = well_conditioned(rng, m, n, k)
        G, PU, PV = I.G, I.PU, I.PV
        nu = 1.1 * I.sGt[0]
        dG, Qbar = rng.standard_normal((m, n)), rng.standard_normal((m, n))
        cf, cb, ct = Counter(), Counter(), Counter()
        XT, tape = chain_forward(G, PU, PV, nu, GENERIC_COEFS, cf)
        Gbar, Xbar0 = chain_backward(tape, GENERIC_COEFS, Qbar, PU, PV, nu, cb)
        dX = chain_jvp(G, PU, PV, nu, GENERIC_COEFS, dG, ct)
        T = len(GENERIC_COEFS)
        if m != n:
            assert (cf.rect, cf.square) == (2 * T, T)
            assert (cb.rect, cb.square) == (3 * T, T)
            assert (ct.rect, ct.square) == (3 * T, T)
        scale = max(1.0, abs(np.sum(Qbar * dX)))
        assert rec("T7 dot-product test", abs(np.sum(Qbar * dX) - np.sum(Gbar * dG)) / scale) < TOL
        # complex-step derivative (the chain is a polynomial map): exact to roundoff
        h = 1e-30
        cs = chain_forward(G + 1j * h * dG, PU, PV, nu, GENERIC_COEFS)[0].imag / h
        assert rec("T7 JVP vs complex step", amax(cs - dX) / max(1.0, amax(dX))) < TOL
        assert rec("T7 VJP vs complex step", abs(np.sum(Qbar * cs) - np.sum(Gbar * dG)) / scale) < TOL
        # plain central finite difference as well
        fd = fd6(lambda M: chain_forward(M, PU, PV, nu, GENERIC_COEFS)[0], G, dG, FD_H)
        assert rec("T7 JVP vs 6th-order FD", amax(fd - dX) / max(1.0, amax(dX))) < FD_TOL
        # nulling of the pulled-back cotangent
        assert rec("T7 Gbar = PU Gbar PV", amax(Gbar - PU @ Gbar @ PV)) < TOL
        assert rec("T7 Uk^T Gbar = 0, Gbar Vk = 0",
                   max(amax(I.Uk.T @ Gbar), amax(Gbar @ I.Vk))) < TOL
        # Xbar_0 itself is NOT nulled unless Qbar is; its nulled-direction part is explicit:
        #   Uk^T Xbar_0 = Uk^T Qbar [ alpha (I - B B^T) + B diag(f(s)/s) B^T ],  alpha = prod a_t
        assert amax(I.Uk.T @ Xbar0) > 1e-3
        A_, s_, Bt_ = np.linalg.svd(I.Gt / nu, full_matrices=False)
        Bm, sm = Bt_[: I.r].T, s_[: I.r]
        fs = sm.copy()
        for (a, b, c) in GENERIC_COEFS:
            fs = a * fs + b * fs ** 3 + c * fs ** 5
        alpha = np.prod([cf_[0] for cf_ in GENERIC_COEFS])
        pred = I.Uk.T @ Qbar @ (alpha * (np.eye(n) - Bm @ Bm.T) + (Bm * (fs / sm)) @ Bm.T)
        assert rec("T7 Uk^T Xbar_0 closed form", amax(I.Uk.T @ Xbar0 - pred) / max(1.0, amax(pred))) < TOL
        Gbar2, Xbar0p = chain_backward(tape, GENERIC_COEFS, PU @ Qbar @ PV, PU, PV, nu)
        sc = max(1.0, amax(Gbar))
        assert rec("T7 Gbar(Qbar) = Gbar(PU Qbar PV)", amax(Gbar - Gbar2) / sc) < TOL
        assert rec("T7 pre-projected sweep stays nulled",
                   max(amax(I.Uk.T @ Xbar0p), amax(Xbar0p @ I.Vk)) / sc) < TOL
        # self-adjointness: the reverse sweep equals the tangent sweep seeded with Qbar
        assert rec("T7 adjoint = tangent (DF* = DF)",
                   amax(Gbar - PU @ chain_jvp(G, PU, PV, nu, GENERIC_COEFS, Qbar) @ PV) / sc) < TOL


def test_T7_gram_space_equivalence():
    rng = np.random.default_rng(20)
    for (m, n, k) in T6_SHAPES:
        I = well_conditioned(rng, m, n, k)
        G, PU, PV = I.G, I.PU, I.PV
        nu = 1.1 * I.sGt[0]
        Qbar = rng.standard_normal((m, n))
        XT, tape = chain_forward(G, PU, PV, nu, GENERIC_COEFS)
        Gbar, _ = chain_backward(tape, GENERIC_COEFS, Qbar, PU, PV, nu)
        cf, cb = Counter(), Counter()
        XTg, state = gram_forward(G, PU, PV, nu, GENERIC_COEFS, cf)
        Gbarg = gram_backward(state, GENERIC_COEFS, Qbar, PU, PV, nu, cb)
        T = len(GENERIC_COEFS)
        ct = Counter()
        Gbart = gram_tangent_adjoint(state, GENERIC_COEFS, Qbar, PU, PV, nu, ct)
        if m != n:
            assert cf.rect == 2 and cf.square == 4 * T - 3
            assert cb.rect == 3 and cb.square == 6 * T - 5
            assert ct.rect == 3 and ct.square == 6 * T - 5
        sc = max(1.0, amax(Gbar))
        assert rec("T7 Gram-space forward = direct", amax(XT - XTg)) < TOL
        assert rec("T7 Gram-space adjoint = direct", amax(Gbar - Gbarg) / sc) < TOL
        assert rec("T7 Gram-space tangent-as-adjoint = direct", amax(Gbar - Gbart) / sc) < TOL


def dk_derivative(H, f, fp, dH):
    """Daleckii-Krein formula for an odd generalised matrix function (Lemma T7.4)."""
    p, q = H.shape
    A, s, Bt = svd_full(H)
    K = A.T @ dH @ Bt.T
    K1, K2 = K[:, :p], K[:, p:]
    fs = f(s)
    si, sj = s[:, None], s[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = np.where(np.abs(si - sj) > 1e-13, (fs[:, None] - fs[None, :]) / (si - sj), fp(s)[:, None] * np.ones((1, p)))
        d2 = (fs[:, None] + fs[None, :]) / (si + sj)
    Phi1 = d1 * (K1 + K1.T) / 2 + d2 * (K1 - K1.T) / 2
    Phi2 = (fs / s)[:, None] * K2
    return A @ np.hstack([Phi1, Phi2]) @ Bt


def test_T7_daleckii_krein_and_limit_to_exact_adjoint():
    rng = np.random.default_rng(21)
    I = well_conditioned(rng, 8, 12, 3)
    nu = 1.05 * I.sGt[0]
    dG, Qbar = rng.standard_normal((8, 12)), rng.standard_normal((8, 12))

    def f(s, coefs=GENERIC_COEFS):
        for (a, b, c) in coefs:
            s = a * s + b * s ** 3 + c * s ** 5
        return s

    def fp(s, coefs=GENERIC_COEFS):
        d = np.ones_like(s)
        for (a, b, c) in coefs:
            d = d * (a + 3 * b * s ** 2 + 5 * c * s ** 4)
            s = a * s + b * s ** 3 + c * s ** 5
        return d

    dX = chain_jvp(I.G, I.PU, I.PV, nu, GENERIC_COEFS, dG)
    dk = I.Up @ dk_derivative(I.H / nu, f, fp, I.Up.T @ dG @ I.Vp / nu) @ I.Vp.T
    assert rec("T7 chain JVP = Daleckii-Krein formula", amax(dX - dk) / max(1.0, amax(dX))) < TOL
    # converged Newton-Schulz chain: algorithmic adjoint -> exact adjoint of T6
    coefs = [NS5] * 9
    XT, tape = chain_forward(I.G, I.PU, I.PV, nu, coefs)
    Gbar, _ = chain_backward(tape, coefs, Qbar, I.PU, I.PV, nu)
    exact = vjp_ambient(I.G, I.PU, I.PV, Qbar)
    assert rec("T7 converged chain adjoint -> T6 adjoint", amax(Gbar - exact)) < 1e-9
    assert rec("T7 converged chain -> Qt", amax(XT - I.Qt)) < TOL


def test_T7_chain_adjoint_vs_polar_adjoint_gap_formula():
    """Corollary T7.6:  nu * ||D chain - D Polar||_{F->F} equals
    max{ |f'(x_i)|, |f[x_i,x_j]|, |f(x_i)+f(x_j)-2|/(x_i+x_j), |f(x_i)-1|/x_i (n>m) },
    x_i = sigma_i(H)/nu.  It is governed by f', not by the forward error |f-1|."""
    rng = np.random.default_rng(28)
    coefs = [(3.4445, -4.7750, 2.0315)] * 3
    for (m, n, k) in [(5, 7, 2), (5, 5, 2)]:
        I = well_conditioned(rng, m, n, k, lo=0.3)
        nu = 1.05 * I.sGt[0]
        J1, J2 = np.zeros((m * n, m * n)), np.zeros((m * n, m * n))
        for j in range(m * n):
            e = np.zeros(m * n)
            e[j] = 1.0
            J1[:, j] = chain_jvp(I.G, I.PU, I.PV, nu, coefs, e.reshape(m, n)).ravel()
            J2[:, j] = jvp_ambient(I.G, I.PU, I.PV, e.reshape(m, n)).ravel()
        x = I.sH[: m - k] / nu
        f, fp = x.copy(), np.ones_like(x)
        for (a, b, c) in coefs:
            fp = fp * (a + 3 * b * f ** 2 + 5 * c * f ** 4)
            f = a * f + b * f ** 3 + c * f ** 5
        cands = list(np.abs(fp))
        for i in range(m - k):
            for j in range(i + 1, m - k):
                cands.append(abs((f[i] - f[j]) / (x[i] - x[j])))
                cands.append(abs(f[i] + f[j] - 2) / (x[i] + x[j]))
        if n > m:
            cands += list(np.abs(f - 1) / x)
        got = nu * np.linalg.norm(J1 - J2, 2)
        assert rec("T7 ||D chain - D Polar|| formula (rel.)", abs(got - max(cands)) / max(cands)) < TOL
        assert max(cands) > 3 * np.abs(f - 1).max()      # adjoint error >> forward error here


def test_T7_nu_dependence_frobenius():
    """If nu = ||PU G PV||_F is differentiated through, the extra term is still nulled."""
    rng = np.random.default_rng(22)
    I = well_conditioned(rng, 7, 11, 2)
    G, PU, PV = I.G, I.PU, I.PV
    dG, Qbar = rng.standard_normal((7, 11)), rng.standard_normal((7, 11))
    coefs = GENERIC_COEFS[:3]

    def Fnu(M):
        return chain_forward(M, PU, PV, np.sqrt(np.sum((PU @ M @ PV) * (PU @ M @ PV))), coefs)[0]

    Gt = PU @ G @ PV
    nu = np.linalg.norm(Gt)
    XT, tape = chain_forward(G, PU, PV, nu, coefs)
    _, Xbar0 = chain_backward(tape, coefs, Qbar, PU, PV, nu)
    X0 = Gt / nu
    Gbar = PU @ (Xbar0 - np.sum(Xbar0 * X0) * X0) @ PV / nu
    h = 1e-30
    cs = Fnu(G + 1j * h * dG).imag / h
    assert rec("T7 nu=||Gt||_F: VJP vs complex step", abs(np.sum(Qbar * cs) - np.sum(Gbar * dG))) < TOL
    assert amax(I.Uk.T @ Gbar) < TOL and amax(Gbar @ I.Vk) < TOL


def test_T6_T7_adjoints_on_adversarial_families():
    """Dot-product tests of the exact (T6) and algorithmic (T7) adjoints on every
    instance family: generic, Vk inside row(G), singular subspaces, k = 1,
    k = m-1, m = n, and (T7 only: the chain is polynomial) rank-deficient H."""
    rng = np.random.default_rng(24)
    for name, I in all_instances(24):
        m, n = I.m, I.n
        G, PU, PV = I.G, I.PU, I.PV
        dG, Qbar = rng.standard_normal((m, n)), rng.standard_normal((m, n))
        if I.r == m - I.k:                       # T6 needs full row rank H
            smin = I.sH[I.r - 1]
            dQ = jvp_ambient(G, PU, PV, dG, c=I.sH[0])
            Gbar = vjp_ambient(G, PU, PV, Qbar, c=I.sH[0])
            sc = np.linalg.norm(Qbar) * np.linalg.norm(dG) / smin
            assert rec("T6 adversarial dot-product (rel. to ||DF||)",
                       abs(np.sum(Qbar * dQ) - np.sum(Gbar * dG)) / sc) < TOL, name
            assert rec("T6 adversarial nulling of Gbar (rel.)",
                       max(amax(I.Uk.T @ Gbar), amax(Gbar @ I.Vk)) * smin / np.linalg.norm(Qbar)) < TOL
            if smin / I.sH[0] > 0.05:
                fd = fd6(lambda M_: F_ambient(M_, PU, PV), G, dG, FD_H * smin)
                assert rec("T6 adversarial JVP vs FD (rel.)", amax(fd - dQ) * smin / np.linalg.norm(dG)) < FD_TOL
        nu = 1.1 * I.sGt[0] if I.r > 0 else 1.0
        XT, tape = chain_forward(G, PU, PV, nu, GENERIC_COEFS)
        Gbar, _ = chain_backward(tape, GENERIC_COEFS, Qbar, PU, PV, nu)
        cs = chain_forward(G + 1e-30j * dG, PU, PV, nu, GENERIC_COEFS)[0].imag / 1e-30
        sc = max(1.0, np.linalg.norm(Qbar) * np.linalg.norm(cs))
        assert rec("T7 adversarial dot-product vs complex step", abs(np.sum(Qbar * cs) - np.sum(Gbar * dG)) / sc) < TOL, name
        assert rec("T7 adversarial nulling of Gbar",
                   max(amax(I.Uk.T @ Gbar), amax(Gbar @ I.Vk)) / max(1.0, amax(Gbar))) < TOL
        s_out = np.linalg.svd(XT, compute_uv=False)
        assert rec("T7 adversarial: zeros of H stay zero", amax(s_out[I.r:])) < TOL


def test_T6_ill_conditioned_adjoint():
    """kappa(H) in {1, 1e4, 1e8}: the adjoint identity holds to O(kappa * eps)
    relative to the inner product itself (the derivative has norm 1/sigma_min)."""
    rng = np.random.default_rng(25)
    m, n, k = 10, 16, 3
    for kappa, tol in ((1.0, TOL), (1e4, TOL), (1e8, 1e-7)):
        Uk, Vk = orth(rng, m, k), orth(rng, n, k)
        Up, Vp = complement(Uk), complement(Vk)
        H = with_spectrum(rng, m - k, n - k, np.geomspace(1.0, 1.0 / kappa, m - k))[0]
        G = Up @ H @ Vp.T + Uk @ rng.standard_normal((k, n)) + Up @ rng.standard_normal((m - k, k)) @ Vk.T
        I = Inst(G, Uk, Vk)
        worst = 0.0
        for _ in range(5):
            dG, Qbar = rng.standard_normal((m, n)), rng.standard_normal((m, n))
            lhs = np.sum(Qbar * jvp_ambient(G, I.PU, I.PV, dG))
            rhs = np.sum(vjp_ambient(G, I.PU, I.PV, Qbar) * dG)
            worst = max(worst, abs(lhs - rhs) * (1.0 / kappa) / (np.linalg.norm(Qbar) * np.linalg.norm(dG)))
        assert rec(f"T6 dot-product, kappa={kappa:.0e} (rel. to ||DF||)", worst) < tol


# --------------------------------------------------------------------------
# T8  FLOP formulas checked against instrumented GEMM counts
# --------------------------------------------------------------------------
class Flops:
    """Counts a p x q times q x r product as 2 p q r flops."""

    def __init__(self):
        self.n = 0

    def mm(self, A, B):
        self.n += 2 * A.shape[0] * A.shape[1] * B.shape[1]
        return A @ B


def house_wy(U):
    """Compact-WY Householder QR of an orthonormal m x k matrix: Qf = I - Y T Y^T,
    Qf[:, :k] = U * diag(+-1), Qf[:, k:] = orthonormal basis of range(U)^perp."""
    m, k = U.shape
    R = U.copy()
    Y = np.zeros((m, k))
    T = np.zeros((k, k))
    for j in range(k):
        x = R[j:, j]
        alpha = -np.copysign(np.linalg.norm(x), x[0])
        v = x.copy()
        v[0] -= alpha
        tau = 2 * v[0] ** 2 / (v @ v)
        v = v / v[0]
        R[j:, j:] -= tau * np.outer(v, v @ R[j:, j:])
        Y[j:, j] = v
        T[:j, j] = -tau * T[:j, :j] @ (Y[:, :j].T @ Y[:, j])
        T[j, j] = tau
    return Y, T


def flops_formulas(m, n, k, T):
    """Closed forms (GEMM model, 2pqr per product)."""
    mk = m - k
    f = {}
    f["proj_fused_literal"] = 10 * k * m * n + 4 * k * k * m
    f["proj_fused_regrouped"] = 8 * k * m * n + 4 * k * k * m
    f["proj_two_pass"] = 8 * k * m * n
    f["proj_left_reduced_incl_lift"] = 12 * k * m * n - 4 * k * k * n
    f["proj_full_reduced_incl_lift"] = 16 * k * m * n - 8 * k * k * n
    f["proj_lazy_stage0"] = 4 * k * m * n + 12 * k * m * m + 4 * k * k * m
    f["chain_ambient"] = T * (4 * m * m * n + 2 * m ** 3)
    f["chain_left_reduced"] = T * (4 * mk * mk * n + 2 * mk ** 3)
    f["chain_full_reduced"] = T * (4 * mk * mk * (n - k) + 2 * mk ** 3)
    f["backward_chain_ambient"] = T * (6 * m * m * n + 2 * m ** 3)
    return f


def test_T8_flop_formulas_match_instrumented_counts():
    rng = np.random.default_rng(26)
    coefs = GENERIC_COEFS
    T = len(coefs)
    for (m, n, k) in [(12, 40, 3), (9, 30, 1), (10, 24, 9), (16, 64, 4)]:
        I = well_conditioned(rng, m, n, k)
        G, Uk, Vk = I.G, I.Uk, I.Vk
        nu = 1.1 * I.sGt[0]
        want = flops_formulas(m, n, k, T)

        # (a) fused formula exactly as written (three separate outer products)
        fl = Flops()
        B = fl.mm(Uk.T, G)
        C = fl.mm(G, Vk)
        D = fl.mm(Uk.T, C)
        Gt_a = G - fl.mm(Uk, B) - fl.mm(C, Vk.T) + fl.mm(fl.mm(Uk, D), Vk.T)
        assert fl.n == want["proj_fused_literal"]

        # (b) fused, regrouped as a rank-2k update  G - Uk B - (C - Uk D) Vk^T
        fl = Flops()
        B = fl.mm(Uk.T, G)
        C = fl.mm(G, Vk)
        D = fl.mm(Uk.T, C)
        Gt_b = G - fl.mm(Uk, B) - fl.mm(C - fl.mm(Uk, D), Vk.T)
        assert fl.n == want["proj_fused_regrouped"]

        # (c) two successive one-sided projections
        fl = Flops()
        G1 = G - fl.mm(Uk, fl.mm(Uk.T, G))
        Gt_c = G1 - fl.mm(fl.mm(G1, Vk), Vk.T)
        assert fl.n == want["proj_two_pass"]
        for Gt_x in (Gt_a, Gt_b, Gt_c):
            assert rec("T8 projection variants agree", amax(Gt_x - I.Gt)) < TOL

        # ambient chain
        def run_chain(X, fl):
            mm_ = X.shape[0]
            for (a, b, c) in coefs:
                A = fl.mm(X, X.T)
                M = a * np.eye(mm_) + b * A + c * fl.mm(A, A)
                X = fl.mm(M, X)
            return X

        fl = Flops()
        XT = run_chain(I.Gt / nu, fl)
        assert fl.n == want["chain_ambient"]

        # (d) left-reduced coordinates through a block Householder reflector
        Y, Tm = house_wy(Uk)
        Qf = np.eye(m) - Y @ Tm @ Y.T
        assert amax(Qf.T @ Qf - np.eye(m)) < TOL and amax(Qf[:, k:].T @ Uk) < TOL
        fl = Flops()
        HL = G[k:] - fl.mm(Y[k:], fl.mm(Tm.T, fl.mm(Y.T, G)))          # Up^T G
        HL = HL - fl.mm(fl.mm(HL, Vk), Vk.T)                            # ... PV
        n_reduce = fl.n
        XL = run_chain(HL / nu, fl)
        n_chain = fl.n - n_reduce
        lift = np.vstack([np.zeros((k, n)), XL]) - fl.mm(Y, fl.mm(Tm, fl.mm(Y[k:].T, XL)))
        assert n_chain == want["chain_left_reduced"]
        assert fl.n - n_chain == want["proj_left_reduced_incl_lift"]
        assert rec("T8 left-reduced pipeline = ambient pipeline", amax(lift - XT)) < TOL

        # (e) fully reduced coordinates (both sides)
        Yv, Tv = house_wy(Vk)
        fl = Flops()
        HL = G[k:] - fl.mm(Y[k:], fl.mm(Tm.T, fl.mm(Y.T, G)))
        Hr = HL[:, k:] - fl.mm(fl.mm(fl.mm(HL, Yv), Tv), Yv[k:].T)      # Up^T G Vp
        n_reduce = fl.n
        XH = run_chain(Hr / nu, fl)
        n_chain = fl.n - n_reduce
        Xr = np.hstack([np.zeros((m - k, k)), XH]) - fl.mm(fl.mm(fl.mm(XH, Yv[k:]), Tv.T), Yv.T)
        lift2 = np.vstack([np.zeros((k, n)), Xr]) - fl.mm(Y, fl.mm(Tm, fl.mm(Y[k:].T, Xr)))
        assert n_chain == want["chain_full_reduced"]
        assert fl.n - n_chain == want["proj_full_reduced_incl_lift"]
        assert rec("T8 fully reduced pipeline = ambient pipeline", amax(lift2 - XT)) < TOL

        # (f) lazy projection fused into stage 0: G~ is never formed
        fl = Flops()
        (a, b, c) = coefs[0]
        C = fl.mm(G, Vk)
        At = (fl.mm(G, G.T) - fl.mm(C, C.T)) / nu ** 2            # G G^T is stage 0's own Gram product
        AU = fl.mm(At, Uk)
        Wm = AU - 0.5 * fl.mm(Uk, fl.mm(Uk.T, AU))
        A0 = At - fl.mm(Uk, Wm.T) - fl.mm(Wm, Uk.T)               # PU At PU
        M0 = a * (np.eye(m) - fl.mm(Uk, Uk.T)) + b * A0 + c * fl.mm(A0, A0)
        X1 = (fl.mm(M0, G) - fl.mm(fl.mm(M0, C), Vk.T)) / nu
        stage0_own = 4 * m * m * n + 2 * m ** 3
        assert fl.n - stage0_own == want["proj_lazy_stage0"]
        A_ref = I.Gt @ I.Gt.T / nu ** 2
        X1_ref = (a * np.eye(m) + b * A_ref + c * A_ref @ A_ref) @ I.Gt / nu
        assert rec("T8 lazy stage-0 projection = explicit", amax(X1 - X1_ref)) < TOL

        # (g) Gram-space chain with lazy projection (exact-arithmetic equivalent; cf. B2)
        fl = Flops()
        C = fl.mm(G, Vk)
        At = (fl.mm(G, G.T) - fl.mm(C, C.T)) / nu ** 2
        AU = fl.mm(At, Uk)
        Wm = AU - 0.5 * fl.mm(Uk, fl.mm(Uk.T, AU))
        A = At - fl.mm(Uk, Wm.T) - fl.mm(Wm, Uk.T)
        W = None
        for t, (a, b, c) in enumerate(coefs):
            M = a * np.eye(m) + b * A + c * fl.mm(A, A)
            if t < T - 1:
                A = fl.mm(fl.mm(A, M), M)
            W = M if W is None else fl.mm(M, W)
        Wp = W - fl.mm(fl.mm(W, Uk), Uk.T)                         # W_T PU
        Qg = (fl.mm(Wp, G) - fl.mm(fl.mm(Wp, C), Vk.T)) / nu
        assert fl.n == 4 * m * m * n + (4 * T - 3) * 2 * m ** 3 + 4 * k * m * n + 14 * k * m * m + 4 * k * k * m
        assert rec("T8 Gram-space lazy pipeline = ambient pipeline", amax(Qg - XT)) < TOL

        # backward sweep flops
        _, tape = chain_forward(G, I.PU, I.PV, nu, coefs)
        fl = Flops()
        R = rng.standard_normal((m, n))
        for (X, A, M), (a, b, c) in zip(reversed(tape), reversed(coefs)):
            Z = fl.mm(R, X.T)
            Zs = Z + Z.T
            ZA = fl.mm(Zs, A)
            R = fl.mm(M, R) + fl.mm(b * Zs + c * (ZA + ZA.T), X)
        assert fl.n == want["backward_chain_ambient"]


def test_T8_json_table_consistent():
    """benchmarks/b3_nulling/flops_b3.json must equal the closed forms (Gate 3 table)."""
    import json

    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "benchmarks", "b3_nulling", "flops_b3.json")
    assert os.path.exists(path)
    tab = json.load(open(path))
    rows = tab["rows"]
    assert len(rows) == 6 * 3
    for row in rows:
        m, n, k, T = row["m"], row["n"], row["k"], row["T"]
        assert n == 4 * m and T == 4
        f = flops_formulas(m, n, k, T)
        for key, val in f.items():
            assert row["flops"][key] == val, (key, m, n, k)
        g = row["gram_reference"]
        assert g["gram_forward_ambient"] == 4 * m * m * n + (4 * T - 3) * 2 * m ** 3 + 4 * k * m * n \
            + 14 * k * m * m + 4 * k * k * m
        assert g["gram_backward_ambient"] == 6 * m * m * n + (6 * T - 5) * 2 * m ** 3 + 8 * k * m * n
        best = row["best_direct_variant"]
        tot = row["totals_forward"]
        assert tot[best] == min(tot[v] for v in tab["direct_variants"])
        # zero-regression guard (all N, in particular N = 1024): lazy, left-reduced and
        # fully reduced never exceed the two-pass baseline; both fused forms do.
        base = tot["ambient_two_pass"]
        assert tot[best] <= base and best == "left_reduced"
        for v in ("ambient_lazy_stage0", "left_reduced", "full_reduced"):
            assert tot[v] <= base, (v, m, k)
        for v in ("ambient_fused_literal", "ambient_fused_regrouped"):
            assert tot[v] > base, (v, m, k)
        assert tot["left_reduced"] <= tot["full_reduced"]


# --------------------------------------------------------------------------
# exact (rational / symbolic) checks with SymPy
# --------------------------------------------------------------------------
class PolyMat:
    """Tiny exact matrix algebra over a SymPy sparse polynomial ring (fast)."""

    def __init__(self, R):
        self.R = R

    def mat(self, lst, r, c):
        return [[self.R(lst[i * c + j]) for j in range(c)] for i in range(r)]

    def mm(self, A, B):
        z = self.R.zero
        return [[sum((A[i][l] * B[l][j] for l in range(len(B))), z) for j in range(len(B[0]))] for i in range(len(A))]

    @staticmethod
    def tr(A):
        return [list(r) for r in zip(*A)]

    @staticmethod
    def add(A, B):
        return [[x + y for x, y in zip(ra, rb)] for ra, rb in zip(A, B)]

    @staticmethod
    def sub(A, B):
        return [[x - y for x, y in zip(ra, rb)] for ra, rb in zip(A, B)]

    @staticmethod
    def sc(c, A):
        return [[c * x for x in ra] for ra in A]

    def eye(self, n):
        return [[self.R.one if i == j else self.R.zero for j in range(n)] for i in range(n)]

    def is_zero(self, A):
        return all(x == self.R.zero for ra in A for x in ra)

    def quintic(self, X, a, b, c):
        A = self.mm(X, self.tr(X))
        M = self.add(self.add(self.sc(a, self.eye(len(X))), self.sc(b, A)), self.sc(c, self.mm(A, A)))
        return self.mm(M, X), A, M


def test_sympy_exact_T5_T7():
    from sympy import Rational as Rat
    from sympy.polys.domains import QQ, ZZ
    from sympy.polys.rings import ring

    # ---- T5: exact rational projectors, symbolic coefficients a, b, c
    R, a, b, c = ring("a,b,c", QQ)
    P = PolyMat(R)
    Uk = P.mat([Rat(3, 5), Rat(4, 5), 0], 3, 1)
    Up = P.mat([Rat(-4, 5), 0, Rat(3, 5), 0, 0, 1], 3, 2)
    Vk = P.mat([Rat(5, 13), 0, Rat(12, 13), 0], 4, 1)
    Vp = P.mat([Rat(-12, 13), 0, 0, 0, 1, 0, Rat(5, 13), 0, 0, 0, 0, 1], 4, 3)
    G = P.mat([2, -1, 3, 1, 0, 4, 1, -2, 5, 1, -1, 3], 3, 4)
    assert P.is_zero(P.sub(P.mm(P.tr(Up), Up), P.eye(2))) and P.is_zero(P.mm(P.tr(Up), Uk))
    assert P.is_zero(P.sub(P.mm(P.tr(Vp), Vp), P.eye(3))) and P.is_zero(P.mm(P.tr(Vp), Vk))
    PU = P.sub(P.eye(3), P.mm(Uk, P.tr(Uk)))
    PV = P.sub(P.eye(4), P.mm(Vk, P.tr(Vk)))
    Gt = P.mm(P.mm(PU, G), PV)
    H = P.mm(P.mm(P.tr(Up), G), Vp)
    pG = P.quintic(Gt, a, b, c)[0]
    pH = P.quintic(H, a, b, c)[0]
    assert P.is_zero(P.sub(pG, P.mm(P.mm(PU, pG), PV)))              # p(Gt) = PU p(Gt) PV
    assert P.is_zero(P.sub(pG, P.mm(P.mm(Up, pH), P.tr(Vp))))        # p(Gt) = Up p(H) Vp^T
    ppG = P.quintic(pG, c, a, b)[0]                                  # a second, different stage
    assert P.is_zero(P.mm(P.tr(Uk), ppG)) and P.is_zero(P.mm(ppG, Vk))

    # ---- T7: one stage, fully symbolic 3 x 4 iterate and cotangent
    for (m, n) in ((2, 3), (3, 4)):
        names = ",".join([f"x{i}" for i in range(m * n)] + [f"r{i}" for i in range(m * n)] + ["a", "b", "c"])
        R, *gens = ring(names, ZZ)
        P = PolyMat(R)
        xs, rs, (a, b, c) = gens[: m * n], gens[m * n: 2 * m * n], gens[2 * m * n:]
        X, Rb = P.mat(xs, m, n), P.mat(rs, m, n)
        Y, A, M = P.quintic(X, a, b, c)
        phi = sum((Rb[i][j] * Y[i][j] for i in range(m) for j in range(n)), R.zero)
        grad = [[phi.diff(xs[i * n + j]) for j in range(n)] for i in range(m)]
        Z = P.mm(Rb, P.tr(X))
        Zs = P.add(Z, P.tr(Z))
        ZA = P.mm(Zs, A)
        K = P.add(P.sc(b, Zs), P.sc(c, P.add(ZA, P.tr(ZA))))
        claim = P.add(P.mm(M, Rb), P.mm(K, X))
        assert P.is_zero(P.sub(grad, claim))                         # Xbar_t = M R + K X
        if (m, n) == (2, 3):
            # Gram recursion  X_{t+1} X_{t+1}^T = M A M = (A M) M
            assert P.is_zero(P.sub(P.mm(Y, P.tr(Y)), P.mm(P.mm(A, M), M)))
            # the Jacobian of one stage is a symmetric matrix (DF* = DF), exactly
            flatY = [Y[i][j] for i in range(m) for j in range(n)]
            for i_ in range(m * n):
                for j_ in range(i_ + 1, m * n):
                    assert flatY[i_].diff(xs[j_]) == flatY[j_].diff(xs[i_])


def test_sympy_exact_T6_rational_point():
    """Exact rational check of the T6 tangent/adjoint formulas at H = S Q with
    rational SPD S and rational Q with orthonormal rows (Cayley transform)."""
    import sympy as sp

    Kc = sp.Matrix([[0, 1, -2], [-1, 0, 3], [2, -3, 0]]) / 4
    O = (sp.eye(3) - Kc) * (sp.eye(3) + Kc).inv()        # rational orthogonal 3 x 3
    Q = O[:2, :]                                          # 2 x 3, Q Q^T = I
    assert Q * Q.T == sp.eye(2)
    S = sp.Matrix([[3, 1], [1, 2]])
    H = S * Q
    dH = sp.Matrix([[1, -2, 3], [2, 0, -1]])
    Qb = sp.Matrix([[0, 1, 1], [-3, 2, 5]])

    def solve_sylv(Rhs):
        w = sp.symbols("w")
        Om = sp.Matrix([[0, w], [-w, 0]])
        eq = (S * Om + Om * S - Rhs)[0, 1]
        return Om.subs(w, sp.solve(eq, w)[0])

    Pperp = sp.eye(3) - Q.T * Q
    Om = solve_sylv(dH * Q.T - Q * dH.T)
    dQ = Om * Q + S.inv() * dH * Pperp
    dS = dH * Q.T - S * Om
    assert dS == dS.T                                     # dS symmetric
    assert dS * Q + S * dQ == dH                          # differentiated H = S Q
    assert dQ * Q.T + Q * dQ.T == sp.zeros(2, 2)          # differentiated Q Q^T = I
    Y = solve_sylv(Qb * Q.T - Q * Qb.T)
    Hb = Y * Q + S.inv() * Qb * Pperp
    assert (Qb.T * dQ).trace() == (Hb.T * dH).trace()     # exact adjoint identity


# --------------------------------------------------------------------------
# 50-digit mpmath checks of T1, T4, T6
# --------------------------------------------------------------------------
def test_mpmath_50_digits_T1_T4_T6():
    import mpmath as mp

    old = mp.mp.dps
    mp.mp.dps = 50
    try:
        rng = np.random.default_rng(23)
        m, n, k = 4, 6, 1

        def M(a):
            return mp.matrix(a.tolist())

        def qr_orth(a):
            q, _ = mp.qr(M(a))
            return q

        def mp_polar(A, tol=mp.mpf(10) ** (-40)):
            U, S, V = mp.svd_r(A)
            r = sum(1 for i in range(len(S)) if S[i] > tol * S[0]) if S[0] > 0 else 0
            out = mp.zeros(A.rows, A.cols)
            for i in range(r):
                out += U[:, i] * V[i, :]
            return out, [S[i] for i in range(len(S))], r

        def maxabs(A):
            return max(abs(A[i, j]) for i in range(A.rows) for j in range(A.cols)) if A.rows * A.cols else mp.mpf(0)

        G = M(rng.standard_normal((m, n)))
        Qu = qr_orth(rng.standard_normal((m, m)))
        Qv = qr_orth(rng.standard_normal((n, n)))
        Uk, Up = Qu[:, 0:k], Qu[:, k:m]
        Vk, Vp = Qv[:, 0:k], Qv[:, k:n]
        Im, In = mp.eye(m), mp.eye(n)
        PU, PV = Im - Uk * Uk.T, In - Vk * Vk.T
        Gt = PU * G * PV
        H = Up.T * G * Vp
        Qt, sGt, rGt = mp_polar(Gt)
        QH, sH, rH = mp_polar(H)
        e1 = maxabs(Qt - Up * QH * Vp.T)
        assert rec("mp50 T1 reduction", e1) < mp.mpf(10) ** (-44)
        assert rGt == rH == m - k
        # T1: the eps -> 0 limit definition, eps = 1e-36
        eps = mp.mpf(10) ** (-36)
        w, W = mp.eigsy(Gt.T * Gt + eps * In)
        inv_sqrt = W * mp.diag([1 / mp.sqrt(w[i]) for i in range(n)]) * W.T
        assert rec("mp50 T1 eps-limit (eps=1e-36)", maxabs(Gt * inv_sqrt - Qt)) < mp.mpf(10) ** (-30)

        # T4: spectrum of N and the gap identity
        Q, sG, rG = mp_polar(G)
        N = PU * Q * PV
        C = Q * Vk
        E = Up.T * C
        sN = mp.svd_r(N, compute_uv=False)
        sE = mp.svd_r(E, compute_uv=False)
        pred = sorted([mp.mpf(0)] * k + [mp.mpf(1)] * (m - 2 * k) + [mp.sqrt(1 - sE[i] ** 2) for i in range(k)],
                      reverse=True)
        e4 = max(abs(sN[i] - pred[i]) for i in range(m))
        assert rec("mp50 T4 sigma(N)", e4) < mp.mpf(10) ** (-40)
        ev = mp.eigsy(PU * (Im - C * C.T) * PU, eigvals_only=True)
        ev = sorted([ev[i] for i in range(m)], reverse=True)
        assert rec("mp50 T4 sigma(N)^2 = eig", max(abs(sN[i] ** 2 - ev[i]) for i in range(m))) < mp.mpf(10) ** (-44)
        wS, WS = mp.eigsy(G * G.T)
        S = WS * mp.diag([mp.sqrt(wS[i]) for i in range(m)]) * WS.T
        gap = sum(sGt[: m - k]) - sum((G.T * N)[i, i] for i in range(n))
        ident = sum(sGt[: m - k]) - sum((PU * S)[i, i] for i in range(m)) \
            + sum(((PU * C).T * (G * Vk))[i, i] for i in range(k))
        assert gap > 0
        assert rec("mp50 T4 gap identity", abs(gap - ident)) < mp.mpf(10) ** (-44)
        def fro2(A):
            return sum(A[i, j] ** 2 for i in range(A.rows) for j in range(A.cols))

        delta = fro2(Qt - N) + fro2(PU * C)
        assert sH[m - k - 1] * delta / 2 <= gap <= sH[0] * delta / 2

        # T4 case (B): Vk inside row(G), Uk := Polar(G) Vk  =>  N = Qt = Q - Uk Vk^T
        VkB, _ = mp.qr(G.T * M(rng.standard_normal((m, k))))
        VkB = VkB[:, 0:k]
        UkB = Q * VkB
        PUB, PVB = Im - UkB * UkB.T, In - VkB * VkB.T
        QtB = mp_polar(PUB * G * PVB)[0]
        assert rec("mp50 T4(B) N = Qt", maxabs(QtB - PUB * Q * PVB)) < mp.mpf(10) ** (-44)
        assert rec("mp50 T4(B) Qt = Q - Uk Vk^T", maxabs(QtB - (Q - UkB * VkB.T))) < mp.mpf(10) ** (-44)

        # T6: reduced tangent / adjoint at 50 digits
        p, q = m - k, n - k

        def mp_jvp(Hm, dHm):
            U, S_, V = mp.svd_r(Hm)
            Qm = U * V
            R = dHm * Qm.T - Qm * dHm.T
            Rh = U.T * R * U
            Oh = mp.matrix(p, p)
            for i in range(p):
                for j in range(p):
                    Oh[i, j] = Rh[i, j] / (S_[i] + S_[j])
            Sinv = U * mp.diag([1 / S_[i] for i in range(p)]) * U.T
            return U * Oh * U.T * Qm + Sinv * dHm * (mp.eye(q) - Qm.T * Qm)

        dH = M(rng.standard_normal((p, q)))
        Qb = M(rng.standard_normal((p, q)))
        dQ = mp_jvp(H, dH)
        Hb = mp_jvp(H, Qb)       # adjoint formula == tangent formula (self-adjoint)
        ip1 = sum((Qb.T * dQ)[i, i] for i in range(q))
        ip2 = sum((Hb.T * dH)[i, i] for i in range(q))
        assert rec("mp50 T6 dot-product test", abs(ip1 - ip2)) < mp.mpf(10) ** (-44)
        h = mp.mpf(10) ** (-17)
        fd = (mp_polar(H + h * dH)[0] - mp_polar(H - h * dH)[0]) / (2 * h)
        assert rec("mp50 T6 JVP vs central FD (h=1e-17)", maxabs(fd - dQ)) < mp.mpf(10) ** (-28)
        fdip = sum((Qb.T * fd)[i, i] for i in range(q))
        assert rec("mp50 T6 VJP vs central FD (h=1e-17)", abs(fdip - ip2)) < mp.mpf(10) ** (-28)
    finally:
        mp.mp.dps = old



# --------------------------------------------------------------------------
# Part II -- finite precision: (1,8,7) operands / binary32 accumulation
# (claims FP1..FP3; engine and certified chains from THM-B1)
# --------------------------------------------------------------------------
def _fp_setup(p_, q_, k, rho0, seed):
    """G (m x n), bases, and the reduced matrix H = Up^T G Vp with sigma(H) in [rho0(1+1e-5), 1]/(1+2e-6)."""
    import math
    rng = np.random.default_rng(seed)
    m, n = p_ + k, q_ + k
    Uf, _ = np.linalg.qr(rng.standard_normal((m, m)))
    Vf, _ = np.linalg.qr(rng.standard_normal((n, n)))
    Uk, Up, Vk, Vp = Uf[:, :k], Uf[:, k:], Vf[:, :k], Vf[:, k:]
    s = np.exp(rng.uniform(math.log(rho0), 0.0, p_)) if seed % 2 else rng.uniform(rho0, 1.0, p_)
    s[0], s[-1] = 1.0, rho0 * (1 + 1e-5)
    A, _ = np.linalg.qr(rng.standard_normal((p_, p_)))
    B, _ = np.linalg.qr(rng.standard_normal((q_, p_)))
    H = (A * (s / (1 + 2e-6))) @ B.T
    # anything may sit in the nulled directions of G: it must not influence the result
    G = Up @ H @ Vp.T + Uk @ rng.standard_normal((k, n)) + rng.standard_normal((m, k)) @ Vk.T
    Qt = Up @ (A @ B.T) @ Vp.T
    return G, Uk, Up, Vk, Vp, H, Qt


def _fp_chains():
    import json
    import sys
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import b1_engine as eng
    data = json.load(open(os.path.join(os.path.dirname(here), "benchmarks", "b1_minimax", "npr_chains.json")))
    return eng, {(c["m"], c["n"], c["rho0"], c["scheme"]): c for c in data["rigorous"]}


def test_FP1_reduced_coordinates_exact_nulling_and_certified_orthogonality():
    """FP1: chain run on H = Up^T G Vp in the (1,8,7) engine, lifted in binary64 / binary32:
    the nulling residual is lift-level (independent of the (1,8,7) rounding inside the chain) and the
    m-k active singular values lie in the certified B1 interval."""
    eng, chains = _fp_chains()
    for (p_, q_, rho0) in ((16, 64, 0.2), (16, 64, 0.1), (32, 128, 0.2)):
        for sch in ("SR", "SH"):
            ch = chains[(p_, q_, rho0, sch)]
            for seed in (0, 1):
                k = 4
                G, Uk, Up, Vk, Vp, H, Qt = _fp_setup(p_, q_, k, rho0, seed)
                assert amax(Up.T @ G @ Vp - H) < TOL
                X = eng.run_chain(H.astype(np.float32), ch)[-1]
                # binary64 lift
                Q = Up @ X.astype(np.float64) @ Vp.T
                sv = np.linalg.svd(Q, compute_uv=False)
                assert rec("FP1 leak U (b64 lift)", np.linalg.norm(Uk.T @ Q, 2)) < 1e-13
                assert rec("FP1 leak V (b64 lift)", np.linalg.norm(Q @ Vk, 2)) < 1e-13
                assert np.max(np.abs(sv[:p_] - 1.0)) <= ch["eps"] + 1e-12       # certified (THM-B1)
                assert sv[p_:].max() < 1e-13                                     # exactly k null values
                # binary32 lift (unrounded operands): residuals at the 2^-24 level
                Q32 = (Up.astype(np.float32) @ X @ Vp.T.astype(np.float32)).astype(np.float64)
                sv32 = np.linalg.svd(Q32, compute_uv=False)
                assert rec("FP1 leak U (b32 lift)", np.linalg.norm(Uk.T @ Q32, 2)) < 2e-6
                assert rec("FP1 leak V (b32 lift)", np.linalg.norm(Q32 @ Vk, 2)) < 2e-6
                assert np.max(np.abs(sv32[:p_] - 1.0)) <= ch["eps"] + 5e-6 and sv32[p_:].max() < 2e-6
                if sch == "SR":
                    rec("FP1 S_R reduced orthogonality error", np.max(np.abs(sv[:p_] - 1.0)))
                    assert np.max(np.abs(sv[:p_] - 1.0)) < 5e-5                   # observed ~3e-6


def test_FP2_ambient_chain_repels_the_nulled_directions():
    """FP2 (kill of 'pre-project once, iterate in ambient coordinates'): with the round-once scheme S_R
    the k structurally-zero singular values receive O(u) rounding noise every stage and are multiplied
    by p_t'(0) = c_1 > 1: geometric growth, and the active block loses the S_R accuracy as well."""
    eng, chains = _fp_chains()
    p_, q_, rho0, k = 16, 64, 0.2, 4
    ch = chains[(p_, q_, rho0, "SR")]
    c1 = [eng.monomial_from_centred(s["params"], s["centre"])[0] for s in ch["stages"]]
    assert min(c1) > 1.5
    for seed in (0, 1):
        G, Uk, Up, Vk, Vp, H, Qt = _fp_setup(p_, q_, k, rho0, seed)
        PU = np.eye(p_ + k) - Uk @ Uk.T
        PV = np.eye(q_ + k) - Vk @ Vk.T
        X0 = PU @ G @ PV
        assert amax(X0 - Up @ H @ Vp.T) < TOL
        its = eng.run_chain(X0.astype(np.float32), ch)
        null = [np.linalg.svd(X.astype(np.float64), compute_uv=False)[p_] for X in its]
        leak = [np.linalg.norm(Uk.T @ X.astype(np.float64), 2) for X in its]
        rec("FP2 ambient S_R null singular value after 6 stages", null[-1])
        assert null[0] > 1e-4                              # O(u) injection in the first stage
        assert null[-1] > 3e-2 and leak[-1] > 3e-2         # ... amplified to the 1e-1 level
        for t in (3, 4, 5):                                # late-stage growth factor ~ c_1 = 15/8
            assert 0.75 * c1[t] <= null[t] / null[t - 1] <= 1.25 * c1[t]
        # reduced coordinates on the same data: no such growth, and far better orthogonality
        Xr = eng.run_chain(H.astype(np.float32), ch)[-1].astype(np.float64)
        red = np.max(np.abs(np.linalg.svd(Xr, compute_uv=False) - 1.0))
        # final re-projection restores the constraint but not the accuracy of the active block
        Nf = PU @ its[-1].astype(np.float64) @ PV
        svn = np.linalg.svd(Nf, compute_uv=False)
        assert np.linalg.norm(Uk.T @ Nf, 2) < 1e-13 and svn[p_:].max() < 1e-13
        amb = np.max(np.abs(svn[:p_] - 1.0))
        rec("FP2 ambient+final-projection / reduced orthogonality ratio", amb / red)
        assert amb > 20.0 * red


def test_FP3_ambient_monomial_scheme_leak_is_second_order_but_still_repelled():
    """FP3: with S_H (unrounded axpy term) the null-null block is injected only at O(u^2); the left
    leak ||Uk^T X|| is an O(u) tilt.  A final projection restores exact nulling at S_H accuracy."""
    eng, chains = _fp_chains()
    p_, q_, rho0, k = 16, 64, 0.2, 4
    ch = chains[(p_, q_, rho0, "SH")]
    for seed in (0, 1):
        G, Uk, Up, Vk, Vp, H, Qt = _fp_setup(p_, q_, k, rho0, seed)
        PU = np.eye(p_ + k) - Uk @ Uk.T
        PV = np.eye(q_ + k) - Vk @ Vk.T
        its = eng.run_chain((PU @ G @ PV).astype(np.float32), ch)
        Xa = its[-1].astype(np.float64)
        sva = np.linalg.svd(Xa, compute_uv=False)
        leak = np.linalg.norm(Uk.T @ Xa, 2)
        rec("FP3 ambient S_H null singular value", sva[p_])
        rec("FP3 ambient S_H left leak", leak)
        assert sva[p_] < 1e-3 < 2e-2 and leak > 20.0 * sva[p_]     # tilt >> new singular triplet
        assert leak < 2e-2
        Nf = PU @ Xa @ PV
        svn = np.linalg.svd(Nf, compute_uv=False)
        assert np.linalg.norm(Uk.T @ Nf, 2) < 1e-13 and np.linalg.norm(Nf @ Vk, 2) < 1e-13
        assert np.max(np.abs(svn[:p_] - 1.0)) <= ch["eps"] + 2.0 * leak ** 2 + 1e-12


def test_FP_distance_to_exact_constrained_polar_is_conditioning_limited():
    """The orthogonality certificate is not a distance certificate: ||Q_hat - Polar(PU G PV)||_2 is
    governed by ||DF|| = 1/sigma_{m-k}(H) (T6.4) times the O(u) representation error of the input."""
    eng, chains = _fp_chains()
    out = {}
    for rho0 in (0.2, 0.1):
        ch = chains[(16, 64, rho0, "SR")]
        d = []
        for seed in (0, 1, 2):
            G, Uk, Up, Vk, Vp, H, Qt = _fp_setup(16, 64, 4, rho0, seed)
            X = eng.run_chain(H.astype(np.float32), ch)[-1].astype(np.float64)
            d.append(np.linalg.norm(Up @ X @ Vp.T - Qt, 2))
            orth = np.max(np.abs(np.linalg.svd(X, compute_uv=False) - 1.0))
            assert d[-1] > 50.0 * orth                     # direction error >> orthogonality error
            assert d[-1] <= 4.0 * eng.U187 * 4.0 / rho0    # <= 4 * (u sqrt(p)) / rho0, p = 16
        out[rho0] = max(d)
        rec(f"FP distance to exact polar, rho0={rho0}", out[rho0])
    assert out[0.1] > out[0.2]


# --------------------------------------------------------------------------
# Gate 4 -- impl/b3_polar_double_sided_nulling.py (left-reduced drop-in)
# --------------------------------------------------------------------------
def _impl_b3():
    import sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if os.path.join(root, "impl") not in sys.path:
        sys.path.insert(0, os.path.join(root, "impl"))
    import b3_polar_double_sided_nulling as I
    return I


def _impl_b3_case(rng, m, n, k, kappa):
    Uk, _ = np.linalg.qr(rng.standard_normal((m, k)))
    Vk, _ = np.linalg.qr(rng.standard_normal((n, k)))
    PU, PV = np.eye(m) - Uk @ Uk.T, np.eye(n) - Vk @ Vk.T
    Up = np.linalg.svd(PU)[0][:, : m - k]
    Vp = np.linalg.svd(PV)[0][:, : n - k]
    A, _ = np.linalg.qr(rng.standard_normal((m - k, m - k)))
    B, _ = np.linalg.qr(rng.standard_normal((n - k, m - k)))
    s = np.exp(rng.uniform(-np.log(kappa), 0.0, m - k))
    s[0], s[-1] = 1.0, 1.0 / kappa
    H = (A * s) @ B.T
    G = Up @ H @ Vp.T + Uk @ rng.standard_normal((k, n)) + rng.standard_normal((m, k)) @ Vk.T
    return G * 2.5, Uk, Vk, Up @ (A @ B.T) @ Vp.T, s


def test_impl_b3_fp64_reference_below_1e_11():
    I = _impl_b3()
    rng = np.random.default_rng(21)
    for (m, n, k, kappa) in ((20, 50, 3, 1e2), (33, 70, 1, 1e3), (12, 12, 5, 10.0), (40, 129, 39, 5.0)):
        G, Uk, Vk, Qt, s = _impl_b3_case(rng, m, n, k, kappa)
        Hn = np.linalg.norm(I._reduce(G, Uk, Vk, np.float64)[0])
        Q = I.nulled_polar_fp64(G, Uk, Vk, rho0=2.5 * s.min() / Hn * (1 - 1e-9))
        assert rec("impl B3 fp64 vs polar(P_U G P_V)", amax(Q - Qt)) < 1e-11


def test_impl_b3_engine_nulling_and_orthogonality():
    I = _impl_b3()
    rng = np.random.default_rng(22)
    for (m, n, k, kappa) in ((260, 1030, 4, 1e2), (130, 300, 16, 30.0), (64, 200, 1, 1e3)):
        G, Uk, Vk, Qt, s = _impl_b3_case(rng, m, n, k, kappa)
        Q, info = I.nulled_polar_187(G, Uk, Vk, kappa=kappa)
        Q64 = Q.astype(np.float64)
        sv = np.linalg.svd(Q64, compute_uv=False)
        assert rec("impl B3 engine U_k^T Q", np.linalg.norm(Uk.T @ Q64, 2)) < 2e-6
        assert rec("impl B3 engine Q V_k", np.linalg.norm(Q64 @ Vk, 2)) < 2e-6
        assert np.max(np.abs(sv[: m - k] - 1.0)) < 2e-5 and sv[m - k:].max() < 2e-6
        assert np.linalg.norm(Q64 - Qt, 2) <= 4.0 * 2.0 ** -8 * kappa + 1e-2      # conditioning-limited distance
        assert info["k"] == k

if __name__ == "__main__":
    import sys
    import time

    t0 = time.time()
    tests = [(k_, v_) for k_, v_ in sorted(globals().items()) if k_.startswith("test_") and callable(v_)]
    for name, fn in tests:
        t1 = time.time()
        fn()
        print(f"PASS {name:55s} {time.time() - t1:6.2f}s")
    print(f"\nall {len(tests)} tests passed in {time.time() - t0:.2f}s\n")
    print("max-error ledger")
    for key in sorted(LEDGER):
        print(f"  {key:50s} {LEDGER[key]:.3e}")
    sys.exit(0)
