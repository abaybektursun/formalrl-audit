"""B5 algebra piece: adjoints of the Schatten-2p ladder, probe certificates, bracket, B1 depth hook.
Run: OMP_NUM_THREADS=1 python3 -m pytest -q test_b5_algebra_piece.py   (< 10 s)"""
import math, os, sys
import numpy as np
import pytest
import mpmath as mp
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import b5_algebra as B
import b5_mc as mc


def _mat(m, n, s, rng):
    U, _ = np.linalg.qr(rng.standard_normal((m, m)))
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))
    S = np.zeros((m, n)); S[np.arange(len(s)), np.arange(len(s))] = s
    return U @ S @ V.T


CASES = {
    "generic": lambda r: _mat(12, 20, np.logspace(0, -3, 12), r),
    "rank_deficient": lambda r: _mat(12, 20, np.r_[1.0, 0.5, 0.2, np.zeros(9)], r),
    "sigma1_mult3": lambda r: _mat(12, 20, np.r_[1, 1, 1, np.logspace(-0.1, -2, 9)], r),
    "tall_m_gt_n": lambda r: _mat(15, 7, np.logspace(0, -8, 7), r),     # kappa = 1e8 on the range
    "near_mult": lambda r: _mat(10, 13, np.r_[1, 1 - 1e-9, np.logspace(-1, -3, 8)], r),
}


# ------------------------------------------------------------------ Task 1: forward / adjoint / HVP
@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("J", [0, 1, 2, 3])
def test_ladder_adjoints(case, J):
    rng = np.random.default_rng(hash(case) % 2 ** 32 + J)
    G = CASES[case](rng)
    p = 2 ** (J + 1)
    ref = B.grad_svd(G, p)
    sc = np.abs(ref).max()
    for g in (B.ladder_vjp_generic(G, J), B.ladder_vjp_commuting(G, J), B.grad_closed_form(G, p),
              B.ladder_normalised_vjp(G, J)):
        assert np.abs(g - ref).max() / sc < 1e-12
    d = rng.standard_normal(G.shape)
    nu, nud = B.ladder_jvp(G, J, d)
    gb = B.ladder_vjp_generic(G, J, nubar=0.7)
    assert abs(np.sum(gb * d) - 0.7 * nud) <= 1e-11 * max(1.0, abs(nud))          # dot-product test
    assert abs(B.nu_complex_step(G, J, d) - nud) <= 1e-12 * max(1.0, abs(nud))
    H, Hc = B.ladder_hvp(G, J, d), B.grad_complex_step(G, J, d)
    assert np.abs(H - Hc).max() <= 1e-11 * max(1.0, np.abs(Hc).max())
    s = np.linalg.svd(G, compute_uv=False)
    assert abs(nu - np.sum(s ** (2 * p)) ** (1 / (2 * p))) <= 1e-14 * nu
    assert s[0] * (1 - 1e-14) <= nu <= np.count_nonzero(s > 1e-300) ** (1 / (2 * p)) * s[0] * (1 + 1e-14)


def test_normalised_ladder_no_overflow_and_homogeneity():
    rng = np.random.default_rng(7)
    G = CASES["generic"](rng)
    for c in (1e-150, 1e150):
        lognu, _ = B.ladder_normalised(c * G, 5)                       # p = 64: plain ladder would overflow
        assert abs(lognu - (math.log(c) + B.ladder_normalised(G, 5)[0])) < 1e-12 * abs(lognu)
        g = B.ladder_normalised_vjp(c * G, 5)
        assert np.abs(g - B.grad_svd(G, 64)).max() < 1e-12              # grad is 0-homogeneous


def test_sympy_gradient_and_reverse_recursion():
    g = sp.Matrix(2, 3, sp.symbols("g0:6"))
    A = g * g.T
    for p in (2, 4):
        s = sp.expand((A ** p).trace())
        grad = sp.Matrix(2, 3, lambda i, j: sp.diff(s, g[i, j]))
        assert sp.expand(grad - 2 * p * A ** (p - 1) * g) == sp.zeros(2, 3)
    # reverse recursion Abar_j = Abar_{j+1} A_j + A_j Abar_{j+1}  ==  c 2^(J-j) A^(2^(J+1)-2^j)  (J = 2)
    a = sp.symbols("a0:3"); As = sp.Matrix([[a[0], a[1]], [a[1], a[2]]]); c = sp.Symbol("c")
    J = 2
    Ab = c * As ** (2 ** J)
    for j in range(J - 1, -1, -1):
        Aj = As ** (2 ** j)
        Ab = sp.expand(Ab * Aj + Aj * Ab)
        assert sp.expand(Ab - c * 2 ** (J - j) * As ** (2 ** (J + 1) - 2 ** j)) == sp.zeros(2, 2)
    # Beta tails: m = 3 -> sqrt(eps); m = 2 -> (2/pi) asin(sqrt(eps)); Gautschi ratio -> 1
    t, e = sp.symbols("t e", positive=True)
    for m, closed in ((3, sp.sqrt(e)), (2, 2 / sp.pi * sp.asin(sp.sqrt(e)))):
        dens = t ** sp.Rational(-1, 2) * (1 - t) ** sp.Rational(m - 3, 2) / sp.beta(sp.Rational(1, 2), sp.Rational(m - 1, 2))
        val = sp.integrate(dens, (t, 0, e))
        assert abs(float((val - closed).subs(e, sp.Rational(1, 7)))) < 1e-14


def test_mpmath_50_digits_gradient():
    mp.mp.dps = 80
    rng = np.random.default_rng(11)
    G = rng.standard_normal((3, 4))
    Gm = mp.matrix(G.tolist())
    p = 4
    def nu(M):
        Ap = (M * M.T) ** p
        return sum(Ap[i, i] for i in range(3)) ** (mp.mpf(1) / (2 * p))
    A = Gm * Gm.T
    num = nu(Gm)
    grad = num ** (1 - 2 * p) * (A ** (p - 1)) * Gm
    h = mp.mpf(10) ** -30
    for (i, j) in [(0, 0), (1, 2), (2, 3)]:
        E = mp.zeros(3, 4); E[i, j] = 1
        fd = (nu(Gm + h * E) - nu(Gm - h * E)) / (2 * h)
        assert abs(fd - grad[i, j]) < mp.mpf(10) ** -45
    g64 = B.ladder_vjp_generic(G, 1)
    assert max(abs(float(grad[i, j]) - g64[i, j]) for i in range(3) for j in range(4)) < 1e-13
    mp.mp.dps = 15


def test_surrogate_gradient_error():
    rng = np.random.default_rng(5)
    for s in (np.logspace(0, -2, 10), np.r_[1, 0.99, 0.5, 0.1], np.r_[1, 0.3, 0.3, 0.3, 0.01]):
        G = _mat(len(s), len(s) + 3, s, rng)
        U, sv, Vt = np.linalg.svd(G, full_matrices=False)
        for p in (2, 4, 16, 64):
            D = B.grad_svd(G, p) - np.outer(U[:, 0], Vt[0])
            e2, eF = B.surrogate_error(sv, p)
            assert abs(np.linalg.norm(D, 2) - e2) < 1e-13 and abs(np.linalg.norm(D) - eF) < 1e-13
            assert e2 <= B.surrogate_bound(sv, p) * (1 + 1e-12)
    # multiplicity r: grad nu_p -> (1/r) U_1 V_1^T  (min-norm Clarke subgradient of sigma_1)
    G = CASES["sigma1_mult3"](rng)
    U, sv, Vt = np.linalg.svd(G, full_matrices=False)
    lim = U[:, :3] @ Vt[:3] / 3
    errs = [np.abs(B.grad_svd(G, p) - lim).max() for p in (8, 64, 512)]
    assert errs[0] > errs[1] > errs[2] and errs[2] < 2e-3


# ------------------------------------------------------------------ Task 2: probability
def test_beta_tail_bound_and_sharpness():
    mp.mp.dps = 50
    for m in (1, 2, 3, 5, 17, 256, 4096, 10 ** 6):
        for eps in (1e-30, 1e-12, 1e-6, 1e-3, 0.05):
            if B.beta_tail_bound(eps, m) >= 1:
                continue                                   # trivially true
            ex = 0.0 if m == 1 else float(B.beta_tail_mp(eps, m))
            assert ex <= B.beta_tail_bound(eps, m)
            if m > 1:
                assert abs(ex - B.beta_tail(eps, m)) <= 1e-11 * ex + 1e-300
    # sharpness of sqrt(2/pi): ratio -> 1 as m -> inf with m*eps -> 0
    m = 10 ** 6
    eps = 1e-6 / m
    ex = float(B.beta_tail_mp(eps, m))
    assert abs(B.beta_tail_bound(eps, m) / ex - 1) < 1e-5
    mp.mp.dps = 15


@pytest.mark.parametrize("spec", ["rank1", "flat", "geom"])
def test_mc_moment_probe(spec):
    rng = np.random.default_rng({"rank1": 1, "flat": 2, "geom": 3}[spec])
    m = 32
    lam = {"rank1": np.r_[1.0, np.zeros(m - 1)], "flat": np.r_[1.0, np.full(m - 1, 0.999)],
           "geom": 0.9 ** np.arange(m)}[spec]
    ff, fc, d, sd, lo = mc.mc_moment(lam, 5, 1e-3, 300_000, rng)
    assert lo >= -1e-14                                   # theta_k <= lambda_1 always
    assert abs(fc - d) < 5 * sd                           # P(c^2 < eps) = I_eps exactly
    assert ff <= d + 5 * sd                               # failure <= delta
    if spec == "rank1":
        assert abs(ff - d) < 5 * sd                       # sharp


def test_lanczos_chebyshev_certificate():
    rng = np.random.default_rng(9)
    for lam in (np.r_[1.0, np.full(23, 0.8)], 0.93 ** np.arange(24)):
        fr, viol, worst, g = mc.mc_lanczos(lam, 6, 1e-3, 40_000, rng)
        assert viol == 0 and worst >= -1e-12 and fr <= 1e-3 + 5 * math.sqrt(1e-3 / 40_000)


def test_bracket_deterministic_and_probe():
    rng = np.random.default_rng(4)
    for lam in (np.ones(48), 0.9 ** np.arange(48), np.r_[1.0, np.zeros(47)]):
        ok, fr = mc.mc_bracket(lam, 1, 1e-3, 200_000, rng)
        assert ok and fr <= 1e-3 + 5 * math.sqrt(1e-3 / 2e5)
    G = CASES["generic"](rng)
    s1 = np.linalg.norm(G, 2)
    for J in (0, 2):
        r = B.certified_bracket(G, J=J, rng=rng)
        assert r["l0"] <= s1 * (1 + 1e-14) and r["u0"] >= s1 * (1 - 1e-14)
    r = B.certified_bracket(G, k=20, delta=1e-6, rng=rng, mode="probe")
    assert r["l0"] <= s1 * (1 + 1e-14) and abs(r["u0"] / r["l0"] - r["eps"] ** (-1 / 40)) < 1e-14
    assert mc.mc_direct_matrix(G, 7, 20, rng) < 1e-13


def test_costs_and_crossover_zero_regression_N1024():
    m, n = 256, 1024
    for delta in (1e-6, 1e-12):
        for f in (4.0, 2.0, 1.5, 1.1):
            J = B.J_ladder(f, m)
            assert m ** (1 / (2 * 2 ** (J + 1))) <= f * (1 + 1e-15)
            assert B.flops_moment(m, n, B.k_moment(f, delta, m)) < B.flops_ladder(m, n, J)
            assert B.flops_lanczos(m, n, B.k_lanczos(f, delta, m)) < B.flops_ladder(m, n, J)
    assert B.k_moment(2.0, 1e-6, 256) == 24 and B.k_lanczos(2.0, 1e-6, 256) == 9
    # Dixon's 0.8 is sqrt(2/pi) = 0.7979 (our sharp constant)
    assert abs(math.sqrt(2 / math.pi) - 0.8) < 2.2e-3


def test_b1_depth_hook():
    import b1_chainlib as C
    def depth(rho0, target):
        r = C.greedy_recursion(rho0, 5, 14, eta=0, dps=30)
        return next(t for t, e in enumerate(r["eps"]) if e is not None and e <= target)
    assert depth(1e-3, 1e-3) == 6 and depth(1e-3 / 4.257, 1e-3) == 7
    assert depth(1e-4, 2.0 ** -8) == 8 and depth(1e-4 / 2.0, 2.0 ** -8) == 8
