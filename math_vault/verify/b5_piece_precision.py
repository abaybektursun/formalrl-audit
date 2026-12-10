"""B5 precision piece: machine checks for every claim (run with OMP_NUM_THREADS=1, < 10 s).

Claims:
 P1 (PROVEN)  exact ladder sandwich sigma_1 <= nu_p <= m^(1/2p) sigma_1, p = 2^(J+1), equality cases.
 P2 (PROVEN)  certified ladder nu_hat >= sigma_1(G) for E (1,8,7)-engine and S (binary32) squarings,
              any-tree and chunked accumulation, binary32 or (1,8,7) inputs, non-power-of-two shapes.
 P3 (PROVEN)  the per-level ingredients: componentwise accumulation bound with tree height h,
              Collatz-Wielandt upper bounds, exact symmetry after mirroring, Cholesky backward error.
 P4 (PROVEN)  certified sigma_min lower bound l_0 <= sigma_min (never wrong); binary32 limit and
              binary64 reference route (MEASURED tightness).
 R1-R3 (REFUTED: 'naive ladder never undershoots') explicit counterexamples.
 M1 (MEASURED) certificate tightness and optimal-depth behaviour.
"""
import math
import sys

import numpy as np
import pytest

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from b5_cert import (U32, U64, certified_ladder, certified_sigma_min, chol_right_looking, cost_model,  # noqa: E402
                     cw_gram_abs, cw_sym, engine_product, gam, gram_sequential32, make_G, mirror, rn_1_8_7,
                     schatten)


def s1_of(G):
    return float(np.linalg.svd(np.asarray(G, np.float64), compute_uv=False)[0])


# ---------------- P1: exact-arithmetic sandwich ----------------
@pytest.mark.parametrize("kind", ["gauss", "flat", "geom", "cluster", "rank1noise"])
def test_P1_exact_sandwich(kind):
    rng = np.random.default_rng(11)
    m, n = 24, 70
    G = make_G(m, n, kind, 1e3, rng, in187=False).astype(np.float64)
    s1 = s1_of(G)
    for J in range(6):
        p = 2 ** (J + 1)
        nu = schatten(G, p)
        assert s1 * (1 - 1e-12) <= nu <= m ** (1 / (2 * p)) * s1 * (1 + 1e-12)
        # ladder identity: ||(G G^T)^(2^J)||_F^(1/2^(J+1)) == Schatten-2p norm, p = 2^(J+1)
        A = (G / s1) @ (G / s1).T
        for _ in range(J):
            A = A @ A
        assert abs(s1 * np.linalg.norm(A) ** (1 / 2 ** (J + 1)) - nu) <= 1e-10 * nu
    if kind == "flat":   # upper equality case
        assert abs(schatten(G, 4) / (m ** (1 / 8) * s1) - 1) < 1e-6   # float32 storage of Q


def test_P1_rank_one_equality():
    G = np.outer(np.arange(1, 6), np.arange(1, 9)).astype(np.float64)
    assert abs(schatten(G, 16) / s1_of(G) - 1) < 1e-13


# ---------------- P2: certified ladder never undershoots ----------------
CASES = [(16, 16, "flat"), (33, 101, "gauss"), (40, 97, "geom"), (64, 128, "cluster"), (31, 64, "rank1noise"),
         (48, 200, "gauss")]


@pytest.mark.parametrize("m,n,kind", CASES)
def test_P2_certified_upper_bound(m, n, kind):
    rng = np.random.default_rng(m * 1000 + n)
    for in187 in (True, False):
        G = make_G(m, n, kind, 1e4, rng, in187=in187)
        G = G * np.float32(2.0 ** rng.integers(-40, 40))       # extreme dynamic range, prescaling must cope
        s1 = s1_of(G)
        for mode in ("E", "S"):
            for chunk in (None, 7):
                _, _, info = certified_ladder(G, 4, mode=mode, chunk=chunk, return_info=True)
                for J, (nh, nn) in enumerate(info["all"]):
                    assert nh >= s1, (mode, chunk, J, nh / s1)
                    p = 2 ** (J + 1)
                    assert nh <= m ** (1 / (2 * p)) * s1 * 1.08      # tightness at these sizes
                    assert nh <= schatten(G, p) * 1.06


def test_P2_extreme_kappa_and_zero_rows():
    rng = np.random.default_rng(5)
    G = make_G(32, 64, "geom", 1e8, rng, in187=False)
    G[3] = 0.0                                              # rank-deficient, exact zero row
    s1 = s1_of(G)
    for mode in ("E", "S"):
        _, _, info = certified_ladder(G, 5, mode=mode, return_info=True)
        assert all(nh >= s1 for nh, _ in info["all"])
    assert certified_ladder(np.zeros((4, 9), np.float32), 2) == (0.0, 0.0)


# ---------------- P3: ingredients ----------------
def test_P3_accumulation_bound_and_heights():
    rng = np.random.default_rng(2)
    X = rn_1_8_7(rng.standard_normal((20, 300)).astype(np.float32))
    exact = X.astype(np.float64) @ X.T.astype(np.float64)      # exact: 16-bit products, < 53-bit sums
    absX = np.abs(X.astype(np.float64))
    for chunk, hexp in ((None, 299), (16, 15 + 18), (300, 299)):
        C, h = engine_product(X, X.T, mode="E", chunk=chunk)
        assert h == hexp
        assert np.all(np.abs(C - exact) <= gam(h) * (absX @ absX.T) * (1 + 1e-12))
    Cm = mirror(C)
    assert np.array_equal(Cm, Cm.T) and np.array_equal(np.triu(Cm), np.triu(C))


def test_P3_collatz_wielandt_rigorous():
    rng = np.random.default_rng(3)
    for _ in range(5):
        A = rng.standard_normal((30, 30))
        W = np.abs(A + A.T)
        assert cw_sym(W, 1) >= np.max(np.linalg.eigvalsh(W))
        assert cw_sym(W, 20) <= np.max(np.linalg.eigvalsh(W)) * 1.01
        X = rng.standard_normal((12, 50))
        r = np.linalg.norm(np.abs(X), 2) ** 2
        assert r <= cw_gram_abs(X, 1) and cw_gram_abs(X, 20) <= 1.01 * r


def test_P3_cholesky_backward_error_lemma():
    rng = np.random.default_rng(4)
    m = 60
    G = rng.standard_normal((m, 3 * m)).astype(np.float32)
    M = (G @ G.T).astype(np.float32)
    M = mirror(M)
    R = chol_right_looking(M, np.float32).astype(np.float64)
    dM = R.T @ R - M.astype(np.float64)
    g = gam(m + 1)
    d = np.diag(M).astype(np.float64)
    assert np.all(np.abs(dM) <= g / (1 - g) * np.sqrt(np.outer(d, d)) * (1 + 1e-9))
    assert np.linalg.norm(dM, 2) <= g / (1 - g) * d.sum()


# ---------------- P4: certified lower bound ----------------
def test_P4_sigma_min_certificate():
    rng = np.random.default_rng(7)
    m, n = 48, 160
    for kappa in (1.0001, 3.0, 10.0, 100.0, 1e3, 1e4):
        G = make_G(m, n, "geom", kappa, rng)
        s = np.linalg.svd(G.astype(np.float64), compute_uv=False)
        l32, _ = certified_sigma_min(G, prec="32")
        l32c, _ = certified_sigma_min(G, chunk=16, prec="32")
        l64, _ = certified_sigma_min(G, prec="64", iters=30)
        smin = s[-1]
        for l0 in (l32, l32c, l64):
            assert 0.0 <= l0 <= smin
        kap = s[0] / smin
        if kap <= 11:
            assert l32 >= 0.95 * smin and l32c >= 0.97 * smin
        if kap >= 300:
            assert l32 == 0.0 and l32c == 0.0          # binary32 route cannot certify (proved floor)
        assert l64 >= 0.999 * smin                     # binary64 route: tight across kappa <= 1e4


def test_P4_binary32_floor_explained():
    """No binary32 certificate once sigma_min^2 <= e_G = gamma_h rho(|G~||G~|^T) (Gram error budget)."""
    rng = np.random.default_rng(8)
    G = make_G(48, 160, "geom", 1e3, rng)
    l0, info = certified_sigma_min(G, prec="32")
    smin = np.linalg.svd(G.astype(np.float64), compute_uv=False)[-1]
    assert info["eG"] * 4.0 ** info["kG"] > smin ** 2 and l0 == 0.0


# ---------------- R1-R3: naive ladder undershoots (counterexamples) ----------------
def test_R1_tie_coherent_counterexample():
    G = np.ones((257, 257), np.float32)                # exactly (1,8,7); sigma_1 = 257
    for J in range(1, 5):
        nh, nn = certified_ladder(G, J, mode="E")
        pred = (256 / 257) ** (1 - 2.0 ** -J)          # 257 -> 256 (tie to even) at every level
        assert abs(nn / 257 - pred) < 1e-9
        assert nn < 257 * (1 - 1.9e-3)                 # undershoot > B1's blow-up threshold 5e-4
        assert 257 <= nh <= 257 * (1 + 3e-5)           # certificate holds and is tight


def test_R2_binary32_input_counterexample():
    x = np.float32(1 + 2 ** -8 - 2 ** -16)             # rounds DOWN to 1 in (1,8,7)
    G = x * np.ones((257, 257), np.float32)
    s1 = float(x) * 257
    nh, nn = certified_ladder(G, 4, mode="E")
    assert nn / s1 < 1 - 7e-3 and s1 <= nh <= s1 * (1 + 3e-5)


def test_R3_sequential_accumulation_counterexample():
    m, n = 8, 32768
    G = np.full((m, n), 2.0 ** -12, np.float32)
    G[:, 0] = 1.0                                       # rank one; every a^2 = 2^-24 is lost (tie to even)
    s1 = math.sqrt(m * (1 + (n - 1) * 2.0 ** -24))
    for mode in ("E", "S"):
        nh, nn = certified_ladder(G, 2, mode=mode, gram=gram_sequential32)
        assert abs(nn - math.sqrt(m)) < 1e-12 * s1     # naive = sqrt(m): undershoot 1-(1+(n-1)2^-24)^(-1/2)
        assert nn / s1 < 1 - 9.7e-4
        assert s1 <= nh <= s1 * (1 + 1e-5)


def test_R4_random_rank_one_naive_undershoot_measured():
    rng = np.random.default_rng(0)
    worst = 1.0
    for _ in range(12):
        G = rn_1_8_7(np.outer(rng.standard_normal(32), rng.standard_normal(96)).astype(np.float32))
        s1 = s1_of(G)
        for J in (1, 2, 3):
            nh, nn = certified_ladder(G, J, mode="E")
            assert nh >= s1
            worst = min(worst, nn / s1)
    assert worst < 1 - 1e-5                             # inside B1's blow-up window [1e-6, 5e-4]


# ---------------- M1 / Gate 3: cost model and optimal depth ----------------
def test_M1_cost_model_and_depth():
    c = cost_model(1024, 3)
    m, n = 256, 1024
    assert c["flops"] == 2 * m * m * n + 6 * m ** 3 and c["wire"] == 3 * m * (m + 1)
    assert c["bytes"] == 2 * m * n + 10 * m * m
    # flat spectrum (worst case for the ladder): deeper is better while (1+eps)^2 < sqrt(m)
    rng = np.random.default_rng(9)
    G = make_G(64, 256, "flat", rng=rng)
    s1 = s1_of(G)
    _, _, info = certified_ladder(G, 5, mode="E", return_info=True)
    f = [nh / s1 for nh, _ in info["all"]]
    assert all(f[j + 1] < f[j] for j in range(5))
    for J, fj in enumerate(f):
        assert fj <= 64 ** (1 / 2 ** (J + 2)) * 1.01
