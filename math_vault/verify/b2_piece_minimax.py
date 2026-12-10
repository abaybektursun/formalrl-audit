"""B2 minimax-side tests (OMP_NUM_THREADS=1, < 10 s).  Run: pytest -q test_b2_minimax_piece.py"""
import itertools
import math
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import b2_gram as G  # noqa: E402


def _gram(m, kappa, spec, seed):
    rng = np.random.default_rng(seed)
    return G.gram_from_spectrum(G.spectrum(spec, m, kappa), rng)


# ---------------------------------------------------------------- 1. exact algebra (PROVEN, checked in binary64)
@pytest.mark.parametrize("kappa", [16.0, 256.0])
def test_exact_algebra_all_representations(kappa):
    T, ch, rh, E = G.stages_needed(1 / kappa, 1e-6, 5)
    A0, U_, lam = _gram(40, kappa, "log", 1)
    Wx = (U_ * G.w_eval(ch, lam)) @ U_.T                       # w(A_0) = f(sqrt A_0) A_0^{-1/2}
    nW = np.linalg.norm(Wx, 2)
    for W in (G.gram_R1(A0, ch, "D"), G.gram_R2(A0, ch, "D"), G.gram_R4(A0, ch, "D", rh)):
        assert np.linalg.norm(W - Wx, 2) / nW < 1e-11
        assert np.linalg.norm(W @ A0 - A0 @ W, 2) / nW < 1e-12   # commutes with A_0
    # Q Q^T = f(sqrt A_0)^2 exactly: orthogonality error = max |f(sigma)^2 - 1| <= 2 eps + eps^2
    oe = G.orth_err(Wx, A0)
    f2 = np.max(np.abs(G.f_eval(ch, np.sqrt(lam)) ** 2 - 1))
    assert abs(oe - f2) < 1e-14 * kappa ** 2 and oe <= 2 * E + E * E + 1e-14 * kappa ** 2
    # w is a polynomial of degree (5^T - 1)/2 (R3 reproduces it exactly in binary64)
    if kappa == 16.0:
        T3, ch3, rh3, E3 = G.stages_needed(1 / kappa, 1e-2, 5)
        W3, N = G.gram_R3(A0, ch3, "D", kappa ** -2)
        Wx3 = (U_ * G.w_eval(ch3, lam)) @ U_.T
        assert N == (5 ** T3 - 1) // 2
        assert np.linalg.norm(W3 - Wx3, 2) / np.linalg.norm(Wx3, 2) < 1e-11


# ---------------------------------------------------------------- 2. Theorem G1 (exact split identity + bound)
def test_G1_split_identity_and_bound():
    kappa = 128.0
    A0, U_, lam = _gram(32, kappa, "half", 2)
    rng = np.random.default_rng(3)
    D = rng.standard_normal(A0.shape) * 1e-6
    D = (D + D.T) / 2
    Ah = A0 + D
    T, ch, rh, E = G.stages_needed(1 / kappa, 1e-4, 5)
    for W in (G.gram_R2(Ah, ch, "D"), G.gram_R2(Ah, ch, "D") + 1e-3 * rng.standard_normal(A0.shape)):
        I = np.eye(len(A0))
        lhs = W @ A0 @ W.T - I
        rhs = (W @ Ah @ W.T - I) - W @ D @ W.T
        assert np.linalg.norm(lhs - rhs, 2) < 1e-10 * max(1.0, np.linalg.norm(lhs, 2))
        eG = np.linalg.norm(W @ Ah @ W.T - I, 2)
        lh, Uh = np.linalg.eigh(Ah)
        S = Uh / np.sqrt(lh)
        theta = np.linalg.norm(S.T @ D @ S, 2)
        err = np.linalg.norm(lhs, 2)
        assert err <= eG + (1 + eG) * theta + 1e-12
        assert err >= theta * (1 - eG) - eG - 1e-12        # reverse triangle: G1 is two-sided


# ---------------------------------------------------------------- 3. Theorem G2 (lower bound, any Gram algorithm)
@pytest.mark.parametrize("u_in,kappa", [(2.0 ** -8, 4.0), (2.0 ** -8, 12.0), (2.0 ** -24, 1024.0), (2.0 ** -24, 3000.0)])
def test_G2_lower_bound(u_in, kappa):
    x = u_in * kappa ** 2
    assert x <= 1
    m = 16
    A0, U_, lam = _gram(m, kappa, "log", 4)
    v = U_[:, np.argmin(lam)]
    D = u_in * np.outer(v, v)                       # ||D|| = u_in ||A_0||; A_0 - D >= 0
    rng = np.random.default_rng(5)
    T, ch, rh, E = G.stages_needed(1 / kappa, 1e-8, 5)
    cands = [G.gram_R2(A0, ch, "D"), (U_ / np.sqrt(lam)) @ U_.T]
    for _ in range(20):                             # random admissible outputs near A^{-1/2}
        P = np.eye(m) + 0.3 * x * rng.standard_normal((m, m))
        cands.append(P @ cands[1])
    for W in cands:
        e = max(G.orth_err(W, A0 + D), G.orth_err(W, A0 - D))
        assert e >= x / (1 + x) - 1e-12
    # near-tightness: W = A_0^{-1/2} attains exactly x
    e = max(G.orth_err(cands[1], A0 + D), G.orth_err(cands[1], A0 - D))
    assert abs(e - x) < 1e-9 * max(1, x) + 1e-12
    assert G.kappa_lower_bound_any(2.0 ** -8, 0.05) == pytest.approx(math.sqrt(0.05 * 256 / 0.95), rel=1e-12)


# ---------------------------------------------------------------- 4. square counts match instrumented products
def test_square_counts_instrumented(monkeypatch):
    calls = {"n": 0}

    def counting_ctx(prec):
        def mm(a, b):
            calls["n"] += 1
            return np.asarray(a, np.float64) @ np.asarray(b, np.float64)
        return np.float64, mm, (lambda z: z)
    monkeypatch.setattr(G, "ctx", counting_ctx)
    A0, U_, lam = _gram(12, 16.0, "log", 6)
    for degs in ([5] * 4, [3, 5, 7, 9], [9, 9], [3], [5], [7, 3, 3, 5, 9]):
        ch, rh, E = G.greedy_chain(1 / 16.0, degs)
        for fn in (lambda: G.gram_R1(A0, ch, "D"), lambda: G.gram_R2(A0, ch, "D"), lambda: G.gram_R4(A0, ch, "D", rh)):
            calls["n"] = 0
            fn()
            assert calls["n"] == G.gram_squares(degs)
    assert G.gram_squares([5] * 6) == 4 * 6 - 3 and G.gram_squares([3] * 5) == 3 * 5 - 3


# ---------------------------------------------------------------- 5. engine m x m: horizon collapse (MEASURED)
def test_engine_horizon_measured():
    errs = {}
    for kappa in (4.0, 64.0):
        T, ch, rh, E = G.stages_needed(1 / kappa, 1e-6, 5)
        A0, U_, lam = _gram(64, kappa, "half", 7)
        W = G.gram_R2(A0, ch, "E")
        errs[kappa] = np.inf if W is None else G.orth_err(W, A0)
    assert errs[4.0] < 0.05 and not (errs[64.0] < 1.0)       # works at 4, destroyed (or diverges) at 64
    assert errs[4.0] <= 2e-12 + G.C_G_ENGINE * G.U["E"] * 16 + 1e-5


# ---------------------------------------------------------------- 6. binary32 m x m: err <= 2 eps + c_G u kappa^2 (MEASURED)
def test_binary32_law_and_theta_dominance():
    m = 64
    for kappa in (64.0, 1024.0):
        T, ch, rh, E = G.stages_needed(1 / kappa, 1e-6, 5)
        for spec in ("log", "half"):
            rng = np.random.default_rng(int(kappa) + len(spec))
            sig = G.spectrum(spec, m, kappa)
            Um, _ = np.linalg.qr(rng.standard_normal((m, m)))
            V, _ = np.linalg.qr(rng.standard_normal((4 * m, m)))
            X0 = (Um * sig) @ V.T
            A0 = X0 @ X0.T
            A0 = (A0 + A0.T) / 2
            A0f = np.matmul(X0.astype(np.float32), X0.T.astype(np.float32), dtype=np.float32).astype(np.float64)
            lam, Ue = np.linalg.eigh(A0)
            theta = G.D0_term(A0, A0f, Ue, lam)
            for W in (G.gram_R2(A0f, ch, "F"), G.gram_R4(A0f, ch, "F", rh)):
                err = G.orth_err(W, A0)
                assert err <= 2 * E + G.C_G_BINARY32 * G.U["F"] * kappa ** 2
                if kappa == 1024.0:
                    assert err >= 0.5 * theta           # the input defect is the dominant term
    # D (binary64 m x m) reproduces the exact-arithmetic chain error
    T, ch, rh, E = G.stages_needed(1 / 1024.0, 1e-6, 5)
    A0, U_, lam = _gram(64, 1024.0, "half", 9)
    assert G.orth_err(G.gram_R2(A0, ch, "D"), A0) <= 2 * E + E * E + 1e-9


# ---------------------------------------------------------------- 7. crossover inequality (exact integer check)
def test_crossover_exact():
    for T in range(2, 10):
        for m in (16, 64, 256):
            for n in range(m, 8 * m + 1, max(1, m // 8)):
                fg = G.flops_gram(m, n, [5] * T)
                fr = G.flops_rect(m, n, [5] * T)
                assert (fg < fr) == (2 * n > 3 * m)                 # n/m > 3/2, independent of T >= 2
                assert (fg == fr) == (2 * n == 3 * m)
    assert G.crossover_ratio(6, 2) == pytest.approx(1.5)
    assert G.crossover_ratio(6, 2, P=4, replicated=True) == pytest.approx(6.0)
    assert G.crossover_ratio(6, 2, mu=6.0) == pytest.approx((6 * 21 - 6) / 10)
    assert G.gram_squares([5]) == 1 and G.flops_gram(8, 32, [5]) == G.flops_rect(8, 32, [5])  # T = 1 tie


# ---------------------------------------------------------------- 8. dispatch: zero regression at N = 1024 and beyond
def test_dispatch_zero_regression():
    for N in (1024, 2048, 4096, 8192, 16384, 32768):
        m, n = N // 4, N
        for kappa in (16.0, 64.0, 256.0, 1024.0):
            for eps in (0.05, 1e-2, 1e-3):
                for prec in ("E", "F"):
                    for P, rep in ((1, False), (4, True)):
                        ch, cg, cr, feas = G.dispatch(m, n, kappa, eps, prec=prec, P=P, replicated=rep)
                        cost = cg if ch == "gram" else cr
                        assert cost <= cr
                        if ch == "gram":
                            assert feas and G.C_G_BINARY32 * G.U[prec] * kappa ** 2 + 2.2 * 0.1 * eps <= eps * 1.0001 or prec == "E"
    # N = 1024, P = 4 replicated (n/(Pm) = 1 < 3/2): always rectangular
    assert all(G.dispatch(256, 1024, k, 1e-2, P=4, replicated=True)[0] == "rect" for k in (16.0, 64.0, 256.0, 1024.0))
    # engine m x m is infeasible already at kappa = 16 for eps = 0.05 (horizon ~3.6)
    assert G.dispatch(256, 1024, 16.0, 0.05, prec="E")[0] == "rect"
    # binary32 m x m, single worker: Gram is feasible and cheaper inside the horizon (~145 at eps = 1e-2,
    # ~322 at eps = 0.05 with c_G = 6), rectangular beyond it
    assert G.dispatch(256, 1024, 64.0, 1e-2, prec="F")[0] == "gram"
    assert G.dispatch(256, 1024, 256.0, 0.05, prec="F")[0] == "gram"
    assert G.dispatch(256, 1024, 256.0, 1e-2, prec="F")[0] == "rect"
    assert G.dispatch(256, 1024, 1024.0, 0.05, prec="F")[0] == "rect"


# ---------------------------------------------------------------- 9. schedule search = brute force (small case)
def test_schedule_search_matches_bruteforce():
    kappa, eps, nm = 16.0, 1e-2, 4
    cost = lambda degs, final: 4 * nm + 2 * G.gram_cost_partial(degs, final)   # noqa: E731
    best = G.best_schedule(1 / kappa, eps, cost, degset=(3, 5, 7, 9), Tmax=4)
    bf = math.inf
    for L in range(1, 4):
        for degs in itertools.product((3, 5, 7, 9), repeat=L):
            ch, rh, E = G.greedy_chain(1 / kappa, list(degs))
            if E <= eps:
                bf = min(bf, cost(degs, True))
    assert best[0] == bf
    assert G.gram_squares(best[1]) <= G.gram_squares([5] * G.stages_needed(1 / kappa, eps, 5)[0])


# ================================================================ segmented scheme (coordinator follow-up)
import b2_segments as S  # noqa: E402
from float_formats import rn_1_8_7, matmul_1_8_7_acc32 as _mmE  # noqa: E402


def _X(m, n, kappa, spec, seed):
    rng = np.random.default_rng(seed)
    sig = G.spectrum(spec, m, kappa)
    U_, _ = np.linalg.qr(rng.standard_normal((m, m)))
    V, _ = np.linalg.qr(rng.standard_normal((n, m)))
    return ((U_ * sig) @ V.T).astype(np.float32)


def test_centred_gauge_chain_and_R1c_exact():
    ch, es = S.centred_gauge_chain(0.1, [3, 5, 7])
    x = np.linspace(0.9, 1.1, 2001)
    y = G.f_eval(ch, x)
    assert np.max(np.abs(y - 1)) <= es[-1] * (1 + 1e-9) + 1e-15
    # R1c (binary32) == W - I of the exact Gram polynomial, to binary32 accuracy relative to ||W - I||
    rng = np.random.default_rng(11)
    U_, _ = np.linalg.qr(rng.standard_normal((48, 48)))
    lam = (1 + rng.uniform(-0.1, 0.1, 48)) ** 2
    A = (U_ * lam) @ U_.T
    Ex = (U_ * (G.w_eval(ch, lam) - 1)) @ U_.T
    Ec = S.centred_R1c((A - np.eye(48)).astype(np.float32), ch, "F").astype(np.float64)
    assert np.linalg.norm(Ec - Ex, 2) <= 1e-5 * np.linalg.norm(Ex, 2)
    for degs in ([3], [5], [7, 3], [3, 5, 7, 9]):
        assert S.centred_squares(degs) == sum(max((d - 1) // 2 - 1, 0) for d in degs) + (len(degs) - 1) + 2 * (len(degs) - 1)


def test_segmented_scheme_measured_law():
    X0 = _X(64, 256, 16.0, "half", 21)
    X1, S1, E1 = S.segment1(X0, 16.0, 0.25 * S.u * 16, [3, 3, 9])
    s1 = S.spread(X1)
    assert s1 <= 1.0 * S.u * 16                                     # s1 ~ omega_W u kappa, omega_W <= 0.7 measured
    sin2 = 1.5 * s1 + 2 * S.u
    p2 = S.best_polish(sin2, 0.1 * S.u * sin2)
    X2, S2, _ = S.segment_polish(X1, sin2, 0, "F", degs=list(p2[1]))
    s2 = S.spread(X2)
    assert s2 <= 0.7 * S.u * s1                                     # measured 0.37..0.58 u s1
    p3 = S.best_polish(max(3 * s2, 2 * S.u), 1e-7)
    X3, S3, _ = S.segment_polish(X2, max(3 * s2, 2 * S.u), 0, "F", degs=list(p3[1]))
    assert S.spread(X3) <= 4e-6                                     # floor ~ (0.38 u)^2 ~ 2.2e-6
    assert (S1, p2[0], p3[0]) == (9, 2, 2)


def test_centring_is_necessary():
    X0 = _X(64, 256, 64.0, "log", 5)
    X1, _, _ = S.segment1(X0, 64.0, 0.0625, [3, 7, 9])
    sin = 1.5 * S.spread(X1) + 2 * S.u
    ch, es = S.centred_gauge_chain(sin, list(S.best_polish(sin, 0.1 * S.u * sin)[1]))
    Xt = rn_1_8_7(X1.astype(np.float32))
    A = _mmE(Xt, Xt.T)
    I = np.eye(64, dtype=np.float32)
    WF = G.gram_R2(A.astype(np.float64), ch, "F")
    plain_apply = S.spread(_mmE(WF.astype(np.float32), Xt))
    centred_apply = S.spread(Xt + _mmE((WF - I).astype(np.float32), Xt))
    assert plain_apply > 5 * centred_apply                          # centred application: rounding ~ u ||W - I||
    WE = G.gram_R2(A.astype(np.float64), ch, "E")
    engine_plain_state = S.spread(Xt + _mmE((WE - I).astype(np.float32), Xt))
    engine_centred_state = S.spread(Xt + _mmE(S.centred_R1c(A - I, ch, "E"), Xt))
    assert engine_plain_state > 10 * engine_centred_state           # engine m x m needs the centred state (E, R)
