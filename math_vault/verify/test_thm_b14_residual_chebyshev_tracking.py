"""Gate-2 verification for THM-B14 (residual-recurrence Chebyshev degrees on top of THM-B10).

    OMP_NUM_THREADS=1 python -m pytest -q verify/test_thm_b14_residual_chebyshev_tracking.py

PROVEN part: the divided-difference propagation identities (residual error -> X_d, storage error -> X_d), checked in
binary64 on an explicit symmetric A (exact algebra of the residual recurrence, parity < 1e-11), and the exactness of
the compensated update.  MEASURED part: impl/b14 against a binary64 SVD oracle of the binary32 G and against impl/b10
(slice-pair GEMMs = exact_tile_gemms of the fine G / G^T products; every run seed=0).  Runs are cached across tests.
"""
import os
import sys

os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"   # iteration counts depend on BLAS threads
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "impl"), os.path.join(ROOT, "benchmarks", "b14_subspace"), HERE]

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import b10_chebyshev_subspace_tracking as B10  # noqa: E402
import b14_residual_chebyshev_tracking as B14  # noqa: E402
from cost_table import table  # noqa: E402
from test_thm_b4_svdfree_subspace_tracking import make, oracle, sint  # noqa: E402

TOL, f32 = 1e-6, np.float32
_RUNS = {}


def T(j, x):                                            # Chebyshev T_j, U_j (three-term recurrence, any real x)
    a, c = 1.0, x
    for _ in range(j):
        a, c = c, 2 * x * c - a
    return a


def Uc(j, x):
    if j < 0:
        return 0.0
    a, c = 1.0, 2 * x
    for _ in range(j):
        a, c = c, 2 * x * c - a
    return a


def run(name, fn, G, k, **kw):
    if name not in _RUNS:
        _RUNS[name] = fn(G, k, seed=0, **kw)
    return _RUNS[name]


# ----------------------------------------------------------------------------------------------- PROVEN identities
def test_divided_difference_identities():
    """Psi_d(x, y) = U_{d-1}(x) + 2 sum_{j=1}^{d-1} U_{d-1-j}(x) T_j(y) = (T_d(y) - T_d(x))/(y - x)  (R_0 error), at x = 1
    THM-B10's Fejer identity; sum_{u<s} U_{s-1-u}(x) U_u(y) = (U_s(y) - U_s(x))/(2 (y - x))  (error at degree t, s = d - t);
    floor: max_{|x| <= 1} |Psi_d(x, y)|/T_d(y) * (y - 1) in [1 - 1/T_d(y), 1 + 1/T_d(y)]."""
    for y in np.linspace(1.01, 40.0, 23):
        for d in range(1, 15):
            for x in np.linspace(-1.0, 1.0, 9):
                psi = Uc(d - 1, x) + 2 * sum(Uc(d - 1 - j, x) * T(j, y) for j in range(1, d))
                assert abs(psi - (T(d, y) - T(d, x)) / (y - x)) <= 1e-11 * abs(psi)
                us = sum(Uc(d - 1 - u, x) * Uc(u, y) for u in range(d))
                assert abs(us - (Uc(d, y) - Uc(d, x)) / (2 * (y - x))) <= 1e-11 * abs(us)
            fej = d + 2 * sum((d - j) * T(j, y) for j in range(1, d))
            assert abs((y - 1) * fej - (T(d, y) - 1)) <= 1e-11 * T(d, y)
            xs = np.linspace(-1, 1, 401)
            mx = max(abs((T(d, y) - T(d, x)) / (y - x)) for x in xs) * (y - 1) / T(d, y)
            assert 1 - 1 / T(d, y) - 1e-12 <= mx <= 1 + 1 / T(d, y) + 1e-12


def test_residual_recurrence_binary64_parity_and_error_propagation():
    """Exact algebra (binary64): the residual recurrence reproduces T_d(L(A)) X_0 (< 1e-11); an error e in R_t reaches X_d
    exactly as the divided difference D_{d-t}(e); a storage error F in X_{t+1} (R untouched) reaches X_d as F U_s(L(Lam))."""
    rng = np.random.default_rng(0)
    n, l, d, b = 60, 8, 7, 0.5
    mu = np.concatenate([np.linspace(3.0, 1.0, l), np.linspace(0.45, 0.0, n - l)])
    Qa = np.linalg.qr(rng.standard_normal((n, n)))[0]
    A = (Qa * mu) @ Qa.T
    Y = np.linalg.qr(Qa[:, :l] + 1e-2 * rng.standard_normal((n, l)))[0]
    lam, Wv = np.linalg.eigh(Y.T @ A @ Y)
    X0 = Y @ Wv                                        # Ritz basis, Lam = Ritz values
    L = lambda x: 2 * x / b - 1  # noqa: E731

    def res_cheb(e0=None, et=None, t_e=None, F=None, t_f=None):
        R = A @ X0 - X0 * lam + (0 if e0 is None else e0)
        Xp, X = X0, X0 * L(lam) + (2 / b) * R
        Rp, R = R, (2 / b) * (A @ R) - R
        for t in range(1, d):
            if F is not None and t == t_f:
                X = X + F                              # storage error of X_t, R_t untouched
            if et is not None and t == t_e:
                R = R + et
            Xn = 2 * X * L(lam) - Xp + (4 / b) * R
            Rn = (4 / b) * (A @ R) - 2 * R - Rp
            Xp, X, Rp, R = X, Xn, R, Rn
        return X
    Xd = X0.copy()                                      # direct three-term recurrence
    Xa, Xb = X0, (2 / b) * (A @ X0) - X0
    for _ in range(1, d):
        Xa, Xb = Xb, (4 / b) * (A @ Xb) - 2 * Xb - Xa
    Xd = Xb
    base = res_cheb()
    assert np.linalg.norm(base - Xd) <= 1e-11 * np.linalg.norm(Xd)
    e = rng.standard_normal((n, l))
    dX = res_cheb(e0=e) - base
    c = Qa.T @ e
    pred = Qa @ (c * ((np.vectorize(lambda a: T(d, a))(L(lam))[None, :] - np.vectorize(lambda a: T(d, a))(L(mu))[:, None])
                      / (lam[None, :] - mu[:, None])))
    assert np.linalg.norm(dX - pred) <= 1e-11 * np.linalg.norm(pred)
    tt = 3
    dX = res_cheb(et=e, t_e=tt) - base
    Us = lambda a: Uc(d - tt, a)  # noqa: E731
    pred = Qa @ (c * ((np.vectorize(Us)(L(lam))[None, :] - np.vectorize(Us)(L(mu))[:, None]) / (lam[None, :] - mu[:, None])))
    assert np.linalg.norm(dX - pred) <= 1e-11 * np.linalg.norm(pred)
    dX = res_cheb(F=e, t_f=tt) - base
    pred = e * np.vectorize(lambda a: Uc(d - tt, a))(L(lam))[None, :]
    assert np.linalg.norm(dX - pred) <= 1e-11 * np.linalg.norm(pred)


def test_compensated_update_returns_exact_storage_error():
    """impl/b14 _xupd: stored X - exact X (binary64) = returned E up to binary32 rounding of E itself."""
    rng = np.random.default_rng(1)
    V, Rv, Xp = (rng.standard_normal((300, 12)).astype(f32) * s for s in (1.0, 1e-4, 0.5))
    lam = np.sort(rng.uniform(0.3, 2.0, 12)).astype(f32)[::-1].copy()
    Ev, Ep = (rng.standard_normal((300, 12)) * 1e-8).astype(f32), (rng.standard_normal((300, 12)) * 1e-8).astype(f32)
    beta = f32(4.0 / 0.37)
    for first in (False, True):
        x, E = B14._xupd(V, Rv, None if first else Xp, lam, beta, first, Ev, Ep)
        c = np.float64(beta) * lam.astype(np.float64) - (1.0 if first else 2.0)
        ex = (V - Ev.astype(np.float64)) * c + np.float64(beta) * Rv - (0 if first else Xp - Ep.astype(np.float64))
        err = x.astype(np.float64) - ex
        assert np.max(np.abs(err - E)) <= 1e-6 * np.max(np.abs(E)) + 1e-15 * np.max(np.abs(ex))


# ----------------------------------------------------------------------------------------------- MEASURED: cold
COLD = [("k4_gap0.95", (300, 700, 4, 0.95, 10, 1e4), 4, 1.3), ("k16_gap0.8", (300, 700, 16, 0.8, 10, 1e4), 16, 1.3),
        ("k4_gap0.8_ktop1e4", (300, 700, 4, 0.8, 1e4, 1e6), 5, 1.3),
        ("nondiv_257x1031", (257, 1031, 4, 0.8, 100, 1e4), 257, 1.3), ("nondiv_129x300", (129, 300, 4, 0.8, 100, 1e4), 129, 1.1)]


@pytest.mark.parametrize("name,a,seed,rmin", COLD)
def test_cold_accuracy_certificate_and_gemm_ratio(name, a, seed, rmin):
    G, k = make(*a, seed=seed), a[2]
    Ue, so, Ve = oracle(G, k)
    U, V, s, i = run("b14_" + name, B14.topk_subspace_res, G, k)
    i10 = run("b10_" + name, B10.topk_subspace_cheb, G, k)[3]
    e = max(sint(Ue, U), sint(Ve, V))
    assert e < TOL and i["certified"] and i["est"] >= 0.5 * e and np.max(np.abs(s / so[:k] - 1)) < 1e-6, (name, e, i)
    assert "r" in i["kinds"] and i["residual_products"] > 0 and i["kinds"][-1] == "f"     # stop on a full degree
    assert i["exact_tile_gemms"] == i["full_tiles"] + i["residual_tiles"]
    assert i10["exact_tile_gemms"] >= rmin * i["exact_tile_gemms"], (name, i10["exact_tile_gemms"], i["exact_tile_gemms"])
    assert i10["gemm_flops_187"] >= i["gemm_flops_187"] and i["iters"] <= i10["iters"] + 1


def test_s_res_none_is_b10_bit_for_bit():
    G = make(300, 700, 16, 0.8, 10, 1e4, seed=16)
    r10 = run("b10_k16_gap0.8", B10.topk_subspace_cheb, G, 16)
    r14 = B14.topk_subspace_res(G, 16, seed=0, s_res=None)
    assert all(np.array_equal(x, y) for x, y in zip(r10[:3], r14[:3]))
    assert r10[3]["est_hist"] == r14[3]["est_hist"] and r10[3]["gemm_flops_187"] == r14[3]["gemm_flops_187"]


def test_guards_cliff_is_b10_and_nogap_no_regression():
    """Hunter W4 cliff (rho_eff << rho_hat): B4's loop, exactly B10; no-gap rank-l flat cluster: no false certificate,
    tracked-stall cut keeps B14 within 1.1x B10's GEMMs (both give up; 2.1x without the cut; a stall seen on tracked
    estimates costs one confirming full degree)."""
    sys.path.insert(0, os.path.join(ROOT, "benchmarks", "b14_subspace"))
    from measured import spec_mk
    G = spec_mk("cliff", 300, 700, 4, 0.8, 10, 1e-6, 300, 16, 1)
    r10, r14 = B10.topk_subspace_cheb(G, 4, seed=0), B14.topk_subspace_res(G, 4, seed=0)
    assert np.array_equal(r10[1], r14[1]) and r10[3]["gemm_flops_187"] == r14[3]["gemm_flops_187"]
    G = spec_mk("flat", 257, 1031, 16, 0.98, 10, 100, 32, 15, 204)
    Ue, so, Ve = oracle(G, 16)
    i10, (U, V, s, i) = B10.topk_subspace_cheb(G, 16, seed=0)[3], B14.topk_subspace_res(G, 16, seed=0)
    assert not (i["certified"] and max(sint(Ue, U), sint(Ve, V)) > TOL)
    assert not i10["certified"] and i["exact_tile_gemms"] <= 1.1 * i10["exact_tile_gemms"], (i, i10)  # 84 vs 80


# ----------------------------------------------------------------------------------------------- MEASURED: warm
def test_hunter_k1c_no_false_certificate():
    """kills/wave4_hunter/break_B10_K1c.py construction against B14: dG = sigma u v^T, v in null(G), u perp U_block,
    sigma = 1.5 s_k; the warm block misses the new top direction.  Probe -> rerun: correct and certified."""
    k = 4
    G = make(300, 700, k, 0.8, 10, 1e4, seed=5)
    info = run("b14_k1c_cold", B14.topk_subspace_res, G, k)[3]
    Vt = np.linalg.svd(G.astype(np.float64), full_matrices=True)[2]
    Ub = info["U_block"].astype(np.float64)
    u = np.random.default_rng(1).standard_normal(300)
    u -= Ub @ np.linalg.lstsq(Ub, u, rcond=None)[0]
    G1 = (G + 1.5 * info["sigma"][k - 1] * np.outer(u / np.linalg.norm(u), Vt[303])).astype(f32)
    Ue, so, Ve = oracle(G1, k)
    U1, V1, s1, i1 = B14.update_subspace_res(G1, info["U_block"], info["V_block"], k, seed=0)
    e = max(sint(Ue, U1), sint(Ve, V1))
    assert not (i1["certified"] and e > TOL), (e, i1["est"])
    assert e < TOL and i1["certified"] and i1["probe"] and not i1["probe"][0][2], (e, i1["probe"])


def test_wave5_hunters_probe_flat_and_warm_floor():
    """kills/wave5_hunter/break_B4_probe_flat.py construction (reduced to 300 x 520, rank 140; hidden direction alpha
    theta_k on top of a flat complement cluster at 0.95 tau): no false certificate, the probe objects.  break_B10_warm_floor
    cases A/B (warm estimate at the precision floor): B14 = B10 = probed B4 bit for bit (EST_ROOM inherited) -- this is
    also the sync check of B14's copy of B10's regime decision (s_res=None and default)."""
    sys.path.insert(0, os.path.join(ROOT, "kills", "wave5_hunter"))
    import break_B4_probe_flat as PF
    import break_B10_warm_floor as WF
    G, UL, VR = PF.base(300, 520, 140, 20)
    info = B14.topk_subspace_res(G, PF.K, seed=0)[3]
    for alpha, sd in ((1.02, 0), (1.05, 1)):
        G1 = PF.update(G, info, UL, VR, alpha, 0.95, 110, 3000 + sd, False)
        U, V, s, i1 = B14.update_subspace_res(G1, info["U_block"], info["V_block"], PF.K, seed=0)
        e = PF.sin_theta(G1, U, V)
        assert not (i1["certified"] and e > TOL) and i1["probe"] and not i1["probe"][0][2], (alpha, e, i1["probe"])
    for mk in (WF.case_a, WF.case_b):
        G0, G1, k = mk()
        i0 = run("b4_" + mk.__name__, __import__("b4_svdfree_subspace_tracking").topk_subspace, G0, k)[3]
        r10 = B10.update_subspace_cheb(G1, i0["U_block"], i0["V_block"], k, seed=0)
        for sr in (None, B14.S_RES):
            r14 = B14.update_subspace_res(G1, i0["U_block"], i0["V_block"], k, seed=0, s_res=sr)
            assert all(np.array_equal(x, y) for x, y in zip(r10[:3], r14[:3])) and r14[3]["certified"]
            assert r14[3]["gemm_flops_187"] == r10[3]["gemm_flops_187"]


def test_wave5_highkappa_no_premature_stall():
    """kills/wave5_hunter/break_B14_highkappa_stall.py (kill B14-K5), kappa_top = 1e5 gap 0.85 (S_tol = 6) and 3e4 gap 0.9
    (B10 uncertified there; B14 must match its accuracy): the residual cycle shifts
    the restart phase; B10's single-degree stall rule then fired on a within-cycle est bump (sin-theta 2.1e-5, uncertified,
    while B10 certifies).  After a residual phase the stall exit is per cycle / no new best over 3 full degrees."""
    sys.path.insert(0, os.path.join(ROOT, "kills", "wave5_hunter"))
    from break_B14_highkappa_stall import spec_G, sin_theta
    for kt, g, gs in ((1e5, 0.85, 12), (3e4, 0.9, 6)):                  # both reproducer cases
        G = spec_G(300, 700, 4, kt, g, 0.95, gs)
        U, V, s, i = B14.topk_subspace_res(G, 4, seed=0)
        U0, V0, s0, i10 = B10.topk_subspace_cheb(G, 4, seed=0)
        e, e10 = sin_theta(G, 4, U, V), sin_theta(G, 4, U0, V0)
        assert "r" in i["kinds"] and e < TOL and e <= 1.2 * max(e10, 2e-7), (kt, e, e10)   # B10's accuracy (or better)
        assert i["certified"] or not i10["certified"], (kt, i["est"], i10["est"])         # and B10's certificate
        if i10["certified"]:
            assert i["gemm_flops_187"] <= i10["gemm_flops_187"], (kt, i["gemm_flops_187"], i10["gemm_flops_187"])


# ----------------------------------------------------------------------------------------------- cost table
def test_cost_table_zero_regression_and_ratios():
    rows = table()
    for r in rows:
        assert r["tiles_b10_over_b14"] >= 1.0 - 1e-12 and r["units_b10_over_b14"] >= 1.0 - 1e-12   # incl. N = 1024
        if r["k"] in (4, 16):
            assert r["tiles_b10_over_b14"] >= 1.3, r
        if r["k"] == 64 and r["N"] <= 2048:
            assert r["residual_degrees"] == 0                                    # delegated / use_residual false
