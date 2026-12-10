"""
Gate-2 verification for THM-B2 (Gram-space segmented polar factor on a (1,8,7) / binary32 engine).

    OMP_NUM_THREADS=1 python -m pytest -q verify/test_thm_b2_gram_segmented_polar.py

Part I   final-contraction theorem and lower bound, segment certificate, shifted segments (verify/b2_piece_precision.py,
         library verify/b2_prec.py).
Part II  exact Gram algebra, defect split and lower bound for any Gram algorithm, schedules, centred recursion,
         FLOP/crossover model (verify/b2_piece_minimax.py, libraries verify/b2_gram.py, verify/b2_segments.py).
Part III Gate 4: impl/b2_gram_segmented_polar.py directly (binary64 parity < 1e-11, engine orthogonality per scheme,
         dispatch never more FLOPs than the rectangular chain, adversarial input routed to the safe chain).
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p_ in (HERE, os.path.join(ROOT, "impl")):
    if p_ not in sys.path:
        sys.path.insert(0, p_)

import b2_piece_minimax as _PM  # noqa: E402
import b2_piece_precision as _PP  # noqa: E402


def _import_tests(mod, prefix):
    for name in dir(mod):
        if name.startswith("test_") and callable(getattr(mod, name)):
            globals()[f"test_{prefix}_{name[5:]}"] = getattr(mod, name)


_import_tests(_PP, "precision")
_import_tests(_PM, "minimax")

import b1_noise_penalised_minimax_chains as B1  # noqa: E402
import b2_gram_segmented_polar as IMPL  # noqa: E402


def _case(rng, m, n, kappa, kind, exact=False):
    U, _ = np.linalg.qr(rng.standard_normal((m, m)))
    V, _ = np.linalg.qr(rng.standard_normal((n, m)))
    s = np.exp(rng.uniform(-math.log(kappa), 0, m)) if kind == "log" else np.where(np.arange(m) % 2 == 0, 1.0, 1 / kappa)
    s[0], s[-1] = 1.0, 1.0 / kappa
    X = ((U * s) @ V.T * 3.0).astype(np.float32)
    if exact:
        X = B1.rn_1_8_7(X)
    sv = np.linalg.svd(X.astype(np.float64), compute_uv=False)
    return X, sv[0] / sv[-1]


def _orth(Q):
    return float(np.max(np.abs(np.linalg.svd(np.asarray(Q, np.float64), compute_uv=False) - 1.0)))


def test_impl_fp64_parity_below_1e_11():
    rng = np.random.default_rng(0)
    for (m, n, kappa, kind) in ((64, 256, 16.0, "log"), (100, 300, 1e3, "half"), (37, 129, 1e4, "log")):
        X, k = _case(rng, m, n, kappa, kind)
        U, _, Vt = np.linalg.svd(X.astype(np.float64), full_matrices=False)
        for sch in IMPL.SCHEMES:
            Q, _ = IMPL.gram_polar(X, 1.01 * k, sch, fp64=True)
            assert np.max(np.abs(Q - U @ Vt)) < 1e-11, (sch, m, kappa)


def test_impl_engine_orthogonality_matches_horizon_table():
    """Measured (1,8,7)-engine orthogonality of each scheme stays below the eps whose horizon covers kappa
    (non-divisible tiles: 100 x 300 with 128-tiles; binary32 and (1,8,7)-exact inputs)."""
    rng = np.random.default_rng(1)
    for (m, n) in ((100, 300), (256, 1024)):
        for kappa in (16.0, 256.0, 1024.0):
            for kind in ("log", "half"):
                for exact in (False, True):
                    X, k = _case(rng, m, n, kappa, kind, exact)
                    for sch in IMPL.SCHEMES:
                        Q, info = IMPL.gram_polar(X, 1.01 * k, sch)
                        e = _orth(Q)
                        covered = [eps for eps, h in IMPL.HORIZON_LOG2[sch].items() if math.log2(1.01 * k) <= h]
                        if covered:
                            assert e <= min(covered), (sch, m, kappa, kind, exact, e)
                        assert info["rect_gemms"] == sum(3 if h == "oza" else 2 for h in IMPL.SCHEMES[sch])


def test_impl_dispatch_zero_regression_and_safety():
    rng = np.random.default_rng(2)
    X, k = _case(rng, 256, 1024, 256.0, "log", exact=True)
    old = IMPL.ACC_MODEL
    try:
        IMPL.ACC_MODEL = "rn"                                   # the simulated RN engine (or promoted tensor-core tiles)
        Q, info = IMPL.polar_dispatch(X, 1.01 * k, eps=1e-2)
        assert info["flops"] <= info["rect_flops"] and _orth(Q) <= 1e-2
        assert info["dispatch"] != "rect"                      # (1,8,7)-exact input, n/m = 4: a Gram scheme is cheaper
    finally:
        IMPL.ACC_MODEL = old
    Qc, ic = IMPL.polar_dispatch(X, 1.01 * k, eps=1e-2)        # default chain-safe model: the Gram cannot be certified
    assert IMPL.ACC_MODEL.endswith("_chain") and ic["dispatch"] == "rect" and _orth(Qc) <= 2e-5
    Xb, kb = _case(rng, 256, 1024, 256.0, "log", exact=False)
    Qb, ib = IMPL.polar_dispatch(Xb, 1.01 * kb, eps=1e-2)       # binary32 input, safe: Gram not certified -> rect
    assert ib["dispatch"] == "rect" and _orth(Qb) <= 2e-5
    for N in (1024, 2048, 4096, 8192, 16384, 32768):
        m, n = N // 4, N
        for kappa in (16.0, 256.0, 1024.0):
            rc = IMPL.rect_cost(m, n, kappa)
            for sch in IMPL.SCHEMES:
                c = IMPL.scheme_cost(m, n, kappa, sch)
                assert c > 0 and rc > 0
            costs = [IMPL.scheme_cost(m, n, kappa, s) for s in IMPL.SCHEMES]
            assert min(costs) < rc                              # at n = 4m some Gram schedule is cheaper in FLOPs


def test_impl_adversarial_input_routed_to_safe_chain():
    """Hunter J5 input (rn(X0) drops rank): every Gram scheme returns an orthogonality error ~1, the dispatcher
    in safe mode routes it to the B1 chain with a binary32 prefix, which succeeds."""
    m, L = 64, 8
    H = np.ones((1, 1))
    while H.shape[0] < m:
        H = np.block([[H, H], [H, -H]])
    F = np.kron(H[:, 1:], np.ones((1, L)))
    h = np.tile(np.r_[np.ones(L // 2), -np.ones(L // 2)], m - 1)
    X0 = (F + 2.0 ** -9 * (1 - 2.0 ** -12) * np.outer(np.ones(m), h)).astype(np.float32)
    s = np.linalg.svd(X0.astype(np.float64), compute_uv=False)
    k = 1.01 * s[0] / s[-1]
    Qg, _ = IMPL.gram_polar(X0, k, "T3-cen", nu=float(s[0]) * 1.0001)
    assert _orth(Qg) > 0.5
    Q, info = IMPL.polar_dispatch(X0, k, eps=0.05)
    assert info["dispatch"] == "rect" and _orth(Q) < 2e-5
