"""
Gate-2 verification for THM-B5 (certified spectral-norm brackets for polar pre-scaling).

    OMP_NUM_THREADS=1 python -m pytest -q verify/test_thm_b5_certified_spectral_brackets.py

Part I   rounding-certified Schatten ladder and Rump-type sigma_min certificate (verify/b5_piece_precision.py,
         library verify/b5_cert.py): Theorem L never undershoots, naive ladder undershoots (kills B5-K1..K3),
         Theorem C, cost model.
Part II  exact algebra and probability (verify/b5_piece_algebra.py, library verify/b5_algebra.py): ladder
         forward/gradient, Beta tail and the sqrt(2 eps m / pi) bound, moment and Lanczos certificates,
         Monte-Carlo checks, FLOP/crossover model.
Part III Gate 4: impl/b5_certified_spectral_brackets.py directly vs the binary64 oracle, and end-to-end with
         impl/b1_noise_penalised_minimax_chains.py.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p_ in (HERE, os.path.join(ROOT, "impl")):
    if p_ not in sys.path:
        sys.path.insert(0, p_)

import b5_piece_algebra as _PA  # noqa: E402
import b5_piece_precision as _PP  # noqa: E402


def _import_tests(mod, prefix):
    for name in dir(mod):
        if name.startswith("test_") and callable(getattr(mod, name)):
            globals()[f"test_{prefix}_{name[5:]}"] = getattr(mod, name)


_import_tests(_PP, "precision")
_import_tests(_PA, "algebra")

import b1_noise_penalised_minimax_chains as B1  # noqa: E402
import b5_certified_spectral_brackets as IMPL  # noqa: E402


def _cases(rng):
    U, _ = np.linalg.qr(rng.standard_normal((200, 200)))
    V, _ = np.linalg.qr(rng.standard_normal((700, 200)))
    flat = (U * np.r_[np.ones(20), np.linspace(0.999, 0.1, 180)]) @ V.T
    return {
        "ones_257 (tie-coherent, kill B5-K1)": np.ones((257, 257), np.float32),
        "x_ones (binary32 near-tie, kill B5-K2)": np.full((257, 300), 1 + 2 ** -8 - 2 ** -16, np.float32),
        "accumulation-only (kill B5-K3)": np.tile(np.r_[1.0, np.full(4095, 2.0 ** -12)], (8, 1)).astype(np.float32),
        "gaussian 256x1024": rng.standard_normal((256, 1024)).astype(np.float32),
        "rank one 200x700": np.outer(rng.standard_normal(200), rng.standard_normal(700)).astype(np.float32),
        "flat top cluster": flat.astype(np.float32),
        "tall 300x130, tiny scale": (rng.standard_normal((300, 130)) * 1e-20).astype(np.float32),
        "huge scale": (rng.standard_normal((64, 129)) * 1e30).astype(np.float32),
    }


def test_impl_bracket_is_one_sided_and_tight():
    rng = np.random.default_rng(0)
    for name, G in _cases(rng).items():
        s1 = np.linalg.svd(G.astype(np.float64), compute_uv=False)[0]
        nu, info = IMPL.certified_nu(G, return_info=True)
        l0 = IMPL.moment_lower(G)
        assert l0 <= s1 <= nu, name
        assert nu / s1 <= info["worst_overshoot"] * (1 + 2e-2), name        # m^(1/32) worst case, J = 3
        if "rank one" in name or "ones" in name:
            assert nu / s1 < 1.003 and l0 / s1 > 1 - 1e-9, name


def test_impl_never_undershoots_where_naive_ladder_does():
    """The naive ladder value for 1_{257x257} is 257 (256/257)^(1-2^-J) < sigma_1 = 257 (undershoot 3.6e-3 at J = 4);
    the certified value is above 257 by < 2e-5 relative."""
    G = np.ones((257, 257), np.float32)
    naive = 257.0 * (256.0 / 257.0) ** (1 - 2.0 ** -4)
    assert naive < 257.0 * (1 - 3e-3)
    for J in (0, 1, 2, 3, 4):
        nu = IMPL.certified_nu(G, J=J)
        assert 257.0 <= nu <= 257.0 * (1 + 2e-5)


def test_impl_tree_height_and_matches_piece_library():
    import b5_cert as REF
    assert IMPL.tree_height(128) == 127 and IMPL.tree_height(129) == 128 and IMPL.tree_height(1024) == 134
    rng = np.random.default_rng(1)
    G = rng.standard_normal((96, 400)).astype(np.float32)
    s1 = np.linalg.svd(G.astype(np.float64), compute_uv=False)[0]
    for J in (1, 2, 3):
        nu_impl = IMPL.certified_nu(G, J=J, acc="rn")      # RN model vs the RN any-tree piece (default is chain-safe)
        nu_ref = REF.certified_ladder(G, J)[0]                  # same theorem, any-tree height h = K - 1
        assert s1 <= nu_impl <= nu_ref * (1 + 1e-6)             # bounded-height tiles never loosen the certificate


def test_impl_end_to_end_with_b1_polar():
    """Certified nu from B5 instead of the Frobenius bound: same orthogonality, never more stages."""
    rng = np.random.default_rng(2)
    U, _ = np.linalg.qr(rng.standard_normal((256, 256)))
    V, _ = np.linalg.qr(rng.standard_normal((1024, 256)))
    s = np.exp(rng.uniform(-math.log(50.0), 0, 256))
    s[0], s[-1] = 1.0, 1 / 50.0
    G = ((U * s) @ V.T * 7.0).astype(np.float32)
    nu = IMPL.certified_nu(G)
    Q1, i1 = B1.polar_187(G, kappa=50.0, nu=nu)
    Q0, i0 = B1.polar_187(G, kappa=50.0)
    for Q in (Q1, Q0):
        assert np.max(np.abs(np.linalg.svd(Q.astype(np.float64), compute_uv=False) - 1)) < 2e-5
    assert i1["rho0"] > i0["rho0"] and i1["engine_stages"] + i1["prefix_stages"] <= i0["engine_stages"] + i0["prefix_stages"]


def test_impl_cost_table_zero_regression_at_1024():
    """J = 3 ladder: 2m^2 n + 6m^3 FLOPs = 0.78 quintic stage at n = 4m; the worst-case overshoot m^(1/32) costs at most
    0.20 stages while the Frobenius bound (overshoot up to sqrt(m)) costs up to log(sqrt m)/log 4.257 = 1.9 stages at
    N = 1024: the ladder never loses against the certified Frobenius alternative."""
    T = json.load(open(os.path.join(ROOT, "benchmarks", "b5_spectral", "tables.json")))
    assert T
    for N in (1024, 2048, 4096, 8192, 16384, 32768):
        m, n = N // 4, N
        stage = 4 * m * m * n + 2 * m ** 3
        ladder = 2 * m * m * n + 6 * m ** 3
        assert abs(ladder / stage - 0.778) < 2e-3
        worst_extra = math.log(m ** (1 / 32)) / math.log(4.257)
        frob_extra = math.log(math.sqrt(m)) / math.log(4.257)
        assert worst_extra < 0.2 and ladder / stage + worst_extra < frob_extra
