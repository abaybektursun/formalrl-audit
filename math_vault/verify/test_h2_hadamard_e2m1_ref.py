"""Checks for the H2 reference module (not a theorem gate file). Runtime ~3 s."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h2_hadamard_e2m1_ref as H  # noqa: E402
from float_formats import rn_1_8_7  # noqa: E402


def test_self_check():
    r = H.self_check(seed=3, n_blocks_mp=30)
    assert r["rht_inverse_max_rel"] < 1e-12
    assert r["rht_adjoint_max_rel"] < 1e-12
    assert r["fwht_vs_scipy_hadamard_max_abs"] < 1e-12
    assert r["tie_even_ok"] and r["nearest_ok"]
    assert r["float_formats_mismatches"] == 0
    assert r["mse_opt_minus_gridmin_rel_max"] <= 1e-12
    assert r["mse_opt_vs_mpmath_f_rel_max"] < 1e-12
    assert r["mse_opt_vs_mpmath_s_rel_max"] < 1e-10
    assert r["dominance_violations"] == 0
    assert r["mse_opt_e8m0_vs_brute_max_rel"] <= 1e-12


def test_scale_mode_invariants():
    rng = np.random.default_rng(7)
    x = rng.standard_t(3, (4, 4096))
    for b in (16, 32):
        blocks = x.reshape(4, -1, b)
        amax = np.abs(blocks).max(-1)
        s = H.block_scales(blocks, "amax_e8m0")
        assert np.all(amax <= 6 * s) and np.all(amax > 3 * s)
        assert np.all(np.log2(s) == np.round(np.log2(s)))
        s = H.block_scales(blocks, "amax_e8m0_ocp")
        assert np.all(amax >= 4 * s) and np.all(amax < 8 * s)
        s = H.block_scales(blocks.astype(np.float32), "amax_187")
        r = amax.astype(np.float32) / s
        assert np.all(r <= 6 / (1 - 2.0 ** -8) * (1 + 1e-6))


def test_edge_cases():
    # all-zero block, single nonzero, on-grid block, constant block
    for v in (np.zeros(16), np.eye(16)[3] * 2.5, H.GRID[np.arange(16) % 8] * 0.125, np.full(16, -3.3)):
        s, f = H.mse_opt_scale(v)
        assert s > 0 and f <= 1e-28 * max(1.0, float(np.sum(v * v)))
    q, s = H.quantize_blocks(np.zeros((2, 32)), 16, "mse_opt_exact")
    assert np.all(q == 0) and np.all(s == 1)


def test_fwht_187_bound():
    rng = np.random.default_rng(11)
    for m in (10, 11, 15):
        n = 1 << m
        x = rng.standard_normal((4, n))
        xr = np.asarray(rn_1_8_7(x), dtype=np.float64)
        err = np.linalg.norm(np.asarray(H.fwht(x, round_fn=rn_1_8_7), dtype=np.float64) - H.fwht(xr), axis=1)
        bound = (1 + H.U_187) ** (m + 2 * (m % 2)) - 1
        assert np.all(err <= bound * np.linalg.norm(xr, axis=1))
