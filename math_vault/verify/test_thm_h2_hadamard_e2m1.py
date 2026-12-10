"""Machine verification of THM-H2 (theorems/THM-H2-hadamard-e2m1-block-quantization.md).

Claims: 1 exact per-block worst case R*(b) and maximisers; 2 rotation preserves the worst case, the
oblivious construction e_0 + e_1/11 gives exactly 1/61 for every sign vector; 3 Gaussian-limit constant
kappa_G(b) by quadrature (and Monte Carlo); 4 exact MSE-optimal scale; 5 adjoints (rank-one DQ, optimal-
scale gradient 2(x - x_hat*)); 6 (1,8,7) FWHT bound; 7 rotation can hurt, and the 1-bit guard never does;
gate-3 op/byte table.  Reference: verify/h2_hadamard_e2m1_ref.py.  Runtime: a few seconds.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest
from scipy import integrate
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h2_hadamard_e2m1_ref as H  # noqa: E402
from float_formats import rn_1_8_7  # noqa: E402

GRID = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
MIDS = 0.5 * (GRID[1:] + GRID[:-1])


def q_exact(v):
    """Block quantiser with exact amax/6 scale (last axis = block)."""
    v = np.asarray(v, dtype=np.float64)
    s = np.abs(v).max(axis=-1, keepdims=True) / 6.0
    s = np.where(s > 0, s, 1.0)
    return s * H.e2m1_round(v / s)


def rel_err(v):
    v = np.asarray(v, dtype=np.float64)
    return float(np.sum((v - q_exact(v)) ** 2) / np.sum(v * v))


def r_star(b):
    k = b - 1
    return max(k / (36 + 25 * k), k / (576 + k))


# ------------------------------------------------------------------------------------------------- claim 1
@pytest.mark.parametrize("b", [8, 16, 32, 64])
def test_claim1_worst_case_closed_form_attained_and_never_exceeded(b):
    k = b - 1
    v1 = np.array([6.0] + [5.0] * k)
    v2 = np.array([6.0] + [0.25] * k)
    assert abs(max(rel_err(v1), rel_err(v2)) - r_star(b)) < 1e-14
    if b == 16:
        assert abs(r_star(b) - 5 / 137) < 1e-15
    if b == 32:
        assert abs(r_star(b) - 31 / 607) < 1e-15
    rng = np.random.default_rng(b)
    V = rng.standard_normal((20000, b)) * np.exp(rng.uniform(-3, 3, (20000, 1)))
    snap = rng.random((20000, b)) < 0.3                   # put many entries exactly on tie midpoints
    amax = np.abs(V).max(axis=1, keepdims=True)
    V = np.where(snap, np.sign(V) * amax / 6 * rng.choice(MIDS, size=V.shape), V)
    errs = np.sum((V - q_exact(V)) ** 2, axis=1) / np.sum(V * V, axis=1)
    assert errs.max() <= r_star(b) * (1 + 1e-12)


# ------------------------------------------------------------------------------------------------- claim 2
def test_claim2_rotation_worst_case_and_oblivious_one_over_61():
    rng = np.random.default_rng(2)
    n, b = 256, 16
    x = np.zeros(n)
    x[0], x[1] = 1.0, 1.0 / 11.0
    for _ in range(200):
        d = H.rademacher(n, rng)
        y = H.rht(x, d)
        assert abs(rel_err(y.reshape(-1, b)) - 1.0 / 61.0) < 1e-12           # every D: exactly 1/61
    assert rel_err(x.reshape(-1, b)) < 6e-5                                  # unrotated: 5.7e-5
    # an adversary knowing D attains R*(b): x = D H y* / sqrt(n) with y* tiling the worst block
    d = H.rademacher(n, rng)
    ystar = np.tile(np.array([6.0] + [5.0] * (b - 1)), n // b)
    xadv = H.irht(ystar, d)
    assert abs(rel_err(H.rht(xadv, d).reshape(-1, b)) - r_star(b)) < 1e-12
    # single residue class: rotated blocks are constant up to sign -> error exactly 0
    xr = np.zeros(n)
    xr[::b] = rng.standard_normal(n // b)
    assert rel_err(H.rht(xr, H.rademacher(n, rng)).reshape(-1, b)) < 1e-28


# ------------------------------------------------------------------------------------------------- claim 3
def kappa_gauss(b):
    f, F = (lambda t: 2 * norm.pdf(t)), (lambda t: 2 * norm.cdf(t) - 1)
    Gant = lambda a, t: (1 + a * a) * norm.cdf(t) + (2 * a - t) * norm.pdf(t)
    lo = np.concatenate(([0.0], MIDS))
    hi = np.concatenate((MIDS, [6.0]))

    def J(m):
        s = m / 6.0
        return sum(2 * (Gant(s * g, s * h) - Gant(s * g, s * l)) for g, l, h in zip(GRID, lo, hi))

    val, err = integrate.quad(lambda m: f(m) * F(m) ** (b - 2) * J(m), 0, 12, epsabs=1e-15, epsrel=1e-13,
                              limit=400)
    return (b - 1) * val


def test_claim3_gaussian_limit_constant_quadrature_and_monte_carlo():
    k16, k32 = kappa_gauss(16), kappa_gauss(32)
    assert abs(k16 - 0.008863117222184125) < 1e-11
    assert abs(k32 - 0.01022044889272736) < 1e-11
    g = np.random.default_rng(3).standard_normal((200000, 16))
    mc = np.sum((g - q_exact(g)) ** 2) / np.sum(g * g)
    assert abs(mc - k16) < 6e-5                                               # ~5 standard errors


# ------------------------------------------------------------------------------------------------- claim 4
def test_claim4_exact_optimal_scale():
    r = H.self_check(seed=5, n_blocks_mp=20)
    assert r["mse_opt_minus_gridmin_rel_max"] <= 1e-12                       # never loses to a dense grid
    assert r["mse_opt_vs_mpmath_f_rel_max"] < 1e-12                          # value = 40-digit reference
    assert r["dominance_violations"] == 0
    # unbounded ratio L(amax/6)/L(s*): v = (4, 3, ..., 3) is exact at s = 1
    v = np.array([4.0] + [3.0] * 15)
    s, f = H.mse_opt_scale(v)
    assert f < 1e-25 and rel_err(v) > 0.003


# ------------------------------------------------------------------------------------------------- claim 5
def test_claim5_adjoints_exact():
    rng = np.random.default_rng(5)
    b, checked = 16, 0
    for _ in range(300):
        v = rng.standard_normal(b)
        j = int(np.argmax(np.abs(v)))
        s = abs(v[j]) / 6.0
        t = np.abs(v) / s
        if np.min(np.abs(t[:, None] - MIDS[None, :])) < 2e-2 or np.sort(np.abs(v))[-2] > 0.98 * abs(v[j]):
            continue                                                         # stay away from ties / amax swaps
        q = H.e2m1_round(v / s)
        d = rng.standard_normal(b)
        h = 1e-4                                                             # map is linear here: FD is exact
        fd = (q_exact(v + h * d) - q_exact(v - h * d)) / (2 * h)
        DQd = q * np.sign(v[j]) * d[j] / 6.0                                  # rank-one Jacobian
        assert np.max(np.abs(fd - DQd)) < 1e-11
        assert np.max(np.abs(np.outer(q * np.sign(v[j]) / 6.0, np.eye(b)[j]) @ v - q_exact(v))) < 1e-14
        checked += 1
    assert checked > 100
    # optimal-scale value V(v) = min_s L: gradient 2 (v - Q*(v)); V is locally quadratic -> central FD exact
    worst = 0.0
    for _ in range(100):
        v = rng.standard_normal(b)
        s0, V0 = H.mse_opt_scale(v)
        q0 = H.e2m1_round(v / s0)
        grad = 2 * (v - s0 * q0)
        d = rng.standard_normal(b)
        h = 1e-3                                                             # V is quadratic here: FD is exact
        (sp, Vp), (sm, Vm) = H.mse_opt_scale(v + h * d), H.mse_opt_scale(v - h * d)
        if not (np.array_equal(H.e2m1_round((v + h * d) / sp), q0) and np.array_equal(H.e2m1_round((v - h * d) / sm), q0)):
            continue
        worst = max(worst, abs((Vp - Vm) / (2 * h) - grad @ d))
        checked += 1
    assert worst < 1e-11 and checked > 150


# ------------------------------------------------------------------------------------------------- claim 6
def test_claim6_fwht_in_187_storage():
    rng = np.random.default_rng(6)
    u = 2.0 ** -8
    for m in (10, 12, 15):
        n = 1 << m
        x = np.asarray(rn_1_8_7(rng.standard_normal((3, n))), dtype=np.float64)
        y = H.fwht(x)
        yh = np.asarray(H.fwht(x, round_fn=rn_1_8_7), dtype=np.float64)
        rel = np.linalg.norm(yh - y, axis=1) / np.linalg.norm(y, axis=1)
        bound = (1 + u) ** (m + 2 * (m % 2)) - 1
        assert np.all(rel <= bound) and np.all(rel <= 0.25 * bound)           # holds with a >= 4x margin


# ------------------------------------------------------------------------------------------------- claim 7
def test_claim7_rotation_can_hurt_and_the_one_bit_guard_never_does():
    rng = np.random.default_rng(7)
    n, b = 1024, 16
    cases = {
        "cosine": np.cos(2 * np.pi * 3 * np.arange(n) / n),
        "on_grid": np.where(np.arange(n) % b == 0, 6.0, rng.choice(GRID, n)) * rng.choice([-1, 1], n),
        "outliers": rng.standard_normal(n) * np.where(rng.random(n) < 0.01, 50, 1),
        "gaussian": rng.standard_normal(n),
        "student_t3": rng.standard_t(3, n),
    }
    hurt = 0
    for name, x in cases.items():
        d = H.rademacher(n, rng)
        e_none = rel_err(x.reshape(-1, b))
        e_full = rel_err(H.rht(x, d).reshape(-1, b))
        guarded = min(e_none, e_full)                                         # 1 bit per tensor
        assert guarded <= e_none and guarded <= e_full
        hurt += e_full > 1.2 * e_none
    assert hurt >= 2                                                          # cosine, on-grid (and outliers)
    assert rel_err(cases["on_grid"].reshape(-1, b)) == 0.0


# ------------------------------------------------------------------------------------------------- gate 3
def test_gate3_cost_table_json(capsys):
    rows = []
    for n in (1024, 2048, 4096, 8192, 16384, 32768):
        m = n.bit_length() - 1
        for b in (16, 32):
            rows.append(dict(
                n=n, b=b,
                fwht_adds_full=n * m, fwht_adds_block=n * (b.bit_length() - 1),
                amax_quant_ops=int(5.1 * n), four_over_six_ops=int(19.3 * n), mse_opt_exact_ops=int(171 * n),
                bytes_out_e8m0=n // 2 + n // b, bytes_out_fp32_scale=n // 2 + 4 * n // b,
                bytes_in_187=2 * n, guard_extra_pass_ops=int(5.1 * n) + n * m,
            ))
    assert rows[0]["fwht_adds_full"] == 10240 and rows[0]["bytes_out_e8m0"] == 576
    with capsys.disabled():
        print("\nTHM-H2 cost table: " + json.dumps(rows))
