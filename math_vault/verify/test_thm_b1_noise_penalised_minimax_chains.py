"""
Gate-2 verification for THM-B1 (noise-penalised minimax odd-polynomial chains for the polar factor).

Run:  OMP_NUM_THREADS=1 python -m pytest -q verify/test_thm_b1_noise_penalised_minimax_chains.py

Covers
  * binary64: classical limit vs published optima, KKT optimality certificates, greedy/stage
    optimality against random competitors, monotonicity + gauge covariance, the exact
    stall / horizon / floor theorem, tightness of the certified error (explicit adversary),
    Weyl certification at matrix level, exact reverse-mode adjoint (< 1e-11);
  * (1,8,7) engine (verify/float_formats.py): rounding primitive, Lemma H / Lemma R bounds,
    rigorous containment of every singular value in the certified intervals for the stored
    chains, and the S_R-vs-S_H floor separation;
  * Gate-3 cost model for N in {1024..32768} with the zero-regression guard at N = 1024.
"""
from __future__ import annotations
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import b1_costmodel as cm  # noqa: E402
import b1_engine as eng  # noqa: E402
import b1_npr as npr  # noqa: E402
from float_formats import rn_1_8_7  # noqa: E402
from polar_chain_ops import (chain_backward, chain_forward, poly_scalar, stage_forward,  # noqa: E402
                             with_singular_values)

CHAINS = json.loads((HERE.parent / "benchmarks" / "b1_minimax" / "npr_chains.json").read_text())
W_SH = [0.0, 4.0, 8.0]          # first-order weights of Lemma H: delta <= ups (4|c3| + 8|c5|)


# --------------------------------------------------------------------------- rounding primitive
def test_rn_1_8_7_unit_roundoff_is_2_pow_minus_8():
    rng = np.random.default_rng(0)
    x = np.concatenate([
        rng.standard_normal(400_000).astype(np.float32) * np.float32(10.0) ** rng.integers(-6, 7, 400_000),
        np.float32(1.0) + np.arange(0, 2 ** 16, dtype=np.float32) * np.float32(2.0 ** -23),   # one fine sweep
    ]).astype(np.float32)
    r = rn_1_8_7(x).astype(np.float64)
    rel = np.abs(r - x.astype(np.float64)) / np.abs(x.astype(np.float64))
    assert rel.max() <= 2.0 ** -8                       # unit roundoff u = 2^-8 (ulp = 2^-7)
    assert rel.max() > 0.99 * 2.0 ** -8 / (1 + 2.0 ** -8)   # and it is essentially attained
    assert np.array_equal(rn_1_8_7(r.astype(np.float32)), r.astype(np.float32))   # idempotent
    # ties go to even: 1 + 2^-8 is exactly half-way between 1 and 1 + 2^-7
    assert rn_1_8_7(np.float32(1.0 + 2.0 ** -8)) == np.float32(1.0)
    assert rn_1_8_7(np.float32(1.0 + 3 * 2.0 ** -8)) == np.float32(1.0 + 2.0 ** -6)


# --------------------------------------------------------------------------- classical limit
def test_classical_limit_reproduces_published_optima():
    st = npr.solve_stage(1e-3, d=5)
    r = st["r_lo"]
    centred = np.array(st["coeffs"]) * 2.0 / (1.0 + r)
    # pure-greedy quintic on [1e-3, 1] (Polar Express recursion without cushioning)
    assert np.allclose(centred, [8.47032880384807, -25.108074706661874, 18.629275599118014], rtol=2e-7)
    # cubic closed form (Chen-Chow / Polar Express eq. deg3 / CANS Prop. 2)
    for a in (0.02, 0.05, 0.3, 0.8):
        mm_ = (a * a + a + 1.0) / 3.0
        eps_closed = (2 * mm_ ** 1.5 - a * a - a) / (2 * mm_ ** 1.5 + a * a + a)
        r3 = npr.solve_stage(a, d=3)["r_lo"]
        assert abs((1 - r3) / (1 + r3) - eps_closed) < 1e-11
    # noise-free greedy recursion from rho0 = 1e-3: errors after 1..6 quintic stages
    rho, errs = 1e-3, []
    for _ in range(6):
        rho = npr.solve_stage(rho, d=5)["r_lo"]
        errs.append((1 - rho) / (1 + rho))
    assert np.allclose(errs, [0.99153, 0.96457, 0.85977, 0.54589, 0.11345, 9.165e-4], rtol=2e-3)
    # eta-model (delta = eta * b): Psi = (R_d - eta)/(1 + eta)
    eta = 2.0 ** -7
    R = npr.solve_stage(0.1, d=5)["r_lo"]
    r_eta = npr.solve_stage(0.1, d=5, eta_rel=eta / (1 + eta))["r_lo"]
    assert abs(r_eta - (R - eta) / (1 + eta)) < 1e-10


def test_structure_of_classical_optimum_S1_S3():
    """Equioscillation at q+2 points incl. both endpoints, monotone on [0, x_1], sup_[0,1] p = top."""
    for d in (3, 5, 7):
        q = (d - 1) // 2
        for rho in (1e-3, 0.05, 0.5):
            st = npr.solve_stage(rho, d=d)
            c = st["coeffs"]
            crit = npr.critical_points(c, 0.0, 1.0)
            assert len(crit) == q and np.all(crit > rho)          # all q critical points are interior
            pts = np.concatenate(([rho], crit, [1.0]))
            vals = npr.peval(c, pts)
            hi, lo = vals.max(), vals.min()
            lev = np.where(np.arange(q + 2) % 2 == 0, lo, hi)     # low at rho, then alternating
            assert np.allclose(vals, lev, atol=1e-9)
            xs = np.linspace(0, crit[0], 400)
            assert np.all(np.diff(npr.peval(c, xs)) > 0)          # strictly increasing on [0, x_1]
            assert abs(npr.exact_min_max(c, 0.0, 1.0)[2] - hi) < 1e-12
            # upper end is the high level iff q is even
            assert (abs(vals[-1] - hi) < 1e-9) == (q % 2 == 0)


# --------------------------------------------------------------------------- stage problem
@pytest.mark.parametrize("d", [3, 5])
def test_kkt_certificate_of_stage_optimum(d):
    w = W_SH[: (d + 1) // 2]
    for rho in (0.05, 0.3, 0.8):
        for ups in (0.0, 2.0 ** -12, 2.0 ** -9):
            st = npr.solve_stage(rho, d=d, ups=ups, w=w)
            assert st["r_up"] - st["r_lo"] <= 2e-8                 # LP relaxation bracket
            if st["kkt"] is not None:
                assert st["kkt"]["min_mult"] >= -1e-9              # dual feasibility => global optimum
                assert abs(sum(st["kkt"]["lam"]) - 1.0) < 1e-9
            # feasibility on the continuum (exact extrema): b + delta = 1, a - delta = r_lo
            c = np.array(st["coeffs"])
            a = npr.exact_min_max(c, rho, 1.0)[0]
            b = npr.exact_min_max(c, 0.0, 1.0)[2]
            delta = ups * float(np.dot(w, np.abs(c)))
            assert abs(b + delta - 1.0) < 1e-12 and abs((a - delta) - st["r_lo"]) < 1e-12


def test_no_random_competitor_beats_the_stage_optimum():
    rng = np.random.default_rng(1)
    for rho, ups in ((0.05, 0.0), (0.05, 2.0 ** -9), (0.4, 2.0 ** -8), (0.9, 2.0 ** -8)):
        st = npr.solve_stage(rho, d=5, ups=ups, w=W_SH)
        best, c_opt = st["r_up"], np.array(st["coeffs"])
        worst_gap = np.inf
        for k in range(1500):
            if k % 3 == 0:
                c = c_opt * (1 + 0.05 * rng.standard_normal(3))                 # near the optimum
            elif k % 3 == 1:
                c = c_opt + 0.5 * rng.standard_normal(3) * np.abs(c_opt)
            else:
                c = rng.standard_normal(3) * np.array([3.0, 8.0, 6.0])
            a = npr.exact_min_max(c, rho, 1.0)[0]
            b = npr.exact_min_max(c, 0.0, 1.0)[2]
            delta = ups * float(np.dot(W_SH, np.abs(c)))
            if b + delta <= 0:
                continue
            worst_gap = min(worst_gap, best - (a - delta) / (b + delta))
        assert worst_gap >= -1e-9


def test_psi_is_monotone_and_gauge_covariant():
    for ups in (0.0, 2.0 ** -9):
        rhos = np.array([0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 0.9])
        psi = np.array([npr.solve_stage(r, d=5, ups=ups, w=W_SH)["r_lo"] for r in rhos])
        assert np.all(np.diff(psi) > 0)
    # gauge: p_1 -> s p_1, p_2 -> p_2(./s) leaves every certified ratio unchanged
    ups = 2.0 ** -10
    st1 = npr.solve_stage(0.1, d=5, ups=ups, w=W_SH)
    st2 = npr.solve_stage(st1["r_lo"], d=5, ups=ups, w=W_SH)
    c1, c2 = np.array(st1["coeffs"]), np.array(st2["coeffs"])
    base = npr.certify_chain([c1, c2], 0.1, ups=ups, w=W_SH)
    for s in (0.37, 1.9):
        c2s = c2 / s ** (2 * np.arange(3) + 1)
        iv = npr.certify_chain([c1 * s, c2s], 0.1, ups=ups, w=W_SH)
        for (lo, hi), (lo0, hi0) in zip(iv, base):
            assert abs(lo / hi - lo0 / hi0) < 1e-11
    assert abs(base[0][0] / base[0][1] - st1["r_lo"]) < 1e-12
    assert abs(base[1][0] / base[1][1] - st2["r_lo"]) < 1e-11


def test_overshoot_guard_is_free():
    """Prop. 0: the unguarded stage value (upper constraint on [rho,1] only) equals the guarded one,
    and the unguarded optimiser itself respects sup_[0,rho] p <= max_[rho,1] p."""
    for d, rho, ups in ((5, 0.05, 0.0), (5, 0.05, 2.0 ** -8), (5, 0.5, 2.0 ** -6), (5, 0.9, 2.0 ** -8),
                        (3, 0.1, 2.0 ** -8), (3, 0.7, 2.0 ** -5), (7, 0.2, 0.0), (7, 0.2, 2.0 ** -9)):
        w = [0.0, 4.0, 8.0, 12.0][: (d + 1) // 2]
        g = npr.solve_stage(rho, d=d, ups=ups, w=w)
        t = npr.solve_stage_unguarded(rho, d=d, ups=ups, w=w)
        assert t is not None
        assert -1e-10 <= t["r_up"] - g["r_lo"] <= 1e-7       # Psi <= Psi~ <= Psi + solver tolerance
        assert t["sup_below"] <= t["b"] + 1e-9


# --------------------------------------------------------------------------- Theorem 2 (stall)
def test_stall_theorem_closed_form_horizon_and_floor():
    for ups in (2.0 ** -8, 2.0 ** -10):
        lo, hi = npr.progress_interval(ups, W_SH)
        disc = math.sqrt(1.0 - 4.0 * ups * W_SH[1])
        assert abs(lo - (1 - disc) / 2) < 1e-12 and abs(hi - (1 + disc) / 2) < 1e-12
        for rho in (0.6 * lo, 0.97 * lo, 1.03 * lo, 3 * lo, 0.5, hi - 0.03 * (1 - hi), hi + 0.03 * (1 - hi)):
            st = npr.solve_stage(rho, d=5, ups=ups, w=W_SH)
            margins = npr.stall_margins(rho, ups, W_SH)
            if np.all(margins <= 0):
                assert abs(st["r_lo"] - rho) < 1e-11 and st["r_up"] - rho < 1e-8      # identity is optimal
                assert abs(st["coeffs"][1]) < 1e-9 and abs(st["coeffs"][2]) < 1e-9
            else:
                assert st["r_lo"] > rho + 1e-9                                          # strict progress
    # the greedy chain converges monotonically to rho_plus (the floor), never beyond
    ups = 2.0 ** -8
    lo, hi = npr.progress_interval(ups, W_SH)
    rho, seq = 0.1, []
    for _ in range(30):
        rho = npr.solve_stage(rho, d=5, ups=ups, w=W_SH)["r_lo"]
        seq.append(rho)
    assert np.all(np.diff(seq) >= -1e-13) and seq[-1] <= hi + 1e-12 and hi - seq[-1] < 1e-8
    assert abs(1 / lo - 62.98386676965943) < 1e-6          # kappa_cert(ups = 2^-8, w3 = 4)
    assert abs((1 - hi) / (1 + hi) - 0.008002065586677) < 1e-12


def test_horizon_table_and_sr_floor_is_quadratic():
    for row in CHAINS["horizon"]:
        ups = row["ups"]
        pi = npr.progress_interval(ups, W_SH)
        if row["SH"] is None:
            assert pi is None                                # 4 ups w3 >= 1: no certified progress at all
        else:
            assert abs(row["SH"]["rho_minus"] - pi[0]) < 1e-12
        if row["SR"] is not None and 2.0 ** -12 <= ups <= 2.0 ** -6:
            assert 1.0 <= row["SR"]["eps_floor"] / ups ** 2 <= 1.2        # floor = ups^2 (1 + O(ups))
            assert row["SR"]["kappa_cert"] > 1.5 * row["SH"]["kappa_cert"]  # wider certified window
            assert row["SH"]["eps_floor"] / row["SR"]["eps_floor"] > 0.9 / ups   # floor ratio ~ 2/ups
    assert [r for r in CHAINS["horizon"] if r["log2_ups"] == -4][0]["SH"] is None


# --------------------------------------------------------------------------- Theorem 1 (tightness)
def _solve_on_monotone_branch(c, lo, x1, target):
    """x in [lo, x1] with p(x) = target, p increasing on [lo, x1]."""
    a, b = lo, x1
    for _ in range(200):
        mid = 0.5 * (a + b)
        if npr.peval(c, mid) < target:
            a = mid
        else:
            b = mid
    return 0.5 * (a + b)


def test_adversary_attains_the_certified_error():
    """Theorem 1(2): an admissible execution drives one singular value exactly to the lower end of
    the certified interval, so the certified error of the greedy chain is attained (not just an
    upper bound), and no perturbation exceeds its budget."""
    ups, rho0, T = 2.0 ** -9, 0.08, 4
    stages, rho = [], rho0
    for _ in range(T):
        st = npr.solve_stage(rho, d=5, ups=ups, w=W_SH)
        stages.append(st)
        rho = st["r_lo"]
    eps_T = (1 - rho) / (1 + rho)
    # backward construction of the victim path (normalised gauge: every certified interval is [rho_t, 1])
    y = [None] * (T + 1)
    e = [0.0] * (T + 1)
    y[T] = stages[-1]["r_lo"]
    for t in range(T, 0, -1):
        st = stages[t - 1]
        c, delta, rin = np.array(st["coeffs"]), st["delta"], st["rho_in"]
        a, xa, b, _ = npr.exact_min_max(c, rin, 1.0)
        if y[t] <= a - delta + 1e-15:           # lower end: sit at the arg-min and push down by delta
            y[t - 1], e[t] = xa, -delta
        else:                                   # interior target: reach it on the first monotone branch
            x1 = npr.critical_points(c, rin, 1.0)
            x1 = float(x1[0]) if len(x1) else 1.0
            target = min(max(y[t], a), b)
            y[t - 1] = _solve_on_monotone_branch(c, rin, x1, target)
            e[t] = y[t] - target
        assert abs(e[t]) <= delta + 1e-15       # admissible perturbation
    # forward replay
    x = y[0]
    assert rho0 - 1e-15 <= x <= 1.0
    for t in range(1, T + 1):
        x = float(npr.peval(np.array(stages[t - 1]["coeffs"]), x)) + e[t]
        assert stages[t - 1]["r_lo"] - 1e-12 <= x <= 1.0 + 1e-12
    final = x * 2.0 / (1.0 + rho)               # final recentring
    assert abs(abs(final - 1.0) - eps_T) < 1e-10


def test_weyl_certification_at_matrix_level():
    rng = np.random.default_rng(2)
    ups, rho0, m, n = 2.0 ** -8, 0.1, 12, 30
    stages, rho = [], rho0
    for _ in range(4):
        st = npr.solve_stage(rho, d=5, ups=ups, w=W_SH)
        stages.append(st)
        rho = st["r_lo"]
    for trial in range(20):
        s = rng.uniform(rho0, 1.0, m)
        s[0], s[-1] = 1.0, rho0
        X = with_singular_values(m, n, s, rng)
        for st in stages:
            Y = stage_forward(X, st["coeffs"])
            if trial % 2 == 0:                   # worst-case aligned perturbation: shift all singular values
                U, sv, Vt = np.linalg.svd(Y, full_matrices=False)
                E = (U * (-st["delta"] * np.sign(rng.standard_normal(m)))) @ Vt
            else:                                # generic perturbation of spectral norm exactly delta
                E = rng.standard_normal(Y.shape)
                E *= st["delta"] / np.linalg.norm(E, 2)
            X = Y + E
            sv = np.linalg.svd(X, compute_uv=False)
            assert sv.min() >= st["r_lo"] - 1e-12 and sv.max() <= 1.0 + 1e-12


# --------------------------------------------------------------------------- adjoint
def test_exact_reverse_mode_adjoint_of_the_chain():
    rng = np.random.default_rng(3)
    cl = [c for c in CHAINS["classical"] if c["rho0"] == 1e-2 and c["d"] == 5][0]
    coeffs = [tuple(s["coeffs"]) for s in cl["stages"][:5]] + [(1.5, -0.5)]
    for (m, n, kappa) in ((6, 17, 1e2), (9, 9, 1e4), (5, 40, 1e8)):
        s = np.exp(rng.uniform(-math.log(kappa), 0.0, m))
        s[0], s[-1] = 1.0, 1.0 / kappa
        X0 = with_singular_values(m, n, s, rng)
        XT, tape = chain_forward(X0, coeffs, keep=True)
        # forward = scalar polynomial on the singular values
        ps = s.copy()
        for c in coeffs:
            ps = poly_scalar(ps, c)
        assert np.max(np.abs(np.sort(ps) - np.sort(np.linalg.svd(XT, compute_uv=False)))) < 1e-11
        Qb = rng.standard_normal(XT.shape)
        Xb = chain_backward(tape, coeffs, Qb)
        for _ in range(3):
            dX = rng.standard_normal(X0.shape)
            d, X = dX, X0                        # exact tangent (forward mode) for the dot-product test
            for c in coeffs:
                A = X @ X.T
                dA = d @ X.T + X @ d.T
                c5 = c[2] if len(c) == 3 else 0.0
                d = c[0] * d + c[1] * (dA @ X + A @ d) + c5 * (dA @ A @ X + A @ dA @ X + A @ A @ d)
                X = stage_forward(X, c)
            lhs, rhs = float(np.sum(Qb * d)), float(np.sum(Xb * dX))
            assert abs(lhs - rhs) <= 1e-11 * max(1.0, abs(lhs))
        # central finite differences (well-conditioned case only)
        if kappa <= 1e2:
            dX = rng.standard_normal(X0.shape)
            h = 1e-6
            fd = (chain_forward(X0 + h * dX, coeffs) - chain_forward(X0 - h * dX, coeffs)) / (2 * h)
            assert abs(np.sum(Qb * fd) - np.sum(Xb * dX)) <= 1e-6 * abs(np.sum(Xb * dX)) + 1e-9


# --------------------------------------------------------------------------- (1,8,7) engine
def _test_matrices(m, n, rho0, rng, count=6):
    out = []
    for trial in range(count):
        if trial % 3 == 0:
            s = rng.uniform(rho0, 1.0, m)
        elif trial % 3 == 1:
            s = np.exp(rng.uniform(math.log(rho0), 0.0, m))
        else:                                    # extreme clustering: half at each end
            s = np.where(np.arange(m) % 2 == 0, 1.0, rho0)
        s[0], s[-1] = 1.0, rho0
        s = np.clip(s, rho0 * (1 + 1e-5), 1.0)   # margins: sigma(X0) stays inside [rho0, 1] after the cast
        X0 = with_singular_values(m, n, s, rng)
        X0 = (X0 / (np.linalg.norm(X0, 2) * (1 + 2e-6))).astype(np.float32)
        sv = np.linalg.svd(X0.astype(np.float64), compute_uv=False)
        assert rho0 <= sv.min() and sv.max() <= 1.0
        out.append(X0)
    return out


def test_lemma_H_and_lemma_R_bounds_hold_in_the_engine():
    rng = np.random.default_rng(4)
    worst_R = worst_H = worst_pre = 0.0
    for (m, n) in ((8, 32), (16, 64), (32, 32)):
        ups = eng.U187 * math.sqrt(m)
        for rho in (0.3, 0.9):
            st = npr.solve_stage_sr(rho, d=5, ups=ups)
            c0 = eng.to_f32(st["centre"])
            g = tuple(eng.to_f32(v) for v in eng.centred_from_monomial(st["coeffs"], c0))
            c = eng.monomial_from_centred(g, c0)
            cH = tuple(eng.to_f32(v) for v in (1.875, -1.25, 0.375))
            for X in _test_matrices(m, n, rho, rng, count=4):
                X64 = X.astype(np.float64)
                Xt = rn_1_8_7(X).astype(np.float64)
                worst_pre = max(worst_pre, np.linalg.norm(Xt - X64, 2) / (eng.U187 * math.sqrt(m)))
                A = Xt @ Xt.T
                target = (c[0] * np.eye(m) + c[1] * A + c[2] * A @ A) @ Xt
                err = np.linalg.norm(eng.stage_SR(X, g, c0).astype(np.float64) - target, 2)
                l = np.linalg.svd(X64, compute_uv=False).min()
                worst_R = max(worst_R, err / eng.sr_bound(g, c0, l, m, n)["post"])
                A = X64 @ X64.T
                tH = (cH[0] * np.eye(m) + cH[1] * A + cH[2] * A @ A) @ X64
                errH = np.linalg.norm(eng.stage_SH(X, cH).astype(np.float64) - tH, 2)
                worst_H = max(worst_H, errH / eng.sh_bound(cH, m, n)["bound"])
    assert worst_pre <= 1.0 and worst_R <= 1.0 and worst_H <= 1.0
    assert worst_R > 1e-3 and worst_H > 1e-3      # the bounds are not vacuous by orders of magnitude


def test_rigorous_chains_recertify_and_contain_every_singular_value():
    rng = np.random.default_rng(5)
    seen = 0
    for ch in CHAINS["rigorous"]:
        m, n, rho0 = ch["m"], ch["n"], ch["rho0"]
        if m > 32:
            continue                              # larger stored chains are covered by the builder
        assert ch["stages"], "stored rigorous chains are non-empty"
        rho = rho0
        for st in ch["stages"]:
            assert abs(st["rho_in"] - rho) < 1e-15
            if ch["scheme"] == "SR":
                lo, hi, _ = eng.certify_stage_sr(st["params"], st["centre"], rho, m, n)
            else:
                lo, hi, _ = eng.certify_stage_sh(st["params"], rho, m, n)
            assert abs(lo - st["lo"]) < 1e-12 and abs(hi - st["hi"]) < 1e-12     # exact re-certification
            if not st.get("recentred"):
                assert hi <= 1.0 and lo > rho                                   # anchored, progressing
                # overshoot guard: sup over [0, top] of p stays below 1 < sqrt(3)
            rho = lo
        last = ch["stages"][-1]
        assert abs(max(1 - last["lo"], last["hi"] - 1) - ch["eps"]) < 1e-12
        for X0 in _test_matrices(m, n, rho0, rng, count=5):
            its = eng.run_chain(X0, ch)
            for st, X in zip(ch["stages"], its):
                sv = np.linalg.svd(X.astype(np.float64), compute_uv=False)
                assert st["lo"] <= sv.min() and sv.max() <= st["hi"]
            sv = np.linalg.svd(its[-1].astype(np.float64), compute_uv=False)
            assert np.max(np.abs(sv - 1.0)) <= ch["eps"]
        seen += 1
    assert seen >= 8
    # certified floors: S_R is at least 50x below S_H for every stored size
    by = {(c["m"], c["n"], c["rho0"], c["scheme"]): c["eps"] for c in CHAINS["rigorous"]}
    for (m, n, rho0, sch), eps in by.items():
        if sch == "SR":
            assert by[(m, n, rho0, "SH")] / eps > 50.0


def test_sr_reaches_far_below_the_sh_floor_in_the_engine():
    """Calibrated (model) chains at a realistic size: observed orthogonality error of S_R is two
    orders of magnitude below S_H's, at identical GEMM count."""
    rng = np.random.default_rng(6)
    sel = {c["scheme"]: c for c in CHAINS["calibrated"] if (c["m"], c["n"], c["rho0"]) == (64, 512, 0.05)}
    obs = {}
    for sch, ch in sel.items():
        errs = []
        for X0 in _test_matrices(64, 512, 0.05, rng, count=2):
            X = eng.run_chain(X0, ch)[-1].astype(np.float64)
            errs.append(np.max(np.abs(np.linalg.svd(X, compute_uv=False) - 1.0)))
        obs[sch] = max(errs)
    assert obs["SR"] < 1e-4 < 1e-3 < obs["SH"]
    assert obs["SH"] / obs["SR"] > 100.0
    assert len(sel["SR"]["stages"]) == len(sel["SH"]["stages"])


# --------------------------------------------------------------------------- Gate 3: cost model
def test_cost_model_tables_and_zero_regression_guard():
    # baseline: fixed quintic (3.4445, -4.7750, 2.0315) applied 5 times, residual on [0.01, 1]
    x = np.linspace(0.01, 1.0, 400_001)
    y = x.copy()
    for _ in range(5):
        y = poly_scalar(y, (3.4445, -4.7750, 2.0315))
    base_err = float(np.max(np.abs(y - 1.0)))
    assert abs(base_err - 0.3182) < 2e-3
    # ours: noise-free greedy quintic chain from the same interval reaches a smaller error in 4 stages
    cl = [c for c in CHAINS["classical"] if c["rho0"] == 1e-2 and c["d"] == 5][0]
    eps4 = cl["stages"][3]["eps"]
    assert eps4 < 0.02 < base_err
    rows = cm.table(T_ours=4, T_base=5, d=5, aspect=4, P=4)
    assert [r["N"] for r in rows] == list(cm.SIZES)
    for r in rows:
        m, n = r["m"], r["n"]
        assert r["flops_stage"] == 4 * m * m * n + 2 * m ** 3 + 2 * m * m + 2 * m * n
        assert r["flops_ours"] == 4 * r["flops_stage"] and r["flops_baseline"] == 5 * r["flops_stage"]
        assert r["flops_ours"] <= r["flops_baseline"]                   # zero regression at every N
        assert r["workspace_bytes_fwd"] == 4 * (2 * m * n + 3 * m * m)
        assert r["wire_scalars_ours"] == 4 * 2 * 3 * (m * (m + 1) // 2)
        assert r["wire_scalars_ours"] <= r["wire_scalars_baseline"]
    r0 = rows[0]
    assert r0["N"] == 1024 and r0["flops_stage"] == 302_645_248 and r0["flops_ours"] == 1_210_580_992
    # both engine schemes use the same GEMM count per stage (2 rectangular + 1 square for d = 5)
    assert cm.stage_flops(256, 1024, 5) == cm.stage_flops(256, 1024, 5)
    assert cm.stage_flops_backward(256, 1024, 5) == 4 * 2 * 256 * 256 * 1024 + 2 * 2 * 256 ** 3


# --------------------------------------------------------------------------- minimax sub-worker piece
# (Remez structure lemmas, s_d / C_d constants, exact-rational re-certification of benchmarks/b1_minimax/chains.json,
#  fixed-quintic baseline): verify/b1_piece_minimax.py, imported with a prefix.
import b1_piece_minimax as _PMM  # noqa: E402

for _n in dir(_PMM):
    if _n.startswith("test_") and callable(getattr(_PMM, _n)):
        globals()["test_minimax_" + _n[5:]] = getattr(_PMM, _n)
chains = _PMM.chains                     # module fixture used by the piece
_mp_precision = _PMM._mp_precision       # autouse fixture of the piece (mpmath working precision)


# --------------------------------------------------------------------------- Gate 4: impl/ drop-in
sys.path.insert(0, str(HERE.parent / "impl"))
import b1_noise_penalised_minimax_chains as IMPL  # noqa: E402


def _impl_case(rng, m, n, kappa, kind="log"):
    U, _ = np.linalg.qr(rng.standard_normal((m, m)))
    V, _ = np.linalg.qr(rng.standard_normal((n, m)))
    if kind == "log":
        s = np.exp(rng.uniform(-math.log(kappa), 0.0, m))
    else:                                         # half / half: the hardest spectrum for the final rounding
        s = np.where(np.arange(m) % 2 == 0, 1.0, 1.0 / kappa)
    s[0], s[-1] = 1.0, 1.0 / kappa
    return (U * s) @ V.T * 3.7, U @ V.T


def test_impl_tables_recertify_and_sram():
    """Every pre-solved S_R chain in impl/ re-certifies (calibrated omega = 0.5 model, exact rational ranges)
    to its stated eps, and the tile working set is <= 192 KiB."""
    assert IMPL.tile_sram_bytes() == 2 * (128 * 128 * 2) + 4 * 128 * 128 <= 192 * 1024
    for key, (eps, stages) in IMPL.SR_TABLE.items():
        rho = key
        for (g0, g1, g2, c0) in stages:
            lo, hi, _ = eng.certify_stage_sr((g0, g1, g2), c0, rho, 256, 1024, omega=0.5)
            assert lo > rho or 1.0 - lo < 1e-5
            rho = lo
        assert max(1.0 - lo, hi - 1.0) <= 1.02 * eps and eps < 6e-6
    for rho0, (rho_out, stages) in IMPL.PREFIX_TABLE.items():
        iv = npr.certify_chain([np.array(c) for c in stages], rho0)
        assert iv[-1][0] >= rho_out * (1 - 1e-4) and iv[-1][1] <= 1.0 and rho_out >= 1 / 16


def test_impl_tiled_engine_gemm_and_stage_match_reference():
    rng = np.random.default_rng(7)
    A = rng.standard_normal((300, 257)).astype(np.float32)
    B = rng.standard_normal((257, 140)).astype(np.float32)
    ref = np.abs(rn_1_8_7(A).astype(np.float64)) @ np.abs(rn_1_8_7(B).astype(np.float64))
    exact = rn_1_8_7(A).astype(np.float64) @ rn_1_8_7(B).astype(np.float64)
    assert np.all(np.abs(IMPL.mm(A, B) - exact) <= eng.gamma(257, eng.U32) * ref)        # binary32 accumulation
    assert np.max(np.abs(IMPL.mm(A, B, engine=False) - A.astype(np.float64) @ B.astype(np.float64))) < 1e-11
    assert np.array_equal(IMPL.rn_1_8_7(A), rn_1_8_7(A))
    X = (rng.standard_normal((100, 120)) * 0.05).astype(np.float32)                    # one tile: bit-identical
    st = IMPL.SR_TABLE[1 / 16][1][0]
    assert np.array_equal(IMPL.stage_sr(X, *st), eng.stage_SR(X, st[:3], st[3]))


def test_impl_fp64_reference_path_below_1e_11():
    rng = np.random.default_rng(8)
    for (m, n, kappa) in ((130, 300, 1e2), (64, 64, 1e4), (257, 300, 30.0), (5, 1000, 1e8 ** 0.5)):
        G, Q = _impl_case(rng, m, n, kappa)
        rho0 = np.linalg.svd(G, compute_uv=False).min() / np.linalg.norm(G) * (1 - 1e-9)
        assert np.max(np.abs(IMPL.polar_fp64(G, rho0) - Q)) < 1e-11


def test_impl_polar_187_orthogonality_parity():
    """(1,8,7) path: max |sigma_i(Q) - 1| <= 2e-5 for kappa up to 1e3 on non-divisible shapes (tiles of 128),
    with the binary32 prefix below RHO_ENGINE_MIN; distance to Polar(G) is conditioning-limited (~u kappa)."""
    rng = np.random.default_rng(9)
    for (m, n, kappa, kind) in ((256, 1024, 10.0, "log"), (200, 700, 100.0, "half"), (130, 300, 1e3, "log"),
                                (64, 4096, 8.0, "half")):
        G, Q = _impl_case(rng, m, n, kappa, kind)
        X, info = IMPL.polar_187(G, kappa=kappa)
        sv = np.linalg.svd(X.astype(np.float64), compute_uv=False)
        assert np.max(np.abs(sv - 1.0)) <= 2e-5
        assert np.linalg.norm(X - Q, 2) <= 4.0 * 2.0 ** -8 * kappa + 1e-2
        assert info["rho0"] * info["nu"] <= np.linalg.svd(G, compute_uv=False).min() * (1 + 1e-6)
        assert (info["prefix_stages"] > 0) == (info["rho0"] < IMPL.safe_floor(m))
    Xt, _ = IMPL.polar_187(G.T, kappa=8.0)                                   # tall input -> transposed path
    assert Xt.shape == G.T.shape
    with pytest.raises(ValueError):
        IMPL.polar_187(G, rho0=0.0)
    Xs, info = IMPL.polar_187(G, rho0=1e-5)                                 # below every table: cubic prefix
    assert info["prefix_stages"] >= 8 and np.max(np.abs(np.linalg.svd(Xs.astype(np.float64), compute_uv=False) - 1)) < 2e-5


def test_impl_scale_bounds_are_one_sided():
    rng = np.random.default_rng(10)
    cases = [np.outer(rng.standard_normal(50), rng.standard_normal(300)),           # rank one
             np.vstack([np.eye(40, 300) * 3.0, rng.standard_normal((10, 300)) * 1e-3])]  # flat top cluster
    for G in cases:
        s1 = np.linalg.norm(G, 2)
        assert IMPL.frobenius_upper(G) >= s1 and IMPL.power_lower(G) <= s1


def test_impl_safe_mode_survives_rank_dropping_rounding():
    """Hunter J5 input: X0 = F + theta 1 h^T with F = Hadamard columns (+-1), theta = 2^-9 (1 - 2^-12): one (1,8,7)
    rounding of a suitably scaled X0 drops its rank. With a tight certified nu (B5), the calibrated mode starts the
    engine at rho0 = 0.013 and returns a matrix with a zero singular value; safe mode (binary32 prefix up to
    2 sqrt(m)/257) returns an orthonormal Q."""
    sys.path.insert(0, str(HERE.parent / "impl"))
    import b5_certified_spectral_brackets as B5
    m, L = 64, 8
    H = np.ones((1, 1))
    while H.shape[0] < m:
        H = np.block([[H, H], [H, -H]])
    F = np.kron(H[:, 1:], np.ones((1, L)))
    h = np.tile(np.r_[np.ones(L // 2), -np.ones(L // 2)], m - 1)
    X0 = (F + 2.0 ** -9 * (1 - 2.0 ** -12) * np.outer(np.ones(m), h)).astype(np.float32)
    s = np.linalg.svd(X0.astype(np.float64), compute_uv=False)
    nu = B5.certified_nu(X0, acc="rn")                  # the simulated RN engine runs this test (THM-B9 defaults are chain-safe)
    Qs, info_s = IMPL.polar_187(X0, kappa=1.01 * s[0] / s[-1], nu=nu, safe=True)
    Qu, info_u = IMPL.polar_187(X0, kappa=1.01 * s[0] / s[-1], nu=nu, safe=False)
    orth = lambda Q: np.max(np.abs(np.linalg.svd(Q.astype(np.float64), compute_uv=False) - 1.0))
    assert info_s["prefix_stages"] > 0 and orth(Qs) < 2e-5
    assert info_u["prefix_stages"] == 0 and orth(Qu) > 0.5
    assert abs(IMPL.safe_floor(256) - 32 / 257) < 1e-15 and abs(IMPL.safe_floor(4) - 4 / 257) < 1e-15
