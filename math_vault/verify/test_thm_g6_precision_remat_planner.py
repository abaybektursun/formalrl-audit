"""Machine verification of the G6 planner impl/g6_precision_remat_planner.py (notes/coord-4/g6_proofs.md).

  1  exactness: brute force (N <= 10) and the exact 3-D table DP (N <= 320) agree with every 'optimal' answer
  2  certificate: lower_bound <= OPT <= cost for every answer; returned plans re-checked (memory, E, cost)
  3  the transformer-like periodic family (K = 3 and 4, E_max = 25% of the all-Q error) is closed exactly
  4  large N: certified answer at N = 2048 with O(W) rows of workspace (no N x W table)
  5  edge cases: infeasible memory / precision, E_max = 0 and inf, N = 0, N <= 7 guard, ties, real-valued data

Run:  pytest -q verify/test_thm_g6_precision_remat_planner.py
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "impl"))
import g1_remat_ref as g1  # noqa: E402
import g6_precision_remat_planner as g6  # noqa: E402

SCEN = [dict(s=96, c=12, d=1.0, eps2=4, wf=64, wb=96, wr=64), dict(s=40, c=5, d=0.5, eps2=2, wf=12, wb=12, wr=12),
        dict(s=12, c=1, d=0.25, eps2=1, wf=0, wb=0, wr=0), dict(s=64, c=7, d=0.75, eps2=3, wf=24, wb=40, wr=24)]


def family(N, K=3, frac=0.25, mfrac=0.5):
    """benchmarks/g1_remat section (c): prefix N/8 | 3 passes | suffix, U_i = 256 + 2i."""
    layer = [2, 0, 2, 1] if K == 3 else [2, 0, 3, 1]
    pre = N // 8; L = (N - 2 * pre) // 3; suf = N - pre - 3 * L
    lay = lambda n: [layer[i % 4] for i in range(n)]
    inst = g1.make_periodic_instance(lay(pre), lay(L), 3, lay(suf), SCEN[:K], U_fn=lambda i: 256 + 2 * i)
    peakX = g1.peak_formula(inst, np.full(N, 2))
    return inst.with_budget(M_max=float(math.floor(mfrac * peakX)),
                            E_max=float(math.floor(frac * inst.e.max(axis=1).sum())))


def run(inst, **kw):
    return g6.plan_with_precision(inst.m, inst.a, inst.t, inst.e, inst.M, inst.E_max, **kw)


def check(inst, res, exact):
    cost, y, lb, status = res
    if math.isinf(exact):
        assert status == "infeasible" and y is None and math.isinf(cost)
        return
    assert status in ("optimal", "gap")
    ev = g1.evaluate(inst, y)
    assert ev["feasible"] and abs(ev["cost"] - cost) <= 1e-12 * max(1.0, cost)
    assert lb <= exact + 1e-9 * max(1.0, exact) and exact <= cost + 1e-9 * max(1.0, exact)
    if status == "optimal":
        assert abs(cost - exact) <= 1e-9 * max(1.0, exact) and lb == cost


def test_exact_vs_bruteforce_small_random():
    rng = np.random.default_rng(6)
    n_opt = n_inf = 0
    for _ in range(250):
        N = int(rng.integers(1, 11))
        inst = g1.random_instance(rng, N, int(rng.integers(1, 4)), integer=True, natural=bool(rng.random() < 0.5),
                                  H2=bool(rng.random() < 0.6), H3=bool(rng.random() < 0.6), e_mode="active")
        ref = g1.solve_bruteforce(inst)["cost"]
        res = run(inst)
        check(inst, res, ref)
        n_opt += res[3] == "optimal"; n_inf += res[3] == "infeasible"
    assert n_opt > 150 and n_inf > 10


def test_exact_vs_table_dp_medium_random():
    """N in 12..120 random integer instances (also violating H2/H3): bound and plan certified against the exact
    3-D table DP; with eps = 0 and N <= EXACT_N any remaining gap is closed by the exact fallback."""
    rng = np.random.default_rng(66)
    stat = dict(optimal=0, gap=0, infeasible=0)
    for _ in range(60):
        N = int(rng.integers(12, 121))
        inst = g1.random_instance(rng, N, int(rng.integers(1, 5)), integer=True, natural=True,
                                  H2=bool(rng.random() < 0.7), H3=bool(rng.random() < 0.7), e_mode="active",
                                  budget_frac=float(rng.uniform(0.2, 0.9)))
        ref = g1.solve_table_dp(inst, want_assignment=False)["cost"]
        res = run(inst)
        check(inst, res, ref)
        stat[res[3]] += 1
        if N <= g6.EXACT_N:
            assert res[3] != "gap"
    assert stat["optimal"] >= 40


@pytest.mark.parametrize("N,K,frac,closed", [(48, 3, 0.25, 1), (80, 3, 0.25, 1), (160, 3, 0.25, 1), (320, 3, 0.25, 1),
                                             (320, 3, 0.05, 1), (320, 4, 0.25, 1), (160, 3, 0.0, 1), (160, 3, 1.0, 1),
                                             (320, 3, 0.5, 0), (320, 3, 0.6, 0), (240, 4, 0.25, 0)])
def test_family_closed_exactly(N, K, frac, closed):
    """closed = 1: the target regime (E_max = 25% of the all-Q error, and the extremes) is closed exactly by the
    tight-path walk, no fallback.  closed = 0: a genuine duality gap (OPT > lower bound, measured 381 vs 380.5 at
    frac = 0.5; 571.5 vs 570.5 for K = 4, N = 240): no Lagrangian-tight plan attains OPT, so the answer is a certified 'gap' with ratio < 1.01."""
    inst = family(N, K, frac)
    ref = g1.solve_table_dp(inst, want_assignment=False)["cost"]
    st = {}
    res = run(inst, stats=st)
    check(inst, res, ref)
    if closed:
        assert res[3] == "optimal" and st["method"] == "lagrangian"
    else:
        assert res[3] == "gap" and res[2] < ref and res[0] <= 1.01 * res[2]


def test_large_n_certified_and_workspace():
    N = 2048
    inst = family(N)
    st = {}
    cost, y, lb, status = run(inst, stats=st)
    ev = g1.evaluate(inst, y)
    assert ev["feasible"] and ev["E"] <= inst.E_max and lb <= cost
    assert status == "optimal" and cost == lb                        # measured: closed exactly at every grid N
    assert st["passes"] <= 12                                        # each pass is Theta(N W)
    assert st["workspace_bytes"] < N * st["W"]                       # less than one int8 per (stage, state)


def test_lagrangian_bound_valid_on_real_data():
    """Non-dyadic e is rounded up onto a 2^-k grid: plans stay E-feasible and the bound stays below OPT."""
    rng = np.random.default_rng(7)
    for _ in range(60):
        N = int(rng.integers(8, 11))
        inst = g1.random_instance(rng, N, 3, integer=True, natural=True, e_mode="active")
        inst.e = inst.e * (1.0 + 0.1 * np.sqrt(2.0))                  # irrational precision costs
        inst.E_max = inst.E_max * (1.0 + 0.1 * np.sqrt(2.0)) + 1e-3
        inst.t = inst.t * (1.0 + 1e-3 * np.pi)                        # non-dyadic time costs
        check(inst, run(inst, eps=1e-3), g1.solve_bruteforce(inst)["cost"])


def test_edge_cases():
    inst = family(64)
    # E_max = inf and E_max >= all-Q error: the 2-D optimum (budget inactive), mu = 0
    for E in (math.inf, float(inst.e.max(axis=1).sum())):
        st = {}
        res = g6.plan_with_precision(inst.m, inst.a, inst.t, inst.e, inst.M, E, stats=st)
        check(inst.with_budget(E_max=E), res, g1.solve_table_dp(inst.with_budget(E_max=math.inf))["cost"])
        assert st["mu"] == 0.0
    # E_max = 0: no Q anywhere
    cost, y, lb, status = g6.plan_with_precision(inst.m, inst.a, inst.t, inst.e, inst.M, 0.0)
    assert status == "optimal" and not np.any(inst.e[np.arange(64), y] > 0)
    assert cost == g1.solve_table_dp(inst.with_budget(E_max=0.0))["cost"]
    # memory-infeasible and precision-infeasible
    assert run(inst.with_budget(M_max=10.0))[3] == "infeasible"
    e2 = inst.e + 1.0
    assert g6.plan_with_precision(inst.m, inst.a, inst.t, e2, inst.M, 63.0)[3] == "infeasible"
    assert g6.plan_with_precision(inst.m, inst.a, inst.t, inst.e, inst.M, -1.0)[3] == "infeasible"
    # N = 0, N <= SMALL_N_GUARD (brute force), non-integer m (exact fallback)
    assert g6.plan_with_precision(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3)),
                                  np.zeros(0), 1.0)[3] == "optimal"
    small = family(8)
    st = {}
    check(small, run(small, stats=st), g1.solve_bruteforce(small)["cost"])
    small7 = g1.make_instance(small.cls[:7], small.m[:7], a=small.a[:7], t=small.t[:7], e=small.e[:7],
                              M=small.M[:7], E_max=3.0)
    st = {}
    check(small7, run(small7, stats=st), g1.solve_bruteforce(small7)["cost"])
    assert st["method"] == "g1-exact"
    frac = g1.random_instance(np.random.default_rng(3), 9, 2, integer=False, e_mode="active")
    check(frac, run(frac), g1.solve_bruteforce(frac)["cost"])
    # massive ties: every stage identical, every choice the same time cost
    N = 40
    m = np.tile([0.0, 2.0, 4.0], (N, 1)); a = m + 2.0; t = np.ones((N, 3)); e = np.tile([0.0, 1.0, 0.0], (N, 1))
    tie = g1.make_instance(np.zeros(N, int), m, a=a, t=t, e=e, M=np.full(N, 60.0), E_max=5.0)
    check(tie, run(tie), g1.solve_table_dp(tie)["cost"])


# ----------------------------------------------------------------------------------------------
# Registered kills (kills/KILL-G6-1..3): each instance is padded with zero stages to N = 8 so that the Lagrangian
# path (not the N <= 7 brute force) is exercised; the unpadded instance goes through the guard.
# ----------------------------------------------------------------------------------------------
def _pad(cls, m, a, t, e, M, E_max, n=8):
    C = len(m[0]); k = n - len(m)
    z = [[0.0] * C] * k
    return g1.make_instance(list(cls) + [0] * k, list(m) + z, a=list(a) + z, t=list(t) + z, e=list(e) + z,
                            M=list(M) + [max(M)] * k, E_max=E_max)


def test_kill_g6_1_duality_gap_never_reported_optimal():
    """OPT 3, dual bound 8/3, best Lagrangian minimiser 4: certified gap (eps > 0) or exact fallback (eps = 0)."""
    m = [[0, 1, 9]] * 3; t = [[3, 0, 0], [2, 0, 0], [2, 0, 0]]; e = [[0, 2.0, 0], [0, 1.5, 0], [0, 1.5, 0]]
    for n in (3, 8):
        inst = _pad([0, 1, 1], m, m, t, e, [5.0] * 3, 3.0, n)
        cost, y, lb, status = run(inst)
        assert status == "optimal" and cost == 3.0 and tuple(y[:3]) == (0, 1, 1)
    st = {}
    cost, y, lb, status = run(inst, eps=0.5, stats=st)
    assert status == "gap" and abs(lb - 8.0 / 3.0) < 1e-12 and cost == 4.0 and st["method"] == "lagrangian"
    check(inst, (cost, y, lb, status), 3.0)


def test_kill_g6_2_position_dependent_error_no_threshold_assumption():
    """Optimum (Q, R) is an inversion of the threshold order; the planner does not use the threshold structure."""
    m = [[0, 1, 9]] * 2; a = [[1, 1, 9]] * 2; t = [[1.0, 0.1, 0.0]] * 2; e = [[0, 1.0, 0], [0, 2.0, 0]]
    for n in (2, 8):
        inst = _pad([0, 0], m, a, t, e, [2.0, 2.0], 1.5, n)
        check(inst, run(inst), 1.1 + 0.0)
        assert tuple(run(inst)[1][:2]) == (1, 0)
    rng = np.random.default_rng(62)                     # smooth geometric sensitivity e_i(Q) = g^(N-i), e(X) = e(Q)/256
    for _ in range(30):
        N = int(rng.integers(8, 11)); g = float(rng.uniform(0.7, 1.4))
        inst = g1.random_instance(rng, N, int(rng.integers(1, 3)), integer=True, natural=True, e_mode="active")
        eq = g ** (N - 1 - np.arange(N))
        inst.e = np.stack([np.zeros(N), eq, eq / 256], axis=1)
        inst.E_max = float(rng.uniform(0.2, 0.8) * eq.sum())
        ref = g1.solve_bruteforce(inst)["cost"]
        check(inst, run(inst), ref)
        check(inst, run(inst, eps=1e-3), ref)


def test_kill_g6_3_rounding_never_breaks_true_feasibility():
    """Non-dyadic e is rounded UP for the search (plan feasible for the true e) and the bound pays mu * D; the
    exact boundary optimum (E = E_max) is recovered by the exact fallback, or reported as a certified gap."""
    m = [[0, 1]] * 2; t = [[1.0, 0.0]] * 2
    inst = _pad([0, 0], m, m, t, [[0, 1.02]] * 2, [100.0] * 2, 2.04)       # OPT = 0 at (Q, Q), E = E_max
    check(inst, run(inst), 0.0)
    assert run(inst)[3] == "optimal"
    check(inst, run(inst, eps=0.5), 0.0)
    inst = _pad([0, 0], m, m, t, [[0, 1.04]] * 2, [100.0] * 2, 2.05)       # (Q, Q) has true E 2.08 > 2.05
    for kw in ({}, dict(eps=0.5)):
        check(inst, run(inst, **kw), 1.0)
    # only the boundary plan is feasible: up-rounding alone would call it infeasible
    forced = _pad([0, 0], [[0, 1]] * 2, [[200, 1]] * 2, t, [[0, 1.02]] * 2, [100.0] * 2, 2.04)
    assert run(forced)[3] == "optimal" and run(forced)[0] == 0.0
    assert run(forced, eps=0.5)[3] == "unknown"
    assert run(_pad([0, 0], [[0, 1]] * 2, [[200, 1]] * 2, t, [[0, 1.02]] * 2, [100.0] * 2, 2.03))[3] == "infeasible"
