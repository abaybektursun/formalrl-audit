"""Machine verification of THM-G1 (theorems/THM-G1-prefix-constrained-remat-dp.md).

Claims covered (numbering of the theorem document):
  1  timeline lemma  : event-level simulator == max_i [U_i + P_{i-1} + a_i(y_i)]   (needs a >= m)
  2  exact DP        : brute force == Pareto DP == table DP == MILP
  3  state bound     : Pareto frontier <= prod_k C(n_k+2, 2) in exact arithmetic
  4  threshold       : under H1-H3 (or H1, H2', H3) the best monotone configuration is optimal;
                       each hypothesis is necessary (explicit counterexamples)
  5  periodic loops / homogeneous closed form
  6  additive precision budget (stochastic rounding) -- see the tests at the end of the file
plus the complexity model (operation counts, workspace bytes, small-N guard).

Run:  pytest -q verify/test_thm_g1_prefix_constrained_remat_dp.py      (a few seconds)
"""
from __future__ import annotations

import json
import math
import os
import sys
from itertools import product

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g1_remat_ref as g1  # noqa: E402
from g1_remat_milp import solve_milp  # noqa: E402

R, Q, X = g1.R, g1.Q, g1.X


def _same(a, b, tol=0.0):
    if math.isinf(a) or math.isinf(b):
        return a == b
    return abs(a - b) <= tol


# ----------------------------------------------------------------------------------------------
# Claim 1 -- timeline lemma
# ----------------------------------------------------------------------------------------------
def test_claim1_timeline_lemma_exact():
    rng = np.random.default_rng(101)
    n = 0
    for _ in range(400):
        N = int(rng.integers(1, 25))
        inst = g1.random_instance(rng, N, int(rng.integers(1, 5)), H2=bool(rng.integers(2)),
                                  H3=bool(rng.integers(2)))
        assert g1.check_H(inst)["a_ge_m"]
        y = rng.integers(0, 3, size=N)
        assert g1.simulate_peak(inst, y, exact=True) == g1.peak_formula(inst, y, exact=True)
        n += 1
    assert n == 400


def test_claim1_needs_a_ge_m():
    # kill G1-K8: m = (1, 5), a = (1, 3): the kept block of stage 2 outlives its own event.
    inst = g1.make_instance(cls=[0, 1], m=[[1.0], [5.0]], a=[[1.0], [3.0]], M=[100.0, 100.0])
    y = [0, 0]
    assert g1.peak_formula(inst, y, exact=True) == 4
    assert g1.simulate_peak(inst, y, exact=True) == 6


# ----------------------------------------------------------------------------------------------
# Claim 2 -- the four exact solvers agree
# ----------------------------------------------------------------------------------------------
def test_claim2_exact_solvers_agree():
    rng = np.random.default_rng(202)
    feasible = 0
    for trial in range(160):
        N = int(rng.integers(1, 10))
        inst = g1.random_instance(rng, N, int(rng.integers(1, 5)), H2=bool(rng.integers(2)),
                                  H3=bool(rng.integers(2)), integer=True)
        bf = g1.solve_bruteforce(inst)
        pa = g1.solve_pareto_dp(inst)
        tb = g1.solve_table_dp(inst)
        assert _same(bf["cost"], pa["cost"]) and _same(bf["cost"], tb["cost"])
        if trial < 50:
            ml = solve_milp(inst)
            assert _same(bf["cost"], ml["cost"], 1e-6)
        if bf["status"] == "optimal":
            feasible += 1
            for res in (pa, tb):
                ev = g1.evaluate(inst, res["y"])
                assert ev["feasible"] and _same(ev["cost"], bf["cost"])
    assert feasible > 80


def test_claim2_real_data_bruteforce_vs_pareto():
    rng = np.random.default_rng(203)
    for _ in range(60):
        N = int(rng.integers(1, 10))
        inst = g1.random_instance(rng, N, int(rng.integers(1, 4)), integer=False)
        assert _same(g1.solve_bruteforce(inst)["cost"], g1.solve_pareto_dp(inst)["cost"])


def test_claim2_mid_size_dp_vs_milp():
    rng = np.random.default_rng(204)
    for N, K in ((32, 3), (48, 4), (80, 3)):
        inst = g1.random_instance(rng, N, K, integer=True, natural=True, budget_frac=0.45)
        pa = g1.solve_pareto_dp(inst, want_assignment=False)
        tb = g1.solve_table_dp(inst, want_assignment=False)
        ml = solve_milp(inst)
        assert _same(pa["cost"], tb["cost"]) and _same(pa["cost"], ml["cost"], 1e-6)


# ----------------------------------------------------------------------------------------------
# Claim 3 -- frontier size bound (exact arithmetic)
# ----------------------------------------------------------------------------------------------
def test_claim3_frontier_bound_integer_data():
    rng = np.random.default_rng(303)
    for _ in range(60):
        N = int(rng.integers(3, 30))
        inst = g1.random_instance(rng, N, int(rng.integers(1, 4)), integer=True)
        st = g1.solve_pareto_dp(inst, want_assignment=False)["stats"]
        bound = g1.frontier_size_bound(inst)
        sizes = st["frontier_sizes"]
        assert all(s <= b for s, b in zip(sizes, bound))


# ----------------------------------------------------------------------------------------------
# Claim 4 -- monotone threshold structure, and necessity of each hypothesis
# ----------------------------------------------------------------------------------------------
def test_claim4_threshold_optimal_under_H1_H2_H3():
    rng = np.random.default_rng(404)
    checked = 0
    for _ in range(220):
        N = int(rng.integers(2, 11))
        inst = g1.random_instance(rng, N, int(rng.integers(1, 4)), H2=True, H3=True, integer=True)
        H = g1.check_H(inst)
        assert H["H1"] and H["H2"] and H["H3"]
        bf = g1.solve_bruteforce(inst)
        th = g1.solve_threshold_enum(inst)
        assert _same(bf["cost"], th["cost"])
        if bf["status"] == "optimal":
            checked += 1
            assert g1.is_monotone(inst, th["y"])
            # exchange lemma: the normal form of ANY optimum is feasible with the same cost
            yc = g1.canonicalize(inst, g1.solve_pareto_dp(inst)["y"])
            ev = g1.evaluate(inst, yc)
            assert ev["feasible"] and _same(ev["cost"], bf["cost"])
    assert checked > 120


def test_claim4_exchange_never_raises_peak():
    rng = np.random.default_rng(405)
    for _ in range(600):
        N = int(rng.integers(2, 30))
        inst = g1.random_instance(rng, N, int(rng.integers(1, 5)), H2=True, H3=True, integer=True)
        y = rng.integers(0, 3, size=N)
        assert g1.peak_formula(inst, g1.canonicalize(inst, y), exact=True) <= \
            g1.peak_formula(inst, y, exact=True)


def test_claim4_variant_H2prime_without_H2():
    rng = np.random.default_rng(406)
    seen_non_h2 = 0
    for _ in range(200):
        N = int(rng.integers(2, 11))
        inst = g1.random_instance(rng, N, int(rng.integers(1, 4)), H2=False, H2prime=True,
                                  integer=True)
        H = g1.check_H(inst)
        assert H["H2prime"] and H["H3"]
        seen_non_h2 += (not H["H2_within_class"])
        assert _same(g1.solve_bruteforce(inst)["cost"], g1.solve_threshold_enum(inst)["cost"])
    assert seen_non_h2 > 50          # the variant was really exercised outside (H2)


def _best_monotone_and_optimum(inst):
    return g1.solve_threshold_enum(inst, strict=False)["cost"], g1.solve_bruteforce(inst)["cost"]


def test_claim4_H3_is_necessary():
    # N = 2, one class, choices {R, X}: m = (0, 1), a = (0, 2), t = (1, 0), M = (2, 1).
    inst = g1.make_instance(cls=[0, 0], m=[[0, 1]] * 2, a=[[0, 2]] * 2, t=[[1, 0]] * 2, M=[2, 1])
    H = g1.check_H(inst)
    assert H["H1"] and H["H2"] and not H["H3"]
    mono, opt = _best_monotone_and_optimum(inst)
    assert (mono, opt) == (2.0, 1.0)


def test_claim4_H2_is_necessary():
    # N = 3, one class: m = (0, 1), a = (2, 1), t = (1, 0), M = (1, 3, 2): XRX costs 1,
    # no monotone configuration is feasible.
    inst = g1.make_instance(cls=[0, 0, 0], m=[[0, 1]] * 3, a=[[2, 1]] * 3, t=[[1, 0]] * 3,
                            M=[1, 3, 2])
    H = g1.check_H(inst)
    assert H["H1"] and H["H3"] and not H["H2"] and not H["H2prime"]
    mono, opt = _best_monotone_and_optimum(inst)
    assert opt == 1.0 and math.isinf(mono)


# ----------------------------------------------------------------------------------------------
# Claim 5 -- periodic loops and the homogeneous closed form
# ----------------------------------------------------------------------------------------------
def test_claim5_periodic_loop_stores_last_passes():
    params = [dict(s=96, c=12, d=1.0, eps2=4, wf=64, wb=96),   # attention-like
              dict(s=40, c=5, d=0.5, eps2=2, wf=12, wb=12),    # MLP-like
              dict(s=12, c=1, d=0.25, eps2=1)]                 # norm-like
    block = [2, 0, 2, 1] * 2
    for P in (3, 4, 6):
        base = g1.make_periodic_instance([2, 0], block, P, [2, 1], params, M_max=1e18,
                                         U_fn=lambda i: 256 + 2 * i)
        peak_all = g1.peak_formula(base, [X] * base.N)
        inst = base.with_budget(M_max=0.5 * peak_all)
        H = g1.check_H(inst)
        assert H["H1"] and H["H2"] and H["H3"]
        res = g1.solve_table_dp(inst)
        yc = g1.canonicalize(inst, res["y"])
        ev = g1.evaluate(inst, yc)
        assert ev["feasible"] and _same(ev["cost"], res["cost"])
        assert g1.is_monotone(inst, yc)
        # monotone => inside the loop, a later pass never holds LESS than an earlier pass
        L, pre = len(block), 2
        for l in range(L):
            held = [inst.m[pre + p * L + l, yc[pre + p * L + l]] for p in range(P)]
            assert held == sorted(held)


def test_claim5_homogeneous_closed_form():
    rng = np.random.default_rng(505)
    for _ in range(300):
        N = int(rng.integers(1, 16))
        s = int(rng.integers(1, 9))
        aX = s + int(rng.integers(0, 6))
        aR = aX + int(rng.integers(0, 6))          # H3: a(R) - 0 >= a(X) - s
        c = int(rng.integers(1, 5))
        M = aR + int(rng.integers(0, N * s + 4))    # hypothesis M >= a(R)
        inst = g1.make_instance(cls=[0] * N, m=[[0, s]] * N, a=[[aR, aX]] * N, t=[[c, 0]] * N,
                                M=[M] * N)
        n_star = min(N, (M - aX) // s + 1) if aX <= M else 0
        assert g1.solve_bruteforce(inst)["cost"] == (N - n_star) * c
        cf = g1.closed_form_two_choice(N, 0, aR, c, s, aX, 0, M)
        assert cf["x"] == n_star and cf["cost"] == (N - n_star) * c


# ----------------------------------------------------------------------------------------------
# Refuted shortcuts (kills/KILL-G1-K4, K6)
# ----------------------------------------------------------------------------------------------
def test_greedy_by_density_is_not_optimal():
    # kill G1-K4: stage 1 (s=1, c=2, density 2.0), stage 2 (s=2, c=3, density 1.5), M = 2.
    inst = g1.make_instance(cls=[0, 1], m=[[0, 1], [0, 2]], a=[[0, 1], [0, 2]],
                            t=[[2, 0], [3, 0]], M=[2, 2])
    assert g1.greedy_density(inst)["cost"] == 3.0
    assert g1.solve_bruteforce(inst)["cost"] == 2.0
    # and it is never better than the optimum on random instances (sanity of the baseline)
    rng = np.random.default_rng(606)
    worse = 0
    for _ in range(200):
        inst = g1.random_instance(rng, int(rng.integers(2, 9)), 3, integer=True, natural=True,
                                  e_mode="inactive")
        opt = g1.solve_bruteforce(inst)
        gd = g1.greedy_density(inst)
        if opt["status"] == "optimal" and gd["status"] == "heuristic":
            assert gd["cost"] >= opt["cost"]
            worse += gd["cost"] > opt["cost"]
    assert worse > 0


# ----------------------------------------------------------------------------------------------
# Gate 3 -- complexity model, small-N guard, JSON
# ----------------------------------------------------------------------------------------------
def _scenario(N, K=3):
    params = [dict(s=96, c=12, d=1.0, eps2=4, wf=64, wb=96),
              dict(s=40, c=5, d=0.5, eps2=2, wf=12, wb=12),
              dict(s=12, c=1, d=0.25, eps2=1)]
    layer = [2, 0, 2, 1]
    classes = (layer * (N // 4 + 1))[:N]
    base = g1.make_class_instance(classes, params, M_max=1e18, U=lambda i: 256 + 2 * i)
    return base.with_budget(M_max=0.5 * g1.peak_formula(base, [X] * N))


def test_gate3_table_dp_operation_count_is_exact():
    for N in (16, 64, 256):
        inst = _scenario(N)
        pc = g1.predict_costs(inst)["table"]
        st = g1.solve_table_dp(inst, want_assignment=False)["stats"]
        assert pc["ops"] == 3 * N * pc["W"] * pc["EW"]
        assert st["cells"] == pc["W"] * pc["EW"]
        assert st["cell_updates"] <= pc["ops"]


def test_gate3_small_n_guard_and_auto_is_exact():
    rng = np.random.default_rng(707)
    for N in range(1, 8):
        inst = g1.random_instance(rng, N, 3, integer=True)
        assert g1.select_solver(inst)["primary"] == "bruteforce"
    for _ in range(40):
        inst = g1.random_instance(rng, int(rng.integers(8, 12)), 3, integer=True)
        assert _same(g1.solve(inst, "auto")["cost"], g1.solve_bruteforce(inst)["cost"])


def test_gate3_complexity_table_json(capsys):
    """A-priori operation counts / workspace bytes of the exact table DP for the K = 3 scenario
    family (precision budget inactive), N = 1024 .. 32768, plus the measured N = 1024 run."""
    rows = []
    for N in (1024, 2048, 4096, 8192, 16384, 32768):
        pc = g1.predict_costs(_scenario(N))["table"]
        rows.append(dict(N=N, table_W=pc["W"], cell_updates=pc["ops"], workspace_bytes=pc["bytes"],
                         wire_scalars=0))
    inst = _scenario(1024)
    res = g1.solve_table_dp(inst, want_assignment=False)
    assert res["status"] == "optimal"
    assert res["stats"]["cell_updates"] <= rows[0]["cell_updates"]
    # zero-regression guard: for N <= 7 the selector never leaves brute force
    assert g1.SMALL_N_GUARD == 7
    for r0, r1 in zip(rows, rows[1:]):
        assert 3.5 < r1["cell_updates"] / r0["cell_updates"] < 4.5      # Theta(N^2) at fixed K
    with capsys.disabled():
        print("\nTHM-G1 complexity table (table DP, K=3, 2-D regime): " + json.dumps(rows))


# ----------------------------------------------------------------------------------------------
# Kill files of this track reproduce
# ----------------------------------------------------------------------------------------------
_KILLS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kills")


@pytest.mark.parametrize("name", sorted(f for f in os.listdir(_KILLS) if f.startswith("KILL-G1-")))
def test_g1_kill_files_reproduce(name):
    import re
    import subprocess
    text = open(os.path.join(_KILLS, name), encoding="utf-8").read()
    blocks = re.findall(r"```python\n(.*?)```", text, flags=re.S)
    assert blocks, "kill file without an executable snippet"
    for code in blocks:
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           cwd=os.path.dirname(_KILLS), timeout=60)
        assert r.returncode == 0, r.stderr[-400:]


# ----------------------------------------------------------------------------------------------
# Gate 4 -- the drop-in implementation impl/g1_prefix_constrained_remat_dp.py, tested directly
# ----------------------------------------------------------------------------------------------
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "impl"))
import g1_prefix_constrained_remat_dp as impl  # noqa: E402


def test_impl_exact_against_bruteforce_with_and_without_precision_budget():
    rng = np.random.default_rng(91)
    feas = infeas = 0
    for _ in range(400):
        N = int(rng.integers(1, 11))
        inst = g1.random_instance(rng, N, int(rng.integers(1, 4)), integer=bool(rng.random() < 0.6),
                                  H2=bool(rng.random() < 0.5), H3=bool(rng.random() < 0.5),
                                  e_mode=str(rng.choice(["active", "inactive", "random"])))
        ref = g1.solve_bruteforce(inst)
        cost, y = impl.plan(inst.m, inst.a, inst.t, inst.M, e=inst.e, E_max=inst.E_max)
        assert _same(cost, ref["cost"])
        if np.isfinite(cost):
            feas += 1
            idx = np.arange(N)
            assert impl.peak_bytes(inst.m, inst.a, inst.M, y) <= 1e-9
            assert abs(inst.t[idx, y].sum() - cost) <= 1e-11 * max(1.0, cost)
            if np.isfinite(inst.E_max):
                assert inst.e[idx, y].sum() <= inst.E_max * (1 + 1e-12)
        else:
            infeas += 1
    assert feas > 170 and infeas > 5


def test_impl_realistic_scenario_and_threshold_form():
    inst = _scenario(512)
    cost, y = impl.plan(inst.m, inst.a, inst.t, inst.M)
    assert _same(cost, g1.solve_table_dp(inst)["cost"])
    yc = impl.threshold_form(inst.cls, inst.m, inst.a, y)
    assert impl.peak_bytes(inst.m, inst.a, inst.M, yc) <= 1e-9                       # claim 4 under H1-H3
    assert _same(float(inst.t[np.arange(inst.N), yc].sum()), cost)
    # the N <= SMALL_N_GUARD brute-force path and the Pareto paths are both covered by the test above
    assert impl.SMALL_N_GUARD == 7


# ----------------------------------------------------------------------------------------------
# Claim 6 -- precision budget (notes/coord-4/g1_precision_budget.md; check functions by g-precision-proof)
# ----------------------------------------------------------------------------------------------
def test_claim6_precision_budget_and_storage_error_model():
    import g1_precision_checks as pc
    u = pc.check_unit_roundoffs()
    assert u["(1,8,7)"]["u"] == 2.0 ** -8 and u["E4M3"]["u"] == 2.0 ** -4
    assert abs(u["(1,8,7)"]["rn_sup"] - 2.0 ** -8 / (1 + 2.0 ** -8)) < 1e-15            # RN: u/(1+u)
    st = pc.check_storage_formats()
    assert st["e4m3_distinct_finite"] == 253 and st["sr187_max_bias_float32_inputs"] == 0.0  # SR unbiased
    pb = pc.check_precision_budget()
    assert abs(pb["slope"] - 2.0) < 0.05                       # error^2 scales as gap^2 (first-order law)
    assert pb["colsq_closed_form_relerr"] < 1e-12               # eps_i^2 = sum_k |A_i e_k|^2 sigma_ik^2 exactly
    assert abs(pb["ratio_tanh"] - 1.0) < 5 * pb["ratio_tanh_se"] + 0.01   # E|g~-g|^2 / sum eps^2 = 1 (SR)
    assert all(150 < r < 400 for r in pb["eps2_Q_over_X"])     # e(X) ~ e(Q)/256, not 0
