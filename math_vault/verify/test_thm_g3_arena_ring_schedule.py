"""Machine verification of THM-G3 (theorems/THM-G3-arena-ring-schedule.md).

Claims covered (numbering of the theorem document):
  1  earliest-start recurrence == independent event simulator; inserted idle never helps (FIFO wire)
  2  exact partition DP == brute force over all 2^(T-1) partitions (k in {2,3}, variants V and F)
  3  barrier decomposition C_max = max(C0, t_q + tau + D) and the slack formula for t_q*
  4  no-arena critical-path formula and the O(T) optimiser
  5  k = 3 can strictly beat k = 2 under the same byte cap; variant V monotone in k; certificate S1
  6  sensitivity ("adjoint"): critical-path subgradient == exact central differences
  7  homogeneous shards: unimodal optimum for k = infinity, refuted with a binding byte cap
  8  rounding: the max-plus recurrence in (1,8,7) arithmetic has relative error <= gamma_(2K+4)
  9  fluid closed forms (see the tests at the end of the file)
plus the complexity model.  All random data are dyadic so that binary64 arithmetic is exact.

Run:  pytest -q verify/test_thm_g3_arena_ring_schedule.py      (a few seconds)
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
from itertools import combinations

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g3_ring_ref as g3  # noqa: E402
from float_formats import rn_1_8_7  # noqa: E402

DY = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]


def rand_instance(rng, Tmax=9):
    T = rng.randint(2, Tmax)
    sizes = [rng.randint(1, 6) for _ in range(T)]
    params = dict(alpha_g=rng.choice(DY[:4]), beta_g=rng.choice(DY[1:]),
                  alpha_w=rng.choice(DY), beta_w=rng.choice(DY[1:]), tau=rng.choice(DY + [8.0]))
    M = rng.choice([max(sizes) * 3, max(sizes) * rng.randint(3, 6), sum(sizes), 2 * sum(sizes)])
    return sizes, params, M


def rand_cuts(rng, T):
    return [p for p in range(1, T) if rng.random() < 0.45]


# ----------------------------------------------------------------------------------------------
# Claim 1
# ----------------------------------------------------------------------------------------------
def test_claim1_recurrence_equals_event_simulator_and_idle_never_helps():
    rng = random.Random(11)
    n = 0
    for _ in range(600):
        sizes, params, M = rand_instance(rng)
        k = rng.choice([2, 3]); var = rng.choice("VF"); tq = rng.choice([0.0, 0.5, 2.0])
        cuts = rand_cuts(rng, len(sizes))
        ev = g3.evaluate(sizes, cuts, params, k, M, var, tq)
        if not ev["feasible"]:
            continue
        sim = g3.simulate_events(sizes, cuts, params, k, M, var, tq)
        assert sim["C_max"] == ev["C_max"]                       # dyadic data: bit-identical
        gd = [rng.choice([0.0, 0.0, 0.5, 1.0]) for _ in sizes]
        wd = [rng.choice([0.0, 0.0, 0.5, 1.0]) for _ in range(ev["K"])]
        delayed = g3.simulate_events(sizes, cuts, params, k, M, var, tq, gather_delays=gd,
                                     wire_delays=wd)
        assert delayed["C_max"] >= ev["C_max"]
        n += 1
    assert n > 300


def test_claim1_fifo_assumption_is_needed():
    # A non-FIFO wire order beats the best FIFO schedule (kill G3-K3).
    sizes, k, M = [2, 1, 1, 1], 3, 3
    params = dict(alpha_g=0.625, beta_g=1.0, alpha_w=0.0, beta_w=0.5, tau=5.0)
    best_fifo = g3.solve_bruteforce(sizes, params, k, M, "V")["C_max"]
    assert best_fifo == 9.75
    best_other = min(
        g3.simulate_events(sizes, list(c), params, k, M, "V", wire_policy=pol)["C_max"]
        for r in range(len(sizes)) for c in combinations(range(1, len(sizes)), r)
        for pol in ("smallest", "lifo", "largest")
        if g3.evaluate(sizes, list(c), params, k, M, "V")["feasible"])
    assert best_other == 9.25 < best_fifo


# ----------------------------------------------------------------------------------------------
# Claim 2
# ----------------------------------------------------------------------------------------------
def test_claim2_dp_equals_bruteforce():
    rng = random.Random(22)
    feas = 0
    for _ in range(220):
        sizes, params, M = rand_instance(rng)
        k = rng.choice([2, 3]); var = rng.choice("VF")
        bf = g3.solve_bruteforce(sizes, params, k, M, var, with_phi=False)
        dp = g3.solve_dp(sizes, params, k, M, var)
        assert dp["C_max"] == bf["C_max"]
        if math.isfinite(bf["C_max"]):
            feas += 1
            assert dp["t_q_star"] == bf["t_q_star"]
            assert g3.evaluate(sizes, dp["cuts"], params, k, M, var)["C_max"] == bf["C_max"]
    assert feas > 120


def test_claim2_k2_front_is_a_single_scalar():
    rng = random.Random(23)
    for _ in range(60):
        sizes, params, M = rand_instance(rng, Tmax=12)
        st = g3.solve_dp(sizes, params, 2, M, "V", lex=False)["stats"]
        assert st["max_front"] <= 1


# ----------------------------------------------------------------------------------------------
# Claim 3
# ----------------------------------------------------------------------------------------------
def test_claim3_barrier_decomposition_and_tq_star():
    rng = random.Random(33)
    n = 0
    for _ in range(400):
        sizes, params, M = rand_instance(rng)
        k = rng.choice([2, 3]); var = rng.choice("VF")
        cuts = rand_cuts(rng, len(sizes))
        e0 = g3.evaluate(sizes, cuts, params, k, M, var, 0.0)
        if not e0["feasible"]:
            continue
        for tq in (0.0, 0.25, 1.0, 4.0, 16.0):
            e = g3.evaluate(sizes, cuts, params, k, M, var, tq)
            assert e["C_max"] == max(e0["C0"], tq + params["tau"] + e0["D"])
        n += 1
    assert n > 200
    # optimal t_q: makespan unchanged at t_q*, strictly worse just after it
    for _ in range(80):
        sizes, params, M = rand_instance(rng)
        dp = g3.solve_dp(sizes, params, 2, M, "V")
        if not math.isfinite(dp["C_max"]):
            continue
        tq = dp["t_q_star"]
        assert tq >= 0.0
        assert g3.solve_dp(sizes, params, 2, M, "V", t_q=tq, lex=False)["C_max"] == dp["C_max"]
        assert g3.solve_dp(sizes, params, 2, M, "V", t_q=tq + 0.125, lex=False)["C_max"] > dp["C_max"]
        phi = g3.gathered_fraction(sizes, dp["cuts"], params, 2, M, "V", t_q=tq)[0]
        assert phi <= min(1.0, M / sum(sizes)) + 1e-12            # phi* <= M / S_tot


# ----------------------------------------------------------------------------------------------
# Claim 4
# ----------------------------------------------------------------------------------------------
def test_claim4_flowshop_formula_and_linear_time_optimiser():
    rng = random.Random(44)
    for _ in range(300):
        sizes, params, _ = rand_instance(rng, Tmax=11)
        T = len(sizes)
        cuts = rand_cuts(rng, T)
        tq = rng.choice([0.0, 1.0])
        rec = g3.evaluate(sizes, cuts, params, T + 1, float("inf"), "V", tq)["C_max"]
        assert g3.flowshop_formula(sizes, cuts, params, tq) == rec
        cap = rng.choice([None, max(sizes) * 2, sum(sizes)])
        a = g3.solve_flowshop(sizes, params, cap=cap, method="deque")["C_max"]
        b = g3.solve_flowshop(sizes, params, cap=cap, method="quadratic")["C_max"]
        bf = g3.solve_bruteforce(sizes, params, T + 1, float("inf") if cap is None else T * cap,
                                 "V", with_phi=False) if cap is None else None
        assert a == b
        if bf is not None:
            assert a == bf["C_max"]
        # lower bound for every finite arena
        M = max(sizes) * 3
        lb = g3.solve_flowshop(sizes, params, cap=M)["C_max"]
        assert lb <= g3.solve_dp(sizes, params, 2, M, "V", lex=False)["C_max"]


# ----------------------------------------------------------------------------------------------
# Claim 5
# ----------------------------------------------------------------------------------------------
def test_claim5_three_slots_can_strictly_win_and_never_lose_in_variant_V():
    unit = dict(alpha_g=0.0, beta_g=1.0, alpha_w=0.0, beta_w=1.0, tau=0.0)
    for var in "VF":
        assert g3.solve_dp([2, 1, 2], unit, 2, 6, var, lex=False)["C_max"] == 8.0
        assert g3.solve_dp([2, 1, 2], unit, 3, 6, var, lex=False)["C_max"] == 7.0
    rng = random.Random(55)
    strict = s1 = 0
    for _ in range(250):
        sizes, params, M = rand_instance(rng)
        c2 = g3.solve_dp(sizes, params, 2, M, "V", lex=False)["C_max"]
        c3 = g3.solve_dp(sizes, params, 3, M, "V", lex=False)["C_max"]
        assert c3 <= c2
        strict += c3 < c2
        if all(sizes[i] + sizes[i + 1] + sizes[i + 2] > M for i in range(len(sizes) - 2)):
            s1 += 1
            assert c3 == c2                      # certificate S1
    assert strict > 0 and s1 > 0


# ----------------------------------------------------------------------------------------------
# Claim 6 -- sensitivity / "adjoint"
# ----------------------------------------------------------------------------------------------
def test_claim6_critical_path_subgradient_matches_exact_central_differences():
    rng = random.Random(66)
    h = 2.0 ** -12
    names = ("alpha_g", "beta_g", "alpha_w", "beta_w", "tau")
    checked = 0
    worst = 0.0
    for _ in range(500):
        sizes, params, M = rand_instance(rng)
        k = rng.choice([2, 3]); var = rng.choice("VF"); tq = rng.choice([0.0, 0.5])
        cuts = rand_cuts(rng, len(sizes))
        if not g3.evaluate(sizes, cuts, params, k, M, var, tq)["feasible"]:
            continue
        sg = g3.subgradient(sizes, cuts, params, k, M, var, tq)
        f0 = sg["C_max"]
        for nm in names:
            up = dict(params); up[nm] += h
            dn = dict(params); dn[nm] -= h
            if dn[nm] < 0:
                continue
            fu = g3.evaluate(sizes, cuts, up, k, M, var, tq)["C_max"]
            fd = g3.evaluate(sizes, cuts, dn, k, M, var, tq)["C_max"]
            right, left = (fu - f0) / h, (f0 - fd) / h
            if right == left:                    # differentiable in this coordinate
                worst = max(worst, abs(sg[nm] - right))
                checked += 1
            else:                                # kink: the subgradient lies between the slopes
                assert min(left, right) - 1e-9 <= sg[nm] <= max(left, right) + 1e-9
    assert checked > 800
    assert worst < 1e-11


# ----------------------------------------------------------------------------------------------
# Claim 7
# ----------------------------------------------------------------------------------------------
def test_claim7_unimodal_optimum_without_arena_and_counterexample_with_cap():
    rng = random.Random(77)
    for _ in range(60):
        T = rng.randint(3, 10)
        sizes = [1] * T
        params = dict(alpha_g=rng.choice(DY[:4]), beta_g=rng.choice(DY[1:]),
                      alpha_w=rng.choice(DY), beta_w=rng.choice(DY[1:]), tau=rng.choice(DY))
        bf = g3.solve_bruteforce(sizes, params, T + 1, float("inf"), "V", keep=4096, with_phi=False)
        opt = bf["C_max"]
        found = False
        for r in range(T):
            for c in combinations(range(1, T), r):
                b = [0, *c, T]
                seq = [b[i + 1] - b[i] for i in range(len(b) - 1)]
                if g3.is_unimodal(seq) and \
                        g3.evaluate(sizes, list(c), params, T + 1, float("inf"), "V")["C_max"] == opt:
                    found = True
                    break
            if found:
                break
        assert found
    # binding byte cap: the unique optimum (2,1,2) is not unimodal
    p = dict(alpha_g=0.0, beta_g=1.0, alpha_w=1.5, beta_w=1.5, tau=0.0)
    bf = g3.solve_bruteforce([1] * 5, p, 2, 3, "V", keep=64, with_phi=False)
    assert bf["C_max"] == 14.0 and bf["n_optimal"] == 1 and list(bf["cuts"]) == [2, 3]
    assert not g3.is_unimodal([2, 1, 2])


# ----------------------------------------------------------------------------------------------
# Claim 8 -- rounding in (1,8,7): max-plus with non-negative data has no cancellation
# ----------------------------------------------------------------------------------------------
def _fl(x):
    return float(rn_1_8_7(np.float32(x)))


def _cmax_187(sizes, cuts, p, k, M, t_q):
    """Spec recurrence with EVERY arithmetic result rounded to (1,8,7); max is exact."""
    T = len(sizes)
    b = [0, *cuts, T]
    K = len(b) - 1
    B = [float(sum(sizes[b[i]:b[i + 1]])) for i in range(K)]
    n = [b[i + 1] - b[i] for i in range(K)]
    l = g3.l_index(sizes, cuts, k, M, "V")
    Bq = [_fl(x) for x in B]
    gam = [_fl(_fl(p["alpha_g"] * n[i]) + _fl(p["beta_g"] * Bq[i])) for i in range(K)]
    om = [_fl(p["alpha_w"] + _fl(p["beta_w"] * Bq[i])) for i in range(K)]
    theta = _fl(t_q + p["tau"])
    G = [0.0] * (K + 1); W = [0.0] * (K + 1)
    for i in range(1, K + 1):
        G[i] = _fl(max(G[i - 1], W[l[i - 1] - 1]) + gam[i - 1])
        W[i] = _fl(max(G[i], W[i - 1], theta) + om[i - 1])
    return W[K], K


def test_claim8_one_eight_seven_forward_error_bound():
    rng = random.Random(88)
    u = 2.0 ** -8 + 2.0 ** -24        # RN to (1,8,7) applied after a binary32 rounding
    worst_ratio = 0.0
    n = 0
    for _ in range(400):
        T = rng.randint(2, 40)
        sizes = [rng.randint(1, 300) for _ in range(T)]
        p = dict(alpha_g=rng.random(), beta_g=0.1 + rng.random(), alpha_w=3 * rng.random(),
                 beta_w=0.1 + rng.random(), tau=5 * rng.random())
        M = max(sizes) * rng.randint(3, 8)
        cuts = [q for q in range(1, T) if rng.random() < 0.3]
        k = rng.choice([2, 3])
        ev = g3.evaluate(sizes, cuts, p, k, M, "V", 0.0)
        if not ev["feasible"]:
            continue
        approx, K = _cmax_187(sizes, cuts, p, k, M, 0.0)
        depth = 2 * K + 4
        if depth * u >= 0.5:
            continue
        bound = depth * u / (1 - depth * u)
        rel = abs(approx - ev["C_max"]) / ev["C_max"]
        assert rel <= bound
        worst_ratio = max(worst_ratio, rel / bound)
        n += 1
    assert n > 150 and worst_ratio > 0.0


def test_claim8_tq_star_is_discontinuous_but_cmax_is_not():
    """t_q* is a tie-break between makespan-optimal partitions, hence discontinuous in the data:
    one chunk {1,1} and two chunks {1},{1} both give C* = 9; the single chunk has barrier slack 1.5,
    the pair has slack 0.  Raising beta_g by 2^-30 leaves C* = 9 exactly but removes the single
    chunk from the optimal set, so t_q* drops from 1.5 to 0.  A tolerance restores it."""
    sizes, M = [1, 1], 8
    p = dict(alpha_g=0.25, beta_g=1.5, alpha_w=1.5, beta_w=2.0, tau=2.0)
    base = g3.solve_dp(sizes, p, 2, M, "V")
    assert (base["C_max"], base["t_q_star"]) == (9.0, 1.5)
    q = dict(p); q["beta_g"] = p["beta_g"] + 2.0 ** -30
    pert = g3.solve_dp(sizes, q, 2, M, "V")
    assert (pert["C_max"], pert["t_q_star"]) == (9.0, 0.0)
    tolerant = g3.solve_dp(sizes, q, 2, M, "V", tol=1e-8)
    assert abs(tolerant["t_q_star"] - 1.5) < 1e-6


# ----------------------------------------------------------------------------------------------
# Gate 3 -- operation counts
# ----------------------------------------------------------------------------------------------
def test_gate3_operation_counts_json(capsys):
    rng = random.Random(99)
    params = dict(alpha_g=2.0 ** -9, beta_g=1.25, alpha_w=2.0 ** -5, beta_w=0.5, tau=2.0 ** -4)
    rows = []
    for T in (1024, 2048, 4096, 8192, 16384, 32768):
        sizes = [rng.randint(32, 96) for _ in range(T)]
        res = g3.solve_flowshop(sizes, params, cap=2048, method="deque")
        rows.append(dict(T=T, flowshop_deque_ops=res["ops"], ops_per_shard=round(res["ops"] / T, 3),
                         workspace_bytes=8 * 3 * (T + 1)))
        assert res["ops"] <= 12 * T                              # O(T), independent of K
    # exact arena DP (k = 2): transitions grow linearly in T at fixed window w
    per_shard = []
    for T in (64, 128, 256):
        sizes = [rng.randint(32, 96) for _ in range(T)]
        st = g3.solve_dp(sizes, params, 2, 512, "V", lex=False)["stats"]
        per_shard.append(st["transitions"] / T)
    assert max(per_shard) / min(per_shard) < 1.25
    # small-T guard: T = 1 is the single chunk
    one = g3.solve_dp([7], params, 2, 512, "V", lex=False)["C_max"]
    assert one == max(params["alpha_g"] + params["beta_g"] * 7, params["tau"]) + \
        params["alpha_w"] + params["beta_w"] * 7
    with capsys.disabled():
        print("\nTHM-G3 complexity table (no-arena O(T) optimiser): " + json.dumps(rows))
        print("THM-G3 arena DP k=2 transitions per shard at w~8: " + json.dumps(per_shard))


# ----------------------------------------------------------------------------------------------
# Kill files of this track reproduce
# ----------------------------------------------------------------------------------------------
_KILLS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kills")


@pytest.mark.parametrize("name", sorted(f for f in os.listdir(_KILLS) if f.startswith("KILL-G3-")))
def test_g3_kill_files_reproduce(name):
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
# Gate 4 -- the drop-in implementation impl/g3_arena_ring_schedule.py, tested directly
# ----------------------------------------------------------------------------------------------
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "impl"))
import g3_arena_ring_schedule as impl  # noqa: E402


def test_impl_exact_against_bruteforce_and_reference_dp():
    rng = random.Random(77)
    feas = 0
    for _ in range(500):
        sizes, params, M = rand_instance(rng, Tmax=9)
        k, var = rng.choice([2, 3]), rng.choice("VF")
        bf = g3.solve_bruteforce(sizes, params, k, M, var, with_phi=False)["C_max"]
        C, cuts = impl.optimal_schedule(sizes, params, k, M, var)
        assert C == bf or abs(C - bf) <= 1e-12 * max(1.0, abs(bf))
        if math.isfinite(C):
            feas += 1
            assert abs(impl.makespan(sizes, cuts, params, k, M, var) - C) <= 1e-12 * max(1.0, C)
            assert abs(g3.evaluate(sizes, cuts, params, k, M, var)["C_max"] - C) <= 1e-12 * max(1.0, C)
            lb, _ = impl.no_arena_schedule(sizes, params, cap=M)
            assert lb <= C * (1 + 1e-12)                                    # claim 4 lower bound
    assert feas > 250


def test_impl_known_instances_and_tolerant_barrier():
    unit = dict(alpha_g=0.0, beta_g=1.0, alpha_w=0.0, beta_w=1.0, tau=0.0)
    assert impl.optimal_schedule([2, 1, 2], unit, 2, 6, "V")[0] == 8.0             # kill G3-K1
    assert impl.optimal_schedule([2, 1, 2], unit, 3, 6, "V")[0] == 7.0
    prm = dict(alpha_g=0.25, beta_g=1.5, alpha_w=1.5, beta_w=2.0, tau=2.0)
    tq = impl.latest_barrier([1, 1], prm, 2, 8, "V", rel_tol=1e-9)
    assert 1.5 <= tq <= 1.5 + 2e-8                                                   # t_q* = 1.5 (claim 8)
    assert impl.optimal_schedule([5.0], unit, 2, 4.0)[0] == math.inf                # shard > M
    assert impl.optimal_schedule([3.0], dict(unit, tau=1.0), 2, 4.0)[0] == 6.0      # T = 1 guard
    with pytest.raises(ValueError):
        impl.optimal_schedule([1, 1], unit, 1, 4.0)


# ----------------------------------------------------------------------------------------------
# Claim 9 -- fluid closed forms (notes/coord-4/g3_fluid_closed_form.md; exact Fraction checks)
# ----------------------------------------------------------------------------------------------
def test_claim9_fluid_closed_forms_exact():
    import g3_fluid_checks as fc
    r = fc.run_all()
    assert r["fixed_K"]["n"] >= 40 and r["fixed_K"]["max_rel_module"] < 1e-12
    assert r["Kstar"]["n"] >= 25 and r["barrier_tq"]["n"] >= 25 and r["pareto"]["n"] >= 25
    assert r["sens"]["max_rel_module"] < 1e-12 and r["lp"]["max_rel"] < 1e-11
    assert all(v == "ok" for v in r["edges"].values())
    assert r["k2"]["changed_when_fail"] == r["k2"]["cond_ii_fail"]
