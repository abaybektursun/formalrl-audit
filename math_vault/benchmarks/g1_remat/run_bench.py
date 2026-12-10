#!/usr/bin/env python3
"""G1 rematerialization PC-MCK benchmark / cross-validation driver.

    python3 benchmarks/g1_remat/run_bench.py            # full run  (~4-5 min on 2 shared cores)
    python3 benchmarks/g1_remat/run_bench.py --quick    # ~10x fewer trials
    python3 benchmarks/g1_remat/run_bench.py --only T1,T3     # re-run some sections, keep the rest
    python3 benchmarks/g1_remat/run_bench.py --render-only    # rebuild RESULTS.md from results.json
Sections: agreement_small, milp_grid, T1, T3, T2c, closed_form, scenarios, cost_model, threshold_niche.

Writes results.json and RESULTS.md next to this file.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "..", "verify")))

import g1_remat_ref as g  # noqa: E402
from g1_remat_milp import solve_milp  # noqa: E402

INF = math.inf


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------
def dump_inst(inst):
    return dict(N=inst.N, cls=inst.cls.tolist(), m=inst.m.tolist(), a=inst.a.tolist(),
                t=inst.t.tolist(), e=inst.e.tolist(), U=inst.U.tolist(), M=inst.M.tolist(),
                M_max=inst.M_max, E_max=inst.E_max)


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return jsonable(float(o))
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Fraction):
        return str(o)
    if isinstance(o, float):
        if math.isinf(o):
            return "inf" if o > 0 else "-inf"
        if math.isnan(o):
            return "nan"
    return o


def absdiff(x, y):
    if x == y:
        return 0.0
    if math.isinf(x) or math.isinf(y):
        return INF
    return abs(x - y)


class Agree:
    """Pairwise agreement statistics of optimal VALUES."""

    def __init__(self):
        self.pairs = {}
        self.mismatches = []

    def add(self, name, x, y, tol, inst=None, extra=None):
        d = absdiff(x, y)
        p = self.pairs.setdefault(name, dict(n=0, n_both_infeasible=0, max_abs_diff=0.0, mismatches=0, tol=tol))
        p["n"] += 1
        if math.isinf(x) and math.isinf(y):
            p["n_both_infeasible"] += 1
        if d > tol:
            p["mismatches"] += 1
            if len(self.mismatches) < 20:
                self.mismatches.append(dict(pair=name, values=[x, y], extra=extra,
                                            instance=dump_inst(inst) if inst is not None else None))
        else:
            p["max_abs_diff"] = max(p["max_abs_diff"], d)

    def summary(self):
        return dict(pairs=self.pairs, mismatches=self.mismatches)


def all_H(H):
    return H["H1"] and H["H2"] and H["H3"]


# ---------------------------------------------------------------------------------------------
# (a1) five-way agreement on small random instances
# ---------------------------------------------------------------------------------------------
def sec_agreement_small(scale, seed=101):
    rng = np.random.default_rng(seed)
    n_int = int(1600 * scale); n_real = int(500 * scale); n_big = int(30 * scale)
    ag = Agree()
    n_feas = 0; n_inf = 0; n_h = 0; assignment_checks = 0; assignment_bad = 0
    milp_artifacts = 0
    t0 = time.time()
    for trial in range(n_int + n_real + n_big):
        integer = trial < n_int or trial >= n_int + n_real
        if trial >= n_int + n_real:
            N = int(rng.integers(11, 14))
        else:
            N = int(rng.integers(1, 11))
        K = int(rng.integers(1, 5))
        inst = g.random_instance(rng, N, K, H2=bool(rng.random() < 0.7), H3=bool(rng.random() < 0.7),
                                 integer=integer, natural=bool(rng.random() < 0.4))
        H = g.check_H(inst)
        bf = g.solve_bruteforce(inst)
        pd = g.solve_pareto_dp(inst)
        if bf["status"] == "optimal":
            n_feas += 1
        else:
            n_inf += 1
        ag.add("bruteforce|pareto", bf["cost"], pd["cost"], 0.0, inst)
        for res in (bf, pd):
            if res["y"] is not None:
                ev = g.evaluate(inst, res["y"]); assignment_checks += 1
                assignment_bad += not (ev["feasible"] and ev["cost"] == res["cost"])
        if integer:
            tb = g.solve_table_dp(inst)
            ag.add("bruteforce|table", bf["cost"], tb["cost"], 0.0, inst)
            if tb["y"] is not None:
                ev = g.evaluate(inst, tb["y"]); assignment_checks += 1
                assignment_bad += not (ev["feasible"] and ev["cost"] == tb["cost"])
        ml = solve_milp(inst)
        if ml["y"] is not None and not ml["recheck_feasible"]:
            milp_artifacts += 1
        ag.add("bruteforce|milp" + ("" if integer else "(real data)"), bf["cost"], ml["cost"], 1e-6, inst,
               extra=dict(milp_status=ml["milp_status"]))
        if all_H(H):
            n_h += 1
            th = g.solve_threshold_enum(inst)
            tol = 0.0 if integer else 1e-9 * max(1.0, abs(bf["cost"]) if math.isfinite(bf["cost"]) else 1.0)
            ag.add("bruteforce|threshold(H1-H3)" + ("" if integer else "(real data)"), bf["cost"], th["cost"], tol, inst)
            if th["y"] is not None:
                ev = g.evaluate(inst, th["y"]); assignment_checks += 1
                assignment_bad += not (ev["feasible"] and ev["cost"] == th["cost"] and g.is_monotone(inst, th["y"]))
    out = ag.summary()
    out.update(n_instances=n_int + n_real + n_big, n_integer=n_int + n_big, n_real=n_real,
               N_range=[1, 13], K_range=[1, 4], n_feasible=n_feas, n_infeasible=n_inf,
               n_with_H1_H2_H3=n_h, assignment_checks=assignment_checks, assignment_bad=assignment_bad,
               milp_tolerance_artifacts=milp_artifacts, seconds=time.time() - t0)
    return out


# ---------------------------------------------------------------------------------------------
# (a2) MILP tie-check on the N x K x loop x precision grid
# ---------------------------------------------------------------------------------------------
def random_physical_classes(rng, K):
    out = []
    for _ in range(K):
        s = int(rng.choice([8, 12, 16, 24, 32, 40, 48, 64, 96]))
        out.append(dict(s=s, c=int(rng.integers(1, 13)), d=int(rng.integers(0, 2)),
                        eps2=int(rng.integers(1, 4)), wf=int(rng.integers(0, s + 1)),
                        wb=int(rng.integers(0, s + 1)), wr=int(rng.integers(0, s + 1))))
    return out


def grid_instance(rng, N, K, P, e_active, infeasible=False):
    cp = random_physical_classes(rng, K)
    u0 = int(rng.integers(0, 200)); gr = int(rng.integers(0, 4))
    U_fn = lambda i: u0 + gr * i
    if P:
        L = max(1, int(0.7 * N) // P); pre = (N - L * P) // 2; suf = N - L * P - pre
        inst = g.make_periodic_instance(rng.integers(0, K, pre), rng.integers(0, K, L), P,
                                        rng.integers(0, K, suf), cp, U_fn=U_fn)
    else:
        inst = g.make_class_instance(rng.integers(0, K, N), cp, U=U_fn)
    hi = g.peak_formula(inst, np.full(N, 2)); lo = g.peak_formula(inst, np.zeros(N, dtype=int))
    frac = rng.uniform(-0.3, -0.02) if infeasible else rng.uniform(0.03, 0.9)
    M_max = float(math.floor(lo + frac * (hi - lo)))
    E_max = float(math.floor(rng.uniform(0.05, 0.5) * inst.e.max(axis=1).sum())) if e_active else INF
    return inst.with_budget(M_max=M_max, E_max=E_max)


def sec_milp_grid(scale, seed=202):
    rng = np.random.default_rng(seed)
    seeds = max(1, int(round(2 * scale)))
    ag = Agree()
    rows = []
    t_milp = 0.0; t_dp = 0.0; t_tab = 0.0
    canon_bad = 0; canon_n = 0; n_inf = 0; n_timeout = 0; maxF = 0
    t0 = time.time()
    for N in (32, 48, 64, 80):
        for K in (2, 3, 4, 6):
            for P in (0, 3, 4, 6, 8):
                for e_active in (True, False):
                    cell = dict(N=N, K=K, P=P, e_active=e_active, n=0, max_abs_diff=0.0, mism=0)
                    for sd in range(seeds):
                        inst = grid_instance(rng, N, K, P, e_active, infeasible=(rng.random() < 0.08))
                        t1 = time.perf_counter(); pd = g.solve_pareto_dp(inst); t2 = time.perf_counter()
                        ml = solve_milp(inst, time_limit=30.0); t3 = time.perf_counter()
                        tb = g.solve_table_dp(inst, want_assignment=False); t4 = time.perf_counter()
                        t_dp += t2 - t1; t_milp += t3 - t2; t_tab += t4 - t3
                        maxF = max(maxF, pd["stats"]["max_frontier"])
                        if ml["status"] == "timelimit":
                            n_timeout += 1
                        if pd["status"] == "infeasible":
                            n_inf += 1
                        ag.add("pareto|milp", pd["cost"], ml["cost"], 1e-6, inst, extra=dict(N=N, K=K, P=P, e_active=e_active, milp=ml.get("message")))
                        ag.add("pareto|table", pd["cost"], tb["cost"], 0.0, inst)
                        d = absdiff(pd["cost"], ml["cost"])
                        cell["n"] += 1
                        if d > 1e-6:
                            cell["mism"] += 1
                        else:
                            cell["max_abs_diff"] = max(cell["max_abs_diff"], d)
                        if pd["y"] is not None:
                            yc = g.canonicalize(inst, pd["y"]); ev = g.evaluate(inst, yc)
                            canon_n += 1
                            canon_bad += not (ev["feasible"] and ev["cost"] == pd["cost"])
                    rows.append(cell)
    out = ag.summary()
    out.update(cells=rows, n_instances=sum(r["n"] for r in rows), seeds_per_cell=seeds,
               n_infeasible=n_inf, milp_timeouts=n_timeout, max_pareto_frontier=maxF,
               canonical_form_checks=canon_n, canonical_form_bad=canon_bad,
               seconds_pareto=t_dp, seconds_milp=t_milp, seconds_table=t_tab, seconds=time.time() - t0)
    return out


# ---------------------------------------------------------------------------------------------
# T1: timeline simulator vs formula
# ---------------------------------------------------------------------------------------------
def t1_instance(rng, a_ge_m, integer):
    N = int(rng.integers(1, 41)); K = int(rng.integers(1, 6))
    base = g.random_instance(rng, N, K, H2=bool(rng.integers(2)), H3=bool(rng.integers(2)), integer=integer)
    per_stage = rng.random() < 0.5
    shp = (N, 3) if per_stage else (K, 3)
    draw = (lambda: rng.integers(0, 9, size=shp).astype(float)) if integer else (lambda: rng.random(shp) * 8)
    f = draw(); b = draw()
    if not per_stage:
        f = f[base.cls]; b = b[base.cls]
    if a_ge_m:
        fwd = base.m + f; bwd = base.m + b
    else:
        fwd = f; bwd = b
    return g.make_instance(base.cls, base.m, fwd=fwd, bwd=bwd, t=base.t, e=base.e, U=base.U, M_max=base.M_max)


def sec_T1(scale, seed=303):
    rng = np.random.default_rng(seed)
    n_valid = int(6000 * scale); n_bad = int(2000 * scale)
    ok = 0; float_maxrel = 0.0
    t0 = time.time()
    for trial in range(n_valid):
        integer = trial % 3 != 0
        inst = t1_instance(rng, True, integer)
        y = rng.integers(0, 3, inst.N)
        sim = g.simulate_peak(inst, y, exact=True); frm = g.peak_formula(inst, y, exact=True)
        ok += sim == frm
        if trial % 10 == 0:
            sf = g.simulate_peak(inst, y, exact=False); ff = g.peak_formula(inst, y, exact=False)
            float_maxrel = max(float_maxrel, abs(sf - ff) / max(1.0, abs(ff)))
    # a < m allowed: SPEC formula can fail; corrected formula uses max(a, m)
    fail = 0; corr_ok = 0; under = 0
    for trial in range(n_bad):
        inst = t1_instance(rng, False, trial % 3 != 0)
        y = rng.integers(0, 3, inst.N)
        sim = g.simulate_peak(inst, y, exact=True); frm = g.peak_formula(inst, y, exact=True)
        fail += sim != frm
        under += frm < sim
        inst2 = g.make_instance(inst.cls, inst.m, a=np.maximum(inst.a, inst.m), U=inst.U, M_max=inst.M_max)
        corr_ok += sim == g.peak_formula(inst2, y, exact=True)
    # minimal explicit counterexample for a < m (N = 1, one choice used)
    ce = g.make_instance([0], [[1.0, 1.0, 1.0]], a=[[0.0, 0.0, 0.0]], U=[0.0], M_max=10.0)
    ce_sim = g.simulate_peak(ce, [0]); ce_frm = g.peak_formula(ce, [0], exact=True)
    return dict(trials_a_ge_m=n_valid, pass_a_ge_m=int(ok), fail_a_ge_m=int(n_valid - ok),
                float_mode_max_rel_diff=float_maxrel,
                trials_a_lt_m_allowed=n_bad, spec_formula_fails=int(fail), formula_underestimates=int(under),
                corrected_formula_max_a_m_pass=int(corr_ok),
                counterexample_a_lt_m=dict(N=1, m=1, a=0, U=0, simulated_peak=str(ce_sim), formula=str(ce_frm)),
                N_range=[1, 40], seconds=time.time() - t0)


# ---------------------------------------------------------------------------------------------
# T3: threshold structure
# ---------------------------------------------------------------------------------------------
def rebudget(inst, rng, integer=True, U=None, a=None):
    U = inst.U if U is None else U
    a = inst.a if a is None else a
    m = inst.m
    hi = float(np.max(U + np.concatenate(([0.0], np.cumsum(m.max(axis=1))[:-1])) + a.max(axis=1)))
    lo = float(np.max(U + a.min(axis=1)))
    M_max = lo + rng.uniform(-0.05, 1.05) * (hi - lo)
    if integer:
        M_max = float(math.floor(M_max))
    return g.make_instance(inst.cls, m, a=a, t=inst.t, e=inst.e, E_max=inst.E_max, U=U, M_max=M_max)


def gen_within_class_H2(rng, N, K, integer=True):
    """U non-decreasing along each class, but not globally (H2 fails, H2_within_class holds)."""
    inst = g.random_instance(rng, N, K, H2=True, H3=True, integer=integer)
    U = np.zeros(N)
    for k in range(K):
        pos = np.flatnonzero(inst.cls == k)
        if pos.size:
            U[pos] = rng.integers(0, 12) + np.cumsum(rng.integers(0, 3, size=pos.size))
    return rebudget(inst, rng, integer, U=U.astype(float))


def gen_decreasing_U(rng, N, K, integer=True):
    """H1 and H3 hold; U is non-INCREASING (budgets M_i grow along the chain): H2 fails hard."""
    inst = g.random_instance(rng, N, K, H2=True, H3=True, integer=integer, natural=bool(rng.random() < 0.4))
    U = np.sort(inst.U)[::-1].copy() * float(rng.integers(1, 4))
    return rebudget(inst, rng, integer, U=U)


def gen_per_stage_a(rng, N, K):
    """Class-shared (m, t, e); a_i(y) = a_k(y) + G_k(pos) * w_k(y) with G non-decreasing along the
    class and w non-increasing along increasing m: H1 fails for a, but H3 holds at every stage and
    U_i + a_i(y) is non-decreasing along each class (b_monotone)."""
    inst = g.random_instance(rng, N, K, H2=True, H3=True, integer=True, distinct_m=True)
    a = inst.a.copy()
    for k in range(K):
        pos = np.flatnonzero(inst.cls == k)
        if pos.size:
            G = np.cumsum(rng.integers(0, 3, size=pos.size)).astype(float)
            w = np.sort(rng.integers(0, 4, size=3))[::-1].astype(float)
            a[pos] = a[pos] + G[:, None] * w[None, :]
    return rebudget(inst, rng, True, a=a)


def t3_compare(rng, gen, n, ref, want, tol_real=1e-9, label=""):
    """Run threshold enumeration against a reference solver on instances from gen().
    want(H) filters the hypothesis pattern.  Returns counts and the first few mismatches."""
    n_used = 0; n_feas = 0; mism = 0; thr_better = 0; examples = []
    tries = 0
    while n_used < n and tries < 40 * n:
        tries += 1
        inst, integer = gen()
        H = g.check_H(inst)
        if not want(H):
            continue
        if g.threshold_config_count(inst) > 1_500_000:
            continue
        n_used += 1
        th = g.solve_threshold_enum(inst, strict=False)
        rf = g.solve_bruteforce(inst) if ref == "bf" else g.solve_pareto_dp(inst, want_assignment=False)
        if rf["status"] == "optimal":
            n_feas += 1
        tol = 0.0 if integer else tol_real * max(1.0, abs(rf["cost"]) if math.isfinite(rf["cost"]) else 1.0)
        d = absdiff(th["cost"], rf["cost"])
        if d > tol:
            if th["cost"] < rf["cost"]:
                thr_better += 1          # would be a solver BUG (threshold is a restriction)
            mism += 1
            if len(examples) < 3:
                examples.append(dict(threshold=th["cost"], optimum=rf["cost"], H=H, instance=dump_inst(inst)))
    return dict(label=label, trials=n_used, feasible=n_feas, mismatches=mism,
                threshold_below_optimum_BUG=thr_better, examples=examples)


def tiny_counterexamples():
    """Exhaustive search of tiny single-class chains for T3 counterexamples when one hypothesis is
    dropped.  Monotone = within the class m non-decreasing along the chain (ties: a non-increasing).
    Returns, per case, the counterexample minimising (N, C, sum of all entries)."""
    def solve_all(N, C, m, a, t, e, M, Emax):
        best = INF; best_y = None; mono = INF; mono_y = None
        for y in itertools.product(range(C), repeat=N):
            P = 0; E = 0; T = 0; ok = True
            for i in range(N):
                if P + a[y[i]] > M[i]:
                    ok = False; break
                P += m[y[i]]; E += e[y[i]]; T += t[y[i]]
            if not ok or E > Emax:
                continue
            if T < best:
                best, best_y = T, y
            is_mono = all((m[y[i]] < m[y[i + 1]]) or (m[y[i]] == m[y[i + 1]] and a[y[i]] >= a[y[i + 1]])
                          for i in range(N - 1))
            if is_mono and T < mono:
                mono, mono_y = T, y
        return best, best_y, mono, mono_y

    def H3ok(C, m, a):
        return all(not (m[y] < m[z]) or (a[y] - m[y] >= a[z] - m[z]) for y in range(C) for z in range(C))

    found = {}
    counts = {}

    def consider(case, N, C, m, a, t, e, M, Emax):
        counts[case] = counts.get(case, 0) + 1
        best, by, mono, my = solve_all(N, C, m, a, t, e, M, Emax)
        if mono > best:
            size = sum(m) + sum(a) + sum(M) + (0 if math.isinf(Emax) else Emax)
            key = (N, C, size)
            if case not in found or key < found[case]["key"]:
                found[case] = dict(key=key, N=N, C=C, m=list(m), a=list(a), t=list(t), e=list(e),
                                   M=list(M), E_max=Emax, optimum=best, optimal_y=list(by),
                                   best_monotone=mono, best_monotone_y=None if my is None else list(my))

    # two choices {R, X}, t = (1, 0), no precision budget
    for N in (2, 3):
        for mR in range(0, 3):
            for mX in range(mR + 1, mR + 3):
                for aR in range(mR, mR + 4):
                    for aX in range(mX, mX + 4):
                        m = (mR, mX); a = (aR, aX); t = (1, 0); e = (0, 0)
                        h3 = H3ok(2, m, a)
                        for M in itertools.product(range(0, 8), repeat=N):
                            h2 = all(M[i] >= M[i + 1] for i in range(N - 1))
                            if h2 and not h3:
                                consider("drop_H3/two_choice_RX", N, 2, m, a, t, e, M, INF)
                                if len(set(M)) == 1 and mR == 0:
                                    consider("drop_H3/two_choice_RX/constant_M_and_mR=0", N, 2, m, a, t, e, M, INF)
                                if len(set(M)) == 1:
                                    consider("drop_H3/two_choice_RX/constant_M", N, 2, m, a, t, e, M, INF)
                            if h3 and not h2:
                                consider("drop_H2/two_choice_RX", N, 2, m, a, t, e, M, INF)
    # three choices, natural costs t = (2, 1, 0), e = (0, 1, 0), m_R = 0 (SPEC default)
    for N in (2,):
        for m in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (0, 2, 4)):
            for da in itertools.product(range(0, 4), repeat=3):
                a = tuple(m[j] + da[j] for j in range(3))
                h3 = H3ok(3, m, a)
                for M in itertools.product(range(0, 8), repeat=N):
                    h2 = all(M[i] >= M[i + 1] for i in range(N - 1))
                    for Emax in (INF, 1):
                        if h2 and not h3:
                            consider("drop_H3/three_choice_natural_mR=0", N, 3, m, a, (2, 1, 0), (0, 1, 0), M, Emax)
                        if h3 and not h2:
                            consider("drop_H2/three_choice_natural_mR=0", N, 3, m, a, (2, 1, 0), (0, 1, 0), M, Emax)
    # confirm each reported example with the library solvers
    for case, f in found.items():
        N, C = f["N"], f["C"]
        inst = g.make_instance([0] * N, [f["m"]] * N, a=[f["a"]] * N, t=[f["t"]] * N, e=[f["e"]] * N,
                               M=f["M"], E_max=f["E_max"])
        bf = g.solve_bruteforce(inst); th = g.solve_threshold_enum(inst, strict=False)
        f["confirmed_by_library"] = bool(bf["cost"] == f["optimum"] and th["cost"] == f["best_monotone"])
        f["check_H"] = g.check_H(inst)
        f.pop("key")
    return dict(found=found, instances_searched=counts)


def sec_T3(scale, seed=404):
    rng = np.random.default_rng(seed)
    out = {}
    t0 = time.time()

    def gen_small(**kw):
        def f():
            integer = rng.random() < 0.7
            N = int(rng.integers(2, 11)) if rng.random() < 0.95 else int(rng.integers(11, 14))
            K = int(rng.integers(1, 5))
            return g.random_instance(rng, N, K, integer=integer, natural=bool(rng.random() < 0.4), **kw), integer
        return f

    def gen_mid(**kw):
        def f():
            integer = rng.random() < 0.7
            K = int(rng.integers(1, 4))
            N = int(rng.integers(15, 61)) if K <= 2 else int(rng.integers(15, 37))
            return g.random_instance(rng, N, K, integer=integer, natural=bool(rng.random() < 0.4), **kw), integer
        return f

    out["H1_H2_H3_vs_bruteforce"] = t3_compare(rng, gen_small(H2=True, H3=True), int(2500 * scale), "bf", all_H,
                                              label="H1-H3 hold, N in 2..13, reference = brute force")
    out["H1_H2_H3_vs_pareto"] = t3_compare(rng, gen_mid(H2=True, H3=True), int(1200 * scale), "dp", all_H,
                                          label="H1-H3 hold, N in 15..60, reference = Pareto DP")
    out["drop_H3"] = t3_compare(rng, gen_small(H2=True, H3=False), int(2000 * scale), "bf",
                                lambda H: H["H1"] and H["H2"] and not H["H3"],
                                label="H1, H2 hold, H3 violated; reference = brute force")
    out["drop_H2"] = t3_compare(rng, gen_small(H2=False, H3=True), int(2000 * scale), "bf",
                                lambda H: H["H1"] and H["H3"] and not H["H2"],
                                label="H1, H3 hold, H2 violated; reference = brute force")
    def gen_du():
        N = int(rng.integers(2, 12)); K = int(rng.integers(1, 4))
        return gen_decreasing_U(rng, N, K), True
    out["drop_H2_decreasing_U"] = t3_compare(rng, gen_du, int(1500 * scale), "bf",
                                             lambda H: H["H1"] and H["H3"] and not H["H2"],
                                             label="H1, H3 hold, U non-increasing (budgets grow along the chain); reference = brute force")
    out["weaken_H2_to_H2prime"] = t3_compare(
        rng, gen_small(H2=False, H2prime=True, distinct_m=True), int(1200 * scale), "bf",
        lambda H: H["H1"] and H["H3"] and H["H2prime"] and not H["H2"],
        label="H2 violated, but a non-decreasing in m (H2') and H3 hold; reference = brute force")

    def gen_wc():
        N = int(rng.integers(2, 12)); K = int(rng.integers(2, 5))
        return gen_within_class_H2(rng, N, K), True
    out["weaken_H2_to_within_class"] = t3_compare(
        rng, gen_wc, int(1200 * scale), "bf",
        lambda H: H["H1"] and H["H3"] and H["H2_within_class"] and not H["H2"],
        label="M_i non-increasing only along each class (H2 fails globally); reference = brute force")

    def gen_ps():
        N = int(rng.integers(2, 12)); K = int(rng.integers(1, 4))
        return gen_per_stage_a(rng, N, K), True
    out["weaken_H1_per_stage_a"] = t3_compare(
        rng, gen_ps, int(1200 * scale), "bf",
        lambda H: (not H["H1"]) and H["H1m"] and H["H3"] and H["b_monotone"],
        label="a varies per stage (H1 fails for a); (m,t,e) class-shared, H3 per stage, U+a non-decreasing along each class")

    # exchange lemma (T3-strong): peak(canonicalize(y)) <= peak(y) for EVERY y
    def lemma(n, exact_real=False, **kw):
        viol = 0; cnt = 0; strict = 0
        for _ in range(n):
            N = int(rng.integers(2, 201)) if not exact_real else int(rng.integers(2, 41))
            K = int(rng.integers(1, 6))
            inst = g.random_instance(rng, N, K, integer=not exact_real, **kw)
            y = rng.integers(0, 3, N)
            yc = g.canonicalize(inst, y)
            p0 = g.peak_formula(inst, y, exact=exact_real); p1 = g.peak_formula(inst, yc, exact=exact_real)
            cnt += 1; viol += p1 > p0; strict += p1 < p0
        return dict(trials=cnt, violations=int(viol), strictly_lower_peak=int(strict))
    out["exchange_lemma"] = dict(
        statement="peak(canonicalize(y)) <= peak(y) for every assignment y (N up to 200)",
        H1_H2_H3_integer=lemma(int(20000 * scale), H2=True, H3=True),
        H1_H2_H3_real_exact_rational=lemma(int(2000 * scale), exact_real=True, H2=True, H3=True),
        H2prime_without_H2=lemma(int(5000 * scale), H2=False, H2prime=True, distinct_m=True),
        drop_H3=lemma(int(5000 * scale), H2=True, H3=False),
        drop_H2=lemma(int(5000 * scale), H2=False, H3=True))
    out["minimal_counterexamples"] = tiny_counterexamples()
    out["seconds"] = time.time() - t0
    return out


# ---------------------------------------------------------------------------------------------
# T2(c): frontier size vs count bound
# ---------------------------------------------------------------------------------------------
def dyadic(inst, bits=20):
    """Round all data to multiples of 2^-bits: still 'generic', but all sums are exact in binary64."""
    q = lambda x: np.round(np.asarray(x, dtype=float) * 2.0 ** bits) / 2.0 ** bits
    Emax = inst.E_max if math.isinf(inst.E_max) else float(q(inst.E_max))
    return g.make_instance(inst.cls, q(inst.m), a=q(inst.a), t=q(inst.t), e=q(inst.e), E_max=Emax,
                           U=q(inst.U), M_max=float(q(inst.M_max)))


def sec_T2c(scale, seed=505):
    rng = np.random.default_rng(seed)
    n = int(1500 * scale)
    modes = ("integer", "real", "dyadic")
    st = {k: dict(instances=0, prefix_bound_violations=0, instances_with_violation=0, max_ratio=0.0, argmax=None) for k in modes}
    maxF = 0
    t0 = time.time()
    for trial in range(n):
        N = int(rng.integers(3, 41)); K = int(rng.integers(1, 5))
        mode = modes[trial % 3]
        inst = g.random_instance(rng, N, K, H2=bool(rng.integers(2)), H3=bool(rng.integers(2)), integer=(mode == "integer"),
                                 budget_frac=rng.uniform(0.3, 1.5), e_mode="active" if trial % 4 < 3 else "inactive")
        if mode == "dyadic":
            inst = dyadic(inst)
        pd = g.solve_pareto_dp(inst, want_assignment=False)
        sizes = pd["stats"]["frontier_sizes"]; bound = g.frontier_size_bound(inst)
        q = st[mode]; q["instances"] += 1
        any_v = False
        for i in range(N):
            if sizes[i] == 0:
                break
            r = sizes[i] / bound[i]
            if sizes[i] > bound[i]:
                q["prefix_bound_violations"] += 1; any_v = True
            if r > q["max_ratio"] and (i >= 3 or r > 1):
                q["max_ratio"] = r
                q["argmax"] = dict(N=N, K=K, prefix=i + 1, frontier=int(sizes[i]), bound=int(bound[i]))
        q["instances_with_violation"] += any_v
        maxF = max(maxF, int(sizes.max()))
    # unpruned count of distinct (P, E, cost) triples over all C^N assignments (no feasibility filter)
    def distinct_triples(inst):
        P = np.zeros(1); E = np.zeros(1); T = np.zeros(1)
        for i in range(inst.N):
            P = (P[:, None] + inst.m[i][None, :]).ravel(); E = (E[:, None] + inst.e[i][None, :]).ravel()
            T = (T[:, None] + inst.t[i][None, :]).ravel()
        return int(np.unique(np.stack([P, E, T], axis=1), axis=0).shape[0])
    n2 = int(300 * scale)
    exceed_int = 0; exceed_real = 0; attained_real = 0; worst_real = 0.0
    for trial in range(n2):
        N = int(rng.integers(4, 11)); K = int(rng.integers(1, 4))
        for integer in (True, False):
            inst = g.random_instance(rng, N, K, integer=integer)
            d = distinct_triples(inst); b = g.frontier_size_bound(inst)[-1]
            if integer:
                exceed_int += d > b
            else:
                exceed_real += d > b; attained_real += d == b
                worst_real = max(worst_real, d / b)
    return dict(instances=n, N_range=[3, 40], K_range=[1, 4], integer=st["integer"], real=st["real"], dyadic=st["dyadic"],
                max_frontier=maxF,
                unpruned_distinct_triples=dict(instances_each=n2, N_range=[4, 10],
                                               integer_exceeding_bound=int(exceed_int),
                                               real_binary64_exceeding_bound=int(exceed_real),
                                               real_attaining_bound_exactly=int(attained_real),
                                               real_worst_ratio=worst_real),
                seconds=time.time() - t0)


# ---------------------------------------------------------------------------------------------
# K = 1, two choices: closed form and greedy
# ---------------------------------------------------------------------------------------------
def two_choice_instance(N, mR, aR, tR, mX, aX, M):
    return g.make_instance([0] * N, [[mR, mX]] * N, a=[[aR, aX]] * N, t=[[tR, 0.0]] * N, M=[M] * N)


def sec_closed_form(scale, seed=606):
    rng = np.random.default_rng(seed)
    n_inst = int(400 * scale)
    cats = {}
    greedy = {k: dict(instances=0, optimal_for_all_budgets=0, budgets=0, suboptimal_budgets=0, no_solution_all_R_infeasible=0, worst_ratio=1.0, example=None)
              for k in ("density_late", "density_early", "store_earliest_first", "store_latest_first")}
    monotone_value_fn_viol = 0; budgets_total = 0
    t0 = time.time()
    for trial in range(n_inst):
        big = trial % 8 == 0
        N = int(rng.integers(13, 121)) if big else int(rng.integers(1, 13))
        mR = 0 if rng.random() < 0.5 else int(rng.integers(1, 4))
        mX = mR + int(rng.integers(1, 7))
        aR = mR + int(rng.integers(0, 9)); aX = mX + int(rng.integers(0, 9))
        if trial % 3 != 0 and aR - mR < aX - mX:          # two thirds forced to satisfy H3
            aR = mR + (aX - mX) + int(rng.integers(0, 4))
        tR = int(rng.integers(1, 6))
        h3 = aR - mR >= aX - mX
        cat = "H3" if h3 else ("noH3,mR=0" if mR == 0 else "noH3,mR>0")
        c = cats.setdefault(cat, dict(instances=0, budgets=0, closed_form_equals_optimum=0, closed_form_above_optimum=0,
                                      closed_form_below_optimum_BUG=0, example=None))
        c["instances"] += 1
        top = (N - 1) * mX + max(aX, aR) + 1
        Ms = list(range(0, top + 1)) if top <= 24 else sorted(set(int(v) for v in np.linspace(0, top, 25)))
        prev = INF
        allopt = {k: True for k in greedy}
        for M in Ms:
            inst = two_choice_instance(N, mR, aR, tR, mX, aX, M)
            ref = g.solve_bruteforce(inst) if N <= 12 else g.solve_pareto_dp(inst, want_assignment=False)
            cf = g.closed_form_two_choice(N, mR, aR, tR, mX, aX, 0.0, M)
            c["budgets"] += 1; budgets_total += 1
            if ref["cost"] > prev:
                monotone_value_fn_viol += 1
            prev = ref["cost"]
            if cf["cost"] == ref["cost"]:
                c["closed_form_equals_optimum"] += 1
            elif cf["cost"] > ref["cost"]:
                c["closed_form_above_optimum"] += 1
                if c["example"] is None:
                    c["example"] = dict(N=N, mR=mR, aR=aR, tR=tR, mX=mX, aX=aX, M=M, closed_form=cf["cost"], optimum=ref["cost"])
            else:
                c["closed_form_below_optimum_BUG"] += 1
            if h3 and ref["status"] == "optimal":
                hs = dict(density_late=g.greedy_density(inst, tie="late"), density_early=g.greedy_density(inst, tie="early"),
                          store_earliest_first=g.store_in_order(inst), store_latest_first=g.store_in_order(inst, latest_first=True))
                for k, r in hs.items():
                    greedy[k]["budgets"] += 1
                    if r["cost"] != ref["cost"]:
                        allopt[k] = False
                        if math.isinf(r["cost"]):
                            greedy[k]["no_solution_all_R_infeasible"] += 1
                        else:
                            greedy[k]["suboptimal_budgets"] += 1
                        ratio = (r["cost"] / ref["cost"]) if ref["cost"] > 0 else INF
                        if math.isfinite(ratio) and (greedy[k]["example"] is None or ratio > greedy[k]["worst_ratio"]):
                            greedy[k]["example"] = dict(N=N, mR=mR, aR=aR, tR=tR, mX=mX, aX=aX, M=M, heuristic=r["cost"], optimum=ref["cost"])
                        if math.isfinite(ratio):
                            greedy[k]["worst_ratio"] = max(greedy[k]["worst_ratio"], ratio)
        if h3:
            for k in greedy:
                greedy[k]["instances"] += 1
                greedy[k]["optimal_for_all_budgets"] += allopt[k]
    return dict(instances=n_inst, budgets_total=budgets_total, by_category=cats, greedy_on_H3_instances=greedy,
                value_function_monotonicity_violations=monotone_value_fn_viol,
                formula="x* = clamp(floor((M - a_X - N m_R)/(m_X - m_R)) + 1, 0, N); feasible iff x* = N or (N - x* - 1) m_R + a_R <= M; V(M) = (N - x*) t_R + x* t_X",
                seconds=time.time() - t0)


# ---------------------------------------------------------------------------------------------
# (b) realistic scenario table
# ---------------------------------------------------------------------------------------------
SCEN_CLASSES = [dict(s=96, c=12, d=1.0, eps2=4, wf=64, wb=96, wr=64),   # A: attention-like (large s, large a)
                dict(s=40, c=5, d=0.5, eps2=2, wf=12, wb=12, wr=12),    # M: MLP-like
                dict(s=12, c=1, d=0.25, eps2=1, wf=0, wb=0, wr=0),      # N: norm-like (cheap)
                dict(s=64, c=7, d=0.75, eps2=3, wf=24, wb=40, wr=24)]   # C: conv-like (K = 4 scaling only)
SCEN_NAMES = "AMNC"
LAYER3 = [2, 0, 2, 1]        # norm, attention, norm, MLP
LAYER4 = [2, 0, 3, 1]


def scenario_instance(N):
    pre, L, suf = (4, 12, 8) if N == 48 else (8, 20, 12)
    lay = lambda n: [LAYER3[i % 4] for i in range(n)]
    return g.make_periodic_instance(lay(pre), lay(L), 3, lay(suf), SCEN_CLASSES[:3], U_fn=lambda i: 256 + 2 * i)


def sec_scenarios(scale):
    out = dict(classes=dict(A=SCEN_CLASSES[0], M=SCEN_CLASSES[1], N=SCEN_CLASSES[2]),
               class_arrays={SCEN_NAMES[k]: {kk: v.tolist() for kk, v in g.class_arrays(SCEN_CLASSES[k]).items()} for k in range(3)},
               layer="N A N M (norm, attention, norm, MLP)", U="U_i = 256 + 2 i", tables=[])
    t0 = time.time()
    for N in (48, 80):
        base = scenario_instance(N)
        per = base.meta["periodic"]
        peakX = g.peak_formula(base, np.full(N, 2)); peakR = g.peak_formula(base, np.zeros(N, dtype=int))
        Eall = float(base.e.max(axis=1).sum())
        for regime, E_max in (("precision budget inactive", INF), ("precision budget E_max = 25% of all-Q error", 0.25 * Eall)):
            tab = dict(N=N, K=3, loop=dict(prefix=per["prefix"], block=per["L"], passes=per["P"], suffix=per["suffix"]),
                       regime=regime, E_max=E_max, store_all_peak=peakX, all_R_peak=peakR, H=g.check_H(base), rows=[])
            inst_full = base.with_budget(M_max=peakX, E_max=E_max)
            do_frontier = (N == 48) or math.isinf(E_max)
            if do_frontier:
                t1 = time.perf_counter(); fr = g.frontier(inst_full); t2 = time.perf_counter()
                bps = fr["breakpoints"]
                tab["frontier"] = dict(n_breakpoints=len(bps), min_feasible_budget=bps[0][0] if bps else None,
                                       min_feasible_budget_pct=100.0 * bps[0][0] / peakX if bps else None,
                                       cost_at_min_budget=bps[0][1] if bps else None, seconds=t2 - t1,
                                       max_state_frontier=fr["stats"]["max_frontier"],
                                       breakpoints_first5=bps[:5], breakpoints_last3=bps[-3:],
                                       costs_strictly_decreasing=bool(all(bps[j][1] > bps[j + 1][1] for j in range(len(bps) - 1))))
            for pct in (30, 40, 50, 60, 70, 80, 90, 100):
                M_max = float(math.floor(pct / 100.0 * peakX))
                inst = base.with_budget(M_max=M_max, E_max=E_max)
                t1 = time.perf_counter(); pd = g.solve_pareto_dp(inst); t2 = time.perf_counter()
                row = dict(budget_pct=pct, M_max=M_max, status=pd["status"], optimal_time=pd["cost"],
                           pareto_seconds=t2 - t1, pareto_max_frontier=pd["stats"]["max_frontier"])
                tb = g.solve_table_dp(inst, want_assignment=False) if not _e_frac(inst) else None
                ml = solve_milp(inst)
                row["milp_value"] = ml["cost"]; row["milp_agrees"] = bool(absdiff(ml["cost"], pd["cost"]) <= 1e-6)
                if tb is not None:
                    row["table_agrees"] = bool(tb["cost"] == pd["cost"])
                if do_frontier:
                    row["frontier_agrees"] = bool(g.frontier_value(bps, M_max) == pd["cost"])
                if N == 48:
                    th = g.solve_threshold_enum(inst)
                    row["threshold_agrees"] = bool(th["cost"] == pd["cost"])
                if pd["status"] == "optimal":
                    yc = g.canonicalize(inst, pd["y"]); ev = g.evaluate(inst, yc)
                    row["raw_dp_solution_monotone"] = bool(g.is_monotone(inst, pd["y"]))
                    row["canonical_feasible_same_cost"] = bool(ev["feasible"] and ev["cost"] == pd["cost"])
                    row["pattern"] = g.pattern_string(inst, yc, SCEN_NAMES)
                    row["passes"] = g.pass_strings(inst, yc)
                    row["peak_used"] = g.peak_formula(inst, yc)
                    row["simulated_peak"] = float(g.simulate_peak(inst, yc))
                    for name, r in (("greedy_density", g.greedy_density(inst, tie="late")),
                                    ("store_earliest_first", g.store_in_order(inst)),
                                    ("store_latest_first", g.store_in_order(inst, latest_first=True))):
                        row[name] = r["cost"]
                        row[name + "_gap_pct"] = (100.0 * (r["cost"] - pd["cost"]) / pd["cost"]) if pd["cost"] > 0 else (0.0 if r["cost"] == pd["cost"] else INF)
                tab["rows"].append(row)
            out["tables"].append(tab)
    out["seconds"] = time.time() - t0
    return out


def _e_frac(inst):
    """True if the precision budget is active and non-integer (table DP not applicable)."""
    return g._e_active(inst) and not bool(np.all(inst.e == np.rint(inst.e)))


# ---------------------------------------------------------------------------------------------
# (c) solver cost model / scaling / crossover
# ---------------------------------------------------------------------------------------------
def scaling_instance(N, K, regime):
    layer = LAYER3 if K == 3 else LAYER4
    pre = N // 8; P = 3; L = (N - 2 * pre) // P; suf = N - pre - L * P
    lay = lambda n: [layer[i % 4] for i in range(n)]
    inst = g.make_periodic_instance(lay(pre), lay(L), P, lay(suf), SCEN_CLASSES[:K], U_fn=lambda i: 256 + 2 * i)
    peakX = g.peak_formula(inst, np.full(N, 2))
    E_max = INF if regime == "2D" else float(math.floor(0.25 * inst.e.max(axis=1).sum()))
    return inst.with_budget(M_max=float(math.floor(0.5 * peakX)), E_max=E_max)


def granular_instance(N, variant):
    """2-D regime scaling instance in MB units, or with byte-granular pairwise incommensurate
    sizes (gcd of all persistent sizes = 1 byte), optionally with generic real time costs."""
    if variant.startswith("MB"):
        return scaling_instance(N, 3, "2D")
    MB = 2 ** 20
    odd = [3, 5, 7]
    irr = [math.sqrt(2) / 1.4, math.pi / 3.1, math.e / 2.7]
    cp = []
    for k in range(3):
        p = dict(SCEN_CLASSES[k])
        p.update(s=p["s"] * MB + 2 * odd[k], wf=p["wf"] * MB, wb=p["wb"] * MB, wr=p["wr"] * MB)
        if "generic real" in variant:
            p.update(c=p["c"] * irr[k], d=p["d"] * irr[(k + 1) % 3])
        cp.append(p)
    pre = N // 8; P = 3; L = (N - 2 * pre) // P; suf = N - pre - L * P
    lay = lambda n: [LAYER3[i % 4] for i in range(n)]
    inst = g.make_periodic_instance(lay(pre), lay(L), P, lay(suf), cp, U_fn=lambda i: (256 + 2 * i) * MB)
    peakX = g.peak_formula(inst, np.full(N, 2))
    return inst.with_budget(M_max=float(math.floor(0.5 * peakX)))


def fit_power(xs, ys):
    lx = np.log(np.array(xs, dtype=float)); ly = np.log(np.array(ys, dtype=float))
    p, c = np.polyfit(lx, ly, 1)
    return float(math.exp(c)), float(p)


def sec_cost_model(scale):
    out = dict(rows=[], notes=[])
    t0 = time.time()
    NS = [32, 80, 1024, 2048, 4096, 8192, 16384, 32768]
    AUX = {"2D": [256, 512], "3D": [120, 160, 240, 320]}  # extra sizes used only to fit growth laws
    limit = 6.0 * min(1.0, max(scale, 0.15))
    tau = {}
    for K in (3, 4):
        for regime in ("2D", "3D"):
            meas = {}
            sizes = sorted(set(NS + AUX[regime]))
            par_pts = []; tau_par = None; tau_tab = None
            for N in sizes:
                inst = scaling_instance(N, K, regime)
                pc = g.predict_costs(inst)
                row = dict(N=N, K=K, regime=regime, aux=N not in NS, M_max=inst.M_max, E_max=inst.E_max,
                           threshold_configs=g.threshold_config_count(inst),
                           count_bound=g.frontier_size_bound(inst)[-1],
                           table_W=pc["table"]["W"], table_EW=pc["table"]["EW"], table_cells=pc["table"]["W"] * pc["table"]["EW"],
                           table_gcd_P=pc["table"]["gcd_P"], table_gcd_E=pc["table"]["gcd_E"],
                           table_ops_model=pc["table"]["ops"], table_bytes_value_only=2 * 8 * pc["table"]["W"] * pc["table"]["EW"],
                           table_bytes_with_backpointers=(2 * 8 + N) * pc["table"]["W"] * pc["table"]["EW"])
                # ---- Pareto DP: run if the extrapolated time is within the limit
                if len(par_pts) >= 2:
                    c0, p0 = fit_power([q[0] for q in par_pts], [q[1] for q in par_pts])
                    pred_sumF = c0 * N ** p0
                    pred_par_s = tau_par * 3 * pred_sumF * (1.0 + 0.1 * math.log2(max(2.0, pred_sumF / par_pts[-1][1])))
                else:
                    pred_sumF = None; pred_par_s = 0.0
                if pred_par_s <= limit:
                    t1 = time.perf_counter(); pd = g.solve_pareto_dp(inst, want_assignment=False, time_budget=3 * limit)
                    dt = time.perf_counter() - t1
                    if pd["status"] != "aborted":
                        st = pd["stats"]
                        row.update(pareto_measured=True, pareto_seconds=dt, pareto_cost=pd["cost"],
                                   pareto_sum_frontier=st["sum_frontier"], pareto_max_frontier=st["max_frontier"],
                                   pareto_candidates=st["n_candidates"], pareto_bytes_value_only=st["peak_bytes"],
                                   pareto_bytes_with_backpointers=st["peak_bytes"] + 5 * st["sum_frontier"])
                        if N >= 80:
                            par_pts.append((N, st["sum_frontier"], st["max_frontier"]))
                            tau_par = dt / st["n_candidates"]
                    else:
                        row.update(pareto_measured=False, pareto_aborted_after=dt)
                if not row.get("pareto_measured"):
                    row["pareto_measured"] = False
                # ---- table DP
                pred_tab_s = (tau_tab or 2e-9) * pc["table"]["ops"]
                if pred_tab_s <= limit and row["table_bytes_value_only"] < 2e9:
                    t1 = time.perf_counter(); tb = g.solve_table_dp(inst, want_assignment=False)
                    dt = time.perf_counter() - t1
                    row.update(table_measured=True, table_seconds=dt, table_cost=tb["cost"],
                               table_cell_updates=tb["stats"]["cell_updates"])
                    if N >= 80:
                        tau_tab = dt / tb["stats"]["cell_updates"]
                else:
                    row["table_measured"] = False
                # ---- threshold enumeration
                thr_pred = 2.5e-9 * row["threshold_configs"] * N * 0.5
                if thr_pred <= (limit + 1.0 if regime == "2D" else 1.0):
                    t1 = time.perf_counter(); th = g.solve_threshold_enum(inst)
                    dt = time.perf_counter() - t1
                    row.update(threshold_measured=True, threshold_seconds=dt, threshold_cost=th["cost"],
                               threshold_steps=th["stats"]["n_steps"], threshold_bytes=th["stats"]["peak_bytes"])
                else:
                    row["threshold_measured"] = False
                meas[N] = row
                print(f"   cost-model K={K} {regime} N={N}: pareto={row.get('pareto_seconds')} table={row.get('table_seconds')} thr={row.get('threshold_seconds')}", flush=True)
            # ---- fill in modelled numbers
            cS, pS = fit_power([q[0] for q in par_pts], [q[1] for q in par_pts])
            cF, pF = fit_power([q[0] for q in par_pts], [q[2] for q in par_pts])
            thr_rows = [r for r in meas.values() if r.get("threshold_measured")]
            tau_thr = max(r["threshold_seconds"] / r["threshold_steps"] for r in thr_rows) if thr_rows else 2.5e-9
            frac_steps = max(r["threshold_steps"] / (r["threshold_configs"] * r["N"]) for r in thr_rows) if thr_rows else 1.0
            ncols = 2 if regime == "2D" else 3
            for N, row in meas.items():
                if not row["pareto_measured"]:
                    sumF = cS * N ** pS; maxF = cF * N ** pF
                    row.update(pareto_sum_frontier=sumF, pareto_max_frontier=maxF, pareto_candidates=3 * sumF,
                               pareto_seconds=tau_par * 3 * sumF,
                               pareto_bytes_value_only=3 * maxF * (8 * ncols + 13),
                               pareto_bytes_with_backpointers=3 * maxF * (8 * ncols + 13) + 5 * sumF)
                if not row["table_measured"]:
                    row.update(table_seconds=tau_tab * row["table_ops_model"], table_cell_updates=row["table_ops_model"])
                if not row["threshold_measured"]:
                    row.update(threshold_seconds=tau_thr * frac_steps * row["threshold_configs"] * N,
                               threshold_steps=frac_steps * row["threshold_configs"] * N, threshold_bytes=8 * (15 * N + 3 * row["threshold_configs"] ** (1.0 / K) * K))
                cands = dict(pareto=row["pareto_seconds"], table=row["table_seconds"], threshold=row["threshold_seconds"])
                row["fastest"] = min(cands, key=cands.get)
                if row.get("pareto_measured") and row.get("table_measured"):
                    row["values_agree"] = bool(row["pareto_cost"] == row["table_cost"] and
                                               (not row.get("threshold_measured") or row["threshold_cost"] == row["pareto_cost"]))
                out["rows"].append(row)
            tau[f"K{K}_{regime}"] = dict(pareto_s_per_candidate=tau_par, table_s_per_cell_update=tau_tab,
                                         threshold_s_per_step=tau_thr, threshold_fraction_of_N_walked=frac_steps,
                                         pareto_sum_frontier_fit=dict(c=cS, p=pS), pareto_max_frontier_fit=dict(c=cF, p=pF),
                                         fit_points=[q[0] for q in par_pts])
    out["tau"] = tau
    # ---- granularity: where the Pareto DP beats the table DP (fine-grained / real-valued data)
    gran = []
    tau_tab2 = tau["K3_2D"]["table_s_per_cell_update"]
    for N in (80, 320, 1024):
        for variant in ("MB units (commensurate sizes), dyadic costs", "byte-granular sizes (gcd 1), dyadic costs",
                        "byte-granular sizes (gcd 1), generic real costs"):
            inst = granular_instance(N, variant)
            pc = g.predict_costs(inst)
            t1 = time.perf_counter(); pd = g.solve_pareto_dp(inst, want_assignment=False, time_budget=limit)
            dt = time.perf_counter() - t1
            row = dict(N=N, variant=variant, table_W=pc["table"]["W"], table_gcd_P=pc["table"]["gcd_P"],
                       table_seconds_model=tau_tab2 * pc["table"]["ops"], table_bytes=16 * pc["table"]["W"],
                       pareto_status=pd["status"], pareto_seconds=dt, pareto_max_frontier=pd["stats"]["max_frontier"],
                       pareto_sum_frontier=pd["stats"]["sum_frontier"], count_bound=g.frontier_size_bound(inst)[-1])
            if row["table_seconds_model"] <= 1.0:
                t1 = time.perf_counter(); tb = g.solve_table_dp(inst, want_assignment=False)
                row["table_seconds_measured"] = time.perf_counter() - t1
                row["values_agree"] = bool(pd["status"] == "aborted" or tb["cost"] == pd["cost"])
            gran.append(row)
    out["granularity"] = gran
    # ---- small-N guard: where is brute force the fastest exact solver?
    rng = np.random.default_rng(707)
    guard = []
    reps = max(3, int(12 * scale))
    for N in range(2, 12):
        ts = dict(bruteforce=[], pareto=[], table=[], threshold=[])
        for r in range(reps):
            K = 3
            inst = g.random_instance(rng, N, K, H2=True, H3=True, integer=True, natural=True, budget_frac=0.6)
            for name, fn in (("bruteforce", lambda: g.solve_bruteforce(inst)), ("pareto", lambda: g.solve_pareto_dp(inst)),
                             ("table", lambda: g.solve_table_dp(inst)), ("threshold", lambda: g.solve_threshold_enum(inst))):
                best = INF
                for _ in range(3):
                    t1 = time.perf_counter(); fn(); best = min(best, time.perf_counter() - t1)
                ts[name].append(best)
        med = {k: float(np.median(v)) for k, v in ts.items()}
        guard.append(dict(N=N, median_seconds=med, fastest=min(med, key=med.get),
                          bruteforce_not_slower_than_pareto=bool(med["bruteforce"] <= med["pareto"])))
    out["small_N_guard"] = guard
    # ---- auto selection sanity: solve(auto) returns the optimum
    bad = 0; chosen = {}
    na = int(300 * scale)
    for trial in range(na):
        N = int(rng.integers(2, 60)); K = int(rng.integers(1, 5))
        inst = g.random_instance(rng, N, K, H2=bool(rng.integers(2)), H3=bool(rng.integers(2)), integer=bool(rng.integers(2)))
        ra = g.solve(inst, "auto", want_assignment=False); rp = g.solve_pareto_dp(inst, want_assignment=False)
        chosen[ra["method"]] = chosen.get(ra["method"], 0) + 1
        tol = 1e-9 * max(1.0, abs(rp["cost"])) if math.isfinite(rp["cost"]) else 0.0
        bad += absdiff(ra["cost"], rp["cost"]) > tol
    out["auto_selection"] = dict(trials=na, wrong_values=int(bad), chosen=chosen)
    out["seconds"] = time.time() - t0
    return out


def sec_threshold_niche(scale, seed=808):
    """Measured niche of the threshold enumeration: K in {1, 2}, H1-H3, integer and real data."""
    rng = np.random.default_rng(seed)
    rows = []
    reps = max(2, int(5 * scale))
    t0 = time.time()
    for K in (1, 2):
        for N in (8, 16, 32, 64, 128):
            for integer in (True, False):
                if g.math.comb(N // K + 2, 2) ** K * N > 3e8:
                    continue
                ts = dict(threshold=[], pareto=[], table=[])
                agree = True
                for r in range(reps):
                    inst = g.random_instance(rng, N, K, H2=True, H3=True, integer=integer, natural=True, budget_frac=0.6)
                    res = {}
                    for name, fn in (("threshold", lambda: g.solve_threshold_enum(inst)),
                                     ("pareto", lambda: g.solve_pareto_dp(inst)),
                                     ("table", (lambda: g.solve_table_dp(inst)) if integer else None)):
                        if fn is None:
                            continue
                        best = INF
                        for _ in range(3):
                            t1 = time.perf_counter(); res[name] = fn(); best = min(best, time.perf_counter() - t1)
                        ts[name].append(best)
                    ref = res["pareto"]["cost"]
                    tol = 0.0 if integer else 1e-9 * max(1.0, abs(ref) if math.isfinite(ref) else 1.0)
                    agree = agree and all(absdiff(v["cost"], ref) <= tol for v in res.values())
                med = {k: float(np.median(v)) for k, v in ts.items() if v}
                rows.append(dict(K=K, N=N, data="integer" if integer else "real", median_seconds=med,
                                 fastest=min(med, key=med.get), values_agree=bool(agree)))
    return dict(rows=rows, seconds=time.time() - t0)


# ---------------------------------------------------------------------------------------------
# RESULTS.md
# ---------------------------------------------------------------------------------------------
def fmt(x, nd=3):
    if x is None:
        return "-"
    if isinstance(x, str):
        return x
    if isinstance(x, bool):
        return "yes" if x else "NO"
    if isinstance(x, int):
        return f"{x:,}" if abs(x) < 10 ** 15 else f"{x:.3e}"
    if math.isinf(x):
        return "inf"
    if x == 0:
        return "0"
    if abs(x) >= 1e7 or abs(x) < 1e-3:
        return f"{x:.2e}"
    if float(x).is_integer():
        return f"{int(x):,}"
    return f"{x:.{nd}g}" if abs(x) < 100 else f"{x:,.1f}"


def secs(x, measured):
    if x is None:
        return "-"
    s = f"{x:.3g} s" if x < 1000 else (f"{x / 3600:.3g} h" if x < 3.6e6 else f"{x / 3.15e7:.3g} y")
    return s if measured else f"*{s}*"


def write_md(R, path):
    L = []
    A = L.append
    A("# G1 -- chain / periodic rematerialization as PC-MCK: solver cross-validation and benchmarks")
    A("")
    A(f"Generated by `benchmarks/g1_remat/run_bench.py` (scale = {R['meta']['scale']}, total {R['meta']['seconds']:.0f} s wall on a shared "
      f"2-core box, numba {'on' if R['meta']['numba'] else 'OFF'}).  Modules: `verify/g1_remat_ref.py`, `verify/g1_remat_milp.py`.  "
      "All numbers below are read from `results.json`.")
    A("")
    A("Status vocabulary: **measured** = executed here; *italic* = from the cost model (not executed).")
    A("")
    # ---------------- (a)
    if "agreement_small" in R:
        S = R["agreement_small"]
        A("## (a) Agreement of the exact solvers")
        A("")
        A(f"### (a1) Small random instances: {S['n_instances']:,} instances, N in 1..13, K in 1..4 "
          f"({S['n_integer']:,} integer-valued, {S['n_real']:,} generic binary64 reals; {S['n_feasible']:,} feasible, {S['n_infeasible']:,} infeasible; "
          f"{S['n_with_H1_H2_H3']:,} satisfy H1-H3)")
        A("")
        A("| pair | instances | both infeasible | tolerance | max abs diff (within tol) | mismatches |")
        A("|---|---:|---:|---:|---:|---:|")
        for k, p in S["pairs"].items():
            A(f"| {k} | {p['n']:,} | {p['n_both_infeasible']:,} | {p['tol']:g} | {p['max_abs_diff']:.3g} | {p['mismatches']} |")
        A("")
        A(f"Returned assignments re-evaluated left-to-right (feasible, same cost; threshold solutions also monotone): "
          f"{S['assignment_checks']:,} checks, {S['assignment_bad']} bad.  MILP solutions failing the exact re-check (tolerance artifacts): {S['milp_tolerance_artifacts']}.")
        A("")
        if S["mismatches"]:
            A("Mismatches (full instances in results.json):")
            for mm in S["mismatches"]:
                A(f"* {mm['pair']}: values {mm['values']}")
            A("")
    if "milp_grid" in R:
        S = R["milp_grid"]
        A(f"### (a2) MILP (HiGHS via scipy.optimize.milp) vs Pareto DP on the N x K x loop x precision grid: {S['n_instances']} instances")
        A("")
        A(f"N in {{32, 48, 64, 80}}, K in {{2, 3, 4, 6}}, loop in {{none, P = 3, 4, 6, 8}}, precision budget active / inactive, "
          f"{S['seeds_per_cell']} random instance(s) per cell (random integer physical class parameters, random budget; "
          f"{S['n_infeasible']} deliberately infeasible).")
        A("")
        A("| pair | instances | both infeasible | tolerance | max abs diff | mismatches |")
        A("|---|---:|---:|---:|---:|---:|")
        for k, p in S["pairs"].items():
            A(f"| {k} | {p['n']} | {p['n_both_infeasible']} | {p['tol']:g} | {p['max_abs_diff']:.3g} | {p['mismatches']} |")
        A("")
        A("Mismatches per N x K (summed over loop multiplicities and precision modes; instances / mismatches):")
        A("")
        A("| N \\ K | 2 | 3 | 4 | 6 |")
        A("|---|---|---|---|---|")
        for N in (32, 48, 64, 80):
            cells = []
            for K in (2, 3, 4, 6):
                rr = [r for r in S["cells"] if r["N"] == N and r["K"] == K]
                cells.append(f"{sum(r['n'] for r in rr)} / {sum(r['mism'] for r in rr)}")
            A(f"| {N} | " + " | ".join(cells) + " |")
        A("")
        byP = {P: [r for r in S["cells"] if r["P"] == P] for P in (0, 3, 4, 6, 8)}
        A("By loop multiplicity (instances / mismatches): " + ", ".join(f"{'chain' if P == 0 else f'P={P}'}: {sum(r['n'] for r in rr)} / {sum(r['mism'] for r in rr)}" for P, rr in byP.items())
          + ".  By precision budget: " + ", ".join(f"{'active' if ea else 'inactive'}: {sum(r['n'] for r in S['cells'] if r['e_active'] == ea)} / {sum(r['mism'] for r in S['cells'] if r['e_active'] == ea)}" for ea in (True, False)) + ".")
        A("")
        A(f"MILP time limits hit: {S['milp_timeouts']}.  Total solver time: Pareto DP {S['seconds_pareto']:.2f} s, table DP {S['seconds_table']:.2f} s, MILP {S['seconds_milp']:.2f} s "
          f"(largest Pareto frontier {S['max_pareto_frontier']:,}).  T3 normal form: canonicalize(DP optimum) feasible with identical cost in "
          f"{S['canonical_form_checks'] - S['canonical_form_bad']} / {S['canonical_form_checks']} feasible instances.")
        A("")
    # ---------------- T1
    if "T1" in R:
        S = R["T1"]
        A("## T1 -- timeline lemma (event simulator vs formula)")
        A("")
        A(f"* Instances with fwd >= m and bwd >= m (hence a >= m), random U (monotone or not), N in 1..40, exact rational arithmetic: "
          f"**{S['pass_a_ge_m']:,} / {S['trials_a_ge_m']:,} pass**, {S['fail_a_ge_m']} fail.  binary64 mode: max relative difference {S['float_mode_max_rel_diff']:.2e}.")
        A(f"* a < m allowed (the SPEC says a >= m is NOT assumed): the SPEC formula **fails in {S['spec_formula_fails']:,} / {S['trials_a_lt_m_allowed']:,}** trials "
          f"(always an under-estimate: {S['formula_underestimates']:,}); the corrected formula max_i [U_i + P_(i-1) + max(a_i, m_i)] passes {S['corrected_formula_max_a_m_pass']:,} / {S['trials_a_lt_m_allowed']:,}.")
        ce = S["counterexample_a_lt_m"]
        A(f"* Minimal counterexample: N = 1, m = {ce['m']}, a = {ce['a']}, U = {ce['U']}: simulated peak {ce['simulated_peak']} (the kept block is alive between forward and backward), formula {ce['formula']}.")
        A("")
    # ---------------- T3
    if "T3" in R:
        S = R["T3"]
        A("## T3 -- monotone threshold structure")
        A("")
        A("Threshold enumeration optimum vs true optimum (a mismatch means the best monotone configuration is strictly worse than the optimum; "
          "'BUG' would be threshold < optimum and never happened).")
        A("")
        A("| experiment | trials | feasible | mismatches | BUG |")
        A("|---|---:|---:|---:|---:|")
        for key in ("H1_H2_H3_vs_bruteforce", "H1_H2_H3_vs_pareto", "drop_H3", "drop_H2", "drop_H2_decreasing_U", "weaken_H2_to_H2prime",
                    "weaken_H2_to_within_class", "weaken_H1_per_stage_a"):
            r = S[key]
            A(f"| {r['label']} | {r['trials']:,} | {r['feasible']:,} | {r['mismatches']:,} | {r['threshold_below_optimum_BUG']} |")
        A("")
        E = S["exchange_lemma"]
        A(f"Exchange lemma (stronger than T3): {E['statement']}.")
        A("")
        A("| hypothesis pattern | trials | violations | strictly lower peak |")
        A("|---|---:|---:|---:|")
        for key, lab in (("H1_H2_H3_integer", "H1-H3, integer data"), ("H1_H2_H3_real_exact_rational", "H1-H3, real data, exact rationals"),
                         ("H2prime_without_H2", "H1, H3, H2' (a non-decreasing in m), arbitrary U"),
                         ("drop_H3", "H3 dropped"), ("drop_H2", "H2 dropped")):
            r = E[key]
            A(f"| {lab} | {r['trials']:,} | {r['violations']:,} | {r['strictly_lower_peak']:,} |")
        A("")
        A("Smallest counterexamples (exhaustive search over tiny single-class chains; minimal by (N, #choices, sum of entries); each confirmed with `solve_bruteforce` and `solve_threshold_enum`):")
        A("")
        MC = S["minimal_counterexamples"]
        for case, f in MC["found"].items():
            nm = "RX" if f["C"] == 2 else "RQX"
            A(f"* **{case}** ({MC['instances_searched'].get(case, 0):,} instances searched): N = {f['N']}, K = 1, choices {nm}: m = {f['m']}, a = {f['a']}, t = {f['t']}, e = {f['e']}, "
              f"M = {f['M']}, E_max = {fmt(f['E_max'])}.  Optimum {fmt(f['optimum'])} at y = {''.join(nm[v] for v in f['optimal_y'])}; best monotone "
              f"{fmt(f['best_monotone'])}" + (f" at y = {''.join(nm[v] for v in f['best_monotone_y'])}" if f["best_monotone_y"] else " (no monotone configuration is feasible)")
              + f".  Confirmed: {fmt(f['confirmed_by_library'])}.")
        for case, n in MC["instances_searched"].items():
            if case not in MC["found"]:
                A(f"* **{case}**: no counterexample among {n:,} instances searched.")
        A("")
    # ---------------- T2c
    if "T2c" in R:
        S = R["T2c"]
        A("## T2(c) -- Pareto frontier size vs prod_k C(n_k + 2, 2)")
        A("")
        A(f"Pruned Pareto frontier of `solve_pareto_dp` at every prefix i vs prod_k C(n_k(i)+2, 2), {S['instances']:,} H1 instances (N in 3..40, K in 1..4, loose and tight budgets; "
          f"largest frontier seen {S['max_frontier']:,}):")
        A("")
        A("| data | instances | instances with a violated prefix | violated prefixes | max frontier/bound | where |")
        A("|---|---:|---:|---:|---:|---|")
        for key, lab in (("integer", "integer-valued (sums exact)"), ("dyadic", "generic reals rounded to multiples of 2^-20 (sums exact)"),
                         ("real", "generic binary64 reals (sums rounded)")):
            q = S[key]
            A(f"| {lab} | {q['instances']} | {q['instances_with_violation']} | {q['prefix_bound_violations']} | {q['max_ratio']:.3f} (prefixes >= 4) | {q['argmax']} |")
        A("")
        U_ = S["unpruned_distinct_triples"]
        A(f"* Unpruned count of distinct (P, E, cost) triples over all 3^N assignments, N in 4..10, {U_['instances_each']} instances each: integer data exceeding the bound: "
          f"{U_['integer_exceeding_bound']}; **binary64 real data exceeding the bound: {U_['real_binary64_exceeding_bound']}** (worst ratio {U_['real_worst_ratio']:.2f}; "
          f"bound attained exactly in {U_['real_attaining_bound_exactly']}).  The excess is a floating-point artifact: the same count vector summed in a different order "
          "gives different floats.  T2(c) is a statement about exact arithmetic (or about states keyed by integer counts).")
        A("")
    # ---------------- closed form
    if "closed_form" in R:
        S = R["closed_form"]
        A("## Homogeneous chain, K = 1, two choices {R, X}: closed form and greedy")
        A("")
        A(f"`{S['formula']}` (constant budget M, m_X > m_R >= 0).")
        A("")
        A("| category | instances | budgets | closed form = optimum | closed form > optimum | BUG (<) |")
        A("|---|---:|---:|---:|---:|---:|")
        for k, c in S["by_category"].items():
            A(f"| {k} | {c['instances']} | {c['budgets']:,} | {c['closed_form_equals_optimum']:,} | {c['closed_form_above_optimum']:,} | {c['closed_form_below_optimum_BUG']} |")
        A("")
        for k, c in S["by_category"].items():
            if c["example"]:
                A(f"* example ({k}): {c['example']}")
        A("")
        A(f"Optimal cost non-increasing in M (checked across all {S['budgets_total']:,} consecutive budgets): violations = {S['value_function_monotonicity_violations']}.")
        A("")
        A("Heuristics on the H3 instances (all stages have identical density, so 'greedy by density' is purely its tie-breaking rule):")
        A("")
        A("| heuristic | instances | optimal for ALL budgets | feasible budgets | suboptimal | no solution (all-R start infeasible, needs m_R > 0) | worst cost ratio |")
        A("|---|---:|---:|---:|---:|---:|---:|")
        for k, c in S["greedy_on_H3_instances"].items():
            A(f"| {k} | {c['instances']} | {c['optimal_for_all_budgets']} | {c['budgets']:,} | {c['suboptimal_budgets']:,} | {c['no_solution_all_R_infeasible']:,} | {c['worst_ratio']:.3g} |")
        A("")
        for k, c in S["greedy_on_H3_instances"].items():
            if c["example"]:
                A(f"* worst suboptimal example ({k}): {c['example']}")
        A("")
    # ---------------- scenarios
    if "scenarios" in R:
        S = R["scenarios"]
        A("## (b) Realistic scenarios: K = 3 classes, 3-pass recurrent middle block")
        A("")
        A("Layer = " + S["layer"] + "; " + S["U"] + " (decision-independent bytes grow along the chain, so H2 holds).  Class parameters (default physical model of `class_arrays`):")
        A("")
        A("| class | s | c | d | eps^2 | wf | wb | wr | m (R,Q,X) | a (R,Q,X) | a - m |")
        A("|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|")
        for nm, lab in (("A", "A attention-like"), ("M", "M MLP-like"), ("N", "N norm-like")):
            p = S["classes"][nm]; ca = S["class_arrays"][nm]
            A(f"| {lab} | {p['s']} | {p['c']} | {p['d']} | {p['eps2']} | {p['wf']} | {p['wb']} | {p['wr']} | {tuple(int(v) for v in ca['m'])} | {tuple(int(v) for v in ca['a'])} | "
              f"{tuple(int(x - y) for x, y in zip(ca['a'], ca['m']))} |")
        A("")
        for tab in S["tables"]:
            lp = tab["loop"]
            A(f"### N = {tab['N']}: prefix {lp['prefix']} | block {lp['block']} x {lp['passes']} passes | suffix {lp['suffix']} -- {tab['regime']}")
            A("")
            A(f"Store-everything (all X) peak = {fmt(tab['store_all_peak'])}, all-R peak = {fmt(tab['all_R_peak'])} "
              f"({100 * tab['all_R_peak'] / tab['store_all_peak']:.1f}%).  H1/H2/H3 = {tab['H']['H1']}/{tab['H']['H2']}/{tab['H']['H3']}.")
            if "frontier" in tab:
                f = tab["frontier"]
                A(f"One-pass value function (`frontier`): {f['n_breakpoints']} breakpoints, minimum feasible budget {fmt(f['min_feasible_budget'])} "
                  f"({f['min_feasible_budget_pct']:.1f}% of store-all) with cost {fmt(f['cost_at_min_budget'])}, costs strictly decreasing: {fmt(f['costs_strictly_decreasing'])}, "
                  f"{f['seconds']:.2f} s.")
            A("")
            A("| budget | M_max | optimal recompute time | optimal pattern (T3 normal form, per class in chain order) | greedy-by-density | store-earliest-first | store-latest-first | cross-checks |")
            A("|---:|---:|---:|---|---:|---:|---:|---|")
            for r in tab["rows"]:
                if r["status"] != "optimal":
                    chk = "MILP " + ("ok" if r["milp_agrees"] else "MISMATCH")
                    A(f"| {r['budget_pct']}% | {fmt(r['M_max'])} | infeasible | - | - | - | - | {chk} |")
                    continue
                chk = []
                for key, lab in (("milp_agrees", "MILP"), ("table_agrees", "table"), ("frontier_agrees", "frontier"),
                                 ("threshold_agrees", "threshold"), ("canonical_feasible_same_cost", "canon")):
                    if key in r:
                        chk.append(lab + (" ok" if r[key] else " MISMATCH"))
                def gap(name):
                    v = r[name]
                    if math.isinf(v):
                        return "fails"
                    gp = r[name + "_gap_pct"]
                    return f"{fmt(v)} (+{gp:.1f}%)" if gp > 0 else f"{fmt(v)} (opt)"
                A(f"| {r['budget_pct']}% | {fmt(r['M_max'])} | {fmt(r['optimal_time'])} | `{r['pattern']}` | {gap('greedy_density')} | {gap('store_earliest_first')} | {gap('store_latest_first')} | {', '.join(chk)} |")
            A("")
            ex = [r for r in tab["rows"] if r["status"] == "optimal" and r["budget_pct"] in (40, 60)]
            for r in ex:
                A(f"Budget {r['budget_pct']}%, choices by segment (prefix | pass 1 | pass 2 | pass 3 | suffix): `{' | '.join(r['passes'])}`")
            nraw = sum(1 for r in tab["rows"] if r["status"] == "optimal" and r["raw_dp_solution_monotone"])
            nopt = sum(1 for r in tab["rows"] if r["status"] == "optimal")
            A("")
            A(f"The raw DP optimum was already monotone in {nraw} / {nopt} rows; its canonicalisation was feasible with the same cost in "
              f"{sum(1 for r in tab['rows'] if r['status'] == 'optimal' and r['canonical_feasible_same_cost'])} / {nopt} rows.")
            A("")
    # ---------------- cost model
    if "cost_model" in R:
        S = R["cost_model"]
        A("## (c) Solver cost model, scaling and crossover")
        A("")
        A("Instance family: the scenario layer pattern (K = 3: N A N M; K = 4: N A C M), prefix N/8 | 3 passes | suffix, U_i = 256 + 2i, M_max = 50% of the store-all peak. "
          "Regime **2D** = precision budget inactive (state (P, cost)); regime **3D** = E_max = 25% of the all-Q error (state (P, E, cost)). "
          "All solver runs are value-only (no back-pointers); byte columns give the workspace without / with back-pointers. "
          "Entries in *italics* are modelled (not executed): table DP ops are exact a-priori counts times the measured seconds per cell update; "
          "Pareto frontier sizes are power-law extrapolations of the measured sizes; threshold enumeration = configs x N x measured fraction walked x measured seconds per step.")
        A("")
        for K in (3, 4):
            for regime in ("2D", "3D"):
                rows = [r for r in S["rows"] if r["K"] == K and r["regime"] == regime and not r["aux"]]
                tk = S["tau"][f"K{K}_{regime}"]
                A(f"### K = {K}, regime {regime}")
                A("")
                A("| N | Pareto: sum of frontier sizes | max frontier | T2(c) bound | time | bytes (value / +backptr) | table: W x EW | cell updates | time | bytes (value / +backptr) | threshold: configs | time | fastest |")
                A("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
                for r in rows:
                    pm = r["pareto_measured"]; tm = r["table_measured"]; hm = r["threshold_measured"]
                    it = lambda s, m: s if m else f"*{s}*"
                    A(f"| {r['N']:,} | {it(fmt(r['pareto_sum_frontier']), pm)} | {it(fmt(r['pareto_max_frontier']), pm)} | {fmt(float(r['count_bound']))} | {secs(r['pareto_seconds'], pm)} | "
                      f"{it(fmt(float(r['pareto_bytes_value_only'])) + ' / ' + fmt(float(r['pareto_bytes_with_backpointers'])), pm)} | "
                      f"{r['table_W']:,} x {r['table_EW']:,} | {it(fmt(float(r['table_cell_updates'])), tm)} | {secs(r['table_seconds'], tm)} | "
                      f"{fmt(float(r['table_bytes_value_only']))} / {fmt(float(r['table_bytes_with_backpointers']))} | {fmt(float(r['threshold_configs']))} | {secs(r['threshold_seconds'], hm)} | {r['fastest']} |")
                A("")
                A(f"Fits / constants: Pareto sum-frontier ~ {tk['pareto_sum_frontier_fit']['c']:.3g} N^{tk['pareto_sum_frontier_fit']['p']:.2f}, max frontier ~ "
                  f"{tk['pareto_max_frontier_fit']['c']:.3g} N^{tk['pareto_max_frontier_fit']['p']:.2f} (fit on measured N = {tk['fit_points']}); "
                  f"{tk['pareto_s_per_candidate'] * 1e9:.0f} ns per Pareto candidate, {tk['table_s_per_cell_update'] * 1e9:.2f} ns per table cell update, "
                  f"{tk['threshold_s_per_step'] * 1e9:.2f} ns per threshold walk step ({100 * tk['threshold_fraction_of_N_walked']:.0f}% of N walked on average).")
                agree = [r for r in rows if "values_agree" in r]
                A(f"Optimal values of all solvers that ran agree in {sum(1 for r in agree if r['values_agree'])} / {len(agree)} sizes.")
                A("")
        A("### Granularity: where the Pareto DP is the right solver (K = 3, regime 2D, same chain, M_max = 50%)")
        A("")
        A("| N | data | gcd of sizes | table W | table time | table bytes | Pareto max frontier | Pareto sum frontier | Pareto time | T2(c) bound |")
        A("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in S.get("granularity", []):
            tt = secs(r["table_seconds_measured"], True) if "table_seconds_measured" in r else secs(r["table_seconds_model"], False)
            ptime = secs(r["pareto_seconds"], True) if r["pareto_status"] != "aborted" else f"aborted after {r['pareto_seconds']:.1f} s"
            A(f"| {r['N']:,} | {r['variant']} | {r['table_gcd_P']} | {fmt(float(r['table_W']))} | {tt} | {fmt(float(r['table_bytes']))} | {fmt(r['pareto_max_frontier'])} | {fmt(r['pareto_sum_frontier'])} | {ptime} | {fmt(float(r['count_bound']))} |")
        A("")
        A("### Small-N guard (median of 3 best-of-3 timings, K = 3, H1-H3 integer instances)")
        A("")
        A("| N | brute force | Pareto DP | table DP | threshold enum | fastest |")
        A("|---:|---:|---:|---:|---:|---|")
        for r in S["small_N_guard"]:
            m = r["median_seconds"]
            A(f"| {r['N']} | {m['bruteforce'] * 1e3:.3f} ms | {m['pareto'] * 1e3:.3f} ms | {m['table'] * 1e3:.3f} ms | {m['threshold'] * 1e3:.3f} ms | {r['fastest']} |")
        A("")
        guardN = 0
        for r in S["small_N_guard"]:
            if r["fastest"] == "bruteforce" and r["N"] == guardN + 1 or (guardN == 0 and r["fastest"] == "bruteforce"):
                guardN = r["N"]
            else:
                break
        t2 = S["tau"]["K3_2D"]; t3 = S["tau"]["K3_3D"]
        if "threshold_niche" in R:
            TN = R["threshold_niche"]["rows"]
            A("### Niche of the threshold enumeration (K = 1, 2; H1-H3; medians of best-of-3 timings)")
            A("")
            A("| K | N | data | threshold enum | Pareto DP | table DP | fastest | values agree |")
            A("|---:|---:|---|---:|---:|---:|---|---|")
            for r in TN:
                m = r["median_seconds"]
                A(f"| {r['K']} | {r['N']} | {r['data']} | {m['threshold'] * 1e3:.3f} ms | {m['pareto'] * 1e3:.3f} ms | "
                  + (f"{m['table'] * 1e3:.3f} ms" if "table" in m else "n/a") + f" | {r['fastest']} | {fmt(r['values_agree'])} |")
            A("")
        A("### Crossover / selection rule (implemented in `select_solver` / `solve(inst, 'auto')`)")
        A("")
        both = {}
        for reg in ("2D", "3D"):
            for K in (3, 4):
                rr = [r for r in S["rows"] if r["regime"] == reg and r["K"] == K and not r["aux"]]
                both[(reg, K)] = (max([r["N"] for r in rr if r["pareto_measured"]] or [0]), max([r["N"] for r in rr if r["table_measured"]] or [0]),
                                  max([r["N"] for r in rr if min(r["pareto_seconds"], r["table_seconds"]) < 20.0] or [0]))
        A(f"1. **Small-N guard.** 3^N <= 3^{g.SMALL_N_GUARD} (N <= {g.SMALL_N_GUARD} for three choices): brute force, unconditionally.  Measured: brute force is the fastest exact solver "
          f"for every N <= {guardN} in the small-N table, so nothing selected by rules 2-4 can regress the small-N case.")
        thr_txt = ""
        if "threshold_niche" in R:
            k1 = [r for r in TN if r["K"] == 1]; k2 = [r for r in TN if r["K"] == 2]
            thr_txt = (f"Measured niche: fastest solver in {sum(1 for r in k1 if r['fastest'] == 'threshold')} of {len(k1)} cells with K = 1 (N = 8..128) and in "
                       f"{sum(1 for r in k2 if r['fastest'] == 'threshold')} of {len(k2)} cells with K = 2 (only for N <= 32 on real-valued data, where no table DP exists; "
                       "at K = 2, N = 64 it is already 7-26x slower than the DPs).  ")
        A("2. **Costed solvers.** The table DP (integer m, e after dividing by their gcd) and the threshold enumeration (H1-H3) have data-independent operation counts "
          "3 N W EW and N prod_k C(n_k+2, 2), so their run time T_B is predicted a priori.  " + thr_txt
          + "For K >= 3 the threshold enumeration never wins (K = 3: 16 ms at N = 32 and 6.7 s at N = 80 against <= 4 ms for the DPs; K = 4, N = 80: modelled 391 s).")
        A(f"3. **Table vs Pareto.** Per unit of work the table DP costs {t2['table_s_per_cell_update'] * 1e9:.1f}-{t3['table_s_per_cell_update'] * 1e9:.1f} ns per cell update, the Pareto DP "
          f"{t2['pareto_s_per_candidate'] * 1e9:.0f} ns (2-D state) to {t3['pareto_s_per_candidate'] * 1e9:.0f} ns (3-D state) per candidate: the table DP wins whenever the Pareto frontier fills more than "
          f"~1/{t2['pareto_s_per_candidate'] / t2['table_s_per_cell_update']:.0f} (2-D) or ~1/{t3['pareto_s_per_candidate'] / t3['table_s_per_cell_update']:.0f} (3-D) of the W x EW table.  "
          f"For the MB-granular family it is the faster DP at every N of the grid: both DPs were measured up to N = {min(both[('2D', 3)][0], both[('2D', 3)][1]):,} (2-D) and N = 80 (3-D; Pareto also at the auxiliary sizes up to 160-240, the table DP up to 320), "
          f"the table DP alone up to N = {both[('2D', 3)][1]:,} (2-D); everything beyond is the cost model.  "
          "For byte-granular or real-valued data the table is unusable (granularity table) and the Pareto DP, whose frontier did not grow at all there, is the only DP.")
        def trow(reg, K, N):
            r = [q for q in S["rows"] if q["regime"] == reg and q["K"] == K and q["N"] == N][0]
            return secs(r["table_seconds"], True).replace(" ", "\u00a0") + f" / {r['table_bytes_value_only'] / 1e9:.2g} GB"
        A(f"4. **What finishes.** Largest grid N whose best DP time (measured or modelled) is below 20 s: 2-D regime N = {both[('2D', 3)][2]:,} (K = 3) and {both[('2D', 4)][2]:,} (K = 4); "
          f"3-D regime N = {both[('3D', 3)][2]:,} for both K (the grid has no point between 80 and 1024; the table DP was measured at the auxiliary sizes up to N = 320).  "
          "With an active precision budget the work grows like N^3 (table: 3 N W EW with W, EW ~ N; Pareto: fitted exponent ~3.0).  Modelled table DP time / value-only workspace, K = 3 | K = 4: "
          + "; ".join(f"N = {N:,}: {trow('3D', 3, N)} | {trow('3D', 4, N)}" for N in (1024, 2048, 8192, 32768))
          + ".  So in the 3-D regime N = 1024-2048 costs tens of seconds to minutes, N = 8192 hours, and N = 32768 is out of reach for every exact solver in this module; a compiled table DP gains a constant factor only.")
        A("5. **Race guard.** Because the Pareto frontier size is not known a priori, `solve(inst, 'auto')` runs the costed solver directly only if T_B <= 2 ms (or below the Pareto DP's per-stage overhead); "
          "otherwise it runs the Pareto DP with time budget T_B and falls back to the costed solver.  Hence time(auto) = time(Pareto DP) whenever the Pareto DP is the faster one and <= 2 T_B otherwise.")
        A("")
        A(f"`solve(inst, 'auto')` returned the optimal value in {S['auto_selection']['trials'] - S['auto_selection']['wrong_values']} / {S['auto_selection']['trials']} random instances; "
          f"solvers chosen: {S['auto_selection']['chosen']}.")
        A("")
    A("## Remarks on the SPEC (G1) derived from the experiments")
    A("")
    A("1. **T1 needs a >= m.**  The SPEC says a_i(y) >= m_i(y) is not assumed; then T1 is false (N = 1 counterexample above): the kept block is alive between the end of forward(i) and "
      "the start of backward(i).  Correct statement: peak = max_i [U_i + P_(i-1) + max(a_i(y_i), m_i(y_i))]; equivalently require fwd_i >= m_i and bwd_i >= m_i, which is what "
      "'a includes the stage's own persistent bytes' means physically.  T1 also uses that the same U_i is alive in forward(i) and backward(i); with direction-dependent U the formula with "
      "U = max and a = max is only an upper bound (the exact reduction keeps max(Uf_i + fwd_i, Ub_i + bwd_i) as one per-stage, per-choice number).")
    A("2. **T2(c) is an exact-arithmetic statement.**  With integer or dyadic data the bound never failed; with generic binary64 data the pruned frontier exceeded it, because one count vector "
      "reached through different orders of summation gives several float triples.  Use integer units (bytes, fixed-point time / error) or key states on counts.")
    A("3. **T3 holds as stated** (no mismatch in any experiment under H1-H3), with these refinements: (i) the proof-relevant statement is the exchange lemma "
      "peak(canonicalize(y)) <= peak(y) for every y; (ii) with ties in m the normal form must order equal-m choices by a descending; (iii) H2 is only needed along the positions of each class; "
      "(iv) H2 can be replaced by H2': a non-decreasing in m within the class (then no monotonicity of M_i is needed at all); (v) H1 can be weakened to class-shared (m, t, e) with "
      "U_i + a_i(y) non-decreasing along each class and H3 at every stage.  Both H3 and H2 are necessary in general (counterexamples above).")
    A("4. **Optimal solutions are not unique and the DP's raw optimum is usually not monotone** (it often stores early passes).  T4's 'periodic loops store the LAST passes' is an existence statement; "
      "`canonicalize` produces that solution from any optimum.")
    A("5. **Default physical model.**  With m = (ck, s/2, s) and a = max(fwd, bwd) as in `class_arrays`, a >= m and H3 hold automatically (for ck <= s/2); H2' fails for the pair (Q, X) because "
      "a(Q) = 1.5 s + w > a(X) = s + w, so H2 (U non-decreasing) is the hypothesis that matters in practice.")
    A("6. **Modelling gap.**  t_i(R) = c_i is charged independently of the neighbours' choices, i.e. the input of a recomputed stage is assumed available (reversible block, or the previous "
      "activation is regenerated on the fly within a_i(R)).  Chained recomputation (revolve-type checkpointing) is outside PC-MCK.")
    A("")
    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")


# ---------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--scale", type=float, default=None)
    ap.add_argument("--only", type=str, default="")
    ap.add_argument("--render-only", action="store_true", help="re-render RESULTS.md from results.json")
    ap.add_argument("--out", type=str, default=os.path.join(HERE, "results.json"))
    args = ap.parse_args()
    if args.render_only:
        with open(args.out) as fh:
            write_md(_restore(json.load(fh)), os.path.join(os.path.dirname(args.out), "RESULTS.md"))
        return
    scale = args.scale if args.scale is not None else (0.1 if args.quick else 1.0)
    only = set(x for x in args.only.split(",") if x)
    sections = [("agreement_small", lambda: sec_agreement_small(scale)), ("milp_grid", lambda: sec_milp_grid(scale)),
                ("T1", lambda: sec_T1(scale)), ("T3", lambda: sec_T3(scale)), ("T2c", lambda: sec_T2c(scale)),
                ("closed_form", lambda: sec_closed_form(scale)), ("scenarios", lambda: sec_scenarios(scale)),
                ("cost_model", lambda: sec_cost_model(scale)), ("threshold_niche", lambda: sec_threshold_niche(scale))]
    R = {}
    if only and os.path.exists(args.out):
        with open(args.out) as fh:
            R = json.load(fh)
    t0 = time.time()
    for name, fn in sections:
        if only and name not in only:
            continue
        t1 = time.time()
        R[name] = jsonable(fn())
        print(f"[{name}] {time.time() - t1:.1f} s", flush=True)
    prev = R.get("meta", {}).get("seconds", 0.0) if only else 0.0
    if only and "meta" in R:
        scale = R["meta"].get("scale", scale)
    R["meta"] = dict(scale=scale, seconds=time.time() - t0 + prev, numba=g.HAVE_NUMBA, python=sys.version.split()[0],
                     numpy=np.__version__, nproc=_nproc(), os_cpu_count=os.cpu_count())
    with open(args.out, "w") as fh:
        json.dump(R, fh, indent=1)
    Rm = json.loads(json.dumps(R), parse_constant=None)
    write_md(_restore(Rm), os.path.join(os.path.dirname(args.out), "RESULTS.md"))


def _nproc():
    try:
        import subprocess
        return int(subprocess.run(["nproc"], capture_output=True, text=True).stdout.strip())
    except Exception:
        return None


def _restore(o):
    """Turn the 'inf' strings of the JSON back into floats for formatting."""
    if isinstance(o, dict):
        return {k: _restore(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_restore(v) for v in o]
    if o == "inf":
        return INF
    if o == "-inf":
        return -INF
    if o == "nan":
        return float("nan")
    return o


if __name__ == "__main__":
    main()
