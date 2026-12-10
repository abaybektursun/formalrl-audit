#!/usr/bin/env python3
"""G3 ring scheduling benchmark: writes results.json next to this file.

Sections (see RESULTS.md):
  a  agreement  : brute force vs Python Pareto DP vs C++ kernel (bit-exact), T <= 14
  b  R1         : event simulator with random inserted idle never beats earliest start
  b2 probe      : out-of-spec non-FIFO wire orders
  c  R4         : optimal k=3 vs optimal k=2 under the same byte cap, variants V and F
  f  flow shop  : critical-path formula (k = infinity) and the O(T) deque optimiser
  g  R5         : critical-path subgradient vs central finite differences
  m  monotone   : unimodality of optimal chunk sizes for homogeneous shards
  d  realistic  : S_tot in {40, 64, 85} GiB, two shard profiles, M = 2 GiB
  e  complexity : operation counts / workspace bytes, T = 1024 .. 32768

Usage: python3 run_bench.py [--quick] [--sections abcfgmde]
Single-threaded.  Box: 2 shared cores (other coordinators running) -> timings are indicative only.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "verify"))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import g3_ring_ref as R  # noqa: E402
import g3_fast as F  # noqa: E402

GiB = 1 << 30
MiB = 1 << 20
INF = float("inf")


# ------------------------------------------------------------------------------------------------
# random small instances
# ------------------------------------------------------------------------------------------------
def gen_instance(rng, Tmin=2, Tmax=14):
    T = rng.randint(Tmin, Tmax)
    prof = rng.choice(["uniform", "heavy", "homog", "bimodal"])
    if prof == "uniform":
        sizes = [rng.randint(1, 16) for _ in range(T)]
    elif prof == "heavy":
        sizes = [min(400, int(rng.paretovariate(1.1))) for _ in range(T)]
    elif prof == "homog":
        sizes = [rng.randint(1, 8)] * T
    else:
        sizes = [rng.choice([1, 2, 30, 40]) for _ in range(T)]
    S = sum(sizes)
    mean_s = S / T
    dyadic = rng.random() < 0.5
    rho = rng.choice([0.25, 0.5, 0.8, 1.0, 1.25, 2.0, 4.0])
    if dyadic:
        bg = rng.choice([0.5, 1.0, 2.0])
        if rho in (0.8, 1.25):
            rho = rng.choice([0.75, 1.5])
        q = lambda x: round(x * 8) / 8.0
    else:
        bg = rng.uniform(0.3, 3.0)
        rho *= math.exp(rng.uniform(-0.1, 0.1)) if rho != 1.0 else 1.0
        q = lambda x: x
    bw = rho * bg
    aw = 0.0 if rng.random() < 0.35 else q(rng.choice([0.25, 1.0, 4.0]) * bw * mean_s)
    ag = 0.0 if rng.random() < 0.5 else q(rng.choice([0.125, 0.5]) * bg * mean_s)
    tau = 0.0 if rng.random() < 0.5 else q(rng.choice([0.25, 1.0]) * bg * S)
    mclass = rng.choice(["tight", "medium", "loose"])
    mx = max(sizes)
    if mclass == "tight":
        M = int(mx * rng.choice([1, 1.5, 2, 3]))
    elif mclass == "medium":
        M = max(mx, int(S * rng.uniform(0.3, 0.6)))
        if rng.random() < 0.5:
            M = max(M, 3 * mx)
    else:
        M = S * rng.choice([1, 3])
    p = dict(alpha_g=ag, beta_g=bg, alpha_w=aw, beta_w=bw, tau=tau)
    meta = dict(profile=prof, dyadic=dyadic, rho=rho, mclass=mclass,
                rho_side=("lt1" if rho < 1 else ("eq1" if rho == 1 else "gt1")),
                aw_zero=aw == 0.0, ag_zero=ag == 0.0, tau_zero=tau == 0.0)
    return sizes, p, M, meta


def summarize(xs):
    if not xs:
        return dict(n=0)
    xs = sorted(xs)
    return dict(n=len(xs), mean=sum(xs) / len(xs), median=xs[len(xs) // 2], max=xs[-1])


# ------------------------------------------------------------------------------------------------
# (a) agreement + (c, part 1) R4 on the brute-forced instances
# ------------------------------------------------------------------------------------------------
def section_a(n_base, seed=20261203):
    rng = random.Random(seed)
    t0 = time.time()
    out = dict(n_base=n_base, n_instances=0, n_feasible=0, n_infeasible_agree=0, mismatches=[],
               max_abs_diff_C_dp=0.0, max_abs_diff_C_cpp=0.0, max_abs_diff_tq_dp=0.0,
               max_abs_diff_tq_cpp=0.0, max_abs_diff_D=0.0, n_naive_crosscheck=0,
               n_tq_schedule_checks=0, n_phi_in_range=0, n_phi_checked=0, n_tol_checked=0,
               n_tol_changes_tq=0, n_tol_changes_tq_nondyadic=0, n_nondyadic_feasible=0, max_tq_change_rel=0.0)
    fr = {(k, v, lex): [] for k in (2, 3) for v in "VF" for lex in (0, 1)}
    cov = {}
    r4 = []
    T_hist = {}
    for it in range(n_base):
        sizes, p, M, meta = gen_instance(rng)
        T = len(sizes)
        T_hist[T] = T_hist.get(T, 0) + 1
        rec = dict(meta=meta, T=T, gmax=p["alpha_g"] + p["beta_g"] * max(sizes), wmax=p["alpha_w"] + p["beta_w"] * max(sizes))
        for k in (2, 3):
            for v in "VF":
                out["n_instances"] += 1
                key = "%s|%s|%s|aw0=%s|tau0=%s|k%d%s" % (meta["rho_side"], meta["mclass"], meta["profile"],
                                                         meta["aw_zero"], meta["tau_zero"], k, v)
                cov[key] = cov.get(key, 0) + 1
                bf = R.solve_bruteforce(sizes, p, k, M, v)
                dp = R.solve_dp(sizes, p, k, M, v, lex=True)
                dp0 = R.solve_dp(sizes, p, k, M, v, lex=False)
                c1 = F.solve(sizes, p, k, M, v)
                rec["C_%d%s" % (k, v)] = bf["C_max"]
                bad = []
                if not bf["feasible"]:
                    if dp["feasible"] or c1["feasible"] or dp0["feasible"]:
                        bad.append("feasibility")
                    else:
                        out["n_infeasible_agree"] += 1
                else:
                    out["n_feasible"] += 1
                    c2 = F.solve_lex(sizes, p, k, M, v)
                    fr[(k, v, 0)].append(dp0["stats"]["max_front"])
                    fr[(k, v, 1)].append(dp["stats"]["max_front"])
                    C = bf["C_max"]
                    out["max_abs_diff_C_dp"] = max(out["max_abs_diff_C_dp"], abs(dp["C_max"] - C), abs(dp0["C_max"] - C))
                    out["max_abs_diff_C_cpp"] = max(out["max_abs_diff_C_cpp"], abs(c1["C_max"] - C), abs(c2["C_max"] - C))
                    out["max_abs_diff_D"] = max(out["max_abs_diff_D"], abs(dp["D_min"] - bf["D_min"]), abs(c2["D_min"] - bf["D_min"]))
                    out["max_abs_diff_tq_dp"] = max(out["max_abs_diff_tq_dp"], abs(dp["t_q_star"] - bf["t_q_star"]))
                    out["max_abs_diff_tq_cpp"] = max(out["max_abs_diff_tq_cpp"], abs(c2["t_q_star"] - bf["t_q_star"]))
                    if not (dp["C_max"] == C and dp0["C_max"] == C and c1["C_max"] == C and c2["C_max"] == C):
                        bad.append("C_max")
                    if not (dp["D_min"] == bf["D_min"] and c2["D_min"] == bf["D_min"]
                            and dp["t_q_star"] == bf["t_q_star"] and c2["t_q_star"] == bf["t_q_star"]):
                        bad.append("t_q_star")
                    for nm, cuts, need_lex in (("dp", dp["cuts"], True), ("dp0", dp0["cuts"], False),
                                               ("cpp", c1["cuts"], False), ("cpplex", c2["cuts"], True)):
                        ev = R.evaluate(sizes, cuts, p, k, M, v)
                        if ev["C_max"] != C or (need_lex and ev["D"] != bf["D_min"]):
                            bad.append("cuts_" + nm)
                    # the schedule at t_q* really keeps C* (up to rounding), and a later barrier does not
                    tq = bf["t_q_star"]
                    ev = R.evaluate(sizes, bf["cuts"], p, k, M, v, t_q=tq)
                    out["n_tq_schedule_checks"] += 1
                    if abs(ev["C_max"] - C) > 1e-9 * max(1.0, C):
                        bad.append("tq_keeps_C")
                    if T <= 11:
                        d = 1e-6 * max(1.0, C)
                        b2 = R.solve_bruteforce(sizes, p, k, M, v, t_q=tq + d, with_phi=False)
                        if not (b2["C_max"] > C):
                            bad.append("tq_not_max")
                    # tie-tolerant secondary objective (tol = 1e-12): the three solvers must still agree bitwise
                    bt = R.solve_bruteforce(sizes, p, k, M, v, tol=1e-12, with_phi=False)
                    dt_ = R.solve_dp(sizes, p, k, M, v, tol=1e-12)
                    ct = F.solve_lex(sizes, p, k, M, v, tol=1e-12)
                    out["n_tol_checked"] += 1
                    out["n_nondyadic_feasible"] += int(not meta["dyadic"])
                    if not (bt["D_min"] == dt_["D_min"] == ct["D_min"] and bt["t_q_star"] == dt_["t_q_star"] == ct["t_q_star"]):
                        bad.append("tol_lex")
                    if abs(bt["t_q_star"] - bf["t_q_star"]) > 1e-9 * max(1.0, C):
                        out["n_tol_changes_tq"] += 1
                        out["n_tol_changes_tq_nondyadic"] += int(not meta["dyadic"])
                        out["max_tq_change_rel"] = max(out["max_tq_change_rel"], abs(bt["t_q_star"] - bf["t_q_star"]) / C)
                    if "phi_range" in bf:
                        out["n_phi_checked"] += 1
                        lo, hi = bf["phi_range"]
                        if lo - 1e-12 <= dp["phi_star"] <= hi + 1e-12 and lo - 1e-12 <= c2["phi_star"] <= hi + 1e-12:
                            out["n_phi_in_range"] += 1
                        else:
                            bad.append("phi")
                    if T <= 9 and it % 5 == 0:
                        nv = R.solve_bruteforce(sizes, p, k, M, v, naive=True)
                        out["n_naive_crosscheck"] += 1
                        if nv["C_max"] != C or nv["n_optimal"] != bf["n_optimal"] or nv["D_min"] != bf["D_min"]:
                            bad.append("naive")
                    rec["tq_%d%s" % (k, v)] = bf["t_q_star"]
                    rec["phi_%d%s" % (k, v)] = bf["phi_star"]
                    rec["nopt_%d%s" % (k, v)] = bf["n_optimal"]
                if bad:
                    out["mismatches"].append(dict(sizes=sizes, params=p, k=k, M=M, variant=v, what=bad,
                                                  bf=bf["C_max"], dp=dp["C_max"], cpp=c1["C_max"]))
        r4.append(rec)
    out["frontier_python_dp"] = {"k%d%s_%s" % (k, v, "lex" if lex else "primary"): summarize(xs)
                                 for (k, v, lex), xs in fr.items()}
    out["T_hist"] = T_hist
    out["n_coverage_cells"] = len(cov)
    out["seconds"] = time.time() - t0
    return out, r4


def r4_table(recs, label):
    """recs: list of dict(meta, C_2V, C_3V, C_2F, C_3F)."""
    def agg(rows):
        o = dict(n=len(rows))
        gV = [(r["C_2V"] - r["C_3V"]) / r["C_2V"] for r in rows if r["C_2V"] < INF]
        o["V_n"] = len(gV)
        o["V_k3_strict_wins"] = sum(1 for g in gV if g > 0)
        o["V_k3_worse"] = sum(1 for g in gV if g < 0)          # must be 0 (superset)
        o["V_gain_mean_when_win"] = (sum(g for g in gV if g > 0) / max(1, sum(1 for g in gV if g > 0)))
        o["V_gain_max"] = max(gV) if gV else 0.0
        fin = [r for r in rows if r["C_2V"] < INF]
        o["V_absgain_over_gmax_max"] = max([(r["C_2V"] - r["C_3V"]) / r["gmax"] for r in fin], default=0.0)
        o["V_absgain_over_wmax_max"] = max([(r["C_2V"] - r["C_3V"]) / r["wmax"] for r in fin], default=0.0)
        o["V_absgain_over_min_gmax_wmax_max"] = max([(r["C_2V"] - r["C_3V"]) / min(r["gmax"], r["wmax"]) for r in fin], default=0.0)
        o["V_absgain_over_gmax_plus_wmax_max"] = max([(r["C_2V"] - r["C_3V"]) / (r["gmax"] + r["wmax"]) for r in fin], default=0.0)
        both = [r for r in rows if r["C_2F"] < INF and r["C_3F"] < INF]
        gF = [(r["C_2F"] - r["C_3F"]) / r["C_2F"] for r in both]
        o["F_n_both_feasible"] = len(both)
        o["F_k3_infeasible_k2_feasible"] = sum(1 for r in rows if r["C_2F"] < INF and r["C_3F"] == INF)
        o["F_all_infeasible"] = sum(1 for r in rows if r["C_2F"] == INF)
        o["F_k3_strict_wins"] = sum(1 for g in gF if g > 0)
        o["F_k2_strict_wins"] = sum(1 for g in gF if g < 0)
        o["F_k3_gain_max"] = max([g for g in gF if g > 0], default=0.0)
        o["F_k2_gain_max"] = max([-g / (1 - g) for g in gF if g < 0], default=0.0)   # relative to C_3F
        return o
    tab = {"all": agg(recs)}
    for side in ("lt1", "eq1", "gt1"):
        for aw0 in (True, False):
            for mc in ("tight", "medium", "loose"):
                rows = [r for r in recs if r["meta"]["rho_side"] == side and r["meta"]["aw_zero"] == aw0
                        and r["meta"]["mclass"] == mc]
                tab["rho_%s|aw_%s|M_%s" % (side, "zero" if aw0 else "pos", mc)] = agg(rows)
    for t0_ in (True, False):
        tab["tau_%s" % ("zero" if t0_ else "large")] = agg([r for r in recs if r["meta"]["tau_zero"] == t0_])
    for pr in ("uniform", "heavy", "homog", "bimodal"):
        tab["profile_%s" % pr] = agg([r for r in recs if r["meta"]["profile"] == pr])
    return dict(label=label, table=tab)


# ------------------------------------------------------------------------------------------------
# (b) R1
# ------------------------------------------------------------------------------------------------
def section_b(n_trials, seed=11):
    rng = random.Random(seed)
    t0 = time.time()
    o = dict(n_trials=0, n_sim_vs_recurrence=0, max_rel_diff_sim_vs_recurrence=0.0, n_dyadic_exact=0,
             n_dyadic=0, n_delay_decreased=0, n_delay_increased=0, n_delay_unchanged=0,
             n_monotone_pairs=0, n_monotone_violations=0, n_arena_violations=0, n_node_violations=0,
             violations=[])
    while o["n_trials"] < n_trials:
        sizes, p, M, meta = gen_instance(rng, 2, 12)
        T = len(sizes)
        k = rng.choice([2, 3])
        v = rng.choice("VF")
        cuts = [c for c in range(1, T) if rng.random() < 0.45]
        t_q = rng.choice([0.0, 0.0, rng.uniform(0, 0.5) * p["beta_g"] * sum(sizes)])
        if meta["dyadic"]:
            t_q = round(t_q * 8) / 8.0
        ev = R.evaluate(sizes, cuts, p, k, M, v, t_q)
        if not ev["feasible"]:
            continue
        o["n_trials"] += 1
        K = ev["K"]
        s0 = R.simulate_events(sizes, cuts, p, k, M, v, t_q)
        rel = abs(s0["C_max"] - ev["C_max"]) / max(1.0, ev["C_max"])
        o["n_sim_vs_recurrence"] += 1
        o["max_rel_diff_sim_vs_recurrence"] = max(o["max_rel_diff_sim_vs_recurrence"], rel)
        if meta["dyadic"]:
            o["n_dyadic"] += 1
            if s0["G"] == ev["G"] and s0["W"] == ev["W"]:
                o["n_dyadic_exact"] += 1
        if s0["peak_alive"] > k or (v == "V" and s0["peak_bytes"] > M):
            o["n_arena_violations"] += 1
        scale = ev["C_max"] / max(1, T)
        mk = lambda n, pz: [0.0 if rng.random() < pz else rng.expovariate(1.0) * scale * rng.choice([0.01, 0.3, 2.0]) for _ in range(n)]
        gd = mk(T, 0.6)
        wd = mk(K, 0.6)
        if meta["dyadic"]:
            gd = [round(x * 8) / 8.0 for x in gd]
            wd = [round(x * 8) / 8.0 for x in wd]
        s1 = R.simulate_events(sizes, cuts, p, k, M, v, t_q, gather_delays=gd, wire_delays=wd)
        tol = 1e-10 * max(1.0, ev["C_max"])
        if s1["C_max"] < s0["C_max"] - tol:
            o["n_delay_decreased"] += 1
            o["violations"].append(dict(sizes=sizes, cuts=cuts, params=p, k=k, M=M, variant=v, t_q=t_q,
                                        gd=gd, wd=wd, C0=s0["C_max"], C1=s1["C_max"]))
        elif s1["C_max"] > s0["C_max"] + tol:
            o["n_delay_increased"] += 1
        else:
            o["n_delay_unchanged"] += 1
        if any(a < b - tol for a, b in zip(s1["G"], s0["G"])) or any(a < b - tol for a, b in zip(s1["W"], s0["W"])):
            o["n_node_violations"] += 1
        # monotonicity in the delays: enlarging every delay never decreases any completion time
        gd2 = [x + (0.0 if rng.random() < 0.5 else rng.random() * scale) for x in gd]
        wd2 = [x + (0.0 if rng.random() < 0.5 else rng.random() * scale) for x in wd]
        s2 = R.simulate_events(sizes, cuts, p, k, M, v, t_q, gather_delays=gd2, wire_delays=wd2)
        o["n_monotone_pairs"] += 1
        if s2["C_max"] < s1["C_max"] - tol or any(a < b - tol for a, b in zip(s2["W"], s1["W"])):
            o["n_monotone_violations"] += 1
    o["seconds"] = time.time() - t0
    return o


def section_b2(n_inst, seed=5):
    """Out-of-spec probe: can a non-FIFO wire order beat the FIFO optimum over partitions?"""
    rng = random.Random(seed)
    t0 = time.time()
    o = dict(n_instances=0, n_nonfifo_beats_fifo_opt=0, best=None, by_k={"2": 0, "3": 0}, n_by_k={"2": 0, "3": 0})
    best_gain = 0.0
    while o["n_instances"] < n_inst:
        sizes, p, M, meta = gen_instance(rng, 3, 7)
        T = len(sizes)
        k = rng.choice([2, 3])
        bf = R.solve_bruteforce(sizes, p, k, M, "V", with_phi=False)
        if not bf["feasible"]:
            continue
        o["n_instances"] += 1
        o["n_by_k"][str(k)] += 1
        Cf = bf["C_max"]
        bestC, bestx = Cf, None
        for mask in range(1 << (T - 1)):
            cuts = [c for c in range(1, T) if (mask >> (c - 1)) & 1]
            for pol in ("lifo", "largest", "smallest"):
                s = R.simulate_events(sizes, cuts, p, k, M, "V", 0.0, wire_policy=pol)
                if s["feasible"] and s["C_max"] < bestC - 1e-9 * max(1.0, Cf):
                    bestC, bestx = s["C_max"], (cuts, pol, s["wire_order"])
        if bestx is not None:
            o["n_nonfifo_beats_fifo_opt"] += 1
            o["by_k"][str(k)] += 1
            g = (Cf - bestC) / Cf
            if g > best_gain:
                best_gain = g
                o["best"] = dict(sizes=sizes, params=p, k=k, M=M, C_fifo_opt=Cf, C_nonfifo=bestC, cuts=bestx[0],
                                 policy=bestx[1], wire_order=bestx[2], rel_gain=g, T=T)
    o["seconds"] = time.time() - t0
    return o


# ------------------------------------------------------------------------------------------------
# (c) R4, larger sample via the C++ kernel + smallest instances + fluid refinement
# ------------------------------------------------------------------------------------------------
def section_c(n_base, seed=77):
    rng = random.Random(seed)
    t0 = time.time()
    recs = []
    cert = dict(n=0, n_no_triple_fits=0, n_no_triple_violations=0, n_k2_meets_flowshop_lb=0,
                n_k3_below_lb=0, n_inactive_arena_cert=0, n_inactive_arena_violations=0)
    for it in range(n_base):
        sizes, p, M, meta = gen_instance(rng, 15, 60)
        rec = dict(meta=meta, T=len(sizes), gmax=p["alpha_g"] + p["beta_g"] * max(sizes), wmax=p["alpha_w"] + p["beta_w"] * max(sizes))
        for k in (2, 3):
            for v in "VF":
                rec["C_%d%s" % (k, v)] = F.solve(sizes, p, k, M, v)["C_max"]
        recs.append(rec)
        # proved sufficient conditions, verified on data
        cert["n"] += 1
        T = len(sizes)
        if T >= 3 and min(sizes[j] + sizes[j + 1] + sizes[j + 2] for j in range(T - 2)) > M:
            cert["n_no_triple_fits"] += 1
            if rec["C_2V"] != rec["C_3V"]:
                cert["n_no_triple_violations"] += 1
        lb = R.solve_flowshop(sizes, p, cap=M, method="quadratic")
        tol = 1e-9 * max(1.0, rec["C_2V"])
        if rec["C_3V"] < lb["C_max"] - tol:
            cert["n_k3_below_lb"] += 1
        if abs(rec["C_2V"] - lb["C_max"]) <= tol:
            cert["n_k2_meets_flowshop_lb"] += 1
        # "inactive arena" certificate on the flow-shop-optimal partition
        ev = R.evaluate(sizes, lb["cuts"], p, 2, M, "V")
        if ev["feasible"]:
            Kc = ev["K"]
            ok = p["tau"] <= ev["gamma"][0] and all(ev["B"][i] + ev["B"][i + 1] <= M for i in range(Kc - 1)) \
                and all(ev["omega"][i] <= ev["gamma"][i + 1] for i in range(Kc - 1))
            if ok:
                cert["n_inactive_arena_cert"] += 1
                if abs(ev["C_max"] - lb["C_max"]) > tol or abs(rec["C_3V"] - rec["C_2V"]) > tol:
                    cert["n_inactive_arena_violations"] += 1
    out = dict(large=r4_table(recs, "C++ DP, T in [15,60], n_base=%d" % n_base), certificates=cert)

    # smallest instances (exhaustive, T = 3, small integers)
    def search(variant):
        wins = []
        for sizes in itertools.product(range(1, 4), repeat=3):
            for bg in (1, 2):
                for bw in (1, 2):
                    for aw in (0, 1):
                        pp = dict(alpha_g=0, beta_g=bg, alpha_w=aw, beta_w=bw, tau=0)
                        Ms = [sum(sizes)] if variant == "V" else range(max(sizes) * 3, 3 * sum(sizes) + 1)
                        for M in Ms:
                            b2 = R.solve_bruteforce(list(sizes), pp, 2, M, variant, with_phi=False)
                            b3 = R.solve_bruteforce(list(sizes), pp, 3, M, variant, with_phi=False)
                            if b3["C_max"] < b2["C_max"]:
                                wins.append((sum(sizes), aw, bg + bw, M, list(sizes), pp, b2["C_max"], b3["C_max"],
                                             b2["cuts"], b3["cuts"]))
        wins.sort(key=lambda w: w[:4])
        return wins
    for variant in "VF":
        w = search(variant)
        out["smallest_T3_%s" % variant] = dict(n_wins_found=len(w), first=[
            dict(S_tot=x[0], M=x[3], sizes=x[4], params=x[5], C_k2=x[6], C_k3=x[7], cuts_k2=x[8], cuts_k3=x[9])
            for x in w[:3]])
    # explicit headline instance
    p1 = dict(alpha_g=0, beta_g=1, alpha_w=0, beta_w=1, tau=0)
    head = {}
    for v in "VF":
        for k in (2, 3):
            b = R.solve_bruteforce([2, 1, 2], p1, k, 6, v)
            head["k%d%s" % (k, v)] = dict(C=b["C_max"], optimal=[c for c, _ in b["optimal_partitions"]])
    out["headline_instance"] = dict(sizes=[2, 1, 2], params=p1, M=6, result=head)
    # smallest homogeneous win (variant V)
    found = None
    for T in range(3, 9):
        for bg, bw in itertools.product((1, 2, 3, 4), repeat=2):
            for aw in (0, 1, 2, 3):
                for ag in (0, 1):
                    for M in range(3, T + 1):
                        pp = dict(alpha_g=ag, beta_g=bg, alpha_w=aw, beta_w=bw, tau=0)
                        c2 = R.solve_bruteforce([1] * T, pp, 2, M, "V", with_phi=False)
                        c3 = R.solve_bruteforce([1] * T, pp, 3, M, "V", with_phi=False)
                        if c3["C_max"] < c2["C_max"] and found is None:
                            found = dict(T=T, sizes=[1] * T, params=pp, M=M, C_k2=c2["C_max"], C_k3=c3["C_max"],
                                         cuts_k2=c2["cuts"], cuts_k3=c3["cuts"])
        if found:
            break
    out["smallest_homogeneous_V"] = found
    # T <= 2 can never separate k=2 from k=3 in V (same l(i)); exhaustive confirmation on small data
    n2 = bad2 = 0
    for sizes in itertools.product(range(1, 5), repeat=2):
        for bg, bw, aw in itertools.product((1, 2), (1, 2), (0, 1)):
            for M in range(max(sizes), sum(sizes) + 1):
                pp = dict(alpha_g=0, beta_g=bg, alpha_w=aw, beta_w=bw, tau=0)
                n2 += 1
                if R.solve_bruteforce(list(sizes), pp, 2, M, "V")["C_max"] != R.solve_bruteforce(list(sizes), pp, 3, M, "V")["C_max"]:
                    bad2 += 1
    out["T2_check"] = dict(n=n2, differ=bad2)

    # fluid refinement: homogeneous shards, S fixed, T -> infinity (all data dyadic => exact arithmetic)
    S = 3 * 2 ** 14
    u = 2.0 ** -16
    fl = []
    for name, bg, bw in (("gather-bound rho=0.5", 2.0, 1.0), ("wire-bound rho=2", 1.0, 2.0), ("rho=1", 1.0, 1.0)):
        for awf in (0.0, 1.0 / 64):
            for mname, M, Ts in (("M=S/6", S // 6, (12, 24, 48, 96, 192, 384)), ("M=S", S, (12, 24, 48, 96, 192))):
                row = dict(regime=name, alpha_w_over_bwS=awf, M=mname, by_T=[])
                for T in Ts:
                    sizes = [S // T] * T
                    pp = dict(alpha_g=0.0, beta_g=bg * u, alpha_w=awf * bw * u * S, beta_w=bw * u, tau=0.0)
                    cs = {(k, v): F.solve(sizes, pp, k, M, v)["C_max"] for k in (2, 3) for v in "VF"}
                    lb = R.solve_flowshop(sizes, pp, cap=M)["C_max"]
                    shard_t = bg * u * (S // T)
                    row["by_T"].append(dict(T=T, C_2V=cs[(2, "V")], gain_V=(cs[(2, "V")] - cs[(3, "V")]) / cs[(2, "V")],
                                            gain_V_in_shard_gather_times=(cs[(2, "V")] - cs[(3, "V")]) / shard_t,
                                            gain_F=((cs[(2, "F")] - cs[(3, "F")]) / cs[(2, "F")]) if cs[(3, "F")] < INF else None,
                                            gap_k2V_to_flowshop_lb=(cs[(2, "V")] - lb) / lb,
                                            gap_k2V_to_lb_in_shard_gather_times=(cs[(2, "V")] - lb) / shard_t))
                fl.append(row)
    out["fluid_refinement"] = fl
    out["seconds"] = time.time() - t0
    return out


# ------------------------------------------------------------------------------------------------
# (f) flow shop (k = infinity)
# ------------------------------------------------------------------------------------------------
def section_f(n, seed=3):
    rng = random.Random(seed)
    t0 = time.time()
    o = dict(n_formula=0, max_rel_diff_formula=0.0, n_formula_dyadic_exact=0, n_formula_dyadic=0,
             n_opt=0, max_rel_diff_deque_vs_bruteforce=0.0, max_rel_diff_quadratic_vs_bruteforce=0.0,
             n_opt_dyadic=0, n_opt_dyadic_exact=0, n_capped=0, n_W_monotone_checked=0, n_W_monotone_viol=0)
    for it in range(n):
        sizes, p, M, meta = gen_instance(rng, 2, 12)
        T = len(sizes)
        t_q = rng.choice([0.0, 0.25 * p["beta_g"] * sum(sizes)])
        # formula vs recurrence with k = infinity, M = infinity
        cuts = [c for c in range(1, T) if rng.random() < 0.5]
        ev = R.evaluate(sizes, cuts, p, T + 1, INF, "V", t_q)
        ff = R.flowshop_formula(sizes, cuts, p, t_q)
        o["n_formula"] += 1
        o["max_rel_diff_formula"] = max(o["max_rel_diff_formula"], abs(ff - ev["C_max"]) / ev["C_max"])
        if meta["dyadic"]:
            o["n_formula_dyadic"] += 1
            o["n_formula_dyadic_exact"] += int(ff == ev["C_max"])
        # optimiser: uncapped, and capped (variant F with k = T slots of size cap  <=> no arena, B_i <= cap)
        capped = rng.random() < 0.5
        cap = max(max(sizes), int(sum(sizes) * rng.uniform(0.2, 0.7))) if capped else None
        if capped:
            bf = R.solve_bruteforce(sizes, p, T, cap * T, "F", t_q=t_q, with_phi=False)
            o["n_capped"] += 1
        else:
            bf = R.solve_bruteforce(sizes, p, T + 1, INF, "V", t_q=t_q, with_phi=False)
        dq = R.solve_flowshop(sizes, p, cap=cap, t_q=t_q, method="deque")
        qd = R.solve_flowshop(sizes, p, cap=cap, t_q=t_q, method="quadratic")
        o["n_opt"] += 1
        o["max_rel_diff_deque_vs_bruteforce"] = max(o["max_rel_diff_deque_vs_bruteforce"], abs(dq["C_max"] - bf["C_max"]) / bf["C_max"])
        o["max_rel_diff_quadratic_vs_bruteforce"] = max(o["max_rel_diff_quadratic_vs_bruteforce"], abs(qd["C_max"] - bf["C_max"]) / bf["C_max"])
        if meta["dyadic"]:
            o["n_opt_dyadic"] += 1
            o["n_opt_dyadic_exact"] += int(dq["C_max"] == bf["C_max"] and qd["C_max"] == bf["C_max"])
    # ops of the O(T) method
    ops = []
    rg = np.random.default_rng(1)
    for T in (1024, 4096, 16384, 65536):
        sizes = [int(x) for x in rg.integers(1, 100, size=T)]
        p = dict(alpha_g=0.01, beta_g=1.0, alpha_w=5.0, beta_w=0.7, tau=3.0)
        t1 = time.time()
        r = R.solve_flowshop(sizes, p, cap=2000)
        dt = time.time() - t1
        row = dict(T=T, deque_ops=r["ops"], deque_ops_per_T=r["ops"] / T, python_seconds=dt)
        if T <= 4096:
            t1 = time.time()
            r2 = R.solve_flowshop(sizes, p, cap=2000, method="quadratic")
            row.update(quadratic_ops=r2["ops"], quadratic_seconds=time.time() - t1,
                       rel_diff=abs(r2["C_max"] - r["C_max"]) / r2["C_max"])
        ops.append(row)
    o["deque_scaling"] = ops
    o["seconds"] = time.time() - t0
    return o


# ------------------------------------------------------------------------------------------------
# (g) R5 subgradient vs finite differences
# ------------------------------------------------------------------------------------------------
def section_g(n, seed=9):
    rng = random.Random(seed)
    t0 = time.time()
    names = ["alpha_g", "beta_g", "alpha_w", "beta_w", "tau"]
    o = dict(n_points=0, n_partials=0, n_generic=0, max_abs_err_generic=0.0, n_kinks=0, n_kink_in_interval=0,
             n_kink_outside=0, n_envelope=0, n_envelope_generic=0, max_abs_err_envelope=0.0)
    while o["n_points"] < n:
        T = rng.randint(2, 10)
        sizes = [rng.uniform(0.5, 9.0) for _ in range(T)]
        if rng.random() < 0.3:
            sizes = [rng.paretovariate(1.2) for _ in range(T)]
        p = dict(alpha_g=rng.choice([0.0, rng.uniform(0, 1)]), beta_g=rng.uniform(0.3, 3), alpha_w=rng.choice([0.0, rng.uniform(0, 4)]),
                 beta_w=rng.uniform(0.3, 3), tau=rng.choice([0.0, rng.uniform(0, 10), rng.uniform(0, 60)]))
        if rng.random() < 0.3:       # integer / dyadic data: many exact ties => kinks of the max-plus form
            sizes = [float(rng.randint(1, 4)) for _ in range(T)]
            p = dict(alpha_g=rng.choice([0.0, 0.5]), beta_g=rng.choice([0.5, 1.0, 2.0]), alpha_w=rng.choice([0.0, 1.0]),
                     beta_w=rng.choice([0.5, 1.0, 2.0]), tau=rng.choice([0.0, 2.0, 8.0]))
        k = rng.choice([2, 3])
        v = rng.choice("VF")
        S = sum(sizes)
        M = rng.choice([max(sizes) * 3.3, S * 0.57, S * 1.01]) * (3 if v == "F" else 1)
        cuts = [c for c in range(1, T) if rng.random() < 0.5]
        t_q = rng.choice([0.0, rng.uniform(0, 0.4) * p["beta_g"] * S])
        ev = R.evaluate(sizes, cuts, p, k, M, v, t_q)
        if not ev["feasible"]:
            continue
        o["n_points"] += 1
        sg = R.subgradient(sizes, cuts, p, k, M, v, t_q)
        h = 1e-6

        def val(name, delta, j=None):
            pp = dict(p)
            ss = list(sizes)
            tq = t_q
            if name == "t_q":
                tq = t_q + delta
            elif name == "s":
                ss[j] += delta
            else:
                pp[name] += delta
            return R.evaluate(ss, cuts, pp, k, M, v, tq)["C_max"]
        C0 = ev["C_max"]
        checks = [(nm, None, sg[nm]) for nm in names] + [("t_q", None, sg["t_q"])] + [("s", j, sg["sizes"][j]) for j in range(T)]
        for nm, j, g in checks:
            if nm in ("alpha_g", "alpha_w", "tau", "t_q") and (p.get(nm, t_q) if nm != "t_q" else t_q) < h:
                # one-sided domain (value 0): right derivative only
                right = (val(nm, h, j) - C0) / h
                o["n_partials"] += 1
                if abs(right - g) < 1e-5:
                    o["n_generic"] += 1
                    o["max_abs_err_generic"] = max(o["max_abs_err_generic"], abs(right - g))
                else:
                    o["n_kinks"] += 1
                    o["n_kink_in_interval"] += int(g <= right + 1e-5)
                    o["n_kink_outside"] += int(not g <= right + 1e-5)
                continue
            up, dn = val(nm, h, j), val(nm, -h, j)
            right, left, cen = (up - C0) / h, (C0 - dn) / h, (up - dn) / (2 * h)
            o["n_partials"] += 1
            if abs(right - left) < 1e-5:
                o["n_generic"] += 1
                o["max_abs_err_generic"] = max(o["max_abs_err_generic"], abs(cen - g))
            else:
                o["n_kinks"] += 1
                if left - 1e-5 <= g <= right + 1e-5:
                    o["n_kink_in_interval"] += 1
                else:
                    o["n_kink_outside"] += 1
        # envelope: gradient of the OPTIMAL value = subgradient at the optimal partition (generic points)
        if o["n_envelope"] < n // 4 and T <= 9:
            isz = [max(1, int(round(s * 4))) for s in sizes]
            Mi = int(M * 4)
            b0 = R.solve_dp(isz, p, k, Mi, v, lex=False)
            if b0["feasible"]:
                o["n_envelope"] += 1
                sg2 = R.subgradient(isz, b0["cuts"], p, k, Mi, v, 0.0)
                for nm in names:
                    if p[nm] < h:
                        continue
                    pu, pd = dict(p), dict(p)
                    pu[nm] += h
                    pd[nm] -= h
                    up = R.solve_dp(isz, pu, k, Mi, v, lex=False)["C_max"]
                    dn = R.solve_dp(isz, pd, k, Mi, v, lex=False)["C_max"]
                    fu = R.evaluate(isz, b0["cuts"], pu, k, Mi, v)["C_max"]
                    fd = R.evaluate(isz, b0["cuts"], pd, k, Mi, v)["C_max"]
                    C0_ = b0["C_max"]
                    sc = max(1.0, abs(sg2[nm]))
                    # generic = the optimal value AND the returned partition's makespan are both differentiable
                    if abs((up - C0_) / h - (C0_ - dn) / h) < 1e-4 * sc and abs((fu - C0_) / h - (C0_ - fd) / h) < 1e-4 * sc:
                        o["n_envelope_generic"] += 1
                        o["max_abs_err_envelope"] = max(o["max_abs_err_envelope"], abs((up - dn) / (2 * h) - sg2[nm]) / sc)
    # explicit discontinuity in s_j (variant V): the co-alive test s1+s2 <= M flips
    p = dict(alpha_g=0, beta_g=1, alpha_w=0, beta_w=1, tau=0)
    a = R.evaluate([2.0, 2.0, 1.0], [1, 2], p, 2, 4.0, "V")["C_max"]
    b = R.evaluate([2.0, 2.0 + 1e-9, 1.0], [1, 2], p, 2, 4.0, "V")["C_max"]
    o["size_discontinuity_example"] = dict(sizes=[2, 2, 1], cuts=[1, 2], k=2, M=4, params=p, C_at_s2_eq_2=a,
                                           C_at_s2_eq_2_plus_1e9=b, jump=b - a)
    o["seconds"] = time.time() - t0
    return o


# ------------------------------------------------------------------------------------------------
# (m) monotonicity of optimal chunk sizes, homogeneous shards
# ------------------------------------------------------------------------------------------------
def section_m(n, seed=21):
    rng = random.Random(seed)
    t0 = time.time()
    cells = {}
    smallest = {}
    for it in range(n):
        T = rng.randint(3, 13)
        rho = rng.choice([0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0])
        bg = 1.0
        bw = rho
        aw = rng.choice([0.0, 0.25, 0.5, 1.0, 2.0, 4.0]) * bw
        ag = rng.choice([0.0, 0.0, 0.25])
        tau = rng.choice([0.0, 0.0, 0.0, 0.5 * T])
        k = rng.choice([2, 3, 99])
        v = rng.choice("VF") if k != 99 else "V"
        capc = rng.choice(["none", "cap"])
        if k == 99:
            M = INF if capc == "none" else None
            if M is None:      # no arena but per-chunk cap: F with T slots
                v, k, M = "F", T, rng.randint(2, max(2, T // 2)) * T
            else:
                k = T + 1
            cell = "k=inf|%s" % capc
        else:
            if capc == "none":
                M = T * (k if v == "F" else 1)
            else:
                M = rng.randint(2, max(2, T - 1)) * (k if v == "F" else 1)
            cell = "k=%d%s|%s" % (k, v, capc)
        p = dict(alpha_g=ag, beta_g=bg, alpha_w=aw, beta_w=bw, tau=tau)
        bf = R.solve_bruteforce([1] * T, p, k, M, v, keep=10 ** 9, with_phi=False)
        if not bf["feasible"]:
            continue
        c = cells.setdefault(cell, dict(n=0, n_some_unimodal=0, n_none_unimodal=0, n_all_unimodal=0,
                                        n_some_nonincreasing_tail_only=0))
        c["n"] += 1
        uni = 0
        for cuts, _ in bf["optimal_partitions"]:
            bnd = [0] + cuts + [T]
            seq = [bnd[i + 1] - bnd[i] for i in range(len(bnd) - 1)]
            uni += int(R.is_unimodal(seq))
        if uni == 0:
            c["n_none_unimodal"] += 1
            cur = smallest.get(cell)
            if cur is None or (T, bf["n_optimal"]) < (cur["T"], cur["n_optimal"]):
                smallest[cell] = dict(T=T, params=p, k=k, M=M, variant=v, C_opt=bf["C_max"], n_optimal=bf["n_optimal"],
                                      optimal_chunk_sizes=[[b - a for a, b in zip([0] + cu, cu + [T])]
                                                           for cu, _ in bf["optimal_partitions"][:4]])
        else:
            c["n_some_unimodal"] += 1
            if uni == bf["n_optimal"]:
                c["n_all_unimodal"] += 1
    return dict(cells=cells, smallest_counterexamples=smallest, seconds=time.time() - t0)


# ------------------------------------------------------------------------------------------------
# (d) realistic scale
# ------------------------------------------------------------------------------------------------
def gen_shards(S_tot, seed, heavy=False, sigma=0.5, mean=64 * MiB, big=(1.0, 2.0), p_big=0.012):
    rng = np.random.default_rng(seed)
    mu = math.log(mean) - sigma ** 2 / 2
    out, tot = [], 0
    while tot < S_tot:
        s = int(rng.lognormal(mu, sigma))
        if heavy and rng.random() < p_big:
            s = int(rng.uniform(*big) * GiB)
        s = max(MiB, min(s, 2 * GiB))
        s = min(s, S_tot - tot)
        out.append(s)
        tot += s
    return out


def chunk_summary(sizes, cuts):
    bnd = [0] + list(cuts) + [len(sizes)]
    S = R._prefix(sizes)
    B = [(S[bnd[i + 1]] - S[bnd[i]]) / MiB for i in range(len(bnd) - 1)]
    sb = sorted(B)
    return dict(K=len(B), first6_MiB=[round(x, 1) for x in B[:6]], median_MiB=round(sb[len(sb) // 2], 1),
                last3_MiB=[round(x, 1) for x in B[-3:]], max_MiB=round(sb[-1], 1), min_MiB=round(sb[0], 1))


def section_d(quick=False):
    t0 = time.time()
    M = 2 * GiB
    # All parameters are dyadic rationals (multiples of 2^-32 s) and sizes are integer bytes, so every
    # binary64 operation in the recurrence is EXACT (< 2^45 ulps of 2^-32): ties are true ties.
    regimes = [("gather-bound", dict(alpha_g=2.0 ** -9, beta_g=1.25 / GiB, beta_w=0.5 / GiB, tau=2.0 ** -4)),   # rho = 0.4
               ("wire-bound", dict(alpha_g=2.0 ** -9, beta_g=0.25 / GiB, beta_w=1.0 / GiB, tau=2.0 ** -4))]     # rho = 4
    aws = [2.0 ** -10, 2.0 ** -5, 2.0 ** -1]
    rows = []
    kernel_secs = []
    for S_gib in ((40,) if quick else (40, 64, 85)):
        for prof in ("lognormal", "heavy"):
            sizes = gen_shards(S_gib * GiB, seed=1000 + S_gib, heavy=(prof == "heavy"))
            T = len(sizes)
            n_big = sum(1 for s in sizes if s > GiB)
            n_gt_third = sum(1 for s in sizes if 3 * s > M)
            for rname, base in regimes:
                for aw in aws:
                    p = dict(base, alpha_w=aw)
                    row = dict(S_GiB=S_gib, profile=prof, T=T, n_shards_gt_1GiB=n_big, n_shards_gt_M3=n_gt_third,
                               max_shard_MiB=round(max(sizes) / MiB, 1), regime=rname, rho=p["beta_w"] / p["beta_g"],
                               alpha_w=aw, M_GiB=2, params=dict(p, beta_g_s_per_GiB=p["beta_g"] * GiB, beta_w_s_per_GiB=p["beta_w"] * GiB))
                    lb = R.solve_flowshop(sizes, p, cap=M)
                    row["flowshop_lb"] = lb["C_max"]
                    row["trivial_lb"] = max(p["alpha_g"] * T + p["beta_g"] * sum(sizes) + p["alpha_w"] + p["beta_w"] * sizes[-1],
                                            p["alpha_g"] + p["beta_g"] * sizes[0] + p["alpha_w"] + p["beta_w"] * sum(sizes),
                                            p["tau"] + p["alpha_w"] + p["beta_w"] * sum(sizes))
                    for k in (2, 3):
                        for v in "VF":
                            t1 = time.time()
                            r = F.solve_lex(sizes, p, k, M, v)
                            dt = time.time() - t1
                            kernel_secs.append(dt)
                            key = "k%d%s" % (k, v)
                            if not r["feasible"]:
                                row[key] = dict(feasible=False)
                                continue
                            ev = R.evaluate(sizes, r["cuts"], p, k, M, v)
                            assert ev["C_max"] == r["C_max"]
                            evq = R.evaluate(sizes, r["cuts"], p, k, M, v, t_q=r["t_q_star"])
                            row[key] = dict(feasible=True, C_max=r["C_max"], t_q_star=r["t_q_star"], phi_star=r["phi_star"],
                                            C_at_tq_star=evq["C_max"], downtime=evq["C_max"] - r["t_q_star"],
                                            critical_source=ev["critical_source"],
                                            gap_to_flowshop_lb=(r["C_max"] - lb["C_max"]) / lb["C_max"],
                                            chunks=chunk_summary(sizes, r["cuts"]),
                                            chunks_primary_tiebreak=chunk_summary(sizes, r["cuts_primary"]),
                                            front_primary=r["stats_primary"]["max_front"], front_lex=r["stats"]["max_front"],
                                            transitions_primary=r["stats_primary"]["transitions"],
                                            seconds_primary_plus_lex=dt)
                    # baselines (variant V)
                    bl = {}
                    for name, cuts, kk in (("fixed_M/2_k2", R.greedy_cuts(sizes, M // 2), 2),
                                           ("fixed_M/3_k3", R.greedy_cuts(sizes, M // 3), 3),
                                           ("one_shard_per_chunk_k2", R.singleton_cuts(T), 2),
                                           ("one_shard_per_chunk_k3", R.singleton_cuts(T), 3)):
                        ev = R.evaluate(sizes, cuts, p, kk, M, "V")
                        opt = row["k%dV" % kk]["C_max"]
                        bl[name] = dict(C_max=ev["C_max"], K=ev["K"], rel_excess_over_opt_same_k=(ev["C_max"] - opt) / opt,
                                        rel_excess_over_opt_k2V=(ev["C_max"] - row["k2V"]["C_max"]) / row["k2V"]["C_max"],
                                        tq_max=ev["tq_max"])
                    row["baselines"] = bl
                    row["gain_k3_over_k2_V"] = (row["k2V"]["C_max"] - row["k3V"]["C_max"]) / row["k2V"]["C_max"]
                    if row["k2F"]["feasible"] and row["k3F"]["feasible"]:
                        row["gain_k3_over_k2_F"] = (row["k2F"]["C_max"] - row["k3F"]["C_max"]) / row["k2F"]["C_max"]
                    rows.append(row)
    # independent check of t_q*: bisection on the barrier using only the PRIMARY kernel
    chk = []
    for row in rows[:: max(1, len(rows) // 6)]:
        sizes = gen_shards(row["S_GiB"] * GiB, seed=1000 + row["S_GiB"], heavy=(row["profile"] == "heavy"))
        p = {k_: row["params"][k_] for k_ in ("alpha_g", "beta_g", "alpha_w", "beta_w", "tau")}
        for k in (2, 3):
            if row["k%dV" % k]["transitions_primary"] > 3e6:
                continue
            C = row["k%dV" % k]["C_max"]
            lo, hi = 0.0, C
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                if F.solve(sizes, p, k, M, "V", t_q=mid)["C_max"] <= C:
                    lo = mid
                else:
                    hi = mid
            chk.append(dict(S_GiB=row["S_GiB"], profile=row["profile"], regime=row["regime"], alpha_w=row["alpha_w"], k=k,
                            t_q_star_lex=row["k%dV" % k]["t_q_star"], t_q_star_bisect=lo,
                            abs_diff=abs(lo - row["k%dV" % k]["t_q_star"])))
    return dict(rows=rows, tq_bisection_check=chk, kernel_seconds_total=sum(kernel_secs),
                kernel_seconds_max=max(kernel_secs), seconds=time.time() - t0)


# ------------------------------------------------------------------------------------------------
# (e) operation counts / workspace
# ------------------------------------------------------------------------------------------------
def section_e(quick=False):
    t0 = time.time()
    M = 2 * GiB
    regimes = [("gather-bound", dict(alpha_g=2.0 ** -9, beta_g=1.25 / GiB, alpha_w=2.0 ** -5, beta_w=0.5 / GiB, tau=2.0 ** -4)),
               ("wire-bound", dict(alpha_g=2.0 ** -9, beta_g=0.25 / GiB, alpha_w=2.0 ** -5, beta_w=1.0 / GiB, tau=2.0 ** -4))]
    Ts = (1024, 2048) if quick else (1024, 2048, 4096, 8192, 16384, 32768)
    rows = []
    base = gen_shards(2600 * GiB, seed=4242)[:32768] if not quick else gen_shards(200 * GiB, seed=4242)[:2048]
    assert len(base) >= Ts[-1]
    prev = {}
    for T in Ts:
        sizes = base[:T]
        for rname, p in regimes:
            for k in (2, 3):
                for v in "VF":
                    for lex in (0, 1):
                        key = (rname, k, v, lex)
                        pv = prev.get(key)
                        est = pv["seconds"] * T / pv["T"] if pv else 0.0
                        if est > 10.0:
                            # modelled: linear in T (window w is T-independent for a stationary shard profile)
                            sc = T / pv["T"]
                            rows.append(dict(T=T, regime=rname, k=k, variant=v, lex=bool(lex), measured=False,
                                             transitions=int(pv["transitions"] * sc), dom_cmp=int(pv["dom_cmp"] * sc),
                                             tuples=int(pv["tuples"] * sc), workspace_bytes=int(pv["workspace_bytes"] * sc),
                                             max_front=pv["max_front"], seconds=pv["seconds"] * sc, states=int(pv["states"] * sc)))
                            continue
                        Cp = prev[(rname, k, v, 0)]["C_max"] if (lex and prev[(rname, k, v, 0)]["T"] == T) else INF
                        if lex and Cp == INF:
                            Cp = F.solve(sizes, p, k, M, v)["C_max"]
                        t1 = time.time()
                        r = F.solve(sizes, p, k, M, v, lex=bool(lex), C_prune=Cp)
                        dt = time.time() - t1
                        st = r["stats"]
                        row = dict(T=T, regime=rname, k=k, variant=v, lex=bool(lex), measured=True,
                                   transitions=st["transitions"], dom_cmp=st["dom_cmp"], tuples=st["tuples"],
                                   workspace_bytes=st["workspace_bytes"], max_front=st["max_front"], seconds=dt,
                                   states=st["states"], C_max=r["C_max"], K=len(r["cuts"]) + 1)
                        rows.append(row)
                        prev[key] = row
    # small-T guard: Python brute force vs Python DP wall-clock and op counts
    guard = []
    rng = random.Random(1)
    for T in range(2, 15):
        tb = td = 0.0
        nb = nd = 0
        reps = 6 if T <= 10 else 2
        for _ in range(reps):
            sizes = [rng.randint(1, 16) for _ in range(T)]
            p = dict(alpha_g=0.1, beta_g=1.0, alpha_w=2.0, beta_w=rng.choice([0.5, 2.0]), tau=1.0)
            Mx = sum(sizes)
            t1 = time.perf_counter()
            b = R.solve_bruteforce(sizes, p, 2, Mx, "V")
            tb += time.perf_counter() - t1
            t1 = time.perf_counter()
            d = R.solve_dp(sizes, p, 2, Mx, "V", lex=False)
            td += time.perf_counter() - t1
            assert b["C_max"] == d["C_max"]
            nb += (1 << T) - 1
            nd += d["stats"]["transitions"]
        guard.append(dict(T=T, bruteforce_nodes=nb // reps, dp_transitions=nd // reps,
                          bruteforce_us=1e6 * tb / reps, dp_us=1e6 * td / reps))
    return dict(rows=rows, small_T_guard=guard, seconds=time.time() - t0,
                note="window w = max #shards with sum <= M (about 32-60 for 64 MiB lognormal shards, M = 2 GiB)")



# ------------------------------------------------------------------------------------------------
# markdown rendering of the main tables (python3 run_bench.py --tables)
# ------------------------------------------------------------------------------------------------
def render_tables(res):
    L = []
    P = L.append
    if "c_r4_bruteforced" in res:
        for key, ttl in (("c_r4_bruteforced", None), ("c_r4", "large")):
            t = res[key] if ttl is None else res[key][ttl]
            P("\n**R4 -- %s**\n" % t["label"])
            P("| regime | n | V: k=3 strictly better | V: mean / max rel. gain | F: both feasible | F: k=3 better | F: k=2 better | F: max gain k=3 / k=2 | F: k=3 infeasible, k=2 feasible |")
            P("|---|---|---|---|---|---|---|---|---|")
            for name, o in t["table"].items():
                P("| %s | %d | %d (%.1f%%) | %.2f%% / %.2f%% | %d | %d | %d | %.1f%% / %.1f%% | %d |" % (
                    name.replace("|", " / "), o["n"], o["V_k3_strict_wins"], 100.0 * o["V_k3_strict_wins"] / max(1, o["V_n"]),
                    100 * o["V_gain_mean_when_win"], 100 * o["V_gain_max"], o["F_n_both_feasible"], o["F_k3_strict_wins"],
                    o["F_k2_strict_wins"], 100 * o["F_k3_gain_max"], 100 * o["F_k2_gain_max"], o["F_k3_infeasible_k2_feasible"]))
    if "c_r4" in res:
        P("\n**Fluid refinement (homogeneous shards, S fixed, exact dyadic data): relative gain of k=3 over k=2**\n")
        P("| regime | alpha_w/(beta_w S) | M | " + " | ".join("T=%d" % t for t in (12, 24, 48, 96, 192, 384)) + " |")
        P("|---|---|---|" + "---|" * 6)
        for row in res["c_r4"]["fluid_refinement"]:
            for nm, fld in (("V gain", "gain_V"), ("V gain / shard gather time", "gain_V_in_shard_gather_times"), ("F gain", "gain_F"),
                            ("k=2 V gap to flow-shop LB", "gap_k2V_to_flowshop_lb")):
                cells = []
                for x in row["by_T"]:
                    v = x[fld]
                    cells.append("n/a" if v is None else ("%.2f" % v if "shard" in fld else "%.2f%%" % (100 * v)))
                cells += ["-"] * (6 - len(cells))
                P("| %s: %s | %.4g | %s | %s |" % (row["regime"], nm, row["alpha_w_over_bwS"], row["M"], " | ".join(cells)))
    if "d_realistic" in res:
        d = res["d_realistic"]
        P("\n**Realistic scale (M = 2 GiB), exact optimum, variant V unless stated; times in seconds**\n")
        P("| S GiB | profile | T | regime | alpha_w | C* k=2 | K | t_q* | phi* | gap to flow-shop LB | k=3 V gain | C* k=2 F | C* k=3 F | fixed M/2 (k=2) | fixed M/3 (k=3) | 1 shard/chunk k=2 | 1 shard/chunk k=3 |")
        P("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in d["rows"]:
            a, bl = r["k2V"], r["baselines"]
            f = lambda x: ("%+.2f%%" % (100 * (x["C_max"] / a["C_max"] - 1))) if x["feasible"] else "infeasible"
            P("| %d | %s | %d | %s | %.4g | %.4f | %d | %.3f | %.4f | %.3f%% | %.4f%% | %s | %s | +%.2f%% | +%.2f%% | +%.1f%% | %+.1f%% |" % (
                r["S_GiB"], r["profile"], r["T"], r["regime"], r["alpha_w"], a["C_max"], a["chunks"]["K"], a["t_q_star"], a["phi_star"],
                100 * a["gap_to_flowshop_lb"], 100 * r["gain_k3_over_k2_V"], f(r["k2F"]), f(r["k3F"]),
                100 * bl["fixed_M/2_k2"]["rel_excess_over_opt_k2V"], 100 * bl["fixed_M/3_k3"]["rel_excess_over_opt_k2V"],
                100 * bl["one_shard_per_chunk_k2"]["rel_excess_over_opt_k2V"], 100 * bl["one_shard_per_chunk_k3"]["rel_excess_over_opt_k2V"]))
        P("\n**Chunk-size sequences (MiB) of the exact optimum, S = 64 GiB** (lex = max-t_q tie-break, prim = first optimum found)\n")
        P("| profile | regime | alpha_w | k | tie-break | K | first 6 | median | last 3 | max front prim/lex | kernel s |")
        P("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in d["rows"]:
            if r["S_GiB"] != 64:
                continue
            for key in ("k2V", "k3V"):
                x = r[key]
                for nm, c in (("lex", x["chunks"]), ("prim", x["chunks_primary_tiebreak"])):
                    P("| %s | %s | %.4g | %s | %s | %d | %s | %.0f | %s | %d/%d | %.2f |" % (
                        r["profile"], r["regime"], r["alpha_w"], key[1], nm, c["K"], " ".join("%.0f" % v for v in c["first6_MiB"]),
                        c["median_MiB"], " ".join("%.0f" % v for v in c["last3_MiB"]), x["front_primary"], x["front_lex"],
                        x["seconds_primary_plus_lex"]))
    if "e_complexity" in res:
        e = res["e_complexity"]
        P("\n**DP kernel operation counts / workspace (lognormal 64 MiB shards, M = 2 GiB; `model` = linear extrapolation)**\n")
        P("| T | regime | config | objective | measured? | transitions | dominance cmps | tuples | workspace bytes | max front | seconds |")
        P("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in e["rows"]:
            if r["variant"] == "F" and r["T"] not in (1024, 32768):
                continue
            P("| %d | %s | k=%d %s | %s | %s | %.3g | %.3g | %.3g | %.3g | %d | %.3f |" % (
                r["T"], r["regime"], r["k"], r["variant"], "lex" if r["lex"] else "primary", "measured" if r["measured"] else "model",
                r["transitions"], r["dom_cmp"], r["tuples"], r["workspace_bytes"], r["max_front"], r["seconds"]))
        P("\n**Small-T guard: Python brute force vs Python DP (k=2, V, uncapped)**\n")
        P("| T | brute-force nodes | DP transitions | brute force us | DP us |")
        P("|---|---|---|---|---|")
        for g in e["small_T_guard"]:
            P("| %d | %d | %d | %.0f | %.0f |" % (g["T"], g["bruteforce_nodes"], g["dp_transitions"], g["bruteforce_us"], g["dp_us"]))
    return "\n".join(L)

# ------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--sections", default="abcfgmde")
    ap.add_argument("--out", default=os.path.join(HERE, "results.json"))
    ap.add_argument("--tables", action="store_true", help="print markdown tables from results.json and exit")
    a = ap.parse_args()
    if a.tables:
        print(render_tables(json.load(open(a.out))))
        return
    F.build()
    res = {}
    if os.path.exists(a.out):
        try:
            res = json.load(open(a.out))
        except Exception:
            res = {}
    q = a.quick
    T0 = time.time()
    if "a" in a.sections:
        sa, r4 = section_a(60 if q else 1500)
        res["a_agreement"] = sa
        res["c_r4_bruteforced"] = r4_table([r for r in r4], "brute-forced instances of section a (T <= 14)")
        print("a", sa["n_instances"], "mismatches", len(sa["mismatches"]), "%.1fs" % sa["seconds"], flush=True)
    if "b" in a.sections:
        res["b_r1"] = section_b(200 if q else 3000)
        res["b2_nonfifo_probe"] = section_b2(30 if q else 400)
        print("b", res["b_r1"]["n_trials"], "decreased", res["b_r1"]["n_delay_decreased"],
              "nonfifo wins", res["b2_nonfifo_probe"]["n_nonfifo_beats_fifo_opt"], flush=True)
    if "c" in a.sections:
        res["c_r4"] = section_c(100 if q else 2500)
        print("c %.1fs" % res["c_r4"]["seconds"], flush=True)
    if "f" in a.sections:
        res["f_flowshop"] = section_f(200 if q else 2000)
        print("f %.1fs" % res["f_flowshop"]["seconds"], flush=True)
    if "g" in a.sections:
        res["g_r5_subgradient"] = section_g(100 if q else 1500)
        print("g %.1fs" % res["g_r5_subgradient"]["seconds"], flush=True)
    if "m" in a.sections:
        res["m_monotonicity"] = section_m(150 if q else 3000)
        print("m %.1fs" % res["m_monotonicity"]["seconds"], flush=True)
    if "d" in a.sections:
        res["d_realistic"] = section_d(q)
        print("d %.1fs" % res["d_realistic"]["seconds"], flush=True)
    if "e" in a.sections:
        res["e_complexity"] = section_e(q)
        print("e %.1fs" % res["e_complexity"]["seconds"], flush=True)
    res["meta"] = dict(os_cpu_count=os.cpu_count(), spec_usable_cores=2, threads_used=1, python=sys.version.split()[0],
                       quick=q, total_seconds_last_run=time.time() - T0,
                       note="2 shared cores, other coordinators running concurrently; timings indicative only")
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1, default=float)
    print("wrote", a.out, "%.1fs" % (time.time() - T0))


if __name__ == "__main__":
    main()
