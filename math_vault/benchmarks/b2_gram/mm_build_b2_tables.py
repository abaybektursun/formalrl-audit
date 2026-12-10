#!/usr/bin/env python3
"""Builder for the B2 minimax-side tables (horizons, schedules, FLOPs/workspace/wire, crossover, dispatch).
Writes b2_tables.json next to this file.  Run:  OMP_NUM_THREADS=1 python build_b2_tables.py"""
import json
import math
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "verify"))

import numpy as np  # noqa: E402
import b1_npr  # noqa: E402
from b2_gram import (U, gram_squares, gram_cost_partial, best_schedule, stages_needed, flops_rect, flops_gram,  # noqa: E402
                     crossover_ratio, workspace_bytes, wire_scalars, kappa_lower_bound_any, kappa_horizon,
                     spectrum, gram_R1, gram_R2, gram_R4, orth_err, D0_term)

OUT = {}
t0 = time.time()
SIZES = (1024, 2048, 4096, 8192, 16384, 32768)
KAPPAS = (16, 64, 256, 1024)
P = 4

# ---------------------------------------------------------------- 1. measured c_G (binary32 contraction A_0, F)
cg = {"R1": 0.0, "R2": 0.0, "R4": 0.0, "theta": 0.0}
cgE = {"R1": 0.0, "R2": 0.0, "R4": 0.0}
for m in (64, 128, 256):
    for kappa in (64.0, 256.0, 1024.0):
        T, ch, rh, E = stages_needed(1 / kappa, 1e-6, 5)
        for spec in ("log", "half", "one"):
            rng = np.random.default_rng(m + int(kappa) + len(spec))
            sig = spectrum(spec, m, kappa)
            Um, _ = np.linalg.qr(rng.standard_normal((m, m)))
            V, _ = np.linalg.qr(rng.standard_normal((4 * m, m)))
            X0 = (Um * sig) @ V.T
            A0 = X0 @ X0.T
            A0 = (A0 + A0.T) / 2
            A0f = np.matmul(X0.astype(np.float32), X0.T.astype(np.float32), dtype=np.float32).astype(np.float64)
            lam, Ue = np.linalg.eigh(A0)
            cg["theta"] = max(cg["theta"], D0_term(A0, A0f, Ue, lam) / (U["F"] * kappa ** 2))
            for rep, fn in (("R1", lambda: gram_R1(A0f, ch, "F")), ("R2", lambda: gram_R2(A0f, ch, "F")),
                            ("R4", lambda: gram_R4(A0f, ch, "F", rh))):
                cg[rep] = max(cg[rep], (orth_err(fn(), A0) - 2 * E) / (U["F"] * kappa ** 2))
for m in (64, 128):
    for kappa in (2.0, 4.0, 8.0, 16.0):
        T, ch, rh, E = stages_needed(1 / kappa, 1e-6, 5)
        for spec in ("log", "half", "one"):
            rng = np.random.default_rng(7 * m + int(kappa) + len(spec))
            sig = spectrum(spec, m, kappa)
            Um, _ = np.linalg.qr(rng.standard_normal((m, m)))
            A0 = (Um * sig ** 2) @ Um.T
            A0 = (A0 + A0.T) / 2
            for rep, fn in (("R1", lambda: gram_R1(A0, ch, "E")), ("R2", lambda: gram_R2(A0, ch, "E")),
                            ("R4", lambda: gram_R4(A0, ch, "E", rh))):
                cgE[rep] = max(cgE[rep], (orth_err(fn(), A0) - 2 * E) / (U["E"] * kappa ** 2))
OUT["c_G_binary32"] = cg
OUT["c_G_engine"] = cgE
print("measured c_G (binary32, worst over m in {64,128,256}, kappa in {64,256,1024}, 3 spectra):", cg)
print("measured c_G (engine,   worst over m in {64,128}, kappa in {2,4,8,16}, 3 spectra):", cgE)

# ---------------------------------------------------------------- 2. horizons
hz = []
cF = max(cg["R2"], cg["R4"])
for eps in (0.05, 1e-2, 1e-3):
    row = {"eps": eps,
           "LB_any_engine": kappa_lower_bound_any(U["E"], eps),
           "LB_any_split2": kappa_lower_bound_any(2.0 ** -16, eps),
           "LB_any_binary32": kappa_lower_bound_any(U["F"], eps),
           "ach_engine_R2": kappa_horizon(U["E"], eps, c_eff=max(cgE["R2"], 1e-9), eps_chain=0.1 * eps),
           "ach_binary32_R2": kappa_horizon(U["F"], eps, c_eff=cF, eps_chain=0.1 * eps),
           "ach_binary32_R1": kappa_horizon(U["F"], eps, c_eff=cg["R1"], eps_chain=0.1 * eps)}
    hz.append(row)
    print("horizon", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()})
OUT["horizons"] = hz

# ---------------------------------------------------------------- 3. schedules (n/m = 4 cost units of m^3)
nm = 4
rect_cost = lambda degs, final: sum(4 * nm + 2 * ((d - 1) // 2 - 1) for d in degs)   # noqa: E731
gram_cost = lambda degs, final: 4 * nm + 2 * gram_cost_partial(degs, final)           # noqa: E731
sched = []
for kappa in KAPPAS:
    for eps in (1e-2, 1e-3):
        T, ch, rh, E = stages_needed(1 / kappa, eps, 5)
        g = best_schedule(1 / kappa, eps, gram_cost, degset=(3, 5, 7, 9), Tmax=8, max_nodes=600)
        r = best_schedule(1 / kappa, eps, rect_cost, degset=(3, 5, 7, 9), Tmax=8, max_nodes=600)
        row = {"kappa": kappa, "eps_chain": eps, "T_quintic": T, "eps_quintic": E,
               "squares_quintic": gram_squares([5] * T),
               "gram_seq": list(g[1]), "gram_squares": gram_squares(g[1]), "gram_eps": g[2], "gram_m3": g[0],
               "rect_seq": list(r[1]), "rect_m3": r[0], "rect_eps": r[2],
               "gram_quintic_m3": gram_cost([5] * T, True), "rect_quintic_m3": rect_cost([5] * T, True)}
        sched.append(row)
        print("sched", row)
OUT["schedules"] = sched

# NPR check: R2 noise functional eta_rel = omega u32 kappa changes nothing for eps >= 1e-4
npr = []
for kappa in KAPPAS:
    for om in (1.0, math.sqrt(8192)):
        eta = om * U["F"] * kappa
        for eps in (1e-2, 1e-3):
            Tc = stages_needed(1 / kappa, eps, 5)[0]
            Tn = None
            for T in range(1, 12):
                st, e = b1_npr.greedy_chain(1 / kappa, T, d=5, eta_rel=eta)
                if e is not None and e <= eps:
                    Tn = T
                    break
            npr.append({"kappa": kappa, "omega": om, "eta": eta, "eps": eps, "T_classical": Tc, "T_npr": Tn})
OUT["npr_check"] = npr
print("npr", npr)

# ---------------------------------------------------------------- 4. FLOP / workspace / wire tables
tab = []
for kappa in KAPPAS:
    s = next(x for x in sched if x["kappa"] == kappa and x["eps_chain"] == 1e-3)
    Tq = s["T_quintic"]
    for N in SIZES:
        m, n = N // 4, N
        fr_q = flops_rect(m, n, [5] * Tq)
        fg_q = flops_gram(m, n, [5] * Tq)
        fr_b = flops_rect(m, n, s["rect_seq"])
        fg_b = flops_gram(m, n, s["gram_seq"])
        # per-worker critical path, column sharding over P, m x m work replicated
        pw_r = sum(4 * m * m * n / P + 2 * ((d - 1) // 2 - 1) * m ** 3 for d in s["rect_seq"])
        pw_g = 4 * m * m * n / P + 2 * m ** 3 * gram_squares(s["gram_seq"])
        tab.append({"kappa": kappa, "N": N, "m": m, "n": n, "T_quintic": Tq,
                    "rect_quintic": fr_q, "gram_quintic": fg_q, "rect_best": fr_b, "gram_best": fg_b,
                    "perworker_rect_best": pw_r, "perworker_gram_best": pw_g,
                    "ws_rect": workspace_bytes(m, n, "rect"), "ws_gram_R1": workspace_bytes(m, n, "gram_R1"),
                    "ws_gram_R2": workspace_bytes(m, n, "gram_R2"),
                    "wire_rect": wire_scalars(m, len(s["rect_seq"]), "rect", P), "wire_gram": wire_scalars(m, 0, "gram", P)})
OUT["flops"] = tab

# ---------------------------------------------------------------- 5. crossover
OUT["crossover"] = {f"T={T},q={q},mu={mu},P={Pp},rep={rp}": crossover_ratio(T, q, mu=mu, P=Pp, replicated=rp)
                    for T in (4, 6, 8) for q in (2,) for mu in (1.0, 3.0, 6.0) for Pp, rp in ((1, False), (4, True))}
print("crossover", OUT["crossover"])
OUT["build_seconds"] = time.time() - t0
json.dump(OUT, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "b2_tables.json"), "w"), indent=1)
print("done", time.time() - t0)
