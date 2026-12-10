#!/usr/bin/env python3
"""
Builds benchmarks/b1_minimax/npr_chains.json: noise-penalised greedy chains for theorem B1.

  rigorous   : chains certified with the deterministic bounds of Lemma H / Lemma R (w = sqrt(m)),
               for both evaluation schemes, small/medium sizes.
  classical  : noise-free greedy Remez chains (the Polar-Express recursion), upper-anchored gauge.
  horizon    : certified window [rho_minus, rho_plus] and floor for both schemes vs ups = w * u.

Usage:  OMP_NUM_THREADS=1 python benchmarks/b1_minimax/build_npr_chains.py [--omega W ...]
"""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "verify"))

import numpy as np  # noqa: E402
from b1_engine import design_chain, U187  # noqa: E402
from b1_npr import solve_stage, solve_stage_sr, progress_interval  # noqa: E402

OUT = Path(__file__).resolve().parent / "npr_chains.json"


def sr_window(ups, d=5):
    """Certified window of scheme S_R in the first-order model: smallest rho with Psi_R(rho) > rho
    (bisection) and the fixed point reached from rho = 0.5 (floor)."""
    def progress(rho):
        st = solve_stage_sr(rho, d=d, ups=ups)
        return st is not None and st["r_lo"] > rho
    lo, hi = ups, 0.5
    if not progress(hi):
        return None
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if progress(mid):
            hi = mid
        else:
            lo = mid
    rho_minus = hi
    rho = 0.5
    for _ in range(30):
        st = solve_stage_sr(rho, d=d, ups=ups)
        if st is None or st["r_lo"] <= rho * (1 + 1e-13):
            break
        rho = st["r_lo"]
    return rho_minus, rho


def main():
    t0 = time.time()
    data = {"u": U187, "note": "u = 2^-8 is the unit roundoff of round-to-nearest (1,8,7)",
            "rigorous": [], "calibrated": [], "classical": [], "horizon": []}
    for (m, n, rho0) in [(8, 32, 0.2), (16, 64, 0.1), (16, 64, 0.2), (32, 128, 0.2), (64, 256, 0.3),
                         (32, 32, 0.25)]:
        for scheme in ("SH", "SR"):
            ch = design_chain(rho0, 6, m, n, scheme=scheme)
            data["rigorous"].append(ch)
            print(f"rigorous {scheme} m={m} n={n} rho0={rho0}: T={len(ch['stages'])} eps={ch['eps']}", flush=True)
    omegas = [float(a) for a in sys.argv[1:] if not a.startswith("-")] or [0.5]
    for omega in omegas:
        for (m, n, rho0) in [(64, 512, 0.05), (128, 1024, 0.05), (128, 1024, 0.02), (256, 2048, 0.02)]:
            for scheme in ("SH", "SR"):
                ch = design_chain(rho0, 7, m, n, scheme=scheme, omega=omega)
                data["calibrated"].append(ch)
                print(f"calibrated w={omega} {scheme} m={m} n={n} rho0={rho0}: T={len(ch['stages'])} eps={ch['eps']}", flush=True)
    for rho0 in (1e-1, 1e-2, 1e-3):
        for d in (3, 5, 7):
            rho, stages = rho0, []
            for t in range(7):
                st = solve_stage(rho, d=d)
                stages.append({"rho_in": rho, "coeffs": st["coeffs"], "r_lo": st["r_lo"], "r_up": st["r_up"],
                               "eps": (1 - st["r_lo"]) / (1 + st["r_lo"])})
                rho = st["r_lo"]
                if 1 - rho < 1e-15:
                    break
            data["classical"].append({"rho0": rho0, "d": d, "stages": stages})
    for k in (4, 5, 6, 7, 8, 9, 10, 12, 16, 20, 24):
        ups = 2.0 ** -k
        row = {"log2_ups": -k, "ups": ups}
        pi = progress_interval(ups, [0.0, 4.0, 8.0])
        if pi is not None:
            row["SH"] = {"rho_minus": pi[0], "rho_plus": pi[1], "kappa_cert": 1 / pi[0],
                         "eps_floor": (1 - pi[1]) / (1 + pi[1])}
        else:
            row["SH"] = None
        wr = sr_window(ups)
        row["SR"] = None if wr is None else {"rho_minus": wr[0], "rho_plus": wr[1], "kappa_cert": 1 / wr[0],
                                               "eps_floor": (1 - wr[1]) / (1 + wr[1])}
        data["horizon"].append(row)
        print("horizon", row, flush=True)
    OUT.write_text(json.dumps(data, indent=1) + "\n")
    print("wrote", OUT, "in %.1fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
