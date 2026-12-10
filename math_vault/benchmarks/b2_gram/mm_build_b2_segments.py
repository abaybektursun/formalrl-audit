#!/usr/bin/env python3
"""Segmented Gram scheme: measured spreads per segment, minimal chains, FLOP tables.  Writes b2_segments.json."""
import json
import math
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "verify"))
import numpy as np  # noqa: E402
import b2_gram as G  # noqa: E402
from b2_segments import (u, segment1, segment_polish, spread, best_polish, centred_squares)  # noqa: E402

t0 = time.time()
OUT = {"runs": [], "chains": [], "flops": []}
nm = 4
gram_cost = lambda degs, final: 4 * nm + 2 * G.gram_cost_partial(degs, final)   # noqa: E731


def seg1_chain(kappa, eps1):
    return G.best_schedule(1.0 / kappa, eps1, gram_cost, degset=(3, 5, 7, 9), Tmax=8, max_nodes=400)


def mk(m, n, kappa, spec, seed):
    rng = np.random.default_rng(seed)
    sig = G.spectrum(spec, m, kappa)
    U_, _ = np.linalg.qr(rng.standard_normal((m, m)))
    V, _ = np.linalg.qr(rng.standard_normal((n, m)))
    return ((U_ * sig) @ V.T).astype(np.float32)


# ------------------------------------------------------------- measured segment spreads
for m in (64, 128, 256):
    for kappa in (16.0, 64.0, 128.0, 256.0):
        eps1 = min(0.25 * u * kappa, 0.1)
        c1 = seg1_chain(kappa, eps1)
        for spec in ("log", "half"):
            X0 = mk(m, 4 * m, kappa, spec, m + int(kappa) + len(spec))
            X1, S1, E1 = segment1(X0, kappa, eps1, list(c1[1]))
            s1 = spread(X1)
            row = {"m": m, "kappa": kappa, "spec": spec, "eps1": eps1, "seg1_degs": list(c1[1]), "S1": S1,
                   "s1": s1, "s1_over_ukappa": s1 / (u * kappa)}
            if s1 < 0.7:
                for pm in ("F", "E"):
                    sin2 = min(1.5 * s1 + 2 * u, 0.9)
                    p2 = best_polish(sin2, 0.1 * u * sin2)
                    X2, S2, _ = segment_polish(X1, sin2, 0, pm, degs=list(p2[1]))
                    s2 = spread(X2)
                    sin3 = max(3 * s2, 2 * u) if np.isfinite(s2) else 0.9
                    p3 = best_polish(sin3, 1e-7)
                    X3, S3, _ = segment_polish(X2, sin3, 0, pm, degs=list(p3[1]))
                    s3 = spread(X3)
                    row.update({f"seg2_degs_{pm}": list(p2[1]), f"S2_{pm}": S2, f"s2_{pm}": s2,
                                f"seg3_degs_{pm}": list(p3[1]), f"S3_{pm}": S3, f"s3_{pm}": s3})
            OUT["runs"].append(row)
            print({k: (round(v, 7) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)

# ------------------------------------------------------------- design chains per kappa (omega_W = 0.5 design value)
for kappa in (16, 64, 256, 1024):
    for omW in (0.5, 1.0):
        d1 = omW * u * kappa
        row = {"kappa": kappa, "omega_W": omW, "delta1_round": d1}
        if d1 >= 0.5:
            row["feasible"] = False
            OUT["chains"].append(row)
            continue
        eps1 = 0.25 * d1
        c1 = seg1_chain(kappa, eps1)
        s1 = 2 * c1[2] + d1 + 0.5 * u                     # + rn(X_1)
        p2 = best_polish(s1, 0.1 * 0.5 * u * s1)
        s2 = 0.5 * u * (s1) + 2 * p2[2]                   # measured law s2 ~ 0.3..0.5 u s1
        p3 = best_polish(max(s2 + 0.5 * u, 2 * u), 1e-7)
        row.update({"feasible": True, "eps1": eps1, "seg1_degs": list(c1[1]), "S1": G.gram_squares(c1[1]),
                    "s1_design": s1, "seg2_degs": list(p2[1]), "S2": p2[0], "s2_model": s2,
                    "seg3_degs": list(p3[1]), "S3": p3[0]})
        OUT["chains"].append(row)
        print("chain", row, flush=True)

# ------------------------------------------------------------- FLOPs: K-segment Gram vs rectangular at matched error
for row in OUT["chains"]:
    if not row.get("feasible") or row["omega_W"] != 0.5:
        continue
    kappa = row["kappa"]
    T_r2 = G.stages_needed(1.0 / kappa, 1e-4, 5)[0]      # matched to s2 ~ 1e-4 .. 2e-5
    T_r3 = G.stages_needed(1.0 / kappa, 2e-6, 5)[0]      # matched to s3 ~ 2e-6 (B1 S_R floor ~ upsilon^2)
    for N in (1024, 2048, 4096, 8192, 16384, 32768):
        m, n = N // 4, N
        f_g2 = 4 * 2 * m * m * n + 2 * m ** 3 * (row["S1"] + row["S2"])
        f_g3 = 6 * 2 * m * m * n + 2 * m ** 3 * (row["S1"] + row["S2"] + row["S3"])
        f_r2 = T_r2 * (4 * m * m * n + 2 * m ** 3)
        f_r3 = T_r3 * (4 * m * m * n + 2 * m ** 3)
        OUT["flops"].append({"kappa": kappa, "N": N, "gram2": f_g2, "rect_T_for_1e-4": T_r2, "rect2": f_r2,
                             "gram3": f_g3, "rect_T_for_2e-6": T_r3, "rect3": f_r3,
                             "wire_gram2": 2 * 2 * 3 * m * (m + 1) // 2, "wire_rect2": T_r2 * 2 * 3 * m * (m + 1) // 2})
OUT["seconds"] = time.time() - t0
json.dump(OUT, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "b2_segments.json"), "w"), indent=1)
print("done", OUT["seconds"])
