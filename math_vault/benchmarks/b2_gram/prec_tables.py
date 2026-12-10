"""Gate-3 tables for B2 (m = N/4, n = N, P = 4) + model horizons.  Usage: python tables.py"""
import json, math, sys
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))), "verify"))
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import b2_prec as B

NS = [1024, 2048, 4096, 8192, 16384, 32768]
TGTS = [0.05, 1e-2, 2 ** -8]
SCHEMES = [("G1-plain", None), ("T1-oza", (1, "ozaki_centred")), ("T2-cen", (2, "centred")),
           ("T2-oza", (2, "ozaki_centred")), ("T3-cen", (3, "centred"))]

def model_eps(name, kappa, n):
    f = 0.5 * B.U32 * math.sqrt(n)
    if name == "G1-plain":
        return 2 * 0.5 * B.U * kappa                      # measured law 2 omega u kappa, omega ~ 0.5
    S, how = dict(SCHEMES)[name]
    segs, eps = B.design_tikhonov(1.0 / kappa, S, om_W=1.0, f_gram=f, how_last=how)
    return eps

def model_horizon(name, n, tgt):
    h = 0.0
    for lk in np.arange(1, 24.01, 0.25):
        if model_eps(name, 2.0 ** lk, n) <= tgt: h = lk
        else: break
    return h

def stage_counts(name, kappa, n):
    if name == "G1-plain":
        return [len(B.full_chain(1.0 / kappa)[0])]
    S, how = dict(SCHEMES)[name]
    f = 0.5 * B.U32 * math.sqrt(n)
    segs, eps = B.design_tikhonov(1.0 / kappa, S, om_W=1.0, f_gram=f, how_last=how)
    return [len(B.full_chain(math.sqrt(((0.9 * sg["r_in"]) ** 2 + sg["mu"]) / (1 + sg["mu"])))[0]) for sg in segs]

def costs(name, N, kappa, P=4):
    m, n = N // 4, N
    ks = stage_counts(name, kappa, n)
    how = "plain" if name == "G1-plain" else dict(SCHEMES)[name][1]
    R = F = 0
    for i, k in enumerate(ks):
        hw = how if i == len(ks) - 1 else "centred"
        r, f = B.segment_cost(m, n, k, hw)
        R += r; F += f
    return dict(rect=R, flops=F, ks=ks, ws=B.workspace_bytes(m, n, how), wire=B.wire_scalars(m, len(ks), P),
                wire_bcast=B.wire_scalars(m, len(ks), P, broadcast_W=True, n_rect_W=2 if "oza" in name else 1))

def rc_costs(N, kappa, P=4):
    m, n = N // 4, N
    T = len(B.full_chain(1.0 / kappa, 1e-6)[0]) + 1                 # noise-free greedy depth + 1 guard stage
    r, f = B.rect_stage_cost(m, n)
    return dict(rect=2 * T, flops=T * f, ks=[1] * T, ws=4 * (2 * m * n + 3 * m * m), wire=T * 2 * (P - 1) * m * (m + 1) // 2,
                wire_bcast=T * 2 * (P - 1) * m * (m + 1) // 2)

if __name__ == "__main__":
    out = {"horizon": {}, "cost": {}}
    print("MODEL horizons log2(kappa_max) (omega_W = 1, f_gram = 0.5 u32 sqrt(n)), n = N")
    print("scheme    " + "".join(f"  N={N:<6d}" for N in NS))
    for name, _ in SCHEMES:
        for tgt in TGTS:
            hs = [model_horizon(name, N, tgt) for N in NS]
            out["horizon"][f"{name}@{tgt:.4g}"] = hs
            print(f"{name:8s} {tgt:<8.4g}" + "".join(f"  {h:8.2f}" for h in hs))
    for kappa in (2.0 ** 6, 2.0 ** 10, 2.0 ** 14):
        print(f"\nCOSTS at kappa = 2^{int(math.log2(kappa))}: rect products / total GFLOP / workspace MB / wire Mscalars (replicated W)")
        print("N       m      " + "".join(f"{nm:>30s}" for nm in ["RC"] + [s for s, _ in SCHEMES]))
        for N in NS:
            row = f"{N:<7d} {N//4:<6d}"
            rc = rc_costs(N, kappa)
            out["cost"][f"RC@{N}@{kappa}"] = rc
            row += f"  {rc['rect']:3d} {rc['flops']/1e9:9.2f} {rc['ws']/1e6:7.1f} {rc['wire']/1e6:7.2f}"
            for nm, _ in SCHEMES:
                c = costs(nm, N, kappa)
                out["cost"][f"{nm}@{N}@{kappa}"] = c
                row += f"  {c['rect']:3d} {c['flops']/1e9:9.2f} {c['ws']/1e6:7.1f} {c['wire']/1e6:7.2f}"
            print(row)
        print("stage counts:", {nm: costs(nm, 1024, kappa)["ks"] for nm, _ in SCHEMES}, "RC T =", len(rc_costs(1024, kappa)["ks"]))
    json.dump(out, open(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "prec_tables.json"), "w"), default=float, indent=0)
