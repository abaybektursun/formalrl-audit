"""Measured orthogonality error of Gram-space schemes vs the rectangular chain (engine simulation).
Usage: python run_schemes.py [m] [n]"""
import json, math, sys, time
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))), "verify"))
import numpy as np
import b2_prec as B

m = int(sys.argv[1]) if len(sys.argv) > 1 else 64
n = int(sys.argv[2]) if len(sys.argv) > 2 else 4 * m
f_gram = 0.5 * B.U32 * math.sqrt(n)
KW = dict(c_W=0.75, f_gram=f_gram, om_X=2.0 / math.sqrt(n), calibrated=True)
SCHEMES = {  # name: (S or 'rect', contraction)
    "G1-plain": (1, "plain"), "G1-ozaki": (1, "ozaki"), "G1-ozc": (1, "ozaki_centred"),
    "G2-plain": (2, "plain"), "G2-centred": (2, "centred"), "G3-centred": (3, "centred"), "G4-centred": (4, "centred"),
    "RC-centred": ("rect", "centred"), "RC-plain": ("rect", "plain"),
}

def make_X(rng, sp, kappa):
    X0 = B.spec_matrix(rng, m, n, B.SPECTRA[sp](m, kappa)) / (1 + 2 * B.U)
    Xt = B.rn_1_8_7(X0.astype(np.float32))
    s = np.linalg.svd(Xt.astype(np.float64), compute_uv=False)
    return Xt, 0.98 * s[-1] / max(s[0], 1.0)

def design(name, rho0):
    S, how = SCHEMES[name]
    if S == "rect":
        for T in range(1, 16):
            segs, eps = B.rect_chain_schedule(rho0, T, how=how, **{k: v for k, v in KW.items() if k != "c_W"})
            if np.isfinite(eps) and eps < 1e-5 or T == 15:
                return segs, eps, how
    segs, eps = B.design_schedule(rho0, S, how=how, **KW)
    return segs, eps, how

res = {}
t0 = time.time()
for lk in range(1, 15):
    kappa = 2.0 ** lk
    for sp in ("logspaced", "half/half"):
        rng = np.random.default_rng(100 * lk + len(sp))
        Xt, rho0 = make_X(rng, sp, kappa)
        for name in SCHEMES:
            segs, eps, how = design(name, rho0)
            try:
                Q = B.run_schedule(Xt, segs, how=how, mode="F")
                e = B.orth_err(Q) if np.all(np.isfinite(Q)) else float("inf")
            except Exception as ex:
                e = float("inf")
            R, F = B.schedule_cost(m, n, [len(s["stages"]) for s in segs], how)
            if SCHEMES[name][0] == "rect":
                R = 2 * len(segs)
            res.setdefault(name, {}).setdefault(lk, []).append(
                dict(sp=sp, err=e, eps_model=eps, rect=R, ks=[len(s["stages"]) for s in segs], flops=F))
print(f"m={m} n={n}   ({time.time()-t0:.1f}s)   entries: max err over spectra [rect products, stages per segment]")
hdr = "kappa  " + "".join(f"{k:>22s}" for k in SCHEMES)
print(hdr)
for lk in range(1, 15):
    row = f"2^{lk:<4d}"
    for name in SCHEMES:
        r = res[name][lk]
        e = max(x["err"] for x in r)
        row += f"{e:12.2e} [{r[0]['rect']:2d},{'/'.join(map(str, r[0]['ks'])) if len(r[0]['ks'])<4 else str(len(r[0]['ks']))+'st':>5s}]"
    print(row)
hz = {}
for name in SCHEMES:
    hz[name] = {}
    for tgt in (0.05, 1e-2, 2 ** -8, 1e-3):
        ok = [lk for lk in range(1, 15) if max(x["err"] for x in res[name][lk]) <= tgt]
        # horizon = largest lk such that all lk' <= lk pass
        h = 0
        for lk in range(1, 15):
            if lk in ok: h = lk
            else: break
        hz[name][str(tgt)] = h
print("horizons (largest 2^k with all kappa <= 2^k passing):", json.dumps(hz))
json.dump({"m": m, "n": n, "res": {k: {str(a): b for a, b in v.items()} for k, v in res.items()}, "horizon": hz},
          open(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), f"prec_schemes_{m}x{n}.json"), "w"), indent=0)
