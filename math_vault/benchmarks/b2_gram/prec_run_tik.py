"""Measured errors of shifted (Tikhonov) segmented Gram schemes vs G1 and the rectangular chain."""
import json, math, sys, time
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))), "verify"))
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import b2_prec as B
m = int(sys.argv[1]) if len(sys.argv) > 1 else 64
n = int(sys.argv[2]) if len(sys.argv) > 2 else 4 * m
f = 0.5 * B.U32 * math.sqrt(n)
KW = dict(c_W=0.75, f_gram=f, om_X=2.0 / math.sqrt(n), calibrated=True)
rows = {}
t0 = time.time()
for lk in range(1, 15):
    k = 2.0 ** lk
    for sp in ("logspaced", "half/half", "one small"):
        rng = np.random.default_rng(100 * lk + len(sp))
        X0 = B.spec_matrix(rng, m, n, B.SPECTRA[sp](m, k)) / (1 + 2 * B.U)
        Xt = B.rn_1_8_7(X0.astype(np.float32))
        s = np.linalg.svd(Xt.astype(np.float64), compute_uv=False)
        rho0 = 0.98 * s[-1] / max(s[0], 1.0)
        out = {}
        for S in (1, 2, 3, 4):
            for how in ("centred", "ozaki_centred"):
                segs, eps = B.design_tikhonov(rho0, S, om_W=1.0, f_gram=f, how_last=how)
                Q = B.run_tikhonov(Xt, segs, how_last=how)
                e = B.orth_err(Q) if np.all(np.isfinite(Q)) else float("inf")
                ks = [len(B.full_chain(math.sqrt(((0.9 * sg["r_in"]) ** 2 + sg["mu"]) / (1 + sg["mu"])))[0]) for sg in segs]
                R = 2 * S + (1 if how.startswith("ozaki") else 0)
                out[f"T{S}-{how[:3]}"] = dict(err=e, model=eps, rect=R, ks=ks, G=[sg["G"] for sg in segs[:-1]])
        # single segment plain (break_H14 scheme) and rectangular chain (S_R-like)
        segs, eps = B.design_schedule(rho0, 1, how="plain", **KW)
        Q = B.run_schedule(Xt, segs, how="plain")
        out["G1-plain"] = dict(err=B.orth_err(Q) if np.all(np.isfinite(Q)) else float("inf"), rect=2, ks=[len(segs[0]["stages"])])
        segs, eps = B.design_schedule(rho0, 1, how="ozaki", **KW)
        Q = B.run_schedule(Xt, segs, how="ozaki")
        out["G1-ozaki"] = dict(err=B.orth_err(Q) if np.all(np.isfinite(Q)) else float("inf"), rect=3, ks=[len(segs[0]["stages"])])
        best = None
        for T in range(3, 16):
            segs, eps = B.rect_chain_schedule(rho0, T, how="centred", **{a: b for a, b in KW.items() if a != "c_W"})
            if not np.isfinite(eps):
                continue
            Q = B.run_schedule(Xt, segs, how="centred")
            e = B.orth_err(Q) if np.all(np.isfinite(Q)) else float("inf")
            if eps < 1e-5:
                best = dict(err=e, rect=2 * T, ks=[1] * T); break
        out["RC-centred"] = best or dict(err=float("inf"), rect=0, ks=[])
        rows.setdefault(lk, []).append((sp, out))
names = list(rows[1][0][1].keys())
print(f"m={m} n={n} ({time.time()-t0:.1f}s): max over 3 spectra of ||QQ^T-I||_2  [#rect products]")
print("kappa " + "".join(f"{nm:>19s}" for nm in names))
for lk in rows:
    line = f"2^{lk:<3d}"
    for nm in names:
        e = max(o[nm]["err"] for _, o in rows[lk]); R = max(o[nm]["rect"] for _, o in rows[lk])
        line += f"   {e:9.2e} [{R:2d}]  "
    print(line)
hz = {}
for nm in names:
    hz[nm] = {}
    for tgt in (0.05, 1e-2, 2 ** -8, 1e-3):
        h = 0
        for lk in rows:
            if max(o[nm]["err"] for _, o in rows[lk]) <= tgt: h = lk
            else: break
        hz[nm][str(tgt)] = h
print("horizon log2 kappa:", json.dumps(hz))
json.dump({"m": m, "n": n, "rows": {str(k): v for k, v in rows.items()}, "horizon": hz},
          open(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), f"prec_tik_{m}x{n}.json"), "w"), default=float)
