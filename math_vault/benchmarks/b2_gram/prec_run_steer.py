"""Steering experiment: kappa in {16,64,256,1024}, m in {32,128,256}, n = 8m; plain/centred/Ozaki Gram segments with
a-posteriori Lemma S' certificates, vs the rectangular chain.  Usage: python run_steer.py [m ...]"""
import json, math, sys, time
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))), "verify"))
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import b2_prec as B
import b2_steer as S

INF = float("inf")
PLANS = {
    "P":    [(INF, "plain")],
    "PC":   [(INF, "plain"), (INF, "centred")],
    "CC":   [(INF, "centred"), (INF, "centred")],
    "PCC":  [(INF, "plain"), (INF, "centred"), (INF, "centred")],
    "PO":   [(INF, "plain"), (INF, "ozaki_centred")],
    "s64-CC": [(64.0, "centred"), (INF, "centred"), (INF, "centred")],
    "s64-CO": [(64.0, "centred"), (INF, "ozaki_centred")],
}
ms = [int(a) for a in sys.argv[1:]] or [32, 128, 256]
out = []
t0 = time.time()
for m in ms:
    n = 8 * m
    for kappa in (16, 64, 256, 1024):
        for sp in ("logspaced", "half/half"):
            rng = np.random.default_rng(m + int(kappa) + len(sp))
            X0 = B.spec_matrix(rng, m, n, B.SPECTRA[sp](m, kappa)) / (1 + 2 * B.U)
            Xt = B.rn_1_8_7(X0.astype(np.float32))
            sv = np.linalg.svd(Xt.astype(np.float64), compute_uv=False)
            ell0, tau0 = sv[-1] * (1 - 1e-6), sv[0] * (1 + 1e-6)
            row = dict(m=m, n=n, kappa=kappa, sp=sp, kap_t=sv[0] / sv[-1])
            for name, plan in PLANS.items():
                Q, infos, eps, deltas = S.run_scheme(Xt, ell0, tau0, plan)
                err = B.orth_err(Q) if Q is not None and np.all(np.isfinite(Q)) else INF
                row[name] = dict(err=err, cert=eps, deltas=deltas, rect=S.rect_count(plan),
                                 phis=[i.get("phi") for i in infos], gams=[i.get("gam") for i in infos],
                                 ks=[i.get("k") for i in infos], fail=[i.get("fail") for i in infos if "fail" in i],
                                 omegaW=[i.get("omega_W") for i in infos])
            # rectangular chain baseline (noise-free greedy design from 0.9 rho0, centred contraction), measured only
            rho0 = 0.9 * sv[-1] / max(sv[0], 1.0)
            segs, _ = B.design_schedule(rho0, 16, how="centred", c_W=0.0, om_X=0.0, K=1, eps_chain=1e-6)
            T = next((i + 1 for i, sg in enumerate(segs) if sg["ratio"] > 1 - 1e-6), len(segs))
            segs, _ = B.design_schedule(rho0, T, how="centred", c_W=0.0, om_X=0.0, K=1)
            Qr = B.run_schedule(Xt, segs, how="centred")
            row["RC"] = dict(err=B.orth_err(Qr) if np.all(np.isfinite(Qr)) else INF, rect=2 * T, T=T)
            out.append(row)
    print(f"m={m} done ({time.time()-t0:.1f}s)", flush=True)
json.dump(out, open(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "prec_steer_%s.json" % "_".join(map(str, ms))), "w"),
          default=lambda o: None if o is None else float(o), indent=0)
names = list(PLANS) + ["RC"]
print("measured ||QQ^T-I|| / certified eps (a-posteriori Lemma S'), max over 2 spectra;  [rect products]")
print("m    kappa " + "".join(f"{nm:>24s}" for nm in names))
for m in ms:
    for kappa in (16, 64, 256, 1024):
        rs = [r for r in out if r["m"] == m and r["kappa"] == kappa]
        line = f"{m:<4d} {int(kappa):<6d}"
        for nm in names:
            e = max(r[nm]["err"] for r in rs)
            c = max(r[nm].get("cert", float("nan")) for r in rs) if nm != "RC" else float("nan")
            line += f"  {e:8.1e}/{c:8.1e}[{rs[0][nm]['rect']:2d}]"
        print(line)
print("\nself-correction law: delta_2 / (u delta_1) for PC (plain then centred), delta_1 / (u kappa) for P")
for r in out:
    d = r["PC"]["deltas"]
    if len(d) == 2:
        print(f"m={r['m']:<4d} kappa={int(r['kappa']):<5d} {r['sp']:10s} delta1/(u kap)={d[0]/(B.U*r['kap_t']):6.3f}  "
              f"delta2/(u delta1)={d[1]/(B.U*d[0]):7.3f}  PCC delta3={r['PCC']['deltas'][-1] if len(r['PCC']['deltas'])==3 else float('nan'):8.1e}"
              f"  omega_W(seg1)={r['P']['omegaW'][0] if r['P']['omegaW'] else float('nan'):.3f}")
