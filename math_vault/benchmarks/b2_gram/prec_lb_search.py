"""Exhaustive search of the 2x2 commutant lower-bound instances (Theorem P1-LB).  Writes lb_instances.json."""
import json, math, sys, time
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))), "verify"))
import numpy as np
import b2_prec as B

t0 = time.time()
best_rn, best_L = {}, {}
A_vals = 1.0 + np.arange(128) / 128.0
for a in A_vals:
    bs = B.f187_grid(a / 3.0, a * (1 - 1e-9))
    for b in bs:
        if b >= a: continue
        k = (a + b) / (a - b)
        if k < 2 or k > 2 ** 8: continue
        o = int(math.floor(math.log2(k)))
        r = B.lb_instance(a, b)
        sr, sL = r["err_rn"] / (B.U * k), r["L_star"] / (B.U * k)
        if r["err_rn"] < 0.5 and (o not in best_rn or sr > best_rn[o]["ratio"]):
            best_rn[o] = dict(r, ratio=sr)
        if r["L_star"] < 0.5 and (o not in best_L or sL > best_L[o]["ratio"]):
            best_L[o] = dict(r, ratio=sL)
out = {"rn": {str(k): v for k, v in sorted(best_rn.items())}, "L": {str(k): v for k, v in sorted(best_L.items())},
       "seconds": time.time() - t0}
json.dump(out, open(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "prec_lb_instances.json"), "w"), indent=1)
for o in sorted(best_rn):
    r, l = best_rn[o], best_L.get(o)
    print(f"kappa in [2^{o},2^{o+1}):  rn(W*): a={r['a']:.8g} b={r['b']:.8g} kappa={r['kappa']:.3f} err={r['err_rn']:.4g} "
          f"err/(u k)={r['ratio']:.3f} | universal L*: a={l['a']:.8g} b={l['b']:.8g} kappa={l['kappa']:.3f} L*={l['L_star']:.4g} L*/(u k)={l['ratio']:.3f}")
print("time", time.time() - t0)
