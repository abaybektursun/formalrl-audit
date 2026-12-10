"""Smallest-kappa commutant instances whose universal lower bound L* exceeds each target (Corollary P1-H)."""
import json, math, sys
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))), "verify"))
import numpy as np
import b2_prec as B
tg = {"0.05": 0.05, "0.01": 0.01, "2^-8": 2 ** -8}
best = {}
for a in 1.0 + np.arange(128) / 128.0:
    for b in B.f187_grid(a / 3.0, a * (1 - 1e-9)):
        k = (a + b) / (a - b)
        if k > 40: continue
        r = B.lb_instance(a, b)
        for name, t in tg.items():
            if r["L_star"] > t and (name not in best or k < best[name]["kappa"]):
                best[name] = r
for name, r in best.items():
    ex = float(B.lb_exact_fraction(r["a"], r["b"], *r["argmin"]))
    print(f"target {name}: a={r['a']!r} b={r['b']!r} kappa={r['kappa']:.4f} L*={r['L_star']:.5f} (exact at argmin {ex:.5f}) "
          f"rn-error={r['err_rn']:.5f}  candidates={r['n_candidates']}")
json.dump(best, open(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "prec_lb_min_kappa.json"), "w"), indent=1)
