"""Statistics of the wave-4 adversarial sweep (B4 probed / B10 / B12; generator: scratch/math-swarm-2/wave4/b12/sw/mysweep.py).
    python benchmarks/b12_subspace/sweep_stats.py benchmarks/b12_subspace/sweep_w4_seed*.json"""
import json, sys, numpy as np
R = []
for f in sys.argv[1:]:
    R += [r for r in json.load(open(f)) if "err" not in r]
errs = sum(1 for f in sys.argv[1:] for r in json.load(open(f)) if "err" in r)
q = lambda a: "min %.2f  q10 %.2f  q25 %.2f  median %.2f  q75 %.2f  q90 %.2f  max %.2f" % tuple(np.quantile(a, [0, .1, .25, .5, .75, .9, 1]))
r10 = np.array([r["r10"] for r in R]); t12 = np.array([r["t12"] for r in R]); r12 = np.array([r["r12"] for r in R])
print("cases", len(R), "errors", errs)
print("FALSE CERT b4/b10/b12:", sum(r["c4"] and r["e4"] > 1e-6 for r in R), sum(r["c10"] and r["e10"] > 1e-6 for r in R), sum(r["c12"] and r["e12"] > 1e-6 for r in R))
print("B4/B10 FLOPs all:", q(r10)); print("  cases < 1:", int((r10 < 1 - 1e-9).sum()), " of which B4 uncertified & e4>1e-2:", sum(1 for r in R if r["r10"] < 1 - 1e-9 and not r["c4"] and r["e4"] > 1e-2))
cold = [r for r in R if not r["warm"]]; warm = [r for r in R if r["warm"]]
print("  cold:", q([r["r10"] for r in cold])); print("  warm:", q([r["r10"] for r in warm]))
filt = [r for r in R if str(r["m10"]).startswith("cheb")]
print("  filtered runs:", len(filt), q([r["r10"] for r in filt]))
print("B10/B12 tiles all:", q(t12), " >=1.25: %.0f%%" % (100 * np.mean(t12 >= 1.25)), " <1:", int((t12 < 1 - 1e-9).sum()))
print("B10/B12 FLOPs all:", q(r12), " <1:", int((r12 < 1 - 1e-9).sum()))
both = [r for r in R if r["c10"] and r["c12"]]
print("  both certified:", len(both), q([r["t12"] for r in both]), " >=1.25: %.0f%%" % (100 * np.mean([r["t12"] >= 1.25 for r in both])))
cf = [r for r in both if not r["warm"] and str(r["m10"]).startswith("cheb")]
print("  cold+filtered+certified:", len(cf), q([r["t12"] for r in cf]), " >=1.25: %.0f%%" % (100 * np.mean([r["t12"] >= 1.25 for r in cf])))
cg = [r for r in cf if r["case"][6] >= 10 and (r["case"][8] is None)]
print("  ...graded kt>=10 full rank:", len(cg), q([r["t12"] for r in cg]) if cg else "", " >=1.25: %.0f%%" % (100 * np.mean([r["t12"] >= 1.25 for r in cg])) if cg else "")
print("lost cert vs B4 (B4 cert & e4<tol, B10 not):", sum(r["c4"] and r["e4"] < 1e-6 and not r["c10"] for r in R), " B12 vs B10:", sum(r["c10"] and not r["c12"] for r in R))
print("accuracy: B10 e>1e-6 where B4 e<1e-6:", sum(r["e4"] < 1e-6 and r["e10"] > 1e-6 for r in R), " B12 e>max(1e-6, 1.05 e10):", sum(r["e12"] > max(1e-6, 1.05 * r["e10"]) for r in R))
