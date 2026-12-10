"""Print the B5 precision tables from tables.json (+ closed-form worst-case rows)."""
import json
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))), "verify"))
import math
import sys

sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))), "verify"))
from b5_cert import cost_model  # noqa: E402

LQ = math.log(4.257)
T = json.load(open(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "tables.json")))


def jstar(fs, N):
    c0 = cost_model(N, 0)
    m = c0["m"]
    best = None
    for J, f in enumerate(fs):
        cost = 2 * J * m ** 3 + c0["stage_flops"] * math.log(f) / LQ
        if best is None or cost < best[1]:
            best = (J, cost)
    return best[0]


print("## A. certified overshoot nu_hat/sigma_1 by depth J (p = 2^(J+1)); cols J=0..5")
for N, res in T.items():
    for key, rows in res.items():
        print(N, f"{key:18s}", " ".join(f"{r['cert']:.4f}" for r in rows),
              "| exact", " ".join(f"{r['exact']:.4f}" for r in rows),
              "| naive-min", f"{min(r['naive'] / r['exact'] for r in rows):.6f}")

print("\n## B. Gate-3 table (m = N/4, n = N, P = 4); J* from measured certified f (chunked accumulation)")
print("| N | m | m^(1/2p) at J* (worst) | J* flat-model | J* gauss E | f gauss E @J* | f gauss S @J* | extra stages gauss E | "
      "FLOPs @J*=3 | ladder/stage | bytes | wire |")
for N in [1024, 2048, 4096, 8192, 16384, 32768]:
    m = N // 4
    flat_model = [m ** (1 / 2 ** (J + 2)) for J in range(6)]
    jf = jstar(flat_model, N)
    res = T.get(str(N), {})
    if "gauss/chunk/E" in res:
        fe = [r["cert"] for r in res["gauss/chunk/E"]]
        fs = [r["cert"] for r in res["gauss/chunk/S"]]
        jg = jstar(fe, N)
        fge, fgs, xs = f"{fe[jg]:.4f}", f"{fs[jg]:.4f}", f"{math.log(fe[jg]) / LQ:.3f}"
    else:
        jg, fge, fgs, xs = "-", "-", "-", "-"
    c = cost_model(N, 3)
    print(f"| {N} | {m} | {flat_model[jf]:.4f} | {jf} | {jg} | {fge} | {fgs} | {xs} | {c['flops']:.3e} | "
          f"{c['flops'] / c['stage_flops']:.3f} | {c['bytes']:.3e} | {c['wire']:.3e} |")

print("\n## C. flat-spectrum certified f (worst case for the ladder), chunked E / S")
for N, res in T.items():
    if "flat/chunk/E" in res:
        m = int(N) // 4
        print(N, "E", " ".join(f"{r['cert']:.4f}" for r in res["flat/chunk/E"]),
              "| S", " ".join(f"{r['cert']:.4f}" for r in res["flat/chunk/S"]),
              "| m^(1/2p)", " ".join(f"{m ** (1 / 2 ** (J + 2)):.4f}" for J in range(6)))
