"""C5 benchmarks + dispatch calibration -> results.json (next to this file).

    python3 benchmarks/c5_adjoint/run_bench.py            # all cells, each in its own process (< 15 s, 2 threads)
    python3 benchmarks/c5_adjoint/run_bench.py fit        # re-fit + N-table from the stored raw timings only

Strategies timed per (d = M, n): fused_fwd (C2 kernel, benchmarks/c2_fused/fused_kernel.cpp, built here), fused_adj (C5),
materialise (C5 W187, binary32 storage), dense_fwd (C2 dense on W), dense_adj (C5 dense mode on W).  Each time is the
MIN over repetitions (shared machine).  Affine fits t = M d (a + b n) by weighted NNLS (relative residuals).
"""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(ROOT, "impl"), os.path.join(ROOT, "verify")]
import c5_fused_e2m1_adjoint as c5  # noqa: E402

DS, NS = (2880, 4096), (16, 64, 256, 1024)
STRATS = ("fused_fwd", "fused_adj", "materialise", "dense_fwd", "dense_adj")
C2SRC = os.path.join(ROOT, "benchmarks", "c2_fused", "fused_kernel.cpp")
C2LIB = os.path.join(HERE, "_build", "libc2fused.so")
N_TABLE = (1024, 2048, 4096, 8192, 16384, 32768)


def c2lib():
    if not os.path.exists(C2LIB):
        os.makedirs(os.path.dirname(C2LIB), exist_ok=True)
        subprocess.run(["g++", "-O3", "-march=native", "-fopenmp", "-std=c++17", "-shared", "-fPIC", "-DC2_NO_MAIN",
                        C2SRC, "-o", C2LIB], check=True)
    return ctypes.CDLL(C2LIB)


def worker(d: int, n: int, strat: str) -> dict:
    rng = np.random.default_rng(d + n)
    M = d
    codes = rng.integers(0, 256, size=(M, d // 2), dtype=np.uint8)
    sc16 = (rng.integers(0x3C00, 0x3F80, size=(M, d // 16))).astype(np.uint16)
    zt = c5.rn187(rng.standard_normal((M, n), dtype=np.float32))
    out = np.zeros((max(M, d), n), np.float32)
    W = np.zeros((M, d), np.float32)
    L, c2 = c5._load(), c2lib()
    L.c5_materialise(c5._p(codes), c5._p(sc16), c5._p(W), M, d)
    P = c5._p
    fn = {"fused_fwd": lambda: c2.c2_fused_forward(P(codes), P(sc16), P(zt), P(out), M, d, n, 0),
          "fused_adj": lambda: L.c5_fused_adjoint(P(codes), P(sc16), P(zt), P(out), M, d, n, 0),
          "materialise": lambda: L.c5_materialise(P(codes), P(sc16), P(W), M, d),
          "dense_fwd": lambda: c2.c2_dense_forward(P(W), d, P(zt), P(out), M, d, n, 0),
          "dense_adj": lambda: L.c5_dense_adjoint(P(W), P(zt), P(out), M, d, n, 0)}[strat]
    for f in (c2.c2_fused_forward, c2.c2_dense_forward):
        f.restype = None
    fn()
    ts, t_end = [], time.time() + 6.0
    while len(ts) < 3 or (time.time() < t_end and len(ts) < 25):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return {"d": d, "n": n, "strategy": strat, "times_s": ts, "min_s": min(ts), "reps": len(ts)}


def accuracy(d: int, n: int = 16) -> dict:
    """Production-shape accuracy: kernel vs binary64 oracle against THM-C2 II.3a; materialised path (II.3b) alongside."""
    import c2_engine as ce
    rng = np.random.default_rng(1)
    C, Sc = ce.quantize(rng.standard_normal((d, d)).astype(np.float32))
    Z = rng.standard_normal((n, d)).astype(np.float32)
    codes, sc16, _ = c5.pack(C, Sc)
    X = c5.adjoint(Z, codes, sc16, d)
    What = np.repeat(Sc.astype(np.float64), 16, axis=1) * C
    ref, mag = Z.astype(np.float64) @ What, np.abs(Z).astype(np.float64) @ np.abs(What)
    W187 = c5.rn187(np.repeat(Sc, 16, axis=1) * C)
    Xm = np.matmul(c5.rn187(Z), W187, dtype=np.float32)
    return {"d": d, "n": n, "max_err_over_bound_sbr": float(np.max(np.abs(X - ref) / (ce.c_sbr(d) * mag))),
            "rel_fro_err_fused_sbr": float(np.linalg.norm(X - ref) / np.linalg.norm(ref)),
            "rel_fro_err_materialised": float(np.linalg.norm(Xm - ref) / np.linalg.norm(ref)),
            "bound_c_sbr": ce.c_sbr(d)}


def fit(raw: list) -> dict:
    from scipy.optimize import nnls
    out = {}
    for d in DS:
        out[d] = {}
        for s in STRATS:
            rows = sorted((r["n"], r["min_s"] * 1e9 / (d * d)) for r in raw if r["d"] == d and r["strategy"] == s)
            n, t = np.array([r[0] for r in rows], float), np.array([r[1] for r in rows])
            A = np.stack([np.ones_like(n), n], 1) if s != "materialise" else np.ones((len(n), 1))
            coef, _ = nnls(A / t[:, None], np.ones_like(t))
            a, b = (coef[0], coef[1]) if s != "materialise" else (coef[0], 0.0)
            res = (a + b * n) / t - 1
            out[d][s] = {"a_ns_per_weight": a, "b_ns_per_weight_row": b, "max_rel_residual": float(np.max(np.abs(res))),
                         "n": n.tolist(), "t_ns_per_weight": t.tolist()}
    return out


def n_table(e: float) -> list:
    import c2_cost_model as cm
    rows = []
    for d in DS:
        for mode, remat in (("inference", 1), ("training", 1), ("training", 2)):
            for E in (64, 256):
                for K in (2, 8):
                    for N in N_TABLE:
                        sizes = cm.uniform_buckets(N, K, E)
                        tot = {"fused": 0.0, "materialise": 0.0, "hybrid": 0.0, "guarded": 0.0}
                        for n in sizes:
                            c = c5.strategy_costs(n, d, None, mode, remat)
                            tot["fused"] += c["fused"]
                            tot["materialise"] += c["materialise"]
                            tot["hybrid"] += c[c5.dispatch(n, d, None, mode, remat)]
                            tot["guarded"] += c[c5.dispatch(n, d, None, mode, remat, guard_e=e)]
                        rows.append({"d": d, "mode": mode, "remat": remat, "E": E, "K": K, "N": N, "N_r": sizes[0],
                                     **{f"ms_{k}": v / 1e6 for k, v in tot.items()},
                                     "hybrid_le_min": tot["hybrid"] <= min(tot["fused"], tot["materialise"]) * (1 + 1e-12),
                                     "guarded_le_fused": tot["guarded"] <= tot["fused"] * (1 + 1e-12)})
    return rows


def main():
    path = os.path.join(HERE, "results.json")
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        print(json.dumps(worker(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])))
        return
    if len(sys.argv) > 1 and sys.argv[1] == "fit":
        res = json.load(open(path))
    else:
        c5._load(), c2lib()
        env = dict(os.environ, OMP_NUM_THREADS="2", OMP_PROC_BIND="false", OPENBLAS_NUM_THREADS="1")
        raw = []
        for d in DS:
            for n in NS:
                for s in STRATS:
                    la = open("/proc/loadavg").read().split()[0]
                    p = subprocess.run([sys.executable, __file__, "worker", str(d), str(n), s], capture_output=True,
                                       text=True, env=env, timeout=15)
                    r = json.loads(p.stdout.strip().splitlines()[-1])
                    r["loadavg_before"] = float(la)
                    raw.append(r)
                    print(d, n, s, f"{r['min_s'] * 1e3:.3f} ms", f"{r['min_s'] * 1e9 / (d * d * n):.4f} ns/MAC", flush=True)
        res = {"date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "host": os.uname().nodename,
               "threads": 2, "block_sizes": [c5.BLOCK_M, c5.BLOCK_N, c5.BLOCK_K], "tile_bytes": c5.TILE_BYTES,
               "raw": raw, "accuracy": [accuracy(d) for d in DS]}
    res["fit"] = fit(res["raw"])
    e = max(v["max_rel_residual"] for f in res["fit"].values() for v in f.values())
    c5.CAL = {d: {s: (v["a_ns_per_weight"], v["b_ns_per_weight_row"]) for s, v in f.items()} for d, f in res["fit"].items()}
    c5.CAL_REL_ERR = e
    print("CAL = {" + "".join(f"\n    {d}: {{" + ", ".join(f'"{s}": ({a:.6g}, {b:.6g})' for s, (a, b) in v.items()) + "},"
                              for d, v in c5.CAL.items()) + "\n}\nCAL_REL_ERR = " + f"{e:.4g}")
    res["calibration_rel_err_e"] = e
    res["regret_factor_plain"] = c5.regret_factor(e)
    res["regret_factor_guarded"] = c5.regret_factor(e) ** 2
    res["thresholds_fitted"] = {d: {m: c5.threshold(d, mo, r) for m, (mo, r) in
                                    {"inference": ("inference", 1), "training_remat1": ("training", 1),
                                     "training_remat2": ("training", 2)}.items()} for d in DS}
    res["n_table"] = n_table(e)
    emp = []                                       # fitted rule vs the MEASURED optimum at every measured (d, n, mode)
    for d in DS:
        for n in NS:
            t = {r["strategy"]: r["min_s"] * 1e3 for r in res["raw"] if r["d"] == d and r["n"] == n}
            for mode, remat in (("inference", 1), ("training", 1), ("training", 2)):
                meas = {"fused": t["fused_fwd"] + (t["fused_adj"] if mode == "training" else 0),
                        "materialise": remat * t["materialise"] + t["dense_fwd"] + (t["dense_adj"] if mode == "training" else 0)}
                ch, gd = c5.dispatch(n, d, None, mode, remat), c5.dispatch(n, d, None, mode, remat, guard_e=e)
                emp.append({"d": d, "n": n, "mode": mode, "remat": remat, "chosen": ch, "guarded": gd,
                            "measured_ms": meas, "regret": meas[ch] / min(meas.values()),
                            "regret_guarded": meas[gd] / min(meas.values())})
    res["empirical_regret"] = emp
    res["empirical_regret_max"] = max(r["regret"] for r in emp)
    json.dump(res, open(path, "w"), indent=1, default=float)
    print(json.dumps({k: res[k] for k in ("calibration_rel_err_e", "thresholds_fitted")}, default=float))


if __name__ == "__main__":
    main()
