"""C7 benchmarks + dispatch re-fit -> results.json (next to this file).

    python3 benchmarks/c7_adjoint/run_bench.py          # per-n kernel table (1 thread, interleaved, cold W) + fit + tables
    python3 benchmarks/c7_adjoint/run_bench.py fit      # re-fit + N-table from the stored raw timings only
    python3 benchmarks/c7_adjoint/run_bench.py step     # direct N = 1024 training-step loops (subset), appended

Weights: a pool of distinct random GU matrices (M = 2d rows) totalling > 128 MiB (> the 105 MiB LLC), round-robin, so
every timed kernel streams cold weights from DRAM; the C5 baseline backward (C2 recompute -> epilogue -> C5 adjoint)
runs back to back on ONE matrix (its second read is LLC-warm here, i.e. the baseline is favoured).  Scales 2^-7..2^-5
keep |Z| = O(1) (no subnormal cotangents; see THM-C7 section 5 for the subnormal-assist caveat).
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
import c7_small_bucket_e2m1_adjoint as c7  # noqa: E402

DS = (2880, 4096)
NP5 = (16, 32, 48, 64, 128)
N7 = (1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 24, 32, 40, 48, 64)
NF = (1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64)
N_TABLE = (1024, 2048, 4096, 8192, 16384, 32768)
EK = [(E, K) for E in (32, 64, 128, 256) for K in (2, 4, 8)]
POOL_BYTES = 128 << 20
REPS = 11


def c2lib():
    """The shipped C2 SIMD forward (benchmarks/c2_fused/fused_kernel.cpp), built once into ./_build."""
    src, lib = os.path.join(ROOT, "benchmarks", "c2_fused", "fused_kernel.cpp"), os.path.join(HERE, "_build", "libc2fused.so")
    if not os.path.exists(lib) or os.path.getmtime(lib) < os.path.getmtime(src):
        os.makedirs(os.path.dirname(lib), exist_ok=True)
        subprocess.run(["g++", "-O3", "-march=native", "-fopenmp", "-std=c++17", "-shared", "-fPIC", "-DC2_NO_MAIN", src,
                        "-o", lib + ".tmp"], check=True)
        os.replace(lib + ".tmp", lib)
    out = ctypes.CDLL(lib)
    out.c2_fused_forward.restype = None
    return out


def pool(d, seed):
    M2, rng = 2 * d, np.random.default_rng(seed)
    k = -(-POOL_BYTES // (M2 * d * 5 // 8))
    return [(rng.integers(0, 256, size=(M2, d // 2), dtype=np.uint8),
             rng.integers(0x3C00, 0x3D00, size=(M2, d // 16)).astype(np.uint16)) for _ in range(k)]


def cells(d, L7, c2, W, rng, np5=NP5, n7=N7, nf=NF):
    """name -> (n, callable(i) running on pool matrix i)."""
    M2, Mf, P = 2 * d, d, c5._p
    nmax = max(max(np5), max(n7), max(nf))
    X = c5.rn187(rng.standard_normal((nmax, d)).astype(np.float32))
    Zb = rng.standard_normal((nmax, M2)).astype(np.float32)
    hb, bias = rng.standard_normal((nmax, Mf)).astype(np.float32), rng.standard_normal(M2).astype(np.float32)
    out = {}
    for npd in np5:
        xt, zt = np.ascontiguousarray(X[:npd].T), np.ascontiguousarray(Zb[:npd].T)
        z2, xb = np.zeros((M2, npd), np.float32), np.zeros((d, npd), np.float32)
        out[f"c5_adj/{npd}"] = (npd, lambda i, zt=zt, xb=xb, npd=npd: L7.c5_fused_adjoint(P(W[i][0]), P(W[i][1]), P(zt), P(xb), M2, d, npd, 0))
        out[f"c2_fwd/{npd}"] = (npd, lambda i, xt=xt, z2=z2, npd=npd: c2.c2_fused_forward(P(W[i][0]), P(W[i][1]), P(xt), P(z2), M2, d, npd, 0))
    for n in n7:
        ch = [(r, min(16, n - r)) for r in range(0, n, 16)]
        zts = [np.ascontiguousarray(np.pad(Zb[r:r + m].T, ((0, 0), (0, 16 - m)))) for r, m in ch]
        xs, zs = np.zeros((n, d), np.float32), np.zeros((n, M2), np.float32)
        Xn = np.ascontiguousarray(X[:n])

        def adj(i, zts=zts, xs=xs, ch=ch):
            for (r, m), zt in zip(ch, zts):
                L7.c7_small_adjoint(P(W[i][0]), P(W[i][1]), P(zt), P(xs[r:]), M2, d, m, 0)

        def fwd(i, Xn=Xn, zs=zs, ch=ch):
            for r, m in ch:
                L7.c7_small_forward(P(W[i][0]), P(W[i][1]), P(Xn[r:]), P(zs[r:]), M2, d, m)
        out[f"c7_adj/{n}"], out[f"c7_fwd/{n}"] = (n, adj), (n, fwd)
    for n in nf:
        npd = 16 * -(-n // 16)
        Xn, hn = np.ascontiguousarray(X[:n]), np.ascontiguousarray(hb[:n])
        zbar, h, xbar = np.zeros((n, M2), np.float32), np.zeros((n, Mf), np.float32), np.zeros((n, d), np.float32)
        xt, z2 = np.ascontiguousarray(np.pad(Xn.T, ((0, 0), (0, npd - n)))), np.zeros((M2, npd), np.float32)
        zg, zu, dzg, dzu, hh = (np.zeros((n, Mf), np.float32) for _ in range(5))
        xb, zt = np.zeros((d, npd), np.float32), np.zeros((M2, npd), np.float32)

        def bwd5(i, xt=xt, z2=z2, zt=zt, xb=xb, npd=npd, n=n, zg=zg, zu=zu, hn=hn, dzg=dzg, dzu=dzu, hh=hh):
            c2.c2_fused_forward(P(W[i][0]), P(W[i][1]), P(xt), P(z2), M2, d, npd, 0)          # recompute
            L7.c7_silu_epilogue(P(zg), P(zu), P(hn), ctypes.c_float(1.0), P(dzg), P(dzu), P(hh), n * Mf)
            L7.c5_fused_adjoint(P(W[i][0]), P(W[i][1]), P(zt), P(xb), M2, d, npd, 0)           # second read of W
        out[f"c7_fused/{n}"] = (n, lambda i, Xn=Xn, hn=hn, zbar=zbar, h=h, xbar=xbar, n=n: L7.c7_fused_backward(
            P(W[i][0]), P(W[i][1]), P(bias), P(Xn), P(hn), n, Mf, d, 1.0, P(zbar), P(h), None, P(xbar), 0))
        out[f"c5_bwd/{n}"] = (n, bwd5)
    return out


def measure(d):
    L7 = c7._load()
    for name in ("c5_fused_adjoint",):
        getattr(L7, name).restype = None
    c2, rng = c2lib(), np.random.default_rng(d)
    W = pool(d, d)
    C = cells(d, L7, c2, W, rng)
    names, ts, k = list(C), {nm: [] for nm in C}, 0
    for nm in names:                                       # warm-up (page faults, code paths)
        C[nm][1](k % len(W)); k += 1
    for rep in range(REPS):
        for nm in rng.permutation(names):                  # interleaved, shuffled order every round
            t0 = time.perf_counter(); C[nm][1](k % len(W)); ts[nm].append(time.perf_counter() - t0); k += 1
    return [{"d": d, "kernel": nm.split("/")[0], "n": C[nm][0], "times_s": ts[nm], "median_s": float(np.median(ts[nm])),
             "iqr_rel": float((np.percentile(ts[nm], 75) - np.percentile(ts[nm], 25)) / np.median(ts[nm]))} for nm in names]


def _nnls_rel(A, t):
    """min sum ((A c) / t - 1)^2 over c >= 0 (relative residuals, as THM-C5)."""
    from scipy.optimize import nnls
    coef, _ = nnls(A / t[:, None], np.ones_like(t))
    return tuple(float(v) for v in coef)


def fit(raw):
    """Per-d model coefficients (see impl CAL comment) and e = max relative residual over every recorded cell."""
    out = {}
    for d in DS:
        Md, Mf = 2 * d * d, d
        cell = {(r["kernel"], r["n"]): r["median_s"] * 1e9 for r in raw if r["d"] == d}
        ns = lambda k: np.array(sorted(n for (kk, n) in cell if kk == k), float)
        epi = [r for r in raw if r["d"] == d and r["kernel"] == "epilogue"]
        f = {"epilogue_ns_per_elem": epi[0]["median_s"] * 1e9 / (16 * Mf) if epi else 0.0}
        x = ns("c5_adj")
        f["c5_adj"] = _nnls_rel(np.stack([np.ones_like(x), x], 1), np.array([cell[("c5_adj", n)] for n in x]) / Md)
        for k in ("c2_fwd", "c5_bwd"):
            x = ns(k)
            npad = 16 * np.ceil(x / 16)
            t = np.array([cell[(k, n)] - (f["epilogue_ns_per_elem"] * n * Mf if k == "c5_bwd" else 0) for n in x]) / Md
            f[k] = _nnls_rel(np.stack([np.ones_like(x), npad, [c7.passes(int(v)) - 1 for v in npad]], 1), t)
        for k in ("c7_adj", "c7_fwd", "c7_fused"):
            x = ns(k)
            one = x[x <= 16]
            a, b, c = _nnls_rel(np.stack([np.ones_like(one), one, [1 / c7.bb_of(int(n)) for n in one]], 1),
                                np.array([cell[(k, n)] for n in one]) / Md)
            s1 = lambda m: Md * (a + b * m + c / c7.bb_of(m)) if m > 0 else 0.0
            ch = [int(n) for n in x if n > 16]           # later 16-row chunks: the weights are warm (fitted factor)
            R = np.array([(n // 16 - 1) * s1(16) + s1(n % 16) for n in ch])
            t = np.array([cell[(k, n)] for n in ch])
            om = float(np.sum(R / t * (1 - s1(16) / t)) / np.sum((R / t) ** 2)) if ch else 1.0
            f[k] = (a, b, c, om)
        out[d] = f
    c7.CAL = {d: dict(f) for d, f in out.items()}
    resid = [abs(c7.costs(r["n"], r["d"])[r["kernel"]] / (r["median_s"] * 1e9) - 1) for r in raw if r["kernel"] != "epilogue"]
    return out, float(max(resid))


def n_table(e, dist):
    """Model step totals (fitted per-bucket costs) for bucket distributions 'uniform' | 'sampled' | 'zipf'."""
    import c2_cost_model as cm
    rng, rows = np.random.default_rng(0), []
    for d in DS:
        for E, K in EK:
            for N in N_TABLE:
                if dist == "sampled":   # random top-K routing (K distinct experts per token): ragged buckets
                    sizes = np.bincount(np.argpartition(rng.random((N, E)), K, axis=1)[:, :K].ravel(), minlength=E)
                elif dist == "zipf":    # capped Zipf(1) loads (skewed router), THM-C2 cost model helper
                    sizes = np.asarray(cm.zipf_buckets(N, K, E))
                else:
                    sizes = np.asarray(cm.uniform_buckets(N, K, E))
                tot = {k: 0.0 for k in ("fwd5", "adj5", "bwd5", "fwd7", "adj7", "bwd7")}
                for n in sizes[sizes > 0]:
                    c = c7.costs(int(n), d)
                    pick = {op: c7.dispatch(int(n), d, op, guard_e=e) for op in c7.PAIRS}
                    tot["fwd5"] += c["c2_fwd"]; tot["adj5"] += c["c5_adj"]; tot["bwd5"] += c["c5_bwd"]
                    tot["fwd7"] += c["c7_fwd"] if pick["forward"] == "c7" else c["c2_fwd"]
                    tot["adj7"] += c["c7_adj"] if pick["adjoint"] == "c7" else c["c5_adj"]
                    tot["bwd7"] += c["c7_fused"] if pick["backward"] == "c7" else c["c5_bwd"]
                lean5, lean7 = tot["fwd5"] + tot["adj5"], tot["fwd7"] + tot["adj7"]
                rec5, rec7 = tot["fwd5"] + tot["bwd5"], tot["fwd7"] + tot["bwd7"]
                rows.append({"d": d, "E": E, "K": K, "N": N, "N_r_mean": N * K / E, "min_bucket": int(sizes.min()),
                             "ms_lean_c5": lean5 / 1e6, "ms_lean_c7": lean7 / 1e6, "speedup_lean": lean5 / lean7,
                             "ms_recompute_c5": rec5 / 1e6, "ms_recompute_c7": rec7 / 1e6, "speedup_recompute": rec5 / rec7,
                             "c7_le_c5": bool(lean7 <= lean5 * (1 + 1e-12) and rec7 <= rec5 * (1 + 1e-12))})
    return rows


def traffic(d, E, K, N):
    """DRAM bytes of frozen W per training step (5/8 B per weight read): C5 baseline vs C7 (recompute regime)."""
    wbytes = 2 * d * d * 5 / 8
    sizes = np.bincount(np.argpartition(np.random.default_rng(1).random((N, E)), K, axis=1)[:, :K].ravel(), minlength=E)
    act = int((sizes > 0).sum())
    return {"d": d, "E": E, "K": K, "N": N, "active_experts": act, "W_MB_per_read": wbytes / 1e6,
            "lean_reads": 2, "recompute_reads_c5": 3, "recompute_reads_c7": 2,
            "GB_recompute_c5": 3 * act * wbytes / 1e9, "GB_recompute_c7": 2 * act * wbytes / 1e9}


def step(d, E, K, N=1024, reps=3):
    """Direct loop over the buckets of one sampled routing: forward + lean adjoint + recompute backward per bucket."""
    L7, c2, P = c7._load(), c2lib(), c5._p
    L7.c5_fused_adjoint.restype = None
    W, rng = pool(d, d + 7), np.random.default_rng(E * K)
    sizes = np.bincount(np.argpartition(rng.random((N, E)), K, axis=1)[:, :K].ravel(), minlength=E)
    ns = sorted({int(n) for n in sizes if n > 0})
    C = cells(d, L7, c2, W, rng, np5=sorted({16 * -(-n // 16) for n in ns}), n7=ns, nf=ns)
    plan = []
    for r, n in enumerate(sizes):
        if n == 0:
            continue
        n = int(n)
        need = {"c5": [f"c2_fwd/{16 * -(-n // 16)}", f"c5_adj/{16 * -(-n // 16)}", f"c5_bwd/{n}"],
                "c7": [(f"c7_fwd/{n}" if c7.dispatch(n, d, "forward") == "c7" else f"c2_fwd/{16 * -(-n // 16)}"),
                       (f"c7_adj/{n}" if c7.dispatch(n, d, "adjoint") == "c7" else f"c5_adj/{16 * -(-n // 16)}"),
                       (f"c7_fused/{n}" if c7.dispatch(n, d, "backward") == "c7" else f"c5_bwd/{n}")]}
        plan.append((r, need))
    missing = {nm for _, nd in plan for v in nd.values() for nm in v if nm not in C}
    assert not missing, f"bucket sizes outside the measured cells: {sorted(missing)[:5]}"
    res = {v: {"lean": [], "recompute": []} for v in ("c5", "c7")}
    for rep in range(reps):
        for v in ("c5", "c7") if rep % 2 == 0 else ("c7", "c5"):
            t = np.zeros(3)
            for r, need in plan:
                for q, nm in enumerate(need[v]):
                    t0 = time.perf_counter(); C[nm][1](r % len(W)); t[q] += time.perf_counter() - t0
            res[v]["lean"].append(t[0] + t[1]); res[v]["recompute"].append(t[0] + t[2])
    med = {v: {m: float(np.median(x)) for m, x in res[v].items()} for v in res}
    return {"d": d, "E": E, "K": K, "N": N, "bucket_sizes": sizes.tolist(), "raw_s": res, "median_s": med,
            "speedup_lean": med["c5"]["lean"] / med["c7"]["lean"],
            "speedup_recompute": med["c5"]["recompute"] / med["c7"]["recompute"],
            "loadavg": open("/proc/loadavg").read().split()[0]}


def main():
    path, mode = os.path.join(HERE, "results.json"), (sys.argv[1] if len(sys.argv) > 1 else "all")
    if os.environ.get("OMP_NUM_THREADS") != "1":
        env = dict(os.environ, OMP_NUM_THREADS="1", OMP_PROC_BIND="false", OPENBLAS_NUM_THREADS="1")
        sys.exit(subprocess.run([sys.executable, __file__] + sys.argv[1:], env=env).returncode)
    if mode == "worker":
        print(json.dumps(measure(int(sys.argv[2]))))
        return
    if mode in ("fit", "step"):
        res = json.load(open(path))
    else:
        raw, loads = [], []
        for d in DS:
            loads.append(float(open("/proc/loadavg").read().split()[0]))
            p = subprocess.run([sys.executable, __file__, "worker", str(d)], capture_output=True, text=True, timeout=900)
            raw += json.loads(p.stdout.strip().splitlines()[-1])
            L7, rng = c7._load(), np.random.default_rng(3)    # epilogue cost (n = 16 rows x Mf features)
            zg, zu, hb = (rng.standard_normal((16, d)).astype(np.float32) for _ in range(3))
            ts = []
            for _ in range(15):
                t0 = time.perf_counter(); c7.silu_epilogue(zg, zu, hb); ts.append(time.perf_counter() - t0)
            raw.append({"d": d, "kernel": "epilogue", "n": 16, "times_s": ts, "median_s": float(np.median(ts)), "iqr_rel": 0.0})
        res = {"date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "host": os.uname().nodename, "threads": 1,
               "cpu": "Intel Xeon Platinum 8488C (KVM, 16 vCPU shared by 4 coordinators), L2 2 MiB/core, LLC 105 MiB",
               "loadavg_before": loads, "reps": REPS, "pool_bytes": POOL_BYTES, "raw": raw}
    if mode == "step":
        res["step"] = [step(d, E, K) for d in DS for (E, K) in ((256, 2), (128, 4))]
        for s in res["step"]:
            print(s["d"], s["E"], s["K"], "lean x%.3f" % s["speedup_lean"], "recompute x%.3f" % s["speedup_recompute"],
                  {v: {m: round(x * 1e3, 1) for m, x in s["median_s"][v].items()} for v in s["median_s"]}, flush=True)
    res["fit"], e = fit(res["raw"])
    res["calibration_rel_err_e"], res["guard_gamma"] = e, (1 - e) / (1 + e)
    res["regret_factor_plain"], res["regret_factor_guarded"] = c5.regret_factor(e), c5.regret_factor(e) ** 2
    res.pop("thresholds", None), res.pop("thresholds_unguarded", None)       # superseded: the C7 set is not an interval
    res["c7_ranges"] = {d: {op: c7.c7_ranges(d, op, guard_e=e) for op in c7.PAIRS} for d in DS}
    res["c7_ranges_unguarded"] = {d: {op: c7.c7_ranges(d, op, guard_e=0.0) for op in c7.PAIRS} for d in DS}
    for dist in ("uniform", "sampled", "zipf"):
        res[f"n_table_{dist}"] = n_table(e, dist)
    res["traffic"] = [traffic(d, E, K, N) for d in DS for (E, K) in ((32, 2), (64, 8), (256, 2)) for N in N_TABLE]
    rec = []                                     # empirical: measured cost of the dispatched path vs C5 at every cell
    for d in DS:
        cell = {(r["kernel"], r["n"]): r["median_s"] for r in res["raw"] if r["d"] == d}
        for op, (a, b) in c7.PAIRS.items():
            for (k, n), t in sorted(cell.items()):
                kb = (b, n if b == "c5_bwd" else 16 * -(-n // 16))
                if k != a or kb not in cell:
                    continue
                ch, tb = c7.dispatch(n, d, op, guard_e=e), cell[kb]
                rec.append({"d": d, "op": op, "n": n, "c7_ms": t * 1e3, "c5_ms": tb * 1e3, "chosen": ch,
                            "speedup_measured": tb / t, "chosen_le_c5": bool((t if ch == "c7" else tb) <= tb)})
    res["dispatch_check"] = rec
    json.dump(res, open(path, "w"), indent=1, default=float)
    print("CAL = {" + "".join(f"\n    {d}: {{" + ", ".join((f'"{k}": (' + ", ".join(f"{x:.6g}" for x in v) + ")") if
                                                         isinstance(v, tuple) else f'"{k}": {v:.6g}'
                                                         for k, v in c7.CAL[d].items()) + "}," for d in DS) +
          f"\n}}\nCAL_REL_ERR = {e:.4g}")
    print(json.dumps({"c7_ranges": res["c7_ranges"], "unguarded": res["c7_ranges_unguarded"]}, default=float))


if __name__ == "__main__":
    main()
