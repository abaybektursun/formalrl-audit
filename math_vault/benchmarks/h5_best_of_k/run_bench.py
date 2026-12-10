"""H5 benchmark: best-of-K block-E2M1 encoding (impl/h5_best_of_k_fp4.py).

Usage: python benchmarks/h5_best_of_k/run_bench.py [--seeds 64] [--mc-blocks 2097152]
Writes results.json next to this file; RESULTS.md is rendered from it by render_md.py.
Inputs come from benchmarks/h2_hadamard/run_bench.gen (same generators as H2; binary32-stored x).
One tensor (one row of length n) per seed; mean / p99 / max are over seeds.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "impl"), os.path.join(ROOT, "verify")]

import importlib.util  # noqa: E402
import h5_best_of_k_fp4 as M  # noqa: E402
from float_formats import rn_1_8_7  # noqa: E402

_spec = importlib.util.spec_from_file_location("h2_bench", os.path.join(ROOT, "benchmarks", "h2_hadamard", "run_bench.py"))
_h2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_h2)
gen = _h2.gen  # H2 input generators

NS = [1024, 2048, 4096, 8192, 16384, 32768]
BS = [16, 32]
DISTS = ["gaussian", "student_t3", "student_t5", "laplace", "outlier_channels", "sparse_k16", "sparse_1pct",
         "on_grid", "const_mag"]
POOL = tuple(f"{t}/{s}" for t in M.TRANSFORMS for s in ("a6", "a4", "e8"))   # 12 E2M1 = spec 9 + rht3 x 3
GPOOL = POOL + tuple(f"{t}/{s}" for t in M.TRANSFORMS for s in ("i6", "i4"))  # + INT4 grid (IF4) candidates
EXT_K4 = {16: ("none/a6", "none/a4", "rht1/a6", "rht3/a6"), 32: ("none/a6", "none/a4", "rht2/a6", "rht3/a6")}
SETS = {"plain_amax": M.PLAIN_AMAX, "four_over_six": M.FOUR_OVER_SIX, "IF4": M.IF4, "IF4_46": M.IF4_46,
        "ROT1_46": M.ROT1_46, "TWO_BIT": M.TWO_BIT, "EXT8": M.EXT8, "THREE_BIT": M.THREE_BIT}
STRUCT = ["outlier_1pct_x20", "outlier_8ch_x100", "lognormal_ch", "sparse_5pct"]
SPEC = M.ALL_CANDIDATES
SEARCH_N = 4096
DENSE = ["gaussian", "student_t3", "student_t5", "laplace", "outlier_channels"]   # "robust" = worst of these


def agg(v):
    v = np.asarray(v, dtype=np.float64)
    return {"mean": float(v.mean()), "p99": float(np.percentile(v, 99)), "max": float(v.max())}


def subset_rel(E, nx, names, pool=POOL):
    idx = [pool.index(c) for c in names]
    return E[idx].min(axis=0).sum(axis=-1) / nx                     # per seed


def all_subsets(E, nx, kmax=9):
    """DFS over subsets of POOL containing none/a6 (index 0): {mask: per-seed relMSE}."""
    out = {}

    def rec(i, mask, cur, k):
        out[mask] = cur.sum(axis=-1) / nx
        if k == kmax:
            return
        for j in range(i, len(POOL)):
            rec(j + 1, mask | (1 << j), np.minimum(cur, E[j]), k + 1)
    rec(1, 1, E[0], 1)
    return out


def names_of(mask):
    return tuple(POOL[j] for j in range(len(POOL)) if (mask >> j) & 1)


def pareto_search(seeds, rng):
    """Subset search at n = SEARCH_N: per K, best subset by Gaussian ratio and by worst ratio over the
    DENSE inputs, for the spec pool (9), the extended pool (12, adds rht3), and extended subsets that contain
    four-over-six (never worse than four-over-six by construction)."""
    res = {}
    for b in BS:
        per = {}
        for d in DISTS:
            x = gen(d, seeds, SEARCH_N, rng)
            E = M.candidate_sse(x, b, POOL)
            nx = np.sum(x * x, axis=1)
            sub = all_subsets(E, nx)
            fos = subset_rel(E, nx, M.FOUR_OVER_SIX).mean()
            per[d] = {m: (v.mean(), fos) for m, v in sub.items()}
        nondeg = DENSE                     # sparse ratios rest on a handful of multi-nonzero blocks
        rows = []
        for pool_name, allowed, req in (("spec9", set(SPEC), {"none/a6"}), ("ext12", set(POOL), {"none/a6"}),
                                        ("ext12_ge46", set(POOL), set(M.FOUR_OVER_SIX))):
            for K in range(1, 10):
                ms = [m for m in per["gaussian"] if bin(m).count("1") == K and req <= set(names_of(m)) <= allowed]
                if not ms:
                    continue
                g = {m: per["gaussian"][m][0] / per["gaussian"][m][1] for m in ms}
                w = {m: max(per[d][m][0] / per[d][m][1] for d in nondeg) for m in ms}
                for crit, tab in (("gaussian", g), ("robust", w)):
                    m = min(tab, key=tab.get)
                    rows.append({"pool": pool_name, "K": K, "crit": crit, "subset": names_of(m),
                                 "sel_bits_per_elem": M.selector_bits(K) / b, "gauss_ratio": g[m], "worst_ratio": w[m],
                                 "per_dist_ratio": {d: per[d][m][0] / per[d][m][1] if per[d][m][1] > 0 else None
                                                    for d in DISTS}})
        res[b] = rows
    return res


def front(rows, pool, crit):
    key = "gauss_ratio" if crit == "gaussian" else "worst_ratio"
    pts = sorted([r for r in rows if r["pool"] == pool and r["crit"] == crit], key=lambda r: (r["sel_bits_per_elem"], r[key]))
    out, best = [], math.inf
    for r in pts:
        if r[key] < best - 1e-12:
            out.append(r)
            best = r[key]
    return out


def gain_tables(named, seeds, rng):
    res = {}
    for d in DISTS:
        for b in BS:
            for n in NS:
                x = gen(d, seeds, n, rng)
                E = M.candidate_sse(x, b, GPOOL)
                nx = np.sum(x * x, axis=1)
                ent = {}
                for lab, names in named[b].items():
                    v = subset_rel(E, nx, names, GPOOL)
                    ent[lab] = agg(v)
                res[f"{d}|{b}|{n}"] = ent
    return res


def gaussian_mc(named, nblk, rng):
    out = {}
    for b in BS:
        acc = {lab: [] for lab in list(named[b]) + list(GPOOL)}
        chunk = 1 << 17
        for _ in range(max(1, nblk // chunk)):
            X = rng.standard_normal((chunk, b))
            E = M.candidate_sse(X[None], b, GPOOL)[:, 0]              # (20, chunk)
            for lab, names in named[b].items():
                acc[lab].append(E[[GPOOL.index(c) for c in names]].min(0))
            for j, c in enumerate(GPOOL):
                acc[c].append(E[j])
        out[b] = {}
        for lab, v in acc.items():
            v = np.concatenate(v) / b                                  # E||g||^2 = b per block
            out[b][lab] = {"mean": float(v.mean()), "se": float(v.std(ddof=1) / math.sqrt(v.size)), "blocks": int(v.size)}
    return out


def mask_ablation(seeds, rng):
    """{none,rht1,rht2}/a6 with designed masks vs d2 = d1 * Walsh row (degenerate) vs random masks."""
    out = {}
    for b in BS:
        x = gen("gaussian", seeds, SEARCH_N, rng)
        nx = np.sum(x * x, axis=1)
        d1, d2, d3 = M.sign_vectors(b)
        walsh = np.array([(-1.0) ** bin(5 & i).count("1") for i in range(b)])
        names = ("none/a6", "rht1/a6", "rht2/a6", "rht1/a4", "rht2/a4")
        cfg = {"designed": (d1, d2, d3), "walsh_related": (d1, d1 * walsh, d3)}
        for r in range(8):
            cfg[f"random{r}"] = tuple(rng.choice([-1.0, 1.0], b) for _ in range(3))
        out[b] = {}
        for lab, sg in cfg.items():
            E = M.candidate_sse(x, b, names, signs=sg)
            out[b][lab] = {"K3_a6": float((E[:3].min(0).sum(-1) / nx).mean()),
                           "K2_rht_pair_a6": float((E[1:3].min(0).sum(-1) / nx).mean()),
                           "K5": float((E.min(0).sum(-1) / nx).mean())}
    return out


def precision_parity(named, seeds, rng):
    out = {}
    for d in ("gaussian", "student_t3", "outlier_channels"):
        for b in BS:
            x = gen(d, seeds, SEARCH_N, rng)
            x187 = np.asarray(rn_1_8_7(x), dtype=np.float64)
            for lab in ("plain_amax", "four_over_six", "ext_K8", "TWO_BIT"):
                cand = named[b][lab]
                r = {}
                for tag, xin, sf in (("fp64", x, "fp64"), ("in187", x187, "fp64"), ("in187_s187", x187, "187")):
                    xh = M.decode(*M.encode(xin, b, cand, scale_fmt=sf), candidates=cand)
                    r[tag] = float(np.mean(np.sum((xh - x) ** 2, axis=1) / np.sum(x * x, axis=1)))
                out[f"{d}|{b}|{lab}"] = r
    return out


def structured(name, rng, R=256, n=4096):
    """256 x 4096 tensors (2^20 elements) as in notes/coord-4/h5_theory.md sec. 2 (structured.py)."""
    x = rng.standard_normal((R, n))
    if name == "outlier_1pct_x20":
        x[:, rng.choice(n, 41, replace=False)] *= 20.0
    elif name == "outlier_8ch_x100":
        x[:, rng.choice(n, 8, replace=False)] *= 100.0
    elif name == "lognormal_ch":
        x *= np.exp(rng.standard_normal((1, n)))
    elif name == "sparse_5pct":
        x *= rng.random((R, n)) < 0.05
    return x.astype(np.float32).astype(np.float64)


def if4_compare(seeds, nblk):
    """Equal-side-bit comparison against IF4 (side bits = M.side_bits). dense: per-seed-mean ratios to
    four-over-six at n = SEARCH_N (fresh rng 20261203 per scale format; source of M.PARETO); structured:
    whole-tensor ratios; gauss_mc: relMSE of iid N(0,1) blocks times 2^U (U ~ U[0,1), as the theorist's
    if4_compare.py) with 16-batch standard errors."""
    out = {"sets": {k: [list(v), M.side_bits(v)] for k, v in SETS.items()}, "dense": {}, "structured": {}, "gauss_mc": {}}
    pool = M.THREE_BIT                                                # every set in SETS is a subset
    for sf in ("fp64", "e4m3"):
        rng = np.random.default_rng(20261203)
        for b in BS:
            for d in DENSE:
                x = gen(d, seeds, SEARCH_N, rng)
                E = M.candidate_sse(x, b, pool, scale_fmt=sf)
                nx = np.sum(x * x, axis=1)
                r = {k: float(subset_rel(E, nx, v, pool).mean()) for k, v in SETS.items()}
                out["dense"][f"{sf}|{b}|{d}"] = r
        rng = np.random.default_rng(7)
        for b in BS:
            for name in STRUCT:
                x = structured(name, rng)
                E = M.candidate_sse(x, b, pool, scale_fmt=sf)
                nx = np.sum(x * x)
                out["structured"][f"{sf}|{b}|{name}"] = {k: float(E[[pool.index(c) for c in v]].min(0).sum() / nx)
                                                         for k, v in SETS.items()}
    rng = np.random.default_rng(4242)
    for b in BS:
        X = rng.standard_normal((nblk, b)) * 2.0 ** rng.random((nblk, 1))
        en = (X * X).sum(1).reshape(16, -1).sum(1)
        for sf in ("fp64", "e4m3"):
            E = M.candidate_sse(X[None], b, pool, scale_fmt=sf)[:, 0]
            ent = {}
            for k, v in SETS.items():
                bt = E[[pool.index(c) for c in v]].min(0).reshape(16, -1).sum(1) / en
                ent[k] = {"mean": float(E[[pool.index(c) for c in v]].min(0).sum() / en.sum()),
                          "se": float(bt.std(ddof=1) / math.sqrt(16)), "blocks": nblk}
            out["gauss_mc"][f"{sf}|{b}"] = ent
    return out


def timing(named):
    rng = np.random.default_rng(5)
    x = rng.standard_normal((8, 32768))
    out = {}
    for b in BS:
        for lab in ("plain_amax", "four_over_six", "IF4_46", "ext_K8", "TWO_BIT"):
            cand = named[b][lab]
            t = time.perf_counter()
            enc = M.encode(x, b, cand)
            t1 = time.perf_counter()
            M.decode(*enc, candidates=cand)
            t2 = time.perf_counter()
            out[f"b{b}|{lab}"] = {"enc_ns_per_elem": (t1 - t) / x.size * 1e9, "dec_ns_per_elem": (t2 - t1) / x.size * 1e9}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=64)
    ap.add_argument("--mc-blocks", type=int, default=1 << 21)
    ap.add_argument("--if4-blocks", type=int, default=1 << 19)
    a = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(20261203)
    par = pareto_search(a.seeds, rng)
    named = {}
    for b in BS:
        rows = par[b]
        pick = lambda pool, K, crit="robust": next(r["subset"] for r in rows if r["pool"] == pool and r["K"] == K and r["crit"] == crit)
        named[b] = {"plain_amax": M.PLAIN_AMAX, "four_over_six": M.FOUR_OVER_SIX,
                    "adapt_blk": ("none/a6", "rht1/a6"), "spec_K4": pick("spec9", 4, "gaussian"),
                    "spec_K8": pick("spec9", 8, "gaussian"), "spec_all9": SPEC,
                    "ext_K4": EXT_K4[b], "ext_K8": M.EXT8, "IF4_46": M.IF4_46, "TWO_BIT": M.TWO_BIT}
    res = {"seeds": a.seeds, "search_n": SEARCH_N, "pool": POOL, "named": {str(b): named[b] for b in BS},
           "pareto_rows": {str(b): par[b] for b in BS},
           "fronts": {str(b): {f"{p}|{c}": front(par[b], p, c) for p in ("spec9", "ext12", "ext12_ge46") for c in ("gaussian", "robust")}
                      for b in BS}}
    res["gains"] = gain_tables(named, a.seeds, rng)
    res["gaussian_mc"] = gaussian_mc(named, a.mc_blocks, rng)
    res["mask_ablation"] = mask_ablation(a.seeds, rng)
    res["precision_parity"] = precision_parity(named, a.seeds, rng)
    res["costs"] = {f"{b}|{lab}": M.costs(b, c) for b in BS for lab, c in named[b].items()}
    res["guard"] = {f"{b}|{bud}|{rob}": M.choose_K(b, bud, robust=rob) for b in BS
                    for bud in (0.0, 1 / b, 2 / b, 3 / b, 0.25) for rob in (True, False)}
    res["if4"] = if4_compare(a.seeds, a.if4_blocks)
    res["timing"] = timing(named)
    res["wall_s"] = time.time() - t0
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("wall", res["wall_s"])


if __name__ == "__main__":
    main()
