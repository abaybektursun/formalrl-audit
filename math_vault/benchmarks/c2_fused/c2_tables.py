"""FLOP / saved-state tables for DERIVATION.md section 7 (closed forms of c2_ref.flops_bucket; no timing).

Run:  python3 c2_tables.py            -> markdown on stdout, c2_flop_tables.json next to this file
"""
import os as _os, sys as _sys
VERIFY_DIR = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))), "verify")
_sys.path.insert(0, VERIFY_DIR)
import json
import os

import numpy as np

import c2_ref as C

NS = [1024, 2048, 4096, 8192, 16384, 32768]


def zipf_sizes(total, E):
    w = 1.0 / np.arange(1, E + 1)
    sz = np.floor(total * w / w.sum()).astype(int)
    sz[0] += total - sz.sum()
    return sz


def table(d, M, s, p, E, K, ragged, nu=1):
    rows = []
    for N in NS:
        tot = N * K
        sizes = zipf_sizes(tot, E) if ragged else np.full(E, tot // E)
        tr = C.hybrid_total(sizes, "train", d, M, s, menu=("F", "MF", "M"))
        inf = C.hybrid_total(sizes, "infer", d, M, s, nu=nu, menu=("F", "M"))
        fr = sum(C.flops_bucket("Fr", "train", int(n), d, M, s) for n in sizes)
        rows.append({
            "N": N, "nnz": int(sizes.sum()), "Nr_min": int(sizes.min()), "Nr_max": int(sizes.max()),
            "train": {k: float(v) for k, v in tr.items()}, "train_Fr": float(fr),
            "infer": {k: float(v) for k, v in inf.items()},
            "D_path_train": 6 * int(sizes.sum()) * M * p, "D_path_infer": 2 * int(sizes.sum()) * M * p,
            "saved_scalars": {"full": int(sizes.sum()) * (2 * M + 2 * s), "lean": int(sizes.sum()) * 2 * M, "none": 0,
                              "naive_tape": int(sizes.sum()) * (d + 4 * M + p + 2 * s) + 2 * E * M * d},
        })
    return rows


def md(rows, title):
    out = [f"**{title}**", "",
           "| N | N_r (min..max) | train F | train MF | train M | train Hy | Hy/M | infer F | infer M | infer Hy | saved 'full' (scalars) | 'lean' | naive tape |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        t, i, sv = r["train"], r["infer"], r["saved_scalars"]
        out.append(f"| {r['N']} | {r['Nr_min']}..{r['Nr_max']} | {t['F']:.3e} | {t['MF']:.3e} | {t['M']:.3e} | {t['Hy']:.3e} | "
                   f"{t['Hy'] / t['M']:.3f} | {i['F']:.3e} | {i['M']:.3e} | {i['Hy']:.3e} | {sv['full']:.3e} | {sv['lean']:.3e} | {sv['naive_tape']:.3e} |")
    return "\n".join(out)


if __name__ == "__main__":
    res = {}
    cfgs = [
        ("d=M=p=1024, s=32, E=64, K=8, balanced", dict(d=1024, M=1024, s=32, p=1024, E=64, K=8, ragged=False)),
        ("d=M=p=1024, s=32, E=256, K=2, balanced", dict(d=1024, M=1024, s=32, p=1024, E=256, K=2, ragged=False)),
        ("d=M=p=1024, s=32, E=64, K=8, Zipf(1) bucket loads", dict(d=1024, M=1024, s=32, p=1024, E=64, K=8, ragged=True)),
        ("d=M=p=256, s=8, E=128, K=4, Zipf(1) bucket loads", dict(d=256, M=256, s=8, p=256, E=128, K=4, ragged=True)),
    ]
    for title, kw in cfgs:
        rows = table(**kw)
        res[title] = rows
        print(md(rows, title))
        print()
    cross = {}
    for d, M, s in [(1024, 1024, 32), (1024, 1024, 8), (256, 256, 8), (256, 256, 32), (128, 128, 32), (256, 1024, 8), (4096, 1024, 32)]:
        cross[f"d={d},M={M},s={s}"] = {
            "N*_inf(nu=1) F|M": float(C.crossover("F", "M", "infer", d, M, s)),
            "N*_train F|MF": float(C.crossover("F", "MF", "train", d, M, s)),
            "N*_train F|M": float(C.crossover("F", "M", "train", d, M, s)),
            "Fr|R infer": float(C.crossover("Fr", "R", "infer", d, M, s)),
            "Fr|MF train": float(C.crossover("Fr", "MF", "train", d, M, s)),
            "thin dM/(d+M)": d * M / (d + M),
        }
    print("| (d, M, s) | N*_inf (F vs M, nu=1) | N*_train (F vs MF) | N*_train (F vs M) | Fr vs R (infer) | Fr vs MF (train) |")
    print("|---|---|---|---|---|---|")
    for k, v in cross.items():
        print(f"| {k} | {v['N*_inf(nu=1) F|M']:.1f} | {v['N*_train F|MF']:.1f} | {v['N*_train F|M']:.1f} | {v['Fr|R infer']:.1f} | {v['Fr|MF train']:.1f} |")
    res["crossovers"] = cross
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "c2_flop_tables.json"), "w") as f:
        json.dump(res, f, indent=1)
