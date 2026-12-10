"""H2 benchmark: randomized Hadamard + block-E2M1 quantization error, scale modes, rotation rules,
Gate-3 cost table and the (1,8,7) FWHT rounding check.

Usage: python benchmarks/h2_hadamard/run_bench.py [--seeds 32] [--quick]
Writes benchmarks/h2_hadamard/results.json. Thread env vars are left at their defaults.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "verify"))

import h2_hadamard_e2m1_ref as H  # noqa: E402
from float_formats import rn_1_8_7  # noqa: E402

NS = [1024, 2048, 4096, 8192, 16384, 32768]
BS = [16, 32]
MODES = list(H.SCALE_MODES)
INPUTS = ["gaussian", "student_t3", "student_t5", "laplace", "outlier_channels",
          "sparse_k16", "sparse_1pct", "const_mag", "on_grid"]


def gen(name: str, S: int, n: int, rng: np.random.Generator) -> np.ndarray:
    if name == "gaussian":
        x = rng.standard_normal((S, n))
    elif name == "student_t3":
        x = rng.standard_t(3, (S, n))
    elif name == "student_t5":
        x = rng.standard_t(5, (S, n))
    elif name == "laplace":
        x = rng.laplace(size=(S, n))
    elif name == "outlier_channels":
        x = rng.standard_normal((S, n))
        k = max(1, n // 100)
        for i in range(S):
            idx = rng.choice(n, k, replace=False)
            x[i, idx] *= 50.0
    elif name in ("sparse_k16", "sparse_1pct"):
        k = 16 if name == "sparse_k16" else max(1, n // 100)
        x = np.zeros((S, n))
        for i in range(S):
            idx = rng.choice(n, k, replace=False)
            x[i, idx] = rng.standard_normal(k)
    elif name == "const_mag":
        x = rng.choice(np.array([-1.0, 1.0]), size=(S, n))
    elif name == "on_grid":
        signed = np.concatenate([-H.GRID[1:], H.GRID])
        x = rng.choice(signed, size=(S, n))
        xb = x.reshape(S, n // 16, 16)
        pos = rng.integers(0, 16, size=(S, n // 16))
        sg = rng.choice(np.array([-6.0, 6.0]), size=(S, n // 16))
        np.put_along_axis(xb, pos[..., None], sg[..., None], axis=2)
        x = xb.reshape(S, n) * np.ldexp(1.0, rng.integers(-4, 5, size=(S, 1)))
    else:
        raise ValueError(name)
    return x.astype(np.float32).astype(np.float64)


def sse_blocks(y, b, mode):
    """Quantize y (S, n) and return per-row SSE, per-block SSE (S, n/b), saturation fraction per row."""
    q, s = H.quantize_blocks(y, b, mode)
    yhat = H.dequantize(q, s, b)
    e2 = (y - yhat) ** 2
    S, n = y.shape
    blk = e2.reshape(S, n // b, b).sum(axis=2)
    sat = (np.abs(y).reshape(S, n // b, b) > 6.0 * s[..., None] * (1 + 1e-15)).mean(axis=(1, 2))
    return blk.sum(axis=1), blk, sat, yhat


def agg(v):
    v = np.asarray(v, dtype=np.float64)
    return {"mean": float(v.mean()), "p99": float(np.percentile(v, 99)), "max": float(v.max()),
            "min": float(v.min())}


# ----------------------------------------------------------------------------------------------
# Gate-3 cost model
# ----------------------------------------------------------------------------------------------
def sort_cmp(M: int) -> int:
    """Worst-case comparisons of binary merge sort on M keys: M*ceil(lg M) - 2^ceil(lg M) + 1."""
    c = math.ceil(math.log2(M))
    return M * c - (1 << c) + 1


def ops_per_block(mode: str, b: int, e8m0_evals: float = 0.0, e8m0_lb: float = 0.0) -> dict:
    """Operation counts per block of b elements (encoder side; dequant counted separately).
    flops = +,-,*,/ ; cmp = comparisons/max/min (incl. 3 per element for the 7-midpoint binary search)."""
    amax_cmp = b - 1
    quant = {"flops": b + 1, "cmp": 3 * b}          # 1 reciprocal + b multiplies, 3-cmp grid search
    err_eval = {"flops": 4 * b, "cmp": 3 * b}        # x*r, RN, q*s, x - q*s, square-accumulate (2)
    if mode in ("amax_exact", "amax_187", "amax_e8m0", "amax_e8m0_ocp"):
        return {"flops": quant["flops"] + 1, "cmp": amax_cmp + quant["cmp"] + (1 if mode != "amax_exact" else 0)}
    if mode == "four_over_six":
        return {"flops": 2 * (err_eval["flops"] + 1) + 2 + quant["flops"],
                "cmp": amax_cmp + 2 * err_eval["cmp"] + 1 + quant["cmp"]}
    if mode == "mse_opt_exact":
        M = 7 * b
        fl = M + M + 2 * M + 8 * M + 3 * err_eval["flops"] + quant["flops"]   # bp, dA, 2 cumsums, M quads, refine
        cm = sort_cmp(M) + 2 * M + M + 3 * err_eval["cmp"] + quant["cmp"]     # sort, clip, argmin, refine
        return {"flops": fl, "cmp": cm}
    if mode == "mse_opt_e8m0":
        fl = e8m0_evals * err_eval["flops"] + e8m0_lb * 3 * b + quant["flops"]
        cm = amax_cmp + e8m0_evals * err_eval["cmp"] + e8m0_lb * b + quant["cmp"]
        return {"flops": fl, "cmp": cm}
    raise ValueError(mode)


def gate3_table(e8m0_stats: dict) -> list:
    rows = []
    for n in NS:
        m = int(math.log2(n))
        for b in BS:
            for mode in MODES:
                ev, lb = e8m0_stats.get(b, (0.0, 0.0))
                ob = ops_per_block(mode, b, ev, lb)
                nb = n // b
                q_ops = nb * (ob["flops"] + ob["cmp"])
                fwht_add = n * m
                fwht_blk = n * int(math.log2(b))
                row = {
                    "n": n, "b": b, "mode": mode,
                    "fwht_full_addsub": fwht_add, "fwht_blk_addsub": fwht_blk,
                    "sign_flips": n, "normalize_mul": n, "normalize_mul_note": "0 if folded into the block scale",
                    "quant_flops": nb * ob["flops"], "quant_cmp": nb * ob["cmp"],
                    "quant_ops_per_elem": (ob["flops"] + ob["cmp"]) / b,
                    "dequant_mul": n,
                    "total_ops_none": q_ops + n,
                    "total_ops_full_rot": q_ops + n + 2 * fwht_add + 2 * n,   # fwd + inverse FWHT, 2 sign passes
                    "ratio_quant_over_fwht": q_ops / fwht_add,
                    "bytes_in_fp32": 4 * n, "bytes_in_187": 2 * n,
                    "bytes_out_codes": n // 2, "bytes_out_scales": nb * H.SCALE_BYTES[mode],
                    "bits_per_elem": 4 + 8 * H.SCALE_BYTES[mode] / b,
                    "bytes_signs": n // 8, "bytes_signs_note": "or an 8-byte RNG seed",
                    "workspace_bytes_fwht_inplace": 0,
                    "workspace_bytes_fwht_outofplace_fp32": 4 * n,
                    "workspace_bytes_mse_opt_per_block": (7 * b * 5) if mode == "mse_opt_exact" else 0,
                }
                rows.append(row)
    return rows


# ----------------------------------------------------------------------------------------------
# (1,8,7) FWHT rounding check
# ----------------------------------------------------------------------------------------------
def fwht_187_check(S: int, rng) -> list:
    out = []
    u = H.U_187
    for n in NS:
        m = int(math.log2(n))
        bound = (1 + u) ** (m + 2 * (m % 2)) - 1
        for name in ("gaussian", "student_t3", "outlier_channels"):
            x = gen(name, S, n, rng)
            xr = np.asarray(rn_1_8_7(x), dtype=np.float64)
            y = H.fwht(xr)
            yr = np.asarray(H.fwht(x, round_fn=rn_1_8_7), dtype=np.float64)
            err = np.linalg.norm(yr - y, axis=1) / np.linalg.norm(xr, axis=1)
            err_in = np.linalg.norm(yr - H.fwht(x), axis=1) / np.linalg.norm(x, axis=1)
            out.append({"n": n, "m": m, "input": name,
                        "normwise_rel_err_max": float(err.max()), "normwise_rel_err_mean": float(err.mean()),
                        "incl_input_rounding_max": float(err_in.max()),
                        "bound_(1+u)^(m+2[m odd])-1": bound, "m_u": m * u,
                        "max_over_m_u": float(err.max() / (m * u)),
                        "mean_over_sqrt_m_u": float(err.mean() / (math.sqrt(m) * u)),
                        "bound_holds": bool(err.max() <= bound)})
    return out


# ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=32)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--render-only", action="store_true")
    args = ap.parse_args()
    if args.render_only:
        _render_only()
        return
    S = args.seeds
    ns = NS[:2] if args.quick else NS
    t_start = time.time()
    rng = np.random.default_rng(20261203)
    res = {"meta": {"seeds": S, "ns": ns, "bs": BS, "modes": MODES, "inputs": INPUTS,
                    "tie_rule": "RN to even code (OCP MX); saturate at 6",
                    "metric": "rel_mse = ||x - xhat||^2 / ||x||^2 per seed (x in binary32), aggregated over seeds",
                    "env_threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")}}}
    res["self_check"] = H.self_check(seed=1)
    print("self_check", res["self_check"], flush=True)

    table = {}
    rot_hurts = []
    rot_hurts_blk = []
    adaptive = {}
    gains = {}
    parseval_max = 0.0
    e8m0_eval_acc = {b: [0.0, 0.0, 0] for b in BS}
    for name in INPUTS:
        table[name] = {}
        for n in ns:
            x = gen(name, S, n, rng)
            nx2 = np.sum(x * x, axis=1)
            nx2 = np.where(nx2 > 0, nx2, 1.0)
            d = rng.choice(np.array([-1.0, 1.0]), size=(S, n))
            y_full = H.fwht(x * d)
            table[name][n] = {}
            for b in BS:
                y_blk = H.fwht((x * d).reshape(S, n // b, b)).reshape(S, n)
                cell = {}
                per = {}
                for rot, y in (("none", x), ("full", y_full), ("blk", y_blk)):
                    cell[rot] = {}
                    for mode in MODES:
                        sse, blk, sat, yhat = sse_blocks(y, b, mode)
                        r = sse / nx2
                        per[(rot, mode)] = (r, blk)
                        st = agg(r)
                        st["sat_frac_mean"] = float(sat.mean())
                        cell[rot][mode] = st
                        if rot == "full" and mode == "mse_opt_exact" and n <= 4096:
                            xhat = H.irht(yhat, d)   # Parseval check through the real inverse
                            r2 = np.sum((x - xhat) ** 2, axis=1) / nx2
                            parseval_max = max(parseval_max, float(np.max(np.abs(r2 - r) / np.maximum(r, 1e-300))))
                        if mode == "mse_opt_e8m0" and rot == "full":
                            _, _, cnt = H.mse_opt_e8m0_blocks(y.reshape(-1, b), return_count=True)
                            e8m0_eval_acc[b][0] += float(cnt.sum())
                            e8m0_eval_acc[b][2] += cnt.size
                # adaptive rules
                ad = {}
                for mode in MODES:
                    rn_, bn_ = per[("none", mode)]
                    rf_, _ = per[("full", mode)]
                    rb_, bb_ = per[("blk", mode)]
                    best_t = np.minimum(rn_, rf_)
                    adapt_blk = np.minimum(bn_, bb_).sum(axis=1) / nx2
                    # proxy: rotate iff sum of squared block amax decreases under the full RHT
                    am_n = (np.abs(x).reshape(S, n // b, b).max(axis=2) ** 2).sum(axis=1)
                    am_f = (np.abs(y_full).reshape(S, n // b, b).max(axis=2) ** 2).sum(axis=1)
                    proxy = np.where(am_f < am_n, rf_, rn_)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        regret = np.where(best_t > 0, proxy / best_t, np.where(proxy > 0, np.inf, 1.0))
                        reg_full = np.where(rn_ > 0, rf_ / rn_, np.where(rf_ > 0, np.inf, 1.0))
                    ad[mode] = {"adapt_tensor": agg(best_t), "adapt_blk": agg(adapt_blk),
                                "proxy_tensor": agg(proxy), "proxy_regret_max": float(regret.max()),
                                "proxy_rotates_frac": float(np.mean(am_f < am_n)),
                                "full_over_none_max": float(reg_full.max()),
                                "full_over_none_mean": float(np.mean(rf_) / max(np.mean(rn_), 1e-300)),
                                "adapt_blk_over_adapt_tensor_mean": float(np.mean(adapt_blk) / max(np.mean(best_t), 1e-300))}
                    mf, mn_ = float(np.mean(rf_)), float(np.mean(rn_))
                    dif = rf_ - rn_
                    sd = float(np.std(dif, ddof=1))
                    tstat = float(np.mean(dif) / (sd / math.sqrt(S))) if sd > 0 else (float("inf") if np.mean(dif) > 0 else 0.0)
                    if mf > mn_ * (1 + 1e-9):
                        rot_hurts.append({"input": name, "n": n, "b": b, "mode": mode,
                                          "none_mean": mn_, "full_mean": mf,
                                          "ratio": (mf / mn_) if mn_ > 0 else float("inf"),
                                          "paired_t": tstat, "significant_t>3": bool(tstat > 3)})
                    for rr, lab in ((rb_, "blk"),):
                        if float(np.mean(rr)) > mn_ * (1 + 1e-9):
                            d2 = rr - rn_
                            sd2 = float(np.std(d2, ddof=1))
                            t2 = float(np.mean(d2) / (sd2 / math.sqrt(S))) if sd2 > 0 else float("inf")
                            rot_hurts_blk.append({"input": name, "n": n, "b": b, "mode": mode, "none_mean": mn_,
                                                  "blk_mean": float(np.mean(rr)),
                                                  "ratio": float(np.mean(rr)) / mn_ if mn_ > 0 else float("inf"),
                                                  "paired_t": t2, "significant_t>3": bool(t2 > 3)})
                adaptive.setdefault(name, {}).setdefault(n, {})[b] = ad
                # gain of mse-optimal scale over amax (per rotation), ratio of means and worst per-seed ratio
                g = {}
                for rot in ("none", "full", "blk"):
                    ra = per[(rot, "amax_exact")][0]
                    ro = per[(rot, "mse_opt_exact")][0]
                    with np.errstate(divide="ignore", invalid="ignore"):
                        pr = np.where(ro > 0, ra / ro, 1.0)
                    g[rot] = {"amax_over_mseopt_mean_ratio": float(ra.mean() / ro.mean()) if ro.mean() > 0 else None,
                              "per_seed_min": float(pr.min()), "per_seed_max": float(pr.max())}
                    for mode in ("four_over_six", "mse_opt_e8m0", "amax_e8m0", "amax_187", "amax_e8m0_ocp"):
                        rm = per[(rot, mode)][0]
                        g[rot][f"{mode}_over_mseopt_mean_ratio"] = float(rm.mean() / ro.mean()) if ro.mean() > 0 else None
                    # fraction of the amax->mseopt gain captured by cheap modes
                    for mode in ("four_over_six", "mse_opt_e8m0"):
                        rm = per[(rot, mode)][0]
                        den = ra.mean() - ro.mean()
                        g[rot][f"{mode}_gain_captured"] = float((ra.mean() - rm.mean()) / den) if den > 0 else None
                gains.setdefault(name, {}).setdefault(n, {})[b] = g
                table[name][n][b] = cell
            print(f"{name:18s} n={n:6d} done  t={time.time() - t_start:6.1f}s", flush=True)

    res["parseval_vs_true_inverse_max_rel_diff"] = parseval_max
    res["rel_mse"] = table
    res["adaptive"] = adaptive
    res["gains"] = gains
    res["rotation_hurts"] = rot_hurts
    res["blk_rotation_hurts"] = rot_hurts_blk
    e8 = {}
    for b in BS:
        tot, _, cnt = e8m0_eval_acc[b]
        e8[b] = (tot / max(cnt, 1), 1.0)   # mean f-evaluations per block; ~1 LB evaluation per block
    res["mse_opt_e8m0_mean_evals_per_block"] = {str(b): e8[b][0] for b in BS}
    res["gate3"] = gate3_table(e8)

    # timings (numpy reference implementation, NOT a fused kernel) at n = 32768, S = 8 rows
    tim = {}
    xt = rng.standard_normal((8, 32768))
    for b in BS:
        for mode in MODES:
            t0 = time.perf_counter()
            for _ in range(3):
                H.quantize_blocks(xt, b, mode)
            tim[f"b{b}_{mode}"] = (time.perf_counter() - t0) / 3 / (8 * 32768) * 1e9
    t0 = time.perf_counter()
    for _ in range(3):
        H.fwht(xt)
    tim["fwht_full_n32768"] = (time.perf_counter() - t0) / 3 / (8 * 32768) * 1e9
    res["timing_ns_per_elem_numpy_ref"] = tim

    res["fwht_187"] = fwht_187_check(S, rng)
    # end-to-end: RHT computed in (1,8,7) vs binary64, then quantization (amax_exact & mse_opt_exact)
    e2e = []
    for n in ns:
        x = gen("student_t3", S, n, rng)
        d = rng.choice(np.array([-1.0, 1.0]), size=(S, n))
        for b in BS:
            for mode in ("amax_exact", "mse_opt_exact"):
                r64, r187 = [], []
                for i in range(S):
                    x_in, xh, _ = H.pipeline(x[i], b, mode, rot="full", signs=d[i], input_fmt="187")
                    r64.append(H.error_stats(x_in, xh)["rel_mse"])
                    x_in, xh, _ = H.pipeline(x[i], b, mode, rot="full", signs=d[i], input_fmt="187",
                                             fwht_round_fn=rn_1_8_7)
                    r187.append(H.error_stats(x_in, xh)["rel_mse"])
                e2e.append({"n": n, "b": b, "mode": mode, "rel_mse_fwht64_mean": float(np.mean(r64)),
                            "rel_mse_fwht187_mean": float(np.mean(r187)),
                            "ratio": float(np.mean(r187) / np.mean(r64))})
    res["e2e_fwht187_student_t3"] = e2e
    res["meta"]["wall_seconds"] = time.time() - t_start
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(res, f, indent=1, default=lambda o: o if not isinstance(o, np.generic) else o.item())
    print("wrote results.json; wall", res["meta"]["wall_seconds"])
    _render_only()   # render from the JSON (string keys)




# ----------------------------------------------------------------------------------------------
# RESULTS.md rendering (python run_bench.py --render-only re-renders from results.json)
# ----------------------------------------------------------------------------------------------
def render_md(res: dict) -> str:
    L = []
    w = L.append
    meta = res["meta"]
    w("# H2 benchmark: randomized Hadamard + block-E2M1 quantization\n")
    w(f"Generated by `benchmarks/h2_hadamard/run_bench.py --seeds {meta['seeds']}` "
      f"(wall {meta.get('wall_seconds', 0):.0f} s, thread env left at default {meta['env_threads']}). "
      "Reference implementation: `verify/h2_hadamard_e2m1_ref.py`.\n")
    w("Metric: per-seed relative MSE `||x - xhat||^2 / ||x||^2` (x stored in binary32; rotation and "
      "quantization arithmetic in binary64 unless stated). Mean / p99 / max are over seeds. Tie rule: RN to even "
      "code (OCP MX), saturating at 6. Rotations: `none`; `full` = length-n RHT `H D`; `blk` = independent size-b RHT "
      "inside each quantization block.\n")
    w("## 0. Headline findings (48 seeds; numbers are quoted from the tables below)\n")
    w("* **Rotation is not a free win with b = 16/32 per-block scales.** A full RHT drives every input to the iid-Gaussian "
      "constant (b=16: amax_exact 8.86e-3, four_over_six 7.40e-3, mse_opt_exact 6.09e-3; b=32: 1.02e-2 / 9.26e-3 / 7.83e-3). "
      "It is significantly worse than no rotation (paired t > 3) for outlier channels (x1.4-2.5 under amax), "
      "sparse (x11 to x8e4), constant-magnitude and on-grid inputs (0 to Gaussian level), and also for iid t3/t5/Laplace "
      "under amax_exact at b=16 (x1.07-1.13). It helps heavy tails mainly under power-of-two scales (t3, b=16: amax_e8m0 1.76e-2 to 1.28e-2) "
      "and under mse_opt_exact (t3: 6.45e-3 to 6.09e-3).")
    w("* **Exact MSE-optimal scale:** amax_exact/mse_opt_exact = 1.455 (b=16) and 1.30 (b=32) on Gaussian/rotated data (1.6 / 1.1 dB); "
      "four_over_six captures about 53% (b=16) and 40% (b=32) of that gain at about 19 ops/elem versus 171; mse_opt_e8m0 "
      "is worse than amax_exact (the power-of-two grid costs more than the search gains).")
    w("* **(1,8,7)-rounded amax scale:** in about 1/(2b) of the elements (the block max when rn rounds the scale down) "
      "|x/s| lands in (6, 6.0235] and saturates; the relMSE cost is +0.01% (Gaussian). On constant-magnitude data it "
      "leaves a floor of 3.8e-6 because rn(1/6) = 0.16699 > 1/6. The OCP floor-based E8M0 rule saturates 4.7% of elements "
      "(b=16, rotated Gaussian) and is the worst amax rule at b=16 (1.39e-2 vs 1.27e-2 for the round-up E8M0 rule).")
    w("* **Crossover guard:** the cheap proxy 'rotate iff the sum of block amax^2 drops' has regret up to x4.9 (outlier channels) and is "
      "unbounded on sparse data. Keeping the better of none/full per tensor (1 bit, one extra quantization pass) is never worse "
      "by construction. Choosing none/blk per block (1 bit per block, size-b RHT) is never worse and is 0.79x adapt_tensor even on "
      "Gaussian data (a best-of-2-encodings effect).")
    w("* **(1,8,7) FWHT:** normwise error max is about 0.12-0.16 m u and mean about 0.46-0.48 sqrt(m) u (random walk); the deterministic bound "
      "(1+u)^(m+2[m odd]) - 1 holds with a 6-8x margin. End to end it changes relMSE by <= 0.8%.\n")
    w("* **Cross-check with the theorist (notes/coord-4/h2_theory.md):** quadrature constants kappa_G(16) = 8.8631e-3 and "
      "kappa_G(32) = 1.02204e-2 agree with the Monte Carlo values here (8.8630e-3 +- 5e-6 and 1.0216e-2 +- 9e-6, 2^22 samples). "
      "Caveat: for Sylvester H with aligned blocks, H_n = H_{n/b} (x) H_b, so each rotated block is H_b z/sqrt(n) with z_q a Rademacher "
      "sum over the residue class q mod b. The Gaussian limit holds only when the residue energies are equal (true for the iid inputs "
      "used here). Structured x (single residue class, smooth cosines) can deviate either way. `tie='float_formats'` in "
      "the reference reproduces the shared quantizer's lower-index tie rule.\n")
    w("## 1. Exactness checks (`self_check`)\n")
    w("| check | value |\n|---|---|")
    for k, v in res["self_check"].items():
        w(f"| {k} | {v:.3g} |" if isinstance(v, float) else f"| {k} | {v} |")
    w(f"| Parseval: transformed-domain relMSE vs true inverse RHT (max rel diff) | {res['parseval_vs_true_inverse_max_rel_diff']:.2g} |\n")
    modes_show = ["amax_exact", "amax_187", "amax_e8m0", "amax_e8m0_ocp", "four_over_six", "mse_opt_e8m0", "mse_opt_exact"]
    for n in ("1024", "32768"):
        for b in ("16", "32"):
            if n not in next(iter(res["rel_mse"].values())):
                continue
            w(f"## 2.{n}.{b} Mean relMSE, n = {n}, b = {b}  (rows: input / rotation)\n")
            w("| input | rot | " + " | ".join(modes_show) + " |")
            w("|---|---|" + "---|" * len(modes_show))
            for name, t in res["rel_mse"].items():
                for rot in ("none", "full", "blk"):
                    c = t[n][b][rot]
                    w(f"| {name} | {rot} | " + " | ".join(f"{c[m]['mean']:.3e}" for m in modes_show) + " |")
            w("")
    # p99 / max for the two main modes
    w("## 3. Tail over seeds (n = 32768, b = 16): p99 and max of per-seed relMSE\n")
    w("| input | rot | amax_exact p99 | amax_exact max | mse_opt_exact p99 | mse_opt_exact max | amax_187 sat frac |")
    w("|---|---|---|---|---|---|---|")
    nn = "32768" if "32768" in next(iter(res["rel_mse"].values())) else str(meta["ns"][-1])
    for name, t in res["rel_mse"].items():
        for rot in ("none", "full", "blk"):
            c = t[nn]["16"][rot]
            w(f"| {name} | {rot} | {c['amax_exact']['p99']:.3e} | {c['amax_exact']['max']:.3e} | "
              f"{c['mse_opt_exact']['p99']:.3e} | {c['mse_opt_exact']['max']:.3e} | {c['amax_187']['sat_frac_mean']:.4f} |")
    w("")
    w("## 4. Gain of the exact MSE-optimal scale (ratio of mean relMSE, amax_exact / mse_opt_exact)\n")
    w("Also: share of the amax -> mse_opt gain captured by `four_over_six` and by `mse_opt_e8m0` (negative = worse than amax_exact).\n")
    w("| input | n | b | rot | amax/mseopt | per-seed min..max | 4/6 captured | e8m0-opt captured | amax_e8m0/mseopt |")
    w("|---|---|---|---|---|---|---|---|---|")
    for name, gn in res["gains"].items():
        for n in (str(meta["ns"][0]), str(meta["ns"][-1])):
            for b in ("16", "32"):
                for rot in ("none", "full"):
                    g = gn[n][b][rot]
                    f = lambda v: "n/a" if v is None else f"{v:.3f}"
                    w(f"| {name} | {n} | {b} | {rot} | {f(g['amax_over_mseopt_mean_ratio'])} | "
                      f"{g['per_seed_min']:.3f}..{g['per_seed_max']:.3f} | {f(g['four_over_six_gain_captured'])} | "
                      f"{f(g['mse_opt_e8m0_gain_captured'])} | {f(g['amax_e8m0_over_mseopt_mean_ratio'])} |")
    w("")
    w("## 5. Where full rotation hurts (mean relMSE full > none, paired t > 3 over seeds)\n")
    sig = [r for r in res["rotation_hurts"] if r["significant_t>3"]]
    agg_ = {}
    for r in sig:
        k = (r["input"], r["mode"])
        agg_.setdefault(k, []).append(r["ratio"])
    w("| input | mode | #(n,b) cells hurt (of 12) | full/none ratio min..max |")
    w("|---|---|---|---|")
    for (name, mode), v in sorted(agg_.items()):
        w(f"| {name} | {mode} | {len(v)} | {min(v):.3g}..{max(v):.3g} |")
    w(f"\nNon-significant (|t| <= 3) 'hurts': {sum(1 for r in res['rotation_hurts'] if not r['significant_t>3'])} cells.\n")
    sigb = [r for r in res["blk_rotation_hurts"] if r["significant_t>3"]]
    aggb = {}
    for r in sigb:
        aggb.setdefault((r["input"], r["mode"]), []).append(r["ratio"])
    w("Block-local (size-b) rotation, significant hurts:\n")
    w("| input | mode | #cells | blk/none ratio min..max |\n|---|---|---|---|")
    for (name, mode), v in sorted(aggb.items()):
        w(f"| {name} | {mode} | {len(v)} | {min(v):.3g}..{max(v):.3g} |")
    w("")
    w("## 6. Rotation rules at the smallest n (crossover guard)\n")
    n0 = str(meta["ns"][0])
    w("`adapt_tensor` = per tensor, keep the better of none/full (1 bit, needs a trial quantization of both); "
      "`adapt_blk` = per block, keep the better of none/blk (1 bit per block); `proxy` = rotate iff the sum over blocks of amax^2 "
      "decreases under the full RHT (no trial quantization). Regret = proxy / min(none, full), max over seeds.\n")
    w("| input | b | mode | none | full | adapt_tensor | adapt_blk | proxy | proxy rotates | proxy regret max |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for name in res["adaptive"]:
        for b in ("16", "32"):
            for mode in ("amax_exact", "mse_opt_exact", "amax_e8m0"):
                a = res["adaptive"][name][n0][b][mode]
                c = res["rel_mse"][name][n0][b]
                w(f"| {name} | {b} | {mode} | {c['none'][mode]['mean']:.3e} | {c['full'][mode]['mean']:.3e} | "
                  f"{a['adapt_tensor']['mean']:.3e} | {a['adapt_blk']['mean']:.3e} | {a['proxy_tensor']['mean']:.3e} | "
                  f"{a['proxy_rotates_frac']:.2f} | {a['proxy_regret_max']:.3g} |")
    w("")
    w("## 7. Gate-3 cost table (encoder side; exact counts from the op model in `ops_per_block`)\n")
    w("FWHT = n log2 n add/sub (full) or n log2 b (blk); sign flips n (sign-bit XOR); normalisation n mul (0 if folded "
      "into the block scale). Quantization ops = flops + comparisons (3 compares per element for the 7-midpoint binary search). "
      f"mse_opt_e8m0 uses the measured mean number of f-evaluations per block {res['mse_opt_e8m0_mean_evals_per_block']} "
      "plus 1 lower-bound evaluation. Dequant = n mul (decoder). Bytes: input 4n (binary32) or 2n ((1,8,7)); output n/2 code bytes + "
      "(n/b) * scale bytes (exact scale stored as binary32 = 4 B, (1,8,7) = 2 B, E8M0 = 1 B); signs n/8 bytes or an 8-byte seed. "
      "Workspace: FWHT in place = 0 extra; mse_opt_exact streams blocks with 7b keys (4 B) + 7b event ids (1 B) = 35 b bytes per block.\n")
    w("| n | b | mode | FWHT add (full) | quant ops | quant ops/elem | quant/FWHT | total ops full-rot (fwd+inv) | bytes out | bits/elem | workspace B |")
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in res["gate3"]:
        if r["mode"] in ("amax_exact", "amax_e8m0", "four_over_six", "mse_opt_e8m0", "mse_opt_exact"):
            w(f"| {r['n']} | {r['b']} | {r['mode']} | {r['fwht_full_addsub']} | {r['quant_flops'] + r['quant_cmp']:.0f} | "
              f"{r['quant_ops_per_elem']:.1f} | {r['ratio_quant_over_fwht']:.2f} | {r['total_ops_full_rot']:.0f} | "
              f"{r['bytes_out_codes'] + r['bytes_out_scales']} | {r['bits_per_elem']:.3f} | {r['workspace_bytes_mse_opt_per_block']} |")
    w("")
    w("Timing of the numpy reference (ns per element, n = 32768, 8 rows; NOT a fused kernel, for orientation only):\n")
    w("| item | ns/elem |\n|---|---|")
    for k, v in res["timing_ns_per_elem_numpy_ref"].items():
        w(f"| {k} | {v:.1f} |")
    w("")
    w("## 8. (1,8,7) FWHT: rn_1_8_7 after every butterfly stage vs binary64 FWHT of the same rounded input\n")
    w("Bound: `||yhat - y||_2 / ||x||_2 <= (1+u)^(m + 2[m odd]) - 1`, u = 2^-8, m = log2 n (each stage of the scaled "
      "butterfly is orthogonal, the stage rounding is componentwise relative <= u; the odd-m normalisation constant and "
      "product add two roundings).\n")
    w("| n | input | max err | mean err | bound | max/(m u) | mean/(sqrt(m) u) | holds |")
    w("|---|---|---|---|---|---|---|---|")
    for r in res["fwht_187"]:
        w(f"| {r['n']} | {r['input']} | {r['normwise_rel_err_max']:.3e} | {r['normwise_rel_err_mean']:.3e} | "
          f"{r['bound_(1+u)^(m+2[m odd])-1']:.3e} | {r['max_over_m_u']:.3f} | {r['mean_over_sqrt_m_u']:.3f} | {r['bound_holds']} |")
    w("")
    w("End to end (Student-t3, (1,8,7) input, full RHT): relMSE with the FWHT in (1,8,7) vs binary64:\n")
    w("| n | b | mode | FWHT binary64 | FWHT (1,8,7) | ratio |\n|---|---|---|---|---|---|")
    for r in res["e2e_fwht187_student_t3"]:
        w(f"| {r['n']} | {r['b']} | {r['mode']} | {r['rel_mse_fwht64_mean']:.4e} | {r['rel_mse_fwht187_mean']:.4e} | {r['ratio']:.4f} |")
    w("")
    return "\n".join(L)


def _render_only():
    with open(os.path.join(HERE, "results.json")) as f:
        res = json.load(f)
    with open(os.path.join(HERE, "RESULTS.md"), "w") as f:
        f.write(render_md(res))


if __name__ == "__main__":
    main()
