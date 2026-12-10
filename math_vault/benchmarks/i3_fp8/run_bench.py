"""I3 benchmark: block-128 E4M3 replay compression (bytes, ops, measured time, guard, error, gradient drift)
and the scaled sum-of-squares multi-array norm / clip. Writes results.json and RESULTS.md next to this file.

Usage: python benchmarks/i3_fp8/run_bench.py [--quick]   (thread env vars left at their defaults)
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
sys.path.insert(0, os.path.join(ROOT, "impl"))
sys.path.insert(0, os.path.join(ROOT, "verify"))
import i3_fp8_replay_and_fused_norm as I  # noqa: E402
import i3_fp8_ref as R  # noqa: E402

NS = [1024, 2048, 4096, 8192, 16384, 32768]
# elementwise op model counted from impl/_encode + compress (numpy ufunc calls per element; per block for the scale)
OPS = {"enc_rn": 23, "enc_sr": 27, "enc_rn_flops": 2, "enc_sr_flops": 4, "scale": 3, "dec": 2, "norm_leaf": 5,
       "norm_leaf_flops": 2, "clip": 2}
HS = [2048, 2880, 4096, 6656]


def tmin(f, reps):
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        f()
        best = min(best, time.perf_counter() - t0)
    return best


def bytes_and_time(ns, hs, rng):
    rows = []
    for N in ns:
        for H in hs:
            x = I.rn_1_8_7((rng.standard_normal((N, H), dtype=np.float32) * 2.0))
            reps = 3 if N * H <= 2 ** 24 else 1
            t_c = tmin(lambda: I.compress(x, rounding="rn"), reps)
            pack = I.compress(x)
            t_d = tmin(lambda: I.decompress(pack, out="187"), reps)
            t_copy = tmin(lambda: x.copy(), reps)            # baseline: keep the (1,8,7) buffer
            t_sr = tmin(lambda: I.compress(x, rounding="sr", seed=1), reps)
            b187 = 2 * N * H
            bp = I.packed_bytes(N, H, "pow2")
            bf = I.packed_bytes(N, H, "fp32")
            codec_host = (t_sr + t_d) / (N * H)              # default path: SR compress + decompress
            rows.append({"N": N, "H": H, "bytes_187": b187, "bytes_e4m3_e8m0": bp, "bytes_e4m3_fp32scale": bf,
                         "ratio_e8m0": b187 / bp, "ratio_fp32scale": b187 / bf, "saved_MiB": (b187 - bp) / 2 ** 20,
                         "t_compress_rn_s": t_c, "t_compress_sr_s": t_sr, "t_decompress_s": t_d, "t_copy187_s": t_copy,
                         "host_codec_ns_per_elem": codec_host * 1e9,
                         "enc_ops_sr": N * H * OPS["enc_sr"] + N * -(-H // 128) * OPS["scale"],
                         "enc_flops_sr": N * H * OPS["enc_sr_flops"], "dec_ops": N * H * OPS["dec"],
                         "guard_device_model": I.compress_pays(N, H),
                         "guard_host_measured": I.compress_pays(N, H, codec_s_per_elem=codec_host),
                         "model_t_saved_s": 2 * (b187 - bp) / I.LINK_BYTES_PER_S,
                         "model_t_codec_s": 2 * I.LAUNCH_S + N * H * I.CODEC_BYTES_PER_ELEM / I.HBM_BYTES_PER_S})
            del x, pack
        print(f"bytes/time N={N} done", flush=True)
    return rows


def gen_act(kind, N, H, rng):
    if kind == "gaussian":
        a = rng.standard_normal((N, H))
    elif kind == "student_t3":
        a = rng.standard_t(3, (N, H))
    else:  # outlier channels: 0.5% of channels x 30, plus a per-row scale spread of 2^+-8
        a = rng.standard_normal((N, H))
        a[:, rng.choice(H, max(1, H // 200), replace=False)] *= 30.0
        a *= np.exp2(rng.uniform(-8, 8, (N, 1)))
    return I.rn_1_8_7(a.astype(np.float32)).astype(np.float64)


def sr_moments(a, kind="pow2"):
    """Exact E[xhat] and Var[xhat] (binary64) of the SR codec, per element."""
    if kind == "pow2":
        s = np.repeat(R.block_scales_ref(a), 128, axis=1)[:, :a.shape[1]]
        m, v = R.sr_e4m3_expectation(a / s)
        return m * s, v * s * s
    s32 = np.repeat(R.block_scales_ref(a, mode="fp32"), 128, axis=1)[:, :a.shape[1]].astype(np.float32)
    t = (a.astype(np.float32) / s32).astype(np.float64)                     # fl(x/s) as the impl computes it
    lo, hi, p = R.sr_e4m3_bracket(t)
    sg = np.where(t < 0, -1.0, 1.0)
    xl = (np.float32(1) * (sg * lo).astype(np.float32) * s32).astype(np.float64)   # fl(q*s) per outcome
    xh = ((sg * hi).astype(np.float32) * s32).astype(np.float64)
    mean = (1 - p) * xl + p * xh
    return mean, p * (1 - p) * (xh - xl) ** 2


def drift(ns, rng, H=2880, K=64):
    out = []
    def silu(z):
        with np.errstate(over="ignore"):
            return z / (1 + np.exp(-z))
    for kind in ("gaussian", "student_t3", "outlier"):
        for N in ns:
            A = gen_act(kind, N, H, rng)
            Wm = rng.standard_normal((H, K)) / math.sqrt(H)
            for coh in ("incoherent", "coherent"):
                D = rng.standard_normal((N, K)) if coh == "incoherent" else A @ Wm / np.std(A @ Wm) + 0.1 * rng.standard_normal((N, K))
                g = A.T @ D
                ng = np.linalg.norm(g)
                A_rn = I.decompress(I.compress(A.astype(np.float32), rounding="rn")).astype(np.float64)
                A_rn32 = I.decompress(I.compress(A.astype(np.float32), rounding="rn", scale="fp32")).astype(np.float64)
                mean, var = sr_moments(A)
                mean32, var32 = sr_moments(A, "fp32")
                rel_sd = math.sqrt(float(np.sum(var.sum(axis=1) * np.sum(D * D, axis=1)))) / ng
                M = 8
                acc = np.zeros_like(g)
                for k in range(M):
                    acc += I.decompress(I.compress(A.astype(np.float32), rounding="sr", seed=100 + k)).astype(np.float64).T @ D
                g32 = (A.astype(np.float32).T @ D.astype(np.float32)).astype(np.float64)
                sA = silu(A)
                s = np.repeat(R.block_scales_ref(A), 128, axis=1)[:, :H]
                lo, hi, p = R.sr_e4m3_bracket(A / s)
                sg = np.where(A < 0, -1.0, 1.0)
                Esilu = (1 - p) * silu(sg * lo * s) + p * silu(sg * hi * s)
                gs = sA.T @ D
                out.append({"act": kind, "N": N, "H": H, "K": K, "delta": coh,
                            "rn_rel_err": float(np.linalg.norm(A_rn.T @ D - g) / ng),
                            "rn_fp32scale_rel_err": float(np.linalg.norm(A_rn32.T @ D - g) / ng),
                            "sr_pow2_exact_bias": float(np.linalg.norm(mean.T @ D - g) / ng),
                            "sr_pow2_mean_equals_x": bool(np.array_equal(mean, A)),
                            "sr_fp32scale_exact_bias": float(np.linalg.norm(mean32.T @ D - g) / ng),
                            "sr_rel_std_single": rel_sd,
                            "sr_mc8_rel_err": float(np.linalg.norm(acc / M - g) / ng),
                            "sr_mc8_expected": rel_sd / math.sqrt(M),
                            "fp32_accumulation_rel_err": float(np.linalg.norm(g32 - g) / ng),
                            "silu_recompute_sr_bias": float(np.linalg.norm(Esilu.T @ D - gs) / np.linalg.norm(gs)),
                            "silu_recompute_rn_err": float(np.linalg.norm(silu(A_rn).T @ D - gs) / np.linalg.norm(gs))})
        print(f"drift {kind} done", flush=True)
    return out


def elem_error(rng, N=4096, H=2880):
    rows = []
    for kind in ("gaussian", "student_t3", "outlier"):
        A = gen_act(kind, N, H, rng).astype(np.float32)
        for scale in ("pow2", "fp32"):
            for rnd in ("rn", "sr"):
                pk = I.compress(A, rounding=rnd, seed=3, scale=scale)
                xh = I.decompress(pk).astype(np.float64)
                e = xh - A
                s = np.repeat(R.block_scales_ref(A.astype(np.float64), mode=scale), 128, axis=1)[:, :A.shape[1]]
                nrm = np.abs(A) >= 2.0 ** -6 * s                  # E4M3 normal range after scaling
                rows.append({"act": kind, "scale": scale, "rounding": rnd,
                             "rel_l2": float(np.linalg.norm(e) / np.linalg.norm(A)),
                             "max_rel_elem_normal": float(np.max(np.abs(e[nrm]) / np.abs(A[nrm]))),
                             "frac_below_normal": float(1 - nrm.mean()),
                             "energy_frac_below_normal": float(np.sum(A[~nrm].astype(np.float64) ** 2) / np.sum(A.astype(np.float64) ** 2))})
    return rows


def norm_bench(rng):
    rows = []
    shapes = [(4096, 2048), (2880, 2880), (6656, 4096), (4096,), (128, 6656), (2880,), (1, 1), (0,)]
    base = [rng.standard_t(3, s).astype(np.float32) for s in shapes]
    n_el = sum(a.size for a in base)
    for f in (1e-30, 1e-20, 1.0, 1e20, 1e30):
        arrs = [(a * np.float32(f)).astype(np.float32) for a in base]
        ref = R.l2_norm_ref64(arrs)
        E, Q, nrm, _ = I.global_norm(arrs)
        got = math.sqrt(float(Q)) * 2.0 ** int(E)
        with np.errstate(over="ignore", under="ignore"):
            naive32 = float(np.sqrt(sum(np.sum(a * a, dtype=np.float32) for a in arrs)))
        rows.append({"scale": f, "ref": ref, "monoid_rel_err": abs(got - ref) / ref,
                     "naive_fp32_rel_err": abs(naive32 - ref) / ref if np.isfinite(naive32) else float("inf"),
                     "naive_fp32_value": naive32})
    t_norm = tmin(lambda: I.global_norm(base), 3)
    t_clip = tmin(lambda: I.clip_grads(base, 1.0), 3)
    t_naive = tmin(lambda: np.sqrt(sum(np.sum(a * a, dtype=np.float32) for a in base)), 3)
    return {"cases": rows, "elements": n_el, "t_global_norm_s": t_norm, "t_clip_grads_s": t_clip,
            "t_naive_fp32_norm_s": t_naive, "ns_per_elem_norm": t_norm / n_el * 1e9,
            "ns_per_elem_clip": t_clip / n_el * 1e9}


def render(res) -> str:
    L = []
    w = L.append
    w("# I3 benchmark: block-128 E4M3 replay compression and the scaled-ssq global norm/clip\n")
    w(f"`python benchmarks/i3_fp8/run_bench.py` (wall {res['wall_s']:.0f} s; numpy on a shared Xeon 8488C, thread env "
      f"defaults {res['threads']}). Implementation: `impl/i3_fp8_replay_and_fused_norm.py`; oracle: `verify/i3_fp8_ref.py`; "
      "gate tests: `verify/test_thm_i3_fp8_replay_and_fused_norm.py`.\n")
    w("## 0. Findings\n")
    w("* **Bytes:** E4M3 + E8M0 block scale = 1.9845x smaller than (1,8,7) (1.9842x at H=2880, where the 64-column tail block "
      "costs one extra scale byte). The binary32 scale gives 1.939x.")
    w("* **Drift target (< 1e-3) is met only as a bias statement.** SR with power-of-two scales gives E[xhat] == x bit-exactly for every "
      "element, so ||E[dW] - dW|| / ||dW|| = 0 for linear consumers. With the binary32 amax/448 scale the bias is 6e-9 to 3e-8. "
      "Re-using the buffer through SiLU leaves an O(u^2) bias of 3e-8 to 3e-4. RN is deterministic and does NOT meet 1e-3: its error is "
      "0.33-3.4%, flat in N (about 2.7%) for incoherent dY and shrinking roughly like 1/sqrt(N) only for coherent dY. A single SR step has "
      "relative std 0.46-4.0% (about sqrt(2) x RN). With 3 mantissa bits the per-element error is up to 2^-4 (RN) or < 2^-3 (SR), "
      "so the per-step gradient error is percent-level whatever the rounding. Hence SR is the default (KILL-I3-1, KILL-I3-3).")
    w("* **Scale choice (KILL-I3-2):** both scales are rounded UP, so neither saturates (the OCP floor rule clips the block max by up to 12%). pow2 (E8M0) is the only exactly materialisable choice (q*2^k is exact in (1,8,7) and binary32; no division) and "
      "the only exactly unbiased one. The binary32 scale maps the block max exactly to 448, which roughly halves RN error when a block's energy "
      "sits in its max (outlier channels: 1.28e-2 vs 2.70e-2; t3: 2.22e-2 vs 2.66e-2; Gaussian: 2.57e-2 vs 2.67e-2).")
    w("* **Guard / zero regression:** under the device model (25 GB/s link, 2 TB/s HBM, 5 us launch) compression pays at every shape, "
      "including N=1024 (H=2048: 166 us saved vs 16 us codec). With the measured numpy host codec (23-35 ns/elem) it never pays, and the "
      "guard returns the raw (1,8,7) buffer, which is bit-identical to the baseline. The guard reads only shapes, so it needs no host sync.")
    w("* **Norm:** the scaled-ssq monoid is accurate to 1.2e-8 to 2.3e-8 relative (44.8M elements) for inputs scaled from 1e-30 to 1e30. The naive binary32 sum of "
      "squares underflows to 0 at 1e-30 and overflows at 1e20 and 1e30. An unclipped step is bit-identical, and a norm above the binary32 "
      "range still clips correctly. Both reductions are fixed pairwise trees (bitwise reproducible) within the theorist bound "
      "((1 + d_tile + d_tree)/2 + 1) 2^-24. All-zero arrays give no NaN, and inf/NaN sets a device found_inf flag that zeroes the "
      "outputs instead of spreading NaN (KILL-I3-4).\n")
    w("## 1. Bytes, measured host time and crossover guard (all production shapes)\n")
    w("Baseline = keep the (1,8,7) buffer (2 B/elem). E4M3+E8M0 = 1 B/elem + 1 B per 128-block (a ragged tail block costs "
      "one more byte per row: H=2880 has 23 blocks). Times are numpy on this CPU (best of 3 below 2^24 elements, else 1 run) "
      "and are NOT a device kernel. Guard (device model): compress iff 2*saved/LINK > 2*LAUNCH + N*H*6 B/HBM, with LINK = 25 GB/s, "
      "HBM = 2 TB/s, LAUNCH = 5 us. Guard (host-measured): the same rule with the measured numpy codec cost per element (SR compress + decompress, the default path). Op counts: encoder 27 elementwise ops/elem (SR; 23 for RN) + 3 per block, of which 4 are FLOPs (scale ldexp, add, floor, mul; RN: 2); decoder 2 ops/elem (LUT gather + exact ldexp).\n")
    w("| N | H | (1,8,7) MiB | E4M3+E8M0 MiB | ratio | fp32-scale ratio | enc ops (SR) M | enc FLOPs M | dec ops M | RN compress ms | SR compress ms | decompress ms | copy ms | host codec ns/elem | model t_saved us | model t_codec us | guard device | guard host |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in res["bytes_time"]:
        sr = f"{r['t_compress_sr_s'] * 1e3:.0f}" if r["t_compress_sr_s"] is not None else "-"
        w(f"| {r['N']} | {r['H']} | {r['bytes_187'] / 2**20:.1f} | {r['bytes_e4m3_e8m0'] / 2**20:.2f} | {r['ratio_e8m0']:.4f} | "
          f"{r['ratio_fp32scale']:.4f} | {r['enc_ops_sr'] / 1e6:.1f} | {r['enc_flops_sr'] / 1e6:.1f} | {r['dec_ops'] / 1e6:.1f} | {r['t_compress_rn_s'] * 1e3:.0f} | {sr} | {r['t_decompress_s'] * 1e3:.0f} | "
          f"{r['t_copy187_s'] * 1e3:.1f} | {r['host_codec_ns_per_elem']:.1f} | {r['model_t_saved_s'] * 1e6:.0f} | "
          f"{r['model_t_codec_s'] * 1e6:.0f} | {r['guard_device_model']} | {r['guard_host_measured']} |")
    w("\nOp counts per element (encoder): 1 abs + 1 max (block amax), 1 exact ldexp, 1 frexp, 1 rint (RN) or 1 add + 1 floor (SR), "
      "~6 integer ops (field/mantissa/sign packing), 1 min (satfinite); per block: 1 frexp + 2 integer ops for the scale. "
      "Decoder: 1 LUT gather + 1 exact ldexp. No floating-point division anywhere on the pow2 path. Norm leaf: 1 abs/max + "
      "1 exact ldexp + 1 FMA (2 flops) per element; combine: 1 ldexp + 1 add per tile; clip: 1 ldexp + 1 mul per element.\n")
    w("## 2. Element error of the codec (N=4096, H=2880)\n")
    w("Max relative error is over elements in the E4M3 normal range after scaling (|x/s| >= 2^-6), where RN guarantees "
      "<= 2^-4 = 0.0625 and SR < 2^-3. Smaller elements fall in the subnormal range, with absolute error <= 2^-10 s (RN).\n")
    w("| activations | scale | rounding | rel L2 error | max rel error (normal range) | elements below normal | their energy share |")
    w("|---|---|---|---|---|---|---|")
    for r in res["elem_error"]:
        w(f"| {r['act']} | {r['scale']} | {r['rounding']} | {r['rel_l2']:.4e} | {r['max_rel_elem_normal']:.4f} | "
          f"{r['frac_below_normal']:.2e} | {r['energy_frac_below_normal']:.1e} |")
    w("\n## 3. Weight-gradient drift through the replay buffer, dW = A_hat^T dY (H=2880, K=64)\n")
    w("`rn_rel_err` = ||dW_RN - dW|| / ||dW|| (deterministic). `sr_pow2_exact_bias` = ||E[dW_SR] - dW|| / ||dW|| with E taken exactly "
      "from the two-point law (`E[xhat] == x` holds elementwise, so this is 0). `sr_fp32scale_exact_bias` is the same for the "
      "amax/448 binary32 scale. `sr_rel_std` = sqrt(E||dW_SR - dW||^2) / ||dW|| (exact), `mc8` = the measured error of an 8-sample "
      "mean. `fp32 acc` = binary32-accumulation error of the exact product, for scale. SiLU rows: the buffer is "
      "re-used through a nonlinearity (recompute), and SR is then only unbiased to O(u^2).\n")
    w("| act | N | dY | RN rel err | RN fp32-scale | SR bias pow2 | x == E[xhat] | SR bias fp32-scale | SR rel std | mc8 err (expected) | fp32 acc | SiLU SR bias | SiLU RN err |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in res["drift"]:
        w(f"| {r['act']} | {r['N']} | {r['delta']} | {r['rn_rel_err']:.2e} | {r['rn_fp32scale_rel_err']:.2e} | {r['sr_pow2_exact_bias']:.1e} | {r['sr_pow2_mean_equals_x']} | "
          f"{r['sr_fp32scale_exact_bias']:.1e} | {r['sr_rel_std_single']:.2e} | {r['sr_mc8_rel_err']:.2e} ({r['sr_mc8_expected']:.2e}) | "
          f"{r['fp32_accumulation_rel_err']:.1e} | {r['silu_recompute_sr_bias']:.1e} | {r['silu_recompute_rn_err']:.1e} |")
    nb = res["norm"]
    w(f"\n## 4. Global norm over 8 arrays ({nb['elements']} elements, incl. ragged, 1-element and empty arrays)\n")
    w("| input scale | binary64 ref | scaled-ssq monoid rel err | naive binary32 sum of squares |\n|---|---|---|---|")
    for r in nb["cases"]:
        nv = "overflow (inf)" if not np.isfinite(r["naive_fp32_value"]) else (
            "underflow (0)" if r["naive_fp32_value"] == 0 else f"{r['naive_fp32_rel_err']:.1e}")
        w(f"| {r['scale']:.0e} | {r['ref']:.4e} | {r['monoid_rel_err']:.1e} | {nv} |")
    w(f"\nHost numpy time: global_norm {nb['ns_per_elem_norm']:.2f} ns/elem, clip_grads (norm + scale) "
      f"{nb['ns_per_elem_clip']:.2f} ns/elem, naive binary32 norm {nb['t_naive_fp32_norm_s'] / nb['elements'] * 1e9:.2f} ns/elem.\n")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--render-only", action="store_true")
    args = ap.parse_args()
    if args.render_only:
        res = json.load(open(os.path.join(HERE, "results.json")))
        open(os.path.join(HERE, "RESULTS.md"), "w").write(render(res))
        return
    t0 = time.time()
    rng = np.random.default_rng(20261203)
    ns = NS[:2] if args.quick else NS
    res = {"threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")}}
    res["elem_error"] = elem_error(rng)
    res["drift"] = drift([1024, 4096] if args.quick else [1024, 4096, 16384], rng)
    res["norm"] = norm_bench(rng)
    res["bytes_time"] = bytes_and_time(ns, HS, rng)
    res["wall_s"] = time.time() - t0
    json.dump(res, open(os.path.join(HERE, "results.json"), "w"), indent=1)
    open(os.path.join(HERE, "RESULTS.md"), "w").write(render(res))
    print("done", res["wall_s"])


if __name__ == "__main__":
    main()
