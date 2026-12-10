"""Build, verify and micro-benchmark the C2 fused kernel; writes results.json next to this file.

Usage:  python3 run_bench.py            (or ./run.sh)
Every individual benchmark process is capped at 58 s and at 2 OpenMP threads (shared box).
Timings are INDICATIVE: the machine is shared with other swarm workers; /proc/loadavg is recorded around every run.
"""
from __future__ import annotations

import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CXX = ["g++", "-O3", "-march=native", "-fopenmp", "-std=c++17"]
NS = (16, 64, 256, 1024)
M = D = 1024
TILE = 64  # samples per pass over the weights in fused_kernel.cpp (V = 4 vectors of 16)
BYTES_FUSED = (4 + 16 / 16) / 8 * M * D       # 5 bits/weight: nibble codes + one 16-bit scale per 16 weights
BYTES_DENSE = 4 * M * D                       # binary32 materialised weight


def sh(cmd, **kw):
    return subprocess.run(cmd, cwd=HERE, check=True, capture_output=True, text=True, **kw)


def loadavg() -> str:
    with open("/proc/loadavg") as f:
        return f.read().strip()


def build() -> dict:
    sh(CXX + ["fused_kernel.cpp", "-o", "fused_kernel"])
    sh(CXX + ["-shared", "-fPIC", "-DC2_NO_MAIN", "fused_kernel.cpp", "-o", "libc2fused.so"])
    return {"flags": " ".join(CXX), "gxx": sh(["g++", "--version"]).stdout.splitlines()[0]}


def run_bench(Eb: int, s: int, reps: int, log2macs: int) -> dict:
    env = dict(os.environ, OMP_NUM_THREADS="2", OMP_PROC_BIND="false")
    before, t0 = loadavg(), time.time()
    p = subprocess.run(["timeout", "58", "./fused_kernel", "bench", str(Eb), str(s), str(reps), str(log2macs), "2"],
                       cwd=HERE, capture_output=True, text=True, env=env)
    wall = time.time() - t0
    rows = [json.loads(line) for line in p.stdout.splitlines() if line.startswith("{")]
    return {"Eb": Eb, "s": s, "returncode": p.returncode, "wall_s": round(wall, 2), "loadavg_before": before,
            "loadavg_after": loadavg(), "raw": rows}


SGEMM_SNIPPET = r"""
import json, time, numpy as np
rng = np.random.default_rng(0)
W = rng.standard_normal((1024, 1024), dtype=np.float32)
out = {}
for n in (16, 64, 256, 1024):
    X = rng.standard_normal((1024, n), dtype=np.float32)
    Z = W @ X
    ts = []
    for _ in range(9):
        t = time.perf_counter(); Z = W @ X; ts.append(time.perf_counter() - t)
    out[str(n)] = ts
print(json.dumps(out))
"""


def run_sgemm(threads: int) -> dict:
    env = dict(os.environ, OPENBLAS_NUM_THREADS=str(threads), OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
    before = loadavg()
    p = subprocess.run([sys.executable, "-c", SGEMM_SNIPPET], capture_output=True, text=True, env=env, timeout=58)
    return {"threads": threads, "loadavg_before": before, "raw": json.loads(p.stdout)}


def stat(v):
    return {"min": min(v), "median": statistics.median(v), "max": max(v), "spread": (max(v) - min(v)) / min(v)}


def crossover(ns, t_a, t_b):
    """Smallest n (log-linear interpolation between measured sizes) from which strategy a is faster than b."""
    diff = [a - b for a, b in zip(t_a, t_b)]
    if all(x < 0 for x in diff):
        return "a faster at every measured n"
    if all(x > 0 for x in diff):
        return "b faster at every measured n"
    for i in range(len(ns) - 1):
        if diff[i] > 0 >= diff[i + 1]:
            f = diff[i] / (diff[i] - diff[i + 1])
            return round(math.exp(math.log(ns[i]) + f * (math.log(ns[i + 1]) - math.log(ns[i]))), 1)
    return "non-monotone sign pattern " + "".join("+" if x > 0 else "-" for x in diff)


def analyse(run: dict, sgemm: dict | None) -> dict:
    out = {}
    for T in (1, 2):
        rows = {r["n"]: r for r in run["raw"] if r["threads"] == T}
        if len(rows) != len(NS):
            continue
        per_n, tF, tM, tMb, tDq, tF_hi, tM_lo = {}, [], [], [], [], [], []
        for n in NS:
            r = rows[n]
            macs = n * M * D
            passes = math.ceil(n / TILE)
            st = {k: stat(r[k]) for k in r if k.startswith("t_")}
            lr_integrated = [a - b for a, b in zip(r["t_fused_lowrank_integrated"], r["t_fused"])]
            F = st["t_fused_lowrank_integrated"]["min"]
            Mm = st["t_materialise_merged"]["min"] + st["t_dense_scratch"]["min"]
            Dq = st["t_dequant_only"]["min"] + st["t_dense_scratch"]["min"] + max(0.0, statistics.median(lr_integrated))
            entry = {
                "ops_per_rep": r["ops_per_rep"], "reps": r["reps"], "passes_over_weights": passes,
                "ns_per_mac": {"fused": st["t_fused"]["min"] / macs * 1e9,
                               "fused_median": st["t_fused"]["median"] / macs * 1e9,
                               "dense_prematerialised_bank": st["t_dense_bank"]["min"] / macs * 1e9,
                               "dense_prematerialised_bank_median": st["t_dense_bank"]["median"] / macs * 1e9,
                               "dense_on_scratch": st["t_dense_scratch"]["min"] / macs * 1e9},
                "weight_GB_per_s": {
                    "fused_single_pass_basis": BYTES_FUSED / st["t_fused"]["min"] / 1e9,
                    "fused_incl_tile_passes": BYTES_FUSED * passes / st["t_fused"]["min"] / 1e9,
                    "dense_single_pass_basis": BYTES_DENSE / st["t_dense_bank"]["min"] / 1e9,
                    "dense_incl_tile_passes": BYTES_DENSE * passes / st["t_dense_bank"]["min"] / 1e9,
                    "materialise_merged_write_only": BYTES_DENSE / st["t_materialise_merged"]["min"] / 1e9},
                "microseconds_min": {k: v["min"] * 1e6 for k, v in st.items()},
                "rep_spread_max_minus_min_over_min": {k: v["spread"] for k, v in st.items()},
                "lowrank_overhead_integrated_fraction": statistics.median(lr_integrated) / st["t_fused"]["median"],
                "strategy_seconds": {"F_fused_plus_lowrank": F, "M_materialise_merged_plus_dense": Mm,
                                     "Dq_dequant_only_plus_dense_plus_thin_lowrank": Dq},
            }
            if sgemm is not None:
                sg = min(sgemm["raw"][str(n)])
                entry["ns_per_mac"]["openblas_sgemm_hot"] = sg / macs * 1e9
                entry["strategy_seconds"]["M_materialise_merged_plus_openblas_sgemm"] = st["t_materialise_merged"]["min"] + sg
                tMb.append(st["t_materialise_merged"]["min"] + sg)
            per_n[str(n)] = entry
            tF.append(F)
            tM.append(Mm)
            tDq.append(Dq)
            # pessimistic-for-F comparison: slowest F rep against fastest M rep
            tF_hi.append(st["t_fused_lowrank_integrated"]["max"])
            tM_lo.append(Mm)
        res = {"per_n": per_n,
               "crossover_n_from_which_M_beats_F": crossover(NS, tM, tF),
               "crossover_n_from_which_M_beats_F__slowest_F_rep_vs_fastest_M_rep": crossover(NS, tM_lo, tF_hi),
               "crossover_n_from_which_Dq_beats_F": crossover(NS, tDq, tF)}
        if tMb:
            res["crossover_n_from_which_M_with_openblas_dense_beats_F"] = crossover(NS, tMb, tF)
            res["crossover_n_from_which_M_with_openblas_dense_beats_F__slowest_F_rep"] = crossover(NS, tMb, tF_hi)
        res["note_crossover"] = "'a' = materialised strategy, 'b' = fused strategy F in the textual outcomes."
        out[f"threads_{T}"] = res
    return out


def model_prediction(s: int) -> dict:
    Md, lr = M * D, s * (M + D)
    return {
        "inference_M_vs_F__33_flops_per_block__cW_2Md(s+1)": 2 * Md * (s + 1) / (Md / 16 + 2 * lr),
        "inference_M_vs_F__34_flops_per_block__cW_Md(2s+1)": Md * (2 * s + 1) / (2 * Md / 16 + 2 * lr),
        "inference_Dq_vs_F__33_flops_per_block": 16.0,
        "note": "FLOP-only model (lambda = 0); see verify/c2_cost_model.py::threshold",
    }


def main() -> int:
    res: dict = {"date": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "host": {
        "cpu": next((line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name")), "?"),
        "logical_cpus_visible": os.cpu_count(), "platform": platform.platform(),
        "load_note": "Shared box: other swarm coordinators/workers run concurrently (the exact /proc/loadavg before "
                     "and after every benchmark process is recorded in runs[*].loadavg_before/after). Benchmarks "
                     "restricted to <= 2 OpenMP threads and < 60 s per process. Timings are indicative; per-rep raw timings and "
                     "min/median/spread are recorded and the whole suite is executed twice (*_pass2) so the noise is visible.",
        "caches": "L1d 48 KiB, L2 2 MiB per core, L3 105 MiB shared (Sapphire Rapids, KVM guest)"}}
    res["build"] = build()
    st = subprocess.run(["./fused_kernel", "selftest"], cwd=HERE, capture_output=True, text=True)
    res["selftest_simd_vs_scalar_fixed_order"] = json.loads(st.stdout)
    sys.path.insert(0, HERE)
    import verify_kernel
    res["verification_vs_numpy"] = verify_kernel.run()
    res["sgemm_reference"] = {}   # OpenBLAS sgemm (numpy) on one hot 1024 x 1024 float32 weight, re-timed before every hot config
    configs = {"hot_single_operator_s8": (1, 8, 9, 30), "bank_64_operators_s8": (64, 8, 7, 32),
               "hot_single_operator_s32": (1, 32, 9, 30), "bank_64_operators_s32": (64, 32, 5, 31)}
    res["runs"], res["summary"] = {}, {}
    # the whole suite is executed twice (suffix _pass2) so that run-to-run noise on the shared box is visible
    configs = {**configs, **{k + "_pass2": v for k, v in configs.items()}}
    for name, (Eb, s, reps, l2) in configs.items():
        if Eb == 1:
            res["sgemm_reference"][name] = {f"threads_{t}": run_sgemm(t) for t in (1, 2)}
        run = run_bench(Eb, s, reps, l2)
        res["runs"][name] = run
        ana = analyse(run, None)
        if Eb == 1:  # OpenBLAS on a hot single weight matrix is only comparable with the hot configuration
            for T in (1, 2):
                a = analyse({"raw": [r for r in run["raw"] if r["threads"] == T]}, res["sgemm_reference"][name][f"threads_{T}"])
                ana.update(a)
        ana["model_prediction_crossover_n"] = model_prediction(s)
        res["summary"][name] = ana
    # every independent estimate of the M-vs-F crossover, grouped by (s, threads): the spread IS the noise statement
    overview: dict = {}
    for name, ana in res["summary"].items():
        s_ = res["runs"][name]["s"]
        for T in (1, 2):
            a = ana.get(f"threads_{T}")
            if not a:
                continue
            o = overview.setdefault(f"s={s_}", {}).setdefault(f"threads_{T}", {"M_vs_F_same_structure_dense": [], "M_vs_F_openblas_dense_hot_only": [],
                                                                               "Dq_vs_F": [], "fused_over_dense_scratch_ns_per_mac": []})
            o["M_vs_F_same_structure_dense"].append(a["crossover_n_from_which_M_beats_F"])
            o["Dq_vs_F"].append(a["crossover_n_from_which_Dq_beats_F"])
            if "crossover_n_from_which_M_with_openblas_dense_beats_F" in a:
                o["M_vs_F_openblas_dense_hot_only"].append(a["crossover_n_from_which_M_with_openblas_dense_beats_F"])
            o["fused_over_dense_scratch_ns_per_mac"].append(
                {n: round(e["ns_per_mac"]["fused"] / e["ns_per_mac"]["dense_on_scratch"], 3) for n, e in a["per_n"].items()})
    for s_key, d_ in overview.items():
        d_["flop_model_prediction"] = model_prediction(int(s_key.split("=")[1]))
    res["crossover_overview"] = overview
    res["kernel_format"] = {"bytes_per_weight_fused": 0.625, "bytes_per_weight_dense_float32": 4.0,
                            "note": "scale stored as the top 16 bits of the binary32 (1,8,7) scale; decoded by a 16-bit shift"}
    res["ok"] = bool(res["selftest_simd_vs_scalar_fixed_order"]["selftest"] == "PASS" and res["verification_vs_numpy"]["ok"]
                     and all(r["returncode"] == 0 for r in res["runs"].values()))
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(res, f, indent=1)
    # compact console summary
    for name, ana in res["summary"].items():
        for T in (1, 2):
            a = ana.get(f"threads_{T}")
            if not a:
                continue
            print(f"== {name}  threads={T}  load {res['runs'][name]['loadavg_before']}")
            for n, e in a["per_n"].items():
                nm, ss = e["ns_per_mac"], e["strategy_seconds"]
                print(f"  n={n:>4}  ns/MAC fused {nm['fused']:.4f} dense(bank) {nm['dense_prematerialised_bank']:.4f} "
                      f"dense(scratch) {nm['dense_on_scratch']:.4f} sgemm {nm.get('openblas_sgemm_hot', float('nan')):.4f} | "
                      f"F {ss['F_fused_plus_lowrank']*1e6:8.0f} us  M {ss['M_materialise_merged_plus_dense']*1e6:8.0f} us  "
                      f"Dq {ss['Dq_dequant_only_plus_dense_plus_thin_lowrank']*1e6:8.0f} us | GB/s fused "
                      f"{e['weight_GB_per_s']['fused_incl_tile_passes']:.2f} dense {e['weight_GB_per_s']['dense_incl_tile_passes']:.2f}")
            print("  crossover M>F:", a["crossover_n_from_which_M_beats_F"], "| pessimistic:",
                  a["crossover_n_from_which_M_beats_F__slowest_F_rep_vs_fastest_M_rep"], "| Dq>F:", a["crossover_n_from_which_Dq_beats_F"],
                  "| M(openblas)>F:", a.get("crossover_n_from_which_M_with_openblas_dense_beats_F", "n/a"))
    print(json.dumps(res["crossover_overview"], indent=1))
    print("ok =", res["ok"])
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
