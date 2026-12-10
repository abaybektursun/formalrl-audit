"""THM-C1 Gate-3 table: exact saved-workspace bytes vs contraction FLOPs for the packed gated-bilinear bank.

    python benchmarks/c1_packed/c1_pareto.py        -> benchmarks/c1_packed/c1_pareto.json

Model (per routed entry, d = p = H, M = H; 2pqr FLOP convention; binary32 state = 4 B/scalar):
  train FLOPs F0 = nnz (12 M d + 6 M p)   [fwd 4Md + 2Mp, bwd 8Md + 4Mp]; recompute of one entry = 4 M d
  tape  = X_r copy + [ZG|ZU] + F + H + Y_r = d + 4M + p scalars     conv = [N,2M] + [N,M] (Z and H) = 3M
  lean  = [ZG|ZU] = 2M                                               none = 0 (+4Md per entry)
  subset(R) = 2M (nnz - sum_{r in R} N_r), + 4Md sum_{r in R} N_r  (bucket-subset checkpointing)
Bucket sizes: 'balanced' (nnz/E each) and 'random' (seed 0, K distinct experts per row, uniform).
'guarded' restricts recompute to buckets with N_r >= RECOMPUTE_MIN_ROWS (impl constant).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "impl"))
import c1_packed_gated_bilinear as C  # noqa: E402

NS, ES, KS, HS = (1024, 2048, 4096, 8192, 16384, 32768), (32, 128), (2, 4, 8), (2880, 4096)
FLOP_BUDGET, TARGET_CUT = 0.10, 0.45


def max_subset_le(sizes, cap):
    """Largest achievable sum of a sub-multiset of `sizes` that is <= cap (exact bitset DP)."""
    reach = 1
    for s in sizes:
        reach |= reach << int(s)
    reach &= (1 << (int(cap) + 1)) - 1
    return reach.bit_length() - 1


def bucket_sizes(N, E, K, kind):
    if kind == "balanced":
        c = np.full(E, (N * K) // E)
        c[: (N * K) % E] += 1
        return c
    rng = np.random.default_rng(0)
    ops = np.argsort(rng.random((N, E)), axis=1)[:, :K]
    return np.bincount(ops.ravel(), minlength=E)


def row(N, E, K, H, kind):
    d = p = M = H
    nnz, B = N * K, 4
    F0 = nnz * (12 * M * d + 6 * M * p)
    tape, conv, lean = nnz * (d + 4 * M + p) * B, nnz * 3 * M * B, nnz * 2 * M * B
    c = bucket_sizes(N, E, K, kind)
    out = {"N": N, "E": E, "K": K, "H": H, "M": M, "kind": kind, "nnz": nnz, "train_flops": F0,
           "bytes": {"tape": tape, "conv_ZH": conv, "lean": lean, "none": 0},
           "flop_overhead": {"tape": 0.0, "conv_ZH": 0.0, "lean": 0.0, "none": 4 * M * d * nnz / F0}}
    cap = int(FLOP_BUDGET * F0 // (4 * M * d))                  # max recomputed rows inside the budget
    for tag, elig in (("flopmodel", c), ("guarded", c[c >= C.RECOMPUTE_MIN_ROWS])):
        rr = max_subset_le(elig, cap)                           # best saved bytes at <= 10 % FLOPs
        out["bytes"][f"subset10_{tag}"] = (nnz - rr) * 2 * M * B
        out["flop_overhead"][f"subset10_{tag}"] = rr * 4 * M * d / F0
        budget_rows = int((1 - TARGET_CUT) * 3 * M * nnz) // (2 * M)   # saved rows allowed for 45 % vs conv
        R = C.plan_recompute(c, 1, budget_rows) if tag == "flopmodel" else None
        if R is not None:
            rr45 = int(sum(c[list(R)]))
            out["bytes"]["subset45"] = (nnz - rr45) * 2 * M * B
            out["flop_overhead"]["subset45"] = rr45 * 4 * M * d / F0
            out["subset45_peak_bwd_extra_bytes"] = int(max([c[r] for r in R], default=0)) * 2 * M * B
    out["cut_vs_conv"] = {k: 1 - v / conv for k, v in out["bytes"].items()}
    out["cut_vs_tape"] = {k: 1 - v / tape for k, v in out["bytes"].items()}
    out["wire_scalars_EP"] = {"fwd": nnz * (d + p), "bwd": nnz * (p + d), "recompute_extra": 0,
                              "lean_if_Xr_not_kept_on_expert_shard": nnz * d}
    out["default_policy_regression"] = 0.0                      # budget=None -> lean: GEMM FLOPs == conv
    return out


def main():
    rows = [row(N, E, K, H, kind) for kind in ("balanced", "random") for H in HS for E in ES for K in KS
            for N in NS]
    closed = {"lean_cut_vs_conv": 1 / 3, "lean_cut_vs_tape(d=p=M)": 2 / 3,
              "theta_for_45pct_vs_conv": 0.175, "overhead_for_45pct_vs_conv": 0.175 * 2 / 9,
              "theta_max_at_10pct": 0.45, "best_cut_vs_conv_at_10pct": 1 - 1.1 / 3,
              "best_cut_vs_tape_at_10pct": 1 - 1.1 / 6, "best_cut_vs_lean_at_10pct": 0.45,
              "tile_bytes": C.tile_bytes(), "tiles": [C.BM, C.BN, C.BK],
              "RECOMPUTE_MIN_ROWS": C.RECOMPUTE_MIN_ROWS}
    path = os.path.join(HERE, "c1_pareto.json")
    with open(path, "w") as f:
        json.dump({"closed_form": closed, "rows": rows}, f, indent=1, default=int)
    for r in rows:
        if r["kind"] == "random" and r["H"] == 2880 and r["N"] in (1024, 32768):
            print(r["N"], r["E"], r["K"], {k: round(v, 3) for k, v in r["cut_vs_conv"].items()},
                  {k: round(v, 4) for k, v in r["flop_overhead"].items()})


if __name__ == "__main__":
    main()
