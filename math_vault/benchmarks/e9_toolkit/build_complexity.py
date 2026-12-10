#!/usr/bin/env python3
"""Gate-3 JSON output for THM-E3, E5 and E9 (coordinator math-swarm-3-stochastic-dynamical).

Counts come from the drop-in modules' own cost functions (asserted against instrumented references in the gate-2 tests) and
from the toolkit's complexity model (scratch/coord-3/wave3/e9/complexity.py -> complexity.json, copied verbatim).
Run from the repository root:  python benchmarks/e9_toolkit/build_complexity.py"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "impl"))
import e3_stale_replay_cov_gate as E3  # noqa: E402
import e5_ews_crossfit_shrinkage as E5  # noqa: E402

SIZES = (1024, 2048, 4096, 8192, 16384, 32768)


def dump(sub, payload):
    path = os.path.join(ROOT, "benchmarks", sub, "complexity.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)
    print("wrote", os.path.relpath(path, ROOT))


def main():
    rows = []
    for N in SIZES:
        for G in (4, 8, 16):
            loo, ews, ws = E5.ews_flops(N, G, v2=True)
            _, ews1, ws1 = E5.ews_flops(N, G, v2=False)
            rows.append(dict(N=N, G=G, B=N // G, active=N // G >= E5.N_MIN_OTHER + 1, flops_loo=loo, flops_ews_v2=ews,
                             workspace_bytes_v2=ws, flops_ews_v1=ews1, workspace_bytes_v1=ws1, wire_scalars_P8=176))
    dump("e5_ews", dict(theorem="theorems/THM-E5-ews-crossfit-shrinkage.md", impl="impl/e5_ews_crossfit_shrinkage.py",
                        guard="B < 32 (fewer than 31 other contexts with G >= 2) -> constant LOO bit for bit",
                        rows=rows))
    rows = []
    for N in SIZES:
        for f_D in (0.0, 0.25, 0.5):
            for mode in ("adv_only", "is_scaled"):
                c = E3.replay_cost(N, 8, f_D, mode=mode, Lbar=1024)
                rows.append(dict(N=N, G=8, f_D=f_D, mode=mode, Lbar=1024, **c,
                                 gate_flops_per_token=2, gate_wire_scalars=0))
    dump("e3_replay", dict(theorem="theorems/THM-E3-stale-replay-cov-gate.md", impl="impl/e3_stale_replay_cov_gate.py",
                           guard="no degenerate group / no eligible entry / gate off -> output bit-identical (f_D = 0 rows)",
                           rows=rows))
    src = os.path.join(ROOT, "scratch", "coord-3", "wave3", "e9", "complexity.json")
    with open(src, encoding="utf-8") as f:
        e9 = json.load(f)
    dump("e9_toolkit", dict(theorem="theorems/THM-E9-estimator-toolkit.md", impl="impl/e9_estimator_toolkit.py",
                            guard="defaults = constant LOO bit for bit; every component returns its input when untriggered",
                            rows=e9))


if __name__ == "__main__":
    main()
