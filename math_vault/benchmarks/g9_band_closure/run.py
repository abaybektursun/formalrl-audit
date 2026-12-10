"""G9 benchmark: exact band closure on the K = 3 family (_scenario of the THM-G1 test), budgets 0..100% (5% steps).
Usage: OMP_NUM_THREADS=2 python benchmarks/g9_band_closure/run.py N [N ...]  -> appends results.jsonl"""
import json, math, os, resource, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "impl"), os.path.join(ROOT, "verify")]
import g9_exact_band_closure as g9  # noqa: E402
from test_thm_g9_exact_band_closure import scenario  # noqa: E402

fr = [float(x) for x in os.environ.get("G9_FRACS", ",".join(str(k / 20) for k in range(21))).split(",")]
out = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.jsonl"), "a")
for N in map(int, sys.argv[1:]):
    for f in fr:
        inst, st = scenario(N, f), {}
        t0 = time.time(); cost, y, lb, status = g9.plan_exact(inst.m, inst.a, inst.t, inst.e, inst.M, inst.E_max, stats=st)
        row = dict(N=N, frac=f, cost=cost, bound=lb, status=status, sec=round(time.time() - t0, 3),
                   maxrss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
                   **{k: (float(v) if hasattr(v, "dtype") else v) for k, v in st.items()
                      if k in ("g6_status", "g6_cost", "g6_bound", "method", "W", "band_states", "states", "cells",
                               "band_frac", "peak_stage_cells", "UB_final", "UB0", "E", "Ei", "p", "q", "phi", "L",
                               "h_passes", "passes")})
        print(json.dumps(row), flush=True); out.write(json.dumps(row) + "\n"); out.flush()
