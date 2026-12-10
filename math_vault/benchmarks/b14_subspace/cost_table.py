"""THM-B14 cost table: B10 (fixed S_tol) vs B12 (adaptive S) vs B14 (residual degrees at S_RES = 3), B4's cost model.

    python benchmarks/b14_subspace/cost_table.py      ->  benchmarks/b14_subspace/results_cost.json

Same spectra, degree counts, overheads and model est trajectory as benchmarks/b12_subspace/cost_table.py (m = N/4,
n = N, kt = 10, kappa = 1e4, S_tol = 4, q = degrees_needed(...) + OVER, qc coarse degrees to EPS_SW, qf fine degrees,
est log-linear from EPS_SW to tol over qf - OVER degrees, then OVER degrees at tol).  B14 fine phase (planning as in
impl/b14 _cheb, over all qf fine degrees): a full (S_tol) resync at the first fine degree, residual cycles planned to
max(tol/4, CAP_K res_cap est), capped at D_RES_MAX and at the remaining degrees, a full degree closing every cycle (the
last one certifies) -- the measured structure 'f r r r r f'; `conservative` turns OVER - 1 residual degrees full.
Residual degree = full degree - 4 (P(S_tol) - P(3)) m n l GEMM FLOPs - 14 (P(S_tol) - P(3)) m n l / 256 binary32 side
+ (OVER_N n + OVER_M m) l^2 rotation FLOPs; residual degrees only where use_residual(m, n, l, S_tol) holds.
"""
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(ROOT, "impl"), os.path.join(ROOT, "benchmarks", "b4_subspace")]
import numpy as np  # noqa: E402

import b14_residual_chebyshev_tracking as B14  # noqa: E402
from cost_model import R32, iter_cost  # noqa: E402
_spec = importlib.util.spec_from_file_location("b12_cost_table", os.path.join(ROOT, "benchmarks", "b12_subspace",
                                                                              "cost_table.py"))
_b12 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_b12)
S = 4
P = lambda s: s * (s + 1) // 2  # noqa: E731


def plan(est0, rate, nf, cap, tol):
    """Residual/full split of the nf progress degrees under impl/b14's cycle planning (first degree = resync)."""
    full, res, est, t = 1, 0, est0, 1                   # t = degrees done (degree 1 = the full resync)
    while t < nf:
        e_end = max(tol / 4, est * B14.CAP_K * cap)
        d = min(B14.D_RES_MAX, 1 + int(np.ceil(np.log(max(est / e_end, 1.0)) / np.log(1 / rate))), nf - t)
        if d < 3:                                       # < 2 planned residual degrees: B10 degrees
            full, t, est = full + 1, t + 1, est * rate
            continue
        res, full, t, est = res + d - 1, full + 1, t + d, est * rate ** d
    return full, res


def costs(N, k, gap, tol=1e-6):
    r = _b12.costs(N, k, gap, tol)
    m, n, l, qf, rho = r["m"], r["n"], r["l"], r["q_fine"], r["rho"]
    nf = max(qf - _b12.OVER, 1)
    rate = (tol / _b12.EPS_SW) ** (1.0 / nf)
    cap = B14.res_cap(_b12.fro_over_sk(m, k, gap), np.sqrt(rho), rho)
    ok = r["filtered"] and B14.use_residual(m, n, l, S)
    full, res = plan(_b12.EPS_SW, rate, qf, cap, tol) if ok else (qf, 0)   # cycles cover all qf fine degrees
    assert full + res == qf, (full, res, qf)
    full_c, res_c = (full + min(_b12.OVER - 1, res), res - min(_b12.OVER - 1, res)) if ok else (qf, 0)
    gf, sf = iter_cost(m, n, l, True, S)
    gc, sc = iter_cost(m, n, l, False, S)
    dg = 4.0 * (P(S) - P(B14.S_RES)) * m * n * l - (B14.OVER_N * n + B14.OVER_M * m) * l * l
    ds = 14.0 * (P(S) - P(B14.S_RES)) * m * n * l / 256
    qc = r["q"] - qf                                    # coarse degrees (same for all three methods)
    u10 = qc * (gc + R32 * sc) + qf * (gf + R32 * sf) + R32 * 6 * S * m * n
    u14, u14c = u10 - res * (dg + R32 * ds), u10 - res_c * (dg + R32 * ds)
    t10 = r["tiles_b10"]
    t14, t14c = 2 * (full * P(S) + res * P(B14.S_RES)), 2 * (full_c * P(S) + res_c * P(B14.S_RES))
    u12 = u10 / r["units_ratio"] if r["units_ratio"] else u10
    return dict(N=N, m=m, n=n, k=k, l=l, gap=gap, rho=rho, q_fine=qf, residual_on=bool(ok), full_degrees=full,
                residual_degrees=res, tiles_b10=t10, tiles_b12=r["tiles_b12"], tiles_b14=t14, tiles_b14_conservative=t14c,
                tiles_b10_over_b14=t10 / t14, tiles_b12_over_b14=r["tiles_b12"] / t14,
                tiles_b10_over_b14_conservative=t10 / t14c, units_b10_over_b14=u10 / u14, units_b12_over_b14=u12 / u14,
                units_b10_over_b14_conservative=u10 / u14c, res_cap=cap)


def table(gaps=(0.8, 0.9, 0.95), ks=(4, 16, 64)):
    return [costs(N, k, g) for g in gaps for N in (1024, 2048, 4096, 8192, 16384, 32768) for k in ks]


if __name__ == "__main__":
    rows = table()
    with open(os.path.join(HERE, "results_cost.json"), "w") as f:
        json.dump(dict(problem="B14", model="benchmarks/b4_subspace/cost_model.py units, B12 degree model",
                       rows=rows), f, indent=1)
    for r in rows:
        print(f"gap={r['gap']:.2f} N={r['N']:6d} k={r['k']:3d} rho={r['rho']:.3f} qf={r['q_fine']:3d} "
              f"full/res={r['full_degrees']}/{r['residual_degrees']} tiles B10/B14={r['tiles_b10_over_b14']:4.2f} "
              f"(cons {r['tiles_b10_over_b14_conservative']:4.2f}) B12/B14={r['tiles_b12_over_b14']:4.2f} "
              f"units B10/B14={r['units_b10_over_b14']:4.2f} B12/B14={r['units_b12_over_b14']:4.2f}")
