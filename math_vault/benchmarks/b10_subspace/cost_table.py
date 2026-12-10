"""THM-B10 cost table generator: B4 plain subspace iteration vs B10 Chebyshev-filtered fine phase, in B4's cost model.

    python benchmarks/b10_subspace/cost_table.py      ->  benchmarks/b10_subspace/results_cost.json

Spectrum (production analogue of verify/test_thm_b4 make()): top-k log-spaced over [1, 1/kt], s_{k+1} = gap s_k,
geometric tail down to 1/kappa over the remaining m - k values.  rho = (s_{l+1}/s_k)^2 = gap^2 q^(2p).
Iteration models (overhead +3 = est lag + floor detection, MEASURED on the 300x700 suite):
  B4 : q = iterations_needed(1, sqrt rho, 1, tol) + 3, coarse part iterations_needed(.., 1, EPS_SW)
  B10: q = 3 plain B4 iterations + degrees_needed(1, sqrt rho, rho^3, tol) + 3, coarse part likewise to EPS_SW
B10 per degree = B4 per iteration + pair rotation (binary32-accurate n x l x l product, 6 (1,8,7) GEMMs) - one Jacobi RR.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(ROOT, "impl"), os.path.join(ROOT, "benchmarks", "b4_subspace")]
import numpy as np  # noqa: E402

from b4_svdfree_subspace_tracking import iterations_needed  # noqa: E402
from b10_chebyshev_subspace_tracking import PLAIN_ITERS, degrees_needed, use_filter  # noqa: E402
from cost_model import run_cost, R32  # noqa: E402

EPS_SW, OVER, S = 1e-3, 3, 4


def rho_of(m, k, gap, kt=10.0, kappa=1e4, p=None):
    l = min(k + (max(16, k) if p is None else p), m)
    sk1 = gap / kt
    q = ((1.0 / kappa) / sk1) ** (1.0 / max(m - k - 1, 1))
    return (gap * q ** (l - k)) ** 2, l


def costs(N, k, gap, tol=1e-6):
    m, n = N // 4, N
    rho, l = rho_of(m, k, gap)
    a = np.sqrt(rho)
    qb4, qb4c = iterations_needed(1, a, 1, tol) + OVER, iterations_needed(1, a, 1, EPS_SW)
    e3 = max(rho ** PLAIN_ITERS, tol)                                      # B4's iterations 0..2 run first (plain)
    qb10 = PLAIN_ITERS + degrees_needed(1, a, e3, tol) + OVER
    qb10c = min(PLAIN_ITERS, qb4c) + (degrees_needed(1, a, e3, EPS_SW) if e3 > EPS_SW else 0)
    b4 = run_cost(m, n, k, qb4c, qb4 - qb4c, S)
    b10 = run_cost(m, n, k, qb10c, qb10 - qb10c, S)
    if not use_filter(m, n, k) or qb10 >= qb4:          # shape guard / filter cannot win: B10 runs B4's loop
        b10, qb10, qb10c = b4, qb4, qb4c
    filt = use_filter(m, n, k) and b10 is not b4
    extra_gemm = (qb10 - PLAIN_ITERS) * 12.0 * n * l * l if filt else 0.0   # pair rotation (_mm32: 6 GEMMs)
    saved_side = (qb10 - PLAIN_ITERS) * 40.0 * l ** 3 if filt else 0.0     # one Jacobi RR fewer per degree
    u10 = b10["cost_units"] + extra_gemm - R32 * saved_side
    return dict(N=N, m=m, n=n, k=k, l=l, gap=gap, rho=rho, q_b4=qb4, q_b4_coarse=qb4c, q_b10=qb10,
                q_b10_coarse=qb10c, gemm_b4=b4["gemm187_flops"], gemm_b10=b10["gemm187_flops"] + extra_gemm,
                gemm_ratio=b4["gemm187_flops"] / (b10["gemm187_flops"] + extra_gemm),
                units_b4=b4["cost_units"], units_b10=u10, units_ratio=b4["cost_units"] / u10,
                svd64_units=b4["svd64_units"], svd64_over_b10=b4["svd64_units"] / u10,
                use_svdfree_b4=b4["use_svdfree"], use_svdfree_b10=u10 < b4["svd64_units"])


def table(gaps=(0.8, 0.9, 0.95), ks=(4, 16, 64)):
    return [costs(N, k, g) for g in gaps for N in (1024, 2048, 4096, 8192, 16384, 32768) for k in ks]


if __name__ == "__main__":
    rows = table()
    with open(os.path.join(HERE, "results_cost.json"), "w") as f:
        json.dump(dict(problem="B10", model="benchmarks/b4_subspace/cost_model.py units", rows=rows), f, indent=1)
    for r in rows:
        print(f"gap={r['gap']:.2f} N={r['N']:6d} k={r['k']:3d} rho={r['rho']:.3f} q_B4={r['q_b4']:4d} q_B10={r['q_b10']:3d}"
              f" GEMM B4/B10={r['gemm_ratio']:5.2f} units B4/B10={r['units_ratio']:5.2f} SVD64/B10={r['svd64_over_b10']:7.1f}"
              f" guard={r['use_svdfree_b10']}")
