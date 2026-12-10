"""THM-B12 cost table: fixed-S B10 fine phase vs the adaptive per-degree slice rule, in B4's cost model.

    python benchmarks/b12_subspace/cost_table.py      ->  benchmarks/b12_subspace/results_cost.json

Same spectra, degree counts and overheads as benchmarks/b10_subspace/cost_table.py (m = N/4, n = N, kt = 10, kappa = 1e4,
fixed S = 4).  Model est trajectory in the fine phase: log-linear from EPS_SW (switch) to tol over the noise-free fine
degrees, then the +3 overhead degrees at est ~ tol (S_tol).  B12 per degree: S_t = adaptive_slices(..., est_t), capped
at S = 4; one G and one G^T product per degree, each S_t (S_t + 1)/2 slice-pair GEMMs (B4 iter_cost with S = S_t).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(ROOT, "impl"), os.path.join(ROOT, "benchmarks", "b4_subspace")]
import importlib.util  # noqa: E402

import numpy as np  # noqa: E402

import b12_adaptive_slice_tracking as B12  # noqa: E402
from b10_chebyshev_subspace_tracking import degrees_needed, use_filter  # noqa: E402
from cost_model import iter_cost, R32  # noqa: E402
_spec = importlib.util.spec_from_file_location("b10_cost_table", os.path.join(ROOT, "benchmarks", "b10_subspace",
                                                                              "cost_table.py"))
_b10ct = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_b10ct)
EPS_SW, OVER, rho_of = _b10ct.EPS_SW, _b10ct.OVER, _b10ct.rho_of

S_FIX = 4


def fro_over_sk(m, k, gap, kt=10.0, kappa=1e4):
    top = kt ** (-np.arange(k) / max(k - 1, 1))
    sk1 = top[-1] * gap
    tail = sk1 * ((1.0 / kappa) / sk1) ** (np.arange(m - k) / max(m - k - 1, 1))
    return float(np.sqrt(np.sum(top ** 2) + np.sum(tail ** 2)) / top[-1])


def costs(N, k, gap, tol=1e-6, c=B12.C_ADAPT):
    m, n = N // 4, N
    rho, l = rho_of(m, k, gap)
    a = np.sqrt(rho)
    q, qc = degrees_needed(1, a, 1, tol) + OVER, degrees_needed(1, a, 1, EPS_SW)
    qf = q - qc
    nf = max(qf - OVER, 1)
    est = [10 ** (np.log10(EPS_SW) + (t / nf) * (np.log10(tol) - np.log10(EPS_SW))) for t in range(nf)] + [tol] * (qf - nf)
    fro = fro_over_sk(m, k, gap)
    S12 = [min(S_FIX, B12.adaptive_slices(fro, 1.0, rho, tol, e, c)) if e > tol else S_FIX for e in est]
    tiles10, tiles12 = 2 * qf * S_FIX * (S_FIX + 1) // 2, sum(2 * s * (s + 1) // 2 for s in S12)
    gc, sc = iter_cost(m, n, l, False, S_FIX)
    g10 = qc * gc + qf * iter_cost(m, n, l, True, S_FIX)[0]
    g12 = qc * gc + sum(iter_cost(m, n, l, True, s)[0] for s in S12)
    s10 = qc * sc + qf * iter_cost(m, n, l, True, S_FIX)[1] + 6 * S_FIX * m * n
    s12 = qc * sc + sum(iter_cost(m, n, l, True, s)[1] for s in S12) + 6 * S_FIX * m * n * len(set(S12))
    u10, u12 = g10 + R32 * s10, g12 + R32 * s12
    return dict(N=N, m=m, n=n, k=k, l=l, gap=gap, rho=rho, q=q, q_fine=qf, S_sched=S12, tiles_b10=tiles10,
                tiles_b12=tiles12, tiles_ratio=tiles10 / tiles12, gemm_ratio=g10 / g12, units_ratio=u10 / u12,
                filtered=use_filter(m, n, k))


def table(gaps=(0.8, 0.9, 0.95), ks=(4, 16, 64)):
    return [costs(N, k, g) for g in gaps for N in (1024, 2048, 4096, 8192, 16384, 32768) for k in ks]


if __name__ == "__main__":
    rows = table()
    with open(os.path.join(HERE, "results_cost.json"), "w") as f:
        json.dump(dict(problem="B12", model="benchmarks/b4_subspace/cost_model.py units", rows=rows), f, indent=1)
    for r in rows:
        print(f"gap={r['gap']:.2f} N={r['N']:6d} k={r['k']:3d} rho={r['rho']:.3f} q_fine={r['q_fine']:3d} S={r['S_sched']}"
              f" tiles B10/B12={r['tiles_ratio']:4.2f} GEMM={r['gemm_ratio']:4.2f} units={r['units_ratio']:4.2f}")
