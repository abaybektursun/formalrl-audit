"""Executable counterexamples for kills/KILL-A1-sub3gemm-shortcuts.md  (run: python kills/kill_a1_counterexamples.py)

Engine model: MM(A, B) = fl32(rn_(1,8,7)(A) rn_(1,8,7)(B)); targets of problem A1: forward relative L2 < 1e-5,
abar relative L2 < 5e-5.  Everything is deterministic (fixed seeds) and finishes in a few seconds.
"""
import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "verify"))
import test_thm_a1_semisep_sub3gemm as A  # noqa: E402

f32, d64 = np.float32, A.d64
rng = np.random.default_rng(2026)
n = 64
Am = rng.standard_normal((n, n)).astype(f32)
Bm = rng.standard_normal((n, n)).astype(f32)
exact = d64(Am) @ d64(Bm)
rel = lambda P: A.rel_l2(P, exact)

print("K1  one engine GEMM, generic operands           :", f"{rel(A.prod_1term(A.Engine(), Am, Bm)):.3e}", "(target 1e-5)")
dr = np.exp2(rng.integers(-12, 12, (n, 1))).astype(f32)
dc = np.exp2(rng.integers(-12, 12, (1, n))).astype(f32)
P_eq = A.prod_1term(A.Engine(), Am * dr, Bm * dc) / dr / dc
print("K1  same after power-of-two row/column scaling  :", f"{rel(P_eq):.3e}",
      "| bitwise identical:", bool(np.array_equal(P_eq, A.prod_1term(A.Engine(), Am, Bm))))
best = min(rel(A.prod_1term(A.Engine(), Am * s, Bm) / s) for s in
           (rng.uniform(1, 2, (n, 1)).astype(f32) for _ in range(200)))
print("K1  best of 200 random real row scalings        :", f"{best:.3e}")

R = d64(Am) - d64(A.rn_1_8_7(Am))
sv = np.linalg.svd(R, compute_uv=False)
for k in (1, 4, n // 8, n // 4):
    print(f"K2  residual A - rn(A): energy outside the best rank-{k:2d} approximation:",
          f"{math.sqrt(np.sum(sv[k:] ** 2) / np.sum(sv ** 2)):.3f}")

acc = np.zeros((n, n))
for K in range(1, 65):
    acc += d64(np.matmul(A.sr_1_8_7(Am, rng), A.sr_1_8_7(Bm, rng), dtype=f32))
    if K in (1, 4, 16, 64):
        print(f"K3  mean of {K:2d} stochastically rounded GEMMs       :", f"{rel(acc / K):.3e}",
              f"(x sqrt(K) = {rel(acc / K) * math.sqrt(K):.2e})")

Ah, Al = A.split2(Am)
e = A.Engine()
print("K4  asymmetric split (A sliced, B not), 2 GEMMs :", f"{rel(e.mm(Al, Bm) + e.mm(Ah, Bm)):.3e}")

print("K5  two GEMMs, hi/lo slices A_h B_h + A_l B_l   :", f"{rel(A.Engine().mm(Ah, A.split2(Bm)[0]) + A.Engine().mm(Al, A.split2(Bm)[1])):.3e}")
print("K5  two GEMMs, best known full-size slots (k=21):", f"{rel(A.prod_two(A.Engine(), Am, Bm, 21)):.3e}",
      "| 3 GEMMs:", f"{rel(A.prod_sym2(A.Engine(), Am, Bm)):.3e}")

C = 256
a = np.full(C, -3e-6, f32)
a[0] = -70.0
U, V, X, Yb = (rng.standard_normal((C, 64)).astype(f32) for _ in range(4))
ref = A.reference(a, U, V, X, Yb)
mult = A.SCHEMES["ozaki2_everywhere"][0]
for name, Lfun in (("binary32 cumsum difference", A.L_naive32), ("double-binary32 prefix sums", A.L_comp32)):
    Y, ab = A.pipeline(a, U, V, X, Yb, mult, Lfun=Lfun)[:2]
    print(f"K6  3-GEMM pipeline, exponent via {name:27s}: forward {A.rel_l2(Y, ref['Y']):.2e}, abar {A.rel_l2(ab, ref['abar']):.2e}")

v = f32(1 + 2.0 ** -8 + 2.0 ** -17)
T = np.full((n, n), v, f32)
ex = d64(T) @ d64(T)
print("K7  3-GEMM two-slice product, entries 1+2^-8+2^-17: relative error in every entry",
      f"{np.max(np.abs(d64(A.prod_sym2(A.Engine(), T, T)) - ex) / ex):.4e}", "(2u^2 = 3.05e-5)")
