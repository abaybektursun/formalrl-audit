"""
Gate-2 verification for THM-C2 (fused block-E2M1 + thin low-rank contraction algebra, cotangents,
(1,8,7) rounding bounds, cost model).

    OMP_NUM_THREADS=1 python -m pytest -q verify/test_thm_c2_fused_e2m1_lowrank_contractions.py

The suite is assembled from three pieces (kept as importable modules so that each can also be run on
its own) plus coordinator cross-checks:
  Part I   exact algebra   (verify/c2_piece_algebra.py,  oracle + fused code in verify/c2_ref.py):
           forward identity, every cotangent vs a dense oracle (binary64 <= 1.2e-13), complex-step
           dot-product tests (<= 6.8e-13 abs), central differences, 80-digit mpmath, SymPy with a
           generic activation, FLOP ledger = closed forms, edge cases (ragged/empty buckets,
           repeated routes, zero weights, alpha = 0, s = 0, d mod 16 != 0).
  Part II  (1,8,7) rounding (verify/c2_piece_precision.py, engine in verify/c2_engine.py):
           exhaustive dequantisation rounding set, SAA / SBR / materialised bounds and attainment,
           low-rank bound and power-of-two gauge bit-exactness, absorption criterion, quantiser audit,
           combined fused-vs-merged bound.
  Part III cost model (verify/c2_piece_model.py, model in verify/c2_cost_model.py): thresholds,
           dispatch optimality, zero-regression guard at N = 1024, bytes / workspace / wire,
           equal-size knapsack, bucketing, consistency with benchmarks/c2_fused/{tables,results}.json.
  Part IV  coordinator cross-checks (this file).
  Part V   Gate 4: impl/c2_fused_e2m1_lowrank.py tested directly (verify/c2_piece_impl.py): binary64 mode < 1e-11 vs the
           oracle for Z, X_bar, A_bar, B_bar, alpha_bar and the full routed layer; engine mode inside the THM-C2
           componentwise bounds; bit-identity with c2_engine where the summation order coincides; SRAM <= 192 KiB.
"""
from __future__ import annotations

import json
import os
import sys
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import c2_piece_algebra as _PA  # noqa: E402
import c2_piece_model as _PM  # noqa: E402
import c2_piece_precision as _PP  # noqa: E402
import c2_piece_impl as _PI  # noqa: E402


def _import_tests(mod, prefix):
    for name in dir(mod):
        if name.startswith("test_") and callable(getattr(mod, name)):
            globals()[f"test_{prefix}_{name[5:]}"] = getattr(mod, name)


_import_tests(_PA, "algebra")
_import_tests(_PP, "precision")
_import_tests(_PM, "model")
_import_tests(_PI, "impl")

import c2_cost_model as cm  # noqa: E402
import c2_engine as E  # noqa: E402
import c2_ref as C  # noqa: E402
from float_formats import quantize_fp4_e2m1_block, rn_1_8_7  # noqa: E402

ROOT = os.path.dirname(HERE)


# ----------------------------------------------------------------------------------- Part IV
def test_coord_crossover_conventions_agree():
    """Inference crossover N_r* of 'materialise merged W' vs 'fused', d = M = 1024. The two pieces use
    different but explicit conventions for the cost of forming W = S.C + alpha B A:
      algebra: c_W = 2Mds + Md   (one scale multiply)           -> N* = Md(2s+1)/(Md/16 + 2s(d+M))
      model  : c_W = 2Mds + 2Md  (scale multiply + merge add)   -> N* = Md(2s+2)/(Md/16 + 2s(d+M))"""
    d = M = 1024
    for s, alg, mod in ((8, Fraction(1024 * 1024 * 17, 65536 + 16 * 2048), 192),
                        (32, Fraction(1024 * 1024 * 65, 65536 + 64 * 2048), 352)):
        assert abs(C.crossover_inference(d, M, s) - float(alg)) < 1e-9
        P = cm.Params(s=s)
        assert cm.threshold(P, "inference", "M", "F") == mod
        assert float(alg) < mod
    # training with dense M x d cotangent: no crossover for s <= 160 (model) / 6s(d+M) <= (15/8)Md (algebra)
    assert cm.threshold(cm.Params(s=32), "training", "M", "F") in (None, float("inf"))
    assert C.crossover_train_dense_cotangent(d, M, 32) in (None, float("inf"))


def test_coord_gate3_grid_and_zero_regression():
    """benchmarks/c2_fused/tables.json covers N = 1024..32768; the per-bucket hybrid never exceeds either
    pure strategy in FLOPs, nor the materialised one in streamed bytes / peak workspace, at every N and in
    particular at N = 1024."""
    T = json.load(open(os.path.join(ROOT, "benchmarks", "c2_fused", "tables.json")))
    Ns = sorted({r["N"] for r in T["rows"]})
    assert Ns == [1024, 2048, 4096, 8192, 16384, 32768]
    n1024 = 0
    for r in T["rows"]:
        for mode in ("inference", "training"):
            hy, m, f = r[mode]["Hy"], r[mode]["M"], r[mode]["F"]
            assert hy["flops"] <= m["flops"] and hy["flops"] <= f["flops"]
            assert hy["stream_bytes"] <= m["stream_bytes"]
            assert hy["peak_workspace_bytes"] <= m["peak_workspace_bytes"]
            if r["N"] == 1024:
                n1024 += 1
                assert f["flops"] <= m["flops"]           # pure fused does not regress at N = 1024 either
    assert n1024 == 2 * 36


def test_coord_refuted_conjectures_reproduce():
    """Counterexamples recorded in kills/KILL-C2-fused-e2m1-conjectures.md."""
    # K1: materialising the dequantised weight in (1,8,7) is not exact (scale 1 + 2^-7, code 6).
    s, c = np.float32(1 + 2 ** -7), np.float32(6.0)
    assert float(s * c) == 6.046875 and float(rn_1_8_7(s * c)) == 6.0625
    # K2: not every inexact case is a tie: k = 171, c = 1.5 -> 513 -> 512 (error 1/513, quarter ulp).
    w = np.float32(171 / 128 * 1.5)
    assert float(rn_1_8_7(w)) == 512 / 256 and abs(float(rn_1_8_7(w)) - float(w)) / float(w) == 1 / 513
    # K3: worst dequantisation error 1/261 at k = 174 (attained, so the materialised forward bound is tight).
    w = np.float32(174 / 128 * 1.5)
    assert float(rn_1_8_7(w)) == 520 / 256
    # K4: |delta| < 2^-9 |w| is NOT always absorbed: tie entries flip on the sign of an arbitrarily small delta.
    w = np.float64(387 / 256)                       # s = 129/128, c = 1.5 (a tie)
    assert float(rn_1_8_7(np.float32(w))) == 388 / 256
    assert float(rn_1_8_7(np.float32(w - 2 ** -20))) == 386 / 256
    assert float(rn_1_8_7(np.float32(w + 2 ** -20))) == 388 / 256
    # K5: a delta of 2^-10 on a lattice weight 1.0 is erased entirely by the merge.
    assert float(rn_1_8_7(np.float32(1.0 + 2 ** -10))) == 1.0
    # K6: quantiser ties go toward -inf (not odd-symmetric): Q(0.25 s) = 0 but Q(-0.25 s) = -0.5 s.
    blk = np.zeros((1, 16), dtype=np.float32)
    blk[0, 0], blk[0, 1], blk[0, 2] = 6.0, 0.25, -0.25
    codes, scales = quantize_fp4_e2m1_block(blk)
    assert float(scales.reshape(-1)[0]) == 1.0
    assert float(codes.reshape(-1)[1]) == 0.0 and float(codes.reshape(-1)[2]) == -0.5


def test_coord_fused_is_exact_on_lattice_inputs():
    """Headline (1,8,7) statement: when the activations are already (1,8,7)-stored, the fused
    scale-after-accumulate forward has only binary32 accumulation error (gamma_(d/16+15)), while the
    materialised path carries the 1/261 dequantisation error; measured gap > 1000x."""
    rng = np.random.default_rng(0)
    M_, d, N = 64, 256, 32
    W0 = rng.standard_normal((M_, d)).astype(np.float32)
    codes, scales = quantize_fp4_e2m1_block(W0)
    Cc = codes.reshape(M_, d).astype(np.float32)
    Sc = scales.reshape(M_, d // 16).astype(np.float32)
    What = (Sc.repeat(16, axis=1).astype(np.float64) * Cc.astype(np.float64))
    X = rn_1_8_7(rng.standard_normal((N, d)).astype(np.float32))
    exact = X.astype(np.float64) @ What.T
    z_f = E.forward_saa(X, Cc, Sc).astype(np.float64)
    z_m = E.forward_materialised(X, Cc, Sc).astype(np.float64)
    ef = np.linalg.norm(z_f - exact) / np.linalg.norm(exact)
    em = np.linalg.norm(z_m - exact) / np.linalg.norm(exact)
    bound = E.gamma(d // 16 + 15) * np.abs(X.astype(np.float64)) @ np.abs(What).T if hasattr(E, "gamma") else None
    if bound is not None:
        assert np.all(np.abs(z_f - exact) <= bound + 1e-30)
    assert ef < 1e-6 and em > 1e-3 and em / ef > 1e3
