"""Executable counterexamples for kills/KILL-A8-D2-wave2.md (runs in < 2 s):  python kills/kill_wave2_counterexamples.py

A8-K1  power-of-two row normalisation to max ~1 (two-sided, or up-only) before 2-slicing is safe
D2-K1  the teacher tail mass eps = 1 - sum_I exp(y_i - log Z_q) can be computed accurately in binary32
"""
import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "impl"))
import a8_tiled_semisep_scan as A8  # noqa: E402

f32 = np.float32


def two_slice(A, B, mode):
    """mode: 'max->1' (scale every row to max ~1), 'up-only' (scale up only), 'impl' (row max -> 2^PRESCALE_EXP)."""
    mx = np.max(np.abs(A), axis=-1, keepdims=True)
    e = np.frexp(mx)[1].astype(np.int32)
    if mode == "up-only":
        e = np.minimum(e, 0)
    elif mode == "impl":
        e = e - A8.PRESCALE_EXP
    As = np.ldexp(A, -e).astype(f32)
    h = A8.rn(As)
    l = A8.rn(As - h)
    Bq = A8.rn(B)
    return np.ldexp(np.matmul(h, Bq, dtype=f32) + np.matmul(l, Bq, dtype=f32), e)


def a8_k1():
    rng = np.random.default_rng(0)
    A = np.zeros((64, 32), f32)
    A[:, 1] = 72.0                                        # large entry: row max 72 -> two-sided scale 2^-7
    A[:, 0] = (rng.uniform(1, 2, 64) * 1e-37).astype(f32)  # tiny but normal binary32 entry carrying the output
    B = np.zeros((32, 8), f32)
    B[0] = A8.rn(rng.normal(0, 1, 8))                     # only the tiny column meets nonzero data
    exact = A.astype(np.float64) @ B.astype(np.float64)
    print("A8-K1  |y| ~ %.1e (normal binary32)" % np.max(np.abs(exact)))
    errs = {}
    for mode in ("max->1", "up-only", "impl"):
        y = two_slice(A, B, mode).astype(np.float64)
        errs[mode] = np.linalg.norm(y - exact) / np.linalg.norm(exact)
        print("   row prescale %-8s rel. error %.2e" % (mode, errs[mode]))
    assert errs["max->1"] > 1e-2 and errs["up-only"] > 1e-4 and errs["impl"] < 1e-5


def d2_k1():
    print("D2-K1  M = 32768, K = 64, binary32:")
    rng = np.random.default_rng(0)
    for eps_t in (1e-1, 1e-3, 1e-5, 1e-7):
        yI, yT = 10 + rng.normal(0, 1, 64), rng.normal(0, 1, 32768 - 64)
        yT = yT + math.log(eps_t / (1 - eps_t) * np.exp(yI).sum() / np.exp(yT).sum())
        Zq = np.exp(yI).sum() + np.exp(yT).sum()
        eps, logZq, logZt = np.exp(yT).sum() / Zq, math.log(Zq), math.log(np.exp(yT).sum())
        sub = float(f32(1) - np.sum(np.exp((yI.astype(f32) - f32(logZq)).astype(f32)), dtype=f32))
        dire = float(np.exp(f32(f32(logZt) - f32(logZq))))
        print("   eps %.0e: subtraction rel. err %.2e   exp(log Z_tail - log Z_q) %.2e" % (eps_t, abs(sub - eps) / eps, abs(dire - eps) / eps))
    assert abs(sub - eps) / eps > 0.1 and abs(dire - eps) / eps < 2e-6


if __name__ == "__main__":
    a8_k1()
    d2_k1()
    print("all counterexamples reproduced")
