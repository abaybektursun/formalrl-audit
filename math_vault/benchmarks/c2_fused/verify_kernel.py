"""Verification of the C2 fused kernel (libc2fused.so, built from fused_kernel.cpp) against NumPy references
built from verify/float_formats.py::quantize_fp4_e2m1_block.

Checks (all recorded in the returned dict; `ok` is the conjunction):
  V1  kernel vs binary64 reference  z = X (q*scale)^T :  |err| <= gamma_{16+d/16} * (|What| |x|)  elementwise
      (gamma_k = k u / (1 - k u), u = 2^-24: the standard FMA dot-product bound for the two-level blocked order).
  V2  kernel is BIT-IDENTICAL to the fixed summation order
          z = 0; for b: p = 0; for j: p = fma32(c, x, p);  z = fma32(scale_b, p, z)
      emulated in NumPy (binary64 product+sum then one rounding to binary32 -- exact unless a >53-bit exponent gap
      occurs), and to exact rational arithmetic with a hand-written round-to-nearest-even on a small instance.
  V3  1 thread == 2 threads bit for bit; ragged (non-multiple-of-16) bucket via zero padding; zero blocks;
      heavy-tailed weights; 12-decade dynamic range in the scales and in x.
  V4  dense baseline and materialisation: dequantised weight is exactly q*scale in binary32; dense kernel within the
      FMA bound of the binary64 reference; merged weight follows W = fma(fl(alpha*B), A, W), k ascending, bit for bit.
  V5  low-rank add-on within the FMA bound; integrated fused+low-rank kernel == fused then add-on, bit for bit.
  V6  (side finding for strategy (M)) fraction of dequantised entries that are NOT representable in (1,8,7).
"""
from __future__ import annotations

import ctypes
import json
import os
import sys
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "verify"))
from float_formats import quantize_fp4_e2m1_block, rn_1_8_7  # noqa: E402

MAGS = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)
U32 = 2.0 ** -24
c_f = ctypes.POINTER(ctypes.c_float)
c_u8 = ctypes.POINTER(ctypes.c_uint8)
c_u16 = ctypes.POINTER(ctypes.c_uint16)


def load_lib(path: str | None = None):
    lib = ctypes.CDLL(path or os.path.join(HERE, "libc2fused.so"))
    lib.c2_fused_forward.argtypes = [c_u8, c_u16, c_f, c_f, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.c2_fused_forward_scalar.argtypes = lib.c2_fused_forward.argtypes
    lib.c2_dense_forward.argtypes = [c_f, ctypes.c_int, c_f, c_f, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.c2_materialise.argtypes = [c_u8, c_u16, c_f, c_f, ctypes.c_float, c_f, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.c2_lowrank_add.argtypes = [c_f, c_f, c_f, c_f, c_f, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.c2_fused_lowrank_forward.argtypes = [c_u8, c_u16, c_f, c_f, c_f, c_f, c_f, ctypes.c_int, ctypes.c_int,
                                             ctypes.c_int, ctypes.c_int]
    lib.c2_set_threads.argtypes = [ctypes.c_int]
    lib.c2_simd_width.restype = ctypes.c_int
    return lib


def P(a, t):
    return a.ctypes.data_as(t)


def encode(q: np.ndarray, scale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(grid values, (1,8,7) scales) from quantize_fp4_e2m1_block -> (nibble-packed codes, 16-bit scales)."""
    idx = np.searchsorted(MAGS, np.abs(q)).astype(np.uint8)
    assert np.array_equal(MAGS[idx], np.abs(q)), "q is not on the E2M1 grid"
    code = (idx | ((q < 0).astype(np.uint8) << 3)).astype(np.uint8)
    packed = np.ascontiguousarray(code[:, 0::2] | (code[:, 1::2] << 4), dtype=np.uint8)
    bits = np.ascontiguousarray(scale, dtype=np.float32).view(np.uint32)
    assert not np.any(bits & 0xFFFF), "scale is not a (1,8,7) number"
    return packed, np.ascontiguousarray(bits >> 16, dtype=np.uint16)


def pad_xt(X: np.ndarray) -> np.ndarray:
    """X (n, d) -> sample-vectorised, zero-padded xt (d, n_pad), n_pad = 16*ceil(n/16)."""
    n, d = X.shape
    n_pad = 16 * ((n + 15) // 16)
    xt = np.zeros((d, n_pad), dtype=np.float32)
    xt[:, :n] = X.T
    return xt


def fused(lib, codes, s16, X, M, d, acc_init=None):
    xt = pad_xt(X)
    z = np.zeros((M, xt.shape[1]), dtype=np.float32) if acc_init is None else acc_init.copy()
    lib.c2_fused_forward(P(codes, c_u8), P(s16, c_u16), P(xt, c_f), P(z, c_f), M, d, xt.shape[1], int(acc_init is not None))
    return z[:, : X.shape[0]].T.copy()


def ref_fixed_order(q, scale, X):
    """Emulation of the kernel's fixed binary32-FMA summation order (vectorised over (sample, row))."""
    n, d = X.shape
    M = q.shape[0]
    q64, x64, s64 = q.astype(np.float64), X.astype(np.float64), scale.astype(np.float64)
    z = np.zeros((n, M), dtype=np.float32)
    for b in range(d // 16):
        p = np.zeros((n, M), dtype=np.float32)
        for j in range(16):
            c = 16 * b + j
            p = (x64[:, c, None] * q64[None, :, c] + p.astype(np.float64)).astype(np.float32)
        z = (s64[None, :, b] * p.astype(np.float64) + z.astype(np.float64)).astype(np.float32)
    return z


def rn32(fr: Fraction) -> np.float32:
    """Exact round-to-nearest-even of a rational to binary32 (normal range)."""
    if fr == 0:
        return np.float32(0.0)
    a = abs(fr)
    e = a.numerator.bit_length() - a.denominator.bit_length()
    if Fraction(2) ** e > a:
        e -= 1
    ulp = Fraction(2) ** (e - 23)
    scaled = a / ulp
    m = scaled.numerator // scaled.denominator
    rem = scaled - m
    if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and m % 2 == 1):
        m += 1
    val = float(m * ulp)
    return np.float32(-val if fr < 0 else val)


def ref_exact_rational(q, scale, X):
    n, d = X.shape
    M = q.shape[0]
    out = np.zeros((n, M), dtype=np.float32)
    for i in range(n):
        for m in range(M):
            z = Fraction(0)
            for b in range(d // 16):
                p = Fraction(0)
                for j in range(16):
                    c = 16 * b + j
                    p = Fraction(float(rn32(Fraction(float(q[m, c])) * Fraction(float(X[i, c])) + p)))
                z = Fraction(float(rn32(Fraction(float(scale[m, b])) * p + z)))
            out[i, m] = np.float32(float(z))
    return out


def gamma(k: int) -> float:
    return k * U32 / (1 - k * U32)


def bits_equal(a, b) -> bool:
    return np.array_equal(np.ascontiguousarray(a, np.float32).view(np.uint32), np.ascontiguousarray(b, np.float32).view(np.uint32))


def make_case(name: str, M: int, d: int, n: int, rng: np.random.Generator):
    if name == "gaussian":
        W0 = rng.standard_normal((M, d)).astype(np.float32) * np.float32(0.03)
        X = rng.standard_normal((n, d)).astype(np.float32)
    elif name == "heavy_tail_zero_blocks":
        W0 = rng.standard_cauchy((M, d)).astype(np.float32) * np.float32(0.01)
        W0[::3, 32:64] = 0.0            # all-zero blocks (scale falls back to 1, codes 0)
        W0[1, :] = 0.0                  # an all-zero row
        W0[:, 5] = 0.0                  # zero weights inside non-zero blocks
        X = rng.standard_normal((n, d)).astype(np.float32)
        X[:, ::7] = 0.0
    elif name == "dynamic_range_1e12":
        W0 = rng.standard_normal((M, d)).astype(np.float32)
        W0 *= (10.0 ** rng.uniform(-6, 6, size=(M, d // 16))).astype(np.float32).repeat(16, axis=1)
        X = (rng.standard_normal((n, d)) * 10.0 ** rng.uniform(-6, 6, size=(n, d))).astype(np.float32)
    else:
        raise ValueError(name)
    return W0, X


def run(lib_path: str | None = None, seed: int = 20261203) -> dict:
    lib = load_lib(lib_path)
    rng = np.random.default_rng(seed)
    out: dict = {"simd_width": int(lib.c2_simd_width()), "cases": [], "ok": True}

    def record(d_: dict):
        out["cases"].append(d_)
        out["ok"] = bool(out["ok"] and d_["ok"])

    # ---- V1/V2/V3: fused kernel -------------------------------------------------------------------------------
    for name, M, d, n in [("gaussian", 1024, 1024, 64), ("gaussian", 256, 1024, 37), ("heavy_tail_zero_blocks", 256, 1024, 37),
                          ("dynamic_range_1e12", 256, 1024, 21), ("gaussian", 19, 64, 5)]:
        W0, X = make_case(name, M, d, n, rng)
        q, scale = quantize_fp4_e2m1_block(W0)
        codes, s16 = encode(q, scale)
        What64 = q.astype(np.float64) * np.repeat(scale.astype(np.float64), 16, axis=1)
        z64 = X.astype(np.float64) @ What64.T
        bound = gamma(16 + d // 16) * (np.abs(X).astype(np.float64) @ np.abs(What64).T)
        lib.c2_set_threads(1)
        z1 = fused(lib, codes, s16, X, M, d)
        lib.c2_set_threads(2)
        z2 = fused(lib, codes, s16, X, M, d)
        err = np.abs(z1.astype(np.float64) - z64)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(bound > 0, err / bound, 0.0)
        zref = ref_fixed_order(q, scale, X) if M * n <= 70000 else None
        if zref is None:  # large case: compare a row/sample subset against the emulation
            zref_sub = ref_fixed_order(q[:128], scale[:128], X[:16])
            fixed_ok = bits_equal(z1[:16, :128], zref_sub)
        else:
            fixed_ok = bits_equal(z1, zref)
        rec = {
            "check": "fused_vs_references", "case": name, "M": M, "d": d, "n": n,
            "max_abs_err_vs_binary64": float(err.max()),
            "max_abs_ref": float(np.abs(z64).max()),
            "max_err_over_fma_bound": float(ratio.max()),
            "max_err_in_units_of_u32_times_abs_dot": float((err / np.maximum(bound / gamma(16 + d // 16) * U32, 1e-300)).max()),
            "within_fma_bound_gamma_16_plus_nb": bool((err <= bound).all()),
            "bit_identical_to_fixed_order_emulation": bool(fixed_ok),
            "threads_1_eq_2_bitwise": bool(bits_equal(z1, z2)),
        }
        rec["ok"] = rec["within_fma_bound_gamma_16_plus_nb"] and rec["bit_identical_to_fixed_order_emulation"] and rec["threads_1_eq_2_bitwise"]
        record(rec)

    # exact rational arithmetic on a small instance
    W0, X = make_case("gaussian", 6, 64, 4, rng)
    q, scale = quantize_fp4_e2m1_block(W0)
    codes, s16 = encode(q, scale)
    zk = fused(lib, codes, s16, X, 6, 64)
    record({"check": "fused_vs_exact_rational_fixed_order", "M": 6, "d": 64, "n": 4,
            "ok": bool(bits_equal(zk, ref_exact_rational(q, scale, X))),
            "emulation_eq_rational": bool(bits_equal(ref_fixed_order(q, scale, X), ref_exact_rational(q, scale, X)))})

    # ---- V4: materialisation + dense baseline ------------------------------------------------------------------
    M, d, n, s, alpha = 256, 1024, 37, 8, np.float32(0.0625)
    W0, X = make_case("gaussian", M, d, n, rng)
    q, scale = quantize_fp4_e2m1_block(W0)
    codes, s16 = encode(q, scale)
    A = (rng.standard_normal((s, d)) / np.sqrt(d)).astype(np.float32)
    B = (rng.standard_normal((M, s)) * 0.02).astype(np.float32)
    What32 = q * np.repeat(scale, 16, axis=1)
    Wd = np.zeros((M, d), dtype=np.float32)
    lib.c2_materialise(P(codes, c_u8), P(s16, c_u16), None, None, 0.0, P(Wd, c_f), M, d, 0)
    exact_dequant = bits_equal(Wd, What32) and np.array_equal(What32.astype(np.float64), q.astype(np.float64) * np.repeat(scale.astype(np.float64), 16, axis=1))
    Wm = np.zeros((M, d), dtype=np.float32)
    lib.c2_materialise(P(codes, c_u8), P(s16, c_u16), P(B, c_f), P(A, c_f), alpha, P(Wm, c_f), M, d, s)
    Wm_ref = What32.copy()
    Bs = (alpha * B).astype(np.float32)
    for k in range(s):
        Wm_ref = (Bs[:, k, None].astype(np.float64) * A[None, k, :].astype(np.float64) + Wm_ref.astype(np.float64)).astype(np.float32)
    xt = pad_xt(X)
    zd = np.zeros((M, xt.shape[1]), dtype=np.float32)
    lib.c2_dense_forward(P(Wm, c_f), d, P(xt, c_f), P(zd, c_f), M, d, xt.shape[1], 0)
    zd = zd[:, :n].T
    z64 = X.astype(np.float64) @ Wm.astype(np.float64).T
    bnd = gamma(d) * (np.abs(X).astype(np.float64) @ np.abs(Wm).astype(np.float64).T)
    rec = {"check": "materialise_and_dense", "M": M, "d": d, "n": n, "s": s,
           "dequantised_weight_exact_in_binary32": bool(exact_dequant),
           "merged_weight_bit_identical_to_fma_order": bool(bits_equal(Wm, Wm_ref)),
           "dense_max_abs_err_vs_binary64": float(np.abs(zd - z64).max()),
           "dense_within_fma_bound_gamma_d": bool((np.abs(zd - z64) <= bnd).all())}
    rec["ok"] = rec["dequantised_weight_exact_in_binary32"] and rec["merged_weight_bit_identical_to_fma_order"] and rec["dense_within_fma_bound_gamma_d"]
    record(rec)

    # ---- V5: low-rank add-on and the integrated kernel ---------------------------------------------------------
    zf = np.zeros((M, xt.shape[1]), dtype=np.float32)
    lib.c2_fused_forward(P(codes, c_u8), P(s16, c_u16), P(xt, c_f), P(zf, c_f), M, d, xt.shape[1], 0)
    z_frozen = zf.copy()
    tt = np.zeros((s, xt.shape[1]), dtype=np.float32)
    lib.c2_lowrank_add(P(A, c_f), P(Bs, c_f), P(xt, c_f), P(tt, c_f), P(zf, c_f), M, d, s, xt.shape[1])
    zi = np.zeros_like(zf)
    lib.c2_fused_lowrank_forward(P(codes, c_u8), P(s16, c_u16), P(A, c_f), P(Bs, c_f), P(xt, c_f), P(tt, c_f), P(zi, c_f), M, d, s, xt.shape[1])
    A64, Bs64, X64 = A.astype(np.float64), Bs.astype(np.float64), X.astype(np.float64)
    lr64 = (X64 @ A64.T) @ Bs64.T
    lr_bound = gamma(d + s + 1) * ((np.abs(X64) @ np.abs(A64).T) @ np.abs(Bs64).T) + U32 * np.abs(z_frozen[:, :n].T.astype(np.float64)) * s
    lr_err = np.abs((zf[:, :n].T.astype(np.float64) - z_frozen[:, :n].T.astype(np.float64)) - lr64)
    full64 = X64 @ (What32.astype(np.float64) + Bs64 @ A64).T
    rec = {"check": "lowrank_and_integrated", "M": M, "d": d, "n": n, "s": s,
           "lowrank_max_abs_err_vs_binary64": float(lr_err.max()),
           "lowrank_within_bound": bool((lr_err <= lr_bound).all()),
           "integrated_bit_identical_to_fused_then_addon": bool(bits_equal(zi, zf)),
           "fused_plus_lowrank_vs_binary64_max_abs_err": float(np.abs(zf[:, :n].T - full64).max()),
           "fused_plus_lowrank_vs_dense_merged_max_abs_diff": float(np.abs(zf[:, :n].T - zd).max()),
           "max_abs_ref": float(np.abs(full64).max())}
    rec["ok"] = rec["lowrank_within_bound"] and rec["integrated_bit_identical_to_fused_then_addon"]
    record(rec)

    # ---- V6: (1,8,7) representability of the dequantised weight (context for strategy (M)) -----------------------
    W0, _ = make_case("gaussian", 1024, 1024, 1, rng)
    q, scale = quantize_fp4_e2m1_block(W0)
    What32 = q * np.repeat(scale, 16, axis=1)
    r187 = rn_1_8_7(What32)
    changed = r187 != What32
    nz = What32 != 0
    rel = np.abs(r187.astype(np.float64) - What32.astype(np.float64))[nz] / np.abs(What32.astype(np.float64))[nz]
    out["dequant_in_1_8_7"] = {
        "fraction_of_entries_not_representable": float(changed.mean()),
        "fraction_among_codes_with_odd_part_3": float(changed[np.isin(np.abs(q), [1.5, 3.0, 6.0])].mean()),
        "max_rel_rounding_error": float(rel.max()),
        "note": "code*scale has up to 10 significant bits; (1,8,7) keeps 8. The fused path never forms this product in 16 bits.",
    }
    return out


if __name__ == "__main__":
    res = run(sys.argv[1] if len(sys.argv) > 1 else None)
    print(json.dumps(res, indent=1))
    sys.exit(0 if res["ok"] else 1)
