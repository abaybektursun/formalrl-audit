#!/usr/bin/env python3
"""Reproducer 06: FP4+LoRA 42/128 BF16 Midpoint Ties, Binary32 Double-Rounding & Fair Cast §3 Audit.

Verifies exact rational Lean 4.36 theorems (`HaloUnified.Wave3.Q1`, `THM-C2` C2-K4) alongside
a forensic bit-level audit of Fair Cast (`arXiv:2610.41073` §3) and zero-overhead fixes:
  1. Exhaustive `Fraction` classification across all 128 BF16 scale significands `k ∈ [128..255]`
     × 15 E2M1 codes (`Q1.1`):
     - Power-of-two codes are 100% exact (`0/128` inexact).
     - 3-type codes partition into `43` exact + `43` quarter-ULP non-ties + **`42` midpoint ties**
       (`85/128` inexact = `510/1920 = 17/64` of pairs; sharp max relative error `1/261` at `k = 174`).
     - Zero-overhead fix #1 (`≤ 6`-bit / NVFP4 E4M3 scales, `4 | k`): **`0/32` inexact (`100%` immune)**.
  2. Exact `Q1.2` midpoint tie-flip AND IEEE-754 `float32` double-rounding distinction:
     - In exact real arithmetic (`Fraction`), `w = 387/256, δ = -2⁻²⁴` flips `388/256 → 386/256`
       (full BF16 ULP jump `2⁻⁷ > 2⁻⁸ w`), flipping **`42/42`** tie significands!
     - In IEEE-754 `float32`, `387/256 = 0x3FC18000` has even LSB (`0`) and `ulp32 = 2⁻²³`, so
       `fl32(387/256 - 2⁻²⁴)` rounds BACK to `387/256` (**`0/42`** flips in `float32`!),
       whereas `δ = -2⁻²³` (1 `ulp32`) OR `δ = -(2⁻²⁴ + 2⁻⁴⁰)` (still `< 2⁻²⁴ w`) flips **`42/42`**
       in IEEE-754 `float32`!
  3. Fair Cast (`arXiv:2610.41073` §3) on-grid BF16 lattice verification (`Q1.2` clause 1):
     - On-grid normal BF16 (`128` significands × `2` signs = `256` checks): `|δ| < 2⁻⁹|w|` IS
       **`256/256` absorbed (`0/256` violations)**!
     - Power-of-2 binade edge `k = 128` (`w = 1.0`): true downward half-ULP is `h₋ = u/4 = 2⁻⁹`
       (factor-of-2 tighter than `u/2 = 2⁻⁸`), witnessed by `w = 1, Δ = -3/1024 → 255/256 ≠ 1`!
     - Zero-overhead fix #2 (16-bit unbiased SR): exact `Fraction` bias `== 0` at both on-grid
       dead-zone updates and off-grid tie-points!
"""
from __future__ import annotations

import json
import math
import struct
from fractions import Fraction
from typing import Any

import numpy as np


def _f32_to_u32(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _u32_to_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u))[0]


def _bf16_rne_f32_bits(x_f32: float) -> float:
    """Bit-exact IEEE-754 binary32 -> BF16 round-to-nearest-even."""
    u = _f32_to_u32(x_f32)
    if ((u >> 23) & 0xFF) == 0xFF:
        return x_f32
    lsb = (u >> 16) & 1
    rounded = (u + 0x7FFF + lsb) & 0xFFFF0000
    return _u32_to_f32(rounded)


def _bf16_rne_fraction_pos(x: Fraction) -> tuple[int, int, Fraction]:
    """Exact unbounded dyadic RNE8 (`IsRNE8Pos`) on `x > 0`. Returns `(e, k, f)`."""
    assert x > 0
    e = x.numerator.bit_length() - x.denominator.bit_length()
    if x < Fraction(2) ** e:
        e -= 1
    elif x >= Fraction(2) ** (e + 1):
        e += 1
    assert Fraction(2) ** e <= x < Fraction(2) ** (e + 1)
    U = Fraction(2) ** (e - 7)
    q = x / U
    k_lo = q.numerator // q.denominator
    rem = q - k_lo
    if rem < Fraction(1, 2):
        k = k_lo
    elif rem > Fraction(1, 2):
        k = k_lo + 1
    else:
        k = k_lo if (k_lo % 2 == 0) else (k_lo + 1)
    f = k * U
    if k == 256:
        return e + 1, 128, f
    return e, k, f


def _three_type_residual(k: int) -> int:
    if k <= 170:
        if k % 4 == 1:
            return 1
        if k % 4 == 3:
            return -1
        return 0
    if k % 4 == 1:
        return 1
    if k % 4 == 3:
        return -1
    if k % 8 == 2:
        return 2
    if k % 8 == 6:
        return -2
    return 0


def _is_three_type_tie(k: int) -> bool:
    return (k <= 170 and k % 2 == 1) or (k >= 174 and k % 4 == 2)


def _sr16_exp(x: Fraction) -> Fraction:
    """Exact 16-bit uniform SR expectation onto the BF16 binade grid."""
    assert x > 0
    e = x.numerator.bit_length() - x.denominator.bit_length()
    if x < Fraction(2) ** e:
        e -= 1
    elif x >= Fraction(2) ** (e + 1):
        e += 1
    g = Fraction(2) ** (e - 7)
    y = x / g
    q = math.floor(y)
    r = math.floor((1 << 16) * (y - q))
    return (Fraction(q) + Fraction(r, 1 << 16)) * g


def verify() -> dict[str, Any]:
    # 1. Exact Q1.1 classification across 128 BF16 significands x 15 E2M1 codes
    e2m1_pos = [
        Fraction(1, 2), Fraction(1), Fraction(3, 2),
        Fraction(2), Fraction(3), Fraction(4), Fraction(6),
    ]
    e2m1_all = [Fraction(0)] + e2m1_pos + [-c for c in e2m1_pos]
    pow2_codes = {Fraction(1, 2), Fraction(1), Fraction(2), Fraction(4)}
    three_codes = {Fraction(3, 2), Fraction(3), Fraction(6)}

    exact_ks: list[int] = []
    ties: list[int] = []
    non_ties: list[int] = []
    max_rel_err = Fraction(0)
    max_rel_err_ks: list[int] = []
    inexact_pairs = 0
    total_pairs = 0
    f32_mismatches = 0

    for k in range(128, 256):
        r = _three_type_residual(k)
        is_tie = _is_three_type_tie(k)
        if r == 0:
            exact_ks.append(k)
        elif is_tie:
            ties.append(k)
        else:
            non_ties.append(k)

        s = Fraction(k, 128)  # e = 0 (scale-invariant across normal binades)
        for c in e2m1_all:
            total_pairs += 1
            w = s * c
            if w == 0:
                continue
            aw = abs(w)
            _, _, f_exact = _bf16_rne_fraction_pos(aw)
            f_signed = f_exact if w > 0 else -f_exact
            f_bits = _bf16_rne_f32_bits(float(w))
            if Fraction.from_float(f_bits) != f_signed:
                f32_mismatches += 1
            ac = abs(c)
            if ac in pow2_codes:
                assert f_exact == aw
            else:
                assert ac in three_codes
                t = {Fraction(3, 2): -1, Fraction(3): 0, Fraction(6): 1}[ac]
                f_formula = Fraction(3 * k + r) * (Fraction(2) ** (-7 + t))
                assert f_exact == f_formula
                rel = abs(f_exact - aw) / aw
                assert rel <= Fraction(1, 261)
                if f_exact != aw:
                    inexact_pairs += 1
                if c == Fraction(3, 2):
                    if rel > max_rel_err:
                        max_rel_err = rel
                        max_rel_err_ks = [k]
                    elif rel == max_rel_err and rel > 0:
                        max_rel_err_ks.append(k)

    six_bit_inexact = [k for k in range(128, 256) if k % 4 == 0 and _three_type_residual(k) != 0]
    assert len(exact_ks) == 43 and len(ties) == 42 and len(non_ties) == 43
    assert len(ties) + len(non_ties) == 85
    assert inexact_pairs == 510 and total_pairs == 1920 and Fraction(inexact_pairs, total_pairs) == Fraction(17, 64)
    assert max_rel_err == Fraction(1, 261) and max_rel_err_ks == [174]
    assert six_bit_inexact == []
    assert f32_mismatches == 0

    # 2. Exact real tie-flip vs IEEE-754 float32 double-rounding distinction (Q1.2)
    w_wit = Fraction(387, 256)
    d24 = -Fraction(1, 1 << 24)
    d23 = -Fraction(1, 1 << 23)

    _, _, f_w = _bf16_rne_fraction_pos(w_wit)
    _, _, f_w_d24 = _bf16_rne_fraction_pos(w_wit + d24)
    _, _, f_w_d23 = _bf16_rne_fraction_pos(w_wit + d23)
    assert f_w == Fraction(388, 256)
    assert f_w_d24 == Fraction(386, 256)
    assert f_w_d23 == Fraction(386, 256)
    assert abs(f_w_d24 - f_w) == Fraction(1, 128) > Fraction(1, 256) * w_wit
    assert abs(d24) < Fraction(1, 1 << 24) * w_wit

    # IEEE-754 binary32 addition: 387/256 = 0x3FC18000 has even LSB -> half-ULP32 (-2^-24) rounds back!
    w_f32 = np.float32(387.0 / 256.0)
    w_f32_u32 = _f32_to_u32(float(w_f32))
    assert w_f32_u32 == 0x3FC18000 and (w_f32_u32 & 1) == 0
    f32_sum_d24 = np.float32(w_f32 + np.float32(-(2.0**-24)))
    f32_sum_d23 = np.float32(w_f32 + np.float32(-(2.0**-23)))
    assert f32_sum_d24 == w_f32
    assert _bf16_rne_f32_bits(float(f32_sum_d24)) == 388.0 / 256.0
    assert _bf16_rne_f32_bits(float(f32_sum_d23)) == 386.0 / 256.0

    # Check ALL 42 tie-points across exact real, float32(-half_ulp32), float32(-1_ulp32), float32(-(2^-24+2^-40))
    all42_real_flips = 0
    all42_f32_half_ulp_flips = 0
    all42_f32_1ulp_flips = 0
    all42_f32_strict_d24_flips = 0
    for k in ties:
        w = Fraction(k, 128) * Fraction(3, 2)
        ew, _, f0 = _bf16_rne_fraction_pos(w)
        U = Fraction(2) ** (ew - 7)
        sigma = 1 if f0 > w else -1
        d_half = -sigma * (Fraction(2) ** (ew - 24))
        d_one = -sigma * (Fraction(2) ** (ew - 23))
        d_over = -sigma * (Fraction(2) ** (ew - 24) + Fraction(2) ** (ew - 40))
        assert abs(d_over) < Fraction(1, 1 << 24) * w

        _, _, f_real = _bf16_rne_fraction_pos(w + d_half)
        if abs(f_real - f0) == U and abs(f_real - f0) > Fraction(1, 256) * w:
            all42_real_flips += 1

        wf = np.float32(float(w))
        if _bf16_rne_f32_bits(float(np.float32(wf + np.float32(float(d_half))))) != float(f0):
            all42_f32_half_ulp_flips += 1
        if abs(_bf16_rne_f32_bits(float(np.float32(wf + np.float32(float(d_one))))) - float(f0)) == float(U):
            all42_f32_1ulp_flips += 1
        if abs(_bf16_rne_f32_bits(float(np.float32(wf + np.float32(float(d_over))))) - float(f0)) == float(U):
            all42_f32_strict_d24_flips += 1

    assert all42_real_flips == 42
    assert all42_f32_half_ulp_flips == 0
    assert all42_f32_1ulp_flips == 42
    assert all42_f32_strict_d24_flips == 42

    # 3. Fair Cast (`arXiv:2610.41073` §3) on-grid BF16 lattice verification (Q1.2 clause 1)
    on_grid_2m9_absorbed = 0
    arxiv_w256_up_fails = 0
    arxiv_w256_dn_fails = 0
    arxiv_u2_up_fails = 0
    arxiv_u2_dn_fails = 0
    k128_fail_ks: list[int] = []

    for k in range(128, 256):
        U = Fraction(1, 128)
        w = Fraction(k, 128)
        # (a) |δ| < 2^-9 |w|
        eps_2m9 = (w / 512) * (Fraction(1) - Fraction(1, 1 << 30))
        for sgn in (1, -1):
            _, _, fr = _bf16_rne_fraction_pos(w + sgn * eps_2m9)
            if fr == w:
                on_grid_2m9_absorbed += 1
        # (b) |Δ| < |w|/256
        eps_w256 = (w / 256) * (Fraction(1) - Fraction(1, 1 << 30))
        if _bf16_rne_fraction_pos(w + eps_w256)[2] != w:
            arxiv_w256_up_fails += 1
        if _bf16_rne_fraction_pos(w - eps_w256)[2] != w:
            arxiv_w256_dn_fails += 1
        # (c) |Δ| < u(w)/2
        eps_u2 = (U / 2) * (Fraction(1) - Fraction(1, 1 << 30))
        if _bf16_rne_fraction_pos(w + eps_u2)[2] != w:
            arxiv_u2_up_fails += 1
        if _bf16_rne_fraction_pos(w - eps_u2)[2] != w:
            arxiv_u2_dn_fails += 1
            k128_fail_ks.append(k)

    assert on_grid_2m9_absorbed == 256
    assert arxiv_w256_up_fails == 127 and arxiv_w256_dn_fails == 128
    assert arxiv_u2_up_fails == 0 and arxiv_u2_dn_fails == 1 and k128_fail_ks == [128]

    # Explicit k=128 binade lower-edge witness: w = 1.0, u(1) = 1/128, h_- = u/4 = 1/512 = 2^-9
    w_edge = Fraction(1)
    delta_edge = Fraction(-3, 1024)  # |delta_edge| = 3/1024 < u/2 = 4/1024, yet > h_- = 2/1024!
    assert abs(delta_edge) < Fraction(1, 256)
    _, _, f_edge = _bf16_rne_fraction_pos(w_edge + delta_edge)
    assert f_edge == Fraction(255, 256) and f_edge != w_edge

    # Zero-overhead fix #2: 16-bit unbiased SR on BOTH on-grid dead-zone & off-grid tie-point
    w_ongrid_nudge = Fraction(1) + Fraction(1, 1024)  # strictly absorbed by BF16-RTN!
    assert _bf16_rne_fraction_pos(w_ongrid_nudge)[2] == Fraction(1)
    assert _sr16_exp(w_ongrid_nudge) == w_ongrid_nudge
    assert _sr16_exp(w_wit + d23) == w_wit + d23

    return {
        "reproducer": "06_fp4_lora_42tie_faircast",
        "lean_anchors": [
            "Wave3.Q1_BlockScaleRoundingClassification",
            "Wave3.Q1_VoronoiMidpointTieFlip",
            "Wave4QuantCurl.W4_1d_THM_H10_SRUnbiased",
        ],
        "q1_1_classification": {
            "exact_significands": len(exact_ks),
            "nontie_inexact_significands": len(non_ties),
            "tie_significands_count": len(ties),
            "total_inexact_significands": len(ties) + len(non_ties),
            "inexact_pairs": f"{inexact_pairs}/{total_pairs} = 17/64",
            "max_rel_err": str(max_rel_err),
            "max_rel_err_k": max_rel_err_ks[0],
            "fix_nvfp4_6bit_inexact_count": len(six_bit_inexact),
        },
        "q1_2_tie_flip_and_double_rounding": {
            "witness_w": str(w_wit),
            "witness_w_f32_hex": hex(w_f32_u32),
            "exact_real_w_bf16": str(f_w),
            "exact_real_w_minus_2m24_bf16": str(f_w_d24),
            "f32_add_w_minus_2m24_rounds_back_to_w": bool(f32_sum_d24 == w_f32),
            "f32_then_bf16_w_minus_2m23": str(Fraction.from_float(_bf16_rne_f32_bits(float(f32_sum_d23)))),
            "all42_exact_real_flips": all42_real_flips,
            "all42_f32_half_ulp_flips": all42_f32_half_ulp_flips,
            "all42_f32_1ulp_flips": all42_f32_1ulp_flips,
            "all42_f32_strict_lt_2m24w_flips": all42_f32_strict_d24_flips,
        },
        "fair_cast_2610_41073_audit": {
            "on_grid_2m9_absorbed_of_256": on_grid_2m9_absorbed,
            "arxiv_w_div_256_up_fails_of_128": arxiv_w256_up_fails,
            "arxiv_w_div_256_dn_fails_of_128": arxiv_w256_dn_fails,
            "arxiv_u_div_2_up_fails_of_128": arxiv_u2_up_fails,
            "arxiv_u_div_2_dn_fails_of_128": arxiv_u2_dn_fails,
            "k128_true_h_minus": "1/512",
            "k128_witness_delta": str(delta_edge),
            "k128_witness_bf16": str(f_edge),
            "fix_sr16_unbiased_on_grid_and_tie": True,
        },
        "passed": True,
    }


def main() -> None:
    res = verify()
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
