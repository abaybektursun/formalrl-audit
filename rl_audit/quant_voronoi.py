"""Exact IEEE-754 binary32 & BF16 bit-level quantization Voronoi & curl audit engine.

Zero-dependency pure-stdlib implementation verifying:
  1. Exact BF16 tie-to-even rounding `rn_bf16(x)` (both exact rational `IsRNE8` and IEEE binary32 path).
  2. Exact 42-tie E2M1 x BF16 midpoint classification (`Q1_BlockScaleRoundingClassification` &
     `Q1_VoronoiMidpointTieFlip`), including the exact `Fraction` vs IEEE-754 `float32`
     double-rounding distinction (`387/256 - 2^-24` vs `-2^-23` / `-(2^-24 + 2^-40)`).
  3. Fair Cast (arXiv:2610.41073 §3) on-grid verification + exact `k = 128` power-of-2 binade
     lower-edge (`h_- = U / 4 = 2^-9 |w|`) audit.
  4. Exact `W4.1` BF16-RTN graded LOO simplex curl (`+1/256`), `softmax3(0,0)` pullback curl
     (`+1/6912`), and `Δ_3°` Level-2 Frobenius 3-form (`+503637/16777216`), contrasted against
     `W4.1a` binary exactness (`0`) and `THM-H10` / `W4.1d` keyed stochastic rounding restoration.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from fractions import Fraction
import itertools
import math
import struct
from typing import Any

from rl_audit.fixes import exact_sr_bf16_expectation, keyed_sr_fp32_to_bf16, keyed_sr_u16_bits

__all__ = [
    "rn_bf16",
    "rn_bf16_exact",
    "rn_bf16_via_fp32",
    "fp32_round",
    "bf16_ulp_exact",
    "is_three_type_tie",
    "three_type_residual",
    "E2M1MidpointAudit",
    "FairCastBinadeAudit",
    "TPShardingInvarianceAudit",
    "BF16GradedLOOAudit",
    "QuantVoronoiReport",
    "audit_e2m1_bf16_midpoints",
    "audit_fair_cast_binade_edge",
    "verify_tp_sharding_invariance",
    "audit_bf16_rtn_graded_loo",
    "run_quant_voronoi_audit",
]


def _floor_log2_pos_fraction(x: Fraction) -> int:
    """Exact integer `e` such that `2^e <= x < 2^(e + 1)` for `x > 0`."""
    if x <= 0:
        raise ValueError("x must be strictly positive")
    num, den = x.numerator, x.denominator
    e = num.bit_length() - den.bit_length()
    # Adjust by at most 1 so 2^e <= num/den < 2^(e+1)
    if e >= 0:
        if num < (den << e):
            e -= 1
        elif num >= (den << (e + 1)):
            e += 1
    else:
        shift = -e
        if (num << shift) < den:
            e -= 1
        elif (num << (shift - 1)) >= den:
            e += 1
    return e


def bf16_ulp_exact(x: Fraction | int | float) -> Fraction:
    """Exact unbounded dyadic `(1, 8, 7)` ULP `U = 2^(e - 7)` for nonzero `x` (`Ulp8Pos`)."""
    frac = x if isinstance(x, Fraction) else Fraction(x)
    ax = abs(frac)
    if ax == 0:
        return Fraction(0)
    e = _floor_log2_pos_fraction(ax)
    return Fraction(1, 1 << (7 - e)) if e < 7 else Fraction(1 << (e - 7), 1)


def rn_bf16_exact(x: Fraction | int) -> Fraction:
    """Exact unbounded dyadic `(1, 8, 7)` round-to-nearest-even `IsRNE8` (`p = 8` significand bits).

    Matches Lean's `IsRNE8` / `IsRNE8Pos` in `Q1_QuantizedTieFlip.lean` and `W4_1b_BF16GradedCurl.lean`:
    on binade `[2^e, 2^(e+1))`, grid spacing is `U = 2^(e - 7)` and ties at `U / 2` break to even `k`.
    """
    frac = x if isinstance(x, Fraction) else Fraction(x)
    if frac == 0:
        return Fraction(0)
    if frac < 0:
        return -rn_bf16_exact(-frac)

    e = _floor_log2_pos_fraction(frac)
    # Scaled coordinate y = frac / 2^(e - 7) in [128, 256)
    shift = 7 - e
    y = frac * (1 << shift) if shift >= 0 else frac / (1 << (-shift))
    k_floor = y.numerator // y.denominator
    rem = y - k_floor
    half = Fraction(1, 2)
    if rem < half:
        k = k_floor
    elif rem > half:
        k = k_floor + 1
    else:
        # Exact tie: round to even k
        k = k_floor if (k_floor % 2 == 0) else (k_floor + 1)

    return Fraction(k, 1 << shift) if shift >= 0 else Fraction(k << (-shift), 1)


def fp32_round(x: float | Fraction | int) -> float:
    """Round a scalar to IEEE-754 binary32 (`float32`), returned as Python `float`."""
    return struct.unpack(">f", struct.pack(">f", float(x)))[0]


def rn_bf16_via_fp32(x: float | Fraction | int) -> float:
    """IEEE-754 binary32 -> BF16 round-to-nearest-even via explicit binary32 bit layout.

    Note: Casting `x` to binary32 first exhibits real PyTorch/CUDA double-rounding when
    `x` falls on a binary32 midpoint tie (e.g., `387/256 - 2^-24` double-rounds back to `387/256`
    in binary32 before BF16 rounding sees it!).
    """
    u = struct.unpack(">I", struct.pack(">f", float(x)))[0]
    if (u & 0x7F800000) == 0x7F800000:
        is_nan = (u & 0x007FFFFF) != 0
        out_u = (u & 0xFFFF0000) | (0x00400000 if is_nan else 0)
        return struct.unpack(">f", struct.pack(">I", out_u))[0]
    rounding_bias = 0x7FFF + ((u >> 16) & 1)
    out_u = (u + rounding_bias) & 0xFFFF0000
    return struct.unpack(">f", struct.pack(">I", out_u))[0]


def rn_bf16(x: Fraction | int | float) -> Fraction | float:
    """Exact BF16 tie-to-even rounding (no spurious binary32 double-rounding).

    - Given `Fraction`, returns an exact `Fraction` via `rn_bf16_exact`.
    - Given `int` or `float`, handles non-finite IEEE floats cleanly and rounds the exact value
      directly onto the BF16 grid (returning `float`).
    """
    if isinstance(x, Fraction):
        return rn_bf16_exact(x)
    fx = float(x)
    if not math.isfinite(fx) or fx == 0.0:
        return fx
    rounded = float(rn_bf16_exact(Fraction(fx)))
    # Clamp finite overflow above max BF16 (0x7F7F0000) to +/-inf
    if abs(rounded) > 3.3895313892515355e38:
        return math.copysign(math.inf, fx)
    return rounded


def three_type_residual(k: int) -> int:
    """Exact Lean `threeTypeResidual k` for `3 * k` on `k in 128..255` (`Q1_QuantizedTieFlip.lean`)."""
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


def is_three_type_tie(k: int) -> bool:
    """Exact Lean `isThreeTypeTie k` predicate for 3-type E2M1 codes on `k in 128..255`."""
    return (k <= 170 and k % 2 == 1) or (174 <= k <= 255 and k % 4 == 2)


@dataclass(frozen=True)
class E2M1MidpointAudit:
    total_significands: int
    power_of_two_code_errors: int
    inexact_three_type_count: int
    midpoint_tie_count: int
    tie_significands: list[int]
    max_rel_error: str
    max_rel_error_k: int
    six_bit_scale_violations: int
    exact_witness_w: str
    exact_witness_rn_w: str
    exact_witness_rn_w_minus_2m24: str
    exact_witness_flipped: bool
    fp32_double_round_w_minus_2m24_flipped: bool
    fp32_w_minus_2m23_flipped: bool
    fp32_w_minus_2m24_plus_2m40_flipped: bool
    fp32_all_42_ties_flip_at_minus_2m23: int
    theorem_refs: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FairCastBinadeAudit:
    on_grid_total_significands: int
    on_grid_strict_2m9_violations: int
    binade_edge_k: int
    binade_edge_w: str
    binade_edge_ulp: str
    binade_edge_half_ulp: str
    binade_edge_lower_half_width: str
    binade_edge_probe_delta: str
    binade_edge_rn_perturbed: str
    binade_edge_half_ulp_fails_downward: bool
    theorem_refs: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TPShardingInvarianceAudit:
    matrix_shape: tuple[int, int]
    tp_degrees: list[int]
    keyed_col_shard_mismatches: int
    keyed_row_shard_mismatches: int
    keyed_row_compaction_mismatches: int
    keyed_total_mismatches: int
    naive_col_shard_mismatches: int
    naive_row_shard_mismatches: int
    naive_row_compaction_mismatches: int
    naive_total_mismatches: int
    nonfinite_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BF16GradedLOOAudit:
    binary_curl_exact: str
    binary_exact_holds: bool
    fin3_simplex_curl_exact: str
    fin3_softmax3_pullback_curl_exact: str
    fin4_omega_exact: list[str]
    fin4_domega_exact: list[str]
    fin4_frobenius_exact: str
    fin4_frobenius_float: float
    bf16_rtn_is_level2: bool
    sr_exact_expectation_max_bias: str
    sr_fp32_floor_curl_float: float
    sr_curl_reduction_factor: float
    sr_keyed_tp_compaction_mismatches: int
    sr_restores_zero_curl: bool
    theorem_refs: list[str]
    sr_naive_local_tp_mismatches: int = 0
    sr_tp_degrees_tested: list[int] = field(default_factory=lambda: [1, 2, 4, 8])

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class QuantVoronoiReport:
    e2m1_midpoints: E2M1MidpointAudit
    fair_cast_binade: FairCastBinadeAudit
    bf16_graded_loo: BF16GradedLOOAudit
    blocking: bool
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "e2m1_midpoints": self.e2m1_midpoints.to_dict(),
            "fair_cast_binade": self.fair_cast_binade.to_dict(),
            "bf16_graded_loo": self.bf16_graded_loo.to_dict(),
            "blocking": self.blocking,
            "summary": self.summary,
        }


def audit_e2m1_bf16_midpoints() -> E2M1MidpointAudit:
    """Verify Q1.1 & Q1.2: exact 42-tie E2M1 x BF16 midpoint classification and FP32 double-rounding."""
    pow2_codes = (Fraction(1, 2), Fraction(1), Fraction(2), Fraction(4))
    three_codes = (Fraction(3, 2), Fraction(3), Fraction(6))

    pow2_errors = 0
    inexact_count = 0
    ties: list[int] = []
    max_rel_err = Fraction(0)
    max_rel_k = -1
    six_bit_violations = 0
    fp32_flips_2m23 = 0

    for k in range(128, 256):
        s = Fraction(k, 128)  # e = 0 scale in [1, 2)
        for c in pow2_codes:
            if rn_bf16_exact(s * c) != s * c:
                pow2_errors += 1

        # 3-type code c = 3/2 (representative; all 3 * 2^t scale identically)
        w = s * three_codes[0]
        f = rn_bf16_exact(w)
        # Verify exact Lean threeTypeResidual formula
        expected_f = Fraction(3 * k + three_type_residual(k), 256)
        if f != expected_f:
            raise AssertionError(f"Mismatch vs Lean threeTypeResidual at k={k}: {f} != {expected_f}")

        if f != w:
            inexact_count += 1
            rel = abs(f - w) / w
            if rel > max_rel_err:
                max_rel_err = rel
                max_rel_k = k

        # Exact midpoint tie check: |f - w| == U / 2
        u_w = bf16_ulp_exact(w)
        is_tie = abs(f - w) == u_w / 2
        if is_tie != is_three_type_tie(k):
            raise AssertionError(f"Mismatch vs Lean isThreeTypeTie at k={k}")
        if is_tie:
            ties.append(k)
            # Check real IEEE float32 tie-flip direction away from rounded even neighbor
            direction = -1.0 if f > w else 1.0
            ulp32_step = math.ldexp(1.0, _floor_log2_pos_fraction(w) - 23)
            w_f = float(w)
            if rn_bf16_via_fp32(w_f + direction * ulp32_step) != rn_bf16_via_fp32(w_f):
                fp32_flips_2m23 += 1

        if k % 4 == 0:
            for c3 in three_codes:
                if rn_bf16_exact(s * c3) != s * c3:
                    six_bit_violations += 1

    # Explicit witness w = 387/256 (k = 129, c = 3/2, e = 0)
    w_wit = Fraction(387, 256)
    d_2m24 = Fraction(-1, 1 << 24)
    rn_w = rn_bf16_exact(w_wit)
    rn_w_pert = rn_bf16_exact(w_wit + d_2m24)
    exact_flipped = (rn_w == Fraction(388, 256)) and (rn_w_pert == Fraction(386, 256))

    # Real IEEE-754 float32 double-rounding distinction (F2):
    # 387/256 has even FP32 LSB, so 387/256 - 2^-24 double-rounds back to 387/256 in float32!
    wf = float(w_wit)
    rn_f32_base = rn_bf16_via_fp32(wf)
    rn_f32_2m24 = rn_bf16_via_fp32(wf - 2.0**-24)
    rn_f32_2m23 = rn_bf16_via_fp32(wf - 2.0**-23)
    rn_f32_2m24_eps = rn_bf16_via_fp32(wf - (2.0**-24 + 2.0**-40))

    return E2M1MidpointAudit(
        total_significands=128,
        power_of_two_code_errors=pow2_errors,
        inexact_three_type_count=inexact_count,
        midpoint_tie_count=len(ties),
        tie_significands=ties,
        max_rel_error=f"{max_rel_err.numerator}/{max_rel_err.denominator}",
        max_rel_error_k=max_rel_k,
        six_bit_scale_violations=six_bit_violations,
        exact_witness_w="387/256",
        exact_witness_rn_w=f"{rn_w.numerator}/{rn_w.denominator}",
        exact_witness_rn_w_minus_2m24=f"{rn_w_pert.numerator}/{rn_w_pert.denominator}",
        exact_witness_flipped=exact_flipped,
        fp32_double_round_w_minus_2m24_flipped=(rn_f32_2m24 != rn_f32_base),
        fp32_w_minus_2m23_flipped=(rn_f32_2m23 != rn_f32_base),
        fp32_w_minus_2m24_plus_2m40_flipped=(rn_f32_2m24_eps != rn_f32_base),
        fp32_all_42_ties_flip_at_minus_2m23=fp32_flips_2m23,
        theorem_refs=[
            "Q1_BlockScaleRoundingClassification",
            "Q1_VoronoiMidpointTieFlip",
            "THM-C2 (C2-K4)",
        ],
    )


def audit_fair_cast_binade_edge() -> FairCastBinadeAudit:
    """Verify Fair Cast (arXiv:2610.41073 §3): on-grid `< 2^-9 |w|` holds, while `|Δ| < U/2` fails at k=128."""
    violations_2m9 = 0
    for k in range(128, 256):
        w = Fraction(k, 128)  # on-grid BF16 in [1, 2)
        # Largest strict perturbation < 2^-9 |w|: test (1 - 2^-20) * 2^-9 * w on both sides
        eps = w * Fraction(1, 1 << 9) * Fraction((1 << 20) - 1, 1 << 20)
        if rn_bf16_exact(w + eps) != w or rn_bf16_exact(w - eps) != w:
            violations_2m9 += 1

    # Power-of-2 binade lower edge k = 128 (w = 1.0, U = 2^-7, U/2 = 2^-8, h_- = U/4 = 2^-9)
    w_edge = Fraction(1, 1)
    u_edge = bf16_ulp_exact(w_edge)  # 1/128 = 2^-7
    half_ulp = u_edge / 2  # 1/256 = 2^-8
    h_minus = u_edge / 4  # 1/512 = 2^-9
    # Probe delta = -3/1024 = -3 * 2^-10 satisfies h_- < |delta| < U/2
    delta_probe = Fraction(-3, 1024)
    assert h_minus < abs(delta_probe) < half_ulp
    rn_pert = rn_bf16_exact(w_edge + delta_probe)

    return FairCastBinadeAudit(
        on_grid_total_significands=128,
        on_grid_strict_2m9_violations=violations_2m9,
        binade_edge_k=128,
        binade_edge_w=str(w_edge),
        binade_edge_ulp=f"{u_edge.numerator}/{u_edge.denominator}",
        binade_edge_half_ulp=f"{half_ulp.numerator}/{half_ulp.denominator}",
        binade_edge_lower_half_width=f"{h_minus.numerator}/{h_minus.denominator}",
        binade_edge_probe_delta=f"{delta_probe.numerator}/{delta_probe.denominator}",
        binade_edge_rn_perturbed=f"{rn_pert.numerator}/{rn_pert.denominator}",
        binade_edge_half_ulp_fails_downward=(rn_pert != w_edge),
        theorem_refs=[
            "Q1_VoronoiMidpointTieFlip (Clause 1)",
            "Fair Cast arXiv:2610.41073 §3 (k=128 binade lower-edge h_- = U/4)",
        ],
    )


def verify_tp_sharding_invariance(
    *,
    n_rows: int = 16,
    n_cols: int = 32,
    tp_degrees: tuple[int, ...] = (1, 2, 4, 8),
    seed: int = 42,
    depth: int = 5,
    stream: int = 2,
) -> TPShardingInvarianceAudit:
    """Genuine 2D matrix TP sharding & row-compaction invariance audit for THM-H10 keyed SR.

    Constructs a 2D FP32 weight/gradient matrix of shape `(n_rows, n_cols)` with non-BF16 entries
    across multiple binades, rounds it unsharded (`TP=1`), and then partitions it into sliced
    submatrices across `TP in tp_degrees` (both column-parallel and row-parallel sharding) plus
    a permuted/compacted row subset:
      - Persistent-coordinate THM-H10 keyed SR reconstructs `(global_row, global_col)` inside each
        shard from `(shard_rank, shard_size, local_idx)` and achieves `0` bit diffs across all TP.
      - A naive shard-local PRNG counter using `(local_row, local_col)` without persistent global
        coordinates is run on the exact same submatrices and exhibits `> 0` bit mismatches.
    """
    for tp in tp_degrees:
        if tp < 1 or n_rows % tp != 0 or n_cols % tp != 0:
            raise ValueError(f"Matrix shape ({n_rows}, {n_cols}) must be divisible by tp={tp}")

    # Deterministic 2D FP32 weight/gradient matrix with non-dyadic values (nonzero 16-bit dropped bits)
    matrix: list[list[float]] = [
        [
            fp32_round((((r * 19 + c * 7 + 1) / 3.0) / 11.0) * (1.0 if (r + c) % 2 == 0 else -1.0))
            for c in range(n_cols)
        ]
        for r in range(n_rows)
    ]

    # Unsharded TP=1 reference rounding
    ref_u16: list[list[int]] = []
    nonfinite = 0
    for r in range(n_rows):
        row_bits: list[int] = []
        for c in range(n_cols):
            val = matrix[r][c]
            row_bits.append(keyed_sr_u16_bits(val, (seed, r, depth, c, stream)))
            if not math.isfinite(keyed_sr_fp32_to_bf16(val, (seed, r, depth, c, stream))):
                nonfinite += 1
        ref_u16.append(row_bits)

    def _round_col_shard(
        submatrix: list[list[float]],
        shard_rank: int,
        shard_cols: int,
        *,
        use_global_coords: bool,
    ) -> list[list[int]]:
        out_shard: list[list[int]] = []
        for r_idx, row_vals in enumerate(submatrix):
            out_row: list[int] = []
            for local_c, val in enumerate(row_vals):
                col_coord = shard_rank * shard_cols + local_c if use_global_coords else local_c
                out_row.append(keyed_sr_u16_bits(val, (seed, r_idx, depth, col_coord, stream)))
            out_shard.append(out_row)
        return out_shard

    def _round_row_shard(
        submatrix: list[list[float]],
        shard_rank: int,
        shard_rows: int,
        *,
        use_global_coords: bool,
    ) -> list[list[int]]:
        out_shard: list[list[int]] = []
        for local_r, row_vals in enumerate(submatrix):
            row_coord = shard_rank * shard_rows + local_r if use_global_coords else local_r
            out_row = [
                keyed_sr_u16_bits(val, (seed, row_coord, depth, c_idx, stream))
                for c_idx, val in enumerate(row_vals)
            ]
            out_shard.append(out_row)
        return out_shard

    keyed_col_mm = 0
    naive_col_mm = 0
    keyed_row_mm = 0
    naive_row_mm = 0

    for tp in tp_degrees:
        # Column-parallel sharding: slice columns across `tp` shards, round independently, reassemble
        shard_cols = n_cols // tp
        keyed_col_shards = []
        naive_col_shards = []
        for rank in range(tp):
            c0 = rank * shard_cols
            c1 = c0 + shard_cols
            sub_col = [row[c0:c1] for row in matrix]
            keyed_col_shards.append(_round_col_shard(sub_col, rank, shard_cols, use_global_coords=True))
            naive_col_shards.append(_round_col_shard(sub_col, rank, shard_cols, use_global_coords=False))

        for r in range(n_rows):
            gathered_keyed_row = [bit for sh in keyed_col_shards for bit in sh[r]]
            gathered_naive_row = [bit for sh in naive_col_shards for bit in sh[r]]
            for c in range(n_cols):
                if gathered_keyed_row[c] != ref_u16[r][c]:
                    keyed_col_mm += 1
                if gathered_naive_row[c] != ref_u16[r][c]:
                    naive_col_mm += 1

        # Row-parallel sharding: slice rows across `tp` shards, round independently, reassemble
        shard_rows = n_rows // tp
        keyed_row_shards = []
        naive_row_shards = []
        for rank in range(tp):
            r0 = rank * shard_rows
            r1 = r0 + shard_rows
            sub_row = matrix[r0:r1]
            keyed_row_shards.append(_round_row_shard(sub_row, rank, shard_rows, use_global_coords=True))
            naive_row_shards.append(_round_row_shard(sub_row, rank, shard_rows, use_global_coords=False))

        gathered_keyed_rows = [row for sh in keyed_row_shards for row in sh]
        gathered_naive_rows = [row for sh in naive_row_shards for row in sh]
        for r in range(n_rows):
            for c in range(n_cols):
                if gathered_keyed_rows[r][c] != ref_u16[r][c]:
                    keyed_row_mm += 1
                if gathered_naive_rows[r][c] != ref_u16[r][c]:
                    naive_row_mm += 1

    # Row permutation & compaction (e.g. MoE dropped/routed rows)
    active_rows = [rid for rid in (13, 2, 15, 0, 7, 11) if rid < n_rows]
    compacted = [matrix[rid] for rid in active_rows]
    keyed_comp_mm = 0
    naive_comp_mm = 0
    for compact_idx, (orig_row_id, row_vals) in enumerate(zip(active_rows, compacted)):
        for c, val in enumerate(row_vals):
            b_keyed = keyed_sr_u16_bits(val, (seed, orig_row_id, depth, c, stream))
            b_naive = keyed_sr_u16_bits(val, (seed, compact_idx, depth, c, stream))
            if b_keyed != ref_u16[orig_row_id][c]:
                keyed_comp_mm += 1
            if b_naive != ref_u16[orig_row_id][c]:
                naive_comp_mm += 1

    return TPShardingInvarianceAudit(
        matrix_shape=(n_rows, n_cols),
        tp_degrees=list(tp_degrees),
        keyed_col_shard_mismatches=keyed_col_mm,
        keyed_row_shard_mismatches=keyed_row_mm,
        keyed_row_compaction_mismatches=keyed_comp_mm,
        keyed_total_mismatches=keyed_col_mm + keyed_row_mm + keyed_comp_mm + nonfinite,
        naive_col_shard_mismatches=naive_col_mm,
        naive_row_shard_mismatches=naive_row_mm,
        naive_row_compaction_mismatches=naive_comp_mm,
        naive_total_mismatches=naive_col_mm + naive_row_mm + naive_comp_mm,
        nonfinite_count=nonfinite,
    )


def audit_bf16_rtn_graded_loo() -> BF16GradedLOOAudit:
    """Exact rational verification of W4.1a/b/c BF16-RTN curl & Frobenius vs THM-H10 keyed SR."""
    # 1. W4.1a: Binary R = (0, 1), G = 4 -> exact curl == 0 (1D simplex, check pair-symmetry / constant Q)
    # Also check R = (0, 1, 1), G = 4 on Δ_2° (binary values embedded in Fin 3) -> exact curl == 0!
    r_bin3 = (Fraction(0), Fraction(1), Fraction(1))
    d3 = ((1, 0), (0, 1), (-1, -1))
    bin_curl = Fraction(0)
    for j, k, l in itertools.product(range(3), repeat=3):
        mean = (r_bin3[j] + r_bin3[k] + r_bin3[l]) / 3
        q0 = rn_bf16_exact(r_bin3[0] - mean)
        q1 = rn_bf16_exact(r_bin3[1] - mean)
        q2 = rn_bf16_exact(r_bin3[2] - mean)
        d0 = d3[j][0] + d3[k][0] + d3[l][0]
        d1 = d3[j][1] + d3[k][1] + d3[l][1]
        bin_curl += ((q1 - q2) * d0 - (q0 - q2) * d1) * Fraction(1, 9)

    # 2. W4.1b: Fin 3, R = (0, 1, 3), G = 4 at uniform p = (1/3, 1/3, 1/3)
    r3 = (Fraction(0), Fraction(1), Fraction(3))
    curl3 = Fraction(0)
    curl3_fp32 = 0.0
    for j, k, l in itertools.product(range(3), repeat=3):
        mean = (r3[j] + r3[k] + r3[l]) / 3
        q0 = rn_bf16_exact(r3[0] - mean)
        q1 = rn_bf16_exact(r3[1] - mean)
        q2 = rn_bf16_exact(r3[2] - mean)
        d0 = d3[j][0] + d3[k][0] + d3[l][0]
        d1 = d3[j][1] + d3[k][1] + d3[l][1]
        curl3 += ((q1 - q2) * d0 - (q0 - q2) * d1) * Fraction(1, 9)

        # Compare against exact FP32->BF16 16-bit SR expectation (= exact fp32(a))
        mean_f = (float(r3[j]) + float(r3[k]) + float(r3[l])) / 3.0
        s0 = float(exact_sr_bf16_expectation(fp32_round(float(r3[0]) - mean_f)))
        s1 = float(exact_sr_bf16_expectation(fp32_round(float(r3[1]) - mean_f)))
        s2 = float(exact_sr_bf16_expectation(fp32_round(float(r3[2]) - mean_f)))
        curl3_fp32 += ((s1 - s2) * d0 - (s0 - s2) * d1) / 9.0

    # softmax3(0, 0) Jacobian det = (2/9)^2 - (-1/9)^2 = 1/27
    pullback_curl3 = curl3 * Fraction(1, 27)

    # 3. W4.1c: Fin 4, R = (0, 1, 3, 7), G = 4 at uniform p = (1/4, 1/4, 1/4, 1/4)
    r4 = (Fraction(0), Fraction(1), Fraction(3), Fraction(7))
    d4 = ((1, 0, 0), (0, 1, 0), (0, 0, 1), (-1, -1, -1))
    omega4 = [Fraction(0), Fraction(0), Fraction(0)]
    c12 = Fraction(0)  # d_1 w_2 - d_2 w_1
    c20 = Fraction(0)  # d_2 w_0 - d_0 w_2
    c01 = Fraction(0)  # d_0 w_1 - d_1 w_0
    max_sr_bias = Fraction(0)

    for j, k, l in itertools.product(range(4), repeat=3):
        mean = (r4[j] + r4[k] + r4[l]) / 3
        qs = [rn_bf16_exact(r4[a] - mean) for a in range(4)]
        for a in range(3):
            omega4[a] += (qs[a] - qs[3]) * Fraction(1, 64)
        dj = [d4[j][b] + d4[k][b] + d4[l][b] for b in range(3)]
        c12 += ((qs[2] - qs[3]) * dj[1] - (qs[1] - qs[3]) * dj[2]) * Fraction(1, 16)
        c20 += ((qs[0] - qs[3]) * dj[2] - (qs[2] - qs[3]) * dj[0]) * Fraction(1, 16)
        c01 += ((qs[1] - qs[3]) * dj[0] - (qs[0] - qs[3]) * dj[1]) * Fraction(1, 16)

        # Check THM-H10 exact SR zero bias on every realized FP32 advantage
        for a in range(4):
            adv_f32 = fp32_round(float(r4[a] - mean))
            bias = abs(exact_sr_bf16_expectation(adv_f32) - Fraction(adv_f32))
            if bias > max_sr_bias:
                max_sr_bias = bias

    frob4 = omega4[0] * c12 + omega4[1] * c20 + omega4[2] * c01

    # 4. Genuine 2D matrix THM-H10 keyed SR TP-resharding (TP=1,2,4,8 col & row) & row-compaction audit
    tp_audit = verify_tp_sharding_invariance(n_rows=16, n_cols=32, tp_degrees=(1, 2, 4, 8))
    mismatches = tp_audit.keyed_total_mismatches
    naive_mismatches = tp_audit.naive_total_mismatches

    reduction = abs(float(curl3)) / abs(curl3_fp32) if curl3_fp32 != 0.0 else math.inf

    return BF16GradedLOOAudit(
        binary_curl_exact=str(bin_curl),
        binary_exact_holds=(bin_curl == 0),
        fin3_simplex_curl_exact=f"{curl3.numerator}/{curl3.denominator}",
        fin3_softmax3_pullback_curl_exact=f"{pullback_curl3.numerator}/{pullback_curl3.denominator}",
        fin4_omega_exact=[f"{w.numerator}/{w.denominator}" for w in omega4],
        fin4_domega_exact=[
            f"{c12.numerator}/{c12.denominator}",
            f"{c20.numerator}/{c20.denominator}",
            f"{c01.numerator}/{c01.denominator}",
        ],
        fin4_frobenius_exact=f"{frob4.numerator}/{frob4.denominator}",
        fin4_frobenius_float=float(frob4),
        bf16_rtn_is_level2=(frob4 != 0),
        sr_exact_expectation_max_bias=str(max_sr_bias),
        sr_fp32_floor_curl_float=curl3_fp32,
        sr_curl_reduction_factor=reduction,
        sr_keyed_tp_compaction_mismatches=mismatches,
        sr_restores_zero_curl=(max_sr_bias == 0 and mismatches == 0 and naive_mismatches > 0),
        theorem_refs=[
            "W4_1a_GeneralBinaryLOOQuantExact",
            "W4_1b_BF16RTNGradedCurlObstruction",
            "W4_1c_BF16RTNFrobeniusNonIntegrable",
            "W4_1d_THM_H10_SRUnbiased",
            "W4_1d_KeyedSRZeroCurl",
        ],
        sr_naive_local_tp_mismatches=naive_mismatches,
        sr_tp_degrees_tested=tp_audit.tp_degrees,
    )


def run_quant_voronoi_audit(
    dtype: str = "bf16_rtn",
    reward_regime: str = "graded",
    quant_format: str | None = None,
) -> QuantVoronoiReport:
    """Run the complete quantization Voronoi & BF16-RTN curl pre-flight audit."""
    e2m1 = audit_e2m1_bf16_midpoints()
    fair_cast = audit_fair_cast_binade_edge()
    bf16_loo = audit_bf16_rtn_graded_loo()

    dt = dtype.lower()
    rr = reward_regime.lower()
    qf = (quant_format or "").lower()

    blocking = False
    reasons: list[str] = []

    if dt in ("bf16", "bf16_rtn") and rr == "graded":
        blocking = True
        reasons.append(
            f"BF16-RTN graded LOO injects exact simplex curl +{bf16_loo.fin3_simplex_curl_exact} "
            f"and Level-2 Frobenius +{bf16_loo.fin4_frobenius_exact} [W4_1b/W4_1c]"
        )
    if dt == "fp4_e2m1" or qf == "fp4_e2m1":
        blocking = True
        reasons.append(
            f"Off-grid FP4 E2M1 x BF16 scales hit {e2m1.midpoint_tie_count}/128 Voronoi midpoint "
            f"tie-flips (max rel err {e2m1.max_rel_error} at k={e2m1.max_rel_error_k}) [Q1_VoronoiMidpointTieFlip]"
        )

    if not reasons:
        summary = (
            f"Quantization audit PASS for dtype={dtype}, reward_regime={reward_regime} "
            f"(THM-H10 keyed SR bias={bf16_loo.sr_exact_expectation_max_bias}, "
            f"TP mismatches={bf16_loo.sr_keyed_tp_compaction_mismatches})."
        )
    else:
        summary = "; ".join(reasons)

    return QuantVoronoiReport(
        e2m1_midpoints=e2m1,
        fair_cast_binade=fair_cast,
        bf16_graded_loo=bf16_loo,
        blocking=blocking,
        summary=summary,
    )
