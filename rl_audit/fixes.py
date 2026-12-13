"""Certified zero-overhead, zero-dependency reference fixes for RLVR & low-precision pipelines.

All implementations use Python standard library only (`fractions`, `math`, `struct`) and match
the machine-checked Lean 4.36 theorems in `HaloUnified`:
  - `exclusive_loo_advantages`: THM-E9 Cor 6 / THM-E1 FP Thm 1.1 (exclusive prefix/suffix LOO)
  - `thm_e9_length_advantages`: THM-E9 Theorem LP (exact zero-curl dual-channel length penalty)
  - `keyed_sr_fp32_to_bf16`:    THM-H10 `splitmix1` counter-based 16-bit unbiased SR (W4.1d)
  - `thm_e13_budget_gate`:      THM-E13 energy-bounded ascent-preserving perturbation gate
"""

from __future__ import annotations

from fractions import Fraction
import math
import struct
from typing import Any, Sequence, overload

__all__ = [
    "exclusive_loo_advantages",
    "thm_e9_length_advantages",
    "keyed_sr_fp32_to_bf16",
    "keyed_sr_u16_bits",
    "exact_sr_bf16_expectation",
    "thm_e13_budget_gate",
    "splitmix1_noise_16",
]

# THM-H10 splitmix1 constants (matching Lean `HaloUnified.Wave4.QuantCurl.W4_1d_THM_H10_SRUnbiased`)
_MASK64 = 0xFFFFFFFFFFFFFFFF
_GOLDEN = 0x9E3779B97F4A7C15
_FMIX_C1 = 0xBF58476D1CE4E5B9
_FMIX_C2 = 0x94D049BB133111EB

# Injective key limits for splitmix1 at kbits=16 (4 lanes per 64-bit word):
# row < 2^32, depth < 2^13, stream < 8, col < 2^16 * 4 = 2^18
SPLITMIX1_LIMITS = (1 << 32, 1 << 13, 8, (1 << 16) * 4)


def _use_exact(values: Sequence[Any]) -> bool:
    return any(isinstance(v, Fraction) for v in values)


def _exclusive_loo_means(values: Sequence[float | int | Fraction]) -> list[Any]:
    """Compute exclusive leave-one-out means via prefix/suffix sums (never reads own element).

    In IEEE-754 floating-point arithmetic, naive `(total - x_i) / (n - 1)` leaks `x_i` through
    rounding/catastrophic cancellation. Exclusive prefix/suffix sums ensure baseline `b_i` is
    strictly independent of `x_i` (THM-E1 FP Thm 1.1, THM-E9 Cor 6).
    """
    n = len(values)
    exact = _use_exact(values)
    zero: Any = Fraction(0) if exact else 0.0
    if n <= 1:
        return [zero] * n

    xs: list[Any] = [v if isinstance(v, Fraction) else (Fraction(v) if exact else float(v)) for v in values]

    pref: list[Any] = [zero] * n
    for i in range(1, n):
        pref[i] = pref[i - 1] + xs[i - 1]

    suff: list[Any] = [zero] * n
    for i in range(n - 2, -1, -1):
        suff[i] = suff[i + 1] + xs[i + 1]

    denom: Any = Fraction(n - 1) if exact else float(n - 1)
    return [(pref[i] + suff[i]) / denom for i in range(n)]


@overload
def exclusive_loo_advantages(rewards: Sequence[Fraction]) -> list[Fraction]: ...


@overload
def exclusive_loo_advantages(rewards: Sequence[float | int]) -> list[float]: ...


def exclusive_loo_advantages(rewards: Sequence[float | int | Fraction]) -> list[Any]:
    """Certified exclusive prefix/suffix Leave-One-Out (LOO) advantages (THM-E9 Cor 6).

    Properties:
      - Zero catastrophic cancellation (`b_i` never depends on `rewards[i]`).
      - Exact zero-sum (`sum(adv) == 0` identically in exact arithmetic; `O(eps)` in FP64).
      - Level-0 exact (`dω == 0`, `ω ∧ dω == 0`) on all binary and graded reward regimes.
      - No std division (`normalize_std=False`), avoiding the W4.2a GRPO contact-form cliff.
    """
    n = len(rewards)
    exact = _use_exact(rewards)
    if n <= 1:
        return [Fraction(0) if exact else 0.0] * n

    xs: list[Any] = [r if isinstance(r, Fraction) else (Fraction(r) if exact else float(r)) for r in rewards]
    means = _exclusive_loo_means(xs)
    return [xs[i] - means[i] for i in range(n)]


def thm_e9_length_advantages(
    rewards: Sequence[float | int | Fraction],
    lengths: Sequence[float | int | Fraction],
    beta: float | Fraction,
    l0: float | Fraction = 0.0,
    l1: float | Fraction = 1.0,
) -> list[Any]:
    """Certified THM-E9 Theorem LP dual-channel exact zero-curl length-penalized advantages.

    Computes for each sample `g` in a group of size `G`:
        A_g = (1 - beta * l1 * Lb_{-g}) * (R_g - p_{-g})
              - beta * (l0 + l1 * p_{-g}) * (L_g - Lb_{-g})
    where `p_{-g}` and `Lb_{-g}` are exclusive prefix/suffix LOO means of `rewards` and `lengths`.

    Theorem (THM-E9 Theorem LP, Lean `E9_TheoremLP`):
        E[(1/G) sum_g A_g * grad log pi(tau_g)] = grad U(theta)
    with exact C^2 scalar potential
        U(theta) = J(theta) - beta * (l0 + l1 * J(theta)) * E[L],
    achieving exact zero curl (`dω == 0`) on single-prompt AND multi-prompt (`B >= 2`) shared-weight
    batches with zero extra rollouts.
    """
    n = len(rewards)
    if len(lengths) != n:
        raise ValueError(f"rewards length ({n}) must equal lengths length ({len(lengths)})")

    exact = (
        _use_exact(rewards)
        or _use_exact(lengths)
        or isinstance(beta, Fraction)
        or isinstance(l0, Fraction)
        or isinstance(l1, Fraction)
    )
    if n <= 1:
        return [Fraction(0) if exact else 0.0] * n

    conv = (lambda v: v if isinstance(v, Fraction) else Fraction(v)) if exact else float
    rs = [conv(r) for r in rewards]
    ls = [conv(lv) for lv in lengths]
    b_val = conv(beta)
    l0_val = conv(l0)
    l1_val = conv(l1)
    one: Any = Fraction(1) if exact else 1.0

    p_loo = _exclusive_loo_means(rs)
    l_loo = _exclusive_loo_means(ls)

    out: list[Any] = []
    for i in range(n):
        reward_channel = (one - b_val * l1_val * l_loo[i]) * (rs[i] - p_loo[i])
        length_channel = b_val * (l0_val + l1_val * p_loo[i]) * (ls[i] - l_loo[i])
        out.append(reward_channel - length_channel)
    return out


def _fmix64(z: int) -> int:
    """SplitMix64 / Stafford Mix13 bijective finalizer on uint64."""
    z &= _MASK64
    z = ((z ^ (z >> 30)) * _FMIX_C1) & _MASK64
    z = ((z ^ (z >> 27)) * _FMIX_C2) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


def _unpack_key_tuple(key_tuple: Sequence[int]) -> tuple[int, int, int, int, int]:
    """Normalize key_tuple to `(seed, row_id, depth, col, stream)` with injectivity checks."""
    if not isinstance(key_tuple, Sequence) or isinstance(key_tuple, (str, bytes)):
        raise TypeError("key_tuple must be a sequence of integers, e.g. (seed, row, depth, col, stream)")
    klen = len(key_tuple)
    if klen == 5:
        seed, row, depth, col, stream = (int(x) for x in key_tuple)
    elif klen == 4:
        seed, row, depth, col = (int(x) for x in key_tuple)
        stream = 0
    elif klen == 3:
        seed, row, col = (int(x) for x in key_tuple)
        depth, stream = 0, 0
    elif klen == 2:
        seed, row = (int(x) for x in key_tuple)
        depth, col, stream = 0, 0, 0
    elif klen == 1:
        seed = int(key_tuple[0])
        row = depth = col = stream = 0
    else:
        raise ValueError(
            f"key_tuple must have 1 to 5 integer elements (seed[, row[, depth[, col[, stream]]]]), got {klen}"
        )

    max_row, max_depth, max_stream, max_col = SPLITMIX1_LIMITS
    if not (0 <= row < max_row):
        raise ValueError(f"row={row} outside injective splitmix1 range [0, {max_row})")
    if not (0 <= depth < max_depth):
        raise ValueError(f"depth={depth} outside injective splitmix1 range [0, {max_depth})")
    if not (0 <= stream < max_stream):
        raise ValueError(f"stream={stream} outside injective splitmix1 range [0, {max_stream})")
    if not (0 <= col < max_col):
        raise ValueError(f"col={col} outside injective splitmix1 range [0, {max_col})")
    return seed & _MASK64, row, depth, col, stream


def splitmix1_noise_16(key_tuple: Sequence[int]) -> int:
    """THM-H10 `splitmix1` deterministic 16-bit counter-based noise in `[0, 65535]`.

    Implements the `splitmix1` (`kbits=16`) specification verified in Lean (`HaloUnified.Wave4.QuantCurl.W4_1d_THM_H10_SRUnbiased`):
      pack = (row << 32) | (((depth << 3) | stream) << 16) | (col // 4)
      word = fmix64(pack * GOLDEN + fmix64(seed * GOLDEN + GOLDEN))
      r16  = (word >> (16 * (col % 4))) & 0xFFFF

    Because the noise depends ONLY on the logical coordinate `(seed, row, depth, col, stream)`,
    it is bitwise invariant under tensor-parallel resharding, row permutation, and row compaction.
    """
    seed, row, depth, col, stream = _unpack_key_tuple(key_tuple)
    blk = col // 4
    lane = col % 4
    pack = ((row << 32) | (((depth << 3) | stream) << 16) | blk) & _MASK64
    seed_mix = _fmix64(((seed * _GOLDEN) + _GOLDEN) & _MASK64)
    word = _fmix64(((pack * _GOLDEN) + seed_mix) & _MASK64)
    return (word >> (16 * lane)) & 0xFFFF


def _fp32_to_u32(val: float) -> int:
    return struct.unpack(">I", struct.pack(">f", float(val)))[0]


def _u32_to_fp32(bits: int) -> float:
    return struct.unpack(">f", struct.pack(">I", bits & 0xFFFFFFFF))[0]


def _round_fp32_bits_with_r16(bits: int, r16: int) -> int:
    """Round IEEE-754 binary32 bits to BF16-in-FP32 bits using 16-bit uniform noise `r16`."""
    if (bits & 0x7F800000) == 0x7F800000:
        # Inf preserved, NaN canonicalized to quiet NaN in upper 16 bits
        is_nan = (bits & 0x007FFFFF) != 0
        return (bits & 0xFFFF0000) | (0x00400000 if is_nan else 0)
    return (bits + (r16 & 0xFFFF)) & 0xFFFF0000


def keyed_sr_u16_bits(val: float, key_tuple: Sequence[int]) -> int:
    """Return the exact 16-bit BF16 bit pattern produced by `keyed_sr_fp32_to_bf16`."""
    r16 = splitmix1_noise_16(key_tuple)
    out_u32 = _round_fp32_bits_with_r16(_fp32_to_u32(val), r16)
    return (out_u32 >> 16) & 0xFFFF


def keyed_sr_fp32_to_bf16(val: float, key_tuple: Sequence[int]) -> float:
    """THM-H10 counter-keyed 16-bit unbiased stochastic rounding from FP32 to BF16 (`W4.1d`).

    Args:
        val: Scalar float value (converted to IEEE-754 binary32).
        key_tuple: Logical coordinate `(seed, row_id, depth, col, stream)` (or prefix of length 1..5).

    Returns:
        Exact BF16 value represented as a Python `float` (exact binary32 with lower 16 bits zero).

    Guarantees (`W4_1d_THM_H10_SRUnbiased`, `W4_1d_KeyedSRZeroCurl`):
      - Exact zero bias over all 65,536 16-bit noise states for every non-overflowing FP32 input.
      - Bitwise deterministic and invariant under TP resharding, row compaction, and permutation.
      - Restores zero quantization curl on graded LOO policy gradients.
    """
    r16 = splitmix1_noise_16(key_tuple)
    out_u32 = _round_fp32_bits_with_r16(_fp32_to_u32(val), r16)
    return _u32_to_fp32(out_u32)


def exact_sr_bf16_expectation(val: float) -> Fraction:
    """Exact rational expectation `E_{r in 0..65535}[SR_16(fp32(val), r)]` for finite FP32 `val`.

    Computes the analytical two-point mixture `(1 - f/2^16) * lo + (f/2^16) * hi` where `f` is the
    dropped 16-bit fraction of `fp32(val)`. For every non-overflowing FP32 input this equals
    `Fraction(fp32(val))` identically (verifying THM-H10 Thm 1 with zero Monte Carlo variance).
    """
    bits = _fp32_to_u32(val)
    if (bits & 0x7F800000) == 0x7F800000:
        raise ValueError("exact_sr_bf16_expectation requires a finite FP32 value")
    dropped = bits & 0xFFFF
    lo_bits = bits & 0xFFFF0000
    hi_bits = (lo_bits + 0x00010000) & 0xFFFFFFFF
    lo_val = Fraction(_u32_to_fp32(lo_bits))
    if dropped == 0:
        return lo_val
    if (hi_bits & 0x7F800000) == 0x7F800000:
        raise OverflowError("FP32 magnitude above max finite BF16 overflows to Inf with positive probability")
    hi_val = Fraction(_u32_to_fp32(hi_bits))
    p_up = Fraction(dropped, 65536)
    return (1 - p_up) * lo_val + p_up * hi_val


def thm_e13_budget_gate(
    fresh_adv: Sequence[float],
    replay_or_mask_delta: Sequence[float],
    rho: float = 0.1,
    *,
    return_info: bool = False,
) -> list[float] | tuple[list[float], dict[str, float | bool]]:
    """THM-E13 energy-bounded ascent-preserving perturbation gate.

    Constrains any proposed perturbation `delta` (from stale replay injection or Clip-Cov token
    detachment) relative to the fresh ungated estimator `fresh_adv` so that:
        ||U_gate - fresh_adv||_2 <= rho * ||fresh_adv||_2

    Properties (THM-E13 P1–P3):
      - Pathwise angle bound: `angle(U_gate, fresh_adv) <= arcsin(rho)` (`5.74 deg` at `rho = 0.1`),
        guaranteeing `cos(U_gate, fresh_adv) >= sqrt(1 - rho^2)` (`>= 0.99499` at `rho = 0.1`)
        and strictly positive inner product `<U_gate, fresh_adv> >= (1 - rho) ||fresh_adv||^2 > 0`
        for every `0 <= rho < 1`.
      - Expected ascent lower bound:
        `<E[U_gate], grad J> >= ||grad J|| * (||grad J|| - rho * E[||fresh_adv|| 1{fires}])`.
      - Bit-identical pass-through when `rho <= 0`, `||fresh_adv|| == 0`, or non-finite inputs.
    """
    if len(fresh_adv) != len(replay_or_mask_delta):
        raise ValueError(
            f"fresh_adv length ({len(fresh_adv)}) must equal replay_or_mask_delta length ({len(replay_or_mask_delta)})"
        )

    fresh = [float(x) for x in fresh_adv]
    delta = [float(d) for d in replay_or_mask_delta]

    g_norm_sq = sum(x * x for x in fresh)
    g_norm = math.sqrt(g_norm_sq) if math.isfinite(g_norm_sq) else math.nan
    d_norm_sq = sum(d * d for d in delta)
    d_norm = math.sqrt(d_norm_sq) if math.isfinite(d_norm_sq) else math.nan

    if (
        not math.isfinite(rho)
        or rho <= 0.0
        or not math.isfinite(g_norm)
        or g_norm <= 0.0
        or not math.isfinite(d_norm)
    ):
        info: dict[str, float | bool] = {
            "budget": 0.0,
            "delta_norm": d_norm if math.isfinite(d_norm) else 0.0,
            "used": 0.0,
            "scale": 0.0,
            "clipped": False,
            "cos_vs_fresh": 1.0 if g_norm > 0.0 and math.isfinite(g_norm) else 0.0,
        }
        return (fresh, info) if return_info else fresh

    budget = rho * g_norm
    if d_norm <= budget:
        scale = 1.0
        clipped = False
        gated = [a + d for a, d in zip(fresh, delta)]
    else:
        scale = budget / d_norm
        clipped = True
        gated = [a + scale * d for a, d in zip(fresh, delta)]

    used = scale * d_norm
    gated_norm = math.sqrt(sum(u * u for u in gated))
    dot = sum(a * u for a, u in zip(fresh, gated))
    cos_val = dot / (g_norm * gated_norm) if gated_norm > 0.0 else 0.0

    info = {
        "budget": budget,
        "delta_norm": d_norm,
        "used": used,
        "scale": scale,
        "clipped": clipped,
        "cos_vs_fresh": cos_val,
    }
    return (gated, info) if return_info else gated
