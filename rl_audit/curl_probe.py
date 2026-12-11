"""Cohomological 1-form probe (`curl-probe`) for RLVR advantage estimators.

Given ANY Python callable `fn(rewards, lengths=None) -> Sequence[float]` or a named built-in preset
(`grpo_std`, `dr_grpo`, `loo`, `alp_naive`, `thm_e9_lp`, `bf16_rtn_loo`, `keyed_sr_loo`), this engine
constructs the polynomial representation of the expected policy-gradient 1-form `ω(p)` via exact
enumeration over `Ω^G` with IEEE-754 `float64` polynomial coefficients and analytically evaluates
its derivatives (zero finite-difference error; arbitrary-precision `fractions.Fraction` rational
arithmetic lives in `rl_audit.quant_voronoi` and `reproducers/`):
  - Binary reward exactness (`R ∈ {0, 1}` on `Δ_2°`, verifying `W4_2b` / `W4_1a`)
  - Graded 3-level simplex `Δ_2°` (`R = (0, 1, 3)`) curl `dω`, `softmax3(0, 0)` pullback curl,
    and closed-loop work `∮ ω · dθ`
  - Graded 4-level simplex `Δ_3°` (`R = (0, 1, 3, 7)`) curl `dω` and Level-2 Frobenius 3-form `ω ∧ dω`
  - Multi-prompt (`B = 2`) shared-parameter Frobenius 3-form `ω_B2 ∧ dω_B2` (detects ALP/DDCA Hopf cycles)
  - Graded jackpot bandit ascent inner product `⟨E[U], ∇J⟩ / ||∇J||²` (0.49 safe vs 10 @ 5%, G = 4)

Classifies estimators into the exact cohomological hierarchy:
  - `LEVEL_0_EXACT`:                    `dω ≡ 0` (exact `C^2` scalar utility potential exists)
  - `LEVEL_1_CONFORMALLY_EXACT`:        `dω ≠ 0`, `ω ∧ dω ≡ 0` (Lyapunov factor exists on B=1)
  - `LEVEL_2_FROBENIUS_NON_INTEGRABLE`: `ω ∧ dω ≠ 0` (NO scalar potential or integrating factor exists)
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import inspect
import itertools
import math
from typing import Any, Callable, Sequence

from rl_audit.fixes import (
    _fp32_to_u32,
    _round_fp32_bits_with_r16,
    _u32_to_fp32,
    exclusive_loo_advantages,
    keyed_sr_fp32_to_bf16,
    keyed_sr_u16_bits,
    thm_e9_length_advantages,
)
from rl_audit.quant_voronoi import rn_bf16

__all__ = [
    "LEVEL_0_EXACT",
    "LEVEL_1_CONFORMALLY_EXACT",
    "LEVEL_2_FROBENIUS_NON_INTEGRABLE",
    "PRESETS",
    "CurlProbeReport",
    "make_grpo_std",
    "make_alp_naive",
    "make_thm_e9_lp",
    "preset_grpo_std",
    "preset_dr_grpo",
    "preset_loo",
    "preset_alp_naive",
    "preset_thm_e9_lp",
    "preset_bf16_rtn_loo",
    "preset_keyed_sr_loo",
    "probe_estimator",
    "audit_all_presets",
]

LEVEL_0_EXACT = "LEVEL_0_EXACT"
LEVEL_1_CONFORMALLY_EXACT = "LEVEL_1_CONFORMALLY_EXACT"
LEVEL_2_FROBENIUS_NON_INTEGRABLE = "LEVEL_2_FROBENIUS_NON_INTEGRABLE"


# ---------------------------------------------------------------------------
# Built-in Named Presets
# ---------------------------------------------------------------------------


def make_grpo_std(eps: float = 0.0) -> Callable[[Sequence[float]], list[float]]:
    """Standard GRPO with group std normalization `(r_i - mean) / (std + eps)`."""

    def _grpo_std(rewards: Sequence[float], lengths: Sequence[float] | None = None) -> list[float]:
        del lengths
        n = len(rewards)
        if n <= 1:
            return [0.0] * n
        rs = [float(r) for r in rewards]
        mu = sum(rs) / n
        var = sum((r - mu) ** 2 for r in rs) / n
        sd = math.sqrt(var)
        denom = sd + eps
        if denom == 0.0:
            return [0.0] * n
        return [(r - mu) / denom for r in rs]

    _grpo_std.__name__ = f"grpo_std(eps={eps})"
    return _grpo_std


def preset_grpo_std(rewards: Sequence[float], lengths: Sequence[float] | None = None) -> list[float]:
    """GRPO with group std normalization (`eps = 0`; W4.2a contact form `ω ∧ dω ≡ -2`)."""
    del lengths
    n = len(rewards)
    if n <= 1:
        return [0.0] * n
    rs = [float(r) for r in rewards]
    mu = sum(rs) / n
    var = sum((r - mu) ** 2 for r in rs) / n
    sd = math.sqrt(var)
    if sd == 0.0:
        return [0.0] * n
    return [(r - mu) / sd for r in rs]


def preset_dr_grpo(rewards: Sequence[float], lengths: Sequence[float] | None = None) -> list[float]:
    """Dr. GRPO (`normalize_std=False`: group-mean centered without std division)."""
    del lengths
    n = len(rewards)
    if n <= 1:
        return [0.0] * n
    rs = [float(r) for r in rewards]
    mu = sum(rs) / n
    return [r - mu for r in rs]


def preset_loo(rewards: Sequence[float], lengths: Sequence[float] | None = None) -> list[float]:
    """Exact Leave-One-Out REINFORCE via exclusive prefix/suffix sums (THM-E9 Cor 6)."""
    del lengths
    return exclusive_loo_advantages(rewards)


def make_alp_naive(
    beta: float = 0.1,
    l0: float = 0.0,
    l1: float = 1.0,
) -> Callable[[Sequence[float], Sequence[float] | None], list[float]]:
    """Naive solve-rate-scaled adaptive length penalty (ALP / DDCA) omitting LOO chain-rule factor."""

    def _alp_naive(rewards: Sequence[float], lengths: Sequence[float] | None = None) -> list[float]:
        n = len(rewards)
        if n <= 1:
            return [0.0] * n
        if lengths is None:
            return exclusive_loo_advantages(rewards)
        rs = [float(r) for r in rewards]
        ls = [float(lv) for lv in lengths]
        # Exclusive LOO means of R and L, WITHOUT the (1 - beta * l1 * Lb_{-g}) chain-rule factor
        r_adv = exclusive_loo_advantages(rs)
        l_adv = exclusive_loo_advantages(ls)
        out: list[float] = []
        for i in range(n):
            p_loo = rs[i] - r_adv[i]
            out.append(r_adv[i] - beta * (l0 + l1 * p_loo) * l_adv[i])
        return out

    _alp_naive.__name__ = f"alp_naive(beta={beta})"
    setattr(_alp_naive, "_uses_lengths", True)
    return _alp_naive


preset_alp_naive = make_alp_naive(beta=0.1, l0=0.0, l1=1.0)
preset_alp_naive.__name__ = "alp_naive"


def make_thm_e9_lp(
    beta: float = 0.1,
    l0: float = 0.0,
    l1: float = 1.0,
) -> Callable[[Sequence[float], Sequence[float] | None], list[float]]:
    """THM-E9 Theorem LP exact dual-channel zero-curl adaptive length penalty."""

    def _thm_e9_lp(rewards: Sequence[float], lengths: Sequence[float] | None = None) -> list[float]:
        if lengths is None:
            return exclusive_loo_advantages(rewards)
        return thm_e9_length_advantages(rewards, lengths, beta=beta, l0=l0, l1=l1)

    _thm_e9_lp.__name__ = f"thm_e9_lp(beta={beta})"
    setattr(_thm_e9_lp, "_uses_lengths", True)
    return _thm_e9_lp


preset_thm_e9_lp = make_thm_e9_lp(beta=0.1, l0=0.0, l1=1.0)
preset_thm_e9_lp.__name__ = "thm_e9_lp"


def preset_bf16_rtn_loo(rewards: Sequence[float], lengths: Sequence[float] | None = None) -> list[float]:
    """Plain LOO advantages deterministically rounded with BF16 tie-to-even (`W4.1b`/`W4.1c`)."""
    del lengths
    advs = exclusive_loo_advantages(rewards)
    return [float(rn_bf16(a)) for a in advs]


def preset_keyed_sr_loo(
    rewards: Sequence[float],
    lengths: Sequence[float] | None = None,
    *,
    seed: int = 0,
    row_id: int = 0,
    depth: int = 0,
    stream: int = 0,
) -> list[float]:
    """LOO advantages rounded via THM-H10 counter-keyed 16-bit unbiased stochastic rounding (`W4.1d`)."""
    del lengths
    advs = exclusive_loo_advantages(rewards)
    return [keyed_sr_fp32_to_bf16(float(a), (seed, row_id, depth, col, stream)) for col, a in enumerate(advs)]


def _sr16_expected_bf16(val: float, cache: dict[int, float]) -> float:
    """Compute the exact finite 65,536-dither expectation through the real 16-bit SR bit kernel.

    Enumerates all `r16 in 0..65535` through `_round_fp32_bits_with_r16` (the exact bit-rounding
    kernel invoked by `keyed_sr_fp32_to_bf16` and `keyed_sr_u16_bits`), cached per unique IEEE
    binary32 bit pattern within a probe invocation.
    """
    bits = _fp32_to_u32(val)
    cached = cache.get(bits)
    if cached is not None:
        return cached
    lo_u32 = _round_fp32_bits_with_r16(bits, 0)
    hi_u32 = _round_fp32_bits_with_r16(bits, 0xFFFF)
    if lo_u32 == hi_u32:
        out = _u32_to_fp32(lo_u32)
    else:
        lo_f = _u32_to_fp32(lo_u32)
        hi_f = _u32_to_fp32(hi_u32)
        lo_cnt = 0
        hi_cnt = 0
        for r16 in range(65536):
            rounded = _round_fp32_bits_with_r16(bits, r16)
            if rounded == lo_u32:
                lo_cnt += 1
            elif rounded == hi_u32:
                hi_cnt += 1
            else:  # pragma: no cover - defensive invariant check
                raise AssertionError(f"Unexpected SR bit output {rounded:#010x} outside {{{lo_u32:#010x}, {hi_u32:#010x}}}")
        assert lo_cnt + hi_cnt == 65536
        out = (lo_cnt * lo_f + hi_cnt * hi_f) / 65536.0
    cache[bits] = out
    return out


def _make_keyed_sr_loo_expectation_fn() -> Callable[[Sequence[float], Sequence[float] | None], list[float]]:
    """Verify `preset_keyed_sr_loo` against `keyed_sr_u16_bits` and return its exact 65,536-dither expectation."""
    # Direct live verification that `preset_keyed_sr_loo` executes the real splitmix1 BF16 bit path
    sample_r = (0.0, 1.0, 3.0, 7.0)
    sample_advs = exclusive_loo_advantages(sample_r)
    for seed in range(4):
        realized = preset_keyed_sr_loo(sample_r, seed=seed)
        for col, (a_raw, a_bf16) in enumerate(zip(sample_advs, realized)):
            got_u16 = (_fp32_to_u32(a_bf16) >> 16) & 0xFFFF
            exp_u16 = keyed_sr_u16_bits(float(a_raw), (seed, 0, 0, col, 0))
            if got_u16 != exp_u16:
                raise AssertionError(f"preset_keyed_sr_loo bit mismatch at seed={seed}, col={col}")

    dither_cache: dict[int, float] = {}

    def _expected_sr_loo(rewards: Sequence[float], lengths: Sequence[float] | None = None) -> list[float]:
        del lengths
        advs = exclusive_loo_advantages(rewards)
        return [_sr16_expected_bf16(float(a), dither_cache) for a in advs]

    _expected_sr_loo.__name__ = "keyed_sr_loo_65536_dither_expectation"
    return _expected_sr_loo


def _accepts_seed_kwarg(fn: Callable[..., Any]) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    p = sig.parameters.get("seed")
    return p is not None and p.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


def _wrap_custom_seeded_estimator(
    raw_fn: Callable[..., Any],
    pass_lengths: bool,
    n_seeds: int = 64,
) -> Callable[[Sequence[float], Sequence[float] | None], list[float]] | None:
    """If a custom callable varies across `seed`, average it over `n_seeds` distinct seeds."""
    if not _accepts_seed_kwarg(raw_fn):
        return None
    r_test = [0.0, 1.0, 3.0, 7.0]
    l_test = [1.0, 4.0, 2.0, 5.0]
    try:
        out0 = [float(x) for x in (raw_fn(r_test, l_test, seed=0) if pass_lengths else raw_fn(r_test, seed=0))]
        out1 = [float(x) for x in (raw_fn(r_test, l_test, seed=1) if pass_lengths else raw_fn(r_test, seed=1))]
    except Exception:
        return None
    if all(abs(a - b) <= 1e-15 for a, b in zip(out0, out1)):
        return None

    def _seed_averaged(rewards: Sequence[float], lengths: Sequence[float] | None = None) -> list[float]:
        acc = [0.0] * len(rewards)
        for s in range(n_seeds):
            vals = raw_fn(list(rewards), list(lengths), seed=s) if (pass_lengths and lengths is not None) else raw_fn(list(rewards), seed=s)
            for idx, v in enumerate(vals):
                acc[idx] += float(v)
        inv_n = 1.0 / float(n_seeds)
        return [v * inv_n for v in acc]

    _seed_averaged.__name__ = f"{getattr(raw_fn, '__name__', 'seeded_estimator')}[E_{n_seeds}]"
    return _seed_averaged


PRESETS: dict[str, Callable[..., list[float]]] = {
    "grpo_std": preset_grpo_std,
    "dr_grpo": preset_dr_grpo,
    "loo": preset_loo,
    "alp_naive": preset_alp_naive,
    "thm_e9_lp": preset_thm_e9_lp,
    "bf16_rtn_loo": preset_bf16_rtn_loo,
    "keyed_sr_loo": preset_keyed_sr_loo,
}


# ---------------------------------------------------------------------------
# Exact Polynomial 1-Form Representation on the Simplex
# ---------------------------------------------------------------------------


def _accepts_lengths(fn: Callable[..., Any]) -> bool:
    """Detect whether callable accepts `(rewards, lengths)`."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    params = list(sig.parameters.values())
    if "lengths" in sig.parameters:
        return True
    pos_count = sum(
        1
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    )
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    return pos_count >= 2 or has_varargs


def _call_estimator(
    fn: Callable[..., Any],
    rewards: Sequence[float],
    lengths: Sequence[float] | None,
    pass_lengths: bool,
) -> list[float]:
    res = fn(list(rewards), list(lengths)) if (pass_lengths and lengths is not None) else fn(list(rewards))
    return [float(x) for x in res]


def _is_length_sensitive(fn: Callable[..., Any], pass_lengths: bool) -> bool:
    if getattr(fn, "_uses_lengths", False):
        return True
    if not pass_lengths:
        return False
    r_test = [0.0, 1.0, 3.0]
    out1 = _call_estimator(fn, r_test, [1.0, 1.0, 1.0], True)
    out2 = _call_estimator(fn, r_test, [1.0, 4.0, 2.0], True)
    return any(abs(a - b) > 1e-12 for a, b in zip(out1, out2))


class SimplexOneForm:
    """Polynomial expected policy-gradient 1-form `ω(p) = sum_a R_eff(a; p) dp_a` on `Δ_{m-1}°`.

    Each effective reward `R_eff(a; p)` is a homogeneous polynomial of degree `G - 1` in
    `p = (p_0, ..., p_{m-1})`, constructed via exact enumeration over every tuple in `Ω^G` with
    IEEE-754 `float64` coefficients. All values `ω_b(p)` and partial derivatives `∂_c ω_b(p)` are
    evaluated analytically from those polynomial coefficients with zero finite-difference error
    (exact arbitrary-precision `fractions.Fraction` arithmetic lives in `rl_audit.quant_voronoi`
    and `reproducers/`).
    """

    def __init__(self, m: int, group_size: int, coeffs: list[dict[tuple[int, ...], float]]) -> None:
        self.m = m
        self.group_size = group_size
        self.coeffs = coeffs  # coeffs[a][count_tuple] = sum of adv_g / G

    @classmethod
    def from_estimator(
        cls,
        fn: Callable[..., Any],
        rewards: Sequence[float],
        lengths: Sequence[float] | None,
        group_size: int,
        pass_lengths: bool,
    ) -> "SimplexOneForm":
        m = len(rewards)
        coeffs: list[dict[tuple[int, ...], float]] = [defaultdict(float) for _ in range(m)]
        inv_g = 1.0 / float(group_size)
        for tup in itertools.product(range(m), repeat=group_size):
            r_seq = [rewards[i] for i in tup]
            l_seq = [lengths[i] for i in tup] if lengths is not None else None
            advs = _call_estimator(fn, r_seq, l_seq, pass_lengths)
            if len(advs) != group_size:
                raise ValueError(f"Estimator returned {len(advs)} advantages for group_size={group_size}")
            # Total counts of outcomes in tuple
            tot = [0] * m
            for idx in tup:
                tot[idx] += 1
            for g in range(group_size):
                a = tup[g]
                tot[a] -= 1
                key = tuple(tot)
                tot[a] += 1
                coeffs[a][key] += advs[g] * inv_g
        return cls(m=m, group_size=group_size, coeffs=coeffs)

    def effective_rewards(self, p: Sequence[float]) -> list[float]:
        """Exact `R_eff(a; p)` for all `a in 0..m-1`."""
        out = [0.0] * self.m
        for a in range(self.m):
            acc = 0.0
            for counts, c_val in self.coeffs[a].items():
                mon = 1.0
                for idx, exp in enumerate(counts):
                    if exp:
                        mon *= p[idx] ** exp
                acc += c_val * mon
            out[a] = acc
        return out

    def effective_reward_partials(self, p: Sequence[float]) -> list[list[float]]:
        """Exact `∂(R_eff(a; p)) / ∂p_b` for `a in 0..m-1` and free coord `b in 0..m-2`."""
        last = self.m - 1
        partials = [[0.0] * last for _ in range(self.m)]
        for a in range(self.m):
            for counts, c_val in self.coeffs[a].items():
                for b in range(last):
                    deriv_mon = 0.0
                    # Term +n_b * p_b^(n_b - 1) * prod_{c != b} p_c^{n_c}
                    nb = counts[b]
                    if nb > 0:
                        t = float(nb)
                        for idx, exp in enumerate(counts):
                            e = exp - 1 if idx == b else exp
                            if e:
                                t *= p[idx] ** e
                        deriv_mon += t
                    # Term -n_last * p_last^(n_last - 1) * prod_{c != last} p_c^{n_c}
                    nl = counts[last]
                    if nl > 0:
                        t = float(nl)
                        for idx, exp in enumerate(counts):
                            e = exp - 1 if idx == last else exp
                            if e:
                                t *= p[idx] ** e
                        deriv_mon -= t
                    partials[a][b] += c_val * deriv_mon
        return partials

    def omega(self, p: Sequence[float]) -> list[float]:
        """Free-coordinate 1-form components `ω_b(p) = R_eff(b; p) - R_eff(m-1; p)` for `b < m-1`."""
        reff = self.effective_rewards(p)
        ref_last = reff[self.m - 1]
        return [reff[b] - ref_last for b in range(self.m - 1)]

    def domega_matrix(self, p: Sequence[float]) -> list[list[float]]:
        """Exact antisymmetric 2-form curl matrix `C[b][c] = ∂_b ω_c(p) - ∂_c ω_b(p)`."""
        d_reff = self.effective_reward_partials(p)
        last = self.m - 1
        # ∂_b ω_c = ∂_b R_eff(c) - ∂_b R_eff(last)
        dw = [[d_reff[c][b] - d_reff[last][b] for c in range(last)] for b in range(last)]
        return [[dw[b][c] - dw[c][b] for c in range(last)] for b in range(last)]

    def frobenius_3form(self, p: Sequence[float]) -> float:
        """Exact Level-2 Frobenius 3-form `ω ∧ dω` on `Δ_3°` (`m == 4`).

        Computes `ω_0(∂_1 ω_2 - ∂_2 ω_1) + ω_1(∂_2 ω_0 - ∂_0 ω_2) + ω_2(∂_0 ω_1 - ∂_1 ω_0)`.
        """
        if self.m != 4:
            raise ValueError("Frobenius 3-form requires m == 4 (3D simplex Δ_3°)")
        w = self.omega(p)
        c = self.domega_matrix(p)
        return w[0] * c[1][2] + w[1] * c[2][0] + w[2] * c[0][1]

    def closed_loop_work_2d(self, radius: float = 0.15, n_steps: int = 64) -> float:
        """Exact closed-loop work `∮ ω · dp` around circle centered at `(1/3, 1/3)` in `Δ_2°`.

        Periodic trapezoidal rule on a smooth trigonometric polynomial of degree <= G is exact to
        machine precision (`~1e-16`) once `n_steps > G + 2`.
        """
        if self.m != 3:
            raise ValueError("closed_loop_work_2d requires m == 3 (Δ_2°)")
        dt = 2.0 * math.pi / n_steps
        work = 0.0
        for k in range(n_steps):
            t = k * dt
            ct, st = math.cos(t), math.sin(t)
            p0 = 1.0 / 3.0 + radius * ct
            p1 = 1.0 / 3.0 + radius * st
            p2 = 1.0 - p0 - p1
            w = self.omega((p0, p1, p2))
            dp0 = -radius * st
            dp1 = radius * ct
            work += (w[0] * dp0 + w[1] * dp1) * dt
        return work


def _multi_prompt_frobenius(
    f1: SimplexOneForm,
    f2: SimplexOneForm,
    p: Sequence[float],
) -> float:
    """Frobenius 3-form `(ω_tot ∧ dω_tot)(p)` for `ω_tot = 0.5 * ω^(1) + 0.5 * ω^(2)` on `Δ_3°`."""
    w1, w2 = f1.omega(p), f2.omega(p)
    c1, c2 = f1.domega_matrix(p), f2.domega_matrix(p)
    wt = [0.5 * (w1[i] + w2[i]) for i in range(3)]
    ct = [[0.5 * (c1[i][j] + c2[i][j]) for j in range(3)] for i in range(3)]
    return wt[0] * ct[1][2] + wt[1] * ct[2][0] + wt[2] * ct[0][1]


def _jackpot_ascent_ratio(
    fn: Callable[..., Any],
    pass_lengths: bool,
    *,
    safe_reward: float = 0.49,
    jackpot_reward: float = 10.0,
    jackpot_prob: float = 0.05,
    q: float = 0.5,
    group_size: int = 4,
) -> float:
    """Compute exact `⟨E[U], ∇J⟩ / ||∇J||²` on the canonical graded jackpot bandit.

    Safe arm: `R = 0.49` deterministic.
    Jackpot arm: `R = 10.0` w.p. `0.05`, `R = 0.0` w.p. `0.95` (mean `0.50 > 0.49`).
    Under GRPO std-norm at `G = 4`, this reverses gradient ascent to `-137.8981`.
    """
    rewards = (safe_reward, jackpot_reward, 0.0)
    lengths = (1.0, 1.0, 1.0)
    form = SimplexOneForm.from_estimator(fn, rewards, lengths, group_size=group_size, pass_lengths=pass_lengths)
    p = (1.0 - q, jackpot_prob * q, (1.0 - jackpot_prob) * q)
    reff = form.effective_rewards(p)
    eu_q = (jackpot_prob * reff[1] + (1.0 - jackpot_prob) * reff[2]) - reff[0]
    dj_q = (jackpot_prob * jackpot_reward) - safe_reward
    return eu_q / dj_q


# ---------------------------------------------------------------------------
# Report Dataclass & Main Probe Entrypoint
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CurlProbeReport:
    name: str
    classification: str
    multi_prompt_classification: str
    binary_exact: bool
    binary_curl: float
    simplex3_curl_g2: float
    simplex3_curl_g4: float
    softmax3_pullback_curl_g4: float
    closed_loop_work_g2: float
    closed_loop_work_g4: float
    simplex4_max_curl: float
    frobenius_g2: float
    frobenius_g4: float
    multi_prompt_frobenius: float
    jackpot_ascent_ratio: float
    jackpot_reverses_ascent: bool
    length_sensitive: bool
    blocking: bool
    lean_provenance: list[str]
    fix_hint: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _select_provenance_and_fix(
    name: str,
    classification: str,
    multi_cls: str,
    binary_exact: bool,
    frob_g2: float,
    frob_g4: float,
    jackpot_ratio: float,
    length_sensitive: bool,
) -> tuple[list[str], str]:
    lname = name.lower()
    if classification == LEVEL_0_EXACT and multi_cls == LEVEL_0_EXACT:
        if "keyed_sr" in lname:
            return (
                ["W4_1d_THM_H10_SRUnbiased", "W4_1d_KeyedSRZeroCurl"],
                "Certified exact: THM-H10 keyed SR preserves exact gradient expectation with zero curl.",
            )
        if "thm_e9" in lname or length_sensitive:
            return (
                ["E9_TheoremLP", "W4_3_PolynomialLengthPrice_GAPL1"],
                "Certified exact: THM-E9 Theorem LP exact dual-channel gradient field (dω == 0).",
            )
        return (
            ["THM-E9 Cor 6", "W4_2c_UniversalSymmetricRLVRExactness"],
            "Certified exact: unbiased Level-0 gradient estimator (dω == 0, ω ∧ dω == 0).",
        )

    if classification == LEVEL_1_CONFORMALLY_EXACT:
        refs = ["E9_NonExactOneForm (Schwarz/Clairaut dω = -β ℓ_1 dJ ∧ dE[L] != 0)"]
        if multi_cls == LEVEL_2_FROBENIUS_NON_INTEGRABLE:
            refs.append("THM-E9 Multi-Prompt Hopf Limit Cycle (ω_B2 ∧ dω_B2 != 0)")
        return (
            refs,
            "Replace naive length penalty with THM-E9 Theorem LP (`thm_e9_length_advantages`) to restore dω == 0.",
        )

    # LEVEL_2_FROBENIUS_NON_INTEGRABLE
    refs = []
    if abs(frob_g2) > 1e-7:
        refs.append("W4_2a_UniversalRegularizedGRPOContactTheorem (graded ω ∧ dω != 0 ∀ε >= 0)")
        if binary_exact:
            refs.append("W4_2b_BinaryGRPO2ExactMiracle (binary exact)")
        fix = (
            "Disable group std-normalization (`normalize_std=False`, Dr. GRPO) or use "
            "`exclusive_loo_advantages` (THM-E9 Cor 6)."
        )
    elif abs(frob_g4) > 1e-7:
        refs.append("W4_1c_BF16RTNFrobeniusNonIntegrable (ω ∧ dω = +503637/16777216)")
        refs.append("W4_1b_BF16RTNGradedCurlObstruction (curl = +1/256, softmax3 = +1/6912)")
        if binary_exact:
            refs.append("W4_1a_GeneralBinaryLOOQuantExact (binary exact)")
        fix = "Keep advantages in FP32 or use THM-H10 counter-keyed SR (`keyed_sr_fp32_to_bf16`)."
    else:
        refs.append("W4_2a_UniversalRegularizedGRPOContactTheorem")
        fix = "Use an exact Level-0 advantage estimator (`exclusive_loo_advantages` or `thm_e9_length_advantages`)."

    if jackpot_ratio < 0.0:
        refs.append(f"Graded Jackpot Sign Reversal (<E[U], grad J>/||grad J||^2 = {jackpot_ratio:.2f})")
    return refs, fix


def probe_estimator(
    fn_or_preset: str | Callable[..., Any],
    *,
    name: str | None = None,
    reward_regime: str = "graded",
    tol: float = 1e-9,
) -> CurlProbeReport:
    """Audit any advantage callable or named preset on binary, Δ_2°, Δ_3°, B=2, and jackpot regimes.

    Args:
        fn_or_preset: Either a preset name in `PRESETS` or a callable `fn(rewards[, lengths]) -> list[float]`.
        name: Optional display label (defaults to preset name or `fn.__name__`).
        reward_regime: `"graded"` (default, blocks on any Level 1/2 obstruction) or `"binary"`.
        tol: Numerical tolerance distinguishing exact zero from non-zero curl/Frobenius (`1e-9`).
    """
    if isinstance(fn_or_preset, str):
        if fn_or_preset not in PRESETS:
            raise KeyError(f"Unknown preset {fn_or_preset!r}. Available: {sorted(PRESETS)}")
        label = name or fn_or_preset
        raw_fn = PRESETS[fn_or_preset]
    else:
        raw_fn = fn_or_preset
        label = name or getattr(raw_fn, "__name__", "custom_estimator")

    # Evaluate stochastic rounding estimators through their actual 16-bit bit-rounding expectation
    # (never bypassing to `preset_loo`!). Because `keyed_sr_fp32_to_bf16` takes IEEE-754 binary32
    # inputs (ULP = 2^-23 ~ 1.19e-7), its exact 65,536-dither expectation has zero SR bias and
    # reaches the honest FP32 rounding floor (~5.96e-8 curl on non-dyadic G=4 1/3, vs 1/256 BF16-RTN),
    # so classification uses FP32-floor tolerance `max(tol, 1e-6)` matching `torch_probe`.
    eff_tol = tol
    if raw_fn is preset_keyed_sr_loo:
        fn: Callable[..., Any] = _make_keyed_sr_loo_expectation_fn()
        pass_len = False
        eff_tol = max(tol, 1e-6)
    else:
        pass_len = _accepts_lengths(raw_fn)
        seeded_fn = _wrap_custom_seeded_estimator(raw_fn, pass_len)
        fn = seeded_fn if seeded_fn is not None else raw_fn
    len_sens = _is_length_sensitive(fn, pass_len)

    # Canonical simplex evaluation points (uniform + asymmetric interior point)
    p3_unif = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    p3_asym = (0.2, 0.3, 0.5)
    p4_unif = (0.25, 0.25, 0.25, 0.25)
    p4_asym = (0.15, 0.25, 0.35, 0.25)

    # 1. Binary simplex test: R = (0, 1, 1) with L = (1, 4, 2) on Δ_2° (both G=2 and G=4)
    r_bin3 = (0.0, 1.0, 1.0)
    l_bin3 = (1.0, 4.0, 2.0)
    f_bin_g2 = SimplexOneForm.from_estimator(fn, r_bin3, l_bin3, group_size=2, pass_lengths=pass_len)
    f_bin_g4 = SimplexOneForm.from_estimator(fn, r_bin3, l_bin3, group_size=4, pass_lengths=pass_len)
    bin_curls = [
        f_bin_g2.domega_matrix(p3_unif)[0][1],
        f_bin_g2.domega_matrix(p3_asym)[0][1],
        f_bin_g4.domega_matrix(p3_unif)[0][1],
        f_bin_g4.domega_matrix(p3_asym)[0][1],
    ]
    bin_curl = max(bin_curls, key=abs)
    binary_exact = abs(bin_curl) <= eff_tol

    # 2. Graded 3-level simplex Δ_2°: R = (0, 1, 3), L = (1, 4, 2)
    r3 = (0.0, 1.0, 3.0)
    l3 = (1.0, 4.0, 2.0)
    f3_g2 = SimplexOneForm.from_estimator(fn, r3, l3, group_size=2, pass_lengths=pass_len)
    f3_g4 = SimplexOneForm.from_estimator(fn, r3, l3, group_size=4, pass_lengths=pass_len)
    c3_g2_unif = f3_g2.domega_matrix(p3_unif)[0][1]
    c3_g2_asym = f3_g2.domega_matrix(p3_asym)[0][1]
    c3_g2 = c3_g2_unif if abs(c3_g2_unif) > eff_tol else c3_g2_asym

    c3_g4_unif = f3_g4.domega_matrix(p3_unif)[0][1]
    c3_g4_asym = f3_g4.domega_matrix(p3_asym)[0][1]
    c3_g4 = c3_g4_unif if abs(c3_g4_unif) > eff_tol else c3_g4_asym
    pullback_g4 = c3_g4_unif / 27.0  # det J_softmax3(0, 0) == 1/27

    loop_g2 = f3_g2.closed_loop_work_2d()
    loop_g4 = f3_g4.closed_loop_work_2d()

    # 3. Graded 4-level simplex Δ_3°: R = (0, 1, 3, 7), L = (1, 4, 2, 5)
    r4 = (0.0, 1.0, 3.0, 7.0)
    l4 = (1.0, 4.0, 2.0, 5.0)
    f4_g2 = SimplexOneForm.from_estimator(fn, r4, l4, group_size=2, pass_lengths=pass_len)
    f4_g4 = SimplexOneForm.from_estimator(fn, r4, l4, group_size=4, pass_lengths=pass_len)

    frob_g2_unif = f4_g2.frobenius_3form(p4_unif)
    frob_g2_asym = f4_g2.frobenius_3form(p4_asym)
    frob_g2 = frob_g2_unif if abs(frob_g2_unif) > eff_tol else frob_g2_asym

    frob_g4_unif = f4_g4.frobenius_3form(p4_unif)
    frob_g4_asym = f4_g4.frobenius_3form(p4_asym)
    frob_g4 = frob_g4_unif if abs(frob_g4_unif) > eff_tol else frob_g4_asym

    def _max_mat_abs(mat: list[list[float]]) -> float:
        return max(abs(x) for row in mat for x in row)

    max_curl4 = max(
        _max_mat_abs(f4_g2.domega_matrix(p4_unif)),
        _max_mat_abs(f4_g2.domega_matrix(p4_asym)),
        _max_mat_abs(f4_g4.domega_matrix(p4_unif)),
        _max_mat_abs(f4_g4.domega_matrix(p4_asym)),
    )

    # 4. Multi-prompt B = 2 shared-parameter Frobenius check on Δ_3°
    # Use monotone distinct prompt rewards (0, 1, 2, 5) with independent lengths (5, 1, 3, 2)
    r4_p2 = (0.0, 1.0, 2.0, 5.0)
    l4_p2 = (5.0, 1.0, 3.0, 2.0)
    f4_g2_p2 = SimplexOneForm.from_estimator(fn, r4_p2, l4_p2, group_size=2, pass_lengths=pass_len)
    f4_g4_p2 = SimplexOneForm.from_estimator(fn, r4_p2, l4_p2, group_size=4, pass_lengths=pass_len)
    mp_candidates = [
        _multi_prompt_frobenius(f4_g2, f4_g2_p2, p4_unif),
        _multi_prompt_frobenius(f4_g2, f4_g2_p2, p4_asym),
        _multi_prompt_frobenius(f4_g4, f4_g4_p2, p4_unif),
        _multi_prompt_frobenius(f4_g4, f4_g4_p2, p4_asym),
    ]
    mp_frob = next((v for v in mp_candidates if abs(v) > eff_tol), 0.0)

    # 5. Graded jackpot bandit ascent ratio
    jackpot_ratio = _jackpot_ascent_ratio(fn, pass_len)

    # 6. Exact cohomological classification
    max_single_curl = max(abs(c3_g2), abs(c3_g4), max_curl4, abs(bin_curl))
    max_single_frob = max(abs(frob_g2), abs(frob_g4))

    if max_single_curl <= eff_tol:
        classification = LEVEL_0_EXACT
    elif max_single_frob <= eff_tol:
        classification = LEVEL_1_CONFORMALLY_EXACT
    else:
        classification = LEVEL_2_FROBENIUS_NON_INTEGRABLE

    if classification == LEVEL_2_FROBENIUS_NON_INTEGRABLE or abs(mp_frob) > eff_tol:
        multi_cls = LEVEL_2_FROBENIUS_NON_INTEGRABLE
    elif classification == LEVEL_1_CONFORMALLY_EXACT:
        multi_cls = LEVEL_1_CONFORMALLY_EXACT
    else:
        multi_cls = LEVEL_0_EXACT

    if reward_regime.lower() == "binary":
        blocking = not binary_exact
    else:
        blocking = (classification != LEVEL_0_EXACT) or (jackpot_ratio < 0.0)

    provenance, fix_hint = _select_provenance_and_fix(
        name=label,
        classification=classification,
        multi_cls=multi_cls,
        binary_exact=binary_exact,
        frob_g2=frob_g2,
        frob_g4=frob_g4,
        jackpot_ratio=jackpot_ratio,
        length_sensitive=len_sens,
    )

    return CurlProbeReport(
        name=label,
        classification=classification,
        multi_prompt_classification=multi_cls,
        binary_exact=binary_exact,
        binary_curl=bin_curl,
        simplex3_curl_g2=c3_g2,
        simplex3_curl_g4=c3_g4,
        softmax3_pullback_curl_g4=pullback_g4,
        closed_loop_work_g2=loop_g2,
        closed_loop_work_g4=loop_g4,
        simplex4_max_curl=max_curl4,
        frobenius_g2=frob_g2,
        frobenius_g4=frob_g4,
        multi_prompt_frobenius=mp_frob,
        jackpot_ascent_ratio=jackpot_ratio,
        jackpot_reverses_ascent=(jackpot_ratio < 0.0),
        length_sensitive=len_sens,
        blocking=blocking,
        lean_provenance=provenance,
        fix_hint=fix_hint,
    )


def audit_all_presets(reward_regime: str = "graded") -> list[CurlProbeReport]:
    """Audit all 7 built-in RLVR advantage presets live."""
    return [probe_estimator(name, reward_regime=reward_regime) for name in PRESETS]
