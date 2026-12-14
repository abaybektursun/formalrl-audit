"""PyTorch autograd Jacobian & Frobenius 3-form probe (`rl_audit.torch_probe`).

Provides native `< 0.5 s` exact differential-geometry verification directly on PyTorch
advantage estimators, end-to-end RL policy losses (PPO / GRPO / Dr. GRPO / CISPO / GSPO),
and preference optimization losses (DPO / IPO / SimPO / KTO):

  - `probe_torch_advantage`: Batched exact simplex enumeration + float64 prefix/suffix
    `cumprod` + `torch.func.jacrev` -> exact `Ω = J^T - J`, `softmax3(0, 0)` pullback,
    `Δ₃°` Level-2 Frobenius 3-form `ω ∧ dω`, multi-context `B=2` shared-parameter
    Frobenius (ALP/DDCA), coupled-batch `B=2` joint 4D curl (REINFORCE++ / TRL
    `scale_rewards="batch"`), and Safe-vs-Jackpot ascent projection.
  - `probe_torch_loss`: End-to-end policy loss probe via Leibniz product-rule split
    (exact analytical Term I + 2-point directional AD-vs-FD consistency detector + 4th-order
    central FD fallback on Term II for `.detach()` / `clamp` / `bfloat16` / `topk`) +
    off-policy `L=4` sequence ratio check catching GSPO geometric-mean Jensen deficit.
  - `probe_torch_preference_loss`: Deterministic-preference (`p = 1`) unbounded margin
    descent (DPO) vs overshoot reversal past `1/(2β)` (IPO) and unequal-length partition
    function `Z(x)` non-cancellation (SimPO / ORPO).
  - `assert_exact_gradient`: Assertion helper raising `RLAuditAssertionError` with full
    `.report`, Lean theorem provenance, and certified fix hints.
  - Framework adapters for `verl`, `TRL`, `OpenRLHF`, and `tinker-cookbook`.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from fractions import Fraction
import importlib.util
import inspect
import itertools
import math
import time
from typing import Any, Callable, Literal, Sequence

try:
    import torch
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover - exercised in zero-dep environments
    raise ImportError(
        "rl_audit.torch_probe requires PyTorch (`torch>=2.2`). "
        'Install with: pip install "rl-audit[torch]"'
    ) from exc

from rl_audit.curl_probe import (
    LEVEL_0_EXACT,
    LEVEL_1_CONFORMALLY_EXACT,
    LEVEL_2_FROBENIUS_NON_INTEGRABLE,
)
from rl_audit.quant_voronoi import audit_bf16_rtn_graded_loo

__all__ = [
    "LEVEL_0_EXACT",
    "LEVEL_1_CONFORMALLY_EXACT",
    "LEVEL_2_FROBENIUS_NON_INTEGRABLE",
    "TorchProbeReport",
    "TorchLossProbeReport",
    "TorchPreferenceProbeReport",
    "RLAuditAssertionError",
    "probe_torch_advantage",
    "probe_torch_loss",
    "probe_torch_preference_loss",
    "assert_exact_gradient",
    "exclusive_loo_torch",
    "thm_e9_length_advantages_torch",
    "keyed_sr_fp32_to_bf16_torch",
    "keyed_sr_loo_torch",
    "adapt_verl_advantage",
    "adapt_trl_grpo_rewards",
    "adapt_openrlhf_advantage",
    "adapt_tinker_advantages",
]

_HAS_NUMPY = importlib.util.find_spec("numpy") is not None


# ---------------------------------------------------------------------------
# Dtype / Device Utilities
# ---------------------------------------------------------------------------


_DTYPE_MAP: dict[str, torch.dtype] = {
    "float64": torch.float64,
    "fp64": torch.float64,
    "double": torch.float64,
    "float32": torch.float32,
    "fp32": torch.float32,
    "float": torch.float32,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "half": torch.float16,
}


def _resolve_dtype(dtype: str | torch.dtype) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    key = dtype.strip().lower().removeprefix("torch.")
    if key not in _DTYPE_MAP:
        raise ValueError(f"Unsupported dtype {dtype!r}. Expected one of {sorted(_DTYPE_MAP)}")
    return _DTYPE_MAP[key]


def _resolve_device(device: str | torch.device) -> torch.device:
    return device if isinstance(device, torch.device) else torch.device(device)


def _geom_device(device: torch.device) -> torch.device:
    # MPS lacks native float64 support; run differential geometry in float64 on CPU there.
    return torch.device("cpu") if device.type == "mps" else device


# ---------------------------------------------------------------------------
# Certified PyTorch Reference Implementations (Matching Lean & rl_audit.fixes)
# ---------------------------------------------------------------------------


def _exclusive_loo_means_torch(x: torch.Tensor) -> torch.Tensor:
    """Vectorized exclusive prefix/suffix leave-one-out means along `dim=-1`.

    Never subtracts `x[..., i]` from a total sum, preventing IEEE-754 catastrophic
    cancellation and self-leakage (THM-E9 Cor 6, THM-E1 FP Thm 1.1).
    """
    g = x.shape[-1]
    if g <= 1:
        return torch.zeros_like(x)
    acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    acc = x.to(acc_dtype)
    zero = torch.zeros_like(acc[..., :1])
    prefix = torch.cat([zero, acc[..., :-1].cumsum(dim=-1)], dim=-1)
    suffix = torch.cat([acc[..., 1:].flip(-1).cumsum(dim=-1).flip(-1), zero], dim=-1)
    return (prefix + suffix) / float(g - 1)


def exclusive_loo_torch(rewards: torch.Tensor) -> torch.Tensor:
    """Certified exclusive prefix/suffix Leave-One-Out advantages in PyTorch (THM-E9 Cor 6)."""
    if rewards.shape[-1] <= 1:
        return torch.zeros_like(rewards)
    acc_dtype = torch.float64 if rewards.dtype == torch.float64 else torch.float32
    acc = rewards.to(acc_dtype)
    baseline = _exclusive_loo_means_torch(acc)
    return (acc - baseline).to(rewards.dtype)


def _exclusive_loo_torch_fp32(rewards: torch.Tensor) -> torch.Tensor:
    """FP32-accumulated exact LOO expectation used as noise-averaged reference for keyed SR."""
    if rewards.shape[-1] <= 1:
        return torch.zeros_like(rewards, dtype=torch.float32)
    acc = rewards.to(torch.float32)
    baseline = _exclusive_loo_means_torch(acc)
    return acc - baseline


def thm_e9_length_advantages_torch(
    rewards: torch.Tensor,
    lengths: torch.Tensor,
    *,
    beta: float = 0.1,
    l0: float = 0.0,
    l1: float = 1.0,
) -> torch.Tensor:
    """Certified THM-E9 Theorem LP exact dual-channel zero-curl length advantages in PyTorch."""
    if rewards.shape != lengths.shape:
        raise ValueError(f"rewards shape {tuple(rewards.shape)} must match lengths shape {tuple(lengths.shape)}")
    if rewards.shape[-1] <= 1:
        return torch.zeros_like(rewards)
    acc_dtype = torch.float64 if rewards.dtype == torch.float64 else torch.float32
    r = rewards.to(acc_dtype)
    l = lengths.to(acc_dtype)
    p_loo = _exclusive_loo_means_torch(r)
    l_loo = _exclusive_loo_means_torch(l)
    adv = (1.0 - beta * l1 * l_loo) * (r - p_loo) - beta * (l0 + l1 * p_loo) * (l - l_loo)
    return adv.to(rewards.dtype)


def _u64_to_i64(u: int) -> int:
    return u - (1 << 64) if u >= (1 << 63) else u


_I64_GOLDEN = _u64_to_i64(0x9E3779B97F4A7C15)
_I64_FMIX_C1 = _u64_to_i64(0xBF58476D1CE4E5B9)
_I64_FMIX_C2 = _u64_to_i64(0x94D049BB133111EB)


def _lshr64(z: torch.Tensor, shift: int) -> torch.Tensor:
    mask = (1 << (64 - shift)) - 1
    return (z >> shift) & mask


def _fmix64_torch(z: torch.Tensor) -> torch.Tensor:
    z = (z ^ _lshr64(z, 30)) * _I64_FMIX_C1
    z = (z ^ _lshr64(z, 27)) * _I64_FMIX_C2
    return z ^ _lshr64(z, 31)


def _sr16_bit_round_torch(bits: torch.Tensor, r16: torch.Tensor) -> torch.Tensor:
    """Exact IEEE-754 FP32 -> BF16 16-bit stochastic rounding bit kernel (`(bits + r16) & 0xFFFF0000`)."""
    dev = bits.device
    mask_hi = torch.tensor(-65536, dtype=torch.int32, device=dev)  # 0xFFFF0000
    qnan_bit = torch.tensor(0x00400000, dtype=torch.int32, device=dev)
    zero_i32 = torch.tensor(0, dtype=torch.int32, device=dev)

    is_special = (bits & 0x7F800000) == 0x7F800000
    is_nan = is_special & ((bits & 0x007FFFFF) != 0)
    special_out = (bits & mask_hi) | torch.where(is_nan, qnan_bit, zero_i32)
    normal_out = (bits + r16) & mask_hi
    out_u32 = torch.where(is_special, special_out, normal_out)
    return out_u32.view(torch.float32).to(torch.bfloat16)


def keyed_sr_fp32_to_bf16_torch(
    x: torch.Tensor,
    *,
    seed: int = 0,
    row_offset: int = 0,
    depth: int = 0,
    col_offset: int = 0,
    stream: int = 0,
) -> torch.Tensor:
    """Vectorized PyTorch THM-H10 `splitmix1` counter-keyed 16-bit unbiased SR (FP32 -> BF16).

    Matches `rl_audit.fixes.keyed_sr_fp32_to_bf16` bit-for-bit across all 1D/2D tensors and is
    bitwise invariant under tensor-parallel column sharding and row permutation/compaction.
    """
    if not (0 <= depth < (1 << 13)):
        raise ValueError(f"depth={depth} outside injective splitmix1 range [0, {1 << 13})")
    if not (0 <= stream < 8):
        raise ValueError(f"stream={stream} outside injective splitmix1 range [0, 8)")

    orig_shape = x.shape
    x32 = x.to(torch.float32).contiguous()
    if x32.ndim == 0:
        x2d = x32.reshape(1, 1)
    elif x32.ndim == 1:
        x2d = x32.unsqueeze(0)
    else:
        x2d = x32.reshape(-1, x32.shape[-1])

    n_rows, n_cols = x2d.shape
    dev = x2d.device
    if row_offset < 0 or row_offset + n_rows > (1 << 32):
        raise ValueError("row indices outside injective splitmix1 range [0, 2^32)")
    if col_offset < 0 or col_offset + n_cols > ((1 << 16) * 4):
        raise ValueError("col indices outside injective splitmix1 range [0, 2^18)")

    rows = (torch.arange(n_rows, dtype=torch.int64, device=dev) + int(row_offset)).unsqueeze(1)
    cols = (torch.arange(n_cols, dtype=torch.int64, device=dev) + int(col_offset)).unsqueeze(0)
    blk = cols // 4
    lane = cols % 4

    ds_bits = ((int(depth) << 3) | int(stream)) << 16
    pack = (rows << 32) | ds_bits | blk
    seed_i64 = torch.tensor(_u64_to_i64(int(seed) & 0xFFFFFFFFFFFFFFFF), dtype=torch.int64, device=dev)
    seed_mix = _fmix64_torch(seed_i64 * _I64_GOLDEN + _I64_GOLDEN)
    word = _fmix64_torch(pack * _I64_GOLDEN + seed_mix)
    r16 = ((word >> (16 * lane)) & 0xFFFF).to(torch.int32)

    bits = x2d.view(torch.int32)
    out_bf16 = _sr16_bit_round_torch(bits, r16)
    return out_bf16.reshape(orig_shape)


def _sr16_exact_expectation_torch(
    x: torch.Tensor,
    bit_cache: dict[int, float] | None = None,
) -> torch.Tensor:
    """Exact finite 65,536-dither expectation through the real `_sr16_bit_round_torch` kernel.

    Evaluates every unique FP32 bit pattern in `x` across ALL 65,536 16-bit dither codes
    `r16 in 0..65535`, converts each rounded BF16 output to `float64`, and takes the exact mean.
    """
    orig_shape = x.shape
    dev = x.device
    x32 = x.to(torch.float32).contiguous()
    bits_flat = x32.view(torch.int32).reshape(-1)
    uniq_bits, inv = torch.unique(bits_flat, return_inverse=True)
    uniq_cpu = uniq_bits.cpu().tolist()

    if bit_cache is not None:
        missing_idx = [i for i, b in enumerate(uniq_cpu) if b not in bit_cache]
    else:
        missing_idx = list(range(len(uniq_cpu)))

    if missing_idx:
        miss_bits = uniq_bits[torch.tensor(missing_idx, dtype=torch.long, device=dev)]
        r16_all = torch.arange(65536, dtype=torch.int32, device=dev).unsqueeze(0)  # (1, 65536)
        rounded_bf16 = _sr16_bit_round_torch(miss_bits.unsqueeze(1), r16_all)  # (U_miss, 65536)
        miss_expect = rounded_bf16.to(torch.float64).mean(dim=1)  # (U_miss,)
        if bit_cache is not None:
            for idx_pos, val in zip(missing_idx, miss_expect.cpu().tolist()):
                bit_cache[uniq_cpu[idx_pos]] = float(val)
        else:
            return miss_expect[inv].reshape(orig_shape)

    assert bit_cache is not None
    uniq_vals = torch.tensor([bit_cache[b] for b in uniq_cpu], dtype=torch.float64, device=dev)
    return uniq_vals[inv].reshape(orig_shape)


def keyed_sr_loo_torch(
    rewards: torch.Tensor,
    *,
    seed: int = 0,
    row_offset: int = 0,
    depth: int = 0,
    col_offset: int = 0,
    stream: int = 0,
) -> torch.Tensor:
    """Exclusive LOO advantages rounded to BF16 via THM-H10 counter-keyed unbiased SR (`W4.1d`)."""
    adv_fp32 = _exclusive_loo_torch_fp32(rewards)
    return keyed_sr_fp32_to_bf16_torch(
        adv_fp32,
        seed=seed,
        row_offset=row_offset,
        depth=depth,
        col_offset=col_offset,
        stream=stream,
    )


def _make_keyed_sr_loo_torch_expectation_fn(
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Verify `keyed_sr_loo_torch` live BF16 bit path and return its exact 65,536-dither expectation."""
    r_sample = torch.tensor([[0.0, 1.0, 3.0, 7.0]], dtype=dtype, device=device)
    adv_fp32 = _exclusive_loo_torch_fp32(r_sample)
    bits_ref = adv_fp32.contiguous().view(torch.int32)
    lo_ref = _sr16_bit_round_torch(bits_ref, torch.zeros_like(bits_ref))
    hi_ref = _sr16_bit_round_torch(bits_ref, torch.full_like(bits_ref, 0xFFFF))
    for s in range(4):
        realized = keyed_sr_loo_torch(r_sample, seed=s)
        if realized.dtype != torch.bfloat16:
            raise AssertionError(f"keyed_sr_loo_torch returned {realized.dtype}, expected torch.bfloat16")
        if not bool(((realized == lo_ref) | (realized == hi_ref)).all().item()):
            raise AssertionError(f"keyed_sr_loo_torch output outside 2-point BF16 SR support at seed={s}")

    bit_cache: dict[int, float] = {}

    def _expected_sr_loo_torch(rewards: torch.Tensor) -> torch.Tensor:
        return _sr16_exact_expectation_torch(_exclusive_loo_torch_fp32(rewards), bit_cache)

    _expected_sr_loo_torch.__name__ = "keyed_sr_loo_torch[E_65536]"
    return _expected_sr_loo_torch


def _maybe_wrap_custom_seeded_torch_fn(
    fn: Callable[..., Any],
    *,
    dtype: torch.dtype,
    device: torch.device,
    n_seeds: int = 64,
) -> Callable[..., torch.Tensor] | None:
    """If a custom torch callable accepts `seed` and varies across seeds, average across `n_seeds` keys."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    p = sig.parameters.get("seed")
    if p is None or p.kind not in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
        return None

    r_test = torch.tensor([[0.0, 1.0, 3.0, 7.0]], dtype=dtype, device=device)
    try:
        out0 = fn(r_test, seed=0)
        out1 = fn(r_test, seed=1)
        if isinstance(out0, tuple):
            out0 = out0[0]
        if isinstance(out1, tuple):
            out1 = out1[0]
        if torch.equal(out0, out1):
            return None
    except Exception:
        return None

    def _seed_avg(rewards: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        acc: torch.Tensor | None = None
        for s in range(n_seeds):
            out = fn(rewards, *args, seed=s, **kwargs)
            if isinstance(out, tuple):
                out = out[0]
            out64 = out.to(torch.float64)
            acc = out64 if acc is None else (acc + out64)
        assert acc is not None
        return acc / float(n_seeds)

    _seed_avg.__name__ = f"{getattr(fn, '__name__', 'seeded_torch_fn')}[E_{n_seeds}]"
    return _seed_avg


# ---------------------------------------------------------------------------
# Typed Report Dataclasses & RLAuditAssertionError
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TorchProbeReport:
    name: str
    dtype: str
    device: str
    group_size: int
    regime: str
    classification: str
    multi_prompt_classification: str
    binary_exact: bool
    binary_curl: float
    simplex3_curl_g2: float
    simplex3_curl_g_target: float
    softmax3_pullback_curl: float
    closed_loop_work: float
    simplex4_max_curl: float
    frobenius_g2: float
    frobenius_g_target: float
    multi_prompt_frobenius: float
    batch_coupled_curl: float
    max_curl: float
    max_frobenius: float
    jackpot_ascent_ratio: float
    jackpot_reverses_ascent: bool
    length_sensitive: bool
    blocking: bool
    differentiation_mode: str
    zero_sum_max_violation: float
    output_dtype_observed: str
    bf16_precision_loss_detected: bool
    bf16_upcast_safe: bool
    runtime_seconds: float
    lean_provenance: list[str]
    fix_hint: str
    exact_rational_crosscheck: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TorchLossProbeReport:
    name: str
    dtype: str
    device: str
    group_size: int
    regime: str
    classification: str
    multi_prompt_classification: str
    binary_exact: bool
    binary_curl: float
    on_policy_max_curl: float
    on_policy_frobenius: float
    multi_prompt_frobenius: float
    jackpot_ascent_ratio: float
    jackpot_reverses_ascent: bool
    off_policy_is_weight_mean: float
    off_policy_jensen_deficit: float
    off_policy_grad_bias_norm: float
    non_diff_ops_detected: bool
    differentiation_mode: str
    blocking: bool
    runtime_seconds: float
    lean_provenance: list[str]
    fix_hint: str

    @property
    def max_curl(self) -> float:
        return self.on_policy_max_curl

    @property
    def max_frobenius(self) -> float:
        return max(abs(self.on_policy_frobenius), abs(self.multi_prompt_frobenius))

    @property
    def batch_coupled_curl(self) -> float:
        return 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TorchPreferenceProbeReport:
    name: str
    dtype: str
    device: str
    beta: float
    grad_at_small_margin: float
    grad_at_large_margin: float
    unbounded_margin_descent: bool
    overshoot_reversal_detected: bool
    partition_shift_invariance_error: float
    z_non_cancellation_detected: bool
    blocking: bool
    runtime_seconds: float
    lean_provenance: list[str]
    fix_hint: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RLAuditAssertionError(AssertionError):
    """Assertion failure raised by `assert_exact_gradient`, carrying the structured `.report`."""

    def __init__(
        self,
        message: str,
        report: TorchProbeReport | TorchLossProbeReport | TorchPreferenceProbeReport,
    ) -> None:
        super().__init__(message)
        self.report = report


# ---------------------------------------------------------------------------
# Callable Inspection & Vectorized Invocation Helpers (Algorithm A)
# ---------------------------------------------------------------------------


def _accepts_lengths_param(fn: Callable[..., Any]) -> bool:
    if getattr(fn, "_uses_lengths", False):
        return True
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    if "lengths" in sig.parameters:
        return True
    pos_params = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    return len(pos_params) >= 2 or has_varargs


def _required_eps_kwarg(fn: Callable[..., Any]) -> str | None:
    """Return `'eps'` or `'epsilon'` ONLY if `fn` requires it without a default value."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    for key in ("eps", "epsilon"):
        p = sig.parameters.get(key)
        if p is not None and p.default is inspect.Parameter.empty and p.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return key
    return None


def _invoke_raw(
    fn: Callable[..., Any],
    rewards: torch.Tensor,
    lengths: torch.Tensor | None,
    pass_lengths: bool,
    eps_kw: str | None,
    eps: float,
) -> torch.Tensor:
    kwargs: dict[str, Any] = {}
    if eps_kw is not None:
        kwargs[eps_kw] = eps
    if pass_lengths and lengths is not None:
        out = fn(rewards, lengths, **kwargs)
    else:
        out = fn(rewards, **kwargs)
    if isinstance(out, tuple):
        out = out[0]
    if not isinstance(out, torch.Tensor):
        out = torch.as_tensor(out, dtype=rewards.dtype, device=rewards.device)
    return out


class _AdvantageCaller:
    """Auto-detects 1D vs 2D row-independent vs 2D batch-coupled PyTorch advantage callables."""

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        dtype: torch.dtype,
        device: torch.device,
        eps: float,
        check_lengths: bool | None,
    ) -> None:
        self.fn = fn
        self.dtype = dtype
        self.device = device
        self.eps = eps
        self.eps_kw = _required_eps_kwarg(fn)
        self.pass_lengths = _accepts_lengths_param(fn) if check_lengths is None else bool(check_lengths)
        self.supports_2d = False
        self.row_independent = False
        self.length_sensitive = False
        self.observed_dtype: str = str(dtype)
        self._probe_signature()

    def _call_direct(self, r: torch.Tensor, l: torch.Tensor | None = None) -> torch.Tensor:
        return _invoke_raw(self.fn, r, l, self.pass_lengths, self.eps_kw, self.eps)

    def _probe_signature(self) -> None:
        r0 = torch.tensor([0.0, 1.0, 3.0, 7.0], dtype=self.dtype, device=self.device)
        r1 = torch.tensor([0.0, 10.0, 20.0, 50.0], dtype=self.dtype, device=self.device)
        l0 = torch.tensor([1.0, 4.0, 2.0, 5.0], dtype=self.dtype, device=self.device)
        l1 = torch.tensor([5.0, 1.0, 3.0, 2.0], dtype=self.dtype, device=self.device)

        # Validate pass_lengths with a quick dry run (in case a 2-arg fn expects something else)
        if self.pass_lengths:
            try:
                _ = self._call_direct(r0.unsqueeze(0), l0.unsqueeze(0))
            except Exception:
                try:
                    _ = self._call_direct(r0, l0)
                except Exception:
                    self.pass_lengths = False

        # Probe 2D batch support and row independence
        try:
            out_2d = self._call_direct(torch.stack([r0, r1], dim=0), torch.stack([l0, l1], dim=0))
            if out_2d.shape == (2, 4):
                self.supports_2d = True
                self.observed_dtype = str(out_2d.dtype)
                out_1row = self._call_direct(r0.unsqueeze(0), l0.unsqueeze(0))
                if out_1row.shape == (1, 4) and torch.allclose(
                    out_2d[0].double(), out_1row[0].double(), atol=1e-6, rtol=1e-5
                ):
                    self.row_independent = True
        except Exception:
            self.supports_2d = False
            self.row_independent = False

        # Verify 1D works if 2D failed
        if not self.supports_2d:
            out_1d = self._call_direct(r0, l0)
            self.observed_dtype = str(out_1d.dtype)

        # Length sensitivity probe
        if getattr(self.fn, "_uses_lengths", False):
            self.length_sensitive = True
        elif self.pass_lengths:
            rt = torch.tensor([0.0, 1.0, 3.0], dtype=self.dtype, device=self.device)
            la = torch.tensor([1.0, 1.0, 1.0], dtype=self.dtype, device=self.device)
            lb = torch.tensor([1.0, 4.0, 2.0], dtype=self.dtype, device=self.device)
            oa = self.eval_independent_groups(rt.unsqueeze(0), la.unsqueeze(0))
            ob = self.eval_independent_groups(rt.unsqueeze(0), lb.unsqueeze(0))
            self.length_sensitive = bool((oa.double() - ob.double()).abs().max().item() > 1e-9)

    def eval_independent_groups(
        self,
        R: torch.Tensor,
        L: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Evaluate `fn` independently on each of the `N` groups of shape `(N, G)`."""
        if self.row_independent:
            out = self._call_direct(R, L)
            self.observed_dtype = str(out.dtype)
            return out

        # Either 1D-only OR row-coupled across dim=0: evaluate each single-prompt group independently!
        n = R.shape[0]
        if not self.supports_2d:
            # Try torch.vmap for fast 1D vectorization, falling back cleanly to a Python loop.
            try:
                if self.pass_lengths and L is not None:
                    out = torch.vmap(lambda ri, li: self._call_direct(ri, li))(R, L)
                else:
                    out = torch.vmap(lambda ri: self._call_direct(ri, None))(R)
                if out.shape == R.shape:
                    self.observed_dtype = str(out.dtype)
                    return out
            except Exception:
                pass
            rows = [
                self._call_direct(R[k], L[k] if (L is not None) else None).reshape(-1)
                for k in range(n)
            ]
            out = torch.stack(rows, dim=0)
            self.observed_dtype = str(out.dtype)
            return out

        # supports_2d=True but row-coupled (e.g. `r - r.mean()` or batch-whitening):
        # evaluate each single-prompt group as shape `(1, G)`!
        try:
            if self.pass_lengths and L is not None:
                out = torch.vmap(lambda ri, li: self._call_direct(ri.unsqueeze(0), li.unsqueeze(0)).squeeze(0))(R, L)
            else:
                out = torch.vmap(lambda ri: self._call_direct(ri.unsqueeze(0), None).squeeze(0))(R)
            if out.shape == R.shape:
                self.observed_dtype = str(out.dtype)
                return out
        except Exception:
            pass
        rows = [
            self._call_direct(R[k : k + 1], L[k : k + 1] if (L is not None) else None).reshape(-1)
            for k in range(n)
        ]
        out = torch.stack(rows, dim=0)
        self.observed_dtype = str(out.dtype)
        return out

    def eval_coupled_batch(self, R_batch: torch.Tensor, L_batch: torch.Tensor | None = None) -> torch.Tensor:
        """Evaluate `fn` on a real `B`-prompt minibatch of shape `(B, G)`."""
        return self._call_direct(R_batch, L_batch)


# ---------------------------------------------------------------------------
# Exact Batched Simplex Enumeration + Float64 Autograd 1-Form Engine
# ---------------------------------------------------------------------------


def _check_permutation_equivariant(
    caller: _AdvantageCaller,
    group_size: int,
    seed: int = 0,
) -> bool:
    """Verify permutation equivariance `fn(r[σ], l[σ]) == fn(r, l)[σ]` on 3 random permutations."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed + 1337)
    base_r = torch.linspace(0.0, float(group_size), group_size, dtype=caller.dtype, device=caller.device)
    base_l = torch.arange(1, group_size + 1, dtype=caller.dtype, device=caller.device)
    ref_out = caller.eval_independent_groups(base_r.unsqueeze(0), base_l.unsqueeze(0))[0].double()
    tol = 1e-2 if caller.dtype in (torch.bfloat16, torch.float16) else 1e-6
    for _ in range(3):
        perm = torch.randperm(group_size, generator=gen).to(caller.device)
        p_out = caller.eval_independent_groups(
            base_r[perm].unsqueeze(0), base_l[perm].unsqueeze(0)
        )[0].double()
        if not torch.allclose(p_out, ref_out[perm], atol=tol, rtol=1e-5):
            return False
    return True


def _multinomial_count_vectors(m: int, group_size: int) -> list[tuple[int, ...]]:
    """All unordered count vectors `(c_0, ..., c_{m-1})` summing to `group_size`."""
    out: list[tuple[int, ...]] = []
    for comb in itertools.combinations_with_replacement(range(m), group_size):
        counts = [0] * m
        for a in comb:
            counts[a] += 1
        out.append(tuple(counts))
    return out


class _TorchSimplexOneForm:
    """Exact `float64` polynomial 1-form `ω(u)` differentiated via `torch.func.jacrev`."""

    def __init__(
        self,
        m: int,
        group_size: int,
        omega_fn: Callable[[torch.Tensor], torch.Tensor],
        reff_fn: Callable[[torch.Tensor], torch.Tensor],
        zero_sum_max_violation: float,
        gdev: torch.device,
        *,
        tuple_rows: list[list[int]] | None = None,
        adv_rows: list[list[float]] | None = None,
        orbit_mults: list[int] | None = None,
    ) -> None:
        self.m = m
        self.group_size = group_size
        self._omega_fn = omega_fn
        self._reff_fn = reff_fn
        self.zero_sum_max_violation = zero_sum_max_violation
        self.gdev = gdev
        self._tuple_rows = tuple_rows
        self._adv_rows = adv_rows
        self._orbit_mults = orbit_mults

    @classmethod
    def build(
        cls,
        caller: _AdvantageCaller,
        rewards: Sequence[float],
        lengths: Sequence[float] | None,
        group_size: int,
        *,
        use_orbit_reduction: bool = False,
    ) -> "_TorchSimplexOneForm":
        m = len(rewards)
        dev = caller.device
        gdev = _geom_device(dev)
        r_vec = torch.tensor(rewards, dtype=caller.dtype, device=dev)
        l_vec = (
            torch.tensor(lengths, dtype=caller.dtype, device=dev)
            if lengths is not None
            else torch.ones(m, dtype=caller.dtype, device=dev)
        )

        if use_orbit_reduction and (m**group_size > 1024):
            # Multinomial orbit fast-path: only C(G + m - 1, m - 1) canonical evaluations!
            count_vecs = _multinomial_count_vectors(m, group_size)
            n_orbits = len(count_vecs)
            canon_rows: list[list[int]] = []
            mult_ints: list[int] = []
            mult_weights: list[float] = []
            fact_g = math.factorial(group_size)
            for c in count_vecs:
                row: list[int] = []
                denom = 1
                for a, cnt in enumerate(c):
                    row.extend([a] * cnt)
                    denom *= math.factorial(cnt)
                canon_rows.append(row)
                m_int = fact_g // denom
                mult_ints.append(m_int)
                mult_weights.append(float(m_int) / float(group_size))

            T_orb = torch.tensor(canon_rows, dtype=torch.long, device=dev)
            with torch.no_grad():
                A_raw = caller.eval_independent_groups(r_vec[T_orb], l_vec[T_orb])
            A64 = A_raw.detach().to(device=gdev, dtype=torch.float64)
            zero_sum = float(A64.sum(dim=-1).abs().max().item()) if n_orbits > 0 else 0.0

            # Precompute exact orbit monomial coefficients:
            # For each outcome a in 0..m-1, store (coeffs_a, exps_a) over all orbits with c_a >= 1.
            T_cpu = T_orb.cpu().tolist()
            A_cpu = A64.cpu().tolist()
            orbit_coeffs: list[torch.Tensor] = []
            orbit_exps: list[torch.Tensor] = []
            for a in range(m):
                c_list: list[float] = []
                e_list: list[list[int]] = []
                for idx_o, c in enumerate(count_vecs):
                    if c[a] == 0:
                        continue
                    slot_sum = sum(A_cpu[idx_o][g] for g in range(group_size) if T_cpu[idx_o][g] == a)
                    c_list.append(mult_weights[idx_o] * slot_sum)
                    exp_row = list(c)
                    exp_row[a] -= 1
                    e_list.append(exp_row)
                orbit_coeffs.append(torch.tensor(c_list, dtype=torch.float64, device=gdev))
                orbit_exps.append(torch.tensor(e_list, dtype=torch.float64, device=gdev))

            def reff_fn_orbit(p: torch.Tensor) -> torch.Tensor:
                out_vals: list[torch.Tensor] = []
                for a in range(m):
                    # p.unsqueeze(0) ** orbit_exps[a] -> (K_a, m), smooth & zero-safe on open simplex
                    mon = (p.unsqueeze(0) ** orbit_exps[a]).prod(dim=-1)
                    out_vals.append((orbit_coeffs[a] * mon).sum())
                return torch.stack(out_vals, dim=0)

            def omega_fn_orbit(u: torch.Tensor) -> torch.Tensor:
                p = torch.cat([u, (1.0 - u.sum()).unsqueeze(0)], dim=0)
                reff = reff_fn_orbit(p)
                return reff[:-1] - reff[-1]

            return cls(
                m=m,
                group_size=group_size,
                omega_fn=omega_fn_orbit,
                reff_fn=reff_fn_orbit,
                zero_sum_max_violation=zero_sum,
                gdev=gdev,
                tuple_rows=T_cpu,
                adv_rows=A_cpu,
                orbit_mults=mult_ints,
            )

        # Standard exact (m^G, G) batched simplex enumeration + prefix/suffix cumprod
        T = torch.cartesian_prod(*[torch.arange(m, device=dev)] * group_size)
        if T.ndim == 1:
            T = T.unsqueeze(1)
        R_tab = r_vec[T]
        L_tab = l_vec[T]
        with torch.no_grad():
            A_raw = caller.eval_independent_groups(R_tab, L_tab)
        A64 = A_raw.detach().to(device=gdev, dtype=torch.float64)
        T_g = T.to(device=gdev)
        T_flat = T_g.reshape(-1)
        zero_sum = float(A64.sum(dim=-1).abs().max().item())
        inv_g = 1.0 / float(group_size)
        n_rows = T_g.shape[0]
        ones = torch.ones((n_rows, 1), dtype=torch.float64, device=gdev)

        def reff_fn_direct(p: torch.Tensor) -> torch.Tensor:
            p_tau = p[T_g]  # (m^G, G)
            pref = torch.cat([ones, p_tau[:, :-1].cumprod(dim=1)], dim=1)
            suff = torch.cat([p_tau[:, 1:].flip(1).cumprod(dim=1).flip(1), ones], dim=1)
            w_loo = pref * suff  # exact prod_{h != g} p[tau_h], zero-safe!
            r_eff = torch.zeros(m, dtype=p.dtype, device=p.device)
            return r_eff.scatter_add(0, T_flat, (A64 * w_loo).reshape(-1) * inv_g)

        def omega_fn_direct(u: torch.Tensor) -> torch.Tensor:
            p = torch.cat([u, (1.0 - u.sum()).unsqueeze(0)], dim=0)
            reff = reff_fn_direct(p)
            return reff[:-1] - reff[-1]

        return cls(
            m=m,
            group_size=group_size,
            omega_fn=omega_fn_direct,
            reff_fn=reff_fn_direct,
            zero_sum_max_violation=zero_sum,
            gdev=gdev,
            tuple_rows=T_g.cpu().tolist(),
            adv_rows=A64.cpu().tolist(),
            orbit_mults=None,
        )

    def exact_rational_omega_domega(
        self,
        p_frac: Sequence[Fraction],
    ) -> tuple[list[Fraction], list[list[Fraction]], Fraction | None]:
        """Exact `fractions.Fraction` evaluation of `(ω(p), dω(p), ω ∧ dω)` from the observed `Ω^G` table.

        Every IEEE-754 BF16/FP32/FP64 advantage in `self._adv_rows` is converted losslessly to its
        exact dyadic `Fraction(val)` and differentiated analytically in exact rational arithmetic.
        """
        if self._tuple_rows is None or self._adv_rows is None:
            raise ValueError("Raw advantage table unavailable for exact rational evaluation")
        m = self.m
        g_size = self.group_size
        last = m - 1
        coeffs: list[dict[tuple[int, ...], Fraction]] = [defaultdict(Fraction) for _ in range(m)]
        for row_idx, (tup, advs) in enumerate(zip(self._tuple_rows, self._adv_rows)):
            mult = self._orbit_mults[row_idx] if self._orbit_mults is not None else 1
            weight = Fraction(mult, g_size)
            tot = [0] * m
            for idx in tup:
                tot[idx] += 1
            for slot in range(g_size):
                a = tup[slot]
                tot[a] -= 1
                key = tuple(tot)
                tot[a] += 1
                coeffs[a][key] += Fraction(advs[slot]) * weight

        reff = [Fraction(0)] * m
        d_reff = [[Fraction(0)] * last for _ in range(m)]
        for a in range(m):
            for counts, c_val in coeffs[a].items():
                if c_val == 0:
                    continue
                mon = Fraction(1)
                for idx, exp in enumerate(counts):
                    if exp:
                        mon *= p_frac[idx] ** exp
                reff[a] += c_val * mon
                for b in range(last):
                    deriv = Fraction(0)
                    nb = counts[b]
                    if nb > 0:
                        t = Fraction(nb)
                        for idx, exp in enumerate(counts):
                            e = exp - 1 if idx == b else exp
                            if e:
                                t *= p_frac[idx] ** e
                        deriv += t
                    nl = counts[last]
                    if nl > 0:
                        t = Fraction(nl)
                        for idx, exp in enumerate(counts):
                            e = exp - 1 if idx == last else exp
                            if e:
                                t *= p_frac[idx] ** e
                        deriv -= t
                    d_reff[a][b] += c_val * deriv

        omega = [reff[b] - reff[last] for b in range(last)]
        dw = [[d_reff[c][b] - d_reff[last][b] for c in range(last)] for b in range(last)]
        curl = [[dw[b][c] - dw[c][b] for c in range(last)] for b in range(last)]
        frob: Fraction | None = None
        if m == 4:
            frob = omega[0] * curl[1][2] + omega[1] * curl[2][0] + omega[2] * curl[0][1]
        return omega, curl, frob

    def effective_rewards(self, p: Sequence[float]) -> torch.Tensor:
        p_t = torch.tensor(p, dtype=torch.float64, device=self.gdev)
        return self._reff_fn(p_t)

    def omega_and_domega(self, u: Sequence[float]) -> tuple[torch.Tensor, torch.Tensor]:
        """Return exact `(ω(u), Ω(u) = J^T - J)` via `torch.func.jacrev`."""
        u_t = torch.tensor(u, dtype=torch.float64, device=self.gdev)
        w = self._omega_fn(u_t)
        J = torch.func.jacrev(self._omega_fn)(u_t)  # J[c, b] = ∂_b ω_c
        Om = J.T - J  # Om[b, c] = ∂_b ω_c - ∂_c ω_b
        return w, Om

    def frobenius_3form(self, u: Sequence[float]) -> float:
        if self.m != 4:
            raise ValueError("Frobenius 3-form requires m == 4 (Δ₃°)")
        w, Om = self.omega_and_domega(u)
        return float((w[0] * Om[1, 2] + w[1] * Om[2, 0] + w[2] * Om[0, 1]).item())

    def softmax3_pullback_curl(self) -> float:
        """Exact `d(Φ*ω)_{01}(0, 0)` where `Φ(θ) = softmax(θ_0, θ_1, 0)` via `torch.func.jacrev`."""
        if self.m != 3:
            raise ValueError("softmax3_pullback_curl requires m == 3 (Δ₂°)")

        def u_from_theta(theta: torch.Tensor) -> torch.Tensor:
            logits = torch.cat([theta, torch.zeros(1, dtype=theta.dtype, device=theta.device)], dim=0)
            return F.softmax(logits, dim=0)[:2]

        def omega_tilde(theta: torch.Tensor) -> torch.Tensor:
            u = u_from_theta(theta)
            J_phi = torch.func.jacrev(u_from_theta)(theta)  # (2, 2)
            return J_phi.T @ self._omega_fn(u)

        th0 = torch.zeros(2, dtype=torch.float64, device=self.gdev)
        J_tilde = torch.func.jacrev(omega_tilde)(th0)
        Om_tilde = J_tilde.T - J_tilde
        return float(Om_tilde[0, 1].item())

    def closed_loop_work_2d(self, radius: float = 0.15, n_steps: int = 64) -> float:
        """Exact closed-loop work `∮ ω · du` around circle of radius 0.15 around `(1/3, 1/3)`."""
        if self.m != 3:
            raise ValueError("closed_loop_work_2d requires m == 3 (Δ₂°)")
        dt = 2.0 * math.pi / n_steps
        work = 0.0
        for k in range(n_steps):
            t = k * dt
            ct, st = math.cos(t), math.sin(t)
            u_t = torch.tensor(
                [1.0 / 3.0 + radius * ct, 1.0 / 3.0 + radius * st],
                dtype=torch.float64,
                device=self.gdev,
            )
            w = self._omega_fn(u_t)
            work += float((w[0] * (-radius * st) + w[1] * (radius * ct)).item()) * dt
        return work


def _multi_prompt_frobenius_torch(
    f1: _TorchSimplexOneForm,
    f2: _TorchSimplexOneForm,
    u: Sequence[float],
) -> float:
    w1, Om1 = f1.omega_and_domega(u)
    w2, Om2 = f2.omega_and_domega(u)
    wt = 0.5 * (w1 + w2)
    Omt = 0.5 * (Om1 + Om2)
    return float((wt[0] * Omt[1, 2] + wt[1] * Omt[2, 0] + wt[2] * Omt[0, 1]).item())


def _coupled_batch_b2_curl(
    caller: _AdvantageCaller,
    r1_vals: Sequence[float],
    r2_vals: Sequence[float],
    l1_vals: Sequence[float],
    l2_vals: Sequence[float],
) -> float:
    """Exact coupled-batch `B = 2` joint 4D curl `max |Ω_{b1, 2+b2}|` via `torch.func.jacrev`."""
    if not caller.supports_2d or caller.row_independent:
        return 0.0
    m = 3
    g = 2
    dev = caller.device
    gdev = _geom_device(dev)

    t_single = torch.cartesian_prod(torch.arange(m, device=dev), torch.arange(m, device=dev))  # (9, 2)
    idx1 = t_single.unsqueeze(1).expand(9, 9, 2).reshape(81, 2)
    idx2 = t_single.unsqueeze(0).expand(9, 9, 2).reshape(81, 2)

    r1 = torch.tensor(r1_vals, dtype=caller.dtype, device=dev)
    r2 = torch.tensor(r2_vals, dtype=caller.dtype, device=dev)
    l1 = torch.tensor(l1_vals, dtype=caller.dtype, device=dev)
    l2 = torch.tensor(l2_vals, dtype=caller.dtype, device=dev)

    A1_list: list[torch.Tensor] = []
    A2_list: list[torch.Tensor] = []
    with torch.no_grad():
        for k in range(81):
            r_batch = torch.stack([r1[idx1[k]], r2[idx2[k]]], dim=0)  # (2, 2)
            l_batch = torch.stack([l1[idx1[k]], l2[idx2[k]]], dim=0)
            out = caller.eval_coupled_batch(r_batch, l_batch).detach().to(device=gdev, dtype=torch.float64)
            A1_list.append(out[0])
            A2_list.append(out[1])

    A1 = torch.stack(A1_list, dim=0)  # (81, 2)
    A2 = torch.stack(A2_list, dim=0)  # (81, 2)
    idx1_g = idx1.to(gdev)
    idx2_g = idx2.to(gdev)
    idx1_flat = idx1_g.reshape(-1)
    idx2_flat = idx2_g.reshape(-1)
    inv_g = 1.0 / float(g)

    def omega_joint(u: torch.Tensor) -> torch.Tensor:
        u1, u2 = u[:2], u[2:]
        p1 = torch.cat([u1, (1.0 - u1.sum()).unsqueeze(0)], dim=0)
        p2 = torch.cat([u2, (1.0 - u2.sum()).unsqueeze(0)], dim=0)
        p1_tau = p1[idx1_g]  # (81, 2)
        p2_tau = p2[idx2_g]  # (81, 2)
        P1 = p1_tau.prod(dim=1, keepdim=True)
        P2 = p2_tau.prod(dim=1, keepdim=True)
        w1_loo = torch.stack([p1_tau[:, 1], p1_tau[:, 0]], dim=1) * P2
        w2_loo = torch.stack([p2_tau[:, 1], p2_tau[:, 0]], dim=1) * P1
        reff1 = torch.zeros(m, dtype=torch.float64, device=gdev).scatter_add(
            0, idx1_flat, (A1 * w1_loo).reshape(-1) * inv_g
        )
        reff2 = torch.zeros(m, dtype=torch.float64, device=gdev).scatter_add(
            0, idx2_flat, (A2 * w2_loo).reshape(-1) * inv_g
        )
        return torch.cat([reff1[:-1] - reff1[-1], reff2[:-1] - reff2[-1]], dim=0)

    u_pt = torch.tensor([0.2, 0.3, 0.25, 0.35], dtype=torch.float64, device=gdev)
    J = torch.func.jacrev(omega_joint)(u_pt)
    Om = J.T - J
    cross = Om[:2, 2:]
    return float(cross.abs().max().item())


def _coupled_batch_b3_binary_geometry(
    caller: _AdvantageCaller,
) -> tuple[float, float]:
    """Exact coupled-batch `B = 3, G = 2` equal-length binary `{0, 1}` curl & Frobenius 3-form.

    Detects cross-prompt binary batch-whitening obstructions (e.g., REINFORCE++-Baseline and
    TRL `scale_rewards='batch'`), which are strictly Level-2 Frobenius non-integrable at every
    finite batch `B >= 3, G >= 2` even on equal-length binary `{0, 1}` rewards.
    """
    if not caller.supports_2d or caller.row_independent:
        return 0.0, 0.0
    dev = caller.device
    gdev = _geom_device(dev)

    T = torch.cartesian_prod(*[torch.tensor([0, 1], device=dev)] * 6)  # (64, 6)
    R_all = T.reshape(64, 3, 2).to(dtype=caller.dtype)
    L_ones = torch.ones((3, 2), dtype=caller.dtype, device=dev)

    A_list: list[torch.Tensor] = []
    try:
        with torch.no_grad():
            for k in range(64):
                out = caller.eval_coupled_batch(R_all[k], L_ones).detach().to(device=gdev, dtype=torch.float64)
                if out.shape != (3, 2):
                    return 0.0, 0.0
                A_list.append(out)
    except Exception:
        return 0.0, 0.0

    A = torch.stack(A_list, dim=0)  # (64, 3, 2)
    T_g = T.reshape(64, 3, 2).to(device=gdev)

    def omega_b3(p: torch.Tensor) -> torch.Tensor:
        p_exp = p.unsqueeze(0).unsqueeze(-1).expand(64, 3, 2)
        prob_each = torch.where(T_g == 1, p_exp, 1.0 - p_exp)
        P_all = prob_each.reshape(64, 6).prod(dim=1)
        w_parts: list[torch.Tensor] = []
        for b in range(3):
            score_b = torch.where(T_g[:, b, :] == 1, 1.0 / p[b], -1.0 / (1.0 - p[b]))
            w_parts.append((P_all * (A[:, b, :] * score_b).mean(dim=1)).sum())
        return torch.stack(w_parts, dim=0)

    max_curl = 0.0
    best_frob = 0.0
    for pt in ((0.1, 0.5, 0.9), (0.15, 0.4, 0.8)):
        p_t = torch.tensor(pt, dtype=torch.float64, device=gdev)
        w = omega_b3(p_t)
        J = torch.func.jacrev(omega_b3)(p_t)
        Om = J.T - J
        c_val = float(Om.abs().max().item())
        f_val = float((w[0] * Om[1, 2] + w[1] * Om[2, 0] + w[2] * Om[0, 1]).item())
        if c_val > max_curl:
            max_curl = c_val
        if abs(f_val) > abs(best_frob):
            best_frob = f_val
    return max_curl, best_frob


def _select_torch_provenance_and_fix(
    *,
    name: str,
    classification: str,
    multi_cls: str,
    binary_exact: bool,
    frob_g2: float,
    frob_g_target: float,
    batch_coupled_curl: float,
    jackpot_ratio: float,
    length_sensitive: bool,
    bf16_precision_loss: bool,
    atol_curl: float,
    atol_frobenius: float,
) -> tuple[list[str], str]:
    lname = name.lower()
    if (
        classification == LEVEL_0_EXACT
        and multi_cls == LEVEL_0_EXACT
        and batch_coupled_curl <= atol_curl
    ):
        if "keyed_sr" in lname:
            return (
                ["W4_1d_THM_H10_SRUnbiased", "W4_1d_KeyedSRZeroCurl"],
                "Certified exact: THM-H10 counter-keyed SR preserves exact gradient expectation with zero curl.",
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

    refs: list[str] = []
    fix = "Use an exact Level-0 advantage estimator (`exclusive_loo_torch` or `thm_e9_length_advantages_torch`)."

    if batch_coupled_curl > atol_curl:
        refs.append("reinforce_pp_vapo_2501_03262 (coupled-batch cross-prompt whitening curl != 0)")
        fix = (
            "Disable global batch whitening (`scale_rewards='none'` or per-prompt exclusive LOO) "
            "to eliminate cross-prompt curl on heterogeneous batches."
        )

    if classification == LEVEL_1_CONFORMALLY_EXACT:
        refs.append("E9_NonExactOneForm (Schwarz/Clairaut dω = -β ℓ_1 dJ ∧ dE[L] != 0)")
        if multi_cls == LEVEL_2_FROBENIUS_NON_INTEGRABLE:
            refs.append("THM-E9 Multi-Prompt Hopf Limit Cycle (ω_B2 ∧ dω_B2 != 0)")
        fix = "Replace naive length penalty with THM-E9 Theorem LP (`thm_e9_length_advantages_torch`) to restore dω == 0."
    elif classification == LEVEL_2_FROBENIUS_NON_INTEGRABLE:
        if bf16_precision_loss:
            refs.append("W4_1c_BF16RTNFrobeniusNonIntegrable (ω ∧ dω = +503637/16777216)")
            refs.append("W4_1b_BF16RTNGradedCurlObstruction (curl = +1/256, softmax3 = +1/6912)")
            if binary_exact:
                refs.append("W4_1a_GeneralBinaryLOOQuantExact (binary exact)")
            fix = "Keep advantages in FP32 or use THM-H10 counter-keyed SR (`keyed_sr_fp32_to_bf16_torch`)."
        elif abs(frob_g2) > atol_frobenius:
            refs.append("W4_2a_UniversalRegularizedGRPOContactTheorem (graded ω ∧ dω != 0 ∀ε >= 0)")
            if binary_exact:
                refs.append("W4_2b_BinaryGRPO2ExactMiracle (binary exact)")
            fix = (
                "Disable group std-normalization (`normalize_std=False` / `scale_rewards='none'`, Dr. GRPO) "
                "or use `exclusive_loo_torch` (THM-E9 Cor 6)."
            )
        elif abs(frob_g_target) > atol_frobenius:
            refs.append("W4_2a_UniversalRegularizedGRPOContactTheorem")

    if jackpot_ratio < 0.0:
        refs.append(f"Graded Jackpot Sign Reversal (<E[U], grad J>/||grad J||^2 = {jackpot_ratio:.2f})")

    if not refs:
        refs.append("W4_2a_UniversalRegularizedGRPOContactTheorem")
    return refs, fix


# ---------------------------------------------------------------------------
# Public Entrypoint 1: `probe_torch_advantage`
# ---------------------------------------------------------------------------


def probe_torch_advantage(
    fn: Callable[..., torch.Tensor],
    *,
    regime: Literal["graded", "binary"] = "graded",
    dtype: str | torch.dtype = "bfloat16",
    group_size: int = 4,
    eps: float = 1e-6,
    multi_context: bool = True,
    atol_curl: float = 1e-6,
    atol_frobenius: float = 1e-6,
    device: str | torch.device = "cpu",
    name: str | None = None,
    seed: int = 0,
    check_lengths: bool | None = None,
    check_batch_coupling: bool = True,
    exact_bf16_crosscheck: bool = False,
) -> TorchProbeReport:
    """Exact `< 0.5 s` PyTorch autograd Jacobian & Frobenius 3-form probe for advantage estimators."""
    if group_size < 2:
        raise ValueError(f"group_size must be >= 2, got {group_size}")

    t0 = time.perf_counter()
    target_dtype = _resolve_dtype(dtype)
    target_device = _resolve_device(device)
    label = name or getattr(fn, "__name__", "custom_torch_advantage")

    # Evaluate stochastic rounding estimators through their actual 16-bit bit-rounding expectation
    # (no `_expected_advantage_fn` redirect!).
    observed_dtype_override: str | None = None
    if fn is keyed_sr_loo_torch:
        eval_fn: Callable[..., Any] = _make_keyed_sr_loo_torch_expectation_fn(
            dtype=target_dtype, device=target_device
        )
        observed_dtype_override = "torch.bfloat16"
    else:
        seeded_wrap = _maybe_wrap_custom_seeded_torch_fn(fn, dtype=target_dtype, device=target_device)
        eval_fn = seeded_wrap if seeded_wrap is not None else fn
    caller = _AdvantageCaller(
        eval_fn,
        dtype=target_dtype,
        device=target_device,
        eps=eps,
        check_lengths=check_lengths,
    )

    use_orbit = False
    if 4**group_size > 1024:
        use_orbit = _check_permutation_equivariant(caller, group_size=group_size, seed=seed)

    u3_unif = (1.0 / 3.0, 1.0 / 3.0)
    u3_asym = (0.2, 0.3)
    u4_unif = (0.25, 0.25, 0.25)
    u4_asym = (0.15, 0.25, 0.35)

    # 1. Binary simplex test: R = (0, 1, 1), L = (1, 4, 2) on Δ₂° at G=2 and G=group_size
    r_bin3 = (0.0, 1.0, 1.0)
    l_bin3 = (1.0, 4.0, 2.0)
    f_bin_g2 = _TorchSimplexOneForm.build(caller, r_bin3, l_bin3, group_size=2)
    f_bin_gt = (
        f_bin_g2
        if group_size == 2
        else _TorchSimplexOneForm.build(
            caller, r_bin3, l_bin3, group_size=group_size, use_orbit_reduction=use_orbit
        )
    )
    bin_curls = [
        float(f_bin_g2.omega_and_domega(u3_unif)[1][0, 1].item()),
        float(f_bin_g2.omega_and_domega(u3_asym)[1][0, 1].item()),
        float(f_bin_gt.omega_and_domega(u3_unif)[1][0, 1].item()),
        float(f_bin_gt.omega_and_domega(u3_asym)[1][0, 1].item()),
    ]
    single_bin_curl = max(bin_curls, key=abs)
    bin_curl = single_bin_curl
    binary_exact = abs(single_bin_curl) <= atol_curl

    # 2. Graded 3-level simplex Δ₂°: R = (0, 1, 3), L = (1, 4, 2)
    r3 = (0.0, 1.0, 3.0)
    l3 = (1.0, 4.0, 2.0)
    f3_g2 = _TorchSimplexOneForm.build(caller, r3, l3, group_size=2)
    f3_gt = (
        f3_g2
        if group_size == 2
        else _TorchSimplexOneForm.build(caller, r3, l3, group_size=group_size, use_orbit_reduction=use_orbit)
    )
    c3_g2_u = float(f3_g2.omega_and_domega(u3_unif)[1][0, 1].item())
    c3_g2_a = float(f3_g2.omega_and_domega(u3_asym)[1][0, 1].item())
    c3_g2 = c3_g2_u if abs(c3_g2_u) > atol_curl else c3_g2_a

    c3_gt_u = float(f3_gt.omega_and_domega(u3_unif)[1][0, 1].item())
    c3_gt_a = float(f3_gt.omega_and_domega(u3_asym)[1][0, 1].item())
    c3_gt = c3_gt_u if abs(c3_gt_u) > atol_curl else c3_gt_a
    pullback_gt = f3_gt.softmax3_pullback_curl()
    loop_gt = f3_gt.closed_loop_work_2d()

    # 3. Graded 4-level simplex Δ₃°: R = (0, 1, 3, 7), L = (1, 4, 2, 5)
    r4 = (0.0, 1.0, 3.0, 7.0)
    l4 = (1.0, 4.0, 2.0, 5.0)
    f4_g2 = _TorchSimplexOneForm.build(caller, r4, l4, group_size=2)
    f4_gt = (
        f4_g2
        if group_size == 2
        else _TorchSimplexOneForm.build(caller, r4, l4, group_size=group_size, use_orbit_reduction=use_orbit)
    )
    frob_g2_u = f4_g2.frobenius_3form(u4_unif)
    frob_g2_a = f4_g2.frobenius_3form(u4_asym)
    frob_g2 = frob_g2_u if abs(frob_g2_u) > atol_frobenius else frob_g2_a

    frob_gt_u = f4_gt.frobenius_3form(u4_unif)
    frob_gt_a = f4_gt.frobenius_3form(u4_asym)
    frob_gt = frob_gt_u if abs(frob_gt_u) > atol_frobenius else frob_gt_a

    max_curl4 = max(
        float(f4_g2.omega_and_domega(u4_unif)[1].abs().max().item()),
        float(f4_g2.omega_and_domega(u4_asym)[1].abs().max().item()),
        float(f4_gt.omega_and_domega(u4_unif)[1].abs().max().item()),
        float(f4_gt.omega_and_domega(u4_asym)[1].abs().max().item()),
    )

    # 4a. Multi-prompt B=2 shared-parameter Frobenius (ALP / DDCA Hopf cycle detector)
    mp_frob = 0.0
    if multi_context:
        r4_p2 = (0.0, 1.0, 2.0, 5.0)
        l4_p2 = (5.0, 1.0, 3.0, 2.0)
        f4_g2_p2 = _TorchSimplexOneForm.build(caller, r4_p2, l4_p2, group_size=2)
        f4_gt_p2 = (
            f4_g2_p2
            if group_size == 2
            else _TorchSimplexOneForm.build(
                caller, r4_p2, l4_p2, group_size=group_size, use_orbit_reduction=use_orbit
            )
        )
        mp_candidates = [
            _multi_prompt_frobenius_torch(f4_g2, f4_g2_p2, u4_unif),
            _multi_prompt_frobenius_torch(f4_g2, f4_g2_p2, u4_asym),
            _multi_prompt_frobenius_torch(f4_gt, f4_gt_p2, u4_unif),
            _multi_prompt_frobenius_torch(f4_gt, f4_gt_p2, u4_asym),
        ]
        mp_frob = next((v for v in mp_candidates if abs(v) > atol_frobenius), 0.0)

    # 4b. Coupled-batch B=2 joint 4D curl & B=3 binary Frobenius (REINFORCE++ / REINFORCE++-Baseline / TRL batch)
    batch_coupled = 0.0
    binary_batch_coupled = 0.0
    binary_batch_frob = 0.0
    if check_batch_coupling and caller.supports_2d and not caller.row_independent:
        batch_coupled = _coupled_batch_b2_curl(
            caller, (0.0, 1.0, 3.0), (0.0, 2.0, 5.0), (1.0, 4.0, 2.0), (3.0, 1.0, 2.0)
        )
        b3_bin_curl, b3_bin_frob = _coupled_batch_b3_binary_geometry(caller)
        binary_batch_coupled = b3_bin_curl
        binary_batch_frob = b3_bin_frob
        if regime.lower() == "binary" or caller.length_sensitive:
            b2_bin_curl = _coupled_batch_b2_curl(
                caller, (0.0, 1.0, 1.0), (0.0, 1.0, 1.0), (1.0, 4.0, 2.0), (3.0, 1.0, 2.0)
            )
            binary_batch_coupled = max(binary_batch_coupled, b2_bin_curl)
        batch_coupled = max(batch_coupled, binary_batch_coupled)
        if abs(binary_batch_coupled) > abs(bin_curl):
            bin_curl = binary_batch_coupled
        binary_exact = (abs(bin_curl) <= atol_curl) and (abs(binary_batch_frob) <= atol_frobenius)
        if abs(mp_frob) <= atol_frobenius and abs(binary_batch_frob) > atol_frobenius:
            mp_frob = binary_batch_frob

    # 5. Canonical Safe-vs-Jackpot ascent projection (0.49 vs 10 @ 5%, q = 0.5, canonical G = 4)
    safe_r, jackpot_r, jackpot_p, q_prob = 0.49, 10.0, 0.05, 0.5
    try:
        f_jp = _TorchSimplexOneForm.build(caller, (safe_r, jackpot_r, 0.0), (1.0, 1.0, 1.0), group_size=4)
    except Exception:
        f_jp = _TorchSimplexOneForm.build(
            caller, (safe_r, jackpot_r, 0.0), (1.0, 1.0, 1.0), group_size=group_size, use_orbit_reduction=use_orbit
        )
    p_jp = (1.0 - q_prob, jackpot_p * q_prob, (1.0 - jackpot_p) * q_prob)
    reff_jp = f_jp.effective_rewards(p_jp)
    eu_q = float((jackpot_p * reff_jp[1] + (1.0 - jackpot_p) * reff_jp[2] - reff_jp[0]).item())
    dj_q = (jackpot_p * jackpot_r) - safe_r
    jackpot_ratio = eu_q / dj_q

    # 6. Classification & BF16 diagnostics
    single_max_curl = max(abs(c3_g2), abs(c3_gt), max_curl4, abs(single_bin_curl))
    max_curl = max(single_max_curl, batch_coupled)
    max_frob = max(abs(frob_g2), abs(frob_gt))

    if single_max_curl <= atol_curl:
        classification = LEVEL_0_EXACT
    elif max_frob <= atol_frobenius:
        classification = LEVEL_1_CONFORMALLY_EXACT
    else:
        classification = LEVEL_2_FROBENIUS_NON_INTEGRABLE

    if (
        classification == LEVEL_2_FROBENIUS_NON_INTEGRABLE
        or abs(mp_frob) > atol_frobenius
        or abs(binary_batch_frob) > atol_frobenius
    ):
        multi_cls = LEVEL_2_FROBENIUS_NON_INTEGRABLE
    elif classification == LEVEL_1_CONFORMALLY_EXACT or batch_coupled > atol_curl:
        multi_cls = LEVEL_1_CONFORMALLY_EXACT
    else:
        multi_cls = LEVEL_0_EXACT

    observed_dtype_final = observed_dtype_override or caller.observed_dtype
    bf16_upcast_safe = target_dtype == torch.bfloat16 and observed_dtype_final in (
        "torch.float32",
        "torch.float64",
    )
    bf16_precision_loss = False
    if target_dtype == torch.bfloat16 and not bf16_upcast_safe and single_max_curl > atol_curl:
        # Compare against FP32 evaluation on Δ₂° to isolate BF16 precision-induced curl
        try:
            fp32_caller = _AdvantageCaller(
                eval_fn, dtype=torch.float32, device=target_device, eps=eps, check_lengths=check_lengths
            )
            f3_fp32 = _TorchSimplexOneForm.build(
                fp32_caller, r3, l3, group_size=group_size, use_orbit_reduction=use_orbit
            )
            c3_fp32 = max(
                abs(float(f3_fp32.omega_and_domega(u3_unif)[1][0, 1].item())),
                abs(float(f3_fp32.omega_and_domega(u3_asym)[1][0, 1].item())),
            )
            bf16_precision_loss = c3_fp32 <= atol_curl
        except Exception:
            bf16_precision_loss = False

    exact_crosscheck_payload: dict[str, Any] | None = None
    if exact_bf16_crosscheck and target_dtype == torch.bfloat16:
        p3_unif_q = (Fraction(1, 3), Fraction(1, 3), Fraction(1, 3))
        p3_asym_q = (Fraction(1, 5), Fraction(3, 10), Fraction(1, 2))
        p4_unif_q = (Fraction(1, 4), Fraction(1, 4), Fraction(1, 4), Fraction(1, 4))

        _, bin_curl_u_mat, _ = f_bin_gt.exact_rational_omega_domega(p3_unif_q)
        _, bin_curl_a_mat, _ = f_bin_gt.exact_rational_omega_domega(p3_asym_q)
        bin_curl_q = max((bin_curl_u_mat[0][1], bin_curl_a_mat[0][1]), key=abs)

        _, c3_u_mat, _ = f3_gt.exact_rational_omega_domega(p3_unif_q)
        c3_q = c3_u_mat[0][1]
        pb_q = c3_q * Fraction(1, 27)  # exact det J_softmax3(0, 0) == 1/27

        _, _, frob4_q = f4_gt.exact_rational_omega_domega(p4_unif_q)
        assert frob4_q is not None

        def _fmt_frac(val: Fraction) -> str:
            return str(val.numerator) if val.denominator == 1 else f"{val.numerator}/{val.denominator}"

        ref_bf16 = audit_bf16_rtn_graded_loo()
        max_ag_vs_q_err = max(
            abs(float(c3_q) - c3_gt_u),
            abs(float(pb_q) - pullback_gt),
            abs(float(frob4_q) - frob_gt_u),
        )
        exact_crosscheck_payload = {
            "binary_curl_exact": _fmt_frac(bin_curl_q),
            "simplex3_curl_exact": _fmt_frac(c3_q),
            "softmax3_pullback_curl_exact": _fmt_frac(pb_q),
            "frobenius_exact": _fmt_frac(frob4_q),
            "max_autograd_vs_rational_err": max_ag_vs_q_err,
            "reference_bf16_rtn_loo": {
                "binary_curl_exact": ref_bf16.binary_curl_exact,
                "fin3_simplex_curl_exact": ref_bf16.fin3_simplex_curl_exact,
                "fin3_softmax3_pullback_curl_exact": ref_bf16.fin3_softmax3_pullback_curl_exact,
                "fin4_frobenius_exact": ref_bf16.fin4_frobenius_exact,
            },
            "matches_bf16_rtn_loo_reference": (
                _fmt_frac(bin_curl_q) == ref_bf16.binary_curl_exact
                and _fmt_frac(c3_q) == ref_bf16.fin3_simplex_curl_exact
                and _fmt_frac(pb_q) == ref_bf16.fin3_softmax3_pullback_curl_exact
                and _fmt_frac(frob4_q) == ref_bf16.fin4_frobenius_exact
            ),
        }

    diff_mode = "exact_rational_crosscheck" if (exact_crosscheck_payload is not None) else "autograd_jacrev"

    if regime.lower() == "binary":
        blocking = (not binary_exact) or (check_batch_coupling and binary_batch_coupled > atol_curl)
    else:
        blocking = (
            (classification != LEVEL_0_EXACT)
            or (multi_context and multi_cls != LEVEL_0_EXACT)
            or (check_batch_coupling and batch_coupled > atol_curl)
            or (jackpot_ratio < 0.0)
        )

    provenance, fix_hint = _select_torch_provenance_and_fix(
        name=label,
        classification=classification,
        multi_cls=multi_cls,
        binary_exact=binary_exact,
        frob_g2=frob_g2,
        frob_g_target=frob_gt,
        batch_coupled_curl=batch_coupled,
        jackpot_ratio=jackpot_ratio,
        length_sensitive=caller.length_sensitive,
        bf16_precision_loss=bf16_precision_loss,
        atol_curl=atol_curl,
        atol_frobenius=atol_frobenius,
    )

    zero_sum_viol = max(f3_g2.zero_sum_max_violation, f3_gt.zero_sum_max_violation)
    elapsed = time.perf_counter() - t0

    return TorchProbeReport(
        name=label,
        dtype=str(target_dtype),
        device=str(target_device),
        group_size=group_size,
        regime=regime.lower(),
        classification=classification,
        multi_prompt_classification=multi_cls,
        binary_exact=binary_exact,
        binary_curl=bin_curl,
        simplex3_curl_g2=c3_g2,
        simplex3_curl_g_target=c3_gt,
        softmax3_pullback_curl=pullback_gt,
        closed_loop_work=loop_gt,
        simplex4_max_curl=max_curl4,
        frobenius_g2=frob_g2,
        frobenius_g_target=frob_gt,
        multi_prompt_frobenius=mp_frob,
        batch_coupled_curl=batch_coupled,
        max_curl=max_curl,
        max_frobenius=max_frob,
        jackpot_ascent_ratio=jackpot_ratio,
        jackpot_reverses_ascent=(jackpot_ratio < 0.0),
        length_sensitive=caller.length_sensitive,
        blocking=blocking,
        differentiation_mode=diff_mode,
        zero_sum_max_violation=zero_sum_viol,
        output_dtype_observed=observed_dtype_final,
        bf16_precision_loss_detected=bf16_precision_loss,
        bf16_upcast_safe=bf16_upcast_safe,
        runtime_seconds=elapsed,
        lean_provenance=provenance,
        fix_hint=fix_hint,
        exact_rational_crosscheck=exact_crosscheck_payload,
    )


# ---------------------------------------------------------------------------
# Public Entrypoint 2: `probe_torch_loss` (Algorithm B: Leibniz + FD4 + Off-Policy)
# ---------------------------------------------------------------------------


class _LossCaller:
    """Auto-detects Signature A (bandit/group) vs Signature B (sequence/mask) PyTorch losses."""

    def __init__(
        self,
        loss_fn: Callable[..., torch.Tensor],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.loss_fn = loss_fn
        self.dtype = dtype
        self.device = device
        self.is_seq_mask = False
        self.seq_adv_2d = False
        self.accepts_lengths = False
        self.batched_scale: float | None = None  # None -> per-row loop, else multiply batched loss by N*scale
        self._detect()

    def _detect(self) -> None:
        try:
            sig = inspect.signature(self.loss_fn)
            pnames = [p.lower() for p in sig.parameters]
            pos_count = sum(
                1
                for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            )
        except (TypeError, ValueError):
            pnames = []
            pos_count = 3

        mask_names = {"mask", "response_mask", "action_mask", "attention_mask"}
        if any(n in mask_names for n in pnames):
            self.is_seq_mask = True
        elif "lengths" in pnames:
            self.accepts_lengths = True

        # Dry-run Signature B detection if mask name matched OR 4-arg call works with mask.
        # Use non-square (2, 3) tensors so 1D (2,) advantages cannot accidentally broadcast
        # against (2, 2) token-level tensors when the loss expects 2D (B, L) advantages.
        if self.is_seq_mask or pos_count >= 4:
            lp_2d = torch.tensor(
                [[-0.7, -0.7, -0.6], [-0.5, -0.9, -0.4]],
                dtype=self.dtype,
                device=self.device,
                requires_grad=True,
            )
            old_2d = lp_2d.detach().clone()
            mask_2d = torch.ones_like(old_2d)
            adv_1d = torch.tensor([1.0, -1.0], dtype=self.dtype, device=self.device)
            adv_2d = torch.tensor(
                [[1.0, 1.0, 1.0], [-1.0, -1.0, -1.0]],
                dtype=self.dtype,
                device=self.device,
            )
            if not self.accepts_lengths:
                for is_2d_adv, adv_try in ((False, adv_1d), (True, adv_2d)):
                    try:
                        out = self.loss_fn(lp_2d, old_2d, adv_try, mask_2d)
                        if isinstance(out, torch.Tensor) and out.ndim == 0:
                            (g,) = torch.autograd.grad(out, lp_2d, allow_unused=True)
                            if g is not None:
                                self.is_seq_mask = True
                                self.seq_adv_2d = is_2d_adv
                                break
                    except Exception:
                        continue

        # Detect whether Signature A supports fast row-independent batching (N, G)
        if not self.is_seq_mask:
            lp_2 = torch.tensor(
                [[-1.1, -1.2, -1.0, -1.3], [-0.9, -1.4, -1.2, -1.1]],
                dtype=self.dtype,
                device=self.device,
                requires_grad=True,
            )
            old_2 = lp_2.detach().clone()
            r_2 = torch.tensor([[0.0, 1.0, 3.0, 7.0], [0.0, 2.0, 1.0, 5.0]], dtype=self.dtype, device=self.device)
            l_2 = torch.tensor([[1.0, 4.0, 2.0, 5.0], [5.0, 1.0, 3.0, 2.0]], dtype=self.dtype, device=self.device)
            try:
                out_b = self._call_a(lp_2, old_2, r_2, l_2)
                (g_b,) = torch.autograd.grad(out_b, lp_2)
                g_rows = []
                for k in range(2):
                    lpk = lp_2[k].detach().clone().requires_grad_(True)
                    ok = self._call_a(lpk, old_2[k], r_2[k], l_2[k])
                    (gk,) = torch.autograd.grad(ok, lpk)
                    g_rows.append(gk)
                g_s = torch.stack(g_rows, dim=0)
                tol = 2e-2 if self.dtype in (torch.bfloat16, torch.float16) else 1e-5
                if g_s.abs().max().item() > 1e-9:
                    if torch.allclose(g_b.double(), g_s.double(), atol=tol, rtol=1e-4):
                        self.batched_scale = 0.0  # sum-reduced over rows (scale = 1.0)
                    elif torch.allclose((2.0 * g_b).double(), g_s.double(), atol=tol, rtol=1e-4):
                        self.batched_scale = 1.0  # mean-reduced over rows (scale = float(N))
            except Exception:
                self.batched_scale = None

    def _call_a(
        self,
        lp: torch.Tensor,
        old_lp: torch.Tensor,
        r: torch.Tensor,
        l: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.accepts_lengths and l is not None:
            return self.loss_fn(lp, old_lp, r, l)
        return self.loss_fn(lp, old_lp, r)

    def _call_b(
        self,
        lp: torch.Tensor,
        old_lp: torch.Tensor,
        adv: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.seq_adv_2d and adv.ndim == 1:
            adv = adv.unsqueeze(-1).expand_as(lp)
        elif (not self.seq_adv_2d) and adv.ndim == 2:
            adv = adv[:, 0]
        return self.loss_fn(lp, old_lp, adv, mask)

    def _seq_mask_tensors(
        self,
        R: torch.Tensor,
        L: torch.Tensor | None,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build variable-length `(mask_n, inv_lens, adv_n)` matching `L` for Signature B losses.

        Constructs `mask_n[k, i, :L_i] = 1.0` over `L_max = max(L)` and scales per-token log-probs
        by `1 / L_i` so the sequence log-prob sum equals `lp[k, i]` while per-token `1 / |o_i|`
        averaging receives the true variable lengths `L_i`. Advantages are exact Level-0
        group-centered (`R - mean(R)`) so length-free constant-divisor losses remain Level-0 exact
        while `1 / |o_i|` and `1 / sum_j |o_j|` aggregations expose their true contact curl.
        """
        lens = L.round().long().clamp(min=1) if L is not None else torch.ones_like(R, dtype=torch.long)
        l_max = int(lens.max().item())
        mask_n = (torch.arange(l_max, device=device).view(1, 1, l_max) < lens.unsqueeze(-1)).to(dtype=dtype)
        inv_lens = (1.0 / lens.to(dtype=dtype)).unsqueeze(-1) * mask_n
        adv_base = R - R.mean(dim=-1, keepdim=True)
        adv_n = (adv_base.unsqueeze(-1) * mask_n) if self.seq_adv_2d else adv_base
        return mask_n, inv_lens, adv_n

    def per_tuple_loss_sum(
        self,
        lp: torch.Tensor,
        old_lp: torch.Tensor,
        R: torch.Tensor,
        L: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute exact sum_k L(tau_k) for `(N, G)` table of rollouts."""
        n, g = R.shape
        if self.is_seq_mask:
            mask_n, inv_lens, adv_n = self._seq_mask_tensors(R, L, dtype=lp.dtype, device=lp.device)
            lp_tok = lp.unsqueeze(-1) * inv_lens
            old_tok = old_lp.unsqueeze(-1) * inv_lens
            try:
                per_row = torch.vmap(self._call_b)(lp_tok, old_tok, adv_n, mask_n)
                return per_row.sum()
            except Exception:
                losses = [
                    self._call_b(lp_tok[k], old_tok[k], adv_n[k], mask_n[k])
                    for k in range(n)
                ]
                return torch.stack(losses).sum()

        if self.batched_scale is not None:
            raw = self._call_a(lp, old_lp, R, L)
            return raw * float(n) if self.batched_scale == 1.0 else raw

        try:
            if self.accepts_lengths and L is not None:
                return torch.vmap(self._call_a)(lp, old_lp, R, L).sum()
            return torch.vmap(lambda a, b, c: self._call_a(a, b, c, None))(lp, old_lp, R).sum()
        except Exception:
            losses = [
                self._call_a(lp[k], old_lp[k], R[k], L[k] if L is not None else None)
                for k in range(n)
            ]
            return torch.stack(losses).sum()

    def detect_non_diff_ops(self) -> bool:
        """2-point directional AD-vs-FD consistency check detecting `.detach()`, `clamp`, `bfloat16`, `topk`."""
        if self.dtype in (torch.bfloat16, torch.float16):
            return True

        check_dtype = torch.float64 if self.dtype == torch.float64 else torch.float32
        h = 1e-4 if check_dtype == torch.float64 else 1e-3
        dev = self.device
        deltas = (0.0, math.log(1.1), math.log(1.2), math.log(1.28), 0.35)

        if self.is_seq_mask:
            lp0 = torch.tensor([[-0.7, -0.8, -0.6, -0.9], [-0.9, -0.5, -0.8, -0.7]], dtype=check_dtype, device=dev)
            v = torch.tensor([[0.5, -0.5, 0.5, -0.5], [-0.5, 0.5, -0.5, 0.5]], dtype=check_dtype, device=dev)
            adv = torch.tensor([1.0, -0.5], dtype=check_dtype, device=dev)
            mask = torch.ones_like(lp0)
            for delta in deltas:
                old_lp = lp0 - delta

                def g_b(x: torch.Tensor) -> torch.Tensor:
                    return torch.func.grad(lambda z: -self._call_b(z, old_lp, adv, mask))(x).reshape(-1)

                try:
                    J = torch.func.jacrev(g_b)(lp0)
                    ad_dir = (J.reshape(-1, lp0.numel()) @ v.reshape(-1))
                    fd_dir = (g_b(lp0 + h * v) - g_b(lp0 - h * v)) / (2.0 * h)
                    err = float((ad_dir - fd_dir).abs().max().item())
                    scale = 1.0 + float(J.abs().max().item())
                    if err > 1e-3 * scale:
                        return True
                except Exception:
                    return True
            return False

        r = torch.tensor([0.0, 1.0, 3.0, 7.0], dtype=check_dtype, device=dev)
        l = torch.tensor([1.0, 4.0, 2.0, 5.0], dtype=check_dtype, device=dev)
        lp0 = torch.tensor([-1.2, -1.5, -1.3, -1.6], dtype=check_dtype, device=dev)
        v = torch.tensor([0.5, -0.5, 0.5, -0.5], dtype=check_dtype, device=dev)
        for delta in deltas:
            old_lp = lp0 - delta

            def g_a(x: torch.Tensor) -> torch.Tensor:
                return torch.func.grad(lambda z: -self._call_a(z, old_lp, r, l))(x)

            try:
                J = torch.func.jacrev(g_a)(lp0)
                ad_dir = J @ v
                fd_dir = (g_a(lp0 + h * v) - g_a(lp0 - h * v)) / (2.0 * h)
                err = float((ad_dir - fd_dir).abs().max().item())
                scale = 1.0 + float(J.abs().max().item())
                if err > 1e-3 * scale:
                    return True
            except Exception:
                return True
        return False


def _loss_simplex_geometry(
    lcaller: _LossCaller,
    r_vals: Sequence[float],
    l_vals: Sequence[float] | None,
    group_size: int,
    theta_pt: Sequence[float],
    *,
    force_fd4: bool,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Evaluate exact simplex-coordinate `(ω(u), Ω(u))` via Leibniz product-rule split.

    Returns `(omega_u, Omega_u, used_fd4)`.
    """
    m = len(r_vals)
    d = m - 1
    dev = lcaller.device
    gdev = _geom_device(dev)
    dtype = lcaller.dtype

    T = torch.cartesian_prod(*[torch.arange(m, device=dev)] * group_size)
    if T.ndim == 1:
        T = T.unsqueeze(1)
    r_vec = torch.tensor(r_vals, dtype=dtype, device=dev)
    R = r_vec[T]
    L = (
        torch.tensor(l_vals, dtype=dtype, device=dev)[T]
        if l_vals is not None
        else torch.ones_like(R)
    )

    theta64 = torch.tensor(theta_pt, dtype=torch.float64, device=gdev)
    logits64 = torch.cat([theta64, torch.zeros(1, dtype=torch.float64, device=gdev)], dim=0)
    p64 = F.softmax(logits64, dim=0)  # (m,)
    T_g = T.to(gdev)
    P_tau = p64[T_g].prod(dim=1)  # (N,)

    # Exact score matrix S[a, j] = ∂(log π(a))/∂θ_j = δ_{a, j} - p_j
    eye_md = torch.zeros((m, d), dtype=torch.float64, device=gdev)
    eye_md[:d, :d] = torch.eye(d, dtype=torch.float64, device=gdev)
    S = eye_md - p64[:d].unsqueeze(0)  # (m, d)
    S_T = S[T_g]  # (N, G, d)
    score_tau = S_T.sum(dim=1)  # (N, d)

    def eval_g_lp_no_graph(th64: torch.Tensor) -> torch.Tensor:
        lg = torch.cat([th64.to(dev), torch.zeros(1, dtype=torch.float64, device=dev)], dim=0)
        lpi = F.log_softmax(lg, dim=0).to(dtype)
        lp = lpi[T].detach().clone().requires_grad_(True)
        old_lp = lpi[T].detach().clone()
        tot = lcaller.per_tuple_loss_sum(lp, old_lp, R, L)
        (glp,) = torch.autograd.grad(tot, lp, create_graph=False)
        return (-glp).detach().to(device=gdev, dtype=torch.float64)

    def expected_g_weighted_no_graph(th64: torch.Tensor) -> torch.Tensor:
        lg = torch.cat([th64, torch.zeros(1, dtype=torch.float64, device=gdev)], dim=0)
        p_loc = F.softmax(lg, dim=0)
        eye_loc = torch.zeros((m, d), dtype=torch.float64, device=gdev)
        eye_loc[:d, :d] = torch.eye(d, dtype=torch.float64, device=gdev)
        S_loc = eye_loc - p_loc[:d].unsqueeze(0)
        G_lp = eval_g_lp_no_graph(th64)
        g_tau_loc = (G_lp.unsqueeze(-1) * S_loc[T_g]).sum(dim=1)
        return (P_tau.unsqueeze(-1) * g_tau_loc).sum(dim=0)

    G_lp0 = eval_g_lp_no_graph(theta64)  # (N, G)
    g_tau0 = (G_lp0.unsqueeze(-1) * S_T).sum(dim=1)  # (N, d)
    omega_theta = (P_tau.unsqueeze(-1) * g_tau0).sum(dim=0)  # (d,)

    # Term I: ALWAYS exact analytical in float64
    # J[j, i] = ∂_{θ_i} ω_j(θ)
    J_I = torch.einsum("n,ni,nj->ji", P_tau, score_tau, g_tau0)

    # Term II: try exact autograd jacrev unless force_fd4 (non_diff_ops or bfloat16)
    used_fd4 = force_fd4
    J_II: torch.Tensor | None = None

    if not force_fd4:
        try:
            P_w = P_tau.to(device=dev, dtype=dtype)
            if lcaller.is_seq_mask:
                mask_n, inv_lens, adv_n = lcaller._seq_mask_tensors(R, L, dtype=dtype, device=dev)
            else:
                mask_n = None
                inv_lens = None
                adv_n = None

            def expected_g_ad(th: torch.Tensor) -> torch.Tensor:
                lg = torch.cat([th, torch.zeros(1, dtype=th.dtype, device=th.device)], dim=0)
                lpi = F.log_softmax(lg, dim=0)

                # Inner grad only wrt t1 = th, keeping old_lp = lpi(th) constant inside inner grad
                def inner_obj(t1: torch.Tensor) -> torch.Tensor:
                    lg1 = torch.cat([t1, torch.zeros(1, dtype=t1.dtype, device=t1.device)], dim=0)
                    lpi1 = F.log_softmax(lg1, dim=0)
                    lp1 = lpi1[T]
                    old_lp1 = lpi[T]
                    if lcaller.is_seq_mask:
                        assert mask_n is not None and inv_lens is not None and adv_n is not None
                        per_row = torch.vmap(lcaller._call_b)(
                            lp1.unsqueeze(-1) * inv_lens,
                            old_lp1.unsqueeze(-1) * inv_lens,
                            adv_n,
                            mask_n,
                        )
                        return -(P_w * per_row).sum()
                    if lcaller.accepts_lengths and l_vals is not None:
                        per_row = torch.vmap(lcaller._call_a)(lp1, old_lp1, R, L)
                    else:
                        per_row = torch.vmap(lambda a, b, c: lcaller._call_a(a, b, c, None))(lp1, old_lp1, R)
                    return -(P_w * per_row).sum()

                return torch.func.grad(inner_obj)(th)

            th_ad = theta64.to(device=dev, dtype=dtype)
            J_II_raw = torch.func.jacrev(expected_g_ad)(th_ad).to(device=gdev, dtype=torch.float64)

            # 2-point directional consistency check on Term II
            v_dir = torch.arange(1, d + 1, dtype=torch.float64, device=gdev)
            v_dir = v_dir / v_dir.norm()
            h_chk = 1e-4 if dtype == torch.float64 else 1e-3
            fd_v = (
                expected_g_weighted_no_graph(theta64 + h_chk * v_dir)
                - expected_g_weighted_no_graph(theta64 - h_chk * v_dir)
            ) / (2.0 * h_chk)
            ad_v = J_II_raw @ v_dir
            err_v = float((ad_v - fd_v).abs().max().item())
            scale_v = 1.0 + float(J_II_raw.abs().max().item())
            if err_v <= 1e-3 * scale_v:
                J_II = J_II_raw
            else:
                used_fd4 = True
        except Exception:
            used_fd4 = True

    if J_II is None:
        used_fd4 = True
        if dtype in (torch.bfloat16, torch.float16):
            # Exact analytical score Hessian for Term IIa (captures BF16 G_lp without FD jitter!)
            H_score = -(p64[:d].unsqueeze(1) * (torch.eye(d, dtype=torch.float64, device=gdev) - p64[:d].unsqueeze(0)))
            J_II = (P_tau * G_lp0.sum(dim=1)).sum() * H_score
            # Also check in FP32 whether G_lp itself varies smoothly with theta (Term IIb)
            try:
                fp32_lc = _LossCaller(lcaller.loss_fn, dtype=torch.float32, device=dev)
                r32 = torch.tensor(r_vals, dtype=torch.float32, device=dev)[T]
                l32 = (
                    torch.tensor(l_vals, dtype=torch.float32, device=dev)[T]
                    if l_vals is not None
                    else torch.ones_like(r32)
                )

                def eval_glp32(th64: torch.Tensor) -> torch.Tensor:
                    lg = torch.cat([th64.to(dev), torch.zeros(1, dtype=torch.float64, device=dev)], dim=0)
                    lpi = F.log_softmax(lg, dim=0).to(torch.float32)
                    lp = lpi[T].detach().clone().requires_grad_(True)
                    old_lp = lpi[T].detach().clone()
                    tot = fp32_lc.per_tuple_loss_sum(lp, old_lp, r32, l32)
                    (glp,) = torch.autograd.grad(tot, lp, create_graph=False)
                    return (-glp).detach().to(device=gdev, dtype=torch.float64)

                h_bf = 1e-3
                cols_iib = []
                for i in range(d):
                    ei = torch.zeros(d, dtype=torch.float64, device=gdev)
                    ei[i] = 1.0
                    dG_di = (
                        -eval_glp32(theta64 + 2.0 * h_bf * ei)
                        + 8.0 * eval_glp32(theta64 + h_bf * ei)
                        - 8.0 * eval_glp32(theta64 - h_bf * ei)
                        + eval_glp32(theta64 - 2.0 * h_bf * ei)
                    ) / (12.0 * h_bf)
                    cols_iib.append((P_tau.unsqueeze(-1) * (dG_di.unsqueeze(-1) * S_T).sum(dim=1)).sum(dim=0))
                J_II = J_II + torch.stack(cols_iib, dim=1)
            except Exception:
                pass
        else:
            # 4th-order central finite differences on Term II
            h = 1e-4 if dtype == torch.float64 else 1e-3
            cols = []
            for i in range(d):
                ei = torch.zeros(d, dtype=torch.float64, device=gdev)
                ei[i] = 1.0
                col = (
                    -expected_g_weighted_no_graph(theta64 + 2.0 * h * ei)
                    + 8.0 * expected_g_weighted_no_graph(theta64 + h * ei)
                    - 8.0 * expected_g_weighted_no_graph(theta64 - h * ei)
                    + expected_g_weighted_no_graph(theta64 - 2.0 * h * ei)
                ) / (12.0 * h)
                cols.append(col)
            J_II = torch.stack(cols, dim=1)  # J[j, i] = ∂_i ω_j

    J_theta = J_I + J_II
    Om_theta = J_theta.T - J_theta

    # Push forward from logit θ-coordinates to simplex u-coordinates via exact softmax Jacobian M:
    # M[a, b] = ∂p_a / ∂θ_b = p_a (δ_{ab} - p_b), so ω_u = M^{-T} ω_θ, Ω_u = M^{-T} Ω_θ M^{-1}.
    M = p64[:d].unsqueeze(1) * (torch.eye(d, dtype=torch.float64, device=gdev) - p64[:d].unsqueeze(0))
    M_inv = torch.linalg.inv(M)
    omega_u = M_inv.T @ omega_theta
    Om_u = M_inv.T @ Om_theta @ M_inv
    return omega_u, Om_u, used_fd4


def _off_policy_is_audit(
    lcaller: _LossCaller,
    *,
    off_policy_shift: float,
    seq_length: int,
) -> tuple[float, float, float]:
    """Compute exact `(E_old[w], jensen_deficit = 1 - E_old[w], grad_bias_norm)` on `L`-token sequences."""
    dev = lcaller.device
    dtype = lcaller.dtype
    L = max(2, int(seq_length))

    if lcaller.is_seq_mask:
        # Exact enumeration over {0, 1}^L sequences (2^L = 16 for L = 4)
        seqs = torch.cartesian_prod(*[torch.tensor([0, 1], device=dev)] * L)  # (2^L, L)
        n_seq = seqs.shape[0]
        base_z = torch.linspace(-0.4, 0.3, L, dtype=torch.float64, device=dev)
        z_old = base_z
        z_new = base_z + float(off_policy_shift)

        lp_old_0 = F.logsigmoid(-z_old)
        lp_old_1 = F.logsigmoid(z_old)
        lp_new_0 = F.logsigmoid(-z_new)
        lp_new_1 = F.logsigmoid(z_new)

        lp_old_64 = torch.where(seqs == 1, lp_old_1, lp_old_0)
        lp_new_64 = torch.where(seqs == 1, lp_new_1, lp_new_0)
        P_old = lp_old_64.sum(dim=-1).exp()  # (2^L,)
        P_new = lp_new_64.sum(dim=-1).exp()  # (2^L,)

        lp_old_t = lp_old_64.to(dtype)
        mask = torch.ones((n_seq, L), dtype=dtype, device=dev)
        adv_unit = torch.ones((n_seq,), dtype=dtype, device=dev)

        def eval_seq_grads(adv_in: torch.Tensor, use_old: bool) -> torch.Tensor:
            lp_in = lp_new_64.to(dtype).detach().clone().requires_grad_(True)
            ref_in = lp_old_t if use_old else lp_new_64.to(dtype).detach().clone()
            # Evaluate per-sequence so mean/sum scaling is consistent even if loss averages over batch
            losses = []
            m1 = torch.ones((1, L), dtype=dtype, device=dev)
            for k in range(n_seq):
                ak = adv_in[k : k + 1]
                losses.append(lcaller._call_b(lp_in[k : k + 1], ref_in[k : k + 1], ak, m1))
            tot = torch.stack(losses).sum()
            (g,) = torch.autograd.grad(tot, lp_in)
            return (-g).detach().double()

        g_on = eval_seq_grads(adv_unit, use_old=False)
        g_off = eval_seq_grads(adv_unit, use_old=True)
        denom = g_on.sum(dim=-1)
        if denom.abs().min().item() > 1e-9:
            w = g_off.sum(dim=-1) / denom
            ew = float((P_old * w).sum().item())
        else:
            ew = 1.0

        # Off-policy gradient bias norm on non-constant sequence reward R(y) = sum(y) / L
        rewards_seq = (seqs.double().sum(dim=-1) / float(L)).to(dtype)
        g_on_r = eval_seq_grads(rewards_seq, use_old=False)
        g_off_r = eval_seq_grads(rewards_seq, use_old=True)
        # Score vector for each token logit z_t: ∂ log pi(y_t)/∂z_t = y_t - sigmoid(z_new_t)
        p_new_tok = torch.sigmoid(z_new)
        score_tok = seqs.double() - p_new_tok.unsqueeze(0)  # (2^L, L)
        grad_true = (P_new.unsqueeze(-1) * (g_on_r * score_tok)).sum(dim=0)
        grad_est = (P_old.unsqueeze(-1) * (g_off_r * score_tok)).sum(dim=0)
        bias_norm = float((grad_est - grad_true).norm().item())
        return ew, 1.0 - ew, bias_norm

    # Signature A: binary bandit off-policy check with G = 2
    g = 2
    T2 = torch.cartesian_prod(torch.arange(2, device=dev), torch.arange(2, device=dev))  # (4, 2)
    r_bin = torch.tensor([0.0, 1.0], dtype=dtype, device=dev)[T2]
    l_bin = torch.ones_like(r_bin)
    th_old = torch.tensor([-0.3], dtype=torch.float64, device=dev)
    th_new = th_old + float(off_policy_shift)
    lpi_old = F.log_softmax(torch.cat([th_old, torch.zeros(1, dtype=torch.float64, device=dev)]), dim=0)
    lpi_new = F.log_softmax(torch.cat([th_new, torch.zeros(1, dtype=torch.float64, device=dev)]), dim=0)
    p_old = lpi_old.exp()
    p_new = lpi_new.exp()
    P_old = p_old[T2].prod(dim=1)
    P_new = p_new[T2].prod(dim=1)

    lp_on = lpi_new[T2].to(dtype).detach().clone().requires_grad_(True)
    tot_on = lcaller.per_tuple_loss_sum(lp_on, lp_on.detach(), r_bin, l_bin)
    (g_on,) = torch.autograd.grad(tot_on, lp_on)
    g_on_64 = (-g_on).detach().double()

    lp_off = lpi_new[T2].to(dtype).detach().clone().requires_grad_(True)
    tot_off = lcaller.per_tuple_loss_sum(lp_off, lpi_old[T2].to(dtype).detach(), r_bin, l_bin)
    (g_off,) = torch.autograd.grad(tot_off, lp_off)
    g_off_64 = (-g_off).detach().double()

    # Extract per-outcome IS weights where |g_on| > 1e-9
    w_by_outcome = torch.ones(2, dtype=torch.float64, device=dev)
    for a in (0, 1):
        mask_a = (T2 == a) & (g_on_64.abs() > 1e-9)
        if mask_a.any():
            w_by_outcome[a] = (g_off_64[mask_a] / g_on_64[mask_a]).mean()
    ew = float((p_old * w_by_outcome).sum().item())

    # Compare off-policy expected policy gradient vs on-policy true gradient
    score_new = torch.tensor([1.0 - p_new[0].item(), -p_new[0].item()], dtype=torch.float64, device=dev)
    grad_true = float((P_new * (g_on_64 * score_new[T2]).sum(dim=1)).sum().item())
    grad_est = float((P_old * (g_off_64 * score_new[T2]).sum(dim=1)).sum().item())
    return ew, 1.0 - ew, abs(grad_est - grad_true)


def probe_torch_loss(
    loss_fn: Callable[..., torch.Tensor],
    *,
    regime: Literal["graded", "binary"] = "graded",
    dtype: str | torch.dtype = "bfloat16",
    group_size: int = 4,
    multi_context: bool = True,
    atol_curl: float = 1e-6,
    atol_frobenius: float = 1e-6,
    off_policy_shift: float = 0.35,
    seq_length: int = 4,
    device: str | torch.device = "cpu",
    name: str | None = None,
) -> TorchLossProbeReport:
    """Probe an end-to-end PyTorch RL policy loss for on-policy curl/Frobenius and off-policy IS bias."""
    if group_size < 2:
        raise ValueError(f"group_size must be >= 2, got {group_size}")

    t0 = time.perf_counter()
    target_dtype = _resolve_dtype(dtype)
    target_device = _resolve_device(device)
    label = name or getattr(loss_fn, "__name__", "custom_torch_loss")

    lcaller = _LossCaller(loss_fn, dtype=target_dtype, device=target_device)
    non_diff = lcaller.detect_non_diff_ops()
    used_fd4_any = non_diff

    th3_unif = (0.0, 0.0)
    th3_asym = (math.log(0.2 / 0.5), math.log(0.3 / 0.5))
    th4_unif = (0.0, 0.0, 0.0)
    th4_asym = (math.log(0.15 / 0.25), math.log(0.25 / 0.25), math.log(0.35 / 0.25))

    # 1. Binary Δ₂° check (G = 2 and G = group_size)
    r_bin3, l_bin3 = (0.0, 1.0, 1.0), (1.0, 4.0, 2.0)
    bin_curls: list[float] = []
    for g_cur in ({2, group_size} if group_size <= 4 else {2}):
        for th in (th3_unif, th3_asym):
            _, Om, fd_flag = _loss_simplex_geometry(lcaller, r_bin3, l_bin3, g_cur, th, force_fd4=non_diff)
            used_fd4_any = used_fd4_any or fd_flag
            bin_curls.append(float(Om[0, 1].item()))
    bin_curl = max(bin_curls, key=abs)
    binary_exact = abs(bin_curl) <= atol_curl

    # 2. Graded Δ₂° & Δ₃° checks
    r3, l3 = (0.0, 1.0, 3.0), (1.0, 4.0, 2.0)
    r4, l4 = (0.0, 1.0, 3.0, 7.0), (1.0, 4.0, 2.0, 5.0)
    g_list = sorted({2, min(group_size, 4)})
    curls_all: list[float] = [abs(bin_curl)]
    frobs_all: list[float] = []

    for g_cur in g_list:
        for th in (th3_unif, th3_asym):
            _, Om3, fd_flag = _loss_simplex_geometry(lcaller, r3, l3, g_cur, th, force_fd4=non_diff)
            used_fd4_any = used_fd4_any or fd_flag
            curls_all.append(float(Om3.abs().max().item()))

        for th in (th4_unif, th4_asym):
            w4, Om4, fd_flag = _loss_simplex_geometry(lcaller, r4, l4, g_cur, th, force_fd4=non_diff)
            used_fd4_any = used_fd4_any or fd_flag
            curls_all.append(float(Om4.abs().max().item()))
            frob = float((w4[0] * Om4[1, 2] + w4[1] * Om4[2, 0] + w4[2] * Om4[0, 1]).item())
            frobs_all.append(frob)

    on_policy_max_curl = max(curls_all)
    on_policy_frobenius = max(frobs_all, key=abs) if frobs_all else 0.0

    # 3. Multi-prompt B=2 shared-parameter Frobenius on Δ₃°
    mp_frob = 0.0
    if multi_context:
        r4_p2, l4_p2 = (0.0, 1.0, 2.0, 5.0), (5.0, 1.0, 3.0, 2.0)
        mp_vals: list[float] = []
        for g_cur in g_list:
            for th in (th4_unif, th4_asym):
                w1, Om1, _ = _loss_simplex_geometry(lcaller, r4, l4, g_cur, th, force_fd4=non_diff)
                w2, Om2, _ = _loss_simplex_geometry(lcaller, r4_p2, l4_p2, g_cur, th, force_fd4=non_diff)
                wt = 0.5 * (w1 + w2)
                Omt = 0.5 * (Om1 + Om2)
                mp_vals.append(float((wt[0] * Omt[1, 2] + wt[1] * Omt[2, 0] + wt[2] * Omt[0, 1]).item()))
        mp_frob = next((v for v in mp_vals if abs(v) > atol_frobenius), 0.0)

    # 4. Graded jackpot ascent ratio (0.49 vs 10 @ 5%, q = 0.5, G = 4)
    safe_r, jackpot_r, jackpot_p, q_prob = 0.49, 10.0, 0.05, 0.5
    p_jp = (1.0 - q_prob, jackpot_p * q_prob, (1.0 - jackpot_p) * q_prob)
    th_jp = (math.log(p_jp[0] / p_jp[2]), math.log(p_jp[1] / p_jp[2]))
    w_jp, _, _ = _loss_simplex_geometry(
        lcaller, (safe_r, jackpot_r, 0.0), (1.0, 1.0, 1.0), min(max(group_size, 2), 4), th_jp, force_fd4=non_diff
    )
    # w_jp = (R_eff(0) - R_eff(2), R_eff(1) - R_eff(2))
    # eu_q = jackpot_p * R_eff(1) + (1 - jackpot_p) * R_eff(2) - R_eff(0)
    #      = jackpot_p * w_jp[1] - w_jp[0]
    eu_q = float((jackpot_p * w_jp[1] - w_jp[0]).item())
    dj_q = (jackpot_p * jackpot_r) - safe_r
    jackpot_ratio = eu_q / dj_q

    # 5. Off-policy IS / GSPO Jensen deficit check
    is_mean, jensen_def, grad_bias = _off_policy_is_audit(
        lcaller, off_policy_shift=off_policy_shift, seq_length=seq_length
    )

    # 6. Classification & provenance
    if on_policy_max_curl <= atol_curl:
        classification = LEVEL_0_EXACT
    elif abs(on_policy_frobenius) <= atol_frobenius:
        classification = LEVEL_1_CONFORMALLY_EXACT
    else:
        classification = LEVEL_2_FROBENIUS_NON_INTEGRABLE

    if classification == LEVEL_2_FROBENIUS_NON_INTEGRABLE or abs(mp_frob) > atol_frobenius:
        multi_cls = LEVEL_2_FROBENIUS_NON_INTEGRABLE
    elif classification == LEVEL_1_CONFORMALLY_EXACT:
        multi_cls = LEVEL_1_CONFORMALLY_EXACT
    else:
        multi_cls = LEVEL_0_EXACT

    diff_mode = "hybrid_exact_prob_plus_fd4" if used_fd4_any else "autograd_jacrev"

    refs: list[str] = []
    if classification == LEVEL_0_EXACT and multi_cls == LEVEL_0_EXACT:
        refs.append("W4_2c_UniversalSymmetricRLVRExactness (on-policy dω == 0)")
    elif classification == LEVEL_1_CONFORMALLY_EXACT:
        refs.append("E9_NonExactOneForm (on-policy dω != 0, ω ∧ dω == 0)")
    elif lcaller.is_seq_mask and not binary_exact:
        refs.append("GSPO / DeepSeekMath Eq. (3) 1/|y_i| variable-length on-policy contact obstruction (binary & graded ω ∧ dω != 0)")
    else:
        refs.append("W4_2a_UniversalRegularizedGRPOContactTheorem (on-policy ω ∧ dω != 0)")

    if jensen_def > 1e-4:
        if lcaller.is_seq_mask:
            refs.append(f"PureMathWave6.M3.M3_1/M3_2 (GSPO geometric-mean Jensen sub-normalization E[w]={is_mean:.4f} < 1)")
        else:
            refs.append(f"Q2_TruncationFrontierAndGuardImpossibility (clipped/truncated IS mass loss E[w]={is_mean:.4f} < 1)")
    if jackpot_ratio < 0.0:
        refs.append(f"Graded Jackpot Sign Reversal (<E[U], grad J>/||grad J||^2 = {jackpot_ratio:.2f})")

    if regime.lower() == "binary":
        blocking = not binary_exact
    else:
        blocking = (
            (classification != LEVEL_0_EXACT)
            or (multi_context and multi_cls != LEVEL_0_EXACT)
            or (jackpot_ratio < 0.0)
        )

    if not blocking and jensen_def <= 1e-4:
        fix_hint = "Certified exact on-policy gradient with unbiased importance weighting."
    elif not blocking and jensen_def > 1e-4:
        fix_hint = (
            "On-policy exact; off-policy sub-normalization detected (E[w] < 1). "
            "Bound sequence staleness or cap cumulative sequence log-ratio."
        )
    elif lcaller.is_seq_mask and not binary_exact:
        fix_hint = (
            "Replace variable-length 1/|y_i| or 1/sum|y_j| loss normalization with constant-divisor "
            "sequence aggregation (Dr. GRPO `seq-mean-token-sum-norm`) to restore Level-0 exactness."
        )
    else:
        fix_hint = (
            "Remove std-normalization (`scale_rewards='none'`, Dr. GRPO) or keep advantages in FP32 / "
            "THM-H10 keyed SR to restore Level-0 exactness."
        )

    return TorchLossProbeReport(
        name=label,
        dtype=str(target_dtype),
        device=str(target_device),
        group_size=group_size,
        regime=regime.lower(),
        classification=classification,
        multi_prompt_classification=multi_cls,
        binary_exact=binary_exact,
        binary_curl=bin_curl,
        on_policy_max_curl=on_policy_max_curl,
        on_policy_frobenius=on_policy_frobenius,
        multi_prompt_frobenius=mp_frob,
        jackpot_ascent_ratio=jackpot_ratio,
        jackpot_reverses_ascent=(jackpot_ratio < 0.0),
        off_policy_is_weight_mean=is_mean,
        off_policy_jensen_deficit=jensen_def,
        off_policy_grad_bias_norm=grad_bias,
        non_diff_ops_detected=bool(non_diff or used_fd4_any),
        differentiation_mode=diff_mode,
        blocking=blocking,
        runtime_seconds=time.perf_counter() - t0,
        lean_provenance=refs,
        fix_hint=fix_hint,
    )


# ---------------------------------------------------------------------------
# Public Entrypoint 3: `probe_torch_preference_loss` (DPO / IPO / SimPO / ORPO)
# ---------------------------------------------------------------------------


def probe_torch_preference_loss(
    loss_fn: Callable[..., torch.Tensor],
    *,
    beta: float = 0.1,
    dtype: str | torch.dtype = "float32",
    device: str | torch.device = "cpu",
    name: str | None = None,
) -> TorchPreferenceProbeReport:
    """Audit preference optimization losses (DPO / IPO / SimPO / ORPO) on deterministic & unequal-length regimes.

    Checks:
      1. Deterministic-preference (`p = 1`) margin derivative `∂L/∂Δ` at small margin (`Δ = 0.5`)
         and large margin (`Δ >= 1/β`, well past IPO's `1/(2β)` turning point):
         - DPO: strictly negative at both (`unbounded_margin_descent = True`, KL collapse `M4_3..M4_5`).
         - IPO: reverses sign past `1/(2β)` (`overshoot_reversal_detected = True`, `M4_7`).
      2. Unequal-length (`|y+| = 4, |y-| = 20`) sequence log-partition shift invariance
         (`log π(y±) -> log π(y±) + c`): detects SimPO / ORPO `Z(x)` non-cancellation!
    """
    t0 = time.perf_counter()
    target_dtype = _resolve_dtype(dtype)
    target_device = _resolve_device(device)
    label = name or getattr(loss_fn, "__name__", "custom_preference_loss")

    try:
        sig = inspect.signature(loss_fn)
        params = list(sig.parameters.values())
        pnames = [p.name.lower() for p in params]
        pos_params = [
            p
            for p in params
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
    except (TypeError, ValueError):
        pnames = []
        pos_params = []

    accepts_beta = "beta" in pnames
    has_len_args = any(
        any(k in n for k in ("len", "length")) or n in ("lw", "ll", "l_w", "l_l")
        for n in pnames
    )
    has_ref_args = any("ref" in n or n in ("rw", "rl", "r_w", "r_l") for n in pnames) or (
        len(pos_params) >= 4 and not has_len_args
    )
    is_margin_only = (len(pos_params) == 1) or (len(pos_params) >= 1 and "margin" in pnames[0])

    def call_pref(
        pi_w: torch.Tensor,
        pi_l: torch.Tensor,
        ref_w: torch.Tensor,
        ref_l: torch.Tensor,
        len_w: torch.Tensor,
        len_l: torch.Tensor,
    ) -> torch.Tensor:
        kw: dict[str, Any] = {}
        if accepts_beta:
            kw["beta"] = beta
        if is_margin_only:
            margin = (pi_w - ref_w) - (pi_l - ref_l)
            return loss_fn(margin, **kw)
        if has_len_args and has_ref_args:
            return loss_fn(pi_w, pi_l, ref_w, ref_l, len_w, len_l, **kw)
        if has_len_args and not has_ref_args:
            return loss_fn(pi_w, pi_l, len_w, len_l, **kw)
        if has_ref_args:
            return loss_fn(pi_w, pi_l, ref_w, ref_l, **kw)
        return loss_fn(pi_w, pi_l, **kw)

    def margin_grad(delta_val: float) -> float:
        delta_t = torch.tensor([delta_val], dtype=target_dtype, device=target_device, requires_grad=True)
        ref_w = torch.tensor([-5.0], dtype=target_dtype, device=target_device)
        ref_l = torch.tensor([-5.0], dtype=target_dtype, device=target_device)
        len_w = torch.tensor([10.0], dtype=target_dtype, device=target_device)
        len_l = torch.tensor([10.0], dtype=target_dtype, device=target_device)
        # Choose pi_w, pi_l so (pi_w - ref_w) - (pi_l - ref_l) == delta_t
        pi_w = ref_w + 0.5 * delta_t
        pi_l = ref_l - 0.5 * delta_t
        loss = call_pref(pi_w, pi_l, ref_w, ref_l, len_w, len_l).mean()
        (g,) = torch.autograd.grad(loss, delta_t)
        return float(g.double().item())

    delta_small = min(0.5, 0.2 / max(beta, 1e-6))
    # Strictly past IPO turning point 1/(2*beta) while avoiding sigmoid underflow in float32
    delta_large = min(max(10.0, 1.0 / max(beta, 1e-6)), 12.0 / max(beta, 1e-6))

    g_small = margin_grad(delta_small)
    g_large = margin_grad(delta_large)

    unbounded_descent = (g_small < -1e-9) and (g_large < -1e-9)
    overshoot_reversal = (g_small < -1e-9) and (g_large > 1e-9)

    # Unequal-length partition shift Z(x) invariance test:
    # Shift BOTH sequence log-probs by +c = +2.0 when |y+| = 4 != |y-| = 20.
    with torch.no_grad():
        pi_w0 = torch.tensor([-4.0], dtype=target_dtype, device=target_device)
        pi_l0 = torch.tensor([-12.0], dtype=target_dtype, device=target_device)
        ref_w0 = torch.tensor([-5.0], dtype=target_dtype, device=target_device)
        ref_l0 = torch.tensor([-11.0], dtype=target_dtype, device=target_device)
        len_w0 = torch.tensor([4.0], dtype=target_dtype, device=target_device)
        len_l0 = torch.tensor([20.0], dtype=target_dtype, device=target_device)
        c_shift = 2.0
        l_base = float(call_pref(pi_w0, pi_l0, ref_w0, ref_l0, len_w0, len_l0).mean().double().item())
        l_shift = float(
            call_pref(pi_w0 + c_shift, pi_l0 + c_shift, ref_w0, ref_l0, len_w0, len_l0).mean().double().item()
        )
        shift_err = abs(l_shift - l_base)

    z_non_cancel = shift_err > 1e-5
    blocking = unbounded_descent or z_non_cancel

    refs: list[str] = []
    if unbounded_descent:
        refs.append("PureMathWave6.M4.M4_3..M4_5 (DPO deterministic-preference unbounded margin descent / KL collapse)")
    if overshoot_reversal:
        refs.append(f"PureMathWave6.M4.M4_7 (IPO overshoot sign reversal past Δ* = 1/(2β) = {0.5 / max(beta, 1e-9):.2f})")
    if z_non_cancel:
        refs.append("simpo_2405_14734 (unequal-length partition function Z(x) non-cancellation)")
    if not refs:
        refs.append("PureMathWave6.M4 (bounded interior preference equilibrium)")

    if unbounded_descent and z_non_cancel:
        fix_hint = (
            "Enable label_smoothing > 0 or IPO regularization for deterministic pairs, and avoid "
            "length-normalized reference-free margins without Z(x) control."
        )
    elif unbounded_descent:
        fix_hint = (
            "On deterministic preferences (p=1), enable `label_smoothing > 0` or switch to IPO "
            "(`loss_type='ipo'`) to prevent unbounded margin / KL divergence."
        )
    elif z_non_cancel:
        fix_hint = (
            "Length-normalized preference margin breaks Bradley-Terry Z(x) cancellation when |y+| != |y-|; "
            "retain π_ref anchor or match response length distributions."
        )
    elif overshoot_reversal:
        fix_hint = (
            "Bounded IPO equilibrium prevents deterministic KL collapse; tune β so target margin stays below 1/(2β)."
        )
    else:
        fix_hint = "Preference loss exhibits bounded margin equilibrium and exact Z(x) shift cancellation."

    return TorchPreferenceProbeReport(
        name=label,
        dtype=str(target_dtype),
        device=str(target_device),
        beta=beta,
        grad_at_small_margin=g_small,
        grad_at_large_margin=g_large,
        unbounded_margin_descent=unbounded_descent,
        overshoot_reversal_detected=overshoot_reversal,
        partition_shift_invariance_error=shift_err,
        z_non_cancellation_detected=z_non_cancel,
        blocking=blocking,
        runtime_seconds=time.perf_counter() - t0,
        lean_provenance=refs,
        fix_hint=fix_hint,
    )


# ---------------------------------------------------------------------------
# Public Entrypoint 4: `assert_exact_gradient`
# ---------------------------------------------------------------------------


def assert_exact_gradient(
    fn: Callable[..., torch.Tensor],
    *,
    regime: Literal["graded", "binary"] = "graded",
    dtype: str | torch.dtype = "float32",
    group_size: int = 4,
    eps: float = 1e-6,
    multi_context: bool = True,
    atol_curl: float = 1e-6,
    atol_frobenius: float = 1e-6,
    allow_jackpot_reversal: bool = False,
    is_loss: bool = False,
    strict: bool = False,
    check_batch_coupling: bool = True,
    device: str | torch.device = "cpu",
    name: str | None = None,
) -> TorchProbeReport | TorchLossProbeReport:
    """Assert that a PyTorch RL advantage estimator or loss is Level-0 exact (`dω == 0, ω ∧ dω == 0`).

    Raises `RLAuditAssertionError` (with `.report` attached) if any cohomological obstruction,
    cross-prompt batch coupling, or graded jackpot ascent reversal is detected.
    """
    if is_loss:
        report: TorchProbeReport | TorchLossProbeReport = probe_torch_loss(
            fn,
            regime=regime,
            dtype=dtype,
            group_size=group_size,
            multi_context=multi_context,
            atol_curl=atol_curl,
            atol_frobenius=atol_frobenius,
            device=device,
            name=name,
        )
    else:
        report = probe_torch_advantage(
            fn,
            regime=regime,
            dtype=dtype,
            group_size=group_size,
            eps=eps,
            multi_context=multi_context,
            atol_curl=atol_curl,
            atol_frobenius=atol_frobenius,
            device=device,
            name=name,
            check_batch_coupling=check_batch_coupling,
        )

    failures: list[str] = []
    if regime.lower() == "binary":
        if (not report.binary_exact) or abs(report.binary_curl) > atol_curl:
            failures.append(f"binary_curl={report.binary_curl:.3e} > {atol_curl:.1e}")
        if (not is_loss) and check_batch_coupling and report.batch_coupled_curl > atol_curl:
            failures.append(f"batch_coupled_curl={report.batch_coupled_curl:.3e} > {atol_curl:.1e}")
        if strict and report.classification != LEVEL_0_EXACT:
            failures.append(f"strict mode rejects graded classification={report.classification}")
    else:
        if report.classification != LEVEL_0_EXACT:
            failures.append(f"classification={report.classification} (expected {LEVEL_0_EXACT})")
        if multi_context and report.multi_prompt_classification != LEVEL_0_EXACT:
            failures.append(
                f"multi_prompt_classification={report.multi_prompt_classification} (expected {LEVEL_0_EXACT})"
            )
        if report.max_curl > atol_curl:
            failures.append(f"max_curl={report.max_curl:.3e} > {atol_curl:.1e}")
        if report.max_frobenius > atol_frobenius:
            failures.append(f"max_frobenius={report.max_frobenius:.3e} > {atol_frobenius:.1e}")
        if (not is_loss) and check_batch_coupling and report.batch_coupled_curl > atol_curl:
            failures.append(f"batch_coupled_curl={report.batch_coupled_curl:.3e} > {atol_curl:.1e}")
        if (not allow_jackpot_reversal) and report.jackpot_reverses_ascent:
            failures.append(f"jackpot_ascent_ratio={report.jackpot_ascent_ratio:.4f} < 0 (ascent reversal)")

    if failures:
        prov = "; ".join(report.lean_provenance)
        msg = (
            f"RL-Audit exactness check FAILED for {report.name!r} "
            f"(regime={report.regime}, dtype={report.dtype}): "
            + ", ".join(failures)
            + f".\n  Lean provenance: {prov}\n  Fix hint: {report.fix_hint}"
        )
        raise RLAuditAssertionError(msg, report)

    return report


# ---------------------------------------------------------------------------
# Framework Adapters (`verl`, `TRL`, `OpenRLHF`, `tinker-cookbook`)
# ---------------------------------------------------------------------------


def adapt_verl_advantage(
    verl_fn: Callable[..., Any],
    *,
    norm_adv_by_std_in_grpo: bool = True,
    epsilon: float = 1e-6,
    name: str | None = None,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Wrap a `verl` advantage callable `(token_level_rewards, response_mask, index, ...)` for `probe_torch_advantage`."""
    try:
        sig = inspect.signature(verl_fn)
        pnames = set(sig.parameters)
    except (TypeError, ValueError):
        pnames = set()

    def _wrapped(rewards: torch.Tensor) -> torch.Tensor:
        squeeze_1d = rewards.ndim == 1
        r2d = rewards.unsqueeze(0) if squeeze_1d else rewards
        n, g = r2d.shape
        tok_r = r2d.reshape(n * g, 1)
        mask = torch.ones((n * g, 1), dtype=rewards.dtype, device=rewards.device)
        if _HAS_NUMPY:
            import numpy as np  # type: ignore[import-not-found]

            index: Any = np.repeat(np.arange(n), g)
        else:
            index = [i for i in range(n) for _ in range(g)]

        kwargs: dict[str, Any] = {}
        if "epsilon" in pnames:
            kwargs["epsilon"] = epsilon
        elif "eps" in pnames:
            kwargs["eps"] = epsilon
        if "norm_adv_by_std_in_grpo" in pnames:
            kwargs["norm_adv_by_std_in_grpo"] = norm_adv_by_std_in_grpo

        out = verl_fn(tok_r, mask, index, **kwargs)
        adv = out[0] if isinstance(out, tuple) else out
        adv_2d = adv[:, 0].reshape(n, g)
        return adv_2d.squeeze(0) if squeeze_1d else adv_2d

    _wrapped.__name__ = name or f"verl:{getattr(verl_fn, '__name__', 'advantage')}"
    return _wrapped


def adapt_trl_grpo_rewards(
    scale_rewards: Literal["group", "batch", "none"] = "group",
    *,
    eps: float = 1e-4,
    fn: Callable[..., torch.Tensor] | None = None,
    name: str | None = None,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return or wrap a TRL `GRPOTrainer` grouped advantage callable (`scale_rewards='group'|'batch'|'none'`)."""
    mode = scale_rewards.lower()
    if mode not in ("group", "batch", "none"):
        raise ValueError(f"Unknown TRL scale_rewards={scale_rewards!r}. Expected 'group', 'batch', or 'none'.")

    if fn is not None:
        try:
            pnames = set(inspect.signature(fn).parameters)
        except (TypeError, ValueError):
            pnames = set()

        def _wrapped_trl(rewards: torch.Tensor) -> torch.Tensor:
            kw: dict[str, Any] = {}
            if "scale_rewards" in pnames:
                kw["scale_rewards"] = mode
            if "eps" in pnames:
                kw["eps"] = eps
            elif "epsilon" in pnames:
                kw["epsilon"] = eps
            return fn(rewards, **kw)

        _wrapped_trl.__name__ = name or f"trl:{getattr(fn, '__name__', 'grpo')}[{mode}]"
        return _wrapped_trl

    def _trl_grpo(rewards: torch.Tensor) -> torch.Tensor:
        mean_grouped = rewards.mean(dim=-1, keepdim=True)
        adv = rewards - mean_grouped
        if mode == "none":
            return adv
        if mode == "group":
            std = rewards.std(dim=-1, unbiased=False, keepdim=True)
            return adv / (std + eps)
        # scale_rewards == "batch": normalize per-group centered rewards by global batch std
        std_batch = rewards.std(unbiased=False)
        return adv / (std_batch + eps)

    _trl_grpo.__name__ = name or f"trl_grpo(scale_rewards={mode!r})"
    return _trl_grpo


def adapt_openrlhf_advantage(
    estimator: Literal["group_norm", "rloo", "dr_grpo", "reinforce_baseline", "reinforce"] = "group_norm",
    *,
    eps: float = 1e-9,
    fn: Callable[..., torch.Tensor] | None = None,
    name: str | None = None,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return or wrap an OpenRLHF `experience_maker` advantage callable."""
    mode = estimator.lower()
    valid = ("group_norm", "rloo", "dr_grpo", "reinforce_baseline", "reinforce")
    if mode not in valid:
        raise ValueError(f"Unknown OpenRLHF estimator={estimator!r}. Expected one of {valid}.")

    if fn is not None:
        try:
            pnames = set(inspect.signature(fn).parameters)
        except (TypeError, ValueError):
            pnames = set()

        def _wrapped_openrlhf(rewards: torch.Tensor) -> torch.Tensor:
            kw: dict[str, Any] = {}
            if "advantage_estimator" in pnames:
                kw["advantage_estimator"] = mode
            elif "estimator" in pnames:
                kw["estimator"] = mode
            if "eps" in pnames:
                kw["eps"] = eps
            return fn(rewards, **kw)

        _wrapped_openrlhf.__name__ = name or f"openrlhf:{getattr(fn, '__name__', mode)}"
        return _wrapped_openrlhf

    def _openrlhf(rewards: torch.Tensor) -> torch.Tensor:
        if mode == "group_norm":
            mu = rewards.mean(dim=-1, keepdim=True)
            sd = rewards.std(dim=-1, unbiased=False, keepdim=True)
            return (rewards - mu) / (sd + eps)
        if mode in ("dr_grpo", "reinforce_baseline"):
            return rewards - rewards.mean(dim=-1, keepdim=True)
        if mode == "rloo":
            g = rewards.shape[-1]
            if g <= 1:
                return torch.zeros_like(rewards)
            baseline = (rewards.sum(dim=-1, keepdim=True) - rewards) / float(g - 1)
            return rewards - baseline
        # "reinforce": global batch whitening
        return (rewards - rewards.mean()) / (rewards.std(unbiased=False) + eps)

    _openrlhf.__name__ = name or f"openrlhf({mode})"
    return _openrlhf


class _MockTrajectoryGroup:
    """Lightweight mock mirroring `tinker_cookbook.rl.types.TrajectoryGroup` for live adapter probing."""

    def __init__(self, rewards_1d: torch.Tensor) -> None:
        self.rewards_G = rewards_1d
        self._rewards_list = [float(x) for x in rewards_1d.detach().cpu().tolist()]

    def get_total_rewards(self) -> list[float]:
        return list(self._rewards_list)


def adapt_tinker_advantages(
    compute_advantages_fn: Callable[[list[Any]], list[torch.Tensor]] | None = None,
    *,
    name: str | None = None,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Wrap `tinker_cookbook.rl.data_processing.compute_advantages` (or its default `rewards - mean`)."""
    if compute_advantages_fn is None:
        def _tinker_default(rewards: torch.Tensor) -> torch.Tensor:
            return rewards - rewards.mean(dim=-1, keepdim=True)

        _tinker_default.__name__ = name or "tinker_cookbook:compute_advantages"
        return _tinker_default

    def _wrapped_tinker(rewards: torch.Tensor) -> torch.Tensor:
        squeeze_1d = rewards.ndim == 1
        r2d = rewards.unsqueeze(0) if squeeze_1d else rewards
        groups = [_MockTrajectoryGroup(r2d[i]) for i in range(r2d.shape[0])]
        adv_list = compute_advantages_fn(groups)
        stacked = torch.stack(
            [
                a.to(device=rewards.device, dtype=rewards.dtype)
                if isinstance(a, torch.Tensor)
                else torch.as_tensor(a, device=rewards.device, dtype=rewards.dtype)
                for a in adv_list
            ],
            dim=0,
        )
        return stacked.squeeze(0) if squeeze_1d else stacked

    _wrapped_tinker.__name__ = name or f"tinker:{getattr(compute_advantages_fn, '__name__', 'compute_advantages')}"
    return _wrapped_tinker
