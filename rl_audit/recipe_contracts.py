"""Deterministic RLVR & post-training recipe stability contract validator (`recipe-contracts`).

Pure-stdlib engine (supports `dict`, `.json`, and `.yaml`/`.yml` configs with optional PyYAML and
a built-in zero-dependency YAML fallback parser). Evaluates 12 deterministic stability laws backed
by machine-checked Lean 4.36 theorems and Vault refutations (`LAW-A01..A14`, `W4.1`, `W4.2`,
`THM-E3`, `THM-E9`, `THM-E11`, `THM-E13`, `THM-F1`, `THM-H10`, `Q1`, `Q2`, `Q3`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

__all__ = [
    "ARCH_SMEM_BYTES",
    "BF16_UNIT_ULP",
    "RecipeViolation",
    "RecipeContractReport",
    "load_recipe_config",
    "validate_recipe",
]

ARCH_SMEM_BYTES: dict[str, int] = {
    "SM89": 99 * 1024,
    "SM90": 227 * 1024,
    "SM100": 227 * 1024,
    "SM103": 227 * 1024,
    "SM120": 99 * 1024,
}

# BF16 ULP at unit weight magnitude |w| = 1.0: 2^-7 = 0.0078125; 0.5 * ULP = 2^-8 = 0.00390625
BF16_UNIT_ULP: float = 2.0**-7


@dataclass(frozen=True)
class RecipeViolation:
    law_id: str
    name: str
    severity: str  # "BLOCKING" or "WARNING"
    theorem_ref: str
    message: str
    fix_hint: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RecipeContractReport:
    source: str
    laws_checked: int
    violations: list[RecipeViolation]
    notes: list[str]
    blocking: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "laws_checked": self.laws_checked,
            "violations": [v.to_dict() for v in self.violations],
            "notes": self.notes,
            "blocking": self.blocking,
        }


def _parse_scalar(raw: str) -> Any:
    val = raw.strip()
    if not val or val in ("null", "Null", "NULL", "~"):
        return None
    if val in ("true", "True", "TRUE"):
        return True
    if val in ("false", "False", "FALSE"):
        return False
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        return [] if not inner else [_parse_scalar(x) for x in inner.split(",")]
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val


def _simple_yaml_load(text: str) -> dict[str, Any]:
    """Zero-dependency fallback parser for standard flat & nested key: value YAML configs."""
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    for raw_line in text.splitlines():
        # Strip inline comments outside quotes
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        if ":" not in stripped:
            continue
        key, rest = stripped.split(":", 1)
        key = key.strip()
        rest = rest.strip()
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        cur = stack[-1][1]
        if rest == "":
            child: dict[str, Any] = {}
            cur[key] = child
            stack.append((indent, child))
        else:
            cur[key] = _parse_scalar(rest)
    return root


def load_recipe_config(path_or_dict: str | Path | dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Load a recipe config from a `dict`, `.json` file, or `.yaml`/`.yml` file."""
    if isinstance(path_or_dict, dict):
        return dict(path_or_dict), "<dict>"
    p = Path(path_or_dict)
    if not p.is_file():
        raise FileNotFoundError(f"Recipe config file not found: {p}")
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        try:
            import yaml  # type: ignore[import-not-found]

            data = yaml.safe_load(text)
        except ImportError:
            data = _simple_yaml_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"Recipe config must decode to a mapping/dict, got {type(data).__name__}")
    return data, str(p)


def _flatten_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Flatten nested sections while preserving top-level keys (top-level wins on conflict)."""
    flat: dict[str, Any] = {}

    def _walk(d: dict[str, Any]) -> None:
        for k, v in d.items():
            if isinstance(v, dict):
                _walk(v)
            else:
                flat.setdefault(k, v)

    # First insert top-level scalars, then nested scalars
    for k, v in cfg.items():
        if not isinstance(v, dict):
            flat[k] = v
    _walk(cfg)
    return flat


def _get_bool(flat: dict[str, Any], *keys: str, default: bool = False) -> bool:
    for k in keys:
        if k in flat and flat[k] is not None:
            return bool(flat[k])
    return default


def _get_str(flat: dict[str, Any], *keys: str, default: str = "") -> str:
    for k in keys:
        if k in flat and flat[k] is not None:
            return str(flat[k]).strip().lower()
    return default


def _get_float(flat: dict[str, Any], *keys: str, default: float | None = None) -> float | None:
    for k in keys:
        if k in flat and flat[k] is not None:
            return float(flat[k])
    return default


def validate_recipe(
    recipe: str | Path | dict[str, Any],
    *,
    strict: bool = False,
) -> RecipeContractReport:
    """Validate an RLVR/post-training recipe against 12 deterministic formal stability laws."""
    raw_cfg, src = load_recipe_config(recipe)
    c = _flatten_config(raw_cfg)

    violations: list[RecipeViolation] = []
    notes: list[str] = []

    reward_regime = _get_str(c, "reward_regime", "reward_type", default="graded")
    norm_std = _get_bool(c, "normalize_std", "norm_adv_by_std_in_grpo", default=False)
    dtype = _get_str(c, "dtype", "weight_dtype", "update_dtype", default="fp32")
    adv_dtype = _get_str(c, "advantage_dtype", "adv_dtype", default=dtype)
    lr = _get_float(c, "lr", "learning_rate", default=None)
    ulp = _get_float(c, "ulp", "bf16_ulp", default=BF16_UNIT_ULP) or BF16_UNIT_ULP
    lr_ulp_ratio = _get_float(c, "lr_ulp_ratio", "soup_delta_ulp_ratio", default=None)

    # ------------------------------------------------------------------
    # RL-LAW-01: Graded GRPO std-normalization contact-form obstruction
    # ------------------------------------------------------------------
    if norm_std and reward_regime == "graded":
        violations.append(
            RecipeViolation(
                law_id="RL-LAW-01",
                name="No Graded GRPO Std-Normalization",
                severity="BLOCKING",
                theorem_ref="W4_2a_UniversalRegularizedGRPOContactTheorem",
                message=(
                    "normalize_std=True under reward_regime='graded' produces a Level-2 Frobenius "
                    "non-integrable contact 1-form (ω ∧ dω < 0 everywhere on Δ_3° for all ε >= 0) "
                    "and reverses graded jackpot bandits to -137.90 ||∇J||²."
                ),
                fix_hint="Set normalize_std=False (Dr. GRPO / exclusive_loo_advantages).",
            )
        )
    elif norm_std and reward_regime == "binary":
        notes.append(
            "RL-LAW-01 NOTE: normalize_std=True is exact strictly on length-free single-prompt "
            "binary rewards (const_len, B = 1) [W4_2b / W10_2 M2_1]; variable-length 1/|o_i| "
            "or token-level aggregation breaks binary exactness."
        )

    # ------------------------------------------------------------------
    # RL-LAW-02: BF16-RTN small-LR halving cliff & graded advantage curl
    # ------------------------------------------------------------------
    bf16_rtn_weights = dtype in ("bf16_rtn", "bf16") and _get_str(c, "sr_mode", default="none") != "keyed_h10"
    bf16_rtn_strict = dtype == "bf16_rtn"
    if bf16_rtn_strict or (bf16_rtn_weights and lr is not None and lr < 0.5 * ulp):
        if lr is not None and lr < 0.5 * ulp:
            violations.append(
                RecipeViolation(
                    law_id="RL-LAW-02",
                    name="No BF16-RTN Below Half-ULP Step Cliff",
                    severity="BLOCKING",
                    theorem_ref="LAW-A02 / Q1_VoronoiMidpointTieFlip / THM-H10",
                    message=(
                        f"dtype='{dtype}' with lr={lr:.3e} < 0.5 * ulp ({0.5 * ulp:.3e}) suffers "
                        "deterministic BF16 RTN update erasure / halving-cliff distortion."
                    ),
                    fix_hint="Keep master weights in FP32 or enable THM-H10 keyed SR (`dtype='bf16_sr_keyed_h10'`).",
                )
            )
        elif lr_ulp_ratio is not None and lr_ulp_ratio <= 2.0:
            violations.append(
                RecipeViolation(
                    law_id="RL-LAW-02",
                    name="No BF16-RTN Small-Delta Halving Cliff",
                    severity="BLOCKING",
                    theorem_ref="LAW-A02 / THM-H10",
                    message=(
                        f"dtype='{dtype}' with delta/ulp ratio {lr_ulp_ratio:.2f} <= 2.0 causes "
                        "up to 46.4% halving distortion."
                    ),
                    fix_hint="Use fp32 or THM-H10 counter-keyed SR (`bf16_sr_keyed_h10`).",
                )
            )
    if adv_dtype == "bf16_rtn" and reward_regime == "graded":
        violations.append(
            RecipeViolation(
                law_id="RL-LAW-02B",
                name="No BF16-RTN Graded Advantages",
                severity="BLOCKING",
                theorem_ref="W4_1b_BF16RTNGradedCurlObstruction / W4_1c_BF16RTNFrobeniusNonIntegrable",
                message=(
                    "advantage_dtype='bf16_rtn' on graded rewards injects Level-2 Frobenius non-integrable "
                    "quantization curl (+1/256 on Δ_2°, +503637/16777216 on Δ_3°)."
                ),
                fix_hint="Keep advantages in FP32 or use THM-H10 keyed SR (`keyed_sr_fp32_to_bf16`).",
            )
        )

    # ------------------------------------------------------------------
    # RL-LAW-03: Stale replay without budget_gate or valid IS correction
    # ------------------------------------------------------------------
    stale_replay = _get_bool(c, "stale_replay", "replay_enabled", default=False)
    budget_gate = _get_bool(c, "budget_gate", "thm_e13_budget_gate", default=False)
    raw_is = c.get("is_correction", c.get("importance_sampling", False))
    is_str = str(raw_is).strip().lower() if isinstance(raw_is, str) else ""
    valid_is = (raw_is is True) or (is_str not in ("", "false", "none", "off", "naive_is", "naive"))
    if stale_replay and is_str in ("naive_is", "naive"):
        violations.append(
            RecipeViolation(
                law_id="RL-LAW-03",
                name="No Naive-IS Mixed-Group Stale Replay",
                severity="BLOCKING",
                theorem_ref="W10_4 Mixed-Group IS Scope Boundary (ExGRPO App. D.2 Remark) / THM-E3 / THM-E13",
                message=(
                    "stale_replay=True with naive_is induces mixed-group coupling bias and literal "
                    "R_i / p_i graded-reward ascent reversal under coupled group normalization (scoping "
                    "the ExGRPO App. D.2 Remark on graded rewards, not refuting App. D.2 Thm 1 or "
                    "binary-reward Eq. 6 W(o*) exact potential ascent) and inflates MSE/LOO variance "
                    "up to 4.80x even at staleness k=0."
                ),
                fix_hint="Enable THM-E13 `budget_gate=True` (rho <= 0.1) or use SQ-ExGRPO-Clip / calibrated decoupled replay.",
            )
        )
    elif stale_replay and not budget_gate and not valid_is:
        violations.append(
            RecipeViolation(
                law_id="RL-LAW-03",
                name="Stale Replay Requires Budget Gate or IS Correction",
                severity="BLOCKING",
                theorem_ref="THM-E3 / THM-E13 / Q2_ReweightedScoreFields",
                message=(
                    "stale_replay=True without `budget_gate=True` or calibrated IS correction risks "
                    "unbounded off-policy gradient reversal."
                ),
                fix_hint="Enable `budget_gate=True` (`thm_e13_budget_gate`, rho=0.1) or calibrated IS correction.",
            )
        )
    if _get_bool(c, "ar3po_option2", default=False) and reward_regime == "graded":
        violations.append(
            RecipeViolation(
                law_id="RL-LAW-03B",
                name="No Graded-Reward AR3PO Option II",
                severity="BLOCKING",
                theorem_ref="Q2_ReweightedScoreFields (AR3PO Graded Reversal -5.66 ||∇J||²)",
                message="AR3PO Option II is exact on binary rewards only; on graded rewards it reverses ascent up to -16.38 ||∇J||².",
                fix_hint="Disable ar3po_option2 on graded rewards or guard with THM-E13 budget_gate.",
            )
        )

    # ------------------------------------------------------------------
    # RL-LAW-04: Naive adaptive length penalty (multi-prompt Hopf cycle)
    # ------------------------------------------------------------------
    lp_mode = _get_str(c, "length_penalty_mode", "alp_mode", default="none")
    lp_beta = _get_float(c, "length_penalty_beta", "beta_rel", default=0.0) or 0.0
    if lp_mode in ("alp_naive", "ddca_naive", "solve_rate_naive") and (lp_beta > 0.0 or "length_penalty_beta" not in c):
        violations.append(
            RecipeViolation(
                law_id="RL-LAW-04",
                name="No Naive Solve-Rate-Scaled Length Penalty",
                severity="BLOCKING",
                theorem_ref="THM-E9 (E9_NonExactOneForm & Multi-Prompt Hopf Cycle)",
                message=(
                    f"length_penalty_mode='{lp_mode}' omits the LOO chain-rule factor (1 - β ℓ_1 L̄_{{-g}}), "
                    "creating nonzero curl (dω != 0) and Level-2 multi-prompt Hopf limit cycles."
                ),
                fix_hint="Switch to `length_penalty_mode='thm_e9_lp'` (`thm_e9_length_advantages`).",
            )
        )

    # ------------------------------------------------------------------
    # RL-LAW-05: Looped-core Duhamel leverage phase transition (LAW-A13)
    # ------------------------------------------------------------------
    looped_unfrozen = _get_bool(c, "looped_core_unfrozen", default=False)
    duhamel_gamma = _get_float(c, "duhamel_gamma", default=1.0) or 1.0
    delta_w_norm = _get_float(c, "delta_w_norm", "rel_weight_delta", default=0.0) or 0.0
    if looped_unfrozen and duhamel_gamma > 1.5 and delta_w_norm > 0.015:
        violations.append(
            RecipeViolation(
                law_id="RL-LAW-05",
                name="Looped-Core Duhamel Leverage Phase-Transition Guard",
                severity="BLOCKING",
                theorem_ref="LAW-A13 / THM-F1 (Expansive Duhamel Leverage 1 + γ + γ²)",
                message=(
                    f"looped_core_unfrozen=True with duhamel_gamma={duhamel_gamma:.2f} > 1.5 and "
                    f"delta_w_norm={delta_w_norm:.4f} > 0.015 exceeds stability cliff "
                    f"(leverage ≈ {1.0 + duhamel_gamma + duhamel_gamma**2:.2f}x)."
                ),
                fix_hint="Freeze looped core / down_proj during cold-start or cap delta_w_norm <= 0.015.",
            )
        )
    if _get_str(c, "loop_cd_mode", default="none") == "hidden_state_cd":
        violations.append(
            RecipeViolation(
                law_id="RL-LAW-05B",
                name="No Hidden-State LoopCD on Looped Cores",
                severity="BLOCKING",
                theorem_ref="LAW-A04 / KILL-F1-terminal-only-fixed-point",
                message="loop_cd_mode='hidden_state_cd' corrupts looped latent scratchpad states.",
                fix_hint="Restrict loop_cd_mode to 'logit_cd' or 'none'.",
            )
        )

    # ------------------------------------------------------------------
    # RL-LAW-06: Bi-orthogonal SVD soup below rho_crit (LAW-A03)
    # ------------------------------------------------------------------
    soup_method = _get_str(c, "soup_method", default="none")
    bi_ortho_flag = _get_bool(c, "bi_orthogonal_svd_soup", default=False)
    if bi_ortho_flag or soup_method in ("bi_orthogonal_svd_soup", "svd_ortho"):
        rho_crit = _get_float(c, "rho_crit", default=0.5) or 0.5
        delta_ratio = _get_float(c, "delta_norm_ratio", "soup_rho", "rho", default=None)
        if delta_ratio is None:
            svd_n = _get_float(c, "svd_delta_norm", default=None)
            base_n = _get_float(c, "base_soup_norm", default=None)
            if svd_n is not None and base_n is not None and base_n > 0:
                delta_ratio = svd_n / base_n
        gauge_canon = _get_bool(c, "gauge_canonicalized", default=True)
        if delta_ratio is not None and delta_ratio < rho_crit:
            violations.append(
                RecipeViolation(
                    law_id="RL-LAW-06",
                    name="Bi-Orthogonal SVD Soup Above rho_crit Guard",
                    severity="BLOCKING",
                    theorem_ref="LAW-A03 / THM-B3 (Rank-r Bi-Orthogonal Erasure Cliff)",
                    message=(
                        f"Bi-orthogonal SVD soup with delta ratio {delta_ratio:.4f} < rho_crit ({rho_crit:.4f}) "
                        "causes 0% retention (complete rank-r erasure of the merged delta)."
                    ),
                    fix_hint="Use shared-right-subspace QR/SVD gauge-canonicalized soup (`qr_svd_canonical`) or raise delta_norm_ratio >= rho_crit.",
                )
            )
        elif not gauge_canon:
            violations.append(
                RecipeViolation(
                    law_id="RL-LAW-06",
                    name="SVD Soup Gauge Canonicalization Guard",
                    severity="BLOCKING",
                    theorem_ref="LAW-A03",
                    message="SVD orthogonal LoRA soup without gauge_canonicalized=True breaks B R^-1 R A symmetry.",
                    fix_hint="Set gauge_canonicalized=True (`qr_svd_canonical`).",
                )
            )

    # ------------------------------------------------------------------
    # RL-LAW-07: Self-inclusive prefix-tree mean / future-branch leakage
    # ------------------------------------------------------------------
    if _get_bool(c, "self_inclusive_tree_mean", default=False) or _get_bool(
        c, "future_branch_conditioning", default=False
    ):
        violations.append(
            RecipeViolation(
                law_id="RL-LAW-07",
                name="No Self-Inclusive Tree Mean or Future-Branch Conditioning",
                severity="BLOCKING",
                theorem_ref="THM-E11 / Q3.3 (-1/54 Leakage) / RTMC §3 / BPO Thm 4.1",
                message=(
                    "self_inclusive_tree_mean=True or future_branch_conditioning=True injects exact "
                    "policy-gradient leakage bias (e.g., -1/54 structural leakage, refuting RTMC §3 & BPO Thm 4.1)."
                ),
                fix_hint="Use exclusive LOO-sibling prefix-tree baselines (THM-E2/E11) with THM-E14 energy guard.",
            )
        )

    # ------------------------------------------------------------------
    # RL-LAW-08: Unbudgeted Clip-Cov detachment
    # ------------------------------------------------------------------
    if _get_bool(c, "clip_cov_enabled", default=False) and not budget_gate:
        violations.append(
            RecipeViolation(
                law_id="RL-LAW-08",
                name="Clip-Cov Detachment Requires THM-E13 Budget Gate",
                severity="BLOCKING",
                theorem_ref="Q2_CovarianceGateReversal (-10.46 ||∇J||²) / THM-E13",
                message=(
                    "clip_cov_enabled=True without budget_gate=True causes flat-payoff drift "
                    "(±6381/320000) and reverses ascent up to -10.46 ||∇J||²."
                ),
                fix_hint="Enable `budget_gate=True` (`thm_e13_budget_gate`, rho <= 0.10).",
            )
        )

    # ------------------------------------------------------------------
    # RL-LAW-09: Off-grid FP4 E2M1 + BF16 scale LoRA merge
    # ------------------------------------------------------------------
    if (
        _get_str(c, "quant_format", default="") == "fp4_e2m1"
        and _get_str(c, "scale_dtype", default="") in ("bf16", "bf16_rtn")
        and _get_bool(c, "lora_merge", default=True)
        and _get_str(c, "sr_mode", default="none") != "keyed_h10"
    ):
        violations.append(
            RecipeViolation(
                law_id="RL-LAW-09",
                name="No Off-Grid FP4 E2M1 x BF16 Scale LoRA Merge Without SR",
                severity="BLOCKING",
                theorem_ref="Q1_VoronoiMidpointTieFlip (42/128 Tie-Flips) / THM-C2",
                message=(
                    "FP4 E2M1 dequantization with 8-bit BF16 scales hits 42/128 Voronoi midpoint ties "
                    "(full ULP flip under arbitrary small LoRA perturbations)."
                ),
                fix_hint="Use <= 6-bit / NVFP4 E4M3 scales (100% immune by Q1.1) or THM-H10 keyed SR.",
            )
        )

    # ------------------------------------------------------------------
    # RL-LAW-10: Cross-arch SMEM overflow (SM90 -> SM120)
    # ------------------------------------------------------------------
    target_arch = _get_str(c, "target_arch", default="").upper()
    sched_arch = _get_str(c, "schedule_compiled_for_arch", default="").upper()
    smem_req = _get_float(c, "smem_bytes_required", default=None)
    if sched_arch == "SM90" and target_arch == "SM120":
        violations.append(
            RecipeViolation(
                law_id="RL-LAW-10",
                name="No Unretiled SM90 Schedule on SM120",
                severity="BLOCKING",
                theorem_ref="LAW-A08",
                message="SM90 schedule (227 KiB / wgmma) cannot deploy unretiled onto SM120 (99 KiB SMEM ceiling).",
                fix_hint="Retile kernel schedule for SM120 <= 99 KiB SMEM.",
            )
        )
    elif target_arch in ARCH_SMEM_BYTES and smem_req is not None and smem_req > ARCH_SMEM_BYTES[target_arch]:
        violations.append(
            RecipeViolation(
                law_id="RL-LAW-10",
                name="Hardware SMEM Ceiling Guard",
                severity="BLOCKING",
                theorem_ref="LAW-A08",
                message=f"smem_bytes_required={int(smem_req)} exceeds {target_arch} limit {ARCH_SMEM_BYTES[target_arch]} B.",
                fix_hint=f"Reduce tile SMEM footprint below {ARCH_SMEM_BYTES[target_arch]} bytes.",
            )
        )

    # ------------------------------------------------------------------
    # RL-LAW-11: Stateful / positional stochastic rounding under TP/compaction
    # ------------------------------------------------------------------
    sr_mode = _get_str(c, "sr_mode", default="none")
    tp_size = int(_get_float(c, "tp_size", default=1) or 1)
    row_compaction = _get_bool(c, "row_compaction", default=False)
    if sr_mode in ("stateful", "positional", "philox_position") and (tp_size > 1 or row_compaction):
        violations.append(
            RecipeViolation(
                law_id="RL-LAW-11",
                name="No Stateful/Positional SR Under TP or Row Compaction",
                severity="BLOCKING",
                theorem_ref="KILL-H9-3 / THM-H10",
                message=(
                    f"sr_mode='{sr_mode}' breaks bitwise invariance across TP resharding (tp_size={tp_size}) "
                    f"or row compaction (row_compaction={row_compaction})."
                ),
                fix_hint="Switch to `sr_mode='keyed_h10'` keyed by `(seed, global_row_id, depth, col, stream)`.",
            )
        )

    # ------------------------------------------------------------------
    # RL-LAW-12: Spectral optimizer (Muon/Polar) + non-exact advantage curl
    # ------------------------------------------------------------------
    opt_name = _get_str(c, "optimizer", "optimizer_name", default="")
    has_curl_source = (
        (norm_std and reward_regime == "graded")
        or (lp_mode in ("alp_naive", "ddca_naive", "solve_rate_naive"))
        or (adv_dtype == "bf16_rtn" and reward_regime == "graded")
    )
    if opt_name in ("muon", "polar_express", "dion3") and has_curl_source:
        violations.append(
            RecipeViolation(
                law_id="RL-LAW-12",
                name="Spectral Optimizer Curl Amplification Guard",
                severity="BLOCKING",
                theorem_ref="Paper P4 / THM-B1 (||D Polar(G)|| = 1/sigma_min flips +0.970 -> -0.096)",
                message=(
                    f"Spectral optimizer '{opt_name}' paired with a non-exact advantage curl source "
                    "violently amplifies curl into active descent via 1/sigma_min sensitivity."
                ),
                fix_hint="Pair spectral optimizers strictly with Level-0 exact advantages (LOO / Dr. GRPO / THM-E9 LP).",
            )
        )

    blocking = any(v.severity == "BLOCKING" or strict for v in violations)
    return RecipeContractReport(
        source=src,
        laws_checked=12,
        violations=violations,
        notes=notes,
        blocking=blocking,
    )
