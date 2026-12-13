"""Sub-Domain A Laws (LAW-A01..LAW-A14): Each check function strictly <= 30 LOC."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Callable, Optional

from halo_contracts.schemas.training import (
    ContractCheckResult,
    EpistemicStatus,
    LawMetadata,
    LawViolation,
    RunContractSpec,
)

ARCH_SMEM_BYTES: dict[str, int] = {
    "SM89": 99 * 1024,
    "SM90": 227 * 1024,
    "SM100": 227 * 1024,
    "SM103": 227 * 1024,
    "SM120": 99 * 1024,
}


@dataclass(frozen=True)
class RegisteredLaw:
    meta: LawMetadata
    fn: Callable[[RunContractSpec, LawMetadata], Optional[LawViolation]]


def _viol(m: LawMetadata, msg: str) -> LawViolation:
    return LawViolation(
        law_id=m.law_id,
        name=m.name,
        severity=m.severity,
        epistemic_status=m.epistemic_status,
        owner_path=m.owner_path,
        kill_refs=m.kill_refs,
        message=msg,
    )


def law_a01_no_adamw_grad_only_sst(s: RunContractSpec, m: LawMetadata) -> Optional[LawViolation]:
    o = s.optimizer
    if o.sst_enabled and o.name == "adamw" and o.sst_mode == "grad_only":
        return _viol(m, "AdamW + grad-only SST leaks orthogonalized updates via adaptive moments/WD; use Muon + double_sided_b3.")
    return None


def law_a02_bf16_rtn_halving_cliff(s: RunContractSpec, m: LawMetadata) -> Optional[LawViolation]:
    p = s.precision
    if p.down_proj_dtype != "fp32" or p.loop_gate_dtype != "fp32":
        return _viol(m, f"Halving-cliff risk: down_proj={p.down_proj_dtype}, loop_gate={p.loop_gate_dtype} must be fp32.")
    if p.soup_cast_dtype == "bf16_rtn" and p.soup_delta_ulp_ratio <= 2.0:
        return _viol(m, f"BF16 RTN soup cast on {p.soup_delta_ulp_ratio:.2f} ULP delta causes 46.4% halving distortion; use fp32 or bf16_sr_keyed_h10.")
    if p.self_attn_rounding == "bf16_rtn" and p.soup_delta_ulp_ratio <= 2.0:
        return _viol(m, "BF16 RTN on small self_attn deltas erases updates; use bf16_sr_keyed_h10 or fp32.")
    return None


def law_a03_lora_svd_gauge_canonical(s: RunContractSpec, m: LawMetadata) -> Optional[LawViolation]:
    a = s.adapter
    if a.soup_method == "svd_ortho" and not a.gauge_canonicalized:
        return _viol(m, "SVD/orthogonal LoRA soup without gauge canonicalization breaks B R^-1 R A symmetry; use qr_svd_canonical.")
    if a.soup_method in ("svd_ortho", "qr_svd_canonical") and a.base_soup_norm > 0 and 0 < a.svd_delta_norm / a.base_soup_norm < 0.05:
        return _viol(m, f"Severe soup norm imbalance ({a.svd_delta_norm:.4f} vs {a.base_soup_norm:.4f}); SVD ortho-souping collapses small deltas.")
    return None


def law_a04_no_loopcd_hidden_inkling2(s: RunContractSpec, m: LawMetadata) -> Optional[LawViolation]:
    ar = s.architecture
    if ar.model_family == "inkling2_mini" and ar.loop_count >= 2 and ar.loop_cd_mode == "hidden_state_cd":
        return _viol(m, "LoopCD-Hidden corrupts Inkling-2 looped latent scratchpad (Pass 2); restrict to logit_cd or none.")
    return None


def law_a05_no_weight_gram_live_sst_anchor(s: RunContractSpec, m: LawMetadata) -> Optional[LawViolation]:
    o = s.optimizer
    if o.sst_enabled and (o.sst_mode == "weight_gram" or o.sst_anchor_mode == "live_moving"):
        return _viol(m, f"Unstable SST anchor (mode={o.sst_mode}, anchor={o.sst_anchor_mode}); require frozen_base + double_sided_b3.")
    return None


def law_a06_hard_gate_kills_and_no_bf16_ref(s: RunContractSpec, m: LawMetadata) -> Optional[LawViolation]:
    g = s.governance
    if not g.hard_gate_kills_enabled or not g.vault_kills_checked:
        return _viol(m, "Vault kills/ hard gate disabled; must check and reject killed shortcuts before launch.")
    if g.uses_killed_shortcut_ids:
        return _viol(m, f"Run invokes killed vault shortcuts: {g.uses_killed_shortcut_ids}.")
    if g.reference_parity_mode == "bf16_native_ref":
        return _viol(m, "Native BF16 reference masks rounding blowups; require fp64_oracle or fp32_ref.")
    return None


def law_a07_no_unconditional_scaffold_arm_c(s: RunContractSpec, m: LawMetadata) -> Optional[LawViolation]:
    d = s.decoding
    if d.unconditional_scaffold_enabled and not d.scaffold_gated_on_speedup:
        return _viol(m, "Unconditional lowering scaffold (Arm C / 1D row-loop) regresses fast 2D-ILP kernels; gate on speedup < 1.05x.")
    return None


def law_a08_smem_arch_schedule_compat(s: RunContractSpec, m: LawMetadata) -> Optional[LawViolation]:
    h = s.hardware
    limit = ARCH_SMEM_BYTES[h.target_arch]
    if h.smem_bytes_required > limit:
        return _viol(m, f"Schedule needs {h.smem_bytes_required} B SMEM > {limit} B ceiling on {h.target_arch} (compiled for {h.schedule_compiled_for_arch}).")
    if h.schedule_compiled_for_arch == "SM90" and h.target_arch == "SM120":
        return _viol(m, "SM90 schedule (227 KiB / wgmma) deployed unretiled onto SM120 (99 KiB / no tcgen05).")
    return None


def law_a09_elastic_router_delta_bias_nonpositive(s: RunContractSpec, m: LawMetadata) -> Optional[LawViolation]:
    r = s.routing
    if r.elastic_cloning and (r.router_delta_bias_max > 0.0 or not r.quantile_clamp_nonpositive):
        return _viol(m, f"Elastic router delta_bias_max={r.router_delta_bias_max:+.5f} > 0 causes L07-style 20.5% Gate #4 bleed; clamp <= 0.0.")
    return None


def law_a10_swa_suffix_visibility(s: RunContractSpec, m: LawMetadata) -> Optional[LawViolation]:
    ar = s.architecture
    if ar.sliding_window is not None and not ar.has_global_attention_anchor:
        if ar.critical_suffix_distance > ar.sliding_window or ar.prompt_length_max > ar.sliding_window:
            return _viol(m, f"SWA({ar.sliding_window}) suffix blindness: prompt={ar.prompt_length_max} / dist={ar.critical_suffix_distance} exceeds window.")
    return None


def law_a11_no_tandem_flat_1792_cap(s: RunContractSpec, m: LawMetadata) -> Optional[LawViolation]:
    d = s.decoding
    if d.tandem_mode and d.tandem_flat_cap is not None and d.tandem_flat_cap < 2560:
        return _viol(m, f"Tandem flat cap {d.tandem_flat_cap} < 2560 truncates Triton kernels mid-fence; decouple prompt/completion >= 2560.")
    if d.max_tokens < 2048:
        return _viol(m, f"Eval max_tokens={d.max_tokens} < 2048 risks closing-fence AST truncation.")
    return None


def law_a12_theta_peft_lora_b_padding_trap(s: RunContractSpec, m: LawMetadata) -> Optional[LawViolation]:
    a = s.adapter
    if a.theta_hypernet_enabled and (a.peft_lora_b_padded or a.lora_b_padding_factor > 2.0):
        return _viol(m, f"Theta PEFT lora_B padding trap ({a.lora_b_padding_factor:.1f}x); use compact rank-aligned packing.")
    if a.theta_hypernet_enabled and a.theta_scaling_mode == "raw":
        return _viol(m, "Theta raw unscaled mode collapses 0-step R2 (-0.64); require scaled03 normalization.")
    return None


def law_a13_looped_core_down_proj_phase_transition(s: RunContractSpec, m: LawMetadata) -> Optional[LawViolation]:
    o = s.optimizer
    if s.architecture.model_family == "inkling2_mini" and o.cold_start_active and o.down_proj_lr_mult > 0.0:
        return _viol(m, f"Cold-start down_proj_lr_mult={o.down_proj_lr_mult} > 0 violates phase-transition law (1.87% drift, V4 -7.22 pp).")
    if s.architecture.model_family == "inkling2_mini" and o.rel_weight_delta > 0.015:
        return _viol(m, f"Looped-core rel_weight_delta={o.rel_weight_delta:.4f} > 0.015 risks Gate #4 stability collapse.")
    return None


def law_a14_zero_spill_and_contamination_promotion_gate(s: RunContractSpec, m: LawMetadata) -> Optional[LawViolation]:
    if not s.governance.contamination_firewall_passed:
        return _viol(m, "7-layer contamination firewall failed; holdout leakage forbids training/promotion.")
    if s.hardware.promotion_candidate and (s.hardware.register_spills > 0 or not s.governance.whitecircle_audit_enabled):
        return _viol(m, f"Promotion gate requires register_spills==0 (got {s.hardware.register_spills}) and White Circle audit enabled.")
    return None


_BASE_INKLING = os.environ.get("HALO_FT_INKLING_DIR", "halo-wt-ft-inkling")
_BASE_SCRATCH = os.environ.get("HALO_SCRATCH_DIR", "halo-scratch")
_BASE_VAULT = os.environ.get("HALO_MATH_VAULT_SNAPSHOT", "claude-math-vault/snapshot")

TRAINING_LAWS: list[RegisteredLaw] = [
    RegisteredLaw(
        LawMetadata(
            law_id="LAW-A01",
            name="No AdamW + Grad-Only SST",
            owner_path=f"{_BASE_INKLING}/halo/optimizers/muon.py",
            epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
            kill_refs=["KILL-B3-nulling-conjectures"],
        ),
        law_a01_no_adamw_grad_only_sst,
    ),
    RegisteredLaw(
        LawMetadata(
            law_id="LAW-A02",
            name="BF16 RTN & down_proj Halving-Cliff Guard",
            owner_path=f"{_BASE_VAULT}/impl/h10_keyed_sr.py",
            epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
            kill_refs=["KILL-G1-P1"],
        ),
        law_a02_bf16_rtn_halving_cliff,
    ),
    RegisteredLaw(
        LawMetadata(
            law_id="LAW-A03",
            name="LoRA SVD Gauge Canonicalization & Norm Balance",
            owner_path=f"{_BASE_INKLING}/scripts/environments/preparation/merge_lora_orthogonal_soup.py",
            epistemic_status="EMPIRICAL_ARCH_SCOPED",
            kill_refs=[],
        ),
        law_a03_lora_svd_gauge_canonical,
    ),
    RegisteredLaw(
        LawMetadata(
            law_id="LAW-A04",
            name="No LoopCD-Hidden on Looped Inkling-2",
            owner_path=f"{_BASE_INKLING}/halo/models/families/inkling2.py",
            epistemic_status="EMPIRICAL_ARCH_SCOPED",
            kill_refs=["KILL-F1-terminal-only-fixed-point"],
        ),
        law_a04_no_loopcd_hidden_inkling2,
    ),
    RegisteredLaw(
        LawMetadata(
            law_id="LAW-A05",
            name="No Weight-Gram / Live-Moving SST Anchor",
            owner_path=f"{_BASE_VAULT}/impl/b3_polar_double_sided_nulling.py",
            epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
            kill_refs=["KILL-B3-nulling-conjectures", "KILL-B4-subspace-shortcuts"],
        ),
        law_a05_no_weight_gram_live_sst_anchor,
    ),
    RegisteredLaw(
        LawMetadata(
            law_id="LAW-A06",
            name="Hard-Gate Vault Kills & No Native BF16 Ref",
            owner_path=f"{_BASE_INKLING}/halo/kernels/distillation_divergences.py",
            epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
            kill_refs=["KILL-A1-sub3gemm-shortcuts", "KILL-D3-4-softcap-ce-bf16-relative"],
        ),
        law_a06_hard_gate_kills_and_no_bf16_ref,
    ),
    RegisteredLaw(
        LawMetadata(
            law_id="LAW-A07",
            name="No Unconditional Lowering Scaffold / Arm C",
            owner_path=f"{_BASE_SCRATCH}/ft_inkling_evidence_bundle/RESEARCH_NOTES.md",
            epistemic_status="EMPIRICAL_ARCH_SCOPED",
            kill_refs=[],
        ),
        law_a07_no_unconditional_scaffold_arm_c,
    ),
    RegisteredLaw(
        LawMetadata(
            law_id="LAW-A08",
            name="SMEM Ceiling & Cross-Arch Schedule Guard (SM90->SM120)",
            owner_path=f"{_BASE_INKLING}/halo/environments/tasks/kernelforge/search_space.py",
            epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
            kill_refs=["KILL-I4-dv-split"],
        ),
        law_a08_smem_arch_schedule_compat,
    ),
    RegisteredLaw(
        LawMetadata(
            law_id="LAW-A09",
            name="Elastic MoE Router delta_bias <= 0 Quantile Clamp",
            owner_path=f"{_BASE_SCRATCH}/moe_growth_research/iter4c_concise_elastic_144e/elastic_inkling2_lora.py",
            epistemic_status="EMPIRICAL_ARCH_SCOPED",
            kill_refs=[],
        ),
        law_a09_elastic_router_delta_bias_nonpositive,
    ),
    RegisteredLaw(
        LawMetadata(
            law_id="LAW-A10",
            name="SWA(1024) Suffix Visibility Guard",
            owner_path=f"{_BASE_INKLING}/halo/models/attention/inkling2_relative_flex.py",
            epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
            kill_refs=[],
        ),
        law_a10_swa_suffix_visibility,
    ),
    RegisteredLaw(
        LawMetadata(
            law_id="LAW-A11",
            name="No Flat Tandem <=1792 Completion Cap",
            owner_path=f"{_BASE_SCRATCH}/vast_tandem_v31_primary/run_task1a.sh",
            epistemic_status="EMPIRICAL_ARCH_SCOPED",
            kill_refs=[],
        ),
        law_a11_no_tandem_flat_1792_cap,
    ),
    RegisteredLaw(
        LawMetadata(
            law_id="LAW-A12",
            name="No Theta 32.5x PEFT lora_B Padding / Raw Trap",
            owner_path=f"{_BASE_SCRATCH}/theta_gate0_audit/results/gate0_report.md",
            epistemic_status="EMPIRICAL_ARCH_SCOPED",
            kill_refs=[],
        ),
        law_a12_theta_peft_lora_b_padding_trap,
    ),
    RegisteredLaw(
        LawMetadata(
            law_id="LAW-A13",
            name="Looped-Core down_proj Freeze & Delta Phase-Transition",
            owner_path=f"{_BASE_INKLING}/halo/optimizers/spectral_polar.py",
            epistemic_status="EMPIRICAL_ARCH_SCOPED",
            kill_refs=[],
        ),
        law_a13_looped_core_down_proj_phase_transition,
    ),
    RegisteredLaw(
        LawMetadata(
            law_id="LAW-A14",
            name="Zero-Spill & Contamination Firewall Promotion Gate",
            owner_path=f"{_BASE_SCRATCH}/kernel_promotion_c13_audit_matrix.md",
            epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
            kill_refs=[],
        ),
        law_a14_zero_spill_and_contamination_promotion_gate,
    ),
]


def check_run_contract(spec: RunContractSpec) -> ContractCheckResult:
    t0 = time.perf_counter()
    violations: list[LawViolation] = []
    for reg in TRAINING_LAWS:
        v = reg.fn(spec, reg.meta)
        if v is not None:
            violations.append(v)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return ContractCheckResult(
        run_id=spec.run_id,
        passed=len(violations) == 0,
        violations=violations,
        laws_evaluated=len(TRAINING_LAWS),
        elapsed_ms=elapsed_ms,
    )
