"""Sub-Domain A: 8-Facet RunContractSpec and EpistemicStatus taxonomy."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

EpistemicStatus = Literal[
    "PROVEN_LEAN",
    "PROVEN_HUMAN_EXHAUSTIVE",
    "EMPIRICAL_ARCH_SCOPED",
    "KILLED",
]

ArchName = Literal["SM89", "SM90", "SM100", "SM103", "SM120"]


class PrecisionFacet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    weight_dtype: Literal["bf16", "fp32", "fp8", "nvfp4"] = "bf16"
    compute_dtype: Literal["bf16", "fp32"] = "bf16"
    down_proj_dtype: Literal["fp32", "bf16"] = "fp32"
    loop_gate_dtype: Literal["fp32", "bf16"] = "fp32"
    self_attn_rounding: Literal[
        "fp32", "bf16_rtn", "bf16_sr_positional", "bf16_sr_keyed_h10"
    ] = "bf16_sr_keyed_h10"
    soup_cast_dtype: Literal["fp32", "bf16_rtn", "bf16_sr_keyed_h10"] = "fp32"
    soup_delta_ulp_ratio: float = Field(default=10.0, ge=0.0)


class OptimizerFacet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Literal["muon", "adamw", "sgd", "none"] = "muon"
    sst_enabled: bool = False
    sst_mode: Literal["none", "grad_only", "weight_gram", "double_sided_b3"] = "none"
    sst_anchor_mode: Literal["none", "frozen_base", "live_moving"] = "none"
    sst_protect_rank: int = Field(default=0, ge=0)
    down_proj_lr_mult: float = Field(default=0.0, ge=0.0)
    loop_gate_lr_mult: float = Field(default=0.25, ge=0.0)
    lora_scope: Literal["none", "full", "attention", "expert_sparse", "elastic_bank"] = "attention"
    rel_weight_delta: float = Field(default=0.0, ge=0.0)
    cold_start_active: bool = False


class AdapterFacet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    soup_method: Literal["none", "linear", "svd_ortho", "qr_svd_canonical"] = "none"
    gauge_canonicalized: bool = True
    svd_delta_norm: float = Field(default=0.0, ge=0.0)
    base_soup_norm: float = Field(default=0.0, ge=0.0)
    theta_hypernet_enabled: bool = False
    peft_lora_b_padded: bool = False
    lora_b_padding_factor: float = Field(default=1.0, ge=1.0)
    theta_scaling_mode: Literal["none", "raw", "scaled03"] = "none"


class RoutingFacet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    moe_total_experts: int = Field(default=128, ge=1)
    moe_active_experts: int = Field(default=8, ge=1)
    elastic_cloning: bool = False
    router_delta_bias_max: float = 0.0
    quantile_clamp_nonpositive: bool = True
    general_bleed_cap_pct: float = Field(default=0.5, ge=0.0)


class ArchitectureFacet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_family: Literal["inkling2_mini", "nemotron_h", "gpt_oss", "gemma4", "generic"] = "inkling2_mini"
    loop_count: int = Field(default=3, ge=1)
    loop_cd_mode: Literal["none", "logit_cd", "hidden_state_cd"] = "none"
    sliding_window: Optional[int] = None
    prompt_length_max: int = Field(default=2048, ge=1)
    critical_suffix_distance: int = Field(default=0, ge=0)
    has_global_attention_anchor: bool = True


class DecodingFacet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_tokens: int = Field(default=2560, ge=64)
    tandem_mode: bool = False
    tandem_flat_cap: Optional[int] = None
    unconditional_scaffold_enabled: bool = False
    scaffold_gated_on_speedup: bool = True
    unclosed_fence_eos_mask: bool = True
    ast_stub_retry: bool = True


class GovernanceFacet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vault_kills_checked: bool = True
    uses_killed_shortcut_ids: list[str] = Field(default_factory=list)
    hard_gate_kills_enabled: bool = True
    reference_parity_mode: Literal["fp64_oracle", "fp32_ref", "bf16_native_ref"] = "fp64_oracle"
    whitecircle_audit_enabled: bool = True
    contamination_firewall_passed: bool = True


class HardwareFacet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_arch: ArchName = "SM90"
    schedule_compiled_for_arch: ArchName = "SM90"
    smem_bytes_required: int = Field(default=65536, ge=0)
    register_spills: int = Field(default=0, ge=0)
    promotion_candidate: bool = False


class RunContractSpec(BaseModel):
    """8-facet typed contract for every training, souping, or evaluation run."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    description: str = ""
    epistemic_status: EpistemicStatus = "EMPIRICAL_ARCH_SCOPED"
    precision: PrecisionFacet = Field(default_factory=PrecisionFacet)
    optimizer: OptimizerFacet = Field(default_factory=OptimizerFacet)
    adapter: AdapterFacet = Field(default_factory=AdapterFacet)
    routing: RoutingFacet = Field(default_factory=RoutingFacet)
    architecture: ArchitectureFacet = Field(default_factory=ArchitectureFacet)
    decoding: DecodingFacet = Field(default_factory=DecodingFacet)
    governance: GovernanceFacet = Field(default_factory=GovernanceFacet)
    hardware: HardwareFacet = Field(default_factory=HardwareFacet)


class LawMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    law_id: str
    name: str
    owner_path: str
    epistemic_status: EpistemicStatus
    kill_refs: list[str] = Field(default_factory=list)
    severity: Literal["HARD_REJECT", "WARN"] = "HARD_REJECT"


class LawViolation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    law_id: str
    name: str
    severity: Literal["HARD_REJECT", "WARN"] = "HARD_REJECT"
    epistemic_status: EpistemicStatus
    owner_path: str
    kill_refs: list[str] = Field(default_factory=list)
    message: str


class ContractCheckResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    passed: bool
    violations: list[LawViolation] = Field(default_factory=list)
    laws_evaluated: int
    elapsed_ms: float
