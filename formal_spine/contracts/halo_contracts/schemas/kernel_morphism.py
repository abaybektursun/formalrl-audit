"""Sub-Domain B: Typed KernelMorphism schema and exact GPU ARCH_SPECS (SM89/SM90/SM100/SM120)."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from halo_contracts.schemas.training import EpistemicStatus

TargetArch = Literal["SM89", "SM90", "SM100", "SM120"]

TensorLayout = Literal[
    "contiguous_row_major",
    "csr_varlen_packed",
    "radix_tree_prefix",
    "panel_packed_gate_up",
    "block_e2m1_nibbles",
    "slot_padded_32",
    "sharded_vocab",
    "block_fp8_e4m3",
]

RoundingMode = Literal[
    "exact",
    "rtn",
    "positional_sr",
    "keyed_sr_h10",
    "fp8_unbiased_i3",
]

PrimitiveRole = Literal[
    "frontend_compaction",
    "prefix_tree",
    "ssm_conv_mixer",
    "attention",
    "moe_ffn",
    "quant_sr",
    "loss_head",
    "remat_planner",
]


class ArchSpec(BaseModel):
    """Exact silicon parameters for SMEM, register file, Tensor Core, and roofline validation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    arch: TargetArch
    device_name: str
    sm_count: int
    max_smem_bytes: int
    smem_per_sm_bytes: int
    max_regs_per_thread: int = 255
    max_regs_per_sm: int = 65536
    max_threads_per_sm: int
    l2_cache_bytes: int
    hbm_bw_gbps: float
    bf16_tc_tflops: float
    fp8_tc_tflops: float = 0.0
    fp4_tc_tflops: float = 0.0
    fp64_ratio: float
    supports_wgmma: bool
    supports_tcgen05: bool
    min_dot_bm: int
    tmem_bytes_per_sm: int = 0

    @property
    def max_smem_kib(self) -> float:
        return self.max_smem_bytes / 1024.0

    @property
    def ridge_ai(self) -> float:
        return (self.bf16_tc_tflops * 1e12) / (self.hbm_bw_gbps * 1e9)


ARCH_SPECS: dict[TargetArch, ArchSpec] = {
    "SM89": ArchSpec(
        arch="SM89",
        device_name="NVIDIA L40S",
        sm_count=142,
        max_smem_bytes=99 * 1024,
        smem_per_sm_bytes=100 * 1024,
        max_threads_per_sm=1536,
        l2_cache_bytes=96 * 1024 * 1024,
        hbm_bw_gbps=864.0,
        bf16_tc_tflops=362.05,
        fp8_tc_tflops=733.0,
        fp64_ratio=1.0 / 64.0,
        supports_wgmma=False,
        supports_tcgen05=False,
        min_dot_bm=16,
    ),
    "SM90": ArchSpec(
        arch="SM90",
        device_name="NVIDIA H100 80GB HBM3",
        sm_count=132,
        max_smem_bytes=227 * 1024,
        smem_per_sm_bytes=228 * 1024,
        max_threads_per_sm=2048,
        l2_cache_bytes=50 * 1024 * 1024,
        hbm_bw_gbps=3350.0,
        bf16_tc_tflops=989.0,
        fp8_tc_tflops=1979.0,
        fp64_ratio=0.5,
        supports_wgmma=True,
        supports_tcgen05=False,
        min_dot_bm=64,
    ),
    "SM100": ArchSpec(
        arch="SM100",
        device_name="NVIDIA B200",
        sm_count=148,
        max_smem_bytes=227 * 1024,
        smem_per_sm_bytes=228 * 1024,
        max_threads_per_sm=2048,
        l2_cache_bytes=126 * 1024 * 1024,
        hbm_bw_gbps=8000.0,
        bf16_tc_tflops=2250.0,
        fp8_tc_tflops=4500.0,
        fp4_tc_tflops=9000.0,
        fp64_ratio=0.5,
        supports_wgmma=True,
        supports_tcgen05=True,
        min_dot_bm=64,
        tmem_bytes_per_sm=256 * 1024,
    ),
    "SM120": ArchSpec(
        arch="SM120",
        device_name="NVIDIA RTX PRO 6000 Blackwell Server Edition",
        sm_count=188,
        max_smem_bytes=99 * 1024,
        smem_per_sm_bytes=100 * 1024,
        max_threads_per_sm=1536,
        l2_cache_bytes=128 * 1024 * 1024,
        hbm_bw_gbps=1792.0,
        bf16_tc_tflops=504.0,
        fp8_tc_tflops=1008.0,
        fp4_tc_tflops=2016.0,
        fp64_ratio=1.0 / 64.0,
        supports_wgmma=False,
        supports_tcgen05=False,
        min_dot_bm=16,
    ),
}


class LayoutContract(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_layout: TensorLayout = "contiguous_row_major"
    output_layout: TensorLayout = "contiguous_row_major"
    inner_dim_expr: str = "128"
    inner_dtype_bytes: int = 2
    inner_stride: int = 1
    alignment_bytes: int = 16
    order_invariant: bool = True
    requires_row_id_key: bool = False
    preserves_row_id_key: bool = True


class PrecisionContract(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operand_dtype: Literal["bf16", "fp32", "fp8_e4m3", "e2m1_nvfp4"] = "bf16"
    accumulator_dtype: Literal["fp32", "fp64"] = "fp32"
    output_dtype: Literal["bf16", "fp32", "fp8_e4m3", "e2m1_nvfp4"] = "bf16"
    rounding_mode: RoundingMode = "rtn"
    unbiased: bool = False
    requires_additive_variance_budget: bool = False
    uses_fp64_hot_loop: bool = False


class MonoidContract(BaseModel):
    model_config = ConfigDict(extra="forbid")

    is_streaming_monoid: bool = False
    associative: bool = True
    state_scalars_per_row: int = 0
    exact_finite_identity: bool = True
    reduction_order_fixed: bool = True


class HardwareBudget(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sram_formula_expr: str
    default_params: dict[str, int]
    sram_mode: Literal[
        "explicit_sram_formula",
        "inherits_kernel_sram",
        "algebraic_no_fixed_sram_tile",
    ] = "explicit_sram_formula"
    vault_sram_source: str = ""
    vault_documented_sram_bytes: Optional[int] = None
    regs_per_thread_expr: str = "96"
    threads_per_cta: int = 128
    uses_tl_dot: bool = False
    dot_bm_param: Optional[str] = None
    requires_wgmma: bool = False
    requires_tcgen05: bool = False
    sm120_retile_candidates: list[dict[str, int]] = Field(default_factory=list)


class ErrorEnvelope(BaseModel):
    model_config = ConfigDict(extra="forbid")

    error_formula_expr: str
    lipschitz_expr: str = "1"
    bias_expr: str = "0"
    is_bitwise_invariant: bool = False
    additive_variance_valid: bool = True


class KernelMorphism(BaseModel):
    """Typed compositional morphism f: A -> B for a Triton-lowerable vault primitive."""

    model_config = ConfigDict(extra="forbid")

    morphism_id: str
    theorem_id: str
    track: Literal["A", "C", "D", "G", "H", "I"]
    name: str
    role: PrimitiveRole
    is_core_29: bool = True
    epistemic_status: EpistemicStatus
    layout: LayoutContract
    precision: PrecisionContract
    monoid: MonoidContract = Field(default_factory=MonoidContract)
    hardware: HardwareBudget
    error: ErrorEnvelope
    vault_theorem_path: Optional[str] = None
    vault_impl_paths: list[str] = Field(default_factory=list)
    vault_verify_paths: list[str] = Field(default_factory=list)
    kill_refs: list[str] = Field(default_factory=list)
    forbidden_compositions: list[str] = Field(default_factory=list)
    notes: str = ""


class Pillar1Law(BaseModel):
    """Compositional kernel law P1-1..P1-6."""

    model_config = ConfigDict(extra="forbid")

    law_id: str
    name: str
    epistemic_status: EpistemicStatus
    owner_path: str
    kill_refs: list[str] = Field(default_factory=list)
    description: str
