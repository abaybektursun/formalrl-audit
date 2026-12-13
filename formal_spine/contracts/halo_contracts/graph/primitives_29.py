"""All 29 Triton-lowerable vault primitives (A[8] + C[6] + D[6] + H[6] + I[3]) + Pillar 1 laws (P1-1..6) + auxiliary I4/G6."""

from __future__ import annotations

import os
from typing import Optional

from halo_contracts.graph.vault_bridge import VAULT_ROOT, VaultBridge
from halo_contracts.schemas.kernel_morphism import (
    ErrorEnvelope,
    HardwareBudget,
    KernelMorphism,
    LayoutContract,
    MonoidContract,
    Pillar1Law,
    PrecisionContract,
)
from halo_contracts.schemas.training import EpistemicStatus

CORE_29_IDS: tuple[str, ...] = (
    # Track A (8)
    "A1", "A2", "A3", "A4", "A8", "A9", "A11", "A12",
    # Track C (6)
    "C1", "C2", "C5", "C6", "C7", "C8",
    # Track D (6)
    "D1", "D2", "D3", "D7", "D8", "D9",
    # Track H (6)
    "H1", "H2", "H5", "H6", "H9", "H10",
    # Track I (3)
    "I1", "I2", "I3",
)

assert len(CORE_29_IDS) == 29

_SNAP = VAULT_ROOT / "snapshot"
_INKLING = os.environ.get("HALO_FT_INKLING_DIR", "halo-wt-ft-inkling")
_SCRATCH = os.environ.get("HALO_SCRATCH_DIR", "halo-scratch")

PILLAR1_LAWS: list[Pillar1Law] = [
    Pillar1Law(
        law_id="P1-1",
        name="Architecture SMEM Ceiling & Stage Aliasing Law",
        epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
        owner_path=f"{_INKLING}/halo/environments/tasks/kernelforge/search_space.py",
        kill_refs=["KILL-I4-dv-split"],
        description="Per-CTA SRAM (SymPy symbolic bound) must satisfy sram_bytes <= ARCH_SPECS[arch].max_smem_bytes (99 KiB SM89/SM120, 227 KiB SM90/SM100).",
    ),
    Pillar1Law(
        law_id="P1-2",
        name="Register-File & Zero-Spill Occupancy Law",
        epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
        owner_path=f"{_SCRATCH}/kernel_promotion_c13_audit_matrix.md",
        kill_refs=[],
        description="Per-thread registers <= 255 and regs_per_thread * threads_per_cta <= 65536 (0 register spills).",
    ),
    Pillar1Law(
        law_id="P1-3",
        name="128-Bit Vectorized Load/Store (vec4) & Unit-Stride Law",
        epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
        owner_path=f"{_SCRATCH}/kernel_math_validation/build_ood_math_suite.py",
        kill_refs=[],
        description="Inner contiguous dimension must satisfy (inner_dim * dtype_bytes) % 16 == 0 and inner_stride == 1 across sequential/fused composition.",
    ),
    Pillar1Law(
        law_id="P1-4",
        name="Tensor-Core Tile & Silicon Capability Law (wgmma / tcgen05)",
        epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
        owner_path=f"{_INKLING}/halo/environments/tasks/kernelforge/search_space.py",
        kill_refs=[],
        description="SM90 wgmma requires BLOCK_M >= 64; SM120 workstation Blackwell lacks SM100 tcgen05/TMEM and falls back to mma.sync (min_dot_bm=16).",
    ),
    Pillar1Law(
        law_id="P1-5",
        name="Compaction Order-Determinism & Monoid Associativity Law (KILL-H9-3)",
        epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
        owner_path=str(_SNAP / "kills/KILL-H9-3-unstable-compaction-order.md"),
        kill_refs=["KILL-H9-3", "KILL-D3-1"],
        description="Rejects positional/slot-keyed SR in compaction (requires THM-H10 original-row-id keyed SR) and enforces associative finite-identity monoids.",
    ),
    Pillar1Law(
        law_id="P1-6",
        name="Unbiasedness & Additive Precision-Budget Rematerialization Law (KILL-G1-P1)",
        epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
        owner_path=str(_SNAP / "kills/KILL-G1-P1-rn-budget-coherent.md"),
        kill_refs=["KILL-G1-P1", "KILL-G1-P2"],
        description="Rejects deterministic RTN inside G6 additive squared precision-budget remat (coherent sqrt(N*n) blowup); requires unbiased SR (H10/I3).",
    ),
]


def _status_for_vault(vault_status: str, explicit: Optional[EpistemicStatus] = None) -> EpistemicStatus:
    if explicit is not None:
        return explicit
    if vault_status == "killed":
        return "KILLED"
    if vault_status == "verified":
        return "PROVEN_HUMAN_EXHAUSTIVE"
    return "EMPIRICAL_ARCH_SCOPED"


def _attach_vault(m: KernelMorphism, bridge: VaultBridge) -> KernelMorphism:
    rec = bridge.resolve_theorem(m.theorem_id)
    merged_kills = list(dict.fromkeys(m.kill_refs + rec.kill_ids))
    return m.model_copy(
        update={
            "vault_theorem_path": rec.theorem_path,
            "vault_impl_paths": rec.impl_paths,
            "vault_verify_paths": rec.verify_paths,
            "kill_refs": merged_kills,
        }
    )


# Exact SymPy SRAM formula for A8 K6_chunk_bwd (from impl/a8_plan.py:sram_plan)
_A8_K6_SRAM = (
    "2*C*N + 4*C*bnb + 2*bnb*N + 4*bnb*N + 4*C*N + 4*Hg*C + 2*bnb*P + 2*C*P "
    "+ 4*C*bnb + 8*C*bnb + 4*C*bnb + 4*bnb*P + 4*bk*P + 4*bnb*bk + 16*C"
)
_A8_DEFAULTS = {"C": 128, "N": 128, "P": 64, "Hg": 8, "bnb": 16, "bk": 32}
_A8_SM120_RETILES = [
    {"C": 64, "N": 128, "P": 64, "Hg": 8, "bnb": 8, "bk": 16},
    {"C": 64, "N": 64, "P": 64, "Hg": 8, "bnb": 16, "bk": 16},
    {"C": 32, "N": 128, "P": 64, "Hg": 8, "bnb": 16, "bk": 16},
]

# Exact SymPy SRAM formula for A3 bwd_static (from scratch/coord1/sys-w2/a3_tiles.py:sram_bytes)
_A3_BWD_SRAM = (
    "(BT + LA + K - 1)*BD*2 + (BT + LA + K - 1)*4 + (BT + LA)*K + (BT + LA)*BD*2 "
    "+ (BT + LA)*BD*2 + BT*BD*4 + BD*4 + (BT + LA)*BD*4 + (BT + LA + K - 1)*BD*4 "
    "+ BD*4 + K*BD*4 + K*BD*2"
)

# Exact SymPy SRAM formula for C1 K3_bwd (from impl/c1_packed_gated_bilinear.py:tile_bytes)
_C1_K3_SRAM = "2*(bm*bk + bk*(bn/2)) + 4*bm*(bn/2) + 4*bm*bn + 2*bm*(bn/2) + 4*bk*(bn/2)"

# Exact SymPy SRAM formula for D7 bwd (from impl/d7_fused_head_kernels.py:sram_bytes)
_D7_BWD_SRAM = "BT*BVS_B*2 + BT*BH*2 + BVS_B*BH*2 + BT*BH*4 + BVS_B*BH*4 + BVS_B*4 + BT*5*4"

# Exact SymPy SRAM formula for D8 bwd (from impl/d8_topk_distill_head.py:sram_bytes)
_D8_BWD_SRAM = "BT*BVS_B*2 + BT*BH*2 + BVS_B*BH*2 + BT*BH*4 + BVS_B*BH*4 + BVS_B*4 + BT*(5 + 2*K)*4"

# Exact SymPy SRAM formula for H6 bwd (from impl/h6_batched_prefix_tree_attention.py:sram_bytes)
_H6_BWD_SRAM = "4*BK*D + 8*BK*D + 8*BQ*D + 8*BQ*BK + 8*BQ"


def build_primitives_29(bridge: Optional[VaultBridge] = None) -> dict[str, KernelMorphism]:
    """Instantiate all 29 Triton-lowerable vault primitives dynamically grounded to live REGISTRY.json."""
    vb = bridge or VaultBridge()

    specs: list[KernelMorphism] = [
        # =====================================================================
        # TRACK A (8): Semiseparable Scans & Gated Short Convolutions
        # =====================================================================
        KernelMorphism(
            morphism_id="THM-A1",
            theorem_id="A1",
            track="A",
            name="Sub-3-GEMM Mixed-Precision 1-Semiseparable Contraction",
            role="ssm_conv_mixer",
            epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
            layout=LayoutContract(inner_dim_expr="P", inner_dtype_bytes=2),
            precision=PrecisionContract(operand_dtype="bf16", accumulator_dtype="fp32", output_dtype="bf16"),
            hardware=HardwareBudget(
                sram_formula_expr=_A8_K6_SRAM,
                default_params=_A8_DEFAULTS,
                sram_mode="algebraic_no_fixed_sram_tile",
                vault_sram_source="THM-A1-semisep-sub3gemm.md (algebraic triangular contraction; GPU tiles realized via THM-A8)",
                vault_documented_sram_bytes=None,
                regs_per_thread_expr="128",
                uses_tl_dot=True,
                dot_bm_param="C",
                sm120_retile_candidates=_A8_SM120_RETILES,
            ),
            error=ErrorEnvelope(error_formula_expr="2*u**2 + 128*u32", lipschitz_expr="1"),
        ),
        KernelMorphism(
            morphism_id="THM-A2",
            theorem_id="A2",
            track="A",
            name="Reset-Aware Chunked 1-Semiseparable Zero-5D Adjoint",
            role="ssm_conv_mixer",
            epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
            layout=LayoutContract(inner_dim_expr="P", inner_dtype_bytes=2),
            precision=PrecisionContract(operand_dtype="bf16", accumulator_dtype="fp32", output_dtype="bf16"),
            hardware=HardwareBudget(
                sram_formula_expr=_A8_K6_SRAM,
                default_params=_A8_DEFAULTS,
                sram_mode="algebraic_no_fixed_sram_tile",
                vault_sram_source="THM-A2-zero5d-chunked-adjoint.md (zero-5D boundary adjoint; GPU tiles realized via THM-A8)",
                vault_documented_sram_bytes=None,
                regs_per_thread_expr="128",
                uses_tl_dot=True,
                dot_bm_param="C",
                sm120_retile_candidates=_A8_SM120_RETILES,
            ),
            error=ErrorEnvelope(error_formula_expr="u**2 + 64*u32", lipschitz_expr="1"),
        ),
        KernelMorphism(
            morphism_id="THM-A3",
            theorem_id="A3",
            track="A",
            name="Gated Causal Short Convolution & Branch Algebra",
            role="ssm_conv_mixer",
            epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
            layout=LayoutContract(inner_dim_expr="BD", inner_dtype_bytes=2, order_invariant=True),
            precision=PrecisionContract(operand_dtype="bf16", accumulator_dtype="fp32", output_dtype="bf16"),
            hardware=HardwareBudget(
                sram_formula_expr=_A3_BWD_SRAM,
                default_params={"BT": 128, "BD": 64, "K": 4, "LA": 3},
                sram_mode="explicit_sram_formula",
                vault_sram_source="THM-A3-gated-shortconv-branch-algebra.md & scratch/coord1/sys-w2/a3_tiles.py:sram_bytes('bwd_static',128,64,4)",
                vault_documented_sram_bytes=154404,
                regs_per_thread_expr="96",
                uses_tl_dot=False,
                sm120_retile_candidates=[
                    {"BT": 64, "BD": 64, "K": 4, "LA": 3},
                    {"BT": 32, "BD": 64, "K": 4, "LA": 3},
                ],
            ),
            error=ErrorEnvelope(error_formula_expr="0.87*u", is_bitwise_invariant=True),
        ),
        KernelMorphism(
            morphism_id="THM-A4",
            theorem_id="A4",
            track="A",
            name="Complex-Diagonal & Householder-Plus-Diagonal Chunk Scan",
            role="ssm_conv_mixer",
            epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
            layout=LayoutContract(inner_dim_expr="BV", inner_dtype_bytes=2),
            precision=PrecisionContract(operand_dtype="bf16", accumulator_dtype="fp32", output_dtype="bf16"),
            hardware=HardwareBudget(
                sram_formula_expr="2*op*C*dk + op*C*BV + 2*acc*C*C + (acc + 2*op)*C*C + acc*C*BV + acc*C*dk",
                default_params={"C": 64, "dk": 128, "BV": 128, "op": 2, "acc": 4},
                sram_mode="explicit_sram_formula",
                vault_sram_source="impl/a4_gated_delta_chunk.py:sram_plan(dk=128,dv=128) K1=180224 B",
                vault_documented_sram_bytes=180224,
                regs_per_thread_expr="128",
                uses_tl_dot=True,
                dot_bm_param="C",
                sm120_retile_candidates=[
                    {"C": 32, "dk": 128, "BV": 128, "op": 2, "acc": 4},
                    {"C": 32, "dk": 128, "BV": 64, "op": 2, "acc": 4},
                ],
            ),
            error=ErrorEnvelope(error_formula_expr="2*u**2 + 16*u32"),
        ),
        KernelMorphism(
            morphism_id="THM-A8",
            theorem_id="A8",
            track="A",
            name="Tile-Scheduled 1-Semiseparable Chunk Scan with Segment Resets",
            role="ssm_conv_mixer",
            epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
            layout=LayoutContract(
                input_layout="csr_varlen_packed",
                output_layout="csr_varlen_packed",
                inner_dim_expr="P",
                inner_dtype_bytes=2,
            ),
            precision=PrecisionContract(operand_dtype="bf16", accumulator_dtype="fp32", output_dtype="bf16"),
            hardware=HardwareBudget(
                sram_formula_expr=_A8_K6_SRAM,
                default_params=_A8_DEFAULTS,
                sram_mode="explicit_sram_formula",
                vault_sram_source="impl/a8_plan.py:sram_plan() K6_chunk_bwd=190464 B (186 KiB)",
                vault_documented_sram_bytes=190464,
                regs_per_thread_expr="128",
                uses_tl_dot=True,
                dot_bm_param="C",
                sm120_retile_candidates=_A8_SM120_RETILES,
            ),
            error=ErrorEnvelope(error_formula_expr="2*u**2 + 32*u32", is_bitwise_invariant=True),
        ),
        KernelMorphism(
            morphism_id="THM-A9",
            theorem_id="A9",
            track="A",
            name="Fused K=4 Conv + Chunk Scan Mamba Block (No u Materialised)",
            role="ssm_conv_mixer",
            epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
            layout=LayoutContract(
                input_layout="csr_varlen_packed",
                output_layout="csr_varlen_packed",
                inner_dim_expr="P",
                inner_dtype_bytes=2,
            ),
            precision=PrecisionContract(operand_dtype="bf16", accumulator_dtype="fp32", output_dtype="bf16"),
            hardware=HardwareBudget(
                # A8 K6 minus saved u overlap plus K-tap conv halo/weights (matches V15 bf16x1 = 184.4 KiB = 188,826 B)
                sram_formula_expr=(
                    f"({_A8_K6_SRAM}) - 2*C*P + 2*(C + K - 1)*P + 4*K*P - 2*bnb*P + 6*P*K"
                ),
                default_params={"C": 128, "N": 128, "P": 64, "Hg": 8, "bnb": 16, "bk": 32, "K": 4},
                sram_mode="explicit_sram_formula",
                vault_sram_source="impl/a9_fused_mamba_block.py:FUSED_SRAM_KIB['V15'][0]=184.4 KiB (188826 B)",
                vault_documented_sram_bytes=188826,
                regs_per_thread_expr="144",
                uses_tl_dot=True,
                dot_bm_param="C",
                sm120_retile_candidates=[
                    {"C": 64, "N": 128, "P": 64, "Hg": 8, "bnb": 8, "bk": 16, "K": 4},
                    {"C": 64, "N": 64, "P": 64, "Hg": 8, "bnb": 16, "bk": 16, "K": 4},
                    {"C": 32, "N": 128, "P": 64, "Hg": 8, "bnb": 16, "bk": 16, "K": 4},
                ],
            ),
            error=ErrorEnvelope(error_formula_expr="2*u**2 + 32*u32", is_bitwise_invariant=True),
        ),
        KernelMorphism(
            morphism_id="THM-A11",
            theorem_id="A11",
            track="A",
            name="Segment-Aware Chunking of 1-Semiseparable Scan",
            role="ssm_conv_mixer",
            epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
            layout=LayoutContract(
                input_layout="csr_varlen_packed",
                output_layout="csr_varlen_packed",
                inner_dim_expr="P",
                inner_dtype_bytes=2,
            ),
            precision=PrecisionContract(operand_dtype="bf16", accumulator_dtype="fp32", output_dtype="bf16"),
            hardware=HardwareBudget(
                sram_formula_expr=_A8_K6_SRAM,
                default_params=_A8_DEFAULTS,
                sram_mode="inherits_kernel_sram",
                vault_sram_source="THM-A11-segment-aware-scan.md (runs directly on impl/a8_tiled_semisep_scan.py: 186 KiB)",
                vault_documented_sram_bytes=190464,
                regs_per_thread_expr="128",
                uses_tl_dot=True,
                dot_bm_param="C",
                sm120_retile_candidates=_A8_SM120_RETILES,
            ),
            error=ErrorEnvelope(error_formula_expr="2*u**2 + 32*u32", is_bitwise_invariant=True),
        ),
        KernelMorphism(
            morphism_id="THM-A12",
            theorem_id="A12",
            track="A",
            name="Grouped Short-Segment Scan Programs (Slot-Padded 32)",
            role="ssm_conv_mixer",
            epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
            layout=LayoutContract(
                input_layout="csr_varlen_packed",
                output_layout="slot_padded_32",
                inner_dim_expr="P",
                inner_dtype_bytes=2,
            ),
            precision=PrecisionContract(operand_dtype="bf16", accumulator_dtype="fp32", output_dtype="bf16"),
            hardware=HardwareBudget(
                sram_formula_expr=_A8_K6_SRAM,
                default_params=_A8_DEFAULTS,
                sram_mode="inherits_kernel_sram",
                vault_sram_source="THM-A12-grouped-segment-scan.md ('SRAM <= 192 KiB per program | = A8's kernels (§4)' = 186 KiB)",
                vault_documented_sram_bytes=190464,
                regs_per_thread_expr="128",
                uses_tl_dot=True,
                dot_bm_param="C",
                sm120_retile_candidates=_A8_SM120_RETILES,
            ),
            error=ErrorEnvelope(error_formula_expr="2*u**2 + 32*u32", is_bitwise_invariant=True),
        ),
        # =====================================================================
        # TRACK C (6): MoE Gated-Bilinear & Fused Block-E2M1 + Low-Rank
        # =====================================================================
        KernelMorphism(
            morphism_id="THM-C1",
            theorem_id="C1",
            track="C",
            name="Packed Gated-Bilinear Routed Bank (Lean Saved State)",
            role="moe_ffn",
            epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
            layout=LayoutContract(
                input_layout="panel_packed_gate_up",
                output_layout="contiguous_row_major",
                inner_dim_expr="bn",
                inner_dtype_bytes=2,
            ),
            precision=PrecisionContract(operand_dtype="bf16", accumulator_dtype="fp32", output_dtype="bf16"),
            hardware=HardwareBudget(
                sram_formula_expr=_C1_K3_SRAM,
                default_params={"bm": 128, "bn": 128, "bk": 64},
                sram_mode="explicit_sram_formula",
                vault_sram_source="impl/c1_packed_gated_bilinear.py:tile_bytes()['K3_bwd'] = 155648 B (152 KiB)",
                vault_documented_sram_bytes=155648,
                regs_per_thread_expr="128",
                uses_tl_dot=True,
                dot_bm_param="bm",
                sm120_retile_candidates=[
                    {"bm": 64, "bn": 128, "bk": 64},
                    {"bm": 64, "bn": 64, "bk": 64},
                ],
            ),
            error=ErrorEnvelope(error_formula_expr="2*u"),
        ),
        KernelMorphism(
            morphism_id="THM-C2",
            theorem_id="C2",
            track="C",
            name="Fused Block-E2M1 + Thin Low-Rank Contractions",
            role="moe_ffn",
            epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
            layout=LayoutContract(
                input_layout="block_e2m1_nibbles",
                output_layout="contiguous_row_major",
                inner_dim_expr="bn",
                inner_dtype_bytes=2,
            ),
            precision=PrecisionContract(operand_dtype="e2m1_nvfp4", accumulator_dtype="fp32", output_dtype="bf16"),
            hardware=HardwareBudget(
                sram_formula_expr="6*bm*bn + bn*bk/2 + 2*bn*(bk/16) + 8*bm*bk + 64*bm + 4*bm*bs + 2*bs*bk",
                default_params={"bm": 64, "bn": 128, "bk": 128, "bs": 32},
                sram_mode="explicit_sram_formula",
                vault_sram_source="impl/c2_fused_e2m1_lowrank.py:sram_bytes()['adj'] = 145408 B (142 KiB)",
                vault_documented_sram_bytes=145408,
                regs_per_thread_expr="128",
                uses_tl_dot=True,
                dot_bm_param="bm",
                sm120_retile_candidates=[
                    {"bm": 64, "bn": 64, "bk": 64, "bs": 16},
                    {"bm": 32, "bn": 128, "bk": 64, "bs": 16},
                ],
            ),
            error=ErrorEnvelope(error_formula_expr="u + 1/261"),
        ),
        KernelMorphism(
            morphism_id="THM-C5",
            theorem_id="C5",
            track="C",
            name="Transposed Fused E2M1 Adjoint Kernel (Fixed Sum Order)",
            role="moe_ffn",
            epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
            layout=LayoutContract(
                input_layout="block_e2m1_nibbles",
                output_layout="contiguous_row_major",
                inner_dim_expr="bn",
                inner_dtype_bytes=2,
            ),
            precision=PrecisionContract(operand_dtype="e2m1_nvfp4", accumulator_dtype="fp32", output_dtype="fp32"),
            hardware=HardwareBudget(
                sram_formula_expr="bk*bn*4 + bk*(bn/16)*4 + bk*bn/2 + bk*bm*4 + bn*bm*4",
                default_params={"bm": 64, "bn": 64, "bk": 256},
                sram_mode="explicit_sram_formula",
                vault_sram_source="impl/c5_fused_e2m1_adjoint.py:TILE_BYTES = 159744 B (156 KiB)",
                vault_documented_sram_bytes=159744,
                regs_per_thread_expr="112",
                uses_tl_dot=False,
                sm120_retile_candidates=[
                    {"bm": 64, "bn": 64, "bk": 128},
                    {"bm": 32, "bn": 64, "bk": 128},
                ],
            ),
            error=ErrorEnvelope(error_formula_expr="u", is_bitwise_invariant=True),
        ),
        KernelMorphism(
            morphism_id="THM-C6",
            theorem_id="C6",
            track="C",
            name="Lean16 Saved State ((1,8,7) Bias-Split Pre-Activations)",
            role="moe_ffn",
            epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
            layout=LayoutContract(
                input_layout="panel_packed_gate_up",
                output_layout="contiguous_row_major",
                inner_dim_expr="bn",
                inner_dtype_bytes=2,
            ),
            precision=PrecisionContract(operand_dtype="bf16", accumulator_dtype="fp32", output_dtype="bf16"),
            hardware=HardwareBudget(
                sram_formula_expr="2*(bm*bk + bk*(bn/2)) + 4*bm*(bn/2) + 2*bm*bn + 2*bm*(bn/2) + 4*bk*(bn/2)",
                default_params={"bm": 128, "bn": 128, "bk": 64},
                sram_mode="inherits_kernel_sram",
                vault_sram_source="THM-C6-lean16-saved-state.md (C1 K3_bwd with 16-bit Z saved state = 122880 B = 120 KiB)",
                vault_documented_sram_bytes=122880,
                regs_per_thread_expr="112",
                uses_tl_dot=True,
                dot_bm_param="bm",
                sm120_retile_candidates=[
                    {"bm": 64, "bn": 128, "bk": 64},
                    {"bm": 64, "bn": 64, "bk": 64},
                ],
            ),
            error=ErrorEnvelope(error_formula_expr="2*u"),
        ),
        KernelMorphism(
            morphism_id="THM-C7",
            theorem_id="C7",
            track="C",
            name="Small-Bucket Register Paths & Single-Read Fused E2M1 Adjoint",
            role="moe_ffn",
            epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
            layout=LayoutContract(
                input_layout="block_e2m1_nibbles",
                output_layout="contiguous_row_major",
                inner_dim_expr="bn",
                inner_dtype_bytes=2,
            ),
            precision=PrecisionContract(operand_dtype="e2m1_nvfp4", accumulator_dtype="fp32", output_dtype="fp32"),
            hardware=HardwareBudget(
                sram_formula_expr="bk*((bn/16)*8 + (bn/16)*2 + 128) + bm*bn*4",
                default_params={"bm": 16, "bn": 256, "bk": 128},
                sram_mode="explicit_sram_formula",
                vault_sram_source="impl/c7_small_bucket_e2m1_adjoint.py:TILE_ADJ = 53248 B (52 KiB)",
                vault_documented_sram_bytes=53248,
                regs_per_thread_expr="96",
                uses_tl_dot=False,
                sm120_retile_candidates=[{"bm": 16, "bn": 256, "bk": 128}],
            ),
            error=ErrorEnvelope(error_formula_expr="u", is_bitwise_invariant=True),
        ),
        KernelMorphism(
            morphism_id="THM-C8",
            theorem_id="C8",
            track="C",
            name="Up-Only (up16) & Regime-Gated (auto) 16-Bit Saved State",
            role="moe_ffn",
            epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
            layout=LayoutContract(
                input_layout="panel_packed_gate_up",
                output_layout="contiguous_row_major",
                inner_dim_expr="bn",
                inner_dtype_bytes=2,
            ),
            precision=PrecisionContract(operand_dtype="bf16", accumulator_dtype="fp32", output_dtype="bf16"),
            hardware=HardwareBudget(
                sram_formula_expr="2*(bm*bk + bk*(bn/2)) + 4*bm*(bn/2) + 3*bm*bn + 2*bm*(bn/2) + 4*bk*(bn/2)",
                default_params={"bm": 128, "bn": 128, "bk": 64},
                sram_mode="inherits_kernel_sram",
                vault_sram_source="THM-C8-regime-gated-lean16.md (C1 K3_bwd with up16 6B/elem Z state = 139264 B = 136 KiB)",
                vault_documented_sram_bytes=139264,
                regs_per_thread_expr="112",
                uses_tl_dot=True,
                dot_bm_param="bm",
                sm120_retile_candidates=[
                    {"bm": 64, "bn": 128, "bk": 64},
                    {"bm": 64, "bn": 64, "bk": 64},
                ],
            ),
            error=ErrorEnvelope(error_formula_expr="1.502*u"),
        ),
        # =====================================================================
        # TRACK D (6): Streaming Divergence Monoids & Fused Vocab Heads
        # =====================================================================
        KernelMorphism(
            morphism_id="THM-D1",
            theorem_id="D1",
            track="D",
            name="Streaming Divergence Monoids Between Softcapped-Softmax Laws",
            role="loss_head",
            epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
            layout=LayoutContract(inner_dim_expr="d", inner_dtype_bytes=4),
            precision=PrecisionContract(operand_dtype="bf16", accumulator_dtype="fp32", output_dtype="fp32"),
            monoid=MonoidContract(is_streaming_monoid=True, associative=True, state_scalars_per_row=4, exact_finite_identity=True),
            hardware=HardwareBudget(
                sram_formula_expr="8*blk + 4*(2*d + 2*r + 2*k)",
                default_params={"blk": 4096, "d": 1024, "r": 16, "k": 4},
                sram_mode="explicit_sram_formula",
                vault_sram_source="THM-D1-streaming-divergence-monoids.md L239: '8N*blk + 4N*(2d+2r+2k)' (40 KiB/row = 41120 B)",
                vault_documented_sram_bytes=40960,
                regs_per_thread_expr="64",
                uses_tl_dot=False,
                sm120_retile_candidates=[{"blk": 4096, "d": 1024, "r": 16, "k": 4}],
            ),
            error=ErrorEnvelope(error_formula_expr="16*u32"),
        ),
        KernelMorphism(
            morphism_id="THM-D2",
            theorem_id="D2",
            track="D",
            name="Top-K Teacher with Residual Tail (K+1)-Bucket Monoid",
            role="loss_head",
            epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
            layout=LayoutContract(inner_dim_expr="BH", inner_dtype_bytes=2),
            precision=PrecisionContract(operand_dtype="bf16", accumulator_dtype="fp32", output_dtype="fp32"),
            monoid=MonoidContract(is_streaming_monoid=True, associative=True, state_scalars_per_row=6, exact_finite_identity=True),
            hardware=HardwareBudget(
                sram_formula_expr=_D8_BWD_SRAM,
                default_params={"K": 32, "BT": 64, "BH": 128, "BVS_B": 128},
                sram_mode="algebraic_no_fixed_sram_tile",
                vault_sram_source="THM-D2-topk-tail-reconstruction.md (algebraic K+1 monoid; GPU SRAM realized by THM-D8)",
                vault_documented_sram_bytes=None,
                regs_per_thread_expr="96",
                uses_tl_dot=True,
                dot_bm_param="BT",
                sm120_retile_candidates=[
                    {"K": 32, "BT": 64, "BH": 64, "BVS_B": 64},
                    {"K": 32, "BT": 32, "BH": 64, "BVS_B": 64},
                ],
            ),
            error=ErrorEnvelope(error_formula_expr="32*u32"),
        ),
        KernelMorphism(
            morphism_id="THM-D3",
            theorem_id="D3",
            track="D",
            name="Round- and Scalar-Optimal Shard-Parallel Loss Protocols",
            role="loss_head",
            epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
            layout=LayoutContract(
                input_layout="sharded_vocab",
                output_layout="contiguous_row_major",
                inner_dim_expr="BH",
                inner_dtype_bytes=2,
            ),
            precision=PrecisionContract(operand_dtype="bf16", accumulator_dtype="fp32", output_dtype="fp32"),
            monoid=MonoidContract(is_streaming_monoid=True, associative=True, state_scalars_per_row=3, exact_finite_identity=True),
            hardware=HardwareBudget(
                sram_formula_expr=_D7_BWD_SRAM,
                default_params={"BT": 64, "BH": 128, "BVS_B": 128},
                sram_mode="inherits_kernel_sram",
                vault_sram_source="THM-D3-shard-parallel-loss-protocols.md (3-scalar TP protocol realized inside THM-D7: 165632 B)",
                vault_documented_sram_bytes=165632,
                regs_per_thread_expr="96",
                uses_tl_dot=True,
                dot_bm_param="BT",
                sm120_retile_candidates=[
                    {"BT": 32, "BH": 128, "BVS_B": 64},
                    {"BT": 64, "BH": 64, "BVS_B": 64},
                ],
            ),
            error=ErrorEnvelope(error_formula_expr="24*u32"),
        ),
        KernelMorphism(
            morphism_id="THM-D7",
            theorem_id="D7",
            track="D",
            name="Fused Active-Row Softcapped CE & One-Pass Log-Prob + Entropy",
            role="loss_head",
            epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
            layout=LayoutContract(
                input_layout="csr_varlen_packed",
                output_layout="contiguous_row_major",
                inner_dim_expr="BH",
                inner_dtype_bytes=2,
            ),
            precision=PrecisionContract(operand_dtype="bf16", accumulator_dtype="fp32", output_dtype="fp32"),
            monoid=MonoidContract(is_streaming_monoid=True, associative=True, state_scalars_per_row=5, exact_finite_identity=True),
            hardware=HardwareBudget(
                sram_formula_expr=_D7_BWD_SRAM,
                default_params={"BT": 64, "BH": 128, "BVS_B": 128},
                sram_mode="explicit_sram_formula",
                vault_sram_source="impl/d7_fused_head_kernels.py:sram_bytes()['bwd'] = 165632 B (161.75 KiB)",
                vault_documented_sram_bytes=165632,
                regs_per_thread_expr="112",
                uses_tl_dot=True,
                dot_bm_param="BT",
                sm120_retile_candidates=[
                    {"BT": 64, "BH": 64, "BVS_B": 64},
                    {"BT": 32, "BH": 128, "BVS_B": 64},
                    {"BT": 32, "BH": 64, "BVS_B": 64},
                ],
            ),
            error=ErrorEnvelope(error_formula_expr="2*u + 16*u32"),
        ),
        KernelMorphism(
            morphism_id="THM-D8",
            theorem_id="D8",
            track="D",
            name="Numerically Stable Top-K Distillation Head Inside Fused Head",
            role="loss_head",
            epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
            layout=LayoutContract(
                input_layout="slot_padded_32",
                output_layout="contiguous_row_major",
                inner_dim_expr="BH",
                inner_dtype_bytes=2,
            ),
            precision=PrecisionContract(operand_dtype="bf16", accumulator_dtype="fp32", output_dtype="fp32"),
            monoid=MonoidContract(is_streaming_monoid=True, associative=True, state_scalars_per_row=5, exact_finite_identity=True),
            hardware=HardwareBudget(
                sram_formula_expr=_D8_BWD_SRAM,
                default_params={"K": 32, "BT": 64, "BH": 128, "BVS_B": 128},
                sram_mode="explicit_sram_formula",
                vault_sram_source="impl/d8_topk_distill_head.py:sram_bytes(K=32,BT=64)['bwd'] = 182016 B (177.75 KiB)",
                vault_documented_sram_bytes=182016,
                regs_per_thread_expr="128",
                uses_tl_dot=True,
                dot_bm_param="BT",
                sm120_retile_candidates=[
                    {"K": 32, "BT": 64, "BH": 64, "BVS_B": 64},
                    {"K": 32, "BT": 32, "BH": 64, "BVS_B": 64},
                ],
            ),
            error=ErrorEnvelope(error_formula_expr="2*u + 32*u32"),
        ),
        KernelMorphism(
            morphism_id="THM-D9",
            theorem_id="D9",
            track="D",
            name="Clipped Student Tail Inside Fused Top-K Distillation Head",
            role="loss_head",
            epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
            layout=LayoutContract(
                input_layout="slot_padded_32",
                output_layout="contiguous_row_major",
                inner_dim_expr="BH",
                inner_dtype_bytes=2,
            ),
            precision=PrecisionContract(operand_dtype="bf16", accumulator_dtype="fp32", output_dtype="fp32"),
            monoid=MonoidContract(is_streaming_monoid=True, associative=True, state_scalars_per_row=7, exact_finite_identity=True),
            hardware=HardwareBudget(
                sram_formula_expr=f"({_D8_BWD_SRAM}) + BT*16",
                default_params={"K": 32, "BT": 64, "BH": 128, "BVS_B": 128, "mc": 64},
                sram_mode="explicit_sram_formula",
                vault_sram_source="impl/d9_clipped_tail_head.py:sram_bytes(K=32,BT=64,mc=64)['bwd'] = 183040 B (178.75 KiB)",
                vault_documented_sram_bytes=183040,
                regs_per_thread_expr="128",
                uses_tl_dot=True,
                dot_bm_param="BT",
                sm120_retile_candidates=[
                    {"K": 32, "BT": 64, "BH": 64, "BVS_B": 64, "mc": 64},
                    {"K": 32, "BT": 32, "BH": 64, "BVS_B": 64, "mc": 64},
                ],
            ),
            error=ErrorEnvelope(error_formula_expr="2*u + 32*u32"),
        ),
        # =====================================================================
        # TRACK H (6): Prefix-Tree Attention, FP4 Best-of-K, Compaction & Keyed SR
        # =====================================================================
        KernelMorphism(
            morphism_id="THM-H1",
            theorem_id="H1",
            track="H",
            name="Shared-Prefix (Radix-Tree) Unified Engine",
            role="prefix_tree",
            epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
            layout=LayoutContract(
                input_layout="csr_varlen_packed",
                output_layout="radix_tree_prefix",
                inner_dim_expr="D",
                inner_dtype_bytes=2,
            ),
            precision=PrecisionContract(operand_dtype="bf16", accumulator_dtype="fp32", output_dtype="bf16"),
            hardware=HardwareBudget(
                sram_formula_expr=_H6_BWD_SRAM,
                default_params={"D": 128, "BQ": 32, "BK": 64},
                sram_mode="inherits_kernel_sram",
                vault_sram_source="THM-H1-shared-prefix-engine.md (radix-tree attention/scan lowered via H6/A8: 147712 B for D=128)",
                vault_documented_sram_bytes=147712,
                regs_per_thread_expr="128",
                uses_tl_dot=True,
                dot_bm_param="BQ",
                sm120_retile_candidates=[
                    {"D": 128, "BQ": 16, "BK": 32},
                    {"D": 128, "BQ": 32, "BK": 32},
                ],
            ),
            error=ErrorEnvelope(error_formula_expr="u + 16*u32", is_bitwise_invariant=True),
        ),
        KernelMorphism(
            morphism_id="THM-H2",
            theorem_id="H2",
            track="H",
            name="Walsh-Hadamard Randomized Incoherence + Block-E2M1 Quantization",
            role="quant_sr",
            epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
            layout=LayoutContract(
                input_layout="contiguous_row_major",
                output_layout="block_e2m1_nibbles",
                inner_dim_expr="b",
                inner_dtype_bytes=2,
            ),
            precision=PrecisionContract(operand_dtype="bf16", accumulator_dtype="fp32", output_dtype="e2m1_nvfp4"),
            hardware=HardwareBudget(
                sram_formula_expr="4*T*b*(1 + nrot) + 2*T*b",
                default_params={"T": 256, "b": 16, "nrot": 1},
                sram_mode="inherits_kernel_sram",
                vault_sram_source="THM-H2-hadamard-e2m1-block-quantization.md (single-rotation tile of H5 schedule: 40960 B = 40 KiB)",
                vault_documented_sram_bytes=40960,
                regs_per_thread_expr="64",
                uses_tl_dot=False,
                sm120_retile_candidates=[{"T": 256, "b": 16, "nrot": 1}],
            ),
            error=ErrorEnvelope(error_formula_expr="0.01925"),
        ),
        KernelMorphism(
            morphism_id="THM-H5",
            theorem_id="H5",
            track="H",
            name="Per-Block Best-of-K FP4 Encoding Selection (Never-Worse Guard)",
            role="quant_sr",
            epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
            layout=LayoutContract(
                input_layout="contiguous_row_major",
                output_layout="block_e2m1_nibbles",
                inner_dim_expr="b",
                inner_dtype_bytes=2,
            ),
            precision=PrecisionContract(operand_dtype="bf16", accumulator_dtype="fp32", output_dtype="e2m1_nvfp4"),
            hardware=HardwareBudget(
                sram_formula_expr="4*T*b*(1 + nrot) + 2*T*b + 24*T",
                default_params={"T": 256, "b": 32, "nrot": 3},
                sram_mode="explicit_sram_formula",
                vault_sram_source="THM-H5-best-of-k-fp4.md §6: 4*T*b*(1+#rot)+2*T*b+24*T (THREE_BIT b=32: 150 KiB = 153600 B)",
                vault_documented_sram_bytes=153600,
                regs_per_thread_expr="80",
                uses_tl_dot=False,
                sm120_retile_candidates=[
                    {"T": 128, "b": 32, "nrot": 3},
                    {"T": 64, "b": 32, "nrot": 3},
                ],
            ),
            error=ErrorEnvelope(error_formula_expr="0.014"),
        ),
        KernelMorphism(
            morphism_id="THM-H6",
            theorem_id="H6",
            track="H",
            name="Batched-Prefix Tree Attention (Bitwise Equal + Fixed-Order dK/dV)",
            role="attention",
            epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
            layout=LayoutContract(
                input_layout="radix_tree_prefix",
                output_layout="csr_varlen_packed",
                inner_dim_expr="D",
                inner_dtype_bytes=2,
            ),
            precision=PrecisionContract(operand_dtype="bf16", accumulator_dtype="fp32", output_dtype="bf16"),
            monoid=MonoidContract(is_streaming_monoid=True, associative=True, state_scalars_per_row=2, exact_finite_identity=True),
            hardware=HardwareBudget(
                sram_formula_expr=_H6_BWD_SRAM,
                default_params={"D": 128, "BQ": 32, "BK": 64},
                sram_mode="explicit_sram_formula",
                vault_sram_source="impl/h6_batched_prefix_tree_attention.py:sram_bytes(D=128,bwd=True) = 147712 B (144.25 KiB)",
                vault_documented_sram_bytes=147712,
                regs_per_thread_expr="128",
                uses_tl_dot=True,
                dot_bm_param="BQ",
                sm120_retile_candidates=[
                    {"D": 128, "BQ": 32, "BK": 32},
                    {"D": 128, "BQ": 16, "BK": 32},
                ],
            ),
            error=ErrorEnvelope(error_formula_expr="u + 16*u32", is_bitwise_invariant=True),
        ),
        KernelMorphism(
            morphism_id="THM-H9",
            theorem_id="H9",
            track="H",
            name="Host-Sync-Free Row Compaction Between Halting Depths",
            role="frontend_compaction",
            epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
            layout=LayoutContract(
                input_layout="contiguous_row_major",
                output_layout="contiguous_row_major",
                inner_dim_expr="BN",
                inner_dtype_bytes=2,
                order_invariant=True,
                requires_row_id_key=True,
                preserves_row_id_key=True,
            ),
            precision=PrecisionContract(operand_dtype="bf16", accumulator_dtype="fp32", output_dtype="bf16"),
            hardware=HardwareBudget(
                sram_formula_expr="stages*(BM*BK + BK*BN)*2 + BM*BN*4",
                default_params={"BM": 128, "BN": 128, "BK": 64, "stages": 2},
                sram_mode="explicit_sram_formula",
                vault_sram_source="impl/h9_halting_compaction.py:sram_bytes(128,128,64,2) = 131072 B (128 KiB)",
                vault_documented_sram_bytes=131072,
                regs_per_thread_expr="112",
                uses_tl_dot=True,
                dot_bm_param="BM",
                sm120_retile_candidates=[
                    {"BM": 64, "BN": 128, "BK": 64, "stages": 2},
                    {"BM": 64, "BN": 64, "BK": 64, "stages": 2},
                ],
            ),
            error=ErrorEnvelope(error_formula_expr="0", is_bitwise_invariant=True),
            forbidden_compositions=["positional_sr"],
        ),
        KernelMorphism(
            morphism_id="THM-H10",
            theorem_id="H10",
            track="H",
            name="Counter-Based Row-ID-Keyed Stochastic Rounding (Philox-10 / splitmix1)",
            role="quant_sr",
            epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
            layout=LayoutContract(
                input_layout="contiguous_row_major",
                output_layout="contiguous_row_major",
                inner_dim_expr="BN",
                inner_dtype_bytes=2,
                order_invariant=True,
                requires_row_id_key=True,
                preserves_row_id_key=True,
            ),
            precision=PrecisionContract(
                operand_dtype="fp32",
                accumulator_dtype="fp32",
                output_dtype="bf16",
                rounding_mode="keyed_sr_h10",
                unbiased=True,
            ),
            hardware=HardwareBudget(
                sram_formula_expr="BM*BN*(4 + 2)",
                default_params={"BM": 128, "BN": 128},
                sram_mode="explicit_sram_formula",
                vault_sram_source="impl/h10_keyed_sr.py:sram_bytes(128,128) = 98304 B (96 KiB)",
                vault_documented_sram_bytes=98304,
                regs_per_thread_expr="64",
                uses_tl_dot=False,
                sm120_retile_candidates=[
                    {"BM": 128, "BN": 128},
                    {"BM": 64, "BN": 128},
                ],
            ),
            error=ErrorEnvelope(
                error_formula_expr="u",
                bias_expr="0",
                is_bitwise_invariant=True,
                additive_variance_valid=True,
            ),
        ),
        # =====================================================================
        # TRACK I (3): Wide/Asymmetric Attention, Varlen CSR, FP8 Replay + Norm
        # =====================================================================
        KernelMorphism(
            morphism_id="THM-I1",
            theorem_id="I1",
            track="I",
            name="Tiled Online Softmax for Wide (D=512) & Asymmetric (192/128) Heads",
            role="attention",
            epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
            layout=LayoutContract(
                input_layout="csr_varlen_packed",
                output_layout="csr_varlen_packed",
                inner_dim_expr="Dv",
                inner_dtype_bytes=2,
            ),
            precision=PrecisionContract(operand_dtype="bf16", accumulator_dtype="fp32", output_dtype="bf16"),
            monoid=MonoidContract(is_streaming_monoid=True, associative=True, state_scalars_per_row=3, exact_finite_identity=True),
            hardware=HardwareBudget(
                sram_formula_expr=(
                    "2*BNB*Dqk + 2*BNB*Dv + 4*BNB*Dqk + 4*BNB*Dv + 2*Rb*Dqk + 2*Rb*Dv "
                    "+ 4*Rb*BNB + 4*Rb*BNB + 4*Rb*BNB + 4*Rb*Dqk + 8*Rb"
                ),
                default_params={"Dqk": 512, "Dv": 512, "Rb": 16, "BNB": 16},
                sram_mode="explicit_sram_formula",
                vault_sram_source="impl/i1_wide_asymmetric_softmax.py:sram_plan(512,512,G=4)['bwd'] = 167040 B (163.125 KiB)",
                vault_documented_sram_bytes=167040,
                regs_per_thread_expr="144",
                uses_tl_dot=True,
                dot_bm_param="Rb",
                sm120_retile_candidates=[
                    {"Dqk": 512, "Dv": 512, "Rb": 8, "BNB": 8},
                    {"Dqk": 512, "Dv": 512, "Rb": 4, "BNB": 16},
                ],
            ),
            error=ErrorEnvelope(error_formula_expr="u + 16*u32", is_bitwise_invariant=True),
        ),
        KernelMorphism(
            morphism_id="THM-I2",
            theorem_id="I2",
            track="I",
            name="Zero-Padding Variable-Length CSR Compaction & Segmented Equivalence",
            role="frontend_compaction",
            epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
            layout=LayoutContract(
                input_layout="contiguous_row_major",
                output_layout="csr_varlen_packed",
                inner_dim_expr="BN",
                inner_dtype_bytes=2,
                order_invariant=True,
                preserves_row_id_key=True,
            ),
            precision=PrecisionContract(operand_dtype="bf16", accumulator_dtype="fp32", output_dtype="bf16", rounding_mode="exact", unbiased=True),
            hardware=HardwareBudget(
                sram_formula_expr="2*BM*BN + 4*BM",
                default_params={"BM": 128, "BN": 128},
                sram_mode="explicit_sram_formula",
                vault_sram_source="THM-I2-varlen-compaction.md §4 (BM=BN=128 bf16 gather/scatter tile = 33280 B = 32.5 KiB)",
                vault_documented_sram_bytes=33280,
                regs_per_thread_expr="48",
                uses_tl_dot=False,
                sm120_retile_candidates=[{"BM": 128, "BN": 128}],
            ),
            error=ErrorEnvelope(error_formula_expr="0", is_bitwise_invariant=True),
        ),
        KernelMorphism(
            morphism_id="THM-I3",
            theorem_id="I3",
            track="I",
            name="Block-128 E4M3 Replay Compression (Unbiased) & Sync-Free Scaled Norm",
            role="quant_sr",
            epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
            layout=LayoutContract(
                input_layout="contiguous_row_major",
                output_layout="block_fp8_e4m3",
                inner_dim_expr="128",
                inner_dtype_bytes=1,
                order_invariant=True,
                preserves_row_id_key=True,
            ),
            precision=PrecisionContract(
                operand_dtype="bf16",
                accumulator_dtype="fp32",
                output_dtype="fp8_e4m3",
                rounding_mode="fp8_unbiased_i3",
                unbiased=True,
            ),
            hardware=HardwareBudget(
                sram_formula_expr="TILE_M*128*(2 + 1) + TILE_M",
                default_params={"TILE_M": 64},
                sram_mode="explicit_sram_formula",
                vault_sram_source="impl/i3_fp8_replay_and_fused_norm.py L35: 64*128*(2+1)+64 = 24640 B (24.06 KiB)",
                vault_documented_sram_bytes=24640,
                regs_per_thread_expr="64",
                uses_tl_dot=False,
                sm120_retile_candidates=[{"TILE_M": 64}],
            ),
            error=ErrorEnvelope(error_formula_expr="2**-4", bias_expr="0", additive_variance_valid=True),
        ),
    ]

    registry = {m.theorem_id: _attach_vault(m, vb) for m in specs}
    assert tuple(registry.keys()) == CORE_29_IDS
    return registry


def build_auxiliary_morphisms(bridge: Optional[VaultBridge] = None) -> dict[str, KernelMorphism]:
    """Auxiliary morphisms outside the core 29: I4 (SM90-killed / SM120 D=512 rescue), G6 (remat planner), and negative kill witnesses."""
    vb = bridge or VaultBridge()
    aux: list[KernelMorphism] = [
        KernelMorphism(
            morphism_id="THM-I4-SM120",
            theorem_id="I4",
            track="I",
            name="D_V-Split Two-Program Attention (Killed on SM90; SM120 99 KiB D=512 Rescue)",
            role="attention",
            is_core_29=False,
            epistemic_status="EMPIRICAL_ARCH_SCOPED",
            layout=LayoutContract(
                input_layout="csr_varlen_packed",
                output_layout="csr_varlen_packed",
                inner_dim_expr="Dv_half",
                inner_dtype_bytes=2,
            ),
            precision=PrecisionContract(operand_dtype="bf16", accumulator_dtype="fp32", output_dtype="bf16"),
            monoid=MonoidContract(is_streaming_monoid=True, associative=True, state_scalars_per_row=3, exact_finite_identity=True),
            hardware=HardwareBudget(
                sram_formula_expr="2*R*Dqk + 4*R*Dv_half + 2*BN*DS + 2*BN*DS + 4*R*BN + 2*R*BN + 12*R",
                default_params={"R": 64, "Dqk": 512, "Dv_half": 256, "BN": 64, "DS": 128},
                sram_mode="explicit_sram_formula",
                vault_sram_source="impl/i4_dv_split_attention.py:sram_plan(512,512,G=4,splits=2)['fwd'] = 189184 B (SM90); SM120 retile R=32,BN=32,DS=64 = 80256 B (78.38 KiB)",
                vault_documented_sram_bytes=189184,
                regs_per_thread_expr="128",
                uses_tl_dot=True,
                dot_bm_param="R",
                sm120_retile_candidates=[
                    {"R": 32, "Dqk": 512, "Dv_half": 256, "BN": 32, "DS": 64},
                    {"R": 16, "Dqk": 512, "Dv_half": 256, "BN": 32, "DS": 64},
                ],
            ),
            error=ErrorEnvelope(error_formula_expr="u + 16*u32", is_bitwise_invariant=True),
            kill_refs=["KILL-I4-dv-split"],
            notes="KILLED on SM90 (no >30% HBM reduction; I1 fits 192 KiB). Rescues D=512 on SM120 where unsplit I1 O_acc alone takes 64 KiB/32-rows.",
        ),
        KernelMorphism(
            morphism_id="THM-G6",
            theorem_id="G6",
            track="G",
            name="Certified Precision-Budgeted Rematerialization Planner (Additive SR Variance Budget)",
            role="remat_planner",
            is_core_29=False,
            epistemic_status="PROVEN_HUMAN_EXHAUSTIVE",
            layout=LayoutContract(inner_dim_expr="128", inner_dtype_bytes=2),
            precision=PrecisionContract(
                operand_dtype="bf16",
                accumulator_dtype="fp32",
                output_dtype="bf16",
                rounding_mode="keyed_sr_h10",
                unbiased=True,
                requires_additive_variance_budget=True,
            ),
            hardware=HardwareBudget(
                sram_formula_expr="0",
                default_params={},
                sram_mode="algebraic_no_fixed_sram_tile",
                vault_sram_source="THM-G6-precision-remat-planner.md (host-side Lagrangian DP planner)",
                vault_documented_sram_bytes=0,
                regs_per_thread_expr="32",
            ),
            error=ErrorEnvelope(error_formula_expr="u", bias_expr="0", additive_variance_valid=True),
            kill_refs=["KILL-G1-P1", "KILL-G1-P2"],
        ),
        # Negative witness: slot-keyed positional SR (triggers KILL-H9-3 when composed with H9/I2)
        KernelMorphism(
            morphism_id="WITNESS-SLOT-SR",
            theorem_id="H9",
            track="H",
            name="Slot-Keyed Positional SR (Violates KILL-H9-3 under Compaction)",
            role="quant_sr",
            is_core_29=False,
            epistemic_status="KILLED",
            layout=LayoutContract(
                inner_dim_expr="128",
                inner_dtype_bytes=2,
                order_invariant=False,
                requires_row_id_key=False,
                preserves_row_id_key=False,
            ),
            precision=PrecisionContract(
                operand_dtype="fp32",
                accumulator_dtype="fp32",
                output_dtype="bf16",
                rounding_mode="positional_sr",
                unbiased=True,
            ),
            hardware=HardwareBudget(
                sram_formula_expr="BM*BN*(4 + 2)",
                default_params={"BM": 128, "BN": 128},
                regs_per_thread_expr="64",
            ),
            error=ErrorEnvelope(error_formula_expr="u", is_bitwise_invariant=False),
            kill_refs=["KILL-H9-3"],
        ),
        # Negative witness: RTN storage (triggers KILL-G1-P1 when composed with G6 remat)
        KernelMorphism(
            morphism_id="WITNESS-RTN-STORAGE",
            theorem_id="G6",
            track="G",
            name="Deterministic BF16 RTN Activation Storage (Violates KILL-G1-P1 in G6 Remat)",
            role="quant_sr",
            is_core_29=False,
            epistemic_status="KILLED",
            layout=LayoutContract(inner_dim_expr="128", inner_dtype_bytes=2),
            precision=PrecisionContract(
                operand_dtype="fp32",
                accumulator_dtype="fp32",
                output_dtype="bf16",
                rounding_mode="rtn",
                unbiased=False,
            ),
            hardware=HardwareBudget(
                sram_formula_expr="BM*BN*(4 + 2)",
                default_params={"BM": 128, "BN": 128},
                regs_per_thread_expr="48",
            ),
            error=ErrorEnvelope(
                error_formula_expr="sqrt(N*n)*u",
                bias_expr="u/2",
                additive_variance_valid=False,
            ),
            kill_refs=["KILL-G1-P1"],
        ),
    ]
    return {m.morphism_id: _attach_vault(m, vb) for m in aux}
