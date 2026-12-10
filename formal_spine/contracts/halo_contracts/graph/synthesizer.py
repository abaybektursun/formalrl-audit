"""Sub-Domain B Forward & Backward Compositional Synthesizer over the 29 Vault Primitives (+ I4 SM120 / G6)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from halo_contracts.graph.primitives_29 import build_auxiliary_morphisms, build_primitives_29
from halo_contracts.graph.propagator import (
    CompositionGraph,
    CompositionMode,
    GraphValidationResult,
    retile_for_arch,
)
from halo_contracts.graph.vault_bridge import VaultBridge
from halo_contracts.schemas.kernel_morphism import KernelMorphism, PrimitiveRole, TargetArch


@dataclass
class SynthesizedPipeline:
    name: str
    direction: str
    arch: TargetArch
    stages: list[str]
    retile_map: dict[str, dict[str, int]]
    validation: GraphValidationResult


class KernelSynthesizer:
    """Forward and backward typed synthesis over the 29 Triton-lowerable primitives + I4/G6."""

    def __init__(self, bridge: Optional[VaultBridge] = None) -> None:
        self.bridge = bridge or VaultBridge()
        self.core_29: dict[str, KernelMorphism] = build_primitives_29(self.bridge)
        self.aux: dict[str, KernelMorphism] = build_auxiliary_morphisms(self.bridge)
        self.catalog: dict[str, KernelMorphism] = {}
        for m in self.core_29.values():
            self.catalog[m.theorem_id] = m
            self.catalog[m.morphism_id] = m
        for m in self.aux.values():
            self.catalog[m.morphism_id] = m
            if m.theorem_id not in self.catalog:
                self.catalog[m.theorem_id] = m

    def _resolve_params(
        self,
        m: KernelMorphism,
        arch: TargetArch,
        auto_retile: bool,
    ) -> dict[str, int]:
        if not auto_retile:
            return dict(m.hardware.default_params)
        rt = retile_for_arch(m, target_arch=arch)
        if rt.retiled_valid and rt.retiled_params is not None:
            return dict(rt.retiled_params)
        return dict(m.hardware.default_params)

    def synthesize_forward(
        self,
        name: str,
        stage_ids: list[str],
        arch: TargetArch = "SM120",
        edge_modes: Optional[list[CompositionMode]] = None,
        shared_savings: Optional[list[int]] = None,
        auto_retile: bool = True,
    ) -> SynthesizedPipeline:
        """Forward synthesis: lower an ordered sequence of primitives, auto-retiling each stage for target arch."""
        cg = CompositionGraph(name=name, arch=arch)
        retile_map: dict[str, dict[str, int]] = {}
        keys: list[str] = []

        for sid in stage_ids:
            m = self.catalog[sid]
            params = self._resolve_params(m, arch=arch, auto_retile=auto_retile)
            retile_map[m.morphism_id] = params
            keys.append(cg.add_morphism(m, params=params))

        modes = edge_modes or ["sequential"] * max(0, len(keys) - 1)
        savings = shared_savings or [0] * max(0, len(keys) - 1)
        for i in range(len(keys) - 1):
            cg.connect(keys[i], keys[i + 1], mode=modes[i], shared_buffer_savings_bytes=savings[i])

        val = cg.propagate()
        return SynthesizedPipeline(
            name=name,
            direction="forward",
            arch=arch,
            stages=[self.catalog[sid].morphism_id for sid in stage_ids],
            retile_map=retile_map,
            validation=val,
        )

    def synthesize_backward(
        self,
        name: str,
        target_role: PrimitiveRole,
        upstream_roles: list[PrimitiveRole],
        arch: TargetArch = "SM120",
        require_unbiased_sr: bool = False,
        require_bitwise_compaction: bool = False,
        prefer_ids: Optional[list[str]] = None,
        auto_retile: bool = True,
    ) -> SynthesizedPipeline:
        """Backward synthesis: start from target sink role and resolve compliant upstream stages back to input."""
        preferred = set(prefer_ids or [])
        all_roles = list(upstream_roles) + [target_role]
        chosen_reverse: list[KernelMorphism] = []

        # Walk backward from sink role to source role, filtering against P1-5 / P1-6 / arch capabilities
        for role in reversed(all_roles):
            candidates = [
                m for m in list(self.core_29.values()) + [self.aux["THM-I4-SM120"], self.aux["THM-G6"]]
                if m.role == role and m.epistemic_status != "KILLED"
            ]
            if require_unbiased_sr and role == "quant_sr":
                candidates = [c for c in candidates if c.precision.unbiased and c.error.additive_variance_valid]
            if require_bitwise_compaction and role == "quant_sr":
                candidates = [c for c in candidates if c.precision.rounding_mode == "keyed_sr_h10"]
            if arch == "SM90":
                candidates = [c for c in candidates if c.theorem_id != "I4"]

            # Score: preferred first, then fits arch (after retile if allowed), then lowest error
            scored: list[tuple[int, int, float, KernelMorphism]] = []
            for c in candidates:
                rt = retile_for_arch(c, target_arch=arch) if auto_retile else None
                fits = rt.retiled_valid if rt is not None else False
                pref_rank = 0 if (c.theorem_id in preferred or c.morphism_id in preferred) else 1
                fit_rank = 0 if fits else 1
                scored.append((fit_rank, pref_rank, float(rt.retiled_sram_bytes or 10**9) if rt else 10**9, c))
            scored.sort(key=lambda t: (t[0], t[1], t[2]))
            if not scored:
                raise ValueError(f"Backward synthesis found no candidate for role={role} on {arch}")
            chosen_reverse.append(scored[0][3])

        ordered_ids = [m.morphism_id for m in reversed(chosen_reverse)]
        res = self.synthesize_forward(name=name, stage_ids=ordered_ids, arch=arch, auto_retile=auto_retile)
        res.direction = "backward"
        return res

    def synthesize_top3_targets(self, arch: TargetArch = "SM120") -> dict[str, SynthesizedPipeline]:
        """Synthesize and verify our Top-3 target compositions on target_arch (default SM120)."""
        # Target 1: H10 -> M8-Fast + H9/I3 (halting compaction -> keyed SR -> FP8 replay/norm)
        t1 = self.synthesize_forward(
            name="Target1_H10_M8Fast_H9_I3",
            stage_ids=["H9", "H10", "I3"],
            arch=arch,
            edge_modes=["sequential", "sequential"],
            auto_retile=True,
        )

        # Target 2: Iter 4d + C2/C7/C8/H5 (FP4 best-of-K -> C2 fused E2M1+LoRA -> C7 small-bucket adjoint -> C8 regime-gated Lean16)
        t2 = self.synthesize_forward(
            name="Target2_Iter4d_H5_C2_C7_C8",
            stage_ids=["H5", "C2", "C7", "C8"],
            arch=arch,
            edge_modes=["sequential", "sequential", "sequential"],
            auto_retile=True,
        )

        # Target 3: I2 ∘ H1/H6 ∘ A9/A12 ∘ D8/D9 + I4 SM120
        # On SM120, include THM-I4-SM120 (D_V-split rescue for D=512); on SM90, use I1 instead (I4 is killed on SM90)
        wide_attn_stage = "THM-I4-SM120" if arch == "SM120" else "I1"
        t3 = self.synthesize_forward(
            name="Target3_I2_H1_H6_I4SM120_A9_A12_D8_D9",
            stage_ids=["I2", "H1", "H6", wide_attn_stage, "A9", "A12", "D8", "D9"],
            arch=arch,
            auto_retile=True,
        )

        return {
            "target_1_h10_m8fast_h9_i3": t1,
            "target_2_iter4d_h5_c2_c7_c8": t2,
            "target_3_i2_h1_h6_a9_a12_d8_d9_i4_sm120": t3,
        }
