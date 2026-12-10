"""Sub-Domain B NetworkX Compositional Propagator with SymPy/mpmath SRAM, Reg, vec4, Error, and Pillar 1 Law Checking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

import mpmath as mp
import networkx as nx
import sympy as sp

from halo_contracts.schemas.kernel_morphism import (
    ARCH_SPECS,
    ArchSpec,
    KernelMorphism,
    TargetArch,
)

# Standard floating-point unit roundoffs: (1,8,7) bf16 u = 2^-8, binary32 u32 = 2^-24
BF16_U = mp.mpf(2) ** -8
FP32_U = mp.mpf(2) ** -24

CompositionMode = Literal["sequential", "fused"]


@dataclass
class Pillar1Violation:
    law_id: str
    kill_ref: Optional[str]
    node_or_edge: str
    message: str


@dataclass
class NodeEvaluation:
    morphism_id: str
    theorem_id: str
    arch: TargetArch
    params: dict[str, int]
    sram_bytes: int
    sram_kib: float
    sram_limit_bytes: int
    sram_fits: bool
    regs_per_thread: int
    total_cta_regs: int
    regs_fit: bool
    vec4_aligned: bool
    error_bound: float
    bias_bound: float
    unbiased: bool
    violations: list[Pillar1Violation] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return len(self.violations) == 0


@dataclass
class RetileResult:
    morphism_id: str
    theorem_id: str
    source_arch: TargetArch
    target_arch: TargetArch
    original_sram_bytes: int
    overflowed_target: bool
    retiled_params: Optional[dict[str, int]]
    retiled_sram_bytes: Optional[int]
    retiled_valid: bool
    reason: str


@dataclass
class GraphValidationResult:
    name: str
    arch: TargetArch
    nodes: dict[str, NodeEvaluation]
    edges: list[dict]
    peak_sram_bytes: int
    peak_sram_kib: float
    peak_regs_per_thread: int
    all_vec4_aligned: bool
    propagated_error_bound: float
    propagated_bias_bound: float
    unbiased_preserved: bool
    violations: list[Pillar1Violation]

    @property
    def valid(self) -> bool:
        return len(self.violations) == 0


def _build_local_symbols(params: dict[str, int]) -> dict[str, sp.Symbol]:
    reserved = ("N", "n", "C", "S", "Q", "E", "I", "O", "K", "L", "u", "u32")
    syms = {name: sp.Symbol(name) for name in reserved}
    for k in params:
        syms[k] = sp.Symbol(k)
    return syms


def _sympy_eval_int(expr_str: str, params: dict[str, int]) -> int:
    local_syms = _build_local_symbols(params)
    expr = sp.sympify(expr_str, locals=local_syms)
    subs = {local_syms[k]: int(v) for k, v in params.items()}
    val = expr.subs(subs)
    return int(sp.N(val))


def _sympy_eval_mpf(expr_str: str, params: dict[str, int], u_val: mp.mpf = BF16_U, u32_val: mp.mpf = FP32_U) -> mp.mpf:
    local_syms = _build_local_symbols(params)
    expr = sp.sympify(expr_str, locals=local_syms)
    subs: dict[sp.Symbol, object] = {local_syms[k]: int(v) for k, v in params.items()}
    subs[local_syms["u"]] = float(u_val)
    subs[local_syms["u32"]] = float(u32_val)
    # Default symbolic chain sizes for worst-case witness expressions like sqrt(N*n)*u
    if local_syms["N"] in expr.free_symbols and "N" not in params:
        subs[local_syms["N"]] = 12
    if local_syms["n"] in expr.free_symbols and "n" not in params:
        subs[local_syms["n"]] = 64
    val = expr.subs(subs)
    return mp.mpf(str(sp.N(val, 20)))


def eval_sram_bytes(m: KernelMorphism, params: Optional[dict[str, int]] = None) -> int:
    merged = dict(m.hardware.default_params)
    if params:
        merged.update(params)
    return _sympy_eval_int(m.hardware.sram_formula_expr, merged)


def eval_regs_per_thread(m: KernelMorphism, params: Optional[dict[str, int]] = None) -> int:
    merged = dict(m.hardware.default_params)
    if params:
        merged.update(params)
    return _sympy_eval_int(m.hardware.regs_per_thread_expr, merged)


def eval_vec4_aligned(m: KernelMorphism, params: Optional[dict[str, int]] = None) -> bool:
    merged = dict(m.hardware.default_params)
    if params:
        merged.update(params)
    inner_dim = _sympy_eval_int(m.layout.inner_dim_expr, merged)
    byte_width = inner_dim * m.layout.inner_dtype_bytes
    return m.layout.inner_stride == 1 and (byte_width % m.layout.alignment_bytes == 0)


def evaluate_node(
    m: KernelMorphism,
    arch: TargetArch,
    params: Optional[dict[str, int]] = None,
) -> NodeEvaluation:
    """Evaluate a single KernelMorphism against Pillar 1 laws (P1-1..P1-6) on target arch."""
    spec: ArchSpec = ARCH_SPECS[arch]
    merged = dict(m.hardware.default_params)
    if params:
        merged.update(params)

    sram = eval_sram_bytes(m, merged)
    regs = eval_regs_per_thread(m, merged)
    total_regs = regs * m.hardware.threads_per_cta
    vec4 = eval_vec4_aligned(m, merged)
    err = float(_sympy_eval_mpf(m.error.error_formula_expr, merged))
    bias = float(_sympy_eval_mpf(m.error.bias_expr, merged))

    violations: list[Pillar1Violation] = []

    # P1-1: SMEM ceiling
    if sram > spec.max_smem_bytes:
        violations.append(
            Pillar1Violation(
                law_id="P1-1",
                kill_ref="KILL-I4-dv-split" if m.theorem_id in ("I1", "I4") else None,
                node_or_edge=m.morphism_id,
                message=f"{m.morphism_id} SMEM {sram} B ({sram/1024:.2f} KiB) > {spec.max_smem_bytes} B ({spec.max_smem_kib:.0f} KiB) on {arch}.",
            )
        )

    # P1-2: Register-file & zero-spill occupancy
    if regs > spec.max_regs_per_thread or total_regs > spec.max_regs_per_sm:
        violations.append(
            Pillar1Violation(
                law_id="P1-2",
                kill_ref=None,
                node_or_edge=m.morphism_id,
                message=f"{m.morphism_id} register budget exceeded: {regs}/thread ({total_regs}/CTA) on {arch}.",
            )
        )

    # P1-3: vec4 128-bit alignment & unit-stride
    if not vec4:
        violations.append(
            Pillar1Violation(
                law_id="P1-3",
                kill_ref=None,
                node_or_edge=m.morphism_id,
                message=f"{m.morphism_id} violates 128-bit vec4 alignment (inner_dim={m.layout.inner_dim_expr}, stride={m.layout.inner_stride}).",
            )
        )

    # P1-4: Silicon capability (wgmma / tcgen05 / SM90 min_dot_bm)
    if m.hardware.requires_tcgen05 and not spec.supports_tcgen05:
        violations.append(
            Pillar1Violation(
                law_id="P1-4",
                kill_ref=None,
                node_or_edge=m.morphism_id,
                message=f"{m.morphism_id} requires tcgen05/TMEM unavailable on {arch}.",
            )
        )
    if m.hardware.requires_wgmma and not spec.supports_wgmma:
        violations.append(
            Pillar1Violation(
                law_id="P1-4",
                kill_ref=None,
                node_or_edge=m.morphism_id,
                message=f"{m.morphism_id} requires wgmma unavailable on {arch}.",
            )
        )
    if m.hardware.uses_tl_dot and m.hardware.dot_bm_param and m.hardware.dot_bm_param in merged:
        dot_bm = int(merged[m.hardware.dot_bm_param])
        # wgmma / tcgen05 require arch-native min_dot_bm (64 on SM90/SM100);
        # warp-level mma.sync fallback via tl.dot requires >= 16 across all NVIDIA architectures.
        uses_warpgroup_mma = m.hardware.requires_wgmma or m.hardware.requires_tcgen05
        required_min_bm = spec.min_dot_bm if uses_warpgroup_mma else min(spec.min_dot_bm, 16)
        if dot_bm < required_min_bm:
            violations.append(
                Pillar1Violation(
                    law_id="P1-4",
                    kill_ref=None,
                    node_or_edge=m.morphism_id,
                    message=(
                        f"{m.morphism_id} tl.dot tile {m.hardware.dot_bm_param}={dot_bm} "
                        f"< {required_min_bm} minimum on {arch} "
                        f"({'wgmma/tcgen05' if uses_warpgroup_mma else 'mma.sync'})."
                    ),
                )
            )

    # Arch-scoped kill: I4 was KILLED on SM90 (no >30% HBM reduction, dominated by I1)
    if m.theorem_id == "I4" and arch == "SM90":
        violations.append(
            Pillar1Violation(
                law_id="P1-1",
                kill_ref="KILL-I4-dv-split",
                node_or_edge=m.morphism_id,
                message="THM-I4 is KILLED on SM90 (KILL-I4-dv-split: only -21..-25% staged bytes at 1.5x FLOPs; use I1 on SM90, reserve I4 for SM120 99 KiB rescue).",
            )
        )

    # P1-5: Streaming monoid associativity & finite identity
    if m.monoid.is_streaming_monoid and (not m.monoid.associative or not m.monoid.exact_finite_identity):
        violations.append(
            Pillar1Violation(
                law_id="P1-5",
                kill_ref="KILL-D3-1",
                node_or_edge=m.morphism_id,
                message=f"{m.morphism_id} streaming monoid lacks associativity or exact finite identity (KILL-D3-1).",
            )
        )

    return NodeEvaluation(
        morphism_id=m.morphism_id,
        theorem_id=m.theorem_id,
        arch=arch,
        params=merged,
        sram_bytes=sram,
        sram_kib=round(sram / 1024.0, 3),
        sram_limit_bytes=spec.max_smem_bytes,
        sram_fits=(sram <= spec.max_smem_bytes),
        regs_per_thread=regs,
        total_cta_regs=total_regs,
        regs_fit=(regs <= spec.max_regs_per_thread and total_regs <= spec.max_regs_per_sm),
        vec4_aligned=vec4,
        error_bound=err,
        bias_bound=bias,
        unbiased=m.precision.unbiased,
        violations=violations,
    )


def check_edge_laws(
    f: KernelMorphism,
    g: KernelMorphism,
    mode: CompositionMode,
    arch: TargetArch,
    eval_f: NodeEvaluation,
    eval_g: NodeEvaluation,
    shared_buffer_savings_bytes: int = 0,
) -> tuple[list[Pillar1Violation], dict]:
    """Validate Pillar 1 compositional laws across edge f -> g (sequential ';' or fused '⊗')."""
    spec = ARCH_SPECS[arch]
    edge_label = f"{f.morphism_id} {'⊗' if mode == 'fused' else ';'} {g.morphism_id}"
    violations: list[Pillar1Violation] = []

    if mode == "fused":
        effective_savings = min(shared_buffer_savings_bytes, min(eval_f.sram_bytes, eval_g.sram_bytes))
        combined_sram = eval_f.sram_bytes + eval_g.sram_bytes - effective_savings
        combined_regs = eval_f.regs_per_thread + eval_g.regs_per_thread // 2
        fused_threads = max(f.hardware.threads_per_cta, g.hardware.threads_per_cta)
        combined_cta_regs = combined_regs * fused_threads
        if combined_sram > spec.max_smem_bytes:
            violations.append(
                Pillar1Violation(
                    law_id="P1-1",
                    kill_ref=None,
                    node_or_edge=edge_label,
                    message=f"Fused {edge_label} SMEM {combined_sram} B ({combined_sram/1024:.2f} KiB) > {spec.max_smem_bytes} B on {arch}.",
                )
            )
        if combined_regs > spec.max_regs_per_thread or combined_cta_regs > spec.max_regs_per_sm:
            violations.append(
                Pillar1Violation(
                    law_id="P1-2",
                    kill_ref=None,
                    node_or_edge=edge_label,
                    message=(
                        f"Fused {edge_label} register budget exceeded: {combined_regs}/thread "
                        f"({combined_cta_regs}/CTA > {spec.max_regs_per_sm} or > {spec.max_regs_per_thread}/thread)."
                    ),
                )
            )
    else:
        combined_sram = max(eval_f.sram_bytes, eval_g.sram_bytes)
        combined_regs = max(eval_f.regs_per_thread, eval_g.regs_per_thread)

    # P1-5 / KILL-H9-3: Compaction (H9 / I2) composed with slot-keyed/positional SR
    pair = (f, g)
    has_compaction = any(m.theorem_id in ("H9", "I2") or m.role == "frontend_compaction" for m in pair)
    has_positional_sr = any(m.precision.rounding_mode == "positional_sr" for m in pair)
    if has_compaction and has_positional_sr:
        violations.append(
            Pillar1Violation(
                law_id="P1-5",
                kill_ref="KILL-H9-3",
                node_or_edge=edge_label,
                message=(
                    f"KILL-H9-3 VIOLATION on {edge_label}: slot-keyed/positional SR under row compaction breaks "
                    "bitwise invariance after scatter (~33% mismatch); require THM-H10 original-row-id keyed SR."
                ),
            )
        )
    for m in pair:
        other = g if m is f else f
        if other.precision.rounding_mode in m.forbidden_compositions:
            if not any(v.kill_ref == "KILL-H9-3" for v in violations):
                violations.append(
                    Pillar1Violation(
                        law_id="P1-5",
                        kill_ref="KILL-H9-3",
                        node_or_edge=edge_label,
                        message=f"{m.morphism_id} forbids composition with rounding_mode={other.precision.rounding_mode}.",
                    )
                )

    # P1-6 / KILL-G1-P1: G6 additive precision-budget remat composed with RTN storage
    has_g6_remat = any(m.precision.requires_additive_variance_budget or m.theorem_id == "G6" for m in pair)
    has_rtn_non_unbiased = any(
        (m.precision.rounding_mode == "rtn" or not m.error.additive_variance_valid)
        and m.role == "quant_sr"
        for m in pair
    )
    if has_g6_remat and has_rtn_non_unbiased:
        violations.append(
            Pillar1Violation(
                law_id="P1-6",
                kill_ref="KILL-G1-P1",
                node_or_edge=edge_label,
                message=(
                    f"KILL-G1-P1 VIOLATION on {edge_label}: deterministic RTN in G6 additive-variance remat causes "
                    "coherent sqrt(N*n) = 27.71x L2 (768x variance) error blowup; require unbiased SR (THM-H10 / THM-I3)."
                ),
            )
        )

    # Error & bias propagation (mpmath)
    L_g = _sympy_eval_mpf(g.error.lipschitz_expr, eval_g.params)
    if f.precision.unbiased and g.precision.unbiased and f.error.additive_variance_valid and g.error.additive_variance_valid:
        prop_err = float(mp.sqrt((mp.mpf(eval_f.error_bound) * L_g) ** 2 + mp.mpf(eval_g.error_bound) ** 2))
    else:
        prop_err = float(mp.mpf(eval_f.error_bound) * L_g + mp.mpf(eval_g.error_bound))
    prop_bias = float(mp.mpf(eval_f.bias_bound) * L_g + mp.mpf(eval_g.bias_bound))

    edge_summary = {
        "edge": edge_label,
        "src": f.morphism_id,
        "dst": g.morphism_id,
        "mode": mode,
        "combined_sram_bytes": combined_sram,
        "combined_sram_kib": round(combined_sram / 1024.0, 3),
        "combined_regs_per_thread": combined_regs,
        "propagated_error_bound": prop_err,
        "propagated_bias_bound": prop_bias,
        "valid": len(violations) == 0,
    }
    return violations, edge_summary


def retile_for_arch(
    m: KernelMorphism,
    target_arch: TargetArch = "SM120",
    source_arch: TargetArch = "SM90",
) -> RetileResult:
    """Detect SMEM overflow on target_arch and select the largest valid SM120-safe retiled schedule."""
    orig_eval = evaluate_node(m, target_arch)
    if orig_eval.valid:
        return RetileResult(
            morphism_id=m.morphism_id,
            theorem_id=m.theorem_id,
            source_arch=source_arch,
            target_arch=target_arch,
            original_sram_bytes=orig_eval.sram_bytes,
            overflowed_target=False,
            retiled_params=dict(orig_eval.params),
            retiled_sram_bytes=orig_eval.sram_bytes,
            retiled_valid=True,
            reason=f"Default {source_arch} schedule ({orig_eval.sram_kib:.2f} KiB) already fits {target_arch} ({ARCH_SPECS[target_arch].max_smem_kib:.0f} KiB).",
        )

    best_eval: Optional[NodeEvaluation] = None
    used_p1_4_fallback = False
    for cand in m.hardware.sm120_retile_candidates:
        ev = evaluate_node(m, target_arch, params=cand)
        if ev.valid:
            # Prefer largest SRAM utilization within budget (largest tiles = highest arithmetic intensity)
            if best_eval is None or ev.sram_bytes > best_eval.sram_bytes:
                best_eval = ev

    if (
        best_eval is None
        and m.hardware.uses_tl_dot
        and m.hardware.dot_bm_param
        and m.hardware.sm120_retile_candidates
    ):
        # Principled fallback: if every static catalog candidate failed P1-4 min_dot_bm
        # (e.g., legacy primitives_29.py THM-I1 SM120 candidates with Rb=8/4 < 16),
        # keep dot_bm >= required_min_bm and search power-of-2 reductions on other tunable
        # tile parameters that already vary across sm120_retile_candidates.
        spec = ARCH_SPECS[target_arch]
        bm_param = m.hardware.dot_bm_param
        uses_wg = m.hardware.requires_wgmma or m.hardware.requires_tcgen05
        required_min_bm = spec.min_dot_bm if uses_wg else min(spec.min_dot_bm, 16)
        varying_other = [
            k
            for k, v in m.hardware.default_params.items()
            if k != bm_param and any(c.get(k, v) != v for c in m.hardware.sm120_retile_candidates)
        ]
        if bm_param in m.hardware.default_params and varying_other:
            base_cand = dict(m.hardware.default_params)
            base_cand[bm_param] = max(int(base_cand[bm_param]), required_min_bm)
            for k in varying_other:
                val = int(base_cand[k])
                while val >= 2:
                    val //= 2
                    trial = dict(base_cand)
                    trial[k] = val
                    ev = evaluate_node(m, target_arch, params=trial)
                    if ev.valid and (best_eval is None or ev.sram_bytes > best_eval.sram_bytes):
                        best_eval = ev
                        used_p1_4_fallback = True

    if best_eval is not None:
        prefix = (
            "Auto-retiled (legacy catalog candidates violated P1-4 min_dot_bm) from "
            if used_p1_4_fallback
            else "Retiled from "
        )
        return RetileResult(
            morphism_id=m.morphism_id,
            theorem_id=m.theorem_id,
            source_arch=source_arch,
            target_arch=target_arch,
            original_sram_bytes=orig_eval.sram_bytes,
            overflowed_target=not orig_eval.sram_fits,
            retiled_params=dict(best_eval.params),
            retiled_sram_bytes=best_eval.sram_bytes,
            retiled_valid=True,
            reason=(
                f"{prefix}{orig_eval.sram_kib:.2f} KiB -> {best_eval.sram_kib:.2f} KiB "
                f"(<= {ARCH_SPECS[target_arch].max_smem_kib:.0f} KiB on {target_arch}) with params={best_eval.params}."
            ),
        )

    return RetileResult(
        morphism_id=m.morphism_id,
        theorem_id=m.theorem_id,
        source_arch=source_arch,
        target_arch=target_arch,
        original_sram_bytes=orig_eval.sram_bytes,
        overflowed_target=not orig_eval.sram_fits,
        retiled_params=None,
        retiled_sram_bytes=None,
        retiled_valid=False,
        reason=f"No retile candidate fits {target_arch} ({ARCH_SPECS[target_arch].max_smem_kib:.0f} KiB).",
    )


class CompositionGraph:
    """NetworkX DAG of KernelMorphisms supporting sequential (';') and fused ('⊗') propagation."""

    def __init__(self, name: str, arch: TargetArch = "SM90") -> None:
        self.name = name
        self.arch = arch
        self.graph: nx.DiGraph = nx.DiGraph()

    def add_morphism(
        self,
        m: KernelMorphism,
        params: Optional[dict[str, int]] = None,
        node_key: Optional[str] = None,
    ) -> str:
        key = node_key or m.morphism_id
        self.graph.add_node(key, morphism=m, params=dict(params) if params else None)
        return key

    def connect(
        self,
        src_key: str,
        dst_key: str,
        mode: CompositionMode = "sequential",
        shared_buffer_savings_bytes: int = 0,
    ) -> None:
        self.graph.add_edge(
            src_key,
            dst_key,
            mode=mode,
            shared_buffer_savings_bytes=shared_buffer_savings_bytes,
        )

    def propagate(self) -> GraphValidationResult:
        if not nx.is_directed_acyclic_graph(self.graph):
            raise ValueError(f"CompositionGraph {self.name!r} contains a cycle")

        topo = list(nx.topological_sort(self.graph))
        node_evals: dict[str, NodeEvaluation] = {}
        all_violations: list[Pillar1Violation] = []

        for key in topo:
            data = self.graph.nodes[key]
            ev = evaluate_node(data["morphism"], self.arch, params=data["params"])
            node_evals[key] = ev
            all_violations.extend(ev.violations)

        edge_summaries: list[dict] = []
        peak_sram = max((ev.sram_bytes for ev in node_evals.values()), default=0)
        peak_regs = max((ev.regs_per_thread for ev in node_evals.values()), default=0)

        # Accumulate error/bias strictly in topological order
        cum_err: dict[str, mp.mpf] = {k: mp.mpf(node_evals[k].error_bound) for k in topo}
        cum_bias: dict[str, mp.mpf] = {k: mp.mpf(node_evals[k].bias_bound) for k in topo}

        fused_graph: nx.Graph = nx.Graph()
        for u in topo:
            for _, v, edata in self.graph.out_edges(u, data=True):
                f: KernelMorphism = self.graph.nodes[u]["morphism"]
                g: KernelMorphism = self.graph.nodes[v]["morphism"]
                e_viols, e_sum = check_edge_laws(
                    f,
                    g,
                    mode=edata["mode"],
                    arch=self.arch,
                    eval_f=node_evals[u],
                    eval_g=node_evals[v],
                    shared_buffer_savings_bytes=edata["shared_buffer_savings_bytes"],
                )
                all_violations.extend(e_viols)
                edge_summaries.append(e_sum)
                peak_sram = max(peak_sram, e_sum["combined_sram_bytes"])
                peak_regs = max(peak_regs, e_sum["combined_regs_per_thread"])
                if edata["mode"] == "fused":
                    eff_sav = min(
                        edata["shared_buffer_savings_bytes"],
                        min(node_evals[u].sram_bytes, node_evals[v].sram_bytes),
                    )
                    fused_graph.add_edge(u, v, savings=eff_sav)

                L_g = _sympy_eval_mpf(g.error.lipschitz_expr, node_evals[v].params)
                if f.precision.unbiased and g.precision.unbiased and f.error.additive_variance_valid and g.error.additive_variance_valid:
                    cand_err = mp.sqrt((cum_err[u] * L_g) ** 2 + mp.mpf(node_evals[v].error_bound) ** 2)
                else:
                    cand_err = cum_err[u] * L_g + mp.mpf(node_evals[v].error_bound)
                cand_bias = cum_bias[u] * L_g + mp.mpf(node_evals[v].bias_bound)
                cum_err[v] = max(cum_err[v], cand_err)
                cum_bias[v] = max(cum_bias[v], cand_bias)

        # Component-wide fused SMEM and CTA register budget validation (catches 3+-node fused chains)
        spec = ARCH_SPECS[self.arch]
        for comp in nx.connected_components(fused_graph):
            if len(comp) < 3:
                continue
            comp_nodes = [k for k in topo if k in comp]
            total_savings = sum(d["savings"] for _, _, d in fused_graph.subgraph(comp).edges(data=True))
            comp_sram = max(
                max(node_evals[k].sram_bytes for k in comp_nodes),
                sum(node_evals[k].sram_bytes for k in comp_nodes) - total_savings,
            )
            regs_sorted = sorted((node_evals[k].regs_per_thread for k in comp_nodes), reverse=True)
            comp_regs = regs_sorted[0] + sum(r // 2 for r in regs_sorted[1:])
            comp_threads = max(self.graph.nodes[k]["morphism"].hardware.threads_per_cta for k in comp_nodes)
            comp_cta_regs = comp_regs * comp_threads
            peak_sram = max(peak_sram, comp_sram)
            peak_regs = max(peak_regs, comp_regs)
            comp_label = " ⊗ ".join(comp_nodes)
            if comp_sram > spec.max_smem_bytes:
                all_violations.append(
                    Pillar1Violation(
                        law_id="P1-1",
                        kill_ref=None,
                        node_or_edge=comp_label,
                        message=(
                            f"Fused component {comp_label} SMEM {comp_sram} B ({comp_sram/1024:.2f} KiB) "
                            f"> {spec.max_smem_bytes} B on {self.arch}."
                        ),
                    )
                )
            if comp_regs > spec.max_regs_per_thread or comp_cta_regs > spec.max_regs_per_sm:
                all_violations.append(
                    Pillar1Violation(
                        law_id="P1-2",
                        kill_ref=None,
                        node_or_edge=comp_label,
                        message=(
                            f"Fused component {comp_label} register budget exceeded: {comp_regs}/thread "
                            f"({comp_cta_regs}/CTA) on {self.arch}."
                        ),
                    )
                )

        sinks = [k for k in topo if self.graph.out_degree(k) == 0]
        final_err = float(max((cum_err[s] for s in sinks), default=mp.mpf(0)))
        final_bias = float(max((cum_bias[s] for s in sinks), default=mp.mpf(0)))
        sr_nodes = [
            self.graph.nodes[k]["morphism"]
            for k in topo
            if self.graph.nodes[k]["morphism"].role == "quant_sr"
        ]
        unbiased_preserved = all(m.precision.unbiased for m in sr_nodes) if sr_nodes else True

        return GraphValidationResult(
            name=self.name,
            arch=self.arch,
            nodes=node_evals,
            edges=edge_summaries,
            peak_sram_bytes=peak_sram,
            peak_sram_kib=round(peak_sram / 1024.0, 3),
            peak_regs_per_thread=peak_regs,
            all_vec4_aligned=all(ev.vec4_aligned for ev in node_evals.values()),
            propagated_error_bound=final_err,
            propagated_bias_bound=final_bias,
            unbiased_preserved=unbiased_preserved,
            violations=all_violations,
        )
