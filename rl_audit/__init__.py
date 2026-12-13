"""`rl-audit`: Machine-checked pre-flight verification engines & certified zero-overhead fixes for RLVR."""

from __future__ import annotations

import importlib
from typing import Any

from rl_audit.ast_loo_gate import AstFinding, AstGateReport, audit_file, audit_source
from rl_audit.curl_probe import (
    LEVEL_0_EXACT,
    LEVEL_1_CONFORMALLY_EXACT,
    LEVEL_2_FROBENIUS_NON_INTEGRABLE,
    PRESETS,
    CurlProbeReport,
    audit_all_presets,
    probe_estimator,
)
from rl_audit.fixes import (
    exclusive_loo_advantages,
    keyed_sr_fp32_to_bf16,
    thm_e13_budget_gate,
    thm_e9_length_advantages,
)
from rl_audit.quant_voronoi import (
    QuantVoronoiReport,
    audit_bf16_rtn_graded_loo,
    audit_e2m1_bf16_midpoints,
    audit_fair_cast_binade_edge,
    rn_bf16,
    run_quant_voronoi_audit,
)
from rl_audit.recipe_contracts import (
    RecipeContractReport,
    RecipeViolation,
    validate_recipe,
)

__version__ = "0.8.0"

__all__ = [
    "__version__",
    # Certified zero-overhead fixes
    "exclusive_loo_advantages",
    "thm_e9_length_advantages",
    "keyed_sr_fp32_to_bf16",
    "thm_e13_budget_gate",
    # Curl probe
    "LEVEL_0_EXACT",
    "LEVEL_1_CONFORMALLY_EXACT",
    "LEVEL_2_FROBENIUS_NON_INTEGRABLE",
    "PRESETS",
    "CurlProbeReport",
    "probe_estimator",
    "audit_all_presets",
    # AST LOO gate
    "AstFinding",
    "AstGateReport",
    "audit_source",
    "audit_file",
    # Quantization Voronoi gate
    "QuantVoronoiReport",
    "rn_bf16",
    "audit_e2m1_bf16_midpoints",
    "audit_fair_cast_binade_edge",
    "audit_bf16_rtn_graded_loo",
    "run_quant_voronoi_audit",
    # Recipe contracts gate
    "RecipeViolation",
    "RecipeContractReport",
    "validate_recipe",
]

# PEP 562 lazy exports for PyTorch autograd probe symbols — zero top-level `torch` import!
_LAZY_TORCH_EXPORTS: frozenset[str] = frozenset(
    {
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
    }
)


def __getattr__(name: str) -> Any:
    if name in _LAZY_TORCH_EXPORTS:
        mod = importlib.import_module("rl_audit.torch_probe")
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(__all__) | set(_LAZY_TORCH_EXPORTS))
