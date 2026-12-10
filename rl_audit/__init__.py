"""`rl-audit`: Machine-checked pre-flight verification engines & certified zero-overhead fixes for RLVR."""

from __future__ import annotations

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

__version__ = "0.1.0"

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
