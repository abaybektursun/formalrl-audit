"""Pre-registered statistical inference and Paper P6 §7 artifact generators."""

from .stats_and_plots import (
    BootstrapResult,
    CMHResult,
    DiDResult,
    HolmResult,
    McNemarResult,
    PhasePlaneResult,
    bca_paired_bootstrap,
    cmh_stratified_test,
    difference_in_differences,
    evaluate_stage_gate,
    generate_p6_section7_artifacts,
    greens_theorem_phase_metrics,
    holm_bonferroni,
    mcnemar_exact_test,
)

__all__ = [
    "BootstrapResult",
    "DiDResult",
    "PhasePlaneResult",
    "McNemarResult",
    "CMHResult",
    "HolmResult",
    "bca_paired_bootstrap",
    "difference_in_differences",
    "greens_theorem_phase_metrics",
    "mcnemar_exact_test",
    "cmh_stratified_test",
    "holm_bonferroni",
    "evaluate_stage_gate",
    "generate_p6_section7_artifacts",
]
