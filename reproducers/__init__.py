"""Standalone exact counterexample & verification suite for FormalRL-Audit.

Every reproducer module (`01_` .. `10_`) is both standalone-executable
(`python3 reproducers/01_...py`) and exposes a `verify() -> dict` entrypoint
returning structured exact metrics and `"passed": True`.
"""

REPRODUCER_MODULES: tuple[str, ...] = (
    "01_alp_ddca_hopf_cycle",
    "02_graded_grpo_contact_form",
    "03_bf16_quant_curl_and_sr",
    "04_exgrpo_clipcov_ar3po",
    "05_prefix_tree_blup_shrinkage",
    "06_fp4_lora_42tie_faircast",
    "07_wave_a_dapo_gspo_dpo_notathomas",
    "08_wave7_rlvr_partials",
    "09_wave8_tier2_rlhf",
    "10_wave9_tier1_classics",
)

__all__ = ["REPRODUCER_MODULES"]
