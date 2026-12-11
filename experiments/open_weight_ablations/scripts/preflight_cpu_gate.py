#!/usr/bin/env python3
"""Mandatory CPU Pre-Flight Gate for Open-Weight GPU Ablations.

Runs 100% on CPU BEFORE any cloud GPU is spun up. Exits non-zero (`1`) on ANY
misconfiguration, contract violation mismatch, cohomological level drift, or
verifier non-determinism so zero GPU dollars are ever wasted.

Checks performed:
  1. YAML schema & `rl_audit.recipe_contracts.validate_recipe` on every config
     AND every per-arm override (asserting exact expected `RL-LAW-XX` set).
  2. Exact symbolic `rl_audit.curl_probe.probe_estimator` on every treatment and
     control advantage function (verifying expected Level-0 vs Level-1 vs Level-2).
  3. Native PyTorch `rl_audit.torch_probe.probe_torch_advantage` (when `torch` is
     available) including `adapt_verl_advantage` and THM-H10 TP=1/2/4 0-bit check.
  4. Reward verifier determinism, injection safety, EWS v2.2 outlier fallback,
     and THM-E13 pathwise cosine/norm guarantees.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

# Ensure repo root and ablation package root are importable regardless of cwd
_SCRIPT_DIR = Path(__file__).resolve().parent
_ABLATION_ROOT = _SCRIPT_DIR.parent
_REPO_ROOT = _ABLATION_ROOT.parent.parent
for _p in (str(_REPO_ROOT), str(_ABLATION_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rl_audit.curl_probe import (  # noqa: E402
    LEVEL_0_EXACT,
    LEVEL_1_CONFORMALLY_EXACT,
    LEVEL_2_FROBENIUS_NON_INTEGRABLE,
    probe_estimator,
)
from rl_audit.recipe_contracts import load_recipe_config, validate_recipe  # noqa: E402

from rewards.graded_verifiers import (  # noqa: E402
    NON_DYADIC_TIERS,
    RUBRIC_4TIER_VALUES,
    SPEEDUP_DISCRETE_TIERS,
    bf16_rtn_loo_advantage,
    budget_gate_advantage,
    countdown_binary,
    ews_v22_shrinkage_advantage,
    exact_loo_advantage,
    grpo_std_advantage,
    keyed_sr_loo_advantage,
    naive_loo_alp_advantage,
    non_dyadic_graded,
    rubric_4tier_graded,
    safe_vs_fast_speedup,
    thm_e9_lp_advantage,
    verl_compute_advantage_hook,
    zeng_js_advantage,
)

EXPECTED_CONFIG_FILES: tuple[str, ...] = (
    "smoke_15step.yaml",
    "stage0_frozen_oracle.yaml",
    "exp_a1_binary_vs_graded.yaml",
    "exp_a2_alp_vs_thm_e9.yaml",
    "exp_a3_bf16_vs_keyed_sr.yaml",
    "exp_a4_outlier_shrinkage.yaml",
)

REQUIRED_BASE_KEYS: tuple[str, ...] = (
    "experiment_id",
    "stage",
    "model",
    "algorithm",
    "rl_audit",
    "arms",
)


@dataclass
class CheckResult:
    category: str
    name: str
    passed: bool
    detail: str


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_yaml_contracts(configs_dir: Path, *, require_all_expected: bool = True) -> tuple[list[CheckResult], dict[str, str]]:
    results: list[CheckResult] = []
    hashes: dict[str, str] = {}

    if not configs_dir.is_dir():
        results.append(CheckResult("yaml_contracts", str(configs_dir), False, "Configs directory does not exist"))
        return results, hashes

    yaml_files = sorted(p for p in configs_dir.iterdir() if p.is_file() and p.suffix.lower() in (".yaml", ".yml"))
    found_names = {p.name for p in yaml_files}
    if require_all_expected:
        missing = [name for name in EXPECTED_CONFIG_FILES if name not in found_names]
        results.append(
            CheckResult(
                "yaml_contracts",
                "expected_config_inventory",
                len(missing) == 0,
                f"found {len(yaml_files)} configs" if not missing else f"missing configs: {missing}",
            )
        )

    for path in yaml_files:
        hashes[path.name] = _sha256_file(path)
        try:
            cfg, _ = load_recipe_config(path)
        except Exception as exc:
            results.append(CheckResult("yaml_contracts", path.name, False, f"YAML load failed: {exc}"))
            continue

        missing_keys = [k for k in REQUIRED_BASE_KEYS if k not in cfg]
        if missing_keys:
            results.append(
                CheckResult("yaml_contracts", f"{path.name}:schema", False, f"Missing required keys: {missing_keys}")
            )
            continue

        # Enforce locked ceteris paribus invariants on training configs
        actor_cfg = cfg.get("actor_rollout_ref", {}).get("actor", {})
        if actor_cfg:
            invariants_ok = (
                actor_cfg.get("ppo_epochs") == 1
                and actor_cfg.get("loss_agg_mode") == "seq-mean-token-sum-norm"
            )
            results.append(
                CheckResult(
                    "yaml_contracts",
                    f"{path.name}:invariants",
                    invariants_ok,
                    f"ppo_epochs={actor_cfg.get('ppo_epochs')}, loss_agg_mode={actor_cfg.get('loss_agg_mode')}",
                )
            )

        # Base config must be clean (non-blocking)
        base_rep = validate_recipe(cfg)
        base_laws = sorted(v.law_id for v in base_rep.violations)
        results.append(
            CheckResult(
                "yaml_contracts",
                f"{path.name}:base_recipe",
                not base_rep.blocking and len(base_laws) == 0,
                f"laws_checked={base_rep.laws_checked}, violations={base_laws}",
            )
        )

        # Every arm override must match its exact expected contract outcome
        arms = cfg.get("arms", [])
        if not isinstance(arms, list) or len(arms) == 0:
            results.append(CheckResult("yaml_contracts", f"{path.name}:arms", False, "arms must be a non-empty list"))
            continue

        for arm in arms:
            arm_name = str(arm.get("name", "<unnamed>"))
            overrides = arm.get("overrides") or {}
            merged = _deep_merge(cfg, overrides)
            # Strip arms list before contract check
            merged.pop("arms", None)
            rep = validate_recipe(merged)
            got_laws = sorted(v.law_id for v in rep.violations)
            exp_laws = sorted(str(x) for x in arm.get("expected_violation_laws", []))
            exp_blocking = bool(arm.get("expected_contract_blocking", False))
            ok = (rep.blocking == exp_blocking) and (got_laws == exp_laws)
            detail = f"blocking={rep.blocking} (exp {exp_blocking}), laws={got_laws} (exp {exp_laws})"
            if arm_name == "a1_binary_grpo_std":
                has_w42b_note = any("W4_2b" in n for n in rep.notes)
                ok = ok and has_w42b_note
                detail += f", w42b_note={has_w42b_note}"
            results.append(CheckResult("yaml_contracts", f"{path.name}:{arm_name}", ok, detail))

    return results, hashes


def check_symbolic_curl_probes() -> list[CheckResult]:
    results: list[CheckResult] = []

    specs = [
        (
            "exact_loo_advantage",
            exact_loo_advantage,
            "graded",
            LEVEL_0_EXACT,
            LEVEL_0_EXACT,
            True,
            False,
        ),
        (
            "grpo_std_advantage[binary]",
            grpo_std_advantage,
            "binary",
            LEVEL_2_FROBENIUS_NON_INTEGRABLE,
            LEVEL_2_FROBENIUS_NON_INTEGRABLE,
            True,
            True,
        ),
        (
            "grpo_std_advantage[graded]",
            grpo_std_advantage,
            "graded",
            LEVEL_2_FROBENIUS_NON_INTEGRABLE,
            LEVEL_2_FROBENIUS_NON_INTEGRABLE,
            True,
            True,
        ),
        (
            "thm_e9_lp_advantage",
            thm_e9_lp_advantage,
            "graded",
            LEVEL_0_EXACT,
            LEVEL_0_EXACT,
            True,
            False,
        ),
        (
            "naive_loo_alp_advantage",
            naive_loo_alp_advantage,
            "graded",
            LEVEL_1_CONFORMALLY_EXACT,
            LEVEL_2_FROBENIUS_NON_INTEGRABLE,
            False,
            False,
        ),
        (
            "bf16_rtn_loo_advantage",
            bf16_rtn_loo_advantage,
            "graded",
            LEVEL_2_FROBENIUS_NON_INTEGRABLE,
            LEVEL_2_FROBENIUS_NON_INTEGRABLE,
            True,
            False,
        ),
        (
            "keyed_sr_loo_advantage",
            keyed_sr_loo_advantage,
            "graded",
            LEVEL_0_EXACT,
            LEVEL_0_EXACT,
            True,
            False,
        ),
    ]

    for label, fn, regime, exp_cls, exp_mp_cls, exp_bin_exact, exp_jackpot_rev in specs:
        rep = probe_estimator(fn, name=label, reward_regime=regime)
        ok = (
            rep.classification == exp_cls
            and rep.multi_prompt_classification == exp_mp_cls
            and rep.binary_exact == exp_bin_exact
            and rep.jackpot_reverses_ascent == exp_jackpot_rev
        )
        if regime == "binary" and "grpo_std" in label:
            # W4.2b: must NOT block in binary regime
            ok = ok and (rep.blocking is False)
        if label == "grpo_std_advantage[graded]":
            ok = ok and (rep.jackpot_ascent_ratio < -100.0)
        results.append(
            CheckResult(
                "curl_probe",
                label,
                ok,
                (
                    f"cls={rep.classification}, mp={rep.multi_prompt_classification}, "
                    f"bin_exact={rep.binary_exact}, jackpot={rep.jackpot_ascent_ratio:.2f}, "
                    f"blocking={rep.blocking}"
                ),
            )
        )
    return results


def check_torch_probes() -> list[CheckResult]:
    results: list[CheckResult] = []
    try:
        import torch
        from rl_audit.torch_probe import (
            adapt_verl_advantage,
            keyed_sr_fp32_to_bf16_torch,
            probe_torch_advantage,
        )
    except ImportError as exc:
        results.append(CheckResult("torch_probe", "torch_availability", True, f"SKIPPED (torch not installed: {exc})"))
        return results

    probe_specs = [
        ("exact_loo_torch", exact_loo_advantage, "graded", "float32", LEVEL_0_EXACT, LEVEL_0_EXACT, True),
        ("grpo_std_torch[graded]", grpo_std_advantage, "graded", "float32", LEVEL_2_FROBENIUS_NON_INTEGRABLE, LEVEL_2_FROBENIUS_NON_INTEGRABLE, True),
        ("grpo_std_torch[binary]", grpo_std_advantage, "binary", "float32", LEVEL_2_FROBENIUS_NON_INTEGRABLE, LEVEL_2_FROBENIUS_NON_INTEGRABLE, True),
        ("thm_e9_lp_torch", thm_e9_lp_advantage, "graded", "float64", LEVEL_0_EXACT, LEVEL_0_EXACT, True),
        ("naive_loo_alp_torch", naive_loo_alp_advantage, "graded", "float64", LEVEL_1_CONFORMALLY_EXACT, LEVEL_2_FROBENIUS_NON_INTEGRABLE, False),
        ("bf16_rtn_loo_torch", bf16_rtn_loo_advantage, "graded", "bfloat16", LEVEL_2_FROBENIUS_NON_INTEGRABLE, LEVEL_2_FROBENIUS_NON_INTEGRABLE, True),
        ("keyed_sr_loo_torch", keyed_sr_loo_advantage, "graded", "bfloat16", LEVEL_0_EXACT, LEVEL_0_EXACT, True),
    ]

    for label, fn, regime, dtype, exp_cls, exp_mp_cls, exp_bin in probe_specs:
        rep = probe_torch_advantage(fn, regime=regime, dtype=dtype, group_size=4, device="cpu", name=label)
        ok = (
            rep.classification == exp_cls
            and rep.multi_prompt_classification == exp_mp_cls
            and rep.binary_exact == exp_bin
        )
        if regime == "binary" and "grpo_std" in label:
            ok = ok and (not rep.blocking)
        results.append(
            CheckResult(
                "torch_probe",
                label,
                ok,
                (
                    f"cls={rep.classification}, mp={rep.multi_prompt_classification}, "
                    f"bin_exact={rep.binary_exact}, max_curl={rep.max_curl:.3e}, "
                    f"frob={rep.max_frobenius:.3e}, blocking={rep.blocking}"
                ),
            )
        )

    # verl adapter check for both Exact LOO (norm_std=False) and GRPO std-norm (norm_std=True)
    verl_loo = adapt_verl_advantage(verl_compute_advantage_hook, norm_adv_by_std_in_grpo=False, name="verl:exact_loo")
    rep_v_loo = probe_torch_advantage(verl_loo, regime="graded", dtype="float32", group_size=4, device="cpu")
    results.append(
        CheckResult(
            "torch_probe",
            "verl_adapter_exact_loo",
            rep_v_loo.classification == LEVEL_0_EXACT and not rep_v_loo.blocking,
            f"cls={rep_v_loo.classification}, max_curl={rep_v_loo.max_curl:.3e}",
        )
    )

    verl_std = adapt_verl_advantage(verl_compute_advantage_hook, norm_adv_by_std_in_grpo=True, name="verl:grpo_std")
    rep_v_std = probe_torch_advantage(verl_std, regime="graded", dtype="float32", group_size=4, device="cpu")
    results.append(
        CheckResult(
            "torch_probe",
            "verl_adapter_grpo_std",
            rep_v_std.classification == LEVEL_2_FROBENIUS_NON_INTEGRABLE and rep_v_std.binary_exact and rep_v_std.blocking,
            f"cls={rep_v_std.classification}, bin_exact={rep_v_std.binary_exact}, frob={rep_v_std.max_frobenius:.3e}",
        )
    )

    # THM-H10 TP=1 vs TP=2 vs TP=4 bitwise invariance check (0-bit mismatch required!)
    gen = torch.Generator(device="cpu").manual_seed(2027)
    w = torch.randn((32, 64), generator=gen, dtype=torch.float32) * 0.1
    ref_tp1 = keyed_sr_fp32_to_bf16_torch(w, seed=42, depth=7, stream=1)
    max_diffs = 0
    for tp in (2, 4):
        chunk = 64 // tp
        pieces = [
            keyed_sr_fp32_to_bf16_torch(w[:, r * chunk : (r + 1) * chunk], seed=42, depth=7, col_offset=r * chunk, stream=1)
            for r in range(tp)
        ]
        rejoined = torch.cat(pieces, dim=1)
        diffs = int((ref_tp1.view(torch.int16) != rejoined.view(torch.int16)).sum().item())
        max_diffs = max(max_diffs, diffs)
    results.append(
        CheckResult(
            "torch_probe",
            "thm_h10_tp_sharding_invariance",
            max_diffs == 0,
            f"TP in {{1,2,4}} mismatched_bits={max_diffs} / {w.numel()}",
        )
    )
    return results


def check_verifiers_and_hooks() -> list[CheckResult]:
    results: list[CheckResult] = []

    # 1. Countdown determinism & injection safety
    c1 = countdown_binary("<answer>(10 + 5) * 2 = 30</answer>", [10, 5, 2], 30)
    c2 = countdown_binary("<answer>(10 + 5) * 2 = 30</answer>", [10, 5, 2], 30)
    c_bad = countdown_binary("<answer>__import__('os').system('echo pwn')</answer>", [10, 5, 2], 30)
    c_reuse = countdown_binary("<answer>10 + 10 + 10</answer>", [10, 5, 2], 30)
    ok_cd = (c1 == 1.0) and (c1 == c2) and (c_bad == 0.0) and (c_reuse == 0.0)
    results.append(
        CheckResult("verifiers", "countdown_binary_determinism_and_safety", ok_cd, f"valid={c1}, inject={c_bad}, reuse={c_reuse}")
    )

    # 2. 4-tier rubric exact values & determinism
    rub_vals = [
        rubric_4tier_graded(0, 8),
        rubric_4tier_graded(2, 8),
        rubric_4tier_graded(5, 8),
        rubric_4tier_graded(8, 8),
    ]
    rub_vals_2 = [
        rubric_4tier_graded(0, 8),
        rubric_4tier_graded(2, 8),
        rubric_4tier_graded(5, 8),
        rubric_4tier_graded(8, 8),
    ]
    ok_rub = (tuple(rub_vals) == RUBRIC_4TIER_VALUES) and (rub_vals == rub_vals_2)
    results.append(CheckResult("verifiers", "rubric_4tier_graded", ok_rub, f"tiers={rub_vals}"))

    # 3. Heavy-tailed Safe-vs-Fast speedup
    sp_vals = [
        safe_vs_fast_speedup(False, 10.0),
        safe_vs_fast_speedup(True, 1.1),
        safe_vs_fast_speedup(True, 2.2),
        safe_vs_fast_speedup(True, 4.0),
    ]
    ok_sp = tuple(sp_vals) == SPEEDUP_DISCRETE_TIERS
    results.append(CheckResult("verifiers", "safe_vs_fast_speedup", ok_sp, f"tiers={sp_vals}"))

    # 4. Non-dyadic graded rewards
    nd_vals = [non_dyadic_graded(tier=t) for t in range(4)]
    ok_nd = tuple(nd_vals) == NON_DYADIC_TIERS
    results.append(CheckResult("verifiers", "non_dyadic_graded", ok_nd, f"tiers={nd_vals}"))

    # 5. EWS v2.2 outlier fallback (60 regular W=10 + 4 long-dead W=200) vs Zeng JS
    rewards_64: list[float] = []
    gids_64: list[int] = []
    energies_64: list[float] = []
    for q in range(60):
        # Mix of 0 and 1 rewards with moderate energy W=10
        g_r = [1.0, 0.0, 1.0, 0.0] if q % 2 == 0 else [0.49, 0.0, 2.0, 0.0]
        rewards_64.extend(g_r)
        gids_64.extend([q] * 4)
        energies_64.extend([10.0] * 4)
    for q in range(60, 64):
        # 4 long-dead outliers with 20x energy W=200
        rewards_64.extend([0.0, 0.0, 0.0, 0.0])
        gids_64.extend([q] * 4)
        energies_64.extend([200.0] * 4)

    _, ews_info = ews_v22_shrinkage_advantage(rewards_64, gids_64, energies_64, return_info=True)
    _, zeng_info = zeng_js_advantage(rewards_64, gids_64, return_info=True)
    outlier_lam_all_zero = all(ews_info["lam"][i] == 0.0 for i in range(60 * 4, 64 * 4))
    ok_ews = (
        ews_info["active"]
        and ews_info["outlier_fallback_count"] == 16
        and outlier_lam_all_zero
        and zeng_info["mean_lam"] > 0.0
    )
    results.append(
        CheckResult(
            "verifiers",
            "thm_e5_ews_v22_outlier_fallback",
            ok_ews,
            f"fallback_count={ews_info['outlier_fallback_count']}/16, zeng_mean_lam={zeng_info['mean_lam']:.3f}",
        )
    )

    # 6. THM-E13 budget_gate pathwise norm & cosine bound
    fresh = [1.0, -0.5, 0.25, -0.75]
    hostile_delta = [-3.0, 2.0, -1.5, 2.5]  # would reverse fresh completely if ungated
    gated, gate_info = budget_gate_advantage(fresh, hostile_delta, rho=0.10, is_delta=True, return_info=True)
    diff_norm = math.sqrt(sum((u - a) ** 2 for u, a in zip(gated, fresh)))
    fresh_norm = math.sqrt(sum(a * a for a in fresh))
    ok_e13 = (
        gate_info["clipped"] is True
        and diff_norm <= 0.10 * fresh_norm + 1e-12
        and gate_info["cos_vs_fresh"] >= math.sqrt(1.0 - 0.10**2) - 1e-9
    )
    results.append(
        CheckResult(
            "verifiers",
            "thm_e13_budget_gate_certificate",
            ok_e13,
            f"ratio={diff_norm / fresh_norm:.4f} <= 0.10, cos={gate_info['cos_vs_fresh']:.5f}",
        )
    )
    return results


def run_preflight(
    configs_dir: Path | None = None,
    *,
    require_all_expected: bool = True,
    json_out: Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg_dir = configs_dir if configs_dir is not None else (_ABLATION_ROOT / "configs")

    yaml_res, cfg_hashes = check_yaml_contracts(cfg_dir, require_all_expected=require_all_expected)
    curl_res = check_symbolic_curl_probes()
    torch_res = check_torch_probes()
    verif_res = check_verifiers_and_hooks()

    all_results = yaml_res + curl_res + torch_res + verif_res
    passed_count = sum(1 for r in all_results if r.passed)
    failed = [r for r in all_results if not r.passed]

    prereg_path = _ABLATION_ROOT / "PREREGISTRATION.md"
    if prereg_path.is_file():
        cfg_hashes["PREREGISTRATION.md"] = _sha256_file(prereg_path)

    report: dict[str, Any] = {
        "passed": len(failed) == 0,
        "total_checks": len(all_results),
        "passed_checks": passed_count,
        "failed_checks": len(failed),
        "runtime_seconds": round(time.perf_counter() - t0, 4),
        "sha256_manifest": cfg_hashes,
        "checks": [asdict(r) for r in all_results],
    }

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mandatory CPU Pre-Flight Gate for Open-Weight GPU Ablations.")
    parser.add_argument("--configs-dir", type=Path, default=_ABLATION_ROOT / "configs", help="Directory containing YAML configs.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write JSON pre-flight receipt.")
    parser.add_argument("--allow-partial-configs", action="store_true", help="Do not require all 6 canonical YAML filenames.")
    parser.add_argument("--quiet", action="store_true", help="Only print summary line and failures.")
    args = parser.parse_args(argv)

    report = run_preflight(
        configs_dir=args.configs_dir,
        require_all_expected=not args.allow_partial_configs,
        json_out=args.json_out,
    )

    if not args.quiet:
        for chk in report["checks"]:
            tag = "PASS" if chk["passed"] else "FAIL"
            print(f"[{tag}] {chk['category']:14s} | {chk['name']:44s} | {chk['detail']}")
    else:
        for chk in report["checks"]:
            if not chk["passed"]:
                print(f"[FAIL] {chk['category']:14s} | {chk['name']:44s} | {chk['detail']}")

    status = "PREFLIGHT_PASS" if report["passed"] else "PREFLIGHT_FAIL"
    print(
        f"\n=== {status}: {report['passed_checks']}/{report['total_checks']} checks passed "
        f"in {report['runtime_seconds']:.2f}s ==="
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
