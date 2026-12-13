# Copyright 2026 Halo Authors.
# Pure Python stdlib recipe & live submission repo preflight checker.
# ZERO third-party dependencies (no PyYAML, no pydantic) — strict Halo 1.3.0 compliance.

from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "GIT_BLOB_BUDGET_MB",
    "PreflightReport",
    "check_recipe_landmines",
    "check_submission_repo",
    "parse_simple_yaml",
    "run_preflight",
]

GIT_BLOB_BUDGET_MB = 80.0
_PLACEHOLDER_RE = re.compile(r"\b(PENDING_USER_APPROVAL[A-Z0-9_]*|TODO|TBD|FIXME|PLACEHOLDER)\b", re.IGNORECASE)
_LOCAL_PATH_RE = re.compile(r"(?:^|[\s=\"'])(/(?:tmp|home/[^/\s]+|workspace|root|var/tmp)/[^\s\"',]+)")
_LOOPCD_RE = re.compile(r"\bLoopCD(?:-Hidden)?\b|--loop_cd_alpha\s+(?!0(?:\.0+)?(?:\s|$))", re.IGNORECASE)


@dataclass
class PreflightReport:
    """Structured result from recipe landmine & live submission repo preflight checks."""

    ok: bool
    fatal_errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "fatal_errors": list(self.fatal_errors),
            "warnings": list(self.warnings),
            "metrics": dict(self.metrics),
        }


def _strip_yaml_scalar(raw: str) -> Any:
    s = raw.strip()
    if not s:
        return ""
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none", "~"):
        return None
    if s == "[]":
        return []
    if s == "{}":
        return {}
    try:
        return int(s) if re.fullmatch(r"-?\d+", s) else float(s)
    except ValueError:
        return s


def parse_simple_yaml(text: str) -> dict[str, Any]:
    """Pure-stdlib parser for flat/2-level YAML configs such as ``competition/submission.yaml``."""
    data: dict[str, Any] = {}
    section: str | None = None
    list_key: tuple[str | None, str] | None = None
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        if stripped.startswith("- ") and list_key is not None:
            sec, k = list_key
            item = _strip_yaml_scalar(stripped[2:])
            target = data if sec is None else data.setdefault(sec, {})
            if isinstance(target, dict):
                cur_val = target.get(k)
                if not isinstance(cur_val, list):
                    target[k] = []
                target[k].append(item)
            continue
        if ":" not in stripped:
            continue
        key, _, rest = stripped.partition(":")
        key = key.strip()
        # Strip trailing inline comment only when unquoted
        val_str = rest.strip()
        if val_str and not (val_str.startswith('"') or val_str.startswith("'") or val_str.startswith("{")):
            val_str = re.sub(r"\s+#.*$", "", val_str).strip()
        if indent == 0:
            section = None
            list_key = None
            if not val_str:
                section = key
                data.setdefault(key, {})
                list_key = (None, key)
            else:
                data[key] = _strip_yaml_scalar(val_str)
        elif section is not None:
            if not isinstance(data.get(section), dict):
                data[section] = {}
            if not val_str:
                data[section][key] = []
                list_key = (section, key)
            else:
                data[section][key] = _strip_yaml_scalar(val_str)
                list_key = None
    return data


def check_recipe_landmines(recipe: Mapping[str, Any], command: str = "") -> list[str]:
    """Check top 11 historical fatal training / merging / lowering / eval landmines."""
    errors: list[str] = []
    cmd = f"{command} {recipe.get('command', '')} {recipe.get('eval_command', '')}".strip()
    opt = str(recipe.get("optimizer", "")).strip().lower()
    model_id = str(recipe.get("model_id", recipe.get("model_name_or_path", ""))).lower()
    sst_mode = str(recipe.get("sst_mode", "")).strip().lower()
    sst_rank = int(recipe.get("sst_protect_rank", 0) or 0)
    arch = str(recipe.get("target_arch", "")).strip().upper()

    # 1. AdamW + grad-only SST (momentum leaks through SST nullspace -> Gate #4 forgetting)
    is_adam = opt in ("adam", "adamw") or bool(re.search(r"--optimizer\s+adamw?\b", cmd, re.IGNORECASE))
    has_grad_sst = sst_mode in ("grad", "grad_only") or (
        sst_rank > 0 and sst_mode not in ("weight", "weight_proj", "orthogonal_weight")
    )
    if is_adam and has_grad_sst:
        errors.append("landmine_01:adamw_grad_only_sst")

    # 2. BF16 halving-cliff on down_proj (RTN BF16 merge without Fair Cast SR or down_proj lr_mult > 0)
    merge_dtype = str(recipe.get("merge_dtype", "")).strip().lower()
    sr_enabled = bool(recipe.get("stochastic_rounding", recipe.get("fair_cast_sr", False)))
    down_proj_lr_mult = float(recipe.get("down_proj_lr_mult", 0.0) or 0.0)
    if (merge_dtype in ("bf16", "bfloat16") and not sr_enabled and recipe.get("down_proj_rtn", True)) or (
        down_proj_lr_mult > 0.0 and bool(recipe.get("down_proj_bf16", True))
    ):
        if down_proj_lr_mult > 0.0 or bool(recipe.get("includes_down_proj", True)):
            errors.append("landmine_02:bf16_halving_cliff_down_proj")

    # 3. SVD rebalance on small post-soup delta (destroys orthogonal soup geometry)
    if bool(recipe.get("svd_rebalance", False)) and (
        bool(recipe.get("post_soup", False))
        or bool(recipe.get("is_soup_child", False))
        or (recipe.get("delta_norm") is not None and float(recipe["delta_norm"]) < 0.05)
    ):
        errors.append("landmine_03:svd_rebalance_small_post_soup_delta")

    # 4. LoopCD-Hidden on Inkling-2
    loop_cd_alpha = float(recipe.get("loop_cd_alpha", 0.0) or 0.0)
    has_loopcd_flag = bool(recipe.get("loopcd_hidden", False)) or loop_cd_alpha != 0.0 or bool(_LOOPCD_RE.search(cmd))
    if has_loopcd_flag and ("inkling" in model_id or not model_id):
        errors.append("landmine_04:loopcd_hidden_on_inkling2")

    # 5. Weight-Gram SST or missing disable_adapter() during SST calibration
    if sst_mode == "weight_gram" or bool(recipe.get("weight_gram_sst", False)):
        errors.append("landmine_05:weight_gram_sst")
    if (sst_rank > 0 or bool(recipe.get("sst_calib_jsonl"))) and recipe.get("sst_disable_adapter") is False:
        errors.append("landmine_05:sst_missing_disable_adapter")

    # 6. Hard-gated kills/ dataset or native BF16 reference parity
    ds_text = " ".join(str(recipe.get(k, "")) for k in ("train_dataset", "dataset", "eval_data", "kills_path")) + " " + cmd
    if ("kills/" in ds_text and recipe.get("hard_gate_kills", True)) or bool(recipe.get("hard_gated_kills", False)):
        errors.append("landmine_06:hard_gated_kills_dataset")
    if str(recipe.get("ref_dtype", "")).strip().lower() in ("bf16", "bfloat16") or "--native_bf16_ref" in cmd:
        errors.append("landmine_06:native_bf16_reference")

    # 7. Unconditional prompt scaffold or Arm C conceptual math
    if bool(recipe.get("unconditional_scaffold", False)):
        errors.append("landmine_07:unconditional_scaffold")
    if str(recipe.get("arm", "")).strip().lower() in ("arm_c", "c") or bool(recipe.get("conceptual_math", False)):
        errors.append("landmine_07:arm_c_conceptual_math")

    # 8. SM90 schedule applied to SM120 (101 KB shmem cliff)
    sched_arch = str(recipe.get("schedule_arch", "")).strip().upper()
    if arch in ("SM120", "SM120A") and (
        bool(recipe.get("sm90_schedule", False))
        or sched_arch == "SM90"
        or (int(recipe.get("num_stages", 0) or 0) >= 3 and not bool(recipe.get("sm120_shmem_clamp", False)))
    ):
        errors.append("landmine_08:sm90_schedule_on_sm120")

    # 9. Iter 4c positive delta_bias > 0
    if float(recipe.get("delta_bias", 0.0) or 0.0) > 0.0:
        errors.append("landmine_09:iter4c_delta_bias_positive")

    # 10. Eval TF32 enabled or non-disjoint SST calibration
    if recipe.get("allow_tf32") is True or bool(re.search(r"(?<!no-)--allow_tf32\b", cmd)):
        errors.append("landmine_10:tf32_enabled_on_eval")
    sst_cal = str(recipe.get("sst_calib_jsonl", "")).strip()
    ev_path = str(recipe.get("eval_jsonl", recipe.get("general_check_jsonl", ""))).strip()
    if (sst_cal and ev_path and sst_cal == ev_path) or recipe.get("sst_disjoint") is False:
        errors.append("landmine_10:non_disjoint_sst_calibration")

    # 11. R3 routing replay with non-zero lora_dropout
    if bool(recipe.get("r3_routing_replay", False)) and float(recipe.get("lora_dropout", 0.0) or 0.0) > 0.0:
        errors.append("landmine_11:r3_replay_with_lora_dropout")

    return errors


def _git_cmd(repo: pathlib.Path, args: list[str]) -> tuple[int, str, str]:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    return proc.returncode, proc.stdout, proc.stderr


def check_submission_repo(repo_path: str | pathlib.Path) -> PreflightReport:
    """Read-only hygiene audit of a Halo submission repository (submission.yaml, LoopCD, paths, git budget, pyproject)."""
    repo = pathlib.Path(repo_path)
    fatal: list[str] = []
    warnings: list[str] = []
    metrics: dict[str, Any] = {"repo_path": str(repo)}

    sub_yaml_path = repo / "competition" / "submission.yaml"
    if not sub_yaml_path.is_file():
        return PreflightReport(ok=False, fatal_errors=["submission_yaml_missing"], metrics=metrics)

    raw_yaml = sub_yaml_path.read_text(encoding="utf-8", errors="replace")
    parsed = parse_simple_yaml(raw_yaml)
    metrics["track"] = parsed.get("track")
    base_commit = str(parsed.get("base_commit", "") or "").strip()
    metrics["base_commit"] = base_commit

    # Required top-level & track fields
    required_paths = [
        ("schema",), ("track",), ("title",), ("description",), ("base_commit",),
        ("run", "command"), ("run", "config"), ("result", "metric"), ("result", "value"),
    ]
    if str(parsed.get("track", "")).startswith("ft-"):
        required_paths.extend(
            [("finetune", "checkpoint"), ("finetune", "recipe"), ("finetune", "command"), ("finetune", "eval_command")]
        )
    for key_path in required_paths:
        cur: Any = parsed
        for part in key_path:
            cur = cur.get(part) if isinstance(cur, dict) else None
        if cur is None or (isinstance(cur, str) and not cur.strip()):
            fatal.append(f"submission_yaml_missing_field:{'.'.join(key_path)}")

    # Placeholder & submission-readiness checks
    for m in _PLACEHOLDER_RE.finditer(raw_yaml):
        tag = f"submission_yaml_placeholder:{m.group(1)}"
        if tag not in fatal:
            fatal.append(tag)
    if parsed.get("final_review") is not True:
        warnings.append("submission_yaml_final_review_false")
    if not str(parsed.get("writeup", "") or "").strip():
        warnings.append("submission_yaml_empty_writeup")
    if parsed.get("partner_tracks"):
        partner = parsed.get("partner", {}) if isinstance(parsed.get("partner"), dict) else {}
        if not str(partner.get("url", "") or "").strip():
            warnings.append("submission_yaml_empty_partner_url")

    # Ephemeral / machine-local paths (`/tmp/`, `/home/<user>/`, `/workspace/`)
    local_paths = sorted({m.group(1) for m in _LOCAL_PATH_RE.finditer(raw_yaml)})
    if local_paths:
        fatal.append(f"submission_yaml_local_paths:{len(local_paths)}_found")
        metrics["local_paths_sample"] = local_paths[:10]

    # LoopCD-Hidden references in submission.yaml / SUBMISSION.md
    if _LOOPCD_RE.search(raw_yaml):
        fatal.append("submission_yaml_contains_loopcd_hidden")
    sub_md = repo / "competition" / "SUBMISSION.md"
    if sub_md.is_file() and _LOOPCD_RE.search(sub_md.read_text(encoding="utf-8", errors="replace")):
        fatal.append("submission_md_contains_loopcd_hidden")

    # Check referenced repo-relative config/script files exist
    for sec, fld in (("run", "config"), ("finetune", "recipe"), ("finetune", "dataset_code")):
        val = parsed.get(sec, {}).get(fld) if isinstance(parsed.get(sec), dict) else None
        if isinstance(val, str) and val.strip() and not (repo / val.strip()).exists():
            fatal.append(f"submission_yaml_missing_referenced_file:{sec}.{fld}:{val.strip()}")

    # Git checks (worktree-safe!)
    rc_ls, out_ls, _ = _git_cmd(repo, ["ls-tree", "-r", "-l", "HEAD"])
    if rc_ls == 0:
        head_bytes = sum(int(parts[3]) for ln in out_ls.splitlines() if len(parts := ln.split()) >= 4 and parts[3].isdigit())
        head_mb = round(head_bytes / (1024 * 1024), 3)
        metrics["head_tracked_blobs_mb"] = head_mb
        if head_mb >= GIT_BLOB_BUDGET_MB:
            fatal.append(f"git_head_blobs_over_budget:{head_mb}MB>={GIT_BLOB_BUDGET_MB}MB")

    if base_commit:
        rc_rev, out_rev, _ = _git_cmd(repo, ["rev-list", "--objects", f"{base_commit}..HEAD"])
        if rc_rev == 0 and out_rev.strip():
            obj_ids = "\n".join(ln.split()[0] for ln in out_rev.splitlines() if ln.strip()) + "\n"
            cat = subprocess.run(
                ["git", "-C", str(repo), "cat-file", "--batch-check=%(objecttype) %(objectsize)"],
                input=obj_ids,
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
            added_bytes = sum(
                int(parts[1]) for ln in cat.stdout.splitlines() if len(parts := ln.split()) == 2 and parts[0] == "blob"
            )
            added_mb = round(added_bytes / (1024 * 1024), 3)
            metrics["added_blobs_since_base_mb"] = added_mb
            if added_mb >= GIT_BLOB_BUDGET_MB:
                fatal.append(f"git_added_blobs_over_budget:{added_mb}MB>={GIT_BLOB_BUDGET_MB}MB")

        rc_py, out_py, _ = _git_cmd(repo, ["diff", base_commit, "--", "pyproject.toml"])
        metrics["pyproject_clean_vs_base"] = rc_py == 0 and not out_py.strip()
        if rc_py == 0 and out_py.strip():
            fatal.append("pyproject_toml_modified_vs_base")

    rc_co, out_co, _ = _git_cmd(repo, ["count-objects", "-v"])
    if rc_co == 0:
        kv = dict(ln.split(":", 1) for ln in out_co.splitlines() if ":" in ln)
        size_kib = int(kv.get("size", "0").strip() or 0) + int(kv.get("size-pack", "0").strip() or 0)
        store_mb = round(size_kib / 1024.0, 3)
        metrics["git_object_store_mb"] = store_mb
        if store_mb >= GIT_BLOB_BUDGET_MB:
            warnings.append(f"git_object_store_over_80mb:{store_mb}MB")

    rc_st, out_st, _ = _git_cmd(repo, ["status", "--porcelain"])
    if rc_st == 0 and out_st.strip():
        dirty_lines = [ln for ln in out_st.splitlines() if ln.strip()]
        metrics["git_dirty_entries"] = len(dirty_lines)
        warnings.append(f"git_working_tree_dirty:{len(dirty_lines)}_entries")

    return PreflightReport(ok=len(fatal) == 0, fatal_errors=fatal, warnings=warnings, metrics=metrics)


def run_preflight(
    *,
    recipe: Mapping[str, Any] | None = None,
    command: str = "",
    repo_path: str | pathlib.Path | None = None,
) -> PreflightReport:
    """Unified preflight combining recipe landmine checks and optional live repo hygiene checks."""
    fatal: list[str] = []
    warnings: list[str] = []
    metrics: dict[str, Any] = {}
    if recipe is not None or command:
        fatal.extend(check_recipe_landmines(recipe or {}, command=command))
    if repo_path is not None:
        rep = check_submission_repo(repo_path)
        fatal.extend(rep.fatal_errors)
        warnings.extend(rep.warnings)
        metrics.update(rep.metrics)
    return PreflightReport(ok=len(fatal) == 0, fatal_errors=fatal, warnings=warnings, metrics=metrics)


if __name__ == "__main__":
    import sys

    target = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("HALO_FT_INKLING_DIR", str(pathlib.Path.cwd()))
    report = check_submission_repo(target)
    print(json.dumps(report.to_dict(), indent=2))
    sys.exit(0 if report.ok else 1)
