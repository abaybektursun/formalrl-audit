#!/usr/bin/env python3
"""Zero-external-dependency validator for the FormalRL-Audit-36 (35+1) registry.

Checks:
1. registry/schema.json validity and required enum definitions.
2. Every registry/cards/*.json against schema.json (types, required keys,
   additionalProperties, patterns, enums, numeric bounds, Governance invariants).
3. Lean certificate cross-check: every lean_theorems entry with status
   PROVEN_LEAN must exist verbatim in lean/certificates.json, and EVERY
   lean_theorems[*].module must resolve to an existing .lean file under lean/
   matching its proof_file in lean/certificates.json.
4. Reproducer path syntax check (and on-disk existence when reproducers/
   is present or --require-reproducers is specified).
5. registry/index.json integrity: exact 36-paper closed corpus (35 core + #36
   InstructGPT/BT-RLHF anchor), unique slugs and arXiv IDs, exact card-to-index
   synchronization (zero orphans or drift), and exact summary counters.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
REGISTRY_DIR = REPO_ROOT / "registry"
SCHEMA_PATH = REGISTRY_DIR / "schema.json"
INDEX_PATH = REGISTRY_DIR / "index.json"
CARDS_DIR = REGISTRY_DIR / "cards"
LEAN_DIR = REPO_ROOT / "lean"
LEAN_CERTS_PATH = LEAN_DIR / "certificates.json"
REPRODUCERS_DIR = REPO_ROOT / "reproducers"


def _validate_node(value: Any, schema: dict[str, Any], path: str, errors: list[str]) -> None:
    expected_type = schema.get("type")
    if expected_type is not None:
        allowed_types = expected_type if isinstance(expected_type, list) else [expected_type]
        type_ok = False
        for t in allowed_types:
            if t == "null" and value is None:
                type_ok = True
            elif t == "boolean" and isinstance(value, bool):
                type_ok = True
            elif t == "integer" and isinstance(value, int) and not isinstance(value, bool):
                type_ok = True
            elif t == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
                type_ok = True
            elif t == "string" and isinstance(value, str):
                type_ok = True
            elif t == "array" and isinstance(value, list):
                type_ok = True
            elif t == "object" and isinstance(value, dict):
                type_ok = True
        if not type_ok:
            errors.append(f"{path}: expected type {expected_type}, got {type(value).__name__}")
            return

    if value is None:
        return

    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: value {value!r} not in enum {schema['enum']}")

    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            errors.append(f"{path}: length {len(value)} < minLength {schema['minLength']}")
        if "pattern" in schema and re.fullmatch(schema["pattern"], value) is None:
            errors.append(f"{path}: string {value!r} does not match pattern {schema['pattern']!r}")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: {value} < minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: {value} > maximum {schema['maximum']}")

    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(f"{path}: len {len(value)} < minItems {schema['minItems']}")
        if schema.get("uniqueItems"):
            seen: list[Any] = []
            for item in value:
                if item in seen:
                    errors.append(f"{path}: duplicate item {item!r} violates uniqueItems")
                seen.append(item)
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, item in enumerate(value):
                _validate_node(item, item_schema, f"{path}[{idx}]", errors)

    if isinstance(value, dict):
        props = schema.get("properties", {})
        for req_key in schema.get("required", []):
            if req_key not in value:
                errors.append(f"{path}: missing required key {req_key!r}")
        if schema.get("additionalProperties") is False:
            extra = sorted(set(value.keys()) - set(props.keys()))
            if extra:
                errors.append(f"{path}: disallowed additional properties {extra}")
        for key, subval in value.items():
            if key in props:
                _validate_node(subval, props[key], f"{path}.{key}", errors)


def load_lean_declarations(certs_path: Path) -> set[str]:
    if not certs_path.is_file():
        return set()
    data = json.loads(certs_path.read_text(encoding="utf-8"))
    return {entry["declaration"] for entry in data.get("certificates", []) if "declaration" in entry}


def load_lean_module_map(certs_path: Path) -> dict[str, str]:
    if not certs_path.is_file():
        return {}
    data = json.loads(certs_path.read_text(encoding="utf-8"))
    mapping: dict[str, str] = {}
    for entry in data.get("certificates", []):
        decl = entry.get("declaration")
        proof_file = entry.get("proof_file")
        if isinstance(decl, str) and isinstance(proof_file, str) and proof_file.endswith(".lean"):
            mapping[decl] = proof_file[:-5].replace("/", ".")
    return mapping


def lean_module_to_rel_path(module_name: str) -> Path | None:
    parts = module_name.split(".")
    if not parts or any(not p or p in (".", "..") or "/" in p or "\\" in p for p in parts):
        return None
    return Path(*parts).with_suffix(".lean")


def load_declared_reproducer_modules() -> set[str]:
    init_path = REPRODUCERS_DIR / "__init__.py"
    if not init_path.is_file():
        return set()
    text = init_path.read_text(encoding="utf-8")
    return set(re.findall(r'"([0-9]{2}_[a-z0-9_]+)"', text))


def validate_card(
    card_path: Path,
    schema: dict[str, Any],
    lean_decls: set[str],
    declared_repro_mods: set[str],
    require_reproducers: bool,
    warnings: list[str],
    lean_modules_by_decl: dict[str, str] | None = None,
) -> tuple[dict[str, Any] | None, list[str]]:
    errors: list[str] = []
    rel = card_path.relative_to(REPO_ROOT).as_posix()
    try:
        card = json.loads(card_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return None, [f"{rel}: invalid JSON ({exc})"]

    _validate_node(card, schema, rel, errors)
    if errors:
        return card, errors

    # Filename <-> slug match
    expected_name = f"{card['slug']}.json"
    if card_path.name != expected_name:
        errors.append(f"{rel}: filename {card_path.name!r} != slug file {expected_name!r}")

    # Governance Rule 3 & 5 attribution invariants
    tags = set(card["finding_tags"])
    if "LITERAL_THEOREM_REFUTED" in tags and not card["claimed_result"]["formal_claim_exists"]:
        errors.append(
            f"{rel}: LITERAL_THEOREM_REFUTED requires claimed_result.formal_claim_exists == true"
        )
    if card["badge"] == "HEURISTIC_NO_PROOF" and "LITERAL_THEOREM_REFUTED" in tags:
        errors.append(
            f"{rel}: HEURISTIC_NO_PROOF badge cannot carry LITERAL_THEOREM_REFUTED tag"
        )
    if card["badge"] == "COUNTEREXAMPLE_REFUTED" and "LITERAL_THEOREM_REFUTED" not in tags:
        errors.append(
            f"{rel}: COUNTEREXAMPLE_REFUTED badge must include LITERAL_THEOREM_REFUTED tag"
        )
    if card["badge"] == "CERTIFIED_LEAN" and (
        "LITERAL_THEOREM_REFUTED" in tags
        or "REMARK_REFUTED" in tags
        or "REMARK_OVERSCOPED" in tags
    ):
        errors.append(
            f"{rel}: CERTIFIED_LEAN badge cannot carry LITERAL_THEOREM_REFUTED, REMARK_REFUTED, or REMARK_OVERSCOPED tag"
        )

    # Lean theorem cross-check against lean/certificates.json & on-disk .lean modules
    lean_dir = REPO_ROOT / "lean" if (REPO_ROOT / "lean").is_dir() else LEAN_DIR
    for idx, thm in enumerate(card["lean_theorems"]):
        decl = thm["declaration"]
        mod = thm["module"]
        if lean_decls and thm["status"] == "PROVEN_LEAN" and decl not in lean_decls:
            errors.append(
                f"{rel}.lean_theorems[{idx}]: PROVEN_LEAN declaration "
                f"{decl!r} not found in lean/certificates.json"
            )
        mod_rel = lean_module_to_rel_path(mod)
        if mod_rel is None:
            errors.append(
                f"{rel}.lean_theorems[{idx}].module: invalid Lean module path {mod!r}"
            )
        else:
            mod_abs = lean_dir / mod_rel
            if not mod_abs.is_file():
                errors.append(
                    f"{rel}.lean_theorems[{idx}].module: Lean module {mod!r} "
                    f"does not resolve to an existing file at lean/{mod_rel.as_posix()}"
                )
        if (
            lean_modules_by_decl
            and thm["status"] == "PROVEN_LEAN"
            and decl in lean_modules_by_decl
            and mod != lean_modules_by_decl[decl]
        ):
            errors.append(
                f"{rel}.lean_theorems[{idx}].module: module {mod!r} does not match "
                f"lean/certificates.json proof_file module {lean_modules_by_decl[decl]!r}"
            )

    # Reproducer path safety & existence check
    script_rel = card["reproducer"]["script"]
    if ".." in Path(script_rel).parts:
        errors.append(f"{rel}.reproducer.script: path traversal forbidden ({script_rel!r})")
    script_abs = REPO_ROOT / script_rel
    repro_suite_complete = (REPRODUCERS_DIR / "run_all.py").is_file()
    if require_reproducers or repro_suite_complete:
        if not script_abs.is_file():
            errors.append(
                f"{rel}.reproducer.script: referenced reproducer does not exist at {script_rel!r}"
            )
    elif REPRODUCERS_DIR.is_dir():
        mod_stem = Path(script_rel).stem
        if not script_abs.is_file():
            if mod_stem in declared_repro_mods:
                warnings.append(
                    f"{rel}: {script_rel} is declared in reproducers/__init__.py (suite build in progress)"
                )
            else:
                errors.append(
                    f"{rel}.reproducer.script: {script_rel!r} missing on disk and not in reproducers/__init__.py"
                )
    else:
        warnings.append(
            f"{rel}: reproducers/ directory not yet present; skipped on-disk check for {script_rel}"
        )

    return card, errors


def validate_index(
    index_path: Path,
    cards_by_slug: dict[str, tuple[Path, dict[str, Any]]],
    schema: dict[str, Any],
) -> list[str]:
    errors: list[str] = []
    rel = index_path.relative_to(REPO_ROOT).as_posix()
    try:
        index = json.loads(index_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [f"{rel}: invalid JSON ({exc})"]

    required_top = [
        "schema_version",
        "registry_name",
        "total_papers",
        "detailed_cards_count",
        "queued_count",
        "counts_by_tier",
        "counts_by_audit_status",
        "counts_by_badge",
        "entries",
    ]
    for key in required_top:
        if key not in index:
            errors.append(f"{rel}: missing required top-level key {key!r}")
    if errors:
        return errors

    entries = index["entries"]
    if not isinstance(entries, list):
        return [f"{rel}.entries: must be a list"]

    if len(entries) != 36:
        errors.append(f"{rel}: FormalRL-Audit-36 must list exactly 36 papers, found {len(entries)}")
    if index["total_papers"] != len(entries):
        errors.append(f"{rel}.total_papers ({index['total_papers']}) != len(entries) ({len(entries)})")

    valid_tiers = set(schema["properties"]["tier"]["enum"])
    valid_statuses = set(schema["properties"]["audit_status"]["enum"])
    valid_badges = set(schema["properties"]["badge"]["enum"])
    valid_tags = set(schema["properties"]["finding_tags"]["items"]["enum"])

    seen_slugs: set[str] = set()
    seen_arxiv: set[str] = set()
    linked_card_slugs: set[str] = set()

    tier_counts: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    badge_counts: Counter[str] = Counter()

    for idx, entry in enumerate(entries):
        ep = f"{rel}.entries[{idx}]"
        if not isinstance(entry, dict):
            errors.append(f"{ep}: must be an object")
            continue

        for req in ("rank", "slug", "title", "authors", "year", "venue", "arxiv_id", "tier", "audit_status", "target_wave", "card_path"):
            if req not in entry:
                errors.append(f"{ep}: missing required key {req!r}")
        if any(k not in entry for k in ("rank", "slug", "tier", "audit_status", "card_path")):
            continue

        if entry["rank"] != idx + 1:
            errors.append(f"{ep}.rank: expected {idx + 1}, got {entry['rank']}")

        slug = entry["slug"]
        if not isinstance(slug, str) or re.fullmatch(r"^[a-z0-9_]+$", slug) is None:
            errors.append(f"{ep}.slug: invalid slug {slug!r}")
        elif slug in seen_slugs:
            errors.append(f"{ep}.slug: duplicate slug {slug!r}")
        else:
            seen_slugs.add(slug)

        arxiv_id = entry["arxiv_id"]
        if arxiv_id is not None:
            if not isinstance(arxiv_id, str) or re.fullmatch(r"^(\d{4}\.\d{4,5}(v\d+)?|cs/\d{7})$", arxiv_id) is None:
                errors.append(f"{ep}.arxiv_id: invalid arXiv ID {arxiv_id!r}")
            elif arxiv_id in seen_arxiv:
                errors.append(f"{ep}.arxiv_id: duplicate arXiv ID {arxiv_id!r}")
            else:
                seen_arxiv.add(arxiv_id)

        if entry["tier"] not in valid_tiers:
            errors.append(f"{ep}.tier: invalid tier {entry['tier']!r}")
        else:
            tier_counts[entry["tier"]] += 1

        if entry["audit_status"] not in valid_statuses:
            errors.append(f"{ep}.audit_status: invalid status {entry['audit_status']!r}")
        else:
            status_counts[entry["audit_status"]] += 1

        card_path_str = entry["card_path"]
        if card_path_str is not None:
            linked_card_slugs.add(slug)
            if slug not in cards_by_slug:
                errors.append(f"{ep}: card_path {card_path_str!r} points to missing card for slug {slug!r}")
            else:
                cpath, card = cards_by_slug[slug]
                expected_rel = cpath.relative_to(REPO_ROOT).as_posix()
                if card_path_str != expected_rel:
                    errors.append(f"{ep}.card_path: {card_path_str!r} != {expected_rel!r}")
                # Strict synchronization between index and card
                for sync_field in ("title", "year", "venue", "arxiv_id", "tier", "audit_status", "badge", "finding_tags"):
                    if entry.get(sync_field) != card.get(sync_field):
                        errors.append(
                            f"{ep}.{sync_field}: index value {entry.get(sync_field)!r} "
                            f"!= card value {card.get(sync_field)!r}"
                        )
            badge = entry.get("badge")
            if badge not in valid_badges:
                errors.append(f"{ep}.badge: invalid badge {badge!r}")
            else:
                badge_counts[badge] += 1
            for tag in entry.get("finding_tags", []):
                if tag not in valid_tags:
                    errors.append(f"{ep}.finding_tags: invalid tag {tag!r}")
        else:
            if entry["audit_status"] != "QUEUED":
                errors.append(f"{ep}: entry without card_path must have audit_status == 'QUEUED'")
            if entry.get("badge") is not None:
                errors.append(f"{ep}: queued entry must have badge == null")
            if not entry.get("key_claim_to_audit"):
                errors.append(f"{ep}: queued entry must specify key_claim_to_audit")
            if not entry.get("suspected_obstruction"):
                errors.append(f"{ep}: queued entry must specify suspected_obstruction")

    # Zero orphan cards
    orphan_cards = sorted(set(cards_by_slug.keys()) - linked_card_slugs)
    if orphan_cards:
        errors.append(f"{rel}: orphan card files not indexed in index.json: {orphan_cards}")

    # Summary count checks
    if index["detailed_cards_count"] != len(linked_card_slugs):
        errors.append(
            f"{rel}.detailed_cards_count ({index['detailed_cards_count']}) != {len(linked_card_slugs)}"
        )
    queued_actual = len(entries) - len(linked_card_slugs)
    if index["queued_count"] != queued_actual:
        errors.append(f"{rel}.queued_count ({index['queued_count']}) != {queued_actual}")
    if dict(tier_counts) != index["counts_by_tier"]:
        errors.append(
            f"{rel}.counts_by_tier {index['counts_by_tier']} != actual {dict(tier_counts)}"
        )
    if dict(status_counts) != index["counts_by_audit_status"]:
        errors.append(
            f"{rel}.counts_by_audit_status {index['counts_by_audit_status']} != actual {dict(status_counts)}"
        )
    if dict(badge_counts) != index["counts_by_badge"]:
        errors.append(
            f"{rel}.counts_by_badge {index['counts_by_badge']} != actual {dict(badge_counts)}"
        )

    # Optional ComparatorChallenges metadata summary check
    if "comparator_challenges" in index:
        cc = index["comparator_challenges"]
        lean_dir = REPO_ROOT / "lean" if (REPO_ROOT / "lean").is_dir() else LEAN_DIR
        if not isinstance(cc, dict) or not isinstance(cc.get("specs"), list):
            errors.append(f"{rel}.comparator_challenges: must be an object with a 'specs' list")
        else:
            specs = cc["specs"]
            if cc.get("total_specs") != len(specs):
                errors.append(
                    f"{rel}.comparator_challenges.total_specs ({cc.get('total_specs')}) != len(specs) ({len(specs)})"
                )
            total_thms = 0
            for sidx, spec in enumerate(specs):
                sp = f"{rel}.comparator_challenges.specs[{sidx}]"
                if not isinstance(spec, dict):
                    errors.append(f"{sp}: must be an object")
                    continue
                cfg_rel = spec.get("config_path", "")
                if not isinstance(cfg_rel, str) or not (lean_dir / cfg_rel).is_file():
                    errors.append(f"{sp}.config_path: missing file lean/{cfg_rel}")
                for mkey in ("challenge_module", "solution_module"):
                    mval = spec.get(mkey, "")
                    mrel = lean_module_to_rel_path(mval) if isinstance(mval, str) else None
                    if mrel is None or not (lean_dir / mrel).is_file():
                        errors.append(f"{sp}.{mkey}: module {mval!r} missing under lean/")
                thms = spec.get("theorem_names", [])
                if not isinstance(thms, list) or spec.get("theorem_count") != len(thms):
                    errors.append(f"{sp}.theorem_count mismatch with theorem_names")
                else:
                    total_thms += len(thms)
            if cc.get("total_theorems") != total_thms:
                errors.append(
                    f"{rel}.comparator_challenges.total_theorems ({cc.get('total_theorems')}) != actual ({total_thms})"
                )

    return errors


def validate_registry(require_reproducers: bool = False) -> tuple[bool, list[str], list[str], dict[str, int]]:
    errors: list[str] = []
    warnings: list[str] = []

    if not SCHEMA_PATH.is_file():
        return False, [f"Missing schema file: {SCHEMA_PATH}"], warnings, {}
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

    lean_decls = load_lean_declarations(LEAN_CERTS_PATH)
    lean_modules_by_decl = load_lean_module_map(LEAN_CERTS_PATH)
    if not lean_decls:
        warnings.append("lean/certificates.json not found or empty; Lean declaration cross-check skipped")

    declared_repro_mods = load_declared_reproducer_modules()

    card_files = sorted(CARDS_DIR.glob("*.json")) if CARDS_DIR.is_dir() else []
    if not card_files:
        errors.append(f"No card JSON files found in {CARDS_DIR}")

    cards_by_slug: dict[str, tuple[Path, dict[str, Any]]] = {}
    seen_card_arxiv: dict[str, str] = {}
    proven_lean_refs = 0
    wave6_refs = 0
    total_lean_refs = 0
    lean_module_paths_verified = 0
    lean_dir = REPO_ROOT / "lean" if (REPO_ROOT / "lean").is_dir() else LEAN_DIR

    for cpath in card_files:
        card, card_errs = validate_card(
            cpath,
            schema,
            lean_decls,
            declared_repro_mods,
            require_reproducers,
            warnings,
            lean_modules_by_decl=lean_modules_by_decl,
        )
        errors.extend(card_errs)
        if isinstance(card, dict) and "slug" in card:
            slug = card["slug"]
            if slug in cards_by_slug:
                errors.append(f"Duplicate card slug {slug!r} in {cpath.name}")
            else:
                cards_by_slug[slug] = (cpath, card)
            aid = card.get("arxiv_id")
            if isinstance(aid, str):
                if aid in seen_card_arxiv:
                    errors.append(
                        f"Duplicate arXiv ID {aid!r} across cards {seen_card_arxiv[aid]!r} and {slug!r}"
                    )
                else:
                    seen_card_arxiv[aid] = slug
            for thm in card.get("lean_theorems", []):
                total_lean_refs += 1
                mod_rel = lean_module_to_rel_path(thm.get("module", ""))
                if mod_rel is not None and (lean_dir / mod_rel).is_file():
                    lean_module_paths_verified += 1
                if thm.get("status") == "PROVEN_LEAN":
                    proven_lean_refs += 1
                elif thm.get("status") == "WAVE6_PENDING_SYNC":
                    wave6_refs += 1

    if not INDEX_PATH.is_file():
        errors.append(f"Missing index file: {INDEX_PATH}")
    else:
        errors.extend(validate_index(INDEX_PATH, cards_by_slug, schema))

    stats = {
        "cards_checked": len(card_files),
        "lean_certs_loaded": len(lean_decls),
        "proven_lean_refs_verified": proven_lean_refs,
        "total_lean_refs": total_lean_refs,
        "lean_module_paths_verified": lean_module_paths_verified,
        "wave6_refs_tracked": wave6_refs,
    }
    return len(errors) == 0, errors, warnings, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate the FormalRL-Audit-36 registry.")
    parser.add_argument(
        "--require-reproducers",
        action="store_true",
        help="Fail if referenced reproducers/*.py files do not exist on disk.",
    )
    args = parser.parse_args(argv)

    ok, errors, warnings, stats = validate_registry(require_reproducers=args.require_reproducers)

    for w in warnings[:10]:
        print(f"[WARN] {w}")
    if len(warnings) > 10:
        print(f"[WARN] ... and {len(warnings) - 10} more warnings")

    if not ok:
        print(f"[FAIL] Registry validation failed with {len(errors)} error(s):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"[PASS] FormalRL-Audit-36 registry valid: "
        f"{stats['cards_checked']} audit cards, "
        f"{stats['proven_lean_refs_verified']} PROVEN_LEAN theorem refs verified against "
        f"{stats['lean_certs_loaded']} certificates, "
        f"{stats['lean_module_paths_verified']}/{stats['total_lean_refs']} Lean module paths verified on disk, "
        f"{stats['wave6_refs_tracked']} pending refs tracked."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
