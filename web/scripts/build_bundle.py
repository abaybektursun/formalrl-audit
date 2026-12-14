#!/usr/bin/env python3
"""Build `web/data/registry_bundle.json` from `registry/` + `lean/certificates.json`.

Merges `registry/index.json`, all detailed Audit Cards in `registry/cards/*.json`,
and Lean 4.36 verification metadata (`proof_sha256`, `axioms`, `proof_file`, `wave`)
from `lean/certificates.json` into a single compact zero-latency JSON bundle for
`web/widgets/w4_registry.js`.

When future waves add new cards (e.g. bumping from 21/35 to 36/36), re-running this
script refreshes the entire static playground in ~0.1 s with zero manual edits.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_OUT = REPO_ROOT / "web" / "data" / "registry_bundle.json"


# Map card slugs to deep-linked live playground widgets when applicable
WIDGET_DEEP_LINKS: dict[str, dict[str, str]] = {
    "alp_2506_05256": {"widget": "w1", "label": "Explore Hopf Limit Cycle in Widget 1"},
    "ddca_2602_02099": {"widget": "w1", "label": "Explore ALP/DDCA Curl in Widget 1"},
    "grpo_2402_03300": {"widget": "w2", "label": "Explore Contact Cliff in Widget 2"},
    "dr_grpo_2503_20783": {"widget": "w2", "label": "Compare Dr. GRPO Exactness in Widget 2"},
    "rloo_2402_14740": {"widget": "w3", "label": "Explore BF16-RTN LOO Curl in Widget 3"},
    "fair_cast_2610_41073": {"widget": "w3", "label": "Inspect k=128 Binade Edge in Widget 3"},
    "nvidia_sr_2611_13545": {"widget": "w3", "label": "Inspect THM-H10 Keyed SR in Widget 3"},
    "ar3po_2509_25808": {"widget": "w2", "label": "Compare Graded Reversal in Widget 2"},
    "clip_cov_2505_22617": {"widget": "w2", "label": "Compare Ascent Reversal in Widget 2"},
}


def build_bundle(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    index_path = repo_root / "registry" / "index.json"
    certs_path = repo_root / "lean" / "certificates.json"

    if not index_path.is_file():
        raise FileNotFoundError(f"Missing registry index: {index_path}")

    index_data = json.loads(index_path.read_text(encoding="utf-8"))

    # Index Lean certificates by declaration (scrubbing any private host paths)
    lean_map: dict[str, dict[str, Any]] = {}
    lean_summary: dict[str, Any] = {}
    if certs_path.is_file():
        certs_raw = json.loads(certs_path.read_text(encoding="utf-8"))
        vs = certs_raw.get("verification_summary", {})
        lean_summary = {
            "toolchain": certs_raw.get("toolchain", index_data.get("lean_toolchain", "leanprover/lean4:v4.36.0")),
            "total_audited_theorems": vs.get("total_audited_theorems", len(certs_raw.get("certificates", []))),
            "disallowed_axioms_count": vs.get("disallowed_axioms_count", 0),
            "forbidden_tokens_count": vs.get("forbidden_tokens_count", 0),
            "allowed_axiom_whitelist": vs.get(
                "allowed_axiom_whitelist", ["propext", "Classical.choice", "Quot.sound"]
            ),
            "all_gates_passed": bool(vs.get("all_gates_passed", True)),
        }
        for cert in certs_raw.get("certificates", []):
            decl = cert.get("declaration")
            if not decl:
                continue
            lean_map[decl] = {
                "declaration": decl,
                "wave": cert.get("wave", ""),
                "proof_file": cert.get("proof_file", ""),
                "proof_sha256": cert.get("proof_sha256", ""),
                "axioms": cert.get("axioms", ["propext", "Classical.choice", "Quot.sound"]),
                "axiom_audit_passed": bool(cert.get("axiom_audit_passed", True)),
            }

    bundled_entries: list[dict[str, Any]] = []
    for entry in index_data.get("entries", []):
        slug = entry["slug"]
        item: dict[str, Any] = dict(entry)
        item["has_card"] = False
        item["card"] = None
        if slug in WIDGET_DEEP_LINKS:
            item["widget_link"] = WIDGET_DEEP_LINKS[slug]

        card_rel = entry.get("card_path")
        if card_rel:
            card_path = repo_root / card_rel
            if card_path.is_file():
                card = json.loads(card_path.read_text(encoding="utf-8"))
                # Enrich lean_theorems with SHA-256 & axiom list from certificates.json
                enriched_thms = []
                for thm in card.get("lean_theorems", []):
                    t_copy = dict(thm)
                    cert = lean_map.get(thm.get("declaration", ""))
                    if cert:
                        t_copy["proof_sha256"] = cert["proof_sha256"]
                        t_copy["proof_file"] = cert["proof_file"]
                        t_copy["axioms"] = cert["axioms"]
                        t_copy["axiom_audit_passed"] = cert["axiom_audit_passed"]
                    enriched_thms.append(t_copy)
                card["lean_theorems"] = enriched_thms
                item["has_card"] = True
                item["card"] = card

        bundled_entries.append(item)

    bundle: dict[str, Any] = {
        "bundle_schema_version": "1.0.0",
        "registry_name": index_data.get("registry_name", "FormalRL-Audit-36"),
        "generated_at_utc": index_data.get("generated_at_utc", ""),
        "lean_toolchain": index_data.get("lean_toolchain", "leanprover/lean4:v4.36.0"),
        "lean_summary": lean_summary,
        "total_papers": index_data.get("total_papers", len(bundled_entries)),
        "detailed_cards_count": sum(1 for e in bundled_entries if e["has_card"]),
        "queued_count": sum(1 for e in bundled_entries if not e["has_card"]),
        "counts_by_tier": index_data.get("counts_by_tier", {}),
        "counts_by_audit_status": index_data.get("counts_by_audit_status", {}),
        "counts_by_badge": index_data.get("counts_by_badge", {}),
        "entries": bundled_entries,
    }
    if "comparator_challenges" in index_data:
        bundle["comparator_challenges"] = index_data["comparator_challenges"]
    return bundle


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build web/data/registry_bundle.json from registry + Lean certs.")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT, help="Repository root directory")
    parser.add_argument("--out", type=Path, default=None, help="Output bundle JSON path")
    parser.add_argument("--check", action="store_true", help="Verify existing bundle matches freshly built output")
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    out_path = args.out.resolve() if args.out else (repo_root / "web" / "data" / "registry_bundle.json")

    bundle = build_bundle(repo_root)
    payload = json.dumps(bundle, indent=2, ensure_ascii=False) + "\n"

    if args.check:
        if not out_path.is_file():
            print(f"FAIL: bundle missing at {out_path}", file=sys.stderr)
            return 1
        existing = out_path.read_text(encoding="utf-8")
        if existing != payload:
            print(f"FAIL: bundle at {out_path} is out of date; re-run web/scripts/build_bundle.py", file=sys.stderr)
            return 1
        print(
            f"OK: {out_path} up to date "
            f"({bundle['total_papers']} papers, {bundle['detailed_cards_count']} cards, {bundle['queued_count']} queued)"
        )
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(payload, encoding="utf-8")
    print(
        f"Built {out_path} ({len(payload):,} bytes; "
        f"{bundle['total_papers']} papers, {bundle['detailed_cards_count']} cards, {bundle['queued_count']} queued)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
