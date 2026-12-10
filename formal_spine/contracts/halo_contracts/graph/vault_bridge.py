"""Live read-only bridge to /home/ubuntu/halo-scratch/claude-math-vault/snapshot/REGISTRY.json and HARVEST_MANIFEST.json."""

from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

VAULT_ROOT = Path("/home/ubuntu/halo-scratch/claude-math-vault")
SNAPSHOT_ROOT = VAULT_ROOT / "snapshot"
REGISTRY_PATH = SNAPSHOT_ROOT / "REGISTRY.json"
MANIFEST_PATH = VAULT_ROOT / "HARVEST_MANIFEST.json"


@dataclass(frozen=True)
class VaultTheoremRecord:
    theorem_id: str
    status: str
    theorem_path: Optional[str]
    impl_paths: list[str] = field(default_factory=list)
    verify_paths: list[str] = field(default_factory=list)
    kill_ids: list[str] = field(default_factory=list)
    pytest_passed: Optional[bool] = None
    pytest_summary: Optional[str] = None
    summary: str = ""


class VaultBridge:
    """Dynamically resolves theorem IDs, impl/verify paths, and KILL-* refs from live vault metadata (read-only)."""

    def __init__(
        self,
        snapshot_root: Path = SNAPSHOT_ROOT,
        manifest_path: Path = MANIFEST_PATH,
    ) -> None:
        self.snapshot_root = Path(snapshot_root)
        self.registry_path = self.snapshot_root / "REGISTRY.json"
        self.manifest_path = Path(manifest_path)

        with open(self.registry_path, "r", encoding="utf-8") as fh:
            self._registry = json.load(fh)
        with open(self.manifest_path, "r", encoding="utf-8") as fh:
            self._manifest = json.load(fh)

        self._theorems_by_id: dict[str, dict] = {}
        for row in self._registry.get("theorems", []):
            # Keep the latest registration when a theorem ID was amended.
            self._theorems_by_id[row["id"].upper()] = row

        self._problems_by_id: dict[str, dict] = {
            row["id"].upper(): row for row in self._registry.get("problems", [])
        }
        self._kills: list[dict] = list(self._registry.get("kills", []))
        self._pytest_results: dict[str, dict] = self._manifest.get("pytest_results", {})

    @property
    def manifest_summary(self) -> dict:
        return {
            "updated_at": self._manifest.get("updated_at"),
            "theorems_count": self._manifest.get("theorems_count"),
            "kills_count": self._manifest.get("kills_count"),
            "pytest_passing": self._manifest.get("pytest_passing"),
            "pytest_total": self._manifest.get("pytest_total"),
        }

    def list_all_kills(self) -> dict[str, str]:
        """Return mapping from canonical KILL-* ID (from doc filename & registry id) -> absolute doc path."""
        out: dict[str, str] = {}
        for k in self._kills:
            doc_rel = k.get("doc_path")
            if not doc_rel:
                continue
            abs_path = str(self.snapshot_root / doc_rel)
            out[k["id"]] = abs_path
            stem = Path(doc_rel).stem
            out[stem] = abs_path
            # Also map short prefix like KILL-H9-3, KILL-G1-P1, KILL-I4
            parts = stem.split("-")
            if len(parts) >= 2 and parts[0] == "KILL":
                out["-".join(parts[:2])] = abs_path
            if len(parts) >= 3 and parts[0] == "KILL":
                out["-".join(parts[:3])] = abs_path
        return out

    def resolve_kill(self, kill_id: str) -> Optional[dict]:
        """Resolve a kill reference (e.g. 'KILL-H9-3', 'H9-3', 'KILL-G1-P1', 'KILL-I4') from live REGISTRY.json."""
        norm = kill_id.upper().removeprefix("KILL-")
        for k in self._kills:
            kid = k["id"].upper()
            stem = Path(k.get("doc_path", "")).stem.upper()
            if kid == norm or stem == kill_id.upper() or stem.startswith(f"KILL-{norm}"):
                return {
                    "id": k["id"],
                    "canonical_id": f"KILL-{k['id']}" if not k["id"].startswith("KILL-") else k["id"],
                    "doc_path": str(self.snapshot_root / k["doc_path"]) if k.get("doc_path") else None,
                    "summary": k.get("summary", ""),
                }
        return None

    def resolve_theorem(self, theorem_id: str) -> VaultTheoremRecord:
        tid = theorem_id.upper().removeprefix("THM-")
        reg_row = self._theorems_by_id.get(tid)
        prob_row = self._problems_by_id.get(tid)

        # Theorem manuscript path
        thm_path: Optional[str] = None
        if reg_row and reg_row.get("theorem_path"):
            cand = self.snapshot_root / reg_row["theorem_path"]
            if cand.exists():
                thm_path = str(cand)
        if thm_path is None:
            matches = sorted(glob.glob(str(self.snapshot_root / "theorems" / f"THM-{tid}-*.md")))
            if matches:
                thm_path = matches[0]

        # Impl paths (strictly read-only discovery)
        impl_matches = sorted(
            glob.glob(str(self.snapshot_root / "impl" / f"{tid.lower()}_*.py"))
            + glob.glob(str(self.snapshot_root / "impl" / f"{tid.lower()}_*.cpp"))
            + glob.glob(str(self.snapshot_root / "impl" / f"{tid.lower()}_*.hpp"))
        )

        # Verify paths
        verify_paths: list[str] = []
        if reg_row and reg_row.get("test_path"):
            cand = self.snapshot_root / reg_row["test_path"]
            if cand.exists():
                verify_paths.append(str(cand))
        for vm in sorted(glob.glob(str(self.snapshot_root / "verify" / f"test_thm_{tid.lower()}_*.py"))):
            if vm not in verify_paths:
                verify_paths.append(vm)

        # Associated kills
        kill_ids: list[str] = []
        for k in self._kills:
            kid = k["id"].upper()
            stem = Path(k.get("doc_path", "")).stem.upper()
            if kid == tid or kid.startswith(f"{tid}-") or stem.startswith(f"KILL-{tid}-"):
                canon = f"KILL-{k['id']}" if not k["id"].startswith("KILL-") else k["id"]
                if canon not in kill_ids:
                    kill_ids.append(canon)

        # Pytest status from HARVEST_MANIFEST
        pytest_passed: Optional[bool] = None
        pytest_summary: Optional[str] = None
        for vp in verify_paths:
            bn = os.path.basename(vp)
            if bn in self._pytest_results:
                pytest_passed = bool(self._pytest_results[bn].get("passed"))
                pytest_summary = self._pytest_results[bn].get("summary")
                break

        status = "unknown"
        if prob_row:
            status = prob_row.get("status", "unknown")
        elif reg_row:
            status = "verified"

        summary = ""
        if reg_row and reg_row.get("summary"):
            summary = reg_row["summary"]
        elif prob_row and prob_row.get("summary"):
            summary = prob_row["summary"]
        elif prob_row and prob_row.get("title"):
            summary = prob_row["title"]

        return VaultTheoremRecord(
            theorem_id=tid,
            status=status,
            theorem_path=thm_path,
            impl_paths=impl_matches,
            verify_paths=verify_paths,
            kill_ids=kill_ids,
            pytest_passed=pytest_passed,
            pytest_summary=pytest_summary,
            summary=summary,
        )
