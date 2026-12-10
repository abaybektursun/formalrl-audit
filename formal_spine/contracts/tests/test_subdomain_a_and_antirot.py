"""Test 1: Sub-Domain A historical blowups (12/12+ caught), 0/6 champion FPs, <200ms, and Anti-Rot Meta-Test."""

from __future__ import annotations

import inspect
import json
import os
import time
from pathlib import Path
from typing import get_args

from halo_contracts.laws.training_laws import TRAINING_LAWS, check_run_contract
from halo_contracts.schemas.training import EpistemicStatus, RunContractSpec

CORPUS_DIR = Path(__file__).resolve().parent.parent / "halo_contracts" / "corpus"


def _load_blowups() -> list[dict]:
    return json.loads((CORPUS_DIR / "historical_blowups.json").read_text())["blowups"]


def _load_champions() -> list[dict]:
    return json.loads((CORPUS_DIR / "verified_champions.json").read_text())["champions"]


def test_historical_blowups_all_caught() -> None:
    blowups = _load_blowups()
    assert len(blowups) >= 12
    caught = 0
    for entry in blowups:
        spec = RunContractSpec.model_validate(entry["spec"])
        res = check_run_contract(spec)
        law_ids = [v.law_id for v in res.violations]
        assert not res.passed, f"Blowup {entry['incident_name']} was NOT caught!"
        assert entry["expected_law_id"] in law_ids, (
            f"Blowup {entry['incident_name']} expected {entry['expected_law_id']}, got {law_ids}"
        )
        caught += 1
    assert caught == len(blowups)


def test_verified_champions_zero_false_positives() -> None:
    champions = _load_champions()
    assert len(champions) == 6
    expected_names = {
        "Iter 2c",
        "V8.1-Soup-FP32",
        "M8-Fast",
        "Iter 4c",
        "B4",
        "Cycle 13 0-spill",
    }
    assert {c["champion_name"] for c in champions} == expected_names
    for entry in champions:
        spec = RunContractSpec.model_validate(entry["spec"])
        res = check_run_contract(spec)
        assert res.passed, (
            f"Champion {entry['champion_name']} triggered false positives: "
            f"{[(v.law_id, v.message) for v in res.violations]}"
        )


def test_subdomain_a_runtime_under_200ms() -> None:
    blowups = [RunContractSpec.model_validate(e["spec"]) for e in _load_blowups()]
    champions = [RunContractSpec.model_validate(e["spec"]) for e in _load_champions()]
    t0 = time.perf_counter()
    for spec in blowups + champions:
        check_run_contract(spec)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 200.0, f"Sub-Domain A evaluation took {elapsed_ms:.2f} ms >= 200 ms"


def test_antirot_meta_invariants() -> None:
    assert len(TRAINING_LAWS) == 14
    assert len(TRAINING_LAWS) <= 50

    valid_epistemic = set(get_args(EpistemicStatus))
    blowup_specs = [RunContractSpec.model_validate(e["spec"]) for e in _load_blowups()]
    champion_specs = [RunContractSpec.model_validate(e["spec"]) for e in _load_champions()]

    seen_ids: set[str] = set()
    for reg in TRAINING_LAWS:
        meta = reg.meta
        assert meta.law_id not in seen_ids, f"Duplicate law_id: {meta.law_id}"
        seen_ids.add(meta.law_id)

        # Every law <= 30 LOC
        src_lines, _ = inspect.getsourcelines(reg.fn)
        assert len(src_lines) <= 30, f"{meta.law_id} has {len(src_lines)} LOC > 30"

        # Every owner_path exists on disk
        assert os.path.exists(meta.owner_path), (
            f"{meta.law_id} owner_path missing on disk: {meta.owner_path}"
        )

        # Valid epistemic status
        assert meta.epistemic_status in valid_epistemic

        # Witness coverage: >= 1 failing witness AND >= 1 passing witness
        fail_count = sum(1 for s in blowup_specs if reg.fn(s, meta) is not None)
        pass_count = sum(1 for s in champion_specs if reg.fn(s, meta) is None)
        assert fail_count >= 1, f"{meta.law_id} has 0 failing witnesses!"
        assert pass_count >= 1, f"{meta.law_id} has 0 passing witnesses!"
