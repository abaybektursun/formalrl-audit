#!/usr/bin/env python3
"""Gate-3 JSON output for THM-E14 / THM-F6 (coordinator math-swarm-3-stochastic-dynamical): parses every cost table of
scratch/coord-3/wave5/build/IMPL_NOTES.md whose first column is N or d (verbatim, with the section heading as key).
Run from the repository root:  python benchmarks/e14_f6/build_complexity.py"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "scratch", "coord-3", "wave5", "build", "IMPL_NOTES.md")


def main():
    out, section, cur = {}, "notes", None
    for ln in open(SRC, encoding="utf-8").read().splitlines() + [""]:
        if ln.startswith("#"):
            section = ln.lstrip("# ").strip()
        if ln.startswith("|") and ln.rstrip().endswith("|"):
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            if cur is None:
                cur = dict(header=cells, rows=[])
            elif set("".join(cells)) <= set("-: "):
                continue
            else:
                cur["rows"].append(cells)
        elif cur is not None:
            if cur["header"] and cur["header"][0] in ("N", "d"):
                out.setdefault(section, []).append([dict(zip(cur["header"], r)) for r in cur["rows"]])
            cur = None
    payload = dict(theorems=["theorems/THM-E14-energy-guard-tree-td.md", "theorems/THM-F6-extrapolation-certificate.md"],
                   impl=["impl/e14_energy_guard_tree_td.py", "impl/f6_extrapolation_certificate.py", "impl/f6_exact_kappa.py"],
                   source=os.path.relpath(SRC, ROOT), tables=out)
    path = os.path.join(ROOT, "benchmarks", "e14_f6", "complexity.json")
    json.dump(payload, open(path, "w", encoding="utf-8"), indent=1)
    print("wrote", os.path.relpath(path, ROOT), {k: len(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
