#!/usr/bin/env python3
"""Gate-3 JSON output for THM-H7 (coordinator math-swarm-3-stochastic-dynamical): parses the two cost tables of the H7
analysis (scratch/coord-3/wave4/h7/PART_H7.md §1.1 wall-time ratios and §3 per-decision costs) verbatim into JSON.
Run from the repository root:  python benchmarks/h7_lowprec/build_complexity.py"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "scratch", "coord-3", "wave4", "h7", "PART_H7.md")


def tables(md):
    out, cur = [], None
    for ln in md.splitlines() + [""]:
        if ln.startswith("|") and ln.rstrip().endswith("|"):
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            if cur is None:
                cur = dict(header=cells, rows=[])
            elif set("".join(cells)) <= set("-: "):
                continue
            else:
                cur["rows"].append(cells)
        elif cur is not None:
            out.append(cur)
            cur = None
    return out


def main():
    md = open(SRC, encoding="utf-8").read()
    payload = dict(theorem="theorems/THM-H7-shift-equivariant-lowprec.md", impl="impl/h7_shift_equivariant_lowprec.py",
                   source=os.path.relpath(SRC, ROOT),
                   guard="c = 0 -> bit-identical to impl/e9 advantages / impl/e5 ews_baseline; wall-time ratio 0.99-1.07")
    for t in tables(md):
        h = t["header"]
        if h[:2] == ["N", "1024"]:
            payload["wall_time_ratio_vs_impl_e9"] = {r[0]: dict(zip(h[1:], r[1:])) for r in t["rows"]}
        elif h and h[0] == "N" and any("exact" in c for c in h):
            payload["decision_cost_ms"] = [dict(zip(h, r)) for r in t["rows"]]
    path = os.path.join(ROOT, "benchmarks", "h7_lowprec", "complexity.json")
    json.dump(payload, open(path, "w", encoding="utf-8"), indent=1)
    print("wrote", os.path.relpath(path, ROOT), [k for k in payload if k not in ("theorem", "impl", "source", "guard")])


if __name__ == "__main__":
    main()
