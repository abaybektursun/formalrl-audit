#!/usr/bin/env python3
"""Gate-3 JSON output for THM-E11 / THM-E13 (coordinator math-swarm-3-stochastic-dynamical).

Source of truth: the FLOP/byte and host-time tables in scratch/coord-3/wave4/build/IMPL_NOTES.md (counts from the
impl modules' cost model, timings from bench.py). This script parses those two markdown tables verbatim into JSON.
Run from the repository root:  python benchmarks/e11_e13/build_complexity.py"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "scratch", "coord-3", "wave4", "build", "IMPL_NOTES.md")


def tables(md):
    out, cur = [], None
    for ln in md.splitlines():
        if ln.startswith("|") and ln.endswith("|"):
            cells = [c.strip() for c in ln.strip("|").split("|")]
            if cur is None:
                cur = dict(header=cells, rows=[])
            elif set("".join(cells)) <= set("-: "):
                continue
            else:
                cur["rows"].append(cells)
        elif cur is not None:
            out.append(cur)
            cur = None
    if cur is not None:
        out.append(cur)
    return out


def num(x):
    try:
        return float(x.replace(",", "")) if any(ch in x for ch in ".e") else int(x.replace(",", ""))
    except ValueError:
        return x


def main():
    md = open(SRC, encoding="utf-8").read()
    picked = {}
    for t in tables(md):
        h = t["header"]
        if h and h[0] == "N" and any("flops" in c for c in h):
            picked["flops_bytes"] = [dict(zip(h, map(num, r))) for r in t["rows"]]
        elif h and h[0] == "N" and "tree_td" in h:
            picked["host_time_us"] = [dict(zip(h, map(num, r))) for r in t["rows"]]
    payload = dict(theorems=["theorems/THM-E11-tree-td-switch.md", "theorems/THM-E13-energy-replay-gate.md"],
                   impl=["impl/e11_tree_td_switch.py", "impl/e13_energy_replay_gate.py"],
                   source=os.path.relpath(SRC, ROOT),
                   guard="G < G_MIN_CRED=8 or k=inf -> plain LOO bit for bit; energy_select/budget_gate off -> input unchanged",
                   **picked)
    path = os.path.join(ROOT, "benchmarks", "e11_e13", "complexity.json")
    json.dump(payload, open(path, "w", encoding="utf-8"), indent=1)
    print("wrote", os.path.relpath(path, ROOT), {k: len(v) for k, v in picked.items()})


if __name__ == "__main__":
    main()
