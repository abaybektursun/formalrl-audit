#!/usr/bin/env python3
"""Gate-3 JSON output for THM-E1, E2 and F1 (coordinator math-swarm-3-stochastic-dynamical).

Every number comes from the complexity helpers inside the gate-2 test files, which the tests check against
instrumented implementations. Run from the repository root:  python benchmarks/e1_baselines/build_complexity.py
It writes benchmarks/{e1_baselines,e2_prefix_tree,f1_extrapolation}/complexity.json."""
import importlib.util
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SIZES = (1024, 2048, 4096, 8192, 16384, 32768)


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "verify", name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if hasattr(x, "item"):
        return x.item()
    return x


def _dump(sub, payload):
    path = os.path.join(ROOT, "benchmarks", sub, "complexity.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_jsonable(payload), f, indent=1, sort_keys=False)
    print("wrote", os.path.relpath(path, ROOT))


def main():
    e1 = _load("test_thm_e1_unbiased_baselines_shrinkage_tilt")
    e2 = _load("test_thm_e2_prefix_tree_rb_entropy_field")
    f1 = _load("test_thm_f1_contractivity_extrapolation_halting")
    _dump("e1_baselines", {
        "theorem": "theorems/THM-E1-unbiased-baselines-shrinkage-tilt.md (Part A section 6)",
        "test": "verify/test_thm_e1_unbiased_baselines_shrinkage_tilt.py::test_e1_complexity_model_counts_and_crossover",
        "guard": "direct loop for G <= 3, sum-minus-self monoid (n, sum R, sum L, sum LR) for G >= 4: no regression at N = 1024",
        "table": e1._e1_complexity_table(shards=8),
    })
    _dump("e2_prefix_tree", {
        "theorem": "theorems/THM-E2-prefix-tree-rb-entropy-field.md (Part A section 9, Part B section 9)",
        "tests": ["verify/test_thm_e2_prefix_tree_rb_entropy_field.py::test_e2a_a7_two_pass_tree_algorithms_counts_and_table",
                  "verify/test_thm_e2_prefix_tree_rb_entropy_field.py::test_e2b_complexity_model_and_n1024_guard"],
        "prefix_tree": e2._e2a_complexity_table(),
        "entropy_modulation": {
            "note": "variant P adds the per-step entropy (2K+3 flops); variant S adds one log per step; alpha = 0 short-circuits",
            "rows": [dict(N=N, Lbar=Lbar, K=K, **e2._e2b_complexity(N, Lbar, K))
                     for N in SIZES for (Lbar, K) in ((512, 256), (512, 32768))],
        },
    })
    _dump("f1_extrapolation", {
        "theorem": "theorems/THM-F1-contractivity-extrapolation-halting.md (Part A section 9, Part B section 9)",
        "test": "verify/test_thm_f1_contractivity_extrapolation_halting.py::test_f1a_complexity_table_and_no_regression_guard",
        "guard": "halting gate enabled only if the expected cost under the calibrated stop law is below P * C_forward",
        "dynamics_r_eq_N_over_4": f1._f1a_complexity_table(),
        "supervision_weights": [dict(N=N, loss_flops_per_supervised_depth=3 * N, uniform_P4=12 * N,
                                     three_depth_window=9 * N, first_and_last=6 * N,
                                     closed_form_weight_flops_k5=18, weight_scalars=3) for N in SIZES],
    })


if __name__ == "__main__":
    main()
