"""Machine verification for THM-A12: impl/a12_grouped_segment_scan.py (grouped block-diagonal programs over a 32-row
slot-padded stream, through impl/a8 with explicit bounds and per-segment prefix-sum restarts) against the independent
per-row binary64 oracle, complex-step, bitwise packed == per-row in the (1,8,7) engines, segment isolation inside a
program, and the MAC / program / carried-boundary model with its guard at production shapes.
Run:  OMP_NUM_THREADS=1 python -m pytest verify/test_thm_a12_grouped_segment_scan.py -q
"""
import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "impl"))
sys.path.insert(0, str(ROOT / "verify"))
import a12_grouped_segment_scan as A12  # noqa: E402
from float_formats import rn_1_8_7  # noqa: E402
from i2_varlen_compaction import offsets  # noqa: E402
from test_thm_a11_segment_aware_scan import lengths_for, per_row_oracle, problem, rows  # noqa: E402

BENCH = ROOT / "benchmarks" / "a12_grouped_scan"
LENGTH_SETS = {"tiny": [1, 15, 16, 17, 31, 32, 33, 0, 2, 5], "edges": [96, 32, 128, 129, 1, 64, 0, 63],
               "mixed": [300, 7, 40, 1, 150, 12], "one": [200]}


def test_layout_properties():
    for L in list(LENGTH_SETS.values()) + [[16] * 40, [0, 0, 3]]:
        lay = A12.layout(L, 128)
        b = lay["bounds"]
        assert b[0][0] == 0 and b[-1][1] == lay["Tp"] and all(x[1] == y[0] for x, y in zip(b, b[1:]))
        assert all(e - s <= 128 for s, e in b)
        for (s, e), pcs in zip(b, lay["pieces"]):
            assert pcs[0][0] == s and pcs[-1][1] == e and all(a % 32 == 0 for a, _ in pcs)
            assert len({int(lay["seg"][a]) for a, _ in pcs}) == len(pcs)            # whole pieces of distinct segments
        assert np.array_equal(lay["src"][lay["src"] >= 0], np.arange(sum(L)))       # real tokens in order
        tab = A12.program_table(lay)
        assert all(len(p) <= 128 // 32 for _, p in tab) and sum(r for _, p in tab for _, r in p) == sum(L)


@pytest.mark.parametrize("name", list(LENGTH_SETS))
@pytest.mark.parametrize("C,slot", [(128, 32), (64, 32), (128, 16)])
def test_grouped_scan_equals_per_row_oracle(name, C, slot):
    L = LENGTH_SETS[name]
    pr = problem(sum(L), seed=sum(L) + C + slot)
    y, ctx = A12.scan_forward(pr["x"], pr["dt"], pr["A_log"], pr["B"], pr["C"], offsets(L), pr["dt_bias"], pr["D"],
                              0.02, 4.0, C=C, slot=slot)
    ref = per_row_oracle(pr, L)
    assert np.max(np.abs(y - ref)) < 1e-11 * max(1, np.max(np.abs(ref)))
    rng = np.random.default_rng(1)
    ybar = rng.normal(0, 1, y.shape)
    g = A12.scan_backward(ybar, ctx)
    for k in ("x", "dt", "A_log", "B", "C", "dt_bias", "D"):
        V = rng.normal(0, 1, np.shape(pr[k]))
        prc = dict(pr)
        prc[k] = pr[k] + 1e-30j * V
        refd = float(np.imag(np.sum(per_row_oracle(prc, L) * ybar)) / 1e-30)
        assert abs(float(np.sum(g[k] * V)) - refd) <= 1e-10 * max(1, abs(refd)), (k, name)


@pytest.mark.parametrize("eng", ["bf16x1", "bf16x2"])
@pytest.mark.parametrize("name", ["tiny", "edges", "mixed"])
def test_grouped_packed_is_bitwise_per_row(eng, name):
    """Each piece starts at a 32-row slot boundary and the prefix sums restart at each segment start: y and every
    per-token cotangent of the pack equal those of the per-row runs (same rule) bit for bit."""
    L = LENGTH_SETS[name]
    pr = problem(sum(L), seed=3, rep=True)
    y, ctx = A12.scan_forward(pr["x"], pr["dt"], pr["A_log"], pr["B"], pr["C"], offsets(L), pr["dt_bias"], pr["D"],
                              0.02, 4.0, eng=eng)
    assert any(len(p) > 1 for p in ctx["layout"]["pieces"])                        # several segments share a program
    ybar = rn_1_8_7(np.random.default_rng(2).normal(0, 1, y.shape)).astype(np.float64)
    g = A12.scan_backward(ybar, ctx)
    for r in rows(L):
        sub = {k: (v[r] if k in ("x", "dt", "B", "C") else v) for k, v in pr.items()}
        y1, c1 = A12.scan_forward(sub["x"], sub["dt"], sub["A_log"], sub["B"], sub["C"], offsets([r.stop - r.start]),
                                  sub["dt_bias"], sub["D"], 0.02, 4.0, eng=eng)
        g1 = A12.scan_backward(ybar[r], c1)
        assert np.array_equal(y[r], y1)
        for k in ("x", "dt", "B", "C"):
            assert np.array_equal(g[k][r], g1[k]), (k, name, eng)


@pytest.mark.parametrize("eng", ["fp64", "bf16x1"])
def test_segments_isolated_inside_a_program(eng):
    """NaN / Inf in one piece of a program do not reach the other pieces of the same program (masked entries are
    exact zeros, resets are selects): the clean pieces equal their per-row runs bit for bit."""
    L = [20, 30, 10, 20]                                                           # one program of 4 x 32 rows
    pr = problem(sum(L), seed=9, rep=True)
    pr["x"] = pr["x"].copy(); pr["x"][3, 0, 0] = np.nan; pr["x"][25, 1, 1] = np.inf
    ybar = rn_1_8_7(np.random.default_rng(2).normal(0, 1, (sum(L),) + pr["x"].shape[1:])).astype(np.float64)
    with np.errstate(all="ignore"):
        y, ctx = A12.scan_forward(pr["x"], pr["dt"], pr["A_log"], pr["B"], pr["C"], offsets(L), pr["dt_bias"],
                                  pr["D"], 0.02, 4.0, eng=eng)
        g = A12.scan_backward(ybar, ctx)
    assert len(ctx["layout"]["bounds"]) == 1
    for r in rows(L)[2:]:
        sub = {k: (v[r] if k in ("x", "dt", "B", "C") else v) for k, v in pr.items()}
        y1, c1 = A12.scan_forward(sub["x"], sub["dt"], sub["A_log"], sub["B"], sub["C"], offsets([r.stop - r.start]),
                                  sub["dt_bias"], sub["D"], 0.02, 4.0, eng=eng)
        g1 = A12.scan_backward(ybar[r], c1)
        assert np.all(np.isfinite(y[r])) and np.array_equal(y[r], y1)
        for k in ("x", "dt", "B", "C"):
            assert np.all(np.isfinite(g[k][r])) and np.array_equal(g[k][r], g1[k]), k


def test_cost_table_and_guard():
    """Production packs (N = 1024..32768), one MAC model for all schedules (state terms only where a state is carried,
    pad-only sub-tiles skipped): short unaligned segments -> grouped, >= 1.15x fewer programs than impl/a11 (2.4-4x), the
    same MACs as impl/a11 (< 0.3x absolute) and no carried state; long, dense and chunk-aligned packs -> absolute."""
    rng = np.random.default_rng(0)
    out = []
    for T in (1024, 2048, 4096, 8192, 16384, 32768):
        tiny = rng.integers(1, 32, T)
        tiny = list(tiny[np.cumsum(tiny) <= T]); tiny += [T - sum(tiny)] if T > sum(tiny) else []
        for dist, L in (("dense", [T]), ("all16", [16] * (T // 16)), ("tiny_1_31", tiny),
                        ("rl_short", lengths_for("rl_short", T, rng)), ("sft", lengths_for("sft", T, rng)),
                        ("long4", [T // 4] * 4)):
            c = A12.plan(L)
            c["dist"] = dist
            out.append(c)
            if dist in ("dense", "long4"):
                assert c["schedule"] == "absolute" and c["extra_programs"] == 0
            if dist == "all16":                         # chunk-aligned: absolute carries nothing, grouping doubles programs
                assert c["schedule"] == "absolute" and c["carried_abs"] == 0
                c = A12.plan(L, invariant=True)
                assert c["schedule"] == "grouped" and c["segment_programs"] >= 4 * c["grouped_programs"]
            if dist in ("tiny_1_31", "rl_short"):
                assert c["schedule"] == "grouped" and c["carried_grouped"] == 0
                assert c["segment_programs"] >= 1.15 * c["grouped_programs"] and c["grouped_programs"] <= 4 * c["absolute_programs"]
                assert c["grouped_macs"] < 0.3 * c["absolute_macs"]
            assert c["grouped_macs"] == pytest.approx(c["segment_macs"], rel=1e-12)   # same diagonal blocks as a11
        La = [100, 28] * (T // 128)                          # segments end on chunk edges: grouping saves MACs but
        a = A12.plan(La)                                     # doubles the programs and saves no carried boundary
        assert a["grouped_macs"] < 0.95 * a["absolute_macs"] and a["grouped_programs"] == 2 * a["absolute_programs"]
        assert a["carried_abs"] == a["carried_grouped"] == 0
        assert a["schedule"] == "absolute" and A12.plan(La, invariant=True)["schedule"] == "grouped"
    BENCH.mkdir(parents=True, exist_ok=True)
    (BENCH / "thm_a12_cost.json").write_text(json.dumps(out, indent=1, default=float))
    with pytest.raises(ValueError):
        A12.scan_forward(np.zeros((0, 2, 2)), np.zeros((0, 2)), np.zeros(2), np.zeros((0, 1, 2)), np.zeros((0, 1, 2)),
                         np.array([0, 0]))
    assert A12.plan([0, 0])["schedule"] == "empty"


@pytest.mark.parametrize("poison", ["C", "ybar"])
def test_later_segment_poison_does_not_reach_earlier_programs(poison):
    """A NaN in C or in ybar of a LATER segment must not reach the cotangents of earlier segments, inside the same program
    or in earlier programs (K4 contracts only the carried-in prefix rows; K5 passes costates by select)."""
    L = [20, 9, 30, 17, 50, 3, 200, 12]                                         # segment 6: two chunks, NaN in the 2nd
    pr = problem(sum(L), seed=4, rep=True)
    ybar = rn_1_8_7(np.random.default_rng(2).normal(0, 1, (sum(L),) + pr["x"].shape[1:])).astype(np.float64)
    r6 = rows(L)[6]
    if poison == "C":
        pr["C"] = pr["C"].copy(); pr["C"][r6.start + 150] = np.nan
    else:
        ybar[r6.start + 150] = np.nan
    with np.errstate(all="ignore"):
        y, ctx = A12.scan_forward(pr["x"], pr["dt"], pr["A_log"], pr["B"], pr["C"], offsets(L), pr["dt_bias"],
                                  pr["D"], 0.02, 4.0, eng="bf16x1")
        g = A12.scan_backward(ybar, ctx)
    assert len(ctx["layout"]["bounds"]) >= 3
    for r in rows(L)[:6]:
        sub = {k: (v[r] if k in ("x", "dt", "B", "C") else v) for k, v in pr.items()}
        y1, c1 = A12.scan_forward(sub["x"], sub["dt"], sub["A_log"], sub["B"], sub["C"], offsets([r.stop - r.start]),
                                  sub["dt_bias"], sub["D"], 0.02, 4.0, eng="bf16x1")
        g1 = A12.scan_backward(ybar[r], c1)
        for k in ("x", "dt", "B", "C"):
            assert np.all(np.isfinite(g[k][r])) and np.array_equal(g[k][r], g1[k]), (k, r)
