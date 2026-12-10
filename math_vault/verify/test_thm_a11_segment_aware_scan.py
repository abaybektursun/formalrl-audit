"""Machine verification for THM-A11: tests impl/a11_segment_aware_scan.py (through impl/a8_tiled_semisep_scan.py with
arbitrary chunk bounds) against an independent per-row binary64 oracle (the recurrence), complex-step derivatives, bitwise
packed == per-row in the (1,8,7) engines, and the MAC / program-count model with its guard.
Run:  OMP_NUM_THREADS=1 python -m pytest verify/test_thm_a11_segment_aware_scan.py -q
"""
import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "impl"))
sys.path.insert(0, str(ROOT / "verify"))
import a11_segment_aware_scan as A11  # noqa: E402
from float_formats import rn_1_8_7  # noqa: E402
from i2_varlen_compaction import offsets  # noqa: E402
from test_thm_a8_tiled_semisep_scan import oracle as scan_oracle  # noqa: E402

BENCH = ROOT / "benchmarks" / "a11_segment_scan"
LENGTH_SETS = {"short": [3, 1, 9, 0, 17, 5, 2, 30, 1, 8], "chunk_edges": [127, 128, 129, 1, 255, 0, 64],
               "mixed": [300, 7, 40, 1, 150], "one": [200]}


def problem(T, H=4, G=2, P=3, N=4, seed=0, rep=False):
    rng = np.random.default_rng(seed)
    pr = dict(x=rng.normal(0, 1, (T, H, P)), dt=rng.normal(-0.5, 1.2, (T, H)), A_log=rng.uniform(-1, 1, H),
              B=rng.normal(0, 0.5, (T, G, N)), C=rng.normal(0, 0.5, (T, G, N)), dt_bias=rng.normal(0, 0.3, H),
              D=rng.normal(0, 1, H))
    if rep:
        for k in ("x", "B", "C"):
            pr[k] = rn_1_8_7(pr[k]).astype(np.float64)
    return pr


def rows(L):
    cu = offsets(L)
    return [slice(int(cu[b]), int(cu[b + 1])) for b in range(len(L)) if cu[b + 1] > cu[b]]


def per_row_oracle(pr, L, keys=("x", "dt", "B", "C")):
    out = []
    H, P, N = pr["x"].shape[1], pr["x"].shape[2], pr["B"].shape[2]
    for r in rows(L):
        n = r.stop - r.start
        y, _ = scan_oracle(pr["x"][r], pr["dt"][r], pr["A_log"], pr["B"][r], pr["C"][r], np.zeros(n, int),
                           pr["dt_bias"], pr["D"], np.zeros((H, N, P)), 0.02, 4.0)
        out.append(y)
    return np.concatenate(out)


def test_segment_bounds_properties():
    for L in list(LENGTH_SETS.values()) + [[0, 0, 5], [128] * 3]:
        cu = offsets(L)
        b = A11.segment_bounds(cu, 128)
        assert b[0][0] == 0 and b[-1][1] == cu[-1] and all(x[1] == y[0] for x, y in zip(b, b[1:]))
        starts = set(cu[:-1][np.diff(cu) > 0].tolist())
        assert starts <= {s for s, _ in b}                                    # every segment start opens a chunk
        seg = np.repeat(np.arange(len(L)), L)
        assert all(len(set(seg[s:e].tolist())) == 1 and e - s <= 128 for s, e in b)   # no chunk spans two segments


@pytest.mark.parametrize("name", list(LENGTH_SETS))
@pytest.mark.parametrize("C", [128, 16])
def test_segment_aligned_scan_equals_per_row_oracle(name, C):
    L = LENGTH_SETS[name]
    T = sum(L)
    pr = problem(T, seed=T + C)
    cu = offsets(L)
    y, ctx = A11.scan_forward(pr["x"], pr["dt"], pr["A_log"], pr["B"], pr["C"], cu, pr["dt_bias"], pr["D"], 0.02, 4.0,
                              C=C, schedule="segment")
    ref = per_row_oracle(pr, L)
    assert np.max(np.abs(y - ref)) < 1e-11 * max(1, np.max(np.abs(ref)))
    rng = np.random.default_rng(1)
    ybar = rng.normal(0, 1, y.shape)
    g = A11.scan_backward(ybar, ctx)
    for k in ("x", "dt", "A_log", "B", "C", "dt_bias", "D"):
        V = rng.normal(0, 1, np.shape(pr[k]))
        prc = dict(pr)
        prc[k] = pr[k] + 1e-30j * V
        refd = float(np.imag(np.sum(per_row_oracle(prc, L) * ybar)) / 1e-30)
        assert abs(float(np.sum(g[k] * V)) - refd) <= 1e-10 * max(1, abs(refd)), (k, name)


@pytest.mark.parametrize("eng", ["bf16x1", "bf16x2"])
@pytest.mark.parametrize("name", ["short", "chunk_edges", "mixed"])
def test_segment_aligned_packed_is_bitwise_per_row(eng, name):
    """Same chunk shapes and operations per segment as a per-row run with the same chunking rule: y and every
    per-token cotangent (x, dt, B, C) are bitwise equal in the low-mantissa engines."""
    L = LENGTH_SETS[name]
    T = sum(L)
    pr = problem(T, seed=3, rep=True)
    cu = offsets(L)
    y, ctx = A11.scan_forward(pr["x"], pr["dt"], pr["A_log"], pr["B"], pr["C"], cu, pr["dt_bias"], pr["D"], 0.02, 4.0,
                              eng=eng, schedule="segment")
    ybar = rn_1_8_7(np.random.default_rng(2).normal(0, 1, y.shape)).astype(np.float64)
    g = A11.scan_backward(ybar, ctx)
    for r in rows(L):
        sub = {k: (v[r] if k in ("x", "dt", "B", "C") else v) for k, v in pr.items()}
        y1, c1 = A11.scan_forward(sub["x"], sub["dt"], sub["A_log"], sub["B"], sub["C"], offsets([r.stop - r.start]),
                                  sub["dt_bias"], sub["D"], 0.02, 4.0, eng=eng, schedule="segment")
        g1 = A11.scan_backward(ybar[r], c1)
        assert np.array_equal(y[r], y1)
        for k in ("x", "dt", "B", "C"):
            assert np.array_equal(g[k][r], g1[k]), (k, name, eng)


def test_absolute_and_segment_schedules_agree():
    """Both schedules are exact; in the engine they differ only at the engine's own error level."""
    L = LENGTH_SETS["mixed"]
    T = sum(L)
    pr = problem(T, seed=9, rep=True)
    cu = offsets(L)
    ys = {s: A11.scan_forward(pr["x"], pr["dt"], pr["A_log"], pr["B"], pr["C"], cu, pr["dt_bias"], pr["D"], 0.02, 4.0,
                              eng=e, schedule=s)[0] for s in ("segment", "absolute") for e in ["fp64"]}
    assert np.max(np.abs(ys["segment"] - ys["absolute"])) < 1e-11 * np.max(np.abs(ys["absolute"]))


def lengths_for(dist, T, rng):
    if dist == "dense":
        return [T]
    if dist == "rl_short":
        L = rng.integers(8, 65, 4 * T // 36)
    elif dist == "sft":
        L = np.clip(np.round(np.exp(rng.normal(np.log(300), 1.0, 4 * T // 300))), 1, 4096).astype(int)
    else:
        L = rng.integers(1, 1025, 2 * T // 512)
    L = L[np.cumsum(L) <= T]
    return list(L) + ([T - int(np.sum(L))] if T > np.sum(L) else [])


def test_cost_table_and_guard():
    rng = np.random.default_rng(0)
    rows_ = []
    for T in (1024, 2048, 4096, 8192, 16384, 32768):
        for dist in ("dense", "rl_short", "sft", "uniform"):
            c = A11.plan(lengths_for(dist, T, rng))
            c["dist"] = dist
            rows_.append(c)
    BENCH.mkdir(parents=True, exist_ok=True)
    (BENCH / "thm_a11_cost.json").write_text(json.dumps(rows_, indent=1))
    for r in rows_:
        if r["dist"] == "dense":
            assert r["schedule"] == "absolute" and r["ratio"] == 1.0              # zero regression
        assert r["ratio"] <= 1.0 + 1e-12 or r["schedule"] == "absolute"
        if r["dist"] == "rl_short":                                         # > 1.15x fewer MACs, but 3.6x the chunks:
            assert r["ratio"] < 1 / 1.15 and r["chunk_ratio"] > 3              # per-chunk cost dominates -> absolute
            assert r["schedule"] == "absolute"
        assert r["needed_states"] < r["T"] / 128 + 1e-9                         # state-elision bound (< T / C)
    m = A11.plan([64] * 1024)                                                  # Megatron #8852 shape: 1.5x time measured
    assert m["schedule"] == "absolute" and m["chunk_ratio"] == 2.0 and m["needed_states"] == 0
    assert A11.plan([64] * 1024, invariant=True)["schedule"] == "segment"      # bitwise invariance on request
    assert A11.plan([1000, 1000, 48])["schedule"] == "absolute"


def test_cost_charges_mma_row_granularity():
    """Chunks shorter than the MMA row granularity g are charged as g rows in the C x C tile work: 40 segments of 3 tokens
    cost exactly 40 chunks of 16 rows there (only the per-token C N P terms use the true length)."""
    H, P, G, N, g = 64, 64, 8, 128, 16
    c3 = A11.cost([3] * 40, H=H, P=P, G=G, N=N, g=g)
    tile = 2 * G * g * g * N + H * (3 * g * g * P + 2 * g * g * N)          # fwd + bwd C x C terms at 16 rows
    per_tok = H * 6 * N * P                                                  # fwd 2 + bwd 4 C N P terms per token
    assert c3["segment_macs"] == pytest.approx(40 * tile + 120 * per_tok, rel=1e-12)
    assert A11.cost([3] * 40, g=1)["segment_macs"] < c3["segment_macs"]


@pytest.mark.parametrize("eng", ["fp64", "bf16x1", "bf16x2"])
def test_segments_isolated_for_nonfinite_data_and_only_needed_states_kept(eng):
    """A NaN / Inf / binary32-overflowing segment must not leak into later segments of the pack (the reset is a select
    and a segment-opening chunk stores and reads no carry-in): later segments equal their per-row runs bit for bit, in
    the forward and every per-token cotangent. Retained boundary states = continuation chunks only (< T / C)."""
    L = [20, 30, 45, 40]                                                     # clean segment 3: 3 chunks
    T, cu = sum(L), offsets(L)
    pr = problem(T, seed=99, rep=True)
    pr["x"] = pr["x"].copy(); pr["B"] = pr["B"].copy()
    pr["x"][3, 0, 0] = np.nan
    pr["x"][25, 1, 2] = np.inf                                               # segments 0 and 1 poisoned
    pr["B"][60:63] = 3e38                                                    # segment 2: binary32 state overflow
    ybar = rn_1_8_7(np.random.default_rng(2).normal(0, 1, (T,) + pr["x"].shape[1:])).astype(np.float64)
    with np.errstate(all="ignore"):
        y, ctx = A11.scan_forward(pr["x"], pr["dt"], pr["A_log"], pr["B"], pr["C"], cu, pr["dt_bias"], pr["D"], 0.02,
                                  4.0, eng=eng, C=16, schedule="segment")
        g = A11.scan_backward(ybar, ctx)
    assert sorted(ctx["Hb"]) == [q for q, (s, e) in enumerate(ctx["bounds"]) if s not in cu[:-1]]
    assert len(ctx["Hb"]) == A11.cost(L, C=16)["needed_states"] < T / 16
    r = rows(L)[3]                                                           # clean last segment
    sub = {k: (v[r] if k in ("x", "dt", "B", "C") else v) for k, v in pr.items()}
    y1, c1 = A11.scan_forward(sub["x"], sub["dt"], sub["A_log"], sub["B"], sub["C"], offsets([L[3]]), sub["dt_bias"],
                              sub["D"], 0.02, 4.0, eng=eng, C=16, schedule="segment")
    g1 = A11.scan_backward(ybar[r], c1)
    assert np.all(np.isfinite(y[r])) and np.array_equal(y[r], y1)
    for k in ("x", "dt", "B", "C"):
        assert np.all(np.isfinite(g[k][r])) and np.array_equal(g[k][r], g1[k]), k
    with pytest.raises(ValueError):
        A11.scan_forward(pr["x"][:0], pr["dt"][:0], pr["A_log"], pr["B"][:0], pr["C"][:0], np.array([0, 0, 0]))
    assert A11.plan([0, 0])["schedule"] == "empty"
