"""H9: host-sync-free halting compaction -- bitwise compacted == in-place, binary64 oracle, stable order / scatter,
edge cases, row-determinism counterexamples, cost model == executed tile counts, guard."""
import os
import sys

import numpy as np
import pytest
from hypothesis import given, settings, strategies as stg

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "impl"))
import h3_stochastic_soft_snell as h3  # noqa: E402
import h9_halting_compaction as h9  # noqa: E402
from float_formats import rn_1_8_7  # noqa: E402

BN, BK = 32, 16


def problem(N, H=48, F=72, P=6, seed=0, bias=(-2.0, 1.0), coin=7, nblk=2):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((N, H))
    blocks = [(rng.standard_normal((H, F)) / np.sqrt(H), 0.1 * rng.standard_normal(F),
               0.5 * rng.standard_normal((F, H)) / np.sqrt(F), 0.1 * rng.standard_normal(H)) for _ in range(nblk)]
    return x, blocks, (rng.standard_normal(H) / np.sqrt(H), np.linspace(*bias, P), coin)


def run(x, blocks, gate, P, bm, compact, mode="f187", scan="lookback", **kw):
    return h9.run_adaptive_depth(x, blocks, gate, P, bm, compact, mode, scan, bn=BN, bk=BK, **kw)


def bits_equal(a, b):
    return a.dtype == b.dtype and np.array_equal(a.view(np.uint8), b.view(np.uint8))


def oracle64(x, blocks, gate, P):
    """Naive binary64: whole batch, np.matmul, a halted row's output frozen.  Returns out, depth, gate margin."""
    w, b, seed = gate
    y, out, depth, act, margin = x.copy(), x.copy(), np.full(len(x), P), np.ones(len(x), bool), np.inf
    for l in range(1, P + 1):
        W1, b1, W2, b2 = blocks[(l - 1) % len(blocks)]
        y = y + np.tanh(y @ W1 + b1) @ W2 + b2
        out[act] = y[act]
        if l < P:
            z = y @ w + b[l - 1]
            u = 0.5 if seed is None else h9._uniform(np.arange(len(x)), l, seed)
            s = 1 / (1 + np.exp(-z))
            if act.any():
                margin = min(margin, np.min(np.abs((z if seed is None else s - u)[act])))
            hlt = act & ((z > 0) if seed is None else (u < s))
            depth[hlt], act = l, act & ~hlt
    return out, depth, margin


@pytest.mark.parametrize("mode", ["f187", "f32"])
@pytest.mark.parametrize("scan", ["lookback", "two_level"])
@pytest.mark.parametrize("coin", [None, 11])
def test_bitwise_compacted_equals_inplace(mode, scan, coin):
    x, blocks, gate = problem(301, coin=coin, seed=1)
    a, b = run(x, blocks, gate, 6, 32, True, mode, scan), run(x, blocks, gate, 6, 32, False, mode, scan)
    assert bits_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert len(np.unique(a[1])) >= 4                           # rows halt at many depths
    assert a[2]["tiles"][1:].sum() < b[2]["tiles"][1:].sum()   # compaction ran fewer tiles


@pytest.mark.parametrize("coin", [None, 3])
def test_fp64_matches_binary64_oracle(coin):
    x, blocks, gate = problem(257, coin=coin, seed=2)
    ref, dref, margin = oracle64(x, blocks, gate, 6)
    assert margin > 1e-8                                       # no halting decision within rounding of a tie
    for compact in (True, False):
        out, d, _ = run(x, blocks, gate, 6, 32, compact, "f64")
        assert np.array_equal(d, dref) and np.max(np.abs(out - ref)) < 1e-11


def test_stable_order_and_final_scatter():
    x, blocks, gate = problem(203, seed=3)
    out, d, s = run(x, blocks, gate, 6, 16, True)
    for l, ids in enumerate(s["ids"], 1):                      # compacted buffer after depth l
        assert np.array_equal(ids, np.flatnonzero(d > l))      # survivors, strictly increasing (stable)
        assert s["moved"][l] == len(ids)
    gp = (gate[0], gate[1], None)                              # coin keyed by row id: use a deterministic gate
    a, da, _ = run(x, blocks, gp, 6, 16, True)
    for r in (0, 77, 202):                                     # row alone in a batch of 1: same bits
        o1, d1, _ = run(x[r:r + 1], blocks, gp, 6, 16, True)
        assert d1[0] == da[r] and bits_equal(o1[0], a[r])
    perm = np.random.default_rng(0).permutation(len(x))        # permuting inputs permutes outputs bitwise
    b, db, _ = run(x[perm], blocks, gp, 6, 16, True)
    assert bits_equal(a[perm], b) and np.array_equal(da[perm], db)


@pytest.mark.parametrize("N,bm,bias,case", [(100, 16, (60.0, 60.0), "all_halt_d1"), (100, 16, (-60.0, -60.0), "none"),
                                            (37, 16, (-2.0, 1.0), "ragged"), (1, 16, (-2.0, 1.0), "N1"),
                                            (1, 1, (-0.5, 0.5), "bm1")])
def test_edge_cases(N, bm, bias, case):
    x, blocks, gate = problem(N, bias=bias, coin=None, seed=4)
    P, T = 6, -(-N // bm)
    a, b = run(x, blocks, gate, P, bm, True), run(x, blocks, gate, P, bm, False)
    assert bits_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    if case == "all_halt_d1":
        assert (a[1] == 1).all() and a[2]["tiles"][2:].sum() == 0 and b[2]["tiles"][2:].sum() == 0
        one = run(x, blocks, gate, 1, bm, True)[0]             # = one block applied
        assert bits_equal(a[0], one)
    if case == "none":
        assert (a[1] == P).all() and (a[2]["tiles"][1:] == T).all()
    ref, dref, _ = oracle64(x, blocks, gate, P)
    assert np.array_equal(run(x, blocks, gate, P, bm, True, "f64")[1], dref)


def test_padding_poison_does_not_leak(monkeypatch):
    x, blocks, gate = problem(150, seed=5)
    a = run(x, blocks, gate, 6, 32, True, "f32")
    monkeypatch.setattr(h9, "PAD", np.nan)
    b = run(x, blocks, gate, 6, 32, True, "f32")
    assert bits_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and np.isfinite(b[0]).all()


def tile_amax(xt, valid, blk, gw, mode, bn, bk, **kw):
    """NOT row-deterministic: per-tile dynamic activation scale (fp8/microscaling-style amax over the tile rows)."""
    s = np.float32(np.max(np.abs(np.where(valid[:, None], xt, 0))) / 3 + 1e-30)
    return h9.residual_tile((rn_1_8_7(xt / s) * s).astype(xt.dtype), valid, blk, gw, mode, bn, bk)


def tile_splitk(xt, valid, blk, gw, mode, bn, bk, launch_rows=None, key="occupancy", **kw):
    """NOT row-deterministic: split-K = 2 chosen from the tile occupancy ("occupancy") or, as cuBLAS-style small-M
    heuristics do, from the launch's row count M ("batch": split iff M <= 256; batch invariance fails, cf. DREX)."""
    st = h9._fmt(mode)[1]
    whole = valid.all() if key == "occupancy" else launch_rows > 256

    def g(a, w):
        if whole:
            return h9.gemm_tile(a, w, bn, bk)
        k2 = a.shape[1] // 2
        return h9.gemm_tile(a[:, :k2], w[:k2], bn, bk) + h9.gemm_tile(a[:, k2:], w[k2:], bn, bk)
    W1, b1, W2, b2 = blk
    y = st(xt + (g(st(np.tanh(g(xt, W1) + b1)), W2) + b2))
    return y, h9.gemm_tile(y, gw[:, None], bn, bk)[:, 0]


def tile_splitk_batch(*a, **kw):
    return tile_splitk(*a, **kw, key="batch")


@pytest.mark.parametrize("tile_fn,mode", [(tile_amax, "f32"), (tile_amax, "f187"), (tile_splitk, "f32"),
                                          (tile_splitk_batch, "f32")])
def test_row_determinism_is_necessary(tile_fn, mode):
    """(1,8,7) storage hides most split-K binary32 discrepancies (flip prob ~ |delta| / ulp_8), so the
    split-K hazard is exhibited in binary32; it is still present in (1,8,7), only rarer."""
    x, blocks, gate = problem(301, seed=6, coin=None)
    a = run(x, blocks, gate, 6, 32, True, mode, tile_fn=tile_fn)
    b = run(x, blocks, gate, 6, 32, False, mode, tile_fn=tile_fn)
    diff = np.any(a[0].view(np.uint32) != b[0].view(np.uint32), 1)
    assert diff.any() and (np.minimum(a[1], b[1])[diff] >= 2).all()   # depth 1 layouts coincide: no diff there


@settings(max_examples=12, deadline=None)
@given(N=stg.integers(1, 90), bm=stg.sampled_from([1, 4, 8, 16, 32]), P=stg.integers(1, 5),
       seed=stg.integers(0, 10 ** 6), scan=stg.sampled_from(["lookback", "two_level"]),
       mode=stg.sampled_from(["f187", "f32"]))
def test_hypothesis_bitwise(N, bm, P, seed, scan, mode):
    x, blocks, gate = problem(N, H=20, F=24, P=P, seed=seed, coin=seed, nblk=3)
    a, b = run(x, blocks, gate, P, bm, True, mode, scan), run(x, blocks, gate, P, bm, False, mode, scan)
    assert bits_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert all(np.all(np.diff(i) > 0) for i in a[2]["ids"])


def test_cost_model_matches_executed_tiles():
    x, blocks, gate = problem(333, seed=7)
    a, b = run(x, blocks, gate, 6, 32, True), run(x, blocks, gate, 6, 32, False)
    m = h9.compaction_cost_model(333, 48, 6, depths=a[1], BLOCK_M=32)
    assert np.array_equal(m["tiles_compact"], a[2]["tiles"][1:])
    assert np.array_equal(m["tiles_inplace"], b[2]["tiles"][1:])
    assert np.all((m["pad_rows"] >= 0) & (m["pad_rows"] < 32))
    assert np.array_equal(m["n"][1:], a[2]["moved"][1:6])


def snell_law(P, n=2048):
    rng = np.random.default_rng(0)
    g, A, f = rng.uniform(0.5, 0.9, (n, 1)), rng.uniform(1, 3, (n, 1)), rng.uniform(0.3, 1.0, (n, 1))
    ell = f + A * g ** (np.arange(1, P + 1) * 8.0 / P)
    return h3.soft_snell(ell, 0.05, 1 - np.exp(-0.4))[1].mean(0)


def test_guard_targets():
    for H in (2048, 2880, 4096, 6656):
        for N in (1024, 32768):
            p48 = h9.plan(N, H, 48, q=snell_law(48))
            assert p48["compact"] and p48["speedup"] > 1.25 and p48["compaction_pays"]
            p8 = h9.plan(N, H, 8, q=snell_law(8))
            assert p8["speedup"] >= 1.0
    assert h9.plan(1024, 2048, 8, q=snell_law(8))["choice"] == "fixed"   # guard turns it off at P=8, N=1024
    late = np.r_[np.full(47, 0.02 / 47), 0.98]
    assert h9.plan(4096, 4096, 48, q=late)["choice"] == "fixed"
    m = h9.compaction_cost_model(4096, 4096, 48, q=snell_law(48))
    assert np.isclose(m["t_inplace"] - m["t_compact_lookback"], m["work_saved"] - m["compaction_overhead"])
    assert h9.sram_bytes() <= 192 * 1024


def test_weight_bound_regime_guard_off():
    """Decode-like launches (N <= 256 < F/BW ~ 295 rows): every active launch reads all weights, compaction saves ~0
    (DREX: <= 7% measured in weight-bound decode); the guard never picks compaction and never regresses."""
    for P in (8, 48):
        for N in (16, 64, 256):
            for H in (2048, 6656):
                p = h9.plan(N, H, P, q=snell_law(P))
                m = p["model"]
                assert not p["compact"] and not p["compaction_pays"] and p["speedup"] >= 1.0
                assert m["weight_bound_depths"] == np.sum(m["tiles_compact"] > 0)
                assert m["work_saved"] < 0.01 * m["t_fixed"]


def tile_sr(xt, valid, blk, gw, mode, bn, bk, row_ids=None, slots=None, depth=0, key="row", **kw):
    """(1,8,7) state with stochastic rounding, noise from a counter-based hash of (seed, key, depth, column).
    key="row": original row id (row-deterministic).  key="slot": buffer position (KILL-H9-1/3: positional noise)."""
    k = (row_ids if key == "row" else slots).astype(np.int64)

    def sr(v, salt):
        cnt = (k[:, None] * 8192 + np.arange(v.shape[1])[None]) * 2 + salt
        noise = (h9._uniform(cnt.ravel(), depth, 99) * 65536).astype(np.uint32).reshape(v.shape)
        return ((np.asarray(v, np.float32).view(np.uint32) + noise) & np.uint32(0xFFFF0000)).view(np.float32)
    W1, b1, W2, b2 = blk
    h = sr(np.tanh(h9.gemm_tile(xt, W1, bn, bk) + b1), 0)
    y = sr(xt + (h9.gemm_tile(h, W2, bn, bk) + b2), 1)
    return y, h9.gemm_tile(y, gw[:, None], bn, bk)[:, 0]


def tile_sr_slot(*a, **kw):
    return tile_sr(*a, **kw, key="slot")


def test_stochastic_rounding_keyed_by_row_id_is_bitwise_positional_is_not():
    x, blocks, gate = problem(301, seed=8, coin=None)
    for scan in ("lookback", "two_level"):
        a = run(x, blocks, gate, 6, 32, True, "f187", scan, tile_fn=tile_sr)
        b = run(x, blocks, gate, 6, 32, False, "f187", scan, tile_fn=tile_sr)
        assert bits_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    a = run(x, blocks, gate, 6, 32, True, "f187", tile_fn=tile_sr_slot)
    b = run(x, blocks, gate, 6, 32, False, "f187", tile_fn=tile_sr_slot)
    diff = np.any(a[0].view(np.uint32) != b[0].view(np.uint32), 1)
    assert diff.mean() > 0.2 and (np.minimum(a[1], b[1])[diff] >= 2).all()


def test_guard_never_slower_than_inplace_or_fixed_hunter_grid():
    """KILL-H9-2 (eager compaction can lose to no compaction) targets a guard that only compares against fixed depth;
    plan() also prices in-place halting, so its choice is never slower than min(fixed, in-place)."""
    def geo(P, h):
        q = h * (1 - h) ** np.arange(P)
        q[-1] = (1 - h) ** (P - 1)
        return q
    for P in (8, 48):
        for H in (2048, 6656):
            for N in (1024, 2048, 32768):
                for h in (0.001, 0.02, 0.2):
                    p = h9.plan(N, H, P, q=geo(P, h))
                    m = p["model"]
                    t = m["t_fixed"] / p["speedup"]
                    assert t <= min(m["t_fixed"], m["t_inplace"]) * (1 + 1e-12)
    assert h9.plan(2048, 2048, 48, q=geo(48, 0.001))["choice"] == "fixed"      # hunter case 1
