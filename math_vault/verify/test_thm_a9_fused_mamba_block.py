"""Machine verification for THM-A9: tests impl/a9_fused_mamba_block.py against an independent binary64 oracle (the conv
formula + the per-step recurrence), complex-step derivatives of it, the unfused composition, the retained-workspace
claim, (1,8,7) behaviour and the cost/guard table.
Run:  OMP_NUM_THREADS=1 python -m pytest verify/test_thm_a9_fused_mamba_block.py -q
"""
import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "impl"))
sys.path.insert(0, str(ROOT / "verify"))
import a9_fused_mamba_block as A9  # noqa: E402
import a11_segment_aware_scan as A11  # noqa: E402
import h1_shared_prefix_engine as H1  # noqa: E402
from float_formats import rn_1_8_7  # noqa: E402
from i2_varlen_compaction import offsets  # noqa: E402
from test_thm_h1_shared_prefix_engine import make_prm, path_oracle  # noqa: E402

BENCH = ROOT / "benchmarks" / "a9_fused_block"
K = 4


def problem(T, seed, nseg=4, prm_seed=1):
    prm = make_prm(prm_seed)
    rng = np.random.default_rng(seed)
    Dc = prm["w"].shape[1]
    seg = np.sort(rng.integers(0, nseg, T)) if nseg > 1 else np.zeros(T, int)
    return prm, dict(xbc=rng.normal(0, 1, (T, Dc)), dt=rng.normal(-0.5, 1.2, (T, prm["H"])), seg=seg,
                     X0=rng.normal(0, 1, (K - 1, Dc)), seg0=np.zeros(K - 1, int), h0=rng.normal(0, 1, (2, 4, 3)))


def oracle(prm, I):
    node = [dict(parent=-1, xbc=I["xbc"], dt=I["dt"], seg=I["seg"])]
    return path_oracle(prm, node, [0], I["X0"], I["seg0"], I["h0"])[0]


def run(prm, I, chunk=128, eng="fp64", bounds=None, retain=True):
    dims = (prm["H"], prm["P"], prm["G"], prm["N"])
    return A9.block_forward(I["xbc"], I["dt"], prm["A_log"], prm["w"], prm["cb"], dims, I["seg"], prm["dt_bias"],
                            prm["D"], I["h0"], I["X0"], I["seg0"], prm["dt_min"], prm["dt_max"], eng=eng, chunk=chunk,
                            bounds=bounds, retain_states=retain)


@pytest.mark.parametrize("T,chunk,nseg", [(300, 128, 4), (130, 64, 1), (77, 16, 6), (40, 2, 3), (9, 128, 2)])
def test_fused_block_matches_oracle_and_complex_step(T, chunk, nseg):
    """Forward vs the oracle < 1e-11; every cotangent (xbc, X0, conv w and bias, dt, A_log, dt_bias, D, h0) vs
    complex-step of the oracle < 1e-10, for chunks larger than, equal to and shorter than the K-1 halo."""
    prm, I = problem(T, seed=T + chunk, nseg=nseg)
    y, _, ctx = run(prm, I, chunk)
    ref = oracle(prm, I)
    assert np.max(np.abs(y - ref)) < 1e-11 * max(1, np.max(np.abs(ref)))
    rng = np.random.default_rng(2)
    ybar = rng.normal(0, 1, y.shape)
    g = A9.block_backward(ybar, ctx)
    for key in ("xbc", "X0", "dt", "h0", "w", "cb", "A_log", "dt_bias", "D"):
        src = I if key in I else prm
        V = rng.normal(0, 1, np.shape(src[key]))
        if key in I:
            Ic = dict(I); Ic[key] = I[key] + 1e-30j * V
            yc = oracle(prm, Ic)
        else:
            pc = dict(prm); pc[key] = prm[key] + 1e-30j * V
            yc = oracle(pc, I)
        ref_d = float(np.imag(np.sum(yc * ybar)) / 1e-30)
        assert abs(float(np.sum(g[key] * V)) - ref_d) <= 1e-10 * max(1, abs(ref_d)), (key, T, chunk)


def test_fused_equals_unfused_composition_and_keeps_no_u():
    """Same results as the unfused conv-then-scan composition (impl/h1 engine on one node); the fused context holds
    no conv output (x, B, C) — only the block input and the boundary states; retain_states=False holds nothing else."""
    prm, I = problem(300, seed=5)
    y, hT, ctx = run(prm, I, 128)
    nodes = [dict(parent=-1, xbc=I["xbc"], dt=I["dt"], seg=I["seg"])]
    ys, st = H1.mamba_tree_forward(prm, nodes, I["X0"], I["seg0"], I["h0"])
    assert np.array_equal(y, ys[0])                                     # forward bitwise (same chunking, binary64)
    ybar = np.random.default_rng(3).normal(0, 1, y.shape)
    nodes[0]["ybar"] = ybar
    g, gu = A9.block_backward(ybar, ctx), H1.mamba_tree_backward(st)
    for k in ("xbc", "dt", "w", "cb", "A_log", "dt_bias", "D", "X0", "h0"):
        ref = gu[k][0] if k in ("xbc", "dt") else gu[k]
        assert np.max(np.abs(g[k] - ref)) < 1e-12 * max(1, np.max(np.abs(ref))), k
    assert ctx["X"] is None and ctx["B"] is None and ctx["C"] is None and ctx["Hb"] is not None
    y2, _, ctx2 = run(prm, I, 128, retain=False)
    assert ctx2["Hb"] is None and np.array_equal(y, y2)
    g2 = A9.block_backward(ybar, ctx2)
    assert np.max(np.abs(g2["xbc"] - g["xbc"])) < 1e-13


def test_segment_aligned_chunks_compose():
    """A9 composes with A11's segment-aligned chunk bounds (packed short segments, chunks never straddle segments)."""
    prm = make_prm(2)
    rng = np.random.default_rng(4)
    L = [5, 1, 40, 3, 70, 2]
    T = sum(L)
    Dc = prm["w"].shape[1]
    I = dict(xbc=rng.normal(0, 1, (T, Dc)), dt=rng.normal(-0.5, 1.2, (T, prm["H"])), seg=np.repeat(np.arange(6), L),
             X0=np.zeros((K - 1, Dc)), seg0=np.full(K - 1, -1), h0=None)
    y, _, ctx = run(prm, I, bounds=A11.segment_bounds(offsets(L), 16))
    Iz = dict(I, h0=np.zeros((2, 4, 3)))
    assert np.max(np.abs(y - oracle(prm, Iz))) < 1e-11
    g = A9.block_backward(np.ones_like(y), ctx)
    assert np.all(np.isfinite(g["xbc"]))


def test_low_mantissa_fused_not_worse_than_unfused():
    """(1,8,7)/binary32 engines: the fused block (u in binary32 inside the program) is no less accurate than the unfused
    composition with u stored in (1,8,7) between the kernels (the realistic unfused layout)."""
    prm, I = problem(256, seed=7, nseg=1)
    ref = oracle(prm, I)
    rel = lambda a: float(np.linalg.norm(a - ref) / np.linalg.norm(ref))
    for eng in ("bf16x1", "bf16x2"):
        yf, _, _ = run(prm, I, 128, eng=eng)
        prm_b = dict(prm)
        node = [dict(parent=-1, xbc=I["xbc"], dt=I["dt"], seg=I["seg"])]
        # unfused with u rounded to (1,8,7) between the conv and the scan
        H, P, G, N = prm["H"], prm["P"], prm["G"], prm["N"]
        import a3_short_conv as A3
        u, _ = A3.conv_fwd(prm["w"], prm["cb"], I["xbc"], I["X0"], I["seg"], I["seg0"])
        ub = rn_1_8_7(u).astype(np.float64)
        import a8_tiled_semisep_scan as A8
        yu, _, _ = A8.ssd_forward(ub[:, :H * P].reshape(-1, H, P), I["dt"], prm["A_log"],
                                  ub[:, H * P:H * P + G * N].reshape(-1, G, N), ub[:, H * P + G * N:].reshape(-1, G, N),
                                  I["seg"], prm["dt_bias"], prm["D"], I["h0"], prm["dt_min"], prm["dt_max"], eng=eng)
        assert rel(yf) <= 1.05 * rel(yu) and rel(yf) < 2 ** -7, (eng, rel(yf), rel(yu))


def test_retained_bytes_and_guard_table():
    dims = (64, 64, 8, 128)                                   # production: H, P, G, N  (xBC width 6144)
    rows = []
    for T in (1024, 2048, 4096, 8192, 16384, 32768):
        r = A9.plan(T, dims)
        r.update(T=T, reduction=1 - r["fused"] / r["unfused"])
        rows.append(r)
    BENCH.mkdir(parents=True, exist_ok=True)
    (BENCH / "thm_a9_cost.json").write_text(json.dumps(rows, indent=1))
    for r in rows:                                                          # scope of the retained-bytes claim:
        assert r["reduction"] > 0.30 and abs(r["reduction"] - r["reduction_excl_xbc"]) < 1e-12   # vs naive, no xBC: 42.9 %
        assert r["reduction_incl_xbc"] <= 0.30 + 1e-12                      # xBC counted: 30.0 % (29.9 % with dt, seg)
        assert r["reduction_vs_mem_eff"] == 0.0                             # upstream mem-eff path keeps no u
        assert r["conv_extra_macs"] < 0.015 * r["scan_macs"]                # recompute: 1.39 % of the scan MACs
        assert r["variant"] == "V15" and A9.FUSED_SRAM_KIB["V15"][0] <= 192.0
    assert A9.variant("bf16x2") == "V1" and min(A9.FUSED_SRAM_KIB["V2"]) > 192.0
    assert max(max(v) for v in A9.FUSED_FWD_SRAM_KIB.values()) <= 192.0
    assert [r["fuse"] for r in rows] == [False, False, False, False, True, True]   # memory-capacity guard (1 GiB)
    nr = A9.retained_bytes(1024, dims, retain_states=False)
    assert nr["fused"] == 0 and nr["unfused"] == nr["u_bytes"]
