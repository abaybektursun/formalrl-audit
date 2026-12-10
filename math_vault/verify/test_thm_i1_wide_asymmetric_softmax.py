"""Machine verification for THM-I1: tests impl/i1_wide_asymmetric_softmax.py against a dense binary64 oracle (the
softmax formula with an explicit N x N matrix — oracle only), complex-step derivatives of that oracle, the (1,8,7)
engine at production head widths, the SRAM plan and the FLOP/byte table.
Run:  OMP_NUM_THREADS=1 python -m pytest verify/test_thm_i1_wide_asymmetric_softmax.py -q
"""
import json
import math
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "impl"))
sys.path.insert(0, str(ROOT / "verify"))
import i1_wide_asymmetric_softmax as I1  # noqa: E402
from float_formats import rn_1_8_7  # noqa: E402

BENCH = ROOT / "benchmarks" / "i1_wide_softmax"


def oracle(q, k, v, sink=None, W=None, seg=None):
    """Dense reference (complex-safe): explicit S, mask, sink column, softmax."""
    Hq, N, D = q.shape
    G = Hq // k.shape[0]
    seg = np.zeros(N, int) if seg is None else np.asarray(seg)
    t = np.arange(N)
    msk = (t[None, :] <= t[:, None]) & (seg[:, None] == seg[None, :])
    if W is not None:
        msk &= t[None, :] > t[:, None] - W
    o, lse = [], []
    for h in range(Hq):
        S = q[h] @ k[h // G].T / math.sqrt(D)
        S = np.where(msk, S, -np.inf)
        s = -np.inf if sink is None else sink[h]
        mx = np.maximum(np.max(S.real, 1), np.real(s) if np.isfinite(np.real(s)) else -np.inf)
        E = np.where(msk, np.exp(S - mx[:, None]), 0)
        Z = E.sum(1) + (0 if sink is None else np.exp(s - mx))
        o.append((E / Z[:, None]) @ v[h // G])
        lse.append(mx + np.log(Z))
    return np.array(o), np.array(lse)


def problem(N, Dqk, Dv, Hkv=1, G=4, seed=0, scale=1.0, rep=False):
    rng = np.random.default_rng(seed)
    q = rng.normal(0, scale, (Hkv * G, N, Dqk))
    k = rng.normal(0, scale, (Hkv, N, Dqk))
    v = rng.normal(0, 1, (Hkv, N, Dv))
    if rep:
        q, k, v = (rn_1_8_7(a).astype(np.float64) for a in (q, k, v))
    return q, k, v, rng.normal(0.3, 1.0, Hkv * G), rng.normal(0, 1, (Hkv * G, N, Dv))


def segs(N, seed, n):
    rng = np.random.default_rng(seed)
    cuts = np.sort(rng.choice(np.arange(1, N), size=n, replace=False))
    seg = np.zeros(N, int)
    for c in cuts:
        seg[c:] += 1
    return seg


CASES = [(N, Dqk, Dv, W, sink, nseg) for (N, Dqk, Dv) in ((77, 512, 512), (130, 192, 128), (40, 64, 64))
         for W in (None, 1, 2, 3, 5, 64) for sink in (False, True) for nseg in (0, 4)]   # W = 2, 3 hit tile-edge cases


@pytest.mark.parametrize("N,Dqk,Dv,W,sink,nseg", CASES)
def test_forward_matches_dense_oracle(N, Dqk, Dv, W, sink, nseg):
    q, k, v, s, _ = problem(N, Dqk, Dv, Hkv=2, seed=N + Dqk)
    seg = segs(N, N, nseg) if nseg else None
    s = s if sink else None
    o, lse = I1.attn_fwd(q, k, v, s, W, seg)
    o_ref, lse_ref = oracle(q, k, v, s, W, seg)
    assert np.max(np.abs(o - o_ref)) < 1e-11 * max(1, np.max(np.abs(o_ref)))
    assert np.max(np.abs(lse - lse_ref)) < 1e-11 * max(1, np.max(np.abs(lse_ref)))


@pytest.mark.parametrize("N,Dqk,Dv,W,sink,nseg", [c for c in CASES if c[0] != 77 or c[3] in (None, 2, 5)])
def test_backward_matches_complex_step(N, Dqk, Dv, W, sink, nseg):
    """dq, dk (group sums), dv, dsink of L = <dO, o> vs complex-step derivatives of the dense oracle, < 1e-11."""
    q, k, v, s, do = problem(N, Dqk, Dv, Hkv=2, seed=3 * N + Dqk)
    seg = segs(N, N + 1, nseg) if nseg else None
    s = s if sink else None
    o, lse = I1.attn_fwd(q, k, v, s, W, seg)
    dq, dk, dv, ds = I1.attn_bwd(q, k, v, o, lse, do, s, W, seg)
    rng = np.random.default_rng(1)
    grads = dict(q=dq, k=dk, v=dv) | (dict(s=ds) if sink else {})
    for name, g in grads.items():
        args = dict(q=q, k=k, v=v, s=s)
        V = rng.normal(0, 1, np.shape(args[name]))
        args[name] = args[name] + 1e-30j * V
        oc, _ = oracle(args["q"], args["k"], args["v"], args["s"], W, seg)
        ref = float(np.imag(np.sum(oc * do)) / 1e-30)
        got = float(np.sum(g * V))
        assert abs(got - ref) <= 1e-11 * max(1, abs(ref)), (name, got, ref)


def test_sram_plan_within_192_kib():
    for Dqk, Dv in ((512, 512), (192, 128), (128, 128), (64, 64)):
        plan = I1.sram_plan(Dqk, Dv, 4)
        assert plan["fwd"] <= 192 * 1024 and plan["bwd"] <= 192 * 1024
    big = I1.sram_plan(512, 512, 4)
    assert big["fwd_items"]["O_acc"] == 4 * 32 * 512                     # 32 stacked rows x 512 binary32 accumulator


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


@pytest.fixture(scope="module")
def production():
    """N = 1024, one KV head with G = 4 query heads, representable (bf16) inputs, band and sink active in one case."""
    out = {}
    for name, (Dqk, Dv, W, sk) in {"D512": (512, 512, None, False), "D192_128": (192, 128, None, False),
                                    "D192_128_band_sink": (192, 128, 256, True)}.items():
        q, k, v, s, do = problem(1024, Dqk, Dv, seed=7, rep=True)
        do = rn_1_8_7(do).astype(np.float64)
        s = s if sk else None
        o64, l64 = I1.attn_fwd(q, k, v, s, W)
        g64 = I1.attn_bwd(q, k, v, o64, l64, do, s, W)
        o32, l32 = I1.attn_fwd(q, k, v, s, W, eng="bf16")
        g32 = I1.attn_bwd(q, k, v, o32, l32, do, s, W, eng="bf16")
        out[name] = dict(o=rel(o32, o64), lse=rel(l32, l64), dq=rel(g32[0], g64[0]), dk=rel(g32[1], g64[1]),
                         dv=rel(g32[2], g64[2]))
        o_ref, _ = oracle(q, k, v, s, W)
        out[name]["fp64_vs_oracle"] = rel(o64, o_ref)
    return out


def test_low_mantissa_parity_production(production):
    """(1,8,7) operands (Q, K, V, P, dO, dS) with binary32 accumulation: relative L2 errors at the u = 2^-8 level
    (P is rounded to (1,8,7) before PV, so ~u/2 per output is inherent); fp64 path equals the oracle to 1e-12."""
    BENCH.mkdir(parents=True, exist_ok=True)
    (BENCH / "thm_i1_engine_errors.json").write_text(json.dumps(production, indent=1))
    # acceptance thresholds derived by the precision subagent (notes/coord1/PREC-I.md §2: tau = 2 sqrt(Phi + Omega)/||X||
    # + 64 u32, predicted within 0.80-1.10 of the measured error; i.i.d. Gaussian data, binary32 outputs)
    tau = dict(o=3.4e-3, dv=3.5e-3, dk=4.9e-3, dq=5.4e-3)
    for name, e in production.items():
        assert e["fp64_vs_oracle"] < 1e-12, name
        assert e["lse"] < 2 ** -16, (name, e)
        for g, t in tau.items():
            assert e[g] < t, (name, g, e[g], t)


def test_engine_semantics_operand_rounding():
    """'bf16' engine contract: every GEMM operand (incl. P and dS) is rounded to (1,8,7), products are exact in binary32,
    D slices are accumulated in binary32 in slice order. Checked against an explicit emulation, and the effect of the
    P rounding is visible: with representable Q, K, V the output error is at the u = 2^-8 level, not binary32 level."""
    rng = np.random.default_rng(0)
    A, B = rng.normal(0, 1, (32, 512)), rng.normal(0, 1, (512, 48))
    got = I1._mm(A, B, "bf16", 128).astype(np.float64)
    Ar, Br = rn_1_8_7(A).astype(np.float64), rn_1_8_7(B).astype(np.float64)
    ref = sum(Ar[:, c:c + 128] @ Br[c:c + 128] for c in range(0, 512, 128))
    assert np.max(np.abs(got - ref) / (np.abs(Ar) @ np.abs(Br))) < 2 * 128 * 2 ** -24
    q, k, v, _, _ = problem(256, 192, 128, seed=3, rep=True)
    o64, _ = I1.attn_fwd(q, k, v)
    o32, _ = I1.attn_fwd(q, k, v, eng="bf16")
    assert 2 ** -12 < rel(o32, o64) < 2 ** -8


def test_cost_table_and_guard():
    rows = []
    for N in (1024, 2048, 4096, 8192, 16384, 32768):
        for Dqk, Dv, W in ((512, 512, None), (192, 128, None), (192, 128, 4096)):
            rows.append(I1.cost(N, Dqk, Dv, W=W))
    BENCH.mkdir(parents=True, exist_ok=True)
    (BENCH / "thm_i1_cost.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        assert r["native"]["flops"] <= r["padded"]["flops"] and r["native"]["bytes"] <= r["padded"]["bytes"]
        assert r["native"]["bytes"] < r["replicated"]["bytes"]
        if (r["Dqk"], r["Dv"]) == (192, 128):
            assert abs(r["pv_flop_saving"] - 1 / 3) < 1e-12
            assert r["padded"]["kv_storage"] / r["native"]["kv_storage"] == pytest.approx(384 / 320)
        assert r["replicated"]["kv_storage"] == 4 * r["native"]["kv_storage"]


def test_input_validation_and_any_group_size():
    """Adversarial-audit repairs (notes/coord1/HUNT-I.md): Hq not a multiple of Hkv, reused (non-contiguous) segment
    ids and unknown engine names are rejected; tiles scale with G so SRAM <= 192 KiB for G in {1, 2, 4, 8}, and the
    result does not depend on G-dependent tiling."""
    q, k, v, _, _ = problem(40, 64, 64, Hkv=1, G=4)
    with pytest.raises(ValueError):
        I1.attn_fwd(np.zeros((6, 40, 64)), np.zeros((4, 40, 64)), np.zeros((4, 40, 64)))
    with pytest.raises(ValueError):
        I1.attn_fwd(q, k, v, seg=np.array([0] * 10 + [1] * 10 + [0] * 20))
    with pytest.raises(ValueError):
        I1.attn_fwd(q, k, v, eng="fp32_typo")
    for G in (1, 2, 4, 8):
        for D in ((512, 512), (192, 128)):
            plan = I1.sram_plan(*D, G)
            assert plan["fwd"] <= 192 * 1024 and plan["bwd"] <= 192 * 1024, (G, D)
    for G in (16, 32):                                               # MQA-sized groups: head sub-groups of <= GMAX
        for D in ((512, 512), (192, 128), (64, 64)):
            plan = I1.sram_plan(*D, G)
            assert plan["fwd"] <= 192 * 1024 and plan["bwd"] <= 192 * 1024, (G, D)
    for G, (Dqk, Dv) in ((1, (192, 128)), (2, (192, 128)), (8, (192, 128)), (32, (64, 48)), (20, (512, 512))):
        qg, kg, vg, sg, dog = problem(70, Dqk, Dv, Hkv=1, G=G, seed=G)
        o, lse = I1.attn_fwd(qg, kg, vg, sg, 9)
        o_ref, _ = oracle(qg, kg, vg, sg, 9)
        assert np.max(np.abs(o - o_ref)) < 1e-11, G
        dq, dk, dv, ds = I1.attn_bwd(qg, kg, vg, o, lse, dog, sg, 9)
        V = np.random.default_rng(G).normal(0, 1, kg.shape)
        oc, _ = oracle(qg, kg + 1e-30j * V, vg, sg, 9)
        ref = float(np.imag(np.sum(oc * dog)) / 1e-30)
        assert abs(float(np.sum(dk * V)) - ref) <= 1e-11 * max(1, abs(ref)), G      # dK sums over all sub-groups


def test_cost_counts_the_kernels_own_tile_visits():
    """cost() counts (query tile, key tile) visits from the same schedule the kernels execute (instrumented STATS)."""
    for N, W, (Dqk, Dv) in ((300, None, (192, 128)), (300, 37, (192, 128)), (200, None, (512, 512)), (200, 5, (512, 512))):
        q, k, v, _, do = problem(N, Dqk, Dv, Hkv=1, G=4, seed=1)
        I1.STATS.update(fwd_visits=0, bwd_visits=0)
        o, lse = I1.attn_fwd(q, k, v, None, W)
        I1.attn_bwd(q, k, v, o, lse, do, None, W)
        c = I1.cost(N, Dqk, Dv, Hq=4, G=4, W=W)
        t = I1.tiles(Dqk, Dv, 4)
        ent_f = c["native"]["flops"] - 2 * I1.STATS["bwd_visits"] * 4 * t["BMB"] * t["BNB"] * (3 * Dqk + 2 * Dv)
        assert ent_f == 2 * I1.STATS["fwd_visits"] * 4 * t["BM"] * t["BN"] * (Dqk + Dv), (N, W)


@pytest.mark.parametrize("Dqk,Dv,W,sink", [(192, 128, None, True), (512, 512, 5, True), (64, 48, 2, False)])
def test_backward_with_lse_cotangent(Dqk, Dv, W, sink):
    """L = <dO, o> + <dlse, lse>: dS = P o (dP - D + dlse), dsink = sum_t p_sink (dlse - D) (independent derivation in
    notes/coord1/ALG-I.md); checked against complex-step of the dense oracle."""
    q, k, v, s, do = problem(70, Dqk, Dv, Hkv=2, seed=11)
    s = s if sink else None
    dlse = np.random.default_rng(3).normal(0, 1, (q.shape[0], 70))
    o, lse = I1.attn_fwd(q, k, v, s, W)
    grads = I1.attn_bwd(q, k, v, o, lse, do, s, W, dlse=dlse)
    rng = np.random.default_rng(5)
    for name, g in zip(("q", "k", "v", "s"), grads):
        if name == "s" and not sink:
            continue
        args = dict(q=q, k=k, v=v, s=s)
        V = rng.normal(0, 1, np.shape(args[name]))
        args[name] = args[name] + 1e-30j * V
        oc, lc = oracle(args["q"], args["k"], args["v"], args["s"], W)
        ref = float(np.imag(np.sum(oc * do) + np.sum(lc * dlse)) / 1e-30)
        assert abs(float(np.sum(g * V)) - ref) <= 1e-11 * max(1, abs(ref)), name


def test_dq_rank1_correction_on_keys_with_shared_mean():
    """Keys sharing a large mean: without the rank-1 epilogue the rounded dS row sums (exactly p_sink D + (1 - p_sink)
    dlse) put a common error on every dQ row (measured 1.48e-2 relative, 9x the Gaussian level); with it 1.97e-3.
    Exactness in binary64 and bitwise packing are covered by the complex-step and I2 bitwise tests."""
    rng = np.random.default_rng(0)
    N, Dqk, Dv = 512, 192, 128
    q = rng.normal(0, 1, (4, N, Dqk))
    k = rng.normal(3.0, 1, (1, N, Dqk)) / math.sqrt(10)
    v = rng.normal(3.0, 1, (1, N, Dv))
    do = rng.normal(0, 1, (4, N, Dv))
    q, k, v, do = (rn_1_8_7(a).astype(np.float64) for a in (q, k, v, do))
    o64, l64 = I1.attn_fwd(q, k, v)
    g64 = I1.attn_bwd(q, k, v, o64, l64, do)
    o32, l32 = I1.attn_fwd(q, k, v, eng="bf16")
    g32 = I1.attn_bwd(q, k, v, o32, l32, do, eng="bf16")
    assert rel(g32[0], g64[0]) < 3e-3 and rel(g32[1], g64[1]) < 3e-3
