"""Gate-2 for THM-C1: tests impl/c1_packed_gated_bilinear.py directly.

    OMP_NUM_THREADS=1 python -m pytest -q verify/test_thm_c1_packed_gated_bilinear.py

binary64 mode vs the dense row-looped oracle verify/c2_ref.{forward_ref, adjoint_ref} with zero low-rank part
(BG = BU = 0, AG = AU = I_d, alpha = 1, so the oracle's B-cotangents ARE G_bar, U_bar; scale-1 QBlocks make
Gq.dense() an arbitrary dense matrix; the output bias d_r is added analytically: it is linear).
"""
from __future__ import annotations

import itertools
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "impl"), os.path.join(ROOT, "benchmarks", "c1_packed")]
import c1_packed_gated_bilinear as C  # noqa: E402
import c2_ref as R  # noqa: E402

U, U32 = 2.0 ** -8, 2.0 ** -24
ACT = {"silu": dict(phi="silu", beta=1.3, tau=1.0), "softcap": dict(phi="softcap", beta=1.0, tau=1.7)}
SUP_DPHI = {"silu": 1.0999, "softcap": 1.0}          # sup |phi'| (SiLU: max of s(1+v(1-s)) = 1.09984)


def make(rng, E=5, d=70, M=150, p=70, N=140, K=3):
    """Non-divisible dims (d, p % BK != 0, M % (BN/2) != 0), bucket 0 has >= N > BM rows, bucket E-1 empty,
    repeated (row, op) pairs, zero weights."""
    GU = rng.standard_normal((E, 2 * M, d)) / np.sqrt(d)
    gu, D = 0.3 * rng.standard_normal((E, 2 * M)), rng.standard_normal((E, p, M)) / np.sqrt(M)
    dv, x = 0.3 * rng.standard_normal((E, p)), rng.standard_normal((N, d))
    idx = rng.integers(0, E - 1, size=(N, K))
    idx[:, 0] = 0
    idx[1, :] = 2                                            # repeated route
    w = rng.standard_normal((N, K))
    w[0, :], w[5, 1] = 0.0, 0.0                              # zero weights
    return GU, gu, D, dv, x, R.Routing.from_topk(idx, w, E)


def oracle(GU, gu, D, dv, x, rt, ybar, act):
    E, M2, d = GU.shape
    M, nb = M2 // 2, -(-d // 16)
    bank = R.Bank([R.QBlock(GU[r, :M], np.ones((M, nb))) for r in range(E)],
                  [R.QBlock(GU[r, M:], np.ones((M, nb))) for r in range(E)],
                  phi=act["phi"], beta=act["beta"], tau=act["tau"])
    eye = np.broadcast_to(np.eye(d), (E, d, d)).copy()
    par = {"AG": eye, "AU": eye.copy(), "BG": np.zeros((E, M, d)), "BU": np.zeros((E, M, d)),
           "g": gu[:, :M], "u": gu[:, M:], "D": D, "alpha": np.float64(1.0)}
    y = R.forward_ref(bank, par, x, rt)
    np.add.at(y, rt.rows, rt.w[:, None] * dv[rt.ops])
    if ybar is None:
        return y, bank, par
    o = R.adjoint_ref(bank, par, x, rt, ybar)
    ddv = np.zeros_like(dv)
    np.add.at(ddv, rt.ops, rt.w[:, None] * ybar[rt.rows])
    g = {"x": o["x"], "w": o["w"] + np.sum(ybar[rt.rows] * dv[rt.ops], 1), "GU": np.concatenate([o["BG"], o["BU"]], 1),
         "gu": np.concatenate([o["g"], o["u"]], 1), "D": o["D"], "dv": ddv}
    return y, g


def run(GU, gu, D, dv, x, rt, ybar, act, engine=False, budget=None):
    y, cache = C.forward(x, rt.rows, rt.ops, rt.w, GU, gu, D, dv, engine=engine, state_budget_bytes=budget, **act)
    rec = set(cache["recomputed"])
    g = C.backward(cache, ybar)
    g.update(C.dense_grads(g, len(GU), {"GU": GU.shape[1:], "D": D.shape[1:]}))
    return y, g, rec


KEYS = ("x", "w", "GU", "gu", "D", "dv")


@pytest.mark.parametrize("name", ["silu", "softcap"])
def test_binary64_every_cotangent_vs_oracle(name):
    rng = np.random.default_rng(11)
    GU, gu, D, dv, x, rt = make(rng)
    ybar = rng.standard_normal((x.shape[0], D.shape[1]))
    yo, go = oracle(GU, gu, D, dv, x, rt, ybar, ACT[name])
    y, g, _ = run(GU, gu, D, dv, x, rt, ybar, ACT[name])
    assert np.abs(y - yo).max() < 1e-11
    for k in KEYS:
        assert np.abs(g[k] - go[k]).max() < 1e-11, k
    assert np.abs(g["w"][rt.w == 0]).min() > 1e-6            # w_bar at w = 0 is non-zero (THM-C2 Prop 8.2)
    assert np.all(g["GU"][-1] == 0) and np.all(g["gu"][-1] == 0)   # empty bucket


@pytest.mark.parametrize("name", ["silu", "softcap"])
def test_dot_product_complex_step(name):
    """<ybar, J v> (complex-step JVP of the ORACLE, no hand derivative) == sum_k <g_k, v_k> from impl/."""
    rng = np.random.default_rng(12)
    GU, gu, D, dv, x, rt = make(rng, E=4, d=21, M=19, p=13, N=17, K=3)
    M = GU.shape[1] // 2
    ybar = rng.standard_normal((x.shape[0], D.shape[1]))
    v = {k: rng.standard_normal(a.shape) for k, a in dict(x=x, w=rt.w, GU=GU, gu=gu, D=D, dv=dv).items()}
    _, bank, par = oracle(GU, gu, D, dv, x, rt, None, ACT[name])
    dpar = {"BG": v["GU"][:, :M], "BU": v["GU"][:, M:], "g": v["gu"][:, :M], "u": v["gu"][:, M:], "D": v["D"]}
    jv = R.jvp_complex_step(bank, par, x, rt, dparams=dpar, dx=v["x"], dw=v["w"])
    np.add.at(jv, rt.rows, v["w"][:, None] * dv[rt.ops] + rt.w[:, None] * v["dv"][rt.ops])
    _, g, _ = run(GU, gu, D, dv, x, rt, ybar, ACT[name])
    lhs, rhs = np.sum(ybar * jv), sum(np.sum(g[k] * v[k]) for k in KEYS)
    assert abs(lhs - rhs) < 1e-11 * max(1.0, abs(lhs))


@pytest.mark.parametrize("engine", [False, True])
def test_bucket_subset_recompute_is_bit_identical(engine):
    rng = np.random.default_rng(13)
    GU, gu, D, dv, x, rt = make(rng)
    ybar = rng.standard_normal((x.shape[0], D.shape[1]))
    y0, g0, r0 = run(GU, gu, D, dv, x, rt, ybar, ACT["silu"], engine)
    row = 2 * (GU.shape[1] // 2) * (4 if engine else 8)
    y1, g1, r1 = run(GU, gu, D, dv, x, rt, ybar, ACT["silu"], engine, budget=row * len(rt.rows) // 2)
    assert r0 == set() and r1 and np.array_equal(y0, y1)
    for k in KEYS:
        assert np.array_equal(g0[k], g1[k]), k


def test_plan_recompute_exact_subset_sum():
    rng = np.random.default_rng(14)
    for _ in range(200):
        c = rng.integers(0, 40, size=rng.integers(1, 8))
        nnz, budget = int(c.sum()), int(rng.integers(0, c.sum() + 1))
        Rr = C.plan_recompute(c, 1, budget, min_rows=0)
        best = min(sum(c[list(S)]) for k in range(len(c) + 1) for S in itertools.combinations(range(len(c)), k)
                   if nnz - sum(c[list(S)]) <= budget)
        assert nnz - sum(c[list(Rr)]) <= budget and sum(c[list(Rr)]) == best
    assert C.plan_recompute([300, 10, 500], 1, None) == set()
    assert C.plan_recompute([300, 10, 500], 1, 510) == {0}
    assert C.plan_recompute([300, 10, 500], 1, 505) == {2}               # guard: not the 10-row bucket ...
    assert C.plan_recompute([300, 10, 500], 1, 505, min_rows=0) == {0, 1}   # ... which the pure FLOP DP takes
    assert C.plan_recompute([300, 10, 500], 1, 0) == {0, 1, 2}


def y_bound(GU, gu, D, dv, x, rt, act, name):
    """Rigorous componentwise bound on |y_engine - y| (operands rn_1_8_7, binary32 accumulation/epilogue)."""
    gam = lambda n: n * U32 / (1 - n * U32)                                # noqa: E731
    M, d, L = GU.shape[1] // 2, x.shape[1], SUP_DPHI[name]
    out, ysum = np.zeros((x.shape[0], D.shape[1])), np.zeros((x.shape[0], D.shape[1]))
    for t in range(len(rt.rows)):
        i, r, w = rt.rows[t], rt.ops[t], rt.w[t]
        z, A = GU[r] @ x[i] + gu[r], np.abs(GU[r]) @ np.abs(x[i]) + np.abs(gu[r])
        e = (2 * U + U * U + gam(d + 1) * (1 + U) ** 2) * A
        zg, zu, eg, eu = z[:M], z[M:], e[:M], e[M:]
        f = C._act(zg, {"phi": act["phi"], "beta": act["beta"], "tau": act["tau"]})[0]
        eh = L * eg * (np.abs(zu) + eu) + np.abs(f) * eu + 16 * U32 * (np.abs(f) + L * eg) * (np.abs(zu) + eu)
        hh = np.abs(f * zu)
        eh = eh + U * (hh + eh)
        ey = np.abs(D[r]) @ eh + (U * (1 + U) + gam(M) * (1 + U) ** 2) * (np.abs(D[r]) @ (hh + eh))
        ay = np.abs(D[r]) @ (hh + eh) + np.abs(dv[r])
        out[i] += abs(w) * (ey + 2 * U32 * (ay + ey))
        ysum[i] += abs(w) * (ay + ey)
    K = np.bincount(rt.rows, minlength=x.shape[0]).max()
    return out * (1 + 2 * U32) + gam(K + 1) * ysum


@pytest.mark.parametrize("name", ["silu", "softcap"])
def test_engine_187_parity(name):
    rng = np.random.default_rng(15)
    GU, gu, D, dv, x, rt = make(rng)
    ybar = rng.standard_normal((x.shape[0], D.shape[1]))
    yo, go = oracle(GU, gu, D, dv, x, rt, ybar, ACT[name])
    y, g, _ = run(GU, gu, D, dv, x, rt, ybar, ACT[name], engine=True)
    assert y.dtype == np.float32 and g["x"].dtype == np.float32
    assert np.all(np.abs(y - yo) <= y_bound(GU, gu, D, dv, x, rt, ACT[name], name))   # PROVEN componentwise
    for k in ("y",) + KEYS:
        a, b = (y, yo) if k == "y" else (g[k], go[k])
        assert np.linalg.norm(a - b) / np.linalg.norm(b) < 2 * U, k                  # normwise, MEASURED ~0.9u


def test_engine_production_width_H2880_E32():
    """H = d = p = M = 2880 (E = 32, K = 4, N = 6; 3 touched experts, 29 empty buckets) vs binary64 impl."""
    rng = np.random.default_rng(16)
    E, H = 32, 2880
    base = [rng.standard_normal((2 * H, H), dtype=np.float32) / np.float32(np.sqrt(H)) for _ in range(2)]
    Db = [rng.standard_normal((H, H), dtype=np.float32) / np.float32(np.sqrt(H)) for _ in range(2)]
    GU, D = [base[r % 2] for r in range(E)], [Db[r % 2] for r in range(E)]
    gu, dv = 0.3 * rng.standard_normal((E, 2 * H)), 0.3 * rng.standard_normal((E, H))
    ops = rng.choice([0, 5, 17], size=24)
    ops[:2] = 5                                                          # repeated route in row 0
    rows, w = np.repeat(np.arange(6), 4), rng.standard_normal(24)
    w[3] = 0.0
    x, ybar = rng.standard_normal((6, H)), rng.standard_normal((6, H))
    out = {}
    for eng in (True, False):
        y, c = C.forward(x, rows, ops, w, GU, gu, D, dv, engine=eng)
        out[eng] = (y, C.backward(c, ybar))
    (ye, ge), (y0, g0) = out[True], out[False]
    rel = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(b)        # noqa: E731
    assert rel(ye, y0) < 2 * U and rel(ge["x"], g0["x"]) < 2 * U and rel(ge["w"], g0["w"]) < 2 * U
    assert rel(ge["gu"], g0["gu"]) < 2 * U and rel(ge["dv"], g0["dv"]) < 2 * U
    for r in (0, 5, 17):
        assert rel(ge["GU"][r], g0["GU"][r]) < 2 * U and rel(ge["D"][r], g0["D"][r]) < 2 * U
    assert sum(v is not None for v in ge["GU"]) == len(set(ops.tolist()))


def test_tile_sram_budget():
    tb = C.tile_bytes()
    assert max(tb.values()) <= C.SRAM_BYTES == 192 * 1024
    assert tb["K3_bwd"] == 152 * 1024 and tb["K1_gateup"] == 112 * 1024 and tb["K2_K4_K5"] == 96 * 1024
    assert not any(s in open(C.__file__).read() for s in ("np.eye", "one_hot", "np.identity"))
    assert len(open(C.__file__).read().splitlines()) < 250


def test_pareto_table_and_N1024_guard():
    import c1_pareto as P
    rows = [P.row(N, E, K, H, kind) for kind in ("balanced", "random") for H in P.HS for E in P.ES
            for K in P.KS for N in P.NS]
    for r in rows:
        f, cut = r["flop_overhead"], r["cut_vs_conv"]
        assert f["lean"] == 0 and abs(cut["lean"] - 1 / 3) < 1e-12 and r["default_policy_regression"] == 0
        assert cut["subset45"] >= 0.45 and f["subset45"] < 0.10
        assert f["subset10_flopmodel"] <= 0.10 and cut["subset10_flopmodel"] >= 0.62
        assert abs(f["none"] - 2 / 9) < 1e-12
        if r["N"] == 1024 and r["E"] == 128:
            assert f["subset10_guarded"] == 0 and cut["subset10_guarded"] == cut["lean"]
    path = os.path.join(ROOT, "benchmarks", "c1_packed", "c1_pareto.json")
    if os.path.exists(path):
        assert json.load(open(path))["closed_form"]["theta_max_at_10pct"] == 0.45
