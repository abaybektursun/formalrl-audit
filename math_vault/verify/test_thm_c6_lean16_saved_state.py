"""Gate-2 for THM-C6 (lean16 saved state): tests impl/c1_packed_gated_bilinear.py with state_dtype="bf187" directly.

    OMP_NUM_THREADS=1 python -m pytest -q verify/test_thm_c6_lean16_saved_state.py

PROVEN bound under test (THM-C6.1): for |Z^ - Z| <= eps (componentwise), every cotangent moves by at most B_k(eps);
lean16 stores rn(Z - b) (bias split) and re-adds b, so eps = (u' + 2 u32)|Z - b| + u32 |Z| + 2^-134, u' = 1/257.
THM-C6.2: eps <= THETA * eps_z (THM-C1 engine Z bound), hence B_k(eps) <= THETA * B_k(eps_z), THETA = 0.50101.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "impl")]
import c1_packed_gated_bilinear as C  # noqa: E402
import test_thm_c1_packed_gated_bilinear as T1  # noqa: E402  (oracle, make, ACT)

U, U32, UP, ETA = 2.0 ** -8, 2.0 ** -24, 1.0 / 257, 2.0 ** -134
THETA = 0.50101
KEYS = ("x", "w", "GU", "gu", "D", "dv")
LIP = {"silu": lambda a: (1.0998393201289, a["beta"] / 2, 0.308181515796 * a["beta"] ** 2),   # sup|phi'|,|phi''|,|phi'''|
       "softcap": lambda a: (1.0, 4 / (3 * np.sqrt(3) * a["tau"]), 2 / a["tau"] ** 2)}


def d2(z, a):
    if a["phi"] == "silu":
        v = a["beta"] * z
        s = 1 / (1 + np.exp(-v))
        return a["beta"] * s * (1 - s) * (2 + v * (1 - 2 * s))
    t = np.tanh(z / a["tau"])
    return -(2 / a["tau"]) * t * (1 - t * t)


def state_bound(Zs, eps, x, rows, ops, w, GU, D, ybar, act):
    """THM-C6.1 B_k(eps): componentwise bound on |Phi_k(Z^) - Phi_k(Z)|, base point Z, exact arithmetic."""
    E, M = len(GU), GU[0].shape[0] // 2
    L1, L2, L3 = LIP[act["phi"]](act)
    B = {"x": np.zeros(x.shape), "w": np.zeros(len(w)), "GU": np.zeros((E,) + GU[0].shape),
         "gu": np.zeros((E, 2 * M)), "D": np.zeros((E,) + D[0].shape), "dv": np.zeros((E, D[0].shape[0]))}
    counts, order, off = C.csr(ops, E)
    for r in np.flatnonzero(counts):
        t = order[off[r]:off[r + 1]]
        Z, e = np.asarray(Zs[r], float), eps[r]
        zg, zu, eG, eU = Z[:, :M], Z[:, M:], e[:, :M], e[:, M:]
        f, df = C._act(zg, act)
        Hb0 = ybar[rows[t]] @ np.asarray(D[r], float)
        af = eG * np.minimum(L1, np.abs(df) + L2 * eG)                    # >= |phi(z^) - phi(z)|
        ad = eG * np.minimum(L2, np.abs(d2(zg, act)) + L3 * eG)           # >= |phi'(z^) - phi'(z)|
        aH = af * (np.abs(zu) + eU) + np.abs(f) * eU                      # >= |H^ - H|
        aG = ad * (np.abs(zu) + eU) + np.abs(df) * eU                     # >= |phi'^ zu^ - phi' zu|
        hb = np.abs(w[t])[:, None] * np.abs(Hb0)
        beta = np.concatenate([hb * aG, hb * af], 1)                      # >= |dZ^ - dZ|
        B["w"][t] = np.sum(np.abs(Hb0) * aH, 1)
        B["D"][r] = (np.abs(w[t])[:, None] * np.abs(ybar[rows[t]])).T @ aH
        B["gu"][r] = beta.sum(0)
        B["GU"][r] = beta.T @ np.abs(x[rows[t]])
        np.add.at(B["x"], rows[t], beta @ np.abs(np.asarray(GU[r], float)))
    return B


def eps_state(Zs, gu):
    return [None if z is None else (UP + 2 * U32) * np.abs(z - gu[r]) + U32 * np.abs(z) + ETA for r, z in enumerate(Zs)]


def run(x, rt, GU, gu, D, dv, ybar, act, engine, sd, dense=True):
    y, c = C.forward(x, rt.rows, rt.ops, rt.w, GU, gu, D, dv, engine=engine, state_dtype=sd, **act)
    Zs = [None if s is None else s.copy() for s in c["saved"]]
    nb = sum(s.nbytes for s in c["saved"] if s is not None)
    g = C.backward(c, ybar)
    M = GU[0].shape[0] // 2                      # gate / up halves reported separately (packed norms hide G, g)
    g.update(G=np.concatenate([v[:M].ravel() for v in g["GU"] if v is not None]), g=g["gu"][:, :M].ravel(),
             U=np.concatenate([v[M:].ravel() for v in g["GU"] if v is not None]), u=g["gu"][:, M:].ravel())
    if dense:                                    # (E, ...) arrays; else concatenate the touched experts only
        g.update({k: np.stack([v if v is not None else np.zeros(np.shape(B0)) for v in g[k]])
                  for k, B0 in (("GU", GU[0]), ("D", D[0]))})
    else:
        g.update({k: np.concatenate([v.ravel() for v in g[k] if v is not None]) for k in ("GU", "D")})
    return y, g, Zs, nb


@pytest.mark.parametrize("name", ["silu", "softcap"])
def test_fp64_f32_state_unaffected_vs_oracle(name):
    rng = np.random.default_rng(61)
    GU, gu, D, dv, x, rt = T1.make(rng)
    ybar = rng.standard_normal((x.shape[0], D.shape[1]))
    yo, go = T1.oracle(GU, gu, D, dv, x, rt, ybar, T1.ACT[name])
    y, g, Zs, nb = run(x, rt, GU, gu, D, dv, ybar, T1.ACT[name], False, "f32")
    assert np.abs(y - yo).max() < 1e-11 and Zs[0].dtype == np.float64
    for k in KEYS:
        assert np.abs(g[k] - go[k]).max() < 1e-11, k


@pytest.mark.parametrize("name", ["silu", "softcap"])
def test_state_bound_componentwise_every_cotangent(name):
    """fp64 arithmetic, state rn(Z - b) vs Z: the run difference IS Phi(Z^) - Phi(Z) (+ 1e-16 noise) -> <= B_k."""
    rng = np.random.default_rng(62)
    GU, gu, D, dv, x, rt = T1.make(rng)                   # non-divisible dims, >BM bucket, empty bucket, repeats, w=0
    ybar = rng.standard_normal((x.shape[0], D.shape[1]))
    act = T1.ACT[name]
    y0, g0, Zs, _ = run(x, rt, GU, gu, D, dv, ybar, act, False, "f32")
    y1, g1, S1, _ = run(x, rt, GU, gu, D, dv, ybar, act, False, "bf187")
    assert S1[0].dtype == np.uint16 and S1[-1] is None
    B = state_bound(Zs, eps_state(Zs, gu), x, rt.rows, rt.ops, rt.w, GU, D, ybar, act)
    assert np.array_equal(y0, y1) and np.array_equal(g0["dv"], g1["dv"])          # forward and d_bar untouched
    worst = 0.0
    for k in ("x", "w", "GU", "gu", "D"):
        diff = np.abs(g1[k] - g0[k])
        assert np.all(diff <= B[k] + 1e-12 * np.abs(g0[k]).max()), k
        worst = max(worst, float(np.max(diff / (B[k] + 1e-300))))
        assert np.linalg.norm(g1[k] - g0[k]) / np.linalg.norm(g0[k]) < U, k     # state term ~0.4-0.7 u
    assert worst > 0.1                                                           # bound is not vacuous
    assert np.all(g1["GU"][-1] == 0) and np.all(g1["gu"][-1] == 0)


@pytest.mark.parametrize("name", ["silu", "softcap"])
def test_theta_bound_vs_engine_bound(name):
    """THM-C6.2 on the binary32 engine state: eps_state <= THETA eps_z and B_k(eps_state) <= THETA B_k(eps_z)."""
    rng = np.random.default_rng(63)
    GU, gu, D, dv, x, rt = T1.make(rng)
    ybar = rng.standard_normal((x.shape[0], D.shape[1]))
    act = T1.ACT[name]
    _, _, Zs, _ = run(x, rt, GU, gu, D, dv, ybar, act, True, "f32")
    check_theta(Zs, x, rt, GU, gu, D, ybar, act)


def check_theta(Zs, x, rt, GU, gu, D, ybar, act):
    d = x.shape[1]
    gam = (d + 1) * U32 / (1 - (d + 1) * U32)
    c = 2 * U + U * U + gam * (1 + U) ** 2
    counts, order, off = C.csr(rt.ops, len(GU))
    ez = [None] * len(GU)
    for r in np.flatnonzero(counts):
        t = order[off[r]:off[r + 1]]
        ez[r] = c * (np.abs(x[rt.rows[t]]) @ np.abs(np.asarray(GU[r], float)).T + np.abs(gu[r]))  # THM-C1 Z bound
    es = eps_state(Zs, gu)
    for r in np.flatnonzero(counts):
        assert np.all(es[r] <= THETA * ez[r])
    Bs, Bz = (state_bound(Zs, e, x, rt.rows, rt.ops, rt.w, GU, D, ybar, act) for e in (es, ez))
    for k in ("x", "w", "GU", "gu", "D"):
        assert np.all(Bs[k] <= THETA * Bz[k] * (1 + 1e-12)), k


def production(rng, E, H, nexp):
    base = [rng.standard_normal((2 * H, H), dtype=np.float32) / np.float32(np.sqrt(H)) for _ in range(2)]
    Db = [rng.standard_normal((H, H), dtype=np.float32) / np.float32(np.sqrt(H)) for _ in range(2)]
    GU, D = [base[r % 2] for r in range(E)], [Db[r % 2] for r in range(E)]
    gu, dv = 0.3 * rng.standard_normal((E, 2 * H)), 0.3 * rng.standard_normal((E, H))
    ops = rng.choice(rng.choice(E, nexp, replace=False), size=24)
    ops[:2] = ops[0]                                                     # repeated route in row 0
    w = rng.standard_normal(24)
    w[3] = 0.0
    rt = T1.R.Routing(np.repeat(np.arange(6), 4), ops, w, 6, E)
    return GU, gu, D, dv, rng.standard_normal((6, H)), rt, rng.standard_normal((6, H))


@pytest.mark.parametrize("E,H,name", [(32, 2880, "silu"), (128, 4096, "softcap")])
def test_engine_production_width(E, H, name):
    """MEASURED: relative-L2 error of the bf187-state engine <= 2x the f32-state engine error (both vs binary64 impl),
    every cotangent; saved bytes exactly halved; y and d_bar bit-identical."""
    rng = np.random.default_rng(64 + H)
    GU, gu, D, dv, x, rt, ybar = production(rng, E, H, 2)
    act = T1.ACT[name]
    _, g64, _, _ = run(x, rt, GU, gu, D, dv, ybar, act, False, "f32", False)
    ya, ga, _, nba = run(x, rt, GU, gu, D, dv, ybar, act, True, "f32", False)
    yb, gb, Sb, nbb = run(x, rt, GU, gu, D, dv, ybar, act, True, "bf187", False)
    assert 2 * nbb == nba == 24 * 2 * H * 4 and np.array_equal(ya, yb) and np.array_equal(ga["dv"], gb["dv"])
    assert sum(s is None for s in Sb) == E - len(set(rt.ops.tolist()))
    rel = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(b)          # noqa: E731
    for k in ("x", "w", "G", "U", "g", "u", "D"):
        ea, eb = rel(ga[k], g64[k]), rel(gb[k], g64[k])
        assert eb <= 2 * ea and eb < 2 * U, (k, ea / U, eb / U)


@pytest.mark.parametrize("name,zc,spread", [("silu", -1.27846 / 1.3, 0.05), ("softcap", 5.0, 0.3)])
def test_coherent_gate_offset_refutes_measured_2x_but_bounds_hold(name, zc, spread):
    """Where it FAILS (MEASURED, hunter-w3 K3): gate offset carried by a sign-coherent G x (not by the bias, so the split
    cannot absorb it) at a point with |z phi''/phi'| >> 1 (SiLU phi' zero, softcap saturation): the engine Z error is
    ~sqrt(d) below eps_z while the state error is ~u'|z| -> G_bar, g_bar ratio > 2.  C6.1 and C6.2 still hold."""
    rng = np.random.default_rng(67)
    GU, gu, D, dv, x, rt, ybar = production(rng, 8, 256, 2)
    H, act = 256, dict(T1.ACT[name])
    cdir = rng.standard_normal(H)
    cdir /= np.linalg.norm(cdir)
    x = cdir + 0.02 * rng.standard_normal(x.shape) / np.sqrt(H)
    GU = [g.astype(np.float64) for g in GU]
    for g in GU:
        g[:H] = zc * cdir + spread * rng.standard_normal((H, H)) / np.sqrt(H)
    gu = gu.copy()
    gu[:, :H] = 0.0
    _, g0, Zs, _ = run(x, rt, GU, gu, D, dv, ybar, act, False, "f32")
    _, g1, _, _ = run(x, rt, GU, gu, D, dv, ybar, act, False, "bf187")
    B = state_bound(Zs, eps_state(Zs, gu), x, rt.rows, rt.ops, rt.w, GU, D, ybar, act)
    for k in ("x", "w", "GU", "gu", "D"):                                  # C6.1 PROVEN bound survives
        assert np.all(np.abs(g1[k] - g0[k]) <= B[k] + 1e-12 * np.abs(g0[k]).max()), k
    _, _, Ze, _ = run(x, rt, GU, gu, D, dv, ybar, act, True, "f32")
    check_theta(Ze, x, rt, GU, gu, D, ybar, act)                          # C6.2 PROVEN bound-vs-bound survives
    _, ga, _, _ = run(x, rt, GU, gu, D, dv, ybar, act, True, "f32")
    _, gb, _, _ = run(x, rt, GU, gu, D, dv, ybar, act, True, "bf187")
    rel = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(b)          # noqa: E731
    for k in ("G", "g"):                                                   # measured error-vs-error 2x FAILS here
        assert rel(gb[k], g0[k]) > 2 * rel(ga[k], g0[k]), k
    for k in ("x", "U", "u", "D"):                                         # ... but only on the gate halves
        assert rel(gb[k], g0[k]) <= 2 * rel(ga[k], g0[k]), k


def test_bf16_exact_operands_refutes_measured_2x_but_stays_in_engine_budget():
    """Where it FAILS (MEASURED): x, W, D, ybar, biases already (1,8,7)-exact -> the f32-state engine computes w_bar and
    [g_bar; u_bar] to binary32 accuracy, lean16 to ~u'/2: ratio >> 2, yet still < 2u (THM-C1 engine budget)."""
    rng = np.random.default_rng(65)
    q = lambda a: C.rn_1_8_7(a).astype(np.float64)                         # noqa: E731
    GU, gu, D, dv, x, rt = T1.make(rng, E=4, d=256, M=256, p=256, N=64, K=3)
    GU, gu, D, dv, x = q(GU), q(gu), q(D), q(dv), q(x)
    ybar = q(rng.standard_normal((x.shape[0], D.shape[1])))
    act = T1.ACT["silu"]
    _, g64, _, _ = run(x, rt, GU, gu, D, dv, ybar, act, False, "f32")
    _, ga, _, _ = run(x, rt, GU, gu, D, dv, ybar, act, True, "f32")
    _, gb, _, _ = run(x, rt, GU, gu, D, dv, ybar, act, True, "bf187")
    rel = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(b)          # noqa: E731
    for k in ("w", "gu"):
        assert rel(gb[k], g64[k]) > 100 * rel(ga[k], g64[k]) and rel(gb[k], g64[k]) < 2 * U, k
    for k in ("x", "GU", "D"):
        assert rel(gb[k], g64[k]) <= 2 * rel(ga[k], g64[k]) and rel(gb[k], g64[k]) < 2 * U, k


def test_lipschitz_constants():
    v = np.linspace(-40, 40, 800001)
    for name in ("silu", "softcap"):
        a = dict(T1.ACT[name])
        L1, L2, L3 = LIP[name](a)
        z = v / (a["beta"] if name == "silu" else 1 / a["tau"])
        f1, f2 = C._act(z, a)[1], d2(z, a)
        f3 = np.gradient(f2, z)
        for L, f in ((L1, f1), (L2, f2), (L3, f3)):
            assert np.abs(f).max() <= L * (1 + 1e-6) and np.abs(f).max() >= L * (1 - 1e-4)


def table(N, E, K, H):
    nnz, M = N * K, H
    conv, lean, lean16 = nnz * 3 * M * 4, nnz * 2 * M * 4, nnz * 2 * M * 2
    return dict(N=N, E=E, K=K, H=H, conv=conv, lean=lean, lean16=lean16, cut_vs_lean=1 - lean16 / lean,
                cut_vs_conv=1 - lean16 / conv, gemm_flop_delta=0, add_overhead=2 * M / (8 * M * H + 4 * M * H))


def test_saved_state_table_and_N1024_zero_regression():
    rows = [table(N, E, K, H) for N in (1024, 2048, 4096, 8192, 16384, 32768) for E in (32, 128) for K in (2, 4, 8)
            for H in (2880, 4096)]
    for r in rows:
        assert r["cut_vs_lean"] == 0.5 and abs(r["cut_vs_conv"] - 2 / 3) < 1e-15 and r["gemm_flop_delta"] == 0
        assert r["add_overhead"] < 6e-5                                   # one b re-add per saved scalar (backward)
    big = table(32768, 128, 4, 2880)
    assert (big["conv"], big["lean"], big["lean16"]) == (4529848320, 3019898880, 1509949440)
    rng = np.random.default_rng(66)                                       # actual impl bytes == table formula
    GU, gu, D, dv, x, rt = T1.make(rng)
    M, nnz = GU.shape[1] // 2, len(rt.rows)
    for sd, b in (("f32", 4), ("bf187", 2)):
        _, c = C.forward(x, rt.rows, rt.ops, rt.w, GU, gu, D, dv, engine=True, state_dtype=sd)
        assert sum(s.nbytes for s in c["saved"] if s is not None) == nnz * 2 * M * b
    _, c = C.forward(x, rt.rows, rt.ops, rt.w, GU, gu, D, dv, engine=True, state_dtype="bf187",
                     state_budget_bytes=nnz * 2 * M * 2 // 2)              # recompute planner uses 2-byte rows
    assert c["recomputed"] and sum(s.nbytes for s in c["saved"] if s is not None) <= nnz * 2 * M
    g = C.backward(c, rng.standard_normal((x.shape[0], D.shape[1])))
    assert all(np.isfinite(v).all() for k in KEYS for v in (g[k] if isinstance(g[k], list) else [g[k]]) if v is not None)
