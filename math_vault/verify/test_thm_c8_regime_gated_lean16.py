"""Gate-2 for THM-C8 (up-only / regime-gated lean16): tests impl/c1_packed_gated_bilinear.py state_dtype="up16"|"auto".

    OMP_NUM_THREADS=1 python -m pytest -q verify/test_thm_c8_regime_gated_lean16.py

up16: ZG kept exactly (engine dtype), rn_1_8_7(ZU - o) in 16 bits, o_j = u_j only if the split is entrywise better on every
row of column j, else 0 -> e_U <= (u' + 3u32)|ZU| + eta entrywise (cancellation-free).  THM-C8.1 (PROVEN): y, d_bar, U_bar,
u_bar do not move; every other cotangent moves exactly linearly in dZU (|dZbarG| <= (u'+3u32)|ZbarG|, |dH| <= (u'+3u32)|H|).
THM-C8.2 (PROVEN, first order): e_U <= RHO (eps_zU + c*|zu|), RHO = 0.25245 -> up16 <= 1.2525 B_eng on every key; 1.1x is
impossible (4-scalar example at 1.21 B_eng).  auto: per-row-max energy gate; e_auto <= max(e_C6, (u'+2u32)|Z|) entrywise.
"""
from __future__ import annotations

import inspect
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "impl")]
import c1_packed_gated_bilinear as C  # noqa: E402
import test_thm_c1_packed_gated_bilinear as T1  # noqa: E402  (C2 oracle, make, ACT)
import test_thm_c6_lean16_saved_state as T6  # noqa: E402  (state_bound = THM-C6.1, production)

U, U32, UP, ETA = 2.0 ** -8, 2.0 ** -24, 1.0 / 257, 2.0 ** -134
RHO, CSTAR = 0.25245, 2 * 2.0 ** -8 + 2.0 ** -16
SDS = ("f32", "bf187", "up16", "auto")
KEYS = ("y", "x", "w", "G", "U", "g", "u", "D", "d")
S13, SC17, SC01 = T1.ACT["silu"], T1.ACT["softcap"], dict(phi="softcap", beta=1.0, tau=0.1)
rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))  # noqa: E731


def split(y, g, E, M, dense):
    """Ten keys; dense (E, ...) arrays for small banks, else only the touched experts (production widths)."""
    GU, D0 = next(v for v in g["GU"] if v is not None), next(v for v in g["D"] if v is not None)
    ix = range(E) if dense else [r for r in range(E) if g["GU"][r] is not None]
    GUs = [g["GU"][r] if g["GU"][r] is not None else 0 * GU for r in ix]
    return dict(y=y, x=g["x"], w=g["w"], G=np.stack([v[:M] for v in GUs]), U=np.stack([v[M:] for v in GUs]),
                g=g["gu"][list(ix), :M], u=g["gu"][list(ix), M:], d=g["dv"][list(ix)],
                D=np.stack([g["D"][r] if g["D"][r] is not None else 0 * D0 for r in ix]))


def run(x, rt, GU, gu, D, dv, ybar, act, engine, sd, dense=True):
    y, c = C.forward(x, rt.rows, rt.ops, rt.w, GU, gu, D, dv, engine=engine, state_dtype=sd, **act)
    E, M = len(GU), GU[0].shape[0] // 2
    dt = np.float32 if engine else np.float64
    Zh = [None if s is None else s.copy() if not isinstance(s, tuple) and s.dtype != np.uint16 else
          C.dec_up(s, np.asarray(gu[r], dt), M, dt) for r, s in enumerate(c["saved"])]
    o0 = [None if not isinstance(s, tuple) else np.unpackbits(s[2], count=M) > 0 for s in c["saved"]]
    info = dict(Zh=Zh, gated=set(c["gated"]), bytes=C.state_bytes(c["saved"]), c=c, o0=o0)
    return split(y, C.backward(c, ybar), E, M, dense), info


def state_oracle(x, rt, GU, gu, D, dv, ybar, act, Zh):
    """Dense fp64 row-looped backward at a GIVEN decoded state (independent phi formulas, no tiles)."""
    E, M, (p, d) = len(GU), GU[0].shape[0] // 2, (D[0].shape[0], x.shape[1])
    o = dict(x=np.zeros(x.shape), w=np.zeros(len(rt.w)), G=np.zeros((E, M, d)), U=np.zeros((E, M, d)),
             g=np.zeros((E, M)), u=np.zeros((E, M)), D=np.zeros((E, p, M)), d=np.zeros((E, p)))
    counts, order, off = C.csr(rt.ops, E)
    for r in np.flatnonzero(counts):
        for k, t in enumerate(order[off[r]:off[r + 1]]):
            i, wt, z = rt.rows[t], rt.w[t], np.asarray(Zh[r][k], float)
            zg, zu = z[:M], z[M:]
            if act["phi"] == "silu":
                s = 1 / (1 + np.exp(-act["beta"] * zg))
                f, df = zg * s, s * (1 + act["beta"] * zg * (1 - s))
            else:
                th = np.tanh(zg / act["tau"])
                f, df = act["tau"] * th, 1 - th * th
            hb0 = ybar[i] @ np.asarray(D[r], float)
            zgb, zub = wt * hb0 * df * zu, wt * hb0 * f
            o["w"][t] = hb0 @ (f * zu) + ybar[i] @ dv[r]
            o["D"][r] += wt * np.outer(ybar[i], f * zu)
            o["d"][r] += wt * ybar[i]
            o["g"][r] += zgb
            o["u"][r] += zub
            o["G"][r] += np.outer(zgb, x[i])
            o["U"][r] += np.outer(zub, x[i])
            o["x"][i] += zgb @ np.asarray(GU[r], float)[:M] + zub @ np.asarray(GU[r], float)[M:]
    return o


def eps_up(Zh, gu, gated, M, o0=None):
    """Perturbation per bucket: C6 [e_G | e_U]; gated: e_G = 0; up columns with o_j = 0 (no split): e_U = (u' + 2u32)|ZU|
    + eta (fp64 mode rounds to binary32 first; engine mode: u'|ZU| + eta)."""
    out = []
    for r, z in enumerate(Zh):
        if z is None:
            out.append(None)
            continue
        e = (UP + 2 * U32) * np.abs(z - gu[r]) + U32 * np.abs(z) + ETA
        if r in gated:
            e[:, :M] = 0.0
        if o0 is not None and o0[r] is not None:
            e[:, M:][:, o0[r]] = (UP + 2 * U32) * np.abs(z[:, M:][:, o0[r]]) + ETA
        out.append(e)
    return out


def bound_keys(B, M):
    return dict(x=B["x"], w=B["w"], G=B["GU"][:, :M], U=B["GU"][:, M:], g=B["gu"][:, :M], u=B["gu"][:, M:],
                D=B["D"], d=0 * B["dv"])


def coherent(act, zc, spread, H=256, E=8, seed=67, sel=None):
    """Hunter C6-K3 family: x = c + noise, gate rows G_j = z* c + spread (sign-coherent offset in Gx), gate bias 0."""
    rng = np.random.default_rng(seed)
    GU, gu, D, dv, x, rt, ybar = T6.production(rng, E, H, 2)
    cd = rng.standard_normal(H)
    cd /= np.linalg.norm(cd)
    x = cd + 0.02 * rng.standard_normal(x.shape) / np.sqrt(H)
    GU = [g.astype(np.float64) for g in GU]
    for r, g in enumerate(GU):
        if sel is None or r in sel:
            GU[r] = g.copy()
            GU[r][:H] = zc * cd + spread * rng.standard_normal((H, H)) / np.sqrt(H)
    gu = gu.copy()
    gu[:, :H] = 0.0
    return GU, gu, D, dv, x, rt, ybar


def coherent_first(act, zc, spread, H, E, seed):
    """Only the first touched expert gets the coherent gate offset (mixed gated / ungated buckets)."""
    rng = np.random.default_rng(seed)
    first = int(T6.production(rng, E, H, 2)[5].ops[0])
    return coherent(act, zc, spread, H=H, E=E, seed=seed, sel={first}), first


@pytest.mark.parametrize("name", ["silu", "softcap"])
def test_fp64_parity_every_state_dtype(name):
    """binary64: f32 state == C2 oracle; EVERY state_dtype == dense oracle at its decoded state (< 1e-11, all keys);
    y, d_bar (all) and U_bar, u_bar (up16) bit-identical to the f32 state; non-divisible dims, >BM bucket, empty
    bucket, repeated routes, w = 0."""
    rng = np.random.default_rng(81)
    GU, gu, D, dv, x, rt = T1.make(rng)
    ybar = rng.standard_normal((x.shape[0], D.shape[1]))
    act, (E, M2, _) = T1.ACT[name], GU.shape
    yo, go = T1.oracle(GU, gu, D, dv, x, rt, ybar, act)
    base, _ = run(x, rt, GU, gu, D, dv, ybar, act, False, "f32")
    for k, v in dict(x="x", w="w", D="D", d="dv").items():
        assert np.abs(base[k] - go[v]).max() < 1e-11, k
    assert np.abs(base["y"] - yo).max() < 1e-11 and np.abs(np.concatenate([base["G"], base["U"]], 1) - go["GU"]).max() < 1e-11
    for sd in SDS:
        g, info = run(x, rt, GU, gu, D, dv, ybar, act, False, sd)
        o = state_oracle(x, rt, GU, gu, D, dv, ybar, act, info["Zh"])
        for k in KEYS[1:]:
            assert np.abs(g[k] - o[k]).max() < 1e-11 * max(1.0, np.abs(o[k]).max()), (sd, k)
        assert np.array_equal(g["y"], base["y"]) and np.array_equal(g["d"], base["d"]), sd
        if sd == "up16":
            assert np.array_equal(g["U"], base["U"]) and np.array_equal(g["u"], base["u"])
        assert np.all(g["G"][-1] == 0) and np.all(g["g"][-1] == 0) and info["c"]["saved"][-1] is None


@pytest.mark.parametrize("name", ["silu", "softcap"])
def test_componentwise_bounds_all_keys_and_auto_below_c6(name):
    """THM-C8.1 / C6.1 in fp64 (run difference IS Phi(Zhat) - Phi(Z)): |delta_k| <= B_k(eps) on all keys, B = 0 on
    y, d, U, u for up16 (exact equality); auto mixes exact / 16-bit gate halves per bucket; up halves are relative
    (e_U <= (u'+3u32)|ZU|) and B_auto <= B_C6.1(max(e_C6, e_rel)) componentwise."""
    rng = np.random.default_rng(82)
    GU, gu, D, dv, x, rt = T1.make(rng)
    act, M = T1.ACT[name], GU.shape[1] // 2
    x[:, 0] = 1.0                                       # bucket 2: offset carried by G x (not the bias) -> gated
    GU[2, :M, 1:] *= 0.01
    GU[2, :M, 0], gu[2, :M] = (-1.27846 / act["beta"] if name == "silu" else 5.0), 0.0
    gu[1, :M] = 6.0 if name == "silu" else 3.0          # bucket 1: bias-carried offset: benign after the split
    ybar = rng.standard_normal((x.shape[0], D.shape[1]))
    g0, i0 = run(x, rt, GU, gu, D, dv, ybar, act, False, "f32")
    ec6 = eps_up(i0["Zh"], gu, set(), M)
    emax = [None if e is None else np.concatenate([e[:, :M], np.maximum(e[:, M:], (UP + 2 * U32) *
            np.abs(z[:, M:]) + ETA)], 1) for e, z in zip(ec6, i0["Zh"])]           # max(C6, relative) per entry
    Bmax = bound_keys(T6.state_bound(i0["Zh"], emax, x, rt.rows, rt.ops, rt.w, GU, D, ybar, act), M)
    for sd in ("up16", "auto", "bf187"):
        g1, i1 = run(x, rt, GU, gu, D, dv, ybar, act, False, sd)
        e1 = eps_up(i0["Zh"], gu, i1["gated"], M, i1["o0"])
        B = bound_keys(T6.state_bound(i0["Zh"], e1, x, rt.rows, rt.ops, rt.w, GU, D, ybar, act), M)
        for r, (e, z) in enumerate(zip(e1, i0["Zh"])):
            if e is not None and sd != "bf187":                               # cancellation-free up half
                assert np.all(e[:, M:] <= (UP + 3 * U32) * np.abs(z[:, M:]) + ETA) and np.all(e <= emax[r]), r
        worst = 0.0
        for k in KEYS[1:]:
            diff = np.abs(g1[k] - g0[k])
            assert np.all(diff <= B[k] + 1e-12 * np.abs(g0[k]).max()), (sd, k)
            assert np.all(B[k] <= Bmax[k] * (1 + 1e-12)), (sd, k)          # <= C6.1 at max(e_C6, e_rel) (monotone)
            worst = max(worst, float(np.max(diff / (B[k] + 1e-300))) if B[k].max() > 0 else 0.0)
        assert worst > 0.05 and np.array_equal(g1["y"], g0["y"]), sd        # bound not vacuous; forward untouched
        if sd != "bf187":
            exact = ("U", "u") if sd == "up16" else ()
            for k in exact:
                assert np.array_equal(g1[k], g0[k]) and B[k].max() == 0, k
    assert run(x, rt, GU, gu, D, dv, ybar, act, False, "auto")[1]["gated"] == {2}


def test_rho_per_entry_extreme_ranges_and_1p1_refuted():
    """THM-C8.2 on the binary32 engine: |ZU^ - ZU| <= e_U = (u'+3u32)|ZU| + eta <= RHO (eps_zU + c*|zu|) entrywise over
    2^+-30 dynamic range, bias cancellation (zu ~ 0), coherent rows; 4-scalar construction: f32 <= B_eng, up16 = 1.21
    B_eng > 1.1 B_eng (1.1x refuted)."""
    rng = np.random.default_rng(83)
    for scale, cancel in ((2.0 ** -30, False), (1.0, True), (2.0 ** 30, False), (1.0, False)):
        GU, gu, D, dv, x, rt = T1.make(rng, E=3, d=70, M=40, p=20, N=50, K=2)
        x = scale * (np.abs(x) if cancel else x)
        M = GU.shape[1] // 2
        if cancel:                                       # u = -mean(U x) -> zu ~ 0 for coherent rows
            GU = np.abs(GU)
            gu[:, M:] = -np.einsum("emd,d->em", GU[:, M:], x.mean(0))
        _, c = C.forward(x, rt.rows, rt.ops, rt.w, GU, gu, D, dv, engine=True, state_dtype="up16", **S13)
        _, c0 = C.forward(x, rt.rows, rt.ops, rt.w, GU, gu, D, dv, engine=True, state_dtype="f32", **S13)
        counts, order, off = C.csr(rt.ops, len(GU))
        d = x.shape[1]
        cc = 2 * U + U * U + (d + 1) * U32 / (1 - (d + 1) * U32) * (1 + U) ** 2
        for r in np.flatnonzero(counts):
            t = order[off[r]:off[r + 1]]
            Ux = x[rt.rows[t]] @ GU[r][M:].T
            zu, ez = Ux + gu[r][M:], cc * (np.abs(x[rt.rows[t]]) @ np.abs(GU[r][M:]).T + np.abs(gu[r][M:]))
            Z = c0["saved"][r][:, M:].astype(np.float64)                     # binary32 engine ZU
            zs = C.dec_up(c["saved"][r], np.float32(gu[r]), M, np.float32)[:, M:].astype(np.float64)
            eU = (UP + 3 * U32) * np.abs(Z) + ETA                               # THM-C8 relative up half
            assert np.all(np.abs(zs - Z) <= eU)
            assert np.all(eU <= RHO * (ez + CSTAR * np.abs(zu)) + ETA)
    lo = lambda k: 1 + (k - 2.0 ** -12) / 128            # noqa: E731  (rounds down to (1,8,7) by ~u')
    x, GU, gu = np.array([[lo(.5), lo(.5)]]), [np.array([[0, 0], [lo(.5), lo(1.5)]])], np.zeros((1, 2))
    D, dv, yb = [np.array([[lo(.5)]])], np.zeros((1, 1)), np.array([[lo(.5)]])
    gb = {}
    for eng, sd in ((False, "f32"), (True, "f32"), (True, "up16")):
        _, c = C.forward(x, [0], [0], np.ones(1), GU, gu, D, dv, engine=eng, state_dtype=sd, phi="silu", beta=1.0)
        gb[eng, sd] = float(C.backward(c, yb)["gu"][0, 0])
    c, cp = 2 * U + U * U + 3 * U32 / (1 - 3 * U32) * (1 + U) ** 2, 2 * U + U * U + U32 / (1 - U32) * (1 + U) ** 2
    zu, h = float(GU[0][1] @ x[0]), lo(.5) ** 2           # |U||x| = zu, P = |Ybar||D| = h; G = g = 0: no gate channel
    B = 0.5 * (h * c * zu + cp * h * zu) * (1 + c) * (1 + cp) + 16 * U32 * abs(gb[False, "f32"])
    ea, eb = (abs(gb[True, s] - gb[False, "f32"]) / B for s in ("f32", "up16"))
    assert 0.9 < ea <= 1.0 and 1.2 < eb <= 1 + RHO                       # B_eng valid & tight; 1.1x refuted; RHO holds


@pytest.mark.parametrize("name,act,zc,spread", [("silu_phi'0", S13, -1.27846 / 1.3, 0.05), ("softcap_z/tau~3", SC17, 5.0, 0.3),
                                                ("softcap_tau0.1", SC01, 0.3, 0.02), ("silu_v-6", S13, -6 / 1.3, 0.05)])
def test_c6k3_constructions_up16_and_auto_within_2x(name, act, zc, spread):
    """MEASURED: on the C6-K3 family (and the new SiLU v = -6 point, where bf187 fails on EVERY key) up16 and auto stay
    <= 1.25x the f32-state error on all keys; bf187 still fails (> 2x and > 2u on G/g); auto gates every bucket; a
    pointwise 'fraction with kappa_phi' > 8' gate would NOT fire on softcap z/tau ~ 3 or SiLU v = -6 (kill C8-K2)."""
    GU, gu, D, dv, x, rt, ybar = coherent(act, zc, spread)
    r64, _ = run(x, rt, GU, gu, D, dv, ybar, act, False, "f32", False)
    e = {sd: run(x, rt, GU, gu, D, dv, ybar, act, True, sd, False) for sd in SDS}
    err = {sd: {k: rel(e[sd][0][k], r64[k]) for k in KEYS[1:-1]} for sd in SDS}
    for sd in ("up16", "auto"):
        for k in err[sd]:
            assert err[sd][k] <= 1.25 * err["f32"][k], (sd, k, err[sd][k] / err["f32"][k])
    assert e["auto"][1]["gated"] == set(int(r) for r in np.unique(rt.ops))
    assert max(err["bf187"]["G"] / err["f32"]["G"], err["bf187"]["g"] / err["f32"]["g"]) > 2.0
    assert max(err["bf187"]["G"], err["bf187"]["g"]) > 2 * U
    zg = e["f32"][1]["Zh"][int(rt.ops[0])][:, :256].astype(float)
    kap = np.abs(zg * T6.d2(zg, act) / C._act(zg, act)[1])
    assert np.mean(kap > 8) > 0.99 if name == "silu_phi'0" else np.mean(kap > 8) < 0.01   # median kappa 4.8-6.0


@pytest.mark.parametrize("E,H,act", [(32, 2880, S13), (128, 4096, SC17)])
def test_production_width_generic_auto_full_cut(E, H, act):
    """Generic production data (one touched expert, 24 routed entries incl. a repeated route and w = 0): auto gates
    nothing (lean16 bytes, 50% below C1-lean); up16 <= 2x the f32-state engine error and < 2u (or <= 1.5x where
    f32 itself is above 2u) on every key; U/u/y/d bit-identical to f32 state; bytes per entry 8H / 6H / 4H."""
    rng = np.random.default_rng(84 + H)
    GU, gu, D, dv, x, rt, ybar = T6.production(rng, E, H, 1)
    r64, _ = run(x, rt, GU, gu, D, dv, ybar, act, False, "f32", False)
    res = {sd: run(x, rt, GU, gu, D, dv, ybar, act, True, sd, False) for sd in ("f32", "up16", "auto")}
    nnz = len(rt.rows)
    mask = -(-H // 8) * len(np.unique(rt.ops))                             # 1 offset bit per up column per bucket
    assert res["auto"][1]["gated"] == set() and res["auto"][1]["bytes"] == nnz * 4 * H + mask
    assert res["up16"][1]["bytes"] == nnz * 6 * H + mask and res["f32"][1]["bytes"] == nnz * 8 * H
    for k in ("y", "U", "u", "d"):
        assert np.array_equal(res["up16"][0][k], res["f32"][0][k]), k
    for k in KEYS[1:-1]:
        ea, eb = rel(res["f32"][0][k], r64[k]), rel(res["up16"][0][k], r64[k])
        assert eb <= 2 * ea and (eb < 2 * U or eb <= 1.5 * ea), (k, ea / U, eb / U)   # f32 itself > 2u on w


def test_auto_is_bitwise_bf187_or_up16_per_bucket_and_no_tile_branch():
    """auto == up16 on gated buckets (bitwise); on ungated ones gate half == bf187 and up half == up16 (== bf187 on the
    split columns); recompute planner honoured; the K1 tile loop has only static-flag branches (want_h, q is None)."""
    (GU, gu, D, dv, x, rt, ybar), first = coherent_first(S13, -1.27846 / 1.3, 0.05, 128, 6, 85)
    ops = np.unique(rt.ops)
    ga, ia = run(x, rt, GU, gu, D, dv, ybar, S13, True, "auto")
    gb, ib = run(x, rt, GU, gu, D, dv, ybar, S13, True, "bf187")
    gc, ic = run(x, rt, GU, gu, D, dv, ybar, S13, True, "up16")
    assert ia["gated"] == {first} and len(ops) == 2
    for r in ops:                    # gate half: up16 (gated) or bf187; up half: the shared per-column offset rule
        assert np.array_equal(ia["Zh"][r][:, :128], (ic if r in ia["gated"] else ib)["Zh"][r][:, :128])
        assert np.array_equal(ia["Zh"][r][:, 128:], ic["Zh"][r][:, 128:])
        assert np.array_equal(ib["Zh"][r][:, 128:][:, ~ia["o0"][r]], ia["Zh"][r][:, 128:][:, ~ia["o0"][r]])
    for k in ("G", "U", "g", "u", "D"):
        assert np.array_equal(ga[k][first], gc[k][first]), k
    nnz, M = len(rt.rows), 128
    _, c = C.forward(x, rt.rows, rt.ops, rt.w, GU, gu, D, dv, engine=True, state_dtype="auto",
                     state_budget_bytes=nnz * 6 * M // 2, **S13)
    assert c["recomputed"] and C.state_bytes(c["saved"]) <= nnz * 6 * M // 2
    assert all(np.isfinite(v).all() for v in C.backward(c, ybar)["GU"] if v is not None)
    src = inspect.getsource(C._k1).split("\n")
    assert [s.split("#")[0].strip() for s in src if s.strip().startswith("if ")] == ["if want_h:", "if q is not None:"]


def table(N, K, H, gated_frac=0.0, E=128):
    nnz, mask = N * K, min(E, N * K) * -(-H // 8)                         # offset bits: <= E buckets x H/8 bytes
    conv, lean, lean16, up16 = nnz * 12 * H, nnz * 8 * H, nnz * 4 * H, nnz * 6 * H + mask
    auto = lean16 + mask + gated_frac * (up16 - lean16 - mask)
    return dict(conv=conv, lean=lean, lean16=lean16, up16=up16, auto=auto, gemm_flop_delta=0,
                gate_flops_rel=24 * H / (18 * H * H))    # auto only: ~24 epilogue FLOPs per gate scalar vs 18MH GEMM


def test_saved_bytes_table_and_N1024_zero_regression():
    for N in (1024, 2048, 4096, 8192, 16384, 32768):
        for K in (2, 4, 8):
            for H in (2880, 4096):
                t = table(N, K, H)
                assert 0.249 <= 1 - t["up16"] / t["lean"] < 0.25 and 0.499 <= 1 - t["up16"] / t["conv"] < 0.5
                assert 0.499 <= 1 - t["auto"] / t["lean"] < 0.5 and 2 / 3 - 1e-3 <= 1 - t["auto"] / t["conv"]
                assert t["gemm_flop_delta"] == 0 and t["gate_flops_rel"] < 4.7e-4
                assert table(N, K, H, 1.0)["auto"] == t["up16"]
    assert table(32768, 4, 2880)["up16"] == 2264924160 + 128 * 360 and table(1024, 2, 4096)["auto"] == 33554432 + 65536
    rng = np.random.default_rng(86)
    GU, gu, D, dv, x, rt = T1.make(rng)
    M, nnz = GU.shape[1] // 2, len(rt.rows)
    for sd, b in (("f32", 8), ("bf187", 4), ("up16", 6), ("auto", 4)):
        _, c = C.forward(x, rt.rows, rt.ops, rt.w, GU, gu, D, dv, engine=True, state_dtype=sd)
        mask = -(-M // 8) * int(np.count_nonzero(np.bincount(rt.ops))) if sd in ("up16", "auto") else 0
        assert C.state_bytes(c["saved"]) == nnz * b * M + mask, sd


def hunter_base(seed, E=2, d=128, n=64):
    rng = np.random.default_rng(seed)
    GU = [rng.standard_normal((2 * d, d)) / np.sqrt(d) for _ in range(E)]
    D = [rng.standard_normal((d, d)) / np.sqrt(d) for _ in range(E)]
    gu, dv, N = 0.3 * rng.standard_normal((E, 2 * d)), 0.3 * rng.standard_normal((E, d)), n * E
    rt = T1.R.Routing(np.arange(N), np.repeat(np.arange(E), n), rng.uniform(0.2, 1.0, N), N, E)
    c = rng.standard_normal(d)
    return rng, GU, gu, D, dv, rng.standard_normal((N, d)), rt, rng.standard_normal((N, d)), c / np.linalg.norm(c)


@pytest.mark.parametrize("case,act,zc,frac", [("up_bias_cancel", S13, 0, 0), ("up_bias_cancel_carried_row", S13, 0, 0),
                                              ("minority_rows_heavy_ybar", S13, -1.27846 / 1.3, 0.1),
                                              ("minority_rows_heavy_ybar", S13, -1.27846 / 1.3, 0.3),
                                              ("minority_rows_heavy_ybar", SC17, 5.0, 0.2)])
def test_hunter_w4_constructions(case, act, zc, frac):
    """MEASURED (hunter wave 4, kills of the first C8 version): (a) a learned up bias cancelling a shared activation
    direction (U_j = 4c + noise, u = -4): rn(ZU - u) had relative error ~ (4/|zu|) u' (7x); the per-column offset rule
    stores rn(ZU) there.  (b) 10% of a bucket's rows at the SiLU phi' zero with 1000x larger ybar: the pooled gate
    missed them (g_bar 4.4x); the per-row-max gate fires.  (c) = (a) plus one bias-carried row per bucket (x _|_ c, hunter
    K3b): it defeated a 'no split only if better on every row' rule (G_bar 7.1-7.3x).  up16 and auto <= 2x on every key
    (worst measured 1.57x: w_bar of the carried row, relative u' where the f32 state is near-exact; bf187 > 2x)."""
    rng, GU, gu, D, dv, x, rt, ybar, c = hunter_base(3 if case.startswith("minority") else 2)
    d = x.shape[1]
    if case.startswith("up_bias_cancel"):
        x[:] = c + 0.0125 * rng.standard_normal(x.shape)
        for g in GU:
            g[d:] = 4.0 * c + 0.3 * rng.standard_normal((d, d)) / np.sqrt(d)
        gu[:, d:] = -4.0
        if case.endswith("carried_row"):                  # hunter K3b: one row per bucket with x _|_ c (zu ~ u)
            for e in np.unique(rt.ops):
                i = np.flatnonzero(rt.ops == e)[0]
                x[i] = rng.standard_normal(d)
                x[i] -= (x[i] @ c) * c
    else:
        bad = np.zeros(len(rt.ops), bool)
        for e in np.unique(rt.ops):
            idx = np.flatnonzero(rt.ops == e)
            bad[idx[:int(round(frac * len(idx)))]] = True
        x[bad] = c + 0.02 * rng.standard_normal((bad.sum(), d)) / np.sqrt(d)
        x[~bad] -= np.outer(x[~bad] @ c, c)
        for g in GU:
            g[:d] = zc * c + 0.05 * rng.standard_normal((d, d)) / np.sqrt(d) + rng.standard_normal((d, d)) / np.sqrt(d)
        gu[:, :d] = 0.0
        ybar[bad] *= 1e3
    r64, _ = run(x, rt, GU, gu, D, dv, ybar, act, False, "f32", False)
    e = {sd: run(x, rt, GU, gu, D, dv, ybar, act, True, sd, False) for sd in SDS}
    err = {sd: {k: rel(e[sd][0][k], r64[k]) for k in KEYS[1:-1]} for sd in SDS}
    for sd in ("up16", "auto"):
        for k in err[sd]:
            assert err[sd][k] <= 2.0 * err["f32"][k], (case, sd, k, err[sd][k] / err["f32"][k])   # measured <= 1.57
    assert max(err["bf187"][k] / err["f32"][k] for k in err["bf187"]) > 2.0
    if case.startswith("up_bias_cancel"):
        assert all(o.all() for o in e["up16"][1]["o0"] if o is not None)          # rn(ZU): no split in every column
    else:
        assert e["auto"][1]["gated"] == {0, 1}


def c8k4(d=1024, M=256, n=128, nbad=13, s=100.0, J=7, E=2, seed=0):
    """Kill C8-K4 (hunter wave 5, kills/wave5_hunter/break_C8_K3c.py): 13 repeated-token rows x_t = c per bucket; gate row
    J = z0 c + spread with z0 the SiLU phi'-zero on a (1,8,7) midpoint (coherent Gx), up row J = zu_J c (midpoint); every
    other gate/up row _|_ c (bias-carried: A = 0), zu_J sized so the row statistic q0/q1 = 1.99 < 2.25 (ungated);
    ybar_t = s D_J with orthonormal D, so Hbar0_t = s e_J: the row's whole cotangent sits on the phi'-zero column."""
    v, mid = -1.28, lambda q: (np.floor(q / 2.0 ** (np.floor(np.log2(q)) - 7) - .5) + .5) * 2.0 ** (np.floor(np.log2(q)) - 7)
    for _ in range(40):                                  # Newton on phi'(v) = s(1 + v(1 - s)) = 0 (beta = 1)
        sg = 1 / (1 + np.exp(-v))
        v -= sg * (1 + v * (1 - sg)) / (sg * (1 - sg) * (2 + v * (1 - 2 * sg)))
    z0 = -mid(-v)
    act, rng = dict(phi="silu", beta=v / z0, tau=1.0), np.random.default_rng(seed)
    c = rng.standard_normal(d)
    c /= np.linalg.norm(c)
    P, GU, gu, D = np.eye(d) - np.outer(c, c), [], np.zeros((E, 2 * M)), []
    for r in range(E):
        G, Uu = (rng.standard_normal((M, d)) / np.sqrt(d) @ P for _ in range(2))
        G[J] = z0 * c + 0.3 * rng.standard_normal(d) / np.sqrt(d) @ P
        gu[r, :M], gu[r, M:] = rng.standard_normal(M), 0.3 * rng.standard_normal(M)
        gu[r, J] = gu[r, M + J] = 0.0
        zg, zu = G @ c + gu[r, :M], Uu @ c + gu[r, M:]
        f, df = C._act(zg, act)
        a2, m = (C._d2(zg, act) * (G @ c)) ** 2, np.arange(M) != J
        Uu[J] = mid(np.sqrt((2.0 * np.sum((df * zu)[m] ** 2) - np.sum((a2 * zu * zu)[m])) / a2[J])) * c
        GU.append(np.concatenate([G, Uu]))
        D.append(np.linalg.qr(rng.standard_normal((d, M)))[0])
    N, ops = n * E, np.repeat(np.arange(E), n)
    x, bad = rng.standard_normal((N, d)), np.concatenate([np.flatnonzero(ops == r)[:nbad] for r in range(E)])
    x[bad] = c
    ybar = rng.standard_normal((N, d))
    ybar[bad] = s * np.stack([D[ops[t]][:, J] for t in bad])
    rt = T1.R.Routing(np.arange(N), ops, rng.uniform(0.2, 1.0, N), N, E)
    return GU, gu, D, 0.3 * rng.standard_normal((E, d)), x, rt, ybar, act


def test_c8k4_column_structured_ybar_proven_bounds_hold_measured_2x_does_not():
    """Kill C8-K4: the PROVEN bounds hold entrywise (fp64 state channel: up16 = C8.1 form, attained on w_bar within 2x
    here and to 0.99995 at d = 2880; auto <= C6.1(e_S) <= C6.1(max(e_C6, e_rel)) = C8.3).  The MEASURED ratio to f32 is not a
    guarantee under column-structured ybar: auto (ungated) g_bar > 10x, up16 w_bar > 2x (one rounding of zu_J at a
    midpoint vs a coherent f32 error); up16 keeps G, U, g, u, x at the f32 level."""
    GU, gu, D, dv, x, rt, ybar, act = c8k4()
    M = GU[0].shape[0] // 2
    g0, i0 = run(x, rt, GU, gu, D, dv, ybar, act, False, "f32")
    ec6 = eps_up(i0["Zh"], gu, set(), M)
    emax = [np.concatenate([e[:, :M], np.maximum(e[:, M:], (UP + 2 * U32) * np.abs(z[:, M:]) + ETA)], 1)
            for e, z in zip(ec6, i0["Zh"])]
    Bmax = bound_keys(T6.state_bound(i0["Zh"], emax, x, rt.rows, rt.ops, rt.w, GU, D, ybar, act), M)
    for sd in ("up16", "auto"):
        g1, i1 = run(x, rt, GU, gu, D, dv, ybar, act, False, sd)
        B = bound_keys(T6.state_bound(i0["Zh"], eps_up(i0["Zh"], gu, i1["gated"], M, i1["o0"]), x, rt.rows, rt.ops, rt.w,
                                      GU, D, ybar, act), M)
        for k in KEYS[1:]:
            diff = np.abs(g1[k] - g0[k])
            assert np.all(diff <= B[k] + 1e-12 * np.abs(g0[k]).max()) and np.all(B[k] <= Bmax[k] * (1 + 1e-12)), (sd, k)
        if sd == "up16":      # C8.1 attained within 2x (0.52 here: zu_J high in its binade; 0.977 seed 1, 0.99995 d=2880)
            assert np.max(np.abs(g1["w"] - g0["w"]) / B["w"]) > 0.5
    r64, _ = run(x, rt, GU, gu, D, dv, ybar, act, False, "f32", False)
    e = {sd: run(x, rt, GU, gu, D, dv, ybar, act, True, sd, False) for sd in ("f32", "up16", "auto")}
    err = {sd: {k: rel(e[sd][0][k], r64[k]) for k in KEYS[1:-1]} for sd in e}
    assert e["auto"][1]["gated"] == set() and e["up16"][1]["gated"] == {0, 1}
    assert err["auto"]["g"] > 10 * err["f32"]["g"] and err["auto"]["g"] > 10 * U      # measured 2x broken (auto)
    assert 2 * err["f32"]["w"] < err["up16"]["w"] < U                                  # broken (up16), still < 1u
    for k in ("x", "G", "U", "g", "u"):
        assert err["up16"][k] <= 1.2 * err["f32"][k], k
