"""D3 gate 4: impl/d3_shard_protocols.py against a dense single-node binary64 oracle.  Run: pytest -q this file."""
import json
import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "impl"), os.path.join(ROOT, "verify")]
import d3_shard_protocols as D             # noqa: E402
from float_formats import rn_1_8_7         # noqa: E402

GATE3_JSON = os.path.join(ROOT, "benchmarks", "d3_shard", "gate3_impl.json")
U32 = 2.0 ** -24
NAMES = ["ce", "ce_valall", "kl", "rkl", "chi2", "tsallis", "meanpen", "jsd"]


# ------------------------------------------------------------------ dense binary64 oracle (independent formulas)
def _lse(z):
    m = np.max(z, axis=1, keepdims=True)
    return m + np.log(np.sum(np.exp(z - m), axis=1, keepdims=True))


def oracle(name, ux, uy, tau, t=None, lam=0.3, alpha=0.7):
    cap = (lambda u: u) if tau is None else (lambda u: tau * np.tanh(u / tau))
    jac = (lambda z: 1.0) if tau is None else (lambda z: 1.0 - (z / tau) ** 2)
    zx, zy = cap(ux), cap(uy)
    lp, lq = zx - _lse(zx), zy - _lse(zy)
    p, q = np.exp(lp), np.exp(lq)
    N, M = zx.shape
    gy = np.zeros_like(zx)
    if name.startswith("ce"):
        act, tt = t >= 0, np.where(t >= 0, t, 0)
        v = np.where(act, _lse(zx)[:, 0] - zx[np.arange(N), tt], 0.0)
        oh = np.zeros_like(zx)
        oh[np.arange(N), tt] = 1.0
        gx = (p - oh) * act[:, None]
    elif name == "kl":
        v = np.sum(p * (lp - lq), 1)
        gx, gy = p * (lp - lq - v[:, None]), q - p
    elif name == "rkl":
        v = np.sum(q * (lq - lp), 1)
        gx, gy = p - q, q * (lq - lp - v[:, None])
    elif name in ("chi2", "tsallis"):
        a = 2.0 if name == "chi2" else alpha
        e = a * lp + (1 - a) * lq
        L = _lse(e)
        r, d = np.exp(e - L), np.exp(L) / (a - 1)
        v = np.expm1(L[:, 0]) / (a - 1)
        gx, gy = a * d * (r - p), (1 - a) * d * (r - q)
    elif name == "jsd":
        lm = np.logaddexp(math.log(lam) + lp, math.log1p(-lam) + lq)
        Kp, Kq = np.sum(p * (lp - lm), 1, keepdims=True), np.sum(q * (lq - lm), 1, keepdims=True)
        v = (lam * Kp + (1 - lam) * Kq)[:, 0]
        gx, gy = lam * p * (lp - lm - Kp), (1 - lam) * q * (lq - lm - Kq)
    elif name == "meanpen":
        m = zx.sum(1) / M
        v, gx = m * m, np.broadcast_to(2 * m[:, None] / M, zx.shape)
    return v, gx * jac(zx), gy * jac(zy)


def mk(name, t=None, lam=0.3, alpha=0.7):
    if name.startswith("ce"):
        return D.make("ce", target=t, value_everywhere=name == "ce_valall")
    return {"jsd": lambda: D.make("jsd", lam=lam), "tsallis": lambda: D.make("tsallis", alpha=alpha)}.get(
        name, lambda: D.make(name))()


def split(a, bounds):
    return [a[:, bounds[s]:bounds[s + 1]] for s in range(len(bounds) - 1)]


def bounds_for(M, P, kind):
    if kind == "even":
        return [(s * M) // P for s in range(P + 1)]
    b = sorted(np.random.default_rng(M * 7 + P).integers(0, M + 1, P - 1).tolist())
    return [0] + ([b[0], b[0]] + b[2:] if P > 2 else b) + [M]          # forces an empty shard (P > 2)


def check(name, ux, uy, tau, t, P, kind="even", blk=64, tol=1e-11):
    M = ux.shape[1]
    b = bounds_for(M, P, kind)
    v, gx, gy, log = D.run(mk(name, t), split(ux, b), split(uy, b), tau, path="protocol" if P > 1 else None, blk=blk)
    v0, gx0, gy0 = oracle(name, ux, uy, tau, t)
    fin = np.isfinite(v0)                                   # chi2(p||q) = +inf when q = 0 < p: must agree exactly
    assert np.array_equal(v[~fin], v0[~fin]), (name, P)
    v, v0, gx0, gy0 = v[fin], v0[fin], gx0[fin], gy0[fin]
    sc = lambda r: max(1.0, float(np.max(np.abs(r), initial=0.0)))
    assert np.max(np.abs(v - v0) / np.maximum(1.0, np.abs(v0)), initial=0.0) < tol, (name, P)
    assert np.max(np.abs(np.concatenate(gx, 1)[fin] - gx0), initial=0.0) / sc(gx0) < tol, (name, P)
    if gy is not None:
        assert np.max(np.abs(np.concatenate(gy, 1)[fin] - gy0), initial=0.0) / sc(gy0) < tol, (name, P)
    return log


def data(N, M, seed, scale=3.0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(N, M)) * scale, rng.normal(size=(N, M)) * scale, rng


# ------------------------------------------------------------------------------------------------- tests
def test_oracle_gradients_match_finite_differences():
    ux, uy, rng = data(2, 7, 0)
    t = np.array([3, -1])
    for name in NAMES:
        for tau in (None, 4.0):
            v0, gx, gy = oracle(name, ux, uy, tau, t)
            for (i, j) in [(0, 0), (0, 3), (1, 6)]:
                for arr, g in ((ux, gx), (uy, gy)):
                    h = 1e-6
                    e = np.zeros_like(arr)
                    e[i, j] = h
                    args = lambda d: (ux + d, uy) if arr is ux else (ux, uy + d)
                    fd = (oracle(name, *args(e), tau, t)[0][i] - oracle(name, *args(-e), tau, t)[0][i]) / (2 * h)
                    assert abs(fd - g[i, j]) < 1e-7 * max(1, abs(g[i, j])), (name, tau, i, j)


@pytest.mark.parametrize("name", NAMES)
def test_split_invariance_binary64(name):
    for M in (37, 300):                                     # non-divisible M; blk = 64 -> several blocks / shard
        ux, uy, rng = data(6, M, M)
        t = rng.integers(0, M, 6)
        t[1] = -1                                           # inactive row
        for tau in (None, 30.0):
            for P in (1, 2, 3, 4, 8):
                for kind in ("even", "ragged"):
                    log = check(name, ux, uy, tau, t, P, kind)
                    if P > 1:                               # replicas bit-identical after every round
                        for G in log["reduced"]:
                            assert all(np.array_equal(G[0].a, g.a, equal_nan=True) for g in G)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")      # chi2(p||q) = +inf rows overflow by design
@pytest.mark.parametrize("name", NAMES)
def test_adversarial_inputs(name):
    N, M = 8, 40
    ux, uy, rng = data(N, M, 5)
    ux[0] = uy[0] = 0.7                                     # exact ties
    ux[1, :20] = -1e30                                      # -inf-like masked vocabulary (target kept finite)
    uy[2, 5:] = -1e30
    ux[3] *= 1e3                                            # huge logits: softcap saturates (tau = 30)
    uy[3] *= -1e3
    ux[4, 7] = 1e4
    t = np.array([0, 25, 39, 7, 7, -1, 19, 20])             # targets on every shard incl. both edges
    for tau, P in [(None, 3), (30.0, 4), (30.0, 8), (None, 8)]:
        if tau is None:
            ux2, uy2 = ux.copy(), uy.copy()
            ux2[3] /= 1e3                                   # no softcap: keep the scale bounded
            uy2[3] /= -1e3
            ux2[4, 7] = 60.0
        else:
            ux2, uy2 = ux, uy
        check(name, ux2, uy2, tau, t, P, "ragged")
    tm = np.array([-1, 0, 5, 39, -1, 1, 2, 3])              # true -inf masks are fine for CE
    ux3 = ux.copy()
    ux3[:, 30:35] = -np.inf
    for n in ("ce", "ce_valall"):
        check(n, ux3, uy, None, tm, 4)


def test_ce_value_at_owner_only():
    ux, uy, rng = data(5, 50, 3)
    t = np.array([0, 13, 49, -1, 25])
    b = [0, 13, 13, 30, 50]
    _, _, _, log = D.run(mk("ce", t), split(ux, b), None, 2.0 * 15, path="protocol")
    vals = log["values"]
    known = ~np.isnan(vals)
    assert known.sum(0).tolist() == [1, 1, 1, 4, 1]          # owner only; inactive rows known everywhere (0)
    _, _, _, log = D.run(mk("ce_valall", t), split(ux, b), None, 30.0, path="protocol")
    assert not np.isnan(log["values"]).any() and np.ptp(log["values"], axis=0).max() == 0.0


@pytest.mark.parametrize("name", NAMES)
def test_rounds_and_messages_match_plan(name):
    ux, uy, rng = data(3, 64, 9)
    t = rng.integers(0, 64, 3)
    L = mk(name, t)
    assert D.plan(L, 64, 1)["path"] == "local"
    for P in (2, 3, 4, 8):
        pl = D.plan(L, 64, P, N=3)
        v, gx, gy, log = D.run(L, split(ux, bounds_for(64, P, "even")), split(uy, bounds_for(64, P, "even")), None,
                               path="protocol")
        assert log["rounds"] == pl["rounds"] == D.TABLE[name][0] and log["k"] == pl["k"] == D.TABLE[name][1]
        assert (log["sent"] == pl["sent_per_shard_row"]).all()
        assert pl["sent_per_shard_row"] == sum(pl["k"]) * (int(math.log2(P)) if P in (2, 4, 8) else P - 1)
    for i, P in enumerate((2, 4, 8)):                       # guard constants and the all-gather branch
        ms = D.plan(L, 10 ** 6, P, N=1024)["M_star"]
        assert ms == D.M_STAR[name][i]
        assert D.plan(L, ms, P)["path"] == "protocol" and D.plan(L, ms - 1, P)["path"] == "allgather"
        assert all(D.plan(L, ms, P, N=n)["path"] == "protocol" for n in (2048, 8192, 32768))   # monotone in N
        Ms = ms - 1 if ms > 2 else ms
        x, y = data(2, Ms, 1)[:2]
        tt = np.array([0, Ms - 1])
        v, gx, gy, log = D.run(mk(name, tt), split(x, bounds_for(Ms, P, "even")), split(y, bounds_for(Ms, P, "even")))
        assert log["path"] == D.plan(L, Ms, P, N=2)["path"]
        v0 = oracle(name, x, y, None, tt)[0]
        assert np.max(np.abs(v - v0)) < 1e-12


def test_guard_matches_reference_model():
    import d3_shard_protocols_ref as R                     # read-only cross-check of the alpha-beta guard
    refs = {"ce": R.make_loss("ce", target=np.zeros(1, int)), "ce_valall": R.make_loss("ce", target=np.zeros(1, int),
            value_everywhere=True), "kl": R.make_loss("kl"), "rkl": R.make_loss("rkl"), "chi2": R.make_loss("chi2"),
            "tsallis": R.make_loss("tsallis"), "meanpen": R.make_loss("meanpen"), "jsd": R.make_loss("jsd")}
    for name, Lr in refs.items():
        L = mk(name, np.zeros(1, int))
        for P in (2, 3, 4, 8):
            for M in list(range(2, 41)) + [131072]:
                for N in (1, 1024, 32768):
                    assert (D.plan(L, M, P, N)["path"] == R.plan(Lr, P, M, N)[0]), (name, P, M, N)


def test_combine_associative_and_static_sum_mode():
    ux, uy, rng = data(4, 90, 11)
    L = D.make("kl")
    parts = [D.shard_stats(L, ux[:, a:b], uy[:, a:b], 20.0) for a, b in [(0, 10), (10, 10), (10, 55), (55, 90)]]
    left = D.combine([D.combine([D.combine(parts[:2]), parts[2]]), parts[3]])
    right = D.combine([parts[0], D.combine([parts[1], D.combine(parts[2:])])])
    assert np.max(np.abs(left.a - right.a)) < 1e-14 and np.max(np.abs(left.a - D.combine(parts).a)) < 1e-14
    for name, tau in [("kl", 20.0), ("ce", 40.0), ("chi2", 14.0), ("jsd", 20.0), ("meanpen", 30.0)]:
        t = rng.integers(0, 90, 4)
        b = bounds_for(90, 4, "ragged")
        v0, gx0, gy0, _ = D.run(mk(name, t), split(ux, b), split(uy, b), tau, path="protocol")
        v1, gx1, gy1, _ = D.run(mk(name, t), split(ux, b), split(uy, b), tau, path="protocol", static=True)
        assert np.max(np.abs(v1 - v0) / np.maximum(1, np.abs(v0))) < 1e-12
        g0, g1 = np.concatenate(gx0, 1), np.concatenate(gx1, 1)
        assert np.max(np.abs(g1 - g0)) / max(1.0, np.max(np.abs(g0))) < 1e-12, name
    with pytest.raises(AssertionError):                     # chi2: 3 tau > STATIC_MAX -> refuse the static shift
        D.shard_stats(D.make("chi2"), ux, uy, 20.0, static=True)


def test_universal_two_round_fdiv_reproduces_kl():
    ux, uy, rng = data(5, 77, 13)
    fkl = D.FDiv(lambda lp, lq: lp - lq + 1.0, lambda lp, lq: -np.exp(lp - lq), "kl_as_fdiv")   # f = t log t
    b = bounds_for(77, 3, "ragged")
    v, gx, gy, log = D.jsd_two_round(split(ux, b), split(uy, b), tau=30.0, fdiv=fkl)
    v0, gx0, gy0 = oracle("kl", ux, uy, 30.0)
    assert log["rounds"] == 2 and log["k"] == [2, 2]
    assert np.max(np.abs(v - v0)) < 1e-11 and np.max(np.abs(np.concatenate(gx, 1) - gx0)) < 1e-11
    assert np.max(np.abs(np.concatenate(gy, 1) - gy0)) < 1e-11
    v, gx, gy, log = D.jsd_two_round(split(ux, b), split(uy, b), tau=None, lam=0.3)
    assert np.max(np.abs(v - oracle("jsd", ux, uy, None)[0])) < 1e-12


@pytest.mark.parametrize("name", NAMES)
def test_1_8_7_inputs_fp32_accumulation(name):
    """Inputs rounded to (1,8,7), all arithmetic binary32, vs the binary64 oracle on the same rounded inputs.
    First-order bound (any summation order; tree depth <= n): |dV|/max(1,|V|) <= c_L (1 + 2 A Z) gamma_n and
    ||dg||_2/||g||_2 <= c_L (1 + 2 A Z) gamma_n, Z = max|z| <= tau, A = max(|a|+|b|) over families,
    n = blk + #blocks + P + 4, gamma_n = n u/(1 - n u), u = 2^-24, c_L = number of lse/moment terms combined (<= 4)."""
    N, M, P, tau, blk = 6, 6000, 4, 30.0, 1024
    rng = np.random.default_rng(17)
    ux, uy = rn_1_8_7(rng.normal(size=(N, M)) * 8), rn_1_8_7(rng.normal(size=(N, M)) * 8)
    assert ux.dtype == np.float32
    t = rng.integers(0, M, N)
    b = bounds_for(M, P, "even")
    v, gx, gy, _ = D.run(mk(name, t), split(ux, b), split(uy, b), np.float32(tau), path="protocol", blk=blk)
    assert v.dtype == np.float32 and gx[0].dtype == np.float32
    v0, gx0, gy0 = oracle(name, ux.astype(np.float64), uy.astype(np.float64), tau, t)
    n = blk + math.ceil(M / P / blk) + P + 4
    A = 3.0 if name == "chi2" else (0.0 if name == "meanpen" else 1.0)
    bound = 4 * (1 + 2 * A * tau) * n * U32 / (1 - n * U32)
    ev = float(np.max(np.abs(v - v0) / np.maximum(1.0, np.abs(v0))))
    eg = float(np.linalg.norm(np.concatenate(gx, 1) - gx0) / np.linalg.norm(gx0))
    print(f"[1,8,7] {name}: value {ev / U32:.1f} u, cotangent L2 {eg / U32:.1f} u, bound {bound / U32:.0f} u")
    assert ev <= bound and eg <= bound, (name, ev / U32, eg / U32, bound / U32)
    assert ev < 1e-4 and eg < 1e-4                          # observed: value <= 61 u, cotangent L2 <= 960 u (jsd)


def test_gate3_wire_json():
    rows = []
    for name in NAMES:
        L = mk(name, np.zeros(1, int))
        for M in (131072, 262144):
            for P in (2, 4, 8):
                for N in (1024, 2048, 4096, 8192, 16384, 32768):
                    pl = D.plan(L, M, P, N)
                    assert pl["path"] == "protocol" and M >= D.M_STAR[name][(2, 4, 8).index(P)]
                    naive = 2 * L.V * (M - M // P)                       # gather logits + scatter cotangents
                    assert pl["naive_gather_per_row"] == naive and pl["total_wire_per_row"] * 1000 < naive
                    rows.append({"loss": name, "M": M, "P": P, "N": N, "rounds": pl["rounds"], "k": pl["k"],
                                 "protocol_sent_per_shard_per_row": pl["sent_per_shard_row"],
                                 "protocol_total_wire_per_row": pl["total_wire_per_row"],
                                 "naive_gather_total_wire_per_row": naive,
                                 "protocol_total_wire": N * pl["total_wire_per_row"], "naive_total_wire": N * naive,
                                 "ratio": naive / pl["total_wire_per_row"], "path": pl["path"]})
    out = {"source": "impl/d3_shard_protocols.py plan(); butterfly all-reduce (k*log2 P sent per shard per row)",
           "alpha_s": D.ALPHA_S, "beta_s": D.BETA_S, "M_star_N1024_P248": D.M_STAR, "rows": rows}
    with open(GATE3_JSON, "w") as f:
        json.dump(out, f, indent=1)
    assert len(rows) == len(NAMES) * 36
