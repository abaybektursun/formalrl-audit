"""Machine verification for THM-A4: (b) impl/a4_gated_delta_chunk.py (gated delta rule, chunked WY / UT form, forward +
exact adjoint; GDN scalar and KDA diagonal decay; fla and literal ('additive') orders) and (a) impl/a4_complex_diag_scan.py
(complex-diagonal scan through the real A8 scan by cumulative-angle rotation), each against an independent per-step
binary64 oracle written here, complex-step on every input, the (1,8,7) engines, and edge cases.
Run:  OMP_NUM_THREADS=1 python -m pytest verify/test_thm_a4_semisep_extensions.py -q
"""
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "impl"))
sys.path.insert(0, str(ROOT / "verify"))
import a4_complex_diag_scan as A4C  # noqa: E402
import a4_gated_delta_chunk as A4G  # noqa: E402
import a8_tiled_semisep_scan as A8  # noqa: E402
from float_formats import rn_1_8_7  # noqa: E402

rq = lambda a: rn_1_8_7(a).astype(np.float64)
rel = lambda a, b: float(np.linalg.norm(np.asarray(a, np.float64) - b) / np.linalg.norm(b))


# ---------------------------------------------------------------------------------------------- (b) gated delta rule
def gdr_oracle(q, k, v, g, beta, S0=None, variant="fla"):
    """Per-step recurrence: fla  S <- S D (I - b k k^T) + b v k^T;  additive  S <- S (D - b k k^T) + b v k^T;  o = S q."""
    T, H, dk = q.shape
    dt = np.result_type(q, k, v, g, beta, S0 if S0 is not None else 0.0)
    S = np.zeros((H, v.shape[2], dk), dt) if S0 is None else S0.astype(dt).copy()
    o = np.zeros((T, H, v.shape[2]), dt)
    for t in range(T):
        for h in range(H):
            a = np.exp(g[t, h]) * np.ones(dk) if g.ndim == 2 else np.exp(g[t, h])
            kk, Sd = k[t, h], S[h] * a[None, :]
            Sk = (Sd if variant == "fla" else S[h]) @ kk
            S[h] = Sd - beta[t, h] * np.outer(Sk, kk) + beta[t, h] * np.outer(v[t, h], kk)
            o[t, h] = S[h] @ q[t, h]
    return o, S


def gdr_data(T, H, dk, dv, diag, seed, normalize=True):
    rng = np.random.default_rng(seed)
    q, k, v = rng.normal(0, 1, (T, H, dk)), rng.normal(0, 1, (T, H, dk)), rng.normal(0, 1, (T, H, dv))
    if normalize:
        k = k / np.linalg.norm(k, axis=-1, keepdims=True)
    g = -rng.uniform(0.01, 0.5, (T, H, dk) if diag else (T, H))
    return dict(q=q, k=k, v=v, g=g, beta=rng.uniform(0, 2, (T, H)), S0=rng.normal(0, 1, (H, dv, dk)))


@pytest.mark.parametrize("variant", ["fla", "additive"])
@pytest.mark.parametrize("diag", [False, True])
@pytest.mark.parametrize("chunk,T", [(16, 70), (64, 70), (64, 37)])
def test_gated_delta_rule_forward_and_adjoint(variant, diag, chunk, T):
    d = gdr_data(T, 2, 8, 6, diag, seed=T + chunk)
    o, S, ctx = A4G.gdr_forward(d["q"], d["k"], d["v"], d["g"], d["beta"], d["S0"], chunk=chunk, variant=variant)
    ro, rS = gdr_oracle(d["q"], d["k"], d["v"], d["g"], d["beta"], d["S0"], variant)
    assert rel(o, ro) < 1e-11 and rel(S, rS) < 1e-11
    rng = np.random.default_rng(1)
    do, dS = rng.normal(0, 1, o.shape), rng.normal(0, 1, S.shape)
    gr = A4G.gdr_backward(do, ctx, dS)
    for name in ("q", "k", "v", "g", "beta", "S0"):
        V = rng.normal(0, 1, d[name].shape)
        a = dict(d); a[name] = d[name] + 1e-30j * V
        o2, S2 = gdr_oracle(a["q"], a["k"], a["v"], a["g"], a["beta"], a["S0"], variant)
        ref = float(np.sum(np.imag(o2) / 1e-30 * do) + np.sum(np.imag(S2) / 1e-30 * dS))
        assert abs(float(np.sum(gr[name] * V)) - ref) <= 1e-10 * max(1, abs(ref)), name


def test_gated_delta_rule_edges():
    """No initial state, beta = 0 (state only decays), beta = 2 with normalized keys (reflection), strong decay,
    unnormalized keys: forward vs oracle < 1e-11."""
    for mod in ("S0none", "beta0", "beta2", "strong", "unnorm"):
        d = gdr_data(50, 1, 6, 5, False, seed=3, normalize=mod != "unnorm")
        if mod == "beta0":
            d["beta"] = np.zeros_like(d["beta"])
        if mod == "beta2":
            d["beta"] = np.full_like(d["beta"], 2.0)
        if mod == "strong":
            d["g"] = -np.full_like(d["g"], 20.0)
        S0 = None if mod == "S0none" else d["S0"]
        o, S, _ = A4G.gdr_forward(d["q"], d["k"], d["v"], d["g"], d["beta"], S0, chunk=16)
        ro, rS = gdr_oracle(d["q"], d["k"], d["v"], d["g"], d["beta"], S0)
        assert rel(o, ro) < 1e-11 and rel(S, rS) < 1e-11, mod


@pytest.mark.parametrize("dk,bmax", [(64, 1.0), (64, 2.0), (128, 2.0)])
def test_gated_delta_rule_low_mantissa(dk, bmax):
    """(1,8,7) operands, binary32 accumulation / triangular solve, normalized keys, beta up to 2, T = 512: o, final state
    and all cotangents at the (1,8,7) level (measured 2.4e-3..3.9e-3; asserted 8e-3), no growth with beta -> 2."""
    rng = np.random.default_rng(dk)
    T, H = 512, 2
    q, v = rq(rng.normal(0, 1, (T, H, dk)) / np.sqrt(dk)), rq(rng.normal(0, 1, (T, H, dk)))
    k = rng.normal(0, 1, (T, H, dk)); k = rq(k / np.linalg.norm(k, axis=-1, keepdims=True))
    g, beta = -rng.uniform(0.001, 0.1, (T, H)), rng.uniform(0, bmax, (T, H))
    o, S, c = A4G.gdr_forward(q, k, v, g, beta, None, 64, "fp64")
    ob, Sb, cb = A4G.gdr_forward(q, k, v, g, beta, None, 64, "bf16")
    assert rel(ob, o) < 8e-3 and rel(Sb, S) < 8e-3
    do = rq(rng.normal(0, 1, o.shape))
    gr, gb = A4G.gdr_backward(do, c), A4G.gdr_backward(do, cb)
    for name in ("q", "k", "v", "g", "beta"):
        assert rel(gb[name], gr[name]) < 8e-3, name


# ---------------------------------------------------------------------------------------------- (a) complex diagonal
def cplx_oracle(x, dt, A_log, B, C, theta, seg, dt_bias, D, h0):
    """Direct recurrence H_t = gamma_t R(theta_t) H_{t-1} + B_t (Delta_t x_t)^T with explicit 2 x 2 rotations
    (analytic in every input: complex-step safe); no clipping (dt_min = 0, dt_max = inf)."""
    T, H, P = x.shape
    G = B.shape[1]
    Delta = np.log1p(np.exp(dt + dt_bias))
    A = -np.exp(A_log)
    dtp = np.result_type(x, dt, A_log, B, C, theta, dt_bias, D, h0)
    Hs, y = h0.astype(dtp).copy(), np.zeros((T, H, P), dtp)
    for t in range(T):
        reset = t > 0 and seg[t] != seg[t - 1]
        for h in range(H):
            gidx = h // (H // G)
            c, s = np.cos(theta[t, gidx])[:, None], np.sin(theta[t, gidx])[:, None]
            u, w = Hs[h][0::2], Hs[h][1::2]
            R = np.empty_like(Hs[h]); R[0::2], R[1::2] = c * u - s * w, s * u + c * w
            gam = 0.0 if reset else np.exp(A[h] * Delta[t, h])
            Hs[h] = gam * R + np.outer(B[t, gidx], Delta[t, h] * x[t, h])
            y[t, h] = Hs[h].T @ C[t, gidx] + D[h] * x[t, h]
    return y, Hs


def cplx_data(T, seed, H=4, G=2, P=3, N=6):
    rng = np.random.default_rng(seed)
    return dict(x=rng.normal(0, 1, (T, H, P)), dt=rng.normal(-0.5, 1, (T, H)), A_log=rng.uniform(-1, 1, H),
                B=rng.normal(0, 0.5, (T, G, N)), C=rng.normal(0, 0.5, (T, G, N)), theta=rng.uniform(-3, 3, (T, G, N // 2)),
                dt_bias=rng.normal(0, 0.3, H), D=rng.normal(0, 1, H), h0=rng.normal(0, 1, (H, N, P)))


@pytest.mark.parametrize("chunk", [16, 128])
@pytest.mark.parametrize("lengths", [[90], [30, 25, 35]])
def test_complex_diagonal_forward_and_adjoint(chunk, lengths):
    T = sum(lengths)
    pr = cplx_data(T, seed=T + chunk)
    seg = np.repeat(np.arange(len(lengths)), lengths)
    y, hT, ctx = A4C.scan_forward(pr["x"], pr["dt"], pr["A_log"], pr["B"], pr["C"], pr["theta"], seg, pr["dt_bias"],
                                  pr["D"], pr["h0"], chunk=chunk)
    ry, rh = cplx_oracle(pr["x"], pr["dt"], pr["A_log"], pr["B"], pr["C"], pr["theta"], seg, pr["dt_bias"], pr["D"], pr["h0"])
    assert rel(y, ry) < 1e-11 and rel(hT, rh) < 1e-11
    rng = np.random.default_rng(2)
    ybar, hbar = rng.normal(0, 1, y.shape), rng.normal(0, 1, hT.shape)
    g = A4C.scan_backward(ybar, ctx, hbar)
    for k in ("x", "dt", "A_log", "B", "C", "theta", "dt_bias", "D", "h0"):
        V = rng.normal(0, 1, np.shape(pr[k]))
        a = dict(pr); a[k] = pr[k] + 1e-30j * V
        yy, hh = cplx_oracle(a["x"], a["dt"], a["A_log"], a["B"], a["C"], a["theta"], seg, a["dt_bias"], a["D"], a["h0"])
        ref = float(np.sum(np.imag(yy) / 1e-30 * ybar) + np.sum(np.imag(hh) / 1e-30 * hbar))
        assert abs(float(np.sum(g[k] * V)) - ref) <= 1e-10 * max(1, abs(ref)), k


def test_complex_diagonal_zero_angle_is_a8_and_large_angles():
    """theta = 0: bit for bit the real A8 scan (cos 0 = 1, sin 0 = 0) in every engine. Huge cumulative angles (theta up to
    3 per step, T = 8192, Phi ~ 1.2e4 rad): blocked binary64 accumulation with mod 2 pi keeps y at < 1e-12 vs the oracle."""
    pr = cplx_data(200, seed=5)
    th0 = np.zeros_like(pr["theta"])
    for eng in ("fp64", "bf16x1", "bf16x2"):
        y0, _, _ = A4C.scan_forward(pr["x"], pr["dt"], pr["A_log"], pr["B"], pr["C"], th0, None, pr["dt_bias"], pr["D"],
                                    eng=eng)
        ya, _, _ = A8.ssd_forward(pr["x"], pr["dt"], pr["A_log"], pr["B"], pr["C"], None, pr["dt_bias"], pr["D"], eng=eng)
        assert np.array_equal(y0, ya), eng
    big = cplx_data(8192, seed=6)                         # Phi ~ 1.2e4 rad: blocked mod-2pi accumulation (was 5e-11)
    big["theta"] = np.random.default_rng(0).uniform(0, 3, big["theta"].shape)
    y, _, _ = A4C.scan_forward(big["x"], big["dt"], big["A_log"], big["B"], big["C"], big["theta"], None, big["dt_bias"],
                               big["D"], big["h0"])
    ry, _ = cplx_oracle(big["x"], big["dt"], big["A_log"], big["B"], big["C"], big["theta"], np.zeros(8192, int),
                        big["dt_bias"], big["D"], big["h0"])
    assert rel(y, ry) < 1e-12


@pytest.mark.parametrize("eng", ["bf16x1", "bf16x2"])
def test_complex_diagonal_low_mantissa(eng):
    """(1,8,7) engines, T = 512: y and the x, dt, B, C cotangents at the (1,8,7) level (measured 1.6e-3..3.0e-3; the
    rotated B~, C~ are not (1,8,7)-representable, so bf16x2 cannot reach its 2-slice level here); theta-bar is a
    cancelling reverse sum: pairing the cotangents with the engine-rounded operands (alg-w5) keeps it at 3.7e-3..6.5e-3
    (was 3.6e-2..4.3e-2 with the unrounded operands; asserted 1.2e-2)."""
    rng = np.random.default_rng(7)
    T, H, G, P, N = 512, 4, 2, 16, 32
    pr = dict(x=rq(rng.normal(0, 1, (T, H, P))), dt=rng.normal(-1, 1, (T, H)), A_log=rng.uniform(-1, 1, H),
              B=rq(rng.normal(0, 0.5, (T, G, N))), C=rq(rng.normal(0, 0.5, (T, G, N))), theta=rng.uniform(-1, 1, (T, G, N // 2)))
    y, _, c = A4C.scan_forward(pr["x"], pr["dt"], pr["A_log"], pr["B"], pr["C"], pr["theta"], eng="fp64")
    yb, _, cb = A4C.scan_forward(pr["x"], pr["dt"], pr["A_log"], pr["B"], pr["C"], pr["theta"], eng=eng)
    assert rel(yb, y) < 8e-3
    ybar = rq(rng.normal(0, 1, y.shape))
    g, gb = A4C.scan_backward(ybar, c), A4C.scan_backward(ybar, cb)
    for k in ("x", "dt", "B", "C"):
        assert rel(gb[k], g[k]) < 8e-3, k
    assert rel(gb["theta"], g["theta"]) < 1.2e-2


def test_gated_delta_rule_hard_reset_and_near_parallel_keys():
    """hunt-w5: (i) g = -inf (hard reset) used to NaN-poison the whole head through 0 x NaN in the masked GEMMs; g is
    clamped at -110 (e^-110 underflows in binary32): forward = oracle with alpha = 0 at < 1e-11, gradients finite.
    (ii) near-parallel unit keys with beta = 1.99: rounding Minv to (1,8,7) in U, W broke the W K cancellation (o error
    13..18); Minv is now a 2-slice operand there: o error at the per-step (1,8,7) level (measured 2.1e-2; asserted 5e-2)."""
    d = gdr_data(60, 1, 6, 5, False, seed=11)
    g = d["g"].copy(); g[20, 0] = -np.inf; g[41, 0] = -1e30
    o, S, ctx = A4G.gdr_forward(d["q"], d["k"], d["v"], g, d["beta"], d["S0"], chunk=16)
    ro, rS = gdr_oracle(d["q"], d["k"], d["v"], np.maximum(g, -800.0), d["beta"], d["S0"])
    assert np.all(np.isfinite(o)) and rel(o, ro) < 1e-11 and rel(S, rS) < 1e-11
    gr = A4G.gdr_backward(np.ones_like(o), ctx)
    assert all(np.all(np.isfinite(gr[n])) for n in ("q", "k", "v", "g", "beta", "S0"))
    rng = np.random.default_rng(0)
    T, H, dk = 512, 1, 128
    e1 = np.zeros(dk); e1[0] = 1.0
    k = e1 + 1e-3 * rng.normal(0, 1, (T, H, dk)); k = rq(k / np.linalg.norm(k, axis=-1, keepdims=True))
    q, v = rq(rng.normal(0, 1, (T, H, dk)) / np.sqrt(dk)), rq(rng.normal(0, 1, (T, H, dk)))
    g0, beta = np.zeros((T, H)), np.full((T, H), 1.99)
    o, S, _ = A4G.gdr_forward(q, k, v, g0, beta, None, 64, "fp64")
    ob, _, _ = A4G.gdr_forward(q, k, v, g0, beta, None, 64, "bf16")
    assert rel(ob, o) < 5e-2


def test_tile_plan_and_cost_table():
    """SRAM <= 192 KiB for every production head width (chunk 64 up to d = 192, 32 above, dv tiles where needed);
    FLOP / byte table N = 1024..32768: the chunk form costs 0.97-2.54x the per-step FLOPs depending on d (all in GEMMs: the
    per-step recurrence has no MMA) and reads/writes one binary32 boundary state per chunk."""
    import json
    for d in (64, 128, 192, 256, 512):
        p = A4G.sram_plan(d, d)
        assert max(p["K1"], p["K2"], p["K3"]) <= p["limit"] and p["C"] in (32, 64)
    rows = []
    for N in (1024, 2048, 4096, 8192, 16384, 32768):
        for d in (64, 128, 256):
            c = A4G.cost(N, dk=d, dv=d, C=A4G.sram_plan(d, d)["C"])
            assert c["mma_fraction"] > 0.998 and 0.9 < c["flop_ratio"] < 2.6          # 2.54 (d 64), 1.64 (128), 0.97 (256)
            rows.append(dict(d=d, **c))
    bench = ROOT / "benchmarks" / "a4_semisep_ext"
    bench.mkdir(parents=True, exist_ok=True)
    (bench / "thm_a4_cost.json").write_text(json.dumps(rows, indent=1))


def test_complex_diagonal_segments_isolate_nonfinite_angles_and_cotangents():
    """Frame invariance makes the per-segment angle restart and the reset cut of theta-bar value-neutral on finite data,
    but they are what isolate segments: a NaN angle in segment 0 must not reach later segments' outputs (the cumulative
    angle restarts), and a NaN in the last segment must not reach earlier segments' theta-bar (reverse sum cut at resets).
    Uses segment-aligned chunks (impl/a11 bounds): A8's uniform chunks leak 0 x NaN through masked entries (THM-A11)."""
    import a11_segment_aware_scan as A11
    from i2_varlen_compaction import offsets
    L = [30, 25, 35]
    T = sum(L)
    seg = np.repeat(np.arange(3), L)
    bnd = A11.segment_bounds(offsets(L), 16)                # segment-aligned chunks: impl/a8 isolates segments there
    pr = cplx_data(T, seed=12)
    th = pr["theta"].copy(); th[5, 0, 1] = np.nan
    with np.errstate(all="ignore"):
        y, _, _ = A4C.scan_forward(pr["x"], pr["dt"], pr["A_log"], pr["B"], pr["C"], th, seg, pr["dt_bias"], pr["D"],
                                   bounds=bnd)
    assert np.all(np.isfinite(y[30:])) and not np.all(np.isfinite(y[:30]))
    x = pr["x"].copy(); x[80, 0, 0] = np.nan
    with np.errstate(all="ignore"):
        y, _, ctx = A4C.scan_forward(x, pr["dt"], pr["A_log"], pr["B"], pr["C"], pr["theta"], seg, pr["dt_bias"], pr["D"],
                                     bounds=bnd)
        g = A4C.scan_backward(np.ones_like(y), ctx)
    assert np.all(np.isfinite(g["theta"][:55])) and not np.all(np.isfinite(g["theta"][55:]))


def test_gated_delta_rule_decay_cotangent_under_strong_decay():
    """hunt-w5: with inputs that are NOT (1,8,7)-representable, the GEMMs saw rn(q), rn(k) while the element-wise
    decay-cotangent terms saw q, k: the cancelling +-X o X-bar sums left (k - rn(k)) residuals amplified by strong decay
    (g-bar 9.6e-2 at g ~ -U(0, 30)). The bf16 engine now rounds q, k, v once on entry: g-bar at the (1,8,7) floor
    (measured 3.6e-3..4.9e-3) at every decay strength."""
    rng = np.random.default_rng(3)
    T, H, dk = 256, 2, 64
    q, v = rng.normal(0, 1, (T, H, dk)) / 8, rng.normal(0, 1, (T, H, dk))
    k = rng.normal(0, 1, (T, H, dk)); k /= np.linalg.norm(k, axis=-1, keepdims=True)
    for a in (0.1, 3.0, 30.0):
        g, beta = -rng.uniform(0, a, (T, H)), rng.uniform(0, 1, (T, H))
        o, S, c = A4G.gdr_forward(q, k, v, g, beta, None, 64, "fp64")
        ob, Sb, cb = A4G.gdr_forward(q, k, v, g, beta, None, 64, "bf16")
        do = rng.normal(0, 1, o.shape)
        gr, gb = A4G.gdr_backward(do, c), A4G.gdr_backward(do, cb)
        assert rel(gb["g"], gr["g"]) < 1e-2, a


def test_gated_delta_rule_final_state_precision_scalar_decay():
    """hunt-w5: the final state (decode hand-off) was at the (1,8,7) level (2.7e-3) because representable K, V were
    re-rounded after row scaling. For scalar (GDN) decay the scalings are folded into the binary32 2-slice operands
    (Minv diag(beta), Minv diag(beta e^Gl), Dl o e^{G_C - G}) so K, V enter raw: final state at 2.6e-6 (g ~ -U(0, 1)),
    better than the per-step binary32 recurrence (4.9e-5); asserted 2e-5."""
    rng = np.random.default_rng(0)
    T, H, dk = 512, 2, 128
    q, v = rq(rng.normal(0, 1, (T, H, dk)) / np.sqrt(dk)), rq(rng.normal(0, 1, (T, H, dk)))
    k = rng.normal(0, 1, (T, H, dk)); k = rq(k / np.linalg.norm(k, axis=-1, keepdims=True))
    g, beta = rq(-rng.uniform(0, 1, (T, H))), rq(rng.uniform(0, 1, (T, H)))
    _, S, _ = A4G.gdr_forward(q, k, v, g, beta, None, 64, "fp64")
    _, Sb, _ = A4G.gdr_forward(q, k, v, g, beta, None, 64, "bf16")
    assert rel(Sb, S) < 2e-5


def test_gated_delta_rule_near_parallel_keys_kda():
    """Same near-parallel-key stress (unit keys e1 + 1e-3 noise, beta = 1.99, no decay) through the per-channel (KDA)
    path, whose U, W use the 2-slice Minv without the scalar-decay folding: o at the per-step (1,8,7) level."""
    rng = np.random.default_rng(1)
    T, H, dk = 256, 1, 64
    e1 = np.zeros(dk); e1[0] = 1.0
    k = e1 + 1e-3 * rng.normal(0, 1, (T, H, dk)); k = rq(k / np.linalg.norm(k, axis=-1, keepdims=True))
    q, v = rq(rng.normal(0, 1, (T, H, dk)) / np.sqrt(dk)), rq(rng.normal(0, 1, (T, H, dk)))
    g, beta = np.zeros((T, H, dk)), np.full((T, H), 1.99)
    o, _, _ = A4G.gdr_forward(q, k, v, g, beta, None, 64, "fp64")
    ob, _, _ = A4G.gdr_forward(q, k, v, g, beta, None, 64, "bf16")
    assert rel(ob, o) < 5e-2


def test_gated_delta_rule_final_state_precision_kda():
    """hunt-w5: per-channel (KDA) decay cannot be folded into a row scaling, but beta can (U = mm2(Minv diag(beta), V))
    and the per-channel scaled K goes through Ozaki-2 (W, state update): final state 3.9e-6 at g ~ -U(0, 1) (was 2.7e-3;
    per-step binary32 9.5e-5); asserted 2e-5."""
    rng = np.random.default_rng(0)
    T, H, dk = 512, 2, 64
    q, v = rq(rng.normal(0, 1, (T, H, dk)) / np.sqrt(dk)), rq(rng.normal(0, 1, (T, H, dk)))
    k = rng.normal(0, 1, (T, H, dk)); k = rq(k / np.linalg.norm(k, axis=-1, keepdims=True))
    g, beta = rq(-rng.uniform(0, 1, (T, H, dk))), rq(rng.uniform(0, 1, (T, H)))
    _, S, _ = A4G.gdr_forward(q, k, v, g, beta, None, 64, "fp64")
    _, Sb, _ = A4G.gdr_forward(q, k, v, g, beta, None, 64, "bf16")
    assert rel(Sb, S) < 2e-5
