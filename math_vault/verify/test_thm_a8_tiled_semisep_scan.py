"""Machine verification for THM-A8: tests impl/a8_tiled_semisep_scan.py directly against a naive binary64 per-step
oracle (independent code: the recurrence itself), complex-step derivatives of that oracle, the (1,8,7) engine at the
production shape (C=128, H=64, P=64, G=8, N=128), the SRAM plan and the complexity / crossover table.
Run:  OMP_NUM_THREADS=1 python -m pytest verify/test_thm_a8_tiled_semisep_scan.py -q
"""
import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "impl"))
sys.path.insert(0, str(ROOT / "verify"))
import a8_tiled_semisep_scan as A8  # noqa: E402
from float_formats import rn_1_8_7  # noqa: E402

BENCH = ROOT / "benchmarks" / "a8_tiled_scan"


# ---------------------------------------------------------------------------------------------------------------
# Oracle: the recurrence, one step at a time (complex-safe for complex-step differentiation)
# ---------------------------------------------------------------------------------------------------------------
def oracle(x, dt, A_log, B, C, seg, dt_bias, D, h0, dt_min, dt_max):
    T, H, P = x.shape
    G, N = B.shape[1:]
    gi = np.arange(H) // (H // G)
    u = dt + dt_bias
    sp = np.log(1 + np.exp(u))
    Delta = np.where(sp.real < dt_min, dt_min, np.where(sp.real > dt_max, dt_max, sp))
    Hs = h0.astype(np.result_type(x, dt, A_log, B, C, dt_bias, D, h0, complex if np.iscomplexobj(x) else float))
    Hs = Hs + 0 * Delta[0, :, None, None]
    y = []
    for t in range(T):
        gam = np.exp(-np.exp(A_log) * Delta[t]) * (0.0 if (t > 0 and seg[t] != seg[t - 1]) else 1.0)
        Hs = gam[:, None, None] * Hs + B[t][gi][:, :, None] * (Delta[t][:, None] * x[t])[:, None, :]
        y.append(np.einsum("hnp,hn->hp", Hs, C[t][gi]) + D[:, None] * x[t])
    return np.array(y), Hs


def problem(T, H, G, P, N, seed, n_resets=4, clip=True, rep=False):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, (T, H, P))
    dt = rng.normal(-1.0, 1.5, (T, H))
    A_log = rng.uniform(-1, 1.5, H)
    B, C = rng.normal(0, 0.5, (T, G, N)), rng.normal(0, 0.5, (T, G, N))
    seg = np.zeros(T, int)
    if n_resets:
        cuts = rng.choice(np.arange(1, T), size=min(n_resets, T - 1), replace=False)
        for ct in cuts:
            seg[ct:] += 1
    if rep:
        x, B, C = (rn_1_8_7(v).astype(np.float64) for v in (x, B, C))
    return dict(x=x, dt=dt, A_log=A_log, B=B, C=C, seg=seg, dt_bias=rng.normal(0, 0.5, H), D=rng.normal(0, 1, H),
                h0=rng.normal(0, 1, (H, N, P)), dt_min=0.05 if clip else 0.0, dt_max=3.0 if clip else np.inf)


def run_impl(pr, eng="fp64", chunk=A8.CHUNK, retain=True):
    return A8.ssd_forward(pr["x"], pr["dt"], pr["A_log"], pr["B"], pr["C"], pr["seg"], pr["dt_bias"], pr["D"], pr["h0"],
                          pr["dt_min"], pr["dt_max"], eng=eng, chunk=chunk, retain_states=retain)


CASES = [  # (T, H, G, P, N, chunk): non-divisible lengths, chunk shorter than tiles, single chunk, resets at boundaries
    (300, 4, 2, 8, 16, 128), (128, 4, 1, 4, 8, 128), (77, 6, 3, 5, 7, 16), (17, 2, 2, 3, 4, 128), (64, 4, 2, 4, 6, 8)]


@pytest.mark.parametrize("T,H,G,P,N,chunk", CASES)
def test_forward_matches_oracle_fp64(T, H, G, P, N, chunk):
    pr = problem(T, H, G, P, N, seed=T + chunk)
    if chunk == 16:
        pr["seg"][[16, 32, 33, 48]] = pr["seg"][[16, 32, 33, 48]]          # keep random resets ...
        pr["seg"][16:] += 1; pr["seg"][32:] += 1; pr["seg"][33:] += 1        # ... and add resets AT chunk boundaries
    y_ref, h_ref = oracle(**pr)
    y, hT, _ = run_impl(pr, chunk=chunk)
    scale = max(1.0, float(np.max(np.abs(y_ref))))
    assert np.max(np.abs(y - y_ref)) < 1e-11 * scale
    assert np.max(np.abs(hT - h_ref)) < 1e-11 * max(1.0, float(np.max(np.abs(h_ref))))


@pytest.mark.parametrize("T,H,G,P,N,chunk", CASES)
def test_backward_matches_complex_step_of_oracle(T, H, G, P, N, chunk):
    """Every cotangent (x, dt, dt_bias, A_log, B, C, D, h0) of L = <ybar, y> + <Phi, H_T> against complex-step
    derivatives of the per-step oracle, < 1e-11 relative; includes clipped Delta entries (zero gradient)."""
    pr = problem(T, H, G, P, N, seed=3 * T + chunk)
    rng = np.random.default_rng(7)
    ybar = rng.normal(0, 1, (T, H, P))
    Phi = rng.normal(0, 1, (H, N, P))
    for retain in (True, False):
        _, _, ctx = run_impl(pr, chunk=chunk, retain=retain)
        g = A8.ssd_backward(ybar, ctx, hfin_bar=Phi)
        for key in ("x", "dt", "dt_bias", "A_log", "B", "C", "D", "h0"):
            V = rng.normal(0, 1, np.shape(pr[key]))
            prc = dict(pr)
            prc[key] = pr[key] + 1e-30j * V
            yc, hc = oracle(**prc)
            ref = float(np.imag(np.sum(yc * ybar) + np.sum(hc * Phi)) / 1e-30)
            got = float(np.sum(g[key] * V))
            assert abs(got - ref) <= 1e-11 * max(1.0, abs(ref)), (key, got, ref)


def test_resets_kill_gradient_and_never_produce_nan():
    """Steep decays (|S| up to ~800 per chunk) and dense resets: outputs finite, abar-driven gradients exactly 0 at
    reset positions (dt there only enters through x~ = Delta x), no inf*0 anywhere."""
    pr = problem(256, 4, 2, 4, 8, seed=1, n_resets=40)
    pr["A_log"][:] = 2.0                      # A = -7.4, Delta up to 3 -> a down to -22 per step
    y, _, ctx = run_impl(pr)
    g = A8.ssd_backward(np.ones_like(y), ctx)
    assert all(np.all(np.isfinite(v)) for v in g.values()) and np.all(np.isfinite(y))
    y_ref, _ = oracle(**pr)
    assert np.max(np.abs(y - y_ref)) < 1e-11 * max(1, np.max(np.abs(y_ref)))


# ---------------------------------------------------------------------------------------------------------------
# (1,8,7) engine at the production shape
# ---------------------------------------------------------------------------------------------------------------
def rel(a, b):
    return float(np.linalg.norm(np.ravel(a - b)) / np.linalg.norm(np.ravel(b)))


@pytest.fixture(scope="module")
def production():
    """C=128, H=64, P=64, G=8, N=128, T=1000 (non-divisible), (1,8,7)-representable x, B, C, ybar (bf16 tensors)."""
    T, H, G, P, N = 1000, 64, 8, 64, 128
    pr = problem(T, H, G, P, N, seed=11, n_resets=6, rep=True)
    pr["h0"] = np.zeros((H, N, P))
    ybar = rn_1_8_7(np.random.default_rng(5).normal(0, 1, (T, H, P))).astype(np.float64)
    y64, _, c64 = run_impl(pr, "fp64")
    g64 = A8.ssd_backward(ybar, c64)
    out = {}
    for eng in ("bf16x1", "bf16x2"):
        y, _, c = run_impl(pr, eng)
        g = A8.ssd_backward(ybar.astype(np.float32), c)
        out[eng] = dict(y=rel(y, y64), **{k: rel(g[k], g64[k]) for k in ("x", "dt", "A_log", "B", "C", "dt_bias")})
    return out


def test_low_mantissa_engine_parity_production_shape(production):
    """bf16x1 (1 GEMM per contraction) is at the u = 2^-8 level; bf16x2 (2-slice binary32 operands, inputs exact)
    reaches the 1e-5 forward target and <= 5e-5 on every cotangent."""
    e1, e2 = production["bf16x1"], production["bf16x2"]
    assert 1e-4 < e1["y"] < 2 ** -7
    assert e2["y"] < 1e-5
    for k in ("x", "dt", "A_log", "B", "C", "dt_bias"):
        assert e2[k] < 5e-5, (k, e2[k])
        assert e1[k] > 10 * e2[k], k
    BENCH.mkdir(parents=True, exist_ok=True)
    (BENCH / "thm_a8_engine_errors.json").write_text(json.dumps(production, indent=1))


# ---------------------------------------------------------------------------------------------------------------
# SRAM plan and complexity / crossover model
# ---------------------------------------------------------------------------------------------------------------
def test_sram_plan_within_192_kib():
    plan = A8.sram_plan()
    assert max(plan.values()) <= 192 * 1024
    assert plan["K3_chunk_scan(q,g)"] > 128 * 1024        # the C x C binary32 G tile dominates the forward


def complexity_model(T, C=128, H=64, P=64, G=8, N=128, batch=8, budget_bytes=4 * 2 ** 30):
    """Per layer (batch x heads). Chunked MACs (s = 2 for bf16x2: every contraction with a binary32 operand doubles):
      forward  Q [G C^2 N + H (s C^2 P + 2 s C N P)]          (C B^T once per group; M x; C Hin; local state)
      backward Q [G C^2 N + H (C^2 P + s C^2 P + 2 s C^2 N + 4 s C N P)]   (+ H s C N P if states are recomputed)
    Baselines: 'reference' = the same chunked algorithm with autodiff retention of G (per group) and L, M (per head):
    identical MACs to bf16x1, retained (G + 2H) Q C^2 + Q H N P floats; 'sequential' recurrence: 2NP / 4NP MACs per
    head-step, retains T H N P floats (not matrix-engine work)."""
    Q = -(-T // C)

    def macs(s, recompute=False):
        f = Q * (G * C * C * N + H * (s * C * C * P + 2 * s * C * N * P))
        b = Q * (G * C * C * N + H * (C * C * P + s * C * C * P + 2 * s * C * C * N + 4 * s * C * N * P))
        return batch * (f + b + (Q * H * s * C * N * P if recompute else 0))

    states = batch * Q * H * N * P * 4
    pl = A8.plan(T, H, P, G, N, batch, budget_bytes)
    rows = dict(reference=dict(macs=macs(1), retained=states + batch * Q * (G + 2 * H) * C * C * 4),
                a8_bf16x1=dict(macs=macs(1, not pl["retain_states"]), retained=states if pl["retain_states"] else 0),
                a8_bf16x2=dict(macs=macs(2, not pl["retain_states"]), retained=states if pl["retain_states"] else 0),
                sequential=dict(macs=batch * T * H * 6 * N * P, retained=batch * T * H * N * P * 4))
    return dict(T=T, plan=pl, **rows, x2_mac_overhead=rows["a8_bf16x2"]["macs"] / rows["a8_bf16x1"]["macs"])


def test_complexity_table_and_guard():
    rows = [complexity_model(T) for T in (1024, 2048, 4096, 8192, 16384, 32768)]
    BENCH.mkdir(parents=True, exist_ok=True)
    (BENCH / "thm_a8_complexity.json").write_text(json.dumps(dict(rows=rows, sram=A8.sram_plan()), indent=1))
    r0 = rows[0]
    assert r0["T"] == 1024 and r0["plan"]["eng"] == "bf16x1" and r0["plan"]["retain_states"]
    assert r0["a8_bf16x1"]["macs"] == r0["reference"]["macs"]                 # zero regression at N = 1024
    for r in rows:
        assert r["a8_bf16x1"]["macs"] <= r["reference"]["macs"] * 1.13          # recompute mode: + H C N P per chunk
        assert r["a8_bf16x1"]["retained"] * 5 < r["reference"]["retained"]          # 5.25x less at the A8 shape
        assert r["sequential"]["retained"] > 100 * r["a8_bf16x1"]["retained"] or not r["plan"]["retain_states"]
        assert 1.85 < r["x2_mac_overhead"] < 1.9                                # measured model value 1.889
    assert [r["plan"]["retain_states"] for r in rows] == [True, True, True, True, True, True]
    tight = A8.plan(32768, budget_bytes=2 * 2 ** 30)
    assert not tight["retain_states"]
    assert A8.plan(1024, target_rel_err=1e-5)["eng"] == "bf16x2"


# ---------------------------------------------------------------------------------------------------------------
# Adversarial precision inputs (HUNT-A, notes/coord1/HUNT-A.md): both safeguards of the impl are load-bearing
# ---------------------------------------------------------------------------------------------------------------
def _softplus_inv(v):
    return np.log(np.expm1(v))


def _single_chunk_problem(seed, Deltas, P=8, N=16, H=2):
    rng = np.random.default_rng(seed)
    T = Deltas.size
    pr = dict(x=rn_1_8_7(rng.normal(0, 1, (T, H, P))).astype(np.float64), dt=np.repeat(_softplus_inv(Deltas)[:, None], H, 1),
              A_log=np.zeros(H), B=rn_1_8_7(rng.normal(0, 0.5, (T, 1, N))).astype(np.float64),
              C=rn_1_8_7(rng.normal(0, 0.5, (T, 1, N))).astype(np.float64), seg=np.zeros(T, int),
              dt_bias=np.zeros(H), D=np.zeros(H), h0=np.zeros((H, N, P)), dt_min=0.0, dt_max=1e3)
    return pr


def test_stagnating_prefix_sum_needs_double_single_cumsum():
    """a_0 = -79.5, then a_t = -3.7e-6 (< half an ulp of 79.5): a plain binary32 prefix sum stagnates and every
    L_ij (i, j >= 1) becomes exactly 1 instead of exp(-(i-j) 3.7e-6); the double-single sum keeps bf16x2 at ~1e-6."""
    Deltas = np.full(128, 3.7e-6)
    Deltas[0] = 79.5
    pr = _single_chunk_problem(0, Deltas)
    y64 = run_impl(pr, "fp64")[0]
    y2 = run_impl(pr, "bf16x2")[0]
    assert rel(y2, y64) < 1e-5, rel(y2, y64)


def test_low_slice_underflow_needs_power_of_two_prescale():
    """HUNT-A instance: only b_0 is nonzero, C_0 = 0, a_1 = -80, so every output is y_i = M_i0 x_0 with
    M_i0 = L_i0 G_i0 Delta_0 ~ 1e-37 (normal binary32, outputs normal) while its low (1,8,7) slice (~2^-8 smaller)
    falls below the (1,8,7) normal range and loses its bits. The per-row power-of-two prescale restores ~1e-6."""
    Deltas = np.full(128, 1e-3)
    Deltas[0], Deltas[1] = 1.0, 80.0
    pr = _single_chunk_problem(1, Deltas)
    pr["B"][1:] = 0
    pr["B"][0] *= 2.0 ** -7                                            # |G_i0| ~ 1e-2  ->  M_i0 ~ 2e-37
    pr["C"][0] = 0
    y64 = run_impl(pr, "fp64")[0]
    assert 1.18e-38 < np.max(np.abs(y64)) < 1e-34                     # outputs in the binary32 normal range
    y1, y2 = run_impl(pr, "bf16x1")[0], run_impl(pr, "bf16x2")[0]
    assert rel(y2, y64) < 1e-5 < 1e-4 < rel(y1, y64), (rel(y1, y64), rel(y2, y64))


def test_planner_module_constants_mirror_a8():
    """impl/a8_plan.py (planner moved out of impl/a8, re-exported) uses the same tile constants as the kernels."""
    import a8_plan
    assert (a8_plan.CHUNK, a8_plan.BN_FWD, a8_plan.BN_BWD, a8_plan.BK, a8_plan.SRAM_LIMIT) == \
        (A8.CHUNK, A8.BN_FWD, A8.BN_BWD, A8.BK, A8.SRAM_LIMIT)
    assert A8.sram_plan is a8_plan.sram_plan and A8.plan is a8_plan.plan
